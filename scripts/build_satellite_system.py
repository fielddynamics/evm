"""Build independently covered, checksummed satellite .evm packages."""

import argparse
import json
import re
import sys
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spiceypy
from build_ephemeris import DE442_SHA256, URL, download, sha256_file, write_json
from build_saturn import (
    NAIF,
    SOURCES,
    body_name,
    coverage,
    names_from_comments,
)
from earth_full_span import DAY, bundle, edge_coefficients
from full_state_benchmark import cspice_states, piece_states

from evm.discovery.periodic import PeriodicFit
from evm.ephemeris import CoverageError, SPKSource
from evm.runtime.segmented import FORMAT, SegmentedEphemeris, decode_segments
from evm.serialization.packages import write_zip
from evm.serialization.periodic import pack_periodic, unpack_periodic

PROFILES = {
    "saturn": {"barycenter": 6, "center": 699, "kernels": SOURCES},
    **json.loads(
        (
            Path(__file__).resolve().parents[1] / "config" / "satellite-sources.json"
        ).read_text(encoding="utf-8")
    ),
}
FAST = {601, 602, 603, 604, 605, 612, 613, 614, 632, 634}
MEDIUM = {606, 607, 608, 699}
TERMS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536)
LIMIT_KM = 0.125


def profile(target):
    if target in (401, 505, 514, 515, 516):
        return DAY / 32, 128 * DAY
    if target in {402, 501, 502, 599, 701, 702, 705, 799} | FAST:
        return DAY / 16, 256 * DAY
    if target in {503, 504, 703, 704, 801, 901, 902, 903, 904, 905, 899, 999} | MEDIUM:
        return DAY / 4, 1024 * DAY
    if target <= 10 or target % 100 == 99:
        return DAY, 4096 * DAY
    return 2 * DAY, 4096 * DAY


def bounds(body, paths):
    window = coverage(body, paths)
    if spiceypy.wncard(window) != 1:
        raise ValueError(f"NAIF {body} requires a separate build per coverage interval")
    return tuple(spiceypy.wnfetd(window, 0))


def fit_target(target, reference, start, stop, source):
    step, preferred_width = profile(target)
    rng = np.random.default_rng(58031 + target)
    pieces = []
    local_max = velocity_max = 0.0
    samples = 0

    def accept(left, right, packed):
        nonlocal local_max, velocity_max, samples
        grid = np.linspace(left, right, 17)
        holdout = np.r_[
            left, grid[:-1] + np.diff(grid) * rng.uniform(0.13, 0.87, 16), right
        ]
        epoch, _, system = unpack_periodic(packed)
        approximate = piece_states(epoch, system, holdout)
        exact = cspice_states(target, reference, holdout)
        difference = approximate - exact
        maximum = float(np.linalg.norm(difference[:, :3], axis=1).max())
        if maximum > LIMIT_KM:
            return False
        local_max = max(local_max, maximum)
        velocity_max = max(
            velocity_max, float(np.linalg.norm(difference[:, 3:], axis=1).max())
        )
        pieces.append((right, packed))
        samples += holdout.size
        return True

    def short(left, right):
        training = np.linspace(left, right, 161)
        values = source(training)
        selection = training[:-1] + np.diff(training) * 0.43
        truth = source(selection)
        best = None
        for terms, extension in ((12, 1.6), (20, 1.6), (26, 1.4), (40, 1.2)):
            packed = edge_coefficients(left, right, training, values, terms, extension)
            epoch, _, system = unpack_periodic(packed)
            error = np.linalg.norm(
                piece_states(epoch, system, selection)[:, :3] - truth, axis=1
            ).max()
            if best is None or error < best[0]:
                best = (error, packed)
            if error < LIMIT_KM / 2:
                break
        if not accept(left, right, best[1]):
            if right - left <= 600:
                raise ValueError(f"NAIF {target} cannot fit ET {left} through {right}")
            middle = (left + right) / 2
            short(left, middle)
            short(middle, right)

    def interior(left, right):
        count = round((right - left) / step)
        margin = floor(min(left - start, stop - right, (right - left) / 3) / step)
        if count < 16 or margin < 1:
            short(left, right)
            return
        model = PeriodicFit(
            source, left, right, spacing_s=step, padding_s=margin * step, order=8
        )
        selection = left + (np.arange(count) + 0.37) * step
        truth = source(selection)
        cap = (count + margin - 1) // 2
        best = None
        for terms in sorted({min(n, cap) for n in TERMS}):
            error = np.linalg.norm(
                model.intervening_positions(terms, 0.37) - truth, axis=1
            ).max()
            if best is None or error < best[0]:
                best = (error, terms)
            if error < LIMIT_KM / 2:
                break
        if best[0] <= LIMIT_KM:
            packed = pack_periodic(left, model.period_s, model.coefficients(best[1]))
            if accept(left, right, packed):
                return
        middle = left + (count // 2) * step
        interior(left, middle)
        interior(middle, right)

    grid_count = floor((stop - start) / step)
    if grid_count <= 16:
        short(start, stop)
    else:
        short(start, start + 8 * step)
        last = grid_count - 8
        chunks = ceil((last - 8) * step / preferred_width)
        knots = np.round(np.linspace(8, last, chunks + 1)).astype(int)
        for left, right in zip(knots[:-1], knots[1:], strict=True):
            interior(start + left * step, start + right * step)
        short(start + last * step, stop)
    return bundle(start, pieces), {
        "pieces": len(pieces),
        "sample_count": samples,
        "local_max_position_m": 1000 * local_max,
        "local_max_velocity_mm_per_s": 1e6 * velocity_max,
    }


def checked_kernel(path, url, checksum):
    if not path.exists():
        download(path, url)
    received = sha256_file(path)
    if received != checksum:
        raise ValueError(f"Source hash mismatch for {path.name}: {received}")
    return {
        "name": path.name,
        "url": url,
        "sha256": received,
        "bytes": path.stat().st_size,
    }


def make_package(
    output, target, names, refs, models, source_info, interval, system, center
):
    chain = [target]
    while refs[chain[-1]]:
        chain.append(refs[chain[-1]])
    if target > 10 and center not in chain:
        center_pieces = decode_segments(models[center])
        if center_pieces[0][0] <= interval[0] and interval[1] <= center_pieces[-1][1]:
            chain.append(center)
    slug = re.sub(r"[^a-z0-9]+", "-", names[target].lower()).strip("-")
    path = output / f"{system}-{target}-{slug}.evm"
    members = []
    for body in chain:
        payload = models[body]
        members.append(
            {
                "body_id": body,
                "name": names[body],
                "reference_id": refs[body],
                "target_kind": "system_barycenter" if 1 <= body <= 9 else "body_center",
                "file": f"targets/{body}.evs",
                "bytes": len(payload),
                "sha256": sha256(payload).hexdigest(),
            }
        )
    manifest = {
        "format": FORMAT,
        "frame": "J2000",
        "time_scale": "TDB",
        "valid_et_s": list(interval),
        "source": source_info,
        "primary_body_id": target,
        "targets": members,
    }
    temporary = path.with_suffix(".partial")
    try:
        write_zip(
            temporary,
            manifest,
            ((row["file"], models[row["body_id"]]) for row in members),
        )
        model = SegmentedEphemeris.from_file(temporary)
        probe = np.linspace(*interval, 128)
        actual = np.array([model.state(target, float(et)).position_km for et in probe])
        exact = cspice_states(target, 0, probe)[:, :3]
        maximum = float(np.linalg.norm(actual - exact, axis=1).max())
        if maximum > 1:
            raise ValueError(f"NAIF {target} resolved sample exceeds 1 km")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "body_id": target,
        "name": names[target],
        "file": path.name,
        "contains": [
            {key: row[key] for key in ("body_id", "name", "reference_id")}
            for row in members
        ],
        "valid_et_s": list(interval),
        "coverage_tdb": [spiceypy.etcal(et) for et in interval],
        "resolved_sampled_max_m": 1000 * maximum,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def write_index(output, items, total, system):
    rows = sorted(items, key=lambda item: item["body_id"])
    write_json(
        output / "index.json",
        {
            "format": "evm-package-index-v1",
            "expected_moon_targets": total,
            "packages": rows,
        },
    )
    lines = [
        f"# {system.title()} ephemeris downloads",
        "",
        f"{len(rows)} packages in this build. The input inventory contains {total} selected targets.",
        "",
        "Each package includes its named target and reference chain.",
        "Coverage dates are TDB. Errors are maximum sampled position differences from the source SPK.",
        "",
        "| Target | NAIF | First epoch | Last epoch | Included models | Local max (m) | File |",
        "| --- | ---: | --- | --- | --- | ---: | --- |",
    ]
    for row in rows:
        names = ", ".join(body["name"] for body in row["contains"])
        first, last = row["coverage_tdb"]
        lines.append(
            f"| {row['name']} | {row['body_id']} | {first} | {last} | {names} "
            f"| {row['local_max_position_m']:.4g} | [{row['file']}]({row['file']}) |"
        )
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args, scratch, audit):
    kernel_dir = args.kernel_dir or scratch
    planet = kernel_dir / "de442.bsp"
    collection = PROFILES[args.system]
    barycenter, center = collection["barycenter"], collection["center"]
    anchors = {10: 0, barycenter: 10, center: barycenter}
    files = collection["kernels"]
    satellites = [kernel_dir / Path(name).name for name in files]
    source_info = [
        checked_kernel(path, NAIF + name, files[name])
        for name, path in zip(files, satellites, strict=True)
    ]
    source_info.append(checked_kernel(planet, URL, DE442_SHA256))
    audit["sources_in_load_order"] = source_info
    with ExitStack() as stack:
        readers, moon_source, native_type, names, moon_parent = {}, {}, {}, {}, {}
        for path in [*satellites, planet]:
            absolute = str(path.resolve())
            spiceypy.furnsh(absolute)
            stack.callback(spiceypy.unload, absolute)
            readers[path.name] = stack.enter_context(SPKSource(path))
            if path == planet:
                continue
            names.update(names_from_comments(path))
            for segment in readers[path.name].segments:
                if segment.center in (barycenter, center) and segment.target not in (
                    barycenter,
                    center,
                ):
                    moon_source[segment.target] = path.name
                    moon_parent[segment.target] = segment.center
                    native_type.setdefault(segment.target, set()).add(segment.data_type)
        catalogue = set(moon_source)
        requested = set(args.target or catalogue)
        if requested - catalogue:
            raise ValueError(f"Unknown moon IDs: {sorted(requested - catalogue)}")
        refs = {**anchors, **{target: moon_parent[target] for target in requested}}
        names = {target: body_name(target, names) for target in refs}
        audit["source_moon_ids"] = sorted(catalogue)
        audit["requested_moon_ids"] = sorted(requested)
        sun_span, sat_bary_span = (
            bounds(target, [planet]) for target in (10, barycenter)
        )
        sat_center_span = bounds(center, satellites)
        planet_start = max(sun_span[0], sat_bary_span[0])
        planet_stop = min(sun_span[1], sat_bary_span[1])
        moon_spans = {target: bounds(target, satellites) for target in catalogue}
        shortest_start = min(span[0] for span in moon_spans.values())
        latest_stop = max(span[1] for span in moon_spans.values())
        anchor_start = max(planet_start, min(shortest_start, sat_center_span[0]))
        anchor_stop = min(planet_stop, max(latest_stop, sat_center_span[1]))
        anchor_spans = {
            10: (anchor_start, anchor_stop),
            barycenter: (anchor_start, anchor_stop),
            center: (
                max(anchor_start, sat_center_span[0]),
                min(anchor_stop, sat_center_span[1]),
            ),
        }
        models = {}
        reference_metrics = {}
        for target, reference in anchors.items():
            reader = (
                readers[satellites[-1].name]
                if target == center
                else readers[planet.name]
            )

            def positions(epochs, body=target, center=reference, selected=reader):
                try:
                    return selected.states(body, center, epochs)[..., :3]
                except CoverageError:
                    return cspice_states(body, center, epochs)[..., :3]

            models[target], metrics = fit_target(
                target, reference, *anchor_spans[target], positions
            )
            reference_metrics[target] = metrics
            print(
                f"Reference {target} fitted in {metrics['pieces']} pieces", flush=True
            )

        packages = [
            {
                **make_package(
                    args.out,
                    target,
                    names,
                    refs,
                    models,
                    source_info,
                    anchor_spans[target],
                    args.system,
                    center,
                ),
                **reference_metrics[target],
            }
            for target in anchors
        ]
        write_index(args.out, packages, len(catalogue), args.system)
        audit["failed_targets"] = {}
        for target in sorted(requested):
            try:
                start, stop = moon_spans[target]
                reference_start, reference_stop = anchor_spans[refs[target]]
                if start < reference_start or stop > reference_stop:
                    raise ValueError(
                        "Moon coverage exceeds required reference coverage"
                    )
                reader = readers[moon_source[target]]
                reference = refs[target]
                if native_type[target] <= {2, 3}:
                    evaluate = partial(reader.states, target, reference)
                else:
                    evaluate = partial(cspice_states, target, reference)

                def xyz(epochs):
                    return evaluate(epochs)[..., :3]

                models[target], metrics = fit_target(
                    target, reference, start, stop, xyz
                )
                entry = make_package(
                    args.out,
                    target,
                    names,
                    refs,
                    models,
                    source_info,
                    (start, stop),
                    args.system,
                    center,
                )
                packages.append({**entry, **metrics})
                print(f"{target} {names[target]}: {entry['bytes']:,} bytes", flush=True)
            except (
                ValueError,
                OSError,
                RuntimeError,
                spiceypy.utils.exceptions.SpiceyError,
            ) as exc:
                audit["failed_targets"][target] = str(exc)
                print(f"{target} {names[target]}: {exc}", file=sys.stderr, flush=True)
            finally:
                models.pop(target, None)
                write_index(args.out, packages, len(catalogue), args.system)
        audit["package_count"] = len(packages)
        audit["status"] = "passed" if not audit["failed_targets"] else "partial"
        return 0 if audit["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--kernel-dir", type=Path, help="Directory for verified source SPKs"
    )
    parser.add_argument("--target", action="append", type=int)
    parser.add_argument("--system", choices=tuple(PROFILES), default="saturn")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kernel_dir:
        args.kernel_dir.mkdir(parents=True, exist_ok=True)
    audit = {"status": "started"}
    try:
        with TemporaryDirectory(prefix="evm-saturn-full-") as name:
            return run(args, Path(name), audit)
    except (
        ValueError,
        OSError,
        RuntimeError,
        spiceypy.utils.exceptions.SpiceyError,
    ) as exc:
        audit["status"] = "failed"
        audit["error"] = str(exc)
        print(exc, file=sys.stderr)
        return 1
    finally:
        write_json(args.out / "audit.json", audit)


if __name__ == "__main__":
    raise SystemExit(main())
