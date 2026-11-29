"""Fit a common-window Saturn collection from JPL satellite and planetary SPKs."""

import argparse
import re
import sys
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spiceypy
from build_ephemeris import BENCHMARKS, download, make_archive, sha256_file, write_json
from spiceypy.utils.exceptions import NotFoundError
from spiceypy.utils.support_types import SPICEDOUBLE_CELL

from evm.discovery.periodic import PeriodicFit
from evm.ephemeris import SPKSource
from evm.serialization.packages import split_archive
from evm.serialization.periodic import pack_periodic

sys.path.insert(0, str(BENCHMARKS))
from earth_full_span import DAY, bundle  # noqa: E402
from full_state_benchmark import (  # noqa: E402
    cspice_states,
    error_metrics,
    piece_states,
)

NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/"
SOURCES = {
    "sat455.bsp": "c2269e9b18c70a7a66219e1209cde73c90e328864b1204598ecea8ae9115c672",
    "sat456.bsp": "55ea388b1e60e0a8f11fdc12e53a245d653e3f1cbf6f7886209c7d5281f6f811",
    "sat457.bsp": "f3d6fb99441032f5fae8cdceec37a57455abb09efd94a4235b4b068d7faafc24",
    "sat459.bsp": "cd9404b7904f1275af857b5d460cb63548eba37e92ad668b7f0b1108a78ca2c2",
    "sat480.bsp": "12d2cfd8da371883bd4edbd67c31fafa98ca7779a09da6819e29d53cdc6daf32",
    "sat441.bsp": "d7e444a9ba7a52b8f448ff0747030789524d2f0c1212e4e2bd7f5fc3c96444d5",
}
DEFAULT_START = ((date(2025, 1, 1) - date(2000, 1, 1)).days - 0.5) * DAY
DEFAULT_STOP = DEFAULT_START + 30 * DAY
COUNTS = (
    8,
    16,
    32,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
)
NAME_PATTERN = re.compile(
    r"NAIF_BODY_NAME\s*\+=\s*\(\s*'([^']+)'\s*\)\s*NAIF_BODY_CODE\s*\+=\s*\(\s*(\d+)"
)


def names_from_comments(kernel):
    handle = spiceypy.dafopr(str(kernel))
    comments = []
    try:
        done = False
        while not done:
            count, lines, done = spiceypy.dafec(handle, 200, 1024)
            comments.extend(list(lines)[:count])
    finally:
        spiceypy.dafcls(handle)
    return {int(code): name for name, code in NAME_PATTERN.findall("\n".join(comments))}


def body_name(target, names):
    if target in names:
        return names[target]
    try:
        return spiceypy.bodc2n(target).title()
    except NotFoundError:
        return f"NAIF {target}"


def coverage(target, paths):
    window = SPICEDOUBLE_CELL(4096)
    for path in paths:
        spiceypy.spkcov(str(path), target, window)
    return window


def choose_fit(target, reference, start, stop, step, padding):
    def positions(times):
        return cspice_states(target, reference, times)[..., :3]

    fit = PeriodicFit(
        positions,
        start,
        stop,
        spacing_s=step,
        padding_s=padding,
        order=8,
    )
    test = np.arange(start, stop, step) + 0.37 * step
    truth = positions(test)
    samples = round((stop - start + padding) / step)
    scored = []
    for count in sorted({min(n, (samples - 1) // 2) for n in COUNTS}):
        error = np.linalg.norm(fit.intervening_positions(count, 0.37) - truth, axis=1)
        maximum = float(error.max())
        scored.append((max(0, maximum - 0.01), count, maximum))
        if maximum <= 0.01:
            break
    _, count, maximum = min(scored)
    return fit, count, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--planet-kernel", type=Path, default=Path("de442s.bsp"))
    parser.add_argument(
        "--satellite-kernel",
        type=Path,
        action="append",
        help="Local SPK in low-to-high priority order, repeat for multiple files",
    )
    parser.add_argument(
        "--target",
        type=int,
        action="append",
        help="Select moon IDs; default fits all discovered moons",
    )
    parser.add_argument(
        "--window-et", nargs=2, type=float, default=(DEFAULT_START, DEFAULT_STOP)
    )
    parser.add_argument("--step-minutes", type=int, default=20)
    parser.add_argument("--padding-days", type=int, default=15)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    start, stop = args.window_et
    step, padding = args.step_minutes * 60, args.padding_days * DAY
    if (
        not np.isfinite([start, stop]).all()
        or not start < stop
        or step <= 0
        or padding <= 0
    ):
        parser.error(
            "Expected a finite ordered window, positive spacing and positive padding"
        )
    if (stop - start) % step or padding % step:
        parser.error("Window and padding must align to the sample step")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    audit = {"status": "started", "valid_et_s": [start, stop]}
    try:
        with (
            TemporaryDirectory(prefix="evm-saturn-") as scratch_name,
            ExitStack() as stack,
        ):
            scratch = Path(scratch_name)
            satellites = args.satellite_kernel
            if satellites is None:
                satellites = []
                for name in SOURCES:
                    path = scratch / name
                    print(f"Downloading {name}", file=sys.stderr, flush=True)
                    download(path, NAIF + name)
                    satellites.append(path)

            source_info, moon_ids, names = [], set(), {}
            for path in satellites:
                checksum = sha256_file(path)
                expected = (
                    SOURCES.get(path.name) if args.satellite_kernel is None else None
                )
                if expected is not None and checksum != expected:
                    raise ValueError(f"SHA-256 mismatch for {path.name}")
                source_info.append(
                    {
                        "name": path.name,
                        "sha256": checksum,
                        "bytes": path.stat().st_size,
                        "url": NAIF + path.name if expected is not None else None,
                    }
                )
                with SPKSource(path) as reader:
                    moon_ids.update(
                        segment.target
                        for segment in reader.segments
                        if segment.center in (6, 699) and segment.target not in (6, 699)
                    )
                names.update(names_from_comments(path))

            planet = args.planet_kernel
            source_info.append(
                {
                    "name": planet.name,
                    "sha256": sha256_file(planet),
                    "bytes": planet.stat().st_size,
                }
            )
            paths = [
                *satellites,
                planet,
            ]  # The planetary kernel overrides embedded planet states.
            for path in paths:
                absolute = str(path.resolve())
                spiceypy.furnsh(absolute)
                stack.callback(spiceypy.unload, absolute)
            targets = set(args.target or moon_ids)
            if not targets or targets - moon_ids:
                raise ValueError(
                    f"Invalid or missing moon target IDs: {sorted(targets - moon_ids)}"
                )
            references = {
                10: 0,
                6: 10,
                699: 6,
                **{target: 699 for target in sorted(targets)},
            }
            objects = []
            for target, reference in references.items():
                name = body_name(target, names)
                body = {
                    "body_id": target,
                    "reference_id": reference,
                    "name": name,
                    "target_kind": "system_barycenter"
                    if target == 6
                    else "body_center",
                    "local_max_km": 0.2 if target == 10 else 0.4,
                }
                objects.append((body, set()))
            intervals = {}
            for target in references:
                window = coverage(target, paths)
                intervals[target] = [
                    list(spiceypy.wnfetd(window, i))
                    for i in range(spiceypy.wncard(window))
                ]
            audit.update(
                {
                    "sources_in_load_order": source_info,
                    "discovered_moon_ids": sorted(moon_ids),
                    "targets": [body for body, _ in objects],
                    "source_coverage_et_s": intervals,
                    "fit": {
                        "sample_spacing_s": step,
                        "padding_s": padding,
                        "selection_goal_km": 0.01,
                        "holdout_seed": 71199,
                    },
                }
            )
            if args.inventory_only:
                audit["status"] = "inventory_verified"
                return 0

            for target, reference in references.items():
                if not any(
                    a <= start - padding and b >= stop + padding
                    for a, b in intervals[target]
                ):
                    raise ValueError(
                        f"NAIF {target} lacks continuous source coverage for the window and padding"
                    )
                cspice_states(
                    target, reference, np.array([start - padding, stop + padding])
                )

            rng = np.random.default_rng(71199)
            strata = np.linspace(start, stop, 513)
            holdout = np.r_[
                start,
                strata[:-1] + np.diff(strata) * rng.uniform(0.12, 0.88, 512),
                stop,
            ]
            results, resolved = {}, {0: np.zeros((holdout.size, 6))}
            audit["benchmark"] = results
            for body, _ in objects:
                target, reference = body["body_id"], body["reference_id"]
                fit, terms, selection = choose_fit(
                    target, reference, start, stop, step, padding
                )
                system = fit.coefficients(terms)
                payload = pack_periodic(start, fit.period_s, system)
                (scratch / f"{target}.evs").write_bytes(
                    bundle(start, [(stop, payload)])
                )
                local = piece_states(start, system, holdout)
                resolved[target] = resolved[reference] + local
                metrics = error_metrics(
                    local, cspice_states(target, reference, holdout), holdout
                )
                global_metrics = error_metrics(
                    resolved[target], cspice_states(target, 0, holdout), holdout
                )
                results[target] = {
                    "terms": terms,
                    "selection_max_km": selection,
                    "holdout_samples": int(holdout.size),
                    "local": metrics,
                    "resolved": global_metrics,
                    "passed": metrics["position_m"]["max"]
                    <= 1000 * body["local_max_km"]
                    and global_metrics["position_m"]["max"] <= 1000,
                }
            if not all(row["passed"] for row in results.values()):
                audit["status"] = "failed_validation"
                print(
                    "Sampled position validation failed; see audit.json",
                    file=sys.stderr,
                )
                return 2
            manifest_source = {
                "name": "Saturn satellite collection",
                "kernels_in_load_order": source_info,
            }
            with TemporaryDirectory(
                dir=args.out, prefix=".saturn-output-"
            ) as temporary:
                stage = Path(temporary)
                archive = stage / "saturn.evm"
                make_archive(archive, manifest_source, (start, stop), objects, scratch)
                index = split_archive(archive, stage / "packages")
                audit["archive"] = {
                    "file": archive.name,
                    "bytes": archive.stat().st_size,
                    "sha256": sha256_file(archive),
                    "package_count": len(index["packages"]),
                }
                archive.rename(args.out / archive.name)
                (stage / "packages").rename(args.out / "packages")
            audit["status"] = "passed"
        return 0
    except (
        OSError,
        ValueError,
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
