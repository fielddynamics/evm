"""Build and audit an offline coefficient archive from the full JPL DE442 SPK."""

import argparse
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
from math import ceil
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import urlopen

import spiceypy

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks" / "scripts"
sys.path.insert(0, str(BENCHMARKS))

from earth_full_span import DAY, PADDING_DAYS  # noqa: E402
from planet_full_span import (  # noqa: E402
    BYTE_CAPS,
    EXTRA_TARGETS,
    LINKS_BY_TARGET,
    compare,
)

from evm.ephemeris import SPKSource  # noqa: E402
from evm.runtime.segmented import (  # noqa: E402
    FILE_EXTENSION,
    FORMAT,
    SegmentedEphemeris,
)
from evm.serialization.packages import split_archive, write_zip  # noqa: E402

URL = "https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de442.bsp"
DE442_SHA256 = "8d5001fab315eeff222cc51f7cf7ffcdb43fb38fb9ac73ff09e09a5b361fd388"


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download(path, url=URL):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as response, path.open("wb") as stream:
                copyfileobj(response, stream, length=1024 * 1024)
            return
        except OSError:
            if attempt == 2:
                raise
            sleep(2**attempt)


def source_links(target, reference, inventory):
    known = LINKS_BY_TARGET.get(target)
    if known and known <= inventory:
        return known
    links = set()
    pending = [target, reference]
    visited = {0}
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        parents = {pair for pair in inventory if pair[0] == node}
        if not parents:
            raise ValueError(f"Missing source coverage link for NAIF {node}")
        links.update(parents)
        pending.extend(pair[1] for pair in parents)
    return links


def discover(source):
    known = json.loads((ROOT / "config/bodies.json").read_text(encoding="utf-8"))[
        "bodies"
    ]
    catalogue = {**EXTRA_TARGETS, **{body["body_id"]: body for body in known}}
    inventory = {(segment.target, segment.center) for segment in source.segments}
    objects = []
    for target in sorted({pair[0] for pair in inventory} - {0}):
        if target in catalogue:
            body = catalogue[target]
        else:
            try:
                name = spiceypy.bodc2n(target)
            except spiceypy.utils.exceptions.NotFoundError:
                name = f"NAIF {target}"
            body = {
                "body_id": target,
                "name": name,
                "reference_id": 0,
                "target_kind": "system_barycenter"
                if 1 <= target <= 9
                else "body_center",
                "local_max_km": 0.4,
            }
        links = source_links(target, body["reference_id"], inventory)
        objects.append((body, links))
    return objects


def fit(job):
    kernel, body, start, stop, pieces, budget, links, checksum, artifacts = job
    with SPKSource(kernel) as source, TemporaryDirectory() as directory:
        compare(
            source,
            kernel,
            body,
            start,
            stop,
            Path(directory),
            budget,
            artifacts,
            interior_count=pieces,
            links=links,
            source_hash=checksum,
        )
    return body["body_id"]


def make_archive(path, kernel, coverage, objects, artifacts):
    targets = []
    for body, _ in objects:
        target = body["body_id"]
        payload = artifacts / f"{target}.evs"
        targets.append(
            {
                **body,
                "file": f"targets/{target}.evs",
                "bytes": payload.stat().st_size,
                "sha256": sha256_file(payload),
            }
        )
    manifest = {
        "format": FORMAT,
        "frame": "J2000",
        "time_scale": "TDB",
        "valid_et_s": list(coverage),
        "source": kernel,
        "targets": targets,
    }

    temporary = path.with_suffix(".partial")
    try:
        write_zip(
            temporary,
            manifest,
            (
                (row["file"], (artifacts / f"{row['body_id']}.evs").read_bytes())
                for row in targets
            ),
        )
        decoded = SegmentedEphemeris.from_file(temporary)
        for body, _ in objects:
            for epoch in coverage:
                decoded.state(body["body_id"], epoch, reference_id=body["reference_id"])
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, help="Use an existing local SPK")
    parser.add_argument(
        "--sha256", help="Override the expected download SHA-256 or pin a local SPK"
    )
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--window-et", type=float, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    audit = {
        "status": "started",
        "git_revision": revision.stdout.strip() or None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "blas_threads": os.environ["OPENBLAS_NUM_THREADS"],
        "dependencies": {
            name: version(name) for name in ("jplephem", "numpy", "scipy", "spiceypy")
        },
    }
    status = 1
    try:
        with TemporaryDirectory(prefix="evm-de442-") as directory:
            scratch = Path(directory)
            kernel = args.kernel.resolve() if args.kernel else scratch / "de442.bsp"
            if args.kernel is None:
                print(f"Downloading {URL}", file=sys.stderr, flush=True)
                download(kernel)
            checksum = sha256_file(kernel)
            expected = args.sha256 or (DE442_SHA256 if args.kernel is None else None)
            kernel_info = {
                "name": kernel.name,
                "url": URL if args.kernel is None else None,
                "bytes": kernel.stat().st_size,
                "sha256": checksum,
                "expected_sha256": expected,
            }
            audit["source"] = kernel_info
            if expected is not None and checksum != expected.lower():
                raise ValueError(f"Source SHA-256 mismatch. Received {checksum}")
            with SPKSource(kernel) as source:
                objects = discover(source)
                if not objects:
                    raise ValueError("The kernel has no supported targets")
                relevant = set().union(*(links for _, links in objects))
                segments = [
                    s for s in source.segments if (s.target, s.center) in relevant
                ]
                available_start = max(s.start_et_s for s in segments)
                available_stop = min(s.end_et_s for s in segments)
                start, stop = args.window_et or (available_start, available_stop)
                if not available_start <= start < stop <= available_stop:
                    raise ValueError(
                        "Requested interval is outside common source coverage"
                    )
                for body, _ in objects:
                    source.require_coverage(
                        body["body_id"], body["reference_id"], start, stop
                    )
            audit.update(
                {
                    "source_segments": [asdict(segment) for segment in segments],
                    "source_common_et_s": [available_start, available_stop],
                    "valid_et_s": [start, stop],
                    "targets": [body for body, _ in objects],
                }
            )
            if args.inventory_only:
                audit["status"] = "inventory_verified"
                return 0
            days = (stop - start) / DAY
            if days <= 2 * PADDING_DAYS or days != round(days):
                raise ValueError(
                    "The fitting window must span a whole number of days and exceed the edge padding"
                )
            pieces = ceil((days - 2 * PADDING_DAYS) / 10960)
            budget = max(262_144, ceil(BYTE_CAPS[1] * days / 109600))
            audit["profile"] = {
                "interior_pieces": pieces,
                "max_bytes_per_target": budget,
                "workers": args.workers,
                "selection_goal_km": 0.001,
                "holdout_seed": 58031,
            }
            artifacts = scratch / "fits"
            artifacts.mkdir()
            jobs = [
                (kernel, body, start, stop, pieces, budget, links, checksum, artifacts)
                for body, links in objects
            ]
            fitted = []
            audit["fitted_targets"] = fitted
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=get_context("spawn")
            ) as pool:
                for target in pool.map(fit, jobs):
                    fitted.append(target)

            benchmark_path = args.out / "benchmark.json"
            cmd = [
                sys.executable,
                str(BENCHMARKS / "full_state_benchmark.py"),
                "--kernel",
                str(kernel),
                "--artifacts",
                str(artifacts),
            ]
            with benchmark_path.open("w", encoding="utf-8") as stream:
                subprocess.run(cmd, cwd=ROOT, stdout=stream, check=True)
            benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
            audit["benchmark"] = {
                "file": benchmark_path.name,
                "sha256": sha256_file(benchmark_path),
            }
            checks = {}
            for body, _ in objects:
                target = str(body["body_id"])
                row = benchmark["targets"][target]
                local = row["fourier_local"]["position_m"]["max"]
                resolved = row["fourier_ssb"]["position_m"]["max"]
                local_budget = 1000 * body["local_max_km"]
                checks[target] = {
                    "local_sampled_max_m": local,
                    "local_budget_m": local_budget,
                    "resolved_sampled_max_m": resolved,
                    "resolved_budget_m": 1000,
                    "passed": local <= local_budget and resolved <= 1000,
                }
            audit["sampled_position_gates"] = checks
            if not benchmark["exact_subset_reproduces_sampled_states"] or not all(
                row["passed"] for row in checks.values()
            ):
                audit["status"] = "failed_validation"
                return 2
            archive_path = args.out / f"{kernel.stem}{FILE_EXTENSION}"
            with TemporaryDirectory(
                dir=args.out, prefix=".evm-output-"
            ) as staging_name:
                staging = Path(staging_name)
                combined = staging / archive_path.name
                make_archive(combined, kernel_info, (start, stop), objects, artifacts)
                packages = split_archive(combined, staging / "packages")
                (staging / "packages").rename(args.out / "packages")
                combined.rename(archive_path)
            audit["packages"] = {
                "index": "packages/index.json",
                "count": len(packages["packages"]),
                "index_sha256": sha256_file(args.out / "packages/index.json"),
            }
            audit["archive"] = {
                "file": archive_path.name,
                "bytes": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
            }
            audit["status"] = "passed"
            status = 0
    except Exception as exc:
        audit["status"] = "failed"
        audit["error"] = f"{type(exc).__name__}: {exc}"
        print(audit["error"], file=sys.stderr)
    finally:
        write_json(args.out / "audit.json", audit)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
