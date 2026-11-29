"""Benchmark full-span relative positions for targets in the DE442s kernel."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from earth_full_span import (
    BYTE_CAPS,
    DAY,
    accuracy_key,
    chebyshev_candidates,
    check_fourier,
    cspice_positions,
    errors,
    extract_subset,
    fourier_candidates,
    holdout,
    partition,
    sizes,
)

from evm.ephemeris import SPKSource

PLANETS = (199, 299, 399, 4, 5, 6, 7, 8)
REMAINING = (10, 301, 9, 1, 2, 3)
EXTRA_TARGETS = {
    identifier: {
        "body_id": identifier,
        "name": f"{name} barycenter",
        "reference_id": 10,
        "target_kind": "system_barycenter",
        "local_max_km": 0.4,
    }
    for identifier, name in (
        (1, "Mercury"),
        (2, "Venus"),
        (3, "Earth–Moon"),
        (9, "Pluto"),
    )
}
LINKS_BY_TARGET = {
    199: {(199, 1), (1, 0), (10, 0)},
    299: {(299, 2), (2, 0), (10, 0)},
    399: {(399, 3), (3, 0), (10, 0)},
    10: {(10, 0)},
    301: {(301, 3), (399, 3)},
    **{target: {(target, 0), (10, 0)} for target in range(1, 10)},
}
TERM_COUNTS = (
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
    1280,
    1536,
    1792,
    2048,
    2304,
    2560,
    2816,
    3072,
)
RECORD_DAYS = (
    4,
    8,
    12,
    16,
    24,
    32,
    40,
    44,
    48,
    56,
    64,
    80,
    96,
    128,
    160,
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
)
DEGREES = (3, 5, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27)
SELECTION_GOAL_KM = 0.001
LARGER_TERM_COUNTS = (*TERM_COUNTS, 3584, 4096, 5120, 6144, 8192)


def compare(
    source,
    kernel,
    body,
    start,
    stop,
    directory,
    maximum_bytes,
    artifacts=None,
    *,
    interior_count=10,
    links=None,
    source_hash=None,
):
    target = body["body_id"]
    reference = body["reference_id"]
    if target in (1, 2, 3, 199, 299, 399, 301):
        step = DAY / 4
    elif target == 4:
        step = DAY / 2
    else:
        step = DAY

    def positions(epochs):
        return source.states(target, reference, epochs)[..., :3]

    source.require_coverage(target, reference, start, stop)
    selection = np.arange(start, stop, step) + 0.37 * step
    boundaries, interior_start, interior_stop = partition(start, stop, interior_count)
    interior = boundaries[
        (boundaries >= interior_start) & (boundaries <= interior_stop)
    ]
    shortest = float(np.diff(interior).min())
    fft_length = round((shortest + 365 * DAY) / step)
    # Each interior piece stores 52 bytes per term, before index and edge overhead.
    term_counts = tuple(
        n
        for n in LARGER_TERM_COUNTS
        if 52 * interior_count * n < maximum_bytes and n <= (fft_length - 1) // 2
    )
    if not term_counts:
        raise ValueError("Byte cap is too small for an interior Fourier piece set")
    fourier, boundaries = fourier_candidates(
        positions,
        start,
        stop,
        step=step,
        term_counts=term_counts,
        edge_terms=(4, 6, 8, 10, 12, 16, 18, 20, 22, 24, 26),
        edge_budget=SELECTION_GOAL_KM / 4,
        interior_count=interior_count,
    )
    candidates = [
        candidate for candidate in fourier if len(candidate[1]) <= maximum_bytes
    ]
    if not candidates:
        raise ValueError("Byte cap is too small for a full-span Fourier bundle")
    winner = min(
        candidates,
        key=lambda candidate: (
            max(0.0, accuracy_key(candidate)[0] - SELECTION_GOAL_KM),
            len(candidate[1]),
            accuracy_key(candidate)[0],
        ),
    )
    cap = len(winner[1])
    print(
        f"{body['name']}: selected Fourier at {cap:,} bytes",
        flush=True,
        file=sys.stderr,
    )
    trial = directory / "trial.bsp"
    candidate = chebyshev_candidates(
        positions,
        start,
        stop,
        selection,
        positions(selection),
        trial,
        (cap,),
        target=target,
        reference=reference,
        record_days=RECORD_DAYS,
        degrees=DEGREES,
    )[cap]
    if candidate is None:
        raise RuntimeError(f"No Chebyshev model for {body['name']} under {cap} bytes")
    cheb_row, cheb_payload = candidate

    final = holdout(start, stop, boundaries)
    expected = cspice_positions(kernel, final, target, reference)
    approximation = check_fourier(winner, final, expected, start, stop, target)
    approximation["passes_catalogue_budget_on_holdout"] = (
        approximation["holdout"]["max_km"] <= body["local_max_km"]
    )

    trial.write_bytes(cheb_payload)
    cheb = cspice_positions(trial, final, target, reference)
    exact = directory / "exact.bsp"
    subset_links = LINKS_BY_TARGET[target] if links is None else links
    extract_subset(kernel, exact, start, stop, subset_links)
    exact_positions = cspice_positions(exact, final, target, reference)
    result = {
        "name": body["name"],
        "naif_id": target,
        "reference_id": reference,
        "target_kind": body["target_kind"],
        "catalogue_budget_km": body["local_max_km"],
        "selection_step_hours": step / 3600,
        "selection_samples": int(selection.size),
        "fourier": approximation,
        "chebyshev": {
            **cheb_row,
            **sizes(cheb_payload),
            "holdout": errors(cheb, expected, final),
        },
        "exact_subset": {
            **sizes(exact.read_bytes()),
            "holdout": errors(exact_positions, expected, final),
        },
    }

    if artifacts is not None:
        (artifacts / f"{target}.evs").write_bytes(winner[1])
        (artifacts / f"{target}.bsp").write_bytes(cheb_payload)
        metadata = {
            **result,
            "kernel_sha256": source_hash or source.sha256(),
            "valid_et_s": [start, stop],
            "source_links": sorted(subset_links),
        }
        (artifacts / f"{target}.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    parser.add_argument("--catalogue", type=Path, default=Path("config/bodies.json"))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--target", type=int, action="append", choices=sorted(LINKS_BY_TARGET)
    )
    scope.add_argument(
        "--remaining",
        action="store_true",
        help="Benchmark the six additional target IDs",
    )
    scope.add_argument(
        "--all-targets", action="store_true", help="Benchmark all fourteen target IDs"
    )
    parser.add_argument("--max-bytes-per-target", type=int, default=BYTE_CAPS[1])
    parser.add_argument(
        "--artifacts", type=Path, help="Save selected packed bundles, SPKs and metadata"
    )
    args = parser.parse_args()
    if args.artifacts is not None:
        args.artifacts.mkdir(parents=True, exist_ok=True)
    kernel = args.kernel.resolve()
    requested = args.target or (
        (*PLANETS, *REMAINING)
        if args.all_targets
        else REMAINING
        if args.remaining
        else PLANETS
    )
    catalogue = json.loads(args.catalogue.read_text(encoding="utf-8"))["bodies"]
    available = {**EXTRA_TARGETS, **{body["body_id"]: body for body in catalogue}}
    if set(requested) - available.keys():
        parser.error("A requested target is missing from the catalogue")
    bodies = [available[identifier] for identifier in dict.fromkeys(requested)]
    expected_references = {10: 0, 301: 399}
    if any(
        body["reference_id"] != expected_references.get(body["body_id"], 10)
        for body in bodies
    ):
        parser.error("Catalogue references must match the benchmark's DE442s link sets")

    with SPKSource(kernel) as source, TemporaryDirectory() as working:
        directory = Path(working)
        links = set().union(*(LINKS_BY_TARGET[body["body_id"]] for body in bodies))
        inventory = [s for s in source.segments if (s.target, s.center) in links]
        if {(s.target, s.center) for s in inventory} != links:
            raise ValueError("Kernel is missing a required DE442s segment")
        start = max(s.start_et_s for s in inventory)
        stop = min(s.end_et_s for s in inventory)
        results = []
        for body in bodies:
            with TemporaryDirectory(dir=directory) as target_work:
                results.append(
                    compare(
                        source,
                        kernel,
                        body,
                        start,
                        stop,
                        Path(target_work),
                        args.max_bytes_per_target,
                        args.artifacts,
                    )
                )
        shared = directory / "shared.bsp"
        extract_subset(kernel, shared, start, stop, links)
        print(
            json.dumps(
                {
                    "valid_et_s": [start, stop],
                    "kernel_sha256": source.sha256(),
                    "fourier_selection_goal_km": SELECTION_GOAL_KM,
                    "fourier_max_bytes_per_target": args.max_bytes_per_target,
                    "planets": results,
                    "totals": {
                        "fourier": {
                            metric: sum(p["fourier"][metric] for p in results)
                            for metric in ("bytes", "gzip_bytes")
                        },
                        "chebyshev": {
                            metric: sum(p["chebyshev"][metric] for p in results)
                            for metric in ("bytes", "gzip_bytes")
                        },
                        "exact_shared_subset": sizes(shared.read_bytes()),
                        "original_kernel": sizes(kernel.read_bytes()),
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
