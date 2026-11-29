"""Benchmark full-span Sun-relative positions for the eight catalogue planets."""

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
    sizes,
)

from evm.ephemeris import SPKSource

LINKS_BY_TARGET = {
    199: {(199, 1), (1, 0), (10, 0)},
    299: {(299, 2), (2, 0), (10, 0)},
    399: {(399, 3), (3, 0), (10, 0)},
    **{target: {(target, 0), (10, 0)} for target in range(4, 9)},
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


def compare(source, kernel, body, start, stop, directory):
    target = body["body_id"]
    step = DAY / 4 if target in (199, 299, 399) else (DAY / 2 if target == 4 else DAY)

    def positions(epochs):
        return source.states(target, 10, epochs)[..., :3]

    source.require_coverage(target, 10, start, stop)
    selection = np.arange(start, stop, step) + 0.37 * step
    fourier, boundaries = fourier_candidates(
        positions,
        start,
        stop,
        step=step,
        term_counts=TERM_COUNTS,
        edge_terms=(4, 6, 8, 10, 12, 16, 18, 20, 22, 24, 26),
        edge_budget=SELECTION_GOAL_KM / 4,
    )
    maximum_bytes = BYTE_CAPS[1]
    candidates = [
        candidate for candidate in fourier if len(candidate[1]) <= maximum_bytes
    ]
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
        record_days=RECORD_DAYS,
        degrees=DEGREES,
    )[cap]
    if candidate is None:
        raise RuntimeError(f"No Chebyshev model for {body['name']} under {cap} bytes")
    cheb_row, cheb_payload = candidate

    final = holdout(start, stop, boundaries)
    expected = cspice_positions(kernel, final, target)
    approximation = check_fourier(winner, final, expected, start, stop, target)
    approximation["passes_catalogue_budget_on_holdout"] = (
        approximation["holdout"]["max_km"] <= body["local_max_km"]
    )

    trial.write_bytes(cheb_payload)
    cheb = cspice_positions(trial, final, target)
    exact = directory / "exact.bsp"
    extract_subset(kernel, exact, start, stop, LINKS_BY_TARGET[target])
    reference = cspice_positions(exact, final, target)
    return {
        "name": body["name"],
        "naif_id": target,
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
            "holdout": errors(reference, expected, final),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    parser.add_argument("--catalogue", type=Path, default=Path("config/bodies.json"))
    parser.add_argument(
        "--target", type=int, action="append", choices=sorted(LINKS_BY_TARGET)
    )
    args = parser.parse_args()
    kernel = args.kernel.resolve()
    requested = set(args.target or LINKS_BY_TARGET)
    bodies = [
        body
        for body in json.loads(args.catalogue.read_text(encoding="utf-8"))["bodies"]
        if body["body_id"] in requested and body["reference_id"] == 10
    ]
    if len(bodies) != len(requested):
        parser.error(
            "The catalogue must contain each requested target with NAIF reference 10"
        )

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
                    compare(source, kernel, body, start, stop, Path(target_work))
                )
        shared = directory / "shared.bsp"
        extract_subset(kernel, shared, start, stop, links)
        print(
            json.dumps(
                {
                    "valid_et_s": [start, stop],
                    "kernel_sha256": source.sha256(),
                    "fourier_selection_goal_km": SELECTION_GOAL_KM,
                    "fourier_max_bytes_per_planet": BYTE_CAPS[1],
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
