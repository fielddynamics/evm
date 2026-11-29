"""Sweep harmonic budgets for Earth center relative to Sun center."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evm.discovery import fit_baseline
from evm.ephemeris import SPKSource
from evm.genetics import SearchConfig, encode_coefficients, optimize
from evm.optimization import FitProblem, IllConditionedFit
from evm.runtime import BodyModel, Ephemeris

DAY = 86400.0
END_ET = 4 * 365.25 * DAY
BUDGET_KM = 0.4
MIN_FREQUENCY = 2 * np.pi / (20 * 365.25 * DAY)
MAX_FREQUENCY = 2 * np.pi / (12 * DAY)


def metrics(fit, epochs, expected):
    document = json.loads(encode_coefficients(fit))
    document.update(
        schema_version="1.0",
        frame="J2000",
        time_scale="TDB",
        body_id=399,
        reference_id=0,
        name="Earth–Sun fixture",
        target_kind="body_center",
        valid_et_s=[0, END_ET],
    )
    model = BodyModel.from_json(json.dumps(document))
    runtime = Ephemeris([model])
    actual = np.array(
        [runtime.state(399, float(epoch)).position_km for epoch in epochs]
    )
    errors = np.linalg.norm(actual - expected, axis=1)
    return {
        "max_km": float(errors.max()),
        "rms_km": float(np.sqrt(np.mean(errors**2))),
        "worst_et_s": float(epochs[errors.argmax()]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caps", type=int, nargs="+")
    parser.add_argument(
        "--fourier-extension",
        action="store_true",
        help="Use a fixed extended-period basis and a denser training grid",
    )
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    args = parser.parse_args()

    grid = np.linspace(0, END_ET, 513)
    offsets = np.random.default_rng(442).uniform(0.1, 0.9, grid.size - 1)
    select = grid[:-1] + np.diff(grid) * offsets
    train = np.linspace(0, END_ET, 2049) if args.fourier_extension else grid
    caps = args.caps or (
        [64, 128, 192, 208, 216, 224, 240, 256]
        if args.fourier_extension
        else [8, 16, 32, 64, 128]
    )
    if min(caps) < 1 or max(caps) > (train.size - 2) // 2:
        parser.error("caps must be positive and identifiable on the training grid")
    extension = 1.02

    with SPKSource(args.kernel) as source:
        kernel_hash = source.sha256()
        train_xyz = source.states(399, 10, train)[:, :3]
        select_xyz = source.states(399, 10, select)[:, :3]
        print(
            json.dumps(
                {
                    "kernel_sha256": kernel_hash,
                    "interval_et_s": [0, END_ET],
                    "train_samples": train.size,
                    "selection_samples": select.size,
                    "budget_km": BUDGET_KM,
                    **(
                        {"extension_period_et_s": END_ET * extension}
                        if args.fourier_extension
                        else {
                            "min_frequency": MIN_FREQUENCY,
                            "max_frequency": MAX_FREQUENCY,
                            "generations": args.generations,
                            "population_size": 16,
                            "seed": 442,
                        }
                    ),
                }
            ),
            flush=True,
        )
        ranked = []
        problem = FitProblem(train, train_xyz)
        for cap in caps:
            start = perf_counter()
            if args.fourier_extension:
                frequencies = np.arange(1, cap + 1) * 2 * np.pi / (END_ET * extension)
                try:
                    fit = problem.fit(frequencies)
                except IllConditionedFit as exc:
                    print(json.dumps({"cap": cap, "rejected": str(exc)}), flush=True)
                    continue
                fits = [("fourier_extension", fit, perf_counter() - start)]
            else:
                greedy = fit_baseline(
                    train,
                    train_xyz,
                    max_terms=cap,
                    frequency_bounds=(MIN_FREQUENCY, MAX_FREQUENCY),
                )
                greedy_seconds = perf_counter() - start
                start = perf_counter()
                genetic = optimize(
                    train,
                    train_xyz,
                    select,
                    select_xyz,
                    SearchConfig(
                        BUDGET_KM, MIN_FREQUENCY, MAX_FREQUENCY, cap, population_size=16
                    ),
                    generations=args.generations,
                    provenance=kernel_hash,
                ).best.fit
                fits = [
                    ("greedy", greedy, greedy_seconds),
                    ("genetic", genetic, perf_counter() - start),
                ]
            for method, fit, seconds in fits:
                errors = metrics(fit, select, select_xyz)
                size = len(encode_coefficients(fit))
                row = {
                    "cap": cap,
                    "method": method,
                    "terms": len(fit.system.epicycles),
                    "coefficient_json_bytes": size,
                    "seconds": seconds,
                    "training_max_km": fit.sampled_max_km,
                    "condition_number": fit.condition_number,
                    "selection": errors,
                }
                print(json.dumps(row), flush=True)
                key = (max(0, errors["max_km"] / BUDGET_KM - 1), size, errors["max_km"])
                ranked.append((key, row, fit))

        if not ranked:
            parser.exit(1, "No identifiable fit found\n")
        _, row, chosen = min(ranked, key=lambda candidate: candidate[0])
        # The independently seeded final grid is opened only after selection.
        left, right = grid[:-1], grid[1:]
        random = np.random.default_rng(2027).uniform(0.002, 0.998, (left.size, 8))
        final = np.sort((left[:, None] + (right - left)[:, None] * random).ravel())
        assert np.intersect1d(final, np.concatenate((train, select))).size == 0
        final_xyz = source.states(399, 10, final)[:, :3]
        print(
            json.dumps(
                {
                    "chosen": row,
                    "final_samples": final.size,
                    "final": metrics(chosen, final, final_xyz),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
