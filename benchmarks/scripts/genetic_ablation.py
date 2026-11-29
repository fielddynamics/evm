"""Compare search operators on a four-year DE442s Earth–Sun arc."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from evm.discovery import fit_baseline
from evm.domain import Body
from evm.genetics import Score, SearchConfig, encode_coefficients, optimize
from evm.optimization import FitProblem
from evm.runtime import BodyModel, Ephemeris


def main():
    from evm.ephemeris import SPKSource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    parser.add_argument("--generations", type=int, default=12)
    args = parser.parse_args()

    train = np.linspace(0, 4 * 365.25 * 86400, 513)
    offsets = np.random.default_rng(442).uniform(0.1, 0.9, train.size - 1)
    selection = train[:-1] + np.diff(train) * offsets
    with SPKSource(args.kernel) as source:
        training_xyz = source.states(399, 10, train)[:, :3]
        selection_xyz = source.states(399, 10, selection)[:, :3]
        kernel_sha256 = source.sha256()

    config = SearchConfig(
        budget_km=0.4,
        min_frequency=2 * np.pi / (20 * 365.25 * 86400),
        max_frequency=2 * np.pi / (12 * 86400),
        max_terms=8,
        population_size=16,
    )
    start = perf_counter()
    greedy = fit_baseline(train, training_xyz, max_terms=config.max_terms)
    bounded = [
        term.omega_rad_per_s
        for term in greedy.system.epicycles
        if config.min_frequency <= term.omega_rad_per_s <= config.max_frequency
    ]
    greedy = FitProblem(train, training_xyz).fit(bounded)
    model = BodyModel(
        Body(399, "Earth–Sun fixture", "body_center", 0),
        greedy.epoch_et_s,
        (float(train[0]), float(train[-1])),
        greedy.system,
    )
    runtime = Ephemeris([model])
    predicted = [runtime.state(399, float(epoch)).position_km for epoch in selection]
    errors = np.linalg.norm(predicted - selection_xyz, axis=1)
    score = Score(
        len(encode_coefficients(greedy)),
        float(errors.max()),
        float(np.sqrt(np.mean(errors**2))),
    )
    report = [
        {
            "variant": "bounded greedy baseline",
            "generations": 0,
            "seconds": perf_counter() - start,
            "terms": len(bounded),
            "best": asdict(score),
            "history": [asdict(score)],
        }
    ]
    for name, settings, generations in (
        ("seed population only", config, 0),
        ("without crossover", replace(config, crossover=False), args.generations),
        (
            "without offspring refinement",
            replace(config, refine=False),
            args.generations,
        ),
        ("all operators", config, args.generations),
    ):
        start = perf_counter()
        result = optimize(
            train,
            training_xyz,
            selection,
            selection_xyz,
            settings,
            generations=generations,
            provenance=kernel_sha256,
        )
        report.append(
            {
                "variant": name,
                "generations": generations,
                "seconds": perf_counter() - start,
                "terms": len(result.best.frequencies),
                "best": asdict(result.best.score),
                "history": [asdict(score) for score in result.history],
            }
        )
    print(
        json.dumps(
            {"kernel_sha256": kernel_sha256, "config": asdict(config), "runs": report},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
