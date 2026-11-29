"""Fit one Earth–Sun epicycle model over 2000–2030 TDB."""

import argparse
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np

from evm.discovery.periodic import PeriodicFit
from evm.domain import Body
from evm.ephemeris import SPKSource
from evm.genetics import encode_coefficients
from evm.runtime import BodyModel, Ephemeris

DAY = 86400
START = -DAY / 2
STOP = START + (date(2030, 1, 1) - date(2000, 1, 1)).days * DAY
STEP = DAY / 4
BUDGET = 0.4
CAPS = (512, 640, 768, 896, 1024, 1280, 1536, 2048)


def errors(actual, expected, epochs):
    norm = np.linalg.norm(actual - expected, axis=1)
    return {
        "samples": int(norm.size),
        "max_km": float(norm.max()),
        "rms_km": float(np.sqrt(np.mean(norm**2))),
        "worst_et_s": float(epochs[norm.argmax()]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    args = parser.parse_args()
    fraction = 0.37
    selection = np.arange(START, STOP, STEP) + STEP * fraction

    with SPKSource(args.kernel) as source:

        def positions(epochs):
            return source.states(399, 10, epochs)[:, :3]

        source.require_coverage(399, 10, START - 730 * DAY, STOP + 730 * DAY)
        expected = positions(selection)
        rows = []
        payload = None
        best = None
        for padding_days in (90, 180, 365, 730):
            for order in (4, 8, 12):
                fit = PeriodicFit(
                    positions,
                    START,
                    STOP,
                    spacing_s=STEP,
                    padding_s=padding_days * DAY,
                    order=order,
                )
                for count in CAPS:
                    score = errors(
                        fit.intervening_positions(count, fraction), expected, selection
                    )
                    model = BodyModel(
                        Body(399, "Earth–Sun benchmark", "body_center", 0),
                        fit.epoch_et_s,
                        (START, STOP),
                        fit.coefficients(count),
                    )
                    encoded = encode_coefficients(model)
                    row = {
                        "terms": count,
                        "padding_days": padding_days,
                        "blend_order": order,
                        "coefficient_json_bytes": len(encoded),
                        "selection": score,
                    }
                    rows.append(row)
                    key = (
                        max(0.0, score["max_km"] - BUDGET),
                        len(encoded),
                        score["max_km"],
                    )
                    if best is None or key < best[0]:
                        best, payload = (key, row), encoded

        assert best is not None and payload is not None
        document = json.loads(payload)
        document.update(
            schema_version="1.0",
            frame="J2000",
            time_scale="TDB",
            body_id=399,
            reference_id=0,
            name="Earth–Sun benchmark",
            target_kind="body_center",
            valid_et_s=[START, STOP],
        )
        runtime = Ephemeris([BodyModel.from_json(json.dumps(document))])

        def evaluate(epochs):
            return np.array(
                [runtime.state(399, float(epoch)).position_km for epoch in epochs]
            )

        days = np.arange(START, STOP, DAY)
        final = days + np.random.default_rng(2030).uniform(0, DAY, size=days.size)
        training = np.arange(START, STOP + STEP, STEP)
        if (
            np.intersect1d(final, training).size
            or np.intersect1d(final, selection).size
        ):
            raise RuntimeError(
                "Final epochs must be disjoint from training and selection"
            )
        endpoints = np.array([START, STOP])
        print(
            json.dumps(
                {
                    "kernel_sha256": source.sha256(),
                    "valid_et_s": [START, STOP],
                    "training_samples_in_interval": training.size,
                    "budget_km": BUDGET,
                    "candidates": rows,
                    "chosen": best[1],
                    "coefficient_gzip_bytes": len(gzip.compress(payload, mtime=0)),
                    "final": errors(evaluate(final), positions(final), final),
                    "endpoints": errors(
                        evaluate(endpoints), positions(endpoints), endpoints
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
