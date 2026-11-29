"""Compare accuracy-first Fourier and Chebyshev fits on the same 30-year arc."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spiceypy
from earth_30_year import DAY, START, STOP, errors

from evm.discovery.periodic import PeriodicFit
from evm.domain import Body
from evm.ephemeris import SPKSource
from evm.genetics import encode_coefficients
from evm.runtime import BodyModel, Ephemeris
from evm.serialization.periodic import pack_periodic, unpack_periodic

STORAGE_LIMITS = (144_384, 167_268)
TERM_COUNTS = (896, 1024, 1280, 1536, 2048, 2560, 2688, 3072, 4096, 6144, 8192)


def sizes(content):
    return {"bytes": len(content), "gzip_bytes": len(gzip.compress(content, mtime=0))}


def rank(candidate):
    return candidate["selection"]["max_km"], candidate["bytes"]


def choose(current, row, artifact):
    if current is None or rank(row) < rank(current[0]):
        return row, artifact
    return current


def fourier_candidates(source, selection, expected):
    best = None
    by_count = {}
    packed_by_limit = dict.fromkeys(STORAGE_LIMITS)
    for spacing in (DAY / 4, DAY / 8):
        stride = round((DAY / 4) / spacing)
        for padding in (365, 730):
            for order in (4, 8, 12):
                fit = PeriodicFit(
                    lambda t: source.states(399, 10, t)[:, :3],
                    START,
                    STOP,
                    spacing_s=spacing,
                    padding_s=padding * DAY,
                    order=order,
                )
                for count in TERM_COUNTS:
                    prediction = np.concatenate(
                        [
                            fit.intervening_positions(count, fraction * stride)[
                                ::stride
                            ]
                            for fraction in (0.19, 0.37)
                        ]
                    )
                    score = errors(prediction, expected, selection)
                    model = BodyModel(
                        Body(399, "Earth–Sun fixture", "body_center", 0),
                        fit.epoch_et_s,
                        (START, STOP),
                        fit.coefficients(count),
                    )
                    payload = encode_coefficients(model)
                    row = {
                        "terms": count,
                        "spacing_hours": spacing / 3600,
                        "padding_days": padding,
                        "blend_order": order,
                        "bytes": len(payload),
                        "selection": score,
                    }
                    best = choose(best, row, payload)
                    by_count[count] = choose(by_count.get(count), row, payload)
                    packed = pack_periodic(model.epoch_et_s, fit.period_s, model.system)
                    packed_row = {
                        **row,
                        "bytes": len(packed),
                        "coefficient_json_bytes": len(payload),
                    }
                    for limit in STORAGE_LIMITS:
                        if len(packed) <= limit:
                            packed_by_limit[limit] = choose(
                                packed_by_limit[limit], packed_row, packed
                            )
    return best, by_count, packed_by_limit


def chebyshev_candidates(source, selection, expected, file, size_limits):
    best = dict.fromkeys(size_limits)
    previous = None

    for days in (4, 8, 12, 16, 24, 32, 48, 64):
        step = days * DAY
        records = int(np.ceil((STOP - START) / step))
        midpoints = START + (np.arange(records) + 0.5) * step
        nodes = np.cos(np.pi * (np.arange(32) + 0.5) / 32)
        observations = source.states(399, 10, midpoints + nodes[:, None] * (step / 2))[
            ..., :3
        ]
        record = np.minimum(((selection - START) / step).astype(int), records - 1)
        local = (2 / step) * (selection - midpoints[record])
        for degree in (5, 7, 9, 11, 13, 15, 17, 20, 24, 27):
            coefficients = np.polynomial.chebyshev.chebfit(
                nodes, observations.reshape(nodes.size, -1), degree
            ).reshape(degree + 1, records, 3)
            estimate = np.polynomial.chebyshev.chebval(
                local[:, None], coefficients[:, record], tensor=False
            )
            score = errors(estimate, expected, selection)
            file.unlink(missing_ok=True)
            handle = spiceypy.spkopn(str(file), "Earth–Sun approximation", 0)
            spiceypy.spkw02(
                handle,
                399,
                10,
                "J2000",
                START,
                STOP,
                "Earth relative to Sun",
                step,
                records,
                degree,
                coefficients.transpose(1, 2, 0).ravel(),
                START,
            )
            spiceypy.spkcls(handle)
            payload = file.read_bytes()
            row = {
                "record_days": days,
                "degree": degree,
                "bytes": len(payload),
                "selection": score,
            }
            if (days, degree) == (48, 24):
                previous = row, payload
            for limit in size_limits:
                if len(payload) <= limit:
                    best[limit] = choose(best[limit], row, payload)
    return previous, best


def validate_fourier(candidate, final, expected, *, packed=False):
    row, payload = candidate
    if packed:
        epoch, _, system = unpack_periodic(payload)
        model = BodyModel(
            Body(399, "Earth–Sun fixture", "body_center", 0),
            epoch,
            (START, STOP),
            system,
        )
    else:
        document = json.loads(payload)
        document.update(
            schema_version="1.0",
            frame="J2000",
            time_scale="TDB",
            body_id=399,
            reference_id=0,
            name="Earth–Sun fixture",
            target_kind="body_center",
            valid_et_s=[START, STOP],
        )
        model = BodyModel.from_json(json.dumps(document))
    terms = model.system.epicycles
    frequencies = np.array([term.omega_rad_per_s for term in terms])
    cosine = np.array([term.cos_km for term in terms])
    sine = np.array([term.sin_km for term in terms])
    positions = []
    for epochs in np.array_split(final, max(1, (final.size + 511) // 512)):
        phase = (epochs - model.epoch_et_s)[:, None] * frequencies
        positions.append(
            model.system.offset_km + np.cos(phase) @ cosine + np.sin(phase) @ sine
        )
    actual = np.concatenate(positions)
    worst = np.linalg.norm(actual - expected, axis=1).argmax()
    checks = np.unique(
        np.r_[0, final.size - 1, worst, np.linspace(0, final.size - 1, 128, dtype=int)]
    )
    runtime = Ephemeris([model])
    decoded = np.array(
        [runtime.state(399, float(final[i])).position_km for i in checks]
    )
    discrepancy = np.linalg.norm(decoded - actual[checks], axis=1)
    # Include summation roundoff in the reported result.
    actual[checks] = decoded
    return {
        **row,
        **sizes(payload),
        "holdout": errors(actual, expected, final),
        "runtime_crosscheck_samples": int(checks.size),
        "runtime_crosscheck_max_difference_km": float(discrepancy.max()),
    }


def validate_chebyshev(candidate, final, expected, file):
    row, payload = candidate
    file.write_bytes(payload)
    spiceypy.furnsh(str(file))
    try:
        state, _ = spiceypy.spkezr("399", final, "J2000", "NONE", "10")
    finally:
        spiceypy.unload(str(file))
    return {**row, **sizes(payload), "holdout": errors(state[:, :3], expected, final)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    args = parser.parse_args()
    base = np.arange(START, STOP, DAY / 4)
    selection = np.concatenate([base + fraction * DAY / 4 for fraction in (0.19, 0.37)])

    with SPKSource(args.kernel) as source, TemporaryDirectory() as directory:
        source.require_coverage(399, 10, START - 730 * DAY, STOP + 730 * DAY)
        expected = source.states(399, 10, selection)[:, :3]
        fourier, by_count, packed = fourier_candidates(source, selection, expected)
        file = Path(directory) / "trial.bsp"
        limits = (*STORAGE_LIMITS, fourier[0]["bytes"])
        reference, chebyshev = chebyshev_candidates(
            source, selection, expected, file, limits
        )
        compact = min(
            (
                value
                for value in by_count.values()
                if rank(value[0])[0] < rank(reference[0])[0]
            ),
            key=lambda candidate: candidate[0]["bytes"],
            default=None,
        )

        # Open a fresh, shared holdout only after every candidate has been chosen.
        days = np.arange(START, STOP, DAY)
        jitter = np.random.default_rng(43117).uniform(0, DAY, size=days.size)
        final = np.r_[START, days + jitter, STOP]
        truth = source.states(399, 10, final)[:, :3]
        print(
            json.dumps(
                {
                    "kernel_sha256": source.sha256(),
                    "valid_et_s": [START, STOP],
                    "selection_by_fourier_term_count": [
                        candidate[0] for candidate in by_count.values()
                    ],
                    "fourier_accuracy_first": validate_fourier(fourier, final, truth),
                    "fourier_smallest_tested_to_beat_reference": (
                        validate_fourier(compact, final, truth) if compact else None
                    ),
                    "packed_fourier_under_byte_limits": {
                        cap: validate_fourier(candidate, final, truth, packed=True)
                        for cap, candidate in packed.items()
                        if candidate is not None
                    },
                    "previous_chebyshev": validate_chebyshev(
                        reference, final, truth, file
                    ),
                    "chebyshev_under_byte_limits": {
                        cap: validate_chebyshev(candidate, final, truth, file)
                        for cap, candidate in chebyshev.items()
                        if candidate is not None
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
