"""Compare packed Fourier and native SPK on the full DE442s Earth–Sun arc."""

import argparse
import gzip
import json
import sys
from math import ceil, tau
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

import numpy as np
import spiceypy
from earth_30_year import DAY, errors

from evm.discovery.periodic import PeriodicFit
from evm.domain import Body, Epicycle, EpicycleSystem
from evm.ephemeris import SPKSource
from evm.runtime import BodyModel, Ephemeris
from evm.serialization.periodic import pack_periodic, unpack_periodic

STEP = DAY / 4
PADDING_DAYS = 730
BYTE_CAPS = (1_443_840, 1_672_680, 7_157_760)
TERM_COUNTS = (2048, 2304, 2432, 2560, 2688, 2816, 2944, 3072, 4096, 6144, 8192)
HEADER = Struct("<4sId")
ENTRY = Struct("<dI")
EARTH_LINKS = frozenset({(399, 3), (3, 0), (10, 0)})
RECORD_DAYS = (4, 8, 12, 16, 24, 32, 40, 44, 48, 56, 64)
DEGREES = (5, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27)


def sizes(payload):
    return {"bytes": len(payload), "gzip_bytes": len(gzip.compress(payload, mtime=0))}


def accuracy_key(candidate):
    return candidate[0]["selection"]["max_km"], len(candidate[1])


def vector(values):
    return tuple(map(float, values))


def position(system, epoch, epochs):
    omega = np.array([term.omega_rad_per_s for term in system.epicycles])
    cosine = np.array([term.cos_km for term in system.epicycles])
    sine = np.array([term.sin_km for term in system.epicycles])
    actual = np.empty((epochs.size, 3))
    for left in range(0, epochs.size, 256):
        times = epochs[left : left + 256] - epoch
        phase = times[:, None] * omega
        actual[left : left + times.size] = (
            system.offset_km + np.cos(phase) @ cosine + np.sin(phase) @ sine
        )
    return actual


def edge_coefficients(start, stop, training, observations, terms, extension):
    # A short Fourier extension uses only samples inside coverage.
    period = extension * (stop - start)
    epoch = (start + stop) / 2
    omega = np.array([tau * index / period for index in range(1, terms + 1)])
    phase = (training - epoch)[:, None] * omega
    design = np.column_stack((np.ones(training.size), np.cos(phase), np.sin(phase)))
    coeff, *_ = np.linalg.lstsq(design, observations, rcond=1e-12)
    system = EpicycleSystem(
        vector(coeff[0]),
        (0.0, 0.0, 0.0),
        tuple(
            Epicycle(float(w), vector(a), vector(b))
            for w, a, b in zip(
                omega, coeff[1 : terms + 1], coeff[terms + 1 :], strict=True
            )
        ),
    )
    return pack_periodic(epoch, period, system)


def partition(start, stop):
    first = start + PADDING_DAYS * DAY
    last = stop - PADDING_DAYS * DAY
    interior_days = round((last - first) / DAY)
    edges = np.concatenate(
        (
            np.arange(start, first, 16 * DAY),
            first + np.round(np.linspace(0, interior_days, 11)) * DAY,
            np.arange(last + 16 * DAY, stop, 16 * DAY),
            [stop],
        )
    )
    return edges, first, last


def bundle(start, pieces):
    return HEADER.pack(b"EVS1", len(pieces), start) + b"".join(
        ENTRY.pack(stop, len(payload)) + payload for stop, payload in pieces
    )


def decode_bundle(payload):
    magic, count, start = HEADER.unpack_from(payload)
    if magic != b"EVS1" or not count:
        raise ValueError("Invalid segmented Fourier header")
    offset = HEADER.size
    for index in range(count):
        stop, size = ENTRY.unpack_from(payload, offset)
        offset += ENTRY.size
        if not start < stop or offset + size > len(payload):
            raise ValueError("Invalid segmented Fourier interval or length")
        epoch, _, system = unpack_periodic(payload[offset : offset + size])
        offset += size
        yield start, stop, epoch, system
        start = stop
    if offset != len(payload):
        raise ValueError("Unexpected bytes after the final segment")


def predict_bundle(segments, epochs):
    actual = np.empty((epochs.size, 3))
    boundary_jumps = []
    preceding = None
    if (epochs < segments[0][0]).any() or (epochs > segments[-1][1]).any():
        raise ValueError("Sample timestamps extend outside fitted coverage")
    for index, (start, stop, epoch, system) in enumerate(segments):
        after = epochs <= stop if index == len(segments) - 1 else epochs < stop
        mask = (epochs >= start) & after
        actual[mask] = position(system, epoch, epochs[mask])
        if preceding is not None:
            at = np.array([start])
            jump = position(system, epoch, at) - position(
                preceding[1], preceding[0], at
            )
            boundary_jumps.append(float(np.linalg.norm(jump)))
        preceding = epoch, system
    return actual, max(boundary_jumps, default=0.0)


def fourier_candidates(
    source,
    start,
    stop,
    *,
    step=STEP,
    term_counts=TERM_COUNTS,
    edge_terms=(18, 20, 22, 24, 26),
    edge_budget=None,
):
    edges, first, last = partition(start, stop)
    pieces = {terms: [] for terms in term_counts}
    worst = {terms: 0.0 for terms in term_counts}
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        shifted = np.arange(left, right, step) + 0.37 * step
        truth = source(shifted)
        if left < first or right > last:
            training = np.linspace(left, right, 193)
            observations = source(training)
            local_grid = np.r_[
                shifted,
                training[:-1] + np.diff(training) * 0.41,
                left + 10.0,
                right - 10.0,
            ]
            local_truth = source(local_grid)
            trials = []
            for terms in edge_terms:
                for extension in (1.5, 1.6, 1.8, 2.0):
                    payload = edge_coefficients(
                        left, right, training, observations, terms, extension
                    )
                    epoch, _, system = unpack_periodic(payload)
                    estimate = position(system, epoch, local_grid)
                    maximum = errors(estimate, local_truth, local_grid)["max_km"]
                    trials.append((maximum, len(payload), payload))
            if edge_budget is None:
                _, _, payload = min(trials)
            else:
                _, _, payload = min(
                    trials,
                    key=lambda trial: (
                        max(0.0, trial[0] - edge_budget),
                        trial[1],
                        trial[0],
                    ),
                )
            epoch, _, system = unpack_periodic(payload)
            maximum = errors(position(system, epoch, shifted), truth, shifted)["max_km"]
            for terms in term_counts:
                pieces[terms].append((right, payload))
                worst[terms] = max(worst[terms], maximum)
            continue
        fits = [
            PeriodicFit(
                source,
                left,
                right,
                spacing_s=spacing,
                padding_s=padding * DAY,
                order=order,
            )
            for spacing, padding, order in (
                (step, 365, 8),
                (step, 730, 8),
                (step / 2, 365, 12),
            )
        ]
        for terms in term_counts:
            trials = []
            for fit, stride in zip(fits, (1, 1, 2), strict=True):
                prediction = fit.intervening_positions(terms, 0.37 * stride)[::stride]
                trials.append((errors(prediction, truth, shifted)["max_km"], fit))
            maximum, fit = min(trials, key=lambda trial: trial[0])
            worst[terms] = max(worst[terms], maximum)
            payload = pack_periodic(
                fit.epoch_et_s, fit.period_s, fit.coefficients(terms)
            )
            pieces[terms].append((right, payload))

    candidates = [
        (
            {
                "interior_terms_per_piece": terms,
                "segments": len(edges) - 1,
                "selection": {"max_km": worst[terms]},
            },
            bundle(start, pieces[terms]),
        )
        for terms in term_counts
    ]
    return candidates, edges


def chebyshev_candidates(
    source,
    start,
    stop,
    selection,
    expected,
    file,
    limits,
    *,
    target=399,
    reference=10,
    record_days=RECORD_DAYS,
    degrees=DEGREES,
):
    best = dict.fromkeys(limits)
    for days in record_days:
        records = ceil((stop - start) / (days * DAY))
        if (3 * (degrees[0] + 1) + 2) * records * 8 > max(limits):
            continue
        step = float(np.nextafter((stop - start) / records, np.inf))
        midpoints = start + (np.arange(records) + 0.5) * step
        nodes = np.cos(np.pi * (np.arange(32) + 0.5) / 32)
        observations = source(midpoints + nodes[:, None] * (step / 2))
        record = np.minimum(((selection - start) / step).astype(int), records - 1)
        local = (2 / step) * (selection - midpoints[record])
        for degree in degrees:
            if (3 * (degree + 1) + 2) * records * 8 > max(limits):
                break
            coefficients = np.polynomial.chebyshev.chebfit(
                nodes, observations.reshape(nodes.size, -1), degree
            ).reshape(degree + 1, records, 3)
            file.unlink(missing_ok=True)
            handle = spiceypy.spkopn(str(file), "Fitted relative positions", 0)
            spiceypy.spkw02(
                handle,
                target,
                reference,
                "J2000",
                start,
                stop,
                "Fitted relative position",
                step,
                records,
                degree,
                coefficients.transpose(1, 2, 0).ravel(),
                start,
            )
            spiceypy.spkcls(handle)
            length = file.stat().st_size
            if length > max(limits):
                break
            # A maximum on any subset is a lower bound for the full grid.
            sample = slice(None, None, 32)
            estimate = np.polynomial.chebyshev.chebval(
                local[sample, None], coefficients[:, record[sample]], tensor=False
            )
            lower_bound = float(
                np.linalg.norm(estimate - expected[sample], axis=1).max()
            )
            if not any(
                length <= limit
                and (
                    candidate is None or (lower_bound, length) < accuracy_key(candidate)
                )
                for limit, candidate in best.items()
            ):
                continue

            maximum = 0.0
            for begin in range(0, selection.size, 16384):
                mask = slice(begin, begin + 16384)
                prediction = np.polynomial.chebyshev.chebval(
                    local[mask, None], coefficients[:, record[mask]], tensor=False
                )
                size = np.linalg.norm(prediction - expected[mask], axis=1).max()
                maximum = max(maximum, float(size))
            row = {
                "record_days_approx": days,
                "degree": degree,
                "selection": {"max_km": maximum},
            }
            payload = file.read_bytes()
            for limit, candidate in best.items():
                if length <= limit and (
                    candidate is None or (maximum, length) < accuracy_key(candidate)
                ):
                    best[limit] = row, payload
    return best


def cspice_positions(path, epochs, target=399, reference=10):
    spiceypy.furnsh(str(path))
    try:
        states, _ = spiceypy.spkezr(
            str(target), epochs, "J2000", "NONE", str(reference)
        )
        return states[:, :3]
    finally:
        spiceypy.unload(str(path))


def extract_subset(kernel, file, start, stop, links=EARTH_LINKS):
    handle = spiceypy.dafopr(str(kernel))
    output = spiceypy.spkopn(str(file), "Exact DE442s subset", 0)
    try:
        spiceypy.dafbfs(handle)
        while spiceypy.daffna():
            summary = spiceypy.dafgs(5)
            _, ids = spiceypy.dafus(summary, 2, 6)
            if tuple(ids[:2]) in links:
                spiceypy.spksub(handle, summary, spiceypy.dafgn(), start, stop, output)
    finally:
        spiceypy.spkcls(output)
        spiceypy.dafcls(handle)


def holdout(start, stop, boundaries):
    # Final samples are shared across all methods and include both sides of each join.
    grid = np.arange(start, stop, 4 * DAY)
    widths = np.minimum(4 * DAY, stop - grid)
    jitter = np.random.default_rng(3151).uniform(0, 1, size=grid.size)
    around = boundaries[1:-1, None] + [-1800.0, -2.0, 0.0, 2.0, 1800.0]
    near_endpoints = [start + 2.0, start + 1800.0, stop - 1800.0, stop - 2.0]
    return np.unique(
        np.r_[start, stop, near_endpoints, grid + widths * jitter, around.ravel()]
    )


def check_fourier(candidate, final, expected, start, stop, target=399):
    row, payload = candidate
    segments = list(decode_bundle(payload))
    actual, jumps = predict_bundle(segments, final)
    worst = np.linalg.norm(actual - expected, axis=1).argmax()
    checks = np.unique(
        np.r_[
            0,
            final.size - 1,
            worst,
            np.linspace(0, final.size - 1, 128, dtype=int),
        ]
    )
    stops = np.array([segment[1] for segment in segments])
    indices = np.minimum(
        np.searchsorted(stops, final[checks], side="right"), len(segments) - 1
    )
    for index in np.unique(indices):
        begin, end, epoch, system = segments[index]
        model = BodyModel(
            Body(target, "Relative position benchmark fixture", "body_center", 0),
            epoch,
            (begin, end),
            system,
        )
        runtime = Ephemeris([model])
        for check in checks[indices == index]:
            actual[check] = runtime.state(target, float(final[check])).position_km
    edge = (final < start + PADDING_DAYS * DAY) | (final > stop - PADDING_DAYS * DAY)
    return {
        **row,
        **sizes(payload),
        "holdout": errors(actual, expected, final),
        "max_segment_join_jump_km": jumps,
        "edge_holdout": errors(actual[edge], expected[edge], final[edge]),
        "interior_holdout": errors(actual[~edge], expected[~edge], final[~edge]),
        "runtime_checks": int(checks.size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    args = parser.parse_args()
    kernel = args.kernel.resolve()
    with SPKSource(kernel) as source, TemporaryDirectory() as directory:
        relevant = [
            segment
            for segment in source.segments
            if (segment.target, segment.center) in {(399, 3), (3, 0), (10, 0)}
        ]
        start = max(segment.start_et_s for segment in relevant)
        stop = min(segment.end_et_s for segment in relevant)
        source.require_coverage(399, 10, start, stop)

        def positions(epochs):
            return source.states(399, 10, epochs)[..., :3]

        selection = np.arange(start, stop, STEP) + 0.37 * STEP
        fourier, boundaries = fourier_candidates(positions, start, stop)
        print("Fourier candidates fitted", flush=True, file=sys.stderr)
        file = Path(directory) / "trial.bsp"
        chebyshev = chebyshev_candidates(
            positions, start, stop, selection, positions(selection), file, BYTE_CAPS
        )
        final = holdout(start, stop, boundaries)
        expected = cspice_positions(kernel, final)

        comparisons = {}
        for cap, candidate in chebyshev.items():
            if candidate is None:
                raise RuntimeError(f"No Chebyshev candidate under {cap} bytes")
            row, payload = candidate
            file.write_bytes(payload)
            spk = cspice_positions(file, final)
            winner = min((c for c in fourier if len(c[1]) <= cap), key=accuracy_key)
            comparisons[cap] = {
                "fourier": check_fourier(winner, final, expected, start, stop),
                "chebyshev": {
                    **row,
                    **sizes(payload),
                    "holdout": errors(spk, expected, final),
                },
            }

        exact_file = Path(directory) / "exact.bsp"
        extract_subset(kernel, exact_file, start, stop)
        exact = cspice_positions(exact_file, final)
        print(
            json.dumps(
                {
                    "kernel_sha256": source.sha256(),
                    "valid_et_s": [start, stop],
                    "selection_samples": int(selection.size),
                    "comparisons": comparisons,
                    "exact_subset": {
                        **sizes(exact_file.read_bytes()),
                        "holdout": errors(exact, expected, final),
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
