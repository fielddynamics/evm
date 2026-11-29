"""Validate local and composed full-span states from the fitted DE442s artifacts."""

import argparse
import json
import sys
from bisect import bisect_right
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import spiceypy
from earth_full_span import DAY, extract_subset, sizes
from planet_full_span import LINKS_BY_TARGET

from evm.domain import Body
from evm.ephemeris import SPKSource
from evm.runtime import BodyModel, Ephemeris
from evm.runtime.segmented import decode_segments


def error_metrics(actual, expected, epochs):
    residual = actual - expected
    if not epochs.size:
        return {"position_m": None, "velocity_mm_per_s": None}

    def norm_stats(components, scale):
        errors = np.linalg.norm(components, axis=1) * scale
        worst = int(errors.argmax())
        return {
            "max": float(errors[worst]),
            "rms": float(np.sqrt(np.mean(errors**2))),
            "p95": float(np.quantile(errors, 0.95)),
            "worst_et_s": float(epochs[worst]),
        }

    return {
        "position_m": norm_stats(residual[:, :3], 1000),
        "velocity_mm_per_s": norm_stats(residual[:, 3:], 1e6),
    }


def piece_states(epoch, system, epochs):
    omega = np.array([term.omega_rad_per_s for term in system.epicycles])
    cosine = np.array([term.cos_km for term in system.epicycles], dtype=float).reshape(
        -1, 3
    )
    sine = np.array([term.sin_km for term in system.epicycles], dtype=float).reshape(
        -1, 3
    )
    cos_coefficients = np.column_stack((cosine, omega[:, None] * sine))
    sin_coefficients = np.column_stack((sine, -omega[:, None] * cosine))
    result = np.empty((epochs.size, 6))
    for left in range(0, epochs.size, 256):
        time = epochs[left : left + 256] - epoch
        phase = time[:, None] * omega
        block = np.cos(phase) @ cos_coefficients + np.sin(phase) @ sin_coefficients
        block[:, :3] += system.offset_km + time[:, None] * system.drift_km_per_s
        block[:, 3:] += system.drift_km_per_s
        result[left : left + time.size] = block
    return result


def local_batch(segments, boundaries, epochs):
    which = np.minimum(
        np.searchsorted(boundaries[1:], epochs, side="right"), len(segments) - 1
    )
    result = np.empty((epochs.size, 6))
    for index in np.unique(which):
        _, _, epoch, system = segments[index]
        mask = which == index
        result[mask] = piece_states(epoch, system, epochs[mask])
    return result


def choose_runtime(segments, metadata, boundaries):
    graphs = []
    for index in range(len(boundaries) - 1):
        models = []
        for target, pieces in segments.items():
            start, stop, epoch, system = pieces[index]
            row = metadata[target]
            body = Body(target, row["name"], row["target_kind"], row["reference_id"])
            models.append(BodyModel(body, epoch, (start, stop), system))
        graphs.append(Ephemeris(models))
    stops = tuple(boundaries[1:])

    def state(target, reference, epoch):
        index = min(bisect_right(stops, epoch), len(graphs) - 1)
        result = graphs[index].state(target, epoch, reference_id=reference)
        return (*result.position_km, *result.velocity_km_per_s)

    return state


def jumps(segments):
    differences = []
    for left, right in zip(segments[:-1], segments[1:], strict=True):
        endpoint = np.array([right[0]])
        differences.append(
            piece_states(right[2], right[3], endpoint)[0]
            - piece_states(left[2], left[3], endpoint)[0]
        )
    return np.array(differences)


def cspice_states(target, reference, epochs):
    state, _ = spiceypy.spkezr(str(target), epochs, "J2000", "NONE", str(reference))
    return state


def chebyshev_joins(start, stop, record_days):
    records = ceil((stop - start) / (record_days * DAY))
    step = float(np.nextafter((stop - start) / records, np.inf))
    return start + np.arange(1, records) * step


def sample_epochs(boundaries, metadata):
    start, stop = boundaries[0], boundaries[-1]
    grid = np.arange(start, stop, 4 * DAY)
    width = np.minimum(4 * DAY, stop - grid)
    seeded = grid + width * np.random.default_rng(58031).uniform(0.02, 0.98, grid.size)
    nearby = boundaries[1:-1, None] + [-7200.0, -30.0, -0.25, 0.0, 0.25, 30.0, 7200.0]
    edge = np.array([start, start + 0.25, start + 30, stop - 30, stop - 0.25, stop])
    native_joins = [
        chebyshev_joins(start, stop, days)[::17]
        for days in sorted(
            {row["chebyshev"]["record_days_approx"] for row in metadata.values()}
        )
    ]
    native_probes = (
        np.concatenate(native_joins)[:, None] + [-30, -0.25, 0.25, 30]
    ).ravel()
    return np.unique(np.r_[seeded, nearby.ravel(), edge, native_probes])


def with_kernels(paths, callback):
    loaded = []
    try:
        for path in paths:
            spiceypy.furnsh(str(path.resolve()))
            loaded.append(path)
        return callback()
    finally:
        for path in reversed(loaded):
            spiceypy.unload(str(path.resolve()))


def timing(queries, evaluator):
    def once():
        start = perf_counter()
        for target, reference, epoch in queries:
            evaluator(target, reference, epoch)
        return 1e6 * (perf_counter() - start) / len(queries)

    once()
    return median(once() for _ in range(3))


def compose(local, metadata):
    result = {0: np.zeros_like(next(iter(local.values())))}

    def resolve(target):
        if target not in result:
            result[target] = local[target] + resolve(metadata[target]["reference_id"])
        return result[target]

    for target in local:
        resolve(target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=Path("de442s.bsp"))
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    metadata = {
        int(path.stem): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.artifacts.glob("*.json"))
        if path.stem.isdecimal()
    }
    targets = tuple(metadata)
    if not targets:
        parser.error("No target metadata found in artifact directory")
    with SPKSource(args.kernel) as source:
        kernel_hash = source.sha256()
    if any(row["kernel_sha256"] != kernel_hash for row in metadata.values()):
        parser.error("Artifacts must be generated from the selected kernel")
    segments = {}
    for target in targets:
        packed = (args.artifacts / f"{target}.evs").read_bytes()
        trial = args.artifacts / f"{target}.bsp"
        row = metadata[target]
        if (
            row["naif_id"] != target
            or len(packed) != row["fourier"]["bytes"]
            or trial.stat().st_size != row["chebyshev"]["bytes"]
        ):
            parser.error(f"Artifact metadata mismatch for NAIF {target}")
        segments[target] = list(decode_segments(packed))
    boundaries = np.array(
        [segments[targets[0]][0][0], *(piece[1] for piece in segments[targets[0]])]
    )
    if any(
        [pieces[0][0], *(p[1] for p in pieces)] != boundaries.tolist()
        or metadata[target]["valid_et_s"] != [boundaries[0], boundaries[-1]]
        for target, pieces in segments.items()
    ):
        parser.error("Artifacts must use the same coverage and segment boundaries")
    epochs = sample_epochs(boundaries, metadata)
    runtime = choose_runtime(segments, metadata, boundaries)

    def spice_query_set():
        local = {
            target: cspice_states(target, metadata[target]["reference_id"], epochs)
            for target in targets
        }
        global_states = {target: cspice_states(target, 0, epochs) for target in targets}
        global_states[0] = np.zeros((epochs.size, 6))
        return local, global_states

    def spice_join_set():
        results = {}
        for target in targets:
            joins = chebyshev_joins(
                boundaries[0],
                boundaries[-1],
                metadata[target]["chebyshev"]["record_days_approx"],
            )
            probes = (joins[:, None] + [-0.001, 0.001]).ravel()
            states = cspice_states(target, metadata[target]["reference_id"], probes)
            results[target] = joins, states[1::2] - states[::2]
        return results

    truth_local, truth_global = with_kernels([args.kernel], spice_query_set)
    cheb_paths = [args.artifacts / f"{target}.bsp" for target in targets]
    cheb_local, cheb_global = with_kernels(cheb_paths, spice_query_set)
    fourier_local = {
        target: local_batch(segments[target], boundaries, epochs) for target in targets
    }
    fourier_global = compose(fourier_local, metadata)
    truth_joins = with_kernels([args.kernel], spice_join_set)
    cheb_joins = with_kernels(cheb_paths, spice_join_set)
    print("Loaded source, Fourier, and Chebyshev states", flush=True, file=sys.stderr)
    joins_et = boundaries[1:-1]
    rows = {}
    runtime_position_difference = 0.0
    runtime_velocity_difference = 0.0
    for target in targets:
        local_metrics = error_metrics(
            fourier_local[target], truth_local[target], epochs
        )
        global_metrics = error_metrics(
            fourier_global[target], truth_global[target], epochs
        )
        check_times = np.unique(
            [
                epochs[0],
                epochs[-1],
                *[m["worst_et_s"] for m in global_metrics.values()],
                *[m["worst_et_s"] for m in local_metrics.values()],
                *joins_et[::10],
            ]
        )
        indices = np.searchsorted(epochs, check_times)
        for reference, approximation in (
            (metadata[target]["reference_id"], fourier_local),
            (0, fourier_global),
        ):
            states = [runtime(target, reference, epoch) for epoch in check_times]
            check = error_metrics(
                np.asarray(states), approximation[target][indices], check_times
            )
            runtime_position_difference = max(
                runtime_position_difference, check["position_m"]["max"]
            )
            runtime_velocity_difference = max(
                runtime_velocity_difference, check["velocity_mm_per_s"]["max"]
            )
        differences = jumps(segments[target])
        rows[target] = {
            "name": metadata[target]["name"],
            "reference_id": metadata[target]["reference_id"],
            "fourier_local": local_metrics,
            "fourier_ssb": global_metrics,
            "fourier_join_jump": error_metrics(
                differences, np.zeros_like(differences), joins_et
            ),
            "chebyshev_join_residual_step": error_metrics(
                cheb_joins[target][1],
                truth_joins[target][1],
                cheb_joins[target][0],
            ),
            "chebyshev_local": error_metrics(
                cheb_local[target], truth_local[target], epochs
            ),
            "chebyshev_ssb": error_metrics(
                cheb_global[target], truth_global[target], epochs
            ),
        }

    pairs = {}
    for target, reference in combinations((*targets, 0), 2):
        expected = truth_global[target] - truth_global[reference]
        pairs[f"{target}/{reference}"] = {
            "fourier": error_metrics(
                fourier_global[target] - fourier_global[reference], expected, epochs
            ),
            "chebyshev": error_metrics(
                cheb_global[target] - cheb_global[reference], expected, epochs
            ),
        }

    timed_epochs = epochs[np.linspace(0, epochs.size - 1, 48, dtype=int)]
    queries = [
        (target, reference, float(epoch))
        for target in targets
        for reference in dict.fromkeys((metadata[target]["reference_id"], 0))
        for epoch in timed_epochs
    ]
    fourier_time = timing(queries, runtime)

    def native_time():
        return timing(
            queries,
            lambda target, reference, et: spiceypy.spkez(
                target, et, "J2000", "NONE", reference
            ),
        )

    cheb_time = with_kernels(cheb_paths, native_time)
    with TemporaryDirectory() as directory:
        exact_path = Path(directory) / "exact.bsp"
        extract_subset(
            args.kernel,
            exact_path,
            *metadata[targets[0]]["valid_et_s"],
            set().union(
                *(
                    {tuple(pair) for pair in row["source_links"]}
                    if "source_links" in row
                    else LINKS_BY_TARGET[target]
                    for target, row in metadata.items()
                )
            ),
        )
        exact_local, exact_global = with_kernels([exact_path], spice_query_set)
        exact_time = with_kernels([exact_path], native_time)
        subset_exact = all(
            np.array_equal(exact_local[target], truth_local[target])
            and np.array_equal(exact_global[target], truth_global[target])
            for target in targets
        )
        exact_size = sizes(exact_path.read_bytes())

    print(
        json.dumps(
            {
                "kernel_sha256": kernel_hash,
                "valid_et_s": [boundaries[0], boundaries[-1]],
                "samples": int(epochs.size),
                "joins": int(joins_et.size),
                "targets": rows,
                "pairs": pairs,
                "runtime_crosscheck_max": {
                    "position_m": runtime_position_difference,
                    "velocity_mm_per_s": runtime_velocity_difference,
                },
                "exact_subset_reproduces_sampled_states": subset_exact,
                "size": {
                    **{
                        method: {
                            metric: sum(
                                row[method][metric] for row in metadata.values()
                            )
                            for metric in ("bytes", "gzip_bytes")
                        }
                        for method in ("fourier", "chebyshev")
                    },
                    "exact_subset": exact_size,
                },
                "scalar_timing_median_us": {
                    "fourier_standard_library_runtime": fourier_time,
                    "chebyshev_cspice": cheb_time,
                    "exact_subset_cspice": exact_time,
                    "queries_per_repeat": len(queries),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
