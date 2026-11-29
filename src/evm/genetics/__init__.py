"""Deterministic population search with projected Cartesian coefficients."""

import json
import math
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from evm.discovery import fft_seeds, fit_baseline
from evm.domain import EpicycleSystem
from evm.optimization import FitProblem, FitResult, FloatArray, IllConditionedFit

Genome = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Frequency bounds in rad/s and a maximum sampled local error in km."""

    budget_km: float
    min_frequency: float
    max_frequency: float
    max_terms: int
    population_size: int = 24
    seed: int = 442
    crossover: bool = True
    refine: bool = True


@dataclass(frozen=True, slots=True)
class Score:
    encoded_bytes: int
    sampled_max_km: float
    rms_km: float


@dataclass(frozen=True, slots=True)
class Candidate:
    frequencies: Genome
    fit: FitResult
    score: Score


@dataclass(frozen=True, slots=True)
class SearchResult:
    best: Candidate
    frontier: tuple[Candidate, ...]
    history: tuple[Score, ...]


class Coefficients(Protocol):
    @property
    def epoch_et_s(self) -> float: ...

    @property
    def system(self) -> EpicycleSystem: ...


def encode_coefficients(fit: Coefficients) -> bytes:
    """Canonical compact JSON for the coefficient payload used in scoring."""
    return json.dumps(
        {"epoch_et_s": fit.epoch_et_s, "epicycle_system": asdict(fit.system)},
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("ascii")


def _key(
    candidate: Candidate, budget: float
) -> tuple[float, int, float, float, Genome]:
    score = candidate.score
    violation = max(0.0, score.sampled_max_km / budget - 1.0)
    return (
        violation,
        score.encoded_bytes,
        score.sampled_max_km,
        score.rms_km,
        candidate.frequencies,
    )


def _frontier(candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
    by_size = sorted(
        candidates,
        key=lambda c: (
            c.score.encoded_bytes,
            c.score.sampled_max_km,
            c.score.rms_km,
            c.frequencies,
        ),
    )
    result = []
    best_max = math.inf
    for candidate in by_size:
        if candidate.score.sampled_max_km < best_max:
            result.append(candidate)
            best_max = candidate.score.sampled_max_km
    return tuple(result)


def _random_genome(rng: Random, config: SearchConfig, count: int) -> Genome:
    return tuple(
        sorted(
            {
                rng.uniform(config.min_frequency, config.max_frequency)
                for _ in range(count)
            }
        )
    )


def _mutate(
    genome: Genome, rng: Random, config: SearchConfig, bin_width: float
) -> Genome:
    genes = list(genome)
    moves = ["perturb", "drop"] if genes else []
    if len(genes) < config.max_terms:
        moves.extend(("add", "split") if genes else ("add",))
    if len(genes) >= 2:
        moves.append("merge")
    move = rng.choice(moves)
    if move == "add":
        genes.extend(_random_genome(rng, config, 1))
    else:
        index = rng.randrange(len(genes) - 1 if move == "merge" else len(genes))
        value = genes.pop(index)
        shift = abs(rng.gauss(0, bin_width / 4))
        if move == "perturb":
            genes.append(value + rng.choice((-shift, shift)))
        elif move == "split":
            genes.extend((value - shift, value + shift))
        elif move == "merge":
            genes.append((value + genes.pop(index)) / 2)
    return tuple(
        sorted({min(config.max_frequency, max(config.min_frequency, f)) for f in genes})
    )


def _evaluate(
    problem: FitProblem, et: FloatArray, xyz: FloatArray, genome: Genome
) -> Candidate | None:
    try:
        fit = problem.fit(genome)
    except IllConditionedFit:
        return None
    tau = et - fit.epoch_et_s
    prediction = (
        np.array(fit.system.offset_km) + tau[:, None] * fit.system.drift_km_per_s
    )
    for term in fit.system.epicycles:
        phase = (tau * term.omega_rad_per_s)[:, None]
        prediction += np.cos(phase) * term.cos_km + np.sin(phase) * term.sin_km
    norms = np.linalg.norm(prediction - xyz, axis=1)
    return Candidate(
        genome,
        fit,
        Score(
            len(encode_coefficients(fit)),
            float(norms.max()),
            float(np.sqrt(np.mean(norms**2))),
        ),
    )


def _checkpoint(
    path: Path,
    fingerprint: str,
    rng: Random,
    population: list[Candidate],
    frontier: tuple[Candidate, ...],
    history: list[Score],
) -> None:
    state = {
        "fingerprint": fingerprint,
        "rng": rng.getstate(),
        "population": [c.frequencies for c in population],
        "frontier": [c.frequencies for c in frontier],
        "history": [asdict(score) for score in history],
    }
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(state, stream, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def optimize(
    train_et: ArrayLike,
    train_xyz: ArrayLike,
    selection_et: ArrayLike,
    selection_xyz: ArrayLike,
    config: SearchConfig,
    *,
    generations: int,
    workers: int = 1,
    checkpoint: Path | None = None,
    resume: bool = False,
    provenance: str = "",
) -> SearchResult:
    """Fit on uniform training data and rank against disjoint selection samples."""
    train = np.asarray(train_et, dtype=np.float64)
    xyz = np.asarray(train_xyz, dtype=np.float64)
    select = np.asarray(selection_et, dtype=np.float64)
    select_xyz = np.asarray(selection_xyz, dtype=np.float64)
    problem = FitProblem(train, xyz)
    FitProblem(select, select_xyz)
    spacing = float(train[-1] - train[0]) / (train.size - 1)
    if not (
        math.isfinite(config.budget_km)
        and config.budget_km > 0
        and 0 < config.min_frequency < config.max_frequency < math.pi / spacing
        and 1 <= config.max_terms <= (train.size - 2) // 2
        and config.population_size >= 4
        and generations >= 0
        and 1 <= workers <= 32
    ):
        raise ValueError(
            "Invalid search budget, frequency bounds, or population settings"
        )
    if (
        select[0] < train[0]
        or select[-1] > train[-1]
        or np.intersect1d(train, select).size
    ):
        raise ValueError(
            "Selection epochs must be disjoint and inside the training interval"
        )
    if resume and checkpoint is None:
        raise ValueError("Resume requires a checkpoint path")

    fingerprint = sha256(
        json.dumps(
            [2, asdict(config), provenance, np.__version__, version("scipy")],
            sort_keys=True,
        ).encode()
    )
    for array in (train, xyz, select, select_xyz):
        fingerprint.update(str(array.shape).encode())
        fingerprint.update(array.astype("<f8", copy=False).tobytes())
    signature = fingerprint.hexdigest()
    rng = Random(config.seed)
    bin_width = 2 * math.pi / (spacing * train.size)

    def rank(candidate: Candidate) -> tuple[float, int, float, float, Genome]:
        return _key(candidate, config.budget_km)

    def evaluate(genome: Genome) -> Candidate | None:
        return _evaluate(problem, select, select_xyz, genome)

    with ThreadPoolExecutor(max_workers=workers) as pool:

        def batch(genomes: Iterable[Genome]) -> list[Candidate]:
            unique = dict.fromkeys(genomes)
            return [
                candidate
                for candidate in pool.map(evaluate, unique)
                if candidate is not None
            ]

        if resume:
            assert checkpoint is not None
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            if state["fingerprint"] != signature:
                raise ValueError(
                    "Checkpoint does not match the samples, configuration, or provenance"
                )
            rng_version, inner, gauss = state["rng"]
            rng.setstate((rng_version, tuple(inner), gauss))
            population = sorted(batch(tuple(g) for g in state["population"]), key=rank)
            frontier = _frontier(batch(tuple(g) for g in state["frontier"]))
            history = [Score(**entry) for entry in state["history"]]
        else:
            greedy = fit_baseline(
                train,
                xyz,
                max_terms=config.max_terms,
                frequency_bounds=(config.min_frequency, config.max_frequency),
            )
            warm = tuple(term.omega_rad_per_s for term in greedy.system.epicycles)
            spectral = [
                (float(f),)
                for f in fft_seeds(train, xyz)
                if config.min_frequency <= f <= config.max_frequency
            ]
            seeds = [(), warm, *spectral[: config.population_size // 4]]
            for index in range(config.population_size - len(seeds)):
                if warm and index % 2 == 0:
                    seeds.append(_mutate(warm, rng, config, bin_width))
                else:
                    seeds.append(
                        _random_genome(rng, config, rng.randint(1, config.max_terms))
                    )
            population = sorted(batch(seeds), key=rank)
            frontier = _frontier(population)
            history = [population[0].score]
            if checkpoint is not None:
                _checkpoint(checkpoint, signature, rng, population, frontier, history)

        if generations < len(history) - 1:
            raise ValueError("Generation budget predates the checkpoint")
        for _ in range(len(history) - 1, generations):
            offspring = []
            for _ in range(config.population_size - 1):
                parent = min(rng.choices(population, k=3), key=rank).frequencies
                if config.crossover and rng.random() < 0.5:
                    partner = min(rng.choices(population, k=3), key=rank).frequencies
                    union = sorted(set(parent) | set(partner))
                    count = min(config.max_terms, len(union))
                    parent = tuple(sorted(rng.sample(union, rng.randint(0, count))))
                offspring.append(_mutate(parent, rng, config, bin_width))
            offspring.append(
                _random_genome(rng, config, rng.randint(1, config.max_terms))
            )
            children = batch(offspring)
            if config.refine and children:
                child = min(children, key=rank)
                scale = problem.time_scale_s
                refined = problem.refine_scaled(
                    np.asarray(child.frequencies) * scale,
                    config.min_frequency * scale,
                    config.max_frequency * scale,
                    max_evaluations=40,
                )
                bounded = np.clip(
                    refined / scale, config.min_frequency, config.max_frequency
                )
                children.extend(
                    batch([tuple(float(value) for value in np.unique(bounded))])
                )

            # Keep one copy per genome and preserve the previous champion.
            combined = {c.frequencies: c for c in [*population, *children]}
            population = sorted(combined.values(), key=rank)[: config.population_size]
            frontier = _frontier([*frontier, *children])
            history.append(population[0].score)
            if checkpoint is not None:
                _checkpoint(checkpoint, signature, rng, population, frontier, history)
    return SearchResult(population[0], frontier, tuple(history))
