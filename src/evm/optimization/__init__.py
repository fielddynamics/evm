"""Separable least-squares fitting for Cartesian epicycle trajectories."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from evm.domain import Epicycle, EpicycleSystem, Vector3

FloatArray = NDArray[np.float64]


class IllConditionedFit(ValueError):
    """The samples cannot reliably distinguish the requested terms."""


@dataclass(frozen=True, slots=True)
class FitResult:
    """Coefficients and residual metrics for the supplied training samples."""

    epoch_et_s: float
    system: EpicycleSystem
    sampled_max_km: float
    rms_km: float
    condition_number: float


def _vector(row: FloatArray) -> Vector3:
    return float(row[0]), float(row[1]), float(row[2])


class FitProblem:
    """Reusable trajectory samples and scaled least-squares design."""

    def __init__(self, et_s: ArrayLike, positions_km: ArrayLike) -> None:
        epochs = np.array(et_s, dtype=np.float64)
        positions = np.array(positions_km, dtype=np.float64)
        if epochs.ndim != 1 or epochs.size < 2 or positions.shape != (epochs.size, 3):
            raise ValueError(
                "Expected at least two epochs and an (n, 3) position array"
            )
        if not np.isfinite(epochs).all() or not np.isfinite(positions).all():
            raise ValueError("Epochs and positions must be finite")
        if (epochs[1:] <= epochs[:-1]).any():
            raise ValueError("Epochs must be strictly increasing")
        self.epoch_et_s = float(epochs[0] / 2 + epochs[-1] / 2)
        self.time_scale_s = float(epochs[-1] - self.epoch_et_s)
        if not np.isfinite(self.time_scale_s) or self.time_scale_s <= 0:
            raise ValueError("Unsupported epoch span")
        self._time = (epochs - self.epoch_et_s) / self.time_scale_s
        self._positions = positions

    def project(
        self, scaled_frequencies: FloatArray
    ) -> tuple[FloatArray, FloatArray, float]:
        """Solve XYZ jointly for frequencies expressed in radians per time scale."""
        if scaled_frequencies.ndim != 1:
            raise ValueError("Frequencies must be a one-dimensional array")
        if (
            not np.isfinite(scaled_frequencies).all()
            or (scaled_frequencies <= 0).any()
            or (np.diff(scaled_frequencies) <= 0).any()
        ):
            raise ValueError(
                "Frequencies must be finite, positive, and strictly increasing"
            )
        phase = np.outer(self._time, scaled_frequencies)
        design = np.column_stack(
            (np.ones(self._time.size), self._time, np.cos(phase), np.sin(phase))
        )
        if design.shape[1] > design.shape[0]:
            raise IllConditionedFit("More design columns than samples")
        norms = np.linalg.norm(design, axis=0)
        if (norms == 0).any():
            raise IllConditionedFit("A design column has zero norm")
        coefficients, _, rank, singular_values = np.linalg.lstsq(
            design / norms, self._positions, rcond=1e-8
        )
        if rank < design.shape[1]:
            raise IllConditionedFit("Rank-deficient or ill-conditioned harmonic design")
        coefficients /= norms[:, None]
        residual = self._positions - design @ coefficients
        return coefficients, residual, float(singular_values[0] / singular_values[-1])

    def refine_scaled(
        self, seed: FloatArray, lower: float, upper: float, *, max_evaluations: int = 80
    ) -> FloatArray:
        """Refine a fixed-size seed by minimizing the projected training residual."""
        _, initial, _ = self.project(seed)
        scale = float(np.linalg.norm(initial))
        if not seed.size or scale == 0:
            return seed

        def objective(trial: FloatArray) -> FloatArray:
            try:
                return self.project(np.sort(trial))[1].ravel() / scale
            except ValueError:
                return np.full(initial.size, 10.0)

        result = least_squares(
            objective,
            seed,
            bounds=(lower, upper),
            max_nfev=max_evaluations,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        refined = np.sort(result.x)
        return refined if np.linalg.norm(objective(refined)) < 1 else seed

    def fit(self, frequencies_rad_per_s: ArrayLike) -> FitResult:
        """Fit linear coefficients for a sorted sequence of angular frequencies."""
        frequencies = np.asarray(frequencies_rad_per_s, dtype=np.float64)
        coefficients, residual, condition = self.project(
            frequencies * self.time_scale_s
        )
        count = frequencies.size
        terms = tuple(
            Epicycle(
                float(omega),
                _vector(coefficients[2 + i]),
                _vector(coefficients[2 + count + i]),
            )
            for i, omega in enumerate(frequencies)
        )
        system = EpicycleSystem(
            _vector(coefficients[0]),
            _vector(coefficients[1] / self.time_scale_s),
            terms,
        )
        errors = np.linalg.norm(residual, axis=1)
        return FitResult(
            self.epoch_et_s,
            system,
            float(errors.max()),
            float(np.sqrt(np.mean(errors**2))),
            condition,
        )
