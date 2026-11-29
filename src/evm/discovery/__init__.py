"""FFT-seeded greedy harmonic discovery on uniform training samples."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares  # type: ignore[import-untyped]

from evm.optimization import FitProblem, FitResult, FloatArray, IllConditionedFit


def _candidates(residual: FloatArray, bin_width: float, nyquist: float) -> FloatArray:
    spectrum = np.fft.rfft(residual * np.hanning(residual.shape[0])[:, None], axis=0)
    power = np.sum(np.abs(spectrum) ** 2, axis=1)
    peaks = np.flatnonzero((power[1:-1] >= power[:-2]) & (power[1:-1] >= power[2:])) + 1
    ranked = peaks[np.argsort(-power[peaks], kind="stable")[:8]]
    # Test below-bin candidates, where detrending can suppress the FFT peak.
    frequencies = np.concatenate(([0.25, 0.5, 1.0], ranked)) * bin_width
    if power[-1] > power[-2]:
        # A peak at the upper FFT edge needs a seed below Nyquist.
        frequencies = np.append(frequencies, nyquist - 0.5 * bin_width)
    return np.unique(frequencies[frequencies < nyquist])


def fit_baseline(
    et_s: ArrayLike, positions_km: ArrayLike, *, max_terms: int
) -> FitResult:
    """Fit a drift plus up to max_terms shared XYZ frequencies on a uniform grid."""
    epochs = np.asarray(et_s, dtype=np.float64)
    problem = FitProblem(epochs, positions_km)
    if type(max_terms) is not int or not 0 <= max_terms <= (epochs.size - 2) // 2:
        raise ValueError("max_terms exceeds the identifiable model size or is negative")
    spacing = (epochs[-1] - epochs[0]) / (epochs.size - 1)
    # ET timestamps can lose a few ulps when a uniform grid is added to a large epoch.
    tolerance = 4 * np.spacing(np.max(np.abs(epochs)))
    if not np.allclose(np.diff(epochs), spacing, rtol=1e-8, atol=tolerance):
        raise ValueError("FFT discovery requires uniformly spaced epochs")
    nyquist = float(np.pi * (epochs.size - 1) / 2)
    bin_width = 2 * nyquist / epochs.size
    frequencies = np.empty(0, dtype=np.float64)
    _, residual, _ = problem.project(frequencies)
    scale = max(float(np.linalg.norm(positions_km)), np.finfo(float).tiny)
    for _ in range(max_terms):
        score = float(np.linalg.norm(residual))
        if score <= 32 * np.finfo(float).eps * scale:
            break
        best_frequencies = frequencies
        best_residual = residual
        best_score = score
        for candidate in _candidates(residual, bin_width, nyquist):
            seed = np.sort(np.append(frequencies, candidate))
            if (np.diff(seed) == 0).any():
                continue
            try:
                _, candidate_residual, _ = problem.project(seed)
            except IllConditionedFit:
                continue
            candidate_score = float(np.linalg.norm(candidate_residual))
            if candidate_score < best_score:
                best_frequencies, best_residual, best_score = (
                    seed,
                    candidate_residual,
                    candidate_score,
                )
        if best_frequencies is frequencies:
            break

        # Variable projection keeps the linear XYZ coefficients optimal at each iterate.
        def objective(trial: FloatArray) -> FloatArray:
            try:
                return problem.project(np.sort(trial))[1].ravel() / score
            except ValueError:
                return np.full(residual.size, 10.0)

        refined = least_squares(
            objective,
            best_frequencies,
            bounds=(0.05 * bin_width, np.nextafter(nyquist, 0)),
            max_nfev=80,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        trial = np.sort(refined.x)
        if np.linalg.norm(objective(trial)) < best_score / score:
            frequencies = trial
            residual = problem.project(trial)[1]
        else:
            frequencies, residual = best_frequencies, best_residual
    return problem.fit(frequencies / problem.time_scale_s)
