"""FFT fitting with a smooth periodic continuation outside the model interval."""

from collections.abc import Callable

import numpy as np
from scipy.special import betainc  # type: ignore[import-untyped]

from evm.domain import Epicycle, EpicycleSystem
from evm.optimization import FloatArray


class PeriodicFit:
    """Fit a shared XYZ Fourier basis on an aligned, regular ET grid."""

    def __init__(
        self,
        positions: Callable[[FloatArray], FloatArray],
        start_et_s: float,
        stop_et_s: float,
        *,
        spacing_s: float,
        padding_s: float,
        order: int = 8,
    ) -> None:
        duration = stop_et_s - start_et_s
        if not (
            np.isfinite([start_et_s, stop_et_s, duration, padding_s, spacing_s]).all()
            and min(duration, padding_s, spacing_s) > 0
            and type(order) is int
            and order >= 1
        ):
            raise ValueError(
                "Expected a finite positive interval, step, padding and order"
            )
        intervals = round(duration / spacing_s)
        padding = round(padding_s / spacing_s)
        tolerance = 4 * max(
            abs(float(np.spacing(start_et_s))), abs(float(np.spacing(stop_et_s)))
        )
        if (
            intervals < 1
            or padding < 1
            or (
                abs(intervals * spacing_s - duration) > tolerance
                or padding * spacing_s != padding_s
            )
        ):
            raise ValueError(
                "Interval and padding must be integer multiples of the sample step"
            )
        duration = intervals * spacing_s
        self.epoch_et_s = start_et_s
        self._intervals = intervals
        self._count = intervals + padding
        self._period_s = self._count * spacing_s
        axis = np.arange(self._count, dtype=np.float64) * spacing_s
        sampled = np.array(positions(start_et_s + axis), dtype=np.float64)
        trailing = axis[intervals:]
        wrapped = np.asarray(
            positions(start_et_s + trailing - self._period_s), dtype=np.float64
        )
        if sampled.shape != (self._count, 3) or wrapped.shape != (padding, 3):
            raise ValueError("Position callback must return an (n, 3) array")
        if not np.isfinite(sampled).all() or not np.isfinite(wrapped).all():
            raise ValueError("Sampled positions must be finite")

        # Both continuations come from the source. The blend transitions
        # from the end of the fitted arc to the beginning of its next copy.
        blend = betainc(order, order, (trailing - duration) / padding_s)[:, None]
        sampled[intervals:] = (1 - blend) * sampled[intervals:] + blend * wrapped
        self._spectrum = np.fft.rfft(sampled, axis=0)
        eligible = self._spectrum[1 : (self._count - 1) // 2 + 1]
        self._ranked = np.argsort(-np.linalg.norm(eligible, axis=1), kind="stable") + 1

    @property
    def period_s(self) -> float:
        """Period of the shared Fourier grid in seconds."""
        return self._period_s

    def _bins(self, terms: int) -> np.ndarray[tuple[int], np.dtype[np.intp]]:
        if type(terms) is not int or not 0 <= terms <= self._ranked.size:
            raise ValueError("Term count must fit below Nyquist")
        return np.sort(self._ranked[:terms])

    def coefficients(self, terms: int) -> EpicycleSystem:
        """Return the strongest shared XYZ terms in increasing frequency order."""
        offset = self._spectrum[0].real / self._count
        epicycles = []
        for index in self._bins(terms):
            coefficient = 2 * self._spectrum[index] / self._count
            a, b, c = map(float, coefficient.real)
            x, y, z = map(float, -coefficient.imag)
            omega = float(2 * np.pi * index / self._period_s)
            epicycles.append(Epicycle(omega, (a, b, c), (x, y, z)))
        return EpicycleSystem(
            (float(offset[0]), float(offset[1]), float(offset[2])),
            (0.0, 0.0, 0.0),
            tuple(epicycles),
        )

    def intervening_positions(self, terms: int, fraction: float) -> FloatArray:
        """Evaluate the fit a fraction of a sample step after every training epoch."""
        if not 0 < fraction < 1:
            raise ValueError("The fractional step must lie between zero and one")
        bins = self._bins(terms)
        spectrum = np.zeros_like(self._spectrum)
        spectrum[0] = self._spectrum[0]
        phase_shift = np.exp(2j * np.pi * fraction * bins / self._count)
        spectrum[bins] = self._spectrum[bins] * phase_shift[:, None]
        return np.fft.irfft(spectrum, n=self._count, axis=0)[: self._intervals]
