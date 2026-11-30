import unittest

import numpy as np

from evm.discovery.periodic import PeriodicFit
from evm.domain import Body
from evm.runtime import BodyModel, Ephemeris


class PeriodicFitTest(unittest.TestCase):
    def test_fft_shift_matches_decoded_harmonic_coordinates(self):
        start = 250
        period = 20

        def positions(epochs):
            phase = 2 * np.pi * (epochs - start) / period
            return np.column_stack(
                (3 + 2 * np.cos(phase), 5 * np.sin(phase), np.cos(2 * phase))
            )

        fit = PeriodicFit(positions, start, start + 16, spacing_s=1, padding_s=4)
        model = BodyModel(
            Body(399, "Synthetic", "body_center", 0),
            fit.epoch_et_s,
            (start, start + 16),
            fit.coefficients(2),
        )
        epochs = start + np.arange(16) + 0.37
        runtime = Ephemeris([model])
        actual = [runtime.state(399, float(epoch)).position_km for epoch in epochs]
        np.testing.assert_allclose(actual, positions(epochs), atol=1e-12)
        np.testing.assert_allclose(
            fit.intervening_positions(2, 0.37), actual, atol=1e-12
        )

    def test_accepts_an_aligned_grid_at_a_fractional_ephemeris_epoch(self):
        start = -3_155_716_758.817
        stop = float(np.nextafter(start + 16, np.inf))
        fit = PeriodicFit(
            lambda t: np.zeros((t.size, 3)), start, stop, spacing_s=1, padding_s=4
        )
        self.assertEqual(fit.period_s, 20.0)
        self.assertEqual(fit.intervening_positions(1, 0.37).shape, (16, 3))

    def test_rejects_unaligned_intervals(self):
        with self.assertRaisesRegex(ValueError, "integer multiples"):
            PeriodicFit(
                lambda t: np.zeros((t.size, 3)), 0, 15, spacing_s=2, padding_s=4
            )
