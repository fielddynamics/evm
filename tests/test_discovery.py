import unittest
from pathlib import Path

import numpy as np

from evm.discovery import fit_baseline
from evm.domain import Body
from evm.ephemeris import SPKSource
from evm.optimization import FitProblem, IllConditionedFit
from evm.runtime import BodyModel, Ephemeris

KERNEL = Path(__file__).resolve().parents[1] / "de442s.bsp"


class DiscoveryTest(unittest.TestCase):
    def test_off_bin_harmonics_and_sub_bin_term(self):
        elapsed = np.linspace(-500, 500, 401)
        epochs = elapsed + 800_000_000
        frequencies = [0.0022, 0.0743]
        positions = (
            [7, 8, 9]
            + elapsed[:, None] * [0.1, 0.2, -0.3]
            + np.cos(frequencies[0] * elapsed)[:, None] * [22, 0, -9]
            + np.sin(frequencies[0] * elapsed)[:, None] * [3, -21, 2]
            + np.cos(frequencies[1] * elapsed)[:, None] * [0, 11, 35]
            + np.sin(frequencies[1] * elapsed)[:, None] * [-19, 5, 0]
        )
        fit = fit_baseline(epochs, positions, max_terms=2)
        np.testing.assert_allclose(
            [term.omega_rad_per_s for term in fit.system.epicycles],
            frequencies,
            rtol=1e-6,
        )
        self.assertLess(fit.sampled_max_km, 1e-7)

    def test_frequency_bounds_apply_during_discovery_and_refinement(self):
        epochs = np.linspace(-500, 500, 401)
        positions = np.cos(0.0743 * epochs)[:, None] * [[4, 2, 5]]
        fit = fit_baseline(
            epochs, positions, max_terms=1, frequency_bounds=(0.073, 0.075)
        )
        self.assertAlmostEqual(
            fit.system.epicycles[0].omega_rad_per_s, 0.0743, places=9
        )
        self.assertLess(fit.sampled_max_km, 1e-7)
        bounded = fit_baseline(
            epochs, positions, max_terms=2, frequency_bounds=(0.07, 0.072)
        )
        self.assertTrue(bounded.system.epicycles)
        self.assertTrue(
            all(
                0.07 <= term.omega_rad_per_s <= 0.072
                for term in bounded.system.epicycles
            )
        )

    def test_trend_only_stops_without_adding_harmonics(self):
        epochs = np.arange(32)
        positions = [1, 2, 3] + epochs[:, None] * [4, 5, 6]
        fit = fit_baseline(epochs, positions, max_terms=3)
        self.assertEqual(fit.system.epicycles, ())
        self.assertLess(fit.sampled_max_km, 1e-10)

    def test_fixed_frequency_fit_accepts_irregular_samples(self):
        epochs = np.array([0, 2, 3, 5, 8, 13, 18, 34])
        positions = np.cos(0.3 * (epochs - 17))[:, None] * [[4, 0, 5]]
        fit = FitProblem(epochs, positions).fit([0.3])
        np.testing.assert_allclose(
            fit.system.epicycles[0].cos_km, [4, 0, 5], atol=1e-12
        )
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            fit_baseline(epochs, positions, max_terms=1)

    def test_rejects_ill_conditioned_design(self):
        problem = FitProblem(np.arange(64), np.zeros((64, 3)))
        with self.assertRaises(IllConditionedFit):
            problem.fit([1e-12])
        with self.assertRaises(IllConditionedFit):
            problem.fit([0.4, 0.400000000001])

    def test_earth_arc_against_de442s_holdouts(self):
        days = 86400.0
        train = np.linspace(0, 4 * 365.25 * days, 257)
        rng = np.random.default_rng(442)
        holdout = train[:-1] + np.diff(train) * rng.uniform(0.1, 0.9, train.size - 1)
        with SPKSource(KERNEL) as source:
            positions = source.states(399, 10, train)[:, :3]
            expected = source.states(399, 10, holdout)[:, :3]

        baseline = fit_baseline(train, positions, max_terms=0)
        fit = fit_baseline(train, positions, max_terms=2)
        self.assertEqual(len(fit.system.epicycles), 2)
        self.assertLess(fit.rms_km, baseline.rms_km * 0.01)
        self.assertLess(self._holdout_error(fit, train, holdout, expected), 100_000)

    @staticmethod
    def _holdout_error(fit, train, holdout, expected):
        model = BodyModel(
            Body(399, "Earth", "body_center", 0),
            fit.epoch_et_s,
            (float(train[0]), float(train[-1])),
            fit.system,
        )
        runtime = Ephemeris([model])
        # The fixture uses ID 0 as the zero origin for the Sun-relative displacement.
        actual = np.array(
            [runtime.state(399, float(epoch)).position_km for epoch in holdout]
        )
        return float(np.linalg.norm(actual - expected, axis=1).max())
