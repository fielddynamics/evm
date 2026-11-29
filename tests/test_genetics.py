import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evm.genetics import SearchConfig, encode_coefficients, optimize


def _samples():
    train = np.linspace(-500, 500, 161)
    selection = train[:-1] + np.diff(train) * 0.37

    def trajectory(t):
        return (
            np.cos(0.033 * t)[:, None] * [11, 0, 2]
            + np.sin(0.033 * t)[:, None] * [0, 17, 1]
            + np.cos(0.079 * t)[:, None] * [1, 9, 4]
            + np.sin(0.079 * t)[:, None] * [6, 0, 5]
        )

    return train, trajectory(train), selection, trajectory(selection)


class GeneticsTest(unittest.TestCase):
    def test_selection_and_checkpoint_resume_are_reproducible(self):
        data = _samples()
        config = SearchConfig(
            budget_km=0.01,
            min_frequency=0.01,
            max_frequency=0.13,
            max_terms=3,
            population_size=10,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            optimize(
                *data,
                config,
                generations=2,
                checkpoint=checkpoint,
                provenance="fixture",
            )
            resumed = optimize(
                *data,
                config,
                generations=4,
                checkpoint=checkpoint,
                resume=True,
                provenance="fixture",
                workers=2,
            )
            with self.assertRaisesRegex(ValueError, "Checkpoint does not match"):
                optimize(
                    *data,
                    config,
                    generations=5,
                    checkpoint=checkpoint,
                    resume=True,
                    provenance="different fixture",
                )
        full = optimize(*data, config, generations=4, provenance="fixture")
        self.assertEqual(full, resumed)
        self.assertEqual(len(full.history), 5)
        self.assertLess(full.best.score.sampled_max_km, config.budget_km)
        self.assertEqual(len(full.best.frequencies), 2)
        self.assertEqual(
            full.best.score.encoded_bytes, len(encode_coefficients(full.best.fit))
        )
        for a, b in zip(full.frontier, full.frontier[1:]):
            self.assertLess(a.score.encoded_bytes, b.score.encoded_bytes)
            self.assertGreater(a.score.sampled_max_km, b.score.sampled_max_km)

    def test_evolution_improves_infeasible_seed_population(self):
        data = _samples()
        config = SearchConfig(
            budget_km=0.001,
            min_frequency=0.01,
            max_frequency=0.06,
            max_terms=2,
            population_size=16,
        )
        fit = optimize(*data, config, generations=5)
        self.assertLess(fit.best.score.sampled_max_km, fit.history[0].sampled_max_km)

    def test_rejects_overlap_and_nyquist_aliases(self):
        train, xyz, selection, selection_xyz = _samples()
        config = SearchConfig(0.01, 0.01, 0.13, 2)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            optimize(train, xyz, train, xyz, config, generations=0)
        alias = SearchConfig(0.01, 0.01, math.pi / 6, 2)
        with self.assertRaisesRegex(ValueError, "frequency bounds"):
            optimize(train, xyz, selection, selection_xyz, alias, generations=0)
