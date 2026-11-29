import json
import unittest
from pathlib import Path

import numpy as np
import spiceypy

from evm.ephemeris import CoverageError, SPKSource

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "de442s.bsp"
START_ET = -4734072000.0
END_ET = 4735368000.0


class SPKSourceTest(unittest.TestCase):
    def test_de442s_catalogue_against_cspice(self):
        catalogue = json.loads(
            (ROOT / "config/bodies.json").read_text(encoding="utf-8")
        )
        epochs = np.concatenate(
            (
                [START_ET, END_ET, 0.0],
                np.random.default_rng(442).uniform(START_ET, END_ET, 64),
            )
        )
        spiceypy.furnsh(str(KERNEL))
        self.addCleanup(spiceypy.unload, str(KERNEL))

        with SPKSource(KERNEL) as source:
            self.assertEqual(len(source.segments), 14)
            for body in catalogue["bodies"]:
                target = body["body_id"]
                for reference in sorted({0, body["reference_id"]}):
                    with self.subTest(target=target, reference=reference):
                        source.require_coverage(target, reference, START_ET, END_ET)
                        actual = source.states(target, reference, epochs)
                        expected, _ = spiceypy.spkezr(
                            str(target), epochs, "J2000", "NONE", str(reference)
                        )
                        position_error = np.linalg.norm(
                            actual[:, :3] - expected[:, :3], axis=1
                        )
                        velocity_error = np.linalg.norm(
                            actual[:, 3:] - expected[:, 3:], axis=1
                        )
                        self.assertLess(float(position_error.max()), 0.001)
                        self.assertLess(float(velocity_error.max()), 1e-8)

    def test_bounds_and_missing_centers(self):
        with SPKSource(KERNEL) as source:
            with self.assertRaises(CoverageError):
                source.states(399, 10, [0.0, END_ET + 1])
            with self.assertRaises(CoverageError):
                source.require_coverage(399, 10, START_ET - 1, END_ET)
            with self.assertRaises(CoverageError):
                source.states(499, 10, 0.0)
            with self.assertRaises(ValueError):
                source.states(399, 10, np.nan)
            self.assertEqual(source.states(399, 10, [[0], [1]]).shape, (2, 1, 6))
            self.assertEqual(source.states(399, 10, []).shape, (0, 6))
