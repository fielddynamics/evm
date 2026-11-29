import json
import math
import tempfile
import unittest
from pathlib import Path

from evm.runtime import BodyModel, Ephemeris, State

ZERO = (0.0, 0.0, 0.0)


def document(body_id=10, reference_id=0, *, offset=ZERO, drift=ZERO, terms=()):
    return {
        "schema_version": "1.0",
        "body_id": body_id,
        "name": f"Synthetic {body_id}",
        "target_kind": "body_center",
        "reference_id": reference_id,
        "frame": "J2000",
        "time_scale": "TDB",
        "epoch_et_s": 100,
        "valid_et_s": [90, 120],
        "epicycle_system": {
            "offset_km": list(offset),
            "drift_km_per_s": list(drift),
            "epicycles": [
                {"omega_rad_per_s": w, "cos_km": list(a), "sin_km": list(b)}
                for w, a, b in terms
            ],
        },
    }


def decode(*args, **kwargs):
    return BodyModel.from_json(json.dumps(document(*args, **kwargs)))


class RuntimeTest(unittest.TestCase):
    def assertStateClose(self, state, expected):
        for actual, target in zip(
            (state.position_km, state.velocity_km_per_s, state.acceleration_km_per_s2),
            expected,
            strict=True,
        ):
            for actual_value, expected_value in zip(actual, target, strict=True):
                self.assertAlmostEqual(actual_value, expected_value, places=12)

    def test_circle_at_quarter_period(self):
        model = decode(terms=[(2, (3, 0, 0), (0, 3, 0))])
        result = Ephemeris([model]).state(10, 100 + math.pi / 4)
        self.assertStateClose(result, ((0, 3, 0), (-6, 0, 0), (0, -12, 0)))

    def test_inclined_multiple_frequencies_with_drift(self):
        model = decode(
            offset=(8, 9, 10),
            drift=(2, 3, 5),
            terms=[(1, (1, 0, 1), (0, 2, 0)), (2, (3, 0, 1), (0, 1, 2))],
        )
        dt = math.pi / 2
        result = Ephemeris([model]).state(10, 100 + dt)
        self.assertStateClose(
            result, ((5 + 2 * dt, 11 + 3 * dt, 9 + 5 * dt), (1, 1, 0), (12, -2, 4))
        )

    def test_large_phase_argument_reduction(self):
        data = document(terms=[(1, (1, 0, 0), (0, 1, 0))])
        data["epoch_et_s"] = 0
        data["valid_et_s"] = [0, 1e20]
        model = BodyModel.from_json(json.dumps(data))
        result = Ephemeris([model]).state(10, 1e20)
        self.assertStateClose(
            result,
            (
                (0.7639704044417283, -0.6452512852657808, 0),
                (0.6452512852657808, 0.7639704044417283, 0),
                (-0.7639704044417283, 0.6452512852657808, 0),
            ),
        )

    def test_relative_graph_and_file_loading(self):
        values = [
            document(301, 399, offset=(1, 2, 3)),
            document(299, 10, offset=(3, 0, 0)),
            document(399, 10, offset=(4, 0, 0)),
            document(10, offset=(1e25, 0, 0)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for value in values:
                path = Path(directory) / f"{value['body_id']}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
                paths.append(path)
            ephemeris = Ephemeris.from_files(paths)
        self.assertEqual(
            ephemeris.state(301, 90, reference_id=399).position_km, (1, 2, 3)
        )
        self.assertEqual(
            ephemeris.state(301, 120, reference_id=299).position_km, (2, 2, 3)
        )
        self.assertEqual(
            ephemeris.state(299, 100, reference_id=301).position_km, (-2, -2, -3)
        )
        self.assertEqual(ephemeris.state(301, 100).position_km, (1e25, 2, 3))
        self.assertEqual(ephemeris.state(0, 100), State(ZERO, ZERO, ZERO))

    def test_out_of_range_ancestor(self):
        ancestor = document()
        ancestor["valid_et_s"] = [100, 110]
        graph = Ephemeris([BodyModel.from_json(json.dumps(ancestor)), decode(399, 10)])
        with self.assertRaisesRegex(ValueError, "out of range for body ID 10"):
            graph.state(399, 95, reference_id=10)
        with self.assertRaisesRegex(ValueError, "Unknown body"):
            graph.state(301, 100)
        with self.assertRaisesRegex(ValueError, "finite"):
            graph.state(399, math.inf)

    def test_invalid_graphs(self):
        for models, message in (
            ([decode(399, 10)], "Missing reference"),
            ([decode(10, 399), decode(399, 10)], "Reference cycle"),
            ([decode(), decode()], "duplicate body"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                Ephemeris(models)

    def test_invalid_body_documents(self):
        for field, value in (
            ("frame", "ECLIPJ2000"),
            ("time_scale", "UTC"),
            ("schema_version", "2.0"),
            ("valid_et_s", [120, 90]),
            ("epoch_et_s", True),
            ("epoch_et_s", float("nan")),
            ("body_id", 0),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                BodyModel.from_json(json.dumps(document() | {field: value}))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            decode(terms=[(2, ZERO, ZERO), (1, ZERO, ZERO)])
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            BodyModel.from_json('{"body_id":10,"body_id":11}')
