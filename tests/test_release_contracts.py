import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class ReleaseContractsTest(unittest.TestCase):
    def test_schemas_are_valid(self):
        for name in ("body", "manifest"):
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(
                    load_json(f"schemas/{name}.schema.json")
                )

    def test_catalogue_matches_planned_naif_targets(self):
        catalogue = load_json("config/bodies.json")
        bodies = catalogue["bodies"]
        self.assertEqual(catalogue["root_id"], 0)
        self.assertEqual(len(bodies), 10)
        self.assertEqual(
            {body["body_id"]: body["reference_id"] for body in bodies},
            {
                10: 0,
                199: 10,
                299: 10,
                399: 10,
                4: 10,
                5: 10,
                6: 10,
                7: 10,
                8: 10,
                301: 399,
            },
        )
        self.assertEqual(
            {
                body["body_id"]
                for body in bodies
                if body["target_kind"] == "system_barycenter"
            },
            {4, 5, 6, 7, 8},
        )

    def test_body_requires_verified_provenance(self):
        validator = Draft202012Validator(load_json("schemas/body.schema.json"))
        model = {
            "schema_version": "1.0",
            "body_id": 301,
            "name": "Moon",
            "target_kind": "body_center",
            "reference_id": 399,
            "frame": "J2000",
            "time_scale": "TDB",
            "epoch_et_s": 0,
            "valid_et_s": [0, 86400],
            "epicycle_system": {
                "offset_km": [0, 0, 0],
                "drift_km_per_s": [0, 0, 0],
                "epicycles": [],
            },
            "provenance": {
                "kernel": "de442s.bsp",
                "sha256": "a" * 64,
                "code_revision": "b" * 40,
                "config_sha256": "c" * 64,
                "seed": 0,
                "method": "synthetic test fixture",
            },
            "validation": {
                "status": "passed",
                "target_max_km": 0.4,
                "sample_counts": {"training": 1, "selection": 1, "final": 1},
                "local": {"sampled_max_km": 0, "rms_km": 0, "worst_et_s": 0},
                "resolved": [
                    {
                        "reference_id": 0,
                        "error": {"sampled_max_km": 0, "rms_km": 0, "worst_et_s": 0},
                    }
                ],
            },
        }
        validator.validate(model)
        model["provenance"]["sha256"] = None
        self.assertFalse(validator.is_valid(model))
