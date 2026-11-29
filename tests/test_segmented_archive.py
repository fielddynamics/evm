import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from evm.domain import Body, EpicycleSystem
from evm.runtime.segmented import (
    ENTRY,
    FORMAT,
    HEADER,
    SegmentedEphemeris,
    decode_segments,
)
from evm.serialization.packages import split_archive
from evm.serialization.periodic import pack_periodic

ZERO = (0.0, 0.0, 0.0)


def payload(offsets):
    file = bytearray(HEADER.pack(b"EVS1", 2, 0.0))
    for index, offset in enumerate(offsets):
        system = EpicycleSystem((offset, 0.0, 0.0), ZERO, ())
        packed = pack_periodic(float(index), 1.0, system)
        file.extend(ENTRY.pack(float(index + 1), len(packed)))
        file.extend(packed)
    return bytes(file)


class SegmentedArchiveTest(unittest.TestCase):
    def test_independent_grids_use_common_coverage(self):
        sun = decode_segments(payload((20.0, 30.0)))
        moon = ((0.5, 1.5, 0.5, EpicycleSystem((4.0, 0.0, 0.0), ZERO, ())),)
        model = SegmentedEphemeris(
            [Body(10, "Sun", "body_center", 0), Body(301, "Moon", "body_center", 10)],
            [sun, moon],
        )
        self.assertEqual(model.valid_et_s, (0.5, 1.5))
        self.assertEqual(model.state(301, 0.5).position_km, (24.0, 0.0, 0.0))
        self.assertEqual(model.state(301, 1.0).position_km, (34.0, 0.0, 0.0))
        self.assertEqual(model.state(301, 1.5).position_km, (34.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            model.state(301, 1.6)

    def test_reference_composition_boundaries_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "de442-epicycles.zip"
            targets = []
            files = {}
            for body, reference, offsets in (
                (10, 0, (20.0, 30.0)),
                (399, 10, (3.0, 5.0)),
                (301, 399, (7.0, 9.0)),
            ):
                name = f"targets/{body}.evs"
                data = files[name] = payload(offsets)
                targets.append(
                    {
                        "body_id": body,
                        "reference_id": reference,
                        "name": str(body),
                        "target_kind": "body_center",
                        "file": name,
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
            manifest = {
                "format": FORMAT,
                "frame": "J2000",
                "time_scale": "TDB",
                "valid_et_s": [0.0, 2.0],
                "targets": targets,
            }
            with ZipFile(path, "w") as archive:
                archive.writestr("manifest.json", json.dumps(manifest))
                for name, data in files.items():
                    archive.writestr(name, data)
            ephemeris = SegmentedEphemeris.from_zip(path)
            self.assertEqual(ephemeris.state(399, 0.0).position_km, (23.0, 0.0, 0.0))
            self.assertEqual(ephemeris.state(399, 1.0).position_km, (35.0, 0.0, 0.0))
            self.assertEqual(
                ephemeris.state(399, 2.0, reference_id=10).position_km, (5.0, 0.0, 0.0)
            )
            with self.assertRaises(ValueError):
                ephemeris.state(399, 2.1)
            output = Path(directory) / "packages"
            split_archive(path, output)
            index = json.loads((output / "index.json").read_text(encoding="utf-8"))
            by_target = {row["primary"]["body_id"]: row for row in index["packages"]}
            self.assertEqual(index["file_extension"], ".evm")
            for target, included in (
                (10, [10]),
                (399, [399, 10]),
                (301, [301, 399, 10]),
            ):
                row = by_target[target]
                self.assertEqual(
                    [member["body_id"] for member in row["contains"]], included
                )
                member = output / row["file"]
                self.assertEqual(member.name, f"de442-{target}-{target}.evm")
                self.assertEqual(
                    hashlib.sha256(member.read_bytes()).hexdigest(), row["sha256"]
                )
                self.assertEqual(
                    SegmentedEphemeris.from_file(member).state(target, 1.0),
                    ephemeris.state(target, 1.0),
                )
            with self.assertRaises(FileExistsError):
                split_archive(path, output)
            targets[0]["sha256"] = "0" * 64
            with ZipFile(path, "w") as archive:
                archive.writestr("manifest.json", json.dumps(manifest))
                for name, data in files.items():
                    archive.writestr(name, data)
            with self.assertRaisesRegex(ValueError, "Payload integrity"):
                SegmentedEphemeris.from_zip(path)
