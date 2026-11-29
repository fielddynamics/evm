import math
import struct
import unittest

from evm.domain import Epicycle, EpicycleSystem
from evm.serialization.periodic import pack_periodic, unpack_periodic


class PackedPeriodicTest(unittest.TestCase):
    def setUp(self):
        self.epoch = -43200.0
        self.period = 946771200.0
        self.system = EpicycleSystem(
            (1.5, -2.5, 3.5),
            (0.0, 0.0, 0.0),
            (
                Epicycle(math.tau * 3 / self.period, (4, 5, 6), (-7, 8, 9)),
                Epicycle(math.tau * 65536 / self.period, (10, 11, 12), (13, 14, 15)),
            ),
        )

    def test_roundtrip_preserves_float64_frequencies_and_vectors(self):
        payload = pack_periodic(self.epoch, self.period, self.system)
        self.assertEqual(len(payload), 44 + 52 * 2)
        self.assertEqual(
            unpack_periodic(payload), (self.epoch, self.period, self.system)
        )

    def test_rejects_invalid_frequency_and_corrupt_payload(self):
        with self.assertRaisesRegex(ValueError, "Fourier bins"):
            pack_periodic(self.epoch, self.period + 1, self.system)
        payload = pack_periodic(self.epoch, self.period, self.system)
        with self.assertRaisesRegex(ValueError, "length"):
            unpack_periodic(payload[:-1])
        with self.assertRaisesRegex(ValueError, "term"):
            unpack_periodic(payload[:96] + struct.pack("<I", 3) + payload[100:])
