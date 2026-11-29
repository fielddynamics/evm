"""Read and evaluate versioned EVM coefficient archives without a source kernel."""

import json
from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from pathlib import Path
from struct import Struct
from zipfile import ZipFile

from evm.domain import Body, EpicycleSystem
from evm.runtime import BodyModel, Ephemeris, State
from evm.serialization.periodic import unpack_periodic

HEADER = Struct("<4sId")
ENTRY = Struct("<dI")
FORMAT = "evm-segmented-v1"
FILE_EXTENSION = ".evm"
Piece = tuple[float, float, float, EpicycleSystem]


def decode_segments(payload: bytes) -> tuple[Piece, ...]:
    """Decode and validate the intervals and coefficients in one body's bundle."""
    if len(payload) < HEADER.size:
        raise ValueError("Incomplete segmented Fourier header")
    magic, count, start = HEADER.unpack_from(payload)
    if magic != b"EVS1" or not count or not isfinite(start):
        raise ValueError("Invalid segmented Fourier header")
    offset = HEADER.size
    pieces = []
    for _ in range(count):
        if offset + ENTRY.size > len(payload):
            raise ValueError("Incomplete Fourier segment index")
        stop, size = ENTRY.unpack_from(payload, offset)
        offset += ENTRY.size
        if not isfinite(stop) or not start < stop or offset + size > len(payload):
            raise ValueError("Invalid Fourier segment interval or length")
        epoch, _, system = unpack_periodic(payload[offset : offset + size])
        pieces.append((start, stop, epoch, system))
        start = stop
        offset += size
    if offset != len(payload):
        raise ValueError("Unexpected bytes after the final segment")
    return tuple(pieces)


class SegmentedEphemeris:
    """Evaluate packed segment grids and resolve the archive’s reference graph."""

    def __init__(self, bodies: list[Body], segments: list[tuple[Piece, ...]]) -> None:
        if (
            not bodies
            or len(bodies) != len(segments)
            or any(not pieces for pieces in segments)
        ):
            raise ValueError("Expected one nonempty segment bundle per body")
        self._start = max(pieces[0][0] for pieces in segments)
        self._stop = min(pieces[-1][1] for pieces in segments)
        if self._start > self._stop:
            raise ValueError("Archive bodies have no common coverage")
        self._stops = tuple(tuple(piece[1] for piece in pieces) for pieces in segments)
        self._bodies = tuple(bodies)
        self._segments = tuple(segments)

        @lru_cache(maxsize=8)
        def graph(indices: tuple[int, ...]) -> Ephemeris:
            models = []
            for body, pieces, index in zip(
                self._bodies, self._segments, indices, strict=True
            ):
                start, stop, epoch, system = pieces[index]
                models.append(BodyModel(body, epoch, (start, stop), system))
            return Ephemeris(models)

        self._graph = graph
        self._graph(self._indices(self._start))

    @property
    def valid_et_s(self) -> tuple[float, float]:
        return self._start, self._stop

    def _indices(self, et_s: float) -> tuple[int, ...]:
        return tuple(
            min(bisect_right(stops, et_s), len(stops) - 1) for stops in self._stops
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "SegmentedEphemeris":
        """Open an EVM package and verify the manifest and payload hashes."""
        bodies = []
        segments = []
        with ZipFile(path) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            if (
                manifest.get("format") != FORMAT
                or manifest.get("frame") != "J2000"
                or manifest.get("time_scale") != "TDB"
            ):
                raise ValueError("Unsupported segmented ephemeris manifest")
            for row in manifest["targets"]:
                payload = bundle.read(row["file"])
                if (
                    len(payload) != row["bytes"]
                    or sha256(payload).hexdigest() != row["sha256"]
                ):
                    raise ValueError(
                        f"Payload integrity check failed for NAIF {row['body_id']}"
                    )
                bodies.append(
                    Body(
                        row["body_id"],
                        row["name"],
                        row["target_kind"],
                        row["reference_id"],
                    )
                )
                segments.append(decode_segments(payload))
        ephemeris = cls(bodies, segments)
        if list(ephemeris.valid_et_s) != manifest["valid_et_s"]:
            raise ValueError("Manifest coverage differs from the packed segment grid")
        return ephemeris

    @classmethod
    def from_zip(cls, path: str | Path) -> "SegmentedEphemeris":
        """Open a ZIP-container package, including legacy .zip archives."""
        return cls.from_file(path)

    def state(self, target_id: int, et_s: float, *, reference_id: int = 0) -> State:
        start, stop = self.valid_et_s
        if not isfinite(et_s) or not start <= et_s <= stop:
            raise ValueError(f"ET {et_s} outside archive coverage [{start}, {stop}]")
        return self._graph(self._indices(et_s)).state(
            target_id, et_s, reference_id=reference_id
        )
