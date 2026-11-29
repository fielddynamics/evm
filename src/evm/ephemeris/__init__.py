"""Read geometric J2000 states from a single SPK kernel."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, cast

import numpy as np
from jplephem.spk import SPK  # type: ignore[import-untyped]
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
J2000_JD = 2451545.0
SECONDS_PER_DAY = 86400.0


class CoverageError(ValueError):
    """The selected kernel cannot supply a path at a requested epoch."""


class _Segment(Protocol):
    center: int
    target: int
    frame: int
    data_type: int
    start_second: float
    end_second: float

    def compute_and_differentiate(
        self, jd: float, jd_offset: FloatArray
    ) -> tuple[FloatArray, FloatArray]: ...


class _Kernel(Protocol):
    segments: list[_Segment]

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SegmentInfo:
    center: int
    target: int
    frame: int
    data_type: int
    start_et_s: float
    end_et_s: float


class SPKSource:
    """Context-managed jplephem adapter for J2000 type 2 and type 3 segments."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._kernel = cast(_Kernel, SPK.open(str(self.path)))
        self._closed = False
        self._by_target: dict[int, list[int]] = defaultdict(list)
        self.segments = tuple(
            SegmentInfo(
                s.center, s.target, s.frame, s.data_type, s.start_second, s.end_second
            )
            for s in self._kernel.segments
        )
        for index in reversed(range(len(self.segments))):
            self._by_target[self.segments[index].target].append(index)
        self._boundaries = np.array(
            sorted(
                {epoch for s in self.segments for epoch in (s.start_et_s, s.end_et_s)}
            )
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._kernel.close()
            self._closed = True

    def sha256(self) -> str:
        with self.path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    def _ancestry(self, body: int, epoch: float) -> Iterator[tuple[int, int]]:
        seen = {body}
        while body != 0:
            for index in self._by_target.get(body, ()):
                segment = self.segments[index]
                if segment.start_et_s <= epoch <= segment.end_et_s:
                    if segment.center in seen:
                        raise CoverageError(f"Cyclic SPK chain at NAIF ID {body}")
                    yield segment.center, index
                    body = segment.center
                    seen.add(body)
                    break
            else:
                return

    def _path(
        self, target: int, reference: int, epoch: float
    ) -> tuple[list[int], list[int]]:
        if target == reference:
            return [], []
        target_nodes = {target: 0}
        target_path = []
        for node, index in self._ancestry(target, epoch):
            target_path.append(index)
            target_nodes[node] = len(target_path)
            if node == reference:
                break
        reference_path = []
        node = reference
        ancestry = self._ancestry(reference, epoch)
        while node not in target_nodes:
            next_leg = next(ancestry, None)
            if next_leg is None:
                raise CoverageError(
                    f"No SPK path for {target} relative to {reference} at ET {epoch}"
                )
            node, index = next_leg
            reference_path.append(index)
        target_path = target_path[: target_nodes[node]]
        for index in (*target_path, *reference_path):
            segment = self.segments[index]
            if segment.frame != 1 or segment.data_type not in (2, 3):
                raise CoverageError(f"Unsupported SPK segment {segment} at ET {epoch}")
        return target_path, reference_path

    def require_coverage(
        self, target: int, reference: int, start_et_s: float, end_et_s: float
    ) -> None:
        """Raise if any part of the inclusive interval lacks a supported path."""
        if not np.isfinite([start_et_s, end_et_s]).all() or start_et_s > end_et_s:
            raise ValueError("Coverage requires an ordered, finite ET interval")
        inside = self._boundaries[
            (self._boundaries > start_et_s) & (self._boundaries < end_et_s)
        ]
        edges = np.concatenate(([start_et_s], inside, [end_et_s]))
        for epoch in np.concatenate((edges, edges[:-1] / 2 + edges[1:] / 2)):
            self._path(target, reference, float(epoch))

    def states(self, target: int, reference: int, et_s: ArrayLike) -> FloatArray:
        """Return (..., 6) arrays with XYZ in km and velocity in km/s."""
        if self._closed:
            raise ValueError("SPK source is closed")
        epochs = np.asarray(et_s, dtype=np.float64)
        flat = epochs.ravel()
        if not np.isfinite(flat).all():
            raise ValueError("ET epochs must be finite")
        states = np.zeros((flat.size, 6), dtype=np.float64)

        # Segment selection can change at a boundary and on either side.
        regions = np.searchsorted(
            self._boundaries, flat, side="left"
        ) + np.searchsorted(self._boundaries, flat, side="right")
        for region in np.unique(regions):
            rows = np.flatnonzero(regions == region)
            batch = flat[rows]
            target_path, reference_path = self._path(target, reference, float(batch[0]))
            for sign, path in ((1, target_path), (-1, reference_path)):
                for index in path:
                    segment = self._kernel.segments[index]
                    components, rates = segment.compute_and_differentiate(
                        J2000_JD, batch / SECONDS_PER_DAY
                    )
                    states[rows, :3] += sign * components[:3].T
                    velocity = (
                        rates / SECONDS_PER_DAY
                        if segment.data_type == 2
                        else components[3:]
                    )
                    states[rows, 3:] += sign * velocity.T
        return states.reshape((*epochs.shape, 6))
