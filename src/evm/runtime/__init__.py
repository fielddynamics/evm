"""Evaluate version 1.0 epicycle models using only the standard library."""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

from evm.domain import Body, Epicycle, EpicycleSystem, TargetKind, Vector3

_ROOT_ID = 0


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _array(value: object, label: str, length: int | None = None) -> list[object]:
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError(f"Invalid array for {label}")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            result = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(result):
                return result
    raise ValueError(f"{label} must be a finite number")


def _id(value: object, minimum: int, label: str) -> int:
    if type(value) is int and value >= minimum:
        return value
    raise ValueError(f"{label} must be an integer >= {minimum}")


def _vector(value: object, label: str) -> Vector3:
    x, y, z = _array(value, label, 3)
    return _number(x, label), _number(y, label), _number(z, label)


def _decode_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


@dataclass(frozen=True, slots=True)
class State:
    """Geometric Cartesian state in J2000, with time derivatives in TDB."""

    position_km: Vector3
    velocity_km_per_s: Vector3
    acceleration_km_per_s2: Vector3


@dataclass(frozen=True, slots=True)
class BodyModel:
    """Decoded coefficients and validity interval for one body."""

    body: Body
    epoch_et_s: float
    valid_et_s: tuple[float, float]
    system: EpicycleSystem

    @classmethod
    def from_json(cls, data: str | bytes) -> Self:
        """Read the fields required for evaluation from a version 1.0 document."""
        raw = json.loads(
            data, object_pairs_hook=_decode_object, parse_constant=_reject_constant
        )
        document = _object(raw, "body model")
        for field, expected in (
            ("schema_version", "1.0"),
            ("frame", "J2000"),
            ("time_scale", "TDB"),
        ):
            if document.get(field) != expected:
                raise ValueError(f"Expected {field}={expected!r}")

        body_id = _id(document.get("body_id"), 1, "body_id")
        reference_id = _id(document.get("reference_id"), 0, "reference_id")
        name = document.get("name")
        kind = document.get("target_kind")
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a nonempty string")
        if kind != "body_center" and kind != "system_barycenter":
            raise ValueError("Unknown target_kind")
        body = Body(body_id, name, cast(TargetKind, kind), reference_id)

        epoch = _number(document.get("epoch_et_s"), "epoch_et_s")
        raw_start, raw_end = _array(document.get("valid_et_s"), "valid_et_s", 2)
        start = _number(raw_start, "valid_et_s start")
        end = _number(raw_end, "valid_et_s end")
        if start > end:
            raise ValueError("valid_et_s must be ordered")

        system = _object(document.get("epicycle_system"), "epicycle_system")
        terms = []
        previous = 0.0
        for raw_term in _array(system.get("epicycles"), "epicycles"):
            term = _object(raw_term, "epicycle")
            omega = _number(term.get("omega_rad_per_s"), "omega_rad_per_s")
            if omega <= previous:
                raise ValueError(
                    "Epicycle frequencies must be positive and strictly increasing"
                )
            terms.append(
                Epicycle(
                    omega,
                    _vector(term.get("cos_km"), "cos_km"),
                    _vector(term.get("sin_km"), "sin_km"),
                )
            )
            previous = omega
        return cls(
            body,
            epoch,
            (start, end),
            EpicycleSystem(
                _vector(system.get("offset_km"), "offset_km"),
                _vector(system.get("drift_km_per_s"), "drift_km_per_s"),
                tuple(terms),
            ),
        )

    def _evaluate(self, et_s: float) -> State:
        tau = et_s - self.epoch_et_s
        if not math.isfinite(tau):
            raise ValueError("Elapsed time exceeds the finite float64 range")
        system = self.system
        positions = [
            [offset, drift * tau]
            for offset, drift in zip(
                system.offset_km, system.drift_km_per_s, strict=True
            )
        ]
        velocities = [[drift] for drift in system.drift_km_per_s]
        accelerations: list[list[float]] = [[], [], []]
        for term in system.epicycles:
            omega = term.omega_rad_per_s
            phase = omega * tau
            if not math.isfinite(phase):
                raise ValueError("Epicycle phase exceeds the finite float64 range")
            # libm reduces the argument internally, including for large phases.
            cosine, sine = math.cos(phase), math.sin(phase)
            for axis, (a, b) in enumerate(zip(term.cos_km, term.sin_km, strict=True)):
                position = a * cosine + b * sine
                positions[axis].append(position)
                velocities[axis].append(omega * (b * cosine - a * sine))
                accelerations[axis].append(-omega * (omega * position))
        return State(
            _sum_axes(positions), _sum_axes(velocities), _sum_axes(accelerations)
        )


def _sum_axes(axes: list[list[float]]) -> Vector3:
    try:
        x, y, z = (math.fsum(values) for values in axes)
    except (OverflowError, ValueError) as exc:
        raise ValueError("State exceeds the finite float64 range") from exc
    if not all(map(math.isfinite, (x, y, z))):
        raise ValueError("State exceeds the finite float64 range")
    return x, y, z


class Ephemeris:
    """Resolve a set of body models to the implicit zero root, NAIF ID 0."""

    def __init__(self, models: Iterable[BodyModel]) -> None:
        by_id: dict[int, BodyModel] = {}
        for model in models:
            body_id = model.body.body_id
            if body_id <= _ROOT_ID or body_id in by_id:
                raise ValueError(f"Reserved or duplicate body ID {body_id}")
            by_id[body_id] = model

        self._chains: dict[int, tuple[BodyModel, ...]] = {_ROOT_ID: ()}
        for body_id in by_id:
            path: dict[int, BodyModel] = {}
            current = body_id
            while current not in self._chains:
                if current in path:
                    raise ValueError(f"Reference cycle at body ID {current}")
                parent = by_id.get(current)
                if parent is None:
                    raise ValueError(f"Missing reference body ID {current}")
                path[current] = parent
                current = parent.body.reference_id
            chain = self._chains[current]
            for current, model in reversed(path.items()):
                chain = (model, *chain)
                self._chains[current] = chain

    @classmethod
    def from_files(cls, paths: Iterable[str | Path]) -> Self:
        """Load body JSON files into one reference graph."""
        return cls(BodyModel.from_json(Path(path).read_bytes()) for path in paths)

    def state(self, target_id: int, et_s: float, *, reference_id: int = 0) -> State:
        """Evaluate target relative to reference within both chains' coverage."""
        epoch = _number(et_s, "et_s")
        target_id = _id(target_id, 0, "target_id")
        reference_id = _id(reference_id, 0, "reference_id")
        try:
            target = self._chains[target_id]
            reference = self._chains[reference_id]
        except KeyError as exc:
            raise ValueError(f"Unknown body ID {exc.args[0]}") from exc
        for chain in (target, reference):
            for model in chain:
                start, end = model.valid_et_s
                if not start <= epoch <= end:
                    raise ValueError(
                        f"ET {epoch} out of range for body ID {model.body.body_id}"
                    )

        # Shared ancestors contribute identically to both states and cancel.
        target_count, reference_count = len(target), len(reference)
        while (
            target_count
            and reference_count
            and target[target_count - 1] is reference[reference_count - 1]
        ):
            target_count -= 1
            reference_count -= 1
        position: list[list[float]] = [[], [], []]
        velocity: list[list[float]] = [[], [], []]
        acceleration: list[list[float]] = [[], [], []]
        for sign, chain in (
            (1, target[:target_count]),
            (-1, reference[:reference_count]),
        ):
            for model in chain:
                local = model._evaluate(epoch)
                for axes, vector in (
                    (position, local.position_km),
                    (velocity, local.velocity_km_per_s),
                    (acceleration, local.acceleration_km_per_s2),
                ):
                    for values, component in zip(axes, vector, strict=True):
                        values.append(sign * component)
        return State(_sum_axes(position), _sum_axes(velocity), _sum_axes(acceleration))
