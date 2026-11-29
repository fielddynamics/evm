"""Immutable contracts for geometric trajectories in J2000 and TDB."""

from dataclasses import dataclass
from typing import Literal

Vector3 = tuple[float, float, float]
TargetKind = Literal["body_center", "system_barycenter"]


@dataclass(frozen=True, slots=True)
class Body:
    """NAIF target and its storage reference."""

    body_id: int
    name: str
    target_kind: TargetKind
    reference_id: int


@dataclass(frozen=True, slots=True)
class Epicycle:
    """Harmonic with frequency in radians per second and axes in kilometers."""

    omega_rad_per_s: float
    cos_km: Vector3
    sin_km: Vector3


@dataclass(frozen=True, slots=True)
class EpicycleSystem:
    """Local displacement coefficients for one model epoch."""

    offset_km: Vector3
    drift_km_per_s: Vector3
    epicycles: tuple[Epicycle, ...]
