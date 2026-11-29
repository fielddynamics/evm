"""Lossless packed coefficients for zero-drift, integer-bin Fourier models."""

from math import isfinite, tau
from struct import Struct

from evm.domain import Epicycle, EpicycleSystem

_HEADER = Struct("<4s5d")
_TERM = Struct("<I6d")
_MAGIC = b"EVP1"


def pack_periodic(epoch_et_s: float, period_s: float, system: EpicycleSystem) -> bytes:
    """Encode coefficients with one common period and uint32 frequency bins."""
    if not isfinite(period_s) or period_s <= 0 or not isfinite(epoch_et_s):
        raise ValueError("Expected a valid epoch and positive finite period")
    if system.drift_km_per_s != (0.0, 0.0, 0.0):
        raise ValueError("Packed Fourier coefficients require zero drift")
    if not all(map(isfinite, system.offset_km)):
        raise ValueError("Offset must be finite")

    result = bytearray(_HEADER.pack(_MAGIC, epoch_et_s, period_s, *system.offset_km))
    previous = 0
    for term in system.epicycles:
        scaled = term.omega_rad_per_s * period_s / tau
        if not isfinite(scaled):
            raise ValueError("Frequency must be finite")
        index = round(scaled)
        if (
            not previous < index <= 0xFFFFFFFF
            or term.omega_rad_per_s != tau * index / period_s
        ):
            raise ValueError(
                "Frequencies must be increasing, exactly representable Fourier bins"
            )
        values = (*term.cos_km, *term.sin_km)
        if not all(map(isfinite, values)):
            raise ValueError("Coefficients must be finite")
        result.extend(_TERM.pack(index, *values))
        previous = index
    return bytes(result)


def unpack_periodic(data: bytes) -> tuple[float, float, EpicycleSystem]:
    """Recover the epoch, period, and coefficients from a packed payload."""
    if len(data) < _HEADER.size or (len(data) - _HEADER.size) % _TERM.size:
        raise ValueError("Invalid packed Fourier payload length")
    magic, epoch, period, ox, oy, oz = _HEADER.unpack_from(data)
    if (
        magic != _MAGIC
        or not all(map(isfinite, (epoch, period, ox, oy, oz)))
        or period <= 0
    ):
        raise ValueError("Invalid packed Fourier header")
    previous_index = 0
    previous_frequency = 0.0
    terms = []
    for index, ax, ay, az, bx, by, bz in _TERM.iter_unpack(
        memoryview(data)[_HEADER.size :]
    ):
        omega = tau * index / period
        if (
            index <= previous_index
            or omega <= previous_frequency
            or not all(map(isfinite, (omega, ax, ay, az, bx, by, bz)))
        ):
            raise ValueError("Invalid packed Fourier term")
        terms.append(Epicycle(omega, (ax, ay, az), (bx, by, bz)))
        previous_index, previous_frequency = index, omega
    return epoch, period, EpicycleSystem((ox, oy, oz), (0.0, 0.0, 0.0), tuple(terms))
