"""Rational native tick clock, half-open intervals, phase accumulator, and stable seed derivation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

__all__ = ["PhaseAccumulator", "SessionClock", "TickInterval", "derive_seed"]

RoundingMode = str


def derive_seed(session_seed: int, domain: str, entity_id: str, index: int = 0) -> int:
    """Derive a deterministic 63-bit sub-seed from stable session/domain/entity/index identifiers."""
    payload = f"{int(session_seed)}|{domain}|{entity_id}|{int(index)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") & ((1 << 63) - 1)


@dataclass(frozen=True)
class TickInterval:
    """Half-open native integer tick interval ``[start, stop)``."""

    start: int
    stop: int

    def __post_init__(self) -> None:
        """Validate half-open interval bounds."""
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("TickInterval.start must be int")
        if isinstance(self.stop, bool) or not isinstance(self.stop, int):
            raise TypeError("TickInterval.stop must be int")
        if self.stop < self.start:
            raise ValueError(f"Half-open interval requires stop >= start; got [{self.start}, {self.stop})")

    @property
    def length(self) -> int:
        """Number of native ticks in ``[start, stop)``."""
        return self.stop - self.start

    @property
    def is_empty(self) -> bool:
        """Return True if interval contains zero ticks."""
        return self.stop == self.start

    def overlaps(self, other: TickInterval) -> bool:
        """Return True if two half-open intervals share at least one tick."""
        return max(self.start, other.start) < min(self.stop, other.stop)

    def intersect(self, other: TickInterval) -> TickInterval:
        """Return the half-open intersection, or an empty interval ``[start, start)`` if disjoint."""
        lo = max(self.start, other.start)
        hi = min(self.stop, other.stop)
        return TickInterval(lo, max(lo, hi))


class SessionClock:
    """Exact rational session clock anchoring every stream sample to an integer tick grid."""

    def __init__(self, tick_rate_hz: int | Fraction = 1_000_000_000) -> None:
        rate = Fraction(tick_rate_hz)
        if rate <= 0:
            raise ValueError(f"tick_rate_hz must be positive, got {tick_rate_hz}")
        self.tick_rate_hz: Fraction = rate

    def rate_fraction(self, sample_rate_hz: float | Fraction) -> Fraction:
        """Convert a sample rate into an exact rational :class:`fractions.Fraction`."""
        rate = sample_rate_hz if isinstance(sample_rate_hz, Fraction) else Fraction(str(sample_rate_hz))
        if rate <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        return rate

    def samples_per_tick(self, sample_rate_hz: float | Fraction) -> Fraction:
        """Exact sample-to-tick ratio."""
        return self.rate_fraction(sample_rate_hz) / self.tick_rate_hz

    def samples_to_ticks(self, sample_index: int, sample_rate_hz: float | Fraction, *, rounding: RoundingMode = "floor") -> int:
        """Map an integer sample offset at ``sample_rate_hz`` to an integer session tick using one rule."""
        ratio = self.tick_rate_hz / self.rate_fraction(sample_rate_hz)
        exact = Fraction(int(sample_index)) * ratio
        if rounding == "floor":
            return int(exact // 1)
        if rounding == "round":
            return round(exact)
        if rounding == "ceil":
            return -int((-exact) // 1)
        raise ValueError(f"Unsupported rounding mode: {rounding!r}")

    def ticks_to_samples(self, tick_index: int, sample_rate_hz: float | Fraction, *, rounding: RoundingMode = "floor") -> int:
        """Map a session tick to an integer sample offset at ``sample_rate_hz``."""
        exact = Fraction(int(tick_index)) * self.samples_per_tick(sample_rate_hz)
        if rounding == "floor":
            return int(exact // 1)
        if rounding == "round":
            return round(exact)
        if rounding == "ceil":
            return -int((-exact) // 1)
        raise ValueError(f"Unsupported rounding mode: {rounding!r}")

    def sample_interval_to_ticks(self, start_sample: int, num_samples: int, sample_rate_hz: float | Fraction) -> TickInterval:
        """Map half-open ``[start_sample, start_sample + num_samples)`` to a half-open :class:`TickInterval`."""
        if num_samples < 0:
            raise ValueError("num_samples must be >= 0")
        t0 = self.samples_to_ticks(start_sample, sample_rate_hz, rounding="floor")
        t1 = self.samples_to_ticks(start_sample + num_samples, sample_rate_hz, rounding="floor")
        return TickInterval(t0, max(t0, t1))

    @staticmethod
    def sample_times_s(start_sample: int, num_samples: int, sample_rate_hz: float) -> np.ndarray:
        """Return ``float64`` absolute sample timestamps in seconds for ``[start_sample, start_sample + num_samples)``."""
        idx = np.arange(start_sample, start_sample + num_samples, dtype=np.float64)
        return idx / float(sample_rate_hz)


class PhaseAccumulator:
    """Float64 cycles-mod-1 NCO/carrier phase accumulator immune to float32 drift."""

    def __init__(self, cycles_mod_1: float = 0.0) -> None:
        self.cycles_mod_1 = float(cycles_mod_1 % 1.0)

    def advance_radians(self, num_samples: int, freq_hz: float, sample_rate_hz: float) -> np.ndarray:
        """Advance by ``num_samples`` at instantaneous ``freq_hz`` and return ``float64`` phases in radians."""
        if num_samples < 0:
            raise ValueError("num_samples must be >= 0")
        if num_samples == 0:
            return np.empty(0, dtype=np.float64)
        if sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        step_cycles = float(freq_hz) / float(sample_rate_hz)
        n = np.arange(num_samples, dtype=np.float64)
        cycles = np.mod(self.cycles_mod_1 + n * step_cycles, 1.0)
        self.cycles_mod_1 = float(np.mod(self.cycles_mod_1 + float(num_samples) * step_cycles, 1.0))
        return (2.0 * np.pi) * cycles

    def advance_complex(
        self,
        num_samples: int,
        freq_hz: float,
        sample_rate_hz: float,
        *,
        dtype: Any = np.complex128,
    ) -> np.ndarray:
        """Advance and return complex phasors ``exp(j * phi)``."""
        phi = self.advance_radians(num_samples, freq_hz, sample_rate_hz)
        out = np.exp(1j * phi)
        return out.astype(dtype, copy=False)

    def snapshot(self) -> dict[str, float]:
        """Serialize internal phase state for checkpointing."""
        return {"cycles_mod_1": float(self.cycles_mod_1)}

    def restore(self, state: dict[str, float]) -> None:
        """Restore phase state from checkpoint."""
        self.cycles_mod_1 = float(state["cycles_mod_1"]) % 1.0
