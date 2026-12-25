"""Interfaces shared by every ``torchsig.world`` module.

Conventions (fixed; every module and test relies on them)
----------------------------------------------------------
* ``t_s`` is true SI time in seconds since the scene's :class:`~torchsig.world.epoch.SimEpoch`.
* Positions/velocities are ECEF (WGS-84, rotating) metres and m/s. Directions of arrival/departure are ECEF unit
  vectors: ``aoa`` points from the RECEIVER towards where the wave comes from, ``aod`` from the TRANSMITTER along the wave.
* ``delay_s`` is indexed by RECEIVE time and includes light-time, Sagnac, troposphere and (group) ionosphere. A closing
  range has ``d(delay)/dt < 0`` and therefore a POSITIVE Doppler ``-f_c * d(phase_delay)/dt``.
* ``gain`` is the complex amplitude ratio ``sqrt(P_rx / P_tx)`` between antenna ports, EXCLUDING the propagation carrier
  phase ``exp(-j*2*pi*f_c*phase_delay)``, which only the renderer applies (exactly once).
* IQ is in volts-like units where ``mean(|iq|^2)`` is power in watts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = ["C_LIGHT_MPS", "ArrayWaveform", "BurstWaveform", "PathTrack", "PropagationEffect", "StaticTrajectory", "Trajectory", "WaveformSource"]

C_LIGHT_MPS = 299_792_458.0
_XYZ = 3
_MIN_KNOTS = 2


@runtime_checkable
class Trajectory(Protocol):
    """Anything with a position: tower, aircraft, balloon, satellite."""

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ECEF ``(position (N, 3), velocity (N, 3))`` at true times ``t_s`` ``(N,)``."""
        ...


@dataclass(frozen=True)
class StaticTrajectory:
    """Fixed point on or above the rotating Earth."""

    position_ecef_m: tuple[float, float, float]

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Constant position, zero Earth-fixed velocity."""
        n = np.atleast_1d(np.asarray(t_s, dtype=np.float64)).size
        return np.tile(np.asarray(self.position_ecef_m, dtype=np.float64), (n, 1)), np.zeros((n, _XYZ))


@runtime_checkable
class WaveformSource(Protocol):
    """Deterministic random-access complex baseband: sample ``k`` is radiated when the TX clock reads ``k / rate``.

    Reads must be reproducible in any order and chunking. Average power while transmitting should be 1 so that
    ``tx_power_w`` is meaningful. A transmission with a beginning or an end returns zeros outside it. A continuous service has
    neither and should define negative indices too: what a receiver hears at time 0 left a geostationary satellite 0.12 s
    earlier, so a source that starts at index 0 is silent until then.
    """

    sample_rate_hz: float

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples starting at absolute sample index ``start``."""
        ...


@dataclass(frozen=True)
class ArrayWaveform:
    """Finite IQ array placed at ``start_index``, optionally repeated for ever with ``period`` samples."""

    iq: np.ndarray
    sample_rate_hz: float
    start_index: int = 0
    period: int | None = None

    def __post_init__(self) -> None:
        """Validate rate and repetition."""
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if np.asarray(self.iq).ndim != 1:
            raise ValueError("iq must be one-dimensional")
        if self.period is not None and self.period < len(self.iq):
            raise ValueError("period must be at least len(iq)")

    def read(self, start: int, count: int) -> np.ndarray:
        """Random-access read with zero fill."""
        idx = np.arange(int(start) - self.start_index, int(start) - self.start_index + int(count), dtype=np.int64)
        if self.period is not None:
            idx %= self.period
        out = np.zeros(int(count), dtype=np.complex64)
        ok = (idx >= 0) & (idx < len(self.iq))
        out[ok] = np.asarray(self.iq)[idx[ok]]
        return out


@dataclass(frozen=True)
class BurstWaveform:
    """Sum of IQ bursts at integer start indices, each with its own baseband frequency offset (FHSS, TDMA, beacons).

    ``bursts`` holds ``(start_index, iq, freq_offset_hz)``. The offset is a phase-continuous mix referenced to sample 0.
    """

    bursts: tuple[tuple[int, np.ndarray, float], ...]
    sample_rate_hz: float

    def read(self, start: int, count: int) -> np.ndarray:
        """Overlap-add of every burst intersecting the window."""
        lo, hi = int(start), int(start) + int(count)
        out = np.zeros(int(count), dtype=np.complex128)
        for s0, iq, f0 in self.bursts:
            a, b = max(lo, s0), min(hi, s0 + len(iq))
            if a >= b:
                continue
            seg = np.asarray(iq[a - s0 : b - s0], dtype=np.complex128)
            if f0:
                seg = seg * np.exp(2j * np.pi * np.mod(np.arange(a, b, dtype=np.float64) * (f0 / self.sample_rate_hz), 1.0))
            out[a - lo : b - lo] += seg
        return out.astype(np.complex64)


@dataclass(frozen=True)
class PathTrack:
    """One physical propagation path of one TX->RX link, sampled at receive-time knots.

    Knots must be dense enough for cubic interpolation of ``delay_s`` (carrier-cycle accuracy) and of ``gain`` (use
    kHz-rate knots for blade flash or diffraction fringes). ``gain`` may have shape ``(K,)`` or ``(K, M)`` for ``M``
    receive-array elements; ``element_delay_s`` ``(K, M)`` adds the per-element geometric delay.
    """

    kind: str  # "los", "ground", "scatter", "diffraction", "rt", ...
    path_id: str
    t_s: np.ndarray
    delay_s: np.ndarray
    gain: np.ndarray
    phase_delay_s: np.ndarray | None = None  # carrier-phase delay; None means equal to delay_s (non-dispersive)
    element_delay_s: np.ndarray | None = None
    aoa_ecef: np.ndarray | None = None
    aod_ecef: np.ndarray | None = None
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate knot shapes and monotonic time."""
        k = np.asarray(self.t_s).size
        if k < _MIN_KNOTS or np.any(np.diff(self.t_s) <= 0.0):
            raise ValueError("PathTrack needs at least two strictly increasing receive-time knots")
        if np.shape(self.delay_s) != (k,) or np.shape(self.gain)[0] != k:
            raise ValueError(f"delay_s must be ({k},) and gain ({k},) or ({k}, M)")
        if self.phase_delay_s is not None and np.shape(self.phase_delay_s) != (k,):
            raise ValueError("phase_delay_s must match delay_s")
        if self.element_delay_s is not None and np.shape(self.element_delay_s)[0] != k:
            raise ValueError("element_delay_s must have shape (K, M)")
        for name in ("aoa_ecef", "aod_ecef"):
            v = getattr(self, name)
            if v is not None and np.shape(v) != (k, _XYZ):
                raise ValueError(f"{name} must have shape ({k}, 3)")

    @property
    def carrier_delay_s(self) -> np.ndarray:
        """Delay that sets the carrier phase."""
        return np.asarray(self.delay_s if self.phase_delay_s is None else self.phase_delay_s, dtype=np.float64)


class PropagationEffect(Protocol):
    """Medium or obstruction acting on already-solved geometric paths (atmosphere, occlusion, terrain, ...).

    Two optional attributes are read by the scene engine: ``knot_rate_hz`` (least receive-time knot rate the effect needs)
    and ``handles_earth_blockage`` (True when the effect supplies over-the-horizon loss, so the scene must not drop the path).
    """

    name: str

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: Any) -> PathTrack:
        """Return a new track; ``tx_ecef``/``rx_ecef`` are ``(K, 3)`` at emission/reception times of the knots."""
        ...
