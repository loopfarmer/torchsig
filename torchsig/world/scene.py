"""World scene: solves every transmitter-receiver link, renders receiver IQ and reports truth from the same tracks.

Pipeline per link: light-time geometry, antenna gains and Earth blockage, optional ground reflection, propagation effects,
scatter models, then :func:`torchsig.world.renderer.render_path` for each receiver channel, thermal noise and an optional
:class:`~torchsig.receivers.chain.ReceiverChain`. Conventions are those of :mod:`torchsig.world.contracts`.

Optional attributes a scene looks for on an effect (all default to off):

* ``knot_rate_hz``: least knot rate the effect needs (diffraction fringes, scintillation).
* ``wideband_tracks``: method that splits a path into a tapped delay line, used if the scene is ``wideband``.
* ``handles_earth_blockage``: true if the effect supplies its own over-the-horizon loss (ducting, diffraction). The direct
  path is then kept beyond the horizon and carries ``info["earth_blocked"]``, unless the straight ray runs more than 50 km
  below the surface (terminals about 1600 km apart), where it is dropped as usual.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import thermal_noise_power_watts
from torchsig.sessions.clock import derive_seed
from torchsig.sessions.resampler import StatefulRationalResampler
from torchsig.world.antennas import Antenna, ArrayGeometry, FixedAttitude, Isotropic, body_az_el, gain_dbi
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, PropagationEffect, StaticTrajectory, Trajectory, WaveformSource
from torchsig.world.frames import WGS84_A_M, WGS84_B_M, az_el_from_enu, ecef_to_lla, enu_rotation, lla_to_ecef, segment_min_radius, unit
from torchsig.world.occlusion.sampling import adaptive_knots, resample_track
from torchsig.world.orbits.lighttime import light_time, rotate_earth
from torchsig.world.renderer import knot_spline, render_path

if TYPE_CHECKING:
    from torchsig.world.antennas import Attitude
    from torchsig.world.epoch import SimEpoch

__all__ = ["Capture", "Channel", "GroundReflection", "IqBlock", "LinkTruth", "PairTruth", "PathTruth", "Receiver", "ScatterModel", "SceneTruth", "SkippedLink", "Transmitter", "WorldScene"]

ScatterModel = Callable[["WorldScene", "Transmitter", "Receiver", np.ndarray, float], list[PathTrack]]

_T0_K = 290.0
_GRID = 65_536  # absolute sample grid on which noise is drawn and stateful stages advance
_HARDWARE_GUARD = 4096
_HARDWARE_CACHE = 8
_KNOT_PAD = 16
_MIN_STEPS = 4
_EDGE_BISECTIONS = 20  # locates a horizon crossing within a microsecond
_MAX_KNOTS = 4_000_000
_MAX_KNOT_STEP_S = 0.5
_TIME_ROUNDING_S = 1e-9
_PHASE_TOL_RAD = 0.01
_GAIN_TOL = 1e-3
_NULL_GAIN = 1e-9  # crossed polarisations leave rounding errors, which no knots resolve
_BEAM_STEP_RAD = math.radians(0.5)  # antenna patterns are probed at least this densely
_STRAIGHT = 1e-12  # sine of the bend of a scattered path below which rounding hides its direction
_MOMENT_S = 1e-3
_TERRESTRIAL_M = 15_000.0
_MAX_RAY_DEPTH_M = 50_000.0
_MAX_SHIFT = 1e-4  # bound on Doppler plus clock offsets, relative to the carrier
_FRONTEND_CLOCK_FIELDS = ("cfo_hz", "cfo_drift_hz_per_s", "clock_offset_s", "clock_drift_ppb", "clock_common_floor_s", "allan_dev_1s")


@dataclass(frozen=True)
class Transmitter:
    """Emitter: ``power_w`` is delivered to the antenna port while the unit-power ``waveform`` is on.

    ``hardware(iq, start_index) -> iq`` imprints a hardware fingerprint on source blocks. It is called on a fixed absolute
    grid with 4096 guard samples each side, so it must be a pure function of its arguments with memory shorter than that.
    ``attitude`` defaults to the trajectory's own ``rotation`` if it has one, else level and facing north.
    """

    id: str
    trajectory: Trajectory
    waveform: WaveformSource
    carrier_hz: float
    power_w: float
    antenna: Antenna = field(default_factory=Isotropic)
    attitude: Attitude | None = None
    clock: ClockModel = field(default_factory=ClockModel)
    hardware: Callable[[np.ndarray, int], np.ndarray] | None = None

    def __post_init__(self) -> None:
        """Validate carrier and power."""
        if not (0.0 < self.carrier_hz < math.inf and 0.0 < self.power_w < math.inf):
            raise ValueError(f"transmitter {self.id!r}: carrier_hz and power_w must be positive")


@dataclass(frozen=True)
class Channel:
    """One tuned complex-baseband output of a receiver."""

    center_hz: float
    rate_hz: float

    def __post_init__(self) -> None:
        """Validate tuning."""
        if self.center_hz <= 0.0 or self.rate_hz <= 0.0:
            raise ValueError("center_hz and rate_hz must be positive")


@dataclass(frozen=True)
class Receiver:
    """Receiver with one or more tuned channels sharing an antenna (or array of identical elements) and one clock.

    System noise temperature is ``antenna_temp_k + 290 (F - 1)``. ``frontend`` is a template for the analogue chain and ADC:
    the scene overrides its tuning, rate, noise and seed, and rejects clock/CFO fields because :class:`ClockModel` owns those.
    Noise is independent between channels, even if they overlap. Each array element gets its own chain, so AGC gain and any
    front-end phase noise are independent between elements.
    Without it, IQ is linear at the antenna port with ``mean(|iq|^2)`` in watts.
    """

    id: str
    trajectory: Trajectory
    channels: tuple[Channel, ...]
    antenna: Antenna = field(default_factory=Isotropic)
    array: ArrayGeometry | None = None
    attitude: Attitude | None = None
    clock: ClockModel = field(default_factory=ClockModel)
    noise_figure_db: float = 5.0
    antenna_temp_k: float = _T0_K
    frontend: ReceiverConfig | None = None

    def __post_init__(self) -> None:
        """Validate channels, noise and front-end ownership."""
        if not self.channels:
            raise ValueError(f"receiver {self.id!r} needs at least one channel")
        if not (0.0 <= self.noise_figure_db < math.inf and 0.0 <= self.antenna_temp_k < math.inf):
            raise ValueError(f"receiver {self.id!r}: noise figure and antenna temperature must be finite and non-negative")
        if self.system_temp_k <= 0.0:
            raise ValueError(f"receiver {self.id!r} has no thermal noise to measure SNR against; noise-free IQ is available as stems")
        if self.frontend is not None:
            bad = [name for name in _FRONTEND_CLOCK_FIELDS if getattr(self.frontend, name)]
            if bad:
                raise ValueError(f"receiver {self.id!r}: {bad} belong in Receiver.clock, not in frontend")
            for ch in self.channels:
                self.oversampling(ch)

    @property
    def system_temp_k(self) -> float:
        """System noise temperature at the antenna port."""
        return self.antenna_temp_k + _T0_K * (10.0 ** (self.noise_figure_db / 10.0) - 1.0)

    @property
    def num_elements(self) -> int:
        """Number of antenna ports."""
        return 1 if self.array is None else self.array.positions_m.shape[0]

    def noise_power_w(self, channel: Channel) -> float:
        """Thermal noise power in the channel bandwidth."""
        return thermal_noise_power_watts(channel.rate_hz, temp_k=self.system_temp_k, noise_figure_db=0.0)

    def oversampling(self, channel: Channel) -> int:
        """Ratio of the front-end rate to the channel rate."""
        fe = None if self.frontend is None else self.frontend.frontend_rate_hz
        ratio = 1.0 if fe is None else fe / channel.rate_hz
        if ratio < 1.0 or abs(ratio - round(ratio)) > 1e-9:  # noqa: PLR2004
            raise ValueError(f"receiver {self.id!r}: frontend_rate_hz must be an integer multiple of the channel rate")
        return round(ratio)


@dataclass(frozen=True)
class GroundReflection:
    """Specular reflection from smooth ground (two-ray model), ITU-R P.527 style ``eps_r - j 60 lambda sigma``.

    ``rms_height_m`` applies the Rayleigh roughness factor ``exp(-2 (k s sin(grazing))^2)`` of the coherent component; the
    diffuse part is not modelled. Rays are straight, so between the geometric and the refracted (``k_factor``) horizon there is
    a direct path without a reflection. Defaults are medium-dry ground.
    """

    eps_r: float = 15.0
    conductivity_s_m: float = 0.005
    rms_height_m: float = 0.0

    def __post_init__(self) -> None:
        """Validate the material."""
        if self.eps_r < 1.0 or self.conductivity_s_m < 0.0 or self.rms_height_m < 0.0:
            raise ValueError("eps_r must be at least 1, conductivity_s_m and rms_height_m non-negative")


@dataclass(frozen=True)
class SkippedLink:
    """A link or path left out of the IQ, and why: ``out_of_band``, ``earth_blocked``, ``negligible_power`` or ``co_located``.

    ``earth_blocked`` means blocked for the whole capture; a link blocked for part of it has NaN truth delays there.
    ``co_located`` is the leakage between a transmitter and a receiver on the same trajectory object (or the same static
    point): it depends on their hardware, not on the scene, so only echoes from the surroundings are rendered.
    """

    tx_id: str
    rx_id: str
    channel: int | None
    path_id: str | None
    reason: str
    detail: str


@dataclass(frozen=True)
class IqBlock:
    """Consecutive samples ``(elements, n)`` from absolute sample ``start_index``; ``stems`` are noise-free per transmitter."""

    start_index: int
    iq: np.ndarray
    stems: dict[str, np.ndarray]


@dataclass(frozen=True)
class Capture:
    """Complete recording of one receiver channel. Sample ``n`` is taken when the receiver clock reads ``(start_index + n) / rate``."""

    receiver_id: str
    channel: int
    center_hz: float
    rate_hz: float
    start_index: int
    iq: np.ndarray
    stems: dict[str, np.ndarray]
    noise_power_w: float
    frontend_delay_s: float  # linear-phase filter delay of the analogue chain (not in the truth); IF-filter delay excluded


@dataclass(frozen=True)
class PathTruth:
    """One propagation path at the truth times (NaN while the path does not exist)."""

    path_id: str
    kind: str
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    power_w: np.ndarray


@dataclass(frozen=True)
class LinkTruth:
    """Truth of one transmitter-receiver link at true receive times.

    ``delay_s``, ``doppler_hz``, ``az_deg`` ... describe the direct path (NaN while blocked). Geometric values include the
    medium but no clocks; ``apparent_*`` add both clocks as the receiver's sample counter sees them. Doppler excludes phase
    rotation carried by ``gain`` (spinning circular antennas, flutter). ``rssi_dbm`` sums path powers;
    ``coherent_rssi_dbm`` is the phasor sum at the carrier, i.e. narrowband fading. Array powers are per-element means.
    Powers are ``-inf`` dBm where no path exists, and NaN at times outside the capture that the receiver does not record.
    ``snr_db`` maps in-band channel numbers to RSSI over the noise in that channel and counts all transmitted power, even if the
    channel passes only ``band_fraction`` of the source bandwidth.
    """

    tx_id: str
    rx_id: str
    carrier_hz: float
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    apparent_delay_s: np.ndarray
    apparent_doppler_hz: np.ndarray
    az_deg: np.ndarray
    el_deg: np.ndarray
    body_az_deg: np.ndarray
    body_el_deg: np.ndarray
    rssi_dbm: np.ndarray
    coherent_rssi_dbm: np.ndarray
    snr_db: dict[int, np.ndarray]
    band_fraction: dict[int, float]
    paths: tuple[PathTruth, ...]


@dataclass(frozen=True)
class PairTruth:
    """Direct-path TDOA/FDOA of receiver ``rx_a`` relative to ``rx_b``.

    A wavefront received by B at the truth time ``t`` reaches A at ``t + tdoa_s``; FDOA is A's Doppler at that arrival minus
    B's at ``t``. This is what a correlator of the two streams measures. The simultaneous difference
    ``delay_a(t) - delay_b(t)`` differs by ``delay_rate * tdoa`` (tens of nanoseconds for LEO) and follows from
    :class:`LinkTruth`. ``apparent_*`` add the receiver clocks (a transmitter clock error cancels in the TDOA).
    """

    tx_id: str
    rx_a: str
    rx_b: str
    tdoa_s: np.ndarray
    fdoa_hz: np.ndarray
    apparent_tdoa_s: np.ndarray
    apparent_fdoa_hz: np.ndarray


@dataclass(frozen=True)
class SceneTruth:
    """Truth at true times ``t_s`` for every link and receiver pair, with everything the renderer skipped."""

    t_s: np.ndarray
    links: dict[tuple[str, str], LinkTruth]
    pairs: dict[tuple[str, str, str], PairTruth]
    skipped: tuple[SkippedLink, ...]


def _is_noisy(clock: ClockModel) -> bool:
    return isinstance(clock, ClockModel) and bool(clock.white_fm_adev_1s or clock.random_walk_fm)


class _SceneClock:
    """Clock running on at its last rate past ``horizon_s``, where :class:`ClockModel` noise ends.

    The renderer and the TDOA partner of a receiver look a few milliseconds beyond a capture that may last until then. Any
    other object with ``error_s`` and ``rate`` (such as a broadcast satellite clock) is used as it is.
    """

    def __init__(self, clock: ClockModel) -> None:
        self._clock = clock
        self._end = clock.horizon_s if _is_noisy(clock) else math.inf

    def error_s(self, t_s: np.ndarray | float) -> np.ndarray:
        """Clock error in seconds."""
        t = np.minimum(t_s, self._end)
        x = self._clock.error_s(t)
        return x if np.all(t == t_s) else x + self._clock.rate(t) * (t_s - t)

    def rate(self, t_s: np.ndarray | float) -> np.ndarray:
        """Fractional frequency error."""
        return self._clock.rate(np.minimum(t_s, self._end))


class _HardwareSource:
    """Applies a block-wise hardware model on an absolute grid, so that random access stays reproducible."""

    def __init__(self, tx: Transmitter) -> None:
        self._tx = tx
        self.sample_rate_hz = tx.waveform.sample_rate_hz
        self._cache: dict[int, np.ndarray] = {}

    def _block(self, b: int) -> np.ndarray:
        if b not in self._cache:
            start, n = b * _GRID - _HARDWARE_GUARD, _GRID + 2 * _HARDWARE_GUARD
            out = np.asarray(self._tx.hardware(self._tx.waveform.read(start, n), start))
            if out.shape != (n,):
                raise ValueError(f"hardware model of {self._tx.id!r} must return as many samples as it receives")
            if len(self._cache) >= _HARDWARE_CACHE:
                del self._cache[next(iter(self._cache))]
            self._cache[b] = out[_HARDWARE_GUARD:-_HARDWARE_GUARD]
        return self._cache[b]

    def read(self, start: int, count: int) -> np.ndarray:
        """Random-access read of the processed waveform."""
        first, last = start // _GRID, (start + count - 1) // _GRID
        joined = np.concatenate([self._block(b) for b in range(first, last + 1)])
        return joined[start - first * _GRID :][:count]


@dataclass(frozen=True)
class _Direct:
    """Geometry and free-space gain of the straight path at the knots."""

    delay_s: np.ndarray
    gain: np.ndarray
    rx_ecef: np.ndarray
    aoa: np.ndarray
    aod: np.ndarray
    e_tx: np.ndarray
    e_rx: np.ndarray


class _Mirror(NamedTuple):
    """Geometry of the ground-reflected path at the knots, in the ECEF axes of reception."""

    delay_s: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    spot: np.ndarray
    normal: np.ndarray
    radius_m: np.ndarray
    ok: np.ndarray  # both legs clear of the ground


class WorldScene:
    """Transmitters, receivers and the medium over ``[start_s, start_s + duration_s]`` seconds after ``epoch``.

    Args:
        epoch: Absolute time of ``t_s = 0``.
        transmitters: Emitters with unique ids.
        receivers: Receivers with unique ids.
        duration_s: Capture length; receivers record ``round(duration_s * rate)`` samples.
        start_s: Receiver clock reading at the first sample.
        effects: Propagation effects, applied in order to the direct and ground paths.
        scatter_models: Callables ``(scene, tx, rx, t_knots, carrier_hz) -> list[PathTrack]`` adding paths. They receive no
            effects and must include antenna gains (see :meth:`with_antennas` and :meth:`antenna_field`). ``t_knots`` resolves the direct
            path and turning antennas; a model that picks other knots must resolve its own path, and passes ``add_knots=True`` to
            :meth:`with_antennas` to have the antennas resolved. Turning arrays always are. A track is rendered only where it has knots.
        ground: Enables the two-ray ground reflection.
        surface_height_m: Height of the smooth Earth's surface above the ellipsoid, for blockage and reflection.
        k_factor: Effective Earth radius factor of the radio horizon between two points below 15 km; 1 is a vacuum. Higher
            links always use the straight line.
        knot_rate_hz: Least knot rate; the automatic choice only covers motion, attitude and antenna patterns.
        wideband: Render effects that offer ``wideband_tracks`` (diffraction by a moving body) with their frequency dependence
            over each source's sample rate, at the cost of one rendering per tap. Truth and :meth:`tracks` stay those at the
            carrier.
        negligible_snr_db: Paths weaker than this against the channel's thermal noise are skipped (and recorded).
        seed: Seed of all receiver noise.

    Trajectories are also evaluated up to a light time before ``start_s``. A waveform that begins at index 0 reaches the receiver
    one light time later; for distant satellites, start such scenes at 0.3 s. Knot spacing is chosen per link so that the
    interpolated carrier phase is within 0.01 rad. Tracks of a whole capture are held in memory; IQ is not.
    """

    def __init__(
        self,
        epoch: SimEpoch,
        transmitters: Sequence[Transmitter],
        receivers: Sequence[Receiver],
        *,
        duration_s: float,
        start_s: float = 0.0,
        effects: Sequence[PropagationEffect] = (),
        scatter_models: Sequence[ScatterModel] = (),
        ground: GroundReflection | None = None,
        surface_height_m: float = 0.0,
        k_factor: float = 4.0 / 3.0,
        knot_rate_hz: float = 0.0,
        wideband: bool = False,
        negligible_snr_db: float = -80.0,
        seed: int = 0,
    ) -> None:
        self.epoch = epoch
        self.transmitters = {tx.id: tx for tx in transmitters}
        self.receivers = {rx.id: rx for rx in receivers}
        if len(self.transmitters) != len(transmitters) or len(self.receivers) != len(receivers):
            raise ValueError("transmitter and receiver ids must be unique")
        if any(math.isnan(x) for x in (duration_s, start_s, surface_height_m, k_factor, knot_rate_hz, negligible_snr_db)):
            raise ValueError("scene parameters must not be NaN")
        if duration_s <= 0.0 or start_s < 0.0 or k_factor <= 0.0:
            raise ValueError("duration_s and k_factor must be positive and start_s non-negative")
        self.start_s, self.stop_s = float(start_s), float(start_s + duration_s)
        if any(round(duration_s * ch.rate_hz) < 1 for rx in receivers for ch in rx.channels):
            raise ValueError("duration_s is shorter than one sample of a receiver channel")
        for node in (*transmitters, *receivers):
            if _is_noisy(node.clock) and node.clock.horizon_s < self.stop_s:
                raise ValueError(f"clock noise of {node.id!r} ends at {node.clock.horizon_s} s, before the capture; raise horizon_s")
        self.effects, self.scatter_models = tuple(effects), tuple(scatter_models)
        self.ground, self.surface_height_m, self.k_factor = ground, float(surface_height_m), float(k_factor)
        self.negligible_snr_db, self.seed = float(negligible_snr_db), int(seed)
        self.knot_rate_hz = max([float(knot_rate_hz), *(float(getattr(e, "knot_rate_hz", 0.0)) for e in self.effects)])
        self._clocks = {node.id: _SceneClock(node.clock) for node in transmitters}
        self._rx_clocks = {node.id: _SceneClock(node.clock) for node in receivers}
        self._sources: dict[str, WaveformSource] = {tx.id: tx.waveform if tx.hardware is None else _HardwareSource(tx) for tx in transmitters}
        self._direct_paths: dict[tuple[str, str], tuple[PathTrack, ...]] = {}
        self._other_paths: dict[tuple[str, str], tuple[PathTrack, ...]] = {}
        self.wideband = bool(wideband)
        self._taps: dict[tuple[str, str, str], tuple[PathTrack, ...]] = {}
        self._baseline_s = self._largest_baseline_s()

    # ------------------------------------------------------------------ geometry

    def _largest_baseline_s(self) -> float:
        t = np.array([self.start_s, self.stop_s])
        pos = np.array([rx.trajectory.state_ecef(t)[0] for rx in self.receivers.values()])
        return float(np.max(np.linalg.norm(pos[:, None] - pos[None], axis=-1))) / C_LIGHT_MPS if len(pos) > 1 else 0.0

    def antenna_field(self, node: Transmitter | Receiver, t_s: np.ndarray, direction_ecef: np.ndarray, freq_hz: float) -> np.ndarray:
        """ECEF field vector ``(K, 3)`` a node radiates towards ``direction_ecef`` ``(K, 3)`` at times ``t_s``.

        The port-to-port gain of a scattered path is ``e_rx . S . e_tx`` times spreading, with ``e_rx`` taken towards the
        scatterer (reciprocity, no conjugation) and ``S`` acting on ECEF field vectors.
        """
        pos, vel = node.trajectory.state_ecef(t_s)
        r = self._rotation(node, t_s, pos, vel)
        return np.einsum("nij,nj->ni", r, node.antenna.field(np.einsum("nji,nj->ni", r, direction_ecef), freq_hz))

    def with_antennas(self, tx: Transmitter, rx: Receiver, track: PathTrack, *, mirror: bool = True, add_knots: bool = False) -> PathTrack:
        """Scale an isotropic-antenna scatter track by both antenna patterns along its ``aod_ecef`` and ``aoa_ecef``.

        ``mirror=True`` flips the field about the bisector plane like a smooth conductor, which reverses circular
        polarisation (two RHCP antennas then see nothing, as with a real mirror); ``mirror=False`` carries it unchanged along the bend (shadow-forming forward wave).
        ``add_knots=True`` adds knots to those of the track until the gain interpolates to 1e-3 of its peak however the antennas turn.
        """
        if add_knots:
            knots = self._sweep_knots(track, (tx, track.t_s - track.delay_s, track.aod_ecef), (rx, track.t_s, track.aoa_ecef))
            gain, matched = self._coupled_gain(tx, rx, track, knots, mirror)
            tol = max(_GAIN_TOL * float(np.max(np.abs(gain))), _NULL_GAIN * matched, 1e-300)
            knots, _ = adaptive_knots(lambda t: self._coupled_gain(tx, rx, track, t, mirror)[0].reshape(t.size, -1), knots, tol, max_knots=_MAX_KNOTS)
            if knots.size > track.t_s.size:
                return replace(resample_track(track, knots), gain=self._coupled_gain(tx, rx, track, knots, mirror)[0])
        return replace(track, gain=self._coupled_gain(tx, rx, track, track.t_s, mirror)[0])

    def _coupled_gain(self, tx: Transmitter, rx: Receiver, track: PathTrack, t_s: np.ndarray, mirror: bool) -> tuple[np.ndarray, float]:
        """Gain of the track at ``t_s`` times both patterns, and the most it could be if the polarisations matched."""
        course = track
        track = track if t_s is track.t_s else resample_track(track, t_s)
        e_tx = self.antenna_field(tx, track.t_s - track.delay_s, track.aod_ecef, tx.carrier_hz)
        e_rx = self.antenna_field(rx, track.t_s, track.aoa_ecef, tx.carrier_hz)
        k_in, k_out = track.aod_ecef, -track.aoa_ecef
        if mirror:
            across = k_out - k_in
            straight = np.linalg.norm(across, axis=-1) < _STRAIGHT
            if straight.any():  # a scatterer crossing the line bends the path along its motion, seen a moment later; if it stays there, any normal is a limit
                across[straight] = knot_spline(course.t_s, -course.aoa_ecef - course.aod_ecef)(t_s[straight] + _MOMENT_S)
                across = np.where(np.linalg.norm(across, axis=-1, keepdims=True) < _STRAIGHT, np.cross(k_in, e_tx.real), across)
            n = unit(across)
            e_out = e_tx - 2.0 * np.sum(n * e_tx, axis=-1, keepdims=True) * n
        else:
            bend = np.maximum(1.0 + np.sum(k_in * k_out, axis=-1, keepdims=True), 1e-12)
            e_out = e_tx - np.sum(k_out * e_tx, axis=-1, keepdims=True) / bend * (k_in + k_out)
        factor = np.sum(e_rx * e_out, axis=-1)
        matched = np.linalg.norm(e_tx, axis=-1) * np.linalg.norm(e_rx, axis=-1) * np.max(np.abs(track.gain).reshape(factor.size, -1), axis=1)
        return track.gain * (factor if np.ndim(track.gain) == 1 else factor[:, None]), float(matched.max())

    def _sweep_knots(self, track: PathTrack, *ends: tuple[Transmitter | Receiver, np.ndarray, np.ndarray]) -> np.ndarray:
        """The track's knots and as many more as keep the path within half a degree per knot in the body frame of each end ``(node, times, directions)``."""
        dt = np.diff(track.t_s)
        cells = np.ones(dt.size)
        for node, t, direction in ends:
            sweep = np.linalg.norm(np.diff(direction, axis=0), axis=-1) + self._turn_rate(node, t[0], t[-1]) * np.diff(t)
            cells = np.maximum(cells, np.ceil(sweep / _BEAM_STEP_RAD))
        if cells.sum() > _MAX_KNOTS:
            raise ValueError(f"{' and '.join(repr(node.id) for node, *_ in ends)} turn too fast for a path of this length")
        n = cells.astype(np.int64)
        step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        return np.append(np.repeat(track.t_s[:-1], n) + step * np.repeat(dt / n, n), track.t_s[-1])

    @staticmethod
    def _rotation(node: Transmitter | Receiver, t: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        attitude = node.attitude or (node.trajectory if hasattr(node.trajectory, "rotation") else FixedAttitude())
        return attitude.rotation(t, pos, vel)

    def _direct(self, tx: Transmitter, rx: Receiver, t: np.ndarray) -> _Direct:
        lt = light_time(tx.trajectory, rx.trajectory, t)
        dist = lt.delay_s * C_LIGHT_MPS
        lam = C_LIGHT_MPS / tx.carrier_hz
        if np.min(dist) < lam:
            raise ValueError(f"{tx.id!r} and {rx.id!r} come closer than a wavelength; far-field gains do not apply")
        # e_tx is in the ECEF axes of the emission instant; the Earth turns by under 2e-5 rad until reception, neglected here
        e_tx = self.antenna_field(tx, t - lt.delay_s, lt.aod_ecef, tx.carrier_hz)
        e_rx = self.antenna_field(rx, t, lt.aoa_ecef, tx.carrier_hz)
        gain = lam / (4.0 * np.pi * dist) * np.sum(e_rx * e_tx, axis=-1)
        return _Direct(lt.delay_s, gain, lt.rx_ecef, lt.aoa_ecef, lt.aod_ecef, e_tx, e_rx)

    def _true_time(self, rx_id: str, reading_s: np.ndarray) -> np.ndarray:
        """True times at which the receiver's clock reads ``reading_s``."""
        t = reading_s
        for _ in range(5):  # contracts by the clock's fractional frequency error
            t = reading_s - self._rx_clocks[rx_id].error_s(t)
        return t

    def _recorded_span(self, rx: Receiver) -> np.ndarray:
        """True times at which the receiver's clock reads ``start_s`` and ``stop_s``."""
        return self._true_time(rx.id, np.array([self.start_s, self.stop_s]))

    def _time_span(self, rx: Receiver) -> tuple[float, float]:
        """True times needed by the samples, the truth and the TDOA partner of a receiver."""
        x = self._rx_clocks[rx.id].error_s(np.linspace(self.start_s, self.stop_s, 65))
        edge = 4.0 / min(ch.rate_hz for ch in rx.channels) + 1.05 * self._baseline_s
        slack = edge + 1e-6 + 0.2 * float(np.ptp(x))
        first, last = self._recorded_span(rx)
        return min(self.start_s - max(float(x.max()), 0.0) - slack, float(first) - edge), max(self.stop_s - min(float(x.min()), 0.0) + slack, float(last) + edge)

    @staticmethod
    def _co_located(tx: Transmitter, rx: Receiver) -> bool:
        a, b = tx.trajectory, rx.trajectory
        return a is b or (isinstance(a, StaticTrajectory) and isinstance(b, StaticTrajectory) and np.array_equal(a.position_ecef_m, b.position_ecef_m))

    def _knots(self, tx: Transmitter, rx: Receiver) -> np.ndarray:
        """Uniform knots whose cubic interpolation keeps carrier phase and gain within tolerance, checked off the knots.

        For an array, the ECEF element offsets are checked too: a rotating array must be resolved for paths from any
        direction, even if the antenna gain does not change. A sweeping beam is probed every half degree, whatever the knot
        spacing, so that it cannot flash by unseen between two knots.
        """
        lo, hi = self._time_span(rx)
        span = hi - lo
        if self._co_located(tx, rx):  # no path to check; resolves the turning antennas, while scatter models see to their own geometry
            n = math.ceil(span * max(1.0 / _MAX_KNOT_STEP_S, self.knot_rate_hz, *(self._turn_rate(node, lo, hi) / _BEAM_STEP_RAD for node in (tx, rx))))
            if n > _MAX_KNOTS:
                raise ValueError(f"{tx.id!r} and {rx.id!r} turn too fast for a capture of this length")
            return np.linspace(lo, hi, max(8, n) + 1)
        probes = math.ceil(span * self._sweep_rate(tx, rx, lo, hi) / _BEAM_STEP_RAD)
        n = max(8, math.ceil(span / _MAX_KNOT_STEP_S), math.ceil(span * self.knot_rate_hz))
        rng = np.random.default_rng(derive_seed(self.seed, "knot_check", f"{tx.id}/{rx.id}"))
        check = np.empty(0)
        while n <= _MAX_KNOTS:
            t = np.linspace(lo, hi, n + 1)
            if check.size < n:
                cells = max(n, min(probes, _MAX_KNOTS))
                check = lo + span * (np.arange(cells) + rng.uniform(0.2, 0.8, cells)) / cells  # off-centre, so periodic motion cannot hide
                exact = self._direct(tx, rx, check)
            at_knots = self._direct(tx, rx, t)
            phase = np.max(np.abs(knot_spline(t, at_knots.delay_s)(check) - exact.delay_s)) * 2.0 * np.pi * tx.carrier_hz
            if rx.array is not None:
                arms = np.max(np.linalg.norm(knot_spline(t, self._element_offsets(rx, t))(check) - self._element_offsets(rx, check), axis=-1))
                phase += arms * 2.0 * np.pi * tx.carrier_hz / C_LIGHT_MPS
            matched = np.max(np.linalg.norm(at_knots.e_tx, axis=-1) * np.linalg.norm(at_knots.e_rx, axis=-1) / at_knots.delay_s) / (4.0 * np.pi * tx.carrier_hz)
            gain = np.max(np.abs(knot_spline(t, at_knots.gain)(check) - exact.gain)) / max(np.max(np.abs(at_knots.gain)), _NULL_GAIN / _GAIN_TOL * matched, 1e-300)
            worst = max(phase / (0.5 * _PHASE_TOL_RAD), gain / _GAIN_TOL)
            if worst <= 1.0:
                return t
            n = math.ceil(n * min(8.0, max(1.5, 1.3 * worst**0.25)))  # cubic interpolation error falls as step^4
        raise ValueError(f"link {tx.id!r} -> {rx.id!r} changes too abruptly to interpolate: trajectory velocity steps, or an antenna pattern is singular along the path (Isotropic 'H'/'V' at its own zenith)")

    def _sweep_rate(self, tx: Transmitter, rx: Receiver, lo: float, hi: float) -> float:
        """Fastest turn rate of the line of sight in either antenna's body frame, rad/s."""
        step = 1e-3 * min(1.0, hi - lo)
        t = np.linspace(lo, hi - step, max(64, math.ceil(10.0 * (hi - lo))))
        now, later = (light_time(tx.trajectory, rx.trajectory, x) for x in (t, t + step))
        ends = ((tx, now.aod_ecef, t - now.delay_s, later.aod_ecef, t + step - later.delay_s), (rx, now.aoa_ecef, t, later.aoa_ecef, t + step))
        return max(float(np.max(np.linalg.norm(self._to_body(node, t1, d1) - self._to_body(node, t0, d0), axis=-1))) for node, d0, t0, d1, t1 in ends) / step

    def _turn_rate(self, node: Transmitter | Receiver, lo: float, hi: float) -> float:
        """Fastest rotation of a node's body axes in the Earth-fixed frame, rad/s."""
        step = 1e-3 * min(1.0, hi - lo)
        t = np.linspace(lo, hi - step, max(64, math.ceil(10.0 * (hi - lo))))
        now, later = (self._rotation(node, x, *node.trajectory.state_ecef(x)) for x in (t, t + step))
        return float(np.max(np.linalg.norm(later - now, axis=(1, 2)))) / math.sqrt(2.0) / step  # |R1 - R0| = sqrt(2) x angle

    def _element_offsets(self, rx: Receiver, t: np.ndarray) -> np.ndarray:
        """Array elements relative to the platform reference point, ECEF ``(K, M, 3)``."""
        return np.einsum("nij,mj->nmi", self._rotation(rx, t, *rx.trajectory.state_ecef(t)), rx.array.positions_m)

    def _clear_of_earth(self, tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(clear, deep)``: whether the straight (or, near the ground, refracted) ray misses the smooth ellipsoidal Earth,
        and whether it runs too deep below the surface for any over-the-horizon effect.
        """
        squash = np.array([1.0, 1.0, WGS84_A_M / WGS84_B_M])  # maps the ellipsoid to a sphere, straight lines to straight lines
        a, b = tx_ecef * squash, rx_ecef * squash
        floor = np.minimum(np.minimum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)), WGS84_A_M + self.surface_height_m)
        lowest = segment_min_radius(a, b)
        clear = lowest >= floor - 1e-3
        h1, h2 = (ecef_to_lla(p)[:, 2] - self.surface_height_m for p in (tx_ecef, rx_ecef))
        horizon = np.sqrt(2.0 * self.k_factor * WGS84_A_M) * (np.sqrt(np.maximum(h1, 0.0)) + np.sqrt(np.maximum(h2, 0.0)))
        low = (np.maximum(h1, h2) < _TERRESTRIAL_M) & (self.k_factor != 1.0)
        return np.where(low, np.linalg.norm(tx_ecef - rx_ecef, axis=-1) <= horizon, clear), lowest < floor - _MAX_RAY_DEPTH_M

    def _solve(self, tx_id: str, rx_id: str) -> None:
        key = (tx_id, rx_id)
        if key in self._direct_paths:
            return
        tx, rx = self.transmitters[tx_id], self.receivers[rx_id]
        t = self._knots(tx, rx)
        if self._co_located(tx, rx):
            self._direct_paths[key] = ()
            self._other_paths[key] = tuple(self._finish(tx, rx, trk) for model in self.scatter_models for trk in model(self, tx, rx, t, tx.carrier_hz))
            return

        def sight(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lt = light_time(tx.trajectory, rx.trajectory, k)
            return self._clear_of_earth(lt.tx_ecef_rx_frame, lt.rx_ecef)

        beyond_horizon = any(getattr(e, "handles_earth_blockage", False) for e in self.effects)
        direct, other = [], []
        for name, k in _spans(f"{tx_id}>{rx_id}:los", t, lambda k: ~sight(k)[1] if beyond_horizon else sight(k)[0]):
            d = self._direct(tx, rx, k)
            info = {"earth_blocked": ~sight(k)[0]} if beyond_horizon else {}
            los = PathTrack("los", name, k, d.delay_s, d.gain, aoa_ecef=d.aoa, aod_ecef=d.aod, info=info)
            direct.append(self._through_medium(tx, rx, los))
        if self.ground is not None:
            for name, k in _spans(f"{tx_id}>{rx_id}:ground", t, lambda k: sight(k)[0] & self._mirror(tx, rx, k).ok):
                other.append(self._through_medium(tx, rx, self._ground_path(name, tx, rx, k)))
        for model in self.scatter_models:
            other += model(self, tx, rx, t, tx.carrier_hz)
        self._direct_paths[key] = tuple(self._finish(tx, rx, trk) for trk in direct)
        self._other_paths[key] = tuple(self._finish(tx, rx, trk) for trk in other)

    def _through_medium(self, tx: Transmitter, rx: Receiver, track: PathTrack) -> PathTrack:
        """The path after all effects at the carrier; its tapped-delay-line form, if there is one, goes to ``_taps``."""
        if self.wideband and any(hasattr(e, "wideband_tracks") for e in self.effects):
            self._taps[tx.id, rx.id, track.path_id] = tuple(self._finish(tx, rx, tap) for tap in self._after_effects(tx, rx, track, wideband=True))
        return self._after_effects(tx, rx, track, wideband=False)[0]

    def _after_effects(self, tx: Transmitter, rx: Receiver, track: PathTrack, *, wideband: bool) -> list[PathTrack]:
        tracks = [track]
        for effect in self.effects:
            done = []
            for trk in tracks:  # an effect may refine the knots, so the ends are evaluated anew each time
                ends = {"tx_ecef": tx.trajectory.state_ecef(trk.t_s - trk.delay_s)[0], "rx_ecef": rx.trajectory.state_ecef(trk.t_s)[0]}
                if wideband and hasattr(effect, "wideband_tracks"):
                    taps = effect.wideband_tracks(trk, carrier_hz=tx.carrier_hz, bandwidth_hz=tx.waveform.sample_rate_hz, **ends)
                    done += [replace(tap, path_id=track.path_id) for tap in taps]  # one path: random effects are seeded by its id
                else:
                    done.append(effect.apply(trk, carrier_hz=tx.carrier_hz, epoch=self.epoch, **ends))
            tracks = done
        return tracks

    def _finish(self, tx: Transmitter, rx: Receiver, track: PathTrack) -> PathTrack:
        """Add array element delays from the final arrival direction, and to a scattered path the knots that a turning array needs."""
        if rx.array is None or track.element_delay_s is not None:
            return track
        if track.aoa_ecef is None:
            raise ValueError(f"path {track.path_id!r} reaches an array without aoa_ecef or element_delay_s")
        if track.kind in ("los", "ground"):  # on the knots of the scene, which resolve the array
            return replace(track, element_delay_s=rx.array.element_delays(self._to_body(rx, track.t_s, track.aoa_ecef), track.carrier_delay_s * C_LIGHT_MPS))
        arrival = knot_spline(track.t_s, track.aoa_ecef)
        knots, _ = adaptive_knots(lambda t: rx.array.element_delays(self._to_body(rx, t, unit(arrival(t)))), self._sweep_knots(track, (rx, track.t_s, track.aoa_ecef)), _PHASE_TOL_RAD / (2.0 * np.pi * tx.carrier_hz), max_knots=_MAX_KNOTS)
        track = track if knots.size == track.t_s.size else resample_track(track, knots)
        return replace(track, element_delay_s=rx.array.element_delays(self._to_body(rx, track.t_s, track.aoa_ecef)))

    def _to_body(self, node: Transmitter | Receiver, t: np.ndarray, vec_ecef: np.ndarray) -> np.ndarray:
        pos, vel = node.trajectory.state_ecef(t)
        return np.einsum("nji,nj->ni", self._rotation(node, t, pos, vel), vec_ecef)

    def _mirror(self, tx: Transmitter, rx: Receiver, t: np.ndarray) -> _Mirror:
        r = rx.trajectory.state_ecef(t)[0]
        tau = np.linalg.norm(tx.trajectory.state_ecef(t)[0] - r, axis=-1) / C_LIGHT_MPS
        for _ in range(3):
            p = rotate_earth(tx.trajectory.state_ecef(t - tau)[0], tau)
            spot, n, radius = _specular_point(p, r, self.surface_height_m)
            tau = (np.linalg.norm(p - spot, axis=-1) + np.linalg.norm(r - spot, axis=-1)) / C_LIGHT_MPS
        ok = (np.sum((p - spot) * n, axis=-1) > 0.0) & (np.sum((r - spot) * n, axis=-1) > 0.0)
        return _Mirror(tau, p, r, spot, n, radius, ok)

    def _ground_path(self, path_id: str, tx: Transmitter, rx: Receiver, t: np.ndarray) -> PathTrack:
        """Specularly reflected path with Fresnel coefficients, spherical divergence and roughness."""
        m = self._mirror(tx, rx, t)
        d1, d2 = np.linalg.norm(m.tx - m.spot, axis=-1), np.linalg.norm(m.rx - m.spot, axis=-1)
        k_in, aoa = unit(m.spot - m.tx), unit(m.spot - m.rx)
        aod = rotate_earth(k_in, -m.delay_s)
        sin_g = np.clip(-np.sum(k_in * m.normal, axis=-1), 1e-9, 1.0)
        lam = C_LIGHT_MPS / tx.carrier_hz
        eps = complex(self.ground.eps_r, -60.0 * lam * self.ground.conductivity_s_m)
        e_out = _reflect(self.antenna_field(tx, t - m.delay_s, aod, tx.carrier_hz), k_in, -aoa, m.normal, sin_g, eps)
        bulge = 2.0 * d1 * d2 / (m.radius_m * (d1 + d2))
        spread = 1.0 / np.sqrt((1.0 + bulge / sin_g) * (1.0 + bulge * sin_g))  # in and across the plane of incidence
        rough = np.exp(-2.0 * (2.0 * np.pi / lam * self.ground.rms_height_m * sin_g) ** 2)
        gain = lam / (4.0 * np.pi * (d1 + d2)) * spread * rough * np.sum(self.antenna_field(rx, t, aoa, tx.carrier_hz) * e_out, axis=-1)
        return PathTrack("ground", path_id, t, m.delay_s, gain, aoa_ecef=aoa, aod_ecef=aod)

    def tracks(self, tx_id: str, rx_id: str) -> tuple[PathTrack, ...]:
        """All propagation paths of one link as rendered (direct path segments first); see ``wideband`` for the one exception."""
        self._solve(tx_id, rx_id)
        return self._direct_paths[tx_id, rx_id] + self._other_paths[tx_id, rx_id]

    # ------------------------------------------------------------------ what gets rendered

    def _band_fraction(self, tx: Transmitter, ch: Channel, rate_hz: float, shift_hz: float = 0.0) -> float:
        """Share of the source's Nyquist band inside the received band when it arrives ``shift_hz`` off its carrier."""
        off, src = tx.carrier_hz + shift_hz - ch.center_hz, tx.waveform.sample_rate_hz
        return max(0.0, min(0.5 * src, 0.5 * rate_hz - off) - max(-0.5 * src, -0.5 * rate_hz - off)) / src

    def _reaches_band(self, tx: Transmitter, rx: Receiver, ch: Channel) -> bool:
        """Whether any path puts part of the source into the received band, with its Doppler and both clocks."""
        rate = ch.rate_hz * rx.oversampling(ch)
        if self._band_fraction(tx, ch, rate) > 0.0:
            return True
        if self._band_fraction(tx, ch, rate + 2.0 * _MAX_SHIFT * tx.carrier_hz) <= 0.0:
            return False
        shifts = [self._apparent(tx, rx.id, trk.t_s, [trk])[3] for trk in self.tracks(tx.id, rx.id)]
        return any(self._band_fraction(tx, ch, rate, float(f)) > 0.0 for s in shifts for f in (s.min(), s.max()))

    def _plan(self, rx_id: str, channel: int) -> tuple[dict[str, list[PathTrack]], list[SkippedLink]]:
        rx, ch = self.receivers[rx_id], self.receivers[rx_id].channels[channel]
        keep: dict[str, list[PathTrack]] = {}
        skipped = []
        for tx in self.transmitters.values():
            if not self._reaches_band(tx, rx, ch):
                skipped.append(SkippedLink(tx.id, rx_id, channel, None, "out_of_band", f"offset {tx.carrier_hz - ch.center_hz:+.6g} Hz"))
                continue
            tracks = self.tracks(tx.id, rx_id)
            if self._co_located(tx, rx):
                skipped.append(SkippedLink(tx.id, rx_id, channel, f"{tx.id}>{rx_id}:los", "co_located", "transmitter and receiver on one platform"))
            elif not self._direct_paths[tx.id, rx_id]:
                skipped.append(SkippedLink(tx.id, rx_id, channel, f"{tx.id}>{rx_id}:los", "earth_blocked", "direct path below the horizon"))
            for trk in tracks:
                snr = 10.0 * math.log10(max(tx.power_w * float(np.max(np.abs(trk.gain))) ** 2 / rx.noise_power_w(ch), 1e-300))
                if snr < self.negligible_snr_db:
                    skipped.append(SkippedLink(tx.id, rx_id, channel, trk.path_id, "negligible_power", f"peak SNR {snr:.1f} dB"))
                else:
                    keep.setdefault(tx.id, []).append(trk)
        return keep, skipped

    @property
    def skipped(self) -> tuple[SkippedLink, ...]:
        """Every link or path that is not in the IQ."""
        return tuple(s for rx in self.receivers.values() for c in range(len(rx.channels)) for s in self._plan(rx.id, c)[1])

    # ------------------------------------------------------------------ rendering

    def sample_range(self, rx_id: str, channel: int = 0) -> tuple[int, int]:
        """Absolute first sample index and number of samples of a receiver channel."""
        rate = self.receivers[rx_id].channels[channel].rate_hz
        return math.ceil(self.start_s * rate - 1e-6), round((self.stop_s - self.start_s) * rate)

    def track_samples(self, rx_id: str, track: PathTrack, rate_hz: float) -> tuple[int, int]:
        """Absolute sample indices ``[first, stop)`` at which a receiver clocked at ``rate_hz`` sees the track's time span."""
        ends = track.t_s[[0, -1]]
        reading = ends + self._rx_clocks[rx_id].error_s(np.clip(ends, *self._recorded_span(self.receivers[rx_id])))
        return math.ceil(reading[0] * rate_hz), math.floor(reading[1] * rate_hz) + 1

    def _render_tracks(self, tx: Transmitter, rx: Receiver, tracks: list[PathTrack], center_hz: float, rate: float, a: int, b: int) -> np.ndarray:
        out = np.zeros((rx.num_elements, b - a), dtype=np.complex128)
        clock = self._rx_clocks[rx.id]
        for trk in (tap for path in tracks for tap in self._taps.get((tx.id, rx.id, path.path_id), (path,))):
            first, stop = self.track_samples(rx.id, trk, rate)
            lo, hi = max(a, first), min(b, stop)
            if lo >= hi:
                continue
            i0, i1 = np.searchsorted(trk.t_s, self._true_time(rx.id, np.array([lo, hi]) / rate))
            out[:, lo - a : hi - a] += render_path(
                self._sources[tx.id],
                _slice_track(trk, slice(max(i0 - _KNOT_PAD, 0), i1 + _KNOT_PAD)),
                tx_carrier_hz=tx.carrier_hz,
                rx_center_hz=center_hz,
                rx_rate_hz=rate,
                start_index=lo,
                num_samples=hi - lo,
                tx_power_w=tx.power_w,
                tx_clock=self._clocks[tx.id],
                rx_clock=clock,
                num_elements=rx.num_elements,
            )
        return out

    def _grid_blocks(self, rx: Receiver, channel: int, *, stems: bool) -> Iterator[dict[str, np.ndarray]]:
        """Receiver output on the absolute sample grid; key ``""`` is the output, other keys are stems."""
        ch = rx.channels[channel]
        over = rx.oversampling(ch)
        if stems and over != 1:
            raise ValueError("stems need frontend_rate_hz equal to the channel rate")
        rate = ch.rate_hz * over
        start, count = (over * n for n in self.sample_range(rx.id, channel))
        chains = self._frontends(rx, channel)
        sigma = math.sqrt(0.5 * rx.noise_power_w(ch))
        plan = self._plan(rx.id, channel)[0]
        for g in range(start // _GRID, (start + count - 1) // _GRID + 1):
            a, b = max(g * _GRID, start), min((g + 1) * _GRID, start + count)
            parts = {tx_id: self._render_tracks(self.transmitters[tx_id], rx, trks, ch.center_hz, rate, a, b) for tx_id, trks in plan.items()}
            mix = sum(parts.values(), np.zeros((rx.num_elements, b - a), dtype=np.complex128))
            if chains:
                out = np.stack([chain.process(mix[m], start_sample=a).iq for m, chain in enumerate(chains)])
            else:
                rng = np.random.default_rng(derive_seed(self.seed, "thermal_noise", f"{rx.id}/{channel}", g))
                noise = rng.standard_normal((rx.num_elements, _GRID, 2))[:, a - g * _GRID : b - g * _GRID]
                out = (mix + sigma * (noise[..., 0] + 1j * noise[..., 1])).astype(np.complex64)
            yield {"": out} | ({k: v.astype(np.complex64) for k, v in parts.items()} if stems else {})

    def _frontends(self, rx: Receiver, channel: int) -> list[ReceiverChain]:
        if rx.frontend is None:
            return []
        ch = rx.channels[channel]
        return [
            ReceiverChain(
                replace(
                    rx.frontend,
                    receiver_id=f"{rx.id}/{channel}/{m}",
                    center_freq_hz=ch.center_hz,
                    sample_rate_hz=ch.rate_hz,
                    noise_temp_k=rx.system_temp_k,
                    noise_figure_db=0.0,
                    seed=derive_seed(self.seed, "frontend", f"{rx.id}/{channel}", m),
                )
            )
            for m in range(rx.num_elements)
        ]

    def iter_blocks(self, rx_id: str, channel: int = 0, *, block_size: int = _GRID, stems: bool = False) -> Iterator[IqBlock]:
        """Yield the capture in blocks of ``block_size`` samples (the last may be shorter); values do not depend on it."""
        if block_size < 1:
            raise ValueError("block_size must be positive")
        index = self.sample_range(rx_id, channel)[0]
        for parts in _rechunk(self._grid_blocks(self.receivers[rx_id], channel, stems=stems), int(block_size)):
            iq = parts.pop("")
            yield IqBlock(index, iq, parts)
            index += iq.shape[1]

    def capture(self, rx_id: str, channel: int = 0, *, stems: bool = False) -> Capture:
        """Render one receiver channel into memory."""
        rx = self.receivers[rx_id]
        ch = rx.channels[channel]
        blocks = list(self.iter_blocks(rx_id, channel, stems=stems))
        joined = {k: np.concatenate([b.stems[k] for b in blocks], axis=1) for k in blocks[0].stems}
        return Capture(rx_id, channel, ch.center_hz, ch.rate_hz, blocks[0].start_index, np.concatenate([b.iq for b in blocks], axis=1), joined, rx.noise_power_w(ch), _frontend_delay_s(rx, ch))

    def render(self, *, stems: bool = False) -> dict[tuple[str, int], Capture]:
        """Render every receiver channel into memory, keyed by ``(receiver id, channel number)``."""
        return {(rx.id, c): self.capture(rx.id, c, stems=stems) for rx in self.receivers.values() for c in range(len(rx.channels))}

    # ------------------------------------------------------------------ truth

    def truth(self, t_s: np.ndarray | None = None) -> SceneTruth:
        """Truth at true times ``t_s`` (default: 11 evenly spaced over ``[start_s, stop_s]``), from the rendered tracks.

        A receiver whose clock is off by ``x`` records the true times ``x`` earlier. Each time must lie in ``[start_s, stop_s]`` or in
        what some receiver records; outside ``[start_s, stop_s]``, links and pairs of receivers that do not record it are NaN.
        """
        t = np.linspace(self.start_s, self.stop_s, 11) if t_s is None else np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        spans = [(min(self.start_s, a), max(self.stop_s, b)) for a, b in map(self._recorded_span, self.receivers.values())] or [(self.start_s, self.stop_s)]
        if t.size == 0 or not np.any([(t >= a - _TIME_ROUNDING_S) & (t <= b + _TIME_ROUNDING_S) for a, b in spans], axis=0).all():
            raise ValueError(f"truth times must lie in {' or '.join(f'[{a}, {b}]' for a, b in sorted(set(spans)))} s")
        links = {(tx, rx): self._link_truth(tx, rx, t) for tx in self.transmitters for rx in self.receivers}
        pairs = {(tx, a, b): self._pair_truth(tx, a, b, t) for tx in self.transmitters for a, b in combinations(self.receivers, 2)}
        return SceneTruth(t, links, pairs, self.skipped)

    def _apparent(self, tx: Transmitter, rx_id: str, t: np.ndarray, paths: Sequence[PathTrack]) -> tuple[np.ndarray, ...]:
        """``(delay, doppler, apparent delay, apparent doppler)`` of the merged direct path."""
        delay, carrier = _sample(paths, t, "delay_s"), _sample(paths, t, "carrier_delay_s")
        rate = _sample(paths, t, "carrier_delay_s", 1)
        rx_clock, tx_clock = self._rx_clocks[rx_id], self._clocks[tx.id]
        x_rx, y_rx = rx_clock.error_s(t), rx_clock.rate(t)
        sent = np.nan_to_num(carrier, nan=0.0)
        doppler = -tx.carrier_hz * rate
        # derivative of the renderer's phase f_tx (x_tx(t - tau_c) - tau_c - x_rx(t)) with respect to the receiver's own clock
        seen = tx.carrier_hz * (tx_clock.rate(t - sent) * (1.0 - rate) - rate - y_rx) / (1.0 + y_rx)
        return delay, doppler, delay + x_rx - tx_clock.error_s(t - np.nan_to_num(delay, nan=0.0)), seen

    def _link_truth(self, tx_id: str, rx_id: str, t: np.ndarray) -> LinkTruth:
        tx, rx = self.transmitters[tx_id], self.receivers[rx_id]
        everything = self.tracks(tx_id, rx_id)
        direct = self._direct_paths[tx_id, rx_id]
        delay, doppler, seen_delay, seen_doppler = self._apparent(tx, rx_id, t, direct)
        aoa = _sample(direct, t, "aoa_ecef", width=3)
        lla = ecef_to_lla(rx.trajectory.state_ecef(t)[0])
        az, el = az_el_from_enu(np.einsum("nij,nj->ni", enu_rotation(lla[:, 0], lla[:, 1]), aoa))
        baz, bel = body_az_el(self._to_body(rx, t, aoa))
        paths, phasor = [], np.zeros((t.size, rx.num_elements), dtype=np.complex128)
        for trk in everything:
            g = _sample([trk], t, "gain", width=trk.gain.shape[1] if trk.gain.ndim > 1 else 1).reshape(t.size, -1)
            tau = _sample([trk], t, "carrier_delay_s")
            elem = 0.0 if trk.element_delay_s is None else _sample([trk], t, "element_delay_s", width=rx.num_elements)
            phasor += np.nan_to_num(g * np.exp(-2j * np.pi * np.mod(tx.carrier_hz * (tau[:, None] + elem), 1.0)))
            paths.append(PathTruth(trk.path_id, trk.kind, _sample([trk], t, "delay_s"), -tx.carrier_hz * _sample([trk], t, "carrier_delay_s", 1), tx.power_w * np.mean(np.abs(g) ** 2, axis=1)))
        total = np.nansum([p.power_w for p in paths], axis=0) if paths else np.zeros(t.size)
        first, last = self._time_span(rx)
        unknown = (t < first) | (t > last)
        total[unknown], phasor[unknown] = np.nan, np.nan
        rssi = _dbm(total)
        heard = seen_doppler[np.isfinite(seen_doppler)]
        shift = float(heard.mean()) if heard.size else 0.0
        overlap = {c: self._band_fraction(tx, ch, ch.rate_hz, shift) for c, ch in enumerate(rx.channels)}
        overlap = {c: f for c, f in overlap.items() if f > 0.0}
        return LinkTruth(
            tx_id=tx_id,
            rx_id=rx_id,
            carrier_hz=tx.carrier_hz,
            delay_s=delay,
            doppler_hz=doppler,
            apparent_delay_s=seen_delay,
            apparent_doppler_hz=seen_doppler,
            az_deg=np.degrees(az),
            el_deg=np.degrees(el),
            body_az_deg=np.degrees(baz),
            body_el_deg=np.degrees(bel),
            rssi_dbm=rssi,
            coherent_rssi_dbm=_dbm(tx.power_w * np.mean(np.abs(phasor) ** 2, axis=1)),
            snr_db={c: rssi - _dbm(np.array(rx.noise_power_w(rx.channels[c]))) for c in overlap},
            band_fraction=overlap,
            paths=tuple(paths),
        )

    def _pair_truth(self, tx_id: str, a: str, b: str, t: np.ndarray) -> PairTruth:
        tx = self.transmitters[tx_id]
        self._solve(tx_id, a)
        self._solve(tx_id, b)
        path_a, path_b = self._direct_paths[tx_id, a], self._direct_paths[tx_id, b]
        delay_b, doppler_b, _, seen_b = self._apparent(tx, b, t, path_b)
        tdoa = np.zeros_like(t)
        for _ in range(4):  # contracts by the delay rate, below 1e-4
            tdoa = _sample(path_a, t + np.nan_to_num(tdoa), "delay_s") - delay_b
        arrival = t + np.nan_to_num(tdoa)
        _, doppler_a, _, seen_a = self._apparent(tx, a, arrival, path_a)
        clocks = self._rx_clocks[a].error_s(arrival) - self._rx_clocks[b].error_s(t)
        return PairTruth(tx_id, a, b, tdoa, doppler_a - doppler_b, tdoa + clocks, seen_a - seen_b)

    def link_budget_table(self) -> str:
        """Plain-text link budget at mid-capture for human review.

        ``Medium`` is what effects add to free space; ``Pol`` is polarisation mismatch. Powers are of the direct path.
        """
        t = np.array([0.5 * (self.start_s + self.stop_s)])
        head = f"{'TX':<14}{'RX':<14}{'Ch':>3}{'Carrier MHz':>13}{'Range km':>12}{'Az':>7}{'El':>7}{'Ptx dBm':>9}{'Gtx':>7}{'Grx':>7}{'Pol':>7}{'FSPL':>8}{'Medium':>8}{'Prx dBm':>9}{'N dBm':>8}{'SNR':>8}{'Doppler Hz':>13}  Status"
        lines = [head, "-" * len(head)]
        skipped = {(s.tx_id, s.rx_id, s.channel): s.reason for s in self.skipped if s.path_id is None or s.path_id.split("#")[0].endswith(":los")}
        for tx in self.transmitters.values():
            for rx in self.receivers.values():
                if self._co_located(tx, rx):
                    lines += [f"{tx.id:<14.13}{rx.id:<14.13}{c:>3}{tx.carrier_hz / 1e6:>13.4f}  co_located" for c in range(len(rx.channels))]
                    continue
                d, truth = self._direct(tx, rx, t), self._link_truth(tx.id, rx.id, t)
                dist = float(d.delay_s[0]) * C_LIGHT_MPS
                lla = ecef_to_lla(d.rx_ecef)[0]
                az, el = az_el_from_enu(enu_rotation(lla[0], lla[1]) @ d.aoa[0])
                g_tx, g_rx = float(gain_dbi(d.e_tx)[0]), float(gain_dbi(d.e_rx)[0])
                fspl = 20.0 * math.log10(4.0 * math.pi * dist * tx.carrier_hz / C_LIGHT_MPS)
                free = float(_dbm(tx.power_w * np.abs(d.gain) ** 2)[0])
                p_tx = float(_dbm(np.array(tx.power_w)))
                p_rx = float(_dbm(np.nansum([p.power_w for p in truth.paths if p.path_id.split("#")[0].endswith(":los")] or [[0.0]], axis=0))[0])
                pol = free - (p_tx + g_tx + g_rx - fspl)
                for c, ch in enumerate(rx.channels):
                    noise = float(_dbm(np.array(rx.noise_power_w(ch))))
                    lines.append(
                        f"{tx.id:<14.13}{rx.id:<14.13}{c:>3}{tx.carrier_hz / 1e6:>13.4f}{dist / 1e3:>12.3f}{math.degrees(az):>7.1f}{math.degrees(el):>7.1f}{p_tx:>9.2f}{g_tx:>7.1f}{g_rx:>7.1f}"
                        f"{pol:>7.1f}{fspl:>8.1f}{p_rx - free:>8.1f}{p_rx:>9.1f}{noise:>8.1f}{p_rx - noise:>8.1f}{truth.doppler_hz[0]:>13.2f}  {skipped.get((tx.id, rx.id, c), 'ok')}"
                    )
        return "\n".join(lines)


def _dbm(power_w: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):  # no power is -inf dBm
        return 10.0 * np.log10(power_w) + 30.0


def _sample(paths: Iterable[PathTrack], t: np.ndarray, name: str, order: int = 0, *, width: int = 0) -> np.ndarray:
    """Spline value (or derivative) of a track field at ``t``, NaN where no path segment covers the time."""
    out = np.full((t.size, width) if width else t.size, np.nan, dtype=np.complex128 if name == "gain" else np.float64)
    for trk in paths:
        inside = (t >= trk.t_s[0]) & (t <= trk.t_s[-1])
        if inside.any():
            out[inside] = knot_spline(trk.t_s, getattr(trk, name))(t[inside], order).reshape(out[inside].shape)
    return out


def _slice_track(track: PathTrack, knots: slice) -> PathTrack:
    names = ("t_s", "delay_s", "gain", "phase_delay_s", "element_delay_s")
    part = {n: getattr(track, n)[knots] for n in names if getattr(track, n) is not None}
    return PathTrack(track.kind, track.path_id, **part)


def _spans(name: str, t: np.ndarray, usable: Callable[[np.ndarray], np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """Knots of every stretch of ``t`` in which ``usable(times)`` holds, as spaced as ``t``, with ends found by bisection.

    A stretch that lies wholly between two knots is missed. Several stretches are named ``name#0``, ``name#1`` ...
    """
    ok = usable(t)
    if ok.all():
        return [(name, t)]
    before = np.flatnonzero(ok[1:] != ok[:-1])
    if not before.size:
        return []
    inside, outside = np.where(ok[before], t[before], t[before + 1]), np.where(ok[before], t[before + 1], t[before])
    for _ in range(_EDGE_BISECTIONS):
        mid = 0.5 * (inside + outside)
        good = usable(mid)
        inside, outside = np.where(good, mid, inside), np.where(good, outside, mid)
    ends = np.concatenate([t[:1][ok[:1]], inside, t[-1:][ok[-1:]]]).reshape(-1, 2)
    return [(f"{name}#{i}", np.linspace(a, b, max(_MIN_STEPS, math.ceil((b - a) / (t[1] - t[0]))) + 1)) for i, (a, b) in enumerate(ends) if b > a]


def _rechunk(parts: Iterable[dict[str, np.ndarray]], size: int) -> Iterator[dict[str, np.ndarray]]:
    held: dict[str, np.ndarray] | None = None
    for part in parts:
        held = part if held is None else {k: np.concatenate([held[k], v], axis=1) for k, v in part.items()}
        total = held[""].shape[1]
        for a in range(0, total - size + 1, size):
            yield {k: v[:, a : a + size] for k, v in held.items()}
        held = {k: v[:, total - total % size :] for k, v in held.items()}
    if held is not None and held[""].shape[1]:
        yield held


def _frontend_delay_s(rx: Receiver, ch: Channel) -> float:
    """Group delay of the chain's preselector and decimator (both linear phase)."""
    if rx.frontend is None:
        return 0.0
    rate = ch.rate_hz * rx.oversampling(ch)
    bw = rx.frontend.preselection_bw_hz
    taps = 63 if bw is not None and bw < 0.95 * rate else 1
    decimator = StatefulRationalResampler(rate, ch.rate_hz)
    if not decimator.is_identity:
        taps += decimator.phase_len - 1
    return 0.5 * (taps - 1) / rate


def _specular_point(p: np.ndarray, r: np.ndarray, height_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror point between ``p`` and ``r`` ``(K, 3)`` on the ellipsoid raised by ``height_m``: ``(point, normal, radius)``.

    Solves the plane problem on the sphere that osculates the ellipsoid along the path at the mirror point, re-centred four
    times. Bisection on the derivative of the path length (Fermat), which has a single root between the two footprints.
    """
    spot = r
    for _ in range(4):
        lla = ecef_to_lla(spot)
        rot = enu_rotation(lla[:, 0], lla[:, 1])
        course = np.einsum("nij,nj->ni", rot, p - r)
        along2 = np.sum(course[:, :2] ** 2, axis=-1)
        north2 = np.divide(course[:, 1] ** 2, along2, out=np.zeros_like(along2), where=along2 > 0.0)
        w = 1.0 - (1.0 - (WGS84_B_M / WGS84_A_M) ** 2) * np.sin(np.radians(lla[:, 0])) ** 2
        prime = WGS84_A_M / np.sqrt(w)
        meridian = prime * (WGS84_B_M / WGS84_A_M) ** 2 / w
        radius = 1.0 / (north2 / meridian + (1.0 - north2) / prime) + height_m
        surface = lla.copy()
        surface[:, 2] = height_m
        centre = lla_to_ecef(surface) - radius[:, None] * rot[:, 2]
        cp, cr = p - centre, r - centre
        rp, rr = np.linalg.norm(cp, axis=-1), np.linalg.norm(cr, axis=-1)
        ur = cr / rr[:, None]
        side = cp - ur * np.sum(cp * ur, axis=-1, keepdims=True)
        gamma = np.arctan2(np.linalg.norm(side, axis=-1), np.sum(cp * ur, axis=-1))  # not cp . unit(side), which fails for vertical links
        side = unit(side)
        lo, hi = np.zeros_like(gamma), gamma.copy()
        for _ in range(60):
            th = 0.5 * (lo + hi)
            to_r = np.hypot(rr - radius, 2.0 * np.sqrt(radius * rr) * np.sin(0.5 * th))  # law of cosines, exact for low antennas
            to_p = np.hypot(rp - radius, 2.0 * np.sqrt(radius * rp) * np.sin(0.5 * (gamma - th)))
            slope = rr * np.sin(th) / to_r - rp * np.sin(gamma - th) / to_p
            lo, hi = np.where(slope < 0.0, th, lo), np.where(slope < 0.0, hi, th)
        normal = ur * np.cos(th)[:, None] + side * np.sin(th)[:, None]
        spot = centre + radius[:, None] * normal
    return spot, normal, radius


def _reflect(e: np.ndarray, k_in: np.ndarray, k_out: np.ndarray, n: np.ndarray, sin_g: np.ndarray, eps: complex) -> np.ndarray:
    """Fresnel reflection of field vectors ``e`` ``(K, 3)`` at grazing angle ``asin(sin_g)`` (ITU-R P.2040 forms)."""
    root = np.sqrt(eps - (1.0 - sin_g**2))
    gamma_h = (sin_g - root) / (sin_g + root)
    gamma_v = (eps * sin_g - root) / (eps * sin_g + root)
    across = np.cross(k_in, n)
    size = np.linalg.norm(across, axis=-1, keepdims=True)
    # at normal incidence any horizontal direction serves, as gamma_v = -gamma_h there
    spare = unit(np.cross(n, np.roll(n, 1, axis=-1)))
    across = np.where(size > 1e-7, across / np.maximum(size, 1e-7), spare)  # noqa: PLR2004
    vertical_in, vertical_out = np.cross(across, k_in), np.cross(across, k_out)
    e_h, e_v = np.sum(e * across, axis=-1), np.sum(e * vertical_in, axis=-1)
    return (gamma_h * e_h)[:, None] * across + (gamma_v * e_v)[:, None] * vertical_out
