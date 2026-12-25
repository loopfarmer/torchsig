"""Region-wide mesh of stratospheric balloons: GNSS reception, multi-hop telemetry, long-range downlink and geolocation.

One :class:`BalloonMesh` holds the fleet's motion, antennas and clocks. Each radio system is a separate
:class:`~torchsig.world.scene.WorldScene` on the same trajectories, clocks and epoch, because their bands and sample rates differ:

* :meth:`BalloonMesh.mesh_scene`: 1680 MHz direct-sequence bursts (``protocols.spread_spectrum``) relayed hop by hop to the
  ground in a "hop count modulo 3" slot plan;
* :meth:`BalloonMesh.downlink_scene`: LoRa packets in the 400-406 MHz meteorological-aids band, one channel per balloon;
* :meth:`BalloonMesh.gnss_scene`: every GNSS satellite in view of one balloon, with optional sea or land reflection and pulsed
  aeronautical interference in the L5 band.

:func:`locate_balloon` closes the loop: it estimates TDOA, FDOA and received power from ground IQ and solves for the balloon.

The mesh frame is defined here for simulation; it is not a published protocol. Fleet positions are synthetic.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from torchsig.protocols.gnss.l1_constellation import GNSS_SIGNALS, broadcast_clock_model, gnss_carrier_hz, gnss_signal_source
from torchsig.protocols.iot.lora import LoRaConfig, LoRaCSSEmitter
from torchsig.protocols.spread_spectrum.dsss import TelemetryBurstConfig, TelemetryHeader, modulate_telemetry_burst
from torchsig.receivers.power import thermal_noise_power_watts
from torchsig.sessions.clock import SessionClock, derive_seed
from torchsig.world.antennas import Dipole, FixedAttitude, Mounted, QuadrifilarHelix, TabulatedAntenna, gain_dbi
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, BurstWaveform
from torchsig.world.frames import WGS84_A_M, WGS84_B_M, ecef_to_lla, enu_rotation, segment_min_radius
from torchsig.world.geolocation import Receivers, Solution, estimate_delay_doppler, exponential_excess_delay, locate, observe, stack
from torchsig.world.orbits import constellations
from torchsig.world.orbits.constellations import visible_satellites
from torchsig.world.orbits.visibility import slant_range_m
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import BalloonTrajectory, LayeredWind, balloon_payload, static_lla

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.world.antennas import Antenna
    from torchsig.world.contracts import PropagationEffect, Trajectory
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Capture, ScatterModel

__all__ = ["BalloonMesh", "BalloonMeshConfig", "MeshNode", "PositionReport", "decode_reports", "locate_balloon"]

MESH_CARRIER_HZ = 1680.0e6
DOWNLINK_BAND_HZ = (403.0e6, 405.5e6)
_REPORT = struct.Struct(">BBiiH")  # origin, sequence, latitude and longitude in 1e-7 deg, height in 2 m steps
_MAX_REPORTS = 12
_DEG = 1e7
_NOISE_FIGURE_DB = 3.0
_CLEARANCE_M = 1_000.0  # planned links pass this far above the ground; rays this far below it may still interfere (refraction, drift)
_INTERFERENCE_FLOOR_DB = -15.0  # wanted-link margin at which a second transmitter no longer matters


def _collinear() -> TabulatedAntenna:
    """Omnidirectional 6 dBi station antenna, 27 degree vertical beam tilted 5 degrees up, -12 dBi floor (ITU-R F.1336 style)."""
    el = np.arange(-90.0, 91.0)
    gain = np.maximum(6.0 - 12.0 * ((el - 5.0) / 27.0) ** 2, -12.0)
    return TabulatedAntenna.from_gain(np.arange(0.0, 360.0, 30.0), el, np.repeat(gain[:, None], 12, axis=1))


COLLINEAR = _collinear()


@dataclass(frozen=True)
class BalloonMeshConfig:
    """Fleet, sites and radio settings. Powers are at the antenna port."""

    num_balloons: int = 25
    region_m: tuple[float, float] = (1_600_000.0, 1_000_000.0)  # east, north
    centre_lla: tuple[float, float, float] = (35.0, -100.0, 300.0)
    float_heights_m: tuple[float, float] = (18_000.0, 25_000.0)
    ground_stations_enu_m: tuple[tuple[float, float], ...] = ((-300_000.0, -60_000.0), (250_000.0, 80_000.0), (0.0, -250_000.0))
    mesh_power_w: float = 2.0
    mesh_required_snr_db: float = 10.0  # Eb/N0 for the burst telemetry
    slot_s: float = 0.06
    max_hops: int = 6
    downlink_power_w: float = 0.05
    lora: LoRaConfig = field(default_factory=lambda: LoRaConfig(sf=10, bw_hz=62_500.0, n_preamble=8))
    wind: LayeredWind = field(default_factory=LayeredWind.nominal)
    horizon_s: float = 120.0
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate the values that the frame format and motion model limit."""
        if not 1 <= self.num_balloons <= 200:  # noqa: PLR2004 - one byte for the origin
            raise ValueError("num_balloons must be 1..200")
        if self.max_hops < 1 or self.slot_s <= 0.0 or not self.ground_stations_enu_m:
            raise ValueError("max_hops and slot_s must be positive and at least one ground station is needed")


@dataclass(frozen=True)
class PositionReport:
    """One balloon's own position fix as carried through the mesh."""

    origin: int
    sequence: int
    lat_deg: float
    lon_deg: float
    height_m: float

    def pack(self) -> bytes:
        """Twelve bytes, big-endian."""
        return _REPORT.pack(self.origin, self.sequence & 0xFF, round(self.lat_deg * _DEG), round(self.lon_deg * _DEG), round(self.height_m / 2.0))


def decode_reports(payload: bytes) -> list[PositionReport]:
    """Reports in a mesh payload; the first is the sender's own."""
    if len(payload) % _REPORT.size:
        raise ValueError("payload is not a whole number of reports")
    return [PositionReport(o, s, lat / _DEG, lon / _DEG, 2.0 * h) for o, s, lat, lon, h in _REPORT.iter_unpack(payload)]


@dataclass(frozen=True)
class MeshNode:
    """Place of one balloon in the relay tree. ``hop`` is 1 for direct contact with the ground; ``None`` parent means isolated."""

    index: int
    hop: int | None
    parent: str | None
    link_margin_db: float
    slot: int | None


class BalloonMesh:
    """Fleet state shared by all radio systems of the scenario. Balloon ids are ``"B00"``, ``"B01"``, ...; stations ``"G0"``, ..."""

    def __init__(self, epoch: SimEpoch, config: BalloonMeshConfig | None = None) -> None:
        self.epoch = epoch
        self.config = cfg = config or BalloonMeshConfig()
        rng = np.random.default_rng(derive_seed(cfg.seed, "balloon_mesh", "fleet"))
        columns = max(1, round(math.sqrt(cfg.num_balloons * cfg.region_m[0] / cfg.region_m[1])))
        rows = math.ceil(cfg.num_balloons / columns)
        cells = rng.permutation(columns * rows)[: cfg.num_balloons]  # jittered grid: spread out, but not regular
        jitter = rng.uniform(-0.35, 0.35, (cfg.num_balloons, 2))
        east = (((cells % columns) + 0.5 + jitter[:, 0]) / columns - 0.5) * cfg.region_m[0]
        north = (((cells // columns) + 0.5 + jitter[:, 1]) / rows - 0.5) * cfg.region_m[1]
        height = rng.uniform(*cfg.float_heights_m, cfg.num_balloons)
        self.balloons: dict[str, Trajectory] = {}
        for i in range(cfg.num_balloons):
            lat, lon = self._offset(east[i], north[i])
            floating = BalloonTrajectory(
                (lat, lon, height[i] - 100.0),
                cfg.wind,
                float_height_m=height[i],
                bob_amplitude_m=float(rng.uniform(20.0, 80.0)),
                bob_phase_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
                launch_s=-600.0,
                horizon_s=cfg.horizon_s,
            )
            self.balloons[f"B{i:02d}"] = balloon_payload(floating, spin_rate_hz=float(rng.uniform(0.02, 0.2)), yaw_deg=float(rng.uniform(0.0, 360.0)), seed=derive_seed(cfg.seed, "payload", f"B{i:02d}"))
        self.stations: dict[str, Trajectory] = {f"G{j}": static_lla(*self._offset(*en), cfg.centre_lla[2] + 20.0) for j, en in enumerate(cfg.ground_stations_enu_m)}
        self.balloon_clocks = {b: self._clock("tcxo", b) for b in self.balloons}
        self.station_clocks = {g: self._clock("gpsdo", g) for g in self.stations}

    def _offset(self, east_m: float, north_m: float) -> tuple[float, float]:
        lat0, lon0, _ = self.config.centre_lla
        lat = lat0 + math.degrees(north_m / 6_371_000.0)
        return lat, lon0 + math.degrees(east_m / (6_371_000.0 * math.cos(math.radians(lat))))

    def _clock(self, kind: str, name: str) -> ClockModel:
        """GNSS-disciplined time (8 ns rms) on a TCXO in the balloon and an OCXO-class standard on the ground."""
        seed = derive_seed(self.config.seed, "clock", name)
        return ClockModel.from_preset(kind, seed=seed, horizon_s=self.config.horizon_s, disciplined=True, offset_sigma_s=8e-9)

    def position(self, node: str, t_s: float = 0.0) -> np.ndarray:
        """ECEF position of a balloon payload or ground station."""
        return (self.balloons | self.stations)[node].state_ecef(np.array([float(t_s)]))[0][0]

    # ------------------------------------------------------------------ mesh

    def mesh_snr_db(self, a: str, b: str, t_s: float = 0.0, *, clearance_m: float = 0.0) -> float:
        """Free-space Eb/N0 of the mesh link ``a -> b`` with dipoles aloft; ``-inf`` below the horizon.

        The straight ray must pass ``clearance_m`` above the smooth ellipsoidal ground (negative: that far below still counts).
        A station's own height above the ground is allowed for, so there a positive clearance only means a level or rising ray.
        """
        cfg, p, q = self.config, self.position(a, t_s), self.position(b, t_s)
        d = p - q
        dist = float(np.linalg.norm(d))
        gain = 2.15
        squash = np.array([1.0, 1.0, WGS84_A_M / WGS84_B_M])  # ellipsoid to sphere, straight lines to straight lines
        lowest_m = float(segment_min_radius((p * squash)[None], (q * squash)[None])[0]) - WGS84_A_M - cfg.centre_lla[2]
        if b in self.stations:
            lla = ecef_to_lla(q)
            elevation = math.asin(float(enu_rotation(lla[0], lla[1])[2] @ d) / dist)
            if elevation < 0.0 and lowest_m < clearance_m:
                return -math.inf
            gain = float(gain_dbi(COLLINEAR.field(np.array([[math.cos(elevation), 0.0, math.sin(elevation)]]), MESH_CARRIER_HZ))[0])
        elif lowest_m < clearance_m:
            return -math.inf
        noise = thermal_noise_power_watts(TelemetryBurstConfig().bit_rate_hz, noise_figure_db=_NOISE_FIGURE_DB)
        fspl = 20.0 * math.log10(4.0 * math.pi * dist * MESH_CARRIER_HZ / C_LIGHT_MPS)
        return 10.0 * math.log10(cfg.mesh_power_w / noise) + 2.15 + gain - fspl

    @cached_property
    def nodes(self) -> dict[str, MeshNode]:
        """Relay tree by fewest hops, then best margin, and a slot plan without interference at any relay or station."""
        cfg, names = self.config, list(self.balloons)
        pairs = [(a, b) for a in names for b in (*names, *self.stations) if a != b]
        margin = {k: self.mesh_snr_db(*k, clearance_m=_CLEARANCE_M) - cfg.mesh_required_snr_db for k in pairs}
        heard = {k: self.mesh_snr_db(*k, clearance_m=-_CLEARANCE_M) - cfg.mesh_required_snr_db for k in pairs}
        hop: dict[str, int] = {}
        parent: dict[str, str] = {}
        reached = list(self.stations)
        for h in range(1, cfg.max_hops + 1):
            fresh = {a: max(reached, key=lambda b, a=a: margin[a, b]) for a in names if a not in hop and any(margin[a, b] >= 0.0 for b in reached)}
            hop |= dict.fromkeys(fresh, h)
            parent |= fresh
            reached = list(fresh)
        colour: dict[str, int] = {}
        for a in sorted(hop, key=lambda n: (hop[n], n)):  # greedy colouring: same slot only if neither disturbs the other's parent
            rivals = [b for b in colour if (hop[b] - hop[a]) % 3 == 0 and max(heard.get((a, parent[b]), -math.inf), heard.get((b, parent[a]), -math.inf)) > _INTERFERENCE_FLOOR_DB]
            colour[a] = next(c for c in range(len(names)) if c not in {colour[b] for b in rivals})
        return {
            a: MeshNode(i, hop.get(a), parent.get(a), margin[a, parent[a]] if a in parent else -math.inf, 3 * colour[a] + (hop[a] - 1) % 3 if a in hop else None)
            for i, a in enumerate(names)
        }

    @property
    def frame_s(self) -> float:
        """Duration of one slot frame."""
        slots = [n.slot for n in self.nodes.values() if n.slot is not None]
        return self.config.slot_s * 3 * (max(slots) // 3 + 1) if slots else self.config.slot_s

    def report(self, name: str, sequence: int, t_s: float) -> PositionReport:
        """Position a balloon would report from its GNSS receiver: truth plus 1.5 m of error per axis."""
        rng = np.random.default_rng(derive_seed(self.config.seed, "gnss_fix", name, sequence))
        lla = ecef_to_lla(self.position(name, t_s) + 1.5 * rng.standard_normal(3))
        return PositionReport(self.nodes[name].index, sequence, float(lla[0]), float(lla[1]), float(lla[2]))

    def mesh_traffic(self, num_frames: int) -> list[tuple[str, float, list[PositionReport]]]:
        """Schedule ``(sender, start time, reports)``. Every node sends its own report and those of its children received so far.

        Relaying assumes that scheduled links succeed (they have margin by construction); what a receiver really decodes comes
        from the IQ. At most 12 reports fit in a burst; the oldest wait for the next frame.
        """
        order = sorted((n for n in self.nodes if self.nodes[n].slot is not None), key=lambda n: self.nodes[n].slot)
        queue: dict[str, list[PositionReport]] = {n: [] for n in order}
        out = []
        for f in range(num_frames):
            for name in order:
                node = self.nodes[name]
                start = f * self.frame_s + node.slot * self.config.slot_s
                relayed, queue[name] = queue[name][: _MAX_REPORTS - 1], queue[name][_MAX_REPORTS - 1 :]
                reports = [self.report(name, f, start), *relayed]
                out.append((name, start, reports))
                if node.parent in queue:
                    queue[node.parent] += reports
        return out

    def mesh_scene(self, receivers: Sequence[str], *, num_frames: int = 1, rate_hz: float = 4.0e6, **scene_options: object) -> WorldScene:
        """Mesh band as heard by any balloons or ground stations. ``scene_options`` go to :class:`WorldScene`.

        A balloon does not hear its own bursts (the scene lists that link as ``co_located``); all others do.
        """
        top = max(ecef_to_lla(self.position(b))[2] for b in self.balloons) - self.config.centre_lla[2]
        guard = 2.0 * math.sqrt(2.0 * 6_371_000.0 * (top + _CLEARANCE_M)) / C_LIGHT_MPS  # longest line of sight between two balloons
        bursts: dict[str, list[tuple[int, np.ndarray, float]]] = {}
        for name, start, reports in self.mesh_traffic(num_frames):
            wave = modulate_telemetry_burst(TelemetryHeader(self.nodes[name].index, round(start / self.config.slot_s) & 0xFFFF), b"".join(r.pack() for r in reports), rate_hz)
            count = math.ceil(wave.duration_s * rate_hz)
            if count / rate_hz + guard > self.config.slot_s:
                raise ValueError("slot_s is too short for a full burst")
            bursts.setdefault(name, []).append((round(start * rate_hz), wave.read(0, count), 0.0))
        dipole = Dipole()
        txs = [Transmitter(n, self.balloons[n], BurstWaveform(tuple(b), rate_hz), MESH_CARRIER_HZ, self.config.mesh_power_w, dipole, clock=self.balloon_clocks[n]) for n, b in bursts.items()]
        return self._scene(txs, receivers, Channel(MESH_CARRIER_HZ, rate_hz), COLLINEAR, num_frames * self.frame_s, scene_options)

    # ------------------------------------------------------------------ downlink

    def downlink_carrier_hz(self, name: str) -> float:
        """Channel of one balloon: the band divided evenly, at least one LoRa bandwidth apart."""
        lo, hi = DOWNLINK_BAND_HZ
        bw = self.config.lora.bw_hz
        count = min(self.config.num_balloons, int((hi - lo) / (1.5 * bw)))
        return lo + (hi - lo) * ((list(self.balloons).index(name) % count) + 0.5) / count

    def downlink_scene(self, names: Sequence[str], receivers: dict[str, Trajectory] | Sequence[str], *, duration_s: float, start_s: float = 0.0, channel_of: str | None = None, **scene_options: object) -> WorldScene:
        """LoRa packets of ``names`` heard by receivers tuned to the channel of ``channel_of`` (default: the first name).

        ``receivers`` are ground station ids, or new sites as ``{id: trajectory}`` with GPS-disciplined clocks.
        """
        rate = 4.0 * self.config.lora.bw_hz
        txs = []
        for name in names:
            packet = _lora_packet(self.config.lora, self.report(name, 0, start_s).pack())
            start = round(float(np.random.default_rng(derive_seed(self.config.seed, "downlink", name)).uniform(0.02, 0.05)) * packet[1])
            bursts = tuple((start + k * round(1.1 * packet[0].size), packet[0], 0.0) for k in range(math.ceil((start_s + duration_s) * packet[1] / (1.1 * packet[0].size))))
            txs.append(Transmitter(name, self.balloons[name], BurstWaveform(bursts, packet[1]), self.downlink_carrier_hz(name), self.config.downlink_power_w, Dipole(), clock=self.balloon_clocks[name]))
        return self._scene(txs, receivers, Channel(self.downlink_carrier_hz(channel_of or names[0]), rate), Dipole(), duration_s, {"start_s": start_s, **scene_options})

    # ------------------------------------------------------------------ navigation

    def gnss_scene(
        self,
        name: str,
        *,
        signals: Sequence[str] = ("GPS_L1CA",),
        duration_s: float = 0.02,
        start_s: float = 0.0,
        rate_hz: float | None = None,
        effects: Sequence[PropagationEffect] = (),
        scatter_models: Sequence[ScatterModel] = (),
        interferers: Sequence[Transmitter] = (),
        antenna: Antenna | None = None,
        max_satellites: int | None = None,
        elevation_mask_deg: float = -5.0,
        seed: int | None = None,
    ) -> WorldScene:
        """GNSS satellites as received by one balloon payload on a common carrier.

        Satellites follow nominal constellations; each transmits its real code and a navigation message with the orbit it flies.
        Transmit power is set so that a 0 dBi receiver on the ground gets the specified minimum at 5 degrees elevation. The
        default antenna is a zenith RHCP helix that swings with the payload. At float height the mask can be negative: the
        horizon lies about 5 degrees below the horizontal.
        """
        carriers = {gnss_carrier_hz(s) for s in signals}
        if len(carriers) != 1:
            raise ValueError("signals must share one carrier")
        carrier = carriers.pop()
        rate = rate_hz or max(GNSS_SIGNALS[s].min_rate_hz for s in signals)
        rx_path = self.balloons[name]
        txs: list[Transmitter] = []
        for signal in signals:
            spec = GNSS_SIGNALS[signal]
            if spec.system not in {"GPS", "GAL"}:
                raise ValueError(f"{signal}: the fleet scenario offers GPS and Galileo signals")
            sky = constellations.gps(self.epoch) if spec.system == "GPS" else constellations.galileo(self.epoch)
            view = visible_satellites(sky, rx_path, start_s, elevation_mask_deg)
            order = np.argsort(-view.look.elevation_deg[:, 0])[:max_satellites]
            height = 20_180_000.0 if spec.system == "GPS" else 23_222_000.0
            eirp = 10 ** (spec.min_power_dbw / 10.0) * (4.0 * math.pi * float(slant_range_m(height, 5.0)) * carrier / C_LIGHT_MPS) ** 2
            for sat in (view.satellites[i] for i in order):
                eph = sat.trajectory.ephemeris
                source = gnss_signal_source(signal, sat.ident, sample_rate_hz=rate, gps_seconds=self.epoch.gps_seconds, ephemeris=eph)
                txs.append(Transmitter(f"{signal}/{sat.name}", sat.trajectory, source, carrier, eirp, clock=broadcast_clock_model(eph, self.epoch.gps_seconds)))
        zenith = Mounted(antenna or QuadrifilarHelix(), pitch_deg=90.0)
        rx = Receiver(name, rx_path, (Channel(carrier, rate),), zenith, clock=self.balloon_clocks[name], noise_figure_db=1.5, antenna_temp_k=100.0)
        return WorldScene(
            self.epoch, [*txs, *interferers], [rx], duration_s=duration_s, start_s=start_s, effects=effects, scatter_models=scatter_models, surface_height_m=self.config.centre_lla[2], seed=self.config.seed if seed is None else seed
        )

    # ------------------------------------------------------------------ helpers

    def _scene(self, txs: list[Transmitter], receivers: dict[str, Trajectory] | Sequence[str], channel: Channel, antenna: Antenna, duration_s: float, options: dict) -> WorldScene:
        sites = receivers if isinstance(receivers, dict) else {r: (self.balloons | self.stations)[r] for r in receivers}
        clocks = self.balloon_clocks | self.station_clocks
        rxs = [
            Receiver(r, path, (channel,), Dipole() if r in self.balloons else antenna, attitude=None if r in self.balloons else FixedAttitude(), clock=clocks.get(r) or self._clock("gpsdo", r), noise_figure_db=_NOISE_FIGURE_DB)
            for r, path in sites.items()
        ]
        return WorldScene(self.epoch, txs, rxs, duration_s=duration_s, **{"surface_height_m": self.config.centre_lla[2], "seed": self.config.seed, **options})


def _lora_packet(template: LoRaConfig, payload: bytes) -> tuple[np.ndarray, float]:
    """One unit-power packet and its sample rate."""
    emitter = LoRaCSSEmitter("packet", replace(template, payload=payload, amplitude=1.0, noise_std=0.0, burst_period_s=0.0))
    clock = SessionClock()
    rate = emitter.native_sample_rate_hz
    count = 4 * (1 << template.sf) * template.oversample * (len(payload) * 2 + template.n_preamble + 16)
    iq, _, events = emitter.render_block(0, count, emitter.initial_state(0), clock)
    on = np.flatnonzero(np.abs(iq) > 0.0)
    gap = np.flatnonzero(np.diff(on) > 1)
    if not events:
        raise ValueError("no packet rendered")
    return iq[on[0] : (on[gap[0]] if gap.size else on[-1]) + 1], rate


def locate_balloon(scene: WorldScene, captures: dict[str, Capture], target: str, *, surface_n_units: float = 315.0, position_sigma_m: float = 1.0) -> Solution:
    """Position a balloon from ground IQ alone by TDOA and FDOA against the strongest receiver.

    ``captures`` maps receiver ids to captures of the target's channel. The search windows come from the horizon distance, not
    from the truth. Refraction is removed with an exponential atmosphere of ``surface_n_units``. Each TDOA's standard
    deviation combines the measured one with 8 ns clocks at both receivers and ``position_sigma_m``; FDOA fixes the velocity.
    Position and velocity are those in the middle of the record.
    """
    names = list(captures)
    if len(names) < 4:  # noqa: PLR2004
        raise ValueError("at least four receivers are needed for a three-dimensional fix")
    ref = max(names, key=lambda r: float(np.mean(np.abs(captures[r].iq) ** 2)) / captures[r].noise_power_w)
    others = [r for r in names if r != ref]
    cap = captures[ref]
    receivers = [scene.receivers[r].trajectory for r in (ref, *others)]
    bw = min(cap.rate_hz, scene.transmitters[target].waveform.sample_rate_hz)
    first = Receivers.from_trajectories(receivers, scene.start_s)
    base = np.linalg.norm(first.position_ecef_m - first.position_ecef_m[0], axis=1) / C_LIGHT_MPS
    estimates = [
        estimate_delay_doppler(captures[r].iq[0], cap.iq[0], cap.rate_hz, carrier_hz=cap.center_hz, delay_range_s=(-base[k + 1] - 5e-6, base[k + 1] + 5e-6), doppler_range_hz=(-120.0, 120.0), band_hz=(-0.5 * bw, 0.5 * bw))
        for k, r in enumerate(others)
    ]
    t = scene.start_s + estimates[0].epoch_s
    rx = replace(Receivers.from_trajectories(receivers, t), time_s=np.zeros(len(receivers)))  # the solver's state refers to time zero
    clock = 8e-9 * math.sqrt(2.0)
    sigma = [math.hypot(math.sqrt(e.cov[0, 0]), clock, position_sigma_m / C_LIGHT_MPS) for e in estimates]
    tdoa = np.diag(np.square(sigma)) + 0.5 * clock**2 * (1.0 - np.eye(len(sigma)))  # the reference clock is common to all pairs
    vacuum = stack(
        observe(rx, "tdoa", [e.delay_s for e in estimates], cov=tdoa, carrier_hz=cap.center_hz),
        observe(rx, "fdoa", [e.doppler_hz for e in estimates], sigma=[math.hypot(math.sqrt(e.cov[1, 1]), 0.02) for e in estimates], carrier_hz=cap.center_hz),
    )
    free = ("position", "velocity")
    coarse = locate(vacuum, free=free, heights_m=(5e3, 15e3, 25e3))
    starts = np.array([s.state for s in (coarse, *coarse.alternatives)])  # refraction moves each solution by tens of metres only
    return locate(replace(vacuum, excess_delay=lambda a, b: exponential_excess_delay(a, b, surface_n_units=surface_n_units)), free=free, initial=starts)
