"""Indoor location beacons: a tag found over Bluetooth LE is handed to UWB ranging, in a room with walls and people.

:class:`BeaconRoom` runs the message exchange of :mod:`torchsig.protocols.uwb.session`, renders every packet at every listener as
IQ (light time, link budget at the legal UWB power, first-order wall reflections, body blockage, independent oscillators)
and measures like the devices would: the session parameters come from the decoded LE advertisement, the ranges from UWB
first-path times, the tag's track from those ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from torchsig.protocols.bluetooth.le_link import channel_center_hz, parse_ad
from torchsig.protocols.bluetooth.le_phy import receive_le
from torchsig.protocols.uwb.channel import body_blockage
from torchsig.protocols.uwb.phy import HrpConfig, emission_levels
from torchsig.protocols.uwb.receiver import receive
from torchsig.protocols.uwb.session import Device, HandoffSession, UwbSessionParameters, build_handoff_session, twr_ranges
from torchsig.world.antennas import Isotropic
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, BurstWaveform, PathTrack, StaticTrajectory
from torchsig.world.frames import enu_rotation, enu_to_ecef, unit
from torchsig.world.occlusion.rough_surface import fresnel_reflection
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torchsig.protocols.uwb.session import SessionEvent
    from torchsig.world.epoch import SimEpoch

__all__ = ["BeaconRoom", "PositionFix", "RoomReflections", "Walk"]

_BLE_RATE_HZ = 8e6
_LEAD_S = {"ble": 20e-6, "uwb": 80e-6}  # the UWB ranging marker follows a preamble of about 73 us
_TAIL_S = 40e-6


@dataclass(frozen=True)
class Walk:
    """Constant-speed walk through ``points_m`` ``(K, 3)`` in the room's east-north-up frame, resting at both ends."""

    points_m: tuple[tuple[float, float, float], ...]
    speed_mps: float
    origin_lla: tuple[float, float, float]

    def enu(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Room coordinates and velocity."""
        p = np.asarray(self.points_m, dtype=np.float64)
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        if len(p) == 1:
            return np.repeat(p, t.size, axis=0), np.zeros((t.size, 3))
        legs = np.diff(p, axis=0)
        ends = np.concatenate([[0.0], np.cumsum(np.linalg.norm(legs, axis=1))]) / self.speed_mps
        pos = np.stack([np.interp(t, ends, p[:, i]) for i in range(3)], axis=1)
        leg = np.clip(np.searchsorted(ends, t, side="right") - 1, 0, len(legs) - 1)
        vel = self.speed_mps * unit(legs)[leg] * ((t >= 0.0) & (t < ends[-1]))[:, None]
        return pos, vel

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :class:`~torchsig.world.contracts.Trajectory`."""
        pos, vel = self.enu(t_s)
        return enu_to_ecef(pos, self.origin_lla), enu_to_ecef(vel, self.origin_lla, vector=True)


@dataclass(frozen=True)
class RoomReflections:
    """Scene scatter model: first-order reflections in a box room and diffraction around people.

    The room spans ``(0, 0, 0)`` to ``size_m`` in the east-north-up frame at ``origin_lla``; its six faces are smooth half-spaces of
    relative ``permittivity`` (default: concrete at 6.5 GHz, ITU-R P.2040-3 table 3). ``people`` are upright absorbing strips; each acts on
    the direct path only, and people do not shadow each other's diffraction.
    """

    size_m: tuple[float, float, float]
    origin_lla: tuple[float, float, float]
    permittivity: complex = 5.24 - 0.55j
    people: tuple[Walk, ...] = ()
    person_width_m: float = 0.4

    def __call__(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float) -> list[PathTrack]:
        """Reflected tracks, plus the change that each person makes to the direct path."""
        a, b = (n.trajectory.state_ecef(t_s)[0] for n in (tx, rx))  # light time inside a room is far below any knot spacing
        axes = enu_rotation(*self.origin_lla[:2])
        base = enu_to_ecef(np.zeros(3), self.origin_lla)
        lam = C_LIGHT_MPS / carrier_hz
        out = []
        for axis in range(3):
            for wall in (0.0, self.size_m[axis]):
                normal = axes[axis]
                level = base @ normal + wall
                image = a + 2.0 * (level - a @ normal)[:, None] * normal
                path = b - image
                r = np.linalg.norm(path, axis=1)
                k_out = path / r[:, None]
                k_in = k_out - 2.0 * (k_out @ normal)[:, None] * normal
                e_in = scene.antenna_field(tx, t_s, k_in, carrier_hz)
                side = np.cross(k_in, normal)
                side = unit(np.where(np.linalg.norm(side, axis=1, keepdims=True) < 1e-9, axes[(axis + 1) % 3], side))  # noqa: PLR2004
                in_plane = np.cross(side, k_in)
                tm, te = fresnel_reflection(self.permittivity, np.arcsin(np.clip(np.abs(k_out @ normal), 0.0, 1.0)))
                mirrored = 2.0 * (in_plane @ normal)[:, None] * normal - in_plane
                e_out = (te * np.sum(e_in * side, axis=1))[:, None] * side + (tm * np.sum(e_in * in_plane, axis=1))[:, None] * mirrored
                gain = lam / (4.0 * np.pi * r) * np.sum(scene.antenna_field(rx, t_s, -k_out, carrier_hz) * e_out, axis=1)
                out.append(PathTrack("wall", f"wall{axis}{int(wall > 0)}", t_s, r / C_LIGHT_MPS, gain, aoa_ecef=-k_out, aod_ecef=k_in))
        if np.array_equal(a, b):  # one device hears its own echoes; there is no direct path to block
            return out
        for i, person in enumerate(self.people):
            out += self._blocked(scene, tx, rx, t_s, carrier_hz, a, b, (axes, base), person, i)
        return out

    def _blocked(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float, a: np.ndarray, b: np.ndarray, frame: tuple[np.ndarray, np.ndarray], person: Walk, index: int) -> list[PathTrack]:
        axes, base = frame
        r = np.linalg.norm(b - a, axis=1)
        u = (b - a) / r[:, None]
        direct = PathTrack("person", f"person{index}", t_s, r / C_LIGHT_MPS, (C_LIGHT_MPS / carrier_hz / (4.0 * np.pi * r)).astype(np.complex128), aoa_ecef=-u, aod_ecef=u)
        direct = scene.with_antennas(tx, rx, direct, mirror=False)
        plan = [((p - base) @ axes.T)[:, :2] for p in (a, b)]
        body = person.enu(t_s)[0][:, :2]
        taps = [body_blockage(plan[0][n], plan[1][n], body[n], carrier_hz, width_m=self.person_width_m) for n in range(len(t_s))]
        edges = np.zeros((len(t_s), 2), dtype=np.complex128)
        detour = np.zeros((len(t_s), 2))
        for n, c in enumerate(taps):
            late = c.delay_s > 0.0
            edges[n, : late.sum()], detour[n, : late.sum()] = c.gain[late], c.delay_s[late]
        # The scene already has the free-space path (a tap at zero delay); take it away while the person stands in it. The step
        # at the shadow boundary is matched by the opposite step of the edge wave, which has no excess delay there.
        remove = np.array([np.sum(c.gain[c.delay_s == 0.0].real) - 1.0 for c in taps])
        out = [replace(direct, path_id=f"person{index}/direct", gain=direct.gain * remove)]
        return out + [replace(direct, path_id=f"person{index}/edge{k}", delay_s=direct.delay_s + detour[:, k], gain=direct.gain * edges[:, k]) for k in (0, 1)]


@dataclass(frozen=True)
class PositionFix:
    """Tag position in room coordinates from one ranging block, with truth at the poll and the ranges used (metres)."""

    block: int
    position_m: np.ndarray
    truth_m: np.ndarray
    ranges_m: dict[str, float]

    @property
    def error_m(self) -> float:
        """Horizontal error."""
        return float(np.linalg.norm((self.position_m - self.truth_m)[:2]))


@dataclass
class BeaconRoom:
    """Anchors at fixed room positions and one walking tag. Clocks default to independent 20 ppm crystals."""

    epoch: SimEpoch
    anchors_m: Mapping[str, tuple[float, float, float]]
    tag: Walk
    size_m: tuple[float, float, float] = (12.0, 8.0, 3.0)
    people: Sequence[Walk] = ()
    reflections: bool = True
    parameters: UwbSessionParameters = field(default_factory=lambda: UwbSessionParameters(phy=HrpConfig(sts_config=1, sts_key=bytes(range(16))), blocks=3))
    seed: int = 0
    session: HandoffSession = field(init=False)
    clocks: dict[str, ClockModel] = field(init=False)

    def __post_init__(self) -> None:
        """Draw the oscillators and run the message exchange."""
        rng = np.random.default_rng(self.seed)
        horizon = 1.0 + self.parameters.blocks * self.parameters.block_ms * 1e-3
        self.clocks = {n: ClockModel(offset_s=rng.uniform(-5e-3, 5e-3), ffo=rng.uniform(-20e-6, 20e-6), white_fm_adev_1s=1e-10, random_walk_fm=1e-10, seed=self.seed + i, horizon_s=horizon) for i, n in enumerate(("tag", *self.anchors_m))}
        origin = self.tag.origin_lla
        self._paths = {n: StaticTrajectory(tuple(enu_to_ecef(np.asarray(p, dtype=np.float64), origin))) for n, p in self.anchors_m.items()} | {"tag": self.tag}
        devices = {n: Device(n, self._paths[n], c) for n, c in self.clocks.items()}
        self.session = build_handoff_session(devices.pop("tag"), list(devices.values()), self.parameters, discovery="extended", start_s=0.02, seed=self.seed)
        burst = self.session.radios["tag", "uwb"].bursts[0][1]
        uwb_w = 1e-3 * 10 ** (emission_levels(burst, self.session.radios["tag", "uwb"].sample_rate_hz)["max_eirp_dbm"] / 10)
        self._tx = {k: Transmitter("/".join(k), self._paths[k[0]], BurstWaveform(r.bursts, r.sample_rate_hz), r.carrier_hz, 1e-3 if k[1] == "ble" else uwb_w, Isotropic("V"), clock=self.clocks[k[0]]) for k, r in self.session.radios.items()}

    def scene(self, event: SessionEvent, receiver: str) -> WorldScene:
        """Window around one packet at one listener; the listener's own transmitters are off (radios are half duplex)."""
        band = event.band
        channel = Channel(channel_center_hz(event.channel), _BLE_RATE_HZ) if band == "ble" else Channel(self.parameters.phy.center_hz, self.session.radios["tag", "uwb"].sample_rate_hz)
        transmitters = [t for (name, b), t in self._tx.items() if name != receiver and b == band]
        rx = Receiver(receiver, self._paths[receiver], (channel,), Isotropic("V"), clock=self.clocks[receiver], noise_figure_db=6.0)
        models = [RoomReflections(self.size_m, self.tag.origin_lla, people=tuple(self.people))] if self.reflections else []
        begin = self.session.arrival_reading_s(event, receiver) - _LEAD_S[band]
        return WorldScene(self.epoch, transmitters, [rx], start_s=begin, duration_s=event.air_time_s + _TAIL_S, scatter_models=models, surface_height_m=self.tag.origin_lla[2] - 100.0, seed=self.seed)

    def discover(self, anchor: str) -> UwbSessionParameters | None:
        """Session parameters as ``anchor`` decodes them from the tag's LE advertisement; ``None`` if the packet fails."""
        event = next(e for e in self.session.events if e.kind == "AUX_ADV_IND")
        heard = receive_le(self.scene(event, anchor).capture(anchor).iq[0], _BLE_RATE_HZ, event.channel)
        if not heard.crc_ok:
            return None
        ((_, value),) = parse_ad(heard.pdu[3 + (heard.pdu[2] & 0x3F) :])
        return UwbSessionParameters.decode(value[2:])

    def range_blocks(self) -> list[dict[str, float | str | int]]:
        """Two-way ranges measured from IQ, with the parameters each anchor learnt over LE. Lost packets drop their range."""
        learnt = {a: self.discover(a) for a in self.anchors_m} | {"tag": self.parameters}
        arrivals, offsets = {}, {}
        for event in self.session.events:
            if event.band != "uwb" or event.kind == "report":
                continue
            for listener in self.anchors_m if event.device == "tag" else ("tag",):
                if learnt[listener] is None:
                    continue
                cap = self.scene(event, listener).capture(listener)
                got = receive(cap.iq[0], learnt[listener].frame_config(event.block, event.slot))
                if got.detected and got.fcs_ok:
                    arrivals[listener, event] = (cap.start_index + got.toa_sample) / cap.rate_hz
                    offsets[listener, event] = got.clock_offset
        complete = [a for a in self.anchors_m if all((listener, e) in arrivals for e in self.session.events if e.kind in ("poll", "response", "final") for listener in (("tag",) if e.device == a else (a,) if e.device == "tag" else ()))]
        kept = replace(self.session, events=tuple(e for e in self.session.events if e.device == "tag" or e.device in complete))
        return twr_ranges(kept, arrivals, offsets)

    def track(self, ranges: Sequence[Mapping[str, float | str | int]] | None = None, *, height_m: float | None = None) -> list[PositionFix]:
        """One horizontal fix per block from at least three ranges, at the tag's known height, robust to a blocked anchor."""
        rows = self.range_blocks() if ranges is None else ranges
        height = float(self.tag.points_m[0][2]) if height_m is None else height_m
        out = []
        for block in sorted({r["block"] for r in rows}):
            got = {r["anchor"]: float(r.get("ds_m", r.get("ss_corrected_m", np.nan))) for r in rows if r["block"] == block}
            if len(got) < 3:  # noqa: PLR2004
                continue
            sites, measured = np.array([self.anchors_m[a] for a in got]), np.array(list(got.values()))

            def residual(xy: np.ndarray, sites: np.ndarray = sites, measured: np.ndarray = measured) -> np.ndarray:
                return np.linalg.norm(np.array([*xy, height]) - sites, axis=1) - measured

            fit = least_squares(residual, sites[:, :2].mean(axis=0), loss="soft_l1", f_scale=0.05)
            poll = next(e for e in self.session.events if e.kind == "poll" and e.block == block)
            out.append(PositionFix(block, np.array([*fit.x, height]), self.tag.enu(poll.marker_time_s)[0][0], got))
        return out
