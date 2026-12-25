"""The spectrum of a region: broadcast stations over hundreds of kilometres of weather, and aircraft transponders above them.

:class:`RegionalSpectrum` answers two questions with the same physics: which stations a receiver hears and how strongly
(:meth:`RegionalSpectrum.levels`, no IQ needed), and what its antenna port delivers (:meth:`RegionalSpectrum.scene`). The atmosphere
profile controls the field beyond the horizon, so the same region can be compared on a normal day, when turbulence scatters a little
power over it, and under a duct, which carries distant stations at nearly free-space strength.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from torchsig.protocols.aviation.adsb import encode_adsb_airborne_position, encode_adsb_ident
from torchsig.sessions.clock import derive_seed
from torchsig.world.antennas import Dipole, Isotropic
from torchsig.world.atmosphere import DuctingEffect, TroposphereEffect
from torchsig.world.atmosphere.profile import AtmosphereProfile, standard_atmosphere
from torchsig.world.atmosphere.troposcatter import Troposcatter
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import BurstWaveform
from torchsig.world.frames import ecef_to_lla, enu_to_ecef
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import WaypointTrajectory, static_lla

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torchsig.world.catalogs import Station, Stations
    from torchsig.world.contracts import Trajectory
    from torchsig.world.epoch import SimEpoch

__all__ = ["RegionalSpectrum", "Squitter", "StationLevel"]

_ADSB_HZ = 1090e6
_ADSB_RATE_HZ = 8e6
_PREAMBLE = (1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0)
_FOOT_M = 0.3048


@dataclass(frozen=True)
class StationLevel:
    """Received level of one station at one receiver."""

    station: Station
    distance_m: float
    level_dbm: float


@dataclass(frozen=True)
class Squitter:
    """One transponder message: true transmit time and its 112 bits."""

    aircraft: str
    icao24: int
    time_s: float
    kind: str
    bits: np.ndarray


@dataclass
class RegionalSpectrum:
    """Stations, receivers and air traffic of a region under one atmosphere.

    ``receivers`` maps names to geodetic positions (deg, deg, m) or trajectories. ``profile`` must start at the ground height of
    the region, ``origin_lla[2]``. ``aircraft`` airliners cross the region on straight tracks at 5 to 12 km.
    """

    epoch: SimEpoch
    stations: Stations
    receivers: Mapping[str, tuple[float, float, float] | Trajectory]
    origin_lla: tuple[float, float, float] = (35.0, -100.0, 300.0)
    profile: AtmosphereProfile | None = None
    aircraft: int = 20
    radius_m: float = 250_000.0
    seed: int = 0
    noise_figure_db: float = 6.0
    traffic: dict[str, WaypointTrajectory] = field(init=False)

    def __post_init__(self) -> None:
        """Place the receivers and draw the air traffic."""
        self.profile = self.profile or standard_atmosphere(self.origin_lla[2])
        self._where = {n: static_lla(*p) if isinstance(p, tuple) else p for n, p in self.receivers.items()}
        rng = np.random.default_rng(derive_seed(self.seed, "regional", "traffic"))
        self.traffic = {}
        for k in range(self.aircraft):
            r, a, heading = self.radius_m * math.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * np.pi), rng.uniform(0.0, 2.0 * np.pi)
            start = np.array([r * np.sin(a), r * np.cos(a), 0.0])
            ends = ecef_to_lla(enu_to_ecef(np.stack([start, start + 50e3 * np.array([np.sin(heading), np.cos(heading), 0.0])]), self.origin_lla))
            level = 1000 * rng.integers(17, 40) * _FOOT_M
            self.traffic[f"AC{k:03d}"] = WaypointTrajectory.at_speed([(*p[:2], level) for p in ends.tolist()], rng.uniform(180.0, 260.0))

    @property
    def effects(self) -> tuple[TroposphereEffect, DuctingEffect]:
        """Refraction delay, and field strength near and beyond the horizon, from one profile."""
        return TroposphereEffect(self.profile), DuctingEffect(self.profile)

    def _scene(self, transmitters: Sequence[Transmitter], receivers: Sequence[Receiver], duration_s: float, start_s: float) -> WorldScene:
        return WorldScene(self.epoch, transmitters, receivers, duration_s=duration_s, start_s=start_s, effects=self.effects, scatter_models=[Troposcatter(self.origin_lla[2], seed=self.seed)], surface_height_m=self.origin_lla[2], seed=self.seed)

    def _receiver(self, name: str, center_hz: float, rate_hz: float, antenna: object) -> Receiver:
        clock = ClockModel.from_preset("gpsdo", seed=derive_seed(self.seed, "receiver", name) % 2**31, disciplined=True)
        return Receiver(name, self._where[name], (Channel(center_hz, rate_hz),), antenna, clock=clock, noise_figure_db=self.noise_figure_db)

    def scene(self, names: Sequence[str], center_hz: float, rate_hz: float, *, duration_s: float, start_s: float = 0.0, max_stations: int | None = None) -> WorldScene:
        """Everything the stations put into one tuned band at the named receivers (``max_stations``: the strongest there)."""
        chosen = [s for s in self.stations if abs(s.carrier_hz - center_hz) < 0.5 * (rate_hz + s.bandwidth_hz)]
        if max_stations is not None and len(chosen) > max_stations:
            band = replace(self.stations, stations=tuple(chosen))
            best = {s.id: max((x.level_dbm for n in names for x in self.levels(n, band) if x.station is s), default=-math.inf) for s in chosen}
            chosen = sorted(chosen, key=lambda s: -best[s.id])[:max_stations]
        receivers = [self._receiver(n, center_hz, rate_hz, Isotropic("+45")) for n in names]  # hears H, V and circular stations alike
        return self._scene([s.transmitter(seed=self.seed) for s in chosen], receivers, duration_s, start_s)

    def levels(self, name: str, stations: Stations | None = None) -> list[StationLevel]:
        """Stations by received power, strongest first, including those far beyond the horizon."""
        stations = self.stations if stations is None else stations
        if not len(stations):
            return []
        silent = BurstWaveform((), 1e6)
        tx = [s.transmitter(waveform=silent) for s in stations]
        scene = self._scene(tx, [self._receiver(name, stations.stations[0].carrier_hz, 1e12, Isotropic("+45"))], 1e-3, 0.0)
        links = scene.truth(np.zeros(1)).links
        here = self._where[name].state_ecef(np.zeros(1))[0][0]
        out = []
        for s in stations:
            link = links.get((s.id, name))
            level = -math.inf if link is None else float(link.rssi_dbm[0])
            out.append(StationLevel(s, float(np.linalg.norm(np.array(s.position.position_ecef_m) - here)), level))
        return sorted(out, key=lambda x: -x.level_dbm)

    def squitters(self, start_s: float, stop_s: float) -> list[Squitter]:
        """Transponder messages in a time window: two positions a second and identity every 5 s.

        Successive intervals stay within the 0.4 to 0.6 s and 4.8 to 5.2 s of RTCA DO-260. Times lie on the 8 MS/s waveform grid,
        so ``time_s`` is exactly the instant at which the first preamble pulse rises through half amplitude at the antenna.
        """
        out = []
        for k, (name, path) in enumerate(self.traffic.items()):
            icao = 0xA00000 + derive_seed(self.seed, "icao", name) % 0xFFFFF
            for kind, period, jitter in (("position", 0.5, 0.05), ("identity", 5.0, 0.1)):
                first = np.random.default_rng(derive_seed(self.seed, "squitter", f"{name}/{kind}")).uniform(0.0, period)
                for n in range(math.floor((start_s - first) / period) - 1, math.ceil((stop_s - first) / period) + 2):
                    if n < 0:
                        continue
                    t = first + n * period + np.random.default_rng(derive_seed(self.seed, f"{name}/{kind}", n)).uniform(-jitter, jitter)
                    t = round(t * _ADSB_RATE_HZ) / _ADSB_RATE_HZ
                    if not start_s <= t < stop_s or t < 0.0:
                        continue
                    if kind == "identity":
                        bits = encode_adsb_ident(icao, callsign=f"SIM{k:03d}")
                    else:
                        lat, lon, height = ecef_to_lla(path.state_ecef(np.array([t]))[0])[0]
                        bits = encode_adsb_airborne_position(icao, altitude_ft=height / _FOOT_M, lat_deg=lat, lon_deg=lon, odd=bool(n % 2))
                    out.append(Squitter(name, icao, t, kind, bits))
        return sorted(out, key=lambda s: s.time_s)

    def aviation_scene(self, names: Sequence[str], *, duration_s: float, start_s: float = 0.0, rate_hz: float = _ADSB_RATE_HZ) -> WorldScene:
        """1090 MHz with every aircraft in the region: near-far spread, overlapping messages, Doppler and 50 ppm-class carriers."""
        messages = self.squitters(max(0.0, start_s - 5e-3), start_s + duration_s)
        by_name: dict[str, list[Squitter]] = {}
        for m in messages:
            by_name.setdefault(m.aircraft, []).append(m)
        transmitters = []
        for name, own in by_name.items():
            rng = np.random.default_rng(derive_seed(self.seed, "transponder", name))
            # RTCA DO-260 class A3: 200 W typical at the antenna; carrier 1090 +/- 1 MHz, modern units within tens of kHz
            offset = rng.uniform(-50e3, 50e3)
            bursts = [(round(m.time_s * _ADSB_RATE_HZ), mode_s_waveform(m.bits, rng.uniform(0.0, 2.0 * np.pi)), 0.0) for m in own]
            transmitters.append(Transmitter(name, self.traffic[name], BurstWaveform(bursts, _ADSB_RATE_HZ), _ADSB_HZ + offset, 200.0, Isotropic("V")))
        return self._scene(transmitters, [self._receiver(n, _ADSB_HZ, rate_hz, Dipole()) for n in names], duration_s, start_s)


def mode_s_waveform(bits: np.ndarray, phase: float) -> np.ndarray:
    """Mode S pulses at 8 MS/s, 0.5 us wide at half amplitude, unit peak power; the first rises through one half at sample 0.

    Edges take about 0.17 us (10 to 90 %), a little slower than the 0.05 to 0.1 us of ICAO Annex 10 vol. IV, 3.1.2.2.
    """
    pairs = np.stack([bits, 1 - np.asarray(bits)], axis=1).ravel()
    chips = np.repeat(np.concatenate([_PREAMBLE, pairs]).astype(np.float64), round(_ADSB_RATE_HZ * 0.5e-6))
    return (np.convolve(chips, [0.5, 0.5]) * np.exp(1j * phase)).astype(np.complex64)
