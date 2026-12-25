"""Nominal synthetic satellite constellations built from published design parameters, and batched visibility.

Nothing here is a real ephemeris: planes and slots follow the design documents, but the absolute phase of every system
except GPS and Galileo is arbitrary, and satellites carry no manoeuvres or real clock values. GNSS satellites are
:class:`~torchsig.world.orbits.broadcast_ephemeris.KeplerEphemeris` objects with a reference epoch on the two-hour grid of
their system time, so a navigation message can carry the orbit being flown to within its field resolution; all others are
SGP4 mean elements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from torchsig.world.epoch import SECONDS_PER_WEEK, SimEpoch
from torchsig.world.orbits.broadcast_ephemeris import SYSTEM_CONSTANTS, BroadcastTrajectory, KeplerEphemeris
from torchsig.world.orbits.gnsstime import calendar_to_gps
from torchsig.world.orbits.tle import MeanElements, Sgp4Batch, Sgp4Trajectory
from torchsig.world.orbits.visibility import LookAngles, earth_clear, look_angles

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from torchsig.world.contracts import Trajectory

__all__ = [
    "GEO_WEATHER_SLOTS",
    "GLONASS_CHANNELS",
    "SBAS_SLOTS",
    "STARLINK_GEN1_SHELLS",
    "Constellation",
    "Satellite",
    "VisibleSatellites",
    "beidou",
    "circular_shell",
    "from_elements",
    "from_ephemerides",
    "galileo",
    "geostationary",
    "glonass",
    "gps",
    "iridium",
    "iss",
    "molniya",
    "navic",
    "oneweb",
    "orbcomm",
    "polar_weather",
    "qzss",
    "sbas",
    "starlink",
    "sun_synchronous_inclination_deg",
    "visible_satellites",
    "walker",
    "weather_geo",
]

_MU, _RE_KM, _J2 = 398_600.8, 6378.135, 0.001082616  # WGS-72, matching SGP4
_J2_WGS84, _RE_WGS84_M = 1.08263e-3, 6_378_137.0
_SUN_RATE_DEG_DAY = 360.0 / 365.2421897
_TOE_GRID_S = 7200  # a multiple of the reference-time resolution of every message (8, 16, 60 or 300 s)

# GPS SPS Performance Standard, 5th edition (2020), Tables 3.2-1 and 3.2-2: slot -> (RAAN, argument of latitude) in
# degrees at GPS week 1930, second 0, where the Greenwich hour angle is 100.765 degrees.
_GPS_SLOTS = {
    "A1": (288.85, 239.54), "A2": (288.85, 133.20), "A3": (288.85, 343.09), "A4": (288.85, 13.22),
    "B1": (348.85, 52.37), "B2": (348.85, 144.75), "B3": (348.85, 281.39), "B4": (348.85, 175.79),
    "C1": (48.85, 83.29), "C2": (48.85, 343.21), "C3": (48.85, 311.08), "C4": (48.85, 212.97),
    "D1": (108.85, 106.64), "D2": (108.85, 236.86), "D3": (108.85, 6.57), "D4": (108.85, 138.77),
    "E1": (168.85, 168.46), "E2": (168.85, 274.01), "E3": (168.85, 37.48), "E4": (168.85, 305.10),
    "F1": (228.85, 210.30), "F2": (228.85, 316.64), "F3": (228.85, 76.62), "F4": (228.85, 106.76),
}  # fmt: skip
_GPS_EXPANDED = {
    "B1": (("B1F", 66.33), ("B1A", 37.77)), "D2": (("D2F", 254.09), ("D2A", 229.39)), "F2": (("F2F", 331.87), ("F2A", 305.43)),
    "A2": (("A2F", 144.40), ("A2A", 117.96)), "C4": (("C4F", 220.43), ("C4A", 195.73)), "E3": (("E3F", 52.08), ("E3A", 23.52)),
}  # fmt: skip
_GPS_EPOCH_S, _GPS_GHA_DEG = 1930 * SECONDS_PER_WEEK, 100.765

# European GNSS Service Centre reference constellation, 2016-11-21 00:00 UTC: plane A RAAN and mean anomaly of slot A05.
_GAL_EPOCH_S, _GAL_RAAN_A_DEG, _GAL_M_DEG = calendar_to_gps(2016, 11, 21)[0] + 17, 317.632, 0.153

# GLONASS FDMA channel of orbital slots 1..24 (antipodal satellites share a channel).
GLONASS_CHANNELS = (1, -4, 5, 6, 1, -4, 5, 6, -2, -7, 0, -1, -2, -7, 0, -1, 4, -3, 3, 2, 4, -3, 3, 2)

# GPS L1 C/A PRN code assignments, January 2026: PRN -> (system, east longitude of the orbital slot).
SBAS_SLOTS: dict[int, tuple[str, float]] = {
    121: ("EGNOS", -5.0), 122: ("SPAN", 143.5), 123: ("EGNOS", 31.5), 125: ("SDCM", -16.0), 127: ("GAGAN", 55.0),
    128: ("GAGAN", 83.0), 129: ("MSAS", 90.5), 130: ("BDSBAS", 140.0), 131: ("WAAS", -117.0), 132: ("GAGAN", 93.5),
    133: ("WAAS", -129.0), 134: ("KASS", 91.5), 135: ("WAAS", -125.0), 136: ("EGNOS", 5.0), 137: ("MSAS", 127.0),
    140: ("SDCM", 95.0), 141: ("SDCM", 167.0), 143: ("BDSBAS", 110.5), 144: ("BDSBAS", 80.0),
}  # fmt: skip

# Operational geostationary weather slots, east longitude in degrees (approximate; satellites are replaced and moved).
GEO_WEATHER_SLOTS = {
    "GOES-WEST": -137.0, "GOES-EAST": -75.2, "METEOSAT-0": 0.0, "METEOSAT-IODC": 45.5, "ELEKTRO-L": 76.0,
    "FENGYUN-4": 105.0, "GEO-KOMPSAT-2A": 128.2, "HIMAWARI": 140.7,
}  # fmt: skip

# First-generation shells of the April 2020 filing: (altitude km, inclination deg, planes, satellites per plane).
STARLINK_GEN1_SHELLS = ((550.0, 53.0, 72, 22), (540.0, 53.2, 72, 22), (570.0, 70.0, 36, 20), (560.0, 97.6, 6, 58), (560.0, 97.6, 4, 43))


@dataclass(frozen=True)
class Satellite:
    """One named satellite. ``ident`` is the PRN, slot or catalogue number (0 if none)."""

    name: str
    system: str
    trajectory: Trajectory
    ident: int = 0


@dataclass(frozen=True)
class Constellation:
    """Ordered set of satellites on one scenario time axis; join sets with ``+``."""

    satellites: tuple[Satellite, ...]

    def __len__(self) -> int:
        """Number of satellites."""
        return len(self.satellites)

    def __iter__(self) -> Iterator[Satellite]:
        """Iterate over satellites."""
        return iter(self.satellites)

    def __getitem__(self, key: int | str) -> Satellite:
        """Satellite by position or by name."""
        if isinstance(key, str):
            for sat in self.satellites:
                if sat.name == key:
                    return sat
            raise KeyError(key)
        return self.satellites[key]

    def __add__(self, other: Constellation) -> Constellation:
        """Concatenate two constellations."""
        return Constellation(self.satellites + other.satellites)

    @cached_property
    def _batches(self) -> list[tuple[np.ndarray, Sgp4Batch]]:
        """SGP4 members grouped by scenario epoch for fast evaluation."""
        groups: dict[SimEpoch, list[int]] = {}
        for i, sat in enumerate(self.satellites):
            if isinstance(sat.trajectory, Sgp4Trajectory):
                groups.setdefault(sat.trajectory.epoch, []).append(i)
        return [(np.array(idx), Sgp4Batch([self.satellites[i].trajectory.elements for i in idx], epoch)) for epoch, idx in groups.items()]

    def states_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF positions and velocities ``(S, K, 3)``; decayed SGP4 satellites are NaN.

        SGP4 members use SGP4's own velocity here (within 0.2 m/s of the exact derivative their trajectories return).
        """
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        pos, vel = np.empty((len(self), t.size, 3)), np.empty((len(self), t.size, 3))
        done = np.zeros(len(self), dtype=bool)
        for idx, batch in self._batches:
            pos[idx], vel[idx] = batch.states_ecef(t)
            done[idx] = True
        for i in np.flatnonzero(~done):
            pos[i], vel[i] = self.satellites[i].trajectory.state_ecef(t)
        return pos, vel


@dataclass(frozen=True)
class VisibleSatellites:
    """Satellites above the mask at one or more of ``K`` times; ``look`` and ``visible`` have shape ``(V, K)``."""

    index: np.ndarray  # (V,) position in the constellation
    satellites: tuple[Satellite, ...]
    visible: np.ndarray
    look: LookAngles


def visible_satellites(constellation: Constellation, rx: Trajectory, t_s: np.ndarray | float, min_elevation_deg: float = 5.0) -> VisibleSatellites:
    """Every satellite above ``min_elevation_deg`` at any of the times ``t_s`` (all satellites evaluated in one batch).

    A negative mask suits airborne and orbiting receivers; lines of sight through the Earth are then removed explicitly.
    """
    t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
    pos, vel = constellation.states_ecef(t)
    r_rx, v_rx = rx.state_ecef(t)
    look = look_angles(pos, vel, r_rx, v_rx)
    seen = look.elevation_deg >= min_elevation_deg
    low = seen & (look.elevation_deg < 0.0)
    if low.any():
        seen[low] = earth_clear(np.broadcast_to(r_rx, pos.shape)[low], pos[low])
    keep = np.flatnonzero(seen.any(axis=1))
    part = LookAngles(look.azimuth_deg[keep], look.elevation_deg[keep], look.range_m[keep], look.range_rate_mps[keep])
    return VisibleSatellites(keep, tuple(constellation.satellites[i] for i in keep), seen[keep], part)


def from_elements(elements: Iterable[MeanElements], epoch: SimEpoch, system: str = "SAT") -> Constellation:
    """Constellation from TLE/OMM records."""
    return Constellation(tuple(Satellite(e.name or f"{system}-{e.norad_id}", system, Sgp4Trajectory(e, epoch), e.norad_id) for e in elements))


def from_ephemerides(ephemerides: Iterable[KeplerEphemeris], epoch: SimEpoch, names: Sequence[str] | None = None, *, max_age_s: float | None = None) -> Constellation:
    """Constellation from broadcast messages (one message per satellite); default names are RINEX style, ``"G05"``."""
    ephs = list(ephemerides)
    labels = [f"{e.system}{e.prn:02d}" for e in ephs] if names is None else names
    return Constellation(tuple(Satellite(n, e.system, BroadcastTrajectory(e, epoch, max_age_s), e.prn) for n, e in zip(labels, ephs, strict=True)))


# --------------------------------------------------------------------------- GNSS: repeating-ground-track Kepler orbits


class _RepeatOrbit(NamedTuple):
    sqrt_a: float
    delta_n: float
    node_dot: float


def _repeat_orbit(system: str, revs: int, days: int, inclination_rad: float, ecc: float) -> _RepeatOrbit:
    """Orbit making ``revs`` nodal revolutions while the Earth turns ``days`` times under its J2-precessing node."""
    gm, omega_e, _ = SYSTEM_CONSTANTS[system]
    node_dot, n = 0.0, revs / days * omega_e
    for _ in range(20):
        u_dot = revs / days * (omega_e - node_dot)
        a = (gm / n**2) ** (1.0 / 3.0)
        k = 1.5 * _J2_WGS84 * n * (_RE_WGS84_M / (a * (1.0 - ecc**2))) ** 2
        c = math.cos(inclination_rad)
        node_dot = -k * c
        n = u_dot - 0.5 * k * (5.0 * c * c - 1.0 + math.sqrt(1.0 - ecc**2) * (3.0 * c * c - 1.0))
    return _RepeatOrbit(math.sqrt((gm / n**2) ** (1.0 / 3.0)), u_dot - n, node_dot)


def _kepler(system: str, prn: int, epoch: SimEpoch, orbit: _RepeatOrbit, node_lon_deg: float, mean_arg_deg: float, inclination_deg: float, *, ref_s: int | None = None, ecc: float = 0.0, arg_perigee_deg: float = 0.0) -> KeplerEphemeris:
    """Ephemeris near the scene epoch from node longitude and ``omega + M`` at GPS second ``ref_s`` (default: the epoch)."""
    const = SYSTEM_CONSTANTS[system]
    toe = _TOE_GRID_S * round((epoch.gps_seconds + const.time_minus_gps_s) / _TOE_GRID_S) - const.time_minus_gps_s
    dt = toe - (epoch.gps_seconds if ref_s is None else ref_s)
    n = math.sqrt(const.gm_m3_s2) / orbit.sqrt_a**3 + orbit.delta_n
    omega0 = math.radians(node_lon_deg) + (orbit.node_dot - const.omega_rad_s) * dt + const.omega_rad_s * ((toe + const.time_minus_gps_s) % SECONDS_PER_WEEK)
    m0 = math.radians(mean_arg_deg - arg_perigee_deg) + n * dt
    return KeplerEphemeris(
        system, prn, toe, toe, orbit.sqrt_a, ecc, math.radians(inclination_deg),
        omega0_rad=math.remainder(omega0, 2.0 * math.pi), omega_rad=math.radians(math.remainder(arg_perigee_deg, 360.0)), m0_rad=math.remainder(m0, 2.0 * math.pi),
        delta_n_rad_s=orbit.delta_n, omega_dot_rad_s=orbit.node_dot, message="NOMINAL",
    )  # fmt: skip


def _nominal(rows: Iterable[tuple[str, KeplerEphemeris]], epoch: SimEpoch) -> Constellation:
    names, ephs = zip(*rows, strict=True)
    return from_ephemerides(ephs, epoch, names, max_age_s=math.inf)


def gps(epoch: SimEpoch, *, expanded: Sequence[str] = ("B1", "D2", "F2")) -> Constellation:
    """GPS baseline slots with ``expanded`` ones doubled: 24 satellites plus one per expansion (27 by default).

    Slots follow the SPS Performance Standard and keep their published ground tracks; PRNs are assigned in slot order.
    """
    unknown = set(expanded) - set(_GPS_EXPANDED)
    if unknown:
        raise ValueError(f"slots {sorted(unknown)} are not expandable; choose from {sorted(_GPS_EXPANDED)}")
    slots = []
    for name, (raan, u) in _GPS_SLOTS.items():
        slots += [(f, raan, uf) for f, uf in _GPS_EXPANDED[name]] if name in expanded else [(name, raan, u)]
    orbit = _repeat_orbit("G", 2, 1, math.radians(55.0), 0.0)
    return _nominal(((f"GPS-{n}", _kepler("G", i + 1, epoch, orbit, raan - _GPS_GHA_DEG, u, 55.0, ref_s=_GPS_EPOCH_S)) for i, (n, raan, u) in enumerate(slots)), epoch)


def galileo(epoch: SimEpoch) -> Constellation:
    """Galileo Walker 24/3/1, 56 degrees, 17 revolutions in 10 days, phased as the published reference constellation."""
    gha = math.degrees(SimEpoch(_GAL_EPOCH_S).gmst_rad(0.0))
    orbit = _repeat_orbit("E", 17, 10, math.radians(56.0), 0.0)
    rows = []
    for p, plane in enumerate("ABC"):
        for k in range(8):
            u = _GAL_M_DEG + 15.0 * p + 45.0 * (k - 4)
            rows.append((f"GAL-{plane}{k + 1:02d}", _kepler("E", 8 * p + k + 1, epoch, orbit, _GAL_RAAN_A_DEG + 120.0 * p - gha, u, 56.0, ref_s=_GAL_EPOCH_S)))
    return _nominal(rows, epoch)


def glonass(epoch: SimEpoch) -> Constellation:
    """GLONASS 24/3/1: 64.8 degrees, 17 revolutions in 8 days, 45 degrees in plane and 15 degrees between planes.

    ``ident`` is the orbital slot; its FDMA channel is ``GLONASS_CHANNELS[slot - 1]``. To encode a navigation message, sample
    the trajectory at ``t_b`` and build a ``GlonassEphemeris`` from the state.
    """
    orbit = _repeat_orbit("R", 17, 8, math.radians(64.8), 0.0)
    return _nominal(((f"GLO-{s + 1:02d}", _kepler("R", s + 1, epoch, orbit, 120.0 * (s // 8), 45.0 * (s % 8) + 15.0 * (s // 8), 64.8)) for s in range(24)), epoch)


def _synchronous(system: str, epoch: SimEpoch, sats: Iterable[tuple[str, int, float, float]], inclination_deg: float, *, ecc: float = 0.0, arg_perigee_deg: float = 0.0) -> list[tuple[str, KeplerEphemeris]]:
    """One-day repeat orbits ``(name, prn, ground-track centre longitude, node longitude at epoch)``."""
    orbit = _repeat_orbit(system, 1, 1, math.radians(inclination_deg), ecc)
    return [(name, _kepler(system, prn, epoch, orbit, node, lon - node, inclination_deg, ecc=ecc, arg_perigee_deg=arg_perigee_deg)) for name, prn, lon, node in sats]


def beidou(epoch: SimEpoch) -> Constellation:
    """BeiDou-3: 24 MEO (Walker 24/3/1, 55 degrees, 13 revolutions in 7 days), 3 IGSO crossing at 118 E and 3 GEO.

    GEO satellites (C59-C61) are ordinary Kepler ephemerides, not the 5-degree-rotated D2 form a receiver would decode.
    """
    orbit = _repeat_orbit("C", 13, 7, math.radians(55.0), 0.0)
    prns = (*range(19, 31), *range(32, 38), *range(41, 47))
    rows = [(f"BDS-M{k + 1:02d}", _kepler("C", prn, epoch, orbit, 120.0 * (k // 8), 45.0 * (k % 8) + 15.0 * (k // 8), 55.0)) for k, prn in enumerate(prns)]
    rows += _synchronous("C", epoch, [(f"BDS-I{k + 1}", 38 + k, 118.0, 120.0 * k) for k in range(3)], 55.0)
    rows += _synchronous("C", epoch, [("BDS-G1", 59, 140.0, 0.0), ("BDS-G2", 60, 80.0, 0.0), ("BDS-G3", 61, 110.5, 0.0)], 0.0)
    return _nominal(rows, epoch)


def qzss(epoch: SimEpoch) -> Constellation:
    """QZSS: three quasi-zenith satellites (e 0.075, 43 degrees, apogee north, centred on 135 E) and one GEO at 127 E."""
    rows = _synchronous("J", epoch, [(f"QZS-{n}", prn, 135.0, 120.0 * prn) for n, prn in ((1, 1), (2, 2), (4, 3))], 43.0, ecc=0.075, arg_perigee_deg=270.0)
    return _nominal([*rows, *_synchronous("J", epoch, [("QZS-3", 7, 127.0, 0.0)], 0.0)], epoch)


def navic(epoch: SimEpoch) -> Constellation:
    """NavIC: 29-degree geosynchronous pairs crossing at 55 E and 111.75 E, and GEO at 32.5, 83 and 129.5 E."""
    rows = _synchronous("I", epoch, [("NAVIC-1B", 2, 55.0, 0.0), ("NAVIC-1I", 9, 55.0, 180.0), ("NAVIC-1D", 4, 111.75, 0.0), ("NAVIC-1E", 5, 111.75, 180.0)], 29.0)
    return _nominal([*rows, *_synchronous("I", epoch, [("NAVIC-1C", 3, 83.0, 0.0), ("NAVIC-1F", 6, 32.5, 0.0), ("NAVIC-1G", 7, 129.5, 0.0)], 0.0)], epoch)


# --------------------------------------------------------------------------- everything else: SGP4 mean elements


def _mean_motion_rev_day(altitude_km: float, inclination_deg: float) -> float:
    """Kozai mean motion of a circular orbit whose mean (Brouwer) radius is ``altitude_km`` above 6378.135 km."""
    a = 1.0 + altitude_km / _RE_KM
    n = math.sqrt(_MU / (_RE_KM + altitude_km) ** 3) * 86_400.0 / (2.0 * math.pi)
    return n * (1.0 + 0.75 * _J2 * (3.0 * math.cos(math.radians(inclination_deg)) ** 2 - 1.0) / a**2)


def circular_shell(
    epoch: SimEpoch,
    *,
    planes: int,
    per_plane: int,
    inclination_deg: float,
    altitude_km: float,
    plane_spacing_deg: float,
    phase_step_deg: float,
    raan0_deg: float = 0.0,
    system: str = "LEO",
) -> Constellation:
    """Circular shell with explicit node spacing and along-track shift ``phase_step_deg`` between adjacent planes."""
    if planes < 1 or per_plane < 1 or altitude_km < 200.0:  # noqa: PLR2004
        raise ValueError("need at least one plane and one satellite per plane, and altitude_km >= 200")
    n = _mean_motion_rev_day(altitude_km, inclination_deg)
    rows = [
        MeanElements(epoch.to_utc(), inclination_deg, (raan0_deg + p * plane_spacing_deg) % 360.0, 0.0, 0.0, (k * 360.0 / per_plane + p * phase_step_deg) % 360.0, n, norad_id=p * per_plane + k + 1, name=f"{system}-{p + 1:02d}-{k + 1:02d}")
        for p in range(planes)
        for k in range(per_plane)
    ]
    return from_elements(rows, epoch, system)


def walker(epoch: SimEpoch, total: int, planes: int, phasing: int, *, inclination_deg: float, altitude_km: float, raan0_deg: float = 0.0, system: str = "WALKER") -> Constellation:
    """Walker delta pattern ``i: total/planes/phasing``; adjacent planes are shifted by ``360 * phasing / total`` degrees."""
    if total % planes or not 0 <= phasing < planes:
        raise ValueError("total must be a multiple of planes and 0 <= phasing < planes")
    return circular_shell(
        epoch, planes=planes, per_plane=total // planes, inclination_deg=inclination_deg, altitude_km=altitude_km,
        plane_spacing_deg=360.0 / planes, phase_step_deg=360.0 * phasing / total, raan0_deg=raan0_deg, system=system,
    )  # fmt: skip


def iridium(epoch: SimEpoch) -> Constellation:
    """Iridium: 6 planes of 11 at 780 km and 86.4 degrees, 31.6 degrees apart with a 22 degree counter-rotating seam."""
    return circular_shell(epoch, planes=6, per_plane=11, inclination_deg=86.4, altitude_km=780.0, plane_spacing_deg=31.6, phase_step_deg=180.0 / 11, system="IRIDIUM")


def starlink(epoch: SimEpoch, shells: Sequence[int] = (0,), *, phasing: int = 1) -> Constellation:
    """Starlink-like shells, by index into ``STARLINK_GEN1_SHELLS``. The operator's Walker phasing is not published."""
    out = Constellation(())
    for s in shells:
        altitude, inclination, planes, per_plane = STARLINK_GEN1_SHELLS[s]
        out += walker(epoch, planes * per_plane, planes, phasing, inclination_deg=inclination, altitude_km=altitude, system=f"STARLINK{s + 1}")
    return out


def oneweb(epoch: SimEpoch) -> Constellation:
    """OneWeb-like star pattern: 12 planes of 49 at 1200 km and 87.9 degrees, evenly spread over 180 degrees of node."""
    return circular_shell(epoch, planes=12, per_plane=49, inclination_deg=87.9, altitude_km=1200.0, plane_spacing_deg=15.0, phase_step_deg=180.0 / 49, system="ONEWEB")


def orbcomm(epoch: SimEpoch) -> Constellation:
    """Orbcomm-like: planes A-C of 8 at 815 km and 45 degrees; the 120 degree node spacing is an assumption."""
    return walker(epoch, 24, 3, 1, inclination_deg=45.0, altitude_km=815.0, system="ORBCOMM")


def sun_synchronous_inclination_deg(altitude_km: float) -> float:
    """Inclination at which J2 turns a circular orbit's node once per tropical year."""
    a = _RE_KM + altitude_km
    n_deg_day = math.sqrt(_MU / a**3) * 86_400.0 * 180.0 / math.pi
    return math.degrees(math.acos(-_SUN_RATE_DEG_DAY / (1.5 * _J2 * n_deg_day * (_RE_KM / a) ** 2)))


def polar_weather(epoch: SimEpoch) -> Constellation:
    """Sun-synchronous weather satellites with nominal altitude and MEAN local time of ascending node (approximate values)."""
    rows = (("METOP", 817.0, 21.5, 0.0), ("NOAA-JPSS-1", 824.0, 13.42, 0.0), ("NOAA-JPSS-2", 824.0, 13.42, 180.0), ("METEOR-M-A", 820.0, 9.0, 90.0), ("METEOR-M-B", 820.0, 15.0, 200.0))
    jd0, frac = epoch.julian_date_utc()
    sun_ra = 280.460 + 0.9856474 * (jd0 - 2_451_545.0 + float(frac))  # mean Sun (Astronomical Almanac), not the apparent one
    elements = []
    for k, (name, altitude, ltan_h, anomaly) in enumerate(rows):
        inclination = sun_synchronous_inclination_deg(altitude)
        elements.append(MeanElements(epoch.to_utc(), inclination, (sun_ra + 15.0 * (ltan_h - 12.0)) % 360.0, 0.0, 0.0, anomaly, _mean_motion_rev_day(altitude, inclination), norad_id=k + 1, name=name))
    return from_elements(elements, epoch, "WEATHER-LEO")


def iss(epoch: SimEpoch, *, raan_deg: float = 0.0, mean_anomaly_deg: float = 0.0) -> Constellation:
    """One ISS-like satellite: 420 km, 51.64 degrees, with a typical drag term."""
    row = MeanElements(epoch.to_utc(), 51.64, raan_deg, 5e-4, 0.0, mean_anomaly_deg, _mean_motion_rev_day(420.0, 51.64), bstar=1e-4, norad_id=1, name="ISS")
    return from_elements([row], epoch, "ISS")


def molniya(epoch: SimEpoch, satellites: int = 4) -> Constellation:
    """Molniya orbits: 12 h period, 63.4 degrees, eccentricity 0.72, apogee north, all on one pair of ground tracks."""
    rows = []
    for k in range(satellites):
        raan = 360.0 * k / satellites
        rows.append(MeanElements(epoch.to_utc(), 63.4, raan, 0.72, 270.0, (-2.0 * raan) % 360.0, 2.0064, norad_id=k + 1, name=f"MOLNIYA-{k + 1}"))
    return from_elements(rows, epoch, "MOLNIYA")


def geostationary(epoch: SimEpoch, longitudes_deg: dict[str, float], system: str = "GEO", idents: Sequence[int] | None = None) -> Constellation:
    """Geostationary satellites by name and east longitude, as SGP4 elements tuned to hold the slot.

    Mean anomaly and mean motion are solved so the sub-satellite longitude matches at the scene epoch and one sidereal day
    later; residual inclination and east-west motion stay below about 0.1 degree over the following days.
    """
    target = np.array(list(longitudes_deg.values()), dtype=np.float64)
    ids = range(1, target.size + 1) if idents is None else idents
    base = math.degrees(float(epoch.gmst_rad(0.0)))
    rows = [MeanElements(epoch.to_utc(), 0.01, 0.0, 1e-5, 0.0, (lon + base) % 360.0, 1.0027379, norad_id=i, name=name) for i, (name, lon) in zip(ids, longitudes_deg.items(), strict=True)]
    day = 86_164.0905
    for _ in range(4):
        pos, _ = Sgp4Batch(rows, epoch).states_ecef(np.array([0.0, day]))
        lon = np.degrees(np.arctan2(pos[..., 1], pos[..., 0]))
        miss = (lon[:, 0] - target + 180.0) % 360.0 - 180.0
        drift = (lon[:, 1] - lon[:, 0] + 180.0) % 360.0 - 180.0
        rows = [replace(e, mean_anomaly_deg=(e.mean_anomaly_deg - m) % 360.0, mean_motion_rev_day=e.mean_motion_rev_day - d / 360.0 * 86_400.0 / day) for e, m, d in zip(rows, miss, drift, strict=True)]
    return from_elements(rows, epoch, system)


def sbas(epoch: SimEpoch) -> Constellation:
    """SBAS geostationary satellites at their assigned slots; ``ident`` is the PRN."""
    return geostationary(epoch, {f"{name}-{prn}": lon for prn, (name, lon) in SBAS_SLOTS.items()}, "SBAS", list(SBAS_SLOTS))


def weather_geo(epoch: SimEpoch) -> Constellation:
    """Geostationary weather satellites at ``GEO_WEATHER_SLOTS``."""
    return geostationary(epoch, GEO_WEATHER_SLOTS, "WEATHER-GEO")
