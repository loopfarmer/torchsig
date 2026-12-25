"""Readers for user-supplied ephemeris files: RINEX 3/4 navigation, SP3-c/d precise orbits and YUMA almanacs.

Formats: IGS/RTCM RINEX 3.05 and 4.01 (Tables A9-A29), SP3-c/SP3-d (S. Hilla, NGS), YUMA almanac (USCG NAVCEN). All
functions take the file's text. Anything a reader cannot use is reported, never guessed.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.epoch import SECONDS_PER_WEEK
from torchsig.world.frames import OMEGA_EARTH_RAD_S, inertial_to_ecef
from torchsig.world.orbits.broadcast_ephemeris import SYSTEM_CONSTANTS, GlonassEphemeris, KeplerEphemeris, SbasEphemeris
from torchsig.world.orbits.gnsstime import BDT_MINUS_GPS_S, calendar_to_gps, resolve_week, utc_to_gps
from torchsig.world.orbits.lighttime import rotate_earth

if TYPE_CHECKING:
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.orbits.broadcast_ephemeris import BroadcastEphemeris

__all__ = ["RinexNav", "Sp3Clock", "Sp3File", "Sp3Trajectory", "parse_rinex_nav", "parse_sp3", "parse_yuma"]

_BDS_GEO_PRNS = frozenset((*range(1, 6), *range(59, 64)))  # BDS-SIS-ICD: ranging codes reserved for GEO satellites
_F_L1, _F_L2, _F_L5, _F_E5B, _F_S = 1575.42, 1227.60, 1176.45, 1207.14, 2492.028  # MHz
_GAL_FNAV_CLOCK = 1 << 8  # "data sources" bit: clock refers to E5a,E1
_MAX_AGE_S = {("J", "LNAV"): 3600.0, ("G", "CNAV"): 5400.0, ("G", "CNV2"): 5400.0, ("J", "CNAV"): 5400.0, ("J", "CNV2"): 5400.0, ("E", "INAV"): 14_400.0, ("E", "FNAV"): 14_400.0}
_KEPLER_MESSAGES = {
    "G": ("LNAV", "CNAV", "CNV2"),
    "J": ("LNAV", "CNAV", "CNV2"),
    "E": ("INAV", "FNAV"),
    "C": ("D1", "D2", "CNV1", "CNV2", "CNV3"),
    "I": ("LNAV",),
}


@dataclass(frozen=True)
class RinexNav:
    """Decoded navigation file. ``skipped`` counts records of types this reader does not use, e.g. ``{"ION": 4}``."""

    version: float
    ephemerides: tuple[BroadcastEphemeris, ...]
    skipped: dict[str, int]


def _number(text: str) -> float:
    text = text.strip()
    return float(text.replace("D", "E").replace("d", "e")) if text else math.nan


def _fields(line: str, start: int, count: int) -> list[float]:
    """``count`` 19-column numbers; blanks become NaN."""
    return [_number(line[start + 19 * i : start + 19 * (i + 1)]) for i in range(count)]


def _nearest_week(sow_gps: float, near_gps_s: int) -> int:
    """Absolute GPS second with the given second of week closest to ``near_gps_s``."""
    half = SECONDS_PER_WEEK // 2
    return near_gps_s + (int(sow_gps) - near_gps_s + half) % SECONDS_PER_WEEK - half


def _known(delays: dict[str, float]) -> dict[str, float]:
    return {name: value for name, value in delays.items() if math.isfinite(value)}


def _group_delays(system: str, message: str, f: list[float]) -> dict[str, float]:
    """Seconds to subtract from the clock for each single-frequency user (ICD user algorithms cited in the ephemeris module).

    ``f`` holds the orbit lines' fields, four per line, so ``f[22]`` is the third field of BROADCAST ORBIT - 6.
    """
    if system in "GJ" and message == "LNAV":
        delays = {"L1CA": f[22], "L1P": f[22], "L2P": (_F_L1 / _F_L2) ** 2 * f[22]}
    elif system in "GJ":  # TGD - ISC
        names = ("L1CA", "L2C", "L5I", "L5Q") + (("L1CD", "L1CP") if message == "CNV2" else ())
        delays = {name: f[22] - isc for name, isc in zip(names, f[24:], strict=False)}
    elif message == "FNAV":
        delays = {"E1": f[22], "E5A": (_F_L1 / _F_L5) ** 2 * f[22]}
    elif message == "INAV":
        delays = {"E1": f[23], "E5B": (_F_L1 / _F_E5B) ** 2 * f[23]}
    elif system == "I":
        delays = {"S": f[22], "L5": (_F_S / _F_L5) ** 2 * f[22]}
    else:  # BeiDou clocks refer to B3I
        delays = {"B3I": 0.0} | {
            "D1": {"B1I": f[22], "B2I": f[23]},
            "D2": {"B1I": f[22], "B2I": f[23]},
            "CNV1": {"B1CP": f[26], "B1CD": f[26] + f[24], "B2AP": f[27]},
            "CNV2": {"B1CP": f[26], "B2AP": f[27], "B2AD": f[27] + f[25]},
            "CNV3": {"B2BI": f[27]},
        }[message]
    return _known(delays)


def _kepler_record(system: str, prn: int, message: str, toc: int, clock: list[float], f: list[float]) -> KeplerEphemeris:
    modern = message.startswith("CN")
    if not all(math.isfinite(x) for x in (*clock, *f[1:17], *((f[0], f[17]) if modern else ()))):
        raise ValueError(f"{system}{prn:02d} {message} record lacks an orbit or clock parameter")
    # GPS/QZSS CNAV and CNV2 records carry one epoch for orbit and clock
    toe = toc if modern and system in "GJ" else _nearest_week(f[8] - SYSTEM_CONSTANTS[system].time_minus_gps_s, toc)
    health_at = {"CNV1": 29, "CNV2": 29, "CNV3": 25}.get(message, 21) if system == "C" else 21
    iod_at = {"CNV1": 35, "CNV2": 35}.get(message) if system == "C" else (None if modern else 0)
    health, iod = f[health_at], math.nan if iod_at is None else f[iod_at]
    return KeplerEphemeris(
        system, prn, toe, toc,
        crs_m=f[1], delta_n_rad_s=f[2], m0_rad=f[3], cuc_rad=f[4], ecc=f[5], cus_rad=f[6], sqrt_a_m05=f[7],
        cic_rad=f[9], omega0_rad=f[10], cis_rad=f[11], i0_rad=f[12], crc_m=f[13], omega_rad=f[14], omega_dot_rad_s=f[15], idot_rad_s=f[16],
        a_dot_m_s=f[0] if modern else 0.0, delta_n_dot_rad_s2=f[17] if modern else 0.0,
        af0_s=clock[0], af1_ss=clock[1], af2_ss2=clock[2],
        group_delay_s=_group_delays(system, message, f),
        bds_geo=message in ("D1", "D2") and prn in _BDS_GEO_PRNS, message=message,
        iod=int(iod) if math.isfinite(iod) else 0, health=int(health) if math.isfinite(health) else 0,
        max_age_s=_MAX_AGE_S.get((system, message), 7200.0),
    )  # fmt: skip


def _state_record(system: str, prn: int, date: tuple[int, ...], clock: list[float], f: list[float]) -> GlonassEphemeris | SbasEphemeris:
    xyz = np.array(f[:12]).reshape(3, 4)
    if not np.isfinite([*clock[:2], *xyz[:, :3].ravel()]).all():
        raise ValueError(f"{system}{prn:02d} record lacks a state or clock parameter")
    pos, vel, acc = (tuple(float(v) for v in xyz[:, k] * 1e3) for k in range(3))
    health = int(f[3]) if math.isfinite(f[3]) else 0
    if system == "S":
        return SbasEphemeris(prn + 100, calendar_to_gps(*date)[0], pos, vel, acc, clock[0], clock[1], health=health)
    toe = utc_to_gps(datetime(*date, tzinfo=timezone.utc))[0]  # GLONASS records are tagged in UTC
    delta_tau = f[13] if len(f) > 13 and abs(f[13]) < 1.0 else math.nan  # noqa: PLR2004 - .999999999999E+09 marks unknown
    channel = int(f[7]) if math.isfinite(f[7]) else 0
    return GlonassEphemeris(prn, toe, pos, vel, acc, clock[0], clock[1], channel, _known({"G1": 0.0, "G2": delta_tau}), health)


def _rinex3_message(system: str, prn: int, f: list[float]) -> str:
    if system == "E":
        return "FNAV" if int(f[17]) & _GAL_FNAV_CLOCK else "INAV"
    if system == "C":
        return "D2" if prn in _BDS_GEO_PRNS else "D1"
    return {"R": "FDMA", "S": "SBAS"}.get(system, "LNAV")


def parse_rinex_nav(text: str) -> RinexNav:
    """Read every EPH record of a RINEX 3.xx or 4.xx navigation file.

    Supported messages: GPS/QZSS LNAV, CNAV, CNV2; Galileo INAV, FNAV; BeiDou D1, D2, CNV1-3; NavIC LNAV; GLONASS FDMA;
    SBAS. Reference epochs come from the calendar epoch and the second of week; the redundant week field is not used.
    """
    lines = text.splitlines()
    if not lines or lines[0][60:].strip() != "RINEX VERSION / TYPE" or lines[0][20:21] != "N":
        raise ValueError("not a RINEX navigation file")
    version = float(lines[0][:9])
    if not 3 <= version < 5:  # noqa: PLR2004
        raise ValueError(f"RINEX {version} is not supported; use version 3 or 4")
    try:
        body = next(i for i, line in enumerate(lines) if line[60:].strip() == "END OF HEADER") + 1
    except StopIteration:
        raise ValueError("RINEX header has no END OF HEADER") from None
    records: list[tuple[str, list[str]]] = []  # (frame type and message, lines)
    tag = ""
    for line in lines[body:]:
        if line.startswith(">"):
            tag = line[2:].strip()
            records.append((tag, []))
        elif version >= 4 or line[:1] in ("", " "):  # noqa: PLR2004 - an all-blank orbit line is data (four unknown values)
            if records:
                records[-1][1].append(line)
            elif line.strip():
                raise ValueError("RINEX data starts with a continuation line")
        else:
            records.append((tag, [line]))
    skipped: Counter[str] = Counter()
    out: list[BroadcastEphemeris] = []
    for frame, rows in records:
        words = frame.split()
        message = words[-1] if words else ""
        if words and (words[0] != "EPH" or (rows and message not in (*_KEPLER_MESSAGES.get(rows[0][0], ()), "FDMA", "SBAS"))):
            skipped[words[0] if words[0] != "EPH" else f"{rows[0][0]} {message}"] += 1
            continue
        if not rows or not rows[0].strip():
            raise ValueError(f"empty RINEX record {frame!r}")
        head = rows[0]
        system, prn = head[0], int(head[1:3])
        date = tuple(int(x) for x in head[4:23].split())
        clock = _fields(head, 23, 3)
        orbit = [x for row in rows[1:] for x in _fields(row, 4, 4)]
        if system in "RS":
            if len(orbit) < 12:  # noqa: PLR2004
                raise ValueError(f"truncated record {head[:23]!r}")
            out.append(_state_record(system, prn, date, clock, orbit))
        elif system in _KEPLER_MESSAGES:
            message = message or _rinex3_message(system, prn, [*orbit, *[math.nan] * 24])
            needed = 36 if system == "C" and message in ("CNV1", "CNV2") else 28
            if len(orbit) < 24:  # noqa: PLR2004
                raise ValueError(f"truncated record {head[:23]!r}")
            orbit += [math.nan] * (needed - len(orbit))
            toc = calendar_to_gps(*date)[0] - SYSTEM_CONSTANTS[system].time_minus_gps_s
            out.append(_kepler_record(system, prn, message, toc, clock, orbit))
        else:
            raise ValueError(f"unknown satellite system in {head[:23]!r}")
    return RinexNav(version, tuple(out), dict(skipped))


def _lagrange(x: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray]:
    """Lagrange basis on nodes ``0..points-1`` and its derivative, each ``(N, points)``."""
    d = x[:, None] - np.arange(points)
    left, dleft, right, drd = np.ones_like(d), np.zeros_like(d), np.ones_like(d), np.zeros_like(d)
    for j in range(1, points):
        left[:, j] = left[:, j - 1] * d[:, j - 1]
        dleft[:, j] = dleft[:, j - 1] * d[:, j - 1] + left[:, j - 1]
        k = points - 1 - j
        right[:, k] = right[:, k + 1] * d[:, k + 1]
        drd[:, k] = drd[:, k + 1] * d[:, k + 1] + right[:, k + 1]
    w = np.array([1.0 / math.prod(j - i for i in range(points) if i != j) for j in range(points)])
    return w * left * right, w * (dleft * right + left * drd)


@dataclass(frozen=True)
class Sp3File:
    """Precise orbits and clocks on a uniform grid. Missing values are NaN; orbits are ITRF centre-of-mass metres."""

    start_gps_s: tuple[int, float]
    interval_s: float
    position_m: dict[str, np.ndarray]  # satellite id "G01" -> (N, 3)
    clock_s: dict[str, np.ndarray]  # (N,), periodic relativistic term NOT included (IGS convention)

    def trajectory(self, sv: str, epoch: SimEpoch) -> Sp3Trajectory:
        """Interpolating ``Trajectory`` of one satellite."""
        return Sp3Trajectory(self, sv, epoch)

    def clock(self, sv: str, epoch: SimEpoch) -> Sp3Clock:
        """Satellite clock of one satellite with the ``error_s`` / ``rate`` interface of ``ClockModel``."""
        return Sp3Clock(self, sv, epoch)


class Sp3Trajectory:
    """Sliding 11-point Lagrange interpolation in the inertial frame, for the CENTRE OF MASS (antenna offset not applied).

    Interpolation error is below 1 cm for MEO at 15 min spacing away from the ends of the file. Times outside the file, or
    windows containing a missing epoch, raise ``ValueError``.
    """

    points = 11

    def __init__(self, sp3: Sp3File, sv: str, epoch: SimEpoch) -> None:
        if sv not in sp3.position_m:
            raise ValueError(f"{sv} is not in the SP3 file")
        self._ecef = sp3.position_m[sv]
        if len(self._ecef) < self.points:
            raise ValueError(f"SP3 interpolation needs at least {self.points} epochs")
        self._dt = sp3.interval_s
        self._t0 = (sp3.start_gps_s[0] - epoch.gps_seconds) + sp3.start_gps_s[1]  # t_s of the first epoch
        self._inertial = rotate_earth(self._ecef, -self._dt * np.arange(len(self._ecef)))  # ECEF axes of the first epoch
        self._sv = sv

    def grid(self, t_s: np.ndarray | float) -> np.ndarray:
        """Fractional epoch index of ``t_s``; raises outside the file."""
        x = (np.atleast_1d(np.asarray(t_s, dtype=np.float64)) - self._t0) / self._dt
        if x.size and (x.min() < 0.0 or x.max() > len(self._ecef) - 1):
            raise ValueError(f"time lies outside the SP3 span of {self._sv}")
        return x

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and velocity ``(N, 3)``."""
        x = self.grid(t_s)
        first = np.clip(np.rint(x).astype(int) - self.points // 2, 0, len(self._ecef) - self.points)
        basis, dbasis = _lagrange(x - first, self.points)
        nodes = self._inertial[first[:, None] + np.arange(self.points)]
        p, v = np.einsum("nk,nkj->nj", basis, nodes), np.einsum("nk,nkj->nj", dbasis, nodes) / self._dt
        if not np.isfinite(p).all():
            raise ValueError(f"SP3 file has missing positions of {self._sv} near the requested time")
        return inertial_to_ecef(p, v, OMEGA_EARTH_RAD_S * x * self._dt)


class Sp3Clock:
    """Linearly interpolated SP3 clock plus the periodic relativistic term ``-2 r.v / c^2`` the satellite really shows."""

    white_fm_adev_1s = random_walk_fm = 0.0  # ClockModel attributes the renderer reads: no noise beyond the tabulated clock

    def __init__(self, sp3: Sp3File, sv: str, epoch: SimEpoch) -> None:
        self._orbit = Sp3Trajectory(sp3, sv, epoch)
        self._clock = sp3.clock_s[sv]
        self._dt = sp3.interval_s

    def _segment(self, t_s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self._orbit.grid(t_s)
        i = np.minimum(x.astype(int), len(self._clock) - 2)
        if not np.isfinite(self._clock[i] + self._clock[i + 1]).all():
            raise ValueError("SP3 file has no clock at the requested time")
        return x - i, self._clock[i], self._clock[i + 1]

    def error_s(self, t_s: np.ndarray | float) -> np.ndarray:
        """Satellite clock error in seconds."""
        frac, a, b = self._segment(t_s)
        p, v = self._orbit.state_ecef(np.atleast_1d(t_s))
        return (a + frac * (b - a) - 2.0 * np.sum(p * v, axis=-1) / C_LIGHT_MPS**2).reshape(np.shape(t_s))

    def rate(self, t_s: np.ndarray | float) -> np.ndarray:
        """Fractional frequency error; the relativistic part uses two-body acceleration."""
        _, a, b = self._segment(t_s)
        p, v = self._orbit.state_ecef(np.atleast_1d(t_s))
        vi = np.stack([v[:, 0] - OMEGA_EARTH_RAD_S * p[:, 1], v[:, 1] + OMEGA_EARTH_RAD_S * p[:, 0], v[:, 2]], axis=-1)
        rv_dot = np.sum(vi * vi, axis=-1) - SYSTEM_CONSTANTS["E"].gm_m3_s2 / np.linalg.norm(p, axis=-1)
        return ((b - a) / self._dt - 2.0 * rv_dot / C_LIGHT_MPS**2).reshape(np.shape(t_s))


def _sp3_time(system: str, fields: list[str]) -> tuple[int, float]:
    year, month, day, hour, minute = (int(x) for x in fields[:5])
    second = float(fields[5])
    if system in ("UTC", "GLO"):
        whole = int(second)
        gps, _ = utc_to_gps(datetime(year, month, day, hour, minute, tzinfo=timezone.utc) + timedelta(seconds=whole))
        return gps, second - whole
    offset = {"GPS": 0, "GAL": 0, "QZS": 0, "IRN": 0, "BDT": -BDT_MINUS_GPS_S, "TAI": -19}
    if system not in offset:
        raise ValueError(f"unknown SP3 time system {system!r}")
    gps, frac = calendar_to_gps(year, month, day, hour, minute, second)
    return gps + offset[system], frac


def parse_sp3(text: str) -> Sp3File:
    """Read SP3-c or SP3-d position/clock records (velocity, correlation and accuracy records are ignored)."""
    lines = text.splitlines()
    if not lines or lines[0][:2] not in ("#c", "#d"):
        raise ValueError("not an SP3-c or SP3-d file")
    system = next((line[9:12] for line in lines if line.startswith("%c")), "GPS")
    interval = float(lines[1][24:38])
    times: list[tuple[int, float]] = []
    records: dict[str, dict[int, tuple[float, ...]]] = {}
    for line in lines:
        if line.startswith("*"):
            times.append(_sp3_time(system, line[1:].split()))
        elif line.startswith("P") and times:
            values = tuple(float(line[4 + 14 * k : 18 + 14 * k]) for k in range(4))
            records.setdefault(line[1:4].replace(" ", "0"), {})[len(times) - 1] = values
        elif line.startswith("EOF"):
            break
    if not times or interval <= 0.0:
        raise ValueError("SP3 file has no epochs")
    t = np.array([w - times[0][0] + f - times[0][1] for w, f in times])
    if np.max(np.abs(t - interval * np.arange(t.size))) > 1e-6:  # noqa: PLR2004
        raise ValueError("SP3 epochs are not uniformly spaced")
    position, clock = {}, {}
    for sv, rows in records.items():
        table = np.full((t.size, 4), np.nan)
        table[list(rows)] = list(rows.values())
        table[~table[:, :3].any(axis=1), :3] = np.nan  # 0.000000 km marks a missing position
        table[np.abs(table[:, 3]) > 999_999.0, 3] = np.nan  # noqa: PLR2004 - bad-clock marker
        position[sv], clock[sv] = table[:, :3] * 1e3, table[:, 3] * 1e-6
    return Sp3File(times[0], interval, position, clock)


_YUMA_KEYS = {
    "ID": "prn", "Health": "health", "Eccentricity": "ecc", "Time of Applicability": "toa", "Orbital Inclination": "i0_rad",
    "Rate of Right Ascen": "omega_dot_rad_s", "SQRT(A)": "sqrt_a_m05", "Right Ascen at Week": "omega0_rad",
    "Argument of Perigee": "omega_rad", "Mean Anom": "m0_rad", "Af0": "af0_s", "Af1": "af1_ss", "week": "week",
}  # fmt: skip


def parse_yuma(text: str, near_gps_s: float) -> list[KeplerEphemeris]:
    """Read a GPS YUMA almanac; ``near_gps_s`` (approximate GPS second) resolves the 10-bit week number.

    Almanac orbits are kilometre-level. They are returned as ``KeplerEphemeris`` valid for a week either side.
    """
    out = []
    for block in re.split(r"^\*{4,}.*$", text, flags=re.MULTILINE):
        if not block.strip():
            continue
        found: dict[str, float] = {}
        for line in block.splitlines():
            key, colon, value = line.partition(":")
            field = next((f for label, f in _YUMA_KEYS.items() if key.strip().startswith(label)), None)
            if colon and field:
                found[field] = float(value)
        missing = set(_YUMA_KEYS.values()) - set(found)
        if missing:
            raise ValueError(f"YUMA block lacks {sorted(missing)}")
        week, toa, prn, health = int(found.pop("week")), int(found.pop("toa")), int(found.pop("prn")), int(found.pop("health"))
        toe = resolve_week(week % 1024, "LNAV", near_gps_s) * SECONDS_PER_WEEK + toa
        out.append(KeplerEphemeris("G", prn, toe, toe, message="ALM", health=health, max_age_s=float(SECONDS_PER_WEEK), **found))
    return out
