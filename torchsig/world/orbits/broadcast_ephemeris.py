"""Broadcast navigation-message orbits and satellite clocks for GPS, QZSS, NavIC, Galileo, BeiDou, GLONASS and SBAS.

Sources: IS-GPS-200 Tables 20-IV and 30-II (LNAV, CNAV); Galileo OS SIS ICD section 5.1; the user ephemeris algorithms of
BDS-SIS-ICD B1I/B3I (D1/D2) and B1C/B2a/B2b (CNV1-3); IS-QZSS-PNT; IRNSS SPS ICD v1.1 Appendices A and B; GLONASS ICD
L1/L2 5.1 (simplified state-vector integration); SBAS message type 9 (RTCA DO-229).

Every epoch is an absolute GPS second since 1980-01-06, so week roll-over never appears here; use
:func:`~torchsig.world.orbits.gnsstime.resolve_week` when decoding truncated week fields. Broadcast frames (WGS-84, GTRF,
CGCS2000, PZ-90.11) agree within centimetres and are all treated as ECEF. Angles are radians, lengths metres.

Clock sign: ``error_s`` is IS-GPS-200's ``delta t_SV`` (satellite reading minus system time), the same convention as
:class:`~torchsig.world.clocks.ClockModel`. A signal's group delay ``T`` makes its code leave later, hence ``error - T``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol

import numpy as np

from torchsig.protocols.gnss.gps_l1ca import LNAVEphemeris
from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.epoch import SECONDS_PER_WEEK
from torchsig.world.orbits.gnsstime import BDT_MINUS_GPS_S

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from torchsig.world.epoch import SimEpoch

__all__ = [
    "SYSTEM_CONSTANTS",
    "BroadcastEphemeris",
    "BroadcastTrajectory",
    "GlonassEphemeris",
    "KeplerEphemeris",
    "SatelliteClock",
    "SbasEphemeris",
    "SystemConstants",
    "from_lnav",
    "select_ephemeris",
    "to_lnav",
]


class SystemConstants(NamedTuple):
    """Constants a user segment must use with one system's Keplerian messages."""

    gm_m3_s2: float
    omega_rad_s: float
    time_minus_gps_s: int


_GPS_LIKE = SystemConstants(3.986005e14, 7.2921151467e-5, 0)
SYSTEM_CONSTANTS: dict[str, SystemConstants] = {
    "G": _GPS_LIKE,
    "J": _GPS_LIKE,
    "I": _GPS_LIKE,
    "E": SystemConstants(3.986004418e14, 7.2921151467e-5, 0),
    "C": SystemConstants(3.986004418e14, 7.2921150e-5, BDT_MINUS_GPS_S),
    # GLONASS broadcasts state vectors (GlonassEphemeris); this entry only serves nominal Kepler orbits.
    "R": SystemConstants(3.986004418e14, 7.292115e-5, 0),
}

# PZ-90 values of the GLONASS ICD L1/L2 5.1
_GLO_GM, _GLO_AE, _GLO_J2, _GLO_OMEGA = 3.986004418e14, 6_378_136.0, 1.08262575e-3, 7.292115e-5
_GLO_STEP_S = 60.0
_MAX_ECC = 0.5
_KEPLER_TOL = 1e-14
_COS5, _SIN5 = math.cos(math.radians(-5.0)), math.sin(math.radians(-5.0))


class BroadcastEphemeris(Protocol):
    """What :class:`BroadcastTrajectory` and :class:`SatelliteClock` need from a decoded message."""

    system: str
    prn: int
    toe_gps_s: int
    max_age_s: float
    group_delay_s: Mapping[str, float]

    def state(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and velocity ``(N, 3)`` at ``tk_s`` seconds after the reference epoch."""
        ...

    def clock(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Satellite clock error (s) and its rate, relativity included, before any group delay."""
        ...


def _eccentric_anomaly(m: np.ndarray, ecc: float) -> np.ndarray:
    e = m + ecc * np.sin(m)
    for _ in range(12):
        step = (e - ecc * np.sin(e) - m) / (1.0 - ecc * np.cos(e))
        e -= step
        if np.max(np.abs(step), initial=0.0) < _KEPLER_TOL * max(1.0, float(np.max(np.abs(m), initial=0.0))):
            break
    return e


@dataclass(frozen=True)
class KeplerEphemeris:
    """Quasi-Keplerian message of any system but GLONASS and SBAS (LNAV/CNAV/INAV/FNAV/D1/D2/CNV1-3, or an almanac).

    ``a_dot_m_s`` and ``delta_n_dot_rad_s2`` are the CNAV-family extensions (zero otherwise). ``bds_geo`` selects the BeiDou
    D1/D2 algorithm for geostationary satellites, whose elements refer to a plane tilted by 5 degrees. ``group_delay_s``
    maps a signal name to the seconds to subtract from the clock for a user of that signal alone.
    """

    system: str
    prn: int
    toe_gps_s: int
    toc_gps_s: int
    sqrt_a_m05: float
    ecc: float
    i0_rad: float
    omega0_rad: float
    omega_rad: float
    m0_rad: float
    delta_n_rad_s: float = 0.0
    omega_dot_rad_s: float = 0.0
    idot_rad_s: float = 0.0
    cuc_rad: float = 0.0
    cus_rad: float = 0.0
    crc_m: float = 0.0
    crs_m: float = 0.0
    cic_rad: float = 0.0
    cis_rad: float = 0.0
    a_dot_m_s: float = 0.0
    delta_n_dot_rad_s2: float = 0.0
    af0_s: float = 0.0
    af1_ss: float = 0.0
    af2_ss2: float = 0.0
    group_delay_s: Mapping[str, float] = field(default_factory=dict)
    bds_geo: bool = False
    message: str = "LNAV"
    iod: int = 0
    health: int = 0
    max_age_s: float = 7200.0

    def __post_init__(self) -> None:
        """Validate system, eccentricity and size."""
        if self.system not in SYSTEM_CONSTANTS:
            raise ValueError(f"system must be one of {sorted(SYSTEM_CONSTANTS)}")
        if not 0.0 <= self.ecc < _MAX_ECC or self.sqrt_a_m05 <= 0.0:
            raise ValueError("eccentricity must lie in [0, 0.5) and sqrt_a_m05 must be positive")
        if self.bds_geo and self.system != "C":
            raise ValueError("bds_geo applies to BeiDou only")

    def _anomaly(self, tk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Eccentric anomaly and its rate."""
        n = math.sqrt(SYSTEM_CONSTANTS[self.system].gm_m3_s2) / self.sqrt_a_m05**3 + self.delta_n_rad_s
        e = _eccentric_anomaly(self.m0_rad + (n + 0.5 * self.delta_n_dot_rad_s2 * tk) * tk, self.ecc)
        return e, (n + self.delta_n_dot_rad_s2 * tk) / (1.0 - self.ecc * np.cos(e))

    def state(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and analytic velocity at ``tk_s`` seconds after ``toe``."""
        tk = np.atleast_1d(np.asarray(tk_s, dtype=np.float64))
        const = SYSTEM_CONSTANTS[self.system]
        e, e_dot = self._anomaly(tk)
        se, ce = np.sin(e), np.cos(e)
        q = 1.0 - self.ecc * ce
        root = math.sqrt(1.0 - self.ecc**2)
        phi = np.arctan2(root * se, ce - self.ecc) + self.omega_rad
        phi_dot = e_dot * root / q
        s2, c2 = np.sin(2.0 * phi), np.cos(2.0 * phi)
        a = self.sqrt_a_m05**2 + self.a_dot_m_s * tk
        u = phi + self.cus_rad * s2 + self.cuc_rad * c2
        r = a * q + self.crs_m * s2 + self.crc_m * c2
        i = self.i0_rad + self.idot_rad_s * tk + self.cis_rad * s2 + self.cic_rad * c2
        u_dot = phi_dot * (1.0 + 2.0 * (self.cus_rad * c2 - self.cuc_rad * s2))
        r_dot = self.a_dot_m_s * q + a * self.ecc * se * e_dot + 2.0 * phi_dot * (self.crs_m * c2 - self.crc_m * s2)
        i_dot = self.idot_rad_s + 2.0 * phi_dot * (self.cis_rad * c2 - self.cic_rad * s2)
        node_dot = self.omega_dot_rad_s - (0.0 if self.bds_geo else const.omega_rad_s)
        toe_sow = (self.toe_gps_s + const.time_minus_gps_s) % SECONDS_PER_WEEK
        node = self.omega0_rad + node_dot * tk - const.omega_rad_s * toe_sow
        cu, su, ci, si, co, so = np.cos(u), np.sin(u), np.cos(i), np.sin(i), np.cos(node), np.sin(node)
        x, y = r * cu, r * su
        xd, yd = r_dot * cu - y * u_dot, r_dot * su + x * u_dot
        w, wd = y * ci, yd * ci - y * si * i_dot
        pos = np.stack([x * co - w * so, x * so + w * co, y * si], axis=-1)
        vel = np.stack([xd * co - wd * so - pos[:, 1] * node_dot, xd * so + wd * co + pos[:, 0] * node_dot, yd * si + y * ci * i_dot], axis=-1)
        if self.bds_geo:  # R3(omega_e * tk) @ R1(-5 deg), BDS-SIS-ICD B1I/B3I
            tilt = np.array([[1.0, 0.0, 0.0], [0.0, _COS5, _SIN5], [0.0, -_SIN5, _COS5]])
            pos, vel = pos @ tilt.T, vel @ tilt.T
            c, s = np.cos(const.omega_rad_s * tk), np.sin(const.omega_rad_s * tk)
            pos, vel = (np.stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0], v[:, 2]], axis=-1) for v in (pos, vel))
            vel[:, 0] += const.omega_rad_s * pos[:, 1]
            vel[:, 1] -= const.omega_rad_s * pos[:, 0]
        return pos, vel

    def clock(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Clock polynomial about ``toc`` plus the periodic relativistic term ``-2 sqrt(GM) e sqrt(A) sin(E) / c^2``."""
        tk = np.asarray(tk_s, dtype=np.float64)
        tc = tk + (self.toe_gps_s - self.toc_gps_s)
        e, e_dot = self._anomaly(np.atleast_1d(tk))
        amp = -2.0 * math.sqrt(SYSTEM_CONSTANTS[self.system].gm_m3_s2) / C_LIGHT_MPS**2 * self.ecc * self.sqrt_a_m05
        rel, rel_dot = (amp * np.sin(e)).reshape(tk.shape), (amp * np.cos(e) * e_dot).reshape(tk.shape)
        return self.af0_s + (self.af1_ss + self.af2_ss2 * tc) * tc + rel, self.af1_ss + 2.0 * self.af2_ss2 * tc + rel_dot


def _glonass_rates(y: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """PZ-90 rotating-frame equations of motion with central gravity, J2 and constant lunar-solar acceleration."""
    p, v = y[..., :3], y[..., 3:]
    r2 = np.sum(p * p, axis=-1, keepdims=True)
    mu_r3 = _GLO_GM / (r2 * np.sqrt(r2))
    k = 1.5 * _GLO_J2 * mu_r3 * _GLO_AE**2 / r2
    z2 = 5.0 * p[..., 2:] ** 2 / r2
    a = -p * (mu_r3 + k * (np.array([1.0, 1.0, 3.0]) - z2)) + acc
    a[..., 0] += _GLO_OMEGA**2 * p[..., 0] + 2.0 * _GLO_OMEGA * v[..., 1]
    a[..., 1] += _GLO_OMEGA**2 * p[..., 1] - 2.0 * _GLO_OMEGA * v[..., 0]
    return np.concatenate([v, a], axis=-1)


def _rk4(y: np.ndarray, h: np.ndarray | float, acc: np.ndarray) -> np.ndarray:
    k1 = _glonass_rates(y, acc)
    k2 = _glonass_rates(y + 0.5 * h * k1, acc)
    k3 = _glonass_rates(y + 0.5 * h * k2, acc)
    k4 = _glonass_rates(y + h * k3, acc)
    return y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@dataclass(frozen=True)
class GlonassEphemeris:
    """GLONASS FDMA immediate data: PZ-90 state at ``t_b`` (``toe_gps_s``), integrated by RK4 with 60 s steps.

    ``clock_bias_s`` is ``-tau_n`` and ``gamma`` is ``+gamma_n`` (the RINEX signs); both already contain relativity.
    The ICD specifies the simplified integration for +-15 min about ``t_b``.
    """

    prn: int  # orbital slot number 1..24
    toe_gps_s: int
    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float]
    acceleration_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    clock_bias_s: float = 0.0
    gamma: float = 0.0
    frequency_channel: int = 0
    group_delay_s: Mapping[str, float] = field(default_factory=lambda: {"G1": 0.0})
    health: int = 0
    max_age_s: float = 900.0
    system: str = field(default="R", init=False)

    def state(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and velocity at ``tk_s`` seconds after ``t_b``."""
        tk = np.atleast_1d(np.asarray(tk_s, dtype=np.float64))
        acc = np.asarray(self.acceleration_mps2, dtype=np.float64)
        step = np.floor(np.abs(tk) / _GLO_STEP_S).astype(int)
        out = np.empty((tk.size, 6))
        for sign in (-1.0, 1.0):
            use = tk < 0.0 if sign < 0.0 else tk >= 0.0
            if not use.any():
                continue
            nodes = [np.array([*self.position_m, *self.velocity_mps], dtype=np.float64)]
            for _ in range(int(step[use].max())):
                nodes.append(_rk4(nodes[-1], sign * _GLO_STEP_S, acc))
            out[use] = _rk4(np.stack(nodes)[step[use]], (tk[use] - sign * step[use] * _GLO_STEP_S)[:, None], acc)
        return out[:, :3], out[:, 3:]

    def clock(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``-tau_n + gamma_n * (t - t_b)`` for the G1 signal."""
        tk = np.asarray(tk_s, dtype=np.float64)
        return self.clock_bias_s + self.gamma * tk, np.full(tk.shape, self.gamma)


@dataclass(frozen=True)
class SbasEphemeris:
    """SBAS geostationary state (message type 9): second-order polynomial about ``t_0`` (``toe_gps_s``)."""

    prn: int  # 120..158
    toe_gps_s: int
    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    acceleration_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    clock_bias_s: float = 0.0
    clock_drift: float = 0.0
    group_delay_s: Mapping[str, float] = field(default_factory=dict)
    health: int = 0
    max_age_s: float = 360.0
    system: str = field(default="S", init=False)

    def state(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and velocity at ``tk_s`` seconds after ``t_0``."""
        t = np.atleast_1d(np.asarray(tk_s, dtype=np.float64))[:, None]
        p, v, a = (np.asarray(x, dtype=np.float64) for x in (self.position_m, self.velocity_mps, self.acceleration_mps2))
        return p + (v + 0.5 * a * t) * t, v + a * t

    def clock(self, tk_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``a_Gf0 + a_Gf1 * (t - t_0)``."""
        tk = np.asarray(tk_s, dtype=np.float64)
        return self.clock_bias_s + self.clock_drift * tk, np.full(tk.shape, self.clock_drift)


@dataclass(frozen=True)
class _EphemerisView:
    """One message on a scenario time axis; refuses times further than ``max_age_s`` from its reference epoch."""

    ephemeris: BroadcastEphemeris
    epoch: SimEpoch
    max_age_s: float | None = None  # None: the message type's own limit

    def _tk(self, t_s: np.ndarray | float) -> np.ndarray:
        tk = self.epoch.gps_seconds_since(self.ephemeris.toe_gps_s, t_s)
        limit = self.ephemeris.max_age_s if self.max_age_s is None else self.max_age_s
        age = float(np.max(np.abs(tk), initial=0.0))
        if not age <= limit:
            raise ValueError(f"{self.ephemeris.system}{self.ephemeris.prn:02d} ephemeris is {age:.0f} s from its reference epoch (limit {limit:.0f} s)")
        return tk


class BroadcastTrajectory(_EphemerisView):
    """Satellite antenna phase centre from one broadcast message, as a ``Trajectory``."""

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and velocity ``(N, 3)`` at true GPS-aligned scenario times ``t_s``."""
        return self.ephemeris.state(self._tk(np.atleast_1d(t_s)))


@dataclass(frozen=True)
class SatelliteClock(_EphemerisView):
    """Broadcast satellite clock with the ``error_s`` / ``rate`` interface of ``ClockModel``.

    ``signal`` applies that signal's group delay (e.g. ``"L1CA"``); ``None`` gives the message's reference (usually the
    ionosphere-free pair). Constant group delay is a code effect: driving a renderer with it also moves the carrier by the
    same constant.
    """

    signal: str | None = None
    # The renderer reads these ClockModel attributes; a broadcast clock is noise-free.
    white_fm_adev_1s: ClassVar[float] = 0.0
    random_walk_fm: ClassVar[float] = 0.0

    def __post_init__(self) -> None:
        """Check that the message carries the requested group delay."""
        if self.signal is not None and self.signal not in self.ephemeris.group_delay_s:
            raise ValueError(f"no group delay for {self.signal!r}; message has {sorted(self.ephemeris.group_delay_s)}")

    def error_s(self, t_s: np.ndarray | float) -> np.ndarray:
        """Satellite clock reading minus system time, seconds."""
        delay = 0.0 if self.signal is None else self.ephemeris.group_delay_s[self.signal]
        return self.ephemeris.clock(self._tk(t_s))[0] - delay

    def rate(self, t_s: np.ndarray | float) -> np.ndarray:
        """Fractional frequency error of the satellite clock, relativity included."""
        return self.ephemeris.clock(self._tk(t_s))[1]


def select_ephemeris(ephemerides: Iterable[BroadcastEphemeris], system: str, prn: int, gps_s: float) -> BroadcastEphemeris:
    """Message of ``system``/``prn`` whose reference epoch is closest to absolute GPS second ``gps_s``.

    ``health`` is not considered. Choose once per scene: switching messages mid-render steps the orbit by decimetres to metres.
    """
    found = [e for e in ephemerides if e.system == system and e.prn == prn]
    if not found:
        raise ValueError(f"no ephemeris for {system}{prn:02d}")
    return min(found, key=lambda e: abs(e.toe_gps_s - gps_s))


_LNAV_SAME = (
    "sqrt_a_m05", "ecc", "i0_rad", "omega0_rad", "omega_rad", "m0_rad",
    "delta_n_rad_s", "omega_dot_rad_s", "idot_rad_s", "cuc_rad", "cus_rad", "crc_m",
    "crs_m", "cic_rad", "cis_rad", "af0_s", "af1_ss", "af2_ss2",
)  # fmt: skip


def from_lnav(ephem: LNAVEphemeris) -> KeplerEphemeris:
    """Convert the GPS L1 C/A modulator's ephemeris (its ``week_number`` must be the continuous GPS week)."""
    toe = ephem.week_number * SECONDS_PER_WEEK + int(ephem.toe_s)
    toc = toe + (int(ephem.toc_s) - int(ephem.toe_s) + SECONDS_PER_WEEK // 2) % SECONDS_PER_WEEK - SECONDS_PER_WEEK // 2
    same = {name: getattr(ephem, name) for name in _LNAV_SAME}
    return KeplerEphemeris("G", ephem.prn, toe, toc, group_delay_s={"L1CA": ephem.tgd_s}, iod=ephem.iode, **same)


def to_lnav(ephem: KeplerEphemeris) -> LNAVEphemeris:
    """Convert to the GPS L1 C/A modulator's ephemeris so a rendered signal can carry the orbit it is flying."""
    if ephem.system != "G" or ephem.a_dot_m_s or ephem.delta_n_dot_rad_s2:
        raise ValueError("only GPS ephemerides without CNAV rate terms fit an LNAV message")
    week, toe = divmod(ephem.toe_gps_s, SECONDS_PER_WEEK)
    same = {name: getattr(ephem, name) for name in _LNAV_SAME}
    iode = ephem.iod & 0xFF
    return LNAVEphemeris(ephem.prn, week, iode, iode, float(ephem.toc_gps_s % SECONDS_PER_WEEK), float(toe), tgd_s=ephem.group_delay_s.get("L1CA", 0.0), **same)
