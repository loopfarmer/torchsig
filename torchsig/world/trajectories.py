"""Platform motion: aircraft, vehicles, ships, balloons and their payloads, quadrotors and recorded tracks.

Every class implements :class:`torchsig.world.contracts.Trajectory` (ECEF metres and m/s against scene time) and returns a
velocity that is the exact derivative of the returned position. Positions are at least once continuously differentiable,
because a velocity step would defeat the interpolation of carrier phase. Classes with a natural orientation also offer
``rotation(t_s, pos, vel)`` (body to ECEF), which a scene uses when no attitude is given.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, PPoly, make_interp_spline

from torchsig.sessions.clock import derive_seed
from torchsig.world.antennas import SwingAttitude, body_rotation
from torchsig.world.contracts import StaticTrajectory, Trajectory
from torchsig.world.frames import OMEGA_EARTH_RAD_S, WGS84_A_M, WGS84_E2, ecef_to_lla, enu_rotation, enu_to_ecef, lla_to_ecef, unit

if TYPE_CHECKING:
    from torchsig.world.antennas import Attitude

__all__ = [
    "AttachedTrajectory",
    "BalloonTrajectory",
    "LayeredWind",
    "ManeuverTrajectory",
    "QuadrotorTrajectory",
    "SplineTrajectory",
    "WaypointTrajectory",
    "balloon_payload",
    "holding_pattern",
    "ship",
    "static_lla",
]

_G = 9.80665
_MARGIN_S = 2.0
_MAX_LAT_DEG = 85.0
_LLA = Sequence[float]


def static_lla(lat_deg: float, lon_deg: float, height_m: float) -> StaticTrajectory:
    """Fixed site from WGS-84 geodetic coordinates."""
    return StaticTrajectory(tuple(float(x) for x in lla_to_ecef(_valid_lla([lat_deg, lon_deg, height_m]))))


def _valid_lla(lla_deg_m: _LLA | np.ndarray) -> np.ndarray:
    """Float array of geodetic points; swapped or missing coordinates would otherwise give a plausible wrong place."""
    lla = np.asarray(lla_deg_m, dtype=np.float64)
    if not np.all(np.isfinite(lla)) or np.any(np.abs(lla[..., 0]) > 90.0):  # noqa: PLR2004
        raise ValueError("geodetic points must be finite (lat_deg, lon_deg, height_m) with lat_deg in [-90, 90]")
    return lla


def _radii(lat_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Meridian and prime-vertical radii of curvature."""
    w = 1.0 - WGS84_E2 * np.sin(lat_rad) ** 2
    return WGS84_A_M * (1.0 - WGS84_E2) / w**1.5, WGS84_A_M / np.sqrt(w)


def _check_window(t: np.ndarray, lo: float, hi: float, what: str) -> None:
    if t.size and (t.min() < lo or t.max() > hi):
        raise ValueError(f"{what} covers [{lo:.3f}, {hi:.3f}] s; asked for [{t.min():.3f}, {t.max():.3f}] s (allow for light time)")


class WaypointTrajectory:
    """Great-circle legs between time-tagged geodetic waypoints, height varying linearly along each leg.

    A leg keeps its height above the ellipsoid exactly (an aircraft at a constant flight level) and turns the ellipsoid normal
    at a constant rate, so ground speed varies by up to 1 % with latitude. Corners are blended over ``corner_s`` seconds
    with constant acceleration (fly-by turn). Before the first and after the last waypoint the end legs continue.
    """

    def __init__(self, waypoints_lla: Sequence[_LLA], times_s: Sequence[float], *, corner_s: float = 20.0) -> None:
        lla = _valid_lla(waypoints_lla)
        t = np.asarray(times_s, dtype=np.float64)
        if lla.ndim != 2 or lla.shape[1] != 3 or lla.shape[0] < 2 or t.shape != (lla.shape[0],):  # noqa: PLR2004
            raise ValueError("need at least two (lat, lon, height) waypoints and one time each")
        dt = np.diff(t)
        if np.any(dt <= 0.0) or not 0.0 < corner_s <= dt.min():
            raise ValueError("times_s must increase and corner_s must be positive and no longer than the shortest leg")
        self.times_s, self.corner_s = t, float(corner_s)
        self._n = enu_rotation(lla[:, 0], lla[:, 1])[:, 2]
        self._h = lla[:, 2]
        cross = np.cross(self._n[:-1], self._n[1:])
        angle = np.arctan2(np.linalg.norm(cross, axis=-1), np.sum(self._n[:-1] * self._n[1:], axis=-1))
        if np.any(angle > math.pi - 1e-6):
            raise ValueError("a leg between antipodal points has no unique great circle")
        self._tangent = np.cross(unit(cross), self._n[:-1])  # unit tangent at each leg start; zero for a hover leg
        self._rate = angle / dt
        self._climb = np.diff(self._h) / dt

    @classmethod
    def at_speed(cls, waypoints_lla: Sequence[_LLA], speed_mps: float, *, start_s: float = 0.0, corner_s: float = 20.0) -> WaypointTrajectory:
        """Waypoints flown at a mean ground speed of ``speed_mps`` on every leg."""
        if speed_mps <= 0.0:
            raise ValueError("speed_mps must be positive")
        t = np.arange(len(waypoints_lla), dtype=np.float64)
        unit_legs = cls(waypoints_lla, t, corner_s=1.0)
        x, w = np.polynomial.legendre.leggauss(16)
        frac = 0.5 * (x + 1.0)
        legs = [0.5 * float(w @ np.linalg.norm(unit_legs._leg(np.full(16, i), i + frac)[1], axis=-1)) for i in range(t.size - 1)]
        return cls(waypoints_lla, start_s + np.concatenate([[0.0], np.cumsum(legs)]) / speed_mps, corner_s=corner_s)

    def _normal(self, leg: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, ...]:
        dt = t - self.times_s[leg]
        w = self._rate[leg]
        c, s = np.cos(w * dt)[:, None], np.sin(w * dt)[:, None]
        n0, e = self._n[leg], self._tangent[leg]
        return n0 * c + e * s, w[:, None] * (e * c - n0 * s), self._h[leg] + self._climb[leg] * dt, self._climb[leg]

    def _leg(self, leg: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _normal_state(*self._normal(leg, t))

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :class:`~torchsig.world.contracts.Trajectory`."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        last = self._rate.size - 1
        n, nd, h, hd = self._normal(np.clip(np.searchsorted(self.times_s, t, side="right") - 1, 0, last), t)
        if last:
            corner = 1 + np.argmin(np.abs(t[:, None] - self.times_s[1:-1]), axis=1)
            tc, half = self.times_s[corner], 0.5 * self.corner_s
            near = np.abs(t - tc) < half
            if near.any():
                s, tc, c = (t - tc)[near], tc[near], corner[near]
                # moving average of the two legs: advance along each by the time-integral of its share of the window
                back, ahead = (half - s) ** 2 / (4.0 * half), (half + s) ** 2 / (4.0 * half)
                a, b = self._normal(c - 1, tc - back), self._normal(c, tc + ahead)
                wa, wb = (half - s) / (2.0 * half), (half + s) / (2.0 * half)
                n[near], nd[near] = a[0] + b[0] - self._n[c], a[1] * wa[:, None] + b[1] * wb[:, None]
                h[near], hd[near] = a[2] + b[2] - self._h[c], a[3] * wa + b[3] * wb
        return _normal_state(n, nd, h, hd)


def _normal_state(n: np.ndarray, nd: np.ndarray, h: np.ndarray, hd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ECEF state from a (not necessarily unit) ellipsoid normal, geodetic height and their rates."""
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / norm
    nd = (nd - n * np.sum(n * nd, axis=-1, keepdims=True)) / norm
    w = 1.0 - WGS84_E2 * n[:, 2] ** 2
    r = WGS84_A_M / np.sqrt(w)
    rd = r * WGS84_E2 * n[:, 2] * nd[:, 2] / w
    flat = np.array([1.0, 1.0, 1.0 - WGS84_E2])
    pos = (r[:, None] * flat + h[:, None]) * n
    return pos, (rd[:, None] * flat + hd[:, None]) * n + (r[:, None] * flat + h[:, None]) * nd


class _GeodeticSpline:
    """Latitude/longitude/height splines; the velocity is the exact derivative of the interpolated position."""

    def __init__(self, t: np.ndarray, east_mps: np.ndarray, north_mps: np.ndarray, height: CubicSpline | PPoly, start_lla: _LLA, start_s: float) -> None:
        lat0, lon0 = np.radians(_valid_lla(start_lla)[:2])
        h = height(t)
        lat = np.full_like(t, lat0)
        for _ in range(8):  # Picard iteration; each pass gains a factor of about e^2 * distance / radius
            sp = CubicSpline(t, north_mps / (_radii(lat)[0] + h)).antiderivative()
            new = lat0 + sp(t) - sp(start_s)
            done = np.max(np.abs(new - lat)) < 1e-15  # noqa: PLR2004
            lat = new
            if done:
                break
        if np.max(np.abs(lat)) > math.radians(_MAX_LAT_DEG):
            raise ValueError(f"track leaves the supported latitudes (+/-{_MAX_LAT_DEG:.0f} deg)")
        self._lat = CubicSpline(t, lat)
        lon_rate = CubicSpline(t, east_mps / ((_radii(lat)[1] + h) * np.cos(lat))).antiderivative()
        self._lon = lambda x, nu=0: lon_rate(x, nu) if nu else lon0 + lon_rate(x) - lon_rate(start_s)
        self._height = height
        self.window_s = (float(t[0]), float(t[-1]))

    def lla(self, t_s: np.ndarray) -> np.ndarray:
        """Geodetic ``(N, 3)`` latitude/longitude (deg) and height (m)."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        _check_window(t, *self.window_s, type(self).__name__)
        return np.stack([np.degrees(self._lat(t)), np.degrees(self._lon(t)), self._height(t)], axis=-1)

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :class:`~torchsig.world.contracts.Trajectory`."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        lla = self.lla(t)
        lat = np.radians(lla[:, 0])
        m, n = _radii(lat)
        enu = np.stack([(n + lla[:, 2]) * np.cos(lat) * self._lon(t, 1), (m + lla[:, 2]) * self._lat(t, 1), self._height(t, 1)], axis=-1)
        return lla_to_ecef(lla), np.einsum("nji,nj->ni", enu_rotation(lla[:, 0], lla[:, 1]), enu)


class ManeuverTrajectory(_GeodeticSpline):
    """Heading-programmed motion of an aircraft, road vehicle or ship on the ellipsoid.

    ``segments`` lists ``(duration_s, turn_rate_dps, acceleration_mps2, climb_mps)``; positive turn rates turn right. Before the
    first segment the platform moves straight and level, and after the last one it continues straight and level until
    ``horizon_s``. Turn, acceleration and climb rates change linearly over ``blend_s``. Zero turn rate holds a constant
    HEADING (a rhumb line; use :class:`WaypointTrajectory` for long great circles). ``rotation`` gives the
    coordinated-turn attitude ``tan(bank) = v * turn_rate / g``; pass ``banked=False`` for surface platforms.
    """

    def __init__(
        self,
        start_lla: _LLA,
        heading_deg: float,
        speed_mps: float,
        segments: Sequence[tuple[float, float, float, float]] = (),
        *,
        start_s: float = 0.0,
        horizon_s: float = 600.0,
        blend_s: float = 3.0,
        banked: bool = True,
    ) -> None:
        seg = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
        if np.any(seg[:, 0] < blend_s) or blend_s <= 0.0 or speed_mps < 0.0 or horizon_s <= start_s:
            raise ValueError("segments must last at least blend_s > 0, speed_mps must be >= 0 and horizon_s after start_s")
        self.banked = bool(banked)
        edges = start_s + np.concatenate([[0.0], np.cumsum(seg[:, 0])])
        # rate steps become ramps of length blend_s starting at each edge
        level = np.vstack([np.zeros(3), np.column_stack([np.radians(seg[:, 1]), seg[:, 2], seg[:, 3]]), np.zeros(3)])
        lo, hi = min(start_s, 0.0) - _MARGIN_S, max(horizon_s, edges[-1] + blend_s) + _MARGIN_S
        dt = min(0.25, blend_s / 8.0)
        t = np.linspace(lo, hi, math.ceil((hi - lo) / dt) + 1)
        ramps = np.column_stack([edges, edges + blend_s]).ravel()
        knots = np.unique(np.concatenate([[lo], ramps, [hi]]))
        rates = np.column_stack([np.interp(knots, ramps, r) for r in np.repeat(level, 2, axis=0)[1:-1].T])
        rate = PPoly(np.stack([np.diff(rates, axis=0) / np.diff(knots)[:, None], rates[:-1]]), knots)
        initial = np.array([math.radians(heading_deg), speed_mps, start_lla[2]])
        self._program = rate.antiderivative()  # exact heading, speed and height
        self._program.c[-1] += initial - self._program(start_s)
        self._rate = rate
        psi, v, _ = self._program(t).T
        if np.min(v) < -1e-6:  # noqa: PLR2004
            raise ValueError("deceleration segments drive the speed below zero")
        height = PPoly(self._program.c[:, :, 2], knots)
        super().__init__(t, v * np.sin(psi), v * np.cos(psi), height, start_lla, start_s)

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """Body-to-ECEF rotation: nose along the heading and flight path, banked into the turn."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        lla = self.lla(t)
        psi, v, _ = self._program(t).T
        turn, _, climb_rate = self._rate(t).T
        bank = np.degrees(np.arctan(v * turn / _G)) if self.banked else 0.0
        climb = np.degrees(np.arctan2(climb_rate, np.maximum(v, 1e-3)))
        return np.swapaxes(enu_rotation(lla[:, 0], lla[:, 1]), -1, -2) @ body_rotation(np.degrees(psi), climb, bank)


def holding_pattern(fix_lla: _LLA, inbound_heading_deg: float, speed_mps: float, *, leg_s: float = 60.0, right_turns: bool = True, start_s: float = 0.0, horizon_s: float = 600.0) -> ManeuverTrajectory:
    """Racetrack hold starting over ``fix_lla``: 180-degree turn, outbound leg, 180-degree turn, inbound leg, repeated.

    Turns use the lesser of the 3 deg/s standard rate and 25 deg of bank (ICAO Doc 8168 holding criteria). No wind.
    """
    if speed_mps <= 0.0:
        raise ValueError("speed_mps must be positive")
    rate = min(3.0, math.degrees(_G * math.tan(math.radians(25.0)) / speed_mps))
    turn = (180.0 / rate, rate if right_turns else -rate, 0.0, 0.0)
    lap = (turn, (leg_s, 0.0, 0.0, 0.0))
    laps = math.ceil((horizon_s - start_s) / (2.0 * (turn[0] + leg_s)))
    return ManeuverTrajectory(fix_lla, inbound_heading_deg, speed_mps, lap * (2 * laps), start_s=start_s, horizon_s=horizon_s)


class SplineTrajectory:
    """Cubic spline through time-tagged points, e.g. a GPS log.

    Interpolation is in ECEF. Requests more than ``margin_s`` outside the log raise; inside that margin the end cubic is
    extrapolated, which covers light time and filter tails of a capture that starts at the first fix.
    """

    def __init__(self, times_s: Sequence[float], ecef_m: np.ndarray, *, margin_s: float = 0.3) -> None:
        t, p = np.asarray(times_s, dtype=np.float64), np.asarray(ecef_m, dtype=np.float64)
        if t.size < 4 or p.shape != (t.size, 3) or np.any(np.diff(t) <= 0.0):  # noqa: PLR2004
            raise ValueError("need at least four strictly increasing times and (N, 3) points")
        self._spline = CubicSpline(t, p)
        self.window_s = (float(t[0]) - margin_s, float(t[-1]) + margin_s)

    @classmethod
    def from_lla(cls, times_s: Sequence[float], lla_deg_m: np.ndarray, *, margin_s: float = 0.3) -> SplineTrajectory:
        """Build from geodetic latitude, longitude (deg) and ellipsoidal height (m)."""
        return cls(times_s, lla_to_ecef(_valid_lla(lla_deg_m)), margin_s=margin_s)

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :class:`~torchsig.world.contracts.Trajectory`."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        _check_window(t, *self.window_s, "SplineTrajectory")
        return self._spline(t), self._spline(t, 1)


@dataclass(frozen=True)
class AttachedTrajectory:
    """Point fixed in the body of a moving, rotating platform (mast antenna, wing tip, payload under a balloon).

    ``offset_body_m`` is forward/left/up. ``sway_enu`` optionally adds a small ENU displacement of the platform itself, such as
    heave. The lever-arm velocity uses a five-point derivative (error below 1e-4 m/s for motion slower than about 5 Hz).
    """

    base: Trajectory
    attitude: Attitude
    offset_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sway_enu: Callable[[np.ndarray], np.ndarray] | None = None

    def _offset(self, t: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        out = self.attitude.rotation(t, pos, vel) @ np.asarray(self.offset_body_m, dtype=np.float64)
        if self.sway_enu is not None:
            lla = ecef_to_lla(pos)
            out = out + np.einsum("nji,nj->ni", enu_rotation(lla[:, 0], lla[:, 1]), self.sway_enu(t))
        return out

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :class:`~torchsig.world.contracts.Trajectory`."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        step = 1e-3
        pos, vel = self.base.state_ecef(t)
        side = {k: self._offset(t + k * step, *self.base.state_ecef(t + k * step)) for k in (-2, -1, 1, 2)}
        rate = (8.0 * (side[1] - side[-1]) - (side[2] - side[-2])) / (12.0 * step)
        return pos + self._offset(t, pos, vel), vel + rate

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """Body-to-ECEF rotation of the platform."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        return self.attitude.rotation(t, *self.base.state_ecef(t))


def ship(
    start_lla: _LLA,
    heading_deg: float,
    speed_mps: float,
    *,
    mast_m: tuple[float, float, float] = (0.0, 0.0, 25.0),
    roll_deg: float = 5.0,
    roll_period_s: float = 11.0,
    pitch_deg: float = 1.5,
    pitch_period_s: float = 7.0,
    heave_m: float = 1.0,
    heave_period_s: float = 8.0,
    horizon_s: float = 600.0,
    seed: int = 0,
) -> AttachedTrajectory:
    """Antenna on the mast of a ship on a steady course with sinusoidal roll, pitch and heave (single amplitudes)."""
    ph = np.random.default_rng(derive_seed(seed, "ship_motion", "phase")).uniform(0.0, 2.0 * np.pi, 3)
    sea = SwingAttitude(heading_deg, 0.0, pitch_deg, pitch_period_s, float(ph[0]), roll_deg, roll_period_s, float(ph[1]))
    course = ManeuverTrajectory(start_lla, heading_deg, speed_mps, horizon_s=horizon_s, banked=False)

    def heave(t: np.ndarray) -> np.ndarray:
        return np.stack([0.0 * t, 0.0 * t, heave_m * np.sin(2.0 * np.pi * t / heave_period_s + ph[2])], axis=-1)

    return AttachedTrajectory(course, sea, mast_m, heave)


@dataclass(frozen=True)
class LayeredWind:
    """Horizontally uniform wind: a profile over height plus an inertial oscillation.

    The oscillation has amplitude ``inertial_mps`` and rotates at the Coriolis frequency ``f = 2 Omega sin(lat)``, clockwise in
    the northern hemisphere (Holton, An Introduction to Dynamic Meteorology, section 3.2.3). Wind components are the
    direction the air moves TO. Heights outside the table use the end values.
    """

    height_m: tuple[float, ...]
    east_mps: tuple[float, ...]
    north_mps: tuple[float, ...]
    inertial_mps: float = 0.0
    inertial_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        """Validate the profile."""
        if not len(self.height_m) == len(self.east_mps) == len(self.north_mps) >= 2 or np.any(np.diff(self.height_m) <= 0.0):  # noqa: PLR2004
            raise ValueError("profile needs matching lengths (>= 2) and increasing heights")

    @classmethod
    def nominal(cls) -> LayeredWind:
        """Synthetic mid-latitude profile: jet near 11 km, light and veering wind near 20 km. Not a climatology."""
        return cls((0, 1500, 5000, 9000, 11000, 14000, 18000, 21000, 25000, 32000), (2, 8, 17, 30, 36, 24, 8, 3, -4, -9), (1, 4, 6, 4, 2, 1, -1, -3, 2, 3), 3.0)

    def velocity(self, height_m: np.ndarray, t_s: np.ndarray, lat_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Eastward and northward air velocity in m/s."""
        h = np.clip(height_m, self.height_m[0], self.height_m[-1])
        a = 2.0 * OMEGA_EARTH_RAD_S * math.sin(math.radians(lat_deg)) * np.asarray(t_s) + self.inertial_phase_rad
        east = PchipInterpolator(self.height_m, self.east_mps)(h) + self.inertial_mps * np.cos(a)
        return east, PchipInterpolator(self.height_m, self.north_mps)(h) - self.inertial_mps * np.sin(a)


class BalloonTrajectory(_GeodeticSpline):
    """Balloon drifting with the wind: steady ascent, then float, or burst and parachute descent to the launch height.

    Exactly one of ``float_height_m`` and ``burst_height_m`` is given. At float an internal gravity wave bobs the balloon by
    ``bob_amplitude_m`` with ``bob_period_s`` (keep the period above the local Brunt-Vaisala period, about 5 min in the
    stratosphere). Descent speed is ``descent_mps * exp((h - h0) / 2H)`` with ``H = 7 km``: constant drag in an isothermal
    atmosphere. Vertical speed changes are smoothed over about 10 s. The balloon follows the wind without slip.
    ``launch_s`` may be negative so that a scene starts with the balloon already up. Before launch it sits on the ground.
    """

    def __init__(
        self,
        launch_lla: _LLA,
        wind: LayeredWind,
        *,
        ascent_mps: float = 5.0,
        float_height_m: float | None = None,
        burst_height_m: float | None = None,
        descent_mps: float = 5.0,
        bob_amplitude_m: float = 0.0,
        bob_period_s: float = 330.0,
        bob_phase_rad: float = 0.0,
        launch_s: float = 0.0,
        horizon_s: float = 600.0,
    ) -> None:
        if (float_height_m is None) == (burst_height_m is None):
            raise ValueError("give exactly one of float_height_m and burst_height_m")
        h0, top = float(launch_lla[2]), float(burst_height_m if float_height_m is None else float_height_m)
        if min(ascent_mps, descent_mps, bob_period_s) <= 0.0 or top <= h0 or horizon_s <= launch_s:
            raise ValueError("speeds and bob_period_s must be positive, the top above launch_lla and horizon_s after launch_s")
        lo, hi = min(launch_s, 0.0) - 20.0, max(horizon_s, 0.0) + 20.0
        t = np.linspace(lo, hi, math.ceil(hi - lo) + 1)
        t_top = launch_s + (top - h0) / ascent_mps
        fine = np.linspace(-6.0, 6.0, 25)  # smooth the height profile with a raised-cosine window
        weight = 0.5 * (1.0 + np.cos(np.pi * fine / 6.0))
        tt = t[:, None] + fine
        h = np.clip(h0 + ascent_mps * (tt - launch_s), h0, top)
        if float_height_m is None:
            scale = 2.0 * 7000.0
            sunk = math.exp(-(top - h0) / scale) + descent_mps * np.maximum(tt - t_top, 0.0) / scale
            h = np.where(tt > t_top, np.maximum(h0, h0 - scale * np.log(sunk)), h)
        profile = h @ weight / weight.sum()
        if float_height_m is not None:
            since = np.maximum(t - t_top, 0.0)
            profile = profile + bob_amplitude_m * (1.0 - np.exp(-((since / bob_period_s) ** 2))) * np.sin(2.0 * np.pi * t / bob_period_s + bob_phase_rad)
        height = CubicSpline(t, profile)
        aloft = np.clip((profile - h0) / 20.0, 0.0, 1.0)  # no drift while on the ground
        east, north = wind.velocity(profile, t, launch_lla[0])
        super().__init__(t, east * aloft, north * aloft, height, launch_lla, float(np.clip(launch_s, lo, hi)))


def balloon_payload(balloon: Trajectory, string_m: float = 30.0, *, swing_deg: float = 3.0, spin_rate_hz: float = 0.1, yaw_deg: float = 0.0, seed: int = 0) -> AttachedTrajectory:
    """Radiosonde-style payload: elliptical pendulum under the balloon, spinning about its string.

    The swing period is ``2 pi sqrt(L / g) (1 + a^2 / 16)`` (first finite-amplitude term); the balloon is treated as the fixed
    pivot. Swing amplitude and axis ratio are drawn from ``seed``. The payload is the attitude reference (use it for the antenna).
    """
    if string_m <= 0.0 or not 0.0 <= swing_deg < 45.0:  # noqa: PLR2004
        raise ValueError("string_m must be positive and swing_deg in [0, 45)")
    rng = np.random.default_rng(derive_seed(seed, "payload_swing", "phase"))
    period = 2.0 * math.pi * math.sqrt(string_m / _G) * (1.0 + math.radians(swing_deg) ** 2 / 16.0)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    minor = float(rng.uniform(0.2, 1.0)) * swing_deg
    swing = SwingAttitude(yaw_deg, spin_rate_hz, swing_deg, period, phase, minor, period, phase + 0.5 * math.pi)
    return AttachedTrajectory(balloon, swing, (0.0, 0.0, -string_m))


class QuadrotorTrajectory:
    """Small multirotor flying a smooth ENU path about ``origin_lla`` with gust-driven position jitter.

    A quintic spline passes through ``points_enu_m`` at ``times_s``, starting and ending at rest; it hovers outside that window.
    Jitter is a seeded sum of 0.1-1.5 Hz sinusoids of ``jitter_rms_m`` per axis. ``rotation`` tilts the thrust axis along
    ``acceleration + g`` (drag neglected) at constant ``yaw_deg``. The ENU frame is flat: keep it within a few kilometres.
    """

    def __init__(self, origin_lla: _LLA, points_enu_m: np.ndarray, times_s: Sequence[float], *, yaw_deg: float = 0.0, jitter_rms_m: float = 0.05, seed: int = 0) -> None:
        t, p = np.asarray(times_s, dtype=np.float64), np.asarray(points_enu_m, dtype=np.float64)
        if t.size < 2 or p.shape != (t.size, 3) or np.any(np.diff(t) <= 0.0):  # noqa: PLR2004
            raise ValueError("need at least two increasing times and (N, 3) points")
        rest = [(1, np.zeros(3)), (2, np.zeros(3))]
        self._path = make_interp_spline(t, p, k=5, bc_type=(rest, rest))
        self._window = (t[0], t[-1])
        self._origin = tuple(float(x) for x in _valid_lla(origin_lla))
        self._yaw = float(yaw_deg)
        rng = np.random.default_rng(derive_seed(seed, "quadrotor_jitter", "sines"))
        self._w = 2.0 * np.pi * rng.uniform(0.1, 1.5, (12, 3))
        self._ph = rng.uniform(0.0, 2.0 * np.pi, (12, 3))
        self._a = jitter_rms_m * math.sqrt(2.0 / 12.0)

    def _enu(self, t: np.ndarray, order: int) -> np.ndarray:
        inside = np.clip(t, *self._window)
        path = self._path(inside, order) if order == 0 else self._path(inside, order) * (inside == t)[:, None]
        jitter = self._a * self._w**order * np.sin(self._w * t[:, None, None] + self._ph + 0.5 * np.pi * order)
        return path + jitter.sum(axis=1)

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :class:`~torchsig.world.contracts.Trajectory`."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        return enu_to_ecef(self._enu(t, 0), self._origin), enu_to_ecef(self._enu(t, 1), self._origin, vector=True)

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """Body-to-ECEF rotation with the up axis along the thrust."""
        up = unit(self._enu(np.atleast_1d(np.asarray(t_s, dtype=np.float64)), 2) + np.array([0.0, 0.0, _G]))
        nose = np.array([math.sin(math.radians(self._yaw)), math.cos(math.radians(self._yaw)), 0.0])
        left = unit(np.cross(up, nose))
        body = np.stack([np.cross(left, up), left, up], axis=-1)
        return enu_rotation(self._origin[0], self._origin[1]).T @ body
