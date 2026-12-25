"""Visibility and link geometry: look angles, pass prediction, the Sun, eclipses and beam footprints.

Look angles are geometric (no refraction, no light time; the latter shifts a satellite by less than 30 microradians) and
refer to the WGS-84 geodetic horizon. The solar position is the Astronomical Almanac low-precision formula, good to 0.01
degree from 1950 to 2050.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from torchsig.world.frames import WGS84_A_M, WGS84_B_M, az_el_from_enu, ecef_to_lla, enu_rotation, segment_min_radius, unit

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchsig.world.contracts import Trajectory
    from torchsig.world.epoch import SimEpoch

__all__ = [
    "AU_M",
    "SUN_RADIUS_M",
    "LookAngles",
    "SatellitePass",
    "beam_footprint",
    "earth_clear",
    "earth_intersection",
    "look_angles",
    "predict_passes",
    "slant_range_m",
    "sun_ecef",
    "sun_separation_deg",
    "sunlit_fraction",
]

AU_M = 149_597_870_700.0
SUN_RADIUS_M = 695_700_000.0
_TO_SPHERE = np.array([1.0, 1.0, WGS84_A_M / WGS84_B_M])  # maps the WGS-84 ellipsoid onto a sphere of radius a


@dataclass(frozen=True)
class LookAngles:
    """Topocentric direction and range; arrays share the broadcast shape of the inputs."""

    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    range_m: np.ndarray
    range_rate_mps: np.ndarray


def look_angles(sat_pos: np.ndarray, sat_vel: np.ndarray, rx_pos: np.ndarray, rx_vel: np.ndarray) -> LookAngles:
    """Azimuth, elevation, range and range rate from ECEF states; ``sat`` is ``(..., K, 3)`` and ``rx`` is ``(K, 3)``."""
    d = np.asarray(sat_pos) - rx_pos
    rng = np.linalg.norm(d, axis=-1)
    lla = ecef_to_lla(rx_pos)
    az, el = az_el_from_enu(np.einsum("kij,...kj->...ki", enu_rotation(lla[:, 0], lla[:, 1]), d))
    return LookAngles(np.degrees(az), np.degrees(el), rng, np.sum(d * (np.asarray(sat_vel) - rx_vel), axis=-1) / rng)


def earth_clear(a_ecef: np.ndarray, b_ecef: np.ndarray) -> np.ndarray:
    """True where the straight segment ``a -> b`` misses the WGS-84 ellipsoid."""
    return segment_min_radius(np.asarray(a_ecef) * _TO_SPHERE, np.asarray(b_ecef) * _TO_SPHERE) >= WGS84_A_M


@dataclass(frozen=True)
class SatellitePass:
    """One interval above the elevation mask. ``aos_s``/``los_s`` equal the search limits when a pass is cut by them."""

    aos_s: float
    tca_s: float  # closest approach: least range within the interval
    los_s: float
    max_elevation_deg: float
    complete: bool  # both horizon crossings lie inside the search window


def predict_passes(sat: Trajectory, rx: Trajectory, t_start_s: float, t_stop_s: float, *, min_elevation_deg: float = 0.0, step_s: float = 30.0) -> list[SatellitePass]:
    """Passes of ``sat`` over ``rx`` in ``[t_start_s, t_stop_s]``, crossings refined to 1 ms.

    ``step_s`` is the search grid; it must resolve the elevation curve (30 s suits LEO, minutes suit MEO and above). Peaks
    that fall between grid points are refined, so short grazing passes are not lost.
    """
    if not t_stop_s > t_start_s or step_s <= 0.0:
        raise ValueError("need t_stop_s > t_start_s and step_s > 0")

    def look(t: np.ndarray) -> LookAngles:
        return look_angles(*sat.state_ecef(t), *rx.state_ecef(t))

    def above(t: float) -> float:
        return float(look(np.array([t])).elevation_deg[0]) - min_elevation_deg

    def rng(t: float) -> float:
        return float(look(np.array([t])).range_m[0])

    t = np.linspace(t_start_s, t_stop_s, max(3, int(np.ceil((t_stop_s - t_start_s) / step_s)) + 1))
    el = look(t).elevation_deg - min_elevation_deg
    edge = np.pad(el, 1, constant_values=-np.inf)  # so that a peak next to either search limit counts too
    last = t.size - 1
    for i in np.flatnonzero((el <= 0.0) & (el >= edge[:-2]) & (el >= edge[2:])):
        top = _extreme(lambda x: -above(x), t[max(i - 1, 0)], t[min(i + 1, last)])
        t, el = np.append(t, top), np.append(el, above(top))
    order = np.argsort(t)
    t, el = t[order], el[order]
    up = el > 0.0
    edges = [brentq(above, t[i], t[i + 1], xtol=1e-3) for i in np.flatnonzero(up[1:] != up[:-1])]
    if up[0]:
        edges.insert(0, float(t[0]))
    if up[-1]:
        edges.append(float(t[-1]))
    out = []
    for aos, los in zip(edges[::2], edges[1::2], strict=True):
        grid = np.linspace(aos, los, 65)
        g = look(grid)
        i, k = int(np.argmin(g.range_m)), int(np.argmax(g.elevation_deg))
        tca = _extreme(rng, grid[max(i - 1, 0)], grid[min(i + 1, 64)])
        peak = _extreme(lambda x: -above(x), grid[max(k - 1, 0)], grid[min(k + 1, 64)])
        out.append(SatellitePass(aos, tca, los, above(peak) + min_elevation_deg, aos > t_start_s and los < t_stop_s))
    return out


def _extreme(func: Callable[[float], float], lo: float, hi: float) -> float:
    """Location of the least value of a unimodal function on ``[lo, hi]``."""
    return float(minimize_scalar(func, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3}).x)


def sun_ecef(epoch: SimEpoch, t_s: np.ndarray | float) -> np.ndarray:
    """ECEF position of the Sun ``(N, 3)`` in metres (Astronomical Almanac, low-precision formulas)."""
    t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
    jd0, frac = epoch.julian_date_utc(t)
    n = jd0 - 2_451_545.0 + frac
    g = np.radians(357.528 + 0.9856003 * n)
    lam = np.radians(280.460 + 0.9856474 * n + 1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g))
    eps = np.radians(23.439 - 4.0e-7 * n)
    r = AU_M * (1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2.0 * g))
    x, y, z = r * np.cos(lam), r * np.cos(eps) * np.sin(lam), r * np.sin(eps) * np.sin(lam)
    c, s = np.cos(epoch.gmst_rad(t)), np.sin(epoch.gmst_rad(t))
    return np.stack([c * x + s * y, c * y - s * x, z], axis=-1)


def sun_separation_deg(sat_ecef: np.ndarray, rx_ecef: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """Angle at the receiver between satellite and Sun centre; a solar outage occurs when it is within the beam."""
    a, b = unit(np.asarray(sat_ecef) - rx_ecef), unit(np.asarray(sun) - rx_ecef)
    return np.degrees(2.0 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1)))


def sunlit_fraction(pos_ecef: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """Visible fraction of the solar disc: 1 in sunlight, 0 in umbra, between in penumbra or annular eclipse.

    Overlap of two circular discs (Montenbruck and Gill, Satellite Orbits, section 3.4.2) with a spherical Earth of the
    WGS-84 equatorial radius and no atmosphere.
    """
    p = np.atleast_2d(pos_ecef)
    to_sun = np.asarray(sun) - p
    a = np.arcsin(SUN_RADIUS_M / np.linalg.norm(to_sun, axis=-1))
    b = np.arcsin(np.minimum(WGS84_A_M / np.linalg.norm(p, axis=-1), 1.0))
    c = np.arccos(np.clip(np.sum(unit(to_sun) * unit(-p), axis=-1), -1.0, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        x = (c * c + a * a - b * b) / (2.0 * c)
        y = np.sqrt(np.maximum(a * a - x * x, 0.0))
        lens = a * a * np.arccos(np.clip(x / a, -1.0, 1.0)) + b * b * np.arccos(np.clip((c - x) / b, -1.0, 1.0)) - c * y
    covered = np.where(c >= a + b, 0.0, np.where(c <= np.abs(b - a), np.minimum(b / a, 1.0) ** 2, lens / (np.pi * a * a)))
    return np.clip(1.0 - covered, 0.0, 1.0)


def slant_range_m(altitude_m: np.ndarray | float, elevation_deg: np.ndarray | float, *, radius_m: float = 6_371_000.0) -> np.ndarray:
    """Range from a surface site to a satellite at ``altitude_m`` seen at ``elevation_deg`` over a spherical Earth."""
    s = np.sin(np.radians(elevation_deg))
    return np.sqrt((radius_m * s) ** 2 + np.asarray(altitude_m) * (2.0 * radius_m + np.asarray(altitude_m))) - radius_m * s


def earth_intersection(origin_ecef: np.ndarray, direction_ecef: np.ndarray) -> np.ndarray:
    """First point where a ray meets the WGS-84 ellipsoid, ECEF ``(..., 3)``; NaN where it misses the Earth."""
    o, d = np.asarray(origin_ecef, dtype=np.float64) * _TO_SPHERE, np.asarray(direction_ecef, dtype=np.float64) * _TO_SPHERE
    dd, od = np.sum(d * d, axis=-1), np.sum(o * d, axis=-1)
    disc = od**2 - dd * (np.sum(o * o, axis=-1) - WGS84_A_M**2)
    with np.errstate(invalid="ignore"):
        s = (-od - np.sqrt(disc)) / dd
    s = np.where(s >= 0.0, s, np.nan)
    return (o + s[..., None] * d) / _TO_SPHERE


def beam_footprint(sat_ecef: np.ndarray, boresight_ecef: np.ndarray, half_angle_deg: float, *, points: int = 72) -> np.ndarray:
    """Ground contour ``(points, 3)`` of a circular beam as geodetic ``(lat_deg, lon_deg, height_m)``; NaN off the Earth."""
    if not 0.0 < half_angle_deg < 90.0:  # noqa: PLR2004
        raise ValueError("half_angle_deg must lie in (0, 90)")
    b = unit(boresight_ecef)
    side = unit(np.cross(b, np.eye(3)[np.argmin(np.abs(b))]))
    phi = 2.0 * np.pi * np.arange(points)[:, None] / points
    ring = np.cos(phi) * side + np.sin(phi) * np.cross(b, side)
    a = np.radians(half_angle_deg)
    return ecef_to_lla(earth_intersection(np.asarray(sat_ecef), np.cos(a) * b + np.sin(a) * ring))
