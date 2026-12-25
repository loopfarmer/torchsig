"""Exact ray tracing through a spherically stratified atmosphere.

Between profile levels the medium is ``n * r = const * r**q``, for which Bouguer's invariant ``a = n * r * cos(beta)``
gives closed forms: the ray elevation ``beta`` changes by exactly ``q * dtheta`` over a central angle ``dtheta`` and the
optical path is ``a * dtheta * sinc(q * dtheta) / (cos(beta0) * cos(beta1))``. Turning points, ducted rays (``q < 0``) and
limb paths need no special treatment and the only discretisation is that of the profile itself (N linear in height).

Everything is geometrical optics: use :mod:`torchsig.world.atmosphere.parabolic` for field strength near or beyond the
horizon, near caustics, or for ducts carrying only a few modes. Elevations are positive upwards from the local
horizontal of the osculating sphere. Angles in radians, lengths in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from torchsig.world import frames
from torchsig.world.atmosphere.profile import MEAN_EARTH_RADIUS_M
from torchsig.world.contracts import C_LIGHT_MPS

if TYPE_CHECKING:
    from torchsig.world.atmosphere.profile import AtmosphereProfile

__all__ = ["DirectRays", "PathGeometry", "RayPath", "bending_angle", "chord_inside", "k_factor", "osculating_geometry", "ray_fan", "trace_direct", "trace_multipath"]

_BELOW_SURFACE_M = 500.0  # refractivity is extrapolated this far down so antennas may sit slightly below the datum
_VACUUM_TOP_M = 1.0e13  # upper end of the traced space, beyond the outer planets


@dataclass(frozen=True)
class PathGeometry:
    """Endpoint heights, central angle and straight-line distance of links on their osculating spheres (``(K,)`` arrays)."""

    height_tx_m: np.ndarray
    height_rx_m: np.ndarray
    central_angle_rad: np.ndarray
    radius_m: np.ndarray
    distance_m: np.ndarray
    centre_ecef_m: np.ndarray  # (K, 3)


def osculating_geometry(tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> PathGeometry:
    """Fit a sphere to the ellipsoid along each path, at the lowest point of the straight segment.

    The straight-line distance and the elevation angles are kept exactly. The sphere has the ellipsoid's radius of
    curvature in the path azimuth, so heights along the path differ from geodetic heights only at third order (metres at
    300 km). Heights are ellipsoidal; profile heights are taken in the same datum (geoid undulation is ignored).
    """
    tx, rx = np.atleast_2d(np.asarray(tx_ecef, dtype=np.float64)), np.atleast_2d(np.asarray(rx_ecef, dtype=np.float64))
    d = rx - tx
    dist = np.linalg.norm(d, axis=-1)
    if np.any(dist <= 0.0):
        raise ValueError("transmitter and receiver coincide")
    scale = np.array([1.0, 1.0, frames.WGS84_A_M / frames.WGS84_B_M])  # ellipsoid -> sphere: finds the lowest point
    a, b = tx * scale, d * scale
    s = np.clip(-np.sum(a * b, axis=-1) / np.sum(b * b, axis=-1), 0.0, 1.0)
    lla = frames.ecef_to_lla(tx + s[:, None] * d)
    rot = frames.enu_rotation(lla[:, 0], lla[:, 1])
    enu = np.einsum("kij,kj->ki", rot, d)
    az, _ = frames.az_el_from_enu(enu)
    w2 = 1.0 - frames.WGS84_E2 * np.sin(np.radians(lla[:, 0])) ** 2
    r_north = frames.WGS84_A_M * (1.0 - frames.WGS84_E2) / w2**1.5
    r_east = frames.WGS84_A_M / np.sqrt(w2)
    radius = 1.0 / (np.cos(az) ** 2 / r_north + np.sin(az) ** 2 / r_east)
    foot = frames.lla_to_ecef(np.column_stack([lla[:, 0], lla[:, 1], np.zeros(len(lla))]))
    centre = foot - radius[:, None] * rot[:, 2, :]
    u, v = tx - centre, rx - centre
    theta = np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1))
    return PathGeometry(np.linalg.norm(u, axis=-1) - radius, np.linalg.norm(v, axis=-1) - radius, theta, radius, dist, centre)


def chord_inside(a_ecef: np.ndarray, b_ecef: np.ndarray, radius_m: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Distances from ``a`` at which straight segments ``a -> b`` enter and leave a geocentric sphere (equal if they miss it)."""
    d = b_ecef - a_ecef
    length = np.linalg.norm(d, axis=-1)
    nearest = -np.sum(a_ecef * d, axis=-1) / length
    chord = np.sqrt(np.maximum(np.asarray(radius_m) ** 2 - np.sum(a_ecef * a_ecef, axis=-1) + nearest**2, 0.0))
    return np.clip(nearest - chord, 0.0, length), np.clip(nearest + chord, 0.0, length)


def _layers(profile: AtmosphereProfile, radius_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Level coordinates ``u = ln(1 + h/R)``, ``y = ln(n * (1 + h/R))`` and slopes ``q = dy/du``, padded below and above."""
    h, n = profile.height_m, profile.n_units
    j = min(int(np.searchsorted(h, h[0] + 1000.0)), h.size - 1)
    slope = min((n[j] - n[0]) / (h[j] - h[0]), 0.0)
    h = np.concatenate([[h[0] - _BELOW_SURFACE_M], h, [h[-1] + 1.0, _VACUUM_TOP_M]])
    n = np.concatenate([[n[0] - slope * _BELOW_SURFACE_M], n, [0.0, 0.0]])
    u = np.log1p(h / radius_m)
    y = u + np.log1p(1e-6 * n)
    return u, y, np.diff(y) / np.diff(u)


@njit(cache=True, nogil=True)
def _find(u: np.ndarray, x: float) -> int:
    lo, hi = 0, u.size - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if u[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _climb(u: np.ndarray, y: np.ndarray, q: np.ndarray, ua: float, ub: float, ya: float, turn: int, lengths: np.ndarray) -> tuple[float, float]:
    """Central angle and optical path / R of a ray with invariant ``exp(ya)`` between ``ua < ub``.

    ``turn`` is -1/+1 when the lower/upper end is a turning point (elevation exactly zero), else 0. ``lengths`` (one per
    layer, may be empty) accumulates the optical path / R spent in each layer.
    """
    theta = path = 0.0
    i = _find(u, ua)
    u0, y0 = ua, ya if turn < 0 else y[i] + q[i] * (ua - u[i])
    s0 = 0.0 if turn < 0 else np.sqrt(max(-np.expm1(2.0 * (ya - y0)), 0.0))  # sin(beta)
    while u0 < ub:
        u1 = min(u[i + 1], ub)
        y1 = y0 + q[i] * (u1 - u0)
        s1 = 0.0 if turn > 0 and u1 == ub else np.sqrt(max(-np.expm1(2.0 * (ya - y1)), 0.0))
        x0, x1 = np.exp(y0), np.exp(y1)
        z = 2.0 * q[i] * (u1 - u0)
        growth = 2.0 * (u1 - u0) if abs(z) < 1e-12 else np.expm1(z) / q[i]  # noqa: PLR2004
        total = x0 * s0 + x1 * s1
        if total > 0.0:
            ds = x0 * x0 * growth / total
            w = np.exp(ya) * ds / (x0 * x1)
            v = q[i] * w
            theta += w * (np.arcsin(max(min(v, 1.0), -1.0)) / v if abs(v) > 1e-9 else 1.0)  # noqa: PLR2004
            path += ds
            if lengths.size:
                lengths[i] += ds
        u0, y0, s0 = u1, y1, s1
        i += 1
    return theta, path


@njit(cache=True, nogil=True)
def _lowest(u: np.ndarray, y: np.ndarray, ua: float, ub: float) -> float:
    """Minimum of ``y`` on ``[ua, ub]``."""
    i, j = _find(u, ua), _find(u, ub)
    lo = min(y[i] + (y[i + 1] - y[i]) * (ua - u[i]) / (u[i + 1] - u[i]), y[j] + (y[j + 1] - y[j]) * (ub - u[j]) / (u[j + 1] - u[j]))
    for m in range(i + 1, j + 1):
        lo = min(lo, y[m])
    return lo


@njit(cache=True, nogil=True)
def _span(u: np.ndarray, y: np.ndarray, q: np.ndarray, u_lo: float, u_hi: float, y_lo: float, beta: float, apex: int, lengths: np.ndarray) -> tuple[float, float, float, float]:
    """``(theta, path, ya, lowest u)`` of the ray leaving the lower endpoint at elevation ``beta``.

    Negative ``beta`` passes a perigee below the lower endpoint; ``apex`` = 1 turns over above the upper one (in a duct).
    """
    ya = y_lo + np.log(max(np.cos(beta), 1e-300))
    if apex:
        j = _find(u, u_hi)
        while y[j + 1] > ya and q[j + 1] < 0.0:
            j += 1
        top = max(min(u[j] + (ya - y[j]) / q[j], u[j + 1]), u_hi)
        t1, s1 = _climb(u, y, q, u_lo, top, ya, 1, lengths)
        t2, s2 = _climb(u, y, q, u_hi, top, ya, 1, lengths)
        return t1 + t2, s1 + s2, ya, u_lo
    if beta >= 0.0:
        th, s = _climb(u, y, q, u_lo, u_hi, ya, 0, lengths)
        return th, s, ya, u_lo
    i = _find(u, u_lo)
    while i > 0 and y[i] > ya:
        i -= 1
    up = min(u[i] + (ya - y[i]) / q[i], u_lo) if q[i] != 0.0 else u[i]
    t1, s1 = _climb(u, y, q, up, u_lo, ya, -1, lengths)
    t2, s2 = _climb(u, y, q, up, u_hi, ya, -1, lengths)
    return t1 + t2, s1 + s2, ya, up


@njit(cache=True, nogil=True)
def _solve(u: np.ndarray, y: np.ndarray, q: np.ndarray, u_lo: float, u_hi: float, u_ground: float, theta: float, lengths: np.ndarray) -> tuple[float, float, float, float, int, bool, float]:
    """Ray joining two heights over ``theta``: ``(beta_lo, path, ya, lowest u, apex, beyond_horizon, |dtheta/dbeta|)``."""
    i, j = _find(u, u_lo), _find(u, u_hi)
    y_lo, y_hi = y[i] + q[i] * (u_lo - u[i]), y[j] + q[j] * (u_hi - u[j])
    none = np.empty(0)
    y_cap = _lowest(u, y, u_lo, u_hi)  # a trapping layer between the endpoints turns shallower rays back
    y_floor = _lowest(u, y, min(u_ground, u_lo), u_hi)
    m = j
    while q[m] < 0.0:
        m += 1
    y_top = min(y_hi, y[m]) if m > j else y_hi  # bottom of a trapping layer that starts at or below the upper endpoint
    cap, floor, top = np.arccos(np.exp(np.minimum(np.array([y_cap, y_floor, y_top]) - y_lo, 0.0)))
    beta, apex, miss = 0.0, 0, np.inf  # nearest ray so far
    # families of rays, by (longest, shortest) launch elevation: straight up, over a perigee, turned back above the upper end
    for family in range(3):
        if (family == 1 and y_floor >= y_cap) or (family == 2 and y_top >= y_cap):  # noqa: PLR2004
            continue
        long, short, turned = ((cap, 0.5 * np.pi, 0), (-floor, -cap - 1e-15, 0), (top, cap, 1))[family]
        f_long = _span(u, y, q, u_lo, u_hi, y_lo, long, turned, none)[0] - theta
        f_short = _span(u, y, q, u_lo, u_hi, y_lo, short, turned, none)[0] - theta
        for end, f in ((long, f_long), (short, f_short)):
            if abs(f) < miss:
                beta, apex, miss = end, turned, abs(f)
        if f_long < 0.0 or f_short > 0.0:
            continue
        side = 0
        for it in range(200):  # Illinois false position with a bisection every fourth step
            b = 0.5 * (long + short) if it % 4 == 3 or f_long == f_short else long - f_long * (short - long) / (f_short - f_long)  # noqa: PLR2004
            f = _span(u, y, q, u_lo, u_hi, y_lo, b, turned, none)[0] - theta
            if abs(f) < miss:
                beta, apex, miss = b, turned, abs(f)
            if abs(f) < 1e-14 or abs(long - short) < 1e-15:  # noqa: PLR2004
                break
            if f > 0.0:
                long, f_long = b, f
                f_short *= 0.5 if side == 1 else 1.0
                side = 1
            else:
                short, f_short = b, f
                f_long *= 0.5 if side == -1 else 1.0
                side = -1
        if miss < 1e-9:  # noqa: PLR2004 - otherwise the reach jumps inside this family
            break
    th, s, ya, up = _span(u, y, q, u_lo, u_hi, y_lo, beta, apex, lengths)
    # Fermat: a residual angle enters the path at first order as a * dtheta. A large residual lies beyond the horizon or in a gap between ray families.
    path = s + np.exp(ya) * (theta - th)
    if miss > 1e-9:  # noqa: PLR2004
        return beta, path, ya, up, apex, True, 0.0
    step = 1e-7 + 1e-4 * min(abs(beta), 0.5 * np.pi - beta)
    t1 = _span(u, y, q, u_lo, u_hi, y_lo, beta - step, apex, none)[0]
    t2 = _span(u, y, q, u_lo, u_hi, y_lo, beta + step, apex, none)[0]
    return beta, path, ya, up, apex, False, abs(t2 - t1) / (2.0 * step)


@dataclass(frozen=True)
class DirectRays:
    """Single refracted ray per link; every array has shape ``(K,)``.

    ``beyond_horizon`` marks links that no such ray joins, because it would pass through the Earth or a trapping layer turns
    it back: their path is that of the ray coming closest plus an arc at its lowest or highest level, which is the right mean
    delay of a diffracted or ducted wave.
    """

    departure_elevation_rad: np.ndarray  # of the ray leaving the transmitter
    arrival_elevation_rad: np.ndarray  # of the direction the receiver must look in
    geometric_departure_rad: np.ndarray
    geometric_arrival_rad: np.ndarray
    optical_path_m: np.ndarray
    excess_path_m: np.ndarray  # optical path minus straight-line distance
    bending_rad: np.ndarray  # total turning of the ray, positive towards the Earth
    min_height_m: np.ndarray
    defocus_gain: np.ndarray  # received power relative to free space from ray-tube spreading
    beyond_horizon: np.ndarray
    layer_height_m: np.ndarray | None = None  # (L,) layer mid-heights
    layer_path_m: np.ndarray | None = None  # (K, L) optical path spent in each layer

    @property
    def excess_delay_s(self) -> np.ndarray:
        """Extra group (and phase) delay caused by the neutral atmosphere."""
        return self.excess_path_m / C_LIGHT_MPS


def _straight(r1: np.ndarray, r2: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Straight-line distance and elevation angles at both ends, stable for short and long paths."""
    s2 = np.sin(0.5 * theta) ** 2
    dist = np.sqrt((r2 - r1) ** 2 + 4.0 * r1 * r2 * s2)
    e1 = np.arctan2(r2 - r1 - 2.0 * r2 * s2, r2 * np.sin(theta))
    return dist, e1, np.arctan2(r1 - r2 - 2.0 * r1 * s2, r1 * np.sin(theta))


def trace_direct(
    profile: AtmosphereProfile, height_tx_m: np.ndarray | float, height_rx_m: np.ndarray | float, central_angle_rad: np.ndarray | float, *, radius_m: np.ndarray | float = MEAN_EARTH_RADIUS_M, layer_paths: bool = False
) -> DirectRays:
    """Refracted ray of least bending between two points at any heights: ground, balloon, aircraft or satellite.

    ``layer_paths`` also returns the path length in every layer, for absorption and noise integrals.
    """
    ht, hr, th, rad = (np.ravel(v).astype(np.float64) for v in np.broadcast_arrays(np.atleast_1d(height_tx_m), height_rx_m, central_angle_rad, radius_m))
    floor = float(profile.height_m[0])
    if min(ht.min(), hr.min()) < floor - _BELOW_SURFACE_M:
        raise ValueError(f"endpoint more than {_BELOW_SURFACE_M:.0f} m below the profile surface")
    if not max(ht.max(), hr.max()) < _VACUUM_TOP_M:
        raise ValueError(f"heights must be finite and below {_VACUUM_TOP_M:.0e} m")
    if np.any(th < 0.0) or np.any(th > np.pi) or np.any((th == 0.0) & (ht == hr)):
        raise ValueError("central angle must be in [0, pi] and the endpoints distinct")
    k = th.size
    beta, path, ya, low, slope = (np.empty(k) for _ in range(5))
    apex, beyond = np.zeros(k, dtype=np.int64), np.zeros(k, dtype=bool)
    u, y, q = _layers(profile, rad[0])
    lengths = np.zeros((k, q.size)) if layer_paths else np.zeros((k, 0))
    lo, hi = np.minimum(ht, hr), np.maximum(ht, hr)
    for i in range(k):
        if i and rad[i] != rad[i - 1]:
            u, y, q = _layers(profile, rad[i])
        beta[i], path[i], ya[i], low[i], apex[i], beyond[i], slope[i] = _solve(u, y, q, np.log1p(lo[i] / rad[i]), np.log1p(hi[i] / rad[i]), np.log1p(floor / rad[i]), th[i], lengths[i])
    y_hi = np.log1p(1e-6 * np.interp(np.maximum(hi, floor), profile.height_m, profile.n_units, right=0.0)) + np.log1p(hi / rad)
    sin_hi = np.sqrt(np.clip(-np.expm1(2.0 * (ya - y_hi)), 0.0, 1.0))
    at_hi = np.where(apex == 1, 1.0, -1.0) * np.arcsin(sin_hi)
    dist, geo_t, geo_r = _straight(rad + ht, rad + hr, th)
    # Ray tube: solid angle cos(b)*db*dphi spreads over (r2*sin(theta)*dphi) * (r2*sin(b2)*dtheta)
    area = (rad + hi) ** 2 * np.sin(th) * sin_hi * slope
    usable = ~beyond & (np.cos(beta) > 1e-5)  # noqa: PLR2004 - vertical rays keep the free-space value: their slope cannot be differenced
    gain = np.divide(dist**2 * np.cos(beta), area, out=np.ones(k), where=usable & (area > 0.0))
    dep, arr = np.where(ht > hr, at_hi, beta), np.where(ht > hr, beta, at_hi)
    mids = rad[-1] * np.expm1(0.5 * (u[1:] + u[:-1]))  # u belongs to the last radius
    return DirectRays(dep, arr, geo_t, geo_r, path * rad, path * rad - dist, th + dep + arr, rad * np.expm1(low), gain, beyond, mids if layer_paths else None, lengths * rad[:, None] if layer_paths else None)


def bending_angle(profile: AtmosphereProfile, impact_parameter_m: np.ndarray | float, *, radius_m: float = MEAN_EARTH_RADIUS_M) -> np.ndarray:
    """Total bending [rad] of a limb ray from infinity to infinity with impact parameter ``a = n * r`` at its perigee."""
    u, y, q = _layers(profile, radius_m)
    out = []
    for a in np.atleast_1d(impact_parameter_m):
        ya = np.log(a / radius_m)
        i = _find(u, np.log1p(profile.height_m[0] / radius_m))
        if ya < y[i]:
            raise ValueError("impact parameter lies below the surface")
        above = np.flatnonzero(y[i:] > ya)[0] + i
        up = u[above - 1] + (ya - y[above - 1]) / q[above - 1]
        th, _ = _climb(u, y, q, up, u[-2], ya, -1, np.empty(0))
        out.append(2.0 * (th - np.arccos(np.exp(ya - u[-2]))))
    return np.asarray(out)


def k_factor(n_gradient_per_km: float) -> float:
    """Effective Earth radius factor ``1 / (1 + a * dn/dh)`` for a uniform refractivity gradient [N/km]."""
    return 1.0 / (1.0 + MEAN_EARTH_RADIUS_M * n_gradient_per_km * 1e-9)


@njit(cache=True, nogil=True)
def _shoot(u: np.ndarray, y: np.ndarray, q: np.ndarray, u0: float, beta0: float, u_ground: float, theta: np.ndarray, max_bounces: int, out: np.ndarray) -> None:
    """March one ray outwards; ``out[j] = (u, beta, path, turns, bounces)`` at central angle ``theta[j]`` (NaN once lost)."""
    i = _find(u, u0)
    yc = y[i] + q[i] * (u0 - u[i])
    ya = yc + np.log(np.cos(beta0))
    uc, beta, th, path, turns, bounces = u0, beta0, 0.0, 0.0, 0, 0
    if beta < 0.0 and uc == u[i] and i > 0:
        i -= 1
    j = 0
    while j < theta.size:
        # exit of this layer: through the far side the ray heads for, or back through the same side after turning inside
        qi = q[i]
        floor_u, floor_y = (u_ground, y[i] + qi * (u_ground - u[i])) if u[i] < u_ground else (u[i], y[i])
        if beta > 0.0 or (beta == 0.0 and qi > 0.0):
            turn = y[i + 1] < ya
            ue, ye = (floor_u, floor_y) if turn else (u[i + 1], y[i + 1])
            be = np.arccos(min(np.exp(ya - ye), 1.0)) * (-1.0 if turn else 1.0)
        else:
            turn = floor_y < ya
            ue, ye = (u[i + 1], y[i + 1]) if turn else (floor_u, floor_y)
            be = np.arccos(min(np.exp(ya - ye), 1.0)) * (1.0 if turn else -1.0)
        dth = (be - beta) / qi if turn or abs(qi) > 1e-3 else (ue - uc) / np.tan(0.5 * (be + beta))  # noqa: PLR2004
        while j < theta.size and theta[j] <= th + dth:
            d = theta[j] - th
            b = beta + qi * d
            tb = np.tan(beta)
            rise = -np.log(np.cos(qi * d) - tb * np.sin(qi * d)) / qi if abs(qi * d) > 1e-10 else tb * d  # noqa: PLR2004
            out[j, 0], out[j, 1], out[j, 3], out[j, 4] = uc + rise, b, turns + (b * beta < 0.0), bounces
            out[j, 2] = path + np.exp(ya) * d * (np.sin(qi * d) / (qi * d) if abs(qi * d) > 1e-9 else 1.0) / (np.cos(beta) * np.cos(b))  # noqa: PLR2004
            j += 1
        path += np.exp(ya) * dth * (np.sin(qi * dth) / (qi * dth) if abs(qi * dth) > 1e-9 else 1.0) / (np.cos(beta) * np.cos(be))  # noqa: PLR2004
        th += dth
        turns += int(turn)
        uc, beta = ue, be
        if be < 0.0:
            if ue <= u_ground:
                bounces += 1
                if bounces > max_bounces:
                    break
                beta = -be
            else:
                i -= 1
        else:
            i += 1
            if i >= q.size:
                break
    out[j:, :] = np.nan


@dataclass(frozen=True)
class RayPath:
    """One of possibly several rays between two terrestrial points."""

    departure_elevation_rad: float
    arrival_elevation_rad: float  # look direction at the receiver, positive up
    optical_path_m: float
    excess_path_m: float
    defocus_gain: float  # ray-tube power relative to free space (infinite on a caustic)
    turning_points: int
    surface_reflections: int  # apply one surface reflection coefficient per bounce

    @property
    def excess_delay_s(self) -> float:
        """Group delay beyond the straight-line vacuum delay."""
        return self.excess_path_m / C_LIGHT_MPS


def ray_fan(profile: AtmosphereProfile, height_m: float, elevations_rad: np.ndarray, ranges_m: np.ndarray, *, radius_m: float = MEAN_EARTH_RADIUS_M, max_bounces: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Heights [m] and optical paths [m], shape ``(rays, ranges)``, of rays launched at given elevations (coverage plots).

    ``ranges_m`` are increasing ground arcs. Rays that hit the surface more than ``max_bounces`` times end in NaN.
    """
    theta = np.asarray(ranges_m, dtype=np.float64) / radius_m
    if theta.ndim != 1 or np.any(np.diff(theta) <= 0.0) or theta[0] <= 0.0:
        raise ValueError("ranges_m must be positive and increase strictly")
    if height_m < profile.height_m[0]:
        raise ValueError("launch height is below the surface")
    u, y, q = _layers(profile, radius_m)
    out = np.empty((np.size(elevations_rad), theta.size, 5))
    for row, el in zip(out, np.ravel(elevations_rad), strict=True):
        _shoot(u, y, q, np.log1p(height_m / radius_m), float(el), np.log1p(profile.height_m[0] / radius_m), theta, max_bounces, row)
    return radius_m * np.expm1(out[..., 0]), radius_m * out[..., 2]


def trace_multipath(
    profile: AtmosphereProfile, height_tx_m: float, height_rx_m: float, ground_range_m: float, *, radius_m: float = MEAN_EARTH_RADIUS_M, max_elevation_rad: float | None = None, max_bounces: int = 0, num_rays: int = 4001
) -> list[RayPath]:
    """Every ray joining two points over ``ground_range_m`` of arc, sorted by delay (several exist inside a duct).

    Scans ``num_rays`` launch angles within ``max_elevation_rad`` of horizontal (default: 1.5 times the straight-line
    elevation plus 1 degree) and refines each height crossing. Rays closer together than the scan step are missed.
    """
    floor = float(profile.height_m[0])
    if ground_range_m <= 0.0 or min(height_tx_m, height_rx_m) < floor:
        raise ValueError("need a positive range and both heights at or above the surface")
    theta = np.array([ground_range_m / radius_m])
    (dist,), (e_t,), _ = _straight(np.array([radius_m + height_tx_m]), np.array([radius_m + height_rx_m]), theta)
    span = 1.5 * abs(e_t) + np.radians(1.0) if max_elevation_rad is None else float(max_elevation_rad)
    u, y, q = _layers(profile, radius_m)
    u_t, u_r, u_g = (np.log1p(h / radius_m) for h in (height_tx_m, height_rx_m, floor))

    def shoot(beta: float) -> np.ndarray:
        row = np.empty((1, 5))
        _shoot(u, y, q, u_t, beta, u_g, theta, max_bounces, row)
        return row[0]

    betas = np.linspace(-span, span, num_rays | 1) + 1e-12
    fan = np.array([shoot(b) for b in betas])
    miss = fan[:, 0] - u_r
    rays = []
    for i in np.flatnonzero((miss[1:] * miss[:-1] <= 0.0) & (fan[1:, 4] == fan[:-1, 4])):
        lo, hi, f_lo = betas[i], betas[i + 1], miss[i]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            f = shoot(mid)[0] - u_r
            if f * f_lo > 0.0:
                lo, f_lo = mid, f
            else:
                hi = mid
        end = shoot(0.5 * (lo + hi))
        if not abs(end[0] - u_r) * radius_m < 1e-2:  # noqa: PLR2004 - a jump between ray families, not a crossing
            continue
        b0 = 0.5 * (lo + hi)
        step = 1e-3 * (betas[1] - betas[0])
        slope = abs(shoot(b0 + step)[0] - shoot(b0 - step)[0]) / (2.0 * step)
        area = np.exp(3.0 * u_r) * np.sin(theta[0]) * np.cos(end[1]) * slope * radius_m**2
        path = end[2] * radius_m
        rays.append(RayPath(float(b0), float(-end[1]), float(path), float(path - dist), float(dist**2 * np.cos(b0) / area) if area > 0.0 else np.inf, int(end[3]), int(end[4])))
    return sorted(rays, key=lambda r: r.optical_path_m)
