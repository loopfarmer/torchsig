"""Vectorised WGS-84 / Earth-rotation frame conversions (``(..., 3)`` float64 arrays, metres and radians).

Angles use ENU conventions: azimuth clockwise from north, elevation up from the local horizontal.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "OMEGA_EARTH_RAD_S",
    "WGS84_A_M",
    "WGS84_B_M",
    "WGS84_E2",
    "WGS84_F",
    "az_el_from_enu",
    "ecef_to_enu",
    "ecef_to_lla",
    "enu_rotation",
    "enu_to_ecef",
    "inertial_to_ecef",
    "lla_to_ecef",
    "segment_min_radius",
    "unit",
    "unit_from_az_el",
]

WGS84_A_M = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B_M = WGS84_A_M * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
OMEGA_EARTH_RAD_S = 7.2921151467e-5


def unit(v: np.ndarray) -> np.ndarray:
    """Normalise the last axis (zero vectors stay zero)."""
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0.0)


def lla_to_ecef(lla_deg_m: np.ndarray) -> np.ndarray:
    """Geodetic ``(lat_deg, lon_deg, height_m)`` to ECEF metres."""
    lla = np.asarray(lla_deg_m, dtype=np.float64)
    lat, lon, h = np.radians(lla[..., 0]), np.radians(lla[..., 1]), lla[..., 2]
    n = WGS84_A_M / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon), (n * (1.0 - WGS84_E2) + h) * np.sin(lat)], axis=-1)


def ecef_to_lla(ecef_m: np.ndarray) -> np.ndarray:
    """ECEF metres to geodetic ``(lat_deg, lon_deg, height_m)``; sub-micrometre from ground to GEO."""
    p = np.asarray(ecef_m, dtype=np.float64)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    rho = np.hypot(x, y)
    ep2 = WGS84_E2 / (1.0 - WGS84_E2)
    beta = np.arctan2(z * WGS84_A_M, rho * WGS84_B_M)
    lat = np.arctan2(z + ep2 * WGS84_B_M * np.sin(beta) ** 3, rho - WGS84_E2 * WGS84_A_M * np.cos(beta) ** 3)
    for _ in range(3):  # Bowring iteration
        beta = np.arctan2((1.0 - WGS84_F) * np.sin(lat), np.cos(lat))
        lat = np.arctan2(z + ep2 * WGS84_B_M * np.sin(beta) ** 3, rho - WGS84_E2 * WGS84_A_M * np.cos(beta) ** 3)
    s, c = np.sin(lat), np.cos(lat)
    n = WGS84_A_M / np.sqrt(1.0 - WGS84_E2 * s * s)
    h = rho * c + z * s - n * (1.0 - WGS84_E2 * s * s)
    return np.stack([np.degrees(lat), np.degrees(np.arctan2(y, x)), h], axis=-1)


def enu_rotation(lat_deg: np.ndarray | float, lon_deg: np.ndarray | float) -> np.ndarray:
    """Rotation ``R`` (rows = E, N, U in ECEF) with ``v_enu = R @ v_ecef``; shape ``(..., 3, 3)``."""
    lat, lon = np.radians(np.asarray(lat_deg, dtype=np.float64)), np.radians(np.asarray(lon_deg, dtype=np.float64))
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    zero = np.zeros_like(sl * so)
    return np.stack(
        [
            np.stack([-so + zero, co + zero, zero], axis=-1),
            np.stack([-sl * co, -sl * so, cl + zero], axis=-1),
            np.stack([cl * co, cl * so, sl + zero], axis=-1),
        ],
        axis=-2,
    )


def ecef_to_enu(ecef_m: np.ndarray, origin_lla: tuple[float, float, float], *, vector: bool = False) -> np.ndarray:
    """ECEF points to ENU about ``origin_lla`` (``vector=True`` rotates directions/velocities only)."""
    p = np.asarray(ecef_m, dtype=np.float64)
    if not vector:
        p = p - lla_to_ecef(np.asarray(origin_lla))
    return p @ enu_rotation(origin_lla[0], origin_lla[1]).T


def enu_to_ecef(enu_m: np.ndarray, origin_lla: tuple[float, float, float], *, vector: bool = False) -> np.ndarray:
    """ENU about ``origin_lla`` to ECEF points (``vector=True`` rotates directions/velocities only)."""
    p = np.asarray(enu_m, dtype=np.float64) @ enu_rotation(origin_lla[0], origin_lla[1])
    return p if vector else p + lla_to_ecef(np.asarray(origin_lla))


def az_el_from_enu(enu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth (clockwise from north, ``[0, 2*pi)``) and elevation of ENU vectors."""
    v = np.asarray(enu, dtype=np.float64)
    return np.mod(np.arctan2(v[..., 0], v[..., 1]), 2.0 * np.pi), np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1]))


def unit_from_az_el(az_rad: np.ndarray | float, el_rad: np.ndarray | float) -> np.ndarray:
    """ENU unit vector pointing along azimuth/elevation."""
    az, el = np.asarray(az_rad, dtype=np.float64), np.asarray(el_rad, dtype=np.float64)
    return np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el) * np.ones_like(az)], axis=-1)


def inertial_to_ecef(pos_m: np.ndarray, vel_mps: np.ndarray, theta_rad: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate inertial (TEME / true-equator) state to ECEF by sidereal angle ``theta_rad`` (polar motion ignored)."""
    p, v = np.asarray(pos_m, dtype=np.float64), np.asarray(vel_mps, dtype=np.float64)
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    pe = np.stack([c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1], p[..., 2]], axis=-1)
    ve = np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], axis=-1)
    ve[..., 0] += OMEGA_EARTH_RAD_S * pe[..., 1]
    ve[..., 1] -= OMEGA_EARTH_RAD_S * pe[..., 0]
    return pe, ve


def segment_min_radius(a_ecef: np.ndarray, b_ecef: np.ndarray) -> np.ndarray:
    """Smallest geocentric distance along straight segments ``a -> b`` (Earth-blockage test)."""
    a, b = np.asarray(a_ecef, dtype=np.float64), np.asarray(b_ecef, dtype=np.float64)
    d = b - a
    dd = np.sum(d * d, axis=-1)
    s = np.clip(np.divide(-np.sum(a * d, axis=-1), dd, out=np.zeros_like(dd), where=dd > 0.0), 0.0, 1.0)
    return np.linalg.norm(a + s[..., None] * d, axis=-1)
