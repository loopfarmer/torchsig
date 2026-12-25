"""Reflection and diffuse scattering from sea and ground: GNSS reflectometry and low-angle multipath.

The surface is the WGS-84 ellipsoid (optionally raised by a constant height). Mirror reflection is the coherent path;
wind-roughened water scatters the rest from facets tilted to the specular slope, the geometric-optics (Kirchhoff) model of
Zavorotny & Voronovich, IEEE TGRS 38(2), 2000::

    sigma0 = pi * |R|^2 * (|q| / q_z)^4 * P(-q_perp / q_z),      q = k * (scattered - incident)

with ``P`` the anisotropic Gaussian slope density. Phasors follow ``exp(+j*w*t)``: lossy permittivity is ``e' - j*e''`` and
grazing angles are measured from the surface.

Limits: large-scale (geometric-optics) scattering only, valid for slopes within a few standard deviations of specular;
no Bragg scattering, breaking waves, swell or height correlation time. Diffuse facets are fixed to the Earth, so the
fading rate comes from platform motion alone, which dominates for aircraft and satellites but not for static receivers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from torchsig.sessions.clock import derive_seed
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory
from torchsig.world.frames import WGS84_A_M, WGS84_B_M, ecef_to_lla, enu_rotation, unit
from torchsig.world.occlusion.targets import sampled_track, two_leg
from torchsig.world.orbits.lighttime import light_time, rotate_earth

if TYPE_CHECKING:
    from torchsig.world.contracts import Trajectory
    from torchsig.world.occlusion.targets import TwoLeg
    from torchsig.world.scene import Receiver, Transmitter, WorldScene

__all__ = [
    "GROUND_CONSTANTS",
    "NoSpecularPointError",
    "RoughSurface",
    "SpecularPoint",
    "SurfaceScatter",
    "circular_reflection",
    "coherent_roughness_factor",
    "delay_doppler_map",
    "diffuse_tracks",
    "divergence_factor",
    "fresnel_reflection",
    "ground_permittivity",
    "scattering_cells",
    "sea_permittivity",
    "sea_slope_variance",
    "specular_point",
    "specular_track",
]

_EPS0 = 8.8541878128e-12
# (relative permittivity, conductivity S/m) read from the curves of ITU-R P.527-3 figure 1 at 1 GHz (reading error about 20 %)
GROUND_CONSTANTS: dict[str, tuple[float, float]] = {"wet_ground": (30.0, 0.15), "medium_dry_ground": (15.0, 0.035), "very_dry_ground": (3.0, 1.5e-4)}
_GROUND_BAND_HZ = (0.5e9, 2.0e9)
_MAX_KNOTS = 400_000


# ----------------------------------------------------------------------------------------------------------------------
# Electrical and roughness properties
# ----------------------------------------------------------------------------------------------------------------------
def sea_permittivity(freq_hz: float, temperature_c: float = 20.0, salinity_psu: float = 35.0) -> complex:
    """Complex relative permittivity ``e' - j*e''`` of sea water (Klein & Swift, IEEE TAP 25(1), 1977, eq. 5 and 9-18).

    Fitted to L- and S-band data; the authors advise it up to X-band, for 0-30 degC and 4-35 psu.
    """
    t, s = float(temperature_c), float(salinity_psu)
    if not (0.0 <= t <= 40.0 and 0.0 <= s <= 40.0 and 0.1e9 <= freq_hz <= 10e9):  # noqa: PLR2004 - model range
        raise ValueError("sea_permittivity covers 0-40 degC, 0-40 psu and 0.1-10 GHz")
    static = (87.134 - 1.949e-1 * t - 1.276e-2 * t**2 + 2.491e-4 * t**3) * (1.0 + 1.613e-5 * s * t - 3.656e-3 * s + 3.210e-5 * s**2 - 4.232e-7 * s**3)
    tau = (1.768e-11 - 6.086e-13 * t + 1.104e-14 * t**2 - 8.111e-17 * t**3) * (1.0 + 2.282e-5 * s * t - 7.638e-4 * s - 7.760e-6 * s**2 + 1.105e-8 * s**3)
    d = 25.0 - t
    beta = 2.033e-2 + 1.266e-4 * d + 2.464e-6 * d**2 - s * (1.849e-5 - 2.551e-7 * d + 2.551e-8 * d**2)
    sigma = s * (0.182521 - 1.46192e-3 * s + 2.09324e-5 * s**2 - 1.28205e-7 * s**3) * math.exp(-d * beta)
    w = 2.0 * math.pi * freq_hz
    return 4.9 + (static - 4.9) / (1.0 + 1j * w * tau) - 1j * sigma / (w * _EPS0)


def ground_permittivity(kind: str, freq_hz: float) -> complex:
    """Complex relative permittivity of a ``GROUND_CONSTANTS`` type, 0.5-2 GHz only (conductivity varies outside)."""
    if kind not in GROUND_CONSTANTS:
        raise KeyError(f"unknown ground {kind!r}; choose from {sorted(GROUND_CONSTANTS)}")
    if not _GROUND_BAND_HZ[0] <= freq_hz <= _GROUND_BAND_HZ[1]:
        raise ValueError("GROUND_CONSTANTS are read at 1 GHz and usable from 0.5 to 2 GHz; pass your own permittivity elsewhere")
    er, sigma = GROUND_CONSTANTS[kind]
    return er - 1j * sigma / (2.0 * math.pi * freq_hz * _EPS0)


def fresnel_reflection(permittivity: complex, grazing_rad: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """``(R_vertical, R_horizontal)`` of a smooth half-space; both tend to -1 at grazing incidence."""
    s, c2 = np.sin(np.asarray(grazing_rad, dtype=np.float64)), np.cos(np.asarray(grazing_rad, dtype=np.float64)) ** 2
    root = np.sqrt(np.asarray(permittivity, dtype=np.complex128) - c2)
    root = np.where(root.imag > 0.0, -root, root)  # field decays into the medium
    return (permittivity * s - root) / (permittivity * s + root), (s - root) / (s + root)


def circular_reflection(permittivity: complex, grazing_rad: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """``(co-polar, cross-polar)`` circular reflection, ``(Rv + Rh)/2`` and ``(Rv - Rh)/2``.

    A right-hand incident wave leaves mostly left-hand (cross) above the Brewster angle and right-hand (co) below it.
    """
    rv, rh = fresnel_reflection(permittivity, grazing_rad)
    return 0.5 * (rv + rh), 0.5 * (rv - rh)


def sea_slope_variance(wind_mps: float, *, band: str = "l_band") -> tuple[float, float]:
    """Upwind and crosswind mean-square slopes of a clean sea for wind speed at about 10 m height.

    ``"optical"``: Cox & Munk, JOSA 44(11), 1954: ``0.00316*U`` and ``0.003 + 0.00192*U`` (fitted for 1-14 m/s).
    ``"l_band"``: the empirical reduction of Katzberg et al., GRL 33, L16602 (2006, coefficients from a secondary source), for 1.575 GHz: ``0.45`` times the same
    expressions with ``U -> f(U)``; ``f = U`` to 3.49 m/s, ``6 ln U - 4`` to 46 m/s, ``0.411 U`` above.
    """
    if not 0.0 < wind_mps <= 70.0:  # noqa: PLR2004
        raise ValueError("wind_mps must lie in (0, 70]")
    u = float(wind_mps)
    if band == "optical":
        return 0.00316 * u, 0.003 + 0.00192 * u
    if band != "l_band":
        raise ValueError("band must be 'l_band' or 'optical'")
    f = u if u <= 3.49 else 6.0 * math.log(u) - 4.0 if u <= 46.0 else 0.411 * u  # noqa: PLR2004 - published break points
    return 0.45 * 0.00316 * f, 0.45 * (0.003 + 0.00192 * f)


def coherent_roughness_factor(height_rms_m: float, grazing_rad: np.ndarray | float, wavelength_m: float) -> np.ndarray:
    """Amplitude of the coherent reflection from Gaussian heights, ``exp(-2 (k h sin g)^2)`` (Ament, Proc. IRE 41, 1953)."""
    return np.exp(-2.0 * (2.0 * math.pi / wavelength_m * height_rms_m * np.sin(grazing_rad)) ** 2)


def divergence_factor(grazing_rad: np.ndarray | float, r1_m: np.ndarray | float, r2_m: np.ndarray | float, radius_m: float = 6_371_008.8) -> np.ndarray:
    """Amplitude loss of a mirror reflection from a convex sphere relative to a plane (Beckmann & Spizzichino, ch. 11)."""
    s, m = np.sin(grazing_rad), 2.0 * np.asarray(r1_m) * r2_m / (radius_m * (np.asarray(r1_m) + r2_m))
    return 1.0 / np.sqrt((1.0 + m / s) * (1.0 + m * s))


@dataclass(frozen=True)
class RoughSurface:
    """Permittivity, slope statistics and small-scale height of a surface.

    ``mss_up``/``mss_cross`` are slope variances along and across ``wind_from_deg`` (clockwise from north); equal values make
    the surface isotropic. ``height_rms_m`` sets the coherent loss.
    """

    permittivity: complex
    mss_up: float
    mss_cross: float
    height_rms_m: float
    wind_from_deg: float = 0.0
    height_m: float = 0.0  # mean surface above the ellipsoid

    def __post_init__(self) -> None:
        """Validate statistics."""
        if min(self.mss_up, self.mss_cross) <= 0.0 or self.height_rms_m < 0.0:
            raise ValueError("slope variances must be positive and height_rms_m non-negative")

    @classmethod
    def sea(cls, wind_mps: float, carrier_hz: float, *, wind_from_deg: float = 0.0, height_rms_m: float | None = None, height_m: float = 0.0) -> RoughSurface:
        """Fully developed open sea: L-band slopes below 3 GHz, optical above; RMS height a quarter of the Pierson-Moskowitz ``Hs = 0.21*U^2/g``."""
        up, cross = sea_slope_variance(wind_mps, band="l_band" if carrier_hz < 3e9 else "optical")  # noqa: PLR2004
        return cls(sea_permittivity(carrier_hz), up, cross, 0.0525 * wind_mps**2 / 9.80665 if height_rms_m is None else height_rms_m, wind_from_deg, height_m)

    def slope_density(self, east: np.ndarray, north: np.ndarray) -> np.ndarray:
        """Gaussian density of the surface slopes ``dz/d(east)``, ``dz/d(north)``."""
        a = math.radians(self.wind_from_deg)
        up, cross = east * math.sin(a) + north * math.cos(a), east * math.cos(a) - north * math.sin(a)
        return np.exp(-0.5 * (up**2 / self.mss_up + cross**2 / self.mss_cross)) / (2.0 * math.pi * math.sqrt(self.mss_up * self.mss_cross))

    def nrcs(self, incident: np.ndarray, scattered: np.ndarray, normal: np.ndarray, reflectivity: np.ndarray) -> np.ndarray:
        """Bistatic scattering coefficient for ECEF unit vectors ``(N, 3)`` and power reflectivity at the facet angle."""
        q = scattered - incident
        qz = np.sum(q * normal, axis=-1)
        east = unit(np.stack([-normal[:, 1], normal[:, 0], np.zeros(len(normal))], axis=-1))
        north = np.cross(normal, east)
        density = self.slope_density(-np.sum(q * east, axis=-1) / qz, -np.sum(q * north, axis=-1) / qz)
        return math.pi * reflectivity * (np.sum(q * q, axis=-1) / qz**2) ** 2 * density


_POLARISATIONS = ("vertical", "horizontal", "circular_co", "circular_cross")


def _reflection(surface: RoughSurface, grazing_rad: np.ndarray, polarisation: str | None) -> np.ndarray:
    """Reflection coefficient; ``None`` stands for 1, for callers that apply the full Fresnel matrix themselves."""
    if polarisation is None:
        return np.ones(np.shape(grazing_rad))
    if polarisation not in _POLARISATIONS:
        raise ValueError(f"polarisation must be one of {_POLARISATIONS}")
    pair = (circular_reflection if polarisation.startswith("circular") else fresnel_reflection)(surface.permittivity, grazing_rad)
    return pair[_POLARISATIONS.index(polarisation) % 2]


# ----------------------------------------------------------------------------------------------------------------------
# Specular geometry
# ----------------------------------------------------------------------------------------------------------------------
class NoSpecularPointError(ValueError):
    """The two ends share no mirror point on the surface."""


@dataclass(frozen=True)
class SpecularPoint:
    """Mirror point on the ellipsoid for ``K`` transmitter/receiver pairs."""

    point_ecef: np.ndarray
    normal: np.ndarray
    grazing_rad: np.ndarray
    r1_m: np.ndarray
    r2_m: np.ndarray


def _to_surface(p: np.ndarray, height_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Drop points along the local normal to height ``height_m``; returns ``(points, normals)``."""
    lla = ecef_to_lla(p)
    normal = enu_rotation(lla[..., 0], lla[..., 1])[..., 2, :]
    return p + (height_m - lla[..., 2])[..., None] * normal, normal


def specular_point(tx_ecef: np.ndarray, rx_ecef: np.ndarray, *, height_m: float = 0.0) -> SpecularPoint:
    """Point of stationary path length on the ellipsoid (Newton iteration on the tangent plane).

    Both ends must be above the surface and in view of the point; otherwise this raises (:class:`NoSpecularPointError` when
    the horizon is in the way).
    """
    tx, rx = np.atleast_2d(np.asarray(tx_ecef, dtype=np.float64)), np.atleast_2d(np.asarray(rx_ecef, dtype=np.float64))
    ht, hr = ecef_to_lla(tx)[:, 2] - height_m, ecef_to_lla(rx)[:, 2] - height_m
    if np.any(ht <= 0.0) or np.any(hr <= 0.0):
        raise ValueError("transmitter and receiver must be above the reflecting surface")
    foot = np.stack([_to_surface(p, height_m)[0] for p in (tx, rx)])
    w = (hr / (ht + hr))[:, None]
    s, n = _to_surface(foot[1] + (foot[0] - foot[1]) * w, height_m)
    for _ in range(60):
        a, b = tx - s, rx - s
        r1, r2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        a, b = a / r1[:, None], b / r2[:, None]
        e1 = unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n[0]))]))
        basis = np.stack([e1, np.cross(n, e1)], axis=1)
        ga, gb = np.einsum("kij,kj->ki", basis, a), np.einsum("kij,kj->ki", basis, b)
        curve = np.sum((a + b) * n, axis=-1) / WGS84_A_M
        eye = np.eye(2)
        hess = (eye - ga[:, :, None] * ga[:, None, :]) / r1[:, None, None] + (eye - gb[:, :, None] * gb[:, None, :]) / r2[:, None, None] + np.maximum(curve, 0.0)[:, None, None] * eye
        step = np.linalg.solve(hess, (ga + gb)[..., None])[..., 0]
        size = np.linalg.norm(step, axis=-1)
        limit = 0.5 * np.minimum(r1, r2)
        step *= np.minimum(1.0, limit / np.maximum(size, 1e-30))[:, None]
        s, n = _to_surface(s + np.einsum("ki,kij->kj", step, basis), height_m)
        if np.all(size < 1e-6 * (1.0 + 1e-6 * np.minimum(r1, r2))):
            break
    a, b = tx - s, rx - s
    r1, r2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    sin_a, sin_b = np.sum(a * n, axis=-1) / r1, np.sum(b * n, axis=-1) / r2
    if np.any(sin_a <= 0.0) or np.any(sin_b <= 0.0) or np.any(np.abs(sin_a - sin_b) > 1e-6):  # noqa: PLR2004
        raise NoSpecularPointError("an end of the link is below the horizon of the reflecting surface")
    return SpecularPoint(s, n, np.arcsin(np.clip(0.5 * (sin_a + sin_b), 0.0, 1.0)), r1, r2)


def _surface_radius(point_ecef: np.ndarray) -> np.ndarray:
    """Gaussian mean radius of curvature of the ellipsoid."""
    s = np.sin(np.radians(ecef_to_lla(point_ecef)[..., 0]))
    e2 = 1.0 - (WGS84_B_M / WGS84_A_M) ** 2
    return WGS84_A_M * math.sqrt(1.0 - e2) / (1.0 - e2 * s * s)


def specular_track(tx: Trajectory, rx: Trajectory, t_s: np.ndarray, *, surface: RoughSurface, carrier_hz: float, polarisation: str | None = "circular_cross", path_id: str = "specular") -> PathTrack:
    """Coherent ground or sea reflection between isotropic antennas at receive times ``t_s``.

    Gain is ``lambda/(4*pi*(r1+r2))`` times the reflection coefficient, spherical divergence and Ament roughness loss. The
    coefficient is a scalar with the signs of :func:`fresnel_reflection`; ``polarisation=None`` leaves it out.
    ``info`` carries ``grazing_rad`` and ``excess_delay_s`` over the direct ray at each knot.
    """
    t = np.asarray(t_s, dtype=np.float64)
    direct = light_time(tx, rx, t)
    delay = direct.delay_s
    for _ in range(4):  # the ellipsoid is symmetric about the spin axis, so it looks the same in every ECEF snapshot
        tx_seen = rotate_earth(tx.state_ecef(t - delay)[0], delay)
        geo = specular_point(tx_seen, direct.rx_ecef, height_m=surface.height_m)
        delay = (geo.r1_m + geo.r2_m) / C_LIGHT_MPS
    wavelength = C_LIGHT_MPS / carrier_hz
    amp = wavelength / (4.0 * math.pi * (geo.r1_m + geo.r2_m)) * divergence_factor(geo.grazing_rad, geo.r1_m, geo.r2_m, _surface_radius(geo.point_ecef))
    amp = amp * coherent_roughness_factor(surface.height_rms_m, geo.grazing_rad, wavelength)
    return PathTrack(
        "ground",
        path_id,
        t,
        delay,
        amp * _reflection(surface, geo.grazing_rad, polarisation),
        aoa_ecef=unit(geo.point_ecef - direct.rx_ecef),
        aod_ecef=rotate_earth(unit(geo.point_ecef - tx_seen), -delay),
        info={"grazing_rad": geo.grazing_rad, "excess_delay_s": delay - direct.delay_s, "polarisation": polarisation},
    )


# ----------------------------------------------------------------------------------------------------------------------
# Diffuse scattering
# ----------------------------------------------------------------------------------------------------------------------
def _cell_power(points: np.ndarray, normal: np.ndarray, tx: np.ndarray, rx: np.ndarray, surface: RoughSurface, wavelength_m: float, polarisation: str | None) -> np.ndarray:
    """``P_rx/P_tx`` per unit surface area between isotropic antennas (bistatic radar equation)."""
    a, b = points - tx, rx - points
    r1, r2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    inc, sca = a / r1[:, None], b / r2[:, None]
    seen = (np.sum(inc * normal, axis=-1) < 0.0) & (np.sum(sca * normal, axis=-1) > 0.0)
    facet_grazing = np.arcsin(np.clip(0.5 * np.linalg.norm(sca - inc, axis=-1), 0.0, 1.0))
    reflectivity = np.abs(_reflection(surface, facet_grazing, polarisation)) ** 2
    out = np.zeros(len(points))
    out[seen] = surface.nrcs(inc[seen], sca[seen], normal[seen], reflectivity[seen]) * (wavelength_m**2 / ((4.0 * math.pi) ** 3 * r1[seen] ** 2 * r2[seen] ** 2))
    diffuse = 1.0 - coherent_roughness_factor(surface.height_rms_m, facet_grazing, wavelength_m) ** 2
    return out * diffuse


def scattering_cells(tx_ecef: np.ndarray, rx_ecef: np.ndarray, *, surface: RoughSurface, wavelength_m: float, polarisation: str | None = "circular_cross", rings: int = 400, spokes: int = 180) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diffuse power by surface cell: ``(points (C, 3), power (C,), area (C,))`` with power as ``P_rx/P_tx``, isotropic antennas.

    Cells lie on a logarithmic polar grid about the specular point out to the horizon of the lower end. Their power is
    multiplied by ``1 - coherent^2`` so that coherent plus diffuse power is that of the slope model alone.
    """
    tx, rx = np.asarray(tx_ecef, dtype=np.float64), np.asarray(rx_ecef, dtype=np.float64)
    geo = specular_point(tx, rx, height_m=surface.height_m)
    s, n = geo.point_ecef[0], geo.normal[0]
    low = float(min(ecef_to_lla(tx)[2], ecef_to_lla(rx)[2]) - surface.height_m)
    outer = min(math.sqrt(2.0 * WGS84_A_M * low) + float(min(geo.r1_m[0], geo.r2_m[0])), 0.7 * WGS84_A_M)
    edges = np.concatenate([[0.0], np.geomspace(1e-4 * low, outer, rings)])
    rho = np.sqrt(0.5 * (edges[1:] ** 2 + edges[:-1] ** 2))
    phi = 2.0 * math.pi * (np.arange(spokes) + 0.5) / spokes
    e1 = unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n))]))
    flat = s + (rho[:, None, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * np.cross(n, e1))).reshape(-1, 3)
    # slide down -n to the ellipsoid x^2/A^2 + y^2/A^2 + z^2/B^2 = 1 (semi-axes raised by the surface height)
    inv = 1.0 / np.array([WGS84_A_M + surface.height_m, WGS84_A_M + surface.height_m, WGS84_B_M + surface.height_m]) ** 2
    qa, qb, qc = float(np.sum(n * n * inv)), np.sum(flat * n * inv, axis=-1), np.sum(flat**2 * inv, axis=-1) - 1.0
    disc = qb**2 - qa * qc
    points = flat - (qc / (qb + np.sqrt(np.maximum(disc, 0.0))))[:, None] * n
    normal = unit(points * inv)
    cosine = normal @ n
    area = np.repeat(math.pi * np.diff(edges**2) / spokes, spokes) / np.maximum(cosine, 1e-3)
    power = _cell_power(points, normal, tx, rx, surface, wavelength_m, polarisation) * area
    ok = (disc > 0.0) & (cosine > 0.0) & (power > 0.0)
    return points[ok], power[ok], area[ok]


def diffuse_tracks(
    tx: Trajectory,
    rx: Trajectory,
    t_s: np.ndarray,
    *,
    surface: RoughSurface,
    carrier_hz: float,
    seed: int,
    facets: int = 128,
    polarisation: str | None = "circular_cross",
    name: str = "diffuse",
) -> list[PathTrack]:
    """Diffuse reflection as ``facets`` equal-power paths off Earth-fixed points, each with its own light-time history.

    Points are drawn by systematic sampling in proportion to their power at mid-track, so the expected power per delay-Doppler
    cell is that of :func:`scattering_cells`; phases are uniform and the sum tends to Rayleigh fading. Gains follow the
    changing geometry, and each path gets the extra knots its own carrier phase needs. With ``height_rms_m = 0`` there is no diffuse part and the list is empty. Keep the track short compared with the time the glistening zone takes to move off the sampled facets.
    """
    if facets < 1:
        raise ValueError("facets must be positive")
    t = np.asarray(t_s, dtype=np.float64)
    wavelength = C_LIGHT_MPS / carrier_hz
    mid = light_time(tx, rx, np.array([0.5 * (t[0] + t[-1])]))
    points, power, _ = scattering_cells(mid.tx_ecef_rx_frame[0], mid.rx_ecef[0], surface=surface, wavelength_m=wavelength, polarisation=polarisation)
    if power.size == 0:  # a surface without small-scale height reflects everything coherently
        return []
    rng = np.random.default_rng(derive_seed(seed, "diffuse_facets", name))
    cumulative = np.cumsum(power)
    total = float(cumulative[-1])
    pick = np.searchsorted(cumulative, total * (np.arange(facets) + rng.random()) / facets, side="right").clip(0, power.size - 1)
    phase = np.exp(2j * math.pi * rng.random(facets))
    out = []
    for i, k in enumerate(pick):
        spot = StaticTrajectory(tuple(points[k]))
        _, normal = _to_surface(points[k], surface.height_m)
        now = _cell_power(points[k][None], normal[None], mid.tx_ecef_rx_frame, mid.rx_ecef, surface, wavelength, polarisation)[0]
        scale = phase[i] * math.sqrt(total / facets / now)

        def path(at: np.ndarray, spot: StaticTrajectory = spot) -> TwoLeg:
            return two_leg(tx, spot, rx, at)

        def gain(at: np.ndarray, leg: TwoLeg, ground: np.ndarray = points[k], normal: np.ndarray = normal, scale: complex = scale) -> np.ndarray:
            sent, heard = ground - leg.r1_m[:, None] * leg.incident, ground + leg.r2_m[:, None] * leg.scattered
            return scale * np.sqrt(_cell_power(np.tile(ground, (at.size, 1)), np.tile(normal, (at.size, 1)), sent, heard, surface, wavelength, polarisation))

        out.append(sampled_track(path, gain, t, carrier_hz, f"{name}/{i}", "scatter", _MAX_KNOTS, {"facet_ecef": points[k]}))
    return out


def delay_doppler_map(
    tx_state: tuple[np.ndarray, np.ndarray],
    rx_state: tuple[np.ndarray, np.ndarray],
    delays_s: np.ndarray,
    dopplers_hz: np.ndarray,
    *,
    surface: RoughSurface,
    carrier_hz: float,
    chip_s: float,
    coherent_time_s: float,
    polarisation: str = "circular_cross",
) -> np.ndarray:
    """Mean diffuse delay-Doppler map ``P(delay, Doppler)`` relative to transmitted power (Zavorotny-Voronovich integral).

    States are ECEF ``(position, velocity)`` of one instant. Delay and Doppler are relative to the specular point. The
    ambiguity function is a triangle of half-width ``chip_s`` in delay times ``sinc^2`` of ``coherent_time_s`` in Doppler.
    """
    tx, rx = np.asarray(tx_state[0], dtype=np.float64), np.asarray(rx_state[0], dtype=np.float64)
    wavelength = C_LIGHT_MPS / carrier_hz
    points, power, _ = scattering_cells(tx, rx, surface=surface, wavelength_m=wavelength, polarisation=polarisation)
    geo = specular_point(tx, rx, height_m=surface.height_m)
    at = np.concatenate([geo.point_ecef, points])
    a, b = tx - at, rx - at
    r1, r2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    delay = (r1 + r2) / C_LIGHT_MPS
    rate = (a @ np.asarray(tx_state[1])) / r1 + (b @ np.asarray(rx_state[1])) / r2
    delay, doppler = delay[1:] - delay[0], -(rate[1:] - rate[0]) / wavelength
    triangle = np.clip(1.0 - np.abs(np.asarray(delays_s)[:, None] - delay) / chip_s, 0.0, None) ** 2
    comb = np.sinc((np.asarray(dopplers_hz)[:, None] - doppler) * coherent_time_s) ** 2
    return (triangle * power) @ comb.T


@dataclass(frozen=True)
class SurfaceScatter:
    """``scatter_models`` entry of ``torchsig.world.scene.WorldScene`` adding sea or ground reflection to every link.

    Each path carries the transmitted field through the Fresnel matrix of its facet (vertical and horizontal parts reflected
    separately) to the receive antenna, so any pair of antennas sees its own co- or cross-polar level and phase. Leave the
    scene's own ``ground`` unset when ``coherent`` is true. Links without a mirror point (an end below the horizon) get no paths.
    """

    surface: RoughSurface
    facets: int = 128
    coherent: bool = True
    seed: int = 0

    def __call__(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float) -> list[PathTrack]:
        """Specular and diffuse tracks with antenna patterns applied."""
        common = {"surface": self.surface, "carrier_hz": carrier_hz, "polarisation": None}
        try:
            mirror = specular_track(tx.trajectory, rx.trajectory, t_s, **common)
        except NoSpecularPointError:
            return []
        seed = derive_seed(self.seed, "surface_scatter", f"{tx.id}|{rx.id}")
        tracks = [mirror] if self.coherent else []
        tracks += diffuse_tracks(tx.trajectory, rx.trajectory, t_s, facets=self.facets, seed=seed, **common)
        return [_through_fresnel_matrix(scene, tx, rx, trk, self.surface.permittivity) for trk in tracks]


def _through_fresnel_matrix(scene: WorldScene, tx: Transmitter, rx: Receiver, track: PathTrack, permittivity: complex) -> PathTrack:
    """Couple a unit-reflectivity track to both antennas by reflection from a facet tilted to its specular slope."""
    e_tx = scene.antenna_field(tx, track.t_s - track.delay_s, track.aod_ecef, tx.carrier_hz)
    e_rx = scene.antenna_field(rx, track.t_s, track.aoa_ecef, tx.carrier_hz)
    k_in, q = track.aod_ecef, -track.aoa_ecef - track.aod_ecef
    normal, across = unit(q), unit(np.cross(k_in, q))
    rv, rh = fresnel_reflection(permittivity, np.arcsin(np.clip(0.5 * np.linalg.norm(q, axis=-1), 0.0, 1.0)))
    horizontal = np.sum(e_tx * across, axis=-1, keepdims=True) * across
    # a conductor (Rv = 1, Rh = -1) returns -e + 2*(n.e)*n, i.e. minus the mirror image of the field vector
    image = rh[:, None] * horizontal - rv[:, None] * (e_tx - horizontal)
    e_out = image - 2.0 * np.sum(normal * image, axis=-1, keepdims=True) * normal
    return replace(track, gain=track.gain * np.sum(e_rx * e_out, axis=-1))
