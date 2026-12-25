"""Layered atmosphere profiles, radio refractivity and duct detection.

A profile is pressure, temperature and water-vapour pressure at increasing heights above mean sea level; refractivity
``N = (n - 1) * 1e6`` follows from ITU-R P.453-14 eq. (6) and modified refractivity is ``M = N + 1e6 * h / a``. Humidity
therefore changes delay, bending, ducting and absorption together, from one set of numbers.

The first height of a profile is the ground (or sea) surface. Duct constructors take heights above that surface and
change temperature and humidity, not refractivity alone, so every profile stays hydrostatic and at or below saturation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from torchsig.world.contracts import C_LIGHT_MPS as _C

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "MEAN_EARTH_RADIUS_M",
    "AtmosphereProfile",
    "Duct",
    "RangeDependentProfile",
    "default_heights",
    "desert_profile",
    "elevated_duct",
    "evaporation_duct",
    "find_ducts",
    "itu_regional",
    "nocturnal_inversion",
    "refractivity",
    "saturation_vapour_pressure",
    "standard_atmosphere",
    "subrefractive_layer",
    "surface_duct",
]

MEAN_EARTH_RADIUS_M = 6_371_000.0
_GEOPOTENTIAL_RADIUS_M = 6_356_766.0  # P.835-6 eq. (1)
_G0 = 9.80665
_R_DRY = 287.053  # J/(kg K), US Standard Atmosphere 1976
_EPS = 0.378  # 1 - M_water / M_dry
_K1, _K2, _K3 = 77.6, 72.0, 3.75e5  # P.453-14 eq. (6)
_VAPOUR_DENSITY = 216.7  # e[hPa] = rho[g/m^3] * T / 216.7, P.835-6 eq. (8)
_MIXING_FLOOR = 2e-6  # P.835-6 section 1.2
_ROUGHNESS_M = 1.5e-4  # aerodynamic roughness length of the evaporation-duct model
_FREEZING_K = 273.15
_TOP_M = 100_000.0


def saturation_vapour_pressure(temperature_k: np.ndarray | float, pressure_hpa: np.ndarray | float = 1013.25) -> np.ndarray:
    """Saturation vapour pressure [hPa] over water (above 0 C) or ice (below), ITU-R P.453-14 eqs. (9)-(10)."""
    t = np.asarray(temperature_k, dtype=np.float64) - _FREEZING_K
    p = np.asarray(pressure_hpa, dtype=np.float64)
    t = np.maximum(t, -120.0)  # the fit's denominator t + c must stay positive in the mesosphere, where e is ~0 anyway
    water = (1.0 + 1e-4 * (7.2 + p * (0.0320 + 5.9e-6 * t * t))) * 6.1121 * np.exp((18.678 - t / 234.5) * t / (t + 257.14))
    ice = (1.0 + 1e-4 * (2.2 + p * (0.0383 + 6.4e-6 * t * t))) * 6.1115 * np.exp((23.036 - t / 333.7) * t / (t + 279.82))
    return np.where(t >= 0.0, water, ice)


def refractivity(pressure_hpa: np.ndarray, temperature_k: np.ndarray, vapour_hpa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dry and wet refractivity ``(N_dry, N_wet)`` [N-units] from TOTAL pressure, ITU-R P.453-14 eqs. (3)-(4)."""
    t, e = np.asarray(temperature_k, dtype=np.float64), np.asarray(vapour_hpa, dtype=np.float64)
    return _K1 * (np.asarray(pressure_hpa, dtype=np.float64) - e) / t, _K2 * e / t + _K3 * e / t**2


def _vapour_from_refractivity(n_units: np.ndarray, pressure_hpa: np.ndarray, temperature_k: np.ndarray) -> np.ndarray:
    """Vapour pressure that gives ``n_units`` at known pressure and temperature (inverse of :func:`refractivity`)."""
    return (n_units - _K1 * pressure_hpa / temperature_k) / ((_K2 - _K1) / temperature_k + _K3 / temperature_k**2)


def _hydrostatic(height_m: np.ndarray, temperature_k: np.ndarray, vapour_hpa: np.ndarray, surface_hpa: float) -> np.ndarray:
    """Hydrostatic pressure [hPa] of moist air under altitude-dependent gravity."""
    p = np.full(height_m.size, float(surface_hpa))
    g = _G0 * (_GEOPOTENTIAL_RADIUS_M / (_GEOPOTENTIAL_RADIUS_M + height_m)) ** 2
    for _ in range(4):  # virtual temperature depends weakly on pressure
        rate = g * (1.0 - _EPS * vapour_hpa / p) / (_R_DRY * temperature_k)
        p = surface_hpa * np.exp(-np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(height_m))]))
    return p


def default_heights(surface_height_m: float = 0.0) -> np.ndarray:
    """Heights [m] from the surface to 100 km: centimetres at the surface, 10 m to 3 km, 50 m to 12 km, then 250 m."""
    if not -500.0 <= surface_height_m <= 9000.0:  # noqa: PLR2004
        raise ValueError("surface_height_m must be between -500 and 9000 m")
    above = np.concatenate([[0.0], np.geomspace(0.01, 40.0, 60), np.arange(50.0, 3000.0, 10.0), np.arange(3000.0, 12_000.0, 50.0)])
    fixed = np.arange(12_000.0, _TOP_M + 1.0, 250.0)
    low = surface_height_m + above
    return np.concatenate([low[low < fixed[0] - 1.0], fixed])


@dataclass(frozen=True)
class AtmosphereProfile:
    """Pressure, temperature and vapour pressure at strictly increasing heights above mean sea level.

    ``pressure_hpa`` is TOTAL pressure. The medium is vacuum above the last height. ``height_m[0]`` is the surface.
    """

    height_m: np.ndarray
    pressure_hpa: np.ndarray
    temperature_k: np.ndarray
    vapour_hpa: np.ndarray
    name: str = "custom"

    def __post_init__(self) -> None:
        """Validate shapes and physical ranges and freeze float64 copies."""
        for key in ("height_m", "pressure_hpa", "temperature_k", "vapour_hpa"):
            value = np.array(getattr(self, key), dtype=np.float64)
            if value.ndim != 1 or value.size < 2 or value.size != np.size(self.height_m) or not np.all(np.isfinite(value)):  # noqa: PLR2004
                raise ValueError("profile arrays must be finite, one-dimensional and equally long (two or more levels)")
            value.setflags(write=False)
            object.__setattr__(self, key, value)
        if np.any(np.diff(self.height_m) <= 0.0):
            raise ValueError("height_m must increase strictly")
        if np.any(self.temperature_k <= 0.0) or np.any(self.vapour_hpa < 0.0) or np.any(self.pressure_hpa < self.vapour_hpa):
            raise ValueError("need temperature > 0 and 0 <= vapour pressure <= total pressure")

    @classmethod
    def from_refractivity(cls, height_m: np.ndarray, n_units: np.ndarray, *, name: str = "refractivity") -> AtmosphereProfile:
        """Profile with prescribed refractivity, carried by dry air at 288.15 K.

        For refraction studies only: its pressure is not hydrostatic, so do not use it for absorption or zenith delays.
        """
        n = np.asarray(n_units, dtype=np.float64)
        if np.any(n < 0.0):
            raise ValueError("neutral-atmosphere refractivity cannot be negative")
        t = np.full(n.shape, 288.15)
        return cls(np.asarray(height_m), n * t / _K1, t, np.zeros(n.shape), name)

    @classmethod
    def from_sounding(cls, height_m: np.ndarray, temperature_k: np.ndarray, relative_humidity: np.ndarray, surface_pressure_hpa: float, *, name: str = "sounding") -> AtmosphereProfile:
        """Hydrostatic profile from a radiosonde-style ascent (relative humidity 0-1); standard atmosphere above its top."""
        z, t, rh = (np.asarray(v, dtype=np.float64) for v in (height_m, temperature_k, relative_humidity))
        if np.any(rh < 0.0) or np.any(rh > 1.0):
            raise ValueError("relative_humidity is a fraction between 0 and 1")
        std = standard_atmosphere(float(z[0]))
        h = np.union1d(z, std.height_m)
        t_std = np.interp(h, std.height_m, std.temperature_k)
        over = np.maximum(h - z[-1], 0.0)
        temp = np.where(over > 0.0, t_std + (t[-1] - np.interp(z[-1], h, t_std)) * np.exp(-over / 2000.0), np.interp(h, z, t))
        top = int(np.searchsorted(h, z[-1]))
        p = np.interp(h, std.height_m, std.pressure_hpa)
        for _ in range(3):
            e_sat = saturation_vapour_pressure(temp, p)
            e = np.interp(h, z, rh) * e_sat
            e = np.where(over > 0.0, np.minimum(e[top] * np.exp(-over / 2000.0), e_sat), e)
            p = _hydrostatic(h, temp, e, surface_pressure_hpa)
        return cls(h, p, temp, np.minimum(e, p), name)

    @cached_property
    def n_units(self) -> np.ndarray:
        """Refractivity N at the levels."""
        dry, wet = refractivity(self.pressure_hpa, self.temperature_k, self.vapour_hpa)
        return dry + wet

    @cached_property
    def m_units(self) -> np.ndarray:
        """Modified refractivity ``M = N + 1e6*h/a`` at the levels (``a`` = 6371 km)."""
        return self.n_units + 1e6 * self.height_m / MEAN_EARTH_RADIUS_M

    @property
    def vapour_density_g_m3(self) -> np.ndarray:
        """Water-vapour density at the levels."""
        return _VAPOUR_DENSITY * self.vapour_hpa / self.temperature_k

    @property
    def relative_humidity(self) -> np.ndarray:
        """Relative humidity (fraction) at the levels."""
        return self.vapour_hpa / saturation_vapour_pressure(self.temperature_k, self.pressure_hpa)

    def refractivity_at(self, height_m: np.ndarray | float) -> np.ndarray:
        """Refractivity [N-units], linear between levels, zero above the top; raises below the surface."""
        h = np.asarray(height_m, dtype=np.float64)
        if np.any(h < self.height_m[0] - 1e-6):
            raise ValueError("height is below the profile surface")
        return np.interp(h, self.height_m, self.n_units, right=0.0)

    def precipitable_water_mm(self) -> float:
        """Column water vapour above the surface [mm = kg/m^2]."""
        return float(np.trapezoid(self.vapour_density_g_m3, self.height_m)) * 1e-3

    def resampled(self, height_m: np.ndarray) -> AtmosphereProfile:
        """Same atmosphere on other heights inside the original span (log-linear pressure)."""
        h = np.asarray(height_m, dtype=np.float64)
        if h[0] < self.height_m[0] or h[-1] > self.height_m[-1]:
            raise ValueError("resampling heights must lie inside the profile")
        p = np.exp(np.interp(h, self.height_m, np.log(np.maximum(self.pressure_hpa, 1e-300))))
        return replace(self, height_m=h, pressure_hpa=p, temperature_k=np.interp(h, self.height_m, self.temperature_k), vapour_hpa=np.minimum(np.interp(h, self.height_m, self.vapour_hpa), p))


@dataclass(frozen=True)
class RangeDependentProfile:
    """Profiles at increasing ranges [m] along a path; refractivity is interpolated linearly in range and held outside."""

    range_m: tuple[float, ...]
    profiles: tuple[AtmosphereProfile, ...]

    def __post_init__(self) -> None:
        """Validate ranges and the common surface height."""
        if len(self.range_m) != len(self.profiles) or len(self.range_m) < 1 or np.any(np.diff(self.range_m) <= 0.0):
            raise ValueError("range_m must increase strictly and match profiles")
        if len({float(p.height_m[0]) for p in self.profiles}) != 1:
            raise ValueError("all profiles must share one surface height; use a terrain profile for relief")

    def refractivity_at(self, range_m: float, height_m: np.ndarray) -> np.ndarray:
        """Refractivity [N-units] at one range and many heights."""
        x = np.asarray(self.range_m)
        i = int(np.clip(np.searchsorted(x, range_m) - 1, 0, max(len(x) - 2, 0)))
        first = self.profiles[i].refractivity_at(height_m)
        if len(x) == 1 or range_m <= x[i]:
            return first
        w = min((range_m - x[i]) / (x[i + 1] - x[i]), 1.0)
        return (1.0 - w) * first + w * self.profiles[i + 1].refractivity_at(height_m)


def _us_standard(height_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Temperature [K] and pressure [hPa] of ITU-R P.835-6 Annex 1 eqs. (2)-(5) (US Standard Atmosphere 1976)."""
    h = height_m / 1000.0
    hp = 6356.766 * h / (6356.766 + h)
    base = np.array([-1.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0])
    t_base = np.array([288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65])
    lapse = np.array([-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0])
    p_base = np.array([1013.25, 226.3226, 54.74980, 8.680422, 1.109106, 0.6694167, 0.03956649])
    i = np.clip(np.searchsorted(base, hp, side="right") - 1, 0, base.size - 1)
    dh = hp - np.where(i == 0, 0.0, base[i])
    t = t_base[i] + lapse[i] * dh
    with np.errstate(divide="ignore", invalid="ignore"):
        p = p_base[i] * np.where(lapse[i] == 0.0, np.exp(-34.1632 * dh / t_base[i]), (t_base[i] / t) ** (34.1632 / lapse[i]))
    high = h > 86.0  # noqa: PLR2004
    t_high = np.where(h <= 91.0, 186.8673, 263.1905 - 76.3232 * np.sqrt(np.clip(1.0 - ((h - 91.0) / 19.9429) ** 2, 0.0, 1.0)))  # noqa: PLR2004
    p_high = np.exp(95.571899 - 4.011801 * h + 6.424731e-2 * h**2 - 4.789660e-4 * h**3 + 1.340543e-6 * h**4)
    return np.where(high, t_high, t), np.where(high, p_high, p)


def standard_atmosphere(surface_height_m: float = 0.0, *, vapour_density_g_m3: float = 7.5, vapour_scale_m: float = 2000.0) -> AtmosphereProfile:
    """ITU-R P.835-6 Annex 1 mean annual global atmosphere; vapour density is the sea-level value (0 gives dry air)."""
    if vapour_density_g_m3 < 0.0 or vapour_scale_m <= 0.0:
        raise ValueError("vapour density must be non-negative and its scale height positive")
    h = default_heights(surface_height_m)
    t, p = _us_standard(h)
    e = vapour_density_g_m3 * np.exp(-h / vapour_scale_m) * t / _VAPOUR_DENSITY
    if vapour_density_g_m3 > 0.0:
        e = np.maximum(e, _MIXING_FLOOR * p)
    if e[0] > saturation_vapour_pressure(t[0], p[0]):
        raise ValueError("vapour density exceeds saturation at the surface temperature")
    return AtmosphereProfile(h, p, t, e, "standard")


# P.835-6 Annex 1 sections 2-4: surface pressure, temperature pieces (start km, function of km), log vapour density polynomial.
_REGIONAL: dict[str, tuple[float, tuple, tuple[float, ...], float]] = {
    "low_latitude": (
        1012.0306,
        ((0, lambda h: 300.4222 - 6.3533 * h + 0.005886 * h**2), (17, lambda h: 194 + (h - 17) * 2.533), (47, lambda h: 270 + 0 * h), (52, lambda h: 270 - (h - 52) * 3.0714), (80, lambda h: 184 + 0 * h)),
        (19.6542, -0.2313, -0.1122, 0.01351, -0.0005923),
        15.0,
    ),
    "mid_latitude_summer": (
        1012.8186,
        (
            (0, lambda h: 294.9838 - 5.2159 * h - 0.07109 * h**2),
            (13, lambda h: 215.15 + 0 * h),
            (17, lambda h: 215.15 * np.exp((h - 17) * 0.008128)),
            (47, lambda h: 275 + 0 * h),
            (53, lambda h: 275 + (1 - np.exp((h - 53) * 0.06)) * 20),
            (80, lambda h: 175 + 0 * h),
        ),
        (14.3542, -0.4174, -0.02290, 0.001007),
        15.0,
    ),
    "mid_latitude_winter": (
        1018.8627,
        (
            (0, lambda h: 272.7241 - 3.6217 * h - 0.1759 * h**2),
            (10, lambda h: 218 + 0 * h),
            (33, lambda h: 218 + (h - 33) * 3.3571),
            (47, lambda h: 265 + 0 * h),
            (53, lambda h: 265 - (h - 53) * 2.0370),
            (80, lambda h: 210 + 0 * h),
        ),
        (3.4742, -0.2697, -0.03604, 0.0004489),
        10.0,
    ),
    "high_latitude_summer": (
        1008.0278,
        (
            (0, lambda h: 286.8374 - 4.7805 * h - 0.1402 * h**2),
            (10, lambda h: 225 + 0 * h),
            (23, lambda h: 225 * np.exp((h - 23) * 0.008317)),
            (48, lambda h: 277 + 0 * h),
            (53, lambda h: 277 - (h - 53) * 4.0769),
            (79, lambda h: 171 + 0 * h),
        ),
        (8.988, -0.3614, -0.005402, -0.001955),
        15.0,
    ),
    "high_latitude_winter": (
        1010.8828,
        ((0, lambda h: 257.4345 + 2.3474 * h - 1.5479 * h**2 + 0.08473 * h**3), (8.5, lambda h: 217.5 + 0 * h), (30, lambda h: 217.5 + (h - 30) * 2.125), (50, lambda h: 260 + 0 * h), (54, lambda h: 260 - (h - 54) * 1.667)),
        (1.2319, 0.07481, -0.0981, 0.00281),
        10.0,
    ),
}


def itu_regional(region: str, surface_height_m: float = 0.0) -> AtmosphereProfile:
    """Seasonal/latitude reference atmosphere of ITU-R P.835-6 Annex 1 sections 2-4.

    ``low_latitude`` is the moist tropical column (19.7 g/m^3 at sea level). Temperature and vapour follow the
    Recommendation. Pressure is integrated hydrostatically from the Recommendation's sea-level value, because its own
    polynomial is not in balance with its temperature (4 % low at 6 km for ``mid_latitude_winter``).
    """
    if region not in _REGIONAL:
        raise ValueError(f"unknown region {region!r}; choose from {sorted(_REGIONAL)}")
    p0, pieces, (rho0, *poly), top_km = _REGIONAL[region]
    h = default_heights(surface_height_m)
    grid = np.concatenate([np.linspace(min(surface_height_m, 0.0), max(surface_height_m, 0.0), 101)[:-1], h]) if surface_height_m > 0.0 else h
    km = grid / 1000.0
    t = np.select([km >= start for start, _ in reversed(pieces)], [fn(km) for _, fn in reversed(pieces)], default=pieces[0][1](km))
    rho = np.where(km <= top_km, rho0 * np.exp(sum(c * np.minimum(km, top_km) ** (i + 1) for i, c in enumerate(poly))), 0.0)
    e = rho * t / _VAPOUR_DENSITY
    if surface_height_m < 0.0:
        p0 *= float(np.exp(-_G0 * surface_height_m / (_R_DRY * t[0])))
    p = _hydrostatic(grid, t, e, p0)
    keep = grid >= surface_height_m - 1e-9
    return AtmosphereProfile(grid[keep], p[keep], t[keep], np.maximum(e, _MIXING_FLOOR * p)[keep], region)


def desert_profile(surface_height_m: float = 0.0, *, surface_temperature_k: float = 313.15, surface_humidity: float = 0.10, vapour_scale_m: float = 2500.0) -> AtmosphereProfile:
    """Hot dry daytime column: dry-adiabatic mixed layer to 3 km, 6.5 K/km above, standard stratosphere.

    A constructed example (typical mid-afternoon values), not a published reference atmosphere.
    """
    if not 0.0 <= surface_humidity <= 1.0:
        raise ValueError("surface_humidity is a fraction between 0 and 1")
    h = default_heights(surface_height_m)
    z = h - h[0]
    t_std, p_std = _us_standard(h)
    t = np.maximum(surface_temperature_k - 9.8e-3 * np.minimum(z, 3000.0) - 6.5e-3 * np.maximum(z - 3000.0, 0.0), t_std)
    e0 = surface_humidity * float(saturation_vapour_pressure(surface_temperature_k, p_std[0]))
    e = np.minimum(e0 * np.exp(-z / vapour_scale_m), 0.95 * saturation_vapour_pressure(t, p_std))
    p = _hydrostatic(h, t, e, float(p_std[0]))
    return AtmosphereProfile(h, p, t, np.maximum(np.minimum(e, p), _MIXING_FLOOR * p), "desert")


def nocturnal_inversion(base: AtmosphereProfile | None = None, *, depth_m: float = 150.0, strength_k: float = 8.0) -> AtmosphereProfile:
    """Radiation inversion: air within ``depth_m`` of the ground is cooled by up to ``strength_k`` at the surface.

    Vapour is unchanged except where the cooled air would exceed 98 % humidity (dew formation removes it), so refraction
    may be super-refractive, trapping or sub-refractive depending on the moisture of ``base`` (default: standard).
    """
    base = base or standard_atmosphere()
    if depth_m <= 0.0 or strength_k < 0.0:
        raise ValueError("depth_m must be positive and strength_k non-negative")
    prof = base.resampled(np.union1d(base.height_m, base.height_m[0] + depth_m))
    z = prof.height_m - prof.height_m[0]
    t = prof.temperature_k - strength_k * np.clip(1.0 - z / depth_m, 0.0, 1.0)
    e = np.minimum(prof.vapour_hpa, np.where(z < depth_m, 0.98 * saturation_vapour_pressure(t, prof.pressure_hpa), np.inf))
    return AtmosphereProfile(prof.height_m, _hydrostatic(prof.height_m, t, e, float(prof.pressure_hpa[0])), t, e, "nocturnal_inversion")


def _overlay(base: AtmosphereProfile, start_m: float, top_m: float, shape: Callable[[np.ndarray], np.ndarray], name: str, *, warming_k: float = 0.0, start_vapour_hpa: float | None = None) -> AtmosphereProfile:
    """Set the humidity between ``start_m`` and ``top_m`` so that ``M(z) - M(start_m) = shape(z)``.

    Above ``top_m`` vapour keeps the base shape, scaled to be continuous, and the ``warming_k`` inversion decays over
    1.5 km. ``start_vapour_hpa`` replaces the vapour pressure at ``start_m``.
    """
    h0 = float(base.height_m[0])
    prof = base.resampled(np.union1d(base.height_m, [h0 + start_m, h0 + top_m]))
    h, z = prof.height_m, prof.height_m - h0
    first, last = int(np.argmin(np.abs(z - start_m))), int(np.argmin(np.abs(z - top_m)))
    seg = slice(first, last + 1)
    t = prof.temperature_k + warming_k * np.clip((z - start_m) / (top_m - start_m), 0.0, 1.0) * np.exp(-np.maximum(z - top_m, 0.0) / 1500.0)
    e, p = prof.vapour_hpa.copy(), prof.pressure_hpa
    if start_vapour_hpa is not None:
        e[first] = start_vapour_hpa
    rise = shape(z[seg]) - 1e6 * (z[seg] - z[first]) / MEAN_EARTH_RADIUS_M
    for _ in range(4):  # pressure changes slightly with the new temperature and humidity
        n_first = sum(refractivity(p[first], t[first], e[first]))
        e[seg] = _vapour_from_refractivity(n_first + rise, p[seg], t[seg])
        e[last + 1 :] = prof.vapour_hpa[last + 1 :] * (e[last] / prof.vapour_hpa[last])
        if np.any(e < 0.0):
            raise ValueError(f"{name}: the requested refractivity drop needs more moisture than the base profile holds")
        p = _hydrostatic(h, t, e, float(prof.pressure_hpa[0]))
    low = z <= top_m + 100.0
    if np.any(e[low] > 1.02 * saturation_vapour_pressure(t[low], p[low])):
        raise ValueError(f"{name}: the requested refractivity needs supersaturated air; use a drier or warmer base")
    return AtmosphereProfile(h, p, t, e, name)


def _trapping(base: AtmosphereProfile | None, trap_base_m: float, thickness_m: float, m_deficit: float, inversion_k: float, name: str) -> AtmosphereProfile:
    if trap_base_m < 0.0 or thickness_m <= 0.0 or m_deficit <= 0.0 or inversion_k < 0.0:
        raise ValueError("need trap_base_m >= 0, thickness_m > 0, m_deficit > 0 and inversion_k >= 0")
    return _overlay(base or itu_regional("mid_latitude_summer"), trap_base_m, trap_base_m + thickness_m, lambda z: -m_deficit * (z - trap_base_m) / thickness_m, name, warming_k=inversion_k)


def surface_duct(base: AtmosphereProfile | None = None, *, trap_base_m: float = 100.0, thickness_m: float = 100.0, m_deficit: float = 30.0, inversion_k: float = 4.0) -> AtmosphereProfile:
    """Surface-based duct: warm dry air over a cool moist layer, M falling by ``m_deficit`` across the trapping layer.

    Raises when M at the layer top is not below the surface value (that would be an elevated duct).
    """
    prof = _trapping(base, trap_base_m, thickness_m, m_deficit, inversion_k, "surface_duct")
    if np.interp(prof.height_m[0] + trap_base_m + thickness_m, prof.height_m, prof.m_units) >= prof.m_units[0]:
        raise ValueError("M at the trapping-layer top exceeds the surface value: increase m_deficit or use elevated_duct")
    return prof


def elevated_duct(base: AtmosphereProfile | None = None, *, trap_base_m: float = 1200.0, thickness_m: float = 150.0, m_deficit: float = 25.0, inversion_k: float = 6.0) -> AtmosphereProfile:
    """Elevated duct under a subsidence inversion; raises when the duct would reach the surface."""
    prof = _trapping(base, trap_base_m, thickness_m, m_deficit, inversion_k, "elevated_duct")
    if np.interp(prof.height_m[0] + trap_base_m + thickness_m, prof.height_m, prof.m_units) <= prof.m_units[0]:
        raise ValueError("M at the trapping-layer top is below the surface value: reduce m_deficit or use surface_duct")
    return prof


def evaporation_duct(base: AtmosphereProfile | None = None, *, duct_height_m: float = 15.0) -> AtmosphereProfile:
    """Evaporation duct over water: neutral log-linear profile ``dM/dz = 0.125 * (1 - d / (z + z0))``.

    This is the thermally neutral Paulus-Jeske form (Paulus 1985) with ``z0 = 1.5e-4 m``, applied up to ``5 d`` from a
    sea surface at 98 % relative humidity (salt water). Stability corrections are not included.
    """
    if not 0.0 < duct_height_m <= 40.0:  # noqa: PLR2004
        raise ValueError("duct_height_m must be in (0, 40] m, the range of observed evaporation ducts")
    base = base or itu_regional("mid_latitude_summer")
    base = base.resampled(np.union1d(base.height_m, base.height_m[0] + duct_height_m))
    sea = 0.98 * float(saturation_vapour_pressure(base.temperature_k[0], base.pressure_hpa[0]))
    return _overlay(base, 0.0, 5.0 * duct_height_m, lambda z: 0.125 * (z - duct_height_m * np.log((z + _ROUGHNESS_M) / _ROUGHNESS_M)), "evaporation_duct", start_vapour_hpa=sea)


def subrefractive_layer(base: AtmosphereProfile | None = None, *, thickness_m: float = 200.0, n_gradient_per_km: float = 60.0) -> AtmosphereProfile:
    """Surface layer whose refractivity INCREASES with height (dry air under moist air), bending rays away from the Earth."""
    if thickness_m <= 0.0 or n_gradient_per_km <= 0.0:
        raise ValueError("thickness_m and n_gradient_per_km must be positive")
    base = base or itu_regional("mid_latitude_summer")
    n_top = float(np.interp(base.height_m[0] + thickness_m, base.height_m, base.n_units))
    e0 = float(_vapour_from_refractivity(np.array(n_top - n_gradient_per_km * thickness_m * 1e-3), base.pressure_hpa[0], base.temperature_k[0]))
    slope = n_gradient_per_km * 1e-3 + 1e6 / MEAN_EARTH_RADIUS_M
    return _overlay(base, 0.0, thickness_m, lambda z: slope * z, "subrefractive_layer", start_vapour_hpa=e0)


@dataclass(frozen=True)
class Duct:
    """One trapping layer and the duct it forms. Heights are above mean sea level."""

    kind: str  # "surface", "elevated"
    base_m: float  # lowest height from which a horizontal ray is trapped
    trap_base_m: float
    top_m: float
    m_deficit: float
    min_frequency_hz: float

    @property
    def thickness_m(self) -> float:
        """Duct thickness from base to top."""
        return self.top_m - self.base_m


def find_ducts(profile: AtmosphereProfile, *, max_height_m: float = 10_000.0, min_deficit: float = 0.1) -> list[Duct]:
    """Trapping layers (``dM/dh < 0``) below ``max_height_m``, lowest first, ignoring deficits below ``min_deficit``.

    ``min_frequency_hz`` is the lowest frequency with one trapped mode from the WKB phase integral (Kerr 1951, section
    2.20): ``k * integral sqrt(2e-6 * (M - M_top)) dh`` equals ``3*pi/4`` for a duct on a conducting surface and ``pi/2``
    for an elevated duct. Trapping fades in gradually around it.
    """
    h, m = profile.height_m, profile.m_units
    n = int(np.searchsorted(h, max_height_m))
    falling = np.diff(m[: n + 1]) < 0.0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], falling.astype(np.int8), [0]])))
    ducts: list[Duct] = []
    for lo, hi in edges.reshape(-1, 2):
        if m[lo] - m[hi] < min_deficit:
            continue
        below = np.flatnonzero(m[:lo] <= m[hi])
        if below.size:
            i = int(below[-1])
            base, kind, quantum = float(h[i] + (m[hi] - m[i]) / (m[i + 1] - m[i]) * (h[i + 1] - h[i])), "elevated", 0.5 * np.pi
        else:
            base, kind, quantum = float(h[0]), "surface", 0.75 * np.pi
        z = np.linspace(base, h[hi], 2001)
        phase = np.trapezoid(np.sqrt(2e-6 * np.maximum(np.interp(z, h, m) - m[hi], 0.0)), z)
        ducts.append(Duct(kind, base, float(h[lo]), float(h[hi]), float(m[lo] - m[hi]), float(quantum / phase * _C / (2.0 * np.pi))))
    return ducts
