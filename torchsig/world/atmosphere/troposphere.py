"""Zenith delays, mapping functions and refractive turbulence.

Two ways to delay a satellite link: :func:`niell_delay` (zenith delay times Niell's mapping functions, for receivers near
the ground) and :func:`torchsig.world.atmosphere.rays.trace_direct` (any geometry). They agree to centimetres above 5
degrees of elevation. Turbulence is a random field frozen into the wind, sampled where each link crosses it, so nearby
receivers see correlated delay and fading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import gamma

from torchsig.sessions.clock import derive_seed
from torchsig.world import frames
from torchsig.world.contracts import C_LIGHT_MPS

if TYPE_CHECKING:
    from torchsig.world.atmosphere.profile import AtmosphereProfile

__all__ = [
    "FrozenScreen",
    "niell_delay",
    "niell_mapping",
    "p618_scintillation_sigma_db",
    "saastamoinen",
    "tropospheric_screen",
    "zenith_delays",
]

_NIELL_LAT = np.array([15.0, 30.0, 45.0, 60.0, 75.0])
# Niell (1996), J. Geophys. Res. 101(B2), Table 3: rows a, b, c; columns 15..75 deg latitude.
_HYDRO_AVG = np.array(
    [
        [1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3],
        [2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3],
        [62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3],
    ]
)
_HYDRO_AMP = np.array(
    [
        [0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5],
        [0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5],
        [0.0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5],
    ]
)
_WET = np.array(
    [
        [5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4],
        [1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3],
        [4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2],
    ]
)
_HEIGHT = np.array([2.53e-5, 5.49e-3, 1.14e-3])
_NIELL_MIN_EL = math.radians(3.0)
_NIELL_MAX_HEIGHT_M = 9000.0
_K1, _RD, _RV = 77.6, 287.053, 461.523
_KOLMOGOROV = 0.033  # 3-D spectrum constant, Tatarskii (1961)
_NU = 5.0 / 6.0  # Matern order giving a 5/3 structure-function exponent
_MAX_DRIFT_M = 1.27e6  # 0.2 Earth radii: a drift that follows the local horizontal then stretches the pattern by about 3 %


def saastamoinen(pressure_hpa: float, temperature_k: float, vapour_hpa: float, latitude_deg: float, height_m: float) -> tuple[float, float]:
    """Zenith hydrostatic and wet delay [m] from surface weather (Saastamoinen 1972; gravity term of Davis et al. 1985)."""
    dry = 0.0022768 * pressure_hpa / (1.0 - 0.00266 * math.cos(2.0 * math.radians(latitude_deg)) - 0.28e-6 * height_m)
    return dry, 0.0022768 * (1255.0 / temperature_k + 0.05) * vapour_hpa


def zenith_delays(profile: AtmosphereProfile, height_m: np.ndarray | float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Zenith hydrostatic and wet delay [m] of the air above ``height_m`` (default: the surface), by integrating N.

    The hydrostatic part is ``k1 * Rd * density`` (total air mass, so it depends on surface pressure alone); the wet part
    is the remainder. A balloon at 25 km sees only what is left above it.
    """
    h = profile.height_m
    at = np.asarray(h[0] if height_m is None else height_m, dtype=np.float64)
    if np.any(at < h[0]):
        raise ValueError("height is below the profile surface")
    p, t, e = profile.pressure_hpa, profile.temperature_k, profile.vapour_hpa
    hydro = _K1 * (p - e + e * _RD / _RV) / t
    out = []
    for n in (hydro, profile.n_units - hydro):
        step = 0.5 * (n[1:] + n[:-1]) * np.diff(h) * 1e-6
        above = np.concatenate([np.cumsum(step[::-1])[::-1], [0.0]])
        i = np.clip(np.searchsorted(h, at, side="right") - 1, 0, h.size - 2)
        n_at = np.interp(at, h, n)
        out.append(np.where(at >= h[-1], 0.0, above[i + 1] + 0.5e-6 * (n_at + n[i + 1]) * (h[i + 1] - at)))
    return out[0], out[1]


def _marini(sin_el: np.ndarray, abc: np.ndarray) -> np.ndarray:
    a, b, c = abc
    return (1.0 + a / (1.0 + b / (1.0 + c))) / (sin_el + a / (sin_el + b / (sin_el + c)))


def niell_mapping(elevation_rad: np.ndarray | float, latitude_deg: float, height_m: float, day_of_year: float) -> tuple[np.ndarray, np.ndarray]:
    """Niell (1996) hydrostatic and wet mapping functions; valid from 3 degrees of elevation and below 9 km height."""
    el = np.asarray(elevation_rad, dtype=np.float64)
    if np.any(el < _NIELL_MIN_EL) or np.any(el > 0.5 * np.pi + 1e-9):
        raise ValueError("Niell mapping is valid from 3 to 90 degrees of elevation; use trace_direct below that")
    if height_m > _NIELL_MAX_HEIGHT_M:
        raise ValueError("Niell's height correction does not reach balloon altitudes; use trace_direct")
    lat = abs(latitude_deg)
    phase = 2.0 * math.pi * ((day_of_year - 28.0) / 365.25 + (0.5 if latitude_deg < 0.0 else 0.0))

    def at(table: np.ndarray) -> np.ndarray:
        return np.array([np.interp(lat, _NIELL_LAT, row) for row in table])

    s = np.sin(el)
    hydro = _marini(s, at(_HYDRO_AVG) - at(_HYDRO_AMP) * math.cos(phase)) + (1.0 / s - _marini(s, _HEIGHT)) * height_m * 1e-3
    return hydro, _marini(s, at(_WET))


def niell_delay(profile: AtmosphereProfile, elevation_rad: np.ndarray | float, latitude_deg: float, height_m: float, day_of_year: float) -> np.ndarray:
    """Slant excess path [m] of a satellite link: profile zenith delays times the Niell mapping functions."""
    hydro, wet = zenith_delays(profile, height_m)
    m_hydro, m_wet = niell_mapping(elevation_rad, latitude_deg, height_m, day_of_year)
    return hydro * m_hydro + wet * m_wet


@dataclass(frozen=True)
class FrozenScreen:
    """Homogeneous isotropic random field of path delay, carried along unchanged by a uniform drift (Taylor's hypothesis).

    The field has the von Karman (Matern) form with structure function ``strength * rho**(2*nu)`` well inside
    ``outer_scale_m``. It is a sum of random plane waves with log-uniform wavenumbers in three dimensions, so it can be
    evaluated at any ECEF point and time, in any order, by any number of receivers, without grids or periodicity. The drift
    is horizontal at each point, which shears the pattern once it has travelled a good part of an Earth radius: ``sample``
    raises beyond 1270 km (3.5 h at 100 m/s). Put the scene epoch close to the capture.
    """

    strength: float  # [m^2 / m^(2 nu)] structure constant of the path delay [m]
    outer_scale_m: float
    drift_enu_mps: tuple[float, float, float]
    seed: int
    nu: float = _NU
    inner_scale_m: float = 1.0  # smallest wavelength represented
    modes: int = 512
    _waves: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate and draw the plane waves."""
        if self.strength < 0.0 or not 0.0 < self.nu < 1.0 or not 0.0 < self.inner_scale_m < self.outer_scale_m or self.modes < 1:
            raise ValueError("need strength >= 0, 0 < nu < 1, 0 < inner_scale_m < outer_scale_m and modes >= 1")
        rng = np.random.default_rng(derive_seed(self.seed, "atmosphere", "frozen_screen"))
        k0 = 2.0 * np.pi / self.outer_scale_m
        lo, hi = np.log(0.03 * k0), np.log(2.0 * np.pi / self.inner_scale_m)  # below 0.03*k0 the field has no power left
        width = (hi - lo) / self.modes
        kappa = np.exp(lo + width * (np.arange(self.modes) + rng.random(self.modes)))
        direction = rng.standard_normal((self.modes, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        nu = self.nu
        shape = kappa**3 * k0 ** (2.0 * nu) * (k0 * k0 + kappa * kappa) ** (-nu - 1.5)
        power = self.variance_m2 * 4.0 * np.pi * gamma(nu + 1.5) / (np.pi**1.5 * gamma(nu)) * shape * width
        amp = np.sqrt(power)[:, None] * rng.standard_normal((self.modes, 2))
        object.__setattr__(self, "_waves", (kappa[:, None] * direction, amp))

    @property
    def variance_m2(self) -> float:
        """Total variance of the path delay [m^2]."""
        # Matern field: D(rho) -> 2 var Gamma(1-nu)/Gamma(1+nu) (k0 rho/2)^(2 nu) for k0*rho << 1
        return float(self.strength * gamma(1.0 + self.nu) / (2.0 * gamma(1.0 - self.nu)) * (self.outer_scale_m / np.pi) ** (2.0 * self.nu))

    def log_amplitude_variance(self, carrier_hz: float, fresnel_distance_m: np.ndarray | float) -> np.ndarray:
        """Rytov log-amplitude variance [Np^2] behind the screen (S4^2 = 4 times this), for an infinite outer scale."""
        nu, k = self.nu, 2.0 * np.pi * carrier_hz / C_LIGHT_MPS
        psd = self.strength * 2.0 ** (2.0 * nu) * gamma(1.0 + nu) * nu / (2.0 * np.pi * gamma(1.0 - nu))  # Phi(kappa) = psd * kappa^(-2 nu - 2)
        return -(k**2) * np.pi * psd * (np.asarray(fresnel_distance_m) / (2.0 * k)) ** nu * 2.0 ** (nu - 1.0) * gamma(-nu) * np.cos(0.5 * np.pi * nu)

    def drift_ecef_mps(self, point_ecef_m: np.ndarray) -> np.ndarray:
        """Drift velocity [m/s, ECEF] at points ``(K, 3)``."""
        lla = frames.ecef_to_lla(point_ecef_m)
        return np.einsum("j,kji->ki", np.asarray(self.drift_enu_mps), frames.enu_rotation(lla[:, 0], lla[:, 1]))

    def sample(self, point_ecef_m: np.ndarray, t_s: np.ndarray, *, line_of_sight: np.ndarray | None = None, fresnel_distance_m: np.ndarray | float = 0.0, carrier_hz: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Path delay [m] and log-amplitude [neper] at crossing points ``(K, 3)`` and times ``(K,)``.

        The log-amplitude follows weak-scattering (Rytov) theory for a thin screen: a wave of transverse wavenumber
        ``kt`` converts phase into amplitude as ``sin(kt^2 * z / (2 k))`` after the Fresnel distance ``z = d1*d2/(d1+d2)``;
        the delay keeps the matching ``cos``. It holds while the log-amplitude standard deviation is below about 0.3. The sign
        is that of a non-dispersive medium, where extra delay is a converging lens.
        """
        p, t = np.atleast_2d(np.asarray(point_ecef_m, dtype=np.float64)), np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        kvec, amp = self._waves
        travel = float(np.linalg.norm(self.drift_enu_mps) * np.max(np.abs(t), initial=0.0))
        if travel > _MAX_DRIFT_M:
            raise ValueError(f"the screen has drifted {travel / 1e3:.0f} km since t = 0 and would be distorted; use an epoch closer to the capture")
        drift = self.drift_ecef_mps(p)
        delay, chi = np.empty(len(p)), np.zeros(len(p))
        z = np.broadcast_to(np.asarray(fresnel_distance_m, dtype=np.float64), len(p))
        rytov = carrier_hz > 0.0 and line_of_sight is not None
        for a in range(0, len(p), 2048):
            s = slice(a, a + 2048)
            phase = (p[s] - drift[s] * t[s, None]) @ kvec.T
            wave = np.cos(phase) * amp[:, 0] + np.sin(phase) * amp[:, 1]
            if rytov:
                k = 2.0 * np.pi * carrier_hz / C_LIGHT_MPS
                along = np.asarray(line_of_sight)[s] @ kvec.T
                angle = (np.sum(kvec * kvec, axis=1) - along * along) * z[s, None] / (2.0 * k)
                chi[s] = k * np.sum(wave * np.sin(angle), axis=1)
                wave = wave * np.cos(angle)
            delay[s] = np.sum(wave, axis=1)
        return delay, chi


def tropospheric_screen(cn2_dh: float, *, wind_enu_mps: tuple[float, float, float] = (10.0, 0.0, 0.0), outer_scale_m: float = 2000.0, seed: int = 0) -> FrozenScreen:
    """Kolmogorov screen for integrated turbulence ``cn2_dh`` = integral of Cn^2 along the path [m^(1/3)].

    The plane-wave delay structure function is ``2.914 * cn2_dh * rho**(5/3)`` (Tatarskii 1961). Typical zenith values at
    radio frequencies are 1e-12 (dry) to 1e-10 (humid, convective). Saturation of the delay difference beyond the
    outer scale stands in for the finite depth of the turbulent layer.
    """
    if cn2_dh < 0.0:
        raise ValueError("cn2_dh must be non-negative")
    strength = 8.0 * np.pi**2 * _KOLMOGOROV * 0.6 * float(gamma(1.0 / 6.0) / gamma(11.0 / 6.0)) * 2.0 ** (-5.0 / 3.0) * cn2_dh
    return FrozenScreen(strength, outer_scale_m, wind_enu_mps, seed)


def p618_scintillation_sigma_db(frequency_hz: float, elevation_rad: np.ndarray | float, n_wet: float, antenna_diameter_m: float = 0.0, *, efficiency: float = 0.5) -> np.ndarray:
    """Standard deviation [dB] of tropospheric scintillation on an Earth-space path, ITU-R P.618-13 section 2.4.1.

    ``n_wet`` is the long-term surface wet refractivity. The Recommendation gives the method for 4-55 GHz and elevations
    of at least 5 degrees; other inputs raise.
    """
    f, el = frequency_hz / 1e9, np.asarray(elevation_rad, dtype=np.float64)
    if not 4.0 <= f <= 55.0 or np.any(el < math.radians(5.0)):  # noqa: PLR2004
        raise ValueError("P.618 scintillation applies from 4 to 55 GHz and from 5 degrees of elevation")
    s = np.sin(el)
    length = 2000.0 / (np.sqrt(s * s + 2.35e-4) + s)
    x = 1.22 * efficiency * antenna_diameter_m**2 * f / length
    averaging = np.sqrt(np.maximum(3.86 * (x * x + 1.0) ** (11.0 / 12.0) * np.sin(11.0 / 6.0 * np.arctan2(1.0, x)) - 7.08 * x ** (5.0 / 6.0), 0.0))
    return (3.6e-3 + 1e-4 * n_wet) * f ** (7.0 / 12.0) * averaging / s**1.2
