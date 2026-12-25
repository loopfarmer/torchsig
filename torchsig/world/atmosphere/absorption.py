"""Absorption by oxygen, water vapour, rain and cloud, and the thermal noise it adds.

Specific attenuation follows ITU-R P.676-12 Annex 1 (line by line, 1-1000 GHz), P.838-3 (rain) and P.840-6 (cloud
liquid). Below 1 GHz the P.676 lines are evaluated as they stand; the oxygen continuum there is a few mdB/km at most.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from torchsig.world.atmosphere.profile import MEAN_EARTH_RADIUS_M
from torchsig.world.atmosphere.rays import trace_direct

if TYPE_CHECKING:
    from torchsig.world.atmosphere.profile import AtmosphereProfile
    from torchsig.world.atmosphere.rays import DirectRays

__all__ = [
    "cloud_mass_coefficient",
    "gas_specific_attenuation",
    "melting_height",
    "path_gas_attenuation",
    "path_length_below",
    "profile_gas_attenuation",
    "rain_coefficients",
    "rain_specific_attenuation",
    "sky_noise_temperature",
]

_MAX_GHZ = 1000.0
_COSMIC_K = 2.725
_NEPER_DB = 10.0 / np.log(10.0)
_ZEEMAN_GHZ2 = 2.25e-6

# P.676-12 Table 1: f0 [GHz], a1..a6
_OXYGEN = np.array(
    [
        [50.474214, 0.975, 9.651, 6.690, 0.0, 2.566, 6.850],
        [50.987745, 2.529, 8.653, 7.170, 0.0, 2.246, 6.800],
        [51.503360, 6.193, 7.709, 7.640, 0.0, 1.947, 6.729],
        [52.021429, 14.320, 6.819, 8.110, 0.0, 1.667, 6.640],
        [52.542418, 31.240, 5.983, 8.580, 0.0, 1.388, 6.526],
        [53.066934, 64.290, 5.201, 9.060, 0.0, 1.349, 6.206],
        [53.595775, 124.600, 4.474, 9.550, 0.0, 2.227, 5.085],
        [54.130025, 227.300, 3.800, 9.960, 0.0, 3.170, 3.750],
        [54.671180, 389.700, 3.182, 10.370, 0.0, 3.558, 2.654],
        [55.221384, 627.100, 2.618, 10.890, 0.0, 2.560, 2.952],
        [55.783815, 945.300, 2.109, 11.340, 0.0, -1.172, 6.135],
        [56.264774, 543.400, 0.014, 17.030, 0.0, 3.525, -0.978],
        [56.363399, 1331.800, 1.654, 11.890, 0.0, -2.378, 6.547],
        [56.968211, 1746.600, 1.255, 12.230, 0.0, -3.545, 6.451],
        [57.612486, 2120.100, 0.910, 12.620, 0.0, -5.416, 6.056],
        [58.323877, 2363.700, 0.621, 12.950, 0.0, -1.932, 0.436],
        [58.446588, 1442.100, 0.083, 14.910, 0.0, 6.768, -1.273],
        [59.164204, 2379.900, 0.387, 13.530, 0.0, -6.561, 2.309],
        [59.590983, 2090.700, 0.207, 14.080, 0.0, 6.957, -0.776],
        [60.306056, 2103.400, 0.207, 14.150, 0.0, -6.395, 0.699],
        [60.434778, 2438.000, 0.386, 13.390, 0.0, 6.342, -2.825],
        [61.150562, 2479.500, 0.621, 12.920, 0.0, 1.014, -0.584],
        [61.800158, 2275.900, 0.910, 12.630, 0.0, 5.014, -6.619],
        [62.411220, 1915.400, 1.255, 12.170, 0.0, 3.029, -6.759],
        [62.486253, 1503.000, 0.083, 15.130, 0.0, -4.499, 0.844],
        [62.997984, 1490.200, 1.654, 11.740, 0.0, 1.856, -6.675],
        [63.568526, 1078.000, 2.108, 11.340, 0.0, 0.658, -6.139],
        [64.127775, 728.700, 2.617, 10.880, 0.0, -3.036, -2.895],
        [64.678910, 461.300, 3.181, 10.380, 0.0, -3.968, -2.590],
        [65.224078, 274.000, 3.800, 9.960, 0.0, -3.528, -3.680],
        [65.764779, 153.000, 4.473, 9.550, 0.0, -2.548, -5.002],
        [66.302096, 80.400, 5.200, 9.060, 0.0, -1.660, -6.091],
        [66.836834, 39.800, 5.982, 8.580, 0.0, -1.680, -6.393],
        [67.369601, 18.560, 6.818, 8.110, 0.0, -1.956, -6.475],
        [67.900868, 8.172, 7.708, 7.640, 0.0, -2.216, -6.545],
        [68.431006, 3.397, 8.652, 7.170, 0.0, -2.492, -6.600],
        [68.960312, 1.334, 9.650, 6.690, 0.0, -2.773, -6.650],
        [118.750334, 940.300, 0.010, 16.640, 0.0, -0.439, 0.079],
        [368.498246, 67.400, 0.048, 16.400, 0.0, 0.0, 0.0],
        [424.763020, 637.700, 0.044, 16.400, 0.0, 0.0, 0.0],
        [487.249273, 237.400, 0.049, 16.000, 0.0, 0.0, 0.0],
        [715.392902, 98.100, 0.145, 16.000, 0.0, 0.0, 0.0],
        [773.839490, 572.300, 0.141, 16.200, 0.0, 0.0, 0.0],
        [834.145546, 183.100, 0.145, 14.700, 0.0, 0.0, 0.0],
    ]
)
# P.676-12 Table 2: f0 [GHz], b1..b6
_WATER = np.array(
    [
        [22.235080, 0.1079, 2.144, 26.38, 0.76, 5.087, 1.00],
        [67.803960, 0.0011, 8.732, 28.58, 0.69, 4.930, 0.82],
        [119.995940, 0.0007, 8.353, 29.48, 0.70, 4.780, 0.79],
        [183.310087, 2.273, 0.668, 29.06, 0.77, 5.022, 0.85],
        [321.225630, 0.0470, 6.179, 24.04, 0.67, 4.398, 0.54],
        [325.152888, 1.514, 1.541, 28.23, 0.64, 4.893, 0.74],
        [336.227764, 0.0010, 9.825, 26.93, 0.69, 4.740, 0.61],
        [380.197353, 11.67, 1.048, 28.11, 0.54, 5.063, 0.89],
        [390.134508, 0.0045, 7.347, 21.52, 0.63, 4.810, 0.55],
        [437.346667, 0.0632, 5.048, 18.45, 0.60, 4.230, 0.48],
        [439.150807, 0.9098, 3.595, 20.07, 0.63, 4.483, 0.52],
        [443.018343, 0.1920, 5.048, 15.55, 0.60, 5.083, 0.50],
        [448.001085, 10.41, 1.405, 25.64, 0.66, 5.028, 0.67],
        [470.888999, 0.3254, 3.597, 21.34, 0.66, 4.506, 0.65],
        [474.689092, 1.260, 2.379, 23.20, 0.65, 4.804, 0.64],
        [488.490108, 0.2529, 2.852, 25.86, 0.69, 5.201, 0.72],
        [503.568532, 0.0372, 6.731, 16.12, 0.61, 3.980, 0.43],
        [504.482692, 0.0124, 6.731, 16.12, 0.61, 4.010, 0.45],
        [547.676440, 0.9785, 0.158, 26.00, 0.70, 4.500, 1.00],
        [552.020960, 0.1840, 0.158, 26.00, 0.70, 4.500, 1.00],
        [556.935985, 497.0, 0.159, 30.86, 0.69, 4.552, 1.00],
        [620.700807, 5.015, 2.391, 24.38, 0.71, 4.856, 0.68],
        [645.766085, 0.0067, 8.633, 18.00, 0.60, 4.000, 0.50],
        [658.005280, 0.2732, 7.816, 32.10, 0.69, 4.140, 1.00],
        [752.033113, 243.4, 0.396, 30.86, 0.68, 4.352, 0.84],
        [841.051732, 0.0134, 8.177, 15.90, 0.33, 5.760, 0.45],
        [859.965698, 0.1325, 8.055, 30.60, 0.68, 4.090, 0.84],
        [899.303175, 0.0547, 7.914, 29.85, 0.68, 4.530, 0.90],
        [902.611085, 0.0386, 8.429, 28.65, 0.70, 5.100, 0.95],
        [906.205957, 0.1836, 5.110, 24.08, 0.70, 4.700, 0.53],
        [916.171582, 8.400, 1.441, 26.73, 0.70, 5.150, 0.78],
        [923.112692, 0.0079, 10.293, 29.00, 0.70, 5.000, 0.80],
        [970.315022, 9.009, 1.919, 25.50, 0.64, 4.940, 0.67],
        [987.926764, 134.6, 0.257, 29.85, 0.68, 4.550, 0.90],
        [1780.0, 17506.0, 0.952, 196.3, 2.00, 24.15, 5.00],
    ]
)


def gas_specific_attenuation(frequency_hz: float, pressure_hpa: np.ndarray | float, temperature_k: np.ndarray | float, vapour_hpa: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Oxygen and water-vapour specific attenuation [dB/km], P.676-12 Annex 1 eqs. (1)-(9).

    ``pressure_hpa`` is TOTAL pressure (the Recommendation's formulas use dry-air pressure, formed here).
    """
    f = float(frequency_hz) / 1e9
    if not 0.0 < f <= _MAX_GHZ:
        raise ValueError("P.676 line-by-line attenuation covers frequencies up to 1000 GHz")
    t, e = np.asarray(temperature_k, dtype=np.float64)[..., None], np.asarray(vapour_hpa, dtype=np.float64)[..., None]
    p = np.asarray(pressure_hpa, dtype=np.float64)[..., None] - e
    th = 300.0 / t

    def shape(f0: np.ndarray, width: np.ndarray, delta: np.ndarray | float) -> np.ndarray:
        return f / f0 * ((width - delta * (f0 - f)) / ((f0 - f) ** 2 + width**2) + (width - delta * (f0 + f)) / ((f0 + f) ** 2 + width**2))

    f0, a1, a2, a3, a4, a5, a6 = _OXYGEN.T
    width = np.sqrt((a3 * 1e-4 * (p * th ** (0.8 - a4) + 1.1 * e * th)) ** 2 + _ZEEMAN_GHZ2)
    delta = (a5 + a6 * th) * 1e-4 * (p + e) * th**0.8
    oxygen = np.sum(a1 * 1e-7 * p * th**3 * np.exp(a2 * (1.0 - th)) * shape(f0, width, delta), axis=-1)
    d = 5.6e-4 * (p + e) * th**0.8
    dry = f * p * th**2 * (6.14e-5 / np.where(d > 0.0, d * (1.0 + (f / np.where(d > 0.0, d, 1.0)) ** 2), np.inf) + 1.4e-12 * p * th**1.5 / (1.0 + 1.9e-5 * f**1.5))

    f0, b1, b2, b3, b4, b5, b6 = _WATER.T
    width = b3 * 1e-4 * (p * th**b4 + b5 * e * th**b6)
    width = 0.535 * width + np.sqrt(0.217 * width**2 + 2.1316e-12 * f0**2 / th)
    water = np.sum(b1 * 0.1 * e * th**3.5 * np.exp(b2 * (1.0 - th)) * shape(f0, width, 0.0), axis=-1)
    return 0.1820 * f * (oxygen + dry[..., 0]), 0.1820 * f * water


def profile_gas_attenuation(profile: AtmosphereProfile, frequency_hz: float) -> np.ndarray:
    """Total gaseous specific attenuation [dB/km] at the profile levels."""
    return sum(gas_specific_attenuation(frequency_hz, profile.pressure_hpa, profile.temperature_k, profile.vapour_hpa))


def _layer_values(profile: AtmosphereProfile, rays: DirectRays, at_levels: np.ndarray) -> np.ndarray:
    if rays.layer_path_m is None:
        raise ValueError("trace the rays with layer_paths=True")
    return np.interp(rays.layer_height_m, profile.height_m, at_levels, right=0.0)


def path_gas_attenuation(profile: AtmosphereProfile, frequency_hz: float, rays: DirectRays) -> np.ndarray:
    """Gaseous attenuation [dB] along refracted rays traced with ``layer_paths=True``; shape ``(K,)``.

    Beyond the horizon the arc that follows the surface is included at the density of the ray's lowest point.
    """
    gamma = profile_gas_attenuation(profile, frequency_hz)
    at_layers = _layer_values(profile, rays, gamma)
    arc = np.where(rays.beyond_horizon, rays.optical_path_m - rays.layer_path_m.sum(axis=1), 0.0)
    return 1e-3 * (rays.layer_path_m @ at_layers + arc * np.interp(rays.min_height_m, profile.height_m, gamma))


def path_length_below(rays: DirectRays, top_m: float, bottom_m: float = -np.inf) -> np.ndarray:
    """Path length [m] each ray spends between two heights (rain below the melting layer, a cloud deck)."""
    if rays.layer_path_m is None:
        raise ValueError("trace the rays with layer_paths=True")
    inside = rays.layer_path_m @ ((rays.layer_height_m <= top_m) & (rays.layer_height_m >= bottom_m)).astype(np.float64)
    arc = np.where(rays.beyond_horizon & (rays.min_height_m <= top_m) & (rays.min_height_m >= bottom_m), rays.optical_path_m - rays.layer_path_m.sum(axis=1), 0.0)
    return inside + arc


# P.838-3 Tables 1-4: (a_j, b_j, c_j) and the linear terms (m, c)
_RAIN = {
    "kh": ([-5.33980, -0.35351, -0.23789, -0.94158], [-0.10008, 1.26970, 0.86036, 0.64552], [1.13098, 0.45400, 0.15354, 0.16817], -0.18961, 0.71147),
    "kv": ([-3.80595, -3.44965, -0.39902, 0.50167], [0.56934, -0.22911, 0.73042, 1.07319], [0.81061, 0.51059, 0.11899, 0.27195], -0.16398, 0.63297),
    "ah": ([-0.14318, 0.29591, 0.32177, -5.37610, 16.1721], [1.82442, 0.77564, 0.63773, -0.96230, -3.29980], [-0.55187, 0.19822, 0.13164, 1.47828, 3.43990], 0.67849, -1.95537),
    "av": ([-0.07771, 0.56727, -0.20238, -48.2991, 48.5833], [2.33840, 0.95545, 1.14520, 0.791669, 0.791459], [-0.76284, 0.54039, 0.26809, 0.116226, 0.116479], -0.053739, 0.83433),
}


def rain_coefficients(frequency_hz: float, elevation_rad: np.ndarray | float = 0.0, tilt_rad: float = 0.25 * np.pi) -> tuple[np.ndarray, np.ndarray]:
    """Power-law coefficients ``(k, alpha)`` of ITU-R P.838-3 for ``k * R**alpha`` dB/km, 1-1000 GHz.

    ``tilt_rad`` is the polarisation tilt from horizontal: 0 horizontal, pi/2 vertical, pi/4 circular.
    """
    f = frequency_hz / 1e9
    if not 1.0 <= f <= _MAX_GHZ:
        raise ValueError("P.838 covers 1-1000 GHz")
    x = np.log10(f)
    kh, kv, ah, av = (float(np.sum(np.array(a) * np.exp(-(((x - np.array(b)) / np.array(c)) ** 2))) + m * x + c0) for a, b, c, m, c0 in _RAIN.values())
    kh, kv = 10.0**kh, 10.0**kv
    mix = np.cos(np.asarray(elevation_rad)) ** 2 * np.cos(2.0 * tilt_rad)
    k = 0.5 * (kh + kv + (kh - kv) * mix)
    return k, 0.5 * (kh * ah + kv * av + (kh * ah - kv * av) * mix) / k


def rain_specific_attenuation(frequency_hz: float, rain_rate_mm_h: float, elevation_rad: np.ndarray | float = 0.0, tilt_rad: float = 0.25 * np.pi) -> np.ndarray:
    """Rain attenuation [dB/km] from P.838-3; zero below 1 GHz, where 100 mm/h gives less than 0.003 dB/km."""
    if rain_rate_mm_h < 0.0:
        raise ValueError("rain rate must be non-negative")
    if frequency_hz < 1e9 or rain_rate_mm_h == 0.0:  # noqa: PLR2004
        return np.zeros(np.shape(elevation_rad))
    k, alpha = rain_coefficients(frequency_hz, elevation_rad, tilt_rad)
    return k * rain_rate_mm_h**alpha


def cloud_mass_coefficient(frequency_hz: float, temperature_k: float = 273.15) -> float:
    """Cloud/fog specific attenuation per liquid water content [(dB/km)/(g/m^3)], ITU-R P.840-6 (Rayleigh, to 200 GHz)."""
    f = frequency_hz / 1e9
    if not 0.0 < f <= 200.0:  # noqa: PLR2004
        raise ValueError("the Rayleigh approximation for cloud droplets holds up to 200 GHz")
    x = 300.0 / temperature_k - 1.0
    eps0 = 77.66 + 103.3 * x
    eps1, eps2 = 0.0671 * eps0, 3.52
    fp = 20.20 - 146.0 * x + 316.0 * x * x
    fs = 39.8 * fp
    real = (eps0 - eps1) / (1.0 + (f / fp) ** 2) + (eps1 - eps2) / (1.0 + (f / fs) ** 2) + eps2
    imag = f * (eps0 - eps1) / (fp * (1.0 + (f / fp) ** 2)) + f * (eps1 - eps2) / (fs * (1.0 + (f / fs) ** 2))
    eta = (2.0 + real) / imag
    return float(0.819 * f / (imag * (1.0 + eta * eta)))


def melting_height(profile: AtmosphereProfile) -> float:
    """Rain height [m]: the profile's highest 0 C crossing plus 360 m (ITU-R P.839-4); the surface if it is frozen."""
    warm = np.flatnonzero((profile.temperature_k > 273.15) & (profile.height_m < 10_000.0))  # noqa: PLR2004
    return float(profile.height_m[warm[-1]] + 360.0) if warm.size else float(profile.height_m[0])


def sky_noise_temperature(profile: AtmosphereProfile, frequency_hz: float, elevation_rad: np.ndarray | float, *, height_m: float | None = None, extra_loss_db: float = 0.0, extra_temperature_k: float = 275.0) -> tuple[np.ndarray, np.ndarray]:
    """Clear-sky brightness temperature [K] and absorption [dB] seen upwards from ``height_m`` (default: surface).

    Radiative transfer through the layers in the Rayleigh-Jeans limit with the 2.7 K background behind them.
    ``extra_loss_db`` adds rain or cloud as one absorbing layer at ``extra_temperature_k`` below the gases. Galactic
    noise (dominant below ~1 GHz) and ground pick-up are not included.
    """
    el = np.atleast_1d(np.asarray(elevation_rad, dtype=np.float64))
    h0 = float(profile.height_m[0] if height_m is None else height_m)
    if np.any(el <= 0.0) or np.any(el > 0.5 * np.pi + 1e-9) or extra_loss_db < 0.0:
        raise ValueError("need elevations in (0, 90] degrees and a non-negative extra loss")
    top = float(profile.height_m[-1]) + 1000.0
    if h0 >= profile.height_m[-1]:
        return np.full(el.shape, _COSMIC_K), np.zeros(el.shape)
    theta = np.arccos((MEAN_EARTH_RADIUS_M + h0) / (MEAN_EARTH_RADIUS_M + top) * np.cos(el)) - el
    rays = trace_direct(profile, top, h0, np.maximum(theta, 0.0), layer_paths=True)
    tau = rays.layer_path_m * _layer_values(profile, rays, profile_gas_attenuation(profile, frequency_hz)) * 1e-3 / _NEPER_DB
    temp = np.interp(rays.layer_height_m, profile.height_m, profile.temperature_k)
    below = np.concatenate([np.zeros((el.size, 1)), np.cumsum(tau, axis=1)], axis=1)
    sky = np.sum(temp * (np.exp(-below[:, :-1]) - np.exp(-below[:, 1:])), axis=1) + _COSMIC_K * np.exp(-below[:, -1])
    through = 10.0 ** (-extra_loss_db / 10.0)
    return sky * through + extra_temperature_k * (1.0 - through), below[:, -1] * _NEPER_DB + extra_loss_db
