"""Tropospheric propagation, ducting, diffraction, roughness, foliage, and micro-Doppler models.

- Effective Earth radius from the refractivity gradient (ITU-R P.453 / P.834), including ducting gradients
- ITU-R P.676-13 Annex 1 line-by-line oxygen and water-vapour attenuation, ITU-R P.838-3 rain attenuation
- ITU-R P.526 knife-edge and cascaded (Deygout) terrain diffraction
- Rayleigh rough-surface specular reduction factor and Weissberger foliage attenuation
- Billingsley windblown-clutter spectrum (fixed plus exponentially shaped fluctuating component)
- Blade and wing kinematics for micro-Doppler, with Swerling-1 dwell-to-dwell RCS
"""

# ruff: noqa: PLR2004 - fitted ranges and break points of the cited models

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS

R_EARTH_M = 6_371_000.0

__all__ = [
    "R_EARTH_M",
    "TroposphereConfig",
    "duct_diffraction_credit_db",
    "earth_curvature_drop_m",
    "effective_earth_radius_m",
    "gaseous_and_rain_attenuation_db_per_km",
    "generate_billingsley_wind_clutter",
    "itu_p833_foliage_loss_db",
    "p526_deygout_profile_loss_db",
    "p526_knife_edge_loss_db",
    "rain_specific_attenuation_db_per_km",
    "rayleigh_roughness_factor",
    "refractivity_elevation_bias_rad",
    "surface_duct_max_wavelength_m",
    "synthesize_herm_microdoppler",
    "total_atmospheric_loss_db",
]


# dN/dh [N/km] at which a horizontal ray follows the Earth's curvature; steeper gradients duct (P.453)
_STANDARD_DN_DH = -39.0
_DUCTING_DN_DH = -1.0e9 / R_EARTH_M


@dataclass(frozen=True)
class TroposphereConfig:
    """Tropospheric refractivity, gaseous/rain attenuation, clutter, and ducting parameters.

    ``pressure_hpa`` is total barometric pressure. Ducting is described by a gradient ``dn_dh_n_per_km`` below
    -157 N/km, optionally confined to a surface duct of thickness ``duct_height_m`` (0 = the gradient holds at all
    heights). ``duct_strength_db`` is a user-supplied empirical credit (see :func:`duct_diffraction_credit_db`), not physics.
    """

    k_effective: float = 4.0 / 3.0
    dn_dh_n_per_km: float = _STANDARD_DN_DH
    temperature_c: float = 20.0
    pressure_hpa: float = 1013.25
    rel_humidity_pct: float = 50.0
    rain_rate_mm_hr: float = 0.0
    duct_strength_db: float = 0.0
    wind_speed_mps: float = 4.0
    cn2_rf: float = 1.0e-14
    duct_height_m: float = 0.0

    def __post_init__(self) -> None:
        """Reject values with no physical meaning."""
        if self.k_effective == 0.0:
            raise ValueError("k_effective must be non-zero (negative means ducting)")
        if min(self.rain_rate_mm_hr, self.duct_height_m, self.pressure_hpa) < 0.0 or not 0.0 <= self.rel_humidity_pct <= 100.0:
            raise ValueError("rain rate, duct height and pressure must be >= 0 and humidity within [0, 100] %")


def effective_earth_radius_m(atmo: TroposphereConfig) -> float:
    """Signed effective Earth radius ``k_e * R_e`` [m] from ``k_effective`` or ``dN/dh`` (P.834).

    ``1/(k R) = 1/R + 1e-6 dN/dh``. The result is infinite when rays follow the surface (-157 N/km) and NEGATIVE for
    ducting gradients, where the Earth appears concave and the terrain bulge changes sign.
    """
    if abs(atmo.k_effective - 4.0 / 3.0) > 1.0e-6:
        return float(atmo.k_effective) * R_EARTH_M
    dn_dh = float(atmo.dn_dh_n_per_km)
    if dn_dh == _STANDARD_DN_DH:
        return (4.0 / 3.0) * R_EARTH_M
    curvature = 1.0 / R_EARTH_M + dn_dh * 1.0e-9
    return math.inf if abs(curvature) < 1.0e-15 else 1.0 / curvature


def surface_duct_max_wavelength_m(atmo: TroposphereConfig) -> float:
    """Longest wavelength [m] trapped by the surface duct (0 when the gradient does not duct).

    First-mode phase integral for a linear modified-refractivity deficit over a perfectly reflecting surface:
    ``lambda_max = (16/9) sqrt(2e-6 |dM/dh|) d^1.5`` with ``dM/dh`` in M-units/m, the usual ``2.5e-3 sqrt(dM/d) d^1.5``.
    """
    dm_dh = (float(atmo.dn_dh_n_per_km) - _DUCTING_DN_DH) * 1.0e-3
    if dm_dh >= 0.0:
        return 0.0
    return math.inf if atmo.duct_height_m <= 0.0 else (16.0 / 9.0) * math.sqrt(-2.0e-6 * dm_dh) * float(atmo.duct_height_m) ** 1.5


def _path_effective_radius_m(atmo: TroposphereConfig, wavelength_m: float, h_tx_agl_m: float, h_rx_agl_m: float) -> float:
    """Effective radius for a path: the ducting gradient only applies if both ends are inside a duct that traps the wave."""
    r_eff = effective_earth_radius_m(atmo)
    if atmo.duct_height_m <= 0.0 or 0.0 < r_eff < math.inf:
        return r_eff
    trapped = max(h_tx_agl_m, h_rx_agl_m) <= atmo.duct_height_m and wavelength_m <= surface_duct_max_wavelength_m(atmo)
    return r_eff if trapped else (4.0 / 3.0) * R_EARTH_M


def earth_curvature_drop_m(r_horiz_m: np.ndarray | float, atmo: TroposphereConfig) -> np.ndarray:
    """Vertical curved-Earth drop `-r^2 / (2 * k_e * R_e)` [m]."""
    r_eff = effective_earth_radius_m(atmo)
    return -(np.asarray(r_horiz_m, dtype=np.float64) ** 2) / (2.0 * r_eff)


def refractivity_elevation_bias_rad(
    range_m: float,
    atmo: TroposphereConfig,
    *,
    relative_to_standard: bool = False,
) -> float:
    """Apparent elevation angle-of-arrival upward bending [rad] due to refractivity."""
    if range_m <= 1.0:
        return 0.0
    r_eff = effective_earth_radius_m(atmo)
    ref_r = ((4.0 / 3.0) * R_EARTH_M) if relative_to_standard else R_EARTH_M
    return float(0.5 * float(range_m) * ((1.0 / ref_r) - (1.0 / r_eff)))


def duct_diffraction_credit_db(range_m: float, atmo: TroposphereConfig) -> float:
    """User-calibrated reduction [dB] of diffraction loss, ramped in linearly from 15 to 50 km.

    An empirical knob for matching measured over-horizon levels, zero unless ``duct_strength_db`` is set. It is not a
    propagation model: describe a duct by ``dn_dh_n_per_km`` and ``duct_height_m`` instead.
    """
    r_km = max(0.0, float(range_m)) / 1000.0
    if float(atmo.duct_strength_db) > 0.0 and r_km > 15.0:
        return float(atmo.duct_strength_db) * min(1.0, (r_km - 15.0) / 35.0)
    return 0.0


# ITU-R P.676-13 Table 1 (oxygen): f0 [GHz], a1, a2, a3, a5, a6 (a4 is zero for every line)
# fmt: off
_P676_OXYGEN = np.array([
    (50.474214, 0.975, 9.651, 6.690, 2.566, 6.850), (50.987745, 2.529, 8.653, 7.170, 2.246, 6.800), (51.503360, 6.193, 7.709, 7.640, 1.947, 6.729),
    (52.021429, 14.320, 6.819, 8.110, 1.667, 6.640), (52.542418, 31.240, 5.983, 8.580, 1.388, 6.526), (53.066934, 64.290, 5.201, 9.060, 1.349, 6.206),
    (53.595775, 124.600, 4.474, 9.550, 2.227, 5.085), (54.130025, 227.300, 3.800, 9.960, 3.170, 3.750), (54.671180, 389.700, 3.182, 10.370, 3.558, 2.654),
    (55.221384, 627.100, 2.618, 10.890, 2.560, 2.952), (55.783815, 945.300, 2.109, 11.340, -1.172, 6.135), (56.264774, 543.400, 0.014, 17.030, 3.525, -0.978),
    (56.363399, 1331.800, 1.654, 11.890, -2.378, 6.547), (56.968211, 1746.600, 1.255, 12.230, -3.545, 6.451), (57.612486, 2120.100, 0.910, 12.620, -5.416, 6.056),
    (58.323877, 2363.700, 0.621, 12.950, -1.932, 0.436), (58.446588, 1442.100, 0.083, 14.910, 6.768, -1.273), (59.164204, 2379.900, 0.387, 13.530, -6.561, 2.309),
    (59.590983, 2090.700, 0.207, 14.080, 6.957, -0.776), (60.306056, 2103.400, 0.207, 14.150, -6.395, 0.699), (60.434778, 2438.000, 0.386, 13.390, 6.342, -2.825),
    (61.150562, 2479.500, 0.621, 12.920, 1.014, -0.584), (61.800158, 2275.900, 0.910, 12.630, 5.014, -6.619), (62.411220, 1915.400, 1.255, 12.170, 3.029, -6.759),
    (62.486253, 1503.000, 0.083, 15.130, -4.499, 0.844), (62.997984, 1490.200, 1.654, 11.740, 1.856, -6.675), (63.568526, 1078.000, 2.108, 11.340, 0.658, -6.139),
    (64.127775, 728.700, 2.617, 10.880, -3.036, -2.895), (64.678910, 461.300, 3.181, 10.380, -3.968, -2.590), (65.224078, 274.000, 3.800, 9.960, -3.528, -3.680),
    (65.764779, 153.000, 4.473, 9.550, -2.548, -5.002), (66.302096, 80.400, 5.200, 9.060, -1.660, -6.091), (66.836834, 39.800, 5.982, 8.580, -1.680, -6.393),
    (67.369601, 18.560, 6.818, 8.110, -1.956, -6.475), (67.900868, 8.172, 7.708, 7.640, -2.216, -6.545), (68.431006, 3.397, 8.652, 7.170, -2.492, -6.600),
    (68.960312, 1.334, 9.650, 6.690, -2.773, -6.650), (118.750334, 940.300, 0.010, 16.640, -0.439, 0.079), (368.498246, 67.400, 0.048, 16.400, 0.000, 0.000),
    (424.763020, 637.700, 0.044, 16.400, 0.000, 0.000), (487.249273, 237.400, 0.049, 16.000, 0.000, 0.000), (715.392902, 98.100, 0.145, 16.000, 0.000, 0.000),
    (773.839490, 572.300, 0.141, 16.200, 0.000, 0.000), (834.145546, 183.100, 0.145, 14.700, 0.000, 0.000),
])
# ITU-R P.676-13 Table 2 (water vapour): f0 [GHz], b1, b2, b3, b4, b5, b6
_P676_WATER = np.array([
    (22.235080, 0.1079, 2.144, 26.38, 0.76, 5.087, 1.00), (67.803960, 0.0011, 8.732, 28.58, 0.69, 4.930, 0.82), (119.995940, 0.0007, 8.353, 29.48, 0.70, 4.780, 0.79),
    (183.310087, 2.273, 0.668, 29.06, 0.77, 5.022, 0.85), (321.225630, 0.0470, 6.179, 24.04, 0.67, 4.398, 0.54), (325.152888, 1.514, 1.541, 28.23, 0.64, 4.893, 0.74),
    (336.227764, 0.0010, 9.825, 26.93, 0.69, 4.740, 0.61), (380.197353, 11.67, 1.048, 28.11, 0.54, 5.063, 0.89), (390.134508, 0.0045, 7.347, 21.52, 0.63, 4.810, 0.55),
    (437.346667, 0.0632, 5.048, 18.45, 0.60, 4.230, 0.48), (439.150807, 0.9098, 3.595, 20.07, 0.63, 4.483, 0.52), (443.018343, 0.1920, 5.048, 15.55, 0.60, 5.083, 0.50),
    (448.001085, 10.41, 1.405, 25.64, 0.66, 5.028, 0.67), (470.888999, 0.3254, 3.597, 21.34, 0.66, 4.506, 0.65), (474.689092, 1.260, 2.379, 23.20, 0.65, 4.804, 0.64),
    (488.490108, 0.2529, 2.852, 25.86, 0.69, 5.201, 0.72), (503.568532, 0.0372, 6.731, 16.12, 0.61, 3.980, 0.43), (504.482692, 0.0124, 6.731, 16.12, 0.61, 4.010, 0.45),
    (547.676440, 0.9785, 0.158, 26.00, 0.70, 4.500, 1.00), (552.020960, 0.1840, 0.158, 26.00, 0.70, 4.500, 1.00), (556.935985, 497.0, 0.159, 30.86, 0.69, 4.552, 1.00),
    (620.700807, 5.015, 2.391, 24.38, 0.71, 4.856, 0.68), (645.766085, 0.0067, 8.633, 18.00, 0.60, 4.000, 0.50), (658.005280, 0.2732, 7.816, 32.10, 0.69, 4.140, 1.00),
    (752.033113, 243.4, 0.396, 30.86, 0.68, 4.352, 0.84), (841.051732, 0.0134, 8.177, 15.90, 0.33, 5.760, 0.45), (859.965698, 0.1325, 8.055, 30.60, 0.68, 4.090, 0.84),
    (899.303175, 0.0547, 7.914, 29.85, 0.68, 4.530, 0.90), (902.611085, 0.0386, 8.429, 28.65, 0.70, 5.100, 0.95), (906.205957, 0.1836, 5.110, 24.08, 0.70, 4.700, 0.53),
    (916.171582, 8.400, 1.441, 26.73, 0.70, 5.150, 0.78), (923.112692, 0.0079, 10.293, 29.00, 0.70, 5.000, 0.80), (970.315022, 9.009, 1.919, 25.50, 0.64, 4.940, 0.67),
    (987.926764, 134.6, 0.257, 29.85, 0.68, 4.550, 0.90), (1780.000000, 17506.0, 0.952, 196.3, 2.00, 24.15, 5.00),
])
# ITU-R P.838-3 Tables 1-4: Gaussian terms (a_j, b_j, c_j), then slope m and intercept c in log10(f)
_P838_K_H = (((-5.33980, -0.10008, 1.13098), (-0.35351, 1.26970, 0.45400), (-0.23789, 0.86036, 0.15354), (-0.94158, 0.64552, 0.16817)), -0.18961, 0.71147)
_P838_K_V = (((-3.80595, 0.56934, 0.81061), (-3.44965, -0.22911, 0.51059), (-0.39902, 0.73042, 0.11899), (0.50167, 1.07319, 0.27195)), -0.16398, 0.63297)
_P838_ALPHA_H = (
    ((-0.14318, 1.82442, -0.55187), (0.29591, 0.77564, 0.19822), (0.32177, 0.63773, 0.13164), (-5.37610, -0.96230, 1.47828), (16.1721, -3.29980, 3.43990)),
    0.67849, -1.95537,
)
_P838_ALPHA_V = (
    ((-0.07771, 2.33840, -0.76284), (0.56727, 0.95545, 0.54039), (-0.20238, 1.14520, 0.26809), (-48.2991, 0.791669, 0.116226), (48.5833, 0.791459, 0.116479)),
    -0.053739, 0.83433,
)
# fmt: on
_MAX_FREQ_GHZ = 1000.0


def _freq_ghz(freq_hz: float) -> float:
    f_ghz = float(freq_hz) / 1.0e9
    if not 0.0 < f_ghz <= _MAX_FREQ_GHZ:
        raise ValueError(f"freq_hz must be in (0, 1000 GHz], got {freq_hz}")
    return f_ghz


def _gaseous_attenuation_db_per_km(f_ghz: float, dry_hpa: float, vapour_hpa: float, temp_k: float) -> tuple[float, float]:
    """(oxygen + nitrogen, water vapour) specific attenuation [dB/km], ITU-R P.676-13 Annex 1 eq. (1)-(9)."""
    theta = 300.0 / temp_k
    p, e, f = dry_hpa, vapour_hpa, f_ghz

    def _imag_n(f0: np.ndarray, strength: np.ndarray, width: np.ndarray, corr: np.ndarray | float) -> float:
        shape = (f / f0) * ((width - corr * (f0 - f)) / ((f0 - f) ** 2 + width**2) + (width - corr * (f0 + f)) / ((f0 + f) ** 2 + width**2))
        return float(np.sum(strength * shape))

    f0, a1, a2, a3, a5, a6 = _P676_OXYGEN.T
    width = np.sqrt((a3 * 1e-4 * (p * theta**0.8 + 1.1 * e * theta)) ** 2 + 2.25e-6)  # Zeeman splitting
    corr = (a5 + a6 * theta) * 1e-4 * (p + e) * theta**0.8
    n_dry = _imag_n(f0, a1 * 1e-7 * p * theta**3 * np.exp(a2 * (1.0 - theta)), width, corr)
    d = 5.6e-4 * (p + e) * theta**0.8
    n_dry += f * p * theta**2 * (6.14e-5 / (d * (1.0 + (f / d) ** 2)) + 1.4e-12 * p * theta**1.5 / (1.0 + 1.9e-5 * f**1.5))

    f0, b1, b2, b3, b4, b5, b6 = _P676_WATER.T
    width = b3 * 1e-4 * (p * theta**b4 + b5 * e * theta**b6)
    width = 0.535 * width + np.sqrt(0.217 * width**2 + 2.1316e-12 * f0**2 / theta)  # Doppler broadening
    n_wet = _imag_n(f0, b1 * 1e-1 * e * theta**3.5 * np.exp(b2 * (1.0 - theta)), width, 0.0)
    return 0.1820 * f * n_dry, 0.1820 * f * n_wet


def rain_specific_attenuation_db_per_km(freq_hz: float, rain_rate_mm_hr: float, *, elevation_deg: float = 0.0, tilt_deg: float = 45.0) -> float:
    """Rain specific attenuation ``k R^alpha`` [dB/km], ITU-R P.838-3 eq. (1)-(5).

    ``tilt_deg`` is the polarisation tilt from horizontal (0 = H, 90 = V, 45 = circular). The Recommendation starts at
    1 GHz; below it ``k`` follows the Rayleigh ``f^2`` law from its 1 GHz value (always under 0.01 dB/km).
    """
    f_ghz = _freq_ghz(freq_hz)
    if rain_rate_mm_hr < 0.0:
        raise ValueError("rain_rate_mm_hr must be >= 0")
    x = math.log10(max(1.0, f_ghz))

    def _fit(table: tuple[tuple[tuple[float, float, float], ...], float, float]) -> float:
        terms, slope, intercept = table
        return sum(a * math.exp(-(((x - b) / c) ** 2)) for a, b, c in terms) + slope * x + intercept

    k_h, k_v = 10.0 ** _fit(_P838_K_H), 10.0 ** _fit(_P838_K_V)
    a_h, a_v = _fit(_P838_ALPHA_H), _fit(_P838_ALPHA_V)
    mix = math.cos(math.radians(elevation_deg)) ** 2 * math.cos(2.0 * math.radians(tilt_deg))
    k = 0.5 * (k_h + k_v + (k_h - k_v) * mix)
    alpha = (k_h * a_h + k_v * a_v + (k_h * a_h - k_v * a_v) * mix) / (2.0 * k)
    return min(1.0, f_ghz) ** 2 * k * float(rain_rate_mm_hr) ** alpha


def gaseous_and_rain_attenuation_db_per_km(freq_hz: float, atmo: TroposphereConfig, *, rain_tilt_deg: float = 45.0) -> float:
    """Gaseous (ITU-R P.676-13, line by line) plus rain (P.838-3) specific attenuation [dB/km] up to 1000 GHz.

    P.676 is stated for 1 GHz and above; below that its dry continuum is used as an extrapolation (under 0.007 dB/km).
    """
    temp_k = float(atmo.temperature_c) + 273.15
    es_hpa = 6.1121 * math.exp((17.502 * atmo.temperature_c) / (240.97 + atmo.temperature_c))  # P.453, over water
    e_hpa = 0.01 * float(atmo.rel_humidity_pct) * es_hpa
    dry, wet = _gaseous_attenuation_db_per_km(_freq_ghz(freq_hz), float(atmo.pressure_hpa) - e_hpa, e_hpa, temp_k)
    return dry + wet + rain_specific_attenuation_db_per_km(freq_hz, atmo.rain_rate_mm_hr, tilt_deg=rain_tilt_deg)


def total_atmospheric_loss_db(range_m: float, freq_hz: float, atmo: TroposphereConfig, *, rain_tilt_deg: float = 45.0) -> float:
    """One-way gaseous + rain attenuation [dB] over ``range_m`` of homogeneous (surface) atmosphere."""
    return gaseous_and_rain_attenuation_db_per_km(freq_hz, atmo, rain_tilt_deg=rain_tilt_deg) * max(0.0, float(range_m)) / 1000.0


def p526_knife_edge_loss_db(v_param: np.ndarray | float) -> np.ndarray:
    """ITU-R P.526-16 single knife-edge diffraction loss `J(v)` [dB]."""
    v = np.asarray(v_param, dtype=np.float64)
    out = np.zeros_like(v, dtype=np.float64)
    mask = v > -0.78
    vm = v[mask] - 0.1
    out[mask] = 6.9 + 20.0 * np.log10(np.sqrt(vm * vm + 1.0) + vm)
    return out


def p526_deygout_profile_loss_db(
    dists_m: np.ndarray,
    elev_m: np.ndarray,
    h_tx_abs_m: float,
    h_rx_abs_m: float,
    freq_hz: float,
    atmo: TroposphereConfig,
    *,
    empirical_correction: bool = True,
) -> tuple[float, float]:
    """Cascaded knife-edge (Deygout, at most 3 edges) terrain diffraction, ITU-R P.526-11 section 4.4.2.

    ``L = J(v_p) + T (J(v_t) + J(v_r) + C)`` with ``T = 1 - exp(-J(v_p)/6)`` and ``C = 10 + 0.04 D[km]``. ``C`` is the
    Recommendation's allowance for real terrain; ``empirical_correction=False`` drops it for profiles whose edges are
    genuinely sharp. Later editions replace this method by delta-Bullington. Returns ``(diffraction_loss_db, max_fresnel_v)``.
    """
    d = np.asarray(dists_m, dtype=np.float64)
    z = np.asarray(elev_m, dtype=np.float64)
    if d.shape != z.shape or np.any(np.diff(d) <= 0.0):
        raise ValueError("dists_m and elev_m must have equal length with strictly increasing distances")
    if d.size < 3:
        return 0.0, -5.0
    lam = C_LIGHT_MPS / float(freq_hz)
    r_eff = _path_effective_radius_m(atmo, lam, float(h_tx_abs_m) - float(z[0]), float(h_rx_abs_m) - float(z[-1]))

    def _principal_edge(i0: int, i1: int, h0: float, h1: float) -> tuple[float, int]:
        """(highest v, its index) strictly between profile points ``i0`` and ``i1``, eq. (49)."""
        if i1 - i0 < 2:
            return -5.0, i0
        span = float(d[i1] - d[i0])
        d1 = d[i0 + 1 : i1] - d[i0]
        d2 = span - d1
        h = z[i0 + 1 : i1] + d1 * d2 / (2.0 * r_eff) - (h0 * d2 + h1 * d1) / span
        v = h * np.sqrt(2.0 * span / (lam * d1 * d2))
        k = int(np.argmax(v))
        return float(v[k]), i0 + 1 + k

    v_p, i_p = _principal_edge(0, d.size - 1, float(h_tx_abs_m), float(h_rx_abs_m))
    j_p = float(p526_knife_edge_loss_db(v_p))
    if j_p <= 0.0:
        return 0.0, v_p
    v_t, _ = _principal_edge(0, i_p, float(h_tx_abs_m), float(z[i_p]))
    v_r, _ = _principal_edge(i_p, d.size - 1, float(z[i_p]), float(h_rx_abs_m))
    corr = 10.0 + 0.04e-3 * float(d[-1] - d[0]) if empirical_correction else 0.0
    side = float(np.sum(p526_knife_edge_loss_db(np.array([v_t, v_r])))) + corr
    loss = j_p + (1.0 - math.exp(-j_p / 6.0)) * side
    return max(0.0, loss - duct_diffraction_credit_db(float(d[-1] - d[0]), atmo)), v_p


def rayleigh_roughness_factor(cos_theta_inc: float, roughness_rms_m: float, carrier_hz: float) -> float:
    """Rayleigh specular roughness reduction factor `rho_s = exp(-8 (pi * sigma_h * cos(theta) / lambda)^2)`."""
    if roughness_rms_m <= 0.0:
        return 1.0
    lam = C_LIGHT_MPS / max(float(carrier_hz), 1.0)
    g = (4.0 * math.pi * float(roughness_rms_m) * max(0.0, abs(float(cos_theta_inc))) / lam) ** 2
    return float(math.exp(-0.5 * g))


def itu_p833_foliage_loss_db(depth_m: float, freq_hz: float) -> float:
    """Weissberger modified-exponential vegetation loss [dB] for ``depth_m`` of canopy (0.23-95 GHz, 0-400 m).

    Capped at 55 dB, where paths over and around the canopy dominate.
    """
    d = max(0.0, float(depth_m))
    if d <= 0.0:
        return 0.0
    f_ghz = max(0.1, float(freq_hz) / 1.0e9)
    loss = f_ghz**0.284 * (0.45 * d if d <= 14.0 else 1.33 * min(d, 400.0) ** 0.588)
    return float(min(55.0, max(0.0, loss)))


_MPH_PER_MPS = 3600.0 / 1609.344


def generate_billingsley_wind_clutter(
    n_samples: int,
    fs_hz: float,
    carrier_hz: float,
    wind_speed_mps: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unit-RMS complex windblown-vegetation clutter with Billingsley's two-part spectrum.

    ``P(v) = r/(r+1) delta(v) + 1/(r+1) (beta/2) exp(-beta |v|)`` with ``r = 489.8 w^-1.55 f^-1.21`` (``w`` in mph, ``f`` in
    GHz) and ``1/beta = 0.1048 (log10 w + 0.4147)`` m/s (J. B. Billingsley, *Low-Angle Radar Land Clutter*, 2002, ch. 6).
    The fit covers forest at 0.17-9.2 GHz and winds of roughly 1-30 mph. Doppler is ``2 v / lambda``.
    """
    n = int(n_samples)
    if n < 1 or fs_hz <= 0.0 or carrier_hz <= 0.0 or wind_speed_mps < 0.0:
        raise ValueError("n_samples, fs_hz and carrier_hz must be positive and wind_speed_mps >= 0")
    w_mph = max(1.0, float(wind_speed_mps) * _MPH_PER_MPS)
    ratio = 489.8 * w_mph**-1.55 * (float(carrier_hz) / 1e9) ** -1.21
    decay_hz = 0.1048 * (math.log10(w_mph) + 0.4147) * 2.0 * float(carrier_hz) / C_LIGHT_MPS
    # Shape noise over twice the span so the ends of the returned block are not circularly correlated. Each bin gets
    # the spectrum's integral over the bin, so power stays right even when the whole spectrum is narrower than one bin.
    n_fft = 2 * n
    edges = (np.arange(n_fft + 1) - n - 0.5) * float(fs_hz) / n_fft
    cdf = np.where(edges < 0.0, 0.5 * np.exp(-np.abs(edges) / decay_hz), 1.0 - 0.5 * np.exp(-np.abs(edges) / decay_hz))
    power = np.fft.ifftshift(np.diff(cdf))
    white = (rng.standard_normal(n_fft) + 1j * rng.standard_normal(n_fft)) * math.sqrt(0.5)
    fluct = np.fft.ifft(white * np.sqrt(power))[:n] * n_fft
    steady = np.exp(2j * math.pi * rng.uniform())
    env = math.sqrt(ratio / (ratio + 1.0)) * steady + math.sqrt(1.0 / (ratio + 1.0)) * fluct
    return env / math.sqrt(float(np.mean(np.abs(env) ** 2)))


def _line_scatterer_return(two_k: float, r0: float, r1: float, projection: np.ndarray) -> np.ndarray:
    """Mean of ``exp(j two_k r projection)`` over a uniform line of scatterers from ``r0`` to ``r1`` metres."""
    return np.exp(0.5j * two_k * (r0 + r1) * projection) * np.sinc(0.5 * two_k * (r1 - r0) * projection / math.pi)


def synthesize_herm_microdoppler(
    t_s: np.ndarray,
    carrier_hz: float,
    *,
    mode: str = "rotor_uav",
    body_doppler_hz: float = 0.0,
    n_blades: int = 2,
    rotor_rps: float = 115.0,
    blade_len_m: float = 0.14,
    wingbeat_hz: float = 8.0,
    n_rotors: int = 4,
    swerling1_seed: int | None = None,
    los_elevation_deg: float = 15.0,
    limb_rcs_rel_db: float = -10.0,
    wing_len_m: float = 0.3,
    flap_amplitude_deg: float = 35.0,
) -> np.ndarray:
    """Complex slow-time monostatic echo of a target with rotating blades or flapping wings.

    Every blade or wing is a uniform line of scatterers in rigid motion, integrated along its length (V. C. Chen,
    *The Micro-Doppler Effect in Radar*, ch. 3). Blade flashes, lines at multiples of ``n_blades * rotor_rps`` and the
    Doppler limit ``2 v_tip cos(elevation) / lambda`` all follow from that motion.

    - ``rotor_uav``: body plus ``n_rotors`` rotors (speeds spread by +/-1.5 %) turning in a horizontal plane.
    - ``avian_bio``: body plus two wings flapping by ``flap_amplitude_deg``, seen nose-on.
    - ``fixed_wing``: body only.

    ``los_elevation_deg`` is the line of sight's angle from the rotor/wing plane and ``limb_rcs_rel_db`` the broadside RCS
    of one blade or wing relative to the body, a scenario choice. Mean power is 1; with ``swerling1_seed`` it is one
    exponential draw of mean 1 (Swerling 1: constant in the dwell, independent between seeds). The line model needs limbs
    longer than about a wavelength and carries no polarisation.
    """
    t = np.asarray(t_s, dtype=np.float64).ravel()
    if carrier_hz <= 0.0 or min(n_blades, n_rotors) < 1:
        raise ValueError("carrier_hz must be positive and n_blades, n_rotors at least 1")
    rng = np.random.default_rng(101 if swerling1_seed is None else int(swerling1_seed))
    rcs = 1.0 if swerling1_seed is None else float(rng.exponential(1.0))
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
    two_k = 4.0 * math.pi * float(carrier_hz) / C_LIGHT_MPS
    el = math.radians(float(los_elevation_deg))
    limb_amp = 10.0 ** (float(limb_rcs_rel_db) / 20.0)

    kind = str(mode).lower().strip()
    env = np.ones_like(t, dtype=np.complex128)
    if kind in ("rotor_uav", "quadrotor", "uav"):
        for ri in range(int(n_rotors)):
            omega = 2.0 * math.pi * float(rotor_rps) * (1.0 + 0.015 * math.sin(ri * 2.1 + 0.3))
            theta = omega * t + float(rng.uniform(0.0, 2.0 * math.pi))
            for bi in range(int(n_blades)):
                env += limb_amp * _line_scatterer_return(two_k, 0.0, float(blade_len_m), math.cos(el) * np.sin(theta + 2.0 * math.pi * bi / int(n_blades)))
    elif kind in ("avian_bio", "avian", "bird"):
        flap = math.radians(float(flap_amplitude_deg)) * np.sin(2.0 * math.pi * float(wingbeat_hz) * t + float(rng.uniform(0.0, 2.0 * math.pi)))
        # Nose-on, both wings have the same radial motion: up-and-down seen at the elevation angle
        env += 2.0 * limb_amp * _line_scatterer_return(two_k, 0.0, float(wing_len_m), -math.sin(el) * np.sin(flap))
    elif kind != "fixed_wing":
        raise ValueError(f"mode must be 'rotor_uav', 'avian_bio' or 'fixed_wing', got {mode!r}")
    env *= np.exp(1j * (2.0 * math.pi * float(body_doppler_hz) * t + ph0))
    return env * math.sqrt(rcs / max(float(np.mean(np.abs(env) ** 2)), 1e-300))
