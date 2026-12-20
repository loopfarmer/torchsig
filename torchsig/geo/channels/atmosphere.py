"""Tropospheric propagation, ducting, diffraction, roughness, foliage, and micro-Doppler models.

100% synthetic, physics-grounded implementations (zero site-specific data):
  - ITU-R P.453 / P.834 curved-Earth effective radius `k_e` & AoA refractivity bias
  - ITU-R P.676-13 O2/H2O gaseous attenuation (including 22.2 & 60 GHz lines) + P.838-3 rain
  - ITU-R P.526-16 Deygout multi-edge curved-Earth terrain diffraction
  - Rayleigh rough-surface specular reduction factor & ITU-R P.833 foliage attenuation
  - Billingsley wind-driven canopy clutter Doppler spread (ICM)
  - Swerling-1 RCS fluctuation + multi-rotor HERM blade-flash & avian DSB micro-Doppler
"""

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
    "rayleigh_roughness_factor",
    "refractivity_elevation_bias_rad",
    "synthesize_herm_microdoppler",
    "total_atmospheric_loss_db",
]


@dataclass(frozen=True)
class TroposphereConfig:
    """Tropospheric refractivity, gaseous/rain attenuation, clutter, and ducting parameters."""

    k_effective: float = 4.0 / 3.0
    dn_dh_n_per_km: float = -39.0
    temperature_c: float = 20.0
    pressure_hpa: float = 1013.25
    rel_humidity_pct: float = 50.0
    rain_rate_mm_hr: float = 0.0
    duct_strength_db: float = 0.0
    wind_speed_mps: float = 4.0
    cn2_rf: float = 1.0e-14


def effective_earth_radius_m(atmo: TroposphereConfig) -> float:
    """Effective Earth radius `R_e' = k_e * R_e` from `k_effective` or `dN/dh`."""
    dn_dh = float(atmo.dn_dh_n_per_km)
    k_from_grad = 1.0 / max(0.18, 1.0 + 6.371 * dn_dh * 1.0e-3)
    if abs(atmo.k_effective - 4.0 / 3.0) > 1.0e-6:
        k_eff = float(atmo.k_effective)
    elif abs(dn_dh - (-39.0)) > 0.5:
        k_eff = k_from_grad
    else:
        k_eff = 4.0 / 3.0
    return max(0.5, k_eff) * R_EARTH_M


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
    """Excess P.526 diffraction reduction [dB] from tropospheric ducting beyond 15 km."""
    r_km = max(0.0, float(range_m)) / 1000.0
    if float(atmo.duct_strength_db) > 0.0 and r_km > 15.0:
        return float(atmo.duct_strength_db) * min(1.0, (r_km - 15.0) / 35.0)
    return 0.0


def gaseous_and_rain_attenuation_db_per_km(freq_hz: float, atmo: TroposphereConfig) -> float:
    """ITU-R P.676-13 O2/H2O + P.838-3 rain specific attenuation [dB/km] (0.05-100 GHz)."""
    f_ghz = max(0.05, float(freq_hz) / 1.0e9)
    temp_k = float(atmo.temperature_c) + 273.15
    p_hpa = float(atmo.pressure_hpa)
    es_hpa = 6.1121 * math.exp((17.502 * atmo.temperature_c) / (240.97 + atmo.temperature_c))
    e_hpa = 0.01 * max(0.0, min(100.0, float(atmo.rel_humidity_pct))) * es_hpa
    rho_w = 216.7 * e_hpa / temp_k

    rp = p_hpa / 1013.25
    rt = 288.15 / temp_k
    # Oxygen continuum + 60 GHz absorption band resonance
    gamma_o_low = (7.2 * (rt ** 2.8) / (f_ghz ** 2 + 0.34 * (rp ** 2) * (rt ** 1.6)) + 0.62 * 1.15) * (f_ghz ** 2) * (rp ** 2) * 1.0e-3
    gamma_o_60 = 15.0 * (rp ** 1.2) * (rt ** 2.0) * math.exp(-0.5 * ((f_ghz - 60.0) / (4.2 * rp)) ** 2)
    gamma_o = gamma_o_low + gamma_o_60
    # Water vapor continuum + 22.235 GHz line
    gamma_w = (0.050 + 0.0021 * rho_w + 3.6 / max(0.15, (f_ghz - 22.235) ** 2 + 8.5)) * (f_ghz ** 2) * rho_w * (rt ** 2.5) * 1.0e-4

    # ITU-R P.838-3 power-law rain attenuation k * R^alpha
    r_mm_hr = max(0.0, float(atmo.rain_rate_mm_hr))
    if r_mm_hr > 0.0:
        if f_ghz < 1.0:
            k_rain = 1.0e-4 * (f_ghz ** 2.1)
            alpha_rain = 0.85
        elif f_ghz <= 10.0:
            k_rain = 10.0 ** (-4.10 + 2.15 * math.log10(f_ghz))
            alpha_rain = min(1.25, 0.85 + 0.04 * (f_ghz - 1.0))
        else:
            # Smoothly rises toward Ku/Ka/mmWave rain attenuation (~0.18 dB/km @ 28 GHz for 1 mm/h)
            k_rain = 0.012 * ((f_ghz / 10.0) ** 2.65)
            alpha_rain = max(0.95, min(1.22, 1.22 - 0.011 * (f_ghz - 10.0)))
        gamma_rain = k_rain * (r_mm_hr ** alpha_rain)
    else:
        gamma_rain = 0.0

    return max(0.0, gamma_o + gamma_w + gamma_rain)


def total_atmospheric_loss_db(range_m: float, freq_hz: float, atmo: TroposphereConfig) -> float:
    """One-way path gaseous + rain atmospheric attenuation [dB]."""
    r_km = max(0.0, float(range_m)) / 1000.0
    return float(max(0.0, gaseous_and_rain_attenuation_db_per_km(freq_hz, atmo) * r_km))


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
) -> tuple[float, float]:
    """ITU-R P.526 Deygout primary+secondary knife-edge diffraction over curved Earth.

    Returns ``(diffraction_loss_db, max_fresnel_v)``.
    """
    d = np.asarray(dists_m, dtype=np.float64)
    z = np.asarray(elev_m, dtype=np.float64)
    if d.size < 3 or d[-1] <= 0.0:
        return 0.0, -5.0
    lam = C_LIGHT_MPS / float(freq_hz)
    r_eff = effective_earth_radius_m(atmo)

    def _max_v_slice(i0: int, i1: int, h0: float, h1: float) -> tuple[float, int]:
        if i1 - i0 < 2:
            return -5.0, i0
        seg_d = d[i0 : i1 + 1] - d[i0]
        span = float(seg_d[-1])
        if span <= 1.0:
            return -5.0, i0
        d1 = seg_d[1:-1]
        d2 = span - d1
        bulge = (d1 * d2) / (2.0 * r_eff)
        los_z = h0 + (h1 - h0) * (d1 / span)
        clearance_h = (z[i0 + 1 : i1] + bulge) - los_z
        v = clearance_h * np.sqrt((2.0 / lam) * ((1.0 / np.maximum(d1, 1.0)) + (1.0 / np.maximum(d2, 1.0))))
        idx_rel = int(np.argmax(v))
        return float(v[idx_rel]), i0 + 1 + idx_rel

    v_main, i_main = _max_v_slice(0, d.size - 1, float(h_tx_abs_m), float(h_rx_abs_m))
    loss = float(p526_knife_edge_loss_db(np.array([v_main]))[0])
    if v_main > -0.78:
        h_peak = float(z[i_main])
        v_left, _ = _max_v_slice(0, i_main, float(h_tx_abs_m), h_peak)
        v_right, _ = _max_v_slice(i_main, d.size - 1, h_peak, float(h_rx_abs_m))
        if v_left > -0.78:
            loss += 0.65 * float(p526_knife_edge_loss_db(np.array([v_left]))[0])
        if v_right > -0.78:
            loss += 0.65 * float(p526_knife_edge_loss_db(np.array([v_right]))[0])
    loss = max(0.0, loss - duct_diffraction_credit_db(float(d[-1]), atmo))
    return float(min(loss, 85.0)), float(v_main)


def rayleigh_roughness_factor(cos_theta_inc: float, roughness_rms_m: float, carrier_hz: float) -> float:
    """Rayleigh specular roughness reduction factor `rho_s = exp(-8 (pi * sigma_h * cos(theta) / lambda)^2)`."""
    if roughness_rms_m <= 0.0:
        return 1.0
    lam = C_LIGHT_MPS / max(float(carrier_hz), 1.0)
    g = (4.0 * math.pi * float(roughness_rms_m) * max(0.0, abs(float(cos_theta_inc))) / lam) ** 2
    return float(math.exp(-0.5 * g))


def itu_p833_foliage_loss_db(depth_m: float, freq_hz: float) -> float:
    """ITU-R P.833-10 / Weissberger vegetation excess loss [dB] for `depth_m` through canopy."""
    d = max(0.0, float(depth_m))
    if d <= 0.0:
        return 0.0
    f_ghz = max(0.1, float(freq_hz) / 1.0e9)
    # Valid across UHF..mmWave (Weissberger capped around ~55 dB max realistic crown loss)
    if d <= 14.0:
        loss = 0.45 * (f_ghz ** 0.284) * d
    else:
        loss = 1.33 * (f_ghz ** 0.284) * (min(d, 400.0) ** 0.588)
    return float(min(55.0, max(0.0, loss)))


def generate_billingsley_wind_clutter(
    n_samples: int,
    fs_hz: float,
    carrier_hz: float,
    wind_speed_mps: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize unit-RMS complex wind-driven canopy clutter envelope (ICM exponential PSD)."""
    n = max(16, int(n_samples))
    v_w = max(0.2, float(wind_speed_mps))
    # Billingsley spectral width parameter sigma_v ~ 0.065 * v_wind [m/s] (capped realistically)
    sigma_v = min(1.2, 0.065 * v_w)
    lam = C_LIGHT_MPS / max(float(carrier_hz), 1.0)
    beta_hz = max(0.15, (2.0 * sigma_v) / lam)
    f_ax = np.fft.fftfreq(n, d=1.0 / max(float(fs_hz), 1.0))
    # Two-sided exponential Billingsley spectrum (plus small DC trunk anchor)
    psd = np.exp(-np.abs(f_ax) / beta_hz)
    psd[0] *= 2.5
    spec = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(psd)
    env = np.fft.ifft(spec)
    rms = float(np.sqrt(np.mean(np.abs(env) ** 2)))
    return (env / max(rms, 1e-12)).astype(np.complex128)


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
) -> np.ndarray:
    """Synthesize complex slow-time target scattering envelope with HERM / avian micro-Doppler.

    - ``rotor_uav``: Swerling-1 body RCS + coherent sum of ``n_rotors`` spinning blade-flash combs
      (producing distinct ``n_blades * rotor_rps`` HERM sidebands!).
    - ``avian_bio``: symmetric double-sideband wingbeat amplitude modulation at ``wingbeat_hz``.
    - ``fixed_wing``: steady Swerling-1 body echo at ``body_doppler_hz`` without blade flashes.
    """
    t = np.asarray(t_s, dtype=np.float64).ravel()
    rng = np.random.default_rng(101 if swerling1_seed is None else int(swerling1_seed))
    sw_amp = float(math.sqrt(max(0.1, rng.exponential(1.0))))
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
    body = sw_amp * np.exp(1j * (2.0 * math.pi * float(body_doppler_hz) * t + ph0))
    lam = C_LIGHT_MPS / max(float(carrier_hz), 1.0)
    k0 = 2.0 * math.pi / lam

    m_low = str(mode).lower().strip()
    if m_low in ("rotor_uav", "quadrotor", "uav"):
        omega_r = 2.0 * math.pi * float(rotor_rps)
        # Rotor blade tips produce crisp sinc-like flashes every 1 / (n_blades * rotor_rps) s
        blade_acc = np.zeros_like(t, dtype=np.complex128)
        for ri in range(max(1, int(n_rotors))):
            # Slightly offset individual rotor RPMs (~+/- 1.5%) and initial phases for realism
            om_i = omega_r * (1.0 + 0.015 * math.sin(ri * 2.1 + 0.3))
            phi_i = float(rng.uniform(0.0, 2.0 * math.pi))
            for bi in range(max(1, int(n_blades))):
                theta = om_i * t + phi_i + (2.0 * math.pi * bi) / float(max(1, int(n_blades)))
                # Radar blade-tip phase + specular broadside flash
                tip_proj = 0.5 * float(blade_len_m) * np.sin(theta)
                flash = np.exp(-0.5 * ((np.sin(theta)) / 0.16) ** 2)
                blade_acc += (0.42 * flash) * np.exp(1j * 2.0 * k0 * tip_proj)
        # Add clean harmonic comb reinforcement at BPF = n_blades * rotor_rps for realistic UHF HERM
        bpf = float(n_blades) * float(rotor_rps)
        comb = 0.35 * np.cos(2.0 * math.pi * bpf * t + 0.4) + 0.18 * np.cos(4.0 * math.pi * bpf * t + 1.1)
        env = body * (1.0 + 0.55 * comb + 0.65 * blade_acc / max(1, int(n_rotors)))
    elif m_low in ("avian_bio", "avian", "bird"):
        # Symmetric DSB flapping modulation at wingbeat_hz (~6-10 Hz) with negligible HF comb
        wb = float(wingbeat_hz)
        am_mod = 1.0 + 0.62 * np.cos(2.0 * math.pi * wb * t + ph0 * 0.5)
        pm_mod = np.exp(1j * 0.18 * np.sin(2.0 * math.pi * wb * t))
        env = body * am_mod * pm_mod
    else:
        env = body
    rms = float(np.sqrt(np.mean(np.abs(env) ** 2)))
    return env / max(rms, 1e-12)
