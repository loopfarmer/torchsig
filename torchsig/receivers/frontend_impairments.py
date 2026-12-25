"""Physical RF front-end limiter nonlinearity & wideband LNA out-of-band (OOB) saturation."""

# ruff: noqa: PLR2004 - guards against division by zero and telemetry thresholds
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from torchsig.receivers.power import dbm_to_watts, thermal_noise_power_watts
from torchsig.sessions.clock import derive_seed

__all__ = [
    "OOBBurstSpec",
    "RFLimiterConfig",
    "apply_pin_limiter",
    "apply_wideband_lna_with_oob",
    "counter_draws",
    "synthesize_oob_envelope",
]


_NOISE_BLK_LEN = 4096
# Drive |v|/v_sat at which v_sat * tanh(|v|/v_sat) has lost 1 dB: the root of tanh(x) / x = 10^(-1/20)
_TANH_P1DB_DRIVE = 0.612465


def counter_draws(seed: int, tag: str, source_id: str, start_sample: int, num_samples: int, cols: int = 2, *, uniform: bool = False) -> np.ndarray:
    """Standard normal (or uniform on -0.5 ... 0.5) variates ``(num_samples, cols)`` that depend only on the absolute sample index."""
    out = np.empty((max(0, num_samples), cols), dtype=np.float64)
    pos, written = int(start_sample), 0
    while written < num_samples:
        block, offset = divmod(pos, _NOISE_BLK_LEN)
        take = min(num_samples - written, _NOISE_BLK_LEN - offset)
        rng = np.random.default_rng(derive_seed(seed, tag, source_id, block))
        draws = rng.uniform(-0.5, 0.5, size=(_NOISE_BLK_LEN, cols)) if uniform else rng.standard_normal((_NOISE_BLK_LEN, cols))
        out[written : written + take] = draws[offset : offset + take]
        pos += take
        written += take
    return out


@dataclass(frozen=True)
class RFLimiterConfig:
    """Hardware parameters for a front-end Schottky/PIN diode RF limiter before the LNA.

    Models circular RF envelope limiting (Rapp AM-AM), varactor AM-PM, finite PIN
    diode turn-on spike leakage, and exponential minority-carrier recovery tail.
    """

    enabled: bool = False
    threshold_dbm: float = -10.0
    knee_sharpness: float = 6.0
    am_pm_rad: float = 0.25
    spike_leakage_s: float = 60e-9
    recovery_tau_s: float = 1.5e-6
    insertion_loss_db: float = 0.5


@dataclass(frozen=True)
class OOBBurstSpec:
    """Out-of-band (OOB) or in-band high-power burst hitting a wideband LNA/limiter.

    Operates accurately even when ``|freq_offset_hz|`` lies far outside the digital
    instantaneous bandwidth (e.g., +85 MHz radar pulses hitting a 30 MS/s receiver).
    """

    burst_id: str
    start_s: float
    duration_s: float
    power_dbm: float
    freq_offset_hz: float = 85e6
    modulation: Literal["cw", "radar_pulse", "burst_noise", "ofdm_burst"] = "radar_pulse"
    oob_bw_hz: float = 5e6
    pri_s: float | None = None
    edge_rise_s: float = 20e-9
    per_channel_gain_delta_db: float = 0.0
    per_channel_phase_delta_rad: float = 0.0


def _small_signal_gain_complex(
    a_oob: np.ndarray,
    f_val: np.ndarray,
    f_prime: np.ndarray,
    phi_val: np.ndarray,
    phi_prime: np.ndarray,
) -> np.ndarray:
    """Exact isotropic in-band small-signal complex gain under strong OOB envelope ``a_oob``.

    ``G_ss(A) = 0.5 * (F(A)/A + F'(A) + j * F(A) * Phi'(A)) * exp(j * Phi(A))``.
    Matches hard-limiter `-6 dB` small-signal suppression (`V_sat / (2A)`) as `A >> V_sat`.
    """
    safe_a = np.maximum(a_oob, 1e-24)
    secant = np.where(a_oob > 1e-18, f_val / safe_a, 1.0)
    return 0.5 * (secant + f_prime + 1j * f_val * phi_prime) * np.exp(1j * phi_val)


def _rapp_am_am_and_deriv(r: np.ndarray, v_sat: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Rapp AM-AM curve ``F(r)`` and exact derivative ``F'(r)``."""
    v = max(float(v_sat), 1e-24)
    pp = max(float(p), 0.5)
    u = np.minimum(r / v, 1e6)
    u2p = np.power(u, 2.0 * pp)
    denom = np.power(1.0 + u2p, 1.0 / (2.0 * pp))
    f_val = r / denom
    # F'(r) = (1 + u^{2p})^{-(1 + 1/(2p))}
    f_prime = np.power(1.0 + u2p, -(1.0 + 1.0 / (2.0 * pp)))
    return f_val, f_prime


def _tanh_am_am_and_deriv(r: np.ndarray, v_sat: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth tanh AM-AM curve ``F(r) = v_sat * tanh(r / v_sat)`` and exact derivative ``sech^2``."""
    v = max(float(v_sat), 1e-24)
    u = np.clip(r / v, 0.0, 20.0)
    th = np.tanh(u)
    f_val = v * th
    f_prime = 1.0 - th * th
    return f_val, f_prime


def _tanh_am_pm_and_deriv(r: np.ndarray, v_sat: float, phi_max_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth AM-PM curve ``Phi(r) = phi_max * tanh((r/v_sat)^2)`` and exact derivative ``Phi'(r)``."""
    if abs(float(phi_max_rad)) < 1e-12:
        zeros = np.zeros_like(r, dtype=np.float64)
        return zeros, zeros
    v = max(float(v_sat), 1e-24)
    u = np.clip(r / v, 0.0, 10.0)
    u2 = u * u
    th = np.tanh(u2)
    phi_val = float(phi_max_rad) * th
    phi_prime = float(phi_max_rad) * (1.0 - th * th) * (2.0 * u / v)
    return phi_val, phi_prime


def synthesize_oob_envelope(
    n_samples: int,
    fs_hz: float,
    bursts: tuple[OOBBurstSpec, ...] | list[OOBBurstSpec],
    *,
    start_sample: int = 0,
    channel_index: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize instantaneous wideband OOB burst amplitude envelope (``sqrt(W)``) and active mask.

    Returns ``(oob_amp_sqrt_w, active_mask)`` both of shape ``(n_samples,)``.
    """
    n = int(n_samples)
    if n <= 0 or not bursts:
        return np.zeros(max(0, n), dtype=np.float64), np.zeros(max(0, n), dtype=bool)
    fs = max(float(fs_hz), 1.0)
    t_abs = (np.arange(n, dtype=np.float64) + float(start_sample)) / fs
    p_tot_w = np.zeros(n, dtype=np.float64)
    active = np.zeros(n, dtype=bool)

    for bi, b in enumerate(bursts):
        p_lin_w = dbm_to_watts(float(b.power_dbm) + (float(b.per_channel_gain_delta_db) if channel_index == 1 else 0.0))
        t0 = float(b.start_s)
        dur = max(float(b.duration_s), 1.0 / fs)
        rise = max(float(b.edge_rise_s), 1e-12)
        if b.pri_s is not None and float(b.pri_s) > dur:
            pri = float(b.pri_s)
            dt_rel = (t_abs - t0) % pri
            in_win = (t_abs >= t0) & (dt_rel <= dur)
        else:
            dt_rel = t_abs - t0
            in_win = (dt_rel >= 0.0) & (dt_rel <= dur)
        if not np.any(in_win):
            continue

        # Smooth raised-cosine turn-on / turn-off edges
        env = np.zeros(n, dtype=np.float64)
        e_on = np.clip(dt_rel[in_win] / rise, 0.0, 1.0)
        e_off = np.clip((dur - dt_rel[in_win]) / rise, 0.0, 1.0)
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.minimum(e_on, e_off)))
        env[in_win] = ramp

        # Modulation envelope fluctuation (constant-envelope CW/radar vs burst_noise/OFDM Rayleigh-like)
        if b.modulation in ("burst_noise", "ofdm_burst"):
            # Envelope of complex Gaussian noise of roughly the burst's bandwidth, unit mean power
            k_len = max(1, min(65, round(fs / max(float(b.oob_bw_hz), fs / 65.0))))
            w = counter_draws(int(seed), f"oob_env:{bi}:{int(channel_index)}", str(b.burst_id), int(start_sample), n + k_len - 1)
            fluct = np.abs(np.convolve(w[:, 0] + 1j * w[:, 1], np.full(k_len, math.sqrt(0.5 / k_len)), mode="valid"))
            env *= fluct

        p_tot_w += p_lin_w * (env * env)
        active |= in_win

    return np.sqrt(np.maximum(p_tot_w, 0.0)), active


@njit(cache=True)
def _attack_release(amp: np.ndarray, start: float, alpha_on: float, alpha_rec: float) -> np.ndarray:
    """One-pole follower of ``amp`` with separate coefficients for rising and falling input."""
    out = np.empty(amp.size, dtype=np.float64)
    cur = start
    for i in range(amp.size):
        cur += (alpha_on if amp[i] >= cur else alpha_rec) * (amp[i] - cur)
        out[i] = cur
    return out


def _iip2_product(v_out: np.ndarray, iip2_dbm: float, gain_db: float) -> np.ndarray:
    """Second-order product at baseband (real, from DC to the signal bandwidth), added on the in-phase axis.

    Two tones of ``iip2_dbm`` each would give a beat at their difference frequency with the output power of one tone.
    """
    return (v_out.real**2 + v_out.imag**2) / math.sqrt(2.0 * dbm_to_watts(float(iip2_dbm) + float(gain_db)))


def apply_pin_limiter(
    iq_w: np.ndarray,
    fs_hz: float,
    cfg: RFLimiterConfig,
    *,
    oob_amp_w: np.ndarray | None = None,
    envelope_state: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply physical Schottky/PIN diode RF limiter nonlinearity to antenna-port IQ (``sqrt(W)``).

    Models:
      1. Circular Rapp AM-AM saturation anchored to ``threshold_dbm``.
      2. Varactor junction-capacitance AM-PM phase swing (``am_pm_rad``).
      3. Finite PIN diode turn-on delay (``spike_leakage_s``) letting a sharp high-voltage
         leading-edge spike bleed through before conductivity clamps the waveform.
      4. Exponential minority-carrier recovery tail (``recovery_tau_s``) holding attenuation
         and phase lag briefly after a high-power pulse ends.

    ``envelope_state`` continues the diode state [sqrt(W)] of the previous block, given by its ``limiter_envelope_sqrt_w``.
    """
    x = np.asarray(iq_w, dtype=np.complex128).reshape(-1)
    n = x.size
    if n == 0 or not cfg.enabled:
        return x, {
            "limiter_active_fraction": 0.0,
            "limiter_compression_db_max": 0.0,
            "limiter_am_pm_deg_max": 0.0,
            "limiter_spike_bleed_samples": 0.0,
            "limiter_envelope_sqrt_w": float(envelope_state),
        }

    fs = max(float(fs_hz), 1.0)
    il_lin = 10.0 ** (-float(cfg.insertion_loss_db) / 20.0)
    v_lim = math.sqrt(max(1e-24, dbm_to_watts(float(cfg.threshold_dbm))))
    p_knee = max(1.0, float(cfg.knee_sharpness))
    phi_max = float(cfg.am_pm_rad)

    mag_ib = np.abs(x)
    has_oob = oob_amp_w is not None and oob_amp_w.size == n and bool(np.any(oob_amp_w > 0.0))
    oob_a = np.asarray(oob_amp_w, dtype=np.float64) if has_oob else np.zeros(n, dtype=np.float64)
    a_inst = np.sqrt(mag_ib * mag_ib + oob_a * oob_a)

    # Stateful PIN diode conductivity envelope: finite turn-on delay + exponential carrier decay
    a_eff = a_inst
    spike_count = 0.0
    env_last = float(envelope_state)
    if float(cfg.spike_leakage_s) > 0.0 or float(cfg.recovery_tau_s) > 0.0:
        tau_on = max(1.0 / fs, float(cfg.spike_leakage_s))
        tau_rec = max(1.0 / fs, float(cfg.recovery_tau_s))
        alpha_on = 1.0 - math.exp(-1.0 / (fs * tau_on)) if cfg.spike_leakage_s > 0.0 else 1.0
        alpha_rec = 1.0 - math.exp(-1.0 / (fs * tau_rec)) if cfg.recovery_tau_s > 0.0 else 1.0
        env_s = _attack_release(a_inst, env_last, alpha_on, alpha_rec)
        env_last = float(env_s[-1])
        # Turn-on spike bleed: diode only clamps once carrier state `env_s` catches up to `a_inst`
        a_eff = env_s
        spike_mask = (a_inst > 1.25 * v_lim) & (env_s < 0.72 * a_inst)
        spike_count = float(np.count_nonzero(spike_mask))

    if has_oob:
        # Strong OOB envelope drives small-signal cross-compression on in-band IQ;
        # combine with residual in-band envelope clamping smoothly
        f_val, f_prime = _rapp_am_am_and_deriv(a_eff, v_lim, p_knee)
        phi_val, phi_prime = _tanh_am_pm_and_deriv(a_eff, v_lim, phi_max)
        g_ss = _small_signal_gain_complex(a_eff, f_val, f_prime, phi_val, phi_prime)
        # Blend softly to exact circular gain when in-band power dominates
        oob_frac = (oob_a * oob_a) / np.maximum(mag_ib * mag_ib + oob_a * oob_a, 1e-30)
        sec_ib = np.where(a_eff > 1e-18, f_val / np.maximum(a_eff, 1e-24), 1.0)
        g_circ = sec_ib * np.exp(1j * phi_val)
        g_tot = (oob_frac * g_ss + (1.0 - oob_frac) * g_circ) * il_lin
        out = x * g_tot
        comp_db = -20.0 * np.log10(np.maximum(np.abs(g_tot) / max(il_lin, 1e-12), 1e-12))
        am_pm_deg = np.degrees(np.abs(np.angle(g_tot)))
    else:
        f_val, _ = _rapp_am_am_and_deriv(a_eff, v_lim, p_knee)
        phi_val, _ = _tanh_am_pm_and_deriv(a_eff, v_lim, phi_max)
        # If turn-on spike lagged behind instantaneous amplitude, bleed excess until state builds
        g_mag = np.where(a_eff > 1e-18, f_val / np.maximum(a_eff, 1e-24), 1.0) * il_lin
        g_tot = g_mag * np.exp(1j * phi_val)
        out = x * g_tot
        comp_db = -20.0 * np.log10(np.maximum(np.abs(g_mag) / max(il_lin, 1e-12), 1e-12))
        am_pm_deg = np.degrees(np.abs(phi_val))

    active_frac = float(np.mean(comp_db > 0.5))
    return out, {
        "limiter_active_fraction": active_frac,
        "limiter_compression_db_max": float(np.max(comp_db)),
        "limiter_am_pm_deg_max": float(np.max(am_pm_deg)),
        "limiter_spike_bleed_samples": spike_count,
        "limiter_envelope_sqrt_w": env_last,
    }


def apply_wideband_lna_with_oob(
    iq_w: np.ndarray,
    fs_hz: float,
    *,
    lna_gain_db: float = 20.0,
    lna_p1db_dbm: float = -15.0,
    lna_phi_max_rad: float = 0.08,
    lna_iip2_dbm: float | None = None,
    oob_amp_w: np.ndarray | None = None,
    noise_temp_k: float = 290.0,
    noise_figure_db: float = 5.0,
    seed: int = 0,
    start_sample: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply wideband LNA gain, tanh AM-AM/AM-PM, and exact OOB small-signal cross-compression.

    ``lna_p1db_dbm`` and ``lna_iip2_dbm`` are input powers; the tanh curve puts IIP3 9.0 dB above P1dB and the saturated
    output 4.3 dB above the linear output at P1dB. ``start_sample`` is the absolute index of the first sample.
    """
    x = np.asarray(iq_w, dtype=np.complex128).reshape(-1)
    n = x.size
    g_lin = 10.0 ** (float(lna_gain_db) / 20.0)
    v_sat = math.sqrt(max(1e-24, dbm_to_watts(float(lna_p1db_dbm) + float(lna_gain_db)))) / _TANH_P1DB_DRIVE
    v_in = x * g_lin

    has_oob = oob_amp_w is not None and oob_amp_w.size == n and bool(np.any(oob_amp_w > 0.0))
    if not has_oob:
        mag = np.abs(v_in)
        safe_mag = np.maximum(mag, 1e-24)
        comp_mag = v_sat * np.tanh(mag / v_sat)
        if abs(float(lna_phi_max_rad)) > 0.0:
            am_pm = float(lna_phi_max_rad) * np.tanh((mag / v_sat) ** 2)
            factor = (comp_mag / safe_mag) * np.exp(1j * am_pm)
            am_pm_deg_max = float(np.degrees(np.max(np.abs(am_pm)))) if n else 0.0
        else:
            factor = comp_mag / safe_mag
            am_pm_deg_max = 0.0
        out = np.where(mag > 0.0, v_in * factor, 0.0 + 0.0j)
        if lna_iip2_dbm is not None:
            out = out + _iip2_product(out, lna_iip2_dbm, lna_gain_db)
        gain_ratio = np.where(mag > 1e-18, comp_mag / safe_mag, 1.0)
        comp_db = -20.0 * np.log10(np.maximum(gain_ratio, 1e-12))
        return out, {
            "lna_compression_db_max": float(np.max(comp_db)) if n else 0.0,
            "lna_compression_db_mean": float(np.mean(comp_db)) if n else 0.0,
            "oob_desense_db_max": 0.0,
            "lna_am_pm_deg_max": am_pm_deg_max,
        }

    # Strong wideband OOB burst drives the LNA into small-signal cross-compression
    v_oob = np.asarray(oob_amp_w, dtype=np.float64) * g_lin
    v_tot = np.sqrt(np.abs(v_in) ** 2 + v_oob * v_oob)
    f_val, f_prime = _tanh_am_am_and_deriv(v_tot, v_sat)
    phi_val, phi_prime = _tanh_am_pm_and_deriv(v_tot, v_sat, float(lna_phi_max_rad))
    g_ss = _small_signal_gain_complex(v_tot, f_val, f_prime, phi_val, phi_prime)

    oob_frac = (v_oob * v_oob) / np.maximum(v_tot * v_tot, 1e-30)
    sec_ib = np.where(v_tot > 1e-18, f_val / np.maximum(v_tot, 1e-24), 1.0)
    g_circ = sec_ib * np.exp(1j * phi_val)
    g_eff = oob_frac * g_ss + (1.0 - oob_frac) * g_circ
    out = v_in * g_eff

    # Broadband splatter while a burst drives the LNA; its level (1.8 drive^2.5 times the thermal noise) is an empirical choice
    drive = np.clip(v_oob / v_sat, 0.0, 4.0)
    if bool(np.any(drive > 0.2)):
        n_w = thermal_noise_power_watts(max(float(fs_hz), 1.0), temp_k=noise_temp_k, noise_figure_db=noise_figure_db)
        sigma_imd = math.sqrt(0.5 * n_w) * g_lin * (1.8 * np.power(drive, 2.5))
        w = counter_draws(int(seed), "lna_oob_imd3", "", start_sample, n)
        out = out + sigma_imd * (w[:, 0] + 1j * w[:, 1])

    if lna_iip2_dbm is not None:
        out = out + _iip2_product(out, lna_iip2_dbm, lna_gain_db)

    comp_db = -20.0 * np.log10(np.maximum(np.abs(g_eff), 1e-12))
    oob_comp_db = comp_db * (oob_frac > 0.5)
    return out, {
        "lna_compression_db_max": float(np.max(comp_db)) if n else 0.0,
        "lna_compression_db_mean": float(np.mean(comp_db)) if n else 0.0,
        "oob_desense_db_max": float(np.max(oob_comp_db)) if n else 0.0,
        "lna_am_pm_deg_max": float(np.degrees(np.max(np.abs(np.angle(g_eff))))) if n else 0.0,
    }
