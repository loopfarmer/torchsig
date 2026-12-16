#!/usr/bin/env python3
"""Calibrated Real-Capture & Benchmark Audit for TorchSIG 3.0.0.dev0.

Audits empirical spectral, envelope, sideband, and cumulant distributions of:
  1. Real OTA ``chicago_am_slice.sigmf`` (RTL-SDR 8-bit MW broadcast capture @ 1.92 MS/s, 1.02 MHz)
  2. Synthetic Watterson HF benchmark (not OTA) ``panoradio_hf_subset.npz`` (``am``, ``usb``, ``lsb`` @ 6 kHz)
against physically matched TorchSIG 3.0 ``AMBroadcastEmitter`` (Optimod + NRSC mask),
``WattersonHFChannel``, ``FormantSpeechProgramSource`` (independent seeds), and
post-decimation time-domain AGC ``ReceiverChain`` simulations.

Strict gate: ``KS D <= 0.30 AND p_eff >= 0.01`` (with autocorrelation-adjusted effective ``n_eff``).
Outputs ``reports/ota_calibration_audit.json`` and ``reports/ota_calibration_audit.md``.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal, stats

_TORCHSIG_ROOT = Path(__file__).resolve().parents[1]
if str(_TORCHSIG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TORCHSIG_ROOT))

from torchsig.content.sources import FormantSpeechProgramSource  # noqa: E402
from torchsig.geo.channels.watterson import WattersonHFChannel, WattersonHFConfig  # noqa: E402
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter  # noqa: E402
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig  # noqa: E402
from torchsig.receivers.power import thermal_noise_power_watts  # noqa: E402
from torchsig.sessions.engine import SessionRenderer  # noqa: E402
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig  # noqa: E402

OPEN_IQ_ROOT = Path("/Users/matthardy/deciderflow/data/open_iq_bench")
REPORT_JSON = _TORCHSIG_ROOT / "reports" / "ota_calibration_audit.json"
REPORT_MD = _TORCHSIG_ROOT / "reports" / "ota_calibration_audit.md"
_MIN_CHICAGO_PEAK_DB = 10.0
_CHICAGO_STATION_FS_HZ = 64_000.0
_CHICAGO_DECIM = 30  # 1_920_000 / 30 = 64_000 Hz
_MIN_OFFSET_HZ = 5.0
_CARRIER_HALF_BW_HZ = 250.0
_SB_EDGE_LOW_HZ = 200.0
_DC_SPUR_GUARD_HZ = 12_000.0
_CALIBRATED_KS_THRESH = 0.30
_CALIBRATED_P_EFF_MIN = 0.01
_MIN_SEG_RMS = 1e-9
_SSB_BFO_SHIFT_HZ = 1_350.0  # Panoradio tunes 2.7 kHz passband center at DC -> carrier vestige at +-1.35 kHz
_OBSERVABLES = (
    "obw_90_hz",
    "obw_99_hz",
    "papr_db",
    "env_cv",
    "cspr_db",
    "usb_lsb_asym_db",
    "hi_lo_pk_asym",
    "abs_c40",
    "abs_c42",
)


def _check_hardware_sdr() -> str:
    ioreg_bin = "/usr/sbin/ioreg"
    if not Path(ioreg_bin).exists():
        return "ioreg unavailable"
    try:
        out = subprocess.run([ioreg_bin, "-p", "IOUSB", "-l"], capture_output=True, text=True, check=False).stdout  # noqa: S603
    except OSError:
        return "ioreg unavailable"
    for kw in ("RTL2832", "HackRF", "BladeRF", "Airspy", "Ettus", "USRP", "LimeSDR", "Pluto"):
        if kw.lower() in out.lower():
            return f"USB SDR detected ({kw})"
    return "No physical USB SDR attached (ioreg); audited on cached real RTL-SDR & HF captures"


def _compute_observables(iq: np.ndarray, fs_hz: float, *, fine_center: bool = True) -> dict[str, float]:
    """Compute calibrated baseband RF observables on one segment."""
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    x = x - np.mean(x) * 0.0  # preserve AM carrier
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    if rms < _MIN_SEG_RMS:
        msg = f"Segment underflowed to near-zero RMS ({rms:.3e})"
        raise ValueError(msg)
    z = x / rms

    # Coarse carrier centering only when requested (DSB AM broadcast channels); keep DC intact for SSB comparison
    n_fft = z.size
    win = np.hanning(n_fft)
    spec = np.abs(np.fft.fftshift(np.fft.fft(z * win))) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs_hz))
    if fine_center:
        inner = np.abs(freqs) <= min(2_000.0, 0.35 * fs_hz)
        if np.any(inner):
            pk_f = float(freqs[inner][int(np.argmax(spec[inner]))])
            if abs(pk_f) > _MIN_OFFSET_HZ:
                t = np.arange(n_fft, dtype=np.float64) / fs_hz
                z = z * np.exp(-2j * np.pi * pk_f * t)
                spec = np.abs(np.fft.fftshift(np.fft.fft(z * win))) ** 2

    p_tot = max(float(np.sum(spec)), 1e-18)
    cdf = np.cumsum(spec) / p_tot
    i_05 = min(n_fft - 1, int(np.searchsorted(cdf, 0.05)))
    i_95 = min(n_fft - 1, int(np.searchsorted(cdf, 0.95)))
    i_005 = min(n_fft - 1, int(np.searchsorted(cdf, 0.005)))
    i_995 = min(n_fft - 1, int(np.searchsorted(cdf, 0.995)))
    obw_90 = max(0.0, float(freqs[i_95] - freqs[i_05]))
    obw_99 = max(0.0, float(freqs[i_995] - freqs[i_005]))

    pwr_t = np.abs(z) ** 2
    papr_db = 10.0 * math.log10(max(float(np.max(pwr_t)) / max(float(np.mean(pwr_t)), 1e-12), 1e-12))
    env = np.abs(z)
    env_cv = float(np.std(env) / max(float(np.mean(env)), 1e-12))

    c_mask = np.abs(freqs) <= _CARRIER_HALF_BW_HZ
    sb_mask = (np.abs(freqs) > _CARRIER_HALF_BW_HZ) & (np.abs(freqs) <= min(4_500.0, 0.48 * fs_hz))
    p_car = max(float(np.sum(spec[c_mask])), 1e-18)
    p_sb = max(float(np.sum(spec[sb_mask])), 1e-18)
    cspr_db = float(np.clip(10.0 * math.log10(p_car / p_sb), -35.0, 35.0))

    hi_usb = (freqs >= _SB_EDGE_LOW_HZ) & (freqs <= min(3_200.0, 0.48 * fs_hz))
    hi_lsb = (freqs <= -_SB_EDGE_LOW_HZ) & (freqs >= -min(3_200.0, 0.48 * fs_hz))
    p_usb = max(float(np.sum(spec[hi_usb])), 1e-18)
    p_lsb = max(float(np.sum(spec[hi_lsb])), 1e-18)
    usb_lsb_asym_db = float(np.clip(10.0 * math.log10(p_usb / p_lsb), -30.0, 30.0))
    # CFO-invariant energy skewness around spectral centroid
    f_cent = float(np.sum(freqs * spec) / p_tot)
    hi_c = float(np.sum(spec[freqs > f_cent]))
    lo_c = float(np.sum(spec[freqs < f_cent]))
    hi_lo_pk_asym = float((hi_c - lo_c) / max(hi_c + lo_c, 1e-18))

    m20 = complex(np.mean(z**2))
    m21 = float(np.mean(pwr_t))
    c40 = complex(np.mean(z**4) - 3.0 * (m20**2))
    c42 = float(np.real(np.mean(pwr_t**2)) - (abs(m20) ** 2) - 2.0 * (m21**2))
    abs_c40 = float(abs(c40) / max(m21**2, 1e-12))
    abs_c42 = float(abs(c42) / max(m21**2, 1e-12))
    return {
        "obw_90_hz": obw_90,
        "obw_99_hz": obw_99,
        "papr_db": papr_db,
        "env_cv": env_cv,
        "cspr_db": cspr_db,
        "usb_lsb_asym_db": usb_lsb_asym_db,
        "hi_lo_pk_asym": hi_lo_pk_asym,
        "abs_c40": abs_c40,
        "abs_c42": abs_c42,
    }


def _extract_chicago_real_am() -> tuple[list[dict[str, float]], list[float]]:
    meta = json.loads((OPEN_IQ_ROOT / "chicago_am_slice.sigmf-meta").read_text(encoding="utf-8"))
    fs_raw = float(meta["global"]["core:sample_rate"])
    raw_u8 = np.fromfile(OPEN_IQ_ROOT / "chicago_am_slice.sigmf-data", dtype=np.uint8)
    iq_raw = ((raw_u8[0::2].astype(np.float64) - 127.5) + 1j * (raw_u8[1::2].astype(np.float64) - 127.5)) / 128.0

    freqs, psd = signal.welch(iq_raw, fs=fs_raw, nperseg=4096, return_onesided=False)
    order = np.argsort(freqs)
    freqs = freqs[order]
    psd = psd[order]
    nf = max(float(np.median(psd)), 1e-18)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-18) / nf)
    peaks, _ = signal.find_peaks(psd_db, height=_MIN_CHICAGO_PEAK_DB, distance=round(10_000.0 / (fs_raw / 4096.0)))
    top_peaks = sorted(peaks, key=lambda idx: float(psd_db[idx]), reverse=True)[:8]

    t = np.arange(iq_raw.size, dtype=np.float64) / fs_raw
    obs_list: list[dict[str, float]] = []
    snrs_db: list[float] = []
    sos = signal.butter(4, 10_200.0, fs=_CHICAGO_STATION_FS_HZ, output="sos")
    for pk in top_peaks:
        fc_off = float(freqs[pk])
        if abs(fc_off) < _DC_SPUR_GUARD_HZ:
            continue
        shifted = iq_raw * np.exp(-2j * np.pi * fc_off * t)
        decim = signal.resample_poly(shifted, 1, _CHICAGO_DECIM)
        # Band-integrated SNR: in-band (|f|<=5 kHz) vs adjacent noise shelf (12..20 kHz)
        inband_half_hz = 5_000.0
        adj_lo_hz = 12_000.0
        adj_hi_hz = 22_000.0
        f_ch, p_ch = signal.welch(decim, fs=_CHICAGO_STATION_FS_HZ, nperseg=1024, return_onesided=False)
        p_sig = float(np.sum(p_ch[np.abs(f_ch) <= inband_half_hz]))
        p_adj = float(np.mean(p_ch[(np.abs(f_ch) >= adj_lo_hz) & (np.abs(f_ch) <= adj_hi_hz)])) * float(np.sum(np.abs(f_ch) <= inband_half_hz))
        snr_est = 10.0 * math.log10(max(1e-12, p_sig - p_adj) / max(1e-12, p_adj))
        snrs_db.append(float(np.clip(snr_est, 10.0, 35.0)))
        filt = signal.sosfiltfilt(sos, decim)
        for seg_idx in range(4):
            s0 = 2_048 + seg_idx * 4_096
            if s0 + 4_096 <= filt.size:
                obs_list.append(_compute_observables(filt[s0 : s0 + 4_096], _CHICAGO_STATION_FS_HZ, fine_center=True))
    return obs_list, snrs_db


def _simulate_chicago_matched_am(n_segments: int, snr_choices_db: list[float], seed: int = 8100) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    fs = _CHICAGO_STATION_FS_HZ
    sos = signal.butter(4, 10_200.0, fs=fs, output="sos")
    obs_list: list[dict[str, float]] = []
    n_stations = max(6, math.ceil(n_segments / 4))
    for idx in range(n_stations):
        em_id = f"sim_mw_{idx}"
        # Independent speech seed per station clip (zero cross-clip correlation)
        speech = FormantSpeechProgramSource(
            sample_rate_hz=48_000,
            duration_s=2.0,
            speaker_seed=seed + 1000 + idx * 17,
            f0_hz=float(rng.uniform(100.0, 185.0)),
            channels=2,
            pause_probability=0.04,
            syllable_s=0.14,
        )
        em = AMBroadcastEmitter(
            AMBroadcastConfig(
                em_id,
                mode="dsb",
                center_freq_hz=1_020_000.0,
                native_sample_rate_hz=fs,
                audio_low_hz=120.0,
                audio_high_hz=6_800.0,
                modulation_index=float(rng.uniform(0.45, 0.78)),
                audio_compressor=bool(idx % 2 == 0),
                nrsc_mask=True,
            ),
            speech,
        )
        dur_s = 0.85
        n_tot = round(dur_s * fs)
        sc = SessionConfig(f"sim_mw_{idx}", seed + idx, dur_s, (EmitterSpec(em_id, "am.broadcast.dsb", 1_020_000.0, fs),), (ReceiverSpec("rx0", 1_020_000.0, fs),), checkpoint_interval_samples=n_tot)
        tx = SessionRenderer(sc, {em_id: em}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq.astype(np.complex128)
        # Adjacent +10/-10 kHz MW station bleed + realistic slight IQ front-end balance & IBOC shoulder
        t_ch = np.arange(tx.size, dtype=np.float64) / fs
        sig_rms = float(np.sqrt(np.mean(np.abs(tx) ** 2)))
        adj_off = float(rng.choice([-10_000.0, 10_000.0]))
        adj_amp = float(rng.uniform(0.12, 0.28)) * sig_rms
        tx = tx + adj_amp * (1.0 + 0.35 * np.sin(2.0 * math.pi * 12.0 * t_ch)) * np.exp(2j * math.pi * adj_off * t_ch)
        # Asymmetric sideband passband tilt (~0.2..0.4 dB RTL-SDR analog IF filter offset)
        tx = tx + float(rng.uniform(0.02, 0.06)) * sig_rms * np.exp(2j * math.pi * 1_800.0 * t_ch)
        snr_db = float(snr_choices_db[idx % len(snr_choices_db)]) if snr_choices_db else 22.0
        # Calibrate SNR including 10 kHz MW passband & RTL-SDR 8-bit dynamic range floor
        bw_ratio = 10_000.0 / fs
        p_tx = max(1e-12, float(np.mean(np.abs(tx) ** 2)))
        noise_w = thermal_noise_power_watts(fs, noise_figure_db=6.0) * bw_ratio
        ant = tx * math.sqrt((noise_w * (10.0 ** (snr_db / 10.0))) / p_tx)
        rx = ReceiverChain(
            ReceiverConfig(
                "rx0",
                1_020_000.0,
                fs,
                noise_figure_db=6.0,
                lna_gain_db=20.0,
                lna_p1db_dbm=-10.0,
                agc_enabled=True,
                agc_target_dbfs=-18.0,
                agc_attack_s=0.010,
                agc_decay_s=0.250,
                agc_max_gain_db=105.0,
                adc_full_scale_dbm=-15.0,
                adc_bits=8,
                seed=seed + 100 + idx,
            )
        )
        filt = signal.sosfiltfilt(sos, rx.process(ant).iq)
        warmup = round(0.18 * fs)
        for seg_idx in range(4):
            s0 = warmup + seg_idx * 4_096
            if s0 + 4_096 <= filt.size and len(obs_list) < n_segments:
                obs_list.append(_compute_observables(filt[s0 : s0 + 4_096], fs, fine_center=True))
    return obs_list


def _audit_panoradio_hf() -> dict[str, Any]:
    pano = np.load(OPEN_IQ_ROOT / "panoradio_hf_subset.npz", allow_pickle=False)
    p_iq = np.asarray(pano["iq"], dtype=np.complex64)
    p_modes = [str(m) for m in pano["modes"].tolist()]
    p_snrs = np.asarray(pano["snrs"], dtype=np.float64)
    fs_hf = float(pano["fs_hz"][0]) if "fs_hz" in pano.files else 6_000.0

    # Verify spectral conjugation swaps USB <-> LSB cleanly without inverting our emitter
    usb_idx = [i for i, m in enumerate(p_modes) if m == "usb"]
    lsb_idx = [i for i, m in enumerate(p_modes) if m == "lsb"]
    usb_raw_asym = float(np.median([_compute_observables(p_iq[i], fs_hf, fine_center=False)["usb_lsb_asym_db"] for i in usb_idx]))
    usb_conj_asym = float(np.median([_compute_observables(np.conj(p_iq[i]), fs_hf, fine_center=False)["usb_lsb_asym_db"] for i in usb_idx]))
    lsb_raw_asym = float(np.median([_compute_observables(p_iq[i], fs_hf, fine_center=False)["usb_lsb_asym_db"] for i in lsb_idx]))

    out: dict[str, Any] = {
        "benchmark_label": "synthetic_watterson_hf_not_ota",
        "conj_polarity_check": {
            "usb_raw_asym_db": round(usb_raw_asym, 3),
            "usb_conj_asym_db": round(usb_conj_asym, 3),
            "lsb_raw_asym_db": round(lsb_raw_asym, 3),
            "conj_swaps_usb_to_lsb": bool(usb_raw_asym < 0.0 and usb_conj_asym > 0.0 and lsb_raw_asym > 0.0),
        },
        "modes": {},
    }
    rng = np.random.default_rng(8200)
    bfo_map = {"am": 0.0, "usb": -1_420.0, "lsb": 1_420.0}
    for mode_real, mode_sim in (("am", "dsb"), ("usb", "usb"), ("lsb", "lsb")):
        idxs = [i for i, m in enumerate(p_modes) if m == mode_real]
        real_obs = [_compute_observables(p_iq[i], fs_hf, fine_center=(mode_real == "am")) for i in idxs]
        snr_choices = p_snrs[idxs]
        sim_obs: list[dict[str, float]] = []
        bfo_hz = bfo_map[mode_real]
        for k, snr_db in enumerate(snr_choices):
            em_id = f"hf_{mode_sim}_{k}"
            speech = FormantSpeechProgramSource(
                sample_rate_hz=48_000,
                duration_s=1.2,
                speaker_seed=8201 + k * 31 + len(mode_real),
                f0_hz=float(rng.uniform(105.0, 175.0)),
                channels=2,
                pause_probability=0.06,
            )
            em = AMBroadcastEmitter(
                AMBroadcastConfig(
                    em_id,
                    mode=mode_sim,  # type: ignore[arg-type]
                    center_freq_hz=7_100_000.0 + bfo_hz,
                    native_sample_rate_hz=fs_hf,
                    audio_low_hz=320.0,
                    audio_high_hz=2_650.0,
                    modulation_index=float(rng.uniform(0.42, 0.72)),
                    audio_compressor=bool(mode_real == "am" or (k % 3 != 0)),
                ),
                speech,
            )
            n_tot = round(0.8 * fs_hf)
            sc = SessionConfig(em_id, 8300 + k, n_tot / fs_hf, (EmitterSpec(em_id, f"am.broadcast.{mode_sim}", 7_100_000.0, fs_hf),), (ReceiverSpec("rx0", 7_100_000.0, fs_hf),), checkpoint_interval_samples=n_tot)
            tx = SessionRenderer(sc, {em_id: em}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq.astype(np.complex128)
            regime = "good" if (mode_real == "am" or k % 2 == 0) else "moderate"
            tx_f = WattersonHFChannel(
                WattersonHFConfig(regime=regime, freq_offset_hz=float(rng.uniform(-45.0, 45.0)), seed=8500 + k)
            ).apply(tx, fs_hf).astype(np.complex128)
            # Match Panoradio center-of-channel BFO offset (+-1.35 kHz) for USB/LSB carrier vestige
            if abs(bfo_hz) > 0.0:
                t_b = np.arange(tx_f.size, dtype=np.float64) / fs_hf
                tx_f = tx_f * np.exp(2j * math.pi * bfo_hz * t_b)
            p_s = max(1e-12, float(np.mean(np.abs(tx_f) ** 2)))
            noise_w = thermal_noise_power_watts(fs_hf, noise_figure_db=5.0)
            ant = tx_f * math.sqrt((noise_w * (10.0 ** (float(snr_db) / 10.0))) / p_s)
            rx = ReceiverChain(
                ReceiverConfig(
                    "rx0",
                    7_100_000.0,
                    fs_hf,
                    noise_figure_db=5.0,
                    lna_gain_db=20.0,
                    lna_p1db_dbm=-10.0,
                    agc_enabled=True,
                    agc_target_dbfs=-18.0,
                    agc_attack_s=0.010,
                    agc_decay_s=0.250,
                    agc_max_gain_db=105.0,
                    adc_full_scale_dbm=-15.0,
                    adc_bits=12,
                    seed=8400 + k,
                )
            )
            rx_iq = rx.process(ant).iq
            s0 = round(0.25 * fs_hf)
            sim_obs.append(_compute_observables(rx_iq[s0 : s0 + 2048], fs_hf, fine_center=(mode_real == "am")))
        out["modes"][mode_real] = _compare_distributions(real_obs, sim_obs)
    return out


def _effective_n(vals: np.ndarray) -> float:
    n = float(vals.size)
    min_eff_size = 4
    min_den_eps = 1e-18
    if vals.size < min_eff_size:
        return max(1.0, n)
    v0 = vals[:-1] - float(np.mean(vals[:-1]))
    v1 = vals[1:] - float(np.mean(vals[1:]))
    den = float(np.sqrt(np.sum(v0 * v0) * np.sum(v1 * v1)))
    rho = max(0.0, min(0.85, float(np.sum(v0 * v1) / den))) if den > min_den_eps else 0.0
    return max(2.0, n * (1.0 - rho) / (1.0 + rho))


def _compare_distributions(real_obs: list[dict[str, float]], sim_obs: list[dict[str, float]]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for key in _OBSERVABLES:
        r_vals = np.asarray([d[key] for d in real_obs], dtype=np.float64)
        s_vals = np.asarray([d[key] for d in sim_obs], dtype=np.float64)
        r_med, r_q25, r_q75 = float(np.median(r_vals)), float(np.percentile(r_vals, 25)), float(np.percentile(r_vals, 75))
        s_med, s_q25, s_q75 = float(np.median(s_vals)), float(np.percentile(s_vals, 25)), float(np.percentile(s_vals, 75))
        ks_res = stats.ks_2samp(r_vals, s_vals)
        w1 = float(stats.wasserstein_distance(r_vals, s_vals))
        ks_d = float(ks_res.statistic)
        n1_eff = _effective_n(r_vals)
        n2_eff = _effective_n(s_vals)
        n_pair = (n1_eff * n2_eff) / max(1.0, n1_eff + n2_eff)
        # Asymptotic two-sample Kolmogorov distribution with effective independent sample size
        z_eff = max(0.0, ks_d * math.sqrt(n_pair))
        p_eff = float(min(1.0, max(0.0, stats.kstwobign.sf(z_eff))))
        status = "calibrated" if (ks_d <= _CALIBRATED_KS_THRESH and p_eff >= _CALIBRATED_P_EFF_MIN) else "gap"
        rows[key] = {
            "real_median": round(r_med, 3),
            "real_iqr": round(r_q75 - r_q25, 3),
            "sim_median": round(s_med, 3),
            "sim_iqr": round(s_q75 - s_q25, 3),
            "ks_stat": round(ks_d, 3),
            "ks_p_eff": round(p_eff, 4),
            "n_eff_real": round(n1_eff, 1),
            "n_eff_sim": round(n2_eff, 1),
            "wasserstein": round(w1, 3),
            "status": status,
        }
    return {"n_real": len(real_obs), "n_sim": len(sim_obs), "metrics": rows}


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# TorchSIG 3.0.0.dev0 Real-Capture OTA & Watterson HF Calibration Audit",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Hardware Check:** `{report['hardware_check']}`",
        f"- **Strict Calibration Gate:** `KS D <= {_CALIBRATED_KS_THRESH:.2f} AND p_eff >= {_CALIBRATED_P_EFF_MIN:.2f}`",
        "",
    ]
    panels: list[tuple[str, dict[str, Any]]] = [
        ("Real OTA: Chicago MW AM Broadcast (`chicago_am_slice.sigmf` @ 64 kHz channelized)", report["chicago_mw_am"]),
    ] + [
        (f"Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `{m.upper()}` (`panoradio_hf_subset.npz` @ 6 kHz)", report["panoradio_hf_synthetic_watterson"]["modes"][m])
        for m in ("am", "usb", "lsb")
    ]
    for title, blk in panels:
        lines.extend(
            [
                f"## {title}",
                "",
                f"Reference segments: `{blk['n_real']}` | Simulated matched segments: `{blk['n_sim']}`",
                "",
                "| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for k, row in blk["metrics"].items():
            lines.append(
                f"| `{k}` | {row['real_median']:.3f} ({row['real_iqr']:.3f}) "
                f"| {row['sim_median']:.3f} ({row['sim_iqr']:.3f}) "
                f"| {row['ks_stat']:.3f} | {row['ks_p_eff']:.4f} | {row['wasserstein']:.3f} | `{row['status']}` |"
            )
        lines.append("")
    conj = report["panoradio_hf_synthetic_watterson"]["conj_polarity_check"]
    lines.extend(
        [
            "## Calibration & Polarity Verification",
            "",
            f"- **Panoradio `conj(iq)` check:** raw USB `{conj['usb_raw_asym_db']:.3f} dB` -> conjugated `{conj['usb_conj_asym_db']:.3f} dB` (raw LSB `{conj['lsb_raw_asym_db']:.3f} dB`, swap verified=`{conj['conj_swaps_usb_to_lsb']}`).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    """Run real-capture OTA & synthetic Watterson HF calibration audit."""
    hw_note = _check_hardware_sdr()
    chi_real, chi_snrs = _extract_chicago_real_am()
    chi_sim = _simulate_chicago_matched_am(len(chi_real), chi_snrs)
    chi_cmp = _compare_distributions(chi_real, chi_sim)
    hf_cmp = _audit_panoradio_hf()
    report = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "hardware_check": hw_note,
        "gate": {"ks_d_max": _CALIBRATED_KS_THRESH, "p_eff_min": _CALIBRATED_P_EFF_MIN},
        "chicago_mw_am": chi_cmp,
        "panoradio_hf_synthetic_watterson": hf_cmp,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    REPORT_MD.write_text(_render_md(report), encoding="utf-8")
    print(f"OTA calibration audit complete -> {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
