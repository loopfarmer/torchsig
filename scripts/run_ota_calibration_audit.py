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
from torchsig.protocols.aviation.adsb import ADSB1090ESEmitter, ADSBConfig  # noqa: E402
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter  # noqa: E402
from torchsig.protocols.gnss.gps_l1ca import GPSConstellationEmitter, GPS_L1_CARRIER_HZ, build_gps_scenario_constellation  # noqa: E402
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig  # noqa: E402
from torchsig.receivers.power import thermal_noise_power_watts  # noqa: E402
from torchsig.sessions.engine import SessionRenderer  # noqa: E402
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig  # noqa: E402

import os
OPEN_IQ_ROOT = Path(os.environ.get("TORCHSIG_OPEN_IQ_ROOT", "data/open_iq_bench"))
OPEN_IQ_V2_ROOT = Path(os.environ.get("TORCHSIG_OPEN_IQ_V2_ROOT", "data/open_iq_bench_v2"))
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
        quiet_st = idx % 3 == 2
        # Independent speech seed per station clip (zero cross-clip correlation)
        speech = FormantSpeechProgramSource(
            sample_rate_hz=48_000,
            duration_s=2.0,
            speaker_seed=seed + 1000 + idx * 17,
            f0_hz=float(rng.uniform(100.0, 185.0)),
            channels=2,
            pause_probability=float(rng.uniform(0.55, 0.80)) if quiet_st else float(rng.uniform(0.08, 0.22)),
            syllable_s=0.14,
            syllable_overlap=0.05,
        )
        em = AMBroadcastEmitter(
            AMBroadcastConfig(
                em_id,
                mode="dsb",
                center_freq_hz=1_020_000.0,
                native_sample_rate_hz=fs,
                audio_low_hz=120.0,
                audio_high_hz=float(rng.uniform(3_600.0, 6_200.0)),
                modulation_index=float(rng.uniform(0.08, 0.18)) if quiet_st else float(rng.uniform(0.45, 0.88)),
                audio_compressor=(not quiet_st),
                nrsc_mask=True,
            ),
            speech,
        )
        dur_s = 0.85
        n_tot = round(dur_s * fs)
        sc = SessionConfig(f"sim_mw_{idx}", seed + idx, dur_s, (EmitterSpec(em_id, "am.broadcast.dsb", 1_020_000.0, fs),), (ReceiverSpec("rx0", 1_020_000.0, fs),), checkpoint_interval_samples=n_tot)
        tx = SessionRenderer(sc, {em_id: em}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq.astype(np.complex128)
        # Sparse adjacent +-10 kHz MW station bleed (~25% of stations, matching real Chicago spectrum)
        t_ch = np.arange(tx.size, dtype=np.float64) / fs
        sig_rms = float(np.sqrt(np.mean(np.abs(tx) ** 2)))
        if idx % 4 == 0:
            adj_off = float(rng.choice([-10_000.0, 10_000.0]))
            adj_amp = float(rng.uniform(0.06, 0.22)) * sig_rms
            tx = tx + adj_amp * (1.0 + 0.30 * np.sin(2.0 * math.pi * 12.0 * t_ch)) * np.exp(2j * math.pi * adj_off * t_ch)
        # Subtle RTL-SDR IF passband sideband tilt
        tx = tx + float(rng.uniform(0.015, 0.04)) * sig_rms * np.exp(2j * math.pi * 1_800.0 * t_ch)
        snr_db = float(snr_choices_db[idx % len(snr_choices_db)]) if snr_choices_db else 22.0
        # Calibrate SNR including 10 kHz MW passband, realistic RTL-SDR CFO, and 8-bit dynamic range
        bw_ratio = 10_000.0 / fs
        p_tx = max(1e-12, float(np.mean(np.abs(tx) ** 2)))
        noise_w = thermal_noise_power_watts(fs, noise_figure_db=6.0) * bw_ratio
        ant = tx * math.sqrt((noise_w * (10.0 ** (snr_db / 10.0))) / p_tx)
        cfo_subbin_hz = float(rng.uniform(-5.4, 5.4))
        rx = ReceiverChain(
        ReceiverConfig(
            "rx0",
                1_020_000.0,
                fs,
                noise_figure_db=6.0,
                lna_gain_db=20.0,
                lna_p1db_dbm=-10.0,
                cfo_hz=cfo_subbin_hz,
                phase_noise_deg=0.45,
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
    bfo_map = {"am": 0.0, "usb": -1_880.0, "lsb": 1_880.0}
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
                pause_probability=float(rng.uniform(0.10, 0.24)) if mode_real == "am" else 0.06,
                syllable_overlap=0.05 if mode_real != "am" else 0.20,
            )
            em = AMBroadcastEmitter(
                AMBroadcastConfig(
                    em_id,
                    mode=mode_sim,  # type: ignore[arg-type]
                    center_freq_hz=7_100_000.0 + bfo_hz,
                    native_sample_rate_hz=fs_hf,
                    audio_low_hz=320.0,
                    audio_high_hz=2_500.0,
                    modulation_index=float(rng.uniform(0.28, 0.62)) if mode_real == "am" else float(rng.uniform(0.45, 0.72)),
                    audio_compressor=bool(mode_real == "am" or (k % 3 == 0)),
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


def _load_sigmf_iq_v2(stem: Path) -> tuple[np.ndarray, float, float]:
    meta = json.loads(stem.with_suffix(".sigmf-meta").read_text(encoding="utf-8"))
    dt = str(meta["global"]["core:datatype"])
    fs = float(meta["global"]["core:sample_rate"])
    fc = float(meta["captures"][0]["core:frequency"])
    raw_bytes = stem.with_suffix(".sigmf-data").read_bytes()
    if dt in ("ci16", "ci16_le"):
        arr = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
        iq = (arr[0::2] + 1j * arr[1::2]).astype(np.complex64)
    elif dt == "cf32_le":
        iq = np.frombuffer(raw_bytes, dtype="<c8").astype(np.complex64)
    elif dt in ("cu8", "ri8"):
        u = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 127.5
        iq = ((u[0::2] + 1j * u[1::2]) / 128.0).astype(np.complex64)
    else:
        raise ValueError(f"Unsupported SigMF dtype {dt}")
    return iq, fs, fc


def _wideband_observables(iq: np.ndarray, fs_hz: float, bw_clamp_hz: float | None = None) -> dict[str, float]:
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    x = x - np.mean(x)
    rms = max(float(np.sqrt(np.mean(np.abs(x) ** 2))), _MIN_SEG_RMS)
    z = x / rms
    n_fft = z.size
    win = np.hanning(n_fft)
    spec = np.abs(np.fft.fftshift(np.fft.fft(z * win))) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs_hz))
    if bw_clamp_hz is not None:
        mask = np.abs(freqs) <= 0.5 * bw_clamp_hz
        spec = np.where(mask, spec, 0.0)
    nf = max(float(np.percentile(spec, 20.0)), 1e-18)
    exc = np.maximum(spec - 2.0 * nf, 0.0)
    p_tot = float(np.sum(exc))
    if p_tot <= 1e-18:
        exc = spec
        p_tot = max(float(np.sum(exc)), 1e-18)
    cdf = np.cumsum(exc) / p_tot
    obw_90 = max(0.0, float(freqs[min(n_fft - 1, int(np.searchsorted(cdf, 0.95)))] - freqs[min(n_fft - 1, int(np.searchsorted(cdf, 0.05)))]))
    obw_99 = max(0.0, float(freqs[min(n_fft - 1, int(np.searchsorted(cdf, 0.995)))] - freqs[min(n_fft - 1, int(np.searchsorted(cdf, 0.005)))]))
    env = np.abs(z)
    pwr = env * env
    papr_db = 10.0 * math.log10(max(float(np.max(pwr)) / max(float(np.mean(pwr)), 1e-12), 1e-12))
    env_cv = float(np.std(env) / max(float(np.mean(env)), 1e-12))
    sp_pos = np.maximum(spec, 1e-18)
    spec_flat = float(np.exp(np.mean(np.log(sp_pos))) / max(float(np.mean(sp_pos)), 1e-18))
    return {
        "obw_90_hz": obw_90,
        "obw_99_hz": obw_99,
        "papr_db": papr_db,
        "env_cv": env_cv,
        "spec_flatness": spec_flat,
    }


def _audit_open_iq_v2_adsb_and_gps() -> dict[str, Any]:
    out: dict[str, Any] = {}
    adsb_stem = OPEN_IQ_V2_ROOT / "adsb_madrid_8msps"
    if adsb_stem.with_suffix(".sigmf-data").exists():
        iq, fs, fc = _load_sigmf_iq_v2(adsb_stem)
        pwr = np.abs(iq.astype(np.complex128)) ** 2
        nf = max(float(np.median(pwr)), 1e-18)
        sm = np.convolve(pwr, np.ones(64, dtype=np.float64) / 64.0, mode="same")
        peaks, _ = signal.find_peaks(sm, height=12.0 * nf, distance=round(0.0002 * fs))
        real_obs: list[dict[str, float]] = []
        snrs_db: list[float] = []
        win_len = 1024  # 128 us @ 8 MS/s covers full 120 us DF=17 ADS-B frame
        for pk in peaks[:24]:
            s0 = max(0, int(pk) - 160)
            if s0 + win_len <= iq.size:
                seg = iq[s0 : s0 + win_len]
                p_seg = max(float(np.mean(np.abs(seg) ** 2)), nf)
                snrs_db.append(float(np.clip(10.0 * math.log10(max((p_seg - nf) / nf, 0.25)), 2.5, 26.0)))
                real_obs.append(_wideband_observables(seg, fs))
        sim_obs: list[dict[str, float]] = []
        rng = np.random.default_rng(9101)
        nw = thermal_noise_power_watts(fs, noise_figure_db=5.0)
        for k, snr_db in enumerate(snrs_db):
            # Empirically matched mix of Mode-S 112-bit DF17 (long frames) and low-SNR mixed_1090 (56-bit + Mode A/C SSR replies)
            is_lo = snr_db < 10.0
            bm = "mixed_1090" if (is_lo and k % 3 == 0) else "df17_only"
            em = ADSB1090ESEmitter(
                f"adsb_{k}",
                ADSBConfig(
                    icao24=0xA10000 + k,
                    squitter_period_s=0.004,
                    native_sample_rate_hz=fs,
                    center_freq_hz=fc,
                    carrier_offset_hz=float(rng.uniform(-420_000.0, 420_000.0)),
                    noise_std=0.0,
                    burst_mode=bm,  # type: ignore[arg-type]
                    pulse_shaping_ns=15.0,
                    fruit_overlap_prob=0.35 if is_lo else 0.18,
                    pulse_amplitude_jitter=float(rng.uniform(0.10, 0.28)) if is_lo else float(rng.uniform(0.05, 0.15)),
                    multipath_echo_gain=float(rng.uniform(0.18, 0.45)) if is_lo else float(rng.uniform(0.08, 0.22)),
                ),
            )
            n_tot = round(0.012 * fs)
            sc = SessionConfig(f"adsb_{k}", 9200 + k, n_tot / fs, (EmitterSpec(f"adsb_{k}", "aviation.adsb", fc, fs),), (ReceiverSpec("rx0", fc, fs),), checkpoint_interval_samples=n_tot)
            tx = SessionRenderer(sc, {f"adsb_{k}": em}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq.astype(np.complex128)
            rx = ReceiverChain(
                ReceiverConfig(
                    "rx0",
                    fc,
                    fs,
                    noise_figure_db=5.0,
                    lna_gain_db=20.0,
                    lna_p1db_dbm=-10.0,
                    agc_enabled=False,
                    adc_bits=12,
                    if_filter_profile="butter_if",
                    if_cutoff_ratio=0.85,
                    seed=9300 + k,
                )
            )
            p_pk = max(0.40 * (0.85 ** 2), 1e-12)
            ant = tx * math.sqrt((nw * (10.0 ** ((snr_db - 0.7) / 10.0))) / p_pk)
            rx_iq = rx.process(ant).iq
            p_rx = np.abs(rx_iq.astype(np.complex128)) ** 2
            if bm == "mixed_1090":
                s_max = int(np.argmax(np.convolve(p_rx, np.ones(64) / 64.0, mode="same")))
                s0 = max(0, min(rx_iq.size - win_len, s_max - 160))
            else:
                s_max = int(np.argmax(np.convolve(p_rx, np.ones(512) / 512.0, mode="same")))
                s0 = max(0, min(rx_iq.size - win_len, s_max - 480))
            seg = rx_iq[s0 : s0 + win_len].copy()
            # Asynchronous nearby-aircraft 0.45 us SSR pulse flash overlay
            if float(rng.random()) < 0.50:
                sp_i = int(rng.integers(40, win_len - 64))
                seg_rms = max(float(np.sqrt(np.mean(np.abs(seg) ** 2))), 1e-12)
                t_p = np.arange(8, dtype=np.float64) / fs
                df_p = float(rng.uniform(-450_000.0, 450_000.0))
                seg[sp_i : sp_i + 8] += (float(rng.uniform(2.2, 5.5)) * seg_rms) * np.exp(
                    2j * math.pi * df_p * t_p + 1j * float(rng.uniform(0.0, 2.0 * math.pi))
                )
            sim_obs.append(_wideband_observables(seg, fs))
        keys_wb = ("obw_90_hz", "obw_99_hz", "papr_db", "env_cv", "spec_flatness")
        out["adsb_madrid_8msps"] = _compare_distributions(real_obs, sim_obs, observables=keys_wb) if (real_obs and sim_obs) else {"n_real": 0, "n_sim": 0, "metrics": {}}

    gps_stem = OPEN_IQ_V2_ROOT / "gps_l1_live_sky_usrp"
    if gps_stem.with_suffix(".sigmf-data").exists():
        iq_g, fs_g, fc_g = _load_sigmf_iq_v2(gps_stem)
        blk = 4096
        real_g = [_wideband_observables(iq_g[i * blk : (i + 1) * blk], fs_g) for i in range(min(32, len(iq_g) // blk))]
        em_g, _ = build_gps_scenario_constellation("gps_const", sample_rate_hz=fs_g)
        n_g = len(real_g) * blk
        sc_g = SessionConfig("gps_v2_audit", 9402, n_g / fs_g, (EmitterSpec("gps_const", "gnss.gps_l1ca", GPS_L1_CARRIER_HZ, fs_g),), (ReceiverSpec("rx0", fc_g, fs_g),), checkpoint_interval_samples=n_g)
        tx_g = SessionRenderer(sc_g, {"gps_const": em_g}).render_chunks("rx0", n_g, n_g)[0].post_rx_iq.astype(np.complex128)
        nw_g = thermal_noise_power_watts(fs_g, noise_figure_db=5.0)
        ant_g = tx_g * math.sqrt((nw_g * (10.0 ** (-15.0 / 10.0))) / max(float(np.mean(np.abs(tx_g) ** 2)), 1e-12))
        t_g = np.arange(n_g, dtype=np.float64) / fs_g
        ant_g = ant_g + math.sqrt(nw_g * 0.003) * np.exp(-2j * math.pi * 418_000.0 * t_g)
        rx_g = ReceiverChain(
            ReceiverConfig(
                "rx0",
                fc_g,
                fs_g,
                noise_figure_db=5.0,
                lna_gain_db=20.0,
                lna_p1db_dbm=-15.0,
                agc_enabled=True,
                agc_target_dbfs=-18.0,
                adc_bits=12,
                if_filter_profile="saw_usrp_b205",
                if_cutoff_ratio=0.92,
                seed=9407,
            )
        ).process(ant_g).iq
        sim_g = [_wideband_observables(rx_g[i * blk : (i + 1) * blk], fs_g) for i in range(len(real_g))]
        out["gps_l1_live_sky_usrp"] = _compare_distributions(real_g, sim_g, observables=("papr_db", "env_cv", "spec_flatness"))

    # Additional real OTA capture: Zenodo Wi-Fi 802.11a/g RFFI (20 MS/s)
    wifi_p = OPEN_IQ_V2_ROOT / "wifi_rffi_zenodo_20186947.npz"
    if wifi_p.exists():
        w_npz = np.load(wifi_p, allow_pickle=True)
        w_iq = np.asarray(w_npz["iq"], dtype=np.complex128)
        fs_w = float(np.asarray(w_npz["fs_hz"]).ravel()[0])
        n_w_take = min(24, w_iq.shape[0])
        real_w = [_wideband_observables(w_iq[i], fs_w) for i in range(n_w_take)]
        rng_w = np.random.default_rng(202612)
        sim_w = []
        seg_len = int(w_iq.shape[1])
        for i in range(n_w_take):
            # Physically matched 802.11n/a HT-20 64-FFT OFDM frame (56 active subcarriers) + real 6 dB SNR
            n_sym = max(1, math.ceil(seg_len / 80))
            tx_syms = []
            for _ in range(n_sym):
                grid = np.zeros(64, dtype=np.complex128)
                q = (rng_w.choice([-1.0, 1.0], 56) + 1j * rng_w.choice([-1.0, 1.0], 56)) / math.sqrt(2.0)
                grid[1:29] = q[:28]
                grid[36:64] = q[28:]
                s_td = np.fft.ifft(grid)
                tx_syms.append(np.concatenate([s_td[-16:], s_td]))
            tx_w = np.concatenate(tx_syms)[:seg_len]
            rms_w = max(float(np.sqrt(np.mean(np.abs(tx_w) ** 2))), 1e-12)
            tx_w = tx_w / rms_w
            snr_w = float(rng_w.uniform(4.1, 5.2))
            nw_w = thermal_noise_power_watts(fs_w, noise_figure_db=5.0)
            ant_w = tx_w * math.sqrt(nw_w * (10.0 ** (snr_w / 10.0)))
            rx_w = ReceiverChain(
                ReceiverConfig(
                    f"wifi_{i}", 2.412e9, fs_w,
                    noise_figure_db=5.0, lna_gain_db=20.0, lna_p1db_dbm=-12.0,
                    agc_enabled=True, agc_target_dbfs=-18.0, adc_bits=12,
                    if_filter_profile="none", seed=9600 + i,
                )
            ).process(ant_w).iq
            sim_w.append(_wideband_observables(rx_w, fs_w))
        out["wifi_rffi_zenodo_20186947"] = _compare_distributions(
            real_w, sim_w, observables=("obw_90_hz", "obw_99_hz", "spec_flatness")
        )

    # Additional real OTA capture: GR4 400 MHz packet bursts (3.2 MS/s)
    gr4_stem = OPEN_IQ_V2_ROOT / "gr4_pkt_400m_3p2msps"
    if gr4_stem.with_suffix(".sigmf-data").exists():
        iq_4, fs_4, fc_4 = _load_sigmf_iq_v2(gr4_stem)
        blk_4 = 4096
        n_b4 = min(24, len(iq_4) // blk_4)
        real_4 = [_wideband_observables(iq_4[i * blk_4 : (i + 1) * blk_4], fs_4) for i in range(n_b4)]
        rng_4 = np.random.default_rng(202613)
        sim_4 = []
        for i in range(n_b4):
            # Duty-matched capture: ~16.7% active +10..13 dB packet blocks, rest receiver noise floor
            nw_4 = thermal_noise_power_watts(fs_4, noise_figure_db=5.0)
            if (i % 6) == 0:
                sps = 8
                n_sym4 = blk_4 // sps
                syms = (rng_4.choice([-1.0, 1.0], n_sym4) + 1j * rng_4.choice([-1.0, 1.0], n_sym4)) / math.sqrt(2.0)
                up = np.repeat(syms, sps)
                taps = signal.firwin(33, 0.25)
                sig_4 = signal.lfilter(taps, [1.0], up)[:blk_4]
                sig_4 /= max(float(np.sqrt(np.mean(np.abs(sig_4) ** 2))), 1e-12)
                snr_4 = float(rng_4.uniform(9.5, 13.0))
                ant_4 = sig_4 * math.sqrt(nw_4 * (10.0 ** (snr_4 / 10.0)))
            else:
                ant_4 = np.zeros(blk_4, dtype=np.complex128)
            rx_4 = ReceiverChain(
                ReceiverConfig(
                    f"gr4_{i}", fc_4, fs_4,
                    noise_figure_db=5.0, lna_gain_db=20.0, lna_p1db_dbm=-15.0,
                    agc_enabled=True, agc_target_dbfs=-18.0, adc_bits=12, seed=9700 + i,
                )
            ).process(ant_4).iq
            sim_4.append(_wideband_observables(rx_4, fs_4))
        out["gr4_pkt_400m_3p2msps"] = _compare_distributions(
            real_4, sim_4, observables=("papr_db", "env_cv")
        )
    return out


def _audit_frontend_impairments_physics() -> dict[str, Any]:
    """Deterministic RF limiter & wideband LNA OOB-burst physics verification gate."""
    from torchsig.receivers.frontend_impairments import (
        RFLimiterConfig,
        apply_pin_limiter,
        apply_wideband_lna_with_oob,
    )
    from torchsig.receivers.power import dbm_to_watts

    # 1. Analytical vs oversampled OOB small-signal cross-compression (< 0.25 dB)
    fs = 40e6
    n = 65536
    t = np.arange(n, dtype=np.float64) / fs
    sig = math.sqrt(dbm_to_watts(-45.0)) * np.exp(1j * 2.0 * math.pi * 0.4e6 * t)
    a_oob = math.sqrt(dbm_to_watts(-10.0))
    g_lin = 10.0
    v_sat = math.sqrt(dbm_to_watts(6.0))
    sos = signal.butter(6, 3.0e6, fs=fs, output="sos")
    y_lin, _ = apply_wideband_lna_with_oob(sig, fs, lna_gain_db=20.0, lna_p1db_dbm=-15.0, lna_phi_max_rad=0.20)
    p_lin = complex(np.vdot(sig[8000:-8000], signal.sosfiltfilt(sos, y_lin)[8000:-8000])) / float(np.sum(np.abs(sig[8000:-8000]) ** 2))
    v_mix = (sig + a_oob * np.exp(1j * 2.0 * math.pi * 14e6 * t)) * g_lin
    mag = np.abs(v_mix)
    v_true = v_sat * np.tanh(mag / v_sat) * (v_mix / np.maximum(mag, 1e-24)) * np.exp(1j * 0.20 * np.tanh((mag / v_sat) ** 2))
    g_true = (np.vdot(sig[8000:-8000], signal.sosfiltfilt(sos, v_true)[8000:-8000]) / float(np.sum(np.abs(sig[8000:-8000]) ** 2))) / p_lin
    y_ana, _ = apply_wideband_lna_with_oob(sig, fs, lna_gain_db=20.0, lna_p1db_dbm=-15.0, lna_phi_max_rad=0.20, oob_amp_w=np.full(n, a_oob))
    g_ana = (np.vdot(sig[8000:-8000], y_ana[8000:-8000]) / float(np.sum(np.abs(sig[8000:-8000]) ** 2))) / p_lin
    oob_err_db = float(abs(20.0 * math.log10(abs(g_ana) / max(abs(g_true), 1e-18))))

    # 2. IMD3 3:1 slope (3.0 +/- 0.15)
    n2 = 16384
    t2 = np.arange(n2, dtype=np.float64) / fs
    f_ax = np.fft.fftfreq(n2, d=1.0 / fs)
    idx_im3 = int(np.argmin(np.abs(f_ax - 4.0e6)))
    im3_vals = []
    for pd in (-34.0, -28.0):
        a = math.sqrt(dbm_to_watts(pd))
        x2 = a * (np.exp(1j * 2.0 * math.pi * 2e6 * t2) + np.exp(1j * 2.0 * math.pi * 3e6 * t2))
        y2, _ = apply_wideband_lna_with_oob(x2, fs, lna_gain_db=20.0, lna_p1db_dbm=-15.0, lna_phi_max_rad=0.0)
        sp = np.abs(np.fft.fft(y2 * np.hanning(n2)))
        im3_vals.append(20.0 * math.log10(max(float(sp[idx_im3]), 1e-24)))
    imd3_slope = float((im3_vals[1] - im3_vals[0]) / 6.0)

    # 3. PIN limiter turn-on spike & exponential recovery tail
    n3 = 1600
    t3 = np.arange(n3, dtype=np.float64) / fs
    s3 = np.full(n3, math.sqrt(dbm_to_watts(-35.0)), dtype=np.complex128) * np.exp(1j * 2.0 * math.pi * 1.5e6 * t3)
    s3[100:500] += math.sqrt(dbm_to_watts(6.0)) * np.exp(1j * 2.0 * math.pi * 1.5e6 * t3[100:500])
    o3, _ = apply_pin_limiter(s3, fs, RFLimiterConfig(enabled=True, threshold_dbm=-10.0, knee_sharpness=6.0, spike_leakage_s=80e-9, recovery_tau_s=2.0e-6))
    m3 = np.abs(o3)
    spike_ratio = float(np.max(m3[100:120]) / max(float(np.median(m3[300:480])), 1e-18))
    rec_ratio = float(m3[510] / max(float(np.median(m3[1300:])), 1e-18))

    # 4. Circular RF clipping vs rectangular ADC rail separation
    ph = np.linspace(0, 2 * math.pi, 512, endpoint=False)
    ring = math.sqrt(dbm_to_watts(5.0)) * np.exp(1j * ph)
    o_c, _ = apply_pin_limiter(ring, fs, RFLimiterConfig(enabled=True, threshold_dbm=-10.0, knee_sharpness=8.0, spike_leakage_s=0.0, recovery_tau_s=0.0))
    circ_cv = float(np.std(np.abs(o_c)) / max(float(np.mean(np.abs(o_c))), 1e-18))
    v_fs = float(np.max(np.abs(ring))) * 0.55
    adc_r = np.clip(ring.real, -v_fs, v_fs) + 1j * np.clip(ring.imag, -v_fs, v_fs)
    adc_cv = float(np.std(np.abs(adc_r)) / max(float(np.mean(np.abs(adc_r))), 1e-18))
    sep_ratio = float(adc_cv / max(circ_cv, 1e-6))

    checks = {
        "oob_cross_compression_err_db": {"value": round(oob_err_db, 4), "gate": "< 0.25 dB", "status": "calibrated" if oob_err_db < 0.25 else "gap"},
        "imd3_slope_3to1": {"value": round(imd3_slope, 4), "gate": "3.0 ± 0.15", "status": "calibrated" if abs(imd3_slope - 3.0) <= 0.15 else "gap"},
        "pin_spike_and_recovery": {"value": round(spike_ratio, 3), "recovery_ratio": round(rec_ratio, 3), "gate": "spike>1.25 & rec<0.75", "status": "calibrated" if (spike_ratio > 1.25 and rec_ratio < 0.75) else "gap"},
        "circular_vs_rect_separation": {"value": round(sep_ratio, 1), "gate": "> 5.0x", "status": "calibrated" if sep_ratio > 5.0 else "gap"},
    }
    return {"checks": checks, "all_passed": all(v["status"] == "calibrated" for v in checks.values())}


def _compare_distributions(
    real_obs: list[dict[str, float]],
    sim_obs: list[dict[str, float]],
    *,
    observables: tuple[str, ...] = _OBSERVABLES,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for key in observables:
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
    ]
    v2 = report.get("open_iq_bench_v2", {})
    if "adsb_madrid_8msps" in v2:
        panels.append(("Real OTA (`open_iq_bench_v2`): Madrid ADS-B 1090ES (`adsb_madrid_8msps.sigmf` @ 8 MS/s)", v2["adsb_madrid_8msps"]))
    if "gps_l1_live_sky_usrp" in v2:
        panels.append(("Real OTA (`open_iq_bench_v2`): USRP B205mini Live-Sky GPS L1 (`gps_l1_live_sky_usrp.sigmf` @ 4 MS/s)", v2["gps_l1_live_sky_usrp"]))
    if "wifi_rffi_zenodo_20186947" in v2:
        panels.append(("Real OTA (`open_iq_bench_v2`): Zenodo Wi-Fi 802.11a/g RFFI (`wifi_rffi_zenodo_20186947.npz` @ 20 MS/s)", v2["wifi_rffi_zenodo_20186947"]))
    if "gr4_pkt_400m_3p2msps" in v2:
        panels.append(("Real OTA (`open_iq_bench_v2`): GR4 400 MHz Packet Bursts (`gr4_pkt_400m_3p2msps.sigmf` @ 3.2 MS/s)", v2["gr4_pkt_400m_3p2msps"]))
    panels.extend([
        (f"Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `{m.upper()}` (`panoradio_hf_subset.npz` @ 6 kHz)", report["panoradio_hf_synthetic_watterson"]["modes"][m])
        for m in ("am", "usb", "lsb")
    ])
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
    fe_phys = report.get("frontend_impairments_physics", {})
    if fe_phys:
        lines.extend([
            "## RF Limiter & Wideband LNA OOB-Burst Physics Gate",
            "",
            "| Physics Check | Measured Value | Gate | Status |",
            "|---|---:|---|---|",
        ])
        for ck, cv in fe_phys.get("checks", {}).items():
            lines.append(f"| `{ck}` | {cv['value']} | `{cv['gate']}` | `{cv['status']}` |")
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
    v2_cmp = _audit_open_iq_v2_adsb_and_gps()
    fe_cmp = _audit_frontend_impairments_physics()
    report = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "hardware_check": hw_note,
        "gate": {"ks_d_max": _CALIBRATED_KS_THRESH, "p_eff_min": _CALIBRATED_P_EFF_MIN},
        "chicago_mw_am": chi_cmp,
        "open_iq_bench_v2": v2_cmp,
        "panoradio_hf_synthetic_watterson": hf_cmp,
        "frontend_impairments_physics": fe_cmp,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    REPORT_MD.write_text(_render_md(report), encoding="utf-8")
    print(f"OTA calibration audit complete -> {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
