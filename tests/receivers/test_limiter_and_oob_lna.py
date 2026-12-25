"""Physics & backwards-compatibility tests for RF limiter nonlinearity & wideband LNA OOB saturation."""

# ruff: noqa: INP001 - the directory has no __init__.py, like its other test

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sp_signal

from torchsig.receivers import (
    OOBBurstSpec,
    ReceiverChain,
    ReceiverConfig,
    RFLimiterConfig,
)
from torchsig.receivers.frontend_impairments import (
    apply_pin_limiter,
    apply_wideband_lna_with_oob,
    synthesize_oob_envelope,
)
from torchsig.receivers.power import dbm_to_watts


def test_receiver_chain_disabled_backward_compat() -> None:
    rng = np.random.default_rng(123)
    n = 4096
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5 * dbm_to_watts(-50.0))

    cfg_base = ReceiverConfig(receiver_id="rx0", center_freq_hz=915e6, sample_rate_hz=2e6, seed=7)
    cfg_explicit = ReceiverConfig(
        receiver_id="rx0",
        center_freq_hz=915e6,
        sample_rate_hz=2e6,
        limiter_config=RFLimiterConfig(enabled=False),
        oob_bursts=(),
        seed=7,
    )
    o1 = ReceiverChain(cfg_base).process(iq)
    o2 = ReceiverChain(cfg_explicit).process(iq)
    np.testing.assert_array_equal(o1.iq, o2.iq)
    assert o1.clipped_fraction == o2.clipped_fraction
    assert o1.frontend_telemetry["lna_compression_db_max"] >= 0.0


def test_oob_small_signal_cross_compression_matches_oversampled_truth() -> None:
    """Analytical G_ss(A) must match actual oversampled OOB mixing + LPF within < 0.15 dB & < 1 deg."""
    fs_wb = 40e6
    n = 65536
    t = np.arange(n, dtype=np.float64) / fs_wb
    f_oob = 14e6  # 0.35 * fs_wb (well outside narrow in-band signal)
    a_sig = math.sqrt(dbm_to_watts(-45.0))
    sig_ib = a_sig * np.exp(1j * 2.0 * math.pi * 0.4e6 * t)

    lna_gain_db = 20.0
    lna_p1db_dbm = -15.0
    lna_phi_max = 0.20
    g_lin = 10.0 ** (lna_gain_db / 20.0)
    # tanh(x) / x = 10^(-1/20) at x = 0.612465, so this v_sat puts exactly 1 dB of compression at the rated input level
    v_sat = math.sqrt(dbm_to_watts(lna_p1db_dbm + lna_gain_db)) / 0.612465

    sos = sp_signal.butter(6, 3.0e6, fs=fs_wb, output="sos")
    # Measure linear baseline (no OOB)
    y_lin_ref, _ = apply_wideband_lna_with_oob(
        sig_ib, fs_wb, lna_gain_db=lna_gain_db, lna_p1db_dbm=lna_p1db_dbm, lna_phi_max_rad=lna_phi_max
    )
    y_lin_ib = sp_signal.sosfiltfilt(sos, y_lin_ref)[8000:-8000]
    p_lin = complex(np.vdot(sig_ib[8000:-8000], y_lin_ib)) / float(np.sum(np.abs(sig_ib[8000:-8000]) ** 2))

    for p_oob_dbm in (-20.0, -14.0, -10.0, -6.0):
        a_oob = math.sqrt(dbm_to_watts(p_oob_dbm))
        oob_tone = a_oob * np.exp(1j * 2.0 * math.pi * f_oob * t)
        # Truth: mix real OOB tone into wideband tanh LNA, then filter back to in-band
        v_mix = (sig_ib + oob_tone) * g_lin
        mag = np.abs(v_mix)
        v_out_true = v_sat * np.tanh(mag / v_sat) * (v_mix / np.maximum(mag, 1e-24)) * np.exp(
            1j * lna_phi_max * np.tanh((mag / v_sat) ** 2)
        )
        y_true_ib = sp_signal.sosfiltfilt(sos, v_out_true)[8000:-8000]
        g_true = (np.vdot(sig_ib[8000:-8000], y_true_ib) / float(np.sum(np.abs(sig_ib[8000:-8000]) ** 2))) / p_lin

        # Analytical small-signal cross-compression (no OOB carrier needed in digital IBW!)
        oob_env = np.full(n, a_oob, dtype=np.float64)
        y_ana, tel = apply_wideband_lna_with_oob(
            sig_ib,
            fs_wb,
            lna_gain_db=lna_gain_db,
            lna_p1db_dbm=lna_p1db_dbm,
            lna_phi_max_rad=lna_phi_max,
            oob_amp_w=oob_env,
        )
        g_ana = (np.vdot(sig_ib[8000:-8000], y_ana[8000:-8000]) / float(np.sum(np.abs(sig_ib[8000:-8000]) ** 2))) / p_lin

        err_db = abs(20.0 * math.log10(abs(g_ana) / max(abs(g_true), 1e-18)))
        err_deg = abs(math.degrees(np.angle(g_ana / g_true)))
        assert err_db < 0.15, f"OOB {p_oob_dbm} dBm mag err {err_db:.3f} dB"
        assert err_deg < 1.0, f"OOB {p_oob_dbm} dBm phase err {err_deg:.3f} deg"
        assert tel["oob_desense_db_max"] > 0.2


def test_pin_limiter_spike_recovery_and_circular_ceiling() -> None:
    fs = 40e6
    n = 1600
    t = np.arange(n, dtype=np.float64) / fs
    # High-power pulse from 100..500 samples (+10 dBm hitting -10 dBm PIN limiter)
    sig = np.full(n, math.sqrt(dbm_to_watts(-35.0)), dtype=np.complex128) * np.exp(1j * 2.0 * np.pi * 1.5e6 * t)
    sig[100:500] += math.sqrt(dbm_to_watts(6.0)) * np.exp(1j * 2.0 * np.pi * 1.5e6 * t[100:500])

    cfg = RFLimiterConfig(
        enabled=True,
        threshold_dbm=-10.0,
        knee_sharpness=6.0,
        am_pm_rad=0.30,
        spike_leakage_s=80e-9,
        recovery_tau_s=2.0e-6,
        insertion_loss_db=0.5,
    )
    out, tel = apply_pin_limiter(sig, fs, cfg)
    mag_out = np.abs(out)
    # 1. Leading edge spike bleeds higher than steady-state clamped plateau
    spike_peak = float(np.max(mag_out[100:120]))
    plateau_med = float(np.median(mag_out[300:480]))
    assert spike_peak > 1.25 * plateau_med, f"Expected PIN spike bleed: {spike_peak:.4e} vs {plateau_med:.4e}"
    # 2. Recovery tail immediately after pulse (sample 505) stays compressed relative to clean baseline (sample 1500)
    assert float(mag_out[510]) < 0.75 * float(np.median(mag_out[1300:]))
    # 3. Telemetry reports active limiting, spike bleed & AM-PM
    assert tel["limiter_active_fraction"] > 0.10
    assert tel["limiter_compression_db_max"] > 10.0
    assert tel["limiter_spike_bleed_samples"] > 0
    assert tel["limiter_am_pm_deg_max"] > 10.0

    # 4. Circular phase invariance (equal |I|/|Q| rotation stays circular, unlike rectangular ADC clipping)
    ph = np.linspace(0, 2 * math.pi, 512, endpoint=False)
    ring = math.sqrt(dbm_to_watts(5.0)) * np.exp(1j * ph)
    out_ring, _ = apply_pin_limiter(ring, fs, RFLimiterConfig(enabled=True, threshold_dbm=-10.0, knee_sharpness=8.0, spike_leakage_s=0.0, recovery_tau_s=0.0))
    mags = np.abs(out_ring)
    assert float(np.std(mags) / np.mean(mags)) < 1e-3


def test_lna_imd3_three_to_one_slope() -> None:
    fs = 40e6
    n = 16384
    t = np.arange(n, dtype=np.float64) / fs
    f1, f2 = 2.0e6, 3.0e6  # IMD3 lands at 1.0 MHz and 4.0 MHz
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    idx_f1 = int(np.argmin(np.abs(freqs - f1)))
    idx_im3 = int(np.argmin(np.abs(freqs - (2.0 * f2 - f1))))

    p_list = [-34.0, -31.0, -28.0]
    fund_db, im3_db = [], []
    for p_dbm in p_list:
        a = math.sqrt(dbm_to_watts(p_dbm))
        x = a * (np.exp(1j * 2.0 * np.pi * f1 * t) + np.exp(1j * 2.0 * np.pi * f2 * t))
        y, _ = apply_wideband_lna_with_oob(x, fs, lna_gain_db=20.0, lna_p1db_dbm=-15.0, lna_phi_max_rad=0.0)
        sp = np.abs(np.fft.fft(y * np.hanning(n)))
        fund_db.append(20.0 * math.log10(max(float(sp[idx_f1]), 1e-24)))
        im3_db.append(20.0 * math.log10(max(float(sp[idx_im3]), 1e-24)))

    slope_fund = (fund_db[-1] - fund_db[0]) / (p_list[-1] - p_list[0])
    slope_im3 = (im3_db[-1] - im3_db[0]) / (p_list[-1] - p_list[0])
    assert abs(slope_fund - 1.0) < 0.05
    assert abs(slope_im3 - 3.0) < 0.12, f"Expected IMD3 3:1 slope, got {slope_im3:.3f}"


def test_receiver_chain_oob_burst_dual_channel_asymmetry() -> None:
    fs = 10e6
    n = 16384
    t = np.arange(n, dtype=np.float64) / fs
    iq = math.sqrt(dbm_to_watts(-55.0)) * np.exp(1j * 2.0 * np.pi * 0.3e6 * t)
    burst = OOBBurstSpec(
        burst_id="synth_radar_oob",
        start_s=0.4e-3,
        duration_s=0.5e-3,
        power_dbm=-16.0,
        freq_offset_hz=85e6,
        modulation="radar_pulse",
        per_channel_gain_delta_db=6.0,
    )
    o0 = ReceiverChain(
        ReceiverConfig(
            receiver_id="mast_ch0", center_freq_hz=915e6, sample_rate_hz=fs,
            lna_p1db_dbm=-15.0, lna_phi_max_rad=0.25, agc_enabled=False,
            limiter_config=RFLimiterConfig(enabled=False),
            oob_bursts=(burst,), oob_channel_index=0, seed=11,
        )
    ).process(iq)
    o1 = ReceiverChain(
        ReceiverConfig(
            receiver_id="mast_ch1", center_freq_hz=915e6, sample_rate_hz=fs,
            lna_p1db_dbm=-15.0, lna_phi_max_rad=0.25, agc_enabled=False,
            limiter_config=RFLimiterConfig(enabled=False),
            oob_bursts=(burst,), oob_channel_index=1, seed=11,
        )
    ).process(iq)
    assert o1.frontend_telemetry["oob_desense_db_max"] > o0.frontend_telemetry["oob_desense_db_max"] + 1.5
    assert o1.frontend_telemetry["lna_am_pm_deg_max"] > o0.frontend_telemetry["lna_am_pm_deg_max"]

    # Also verify PIN limiter actively clamps a strong +2 dBm burst
    burst_strong = OOBBurstSpec(
        burst_id="synth_radar_strong",
        start_s=0.4e-3, duration_s=0.5e-3, power_dbm=2.0, freq_offset_hz=85e6,
    )
    o_lim = ReceiverChain(
        ReceiverConfig(
            receiver_id="mast_ch0", center_freq_hz=915e6, sample_rate_hz=fs,
            lna_p1db_dbm=-15.0, lna_phi_max_rad=0.25, agc_enabled=False,
            limiter_config=RFLimiterConfig(enabled=True, threshold_dbm=-10.0, spike_leakage_s=60e-9, recovery_tau_s=1e-6),
            oob_bursts=(burst_strong,), oob_channel_index=0, seed=11,
        )
    ).process(iq)
    assert o_lim.frontend_telemetry["limiter_active_fraction"] > 0.25
    env0, mask0 = synthesize_oob_envelope(n, fs, (burst_strong,), channel_index=0, seed=11)
    assert float(np.mean(mask0)) > 0.25
    assert float(np.max(env0)) > 0.0
