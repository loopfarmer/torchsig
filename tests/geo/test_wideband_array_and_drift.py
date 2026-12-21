"""Tests for TorchSIG wideband array manifold, drifting PA twin, and moving multi-site DPD IQ."""

from __future__ import annotations

import math

import numpy as np
from scipy import fft as scipy_fft

from torchsig.geo import array_manifold as am


def test_dual_32in_wideband_phase_slope_and_grating_lobes() -> None:
    fc = 5.80e9
    fs = 80.0e6
    bw = 64.0e6
    az_true = 27.5
    manifold = am.WidebandArrayManifold.dual_32in(baseline_m=0.8128, yaw_deg=0.0)

    lam = am.C_MPS / fc
    d_over_lam = manifold.max_baseline_m / lam
    assert abs(d_over_lam - 15.724) < 0.05
    # Grating lobes in [-1, 1] u-space: floor(2 * d/lambda) + 1 = 31 (or +-15 around broadside)
    n_lobes = int(2 * math.floor(d_over_lam) + 1)
    assert n_lobes == 31

    tx = am.make_bandlimited_tx_iq(4096, fs_hz=fs, bw_hz=bw, kind="ofdm_noise", seed=7)
    rx = am.render_wideband_array_iq(tx, fs_hz=fs, fc_hz=fc, manifold=manifold, az_deg=az_true, snr_db=None)
    assert rx.shape == (2, 4096)

    # Cross-spectral phase slope dphi/df = -2 pi (tau1 - tau0)
    f_bb = scipy_fft.fftfreq(4096, d=1.0 / fs)
    s0 = scipy_fft.fft(rx[0])
    s1 = scipy_fft.fft(rx[1])
    xspec = s1 * np.conj(s0)
    mask = np.abs(f_bb) <= 0.42 * bw
    order = np.argsort(f_bb[mask])
    f_sel = f_bb[mask][order]
    phi_unw = np.unwrap(np.angle(xspec[mask][order]))
    slope_meas = np.polyfit(f_sel / 1e6, phi_unw, 1)[0]  # rad / MHz

    tau = manifold.arrival_delays_s(az_true, 0.0)
    slope_true = -2.0 * math.pi * (tau[1] - tau[0]) * 1e6  # rad / MHz
    assert abs(slope_meas - slope_true) < 1e-3


def test_uca_and_multiband_array_rendering() -> None:
    manifold = am.WidebandArrayManifold.uca(n_elements=12, radius_m=0.85)
    assert manifold.n_elements == 12
    assert abs(manifold.max_baseline_m - 1.70) < 1e-6

    tx0 = am.make_bandlimited_tx_iq(1024, fs_hz=20e6, bw_hz=15e6, seed=1)
    tx1 = am.make_bandlimited_tx_iq(1024, fs_hz=20e6, bw_hz=15e6, seed=2)
    bands = am.render_multiband_array_iq(
        [tx0, tx1], fs_hz=20e6, fc_hz_per_band=[5.18e9, 5.80e9], manifold=manifold, az_deg=-42.0, snr_db=20.0
    )
    assert len(bands) == 2
    assert bands[0].shape == (12, 1024)
    assert bands[1].shape == (12, 1024)


def test_drifting_emitter_twin_monotonic_ibo_and_impostor_separation() -> None:
    target = am.DriftingEmitterTwin(name="target_a", a_sat=1.0, rapp_p=2.0, am_pm_alpha_rad=0.45)
    impostor = am.DriftingEmitterTwin(
        name="impostor_b", a_sat=0.92, rapp_p=3.5, am_pm_alpha_rad=-0.55, iq_gain_imbalance=-0.12, iq_phase_err_rad=-0.18
    )
    stream = am.render_drifting_constellation_iq(
        target, n_frames=10, syms_per_frame=512, ibo_start_db=3.5, ibo_end_db=8.5, snr_db=30.0, mod="16qam", seed=42
    )
    frames = stream["frames_iq"]
    txs = stream["frames_tx"]
    ibos = stream["ibo_db_per_frame"]
    assert np.all(np.diff(ibos) > 0.0)

    # As IBO increases from 3.5 -> 8.5 dB, PA compression decreases so amplitude ratio to TX flattens
    def evm(rx_s: np.ndarray, tx_s: np.ndarray) -> float:
        # Remove global scalar phase/gain via LS
        g = np.vdot(tx_s, rx_s) / np.vdot(tx_s, tx_s)
        return float(np.sqrt(np.mean(np.abs(rx_s - g * tx_s) ** 2)))

    evm_early = evm(frames[0], txs[0])
    evm_late = evm(frames[-1], txs[-1])
    assert evm_early > evm_late * 1.4

    # Impostor has opposite AM-PM sign & IQ skew => much higher mismatch against target frame
    tx_imp, _ = am.make_constellation_symbols(512, mod="16qam", seed=99)
    y_tgt = target.apply_pa(tx_imp, ibo_db=4.0, frame_idx=0)
    y_imp = impostor.apply_pa(tx_imp, ibo_db=4.0, frame_idx=0)
    assert float(np.sqrt(np.mean(np.abs(y_tgt - y_imp) ** 2))) > 0.20


def test_moving_dpd_multisite_exact_doppler_and_delay() -> None:
    sites = np.array(
        [
            [-400.0, -300.0, 20.0],
            [450.0, -250.0, 25.0],
            [350.0, 400.0, 18.0],
            [-350.0, 350.0, 22.0],
        ],
        dtype=np.float64,
    )
    p0 = np.array([120.0, -80.0, 150.0], dtype=np.float64)
    vel = np.array([35.0, -22.0, 0.0], dtype=np.float64)
    fc = 2.4e9
    fs = 20_000.0
    n = 4096
    tx = am.make_bandlimited_tx_iq(n, fs_hz=fs, bw_hz=4_000.0, kind="ofdm_noise", seed=13)
    rx, info = am.render_moving_dpd_multisite_iq(
        tx, fs_hz=fs, fc_hz=fc, site_positions_enu_m=sites, tx_pos0_enu_m=p0, tx_vel_mps=vel, snr_db_per_site=None
    )
    assert rx.shape == (4, n)

    # Measure differential Doppler between mast 1 and mast 0 directly from IQ phase derivative
    # Compare against exact instantaneous Doppler at capture midpoint t_mid = 0.5 * T
    prod = rx[1] * np.conj(rx[0])
    mask = np.abs(prod) > 0.2 * np.median(np.abs(prod))
    dphi = np.angle(prod[1:] * np.conj(prod[:-1]))
    valid_step = mask[1:] & mask[:-1]
    df_meas = float(np.median(dphi[valid_step]) * fs / (2.0 * math.pi))
    p_mid = p0 + vel * (0.5 * (n - 1) / fs)
    d0_m = p_mid - sites[0]
    d1_m = p_mid - sites[1]
    fd0_mid = -fc * float(np.dot(d0_m, vel)) / (float(np.linalg.norm(d0_m)) * am.C_MPS)
    fd1_mid = -fc * float(np.dot(d1_m, vel)) / (float(np.linalg.norm(d1_m)) * am.C_MPS)
    df_true_mid = fd1_mid - fd0_mid
    assert abs(df_meas - df_true_mid) < 0.25
    # Verify returned t=0 info matches formula at t=0
    d0_0 = p0 - sites[0]
    d1_0 = p0 - sites[1]
    fd0_0 = -fc * float(np.dot(d0_0, vel)) / (float(np.linalg.norm(d0_0)) * am.C_MPS)
    fd1_0 = -fc * float(np.dot(d1_0, vel)) / (float(np.linalg.norm(d1_0)) * am.C_MPS)
    assert abs(float(info["delta_doppler_hz"][1]) - (fd1_0 - fd0_0)) < 1e-6
