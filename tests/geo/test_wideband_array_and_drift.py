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


def test_multi_emitter_moving_dpd_superposition_and_impairments() -> None:
    sites = np.array(
        [
            [-400.0, -300.0, 20.0],
            [450.0, -250.0, 25.0],
            [350.0, 400.0, 18.0],
            [-350.0, 350.0, 22.0],
        ],
        dtype=np.float64,
    )
    fc, fs, n = 2.4e9, 25_000.0, 2500
    tx1 = am.make_bandlimited_tx_iq(n, fs_hz=fs, bw_hz=8_000.0, seed=21)
    tx2 = am.make_bandlimited_tx_iq(n, fs_hz=fs, bw_hz=8_000.0, seed=22)
    em1 = am.MovingEmitterSpec("em1", tx1, [120.0, -80.0, 140.0], [28.0, -18.0, 0.0], power_db=0.0)
    em2 = am.MovingEmitterSpec("em2", tx2, [-140.0, 130.0, 140.0], [-20.0, 24.0, 0.0], power_db=-6.0)

    rx1, info1 = am.render_multi_emitter_moving_dpd_iq([em1], fs, fc, sites, snr_db_ref=None)
    rx2, info2 = am.render_multi_emitter_moving_dpd_iq([em2], fs, fc, sites, snr_db_ref=None)
    rx_both, info = am.render_multi_emitter_moving_dpd_iq(
        [em1, em2], fs, fc, sites, snr_db_ref=None, mast_clock_err_s=[0.0, 1e-6, 0.0, 0.0], mast_cfo_hz=[0.0, 15.0, 0.0, 0.0]
    )
    assert rx_both.shape == (4, n)
    # Each single-emitter render is scaled to that emitter's nearest mast, so at mast 0 the ratio is the 6 dB of transmit
    # power plus the Friis ratio of the ranges over the ranges of the nearest masts
    r1, r2 = (np.linalg.norm(np.asarray(em.pos0_enu_m) + 0.05 * np.asarray(em.vel_mps) - sites, axis=1) for em in (em1, em2))
    ref1, ref2 = (float(np.min(np.linalg.norm(np.asarray(em.pos0_enu_m) - sites, axis=1))) for em in (em1, em2))
    ratio_db = 10.0 * math.log10(float(np.mean(np.abs(rx1[0]) ** 2) / np.mean(np.abs(rx2[0]) ** 2)))
    assert abs(ratio_db - 6.0 - 20.0 * math.log10(ref1 * r2[0] / (r1[0] * ref2))) < 0.1
    # Residual on unimpaired mast 0 after removing em1 matches em2 exactly up to tau_ref carrier phase
    diff2 = rx_both[0] - rx1[0]
    dref = float(info1["tau_ref_s"]) - float(info2["tau_ref_s"])
    ph_ref = np.exp(2j * math.pi * fc * dref)
    corr2 = abs(np.vdot(diff2, rx2[0] * ph_ref)) / (float(np.linalg.norm(diff2)) * float(np.linalg.norm(rx2[0])))
    assert corr2 > 0.9999
    assert abs(float(np.mean(np.abs(diff2) ** 2)) / float(np.mean(np.abs(rx2[0]) ** 2)) - (ref1 / ref2) ** 2) < 1e-3
    # Distinct independent Dopplers reported
    assert abs(float(info["emitters"][0]["delta_doppler_hz"][1] - info["emitters"][1]["delta_doppler_hz"][1])) > 100.0
    assert float(info["mast_cfo_hz"][1]) == 15.0
    assert float(info["mast_clock_err_s"][1]) == 1e-6


def test_coax_dispersion_fhss_64qam_and_slow_boil_spoof() -> None:
    d0 = am.CoaxDispersionModel(delay_bias_s=0.0, skin_coeff_s_sqrt_hz=0.0, quad_disp_s_per_ghz2=0.0)
    d1 = am.CoaxDispersionModel(delay_bias_s=0.25e-9, skin_coeff_s_sqrt_hz=1.8e-6, quad_disp_s_per_ghz2=0.12e-9)
    assert float(d1.delay_s(5.8e9)) > float(d1.delay_s(5.0e9))
    assert float(d1.delay_s(5.8e9) - d0.delay_s(5.8e9)) > 0.2e-9

    manifold = am.WidebandArrayManifold.dual_32in(baseline_m=0.8128)
    hops = [5.73e9, 5.77e9, 5.81e9, 5.845e9]
    tx_h = [am.make_bandlimited_tx_iq(1024, fs_hz=20e6, bw_hz=14e6, seed=10 + i) for i in range(4)]
    rx_h = am.render_fhss_hopped_array_iq(tx_h, 20e6, hops, manifold, az_deg=22.0, snr_db=12.0, coax_dispersion=[d0, d1])
    assert len(rx_h) == 4
    assert rx_h[0].shape == (2, 1024)

    syms64, alpha64 = am.make_constellation_symbols(512, mod="64qam", seed=77)
    assert alpha64.size == 64
    assert abs(float(np.mean(np.abs(alpha64) ** 2)) - 1.0) < 1e-6

    tgt = am.DriftingEmitterTwin("tgt", a_sat=1.0, rapp_p=2.0, am_pm_alpha_rad=0.45)
    imp = am.DriftingEmitterTwin("imp", a_sat=0.88, rapp_p=3.8, am_pm_alpha_rad=-0.65, iq_gain_imbalance=-0.16, iq_phase_err_rad=-0.22)
    sb = am.render_slow_boil_spoof_stream(tgt, imp, n_legit_frames=6, n_boil_frames=8, syms_per_frame=320, seed=5)
    assert len(sb["frames_iq"]) == 14
    assert sum(sb["is_spoof"]) == 8
    assert sb["boil_alpha"][0] == 0.0
    assert abs(sb["boil_alpha"][-1] - 1.0) < 1e-6


def test_multipath_multisite_array_nlos_iq() -> None:
    sites = np.array([
        [-400.0, -300.0, 20.0],
        [400.0, -300.0, 25.0],
        [350.0, 400.0, 20.0],
    ], dtype=np.float64)
    p0 = np.array([120.0, 100.0, 180.0], dtype=np.float64)
    vel = np.array([25.0, -15.0, 0.0], dtype=np.float64)
    tx0 = am.make_bandlimited_tx_iq(2048, fs_hz=80e6, bw_hz=64e6, seed=91)
    tx1 = am.make_bandlimited_tx_iq(2048, fs_hz=80e6, bw_hz=64e6, seed=92)
    bounce = am.MultipathTapSpec(excess_delay_s=180.0 / am.C_MPS, rel_amp=0.95, phase_rad=0.4, az_deg=35.0, los_blocked=True)
    bands, info = am.render_multipath_multisite_array_iq(
        tx0, 80e6, 5.80e9, sites, p0, vel, snr_db=20.0, multipath_by_site={2: [bounce]}, extra_bands=[(tx1, 5.18e9)], seed=1
    )
    assert len(bands) == 2
    assert bands[0].shape == (3, 2, 2048)
    assert info["blocked_sites"] == [2]
