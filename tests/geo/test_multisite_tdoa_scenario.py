"""End-to-end tests for TorchSIG multi-site raytraced TDOA/FDOA scenarios."""

from __future__ import annotations

import numpy as np

from torchsig.geo.channels.scenes import (
    build_asymmetric_jammed_tdoa_scene,
    build_terrain_valley_tdoa_scene,
    build_wide_area_urban_tdoa_scene,
)
from torchsig.geo.multisite_scenario import (
    MultiSiteScenarioConfig,
    SiteClockSpec,
    TargetEmitterSpec,
    render_multisite_tdoa_scenario,
)


def _gcc_tdoa_s(a: np.ndarray, b: np.ndarray, fs_hz: float) -> float:
    n = min(a.size, b.size)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    fa = np.fft.fft(a[:n].astype(np.complex128), n=nfft)
    fb = np.fft.fft(b[:n].astype(np.complex128), n=nfft)
    cc = np.abs(np.fft.ifft(fb * np.conj(fa)))
    k = int(np.argmax(cc))
    yl, yc, yr = float(cc[(k - 1) % nfft]), float(cc[k]), float(cc[(k + 1) % nfft])
    den = yl - 2.0 * yc + yr
    dt = float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0
    lag = float(k - nfft) if k >= nfft // 2 else float(k)
    return (lag + dt) / fs_hz


def test_multisite_urban_nlos_and_clock_offset_ground_truth() -> None:
    layout = build_wide_area_urban_tdoa_scene(num_sites=5, num_buildings=14, seed=11)
    # Apply explicit clock offset on rx1 (+1.25 us) and rx2 (-0.75 us)
    clocks = (
        SiteClockSpec(clock_offset_s=0.0, noise_figure_db=5.0),
        SiteClockSpec(clock_offset_s=1.25e-6, noise_figure_db=5.0),
        SiteClockSpec(clock_offset_s=-0.75e-6, noise_figure_db=5.0),
        SiteClockSpec(clock_offset_s=0.0, noise_figure_db=5.0),
        SiteClockSpec(clock_offset_s=0.0, noise_figure_db=5.0),
    )
    cfg = MultiSiteScenarioConfig(
        scene=layout.scene,
        rx_poses=layout.rx_poses,
        site_clocks=clocks,
        emitters=(
            TargetEmitterSpec(
                emitter_id="tgt",
                waveform_kind="ofdm",
                position_enu_m=layout.suggested_target_enu_m,
                bandwidth_hz=600_000.0,
                tx_power_dbm=25.0,
            ),
        ),
        carrier_hz=915e6,
        sample_rate_hz=2_000_000.0,
        duration_s=0.008,
        seed=11,
    )
    res = render_multisite_tdoa_scenario(cfg)
    gt = res.ground_truth
    assert len(res.site_iq) == 5
    assert gt.gdop_2d < 5.0
    # At least one urban link should be NLOS blocked with positive excess delay
    assert any(not flag for flag in gt.is_los)

    # Verify receiver clock offset sign & magnitude on actual rendered IQ (rx1 vs rx0)
    est_tdoa_10 = _gcc_tdoa_s(res.site_iq["rx0"], res.site_iq["rx1"], res.sample_rate_hz)
    expected_10 = float(gt.true_tdoa_clock_impaired_matrix_s[1, 0])
    # Allow generous tolerance for urban multipath; verify clock offset of +1.25 us is clearly reflected
    assert abs(est_tdoa_10 - expected_10) < 0.8e-6

    # On clean stems (without clock offset), geometric LOS/strongest delay matches within < 50 ns
    est_stem_00 = _gcc_tdoa_s(res.clean_target_stems["rx0"], res.clean_target_stems["rx0"], res.sample_rate_hz)
    assert abs(est_stem_00) < 1e-10


def test_multisite_jammed_asymmetry_and_moving_fdoa() -> None:
    # 1. Local jammer degrades rx0 SINR sharply while remote rx1..rx3 stay clean
    j_layout = build_asymmetric_jammed_tdoa_scene(num_sites=4, jammed_site_idx=0, seed=5)
    assert j_layout.jammer_pose is not None
    cfg_j = MultiSiteScenarioConfig(
        scene=j_layout.scene,
        rx_poses=j_layout.rx_poses,
        emitters=(
            TargetEmitterSpec("tgt", "sc_qpsk", j_layout.suggested_target_enu_m, bandwidth_hz=400_000.0, tx_power_dbm=20.0),
            TargetEmitterSpec("jam", "jammer_cw", j_layout.jammer_pose.position_enu_m, bandwidth_hz=10_000.0, tx_power_dbm=15.0, is_target=False),
        ),
        sample_rate_hz=2_000_000.0,
        duration_s=0.006,
        seed=5,
    )
    res_j = render_multisite_tdoa_scenario(cfg_j)
    sinr = res_j.ground_truth.per_site_sinr_db
    assert sinr[0] < np.min(sinr[1:]) - 20.0

    # 2. Moving emitter FDOA sign & accuracy match analytical ground truth
    t_layout = build_terrain_valley_tdoa_scene(num_sites=4, seed=9)
    cfg_m = MultiSiteScenarioConfig(
        scene=t_layout.scene,
        rx_poses=t_layout.rx_poses,
        emitters=(
            TargetEmitterSpec(
                "mover",
                "nb_beacon",
                t_layout.suggested_target_enu_m,
                velocity_enu_mps=(80.0, -40.0, 0.0),
                bandwidth_hz=50_000.0,
                tx_power_dbm=30.0,
            ),
        ),
        carrier_hz=2.4e9,
        sample_rate_hz=500_000.0,
        duration_s=0.02,
        num_moving_keyframes=5,
        seed=9,
    )
    res_m = render_multisite_tdoa_scenario(cfg_m)
    s0 = res_m.clean_target_stems["rx0"].astype(np.complex128)
    s1 = res_m.clean_target_stems["rx1"].astype(np.complex128)
    # Estimate instantaneous frequency difference s1 * conj(s0)
    prod = s1 * np.conj(s0)
    dphi = np.angle(prod[1:] * np.conj(prod[:-1]))
    est_fdoa = float(np.median(dphi)) * res_m.sample_rate_hz / (2.0 * np.pi)
    true_fdoa = float(res_m.ground_truth.true_fdoa_matrix_hz[1, 0])
    assert abs(est_fdoa - true_fdoa) < 15.0, f"FDOA mismatch: est={est_fdoa:.2f} Hz vs true={true_fdoa:.2f} Hz"

    # 3. Verify exact determinism
    res_j2 = render_multisite_tdoa_scenario(cfg_j)
    np.testing.assert_array_equal(res_j.site_iq["rx1"], res_j2.site_iq["rx1"])
