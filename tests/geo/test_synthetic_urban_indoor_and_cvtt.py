"""Verification tests for synthetic urban scenes, indoor hallways, Virtual Anchors, GNSS CVTT, and RSSI."""

from __future__ import annotations

import math

import numpy as np
import pytest

from torchsig.geo.channels import (
    INTERACTION_DIFFUSE,
    SYNTHETIC_BROADCAST_TOWERS,
    GeometricRTChannelProvider,
    build_indoor_hallway_scene,
    build_synthetic_urban_scene,
    compute_virtual_anchors,
    extract_scene_reflectors,
)
from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose
from torchsig.geo.gnss_constellation import (
    GPS_L5_NH20,
    N310_SAMPLE_RATE_PROFILES,
    build_gnss_sky_constellation,
    generate_gnss_e5_altboc_waveform,
    generate_gnss_e5b_waveform,
    generate_gnss_l5_waveform,
    simulate_gnss_channel_b_capture,
)
from torchsig.geo.multisite_scenario import (
    LocalOscillatorSpec,
    MultiSiteScenarioConfig,
    TargetEmitterSpec,
    render_channel_sounding_dataset,
    render_dual_channel_cvtt_scenario,
    render_multisite_tdoa_scenario,
)


def test_synthetic_urban_layouts_and_multipath() -> None:
    for mode, expected_n in (
        ("1_roof_scalar", 1),
        ("1_roof_8port_ring", 8),
        ("4_roof_urban", 4),
        ("6_roof_urban", 6),
        ("street_canyon", 4),
    ):
        layout = build_synthetic_urban_scene(layout_mode=mode, district_type="mixed_campus", grid_stride=4)
        assert len(layout.rx_poses) == expected_n
        assert len(layout.scene.planes) >= 25
        assert layout.scene.origin_lla == (0.0, 0.0, 0.0)
    assert len(SYNTHETIC_BROADCAST_TOWERS) == 8

    layout = build_synthetic_urban_scene(layout_mode="1_roof_scalar", district_type="downtown_core", grid_stride=4)
    rt = GeometricRTChannelProvider(max_depth=1, include_diffraction=True, max_paths_per_link=24)
    tx = EndpointPose("drone", layout.suggested_target_enu_m)
    tbl, details = rt.solve_with_details(layout.scene, [tx], layout.rx_poses, carrier_hz=915e6)
    recs = details[(layout.rx_poses[0].entity_id, "drone")]
    assert len(recs) >= 2, f"Expected heavy multipath echoes in synthetic urban scene, got {len(recs)}"
    assert tbl.valid.sum() == len(recs)

    res = render_multisite_tdoa_scenario(
        MultiSiteScenarioConfig(
            scene=layout.scene,
            rx_poses=layout.rx_poses,
            emitters=(TargetEmitterSpec("tgt", "ofdm", layout.suggested_target_enu_m, bandwidth_hz=5e6, tx_power_dbm=20.0),),
            carrier_hz=915e6,
            sample_rate_hz=10e6,
            duration_s=0.0005,
            max_rt_depth=1,
            seed=7,
        )
    )
    gt = res.ground_truth
    assert gt.per_site_rx_power_dbm is not None
    assert gt.per_site_path_loss_db is not None
    assert gt.per_site_agc_gain_db is not None
    assert math.isfinite(float(gt.per_site_rx_power_dbm[0]))
    assert abs(float(gt.per_site_rx_power_dbm[0] + gt.per_site_path_loss_db[0]) - 20.0) < 1e-6


def test_indoor_hallway_scenes_and_virtual_anchors() -> None:
    for geom in ("straight", "L_corridor", "T_junction"):
        layout = build_indoor_hallway_scene(geometry=geom, num_rx=1, rx_array_n=1)
        assert len(layout.rx_poses) == 1
        assert layout.scene.origin_lla == (0.0, 0.0, 50.0)
        refs = extract_scene_reflectors(layout.scene)
        assert len(refs) >= 5
        vas = compute_virtual_anchors(layout.scene, layout.rx_poses[0].position_enu_m, max_order=2)
        assert any(v["order"] == 1 for v in vas)
        assert any(v["order"] == 2 for v in vas)

    layout = build_indoor_hallway_scene(geometry="L_corridor", building_style="concrete")
    assert layout.scene.metadata["building_style"] == "concrete"
    rx_p = layout.rx_poses[0].position_enu_m
    tx_p = (18.0, 0.5, 1.5)
    rt = GeometricRTChannelProvider(max_depth=2, include_transmission=True, max_paths_per_link=24)
    _, details = rt.solve_with_details(layout.scene, [EndpointPose("tx", tx_p)], layout.rx_poses, carrier_hz=2.4e9)
    recs = details[(layout.rx_poses[0].entity_id, "tx")]
    spec1 = [r for r in recs if r["interaction"] == 1]
    assert len(spec1) >= 2
    vas1 = {v["plane_ids"][0]: np.asarray(v["position_enu_m"]) for v in compute_virtual_anchors(layout.scene, rx_p, max_order=1)}
    tx_arr = np.asarray(tx_p)
    for r in spec1:
        pid = r["plane_ids"][0]
        if pid in vas1:
            d_va = float(np.linalg.norm(tx_arr - vas1[pid]))
            assert abs(r["delay_s"] - d_va / C_LIGHT_MPS) < 1e-10

    snd = render_channel_sounding_dataset(
        layout.scene,
        layout.rx_poses,
        [(10.0, 0.2, 1.5), (18.0, -0.4, 1.5)],
        waveform_kind="ofdm",
        sample_rate_hz=20e6,
        duration_s=0.0002,
        max_rt_depth=1,
    )
    assert len(snd) == 2
    assert len(snd[0].ground_truth.per_site_true_echoes[layout.rx_poses[0].entity_id]) >= 2


def test_gnss_waveforms_n310_profiles_and_dual_channel_cvtt() -> None:
    assert "n310_122p88_gnss_61p44" in N310_SAMPLE_RATE_PROFILES
    assert "n310_125p0_gnss_62p5" in N310_SAMPLE_RATE_PROFILES
    assert "n310_153p6_gnss_61p44" in N310_SAMPLE_RATE_PROFILES

    fs_g = 61_440_000.0
    n_1ms = int(round(0.001 * fs_g))
    w_l5, rc_l5 = generate_gnss_l5_waveform(n_1ms, fs_g, prn_id=3)
    w_e5b, rc_e5b = generate_gnss_e5b_waveform(n_1ms, fs_g, prn_id=3)
    w_alt, rc_a, fsub_a = generate_gnss_e5_altboc_waveform(n_1ms, fs_g, prn_id=3)
    assert rc_l5 == pytest.approx(10.23e6)
    assert rc_e5b == pytest.approx(10.23e6)
    assert rc_a == pytest.approx(10.23e6)
    assert fsub_a == pytest.approx(15.345e6)
    assert np.max(np.abs(np.abs(w_alt) - 1.0)) < 1e-6
    assert w_l5.size == w_e5b.size == w_alt.size == n_1ms

    w_m0, _ = generate_gnss_l5_waveform(1024, fs_g, prn_id=1, start_epoch_ms=0, include_secondary_code=True)
    w_m5, _ = generate_gnss_l5_waveform(1024, fs_g, prn_id=1, start_epoch_ms=5, include_secondary_code=True)
    assert GPS_L5_NH20[5] == -1
    assert np.allclose(w_m0.imag, -w_m5.imag)

    layout = build_synthetic_urban_scene(layout_mode="4_roof_urban", grid_stride=6)
    lo_specs = [
        LocalOscillatorSpec(boot_clock_offset_s=0.0, freq_offset_ppm=0.0),
        LocalOscillatorSpec(boot_clock_offset_s=0.012345678, freq_offset_ppm=12.5, inter_channel_delay_s=2.0e-9),
        LocalOscillatorSpec(boot_clock_offset_s=-0.0215, freq_offset_ppm=-9.2, inter_channel_delay_s=-1.5e-9),
        LocalOscillatorSpec(boot_clock_offset_s=0.0041, freq_offset_ppm=4.0),
    ]
    res = render_dual_channel_cvtt_scenario(
        layout.scene,
        layout.rx_poses,
        (TargetEmitterSpec("tgt", "ofdm", layout.suggested_target_enu_m, bandwidth_hz=4e6, tx_power_dbm=20.0),),
        lo_specs,
        carrier_hz=915e6,
        surv_fs_hz=10e6,
        surv_duration_s=0.0005,
        gnss_band="e5_altboc",
        gnss_fs_hz=61_440_000.0,
        gnss_epoch_times_s=(0.0,),
        gnss_snapshot_duration_s=0.001,
        seed=9,
    )
    r1 = layout.rx_poses[1].entity_id
    assert res.ch_a_true_lo_offset_hz[r1] / res.ch_b_true_lo_offset_hz[r1] == pytest.approx(915e6 / 1_191_795_000.0, rel=1e-9)
    assert res.gnss_capture.epochs[0].site_iq[r1].size == 61_440

    svs = build_gnss_sky_constellation()
    assert any(abs(sv.sv_clock_bias_s) > 1e-6 for sv in svs)
    cap125 = simulate_gnss_channel_b_capture(
        layout.rx_poses[:2],
        svs[:3],
        gnss_band="l5_e5a",
        sample_rate_hz=125_000_000.0,
        snapshot_duration_s=0.0002,
    )
    assert cap125.epochs[0].site_iq[layout.rx_poses[0].entity_id].size == 25_000


def test_phase1_allan_dev_multifault_quant_and_diffuse_clutter() -> None:
    rx_poses = (
        EndpointPose("rx0", (0.0, 0.0, 50.0)),
        EndpointPose("rx1", (800.0, 300.0, 55.0)),
    )
    svs = build_gnss_sky_constellation(num_gps_l5=6, num_galileo_e5=0, seed=19)
    cap = simulate_gnss_channel_b_capture(
        rx_poses,
        svs,
        gnss_band="l5_e5a",
        sample_rate_hz=61_440_000.0,
        epoch_times_s=(0.0, 1.0, 2.0),
        snapshot_duration_s=0.0002,
        inject_multipath_sv_ids=[svs[0].sv_id],
        inject_spoof_sv_id=svs[1].sv_id,
        inject_spoof_bias_m=45.0,
        max_visible_svs=4,
        allan_dev_1s_per_site=[0.0, 5e-10],
        adc_bits_per_site=[0, 16],
        inter_channel_drift_ps_per_s=[0.0, 2.0],
        seed=31,
    )
    assert len(cap.per_epoch_true_clock_offsets_s["rx1"]) == 3
    assert len(cap.per_epoch_true_freq_offsets_ppm["rx1"]) == 3
    assert abs(cap.per_epoch_true_freq_offsets_ppm["rx1"][2] - cap.per_epoch_true_freq_offsets_ppm["rx1"][0]) > 1e-6
    assert len(cap.epochs[0].per_site_visible_svs["rx1"]) == 4
    assert len(cap.epochs[0].per_site_multipath_svs["rx1"]) >= 1

    urb = build_synthetic_urban_scene(layout_mode="1_roof_scalar", include_diffuse_clutter=True, grid_stride=6)
    assert len(urb.scene.metadata["diffuse_scatterers"]) == 6
    rt = GeometricRTChannelProvider(max_depth=1, include_diffraction=False, max_paths_per_link=32, min_rel_power_db=-90.0)
    _, details = rt.solve_with_details(
        urb.scene,
        [EndpointPose("uav", (40.0, -25.0, urb.rx_poses[0].position_enu_m[2] + 5.0))],
        urb.rx_poses,
        carrier_hz=915e6,
    )
    recs = details[(urb.rx_poses[0].entity_id, "uav")]
    assert any(r["interaction"] == INTERACTION_DIFFUSE for r in recs)
