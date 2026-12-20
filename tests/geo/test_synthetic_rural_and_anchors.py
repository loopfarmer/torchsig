"""Tests for synthetic rural scenes, spatial-grid RT, 4/3-Earth, Drone C2, anchors, and captured IQ."""

from __future__ import annotations

import math
import time

import numpy as np

from torchsig.geo.channels.base import EndpointPose
from torchsig.geo.channels.geometric_rt import GeometricRTChannelProvider
from torchsig.geo.channels.scenes import (
    build_canyon_compound_tdoa_scene,
    build_synthetic_rural_scene,
    sample_terrain_elevation_m,
)
from torchsig.geo.multisite_scenario import (
    MultiSiteScenarioConfig,
    TargetEmitterSpec,
    generate_adsb_1090es_packet,
    generate_gnss_e5_altboc_template,
    generate_gnss_l5_template,
    modes_crc24,
    render_multisite_tdoa_scenario,
)


def test_synthetic_rural_terrains_and_rt_speed() -> None:
    for t_type in ("basin_ridge", "rolling_hills", "canyon_corridor", "flat_plains"):
        lay = build_synthetic_rural_scene(terrain_type=t_type, num_sites=8, subset="all", seed=11)
        assert len(lay.rx_poses) == 8
        assert lay.scene.origin_lla == (0.0, 0.0, 0.0)
        z_tgt = sample_terrain_elevation_m(lay.scene, *lay.suggested_target_enu_m[:2])
        assert math.isfinite(z_tgt)

    lay8 = build_synthetic_rural_scene(terrain_type="basin_ridge", subset="all", grid_stride=3)
    lay4 = build_synthetic_rural_scene(terrain_type="basin_ridge", subset="corners")
    lay_perim = build_synthetic_rural_scene(terrain_type="basin_ridge", num_sites=6, subset="perimeter")
    assert len(lay8.rx_poses) == 8
    assert len(lay4.rx_poses) == 4
    assert len(lay_perim.rx_poses) == 6
    assert {r.entity_id for r in lay4.rx_poses} == {f"rural_site_{i}" for i in range(4)}

    prov = GeometricRTChannelProvider(max_depth=1, include_diffraction=True, earth_curvature_k=4.0 / 3.0)
    t0 = time.perf_counter()
    tbl = prov.solve(lay8.scene, [EndpointPose("drone", lay8.suggested_target_enu_m)], lay8.rx_poses, carrier_hz=915e6)
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"Synthetic rural 8-site raytrace took {dt:.3f}s"
    assert tbl.delay_s.shape[0] == 8

    can = build_canyon_compound_tdoa_scene(num_sites=6, num_buildings=10, seed=3)
    assert len(can.rx_poses) == 6
    assert len(can.scene.planes) >= 9


def test_adsb_crc24_and_gnss_l5_vs_e5_altboc_sharpness() -> None:
    pkt, bits112 = generate_adsb_1090es_packet(8_000_000.0, icao=0xC0FFEE, tc=11)
    assert bits112.size == 112
    np.testing.assert_array_equal(modes_crc24(bits112[:88]), bits112[88:])
    assert pkt.size == 960

    fs = 61_440_000.0
    n = 16384
    l5, rc_l5 = generate_gnss_l5_template(n, fs, prn_id=2)
    e5, rc_e5, f_sub = generate_gnss_e5_altboc_template(n, fs, prn_id=2)
    assert abs(rc_l5 - 10.23e6) < 1e3
    assert abs(rc_e5 - 10.23e6) < 1e3
    assert abs(f_sub - 15.345e6) < 1e3
    assert np.std(np.abs(e5)) < 1e-6

    def _mainlobe_half_width_bins(x: np.ndarray) -> int:
        sp = np.fft.fft(x)
        ac = np.abs(np.fft.ifft(sp * np.conj(sp)))
        ac /= np.max(ac)
        for k in range(1, 32):
            if ac[k] < 0.5:
                return k
        return 32

    assert _mainlobe_half_width_bins(e5) < _mainlobe_half_width_bins(l5)


def test_drone_c2_torchsig_class_and_captured_iq_emitters() -> None:
    lay = build_synthetic_rural_scene(terrain_type="basin_ridge", subset="corners")
    for kind, params in (
        ("drone_ocusync_ofdm", {}),
        ("drone_elrs_lora_css", {"sf": 8}),
        ("drone_fhss_gfsk", {"n_hops": 5}),
        ("drone_fpv_analog_fm", {}),
        ("torchsig_class", {"class_name": "qpsk"}),
        ("captured_iq", {"iq": np.exp(1j * np.linspace(0, 40 * math.pi, 1024)), "source_fs_hz": 2_000_000.0}),
    ):
        cfg = MultiSiteScenarioConfig(
            scene=lay.scene,
            rx_poses=lay.rx_poses,
            emitters=(
                TargetEmitterSpec("tgt", kind, lay.suggested_target_enu_m, bandwidth_hz=400_000.0, tx_power_dbm=35.0, waveform_params=params),
            ),
            carrier_hz=915e6,
            sample_rate_hz=2_000_000.0,
            duration_s=0.004,
            earth_curvature_k=4.0 / 3.0,
            seed=7,
        )
        res = render_multisite_tdoa_scenario(cfg)
        assert len(res.site_iq) == 4
        assert np.all(np.isfinite(res.site_iq["rural_site_0"]))
        if kind == "drone_fhss_gfsk":
            assert len(res.ground_truth.target_metadata.get("hop_schedule", [])) >= 3
