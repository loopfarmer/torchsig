"""Physics regression tests for the pure-NumPy 3D GeometricRTChannelProvider."""

from __future__ import annotations

import math
import time

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, SceneManifest
from torchsig.geo.channels.geometric_rt import (
    INTERACTION_DIFFRACTION,
    INTERACTION_LOS,
    INTERACTION_SPECULAR_1,
    INTERACTION_SPECULAR_2,
    INTERACTION_TRANSMISSION,
    GeometricRTChannelProvider,
    resolve_rt_provider,
)
from torchsig.geo.channels.scenes import (
    build_ridge_scene,
    build_wide_area_urban_tdoa_scene,
)


def test_geometric_rt_freespace_and_split_quad_dedup() -> None:
    provider = resolve_rt_provider("geometric", max_depth=1)
    assert isinstance(provider, GeometricRTChannelProvider)

    tx = EndpointPose("source", (0.0, 0.0, 1.0))
    rx0 = EndpointPose("rx0", (10.0, 0.0, 1.0))
    rx1 = EndpointPose("rx1", (25.0, 0.0, 1.0))
    freq_hz = 2.4e9

    # Free space
    free_scene = SceneManifest("ideal_free_space")
    t_free = provider.solve(free_scene, [tx], [rx0, rx1], carrier_hz=freq_hz)
    d0, a0 = t_free.link_taps("rx0", "source")
    d1, a1 = t_free.link_taps("rx1", "source")
    assert len(d0) == 1
    assert len(d1) == 1
    np.testing.assert_allclose([d0[0], d1[0]], [10.0 / C_LIGHT_MPS, 25.0 / C_LIGHT_MPS], rtol=0.0, atol=1e-13)
    loss0 = -20.0 * math.log10(abs(a0[0]))
    loss1 = -20.0 * math.log10(abs(a1[0]))
    np.testing.assert_allclose([loss0, loss1], [60.05201, 68.01080], rtol=0.0, atol=0.005)
    assert abs((d1[0] - d0[0]) * 1e9 - 50.034615) < 1e-3

    # Split-quad ground & facade planes must produce exactly 2 paths (LOS + 1 bounce, no duplicate!)
    distances = np.array([10.0, 25.0])
    for label, offset, vertices in (
        ("ground", 1.0, [[-5, -8, 0], [32, -8, 0], [32, 11, 0], [-5, 11, 0]]),
        ("facade", 3.0, [[-5, -3, -6], [-5, -3, 10], [32, -3, 10], [32, -3, -6]]),
    ):
        plane_scene = SceneManifest(
            scene_id=f"plane_{label}",
            planes=(
                {
                    "name": label,
                    "vertices": vertices,
                    "faces": [[0, 1, 2], [0, 2, 3]],
                    "material": {"relative_permittivity": 5.0, "conductivity": 0.03, "thickness": 0.25},
                },
            ),
        )
        t_plane = provider.solve(plane_scene, [tx], [rx0, rx1], carrier_hz=freq_hz)
        for rx_id, dist in zip(("rx0", "rx1"), distances, strict=True):
            delays_rx, gains_rx = t_plane.link_taps(rx_id, "source")
            assert len(delays_rx) == 2
            expected = np.array([dist, math.hypot(dist, 2.0 * offset)]) / C_LIGHT_MPS
            np.testing.assert_allclose(np.sort(delays_rx), expected, rtol=0.0, atol=1e-13)
            r_i = t_plane.rx_ids.index(rx_id)
            inter = t_plane.interactions[0, r_i, 0, 0, 0, t_plane.valid[r_i, 0, 0, 0]]
            assert INTERACTION_LOS in inter and INTERACTION_SPECULAR_1 in inter
            assert np.all(np.abs(gains_rx) > 0.0)


def test_geometric_rt_occlusion_diffraction_and_transmission() -> None:
    tx = EndpointPose("tx", (0.0, 0.0, 2.0))
    rx = EndpointPose("rx", (100.0, 0.0, 2.0))
    freq_hz = 915e6

    # Ridge blocks LOS; diffraction yields positive excess delay and realistic attenuation
    ridge = build_ridge_scene(carrier_hz=freq_hz, ridge_x_m=50.0, ridge_height_m=15.0, ridge_half_width_m=12.0)
    p_diff = GeometricRTChannelProvider(max_depth=0, include_diffraction=True, include_transmission=False)
    tbl_d = p_diff.solve(ridge, [tx], [rx], carrier_hz=freq_hz)
    delays, coeffs = tbl_d.link_taps("rx", "tx")
    assert len(delays) >= 1
    d_los_tau = 100.0 / C_LIGHT_MPS
    inter = tbl_d.interactions[0, 0, 0, 0, 0, tbl_d.valid[0, 0, 0, 0]]
    assert INTERACTION_LOS not in inter
    assert INTERACTION_DIFFRACTION in inter
    assert float(delays[0]) > d_los_tau + 1e-9  # strictly delayed over crest
    fspl_amp = (C_LIGHT_MPS / freq_hz) / (4.0 * math.pi * 100.0)
    assert abs(coeffs[0]) < 0.5 * fspl_amp  # significant knife-edge loss

    # Thin dielectric wall with transmission enabled yields attenuated delayed transmission path
    wall_scene = SceneManifest(
        scene_id="dielectric_wall",
        planes=(
            {
                "name": "wall_brick",
                "vertices": [[50, -30, -5], [50, 30, -5], [50, 30, 30], [50, -30, 30]],
                "faces": [[0, 1, 2], [0, 2, 3]],
                "material": {"relative_permittivity": 4.0, "conductivity": 0.02, "thickness": 0.20},
            },
        ),
    )
    p_txm = GeometricRTChannelProvider(max_depth=0, include_diffraction=False, include_transmission=True)
    tbl_t = p_txm.solve(wall_scene, [tx], [rx], carrier_hz=freq_hz)
    d_t, c_t = tbl_t.link_taps("rx", "tx")
    assert len(d_t) == 1
    assert tbl_t.interactions[0, 0, 0, 0, 0, 0] == INTERACTION_TRANSMISSION
    assert float(d_t[0]) > d_los_tau
    assert 0.0 < abs(c_t[0]) < fspl_amp


def test_geometric_rt_2bounce_corner_and_urban_speed() -> None:
    # 90-degree corner reflector: x=0 wall and y=0 wall
    corner = SceneManifest(
        scene_id="corner",
        planes=(
            {
                "name": "wall_x",
                "vertices": [[0, 0, 0], [0, 40, 0], [0, 40, 20], [0, 0, 20]],
                "faces": [[0, 1, 2], [0, 2, 3]],
                "material": {"relative_permittivity": 6.0, "conductivity": 1.0, "thickness": 0.3},
            },
            {
                "name": "wall_y",
                "vertices": [[0, 0, 0], [40, 0, 0], [40, 0, 20], [0, 0, 20]],
                "faces": [[0, 1, 2], [0, 2, 3]],
                "material": {"relative_permittivity": 6.0, "conductivity": 1.0, "thickness": 0.3},
            },
        ),
    )
    tx = EndpointPose("tx", (10.0, 20.0, 5.0))
    rx = EndpointPose("rx", (20.0, 10.0, 5.0))
    p2 = GeometricRTChannelProvider(max_depth=2, include_diffraction=False)
    tbl = p2.solve(corner, [tx], [rx], carrier_hz=2.4e9)
    inter = tbl.interactions[0, 0, 0, 0, 0, tbl.valid[0, 0, 0, 0]]
    assert INTERACTION_SPECULAR_2 in inter
    # Exact corner image path distance: sqrt((-10 - 20)^2 + (-20 - 10)^2) = sqrt(1800)
    expected_2 = math.hypot(30.0, 30.0) / C_LIGHT_MPS
    delays, _ = tbl.link_taps("rx", "tx")
    assert np.min(np.abs(delays - expected_2)) < 1e-12

    # Speed gate on 5-site, 18-building km-scale urban scene (< 2.0 s)
    layout = build_wide_area_urban_tdoa_scene(num_sites=5, num_buildings=18, seed=7)
    tgt = EndpointPose("tgt", layout.suggested_target_enu_m)
    t0 = time.perf_counter()
    p1 = GeometricRTChannelProvider(max_depth=1, include_diffraction=True)
    tbl_u = p1.solve(layout.scene, [tgt], layout.rx_poses, carrier_hz=915e6)
    dt_s = time.perf_counter() - t0
    assert dt_s < 2.0, f"Urban 5-site raytrace too slow: {dt_s:.3f}s"
    assert tbl_u.delay_s.shape[0] == 5
