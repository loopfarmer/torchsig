"""Reproducible Sionna RT 2.2+ static/planar/no-path/cache reference regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

if __name__ != "__main__":
    import pytest

    sionna_rt = pytest.importorskip("sionna.rt")
    pytest.importorskip("mitsuba")
    pytest.importorskip("trimesh")

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, SceneManifest
from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider


def test_sionna_rt_freespace_planes_nopath_and_cache(tmp_path: Path) -> None:
    provider = SionnaRTChannelProvider(
        variant="llvm_ad_mono_polarized",
        max_depth=1,
        samples_per_src=16384,
        seed=17,
        cache_dir=tmp_path / "rt_cache",
        run_startup_self_check=True,
    )
    tx = EndpointPose("source", (0.0, 0.0, 1.0))
    rx0 = EndpointPose("rx0", (10.0, 0.0, 1.0))
    rx1 = EndpointPose("rx1", (25.0, 0.0, 1.0))
    freq_hz = 2.4e9

    # 1. Free-space baseline: preserves 50.035 ns difference between 10 m and 25 m
    free_scene = SceneManifest("ideal_free_space")
    t_free = provider.solve(free_scene, [tx], [rx0, rx1], carrier_hz=freq_hz)
    d0, a0 = t_free.link_taps("rx0", "source")
    d1, a1 = t_free.link_taps("rx1", "source")
    assert len(d0) == 1
    assert len(d1) == 1
    np.testing.assert_allclose([d0[0], d1[0]], [10.0 / C_LIGHT_MPS, 25.0 / C_LIGHT_MPS], rtol=0.0, atol=1e-13)
    loss0 = -20.0 * np.log10(abs(a0[0]))
    loss1 = -20.0 * np.log10(abs(a1[0]))
    np.testing.assert_allclose([loss0, loss1], [60.05201, 68.01080], rtol=0.0, atol=0.003)
    assert abs((d1[0] - d0[0]) * 1e9 - 50.034615) < 1e-3

    # Cache hit check
    t_free_cached = provider.solve(free_scene, [tx], [rx0, rx1], carrier_hz=freq_hz)
    assert t_free_cached.cache_digest == t_free.cache_digest
    np.testing.assert_array_equal(t_free_cached.delay_s, t_free.delay_s)

    # 2. Ground & facade plane checks (within 0.1 ps of image geometry)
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
            measured = np.sort(delays_rx)
            expected = np.array([dist, np.hypot(dist, 2.0 * offset)]) / C_LIGHT_MPS
            np.testing.assert_allclose(measured, expected, rtol=0.0, atol=1e-13)
            assert np.all(np.abs(gains_rx) > 0.0)

    # 3. Blocked no-path case: tall thick metal/opaque wall between TX and RX with transmission disabled
    blocked_scene = SceneManifest(
        scene_id="blocked_wall",
        planes=(
            {
                "name": "blocker_wall",
                "vertices": [[5, -20, -5], [5, 20, -5], [5, 20, 25], [5, -20, 25]],
                "faces": [[0, 1, 2], [0, 2, 3]],
                "material": {"relative_permittivity": 10.0, "conductivity": 1.0, "thickness": 1.0},
            },
        ),
    )
    t_blocked = provider.solve(blocked_scene, [tx], [rx0], carrier_hz=freq_hz)
    d_blk, _ = t_blocked.link_taps("rx0", "source")
    assert len(d_blk) == 0


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as _td:
        test_sionna_rt_freespace_planes_nopath_and_cache(Path(_td))
    print("PASS: test_sionna_rt_freespace_planes_nopath_and_cache")
