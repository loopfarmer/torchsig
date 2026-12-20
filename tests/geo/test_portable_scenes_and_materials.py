"""Tests for PR 10 ITU radio materials, portable RT scenes, cache invalidation, and Sionna RT scenes."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose
from torchsig.geo.channels.materials import get_itu_material, list_itu_materials
from torchsig.geo.channels.renderer import ChannelRenderer
from torchsig.geo.channels.scenes import (
    build_indoor_scene,
    build_moving_trajectory_poses,
    build_ridge_scene,
    build_street_scene,
)
from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider


def test_itu_materials_band_dependence_and_registry() -> None:
    mats = list_itu_materials()
    assert {"concrete", "brick", "plasterboard", "medium_dry_ground", "wet_ground"}.issubset(mats)

    g_lo = get_itu_material("medium_dry_ground", 100e6)
    g_hi = get_itu_material("medium_dry_ground", 5.0e9)
    assert g_lo["relative_permittivity"] > g_hi["relative_permittivity"]
    assert g_hi["conductivity"] > g_lo["conductivity"]

    pb_24 = get_itu_material("plasterboard", 2.4e9)
    pb_custom = get_itu_material("plasterboard", 2.4e9, thickness_m=0.25)
    assert pb_24["thickness"] != pb_custom["thickness"]


def test_portable_scenes_geometry_metadata_and_digest_invalidation() -> None:
    r1 = build_ridge_scene(900e6, ridge_height_m=15.0)
    r2 = build_ridge_scene(900e6, ridge_height_m=22.0)
    assert r1.vertical_datum == "msl_egm96"
    assert r1.metadata["geometry_source"] == "surveyed_dem_profile"
    assert r1.digest != r2.digest

    s_surveyed = build_street_scene(2.4e9, include_buildings=True)
    s_open = build_street_scene(2.4e9, include_buildings=False)
    s_rand = build_street_scene(2.4e9, include_buildings=True, randomize_seed=42)
    assert s_surveyed.metadata["geometry_source"] == "surveyed_footprints"
    assert s_rand.metadata["geometry_source"] == "seeded_prisms"
    assert len(s_surveyed.planes) > len(s_open.planes) == 1
    assert s_surveyed.digest != s_rand.digest

    ind = build_indoor_scene(2.4e9, doorway_width_m=1.4, partition_material="plasterboard")
    plane_names = {p["name"] for p in ind.planes}
    assert {"floor", "ceiling", "partition_south", "partition_north", "partition_lintel"}.issubset(plane_names)
    # Partition panels must leave y in (-0.7, 0.7), z in [0, 2.1) completely open for doorway
    ps = next(p for p in ind.planes if p["name"] == "partition_south")
    pn = next(p for p in ind.planes if p["name"] == "partition_north")
    assert max(v[1] for v in ps["vertices"]) <= -0.7
    assert min(v[1] for v in pn["vertices"]) >= 0.7


def run_live_sionna_rt_portable_scenes(work_dir: Path) -> None:
    """Exercise indoor, street canyon, ridge diffraction, and moving Doppler on live Sionna RT."""
    # 1. Indoor scene at 2.4 GHz (refraction through partition + multipath reflections)
    indoor = build_indoor_scene(2.4e9, doorway_width_m=1.2, partition_material="plasterboard")
    p_indoor = SionnaRTChannelProvider(
        max_depth=2,
        samples_per_src=16384,
        refraction=True,
        specular_reflection=True,
        cache_dir=work_dir / "indoor_cache",
        run_startup_self_check=True,
    )
    pt_in = p_indoor.solve(
        indoor,
        [EndpointPose("tx", (2.0, 2.0, 1.5))],
        [EndpointPose("rx", (10.0, 2.0, 1.5))],
        carrier_hz=2.4e9,
    )
    d_in, a_in = pt_in.link_taps("rx", "tx")
    assert len(d_in) >= 2
    assert np.min(d_in) * C_LIGHT_MPS >= 7.99

    # 2. Street canyon (2.4 GHz): buildings create richer multipath than bare roadbed alone
    st_open = build_street_scene(2.4e9, include_buildings=False)
    st_canyon = build_street_scene(2.4e9, include_buildings=True)
    p_street = SionnaRTChannelProvider(
        max_depth=2,
        samples_per_src=16384,
        specular_reflection=True,
        refraction=False,
        cache_dir=work_dir / "street_cache",
        run_startup_self_check=False,
    )
    tx_st = [EndpointPose("tx", (10.0, 0.0, 3.0))]
    rx_st = [EndpointPose("rx", (65.0, 1.5, 1.8))]
    d_open, _ = p_street.solve(st_open, tx_st, rx_st, carrier_hz=2.4e9).link_taps("rx", "tx")
    d_canyon, _ = p_street.solve(st_canyon, tx_st, rx_st, carrier_hz=2.4e9).link_taps("rx", "tx")
    assert len(d_canyon) >= 3
    assert len(d_canyon) > len(d_open)

    # 3. Ridge scene at 900 MHz (knife-edge diffraction over blocked LOS crest + cache invalidation)
    ridge_15 = build_ridge_scene(900e6, ridge_x_m=50.0, ridge_height_m=15.0)
    ridge_22 = build_ridge_scene(900e6, ridge_x_m=50.0, ridge_height_m=22.0)
    p_ridge = SionnaRTChannelProvider(
        max_depth=2,
        samples_per_src=16384,
        diffraction=True,
        edge_diffraction=True,
        specular_reflection=False,
        refraction=False,
        cache_dir=work_dir / "ridge_cache",
        run_startup_self_check=False,
    )
    tx_r = [EndpointPose("tx", (0.0, 0.0, 2.0))]
    rx_r = [EndpointPose("rx", (100.0, 0.0, 2.0))]
    pt_r1 = p_ridge.solve(ridge_15, tx_r, rx_r, carrier_hz=900e6)
    pt_r1_hit = p_ridge.solve(ridge_15, tx_r, rx_r, carrier_hz=900e6)
    pt_r2 = p_ridge.solve(ridge_22, tx_r, rx_r, carrier_hz=900e6)
    d_r1, a_r1 = pt_r1.link_taps("rx", "tx")
    d_r2, _a_r2 = pt_r2.link_taps("rx", "tx")
    assert len(d_r1) >= 1
    assert np.min(d_r1) > 100.0 / C_LIGHT_MPS  # diffracted path strictly longer than unobstructed LOS
    assert float(np.max(np.abs(a_r1))) > 0.0
    assert pt_r1_hit.cache_digest == pt_r1.cache_digest
    assert pt_r2.cache_digest != pt_r1.cache_digest
    assert np.min(d_r2) > np.min(d_r1)

    # 4. Moving receiver trajectory on free-space Sionna RT at 2.4 GHz matches analytic Doppler
    fc = 2.4e9
    v_mps = 15.0
    fs = 100_000.0
    dur_s = 0.05
    kf_times = np.linspace(0.0, dur_s, 5)
    rx_traj = build_moving_trajectory_poses("rx0", (100.0, 0.0, 2.0), (v_mps, 0.0, 0.0), kf_times)
    tx_static = EndpointPose("tx0", (0.0, 0.0, 2.0))
    free_scene = build_street_scene(fc, include_buildings=False)
    p_mob = SionnaRTChannelProvider(
        max_depth=0,
        samples_per_src=2048,
        specular_reflection=False,
        cache_dir=work_dir / "mob_cache",
        run_startup_self_check=False,
    )
    tables = [p_mob.solve(free_scene, [tx_static], [rx_p], carrier_hz=fc, epoch_s=float(tk)) for tk, rx_p in zip(kf_times, rx_traj, strict=True)]
    n_s = round(dur_s * fs)
    t_s = np.arange(n_s, dtype=np.float64) / fs
    rx_iq = ChannelRenderer(fs).apply_moving(np.ones(n_s, dtype=np.complex64), kf_times, tables, t_s, tx_id="tx0", rx_id="rx0")
    tail = rx_iq[512:]
    dphi = np.angle(tail[1:] * np.conj(tail[:-1]))
    est_doppler_hz = float(np.median(dphi)) * fs / (2.0 * np.pi)
    expected_doppler_hz = -fc * v_mps / C_LIGHT_MPS
    assert abs(est_doppler_hz - expected_doppler_hz) < 5.0


def test_live_sionna_rt_portable_scenes(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("sionna.rt")
    pytest.importorskip("mitsuba")
    pytest.importorskip("trimesh")
    run_live_sionna_rt_portable_scenes(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="torchsig_pr10_rt_") as _td:
        run_live_sionna_rt_portable_scenes(Path(_td))
    print("PASS: test_portable_scenes_and_materials (live Sionna RT)")
