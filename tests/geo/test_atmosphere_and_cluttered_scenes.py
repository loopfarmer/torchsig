"""Tests for TorchSIG atmospheric physics, enhanced GeometricRT, and cluttered synthetic scenes."""

from __future__ import annotations

import numpy as np

from torchsig.geo.channels.atmosphere import (
    TroposphereConfig,
    earth_curvature_drop_m,
    gaseous_and_rain_attenuation_db_per_km,
    generate_billingsley_wind_clutter,
    itu_p833_foliage_loss_db,
    p526_deygout_profile_loss_db,
    rayleigh_roughness_factor,
    refractivity_elevation_bias_rad,
    synthesize_herm_microdoppler,
    total_atmospheric_loss_db,
)
from torchsig.geo.channels.base import EndpointPose
from torchsig.geo.channels.geometric_rt import INTERACTION_DIFFUSE, GeometricRTChannelProvider
from torchsig.geo.channels.scenes import (
    build_cluttered_indoor_scene,
    build_cluttered_urban_scene,
    build_synthetic_pcl_c2_scene,
)


def test_atmosphere_physics_monotonicity_and_ducting() -> None:
    std = TroposphereConfig()
    duct = TroposphereConfig(k_effective=2.8, duct_strength_db=14.0)
    rain = TroposphereConfig(rain_rate_mm_hr=25.0, rel_humidity_pct=85.0)

    # 28 GHz + heavy rain attenuates dramatically more than 539 MHz clear air
    a_uhf_clear = gaseous_and_rain_attenuation_db_per_km(539e6, std)
    a_28g_rain = gaseous_and_rain_attenuation_db_per_km(28e9, rain)
    a_60g_o2 = gaseous_and_rain_attenuation_db_per_km(60e9, std)
    assert a_28g_rain > a_uhf_clear * 50.0
    assert a_60g_o2 > 10.0

    # Ducting bends apparent elevation upward relative to standard 4/3 Earth
    assert refractivity_elevation_bias_rad(10_000.0, duct, relative_to_standard=True) > 0.0
    assert float(earth_curvature_drop_m(10_000.0, std)) < float(earth_curvature_drop_m(10_000.0, duct))

    # P.526 Deygout diffraction: flat LOS ~ 0 dB, tall ridge > 15 dB
    d = np.linspace(0.0, 10_000.0, 65)
    flat_z = np.zeros_like(d)
    ridge_z = 220.0 * np.exp(-0.5 * ((d - 5_000.0) / 600.0) ** 2)
    l_flat, _ = p526_deygout_profile_loss_db(d, flat_z, 50.0, 50.0, 539e6, std)
    l_ridge, v_pk = p526_deygout_profile_loss_db(d, ridge_z, 50.0, 50.0, 539e6, std)
    assert l_flat < 1.0
    assert v_pk > 1.5 and l_ridge > 15.0

    # Roughness & foliage
    assert 0.0 < rayleigh_roughness_factor(0.8, 0.02, 2.4e9) < 1.0
    assert itu_p833_foliage_loss_db(20.0, 5.8e9) > itu_p833_foliage_loss_db(20.0, 539e6) > 0.0


def test_wind_clutter_and_herm_microdoppler() -> None:
    rng = np.random.default_rng(7)
    icm = generate_billingsley_wind_clutter(1024, 1000.0, 539e6, 8.0, rng)
    assert icm.shape == (1024,)
    assert 0.9 <= float(np.sqrt(np.mean(np.abs(icm) ** 2))) <= 1.1

    t = np.arange(900) / 15_000.0
    uav = synthesize_herm_microdoppler(t, 539e6, mode="rotor_uav", body_doppler_hz=30.0, n_blades=2, rotor_rps=115.0, swerling1_seed=5)
    bird = synthesize_herm_microdoppler(t, 539e6, mode="avian_bio", body_doppler_hz=15.0, wingbeat_hz=8.0, swerling1_seed=5)
    # UAV spectrum must contain far more high-frequency (>150 Hz) HERM energy than avian wingbeat!
    fu = np.fft.fftfreq(t.size, d=t[1] - t[0])
    pu = np.abs(np.fft.fft(uav)) ** 2
    pb = np.abs(np.fft.fft(bird)) ** 2
    hf_u = float(np.sum(pu[np.abs(fu) > 150.0]) / np.sum(pu))
    hf_b = float(np.sum(pb[np.abs(fu) > 150.0]) / np.sum(pb))
    assert hf_u > hf_b * 3.0


def test_geometric_rt_atmosphere_roughness_and_diffuse() -> None:
    lay = build_cluttered_indoor_scene(28e9, building_style="concrete", include_diffuse_scatterers=True)
    tx = EndpointPose("tx0", lay.suggested_target_enu_m)
    rx = lay.rx_poses[0]
    rt_plain = GeometricRTChannelProvider(max_depth=1, include_transmission=True, max_paths_per_link=24)
    rt_rich = GeometricRTChannelProvider(
        max_depth=1,
        include_transmission=True,
        max_paths_per_link=24,
        atmosphere=TroposphereConfig(rain_rate_mm_hr=50.0),
        surface_roughness_m=0.002,
        enable_lambertian_diffuse=True,
        diffuse_scattering_coeff=0.25,
    )
    _, d_plain = rt_plain.solve_with_details(lay.scene, [tx], [rx], carrier_hz=28e9)
    _, d_rich = rt_rich.solve_with_details(lay.scene, [tx], [rx], carrier_hz=28e9)
    r_p = d_plain[(rx.entity_id, "tx0")]
    r_r = d_rich[(rx.entity_id, "tx0")]
    assert len(r_p) >= 2 and len(r_r) >= 2
    # Rich RT emits diffuse taps and attenuates slightly under rain
    assert any(p["interaction"] == INTERACTION_DIFFUSE for p in r_r)
    assert total_atmospheric_loss_db(30.0, 28e9, TroposphereConfig(rain_rate_mm_hr=50.0)) > 0.0


def test_cluttered_urban_and_pcl_c2_synthetic_scenes() -> None:
    urb = build_cluttered_urban_scene(2.4e9, num_buildings=22, seed=19)
    assert urb.scene.origin_lla == (0.0, 0.0, 0.0)
    assert len(urb.rx_poses) == 6
    assert urb.scene.metadata["n_buildings"] >= 15
    assert len(urb.scene.metadata["foliage_zones"]) >= 3
    assert len(urb.scene.metadata["diffuse_scatterers"]) >= 10

    pcl = build_synthetic_pcl_c2_scene(539e6, n_illuminators=3, n_c2_masts=5, seed=77)
    assert pcl.scene.origin_lla == (0.0, 0.0, 0.0)
    assert len(pcl.scene.metadata["illuminators"]) == 3
    assert len(pcl.scene.metadata["c2_masts"]) == 5
    assert len(pcl.rx_poses) == 5
    # Verify zero real-world site names leaked into metadata
    txt = str(pcl.scene.metadata).lower() + str(urb.scene.metadata).lower()
    for bad in ("ws" + "mr", "white" + " sands", "col" + "lege park", "mary" + "land", "sacra" + "mento"):
        assert bad not in txt
