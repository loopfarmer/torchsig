"""Propagation effects on path tracks: ownership, geometry dependence, observables and round trips through the renderer."""

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from torchsig.world import antennas, frames
from torchsig.world.atmosphere import absorption, effects, ionosphere, parabolic, profile, troposphere
from torchsig.world.contracts import ArrayWaveform, PathTrack, StaticTrajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.renderer import render_path
from torchsig.world.scene import Channel, GroundReflection, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import static_lla

C = 299_792_458.0
L1, L5 = 1575.42e6, 1176.45e6
SITE = (35.0, -100.0, 300.0)
EPOCH = SimEpoch.from_utc(datetime(2026, 6, 21, 20, 0, tzinfo=timezone.utc))
PROFILE = profile.itu_regional("mid_latitude_summer")


def sky(el_deg, dist=2.3e7, az_deg=130.0):
    return frames.enu_to_ecef(dist * frames.unit_from_az_el(np.radians(az_deg), np.radians(el_deg)), SITE)


def at(east_m, north_m, height_m):
    """Point at an ellipsoidal height near the site."""
    lla = frames.ecef_to_lla(frames.enu_to_ecef(np.array([east_m, north_m, 0.0]), SITE))
    return frames.lla_to_ecef(np.array([lla[0], lla[1], height_m]))


def link(tx, rx, t=None, **kw):
    """Vacuum track between two points (or point sequences) and the endpoint arrays an effect expects."""
    t = np.linspace(0.0, 1.0, 5) if t is None else t
    a, b = (np.broadcast_to(p, (t.size, 3)) for p in (tx, rx))
    d = np.linalg.norm(b - a, axis=1)
    e = (b - a) / d[:, None]
    return PathTrack("los", "t>r:los", t, d / C, np.ones(t.size, complex), aoa_ecef=-e, aod_ecef=e, **kw), a, b


def run(effect, tx, rx, f=L1, t=None, **kw):
    track, a, b = link(tx, rx, t, **kw)
    return track, effect.apply(track, carrier_hz=f, tx_ecef=a, rx_ecef=b, epoch=EPOCH)


def extra_m(before, after):
    return (after.delay_s - before.delay_s) * C


RX = frames.lla_to_ecef(np.array(SITE))


# ------------------------------------------------------------------------------------------------- neutral atmosphere


def test_troposphere_satellite_link_against_niell_and_bending():
    effect = effects.TroposphereEffect(PROFILE)
    for el in (10.0, 30.0, 90.0):
        before, after = run(effect, sky(el), RX)
        niell = troposphere.niell_delay(PROFILE, np.radians(el), SITE[0], SITE[2], 172.0)
        np.testing.assert_allclose(extra_m(before, after), niell, rtol=4e-3)
        assert after.phase_delay_s is None
        np.testing.assert_allclose(np.linalg.norm(after.aoa_ecef, axis=1), 1.0, atol=1e-12)
    before, after = run(effect, sky(10.0), RX)
    az0, el0 = frames.az_el_from_enu(before.aoa_ecef[0] @ frames.enu_rotation(SITE[0], SITE[1]).T)
    az1, el1 = frames.az_el_from_enu(after.aoa_ecef[0] @ frames.enu_rotation(SITE[0], SITE[1]).T)
    n0 = PROFILE.refractivity_at(300.0)
    # flat-layer refraction angle N cot(E), less a few per cent for curvature; azimuth is untouched
    assert (el1 - el0) / (1e-6 * n0 / np.tan(np.radians(10.0))) == pytest.approx(0.96, abs=0.03)
    assert az1 == pytest.approx(az0, abs=1e-9)


def test_each_geometry_sees_only_the_air_between_its_ends():
    effect = effects.TroposphereEffect(PROFILE)
    balloon, other = at(0.0, 0.0, 25e3), at(60e3, 0.0, 25e3)
    cases = {
        "satellite-ground": (sky(90.0), RX, sum(troposphere.zenith_delays(PROFILE, 300.0))),
        "satellite-balloon": (sky(90.0), balloon, sum(troposphere.zenith_delays(PROFILE, 25e3))),
        "balloon-ground": (balloon, RX, sum(troposphere.zenith_delays(PROFILE, 300.0)) - sum(troposphere.zenith_delays(PROFILE, 25e3))),
        "balloon-balloon": (balloon, other, 1e-6 * PROFILE.refractivity_at(25e3) * 60e3),
        "ground-ground": (at(10e3, 0.0, 330.0), at(0.0, 0.0, 330.0), 1e-6 * PROFILE.refractivity_at(330.0) * 10e3),
    }
    got = {}
    for name, (tx, rx, expected) in cases.items():
        before, after = run(effect, tx, rx)
        got[name] = extra_m(before, after)[0]
        assert got[name] == pytest.approx(expected, rel=0.012), name
    assert got["satellite-balloon"] < 0.03 * got["satellite-ground"]


def test_reciprocity():
    """Swapping the ends leaves delay and loss unchanged and exchanges the directions."""
    a, b = sky(12.0), RX
    for effect in (effects.TroposphereEffect(PROFILE), effects.GasRainEffect(PROFILE, 20.0), effects.IonosphereEffect(ionosphere.ChapmanIonosphere())):
        _, down = run(effect, a, b, 20e9)
        _, up = run(effect, b, a, 20e9)
        np.testing.assert_allclose(down.delay_s, up.delay_s, atol=1e-14)
        np.testing.assert_allclose(np.abs(down.gain), np.abs(up.gain), rtol=1e-6)
        np.testing.assert_allclose(down.aoa_ecef, up.aod_ecef, atol=1e-7)  # both point from the ground to the satellite
        np.testing.assert_allclose(down.aod_ecef, up.aoa_ecef, atol=1e-7)


def test_defocusing_belongs_to_high_links_only():
    _, setting = run(effects.TroposphereEffect(PROFILE), sky(1.0), RX)
    assert 0.8 < np.abs(setting.gain[0]) < 0.99
    # a distant source: received power scales as the solid angle seen through the air over the one seen without it
    seen = [np.radians(e) + run(effects.TroposphereEffect(PROFILE), sky(e, 1e10), RX)[1].info["troposphere"]["elevation_error_rad"][0] for e in (0.99, 1.0, 1.01)]
    flux = (seen[2] - seen[0]) / np.radians(0.02) * np.cos(seen[1]) / np.cos(np.radians(1.0))
    _, distant = run(effects.TroposphereEffect(PROFILE), sky(1.0, 1e10), RX)
    assert np.abs(distant.gain[0]) ** 2 == pytest.approx(flux, rel=5e-3)
    _, terrestrial = run(effects.TroposphereEffect(PROFILE), at(20e3, 0.0, 400.0), RX)
    np.testing.assert_array_equal(terrestrial.gain, 1.0)


def test_scattered_path_evaluates_both_legs():
    via, tx = at(30e3, 0.0, 9e3), at(60e3, 20e3, 500.0)
    effect = effects.TroposphereEffect(PROFILE)
    direct, a, b = link(tx, RX)
    echo = replace(direct, kind="scatter", info={"via_ecef": np.tile(via, (5, 1))})
    after = effect.apply(echo, carrier_hz=L1, tx_ecef=a, rx_ecef=b, epoch=EPOCH)
    legs = [extra_m(*run(effect, p, q))[0] for p, q in ((tx, via), (via, RX))]
    np.testing.assert_allclose(extra_m(echo, after), sum(legs), rtol=1e-9)
    with pytest.raises(ValueError, match="via_ecef"):
        effect.apply(replace(echo, info={}), carrier_hz=L1, tx_ecef=a, rx_ecef=b, epoch=EPOCH)


def test_dense_knots_are_interpolated_without_carrier_error():
    t = np.linspace(0.0, 60.0, 3001)
    tx = np.array([sky(e) for e in 20.0 + t / 10.0])
    for effect in (effects.TroposphereEffect(PROFILE), effects.IonosphereEffect(ionosphere.ChapmanIonosphere())):
        before, dense = run(effect, tx, RX, t=t)
        pick = np.arange(7, 3000, 101)
        coarse, sparse = run(effect, tx[pick], RX, t=t[pick])
        np.testing.assert_allclose(extra_m(before, dense)[pick], extra_m(coarse, sparse), atol=1e-4)  # 5e-4 cycle


# --------------------------------------------------------------------------------------------------------- ionosphere


def test_ionosphere_splits_code_and_carrier_and_dual_frequency_removes_it():
    effect = effects.IonosphereEffect(ionosphere.ChapmanIonosphere())
    before, one = run(effect, sky(40.0), RX, L1)
    _, five = run(effect, sky(40.0), RX, L5)
    np.testing.assert_allclose(one.delay_s - before.delay_s, before.delay_s - one.carrier_delay_s, atol=1e-16)
    assert 1.0 < extra_m(before, one)[0] < 40.0
    free = (L1**2 * one.delay_s - L5**2 * five.delay_s) / (L1**2 - L5**2)
    np.testing.assert_allclose(free * C, before.delay_s * C, atol=1e-6)
    assert one.info["ionosphere"]["tec_el_m2"][0] == pytest.approx(extra_m(before, one)[0] * L1**2 / 40.308193, rel=1e-6)


def test_ionosphere_geometry():
    effect = effects.IonosphereEffect(ionosphere.ChapmanIonosphere())
    before, terrestrial = run(effect, at(50e3, 0.0, 25e3), RX)
    assert np.max(np.abs(extra_m(before, terrestrial))) < 1e-6
    (_, ground), (_, balloon) = (run(effect, sky(60.0), p) for p in (RX, at(0.0, 0.0, 25e3)))
    tec = [v.info["ionosphere"]["tec_el_m2"][0] for v in (ground, balloon)]
    assert tec[0] == pytest.approx(tec[1], rel=0.01)
    with pytest.raises(ValueError, match="plasma frequency"):
        run(effect, sky(60.0), RX, 15e6)


def test_ionosphere_follows_the_time_of_the_knots():
    """From 13:20 local time to 01:20 the zenith TEC falls from the day value to the night floor, a factor of 1.2e12 / 1.5e11."""
    _, after = run(effects.IonosphereEffect(ionosphere.ChapmanIonosphere()), sky(90.0), RX, t=np.array([0.0, 6.0, 12.0]) * 3600.0)
    tec = after.info["ionosphere"]["tec_el_m2"]
    assert tec[0] / tec[2] == pytest.approx(8.0, rel=0.05)
    assert tec[0] > tec[1] > tec[2]


def test_effects_commute():
    """Each owns its own quantity, so the order in a scene does not matter."""
    chain = [effects.TroposphereEffect(PROFILE), effects.IonosphereEffect(ionosphere.ChapmanIonosphere()), effects.GasRainEffect(PROFILE, 10.0), effects.ScintillationEffect(3, cn2=1e-15, s4=0.1)]
    results = []
    for order in (chain, chain[::-1]):
        track, a, b = link(sky(35.0), RX)
        for effect in order:
            track = effect.apply(track, carrier_hz=L1, tx_ecef=a, rx_ecef=b, epoch=EPOCH)
        results.append(track)
    np.testing.assert_allclose(results[0].delay_s, results[1].delay_s, atol=1e-16)
    np.testing.assert_allclose(results[0].carrier_delay_s, results[1].carrier_delay_s, atol=1e-16)
    np.testing.assert_allclose(results[0].gain, results[1].gain, rtol=1e-9)


# --------------------------------------------------------------------------------------------------------- absorption


def test_gas_and_rain_loss():
    f, el = 30e9, 45.0
    _, clear = run(effects.GasRainEffect(PROFILE), sky(el), RX, f)
    zenith = np.trapezoid(*(v[PROFILE.height_m >= 300.0] for v in (absorption.profile_gas_attenuation(PROFILE, f), PROFILE.height_m))) * 1e-3
    assert clear.info["absorption_db"][0] == pytest.approx(zenith / np.sin(np.radians(el)), rel=0.01)
    np.testing.assert_allclose(-20.0 * np.log10(np.abs(clear.gain)), clear.info["absorption_db"], rtol=1e-9)
    _, wet = run(effects.GasRainEffect(PROFILE, 25.0, rain_height_m=3300.0, rain_cell_m=1e5), sky(el), RX, f)
    slant_km = 3.0 / np.sin(np.radians(el))
    rain = absorption.rain_specific_attenuation(f, 25.0, np.radians(el)) * slant_km
    assert wet.info["absorption_db"][0] - clear.info["absorption_db"][0] == pytest.approx(rain, rel=0.01)
    _, small = run(effects.GasRainEffect(PROFILE, 25.0, rain_height_m=3300.0, rain_cell_m=1000.0), sky(el), RX, f)
    assert small.info["absorption_db"][0] - clear.info["absorption_db"][0] == pytest.approx(rain / slant_km, rel=0.01)
    _, cloud = run(effects.GasRainEffect(PROFILE, cloud_water_g_m3=0.5), sky(el), RX, f)
    assert cloud.info["absorption_db"][0] - clear.info["absorption_db"][0] == pytest.approx(0.5 * np.sqrt(2.0) * absorption.cloud_mass_coefficient(f), rel=0.02)


def test_rain_sees_the_polarisation_projected_on_the_path():
    """At 60 degrees of elevation the H/V difference shrinks to cos^2 = 1/4 of its value on a level path, whichever end is up."""
    f, el = 30e9, 60.0

    def loss(tilt, tx, rx):
        wet, dry = (run(effects.GasRainEffect(PROFILE, rate, rain_height_m=3300.0, rain_cell_m=1e5, polarisation_tilt_rad=tilt), tx, rx, f)[1].info["absorption_db"][0] for rate in (25.0, 0.0))
        return (wet - dry) / (3.0 / np.sin(np.radians(el)))

    level = [absorption.rain_specific_attenuation(f, 25.0, 0.0, tilt) for tilt in (0.0, np.pi / 2)]
    for ends in ((sky(el), RX), (RX, sky(el))):
        assert (loss(0.0, *ends) - loss(np.pi / 2, *ends)) / (level[0] - level[1]) == pytest.approx(0.25, abs=0.01)


def test_gas_loss_continues_beyond_the_horizon():
    """150 km between 50 m masts: the wave stays in the lowest layers, so the loss is the surface value times the range."""
    _, after = run(effects.GasRainEffect(PROFILE), at(150e3, 0.0, 50.0), at(0.0, 0.0, 50.0), 22e9)
    surface = np.interp(30.0, PROFILE.height_m, absorption.profile_gas_attenuation(PROFILE, 22e9))
    assert after.info["absorption_db"][0] == pytest.approx(150.0 * surface, rel=0.02)


def test_rain_does_not_reach_a_balloon_link_above_the_weather():
    effect = effects.GasRainEffect(PROFILE, 50.0, cloud_water_g_m3=1.0)
    for tx, rx in ((sky(30.0), at(0.0, 0.0, 25e3)), (at(50e3, 0.0, 25e3), at(0.0, 0.0, 25e3))):
        _, after = run(effect, tx, rx, 12e9)
        assert after.info["absorption_db"].max() < 0.01


def test_array_gains_scale_every_element():
    track, a, b = link(sky(30.0), RX)
    track = replace(track, gain=np.arange(1, 4) * np.ones((5, 3), complex))
    after = effects.GasRainEffect(PROFILE, 40.0).apply(track, carrier_hz=20e9, tx_ecef=a, rx_ecef=b, epoch=EPOCH)
    np.testing.assert_allclose(after.gain / track.gain, np.abs(after.gain[0, 0]), rtol=1e-9)


# ------------------------------------------------------------------------------------------------------- scintillation


def test_turbulence_is_shared_by_close_receivers_and_absent_above_it():
    effect = effects.ScintillationEffect(1, cn2=1e-13)
    t = np.linspace(0.0, 120.0, 1201)

    def path(rx):
        return run(effect, sky(60.0), rx, t=t)[1].info["scintillation"]["neutral_path_m"]

    here, near, far = path(RX), path(at(5.0, 0.0, 300.0)), path(at(40e3, 0.0, 300.0))
    assert np.std(here - near) < 0.15 * np.std(here - far)
    assert 1e-5 < np.std(here) < 1e-2  # millimetres or less
    before, high = run(effect, sky(60.0), at(0.0, 0.0, 25e3), t=t)
    np.testing.assert_array_equal(high.delay_s, before.delay_s)
    np.testing.assert_array_equal(high.gain, before.gain)
    np.testing.assert_array_equal(path(RX), here)
    other = run(effects.ScintillationEffect(2, cn2=1e-13), sky(60.0), RX, t=t)[1].info["scintillation"]["neutral_path_m"]
    assert abs(np.corrcoef(other, here)[0, 1]) < 0.9


def test_turbulence_amplitude_variance_on_a_satellite_link():
    """Slab average of the Rytov variance with the slab's middle as effective height, over many seeds."""
    f, cn2, el = 20e9, 3e-13, 20.0
    t = np.linspace(0.0, 400.0, 1601)
    chi = [run(effects.ScintillationEffect(s, cn2=cn2), sky(el), RX, f, t=t)[1].info["scintillation"]["log_amplitude"] for s in range(12)]
    slab = 1700.0 / np.sin(np.radians(el))
    k = 2.0 * np.pi * f / C
    assert np.var(np.array(chi)) == pytest.approx(0.563 * k ** (7.0 / 6.0) * cn2 * slab * (0.5 * slab) ** (5.0 / 6.0), rel=0.2)
    # fading conserves the mean power: without the mean -variance of the log-amplitude it would grow by 13 %
    strong = [np.abs(run(effects.ScintillationEffect(s, cn2=100.0 * cn2), sky(el), RX, f, t=t)[1].gain) ** 2 for s in range(12)]
    assert np.mean(strong) == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError, match="weak-scattering"):
        run(effects.ScintillationEffect(0, cn2=1e-11), at(80e3, 0.0, 400.0), RX, 40e9)


def test_turbulence_amplitude_variance_on_a_terrestrial_link():
    """Tatarskii's spherical-wave variance 0.124 Cn2 k^(7/6) L^(11/6) for turbulence all along the path; and reciprocity."""
    f, cn2, length = 30e9, 1e-13, 20e3
    t = np.linspace(0.0, 400.0, 1601)
    ends = at(length, 0.0, 330.0), at(0.0, 0.0, 330.0)
    chi = [run(effects.ScintillationEffect(s, cn2=cn2), *ends, f, t=t)[1].info["scintillation"]["log_amplitude"] for s in range(40)]
    assert np.var(np.array(chi)) == pytest.approx(0.124 * cn2 * (2.0 * np.pi * f / C) ** (7.0 / 6.0) * length ** (11.0 / 6.0), rel=0.1)
    back = run(effects.ScintillationEffect(0, cn2=cn2), *ends[::-1], f, t=t)[1].info["scintillation"]["log_amplitude"]
    np.testing.assert_allclose(back, chi[0], atol=1e-3 * np.std(chi[0]))


def test_ionospheric_scintillation_models():
    t = np.linspace(0.0, 1200.0, 24_001)
    _, strong = run(effects.ScintillationEffect(5, s4=0.8, ionosphere_model="statistical"), sky(45.0), RX, t=t)
    assert ionosphere.s4_index(strong.gain) == pytest.approx(0.8, rel=0.1)
    weak = [ionosphere.s4_index(run(effects.ScintillationEffect(s, s4=0.2), sky(90.0), RX, t=t)[1].gain) for s in range(6)]
    assert np.sqrt(np.mean(np.square(weak))) == pytest.approx(0.2, rel=0.12)
    # at 30 degrees: more irregularities (1/cos of the zenith angle at 350 km) seen from further away, S4^2 ~ slant * z^(5/6)
    low = [ionosphere.s4_index(run(effects.ScintillationEffect(s, s4=0.1), sky(30.0), RX, t=t)[1].gain) for s in range(6)]
    slant = 1.0 / np.sqrt(1.0 - (6371.0 / 6721.0 * np.cos(np.radians(30.0))) ** 2)
    assert np.sqrt(np.mean(np.square(low))) == pytest.approx(0.1 * np.sqrt(slant) * slant ** (5.0 / 12.0), rel=0.12)
    before, screen = run(effects.ScintillationEffect(5, s4=0.2), sky(45.0), RX, t=t[:200])
    np.testing.assert_allclose(screen.delay_s - before.delay_s, before.delay_s - screen.carrier_delay_s, atol=1e-16)  # plasma: opposite signs
    before, below = run(effects.ScintillationEffect(5, s4=0.8, ionosphere_model="statistical"), at(50e3, 0.0, 25e3), RX, t=t[:200])
    np.testing.assert_array_equal(below.gain, before.gain)
    with pytest.raises(ValueError, match="s4"):
        effects.ScintillationEffect(0, s4=1.5)


def test_ionospheric_scintillation_grows_towards_lower_carriers():
    """Weak-scatter S4 follows f^-1.5 for a 1/f^2 phase screen with a Kolmogorov-like spectrum: 1.55 times more at L5 than at L1."""
    t = np.linspace(0.0, 1200.0, 9601)
    for model, s4 in (("screen", 0.15), ("statistical", 0.4)):
        l1, l5 = (ionosphere.s4_index(run(effects.ScintillationEffect(5, s4=s4, ionosphere_model=model), sky(90.0), RX, f, t=t)[1].gain) for f in (L1, L5))
        assert l5 / l1 == pytest.approx((L1 / L5) ** 1.5, rel=0.08)


def test_ionospheric_fades_drift_from_one_receiver_to_the_next():
    """Receivers 200 m apart along a 100 m/s drift record the same fades 2 s apart; 50 km apart they have nothing in common."""
    effect = effects.ScintillationEffect(5, s4=0.3)
    t = np.arange(0.0, 300.0, 0.1)

    def fades(rx):
        return run(effect, sky(90.0, 1e9), rx, t=t)[1].info["scintillation"]["log_amplitude"]

    west, east, far = (fades(at(x, 0.0, 300.0)) for x in (0.0, 200.0, 50e3))
    assert np.corrcoef(west[:-20], east[20:])[0, 1] > 0.99
    assert abs(np.corrcoef(west, far)[0, 1]) < 0.4
    assert np.corrcoef(west, east)[0, 1] < 0.9  # not simultaneous


def test_focusing_has_the_sign_of_the_carrier_delay():
    """Behind a thin screen the level rises where the CARRIER delay peaks (converging lens): log-amplitude ~ -z/2 * laplacian(path).

    Excess plasma advances the carrier, so it dims; a level that follows the group delay instead comes out anti-correlated.
    """
    t = np.arange(0.0, 600.0, 0.1)
    for effect, f, fresnel_s in ((effects.ScintillationEffect(5, s4=0.2), L1, 2.6), (effects.ScintillationEffect(5, cn2=1e-13), 10e9, 0.5)):
        before, after = run(effect, sky(90.0, 1e9), RX, f, t=t)
        path = gaussian_filter1d((after.carrier_delay_s - before.delay_s) * C, 0.5 * fresnel_s / 0.1)
        level = gaussian_filter1d(np.log(np.abs(after.gain)), 0.5 * fresnel_s / 0.1)
        assert np.corrcoef(level[100:-100], -np.gradient(np.gradient(path))[100:-100])[0, 1] > 0.5


def test_knots_too_sparse_for_the_fades_raise():
    """A 550 km orbit at L1 crosses the irregularities at 4.8 km/s: 50 knots/s alias the fades (40 % error), 400 follow them."""
    effect = effects.ScintillationEffect(3, s4=0.2)

    def pass_over(rate):
        t = np.arange(0.0, 1.0, 1.0 / rate)
        tx = frames.enu_to_ecef(np.column_stack([7500.0 * (t - 0.5), 0.0 * t, 550e3 + 0.0 * t]), SITE)
        return t, run(effect, tx, RX, t=t)[1]

    with pytest.raises(ValueError, match="knots per second"):
        pass_over(50)
    (t, coarse), (fine_t, fine) = pass_over(400), pass_over(4000)
    middle = (fine_t > 0.1) & (fine_t < 0.9)
    assert np.std((CubicSpline(t, coarse.gain)(fine_t) - fine.gain)[middle]) < 0.05 * np.std(fine.gain[middle])
    with pytest.raises(ValueError, match="tau0_s"):
        run(effects.ScintillationEffect(3, s4=0.8, ionosphere_model="statistical", tau0_s=0.05), sky(45.0), RX, t=np.arange(0.0, 1.0, 0.02))


# ------------------------------------------------------------------------------------------------------------- ducting


def test_ducting_effect_with_troposphere_equals_the_full_field():
    """Delay from one effect and factor from the other recombine to the parabolic-equation phasor, wherever the mast is."""
    f = 1e9
    tx, rx = at(20e3, 0.0, 80.0), at(0.0, 0.0, 40.0)
    before, after = run(effects.DuctingEffect(PROFILE), tx, rx, f)
    after = effects.TroposphereEffect(PROFILE).apply(after, carrier_hz=f, tx_ecef=np.tile(tx, (5, 1)), rx_ecef=np.tile(rx, (5, 1)), epoch=EPOCH)
    phasor = after.gain * np.exp(-2j * np.pi * f * (after.carrier_delay_s - before.delay_s))
    g = effects.osculating_geometry(tx[None], rx[None])
    radius = float(g.radius_m[0])
    x = g.central_angle_rad * radius
    full = parabolic.propagation_factor(PROFILE, f, float(g.height_rx_m[0]), x, max_height_m=200.0, max_angle_rad=np.radians(2.0), earth_radius_m=radius)
    np.testing.assert_allclose(phasor, np.full(5, full.at(x, g.height_tx_m)[0]), atol=2e-3)


def test_moving_terminal_matches_separate_runs():
    f, t = 600e6, np.linspace(0.0, 1.0, 41)
    tx = np.array([at(x, 0.0, 120.0) for x in np.linspace(40e3, 41e3, t.size)])
    effect = effects.DuctingEffect(PROFILE)
    _, moving = run(effect, tx, at(0.0, 0.0, 30.0), f, t=t)
    for i in (3, 20, 37):
        _, fixed = run(effect, tx[i], at(0.0, 0.0, 30.0), f)
        assert moving.gain[i] == pytest.approx(fixed.gain[0], abs=4e-3)


def test_aircraft_crossing_interference_lobes():
    """3 GHz, 1 km high, 12 km out: a lobe is 144 m wide, which a coarse range grid or slow knots would alias."""
    f, mast = 3e9, at(0.0, 0.0, 50.0)
    t = np.linspace(0.0, 2.0, 41)
    tx = np.array([at(x, 0.0, 1000.0) for x in np.linspace(12e3, 12.5e3, t.size)])
    effect = effects.DuctingEffect(PROFILE)
    _, moving = run(effect, tx, mast, f, t=t)
    assert np.ptp(np.abs(moving.gain)) > 1.5
    for i in (5, 21, 34):
        _, fixed = run(effect, tx[i], mast, f)
        assert moving.gain[i] == pytest.approx(fixed.gain[0], abs=0.02)
    with pytest.raises(ValueError, match="knots per second"):
        run(effect, tx[::10], mast, f, t=t[::10])


def test_knots_too_sparse_for_the_modes_of_a_duct_raise():
    """Low terminals have no two-ray lobes 120 km out, but the trapped modes of a duct still beat over a few kilometres."""
    tx = np.array([at(x, 0.0, 20.0) for x in np.linspace(120e3, 150e3, 5)])
    with pytest.raises(ValueError, match="knots per second"):
        run(effects.DuctingEffect(profile.surface_duct()), tx, at(0.0, 0.0, 20.0), 3e9)


def test_scene_samples_the_lobes_an_aircraft_flies_through():
    h, tone = antennas.Isotropic("H"), ArrayWaveform(np.ones(64), 1e5, period=64)
    start, stop = at(12e3, 0.0, 1000.0), at(12.25e3, 0.0, 1000.0)

    class Aircraft:
        def state_ecef(self, t_s):
            t = np.atleast_1d(np.asarray(t_s, dtype=float))
            return start + t[:, None] * (stop - start), np.tile(stop - start, (t.size, 1))

    scene = WorldScene(
        EPOCH,
        [Transmitter("air", Aircraft(), tone, 3e9, 1.0, antenna=h)],
        [Receiver("mast", static_lla(SITE[0], SITE[1], 50.0), (Channel(3e9, 1e5),), antenna=h)],
        duration_s=1.0,
        effects=[effects.TroposphereEffect(PROFILE), effects.DuctingEffect(PROFILE)],
    )
    level = np.abs(scene.capture("mast", stems=True).stems["air"]).ravel()
    free = np.sqrt(1.0) * C / 3e9 / (4.0 * np.pi * 12.1e3)
    assert level.min() < 0.4 * free
    assert level.max() > 1.6 * free


def test_ducting_leaves_high_links_alone_and_rejects_bad_geometry():
    effect = effects.DuctingEffect(PROFILE)
    for tx, rx in ((sky(30.0), RX), (at(50e3, 0.0, 25e3), RX), (at(2e3, 0.0, 2500.0), RX)):
        before, after = run(effect, tx, rx)
        np.testing.assert_array_equal(after.gain, before.gain)
    _, blocked = run(effect, sky(30.0), RX, info={"earth_blocked": np.array([0, 0, 1, 1, 1], bool)})
    np.testing.assert_array_equal(np.abs(blocked.gain), [1, 1, 0, 0, 0])
    climb = np.linspace(0.0, 300.0, 5)
    with pytest.raises(ValueError, match="constant height"):
        run(effect, np.array([at(30e3, 0.0, 50.0 + c) for c in climb]), np.array([at(0.0, 0.0, 50.0 + c) for c in climb]))


def test_overflight_keeps_the_lobes_on_both_sides():
    """An aircraft passing over the mast is too steep for the PE only near the top; the knots before and after must not
    depend on whether the capture includes them.
    """
    f, mast, effect = 300e6, at(0.0, 0.0, 50.0), effects.DuctingEffect(PROFILE)
    t = np.linspace(0.0, 60.0, 1201)
    tx = np.array([at(x, 0.0, 1000.0) for x in np.linspace(-7.5e3, 7.5e3, t.size)])
    _, whole = run(effect, tx, mast, f, t=t)
    for part in (slice(0, 100), slice(1101, 1201)):
        _, alone = run(effect, tx[part], mast, f, t=t[part])
        assert np.ptp(np.abs(alone.gain)) > 1.0
        np.testing.assert_allclose(whole.gain[part], alone.gain, atol=0.02)
    np.testing.assert_array_equal(whole.gain[300:900], 1.0)
    track, a, b = link(tx, mast, t)
    ground = effect.apply(replace(track, kind="ground"), carrier_hz=f, tx_ecef=a, rx_ecef=b, epoch=EPOCH).gain
    np.testing.assert_array_equal(ground, whole.gain == 1.0)  # each knot's reflection is in exactly one track


def test_terrain_ridge_shadows_the_link():
    west = frames.ecef_to_lla(at(14e3, 0.0, 0.0))[1]
    east = frames.ecef_to_lla(at(16e3, 0.0, 0.0))[1]

    def ridge(_lat, lon):
        return np.where((lon > west) & (lon < east), 250.0, 0.0)

    tx, rx = at(30e3, 0.0, 100.0), at(0.0, 0.0, 100.0)
    _, open_path = run(effects.DuctingEffect(PROFILE), tx, rx, 600e6)
    _, behind = run(effects.DuctingEffect(PROFILE, terrain=ridge), tx, rx, 600e6)
    assert np.abs(behind.gain[0]) < 0.1 * np.abs(open_path.gain[0])
    # a ridge 4 km from the low end shadows it by the same amount in both directions, unlike one 4 km from the high end
    west, east = (frames.ecef_to_lla(at(x, 0.0, 0.0))[1] for x in (3.5e3, 4.5e3))
    effect, high = effects.DuctingEffect(PROFILE, terrain=lambda lat, lon: 0.4 * ridge(lat, lon)), at(30e3, 0.0, 500.0)
    low = at(0.0, 0.0, 30.0)
    down, up = (np.abs(run(effect, a, b, 600e6)[1].gain[0]) for a, b in ((high, low), (low, high)))
    assert down == pytest.approx(up, rel=0.15)  # terrain heights are rounded to the grid, here 3 m
    west, east = (frames.ecef_to_lla(at(x, 0.0, 0.0))[1] for x in (25.5e3, 26.5e3))
    assert np.abs(run(effect, high, low, 600e6)[1].gain[0]) > 2.0 * down


# --------------------------------------------------------------------------------------------- renderer and full scenes


def test_rendered_iq_carries_group_delay_and_carrier_advance():
    """Tone pair through render_path: the beat between tones gives the group delay, the carrier phase the phase delay."""
    f, fs, spacing = L1, 1e6, 100e3
    n = np.arange(1000)
    chain = [effects.TroposphereEffect(PROFILE), effects.IonosphereEffect(ionosphere.ChapmanIonosphere())]
    t = np.linspace(-0.01, 0.2, 12)
    track, a, b = link(sky(25.0), RX, t)
    after = track
    for effect in chain:
        after = effect.apply(after, carrier_hz=f, tx_ecef=a, rx_ecef=b, epoch=EPOCH)
    tones = []
    for offset in (0.0, spacing):
        source = ArrayWaveform(np.exp(2j * np.pi * offset / fs * n), fs, period=1000)
        iq = render_path(source, after, tx_carrier_hz=f, rx_center_hz=f, rx_rate_hz=fs, start_index=100_000, num_samples=1000)[0]
        tones.append(np.mean(iq * np.exp(-2j * np.pi * offset / fs * (n + 100_000))))
    turns = np.angle(tones[1] / tones[0] * np.exp(2j * np.pi * spacing * track.delay_s[0])) / (2.0 * np.pi)
    assert -turns / spacing * C == pytest.approx(extra_m(track, after)[0], abs=0.05)
    carrier = np.angle(tones[0] * np.exp(2j * np.pi * f * track.delay_s[0])) / (2.0 * np.pi)
    expected = -f * (after.carrier_delay_s - track.delay_s)[0]
    assert (carrier - expected + 0.5) % 1.0 - 0.5 == pytest.approx(0.0, abs=2e-3)


def duct_scene(prof, range_m, extra=()):
    h = antennas.Isotropic("H")
    tone = ArrayWaveform(np.ones(64), 1e6, period=64)
    far = frames.ecef_to_lla(at(range_m, 0.0, 50.0))
    return WorldScene(
        EPOCH,
        [Transmitter("t", static_lla(*far), tone, 1e9, 1.0, antenna=h)],
        [Receiver("r", static_lla(SITE[0], SITE[1], 50.0), (Channel(1e9, 1e6),), antenna=h)],
        duration_s=1e-3,
        ground=GroundReflection(),
        effects=[effects.TroposphereEffect(prof), effects.DuctingEffect(prof), *extra],
    )


def test_scene_over_the_horizon_duct():
    """A 150 km path 90 km beyond the horizon: about free space inside a surface duct, deep shadow without it."""
    levels = {}
    for name, prof in {"standard": PROFILE, "duct": profile.surface_duct()}.items():
        scene = duct_scene(prof, 150e3)
        levels[name] = scene.truth().links["t", "r"].coherent_rssi_dbm[5]
        power = 10.0 * np.log10(np.mean(np.abs(scene.capture("r", stems=True).stems["t"]) ** 2)) + 30.0
        assert power == pytest.approx(levels[name], abs=0.05)
    free = 30.0 - 20.0 * np.log10(4.0 * np.pi * 150e3 * 1e9 / C)
    assert abs(levels["duct"] - free) < 20.0
    assert levels["duct"] - levels["standard"] > 40.0


def test_scene_owns_ground_reflection_once():
    scene = duct_scene(PROFILE, 15e3)
    tracks = {t.kind: t for t in scene.tracks("t", "r")}
    np.testing.assert_array_equal(tracks["ground"].gain, 0.0)
    ratio = np.abs(tracks["los"].gain[0]) * 4.0 * np.pi * 15e3 * 1e9 / C
    assert ratio == pytest.approx(10.0 ** (tracks["los"].info["propagation_factor_db"][0] / 20.0), rel=2e-3)


@pytest.mark.parametrize(("pol", "name", "eps", "sigma"), [("H", "horizontal", 15.0, 1e-3), ("V", "vertical", 70.0, 5.0)])
def test_ducting_effect_agrees_with_the_scene_reflection_in_vacuum(pol, name, eps, sigma):
    """Two independent models of one link over lossy ground: a direct and a Fresnel-reflected ray, and the parabolic equation."""
    f, vacuum, h = 1e9, profile.AtmosphereProfile.from_refractivity([300.0, 1e5], [0.0, 0.0]), antennas.Isotropic(pol)
    tone = ArrayWaveform(np.ones(64), 1e6, period=64)

    def field(range_m, height_m, chain):
        scene = WorldScene(
            EPOCH,
            [Transmitter("t", static_lla(*frames.ecef_to_lla(at(range_m, 0.0, height_m))), tone, f, 1.0, antenna=h)],
            [Receiver("r", static_lla(SITE[0], SITE[1], 330.0), (Channel(f, 1e6),), antenna=h)],
            duration_s=1e-3,
            ground=GroundReflection(eps_r=eps, conductivity_s_m=sigma),
            effects=chain,
            surface_height_m=300.0,
            k_factor=1.0,
        )
        tracks = scene.tracks("t", "r")
        return sum(p.gain[0] * np.exp(-2j * np.pi * f * (p.delay_s[0] - tracks[0].delay_s[0])) for p in tracks) * 4.0 * np.pi * range_m * f / C

    for range_m, height_m in ((8e3, 400.0), (8e3, 600.0), (15e3, 1000.0)):
        rays, waves = (field(range_m, height_m, chain) for chain in ((), (effects.DuctingEffect(vacuum, parabolic.GroundSurface(eps, sigma, name)),)))
        assert waves == pytest.approx(rays, abs=0.02)


def test_scene_satellite_with_full_atmosphere():
    all_effects = [effects.TroposphereEffect(PROFILE), effects.IonosphereEffect(ionosphere.ChapmanIonosphere()), effects.GasRainEffect(PROFILE, 5.0), effects.ScintillationEffect(1, cn2=1e-14, s4=0.2)]
    nodes = dict(
        transmitters=[Transmitter("sv", StaticTrajectory(tuple(sky(30.0))), ArrayWaveform(np.ones(64), 1e6, period=64), L1, 50.0)],
        receivers=[Receiver(name, StaticTrajectory(tuple(p)), (Channel(L1, 1e6),)) for name, p in (("ground", RX), ("balloon", at(0.0, 0.0, 25e3)))],
        duration_s=0.05,
    )
    vacuum, real = WorldScene(EPOCH, **nodes).truth(), WorldScene(EPOCH, effects=all_effects, **nodes).truth()
    extra = {rx: (real.links["sv", rx].delay_s - vacuum.links["sv", rx].delay_s)[0] * C for rx in ("ground", "balloon")}
    neutral = {"ground": 2.0 * sum(troposphere.zenith_delays(PROFILE, 300.0)), "balloon": 2.0 * sum(troposphere.zenith_delays(PROFILE, 25e3))}
    assert extra["ground"] - extra["balloon"] == pytest.approx(neutral["ground"] - neutral["balloon"], abs=0.25)  # the plasma is common
    assert real.links["sv", "ground"].el_deg[0] > vacuum.links["sv", "ground"].el_deg[0]


def test_every_effect_satisfies_the_protocol_surface():
    made = [effects.TroposphereEffect(PROFILE), effects.IonosphereEffect(ionosphere.ChapmanIonosphere()), effects.GasRainEffect(PROFILE), effects.ScintillationEffect(0), effects.DuctingEffect(PROFILE)]
    assert len({e.name for e in made}) == 5
    from torchsig.world import atmosphere

    for name in atmosphere.__all__:
        assert getattr(atmosphere, name) is not None
