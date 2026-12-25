"""Scene geometry at its edges: horizon crossings, vertical reflections, ray-tube divergence, sweeping beams, rotating arrays."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from torchsig.world import antennas as ant
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform
from torchsig.world.frames import WGS84_A_M, WGS84_B_M, unit
from torchsig.world.occlusion import silhouettes
from torchsig.world.occlusion.forward_scatter import OcclusionEffect
from torchsig.world.renderer import knot_spline
from torchsig.world.scene import Channel, GroundReflection, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import QuadrotorTrajectory, SplineTrajectory, WaypointTrajectory, static_lla

from .test_scene_measurements import EPOCH, CircularOrbit, noise_waveform

FS = 1e5
CW = ArrayWaveform(np.ones(64), FS, period=64)
AXES2 = np.array([WGS84_A_M, WGS84_A_M, WGS84_B_M]) ** 2
CONDUCTOR = GroundReflection(conductivity_s_m=1e12)


def one_link(tx_traj, rx_traj, f=1e9, *, tx_ant=None, rx_ant=None, tx_att=None, duration_s=1e-3, **kw):
    tx = Transmitter("t", tx_traj, CW, f, 1.0, antenna=tx_ant or ant.Isotropic(), attitude=tx_att)
    return WorldScene(EPOCH, [tx], [Receiver("r", rx_traj, (Channel(f, FS),), antenna=rx_ant or ant.Isotropic())], duration_s=duration_s, **kw)


# --------------------------------------------------------------------------------------------------------------- horizon


def _rise_time(sat, site):
    """Reception time of the first wave that grazes the tangent plane of the ellipsoid at ``site``."""
    r = np.array(site.position_ecef_m)
    height = lambda t: float((sat.state_ecef(t)[0][0] - r) @ (r / AXES2))
    sent = brentq(height, 0.0, 400.0, xtol=1e-9)
    return sent + np.linalg.norm(sat.state_ecef(sent)[0][0] - r) / C_LIGHT_MPS


@pytest.mark.parametrize("visible_s", [9.0, 1.3, 0.4, 0.05])
def test_track_starts_at_the_horizon_however_short_the_pass(visible_s):
    """The start may not depend on where the knots fall, and a pass shorter than the knot spacing may not vanish."""
    sat, site = CircularOrbit(17.0, -122.0, 550e3), static_lla(35.0, -100.0, 0.0)
    rise = _rise_time(sat, site)
    scene = one_link(sat, site, 137e6, duration_s=10.0, start_s=rise + visible_s - 10.0)
    (los,) = scene.tracks("t", "r")
    assert los.t_s[0] == pytest.approx(rise, abs=0.03)  # 1 mm of grazing tolerance is 18 ms here
    end = scene.truth().links["t", "r"]
    assert np.isfinite(end.delay_s[-1])
    assert np.isnan(end.delay_s[0])
    assert not scene.skipped


# ------------------------------------------------------------------------------------------------------ ground reflection


@pytest.mark.parametrize("north_m", [0.0, 1e-4, 0.1, 10.0])
@pytest.mark.parametrize("yaw", [0.0, 90.0])
def test_reflection_straight_below(north_m, yaw):
    """Normal incidence: path h1 + h2 and coefficient (1 - n) / (1 + n) whatever the polarisation direction."""
    h1, h2 = 1020.0, 20.0
    dipole = ant.Mounted(ant.Dipole(), roll_deg=90.0)
    scene = one_link(static_lla(35.0 + north_m / 111e3, -100.0, h1), static_lla(35.0, -100.0, h2), tx_ant=dipole, rx_ant=dipole, tx_att=ant.FixedAttitude(yaw), ground=GroundReflection(9.0, 0.0))
    scene.receivers["r"] = replace(scene.receivers["r"], attitude=ant.FixedAttitude(yaw))
    los, ground = scene.tracks("t", "r")
    np.testing.assert_allclose(ground.delay_s * C_LIGHT_MPS, np.hypot(h1 + h2, north_m), atol=1e-4)
    np.testing.assert_allclose(ground.gain / los.gain, -0.5 * (h1 - h2) / (h1 + h2), rtol=2e-3)


def test_conductor_images_vertical_and_horizontal_dipoles_with_opposite_signs():
    """Image theory: 2 cos(k d / 2) for vertical polarisation against 2 sin(k d / 2) for horizontal."""
    h1, h2, d, f = 20.0, 5.0, 700.0, 300e6
    half = np.pi * f / C_LIGHT_MPS * (np.hypot(d, h1 + h2) - np.hypot(d, h1 - h2))
    for pol, factor in (("V", 2 * np.cos(half)), ("H", 2 * np.sin(half))):
        a = ant.Isotropic(pol)
        link = one_link(static_lla(35.0 + np.degrees(d / 6_356_000.0), -100.0, h1), static_lla(35.0, -100.0, h2), f, tx_ant=a, rx_ant=a, ground=CONDUCTOR).truth().links["t", "r"]
        direct = next(p for p in link.paths if p.kind == "los").power_w[0]
        assert 10 ** ((link.coherent_rssi_dbm[0] - 30) / 10) == pytest.approx(direct * factor**2, rel=0.03)


def test_lossy_rough_ground_matches_surface_impedance_and_a_random_surface():
    """Sea water at normal incidence: (Z - eta) / (Z + eta) with Z = sqrt(j w mu / (s + j w e)) (Pozar, Table 1.1).

    Roughness: the mean phasor over Gaussian heights ``z``, each lengthening the vertical path by ``2 z``.
    """
    f, eps_r, sigma, rms = 100e6, 70.0, 5.0, 0.2
    w, mu0, eps0 = 2 * np.pi * f, 4e-7 * np.pi, 8.8541878128e-12
    eta, z = np.sqrt(mu0 / eps0), np.sqrt(1j * w * mu0 / (sigma + 1j * w * eps0 * eps_r))
    dipole = ant.Mounted(ant.Dipole(), roll_deg=90.0)
    heights = np.random.default_rng(0).normal(0.0, rms, 1_000_000)
    for roughness, factor in ((0.0, 1.0), (rms, np.mean(np.cos(2 * w / C_LIGHT_MPS * heights)))):
        scene = one_link(static_lla(35.0, -100.0, 1020.0), static_lla(35.0, -100.0, 20.0), f, tx_ant=dipole, rx_ant=dipole, ground=GroundReflection(eps_r, sigma, roughness))
        los, ground = scene.tracks("t", "r")
        assert ground.gain[0] / los.gain[0] * 1040.0 / 1000.0 == pytest.approx((z - eta) / (z + eta) * factor, abs=2e-3)


@pytest.mark.parametrize(("dlat", "h_tx", "h_rx"), [(0.5, 550e3, 500e3), (8.0, 550e3, 500e3), (4.0, 20e3, 15e3)])
def test_divergence_equals_the_area_of_a_traced_ray_tube(dlat, h_tx, h_rx):
    """Energy conservation: three rays traced off the real ellipsoid give the spreading of the reflected beam."""
    tx, rx = static_lla(35.0 + dlat, -100.0, h_tx), static_lla(35.0, -100.0, h_rx)
    scene = one_link(tx, rx, rx_ant=ant.Isotropic("LHCP"), ground=CONDUCTOR, k_factor=1.0)
    ground = next(p for p in scene.tracks("t", "r") if p.kind == "ground")
    p, r, k = np.array(tx.position_ecef_m), np.array(rx.position_ecef_m), ground.aod_ecef[0]

    def landing(ray, plane):
        a, b, c = np.sum(ray * ray / AXES2), np.sum(p * ray / AXES2), np.sum(p * p / AXES2) - 1.0
        spot = p + ray * (-b - np.sqrt(b * b - a * c)) / a
        n = unit(spot / AXES2)
        out = ray - 2.0 * (ray @ n) * n
        return spot + out * ((r - spot) @ plane) / (out @ plane)

    e1 = unit(np.cross(k, [0.3, 0.5, 0.8]))
    e2, eps, plane = np.cross(k, e1), 1e-5, -ground.aoa_ecef[0]
    side = [(landing(unit(k + eps * e), plane) - landing(unit(k - eps * e), plane)) / (2 * eps) for e in (e1, e2)]
    area_per_sr = np.linalg.norm(np.cross(*side))
    want = C_LIGHT_MPS / 1e9 / (4 * np.pi) / np.sqrt(area_per_sr)
    assert np.abs(ground.gain[0]) == pytest.approx(want, rel=2e-3)


def test_ground_path_is_interpolated_as_well_as_the_direct_one():
    """The knots are chosen on the direct path only; a car passing a roadside mast bends the reflection most."""
    f = 5.9e9
    car = WaypointTrajectory.at_speed([(35.0, -100.01, 1.5), (35.0, -99.99, 1.5)], 30.0)
    scene = one_link(car, static_lla(35.0001, -100.0, 20.0), f, tx_ant=ant.Isotropic("V"), rx_ant=ant.Isotropic("V"), duration_s=60.0, ground=GroundReflection())
    ground = next(p for p in scene.tracks("t", "r") if p.kind == "ground")
    t = np.sort(np.random.default_rng(0).uniform(0.0, 60.0, 2000))
    want = scene._ground_path("x", scene.transmitters["t"], scene.receivers["r"], t)
    assert np.abs(knot_spline(ground.t_s, ground.delay_s)(t) - want.delay_s).max() * 2 * np.pi * f < 0.01
    assert np.abs(knot_spline(ground.t_s, ground.gain)(t) - want.gain).max() < 2e-3 * np.abs(want.gain).max()


# ---------------------------------------------------------------------------------------------- fast antennas and arrays


def test_transmit_pattern_is_that_of_the_emission_instant():
    """A dipole turning at 0.5 Hz in geostationary orbit is seen 0.119 s, 21 degrees, late."""
    dipole, spin = ant.Mounted(ant.Dipole(), roll_deg=90.0), 0.5
    scene = one_link(static_lla(0.0, -100.0, 35_786_000.0), static_lla(0.0, -100.0, 0.0), tx_ant=dipole, rx_ant=dipole, tx_att=ant.SwingAttitude(spin_rate_hz=spin), duration_s=2.0)
    (trk,) = scene.tracks("t", "r")
    want = np.abs(np.cos(2 * np.pi * spin * (trk.t_s - 35_786_000.0 / C_LIGHT_MPS)))
    np.testing.assert_allclose(np.abs(trk.gain) / np.abs(trk.gain).max(), want, atol=2e-3)


def test_sweeping_radar_beam_is_never_missed():
    """A 4-degree beam over flat side lobes at 12 rpm: 3 s captures need few knots for the side lobes alone."""
    az = np.arange(-180.0, 180.0)
    beam = ant.TabulatedAntenna.from_gain(az, np.arange(-90.0, 91.0, 5.0), np.tile(np.where(np.abs(az) <= 2, 30.0, 0.0), (37, 1)))
    f, d = 3e9, 5550.0
    for i, yaw in enumerate(np.linspace(-20.0, 160.0, 12)):  # the receiver lies to the south
        scene = one_link(static_lla(35.05, -100.0, 500.0), static_lla(35.0, -100.0, 300.0), f, tx_ant=beam, tx_att=ant.SwingAttitude(yaw_deg=yaw, spin_rate_hz=0.2), duration_s=3.0, seed=i)
        t = np.linspace(0.0, 3.0, 6001)
        (trk,) = scene.tracks("t", "r")
        peak = 20 * np.log10(np.abs(knot_spline(trk.t_s, trk.gain)(t)).max())
        friis = 20 * np.log10(C_LIGHT_MPS / f / (4 * np.pi * d))
        assert peak == pytest.approx(friis + 30.0 - 3.01, abs=0.1)  # linear to circular costs 3 dB


def test_spinning_array_keeps_its_element_phases():
    """Array turning at 4 Hz under antennas whose gain does not change with rotation: only the element offsets move."""
    f, spin, ring = 1e9, 4.0, ant.ArrayGeometry.uca(4, 0.3)
    v = ant.Isotropic("V")
    rx = Receiver("r", static_lla(35.0, -100.0, 300.0), (Channel(f, FS),), antenna=v, array=ring, attitude=ant.SwingAttitude(spin_rate_hz=spin))
    scene = WorldScene(EPOCH, [Transmitter("t", static_lla(35.05, -100.0, 300.0), CW, f, 1.0, antenna=v)], [rx], duration_s=1.0)
    y = scene.capture("r", stems=True).stems["t"]
    t = np.arange(y.shape[1]) / FS
    # the source is due north, 0.03 deg below the horizon: elements 0 and 2 lead and trail by 2 R cos(heading)
    want = 2 * np.pi * f / C_LIGHT_MPS * 0.6 * np.cos(2 * np.pi * spin * t)
    assert np.abs(np.angle(y[0] * np.conj(y[2]) * np.exp(-1j * want))).max() < 0.01


# ----------------------------------------------------------------------------------------------------- clocks and effects


def test_noisy_clock_may_end_with_the_capture():
    """Slow clocks and distant partners look past ``horizon_s``; the last samples must continue smoothly, not raise."""
    clock = ClockModel(offset_s=-2e-3, ffo=1e-6, white_fm_adev_1s=1e-9, random_walk_fm=1e-9, seed=3, horizon_s=0.2)
    rx = [Receiver("a", static_lla(35.0, -100.0, 300.0), (Channel(1e9, FS),), clock=clock), Receiver("b", static_lla(35.0, -97.0, 9000.0), (Channel(1e9, FS),))]
    scene = WorldScene(EPOCH, [Transmitter("t", static_lla(35.05, -100.0, 350.0), CW, 1e9, 1.0)], rx, duration_s=0.05, start_s=0.15)
    phase = np.unwrap(np.angle(scene.capture("a", stems=True).stems["t"][0]))
    step = np.diff(phase)
    assert np.abs(step[-300:] - step[-300]).max() < 0.02  # 2 ms past the horizon: a frozen clock would jump by 2 pi f y / fs
    np.testing.assert_allclose(step[-100:], -2 * np.pi * 1e9 * clock.rate(0.2) / FS, atol=1e-3)
    pair = scene.truth(np.array([0.2])).pairs["t", "a", "b"]
    assert pair.apparent_tdoa_s[0] - pair.tdoa_s[0] == pytest.approx(float(clock.error_s(0.2)), abs=5e-9)


class Tone:
    """Complex tone at ``f0`` of a wide source."""

    def __init__(self, f0, rate):
        self.f0, self.sample_rate_hz = f0, rate

    def read(self, start, count):
        return np.exp(2j * np.pi * np.mod(np.arange(start, start + count) * (self.f0 / self.sample_rate_hz), 1.0)).astype(np.complex64)


class NamedFade:
    """Stands for a random medium, whose draw depends on the path id: every tap must get the same one."""

    name = "fade"

    def apply(self, track, **_):
        return replace(track, gain=track.gain * (0.5 if track.path_id == "sat>r:los" else 0.0))


def test_wideband_scene_gives_each_frequency_its_own_diffraction():
    """A tone 96 MHz off a Ku carrier must fade like a carrier at that frequency, which the narrowband scene gets wrong."""
    f, f0 = 11.7e9, 96e6
    body = OcclusionEffect(silhouettes.airliner(), static_lla(35.0, -100.0 + 22.0 / 91_287.0, 300.0), ant.FixedAttitude(), tolerance=5e-3)

    def run(carrier, source, effects, **kw):
        tx = Transmitter("sat", static_lla(35.0, -100.0, 7e5), source, carrier, 1e3)
        rx = Receiver("r", static_lla(35.0, -100.0, 0.0), (Channel(f + f0, 60e6),), array=ant.ArrayGeometry.ula(2, 0.01))
        return WorldScene(EPOCH, [tx], [rx], duration_s=5e-6, effects=effects, **kw)

    ratio = lambda carrier, source, **kw: 2.0 * run(carrier, source, [body, NamedFade()], **kw).capture("r", stems=True).stems["sat"] / run(carrier, source, []).capture("r", stems=True).stems["sat"]
    exact = ratio(f + f0, Tone(0.0, 60e6))
    wide, narrow = ratio(f, Tone(f0, 240e6), wideband=True), ratio(f, Tone(f0, 240e6))
    assert np.abs(narrow - exact).max() > 0.03
    assert np.abs(wide - exact).max() < 5e-3
    truth = [run(f, Tone(f0, 240e6), [body], wideband=w).truth().links["sat", "r"] for w in (True, False)]
    assert truth[0].rssi_dbm[0] == truth[1].rssi_dbm[0]  # truth is the path at the carrier, not a sum over taps


# ------------------------------------------------------------------------------------------------------------- validation


def test_silently_wrong_inputs_are_refused():
    nan = float("nan")
    site, tx = static_lla(35.0, -100.0, 300.0), Transmitter("t", static_lla(35.05, -100.0, 350.0), noise_waveform(), 1e9, 1.0)
    rx = Receiver("r", site, (Channel(1e9, FS),))
    scene = lambda **kw: WorldScene(EPOCH, [tx], [rx], **({"duration_s": 1e-3} | kw))
    bad = [
        lambda: replace(tx, power_w=nan),
        lambda: replace(rx, noise_figure_db=nan),
        lambda: replace(rx, noise_figure_db=0.0, antenna_temp_k=0.0),
        lambda: scene(surface_height_m=nan),
        lambda: scene(k_factor=nan),
        lambda: scene(duration_s=1e-6),
        lambda: scene().truth(np.array([nan])),
        lambda: GroundReflection(eps_r=0.5),
        lambda: GroundReflection(rms_height_m=-1.0),
        lambda: static_lla(-100.0, 35.0, 0.0),
        lambda: static_lla(35.0, nan, 0.0),
        lambda: WaypointTrajectory([(-100.0, 35.0, 0.0), (-100.0, 36.0, 0.0)], [0.0, 100.0]),
        lambda: SplineTrajectory.from_lla(np.arange(4.0), np.tile([-100.0, 35.0, 0.0], (4, 1))),
        lambda: QuadrotorTrajectory((-100.0, 35.0, 0.0), [[0, 0, 0], [1, 1, 1]], [0.0, 1.0]),
    ]
    for make in bad:
        with pytest.raises(ValueError):
            make()
