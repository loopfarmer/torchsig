"""Horizon diffraction against the full Fock residue series, and meteor trails against McKinley's formulas."""

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import ai_zeros, airye

from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory
from torchsig.world.frames import WGS84_A_M, enu_to_ecef, lla_to_ecef, unit
from torchsig.world.occlusion.earth import EarthOcclusion, smooth_earth_loss_db
from torchsig.world.occlusion.meteor import MeteorScatter, MeteorTrail, ambipolar_diffusion_m2_s, meteor_track

A = WGS84_A_M


def fock_loss_db(d, h1, h2, radius, lam, terms=60):
    """Van der Pol-Bremmer / Fock residue series, perfectly conducting sphere, horizontal polarisation, all modes."""
    x = (np.pi / (lam * radius**2)) ** (1 / 3) * d
    zeros, _, _, slope = ai_zeros(terms)
    turn = np.exp(1j * np.pi / 3)
    log, product = zeros * x * np.exp(1j * np.pi / 6), 1.0
    for h in (h1, h2):
        w = zeros + 2 * (np.pi**2 / (lam**2 * radius)) ** (1 / 3) * h * turn
        log, product = log - 2 / 3 * w**1.5, product * airye(w)[0]
    return -20 * np.log10(2 * np.sqrt(np.pi * x) * abs(np.sum(np.exp(log) * product / slope**2)))


def equator(east_m, height):
    return lla_to_ecef(np.array([[0.0, np.degrees(east_m / A), height]]))


@pytest.mark.parametrize(("lam", "h1", "h2", "d"), [(1.0, 100, 100, 82e3), (1.0, 100, 100, 150e3), (0.19, 30, 1000, 160e3), (0.19, 30, 1000, 200e3), (3.0, 200, 3000, 350e3)])
def test_terrestrial_loss_beyond_the_horizon(lam, h1, h2, d):
    loss, clearance = smooth_earth_loss_db(equator(0.0, h1), equator(d, h2), lam)
    assert loss[0] == pytest.approx(fock_loss_db(d, h1, h2, 4 / 3 * A, lam), abs=0.8)
    assert clearance[0] < 0.0


def low_satellite(elevation_deg, rx_height, altitude=550e3):
    rx = equator(0.0, rx_height)[0]
    e = np.radians(elevation_deg)
    look = np.array([np.sin(e), np.cos(e), 0.0])
    b = rx @ look
    return rx + (-b + np.sqrt(b * b - rx @ rx + (A + altitude) ** 2)) * look, rx


@pytest.mark.parametrize(("elevation", "height"), [(-0.2, 2.0), (-0.5, 2.0), (-1.0, 2.0), (-2.0, 3000.0), (-2.2, 3000.0)])
def test_satellite_loss_below_the_limb(elevation, height):
    tx, rx = low_satellite(elevation, height)
    lam = 0.19
    t1, t2 = (np.sqrt(h * (2 * A + h)) for h in (550e3, height))
    beyond = A * (np.arccos(unit(tx) @ unit(rx)) - np.arctan2(t1, A) - np.arctan2(t2, A))
    loss, clearance = smooth_earth_loss_db(tx, rx, lam)
    assert loss[0] == pytest.approx(fock_loss_db(t1 + t2 + beyond, t1**2 / 2 / A, t2**2 / 2 / A, A, lam), abs=0.6)
    # equatorial plane: the least height of the ray is exactly |rx| cos(elevation) - a
    assert clearance[0] == pytest.approx((A + height) * np.cos(np.radians(elevation)) - A, abs=0.01)


def test_clear_links_are_untouched_and_loss_grows_monotonically():
    for el in (1.0, 5.0, 30.0, 89.9):
        tx, rx = low_satellite(el, 2.0)
        assert smooth_earth_loss_db(tx, rx, 0.19)[0][0] == 0.0
    d = np.linspace(20e3, 300e3, 400)
    loss, clearance = smooth_earth_loss_db(np.repeat(equator(0.0, 100.0), 400, 0), np.concatenate([equator(x, 100.0) for x in d]), 0.5)
    assert np.all(np.diff(loss) >= -1e-9)
    assert np.max(np.diff(loss)) < 1.5  # no jump at the horizon
    assert np.all(np.diff(clearance) < 0.0)
    # 0.6 of the first Fresnel zone clear of a k = 4/3 Earth: no loss (P.526 section 3.2)
    assert loss[0] == 0.0
    with pytest.raises(ValueError, match="below the surface"):
        smooth_earth_loss_db(equator(0, -500.0), equator(1e4, 10.0), 0.5)


@pytest.mark.parametrize("altitude", [10.0, 550e3, 2.02e7, 3.58e7])
@pytest.mark.parametrize("latitude", [0.0, 35.0, -50.0])
def test_far_side_of_the_earth_is_blocked(altitude, latitude):
    """Every link from grazing to the antipode has a loss; it never falls again and stays at the documented 400 dB cap."""
    angle = np.linspace(0.5, 180.0, 720)
    over = latitude + angle > 90.0  # carry on down the opposite meridian
    far = lla_to_ecef(np.stack([np.where(over, 180.0 - latitude - angle, latitude + angle), np.where(over, 80.0, -100.0), np.full(720, altitude)], -1))
    site = np.repeat(lla_to_ecef(np.array([[latitude, -100.0, 10.0]])), 720, 0)
    for lam in (0.19, 100.0):
        loss, clearance = smooth_earth_loss_db(far, site, lam)
        assert np.all(np.diff(loss) >= -1e-6)
        geometric = np.degrees(np.arccos(A / (A + altitude)) + np.arccos(A / (A + 10.0)))
        assert np.all(loss[angle > geometric + 45.0] == 400.0)
        assert np.all(clearance[angle > geometric + 1.0] < 0.0)
        assert clearance[-1] == pytest.approx(-A, rel=0.004)  # straight through the centre
    assert EarthOcclusion().leg_amplitude(far[-1], site[-1], 0.19)[0] == pytest.approx(1e-20)


@pytest.mark.parametrize(("lam", "h1", "h2", "d"), [(1.0, 30.0, 1000.0, 120e3), (0.19, 30.0, 1000.0, 145e3), (0.19, 1000.0, 30.0, 145e3)])
def test_partial_clearance_with_unequal_heights(lam, h1, h2, d):
    """P.526 section 3.2 rebuilt from its geometry: mirror point by root search, marginal-Earth loss from the full residue series."""
    from scipy.optimize import brentq

    ae = 4 / 3 * A
    slope = lambda x: (h1 - x**2 / (2 * ae)) / x - (h2 - (d - x) ** 2 / (2 * ae)) / (d - x)
    d1 = brentq(slope, 1.0, d - 1.0)
    height = ((h1 - d1**2 / (2 * ae)) * (d - d1) + (h2 - (d - d1) ** 2 / (2 * ae)) * d1) / d
    needed = 0.552 * np.sqrt(d1 * (d - d1) * lam / d)
    assert 0.1 < height / needed < 0.9
    marginal = fock_loss_db(d, h1, h2, 0.5 * (d / (np.sqrt(h1) + np.sqrt(h2))) ** 2, lam)
    loss, _ = smooth_earth_loss_db(equator(0.0, h1), equator(d, h2), lam)
    assert loss[0] == pytest.approx((1 - height / needed) * marginal, abs=0.8)


def test_raised_surface_moves_everything_up():
    low, high = (smooth_earth_loss_db(equator(0.0, 100.0 + h), equator(90e3, 100.0 + h), 1.0, surface_height_m=h) for h in (0.0, 2000.0))
    assert high[0][0] == pytest.approx(low[0][0], abs=0.1)
    assert high[1][0] == pytest.approx(low[1][0], abs=1.0)
    _, through = smooth_earth_loss_db(equator(0.0, 3e3), equator(np.pi * A, 3e3), 1.0, surface_height_m=2000.0)
    assert through[0] == pytest.approx(-A - 2000.0, abs=1.0)


def test_unusable_end_points_are_refused():
    good = equator(0.0, 100.0)
    with pytest.raises(ValueError, match="finite"):
        smooth_earth_loss_db(np.full((1, 3), np.nan), good, 0.5)
    loss, clearance = smooth_earth_loss_db(good, good, 0.5)
    assert loss[0] == 0.0
    assert clearance[0] == pytest.approx(100.0, abs=1e-3)


def test_setting_satellite_fades_through_the_horizon():
    t = np.linspace(0.0, 30.0, 31)
    pairs = [low_satellite(0.6 - 0.05 * x, 30.0) for x in t]
    tx, rx = (np.array([p[i] for p in pairs]) for i in (0, 1))
    delay = np.linalg.norm(tx - rx, axis=-1) / C_LIGHT_MPS
    from torchsig.world.orbits.lighttime import rotate_earth

    los = PathTrack("los", "p", t, delay, np.ones(31, complex))
    out = EarthOcclusion().apply(los, carrier_hz=1.6e9, tx_ecef=rotate_earth(tx, -delay), rx_ecef=rx)
    assert out.gain[0] == 1.0
    assert out.info["earth"]["peak_loss_db"] > 60.0
    np.testing.assert_allclose(CubicSpline(out.t_s, out.delay_s)(t), delay, atol=1e-16)
    x = np.linspace(0, 30, 701)
    direct = 10 ** (-smooth_earth_loss_db(CubicSpline(t, tx)(x), CubicSpline(t, rx)(x), C_LIGHT_MPS / 1.6e9)[0] / 20)
    assert np.max(np.abs(CubicSpline(out.t_s, out.gain.real)(x) - direct)) < 5e-3
    assert EarthOcclusion.handles_earth_blockage
    ground = PathTrack("ground", "g", t, delay, np.ones(31, complex))
    assert EarthOcclusion().apply(ground, carrier_hz=1.6e9, tx_ecef=tx, rx_ecef=rx) is ground


def test_a_track_that_is_dark_throughout_is_resolved_relative_to_its_own_level():
    """Aircraft receding from 150 to 450 km at 3 GHz: 92 dB of loss at best, so an error of 1e-3 of free space hides it all."""
    from torchsig.world.orbits.lighttime import light_time

    class Receding:
        def state_ecef(self, t_s):
            t = np.atleast_1d(t_s)
            return np.concatenate([equator(150e3 + 250.0 * x, 300.0) for x in t]), np.zeros((t.size, 3))

    tx, rx = Receding(), StaticTrajectory(tuple(equator(0.0, 20.0)[0]))
    t = np.linspace(0.0, 1200.0, 21)
    lt = light_time(tx, rx, t)
    out = EarthOcclusion().apply(PathTrack("los", "p", t, lt.delay_s, np.ones(21, complex)), carrier_hz=3e9, tx_ecef=tx.state_ecef(t - lt.delay_s)[0], rx_ecef=lt.rx_ecef)
    x = np.linspace(0.0, 1200.0, 2001)
    want = 10 ** (-smooth_earth_loss_db(tx.state_ecef(x)[0], rx.state_ecef(x)[0], C_LIGHT_MPS / 3e9)[0] / 20)
    assert want.max() < 1e-4
    assert np.max(np.abs(CubicSpline(out.t_s, out.gain)(x) - want)) < 3e-3 * want.max()


# --------------------------------------------------------------------------------------------------------------- meteors
ORIGIN = (35.0, -100.0, 0.0)
FC = 50e6
LAM = C_LIGHT_MPS / FC


def node(e):
    return StaticTrajectory(tuple(enu_to_ecef(np.array([e, 0.0, 0.0]), ORIGIN)))


def overhead_trail(**kw):
    """Trail at 95 km crossing the mid-plane horizontally and at right angles to the baseline, specular at its centre."""
    v = 40e3
    start = enu_to_ecef(np.array([0.0, -8e3, 95e3]), ORIGIN)
    return MeteorTrail(tuple(start), tuple(enu_to_ecef(np.array([0.0, v, 0.0]), ORIGIN, vector=True)), 0.1, **{"electrons_per_m": 1e13, "length_m": 16e3, "initial_radius_m": 0.0, "diffusion_m2_s": 4.0, **kw})


def test_meteor_echo_matches_mckinley_forward_scatter_equation():
    """Mean received power of an underdense trail (McKinley 1961, eq. 9-3), its decay constant and the Fresnel overshoot."""
    tx, rx, q, d = node(-400e3), node(400e3), 1e13, 4.0
    trk = meteor_track(overhead_trail(), tx, rx, t_start_s=0.0, t_stop_s=1.2, carrier_hz=FC)
    p = np.array([0.0, 0.0, 95e3])
    r1 = r2 = np.linalg.norm(p - [400e3, 0, 0])
    cos_phi = 95e3 / r1  # half the forward-scatter angle; trail perpendicular to the plane of propagation (beta = 90 deg)
    sigma_e = 4 * np.pi * 2.8179403262e-15**2
    p0 = LAM**3 * sigma_e * q**2 / (64 * np.pi**3 * r1 * r2 * (r1 + r2))  # sin^2(gamma) left out, as documented
    tau = LAM**2 / (32 * np.pi**2 * d * cos_phi**2)
    assert trk.info["power_decay_time_s"] == pytest.approx(tau, rel=0.01)
    assert trk.info["specular_time_s"] == pytest.approx(0.3, abs=2e-3)
    late = np.linspace(0.6, 1.1, 200)
    power = np.abs(CubicSpline(trk.t_s, trk.gain)(late)) ** 2
    fit = np.polyfit(late - trk.info["specular_time_s"], np.log(power), 1)
    assert -1 / fit[0] == pytest.approx(tau, rel=0.02)
    assert np.exp(fit[1]) == pytest.approx(p0, rel=0.05)


def test_meteor_buildup_matches_brute_force_electron_sum():
    trail, tx, rx = overhead_trail(diffusion_m2_s=1e-9), node(-300e3), node(500e3)
    trk = meteor_track(trail, tx, rx, t_start_s=0.05, t_stop_s=0.45, carrier_hz=FC)
    ends = [n.state_ecef(np.zeros(1))[0][0] for n in (tx, rx)]
    along = unit(trail.velocity_ecef_mps)
    middle = np.asarray(trail.start_ecef_m) + 8e3 * along
    shortest = sum(np.linalg.norm(middle - e) for e in ends)  # the track's delay adds the 1 m Sagnac term, which is common to all electrons
    for t in (0.2, 0.3, 0.33, 0.4):
        k = np.argmin(np.abs(trk.t_s - t))
        head = 40e3 * (trk.t_s[k] - 0.1 - np.linalg.norm(np.asarray(trail.start_ecef_m) - ends[1]) / C_LIGHT_MPS)
        s = np.linspace(0.0, head, 40_001)
        points = np.asarray(trail.start_ecef_m) + s[:, None] * along
        r1, r2 = (np.linalg.norm(points - e, axis=-1) for e in ends)
        total = 1e13 * trapezoid(np.exp(-2j * np.pi * (r1 + r2 - shortest) / LAM) / (r1 * r2), s)
        want = -LAM * 2.8179403262e-15 / (4 * np.pi) * total
        assert abs(trk.gain[k] - want) < 0.02 * np.abs(trk.gain).max()


@pytest.mark.parametrize("north_m", [-46e3, 10e3])
def test_trail_that_misses_the_specular_point_ages_from_its_own_formation(north_m):
    """Against a sum of electrons that each diffuse from their own birth; the trail ends 30 km short of the point or starts 10 km past it."""
    start = tuple(enu_to_ecef(np.array([0.0, north_m, 95e3]), ORIGIN))
    trail, tx, rx = overhead_trail(), node(-400e3), node(400e3)
    trail = MeteorTrail(start, trail.velocity_ecef_mps, 0.1, 1e13, length_m=16e3, initial_radius_m=0.0, diffusion_m2_s=4.0)
    trk = meteor_track(trail, tx, rx, t_start_s=0.0, t_stop_s=1.2, carrier_hz=FC)
    s = np.linspace(0.0, 16e3, 40_001)
    points = np.asarray(start) + s[:, None] * unit(trail.velocity_ecef_mps)
    a, b = (points - n.state_ecef(np.zeros(1))[0][0] for n in (tx, rx))
    r1, r2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ks2 = (2 * np.pi / LAM) ** 2 * np.sum((a / r1[:, None] + b / r2[:, None]) ** 2, axis=-1)
    phasor = np.exp(-2j * np.pi * (r1 + r2) / LAM)
    want = [abs(trapezoid(phasor * np.exp(-4.0 * ks2 * (t - r2 / C_LIGHT_MPS - 0.1 - s / 40e3)), s)) for t in (0.6, 1.0)]
    got = np.abs(CubicSpline(trk.t_s, trk.gain)([0.6, 1.0]))
    assert 20 * np.log10(got[0] / got[1]) == pytest.approx(20 * np.log10(want[0] / want[1]), abs=0.5)
    if north_m > 0:
        level = LAM * 2.8179403262e-15 * 1e13 / (4 * np.pi * r1.mean() * r2.mean()) * np.array(want)
        np.testing.assert_allclose(20 * np.log10(got / level), 0.0, atol=2.0)


def test_meteor_wind_doppler_and_validation():
    wind = tuple(enu_to_ecef(np.array([0.0, 0.0, 30.0]), ORIGIN, vector=True))
    trk = meteor_track(overhead_trail(wind_ecef_mps=wind), node(-400e3), node(400e3), t_start_s=0.3, t_stop_s=0.8, carrier_hz=FC)
    rate = CubicSpline(trk.t_s, trk.delay_s)(0.5, 1)
    r = np.hypot(400e3, 95e3)
    assert -FC * rate == pytest.approx(-2 * 30.0 * 95e3 / r / LAM, rel=0.03)  # rising trail recedes from both ends
    # published relation: 0.067 * 95 - 1.6 = 4.765 -> 5.8 m^2/s
    assert ambipolar_diffusion_m2_s(95e3) == pytest.approx(5.82, abs=0.01)
    with pytest.raises(ValueError, match="underdense"):
        overhead_trail(electrons_per_m=1e16)


def test_meteor_below_the_horizon_is_not_heard():
    """A trail at 95 km is seen out to about 1100 km from each end, not from 2000 km."""
    trail, kw = overhead_trail(), {"t_start_s": 0.0, "t_stop_s": 0.6, "carrier_hz": FC}
    half = np.degrees(np.array([900e3, 2000e3]) / A) / np.cos(np.radians(35.0))
    for lon, seen in zip(half, (True, False)):
        ends = [StaticTrajectory(tuple(lla_to_ecef(np.array([35.0, -100.0 + s * lon, 10.0])))) for s in (-1, 1)]
        free, real = (np.abs(meteor_track(trail, *ends, earth=e, **kw).gain).max() for e in (None, EarthOcclusion()))
        assert (real == pytest.approx(free, rel=1e-6)) if seen else (real < 1e-3 * free)
    assert MeteorScatter((trail,)).earth is not None


def test_meteor_initial_radius_effect():
    """Gaussian trail of radius r0: amplitude exp(-(pi r0 (2 cos phi) / lambda)^2), McKinley's 8 pi^2 r0^2 / (lambda^2 sec^2 phi) in power."""
    thin, thick = (meteor_track(overhead_trail(initial_radius_m=r), node(-400e3), node(400e3), t_start_s=0.0, t_stop_s=0.6, carrier_hz=FC) for r in (0.0, 1.5))
    cos_phi = 95e3 / np.hypot(400e3, 95e3)
    loss = np.abs(thick.gain).max() / np.abs(thin.gain).max()
    assert loss == pytest.approx(np.exp(-4 * np.pi**2 * 1.5**2 * cos_phi**2 / LAM**2), rel=5e-3)


def test_meteor_echo_keeps_the_handedness_of_a_dipole():
    """Free electrons re-radiate the transverse field: circular co and cross amplitudes (1 + cos chi)/2 and (1 - cos chi)/2."""
    from torchsig.world.antennas import Isotropic
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    class Tone:
        sample_rate_hz = 1e4

        def read(self, start, count):
            return np.ones(count, complex)

    level = {}
    for sense in ("RHCP", "LHCP"):
        tx = Transmitter("tx", node(-300e3), Tone(), FC, 1e3, antenna=Isotropic("RHCP"))
        rx = Receiver("rx", node(300e3), (Channel(FC, 1e4),), antenna=Isotropic(sense))
        paths = WorldScene(SimEpoch(1_450_000_000), [tx], [rx], duration_s=0.6, scatter_models=(MeteorScatter((overhead_trail(),), earth=None),)).tracks("tx", "rx")
        level[sense] = np.abs(next(p for p in paths if p.path_id == "meteor0").gain).max()
    chi = 2 * np.arctan2(95e3, 300e3)
    assert level["LHCP"] / level["RHCP"] == pytest.approx((1 - np.cos(chi)) / (1 + np.cos(chi)), rel=0.02)


def test_meteor_scatter_model_in_a_world_scene():
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    class Tone:
        sample_rate_hz = 1e4

        def read(self, start, count):
            return np.ones(count, complex)

    scene = WorldScene(SimEpoch(1_450_000_000), [Transmitter("tx", node(-700e3), Tone(), FC, 1e3)], [Receiver("rx", node(700e3), (Channel(FC, 1e4),))], duration_s=0.6, scatter_models=(MeteorScatter((overhead_trail(),)),))
    assert [x.path_id for x in scene.tracks("tx", "rx")] == ["meteor0"]


def test_blocked_scene_link_keeps_its_diffracted_level():
    """Without the effect a scene drops a link beyond the horizon; with it the path survives, faded by the diffraction loss."""
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    class Tone:
        sample_rate_hz = 1e4

        def read(self, start, count):
            return np.ones(count, complex)

    ends = [StaticTrajectory(tuple(equator(x, 100.0)[0])) for x in (0.0, 90e3)]
    kw = {"epoch": SimEpoch(1_450_000_000), "transmitters": [Transmitter("tx", ends[0], Tone(), 300e6, 1e3)], "receivers": [Receiver("rx", ends[1], (Channel(300e6, 1e4),))], "duration_s": 0.05}
    assert WorldScene(**kw).tracks("tx", "rx") == ()
    (trk,) = WorldScene(**kw, effects=(EarthOcclusion(),)).tracks("tx", "rx")
    lam = C_LIGHT_MPS / 300e6
    free = lam / (4 * np.pi * trk.delay_s[0] * C_LIGHT_MPS)
    assert -20 * np.log10(abs(trk.gain[0]) / free) == pytest.approx(fock_loss_db(90e3, 100, 100, 4 / 3 * A, lam), abs=0.8)
