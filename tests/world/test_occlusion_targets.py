"""Bistatic targets: radar equation, Doppler from path length, blade flash, forward lobe and Swerling statistics."""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.stats import chi2, kstest

from torchsig.world.antennas import FixedAttitude
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory
from torchsig.world.frames import enu_to_ecef
from torchsig.world.occlusion import silhouettes as sil
from torchsig.world.occlusion.earth import EarthOcclusion
from torchsig.world.occlusion.forward_scatter import OcclusionEffect
from torchsig.world.occlusion.targets import TARGET_KINDS, EllipsoidRCS, ScatteringCentre, Swerling, Target, TargetScatter, make_target, target_tracks, two_leg
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path

ORIGIN = (35.0, -100.0, 300.0)


class Straight:
    def __init__(self, p0, v):
        self.p0, self.v = np.asarray(p0, float), np.asarray(v, float)

    def state_ecef(self, t_s):
        t = np.atleast_1d(t_s)
        return enu_to_ecef(self.p0 + np.outer(t, self.v), ORIGIN), enu_to_ecef(np.tile(self.v, (t.size, 1)), ORIGIN, vector=True)


def fixed(e, n, u):
    return StaticTrajectory(tuple(enu_to_ecef(np.array([e, n, u], float), ORIGIN)))


TX, RX = fixed(30e3, 0, 100), fixed(0, 0, 10)
FC = 600e6
LAM = C_LIGHT_MPS / FC


def test_point_target_power_delay_and_doppler():
    """Radar equation, two-way delay and Doppler -(d/dt)(r1 + r2)/lambda from plain vector geometry."""
    p, v = np.array([12e3, 9e3, 6e3]), np.array([-150.0, 120.0, 5.0])
    target = Target(sil.sphere(1.0), Straight(p, v), (ScatteringCentre((0, 0, 0), 25.0),))
    trk = target_tracks(target, TX, RX, t_start_s=-1.0, t_stop_s=1.0, carrier_hz=FC, forward=False)[0]
    d1, d2 = p - [30e3, 0, 100], p - [0, 0, 10]
    r1, r2 = np.linalg.norm(d1), np.linalg.norm(d2)
    at = lambda y: CubicSpline(trk.t_s, y)(0.0)
    assert at(trk.delay_s) * C_LIGHT_MPS == pytest.approx(r1 + r2, abs=0.05)  # 0.03 m: motion during the return leg
    power = LAM**2 * 25.0 / ((4 * np.pi) ** 3 * r1**2 * r2**2)
    assert abs(at(trk.gain)) ** 2 == pytest.approx(power, rel=1e-4)
    doppler = -(v @ d1 / r1 + v @ d2 / r2) / LAM
    assert -FC * CubicSpline(trk.t_s, trk.delay_s)(0.0, 1) == pytest.approx(doppler, rel=1e-4)
    np.testing.assert_allclose(np.ptp(np.unwrap(np.angle(trk.gain))), 0.0, atol=1e-9)  # no Doppler hidden in the gain
    assert trk.info["bistatic_deg"][0] == pytest.approx(np.degrees(np.arccos(-d1 @ -d2 / r1 / r2)), abs=2.0)


def test_two_leg_delay_of_a_fast_target_in_the_inertial_frame():
    """Orbital speed at 900 km: the target moves 21 m during the return leg, so the outward leg must end where it was then."""
    omega = 7.2921151467e-5
    path = Straight((2e5, 3e5, 9e5), (7000.0, -1500.0, 200.0))

    def at(node, t):
        a = omega * t
        return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ node.state_ecef(np.array([t]))[0][0]

    for t in (0.0, 0.3):
        hit = sent = t
        for _ in range(10):
            hit = t - np.linalg.norm(at(path, hit) - at(RX, t)) / C_LIGHT_MPS
        for _ in range(10):
            sent = hit - np.linalg.norm(at(TX, sent) - at(path, hit)) / C_LIGHT_MPS
        leg = two_leg(TX, path, RX, np.array([t]))
        assert leg.delay_s[0] == pytest.approx(t - sent, abs=1e-14)
        assert leg.scatter_time_s[0] == pytest.approx(hit, abs=1e-14)


def test_ellipsoid_rcs_limits():
    n = np.eye(3)
    np.testing.assert_allclose(EllipsoidRCS((2.0, 2.0, 2.0))(n), np.pi * 4.0)
    # end-on prolate body: pi b^4 / a^2; broadside: pi a^2 b^2 c^2 / b^4 = pi a^2
    np.testing.assert_allclose(EllipsoidRCS((5.0, 1.0, 1.0))(n), [np.pi / 25, np.pi * 25, np.pi * 25])


def polar_line(target_attitude, axes, path):
    """Echo of an ellipsoid between two stations on the Earth's axis, where no rotation of the Earth bends the path.

    The middle knot hears the target as it was at t = 0.
    """
    middle = 10e3 / C_LIGHT_MPS
    station = [StaticTrajectory((0.0, 0.0, z)) for z in (6.40e6, 6.42e6)]
    target = Target(sil.sphere(1.0), path, (ScatteringCentre((0, 0, 0), EllipsoidRCS(axes)),), target_attitude)
    return target_tracks(target, station[1], station[0], t_start_s=middle - 0.1, t_stop_s=middle + 0.1, carrier_hz=FC, forward=False)[0]


class Crossing:
    """10 km from both stations, crossing the axis at t = 0 along ECEF x."""

    def state_ecef(self, t_s):
        t = np.round(np.atleast_1d(t_s), 12)  # on the line exactly, not within rounding, at the middle knot
        return np.stack([100.0 * t, 0.0 * t, np.full(t.size, 6.41e6)], axis=1), np.tile([100.0, 0.0, 0.0], (t.size, 1))


class Upright:
    def rotation(self, t_s, pos_ecef, vel_ecef):
        return np.tile(np.eye(3), (np.size(t_s), 1, 1))


def test_ellipsoid_exactly_in_line_with_both_stations():
    """No bisector exists; the reflection next to the line is the same on every side only for a body round about the line."""
    still = StaticTrajectory((0.0, 0.0, 6.41e6))
    for axes in ((2.0, 2.0, 2.0), (1.0, 1.0, 5.0), (5.0, 5.0, 1.0)):
        beside = float(EllipsoidRCS(axes)(np.array([[0.6, 0.8, 1e-9]]))[0])
        got = polar_line(Upright(), axes, still)
        assert got.info["rcs_m2"] == pytest.approx(beside, rel=1e-6)
        np.testing.assert_allclose(np.abs(got.gain) ** 2, LAM**2 * beside / ((4 * np.pi) ** 3 * 10e3**4), rtol=1e-6)
    with pytest.raises(ValueError, match="in one line"):
        polar_line(Upright(), (5.0, 1.0, 1.0), still)


def test_ellipsoid_crossing_the_line_between_the_stations():
    """The bisector lies along the motion just before and just after, so that is the value on the line too."""
    legs = two_leg(StaticTrajectory((0.0, 0.0, 6.42e6)), Crossing(), StaticTrajectory((0.0, 0.0, 6.40e6)), np.array([10e3 / C_LIGHT_MPS]))
    assert np.linalg.norm(legs.scattered - legs.incident) < 1e-12  # the case exists
    gain = np.abs(polar_line(Upright(), (5.0, 1.0, 1.0), Crossing()).gain)
    along_motion = np.pi * 25.0 / 5.0**4
    np.testing.assert_allclose(gain**2, LAM**2 * along_motion / ((4 * np.pi) ** 3 * 10e3**4), rtol=1e-3)


@pytest.mark.parametrize("kind", ["helicopter", "quadrotor", "light_aircraft"])
def test_blade_track_equals_sum_of_moving_points(kind):
    """Blade track (delay + sinc gain) against a brute-force coherent sum of 201 points on the moving blade."""
    fc = 2.4e9 if kind == "quadrotor" else FC
    lam = C_LIGHT_MPS / fc
    base, tx, rx = Straight((5e3, 3e3, 500.0), (3.0, 40.0, 0.0)), TX, RX
    target = make_target(kind, base, attitude=FixedAttitude(yaw_deg=20.0))
    trk = next(x for x in target_tracks(target, tx, rx, t_start_s=0.0, t_stop_s=0.05, carrier_hz=fc) if x.path_id.endswith("mover0/blade0"))
    rotor = target.body.movers[0]
    t = np.linspace(0.0, 0.05, 400)
    centre = two_leg(tx, base, rx, t)
    rot = FixedAttitude(yaw_deg=20.0).rotation(t, *base.state_ecef(t))
    q = np.einsum("nji,nj->ni", rot, centre.scattered - centre.incident)  # -gradient of the path length, body axes
    ends = rotor.lines(centre.scatter_time_s)[0]
    u = (np.arange(201) + 0.5) / 201
    points = ends[:, :1] * (1 - u)[None, :, None] + ends[:, 1:] * u[None, :, None]
    field = np.mean(np.exp(2j * np.pi / lam * np.einsum("nj,nkj->nk", q, points)), axis=1)
    brute = field * lam * np.sqrt(rotor.peak_rcs_m2(lam)) / ((4 * np.pi) ** 1.5 * centre.r1_m * centre.r2_m)
    rel = CubicSpline(trk.t_s, trk.gain)(t) * np.exp(-2j * np.pi * fc * (CubicSpline(trk.t_s, trk.delay_s)(t) - centre.delay_s))
    assert np.max(np.abs(rel - brute)) < 0.03 * np.max(np.abs(brute))
    assert trk.info["far_field"]
    assert trk.kind == "micro"


def test_tip_doppler_of_a_hovering_rotor():
    """Monostatic, edge-on: the tip reaches 2 v_tip / lambda (the root 2 v_root / lambda)."""
    node = fixed(0, 0, 0)
    heli = make_target("helicopter", Straight((0.0, 8e3, 0.0), (0, 0, 0)))
    trk = next(x for x in target_tracks(heli, node, node, t_start_s=0.0, t_stop_s=0.16, carrier_hz=FC, forward=False) if "mover0/blade0" in x.path_id)
    rotor = heli.body.movers[0]
    tip, root = (4 * np.pi * rotor.rate_hz * r / LAM for r in (rotor.radius_m, rotor.root_radius_m))
    assert trk.info["tip_doppler_hz"] == pytest.approx(tip - root, rel=0.02)
    middle = np.abs(FC * CubicSpline(trk.t_s, trk.delay_s)(np.linspace(0, 0.16, 4000), 1)).max()
    assert middle == pytest.approx((tip + root) / 2, rel=0.01)


def test_forward_track_is_the_far_field_of_the_occlusion_effect():
    """Two independent routes (Fourier pattern on its own path; Fresnel boundary integral on the direct path) give one field."""
    fc, look = 1575.42e6, np.array([0.0, 0.5, np.sqrt(0.75)])
    sat, rx = Straight(look * 2.2e7, (0, 0, 0)), fixed(0, 0, 0)
    body, path = sil.airliner(), Straight(look * 2.0e5, (400.0, 0.0, 0.0))
    t = np.linspace(-3.0, 3.0, 9)
    lt = light_time(sat, rx, t)
    los = PathTrack("los", "los", t, lt.delay_s, (C_LIGHT_MPS / fc / (4 * np.pi * lt.delay_s * C_LIGHT_MPS)).astype(complex))
    seen = OcclusionEffect(body, path, tolerance=2e-5).apply(los, carrier_hz=fc, tx_ecef=sat.state_ecef(t - lt.delay_s)[0], rx_ecef=lt.rx_ecef)
    fwd = target_tracks(Target(body, path, ()), sat, rx, t_start_s=-3.0, t_stop_s=3.0, carrier_hz=fc)
    assert [x.kind for x in fwd] == ["forward"]
    x = np.linspace(-3.0, 3.0, 2001)
    direct, delay = CubicSpline(t, los.gain)(x), CubicSpline(t, los.delay_s)(x)
    rel = CubicSpline(fwd[0].t_s, fwd[0].gain)(x) / direct * np.exp(-2j * np.pi * fc * (CubicSpline(fwd[0].t_s, fwd[0].delay_s)(x) - delay))
    occluded = CubicSpline(seen.t_s, seen.gain)(x) / direct - 1.0
    assert np.max(np.abs(occluded)) > 5e-3
    assert np.max(np.abs(rel - occluded)) < 0.02 * np.max(np.abs(occluded))


def test_forward_track_says_when_it_is_used_too_close():
    """An airliner 3 km up a Ku link is far inside its own near field, where the Fraunhofer field exceeds the direct signal."""
    look, fc = np.array([0.0, 0.5, np.sqrt(0.75)]), 11.7e9
    for distance, good in ((3e3, False), (2e6, True)):
        fwd = target_tracks(Target(sil.airliner(), Straight(look * distance, (100.0, 0, 0)), ()), Straight(look * 2.2e7, (0, 0, 0)), fixed(0, 0, 0), t_start_s=0, t_stop_s=0.01, carrier_hz=fc)[0]
        assert fwd.info["far_field"] is good
        direct = C_LIGHT_MPS / fc / (4 * np.pi * 2.2e7)
        assert (np.abs(fwd.gain).max() < direct) == good


def test_target_on_the_far_side_of_the_earth():
    """A satellite below the antipodal horizon lights nothing, instead of stopping the simulation."""
    antipode = StaticTrajectory(tuple(-3.2 * np.array(RX.position_ecef_m)))
    trk = target_tracks(make_target("airliner", Straight((5e3, 0, 9e3), (0, 200.0, 0))), antipode, RX, t_start_s=0, t_stop_s=0.01, carrier_hz=FC, forward=False, earth=EarthOcclusion())[0]
    assert np.abs(trk.gain).max() < 1e-25


def test_blade_track_says_when_the_blade_is_too_close():
    """A 48.5 m turbine blade needs L^2/8 (1/r1 + 1/r2) < lambda/16: 18.8 km at 600 MHz seen from one place."""
    for distance, good in ((17e3, False), (20.5e3, True)):
        node = fixed(0, 0, 0)
        turbine = make_target("wind_turbine", Straight((0.0, distance, 0.0), (0, 0, 0)))
        assert target_tracks(turbine, node, node, t_start_s=0.0, t_stop_s=0.01, carrier_hz=FC, forward=False)[-1].info["far_field"] is good


def test_total_scatter_rises_smoothly_into_the_forward_lobe():
    """RCS against bistatic angle: GO sphere value at the side, 4 pi A^2 / lambda^2 at 180 degrees, sidelobes shrinking between."""
    a = 3.0
    r = 2e4
    ang = np.radians(np.array([60.0, 178.0, 179.5, 180.0]))
    peak = 4 * np.pi * (np.pi * a * a) ** 2 / LAM**2
    out = []
    for beta in ang:
        tx = fixed(r * np.sin(beta), r * np.cos(beta), 5e3)
        target = Target(sil.sphere(a), Straight((0, 0, 5e3), (0.01, 0, 0)), (ScatteringCentre((0, 0, 0), EllipsoidRCS((a, a, a))),))
        trk = target_tracks(target, tx, fixed(0, r, 5e3), t_start_s=0, t_stop_s=0.1, carrier_hz=FC)
        out.append([np.mean(np.abs(x.gain) ** 2) * (4 * np.pi) ** 3 * r**4 / LAM**2 for x in trk])
    out = np.array(out)
    np.testing.assert_allclose(out[:, 0], np.pi * a * a, rtol=1e-3)
    assert out[3, 1] == pytest.approx(peak, rel=1e-3)
    # Airy pattern of a disk, [2 J1(x)/x]^2 with x = k a sin(theta)
    from scipy.special import j1

    x = 2 * np.pi / LAM * a * np.sin(np.pi - ang[1:3])
    np.testing.assert_allclose(out[1:3, 1] / peak, (2 * j1(x) / x) ** 2, rtol=5e-3)
    assert out[0, 1] < 0.1 * np.pi * a * a
    # 60 degrees off the forward direction, summed over two lobes: Airy pattern times the Huygens factor ((1 + cos)/2)^2
    side, exact = [], []
    for beta in np.radians(np.linspace(115.0, 125.0, 41)):
        trk = target_tracks(Target(sil.sphere(a), Straight((0, 0, 5e3), (0.01, 0, 0)), ()), fixed(r * np.sin(beta), r * np.cos(beta), 5e3), fixed(0, r, 5e3), t_start_s=0, t_stop_s=0.1, carrier_hz=FC)[0]
        side.append(np.mean(np.abs(trk.gain) ** 2) * (4 * np.pi) ** 3 * r**4 / LAM**2)
        x = 2 * np.pi / LAM * a * np.sin(beta)
        exact.append(peak * (2 * j1(x) / x) ** 2 * (0.5 * (1 - np.cos(beta))) ** 2)
    assert np.sum(side) == pytest.approx(np.sum(exact), rel=0.03)


@pytest.mark.parametrize(("case", "dof"), [(1, 2), (2, 2), (3, 4), (4, 4)])
def test_swerling_distribution_and_memory(case, dof):
    """Exponential (1, 2) and four-degree chi-square (3, 4) RCS with unit mean; field correlation 1/e at sqrt(6)/pi T."""
    draws = np.array([Swerling(case).power(np.array([3.7]), 0.5, seed)[0] for seed in range(3000)])
    assert draws.mean() == pytest.approx(1.0, abs=0.06)
    assert kstest(draws, chi2(dof, scale=1 / dof).cdf).pvalue > 1e-3
    lag = np.sqrt(6) / np.pi * 0.5  # |rho|^2 = exp(-2) for the power of case 2
    pair = np.array([Swerling(case).power(np.array([0.0, lag]), 0.5, seed) for seed in range(3000)])
    assert np.corrcoef(pair.T)[0, 1] == pytest.approx(np.exp(-2.0), abs=0.06)
    assert Swerling(case).power(np.array([lag]), 0.5, 7)[0] == pytest.approx(Swerling(case).power(np.array([0.0, lag]), 0.5, 7)[1], rel=1e-12)


def test_swerling_scales_power_not_amplitude():
    """Echo power over many slow draws is exponential about the steady echo."""
    at = lambda sw, seed=0: target_tracks(Target(sil.sphere(1.0), Straight((5e3, 3e3, 2e3), (0, 0, 0)), (ScatteringCentre((0, 0, 0), 1.0),), swerling=sw), TX, RX, t_start_s=0, t_stop_s=0.01, carrier_hz=FC, forward=False, seed=seed)[0].gain[0]
    power = np.array([abs(at(Swerling(1), s)) ** 2 for s in range(250)]) / abs(at(Swerling(0))) ** 2
    assert kstest(power, chi2(2, scale=0.5).cdf).pvalue > 1e-3


def test_swerling_time_scales():
    """Aspect-driven decorrelation lambda/(2 D omega) of a yawing monostatic target; slow cases hold one draw."""
    from torchsig.world.antennas import SwingAttitude

    node, body = fixed(0, 0, 0), sil.box(20.0, 20.0, 1.0)
    base = dict(body=body, trajectory=Straight((0.0, 9e3, 0.0), (0, 0, 0)), centres=(ScatteringCentre((0, 0, 0), 1.0),), attitude=SwingAttitude(spin_rate_hz=0.02))
    kw = dict(t_start_s=0.0, t_stop_s=1.0, carrier_hz=FC, forward=False)
    fast = target_tracks(Target(**base, swerling=Swerling(2)), node, node, **kw)[0]
    assert fast.info["decorrelation_time_s"] == pytest.approx(LAM / (2 * (2 * body.extent_m) * 2 * np.pi * 0.02), rel=0.01)
    assert np.std(np.abs(fast.gain)) > 0.1 * np.mean(np.abs(fast.gain))
    slow = [target_tracks(Target(**base, swerling=Swerling(1)), node, node, seed=s, **kw)[0] for s in (1, 1, 2)]
    assert np.ptp(np.abs(slow[0].gain)) < 1e-9 * np.abs(slow[0].gain[0])
    assert abs(slow[0].gain[0]) == abs(slow[1].gain[0]) != abs(slow[2].gain[0])
    with pytest.raises(ValueError, match="case"):
        Swerling(5)


@pytest.mark.parametrize("kind", sorted(TARGET_KINDS))
def test_every_builtin_target_renders(kind):
    class Tone:
        sample_rate_hz = 1e5

        def read(self, start, count):
            return np.ones(count, complex)

    tracks = target_tracks(make_target(kind, Straight((5e3, 3e3, 900.0), (0.0, 30.0, 0.0))), TX, RX, t_start_s=-0.001, t_stop_s=0.021, carrier_hz=FC)
    movers = {"helicopter": 5, "quadrotor": 8, "light_aircraft": 2, "bird": 2, "wind_turbine": 3}
    assert sum(x.kind == "micro" for x in tracks) == movers.get(kind, 0)
    for trk in tracks:
        y = render_path(Tone(), trk, tx_carrier_hz=FC, rx_center_hz=FC, rx_rate_hz=1e5, start_index=0, num_samples=2000)[0]
        assert np.max(np.abs(y)) <= np.max(np.abs(trk.gain)) * 1.05  # flashes peak between knots
        assert np.all(np.isfinite(y))


def test_aircraft_scatter_beyond_the_horizon():
    """Transmitter and receiver 400 km apart cannot see each other; an airliner at 11 km midway sees both, one at 200 m neither."""
    tx, rx = (StaticTrajectory(tuple(enu_to_ecef(np.zeros(3), (35.0, lon, 100.0)))) for lon in (-102.2, -97.8))
    earth = EarthOcclusion()
    assert 20 * np.log10(earth.leg_amplitude(tx.state_ecef(0.0)[0], rx.state_ecef(0.0)[0], LAM)[0]) < -80.0
    level = {}
    for height in (11_000.0, 200.0):
        flight = Straight((0.0, 0.0, height - 300.0), (0.0, 200.0, 0.0))
        for shade in (None, earth):
            trk = target_tracks(Target(sil.airliner(), flight, (ScatteringCentre((0, 0, 0), 50.0),)), tx, rx, t_start_s=0, t_stop_s=0.5, carrier_hz=FC, forward=False, earth=shade)[0]
            level[height, shade is None] = np.mean(np.abs(trk.gain))
    assert level[11_000.0, False] == pytest.approx(level[11_000.0, True], rel=1e-6)
    assert level[200.0, False] < 1e-3 * level[200.0, True]


def test_descending_aircraft_fades_smoothly_behind_both_horizons():
    """The horizon loss needs its own knots: the echo of a steady descent is sampled only every 9 s."""
    tx, rx = (StaticTrajectory(tuple(enu_to_ecef(np.zeros(3), (35.0, lon, 100.0)))) for lon in (-102.2, -97.8))
    earth, flight = EarthOcclusion(), Straight((0.0, 0.0, 5000.0), (0.0, 0.0, -15.0))
    target = Target(sil.airliner(), flight, (ScatteringCentre((0, 0, 0), 50.0),))
    free, faded = (target_tracks(target, tx, rx, t_start_s=0, t_stop_s=300.0, carrier_hz=FC, forward=False, earth=e)[0] for e in (None, earth))
    x = np.linspace(0.0, 300.0, 2001)
    mid = flight.state_ecef(x)[0]
    want = earth.leg_amplitude(tx.state_ecef(x)[0], mid, LAM) * earth.leg_amplitude(rx.state_ecef(x)[0], mid, LAM)
    assert want.max() == pytest.approx(1.0)
    assert want.min() < 1e-4
    got = CubicSpline(faded.t_s, faded.gain)(x) / CubicSpline(free.t_s, free.gain)(x)
    assert np.max(np.abs(got - want)) < 5e-3
    np.testing.assert_allclose(CubicSpline(faded.t_s, faded.delay_s)(x), CubicSpline(free.t_s, free.delay_s)(x), rtol=0, atol=1e-15)


def test_target_scatter_handedness_horizon_and_independent_links():
    """Echoes reverse circular polarisation and the forward wave keeps it; low targets are hidden; every link has its own RCS draw."""
    from torchsig.world.antennas import Isotropic
    from torchsig.world.contracts import ArrayWaveform
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    tone = ArrayWaveform(np.ones(1), 1e4, period=1)

    def tracks(target, end, rx_antenna=None, rx_name="rx", **kw):
        tx = Transmitter("tx", TX, tone, FC, 1.0, antenna=Isotropic("RHCP"))
        rx = Receiver(rx_name, end, (Channel(FC, 1e4),), antenna=rx_antenna or Isotropic("LHCP"))
        paths = WorldScene(SimEpoch(1_450_000_000), [tx], [rx], duration_s=0.01, scatter_models=(TargetScatter((target,), **kw),)).tracks("tx", rx_name)
        return {p.kind: abs(p.gain[0]) for p in paths}

    ball = Target(sil.sphere(3.0), Straight((15e3, 600.0, 3e3), (0, 0, 0)), (ScatteringCentre((0, 0, 0), 10.0),))
    left, right = (tracks(ball, RX, Isotropic(sense)) for sense in ("LHCP", "RHCP"))
    assert left["scatter"] > 1e3 * right["scatter"]
    assert right["forward"] > 1e3 * left["forward"]
    far = fixed(-400e3, 0, 100 - 400e3**2 / (2 * 6.371e6))
    low = Target(sil.sphere(3.0), Straight((15e3, 600.0, 1e3), (0, 0, 0)), ball.centres)
    assert tracks(low, far)["scatter"] < 1e-3 * tracks(low, far, earth=None)["scatter"]
    unsteady = Target(ball.body, ball.trajectory, ball.centres, swerling=Swerling(1))
    draws = [tracks(unsteady, RX, rx_name=name)["scatter"] for name in ("a", "a", "b")]
    assert draws[0] == draws[1] != draws[2]


@pytest.mark.parametrize("monostatic", [True, False])
def test_target_scatter_resolves_a_turning_antenna(monostatic):
    """6 m dish turning at 180 degrees per second: the strongest echo is the radar equation at full aperture gain, once a turn."""
    from torchsig.world.antennas import Isotropic, ParabolicDish, SwingAttitude
    from torchsig.world.contracts import ArrayWaveform
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    f, duration = 1e9, 4.0
    radar, listener, balloon = fixed(0, 0, 10), fixed(-9e3, 2e3, 10), fixed(500, 5500, 40)
    dish, turn = ParabolicDish(6.0, polarization="V"), SwingAttitude(yaw_deg=37.0, spin_rate_hz=0.5)
    tx = Transmitter("t", radar, ArrayWaveform(np.ones(1), 1e4, period=1), f, 1.0, dish, attitude=turn)
    rx = Receiver("r", radar, (Channel(f, 1e4),), dish, attitude=turn) if monostatic else Receiver("r", listener, (Channel(f, 1e4),), Isotropic("V"))
    model = TargetScatter((make_target("balloon", balloon),))
    trk = next(p for p in WorldScene(SimEpoch(1_450_000_000), [tx], [rx], duration_s=duration, scatter_models=(model,)).tracks("t", "r") if p.kind == "scatter")
    power = np.abs(CubicSpline(trk.t_s, trk.gain)(np.linspace(0.0, duration, 80_001))) ** 2
    payload = np.array([500.0, 5500.0, 20.0])  # the reflector hangs 20 m below the envelope
    r1, r2 = np.linalg.norm(payload - [0, 0, 10]), np.linalg.norm(payload - ([0, 0, 10] if monostatic else [-9e3, 2e3, 10]))
    lam = C_LIGHT_MPS / f
    aperture = 0.65 * (np.pi * 6.0 / lam) ** 2
    full = aperture ** (2 if monostatic else 1) * lam**2 * 0.01 / ((4 * np.pi) ** 3 * r1**2 * r2**2)
    assert 10 * np.log10(power.max() / full) == pytest.approx(0.0, abs=0.1)
    assert np.count_nonzero(np.diff((power > 0.5 * power.max()).astype(int)) == 1) == 2


def test_polarisation_null_is_not_resolved_down_to_rounding():
    """Two RHCP antennas see no echo of a mirror: what is left is rounding noise, which must not demand knots."""
    from torchsig.world.contracts import ArrayWaveform
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    flight = Straight((12e3, 9e3, 6e3), (-150.0, 120.0, 0.0))
    nodes = [Transmitter("t", TX, ArrayWaveform(np.ones(1), 1e4, period=1), FC, 1.0)], [Receiver("r", RX, (Channel(FC, 1e4),))]
    echoes = [k for k in WorldScene(SimEpoch(1_450_000_000), *nodes, duration_s=0.3, scatter_models=(TargetScatter((make_target("airliner", flight),)),)).tracks("t", "r") if k.kind == "scatter"]
    assert max(np.abs(k.gain).max() for k in echoes) < 1e-20
    assert max(k.t_s.size for k in echoes) < 1000


def test_target_scatter_in_a_world_scene():
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    class Tone:
        sample_rate_hz = 1e5

        def read(self, start, count):
            return np.ones(count, complex)

    flight = Straight((12e3, 9e3, 6e3), (-150.0, 120.0, 0.0))
    scene = WorldScene(
        SimEpoch(1_450_000_000),
        [Transmitter("tv", TX, Tone(), FC, 1e4)],
        [Receiver("rx", RX, (Channel(FC, 1e5),))],
        duration_s=0.05,
        scatter_models=(TargetScatter((make_target("airliner", flight),)),),
    )
    kinds = [x.kind for x in scene.tracks("tv", "rx")]
    assert kinds.count("scatter") == len(TARGET_KINDS["airliner"][1])
    assert kinds.count("forward") == 1
    assert scene.capture("rx").iq.shape[-1] == 5000
