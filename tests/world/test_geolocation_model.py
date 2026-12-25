"""Observation model against exact inertial light-time geometry, closed-form limits and direct quadrature."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory
from torchsig.world.frames import OMEGA_EARTH_RAD_S, ecef_to_lla, enu_to_ecef, lla_to_ecef
from torchsig.world.geolocation import Receivers, exponential_excess_delay, make_state, observe, predict, residual, stack, tdoa_covariance, track_tdoa_fdoa

ORIGIN = (35.0, -100.0, 300.0)


def spin(p, theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])


def exact_arrival(s0, vs, r0, vr, te):
    """Reception time of an emission at ``te``: root of the light-time equation in a non-rotating frame."""
    src = spin(s0 + vs * te, OMEGA_EARTH_RAD_S * te)
    return brentq(lambda t: np.linalg.norm(spin(r0 + vr * t, OMEGA_EARTH_RAD_S * t) - src) - C_LIGHT_MPS * (t - te), te, te + 0.3, xtol=1e-16, rtol=1e-15)


def exact_tdoa(s0, vs, r, vr, t):
    te = brentq(lambda x: exact_arrival(s0, vs, r[0], vr[0], x) - t, t - 0.3, t, xtol=1e-16, rtol=1e-15)
    return exact_arrival(s0, vs, r[1], vr[1], te) - t


SITES = {
    "ground": (np.array([[0.0, 0, 0], [120e3, -80e3, 500.0]]), np.zeros((2, 3))),
    "balloons": (np.array([[0.0, 0, 20e3], [150e3, 90e3, 25e3]]), np.array([[12.0, -5, 5], [30.0, 8, -4]])),
    "leo": (np.array([[-300e3, 200e3, 550e3], [500e3, -100e3, 620e3]]), np.array([[7300.0, 1500, 0], [-1000.0, 7400, 50]])),
    "geo": (np.array([[0.0, 0, 0], [2.0e7, -2.5e7, 2.5e7]]), np.array([[0.0, 0, 0], [100.0, -50, 20]])),
}


@pytest.mark.parametrize("name", SITES)
def test_tdoa_and_fdoa_match_exact_inertial_light_time(name):
    enu, vel = SITES[name]
    r, vr = enu_to_ecef(enu, ORIGIN), enu_to_ecef(vel, ORIGIN, vector=True)
    s0, vs = enu_to_ecef(np.array([40e3, 60e3, 11e3]), ORIGIN), enu_to_ecef(np.array([200.0, -100, 3]), ORIGIN, vector=True)
    rec, fc = Receivers(r, vr), 1.5e9
    got = predict(stack(observe(rec, "tdoa", 0.0, sigma=1.0), observe(rec, "fdoa", 0.0, sigma=1.0, carrier_hz=fc)), make_state(s0, vs))
    assert got[0] == pytest.approx(exact_tdoa(s0, vs, r, vr, 0.0), abs=2e-11)  # 6 mm, the documented Sagnac truncation at GEO
    h = 0.05
    slope = (exact_tdoa(s0, vs, r, vr, h) - exact_tdoa(s0, vs, r, vr, -h)) / (2 * h)
    assert got[1] == pytest.approx(-fc * slope, abs=2e-2)


def test_sagnac_is_not_optional():
    """An east-west pair sees a shift of about 2 * omega * enclosed area / c^2, far above nanosecond TDOA errors."""
    r = lla_to_ecef(np.array([[0.0, 0.0, 0.0], [0.0, 60.0, 0.0]]))
    s = 6.6 * lla_to_ecef(np.array([0.0, 0.0, 0.0]))
    got = predict(observe(Receivers(r), "tdoa", 0.0, sigma=1.0), make_state(s))[0]
    euclid = (np.linalg.norm(r[1] - s) - np.linalg.norm(r[0] - s)) / C_LIGHT_MPS
    area = 0.5 * np.linalg.norm(np.cross(s, r[1]))
    assert got - euclid == pytest.approx(2.0 * OMEGA_EARTH_RAD_S * area / C_LIGHT_MPS**2, rel=1e-3)
    assert abs(got - euclid) > 50e-9


def test_signs_of_doppler_angles_power_and_clock_free_toa():
    rec = Receivers(enu_to_ecef(np.zeros((1, 3)), ORIGIN))
    enu = np.array([3000.0, 4000.0, 5000.0 * np.tan(np.radians(30))])
    closing = -200.0 * enu / np.linalg.norm(enu)
    st = make_state(enu_to_ecef(enu, ORIGIN), enu_to_ecef(closing, ORIGIN, vector=True), emission_time_s=1e-3, freq_offset_hz=55.0, ref_power_dbm=10.0, path_loss_exponent=3.0)
    dist = np.linalg.norm(enu)
    kinds = {"foa": 55.0 + 1e9 * 200.0 / C_LIGHT_MPS, "az": np.arctan2(3, 4), "el": np.radians(30), "cone": np.arccos(3000.0 / dist), "rssi": 10 - 30 * np.log10(dist), "toa": 1e-3 + dist / C_LIGHT_MPS}
    for kind, want in kinds.items():
        got = predict(observe(rec, kind, 0.0, sigma=1.0, carrier_hz=1e9), st)[0]
        assert got == pytest.approx(want, rel=2e-6), kind
    tilt = 5000.0 / 6.37e6  # the local vertical at the emitter leans away from the origin's by range / Earth radius
    np.testing.assert_allclose(predict(observe(rec, "climb_rate", 0.0, sigma=1.0), st), closing[2] - tilt * np.hypot(*closing[:2]), atol=1e-3)
    np.testing.assert_allclose(predict(observe(rec, "height", 0.0, sigma=1.0), st), ecef_to_lla(st[:3])[2], atol=1e-6)
    assert abs(residual(observe(rec, "az", kinds["az"] + 2 * np.pi - 0.01, sigma=1.0), st)[0] + 0.01) < 1e-6


def test_tracks_and_predictions_share_one_definition():
    """TDOA/FDOA derived from receive-time-indexed delay tracks equal the state prediction, also for ms delays and km/s rates."""
    enu, vel = SITES["leo"]
    r, vr = enu_to_ecef(enu, ORIGIN), enu_to_ecef(vel, ORIGIN, vector=True)
    s0, vs = enu_to_ecef(np.array([40e3, 60e3, 11e3]), ORIGIN), np.array([100.0, 50.0, -20.0])
    te = np.linspace(-0.05, 0.05, 41)
    tracks = []
    for i in range(2):
        arrive = np.array([exact_arrival(s0, vs, r[i], vr[i], x) for x in te])
        tracks.append(PathTrack("los", str(i), arrive, arrive - te, np.ones(te.size, complex)))
    tdoa, fdoa = track_tdoa_fdoa(tracks[1], tracks[0], np.array([0.0]), 2e9)
    rec = Receivers(r, vr)
    want = predict(stack(observe(rec, "tdoa", 0.0, sigma=1.0), observe(rec, "fdoa", 0.0, sigma=1.0, carrier_hz=2e9)), make_state(s0, vs))
    assert tdoa[0] == pytest.approx(want[0], abs=1e-11)
    assert fdoa[0] == pytest.approx(want[1], abs=0.05)
    naive = tracks[1].delay_s[20] - tracks[0].delay_s[20]
    assert abs(naive - want[0]) > 1e-9  # subtracting delays at different receive times is measurably wrong
    with pytest.raises(ValueError, match="time span"):
        track_tdoa_fdoa(tracks[1], tracks[0], np.array([9.0]), 2e9)


def test_excess_delay_against_closed_form_and_quadrature():
    up = enu_to_ecef(np.array([[0.0, 0, -300.0], [0.0, 0, 3e7]]), ORIGIN)  # from the ellipsoid to GEO height
    assert exponential_excess_delay(up[1], up[0])[0] * C_LIGHT_MPS == pytest.approx(315e-6 * 7350.0, rel=1e-6)
    a, b = enu_to_ecef(np.array([[0.0, 0, 0], [300e3, 0, 9e3]]), ORIGIN)
    want = quad(lambda f: 315e-6 * np.exp(-max(ecef_to_lla(a + f * (b - a))[2], 0.0) / 7350.0), 0, 1, epsabs=1e-13, limit=200)[0] * np.linalg.norm(b - a) / C_LIGHT_MPS
    assert exponential_excess_delay(a, b)[0] == pytest.approx(want, rel=1e-6)
    assert exponential_excess_delay(a, b, scale_height_m=1e12)[0] == pytest.approx(315e-6 * np.linalg.norm(b - a) / C_LIGHT_MPS, rel=1e-6)
    above = up[1] * np.array([1.0, 1.0, 1.0])
    assert exponential_excess_delay(above, above + 1e6)[0] == 0.0


def test_excess_delay_rate_enters_fdoa():
    enu, vel = SITES["leo"]
    rec = Receivers(enu_to_ecef(enu, ORIGIN), enu_to_ecef(vel, ORIGIN, vector=True))
    s = make_state(enu_to_ecef(np.array([900e3, 0.0, 0.0]), ORIGIN))
    s[:3] = lla_to_ecef(np.append(ecef_to_lla(s[:3])[:2], 0.0))
    kw = {"sigma": 1.0, "carrier_hz": 1e10}
    vac, wet = observe(rec, "fdoa", 0.0, **kw), observe(rec, "fdoa", 0.0, excess_delay=exponential_excess_delay, **kw)

    def excess_difference(t):
        r = rec.position_ecef_m + t * rec.velocity_mps
        e = exponential_excess_delay(np.tile(s[:3], (2, 1)), r)
        return e[1] - e[0]

    want = -1e10 * (excess_difference(0.5) - excess_difference(-0.5))
    assert abs(want) > 0.1
    assert (predict(wet, s) - predict(vac, s))[0] == pytest.approx(want, rel=0.02)


def test_inputs_that_would_mislead_are_rejected():
    rec = Receivers.from_trajectories([StaticTrajectory(tuple(p)) for p in enu_to_ecef(np.eye(3) * 1e4, ORIGIN)], 2.0)
    assert rec.time_s.tolist() == [2.0] * 3
    for bad in (
        lambda: observe(rec, "fdoa", 0.0, sigma=1.0),
        lambda: observe(rec, "fdoa", 0.0, sigma=1.0, carrier_hz=-1e9),
        lambda: Receivers(rec.position_ecef_m, rec.position_ecef_m * np.nan),
        lambda: observe(rec, "tdoa", 0.0, sigma=1.0, rx=[0], ref=0),
        lambda: observe(rec, "tdoa", 0.0, sigma=1.0, rx=[5]),
        lambda: observe(rec, "tdoa", 0.0, sigma=0.0),
        lambda: observe(rec, "tdoa", 0.0),
        lambda: observe(rec, "range", 0.0, sigma=1.0),
        lambda: observe(rec, "tdoa", np.nan, sigma=1.0),
        lambda: observe(rec, "tdoa", 0.0, cov=np.ones((2, 2))),
        lambda: stack(observe(rec, "tdoa", 0.0, sigma=1.0), observe(Receivers(rec.position_ecef_m), "tdoa", 0.0, sigma=1.0)),
        lambda: stack(observe(rec, "tdoa", 0.0, sigma=1.0), observe(rec, "toa", 0.0, sigma=1.0, excess_delay=exponential_excess_delay)),
        lambda: Receivers(np.zeros((3, 2))),
        lambda: predict(observe(rec, "toa", 0.0, sigma=1.0), np.zeros(6)),
    ):
        with pytest.raises(ValueError):
            bad()
    np.testing.assert_allclose(tdoa_covariance(np.array([2.0, 1.0, 3.0]), ref=1), [[5.0, 1.0], [1.0, 10.0]])
