"""Platform motion: velocity is the derivative of position, and paths obey independent geometry and mechanics."""

import numpy as np
import pytest

from torchsig.world import trajectories as tr
from torchsig.world.antennas import SwingAttitude
from torchsig.world.contracts import Trajectory
from torchsig.world.frames import OMEGA_EARTH_RAD_S, ecef_to_enu, ecef_to_lla, lla_to_ecef

A = (35.0, -100.0, 300.0)


def _balloon(**kw):
    return tr.BalloonTrajectory(A, tr.LayeredWind.nominal(), **({"float_height_m": 18_000.0, "bob_amplitude_m": 60.0, "horizon_s": 5000.0} | kw))


CASES = {
    "waypoints": tr.WaypointTrajectory([(35, -100, 9000), (36, -99, 10000), (35.5, -97, 10000)], [0, 500, 1300]),
    "maneuver": tr.ManeuverTrajectory(A, 40.0, 120.0, [(20, 3.0, 0, 0), (30, -2.0, 0.5, 5.0)], horizon_s=100),
    "holding": tr.holding_pattern((35, -100, 3000), 90.0, 110.0, horizon_s=400),
    "ship": tr.ship((34, -120, 0), 200.0, 8.0, horizon_s=100),
    "balloon_float": _balloon(launch_s=-3700.0, horizon_s=800.0),
    "balloon_burst": _balloon(float_height_m=None, burst_height_m=20_000.0, bob_amplitude_m=0.0),
    "payload": tr.balloon_payload(_balloon(launch_s=-1000.0, horizon_s=300.0), spin_rate_hz=0.5),
    "quadrotor": tr.QuadrotorTrajectory(A, [[0, 0, 0], [0, 0, 30], [100, 20, 40]], [0, 10, 25]),
    "log": tr.SplineTrajectory.from_lla(np.arange(0, 60.0, 5), np.column_stack([35 + 1e-3 * np.arange(12), -100 + 1e-3 * np.sin(np.arange(12.0)), 500 + np.arange(12.0) ** 2])),
}


@pytest.mark.parametrize("name", CASES)
def test_velocity_is_the_derivative_of_position(name):
    traj = CASES[name]
    assert isinstance(traj, Trajectory)
    lo, hi = {"waypoints": (-50, 1400), "maneuver": (0, 100), "holding": (0, 400), "ship": (0, 100), "balloon_float": (0, 800), "balloon_burst": (0, 5000), "payload": (0, 300), "quadrotor": (-3, 30), "log": (0, 55)}[name]
    t = np.random.default_rng(1).uniform(lo + 0.1, hi - 0.1, 400)
    h = 0.02
    p = lambda k: traj.state_ecef(t + k * h)[0]
    num = (8 * (p(1) - p(-1)) - (p(2) - p(-2))) / (12 * h)
    np.testing.assert_allclose(traj.state_ecef(t)[1], num, atol=2e-3 if name in ("payload", "quadrotor") else 2e-4)


def test_great_circle_holds_height_and_length():
    # equator and meridian quadrant have closed-form / published lengths
    eq = tr.WaypointTrajectory.at_speed([(0, 0, 0), (0, 30, 0)], 250.0)
    assert eq.times_s[-1] * 250.0 == pytest.approx(6378137.0 * np.radians(30.0), rel=1e-9)
    quarter = tr.WaypointTrajectory.at_speed([(0, 10, 0), (89.9999999, 10, 0)], 250.0)
    assert quarter.times_s[-1] * 250.0 == pytest.approx(10_001_965.729, abs=0.1)  # WGS-84 meridian quadrant
    air = tr.WaypointTrajectory.at_speed([(35, -100, 10_000), (45, -60, 10_000)], 230.0)
    t = np.linspace(0, air.times_s[-1], 500)
    pos, vel = air.state_ecef(t)
    np.testing.assert_allclose(ecef_to_lla(pos)[:, 2], 10_000.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(vel, axis=-1), 230.0, rtol=0.004)
    np.testing.assert_allclose(pos[-1], lla_to_ecef(np.array([45, -60, 10_000.0])), atol=1e-6)


def test_waypoint_corner_is_smooth_and_close():
    traj = CASES["waypoints"]
    t = np.linspace(480, 520, 4001)
    pos, vel = traj.state_ecef(t)
    dv = np.linalg.norm(traj.state_ecef(np.array([520.0]))[1] - traj.state_ecef(np.array([480.0]))[1])
    acc = np.linalg.norm(np.diff(vel, axis=0), axis=-1) / 0.01
    assert acc.max() < 1.2 * dv / traj.corner_s  # constant-acceleration blend, no velocity step
    miss = np.linalg.norm(pos - lla_to_ecef(np.array([36, -99, 10000.0])), axis=-1).min()
    assert miss == pytest.approx(dv * traj.corner_s / 8.0, rel=0.05)  # parabola: |dv| T / 8


def test_coordinated_turn_radius_bank_and_closure():
    v, rate = 120.0, 3.0
    traj = tr.ManeuverTrajectory((35, -100, 3000), 0.0, v, [(240.0, rate, 0, 0)], start_s=0.0, horizon_s=250.0)
    t = np.linspace(5, 235, 2000)
    pos, vel = traj.state_ecef(t)
    enu = ecef_to_enu(pos, (35, -100, 3000))[:, :2]
    c = np.linalg.lstsq(np.column_stack([2 * enu, np.ones(t.size)]), np.sum(enu**2, axis=1), rcond=None)[0]
    radius = np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)
    assert radius == pytest.approx(v / np.radians(rate), rel=1e-3)
    assert c[0] > 0  # right turn from north: centre to the east
    r = traj.rotation(t, pos, vel)
    np.testing.assert_allclose(np.einsum("nj,nj->n", r[:, :, 0], vel), v, rtol=1e-6)
    # specific force (gravity + centripetal) must be along the body vertical: no slip in a coordinated turn
    acc = np.gradient(vel, t, axis=0)[2:-2]
    up = pos[2:-2] / np.linalg.norm(pos[2:-2], axis=-1, keepdims=True)
    slip = np.einsum("nj,nj->n", acc + 9.80665 * up, r[2:-2, :, 1])
    assert np.abs(slip).max() < 0.06  # plumb-line deflection only


def test_holding_pattern_repeats():
    v = 70.0
    traj = tr.holding_pattern((35, -100, 3000), 90.0, v, horizon_s=400)
    lap = 2 * (60.0 + 60.0)  # 3 deg/s below about 90 m/s
    p0 = ecef_to_enu(traj.state_ecef(np.array([0.0, lap / 2, lap]))[0], (35, -100, 3000))
    assert np.linalg.norm(p0[2]) < 25.0  # returns to the fix (roll-in distances cancel; earth curvature is all that is left)
    assert p0[1, 1] < -1.8 * v / np.radians(3.0)  # right-hand pattern inbound east lies to the south
    fast = CASES["holding"]  # 110 m/s: limited to 25 deg of bank
    t = np.array([30.0])
    r = fast.rotation(t, None, None)[0]
    up = fast.state_ecef(t)[0][0]
    assert np.degrees(np.arccos(r[:, 2] @ up / np.linalg.norm(up))) == pytest.approx(25.0, abs=0.2)


def test_vehicle_accelerates_and_stops():
    car = tr.ManeuverTrajectory(A, 90.0, 0.0, [(10, 0, 3.0, 0), (20, 0, 0, 0), (15, 0, -2.0, 0)], horizon_s=60, blend_s=1.0, banked=False)
    p = ecef_to_enu(car.state_ecef(np.array([0.0, 59.0]))[0], A)
    assert np.linalg.norm(car.state_ecef(np.array([58.0]))[1]) < 1e-6
    # trapezoid: 150 + 600 + 225 m plus half a blend of delay on each ramp cancelling
    assert p[1, 0] == pytest.approx(975.0, abs=1.0)
    assert car.lla(np.array([30.0]))[0, 2] == pytest.approx(300.0, abs=1e-9)
    with pytest.raises(ValueError, match="below zero"):
        tr.ManeuverTrajectory(A, 0.0, 5.0, [(10, 0, -1.0, 0)])


def test_long_eastbound_track_stays_on_its_parallel():
    """Rhumb line along 60 deg latitude: longitude rate v / (N cos lat), checked against a fine trapezoid by hand."""
    traj = tr.ManeuverTrajectory((60, 0, 0), 90.0, 200.0, horizon_s=3600.0)
    lla = traj.lla(np.array([3600.0]))[0]
    n = 6378137.0 / np.sqrt(1 - 0.0066943799901413165 * 0.75)
    np.testing.assert_allclose(lla, [60.0, np.degrees(720_000.0 / (n * 0.5)), 0.0], atol=1e-9)


def test_balloon_profile_and_drift():
    wind = tr.LayeredWind((0, 40_000), (10.0, 10.0), (0.0, 0.0))
    b = tr.BalloonTrajectory(A, wind, burst_height_m=25_300.0, horizon_s=9000.0)
    t = np.arange(0, 9000, 5.0)
    h = b.lla(t)[:, 2]
    assert (h[200] - h[100]) / 500.0 == pytest.approx(5.0, abs=1e-6)
    assert h.max() == pytest.approx(25_300.0, abs=50)
    down = np.gradient(h, t)
    i = np.argmin(np.abs(h[1100:] - 14_300.0)) + 1100
    assert down[i] == pytest.approx(-5.0 * np.exp(1.0), rel=0.01)  # one 2H above the ground: e times the landing speed
    assert h[-1] == pytest.approx(300.0, abs=1e-6)
    aloft = np.flatnonzero(h > 330.0)
    drift = ecef_to_enu(b.state_ecef(t[aloft[[0, -1]]])[0], A)[:, 0]
    assert drift[1] - drift[0] == pytest.approx(10.0 * (t[aloft[-1]] - t[aloft[0]]), rel=5e-3)


def test_inertial_oscillation_is_a_clockwise_circle():
    lat = 45.0
    wind = tr.LayeredWind((0, 40_000), (0.0, 0.0), (0.0, 0.0), inertial_mps=0.5)
    f = 2 * OMEGA_EARTH_RAD_S * np.sin(np.radians(lat))
    period = 2 * np.pi / f
    b = tr.BalloonTrajectory((lat, 0, 0), wind, float_height_m=15_000.0, launch_s=-4000.0, horizon_s=period + 10)
    p = ecef_to_enu(b.state_ecef(np.linspace(0, period, 721))[0], (lat, 0, 15_000.0))[:, :2]
    assert np.linalg.norm(p[-1] - p[0]) < 20.0  # what the convergence of the meridians leaves: pi r^2 tan(lat) / R
    r = np.linalg.norm(p - p[:-1].mean(axis=0), axis=-1)
    np.testing.assert_allclose(r, 0.5 / f, rtol=0.01)
    q = p - p[:-1].mean(axis=0)
    assert np.all(q[:-1, 0] * q[1:, 1] - q[:-1, 1] * q[1:, 0] < 0)


def test_payload_is_a_pendulum():
    """Constant string length, and tension along the string (small-angle equation of motion) at the swing frequency."""
    base = tr.static_lla(35.0, -100.0, 20_000.0)
    pay = tr.balloon_payload(base, 40.0, swing_deg=2.0, spin_rate_hz=0.3, seed=4)
    t = np.linspace(0, 60, 3001)
    enu = ecef_to_enu(pay.state_ecef(t)[0], (35.0, -100.0, 20_000.0))
    np.testing.assert_allclose(np.linalg.norm(enu, axis=-1), 40.0, atol=1e-6)
    acc = np.gradient(np.gradient(enu, t, axis=0), t, axis=0)[5:-5, :2]
    k = np.sum(acc * enu[5:-5, :2]) / np.sum(enu[5:-5, :2] ** 2)
    assert -k == pytest.approx(9.80665 / 40.0, rel=2e-3)


def test_ship_mast_moves_with_roll():
    s = tr.ship((34, -120, 0), 0.0, 0.0, roll_deg=10.0, pitch_deg=0.0, heave_m=0.0, horizon_s=60)
    enu = ecef_to_enu(s.state_ecef(np.linspace(0, 55, 2000))[0], (34, -120, 0))
    assert np.ptp(enu[:, 0]) == pytest.approx(2 * 25.0 * np.sin(np.radians(10.0)), rel=1e-3)
    assert np.ptp(enu[:, 1]) < 1e-3


def test_quadrotor_tilts_into_acceleration_and_hovers():
    q = tr.QuadrotorTrajectory(A, [[0, 0, 50], [0, 200, 50]], [0.0, 10.0], jitter_rms_m=0.0)
    np.testing.assert_allclose(ecef_to_enu(q.state_ecef(np.array([-5.0, 20.0]))[0], A), [[0, 0, 50], [0, 200, 50]], atol=1e-6)
    from torchsig.world.frames import enu_rotation

    up = enu_rotation(A[0], A[1]) @ q.rotation(np.array([2.0]), None, None)[0]
    acc = np.gradient(ecef_to_enu(q.state_ecef(np.array([1.99, 2.0, 2.01]))[1], A, vector=True)[:, 1], 0.01)[1]
    assert np.arctan2(up[1, 2], up[2, 2]) == pytest.approx(np.arctan2(acc, 9.80665), abs=1e-4)
    j = tr.QuadrotorTrajectory(A, [[0, 0, 50], [0, 0, 50.0]], [0.0, 1.0], jitter_rms_m=0.1, seed=2)
    e = ecef_to_enu(j.state_ecef(np.linspace(2, 400, 20_000))[0], A) - [0, 0, 50]
    np.testing.assert_allclose(e.std(axis=0), 0.1, rtol=0.05)


def test_determinism_and_validation():
    t = np.linspace(0, 5, 7)
    np.testing.assert_array_equal(tr.ship(A, 0, 5, seed=3).state_ecef(t)[0], tr.ship(A, 0, 5, seed=3).state_ecef(t)[0])
    assert not np.array_equal(tr.ship(A, 0, 5, seed=3).state_ecef(t)[0], tr.ship(A, 0, 5, seed=4).state_ecef(t)[0])
    with pytest.raises(ValueError, match="covers"):
        CASES["log"].state_ecef(np.array([80.0]))
    with pytest.raises(ValueError, match="covers"):
        CASES["maneuver"].state_ecef(np.array([500.0]))
    with pytest.raises(ValueError, match="exactly one"):
        tr.BalloonTrajectory(A, tr.LayeredWind.nominal())
    with pytest.raises(ValueError, match="latitudes"):
        tr.ManeuverTrajectory((84.9, 0, 0), 0.0, 250.0, horizon_s=600)
    with pytest.raises(ValueError):
        tr.WaypointTrajectory([(0, 0, 0), (0, 1, 0)], [0, 10], corner_s=50)
    with pytest.raises(ValueError):
        SwingAttitude(roll_period_s=0.0)
