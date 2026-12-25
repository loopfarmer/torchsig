"""Position solvers: efficiency against the bound, consistency, ambiguity, faults, clocks, refraction, tracking, association and DPD."""

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.stats import chi2

from tests.world.test_geolocation_bounds import gaussian_fisher
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, PathTrack
from torchsig.world.frames import OMEGA_EARTH_RAD_S, ecef_to_enu, ecef_to_lla, enu_to_ecef, inertial_to_ecef, lla_to_ecef
from torchsig.world.geolocation import (
    ClockSync,
    EmitterTracker,
    PairDetections,
    Receivers,
    associate_emitters,
    crlb_state,
    detect_delay_doppler,
    direct_position,
    estimate_delay_doppler,
    exponential_excess_delay,
    locate,
    locate_robust,
    make_state,
    observe,
    position_covariance_enu,
    predict,
    solve,
    spherical_intersection,
    stack,
    synchronise_clocks,
    tdoa_covariance,
)
from torchsig.world.renderer import render_path

ORIGIN = (35.0, -100.0, 300.0)
GROUND = np.array([[0.0, 0, 0], [90e3, 10e3, 200], [-60e3, 80e3, -300], [-40e3, -90e3, 100], [70e3, -60e3, 50]])
MIXED = np.vstack([GROUND, [[20e3, 60e3, 9e3], [10e3, -40e3, 15e3]]])


def enu(*xyz):
    return enu_to_ecef(np.array(xyz, dtype=float), ORIGIN)


def on_surface(east, north, height):
    return lla_to_ecef(np.append(ecef_to_lla(enu(east, north, 0.0))[:2], height))


def consistent(total, dof, prob=1e-3):
    return chi2.ppf(prob / 2, dof) < total < chi2.isf(prob / 2, dof)


def test_mixed_measurements_reach_the_bound_with_honest_covariance():
    """TDOA + FDOA + bearings for position and velocity, global search every time, moving receivers included."""
    rng = np.random.default_rng(1)
    vel = np.zeros((7, 3))
    vel[5:] = enu_to_ecef(np.array([[60.0, 20, 0], [-10.0, 25, 5]]), ORIGIN, vector=True)
    rec = Receivers(enu_to_ecef(MIXED, ORIGIN), vel)
    st = make_state(enu(35e3, 40e3, 12e3), enu_to_ecef(np.array([120.0, -60, 4]), ORIGIN, vector=True))
    free = ("position", "velocity")
    obs = stack(
        observe(rec, "tdoa", 0.0, cov=tdoa_covariance(np.full(7, 30e-9))),
        observe(rec, "fdoa", 0.0, cov=tdoa_covariance(np.full(7, 0.3)), carrier_hz=4e8),
        observe(rec, "az", 0.0, sigma=np.radians(1.0), rx=[0, 1]),
    )
    bound = crlb_state(obs, st, free=free)
    nees, white, cost = 0.0, np.zeros(6), 0.0
    trials = 80
    chol = np.linalg.cholesky(bound)
    for _ in range(trials):
        s = locate(obs.simulated(st, rng), free=free)
        e = s.state[:6] - st[:6]
        nees += e @ np.linalg.solve(s.cov, e)
        white += np.linalg.solve(chol, e) ** 2
        cost += s.chi2
        assert not s.ambiguous
    assert consistent(nees, 6 * trials)
    assert consistent(cost, s.dof * trials)
    assert all(consistent(w, trials) for w in white)  # every direction of the error ellipsoid sits on the bound


def test_power_only_fix_with_unknown_power_and_exponent():
    rng = np.random.default_rng(2)
    rec = Receivers(enu_to_ecef(MIXED / 10, ORIGIN))
    st = make_state(on_surface(3e3, 2e3, 300.0), ref_power_dbm=25.0, path_loss_exponent=2.8)
    free = ("position", "ref_power_dbm", "path_loss_exponent")
    obs = stack(observe(rec, "rssi", 0.0, sigma=0.2), observe(rec, "height", 300.0, sigma=1.0), observe(rec, "path_loss_exponent", 2.5, sigma=0.5))
    nees = 0.0
    for _ in range(60):
        s = locate(obs.simulated(st, rng), free=free)
        e = (s.state - st)[s.free]
        nees += e @ np.linalg.solve(s.cov, e)
    assert consistent(nees, 5 * 60)


def test_bearings_and_linear_array_cones_intersect():
    """Two bearings cross at the analytic triangle vertex; tilted linear arrays (cone angles) reach the same point."""
    rec = Receivers(enu(0, 0, 0)[None].repeat(2, 0) + enu_to_ecef(np.array([[0.0, 0, 0], [1000.0, 0, 0]]), ORIGIN, vector=True), axes=np.tile(Receivers(enu(0, 0, 0)[None]).axes, (2, 1, 1)))
    ground = observe(rec, "height", ecef_to_lla(enu(500, 500, 0))[2], sigma=0.01)
    s = locate(stack(observe(rec, "az", np.radians([45.0, -45.0]), sigma=1e-3), ground))
    np.testing.assert_allclose(ecef_to_enu(s.position_ecef_m, ORIGIN), [500, 500, 0], atol=0.05)
    cones = stack(observe(rec, "cone", np.radians([45.0, 135.0]), sigma=1e-3), ground)
    fix = locate(cones)
    spots = np.array([ecef_to_enu(x.position_ecef_m, ORIGIN) for x in (fix, *fix.alternatives)])
    assert len(spots) == 2  # a line array cannot tell north from south of its axis
    np.testing.assert_allclose(np.abs(spots), [[500, 500, 0]] * 2, atol=0.05)


def test_spherical_intersection_returns_every_consistent_root():
    rng = np.random.default_rng(3)
    both = 0
    for _ in range(50):
        rx, s = rng.normal(0, 5e4, (4, 3)), rng.normal(0, 1.5e5, 3)
        d = np.linalg.norm(rx - s, axis=1)
        roots = spherical_intersection(rx, (d[1:] - d[0]) / C_LIGHT_MPS)
        assert np.linalg.norm(roots - s, axis=1).min() < 1e-2
        for r in roots:  # the second root is a genuine alternative, not an artefact
            q = np.linalg.norm(rx - r, axis=1)
            np.testing.assert_allclose(q[1:] - q[0], d[1:] - d[0], atol=1e-3)
        both += len(roots) == 2
    assert 5 < both < 45


def test_hyperbolic_ambiguity_is_reported_and_a_fourth_receiver_resolves_it():
    rng = np.random.default_rng(4)
    st = make_state(on_surface(-20e3, 30e3, 300.0))
    ambiguous = 0
    for spot in ((-20e3, 30e3), (20e3, -60e3), (95e3, 20e3), (-130e3, 20e3), (10e3, 45e3)):
        st = make_state(on_surface(*spot, 300.0))
        for m in (3, 4):
            rec = Receivers(enu_to_ecef(GROUND[:m], ORIGIN))
            obs = stack(observe(rec, "tdoa", 0.0, cov=tdoa_covariance(np.full(m, 20e-9))), observe(rec, "height", 300.0, sigma=1.0)).simulated(st, rng)
            fix = locate(obs)
            every = (fix, *fix.alternatives)
            assert min(np.linalg.norm(s.position_ecef_m - st[:3]) for s in every) < 1e3
            if m == 3:
                ambiguous += fix.ambiguous
                assert all(s.chi2 < 1e-6 for s in every)  # exactly determined: all explain the data perfectly
            else:
                assert not fix.ambiguous
    assert ambiguous >= 2


def test_true_position_is_always_among_the_reported_solutions():
    """Random triples, noise-free: narrow basins used to slip through the search grid and leave only the wrong intersection."""
    rng = np.random.default_rng(2)
    rivals = scenes = 0
    for _ in range(50):
        rec = Receivers(enu_to_ecef(np.column_stack([rng.normal(0, 6e4, (3, 2)), rng.uniform(0, 500, 3)]), ORIGIN))
        st = make_state(on_surface(*rng.normal(0, 8e4, 2), 300.0))
        obs = stack(observe(rec, "tdoa", 0.0, cov=tdoa_covariance(np.full(3, 20e-9))), observe(rec, "height", 300.0, sigma=1.0))
        if np.trace(crlb_state(obs, st)) > 2e3**2:
            continue  # nearly singular geometry
        fix = locate(obs.with_values(predict(obs, st)))
        assert min(np.linalg.norm(s.position_ecef_m - st[:3]) for s in (fix, *fix.alternatives)) < 1.0
        rivals += fix.ambiguous
        scenes += 1
    assert scenes > 40
    assert 5 < rivals < 40


@pytest.mark.parametrize("budget", [25, 200])
def test_every_reported_solution_is_a_minimum(budget, monkeypatch):
    """Power-only fixes slide along the curved surface; points still on their way used to be reported as rival positions."""
    free = ("position", "ref_power_dbm", "path_loss_exponent")
    rivals = 0
    for seed in range(12 if budget < 200 else 20):
        rng = np.random.default_rng(seed)
        rec = Receivers(enu_to_ecef(np.column_stack([rng.normal(0, 1e4, (6, 2)), rng.uniform(0, 500, 6)]), ORIGIN))
        st = make_state(on_surface(*rng.normal(0, 1e4, 2), 300.0), ref_power_dbm=30.0, path_loss_exponent=3.0)
        obs = stack(observe(rec, "rssi", 0.0, sigma=1.0), observe(rec, "height", 300.0, sigma=1.0), observe(rec, "path_loss_exponent", 3.0, sigma=0.3)).simulated(st, rng)
        with monkeypatch.context() as m:
            m.setattr(solve, "_MAX_ITER", budget)  # running out of iterations must not turn way points into answers
            fix = locate(obs, free=free)
        for s in (fix, *fix.alternatives):
            down = [locate(obs, free=free, initial=s.state + nudge * np.eye(10)[8]).chi2 for nudge in (0.0, 0.01)]
            assert min(down) > s.chi2 - 0.01
            assert s.chi2 < fix.chi2 + 25.0
        rivals += fix.ambiguous
    assert rivals >= 1


def test_mirror_image_below_ground_is_not_an_answer():
    """Four ground receivers cannot tell up from down; only the minimum height rules the buried twin out."""
    rec, st = Receivers(enu_to_ecef(GROUND[:4], ORIGIN)), make_state(enu(35e3, 40e3, 12e3))
    obs = observe(rec, "tdoa", 0.0, cov=tdoa_covariance(np.full(4, 20e-9)))
    obs = obs.with_values(predict(obs, st))
    fix = locate(obs)
    assert np.linalg.norm(fix.position_ecef_m - st[:3]) < 1.0
    assert not fix.ambiguous
    deep = locate(obs, min_height_m=-1e5)
    assert min(s.lla[2] for s in (deep, *deep.alternatives)) < -5e3


def test_unobservable_requests_raise():
    rec = Receivers(enu_to_ecef(GROUND[:3], ORIGIN))
    tdoa = observe(rec, "tdoa", 1e-5, sigma=1e-8)
    with pytest.raises(ValueError, match="cannot determine"):
        locate(tdoa)
    with pytest.raises(ValueError, match="does not determine"):
        locate(observe(rec, "az", 0.3, sigma=0.01), search_radius_m=1e4)
    with pytest.raises(ValueError, match="free"):
        locate(tdoa, free=("speed",))


@pytest.mark.parametrize("bad", [0, 2, 5])
def test_nlos_receiver_is_found_even_when_it_is_the_reference(bad):
    rng = np.random.default_rng(5 + bad)
    rec = Receivers(enu_to_ecef(MIXED, ORIGIN))
    st = make_state(enu(35e3, 40e3, 12e3))
    toa = np.full(7, 20e-9)
    obs = observe(rec, "tdoa", 0.0, cov=tdoa_covariance(toa))
    bias = np.zeros(7)
    bias[bad] = 1.5e-6  # 450 m of extra path
    for _ in range(3):
        noisy = obs.simulated(st, rng)
        noisy = noisy.with_values(noisy.value + bias[1:] - bias[0])
        assert locate(noisy).p_value < 1e-6
        fix = locate_robust(noisy)
        assert fix.excluded_receivers == (bad,)
        e = fix.position_ecef_m - st[:3]
        assert e @ np.linalg.solve(fix.cov, e) < chi2.isf(1e-4, 3)
    # excluding a receiver is the same as never having had it: difference the arrival times of the other six afresh
    arrival, rest = np.append(0.0, noisy.value), [i for i in range(7) if i != bad]
    without = locate(observe(rec, "tdoa", arrival[rest[1:]] - arrival[rest[0]], cov=tdoa_covariance(toa[rest]), rx=rest[1:], ref=rest[0]))
    np.testing.assert_allclose(fix.position_ecef_m, without.position_ecef_m, atol=0.05)
    np.testing.assert_allclose(fix.cov, without.cov, rtol=1e-3)
    assert (fix.chi2, fix.dof) == (pytest.approx(without.chi2, abs=1e-3), without.dof)


def test_clean_data_is_not_edited():
    rng = np.random.default_rng(8)
    obs = observe(Receivers(enu_to_ecef(MIXED, ORIGIN)), "tdoa", 0.0, cov=tdoa_covariance(np.full(7, 20e-9)))
    st = make_state(enu(35e3, 40e3, 12e3))
    assert sum(bool(locate_robust(obs.simulated(st, rng)).excluded_receivers) for _ in range(60)) <= 1


def leo_pass(times):
    """Circular 550 km orbit crossing near the origin, sampled in ECEF."""
    r = 6371e3 + 550e3
    rate = np.sqrt(3.986004418e14 / r**3)
    up = lla_to_ecef(np.array([35.0, -98.0, 0.0]))
    p0 = up / np.linalg.norm(up)
    v0 = np.cross(np.cross(p0, [0.3, 0.2, 1.0]), p0)
    v0 /= np.linalg.norm(v0)
    ang = rate * times[:, None]
    return inertial_to_ecef(r * (p0 * np.cos(ang) + v0 * np.sin(ang)), r * rate * (v0 * np.cos(ang) - p0 * np.sin(ang)), OMEGA_EARTH_RAD_S * times)


def test_single_satellite_doppler_pass_locates_an_uncalibrated_beacon():
    """One moving receiver, unknown transmitter frequency: position up to the classic left/right-of-track ambiguity."""
    rng = np.random.default_rng(9)
    times = np.linspace(-240, 240, 25)
    pos, vel = leo_pass(times)
    rec = Receivers(pos, vel, times)
    st = make_state(on_surface(350e3, 100e3, 0.0), freq_offset_hz=-1234.0)
    obs = stack(observe(rec, "foa", 0.0, sigma=1.0, carrier_hz=4.01e8), observe(rec, "height", 0.0, sigma=10.0)).simulated(st, rng)
    fix = locate(obs, free=("position", "freq_offset_hz"))
    best = min((fix, *fix.alternatives), key=lambda s: np.linalg.norm(s.position_ecef_m - st[:3]))
    e = (best.state - st)[best.free]
    assert e @ np.linalg.solve(best.cov, e) < chi2.isf(1e-4, 4)
    assert np.linalg.norm(e[:3]) < 3e3
    mirror = locate(obs, free=("position", "freq_offset_hz"), initial=np.append(make_state(on_surface(-700e3, 300e3, 0.0))[:7], [0, 0, 2.0]))
    assert np.linalg.norm(mirror.position_ecef_m - st[:3]) > 300e3  # the other side of the track is a true local minimum


def test_ignoring_refraction_biases_a_300_km_baseline():
    """Low emitter near one end of a 300 km network of ground sites: the troposphere shifts TDOA by a few hundred ns."""
    sites = [on_surface(*p, h) for p, h in (((0, 0), 300.0), ((300e3, 0), 100.0), ((150e3, 250e3), 500.0), ((150e3, -120e3), 200.0), ((80e3, 60e3), 20e3))]
    rec = Receivers(np.array(sites))
    st = make_state(on_surface(40e3, 20e3, 6e3))
    cov = tdoa_covariance(np.full(5, 10e-9))
    wet, dry = observe(rec, "tdoa", 0.0, cov=cov, excess_delay=exponential_excess_delay), observe(rec, "tdoa", 0.0, cov=cov)
    truth = predict(wet, st)
    excess = truth - predict(dry, st)

    def over_a_sphere(i, height):  # chord height = linear ramp minus the parabolic bulge x (L - x) / 2R
        length = np.linalg.norm(rec.position_ecef_m[i] - st[:3])
        x = (np.arange(20_000) + 0.5) / 20_000
        h = np.maximum(6e3 + (height - 6e3) * x - length**2 * x * (1 - x) / (2 * 6.371e6), 0.0)
        return 315e-6 * np.mean(np.exp(-h / 7350.0)) * length / C_LIGHT_MPS

    assert excess[0] == pytest.approx(over_a_sphere(1, 100.0) - over_a_sphere(0, 300.0), rel=5e-3)
    assert 150e-9 < excess[0] < 315e-6 * 300e3 / C_LIGHT_MPS
    fixed, biased = locate(wet.with_values(truth)), locate(dry.with_values(truth))
    assert np.linalg.norm(fixed.position_ecef_m - st[:3]) < 0.1
    off = np.abs(ecef_to_enu(biased.position_ecef_m, tuple(ecef_to_lla(st[:3]))))
    assert np.hypot(*off[:2]) > 10.0
    e = biased.position_ecef_m - st[:3]
    assert e @ np.linalg.solve(biased.cov, e) > 5 * chi2.isf(1e-3, 3)  # far outside the claimed uncertainty


def test_anchor_removes_clock_offset_and_drift():
    rng = np.random.default_rng(10)
    pos, fc = enu_to_ecef(MIXED, ORIGIN), 5e8
    clocks = [ClockModel(offset_s=rng.normal(0, 1e-5), ffo=rng.normal(0, 1e-8)) for _ in range(7)]
    anchor, target = make_state(enu(-15e3, 25e3, 400.0)), make_state(enu(35e3, 40e3, 12e3))

    def heard(st, t):
        rec = Receivers(pos, time_s=np.full(7, t))
        obs = stack(observe(rec, "tdoa", 0.0, cov=tdoa_covariance(np.full(7, 15e-9))), observe(rec, "fdoa", 0.0, cov=tdoa_covariance(np.full(7, 0.05)), carrier_hz=fc)).simulated(st, rng)
        x, y = np.array([c.error_s(t) for c in clocks]), np.array([c.rate(t) for c in clocks])
        return obs.with_values(obs.value + np.r_[x[1:] - x[0], -fc * (y[1:] - y[0])])

    sync = synchronise_clocks([(heard(anchor, t), anchor) for t in (0.0, 5.0, 10.0)])
    truth = np.array([[c.error_s(sync.epoch_s) - clocks[0].error_s(sync.epoch_s), c.ffo - clocks[0].ffo] for c in clocks])
    e = np.r_[sync.offset_s[1:] - truth[1:, 0], sync.rate[1:] - truth[1:, 1]]
    keep = [i for i in range(14) if i % 7]
    d = np.sqrt(np.diag(sync.cov)[keep])
    assert consistent((e / d) @ np.linalg.solve(sync.cov[np.ix_(keep, keep)] / np.outer(d, d), e / d), 12, 1e-4)
    raw = heard(target, 12.0)
    fix = locate(sync.correct(raw))
    miss = fix.position_ecef_m - target[:3]
    assert miss @ np.linalg.solve(fix.cov, miss) < chi2.isf(1e-4, 3)
    assert fix.p_value > 1e-4
    assert locate(raw).p_value < 1e-12
    with pytest.raises(ValueError, match="not observable"):
        synchronise_clocks([(observe(Receivers(pos), "tdoa", 0.0, sigma=1e-8), anchor)])


def test_clock_errors_shift_toa_late_and_foa_down():
    rec = Receivers(enu_to_ecef(GROUND, ORIGIN), time_s=np.full(5, 3.0))
    st, fc = make_state(enu(35e3, 40e3, 12e3)), 5e8
    late, fast = np.array([0.0, 2e-6, -1e-6, 5e-7, 0.0]), np.array([0.0, 1e-8, -2e-8, 0.0, 3e-8])
    obs = stack(observe(rec, "toa", 0.0, sigma=1e-9), observe(rec, "foa", 0.0, sigma=0.1, carrier_hz=fc))
    truth = predict(obs, st)
    # a clock ahead by x + y (t - t0) stamps x late and its local oscillator runs y high, so the carrier appears f_c y low
    heard = obs.with_values(truth + np.r_[late + fast * 2.0, -fc * fast])
    sync = ClockSync(0, 1.0, late, fast, np.diag(np.r_[np.full(5, 1e-18), np.full(5, 1e-20)]))
    fixed = sync.correct(heard)
    np.testing.assert_allclose(fixed.value[:5], truth[:5], atol=1e-15)
    np.testing.assert_allclose(fixed.value[5:], truth[5:], atol=1e-6)
    np.testing.assert_allclose(np.diag(fixed.cov), np.r_[np.full(5, 1e-18 + 1e-18 + 4e-20), np.full(5, 0.01 + fc**2 * 1e-20)])


def band_noise(n, bw, seed):
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    spec[np.abs(np.fft.fftfreq(n)) > bw / 2] = 0
    x = np.fft.ifft(spec)
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def exact_track(st, r, vr, t):
    """Delay track by direct light-time iteration in the rotating frame (Euclid + Sagnac), independent of the solver code."""
    tau = np.zeros(t.size)
    rx = r + vr * t[:, None]
    for _ in range(6):
        s = st[:3] + st[3:6] * (t - tau)[:, None]
        tau = (np.linalg.norm(rx - s, axis=1) + OMEGA_EARTH_RAD_S / C_LIGHT_MPS * (s[:, 0] * rx[:, 1] - s[:, 1] * rx[:, 0])) / C_LIGHT_MPS
    return PathTrack("los", "p", t, tau, np.ones(t.size, complex))


def captures(st, rec, clocks, fs, fc, n, seed):
    src = ArrayWaveform(band_noise(1 << 16, 0.8, seed), fs, period=1 << 16)
    t = np.linspace(-0.005, 0.005 + n / fs, 15)
    kw = {"tx_carrier_hz": fc, "rx_center_hz": fc, "rx_rate_hz": fs, "start_index": 0, "num_samples": n}
    return np.array([render_path(src, exact_track(st, rec.position_ecef_m[i], rec.velocity_mps[i], t), rx_clock=clocks[i], **kw)[0] for i in range(len(rec))])


def test_iq_to_position_and_velocity_with_unsynchronised_receivers():
    """Full chain: rendered IQ with clock errors -> CAF -> anchor sync -> mixed solve; no measured value is simulated."""
    fs, fc, n = 2e6, 1.2e9, 40_000
    rng = np.random.default_rng(11)
    tc = 0.5 * (n - 1) / fs
    clocks = [ClockModel(offset_s=rng.normal(0, 2e-6), ffo=rng.normal(0, 5e-8)) for _ in range(7)]
    rec = Receivers(enu_to_ecef(MIXED, ORIGIN), time_s=np.full(7, tc))
    anchor = make_state(enu(-15e3, 25e3, 400.0))
    target = make_state(enu(35e3, 40e3, 12e3), enu_to_ecef(np.array([180.0, -90, 5]), ORIGIN, vector=True))

    def measure(st, seed):
        y = captures(st, rec, clocks, fs, fc, n, seed)
        y = y + (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)) * 0.1
        e = [estimate_delay_doppler(y[i], y[0], fs, carrier_hz=fc, delay_range_s=(-6e-4, 6e-4), doppler_range_hz=(-3e3, 3e3), band_hz=(-0.8e6, 0.8e6)) for i in range(1, 7)]
        var = np.array([np.diag(x.cov) for x in e])
        return stack(observe(rec, "tdoa", [x.delay_s for x in e], sigma=np.sqrt(var[:, 0])), observe(rec, "fdoa", [x.doppler_hz for x in e], sigma=np.sqrt(var[:, 1]), carrier_hz=fc))

    sync = synchronise_clocks([(measure(anchor, 1), anchor)])
    np.testing.assert_allclose(sync.offset_s, [c.error_s(tc) - clocks[0].error_s(tc) for c in clocks], atol=5e-9)
    np.testing.assert_allclose(sync.rate, [c.ffo - clocks[0].ffo for c in clocks], atol=5e-10)
    fix = locate(sync.correct(measure(target, 2)), free=("position", "velocity"))
    e = fix.state[:6] - target[:6]
    assert np.linalg.norm(e[:3]) < 30.0
    assert np.linalg.norm(e[3:]) < 5.0
    assert e @ np.linalg.solve(fix.cov, e) < 2 * chi2.isf(1e-4, 6)  # rows sharing receiver 0 were declared independent


def test_tracker_is_consistent_through_random_accelerations_and_gates_outliers():
    rng = np.random.default_rng(12)
    rec_pos = enu_to_ecef(MIXED, ORIGIN)
    q, dt, runs, steps = 0.5, 2.0, 12, 25
    cov = tdoa_covariance(np.full(7, 50e-9))
    fcov = tdoa_covariance(np.full(7, 1.0))
    total = nis = dof = 0.0
    step_cov = np.linalg.cholesky(np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * q)
    for run in range(runs):
        x = make_state(enu(30e3, 30e3, 11e3), enu_to_ecef(np.array([80.0, 120, 0]), ORIGIN, vector=True))
        rec = Receivers(rec_pos)
        first = locate(observe(rec, "tdoa", 0.0, cov=cov).simulated(x, rng))
        trk = EmitterTracker.from_solution(first, velocity_sigma_mps=150.0, accel_psd=q)
        for k in range(1, steps + 1):
            x[:3] += dt * x[3:6]
            kick = step_cov @ rng.standard_normal((2, 3))
            x[:3] += kick[0]
            x[3:6] += kick[1]
            local = Receivers(rec_pos, time_s=np.zeros(7))
            z = stack(observe(local, "tdoa", 0.0, cov=cov), observe(local, "fdoa", 0.0, cov=fcov, carrier_hz=4e8)).simulated(x, rng)
            late = Receivers(rec_pos, time_s=np.full(7, k * dt))
            obs = stack(observe(late, "tdoa", z.value[:6], cov=cov), observe(late, "fdoa", z.value[6:], cov=fcov, carrier_hz=4e8))
            up = trk.update(obs)
            assert up.accepted
            nis += up.nis
            dof += up.dof
        e = trk.state[:6] - x[:6]
        total += e @ np.linalg.solve(trk.cov, e)
    assert consistent(total, 6 * runs)
    assert consistent(nis, dof)
    before = trk.state.copy()
    assert not trk.update(obs.with_values(obs.value + 1e-4)).accepted
    np.testing.assert_array_equal(trk.state, before)
    with pytest.raises(ValueError, match="backwards"):
        trk.predict_to(0.0)


def test_tracker_process_noise_and_iterated_update():
    x = make_state(enu(30e3, 30e3, 11e3), enu_to_ecef(np.array([80.0, 120, 0]), ORIGIN, vector=True))
    prior = np.diag([300.0] * 3 + [20.0] * 3) ** 2
    once, twice = (EmitterTracker(x, prior, accel_psd=(0.5, 0.0, 8.0)) for _ in range(2))
    once.predict_to(7.0)
    twice.predict_to(2.0)
    twice.predict_to(7.0)
    np.testing.assert_allclose(twice.cov, once.cov, rtol=1e-3, atol=1e-2)  # white noise does not care how the interval is cut
    grown = position_covariance_enu(once.cov, once.state[:3])
    np.testing.assert_allclose(np.diag(grown) - 300.0**2 - 49 * 20.0**2, np.array([0.5, 0.0, 8.0]) * 7**3 / 3, atol=0.5)

    # a prior 3 km wide seen from 15 km: the update must land on the posterior mode, not one linearised step towards it
    wide, start = np.array([3e3] * 3 + [20.0] * 3), x.copy()
    start[:6] += wide * np.array([1.0, -1.2, 0.8, 0.5, -0.5, 0.3])
    rec = Receivers(enu(18e3, 25e3, 0.0)[None])
    obs = stack(observe(rec, "az", 0.0, sigma=0.002), observe(rec, "el", 0.0, sigma=0.002), observe(rec, "rssi", 0.0, sigma=0.1))
    obs = obs.with_values(predict(obs, x))
    trk = EmitterTracker(start, np.diag(wide**2), gate_probability=1e-12)
    assert trk.update(obs).accepted

    def misfit(u):
        return np.r_[u, (obs.value - predict(obs, start + np.r_[u * wide, np.zeros(4)])) / np.sqrt(np.diag(obs.cov))]

    mode = least_squares(misfit, np.zeros(6), xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    np.testing.assert_allclose((trk.state[:6] - start[:6]) / wide, mode, atol=1e-3)


def test_tracker_follows_bearings_and_a_drifting_transmitter_frequency():
    rng = np.random.default_rng(20)
    pos, dt, q, drift, runs = enu_to_ecef(MIXED, ORIGIN), 2.0, 0.5, 4.0, 20
    prior = np.diag([100.0] * 3 + [10.0] * 3 + [50.0]) ** 2
    chol = np.linalg.cholesky(np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * q)

    def rows(t):
        rec = Receivers(pos, time_s=np.full(7, t))
        return stack(observe(rec, "az", 0.0, sigma=0.002), observe(rec, "el", 0.0, sigma=0.002), observe(rec, "foa", 0.0, sigma=2.0, carrier_hz=4e8))

    total = 0.0
    for _ in range(runs):
        x = make_state(enu(30e3, 30e3, 11e3), enu_to_ecef(np.array([80.0, 120, 0]), ORIGIN, vector=True), freq_offset_hz=200.0)
        start = x.copy()
        start[[0, 1, 2, 3, 4, 5, 7]] += np.sqrt(np.diag(prior)) * rng.standard_normal(7)
        trk = EmitterTracker(start, prior, free=("position", "velocity", "freq_offset_hz"), accel_psd=q, nuisance_psd={"freq_offset_hz": drift})
        for k in range(1, 13):
            kick = chol @ rng.standard_normal((2, 3))
            x[:3] += dt * x[3:6] + kick[0]
            x[3:6] += kick[1]
            x[7] += np.sqrt(drift * dt) * rng.standard_normal()
            assert trk.update(rows(k * dt).with_values(rows(0.0).simulated(x, rng).value)).accepted
        e = (trk.state - x)[trk.free]
        total += e @ np.linalg.solve(trk.cov, e)
    assert consistent(total, 7 * runs)
    with pytest.raises(ValueError, match="non-negative"):
        EmitterTracker(start, prior, free=("position", "velocity", "freq_offset_hz"), accel_psd=-1.0)


def test_association_reports_the_better_mirror_and_its_rival():
    """Nearly collinear receivers: both sides of the line gate the same detections, so one association has two positions."""
    rng = np.random.default_rng(0)
    sigma, rivals = 3e-7, 0
    for _ in range(12):
        rec = Receivers(enu_to_ecef(np.column_stack([np.sort(rng.normal(0, 5e4, 4)), rng.normal(0, 2e3, 4), np.full(4, 100.0)]), ORIGIN))
        st = make_state(on_surface(rng.normal(0, 3e4), rng.choice([-1, 1]) * rng.uniform(1e4, 5e4), 300.0))
        tdoa, ground = observe(rec, "tdoa", 0.0, sigma=sigma).simulated(st, rng), observe(rec, "height", 300.0, sigma=1.0)
        value = tdoa.value
        pairs = [PairDetections(i + 1, value[i : i + 1, None], np.full((1, 1), sigma)) for i in range(3)]
        (found,) = associate_emitters(rec, pairs, constraint=ground, max_missed=0)
        every = (found.solution, *found.solution.alternatives)
        assert all(found.solution.chi2 <= s.chi2 for s in every)
        near = locate(stack(tdoa, ground), initial=st)  # the minimum on the emitter's side of the line
        assert near.chi2 > found.solution.chi2 + 25.0 or min(np.linalg.norm(s.state[:3] - near.state[:3]) for s in every) < 1.0
        rivals += found.solution.ambiguous
    assert rivals >= 3
    with pytest.raises(ValueError, match="finite"):
        PairDetections(1, np.array([[np.nan]]), np.ones((1, 1)))


def test_association_untangles_emitters_with_clutter_and_a_miss():
    rng = np.random.default_rng(13)
    rec = Receivers(enu_to_ecef(MIXED, ORIGIN))
    truth = [make_state(on_surface(*p, 300.0)) for p in ((35e3, 40e3), (-30e3, 20e3), (10e3, -55e3))]
    sigma = 30e-9
    clean = np.array([predict(observe(rec, "tdoa", 0.0, sigma=1.0), t) for t in truth])
    pairs, label = [], []
    for k in range(6):
        value = np.append(clean[:, k] + rng.normal(0, sigma, 3), rng.uniform(-3e-4, 3e-4))  # one false alarm each
        owner = np.arange(4)
        if k == 2:
            value, owner = np.delete(value, 1), np.delete(owner, 1)  # emitter 1 is not heard here
        order = rng.permutation(value.size)
        pairs.append(PairDetections(k + 1, value[order, None], np.full((value.size, 1), sigma)))
        label.append(owner[order])
    ground = observe(rec, "height", 300.0, sigma=1.0)
    found = associate_emitters(rec, pairs, constraint=ground)
    assert len(found) == 3
    who = [int(np.argmin([np.linalg.norm(f.solution.position_ecef_m - t[:3]) for t in truth])) for f in found]
    assert sorted(who) == [0, 1, 2]
    for f, w in zip(found, who):
        assert [label[k][d] if d >= 0 else -1 for k, d in enumerate(f.detections)] == [w if not (w == 1 and k == 2) else -1 for k in range(6)]
        assert np.linalg.norm(f.solution.position_ecef_m - truth[w][:3]) < 100.0


def test_association_exchanges_detections_that_two_emitters_nearly_share():
    """Coarse data where the first receiver tried picks up the neighbour's detection: used to cost one of the two emitters."""
    sigma = 2e-6
    rec = Receivers(enu_to_ecef(MIXED[:6], ORIGIN))
    ground = observe(rec, "height", 300.0, sigma=1.0)
    for seed in (34, 20):
        rng = np.random.default_rng(seed)
        truth = [make_state(on_surface(*rng.uniform(-6e4, 6e4, 2), 300.0)) for _ in range(2)]
        clean = np.array([predict(observe(rec, "tdoa", 0.0, sigma=1.0), t) for t in truth])
        pairs = [PairDetections(k + 1, (clean[:, k] + rng.normal(0, sigma, 2))[:, None], np.full((2, 1), sigma)) for k in range(5)]
        found = associate_emitters(rec, pairs, constraint=ground)
        assert len(found) == 2
        assert all(a != b for a, b in zip(*(f.detections for f in found)))  # no detection is used twice
        for t in truth:
            assert min(np.linalg.norm(f.solution.position_ecef_m - t[:3]) for f in found) < 5e3
    silent = [*pairs[:2], PairDetections(3, np.zeros((0, 1)), np.zeros((0, 1))), *pairs[3:]]
    assert all(f.detections[2] == -1 for f in associate_emitters(rec, silent, constraint=ground))


def test_co_channel_emitters_from_iq_to_labelled_positions():
    """Three emitters on one frequency: rendered IQ -> correlation peaks -> association -> fixes."""
    fs, fc, n = 1e6, 4e8, 16_384
    rng = np.random.default_rng(1)
    rec = Receivers(enu_to_ecef(MIXED, ORIGIN), time_s=np.full(7, 0.5 * (n - 1) / fs))
    truth = [make_state(on_surface(*rng.uniform(-5e4, 5e4, 2), 300.0)) for _ in range(3)]
    y = sum(a * captures(st, rec, [None] * 7, fs, fc, n, 60 + k) for k, (st, a) in enumerate(zip(truth, (1.0, 0.8, 0.6))))
    y = y + 0.3 * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    pairs = [PairDetections.from_estimates(i, detect_delay_doppler(y[i], y[0], fs, carrier_hz=fc, delay_range_s=(-4e-4, 4e-4), band_hz=(-0.4e6, 0.4e6))) for i in range(1, 7)]
    found = associate_emitters(rec, pairs, constraint=observe(rec, "height", 300.0, sigma=1.0))
    assert len(found) == 3
    assert {int(np.argmin([np.linalg.norm(f.solution.position_ecef_m - t[:3]) for t in truth])) for f in found} == {0, 1, 2}
    assert all(min(np.linalg.norm(f.solution.position_ecef_m - t[:3]) for t in truth) < 30.0 for f in found)


def dpd_setup(n, fs, fc):
    rec = Receivers(enu_to_ecef(GROUND, ORIGIN), time_s=np.full(5, 0.5 * (n - 1) / fs))
    st = make_state(on_surface(21e3, 17e3, 500.0))
    return rec, st, captures(st, rec, [None] * 5, fs, fc, n, 14)


def test_direct_position_reaches_the_joint_bound_at_low_snr():
    fs, fc, n, bw, trials = 1e6, 4e8, 16_384, 0.8, 20
    rec, st, clean = dpd_setup(n, fs, fc)
    snr, noise = 0.15, np.array([0.3, 1.0, 4.0, 1.0, 0.6])  # unequal receivers must be weighted, not just averaged
    rng = np.random.default_rng(15)
    f = (np.arange(200) - 99.5) / 200 * bw * fs
    tdoa_cov = gaussian_fisher(predict(observe(rec, "toa", 0.0, sigma=1.0), st), np.full(f.size, snr / bw), noise, f, n / fs)
    bound = position_covariance_enu(crlb_state(stack(observe(rec, "tdoa", 0.0, cov=tdoa_cov), observe(rec, "height", 500.0, sigma=0.01)), st), st[:3])[:2, :2]
    total, nees, claimed = 0.0, 0.0, np.zeros(2)
    for _ in range(trials):
        y = np.sqrt(snr) * clean + np.sqrt(noise / 2)[:, None] * (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape))
        fix = direct_position(y, fs, rec, carrier_hz=fc, noise_power_w=noise, center_ecef_m=on_surface(20e3, 18e3, 500.0), radius_m=8e3, height_m=500.0, band_hz=(-0.4e6, 0.4e6))
        e = ecef_to_enu(fix.position_ecef_m, tuple(ecef_to_lla(st[:3])))[:2]
        total += e @ np.linalg.solve(bound, e)
        nees += e @ np.linalg.solve(fix.cov_enu, e)
        claimed += np.diag(fix.cov_enu) / np.diag(bound) / trials
    assert consistent(total, 2 * trials)
    assert consistent(nees, 2 * trials)
    np.testing.assert_allclose(claimed, 1.0, atol=0.1)


def test_direct_position_works_below_the_pairwise_threshold():
    """Over a 60 km search the individual correlations are lost in noise but their joint evidence still finds the emitter."""
    fs, fc, n = 1e6, 4e8, 16_384
    rec, st, clean = dpd_setup(n, fs, fc)
    rng = np.random.default_rng(16)
    pair_ok = joint_ok = 0
    for _ in range(6):
        y = np.sqrt(0.02) * clean + (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)) / np.sqrt(2)
        want = predict(observe(rec, "tdoa", 0.0, sigma=1.0), st)
        got = [estimate_delay_doppler(y[i], y[0], fs, carrier_hz=fc, delay_range_s=(-4e-4, 4e-4), band_hz=(-0.4e6, 0.4e6)).delay_s for i in range(1, 5)]
        pair_ok += np.max(np.abs(got - want)) < 1e-6
        fix = direct_position(y, fs, rec, carrier_hz=fc, noise_power_w=1.0, center_ecef_m=enu(0, 0, 0), radius_m=60e3, height_m=500.0, band_hz=(-0.4e6, 0.4e6))
        joint_ok += np.linalg.norm(fix.position_ecef_m - st[:3]) < 300.0
    assert joint_ok >= pair_ok + 3
    assert joint_ok >= 5


def test_direct_position_uses_clock_corrections_emitter_velocity_and_receiver_noise():
    fs, fc, n = 1e6, 4e8, 16_384
    rng = np.random.default_rng(21)
    tc = 0.5 * (n - 1) / fs
    rec = Receivers(enu_to_ecef(GROUND, ORIGIN), time_s=np.full(5, tc))
    vel = enu_to_ecef(np.array([180.0, -170.0, 0.0]), ORIGIN, vector=True)
    st = make_state(on_surface(21e3, 17e3, 500.0), vel)
    clocks = [ClockModel(offset_s=rng.normal(0, 3e-6), ffo=rng.normal(0, 1e-7)) for _ in range(5)]
    offset = np.array([c.error_s(5.0) - clocks[0].error_s(5.0) for c in clocks])
    sync = ClockSync(0, 5.0, offset, np.array([c.ffo - clocks[0].ffo for c in clocks]), np.zeros((10, 10)))
    noise = np.array([0.3, 1.0, 3.0, 1.0, 0.5])
    y = np.sqrt(3.0) * captures(st, rec, clocks, fs, fc, n, 22)
    y = y + np.sqrt(noise / 2)[:, None] * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    kw = {"carrier_hz": fc, "noise_power_w": noise, "center_ecef_m": on_surface(20e3, 18e3, 500.0), "radius_m": 8e3, "height_m": 500.0, "band_hz": (-0.4e6, 0.4e6)}
    truth = st[:3] + vel * tc

    def miss(**extra):
        fix = direct_position(y, fs, rec, **kw, **extra)
        e = ecef_to_enu(fix.position_ecef_m, tuple(ecef_to_lla(truth)))[:2]
        return e @ np.linalg.solve(fix.cov_enu, e)

    assert miss(velocity_mps=vel, sync=sync) < chi2.isf(1e-4, 2)
    assert miss(velocity_mps=vel) > 1e3


def test_direct_position_moving_receivers_height_and_validation():
    fs, fc, n = 1e6, 4e8, 16_384
    vel = enu_to_ecef(np.array([[250.0, 0, 0], [0.0, 200, 0], [-220.0, 50, 0], [0.0, -240, 0], [100.0, 200, 5]]), ORIGIN, vector=True)
    high = GROUND + np.outer([1e3, 12e3, 9e3, 11e3, 5e3], [0, 0, 1])
    tc = 0.5 * (n - 1) / fs
    base = enu_to_ecef(high, ORIGIN)
    rec = Receivers(base + vel * tc, vel, np.full(5, tc))
    st = make_state(on_surface(15e3, -20e3, 400.0))
    y = captures(st, Receivers(base, vel), [None] * 5, fs, fc, n, 17)
    rng = np.random.default_rng(18)
    y = y + 0.1 * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    kw = {"carrier_hz": fc, "noise_power_w": 0.02, "center_ecef_m": enu(10e3, -10e3, 0), "band_hz": (-0.4e6, 0.4e6)}
    fix = direct_position(y, fs, rec, radius_m=30e3, height_m=350.0, fit_height=True, **kw)
    e = ecef_to_enu(fix.position_ecef_m, tuple(ecef_to_lla(st[:3])))
    assert np.hypot(*e[:2]) < 5.0
    assert abs(e[2]) < 5 * np.sqrt(fix.cov_enu[2, 2]) < 100.0
    for bad in (lambda: direct_position(y[:2], fs, rec, radius_m=1e4, **kw), lambda: direct_position(y, fs, rec, radius_m=2e6, **kw), lambda: direct_position(y, fs, Receivers(base, time_s=np.arange(5)), radius_m=1e4, **kw)):
        with pytest.raises(ValueError):
            bad()
