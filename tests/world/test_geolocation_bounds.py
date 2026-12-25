"""Error bounds against closed forms, an independent Gaussian Fisher information and Monte Carlo."""

import numpy as np
import pytest

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import ecef_to_lla, enu_to_ecef, lla_to_ecef
from torchsig.world.geolocation import (
    Receivers,
    circular_error_probable,
    crlb_aoa,
    crlb_fdoa_hz,
    crlb_state,
    crlb_tdoa_from_spectra,
    crlb_tdoa_s,
    crlb_toa_s,
    effective_snr,
    error_ellipse,
    error_map,
    gdop_map,
    locate,
    make_state,
    observe,
    phase_error_covariance,
    position_covariance_enu,
    predict,
    rms_width,
    stack,
    steering_matrix,
    tdoa_covariance,
    with_receiver_errors,
)

ORIGIN = (35.0, -100.0, 300.0)


def ring(n, radius, height=0.0):
    a = 2 * np.pi * np.arange(n) / n
    return enu_to_ecef(np.column_stack([radius * np.cos(a), radius * np.sin(a), np.full(n, height)]), ORIGIN)


def test_rms_widths_and_steins_constants():
    f = np.linspace(-5e5, 5e5, 100_001)
    assert rms_width(np.ones(f.size), f) == pytest.approx(1e6 / np.sqrt(12), rel=1e-4)
    assert rms_width(np.exp(-0.5 * (f / 3e4) ** 2), f + 7e6) == pytest.approx(3e4, rel=1e-6)
    # Stein (1981): sigma_TDOA = 0.55 / (B sqrt(BTg)), sigma_FDOA = 0.55 / (T sqrt(BTg))
    g = effective_snr(0.3, 2.0)
    assert g == pytest.approx(2 / (1 / 0.3 + 1 / 2 + 1 / 0.6))
    assert crlb_tdoa_s(0.3, 2.0, 1e6, 0.01) * 1e6 * np.sqrt(1e4 * g) == pytest.approx(0.55, abs=0.002)
    assert crlb_fdoa_hz(0.3, 2.0, 1e6, 0.01) * 0.01 * np.sqrt(1e4 * g) == pytest.approx(0.55, abs=0.002)
    assert crlb_tdoa_s(0.3, np.inf, 1e6, 0.01) == pytest.approx(crlb_toa_s(0.3 * 1e4, 1e6 / np.sqrt(12)))


def gaussian_fisher(delays, snr, noise, freq, duration):
    """Slepian-Bangs information on delays of a common Gaussian signal, unknown phases eliminated; no TDOA formula involved."""
    m = len(delays)
    info = np.zeros((2 * m, 2 * m))
    for f, s in zip(freq, snr):
        a = np.exp(-2j * np.pi * f * delays)
        cov = s * np.outer(a, a.conj()) + np.diag(noise)
        inv = np.linalg.inv(cov)
        grads = []
        for scale in (-2j * np.pi * f, 1j):
            for i in range(m):
                d = np.zeros((m, m), complex)
                d[i] += scale * s * a[i] * a.conj()
                d[:, i] += np.conj(scale * s * a[i] * a.conj())
                grads.append(inv @ d)
        info += np.array([[np.trace(x @ y).real for x in grads] for y in grads])
    info *= duration * (freq[1] - freq[0])
    keep = np.r_[1:m, m + 1 : 2 * m]  # receiver 0 is the reference for both delay and phase
    return np.linalg.inv(info[np.ix_(keep, keep)])[: m - 1, : m - 1]


def test_tdoa_bounds_equal_an_independent_gaussian_fisher_information():
    f = np.linspace(-5e5, 5e5, 401)
    delays = np.array([0.0, 3e-6])
    flat = gaussian_fisher(delays, np.full(f.size, 0.4), np.array([1.0, 2.0]), f, 0.01)
    assert crlb_tdoa_s(0.4, 0.2, 1e6, 0.01) == pytest.approx(np.sqrt(flat[0, 0]), rel=0.01)
    shape = np.exp(-0.5 * ((f - 1e5) / 1.5e5) ** 2)
    coloured = gaussian_fisher(delays, shape, np.array([0.5, 0.1]), f, 0.01)
    assert crlb_tdoa_from_spectra(shape, 0.5, 0.1, f, 0.01) == pytest.approx(np.sqrt(coloured[0, 0]), rel=1e-6)


def test_aoa_bound_matches_uniform_line_array_formula():
    """Broadside-referenced ULA: var = 6 / (N SNR M (M^2-1) (k d cos)^2), times 1 + 1/(M SNR) for an unknown random signal."""
    fc, m, n, snr = 3e9, 12, 500, 0.7
    d = 0.5 * C_LIGHT_MPS / fc
    for az in (0.0, 0.8):
        got = crlb_aoa(np.outer(np.arange(m) * d, [1.0, 0, 0]), az, 0.0, fc, snr, n, fit_elevation=False)[0, 0]
        want = 6 / (n * snr * m * (m * m - 1) * (np.pi * np.cos(az)) ** 2) * (1 + 1 / (m * snr))
        assert got == pytest.approx(want, rel=1e-9)
    line = np.outer(np.arange(m) * d, [1.0, 0, 0])
    assert phase_error_covariance(line, 0.3, 0.0, fc, 0.1, fit_elevation=False)[0, 0] == pytest.approx(0.01 * 12 / (m * (m * m - 1) * (np.pi * np.cos(0.3)) ** 2))
    with pytest.raises(ValueError, match="not observable"):
        crlb_aoa(line, 0.3, 0.1, fc, snr, n)


def test_aoa_bound_of_two_close_sources_equals_a_numerical_gaussian_fisher_information():
    """Slepian-Bangs over angles, the full source covariance and the noise power, with every nuisance inverted out numerically."""
    ring8 = 0.09 * np.column_stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4), np.zeros(8)])
    array, fc, n = np.vstack([ring8, [[0, 0, 0.08], [0.02, 0.03, 0.15]]]), 1.5e9, 500

    def covariance(q):  # az, el, powers, complex cross power, noise power
        a = steering_matrix(array, q[:2], q[2:4], fc)
        return a @ np.array([[q[4], q[6] - 1j * q[7]], [q[6] + 1j * q[7], q[5]]]) @ a.conj().T + q[8] * np.eye(10)

    q = np.array([1.0, 1.35, 0.3, 0.45, 10.0, 2.0, 0.0, 0.0, 1.0])
    slopes = [np.linalg.solve(covariance(q), covariance(q + h) - covariance(q - h)) / 2e-6 for h in 1e-6 * np.eye(9)]
    fisher = n * np.array([[np.trace(x @ y).real for x in slopes] for y in slopes])
    np.testing.assert_allclose(crlb_aoa(array, q[:2], q[2:4], fc, q[4:6], n), np.linalg.inv(fisher)[:4, :4], rtol=1e-4)


@pytest.mark.parametrize("n", [3, 4, 7])
def test_dilution_of_precision_of_a_ring(n):
    """Emitter at the centre of n equally spaced receivers: horizontal DOP is 2 / sqrt(n)."""
    dop = gdop_map(Receivers(ring(n, 50e3)), enu_to_ecef(np.zeros((1, 3)), ORIGIN), known_height=True)
    assert dop["hdop"][0] == pytest.approx(2 / np.sqrt(n), rel=1e-3)
    assert not np.isfinite(gdop_map(Receivers(ring(3, 50e3)), enu_to_ecef(np.zeros((1, 3)), ORIGIN))["gdop"][0])  # 3 receivers, unknown height


def test_unknown_emission_time_toa_equals_correlated_tdoa():
    sigma = np.array([10e-9, 25e-9, 5e-9, 40e-9, 15e-9])
    rec = Receivers(np.vstack([ring(4, 60e3), enu_to_ecef(np.array([[5e3, 9e3, 15e3]]), ORIGIN)]))
    st = make_state(enu_to_ecef(np.array([20e3, -70e3, 8e3]), ORIGIN))
    via_toa = crlb_state(observe(rec, "toa", 0.0, sigma=sigma), st, free=("position", "emission_time_s"))[:3, :3]
    for ref in (0, 3):
        np.testing.assert_allclose(crlb_state(observe(rec, "tdoa", 0.0, cov=tdoa_covariance(sigma, ref), ref=ref), st), via_toa, rtol=1e-3)
    naive = crlb_state(observe(rec, "tdoa", 0.0, sigma=np.hypot(sigma[1:], sigma[0])), st)
    assert np.trace(naive) > 1.05 * np.trace(via_toa)  # treating shared-reference noise as independent is not equivalent


def test_rssi_ranging_and_bearing_position_bounds():
    rec = Receivers(enu_to_ecef(np.zeros((1, 3)), ORIGIN))
    st = make_state(enu_to_ecef(np.array([0.0, 2000.0, 0.0]), ORIGIN), path_loss_exponent=3.0)
    obs = stack(observe(rec, "rssi", 0.0, sigma=2.0), observe(rec, "az", 0.0, sigma=0.01), observe(rec, "el", 0.0, sigma=0.02))
    got = np.sqrt(np.diag(position_covariance_enu(crlb_state(obs, st), st[:3])))
    np.testing.assert_allclose(got, [0.01 * 2000, np.log(10) / 10 * 2.0 / 3.0 * 2000, 0.02 * 2000], rtol=2e-3)


def test_receiver_position_and_clock_errors_against_monte_carlo():
    rng = np.random.default_rng(3)
    pos = np.vstack([ring(4, 60e3), enu_to_ecef(np.array([[5e3, 9e3, 15e3]]), ORIGIN)])
    st = make_state(enu_to_ecef(np.array([20e3, -70e3, 8e3]), ORIGIN), np.array([100.0, 40, 0]))
    fc = 4e8

    def rows(p, v):
        r = Receivers(p, v)
        return stack(observe(r, "tdoa", 0.0, sigma=1e-12), observe(r, "fdoa", 0.0, sigma=1e-6, carrier_hz=fc))

    base = rows(pos, np.zeros((5, 3)))
    extra = with_receiver_errors(base, st, position_sigma_m=20.0, velocity_sigma_mps=0.1, clock_sigma_s=30e-9, clock_rate_sigma=1e-9).cov
    draws = []
    for _ in range(3000):
        x, y = rng.normal(0, 30e-9, 5), rng.normal(0, 1e-9, 5)
        v = predict(rows(pos + rng.normal(0, 20, (5, 3)), rng.normal(0, 0.1, (5, 3))), st)
        draws.append(v + np.r_[x[1:] - x[0], -fc * (y[1:] - y[0])])
    mc = np.cov(np.array(draws).T)
    d = np.sqrt(np.diag(mc))
    np.testing.assert_allclose(np.sqrt(np.diag(extra)) / d, 1.0, atol=0.06)
    np.testing.assert_allclose((extra - mc) / np.outer(d, d), 0.0, atol=0.1)


def test_receiver_position_error_turns_a_northerly_bearing_by_error_over_range():
    rec = Receivers(enu_to_ecef(np.zeros((1, 3)), ORIGIN))
    st = make_state(enu_to_ecef(np.array([0.0, 5000.0, 0.0]), ORIGIN))  # azimuth wraps between 0 and 2 pi right here
    noisy = with_receiver_errors(observe(rec, "az", 0.0, sigma=1e-6), st, position_sigma_m=10.0)
    assert np.sqrt(noisy.cov[0, 0]) == pytest.approx(10.0 / 5000.0, rel=1e-3)


def test_circular_error_probable_and_ellipse():
    assert circular_error_probable(np.diag([9.0, 9.0])) == pytest.approx(3 * np.sqrt(2 * np.log(2)), rel=1e-9)
    assert circular_error_probable(np.diag([9.0, 9.0]), 0.95) == pytest.approx(3 * np.sqrt(2 * np.log(20)), rel=1e-9)
    assert circular_error_probable(np.diag([4.0, 0.0])) == pytest.approx(2 * 0.674489750, rel=1e-4)
    assert circular_error_probable(np.diag([4.0, 0.0]), 0.95) == pytest.approx(2 * 1.959963985, rel=1e-4)
    for ratio in (0.4, 0.6, 0.9):  # standard linear approximation 0.589 (a + b), good to about 3 % in this range
        assert circular_error_probable(np.diag([1.0, ratio**2])) == pytest.approx(0.589 * (1 + ratio), rel=0.03)
    cov = np.array([[900.0, 500.0], [500.0, 400.0]])
    xy = np.random.default_rng(4).multivariate_normal([0, 0], cov, 200_000)
    for p in (0.5, 0.95):
        assert np.mean(np.hypot(*xy.T) < circular_error_probable(cov, p)) == pytest.approx(p, abs=0.004)
        e = error_ellipse(cov, p)
        along = xy @ [np.sin(e.azimuth_rad), np.cos(e.azimuth_rad)]
        across = xy @ [np.cos(e.azimuth_rad), -np.sin(e.azimuth_rad)]
        assert np.mean((along / e.semi_major_m) ** 2 + (across / e.semi_minor_m) ** 2 < 1) == pytest.approx(p, abs=0.004)
    with pytest.raises(ValueError):
        circular_error_probable(np.array([[1.0, 2.0], [2.0, 1.0]]))
    for v in np.random.default_rng(5).standard_normal((40, 2)):  # rank one up to rounding: a line, not an invalid covariance
        assert circular_error_probable(np.outer(v, v)) == pytest.approx(0.674489750 * np.hypot(*v), rel=1e-4)
        assert error_ellipse(np.outer(v, v)).semi_minor_m < 1e-6


def test_bounds_reject_inputs_with_no_valid_answer():
    line = np.outer(np.arange(8) * 0.1, [1.0, 0, 0])
    with pytest.raises(ValueError, match="not observable"):
        phase_error_covariance(line, 0.7, 0.3, 1.5e9, 0.1)  # one cone angle cannot give two angles
    f = np.fft.fftfreq(64, 1e-6)
    assert crlb_tdoa_from_spectra(np.ones(64), 1.0, 1.0, f, 0.01) == pytest.approx(crlb_tdoa_from_spectra(np.ones(64), 1.0, 1.0, np.sort(f)[::-1], 0.01))
    with pytest.raises(ValueError, match="uniform"):
        crlb_tdoa_from_spectra(np.ones(8), 1.0, 1.0, np.arange(8.0) ** 2, 0.01)
    rec = Receivers(ring(4, 60e3))
    st = make_state(enu_to_ecef(np.array([20e3, -70e3, 8e3]), ORIGIN))
    with pytest.raises(ValueError, match="non-negative"):
        with_receiver_errors(observe(rec, "tdoa", 0.0, sigma=1e-9), st, position_sigma_m=-10.0)


def test_error_map_predicts_solver_scatter():
    rng = np.random.default_rng(6)
    rec = Receivers(ring(5, 80e3))
    obs = stack(observe(rec, "tdoa", 0.0, cov=tdoa_covariance(np.full(5, 40e-9))), observe(rec, "height", 0.0, sigma=0.5))
    pts = lla_to_ecef(np.array([[35.3, -99.9, 0.0], [36.4, -98.0, 0.0]]))
    cov = error_map(obs, pts)
    assert np.sqrt(np.trace(cov[1][:2, :2])) > 3 * np.sqrt(np.trace(cov[0][:2, :2]))
    for p, c in zip(pts, cov):
        st = make_state(p)
        e = np.array([locate(obs.simulated(st, rng), initial=st).lla - ecef_to_lla(p) for _ in range(300)])
        east, north = e[:, 1] * np.pi / 180 * 6378137 * np.cos(np.radians(ecef_to_lla(p)[0])), e[:, 0] * np.pi / 180 * 6.36e6
        assert np.std(east) == pytest.approx(np.sqrt(c[0, 0]), rel=0.15)
        assert np.std(north) == pytest.approx(np.sqrt(c[1, 1]), rel=0.15)
