"""Foundation checks: time, frames, clocks and the retarded-time renderer against closed-form physics."""

import gc
import weakref
from datetime import datetime, timezone

import numpy as np
import pytest

from torchsig.world import frames
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, BurstWaveform, PathTrack, StaticTrajectory, Trajectory, WaveformSource
from torchsig.world.epoch import SimEpoch
from torchsig.world.renderer import _band_kernel, _interp_core, render_path, resample_at


class ToneSource:
    """Analytic complex tone, valid at every index."""

    def __init__(self, f_hz, fs):
        self.f_hz, self.sample_rate_hz = f_hz, fs

    def read(self, start, count):
        return np.exp(2j * np.pi * np.mod(np.arange(start, start + count) * (self.f_hz / self.sample_rate_hz), 1.0))


class NoiseSource:
    """Band-limited (80 %) periodic noise."""

    def __init__(self, fs, n=1 << 16, seed=0, bw=0.8):
        rng = np.random.default_rng(seed)
        spec = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        spec[np.abs(np.fft.fftfreq(n)) > bw / 2] = 0
        x = np.fft.ifft(spec)
        self.iq = x / np.sqrt(np.mean(np.abs(x) ** 2))
        self.sample_rate_hz = fs

    def read(self, start, count):
        return self.iq[np.arange(start, start + count) % self.iq.size]


def linear_track(tau0, rate, *, gain=1.0, t1=1.0, k=9, **kw):
    t = np.linspace(-0.01, t1, k)
    return PathTrack("los", "p", t, tau0 + rate * t, np.full(k, gain, complex), **kw)


def test_epoch_against_published_gmst_and_gps_week():
    # Vallado, Fundamentals of Astrodynamics, example 3-5: 1992-08-20 12:14 UT1 -> GMST 152.578787810 deg
    ep = SimEpoch.from_utc(datetime(1992, 8, 20, 12, 14, tzinfo=timezone.utc))
    assert np.degrees(ep.gmst_rad(0.0)) == pytest.approx(152.578787810, abs=1e-6)
    for when in (datetime(2010, 6, 30, 23, 59, 45, tzinfo=timezone.utc), datetime(2016, 12, 31, 23, 59, 59, tzinfo=timezone.utc), datetime(2017, 1, 1, tzinfo=timezone.utc)):
        assert SimEpoch.from_utc(when).to_utc() == when
    assert SimEpoch.from_gps_week(1590, 345600).to_utc() == datetime(2010, 6, 30, 23, 59, 45, tzinfo=timezone.utc)
    ep = SimEpoch.from_utc(datetime(2026, 12, 22, tzinfo=timezone.utc))
    assert (ep.gps_week, ep.gps_tow_s) == (2450, 2 * 86400 + 18)
    assert ep.to_utc(1.5) == datetime(2026, 12, 22, 0, 0, 1, 500000, tzinfo=timezone.utc)
    rate = (ep.gmst_rad(100.0) - ep.gmst_rad(0.0)) / 100.0
    assert rate == pytest.approx(frames.OMEGA_EARTH_RAD_S, rel=1e-6)


def test_frames_round_trip_and_known_point():
    rng = np.random.default_rng(1)
    lla = np.column_stack([rng.uniform(-90, 90, 500), rng.uniform(-180, 180, 500), rng.uniform(-100, 4e7, 500)])
    ecef = frames.lla_to_ecef(lla)
    np.testing.assert_allclose(frames.lla_to_ecef(frames.ecef_to_lla(ecef)), ecef, atol=1e-6)
    np.testing.assert_allclose(frames.lla_to_ecef(np.array([0.0, 90.0, 0.0])), [0, frames.WGS84_A_M, 0], atol=1e-6)
    o = (48.0, 11.0, 50.0)
    pts = rng.normal(0, 1e5, (20, 3))
    np.testing.assert_allclose(frames.ecef_to_enu(frames.enu_to_ecef(pts, o), o), pts, atol=1e-6)
    az, el = frames.az_el_from_enu(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]))
    np.testing.assert_allclose(np.degrees(az[:2]), [90, 0])
    np.testing.assert_allclose(np.degrees(el), [0, 0, 90])


def test_inertial_velocity_is_derivative_of_position():
    ep, w = SimEpoch(1_450_000_000), 1e-3
    p = lambda t: np.array([7e6 * np.cos(w * t), 7e6 * np.sin(w * t), 1e5 * t])
    v = lambda t: np.array([-7e3 * np.sin(w * t), 7e3 * np.cos(w * t), 1e5])
    pe = [frames.inertial_to_ecef(p(t), v(t), ep.gmst_rad(t))[0] for t in (99.9, 100.1)]
    ve = frames.inertial_to_ecef(p(100.0), v(100.0), ep.gmst_rad(100.0))[1]
    np.testing.assert_allclose((pe[1] - pe[0]) / 0.2, ve, atol=1e-2)


def test_contract_protocols():
    assert isinstance(StaticTrajectory((1.0, 2.0, 3.0)), Trajectory)
    assert isinstance(ArrayWaveform(np.ones(4), 1.0), WaveformSource)
    w = ArrayWaveform(np.arange(1, 4), 1.0, start_index=2, period=5)
    np.testing.assert_array_equal(w.read(0, 9).real, [0, 0, 1, 2, 3, 0, 0, 1, 2])
    b = BurstWaveform(((3, np.ones(4), 0.1),), 1.0)
    np.testing.assert_allclose(np.concatenate([b.read(0, 5), b.read(5, 5)]), b.read(0, 10), atol=1e-6)


@pytest.mark.parametrize("v_mps", [-7500.0, 0.0, 300.0])
def test_doppler_sign_and_magnitude(v_mps):
    """Receding (range rate > 0) lowers the received frequency by f_c*v/c, plus the same factor on the modulation."""
    fc, fs, f_bb = 1.57542e9, 1e6, 10e3
    y = render_path(ToneSource(f_bb, fs), linear_track(0.07, v_mps / C_LIGHT_MPS), tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=0, num_samples=100_000)[0]
    f = np.polyfit(np.arange(y.size) / fs, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi)
    assert f == pytest.approx(f_bb - (fc + f_bb) * v_mps / C_LIGHT_MPS, abs=1e-3)
    assert np.std(np.abs(y)) < 1e-4


def test_absolute_phase_and_fractional_delay_match_closed_form():
    fc, fs, f_bb, tau = 2.4e9, 20e6, 3.21e6, 12.3456789e-6
    y = render_path(ToneSource(f_bb, fs), linear_track(tau, 0.0, gain=0.5j), tx_carrier_hz=fc, rx_center_hz=fc - 1e6, rx_rate_hz=fs, start_index=777, num_samples=5000, tx_power_w=4.0)[0]
    t = (777 + np.arange(5000)) / fs
    ref = 0.5j * 2.0 * np.exp(2j * np.pi * (np.mod(1e6 * t, 1) + np.mod(f_bb * (t - tau), 1) - np.mod(fc * tau, 1)))
    assert np.max(np.abs(y - ref)) < 2e-4


def test_large_clock_offset_leaves_no_timing_error():
    """A receiver clock 1 s ahead and 20 ppm fast samples at exactly ``t = (reading - offset) / (1 + ffo)``."""
    fs, f_bb, offset, ffo = 1e6, 0.2e6, 1.0, 20e-6
    start = 1_500_000
    y = render_path(ToneSource(f_bb, fs), linear_track(0.0, 0.0), tx_carrier_hz=1e9, rx_center_hz=1e9, rx_rate_hz=fs, start_index=start, num_samples=2000, rx_clock=ClockModel(offset_s=offset, ffo=ffo))[0]
    reading = (start + np.arange(2000)) / fs
    t = (reading - offset) / (1.0 + ffo)
    expected = np.exp(2j * np.pi * np.mod(1e9 * (t - reading) + f_bb * t, 1.0))
    assert np.max(np.abs(y - expected)) < 0.01  # the former single step was 400 ps off: 2.5 rad at 1 GHz


def test_chunk_and_split_invariance_with_noisy_clocks():
    src = NoiseSource(5e6)
    kw = {"tx_carrier_hz": 1e9, "rx_center_hz": 1.0003e9, "rx_rate_hz": 4e6, "tx_clock": ClockModel.from_preset("tcxo", seed=3), "rx_clock": ClockModel.from_preset("ocxo", seed=4, offset_sigma_s=1e-6)}
    trk = linear_track(0.0012, 1e-6)
    full = render_path(src, trk, start_index=60_000, num_samples=80_000, **kw)[0]
    parts = np.concatenate([render_path(src, trk, start_index=s, num_samples=n, **kw)[0] for s, n in ((60_000, 1), (60_001, 40_000), (100_001, 39_999))])
    np.testing.assert_array_equal(full, parts)


def test_clock_error_signs():
    """A fast receiver sees a lower frequency; a fast transmitter emits a higher one; a common offset cancels."""
    fc, fs = 1e9, 1e6
    def f_of(**ck):
        y = render_path(ToneSource(0.0, fs), linear_track(1e-3, 0.0), tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=0, num_samples=100_000, **ck)[0]
        return np.polyfit(np.arange(y.size) / fs, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi)
    assert f_of(rx_clock=ClockModel(ffo=1e-6)) == pytest.approx(-1000.0, rel=1e-5)
    assert f_of(tx_clock=ClockModel(ffo=1e-6)) == pytest.approx(1000.0, rel=1e-5)
    assert abs(f_of(tx_clock=ClockModel(ffo=1e-6), rx_clock=ClockModel(ffo=1e-6))) < 0.01


def test_array_elements_carry_true_time_delay():
    fc, fs, k = 3e9, 50e6, 9
    d = 0.5 * C_LIGHT_MPS / fc * np.arange(4)
    trk = linear_track(1e-5, 0.0, k=k, element_delay_s=np.tile(-d * np.sin(0.4) / C_LIGHT_MPS, (k, 1)))
    y = render_path(ToneSource(0.0, fs), trk, tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=0, num_samples=64, num_elements=4)
    np.testing.assert_allclose(np.angle(y[1:, 0] / y[:-1, 0]), np.pi * np.sin(0.4), atol=1e-6)


def test_out_of_band_source_is_rejected_not_aliased():
    src = NoiseSource(2e6)
    kw = {"rx_center_hz": 1e9, "rx_rate_hz": 2e6, "start_index": 0, "num_samples": 8192}
    on = render_path(src, linear_track(1e-4, 0.0), tx_carrier_hz=1e9, **kw)[0]
    half = render_path(src, linear_track(1e-4, 0.0), tx_carrier_hz=1.001e9, **kw)[0]
    off = render_path(src, linear_track(1e-4, 0.0), tx_carrier_hz=1.003e9, **kw)[0]
    assert np.mean(np.abs(on) ** 2) == pytest.approx(1.0, abs=0.05)
    assert np.mean(np.abs(half) ** 2) == pytest.approx(0.5, abs=0.06)
    f = np.fft.fftfreq(half.size)
    p = np.abs(np.fft.fft(half * np.blackman(half.size))) ** 2
    assert p[(f < -0.05) & (f > -0.45)].sum() < 1e-4 * p.sum()
    assert not off.any()


def test_position_just_below_an_integer_stays_inside_the_kernel_table():
    """``x - floor(x)`` is exactly 1.0 for ``x = -1e-18``; the row after the table must not be read."""
    table, half = _band_kernel(1e6, 0.0, 1e6)
    guarded = np.concatenate([table, np.full((1, table.shape[1]), np.nan)])[:-1]
    out = np.empty(1, dtype=np.complex128)
    _interp_core(np.arange(200.0) + 0j, 0, np.array([99]), np.array([-1e-18 - np.floor(-1e-18)]), guarded, half, out)
    assert out[0] == pytest.approx(100.0, abs=1e-3)


def test_kernel_cache_is_shared_but_bounded():
    assert _band_kernel(1e6, 0.0, 1e6)[0] is _band_kernel(1e6, 0.0, 1e6)[0]
    assert not _band_kernel(1e6, 0.0, 1e6)[0].flags.writeable
    held = [weakref.ref(_band_kernel(1e7, 1e3 * k, 1e5)[0]) for k in range(6)]  # 52 MB each
    gc.collect()
    assert sum(r() is not None for r in held) <= 2


def test_pass_band_follows_the_doppler_shift():
    """A closing satellite: what is filtered is what arrives in the band, not what would arrive without motion."""
    fc, shift = 40e9, 250e3
    trk = linear_track(0.01, -shift / fc)
    kw = {"tx_carrier_hz": fc, "start_index": 0, "num_samples": 100_000}
    tuned = render_path(ToneSource(0.0, 200e3), trk, rx_center_hz=fc + shift, rx_rate_hz=200e3, **kw)[0]
    np.testing.assert_allclose(np.abs(tuned[200:]), 1.0, atol=1e-3)
    parts = [render_path(ToneSource(0.0, 200e3), trk, rx_center_hz=fc + shift, rx_rate_hz=200e3, tx_carrier_hz=fc, start_index=a, num_samples=n)[0] for a, n in ((0, 65_000), (65_000, 35_000))]
    np.testing.assert_array_equal(np.concatenate(parts), tuned)
    # a component that arrives 100 kHz outside a 1 MHz channel must not fold back into it
    assert np.abs(render_path(ToneSource(0.35e6, 2e6), trk, rx_center_hz=fc, rx_rate_hz=1e6, **kw)[0]).max() < 1e-3
    # and one that arrives just inside is kept, although it left outside
    np.testing.assert_allclose(np.abs(render_path(ToneSource(-0.6e6, 2e6), trk, rx_center_hz=fc, rx_rate_hz=1e6, **kw)[0]), 1.0, atol=1e-2)


def test_resampling_silence_gives_zeros():
    x = np.zeros(200, dtype=np.complex128)
    x[150:] = 1.0
    out = resample_at(ArrayWaveform(x, 1e6), np.arange(10, 50), np.full(40, 0.5))
    assert out.shape == (40,)
    assert not out.any()


def test_carrier_and_group_delay_can_diverge():
    """Ionosphere: code delayed and phase advanced by the same amount -> code/carrier Doppler of opposite sign."""
    fc, fs = 1.17645e9, 25e6
    t = np.linspace(-0.01, 1, 9)
    trk = PathTrack("los", "p", t, 1e-3 + 1e-8 * t, np.ones(9, complex), phase_delay_s=1e-3 - 1e-8 * t)
    y = render_path(ToneSource(0.0, fs), trk, tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=0, num_samples=250_000)[0]
    f = np.polyfit(np.arange(y.size) / fs, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi)
    assert f == pytest.approx(fc * 1e-8, rel=1e-4)


def test_clock_white_fm_allan_deviation():
    ck = ClockModel(white_fm_adev_1s=1e-10, seed=5, horizon_s=400.0, noise_step_s=0.01)
    x = ck.error_s(np.arange(0, 400, 1.0))
    adev = np.sqrt(0.5 * np.mean((x[2:] - 2 * x[1:-1] + x[:-2]) ** 2))
    assert adev == pytest.approx(1e-10, rel=0.2)


def test_noisy_transmitter_clock_keeps_its_frequency_offset_before_time_zero():
    """Light that left before t = 0 still carries the transmitter's deterministic frequency offset."""
    ck = ClockModel(ffo=1e-7, white_fm_adev_1s=1e-15)
    y = render_path(ToneSource(0.0, 1e5), linear_track(0.12, 0.0), tx_carrier_hz=1.5e9, rx_center_hz=1.5e9, rx_rate_hz=1e5, start_index=0, num_samples=10_000, tx_clock=ck)[0]
    f = np.polyfit(np.arange(y.size) / 1e5, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi)
    assert f == pytest.approx(150.0, abs=0.01)
    assert ck.error_s(-5.0) == pytest.approx(-5e-7)
    with pytest.raises(ValueError, match="horizon"):
        ck.error_s(100.0)
