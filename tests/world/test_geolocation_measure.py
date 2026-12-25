"""Measurements from IQ against rendered truth, published bounds and Monte Carlo statistics."""

import numpy as np
import pytest
from scipy.stats import chi2

from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, PathTrack
from torchsig.world.frames import unit_from_az_el
from torchsig.world.geolocation import (
    calibrate_array,
    count_sources,
    crlb_aoa,
    crlb_fdoa_hz,
    crlb_rssi_db,
    crlb_tdoa_s,
    crlb_toa_s,
    cross_ambiguity,
    detect_delay_doppler,
    effective_snr,
    estimate_aoa,
    estimate_delay_doppler,
    estimate_rssi,
    estimate_toa,
    random_array_errors,
    root_music,
    steering_matrix,
    track_tdoa_fdoa,
)
from torchsig.world.renderer import render_path

FC = 1.5e9


def band_noise(n, bw, seed, center=0.0):
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    spec[np.abs(np.fft.fftfreq(n) - center) > bw / 2] = 0
    x = np.fft.ifft(spec)
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def awgn(rng, shape, power=1.0):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * np.sqrt(power / 2)


def track(delay, t0, t1, k=41):
    t = np.linspace(t0, t1, k)
    return PathTrack("los", "p", t, delay(t), np.ones(k, complex))


def in_chi2_band(total, dof, prob=1e-3):
    return chi2.ppf(prob / 2, dof) < total < chi2.isf(prob / 2, dof)


def test_satellite_grade_delay_doppler_and_migration():
    """Rendered IQ with 4 ms delay, 18 kHz Doppler, Doppler rate and 1.5 samples of range migration."""
    fs, n, start = 2e6, 60_000, 20_000
    src = ArrayWaveform(band_noise(1 << 17, 0.8, 1), fs, period=1 << 17)
    ref_trk, trk = track(lambda t: 3e-3 + 1e-6 * t, -0.01, 0.06), track(lambda t: 7.2345678e-3 - 1.2e-5 * t + 1e-6 * t * t, -0.01, 0.06)
    kw = {"tx_carrier_hz": FC, "rx_center_hz": FC, "rx_rate_hz": fs, "start_index": start, "num_samples": n}
    ref, y = render_path(src, ref_trk, **kw)[0], render_path(src, trk, **kw)[0]
    est = estimate_delay_doppler(y, ref, fs, carrier_hz=FC, delay_range_s=(3e-3, 5e-3), doppler_range_hz=(-25e3, 25e3), doppler_rate_hz_s=-FC * 2e-6, band_hz=(-0.8e6, 0.8e6))
    tdoa, fdoa = track_tdoa_fdoa(trk, ref_trk, np.array([start / fs + est.epoch_s]), FC)
    assert fdoa[0] > 18e3
    assert est.delay_s == pytest.approx(tdoa[0], abs=1e-12)
    assert est.doppler_hz == pytest.approx(fdoa[0], abs=2e-3)
    assert est.coherence > 0.99999  # nothing left uncompensated
    assert est.false_alarm_probability == 0.0
    blurred = estimate_delay_doppler(y, ref, fs, carrier_hz=FC, delay_range_s=(3e-3, 5e-3), doppler_range_hz=(-25e3, 25e3), band_hz=(-0.8e6, 0.8e6))
    assert blurred.coherence < 0.95


def test_known_doppler_rate_is_removed_before_acquisition():
    """3 kHz/s over half a second sweeps the Doppler across dozens of coarse bins, so it cannot wait for the fine stage."""
    fs, n, rate = 2e5, 100_000, 3000.0
    mid = 0.5 * n / fs
    src = ArrayWaveform(band_noise(1 << 17, 0.8, 40), fs, period=1 << 17)
    ref_trk = track(lambda t: 1e-3 + 0.0 * t, -0.05, 0.55)
    trk = track(lambda t: 1.5e-3 - 1e-6 * (t - mid) - 0.5 * rate / FC * (t - mid) ** 2, -0.05, 0.55)
    kw = {"tx_carrier_hz": FC, "rx_center_hz": FC, "rx_rate_hz": fs, "start_index": 0, "num_samples": n}
    ref, y = render_path(src, ref_trk, **kw)[0], render_path(src, trk, **kw)[0]
    search = {"carrier_hz": FC, "delay_range_s": (0, 1e-3), "doppler_range_hz": (-5e3, 5e3), "doppler_rate_hz_s": rate, "band_hz": (-8e4, 8e4)}
    est = estimate_delay_doppler(y, ref, fs, **search)
    tdoa, fdoa = track_tdoa_fdoa(trk, ref_trk, np.array([est.epoch_s]), FC)
    assert est.delay_s == pytest.approx(tdoa[0], abs=1e-10)
    assert est.doppler_hz == pytest.approx(fdoa[0], abs=5e-3)
    assert est.coherence > 0.9999
    surface = cross_ambiguity(y, ref, fs, block_s=0.02, **search)
    assert surface.power.max() > 0.85
    assert abs(surface.doppler_hz[np.unravel_index(np.argmax(surface.power), surface.power.shape)[0]] - fdoa[0]) < 25.0


@pytest.mark.parametrize(("slope", "rate"), [(1.3e-4, 0.0), (0.0, 1.5e6), (-6e-5, -8e5)])
def test_coarse_blocks_follow_range_migration(slope, rate):
    """Delays drift by 10 to 26 samples from the middle of the capture to its ends, so blocks only add up if each is shifted the right way."""
    fs, n = 2e6, 400_000
    mid = 0.5 * n / fs
    src = ArrayWaveform(band_noise(1 << 19, 0.8, 45), fs, period=1 << 19)
    ref_trk = track(lambda t: 1e-3 + 0.0 * t, -0.05, 0.25)
    trk = track(lambda t: 1.5e-3 - slope * (t - mid) - 0.5 * rate / FC * (t - mid) ** 2, -0.05, 0.25)
    kw = {"tx_carrier_hz": FC, "rx_center_hz": FC, "rx_rate_hz": fs, "start_index": 0, "num_samples": n}
    ref, y = render_path(src, ref_trk, **kw)[0], render_path(src, trk, **kw)[0]
    fd = slope * FC
    s = cross_ambiguity(y, ref, fs, carrier_hz=FC, delay_range_s=(4.5e-4, 5.5e-4), doppler_range_hz=(fd - 2e3, fd + 2e3), doppler_rate_hz_s=rate, block_s=5e-4)
    assert s.power.max() > 0.7
    assert abs(s.delay_s[np.argmax(s.power.max(axis=0))] - 5e-4) < 1.5 / fs


def test_band_limit_follows_the_doppler_rate():
    """A 2 kHz wide signal swept by +/- 5 kHz must stay inside its own band limit from the first block to the last."""
    fs, n, rate = 1e5, 50_000, 2e4
    x = band_noise(n, 0.02, 46)
    t = (np.arange(n) - 0.5 * (n - 1)) / fs
    s = cross_ambiguity(x * np.exp(1j * np.pi * rate * t * t), x, fs, carrier_hz=1e12, delay_range_s=(-1e-3, 1e-3), doppler_range_hz=(-50, 50), doppler_rate_hz_s=rate, block_s=0.02, band_hz=(-1.1e3, 1.1e3))
    assert s.power.max() > 0.8


def test_output_snr_is_unbiased_when_each_segment_is_weak():
    """Coherence of pure noise is 1 / n per segment; left in, it would add 2 per segment to the reported output SNR."""
    fs, n, seg, snr = 1e6, 65_536, 256, 0.1
    rng = np.random.default_rng(47)
    got = []
    for k in range(8):
        x = band_noise(n + 20, 0.98, 60 + k) * np.sqrt(snr)
        got.append(estimate_delay_doppler(x[:n] + awgn(rng, n), x[10 : n + 10] + awgn(rng, n), fs, carrier_hz=FC, delay_range_s=(0, 2e-5), coherent_s=seg / fs).output_snr)
    assert np.mean(got) == pytest.approx(n * effective_snr(snr, snr), rel=0.12)


def test_short_bursts_far_apart_do_not_lock_onto_a_doppler_sidelobe():
    """Two 0.6 ms bursts 12 ms apart: peaks repeat every 83 Hz, 0.8 % lower, so only the exact maximum is right."""
    fs, n = 1e6, 20_000
    rng = np.random.default_rng(41)
    gate = np.zeros(n)
    gate[3000:3600] = gate[15_000:15_600] = 1.0
    t = (np.arange(n) - 0.5 * (n - 1)) / fs
    for k in range(20):
        x, fd = band_noise(n + 20, 0.7, 500 + k), rng.uniform(-90, 90)
        e = estimate_delay_doppler(x[:n] * gate * np.exp(2j * np.pi * fd * t), x[7 : n + 7] * gate, fs, carrier_hz=1e12, delay_range_s=(0, 3e-5), doppler_range_hz=(-100, 100))
        assert e.doppler_hz == pytest.approx(fd, abs=2.0)


def test_truth_from_sparse_tracks_uses_the_renderers_interpolant():
    """Three knots: the renderer's natural spline and a parabola through the same knots differ by 110 Hz here."""
    fs, n = 1e6, 20_000
    ref_trk = track(lambda t: 5e-4 + 0.0 * t, -0.02, 0.05)
    trk = PathTrack("los", "p", np.array([-0.01, 0.012, 0.04]), np.array([1e-3, 1.00003e-3, 0.99999e-3]), np.ones(3, complex))
    src = ArrayWaveform(band_noise(1 << 16, 0.8, 42), fs, period=1 << 16)
    kw = {"tx_carrier_hz": FC, "rx_center_hz": FC, "rx_rate_hz": fs, "start_index": 9500, "num_samples": 2000}
    e = estimate_delay_doppler(render_path(src, trk, **kw)[0], render_path(src, ref_trk, **kw)[0], fs, carrier_hz=FC, delay_range_s=(0, 1e-3), doppler_range_hz=(-1e4, 1e4), doppler_rate_hz_s=2.3e5, coarse_block_s=1e-3, band_hz=(-0.4e6, 0.4e6))
    _, fdoa = track_tdoa_fdoa(trk, ref_trk, np.array([9500 / fs + e.epoch_s]), FC)
    assert e.doppler_hz == pytest.approx(fdoa[0], abs=5.0)


def test_tdoa_fdoa_errors_reach_stein_bound_and_covariance_is_honest():
    fs, n, bw, trials, snr = 1e6, 8192, 0.7, 150, 0.6
    rng = np.random.default_rng(5)
    d0, fd = 12.34e-6, 40.0
    t = (np.arange(n) - 0.5 * (n - 1)) / fs
    err, nees, bound = [], [], []
    for k in range(trials):
        x = band_noise(4 * n, bw, 1000 + k)
        f = np.fft.fftfreq(4 * n, 1 / fs)
        y = np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * d0))[n : 2 * n] * np.exp(2j * np.pi * fd * t + 1j * k)
        e = estimate_delay_doppler(
            y * np.sqrt(snr) + awgn(rng, n, 1 / bw), x[n : 2 * n] * np.sqrt(snr) + awgn(rng, n, 1 / bw), fs, carrier_hz=FC, delay_range_s=(0, 25e-6), doppler_range_hz=(-200, 200), band_hz=(-bw / 2 * fs, bw / 2 * fs)
        )
        d = np.array([e.delay_s - d0, e.doppler_hz - fd])
        err.append(d)
        nees.append(d @ np.linalg.solve(e.cov, d))
        bound.append((e.crlb_delay_s, e.crlb_doppler_hz))
    err = np.array(err)
    stein = np.array([crlb_tdoa_s(snr, snr, bw * fs, n / fs), crlb_fdoa_hz(snr, snr, bw * fs, n / fs)])
    for total in np.sum((err / stein) ** 2, axis=0):
        assert in_chi2_band(total, trials)
    np.testing.assert_allclose(np.median(bound, axis=0), stein, rtol=0.05)
    assert in_chi2_band(np.sum(nees), 2 * trials)


def test_toa_of_a_burst_reaches_the_matched_filter_bound():
    fs, n, trials, esn0 = 1e6, 1024, 200, 0.5
    rng = np.random.default_rng(6)
    template = band_noise(n, 0.6, 7) * np.hanning(n)
    energy = np.sum(np.abs(template) ** 2)
    spec = np.abs(np.fft.fft(template)) ** 2
    f = np.fft.fftfreq(n, 1 / fs)
    mean = np.sum(spec * f) / spec.sum()
    beta = np.sqrt(np.sum(spec * (f - mean) ** 2) / spec.sum())
    noise = 1.0 / esn0
    big = 4096
    toa = 777.3 / fs
    shifted = np.fft.ifft(np.fft.fft(np.pad(template, (0, big - n))) * np.exp(-2j * np.pi * np.fft.fftfreq(big, 1 / fs) * toa))
    err = []
    for _ in range(trials):
        e = estimate_toa(shifted * np.exp(1j * rng.uniform(0, 6)) + awgn(rng, big, noise), template, fs, carrier_hz=FC, band_hz=(-0.32e6, 0.32e6))
        err.append((e.delay_s - toa, np.sqrt(e.cov[0, 0])))
    err = np.array(err)
    assert in_chi2_band(np.sum((err[:, 0] / crlb_toa_s(energy / noise, beta)) ** 2), trials)
    assert np.mean(err[:, 1]) == pytest.approx(crlb_toa_s(energy / noise, beta), rel=0.1)


def test_toa_covariance_refers_to_template_start():
    """At a carrier comparable to the bandwidth the Doppler error moves the extrapolated start time as much as the delay error does."""
    fs, n, trials = 1e6, 1024, 150
    rng = np.random.default_rng(48)
    template = band_noise(n, 0.6, 49)
    total = 0.0
    for _ in range(trials):
        e = estimate_toa(np.pad(template, (300, 300)) + awgn(rng, n + 600, 2.0), template, fs, carrier_hz=2e5, doppler_range_hz=(-500, 500), band_hz=(-0.3e6, 0.3e6))
        d = np.array([e.delay_s - 300 / fs, e.doppler_hz])
        total += d @ np.linalg.solve(e.cov, d)
    assert in_chi2_band(total, 2 * trials)


def test_moving_transmitter_toa_refers_to_template_start():
    fs = 1e6
    template = band_noise(1 << 14, 0.7, 8)
    src = ArrayWaveform(template, fs)
    trk = track(lambda t: 5e-4 + 2e-5 * t, -0.01, 0.04)
    y = render_path(src, trk, tx_carrier_hz=FC, rx_center_hz=FC, rx_rate_hz=fs, start_index=0, num_samples=20_000)[0]
    e = estimate_toa(y, template, fs, carrier_hz=FC, doppler_range_hz=(-4e4, 4e4), band_hz=(-0.35e6, 0.35e6))
    # emission at t = 0 arrives at t = tau(t) = 5e-4 / (1 - 2e-5)
    assert e.delay_s == pytest.approx(5e-4 / (1 - 2e-5), abs=1e-11)
    assert e.doppler_hz == pytest.approx(-FC * 2e-5 / (1 - 2e-5), abs=0.01)
    assert e.epoch_s == 0.0


def test_narrow_signal_in_a_wide_capture_needs_long_blocks():
    fs, n = 1e6, 65_536
    x = band_noise(n + 100, 0.006, 30)
    y = x[:n] * np.exp(2j * np.pi * 100.0 * np.arange(n) / fs)
    kw = {"carrier_hz": FC, "delay_range_s": (-1e-4, 1e-4), "doppler_range_hz": (-300, 300), "band_hz": (-3.2e3, 3.2e3)}
    with pytest.raises(ValueError, match="too narrow"):
        estimate_delay_doppler(y, x[50 : 50 + n], fs, **kw)
    e = estimate_delay_doppler(y, x[50 : 50 + n], fs, coarse_block_s=0.016, **kw)
    assert e.delay_s == pytest.approx(50 / fs, abs=0.05 / fs)
    assert e.doppler_hz == pytest.approx(100.0, abs=0.05)


def test_noncoherent_integration_survives_phase_jumps():
    fs, n, seg = 1e6, 40_960, 4096
    rng = np.random.default_rng(9)
    x = band_noise(n + 200, 0.8, 10)
    jumps = np.repeat(np.exp(2j * np.pi * rng.random(n // seg)), seg)
    y = x[60 : 60 + n] * jumps * 0.35 + awgn(rng, n)
    ref = x[100 : 100 + n]
    good = estimate_delay_doppler(y, ref, fs, carrier_hz=FC, delay_range_s=(-1e-4, 1e-4), coherent_s=seg / fs, band_hz=(-0.4e6, 0.4e6))
    bad = estimate_delay_doppler(y, ref, fs, carrier_hz=FC, delay_range_s=(-1e-4, 1e-4), band_hz=(-0.4e6, 0.4e6))
    assert good.delay_s == pytest.approx(40 / fs, abs=5 * np.sqrt(good.cov[0, 0]))
    assert good.false_alarm_probability < 1e-9
    assert good.output_snr > 3 * bad.output_snr


def test_false_alarm_probability_is_calibrated_and_noise_yields_no_detections():
    rng = np.random.default_rng(11)
    trials = 250
    for kw in ({"delay_range_s": (-1e-4, 1e-4)}, {"delay_range_s": (-5e-5, 5e-5), "doppler_range_hz": (-4e3, 4e3)}, {"delay_range_s": (-5e-5, 5e-5), "coherent_s": 512e-6}):
        peaks = [detect_delay_doppler(awgn(rng, 2048), awgn(rng, 2048), 1e6, carrier_hz=FC, max_peaks=1, max_false_alarm=1.0, **kw) for _ in range(trials)]
        p = np.array([e[0].false_alarm_probability if e else 1.0 for e in peaks])
        assert 0.1 * trials * 0.05 < np.sum(p < 0.05) < 0.05 * trials + 4 * np.sqrt(0.05 * trials)  # never optimistic
    assert not detect_delay_doppler(awgn(rng, 4096), awgn(rng, 4096), 1e6, carrier_hz=FC, delay_range_s=(-1e-4, 1e-4))


def test_several_emitters_without_sidelobe_ghosts():
    fs, n = 1e6, 32_768
    rng = np.random.default_rng(12)
    delays, gains = np.array([20.4e-6, -33.7e-6, 61.2e-6]), np.array([1.0, 0.5, 0.25])
    ref, y = awgn(rng, n, 0.01), awgn(rng, n, 0.01)
    for k, (d, g) in enumerate(zip(delays, gains)):
        x = band_noise(n, 0.6, 20 + k)
        ref += g * x
        y += g * np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * np.fft.fftfreq(n, 1 / fs) * d))
    found = detect_delay_doppler(y, ref, fs, carrier_hz=FC, delay_range_s=(-1e-4, 1e-4), band_hz=(-0.3e6, 0.3e6))
    assert len(found) == 3
    np.testing.assert_allclose([e.delay_s for e in found], delays, atol=0.05 / fs)


@pytest.mark.parametrize("coherent_s", [None, 5e-3])
def test_emitters_are_separated_in_delay_and_doppler(coherent_s):
    """The strong emitter must be removed with the right Doppler phase, or its remains hide the weak one 24 dB below."""
    fs, n = 1e6, 20_000
    rng = np.random.default_rng(43)
    truth = [(20.3e-6, 400.0, 1.0), (-33.0e-6, -900.0, 0.5), (25.0e-6, 1500.0, 0.25)]
    t = (np.arange(n) - 0.5 * (n - 1)) / fs
    ref, y = awgn(rng, n, 0.01), awgn(rng, n, 0.01)
    for k, (d, fd, g) in enumerate(truth):
        x = band_noise(n, 0.6, 50 + k)
        ref += g * x
        y += g * np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * np.fft.fftfreq(n, 1 / fs) * d)) * np.exp(2j * np.pi * fd * t)
    found = detect_delay_doppler(y, ref, fs, carrier_hz=1e12, delay_range_s=(-1e-4, 1e-4), doppler_range_hz=(-3e3, 3e3), coherent_s=coherent_s, band_hz=(-0.3e6, 0.3e6))
    assert len(found) == 3
    for e, (d, fd, _) in zip(found, truth, strict=True):
        assert abs(e.delay_s - d) < min(5.0 * np.sqrt(e.cov[0, 0]), 0.1 / fs)
        assert abs(e.doppler_hz - fd) < min(5.0 * np.sqrt(e.cov[1, 1]), 25.0)


@pytest.mark.parametrize("gap", [2.7, 8.3])
def test_neighbouring_emitters_do_not_bias_each_other(gap):
    """Emitters 1.6 and 5 inverse bandwidths apart: each sits on the other's sidelobes, which moves the peaks by many sigma."""
    fs, n, trials = 1e6, 16_384, 25
    total = 0.0
    for k in range(trials):
        rng = np.random.default_rng(700 + k)
        a, b, f = band_noise(n, 0.6, 800 + k), 0.8 * band_noise(n, 0.6, 900 + k), np.fft.fftfreq(n)
        y = np.fft.ifft(np.fft.fft(a) * np.exp(-2j * np.pi * f * 10.3) + np.fft.fft(b) * np.exp(-2j * np.pi * f * (10.3 + gap) + 1j * rng.uniform(0, 6)))
        found = detect_delay_doppler(y + awgn(rng, n, 0.09), a + b + awgn(rng, n, 0.09), fs, carrier_hz=FC, delay_range_s=(-5e-5, 5e-5), band_hz=(-0.3e6, 0.3e6))
        assert len(found) == 2
        total += sum((e.delay_s * fs - d) ** 2 / (e.cov[0, 0] * fs**2) for e, d in zip(sorted(found, key=lambda e: e.delay_s), (10.3, 10.3 + gap)))
    assert in_chi2_band(total, 2 * trials)


def test_ambiguity_surface_peak_and_normalisation():
    fs, n = 1e6, 16_384
    x = band_noise(n + 64, 0.9, 13)
    y = x[:n] * np.exp(2j * np.pi * 3000 * np.arange(n) / fs)
    s = cross_ambiguity(y, x[10 : 10 + n], fs, carrier_hz=FC, delay_range_s=(-50e-6, 50e-6), doppler_range_hz=(-5e3, 5e3), block_s=4096 / fs)
    i, j = np.unravel_index(np.argmax(s.power), s.power.shape)
    assert s.delay_s[j] == pytest.approx(10 / fs)
    assert abs(s.doppler_hz[i] - 3000) <= s.doppler_hz[1] - s.doppler_hz[0]
    assert 0.85 < s.power.max() <= 1.0
    burst = np.pad(x[:1000], (5000, 14_000))
    for iq in (burst, 1e-6 * burst):
        assert cross_ambiguity(iq, x[:1000], fs, carrier_hz=FC, delay_range_s=(0, 18e-3)).power.max() == pytest.approx(1.0, abs=1e-6)
    late = np.pad(x[:700], (1100, 0))  # everything lies in the incomplete last block
    assert cross_ambiguity(late, late, fs, carrier_hz=FC, delay_range_s=(-1e-5, 1e-5), block_s=1e-3).power.max() == pytest.approx(1.0, abs=1e-6)


def test_a_window_without_any_signal_gives_no_detection():
    fs = 1e6
    burst = band_noise(1000, 0.8, 31)
    kw = {"carrier_hz": FC, "delay_range_s": (0, 5e-3)}
    iq = np.pad(burst, (15_000, 4000))
    assert detect_delay_doppler(iq, burst, fs, **kw) == []
    with pytest.raises(ValueError, match="no usable"):
        estimate_toa(iq, burst, fs, **kw)


def test_rssi_is_unbiased_and_its_sigma_is_right():
    rng = np.random.default_rng(14)
    est = [estimate_rssi(awgn(rng, 4096, 1e-9) + awgn(rng, 4096, 4e-9), 4e-9) for _ in range(300)]
    watts = np.array([10 ** (e.power_dbm / 10 - 3) for e in est])
    assert np.mean(watts) == pytest.approx(1e-9, abs=4 * np.std(watts) / np.sqrt(300))
    assert np.std([e.power_dbm for e in est]) == pytest.approx(crlb_rssi_db(0.25, 4096), rel=0.15)
    assert np.median([e.sigma_db for e in est]) == pytest.approx(crlb_rssi_db(0.25, 4096), rel=0.1)
    assert estimate_rssi(awgn(rng, 4096, 1e-9), 2e-9).power_dbm == -np.inf
    steady = estimate_rssi(np.ones(4096), 0.2, noise_independent_samples=50)  # only the noise reference is uncertain: 0.2 / sqrt(50) W
    assert (steady.snr, steady.sigma_db) == (pytest.approx(4.0), pytest.approx(10 / np.log(10) * 0.2 / np.sqrt(50) / 0.8))


UCA = 0.09 * np.column_stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4), np.zeros(8)])  # 0.45 wavelength radius
UPPER = (0.0, np.pi / 2)


@pytest.mark.parametrize("method", ["music", "capon", "bartlett", "interferometer"])
def test_single_source_direction_errors_reach_the_bound(method):
    rng = np.random.default_rng(15)
    az, el, n, trials, snr = 2.1, 0.6, 256, 60, 2.0
    a = steering_matrix(UCA, az, el, FC)
    err, nees = [], []
    for _ in range(trials):
        x = a * awgn(rng, (1, n), snr) + awgn(rng, (8, n))
        (e,) = estimate_aoa(x, UCA, FC, bandwidth_hz=1e5, method=method, elevation_range_rad=UPPER)
        d = np.array([e.azimuth_rad - az, e.elevation_rad - el])
        err.append(d)
        nees.append(d @ np.linalg.solve(e.cov, d))
    slack = 1.4 if method == "interferometer" else 1.0  # phase-only processing discards amplitudes
    assert chi2.ppf(5e-4, 2 * trials) < np.sum(nees) < slack * chi2.isf(5e-4, 2 * trials)


def test_music_reaches_the_bound_at_very_high_snr():
    """The MUSIC peak is then a thousandth of a grid step wide, so the search must not stop at finite-difference accuracy."""
    rng = np.random.default_rng(51)
    line, trials, total, ring = np.outer(np.arange(8) * 0.1, [1.0, 0, 0]), 60, 0.0, 0.0
    for _ in range(trials):
        s, w = awgn(rng, (1, 300), 1e6), awgn(rng, (8, 300))
        (e,) = estimate_aoa(steering_matrix(line, 0.4, 0.0, FC) * s + w, line, FC, bandwidth_hz=1e5, azimuth_range_rad=(-np.pi / 2, np.pi / 2), elevation_range_rad=0.0)
        total += (e.azimuth_rad - 0.4) ** 2 / e.cov[0, 0]
        (e,) = estimate_aoa(steering_matrix(UCA, 2.1, 0.6, FC) * s + w, UCA, FC, bandwidth_hz=1e5, elevation_range_rad=UPPER)
        d = np.array([e.azimuth_rad - 2.1, e.elevation_rad - 0.6])
        ring += d @ np.linalg.solve(e.cov, d)
    assert in_chi2_band(total, trials)
    assert in_chi2_band(ring, 2 * trials)


def test_music_and_root_music_resolve_two_sources():
    rng = np.random.default_rng(16)
    lam = C_LIGHT_MPS / FC
    line = np.outer(np.arange(10) * lam / 2, [1.0, 0, 0])
    az = np.array([0.35, 0.55])
    x = steering_matrix(line, az, 0.0, FC) @ awgn(rng, (2, 2000), 5.0) + awgn(rng, (10, 2000))
    assert count_sources(x) == 2
    found = estimate_aoa(x, line, FC, bandwidth_hz=1e5, num_sources=2, azimuth_range_rad=(-np.pi / 2, np.pi / 2), elevation_range_rad=0.0)
    sigma = np.sqrt(np.diag(crlb_aoa(line, az, np.zeros(2), FC, np.array([5.0, 5.0]), 2000, fit_elevation=False)))
    np.testing.assert_array_less(np.abs(np.sort([e.azimuth_rad for e in found]) - az), 4 * sigma)
    np.testing.assert_allclose(root_music(x, lam / 2, FC, num_sources=2), np.sort(np.arccos(np.sin(az))), atol=4 * sigma.max())


def test_two_sources_in_azimuth_and_elevation_match_their_joint_bound():
    rng = np.random.default_rng(44)
    array = np.vstack([UCA, [[0, 0, 0.08], [0.02, 0.03, 0.15]]])
    az, el, amp = np.array([1.0, 2.2]), np.array([0.3, 0.5]), np.sqrt([[10.0], [4.0]])
    total, trials = 0.0, 40
    for _ in range(trials):
        x = steering_matrix(array, az, el, FC) @ (amp * awgn(rng, (2, 500))) + awgn(rng, (10, 500))
        for e in estimate_aoa(x, array, FC, bandwidth_hz=1e5, num_sources=2):
            i = int(np.argmin(np.abs(az - e.azimuth_rad)))
            d = np.array([e.azimuth_rad - az[i], e.elevation_rad - el[i]])
            total += d @ np.linalg.solve(e.cov, d)
            assert e.snr == pytest.approx(amp[i, 0] ** 2, rel=0.3)
    assert in_chi2_band(total, 4 * trials)


@pytest.mark.parametrize("off", [0.0, 0.004, 0.01, 0.03])
def test_overhead_sources_are_found_to_the_bound(off):
    """Azimuth is singular at the zenith, but the direction is as well defined there as anywhere else."""
    rng = np.random.default_rng(50)
    array = np.vstack([UCA, [[0, 0, 0.08], [0.02, 0.03, 0.15]]])
    sigma = np.sqrt(np.trace(crlb_aoa(array @ np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]), np.pi / 2, 0.0, FC, 1e3, 300)))  # array on its side
    total = []
    for az in np.arange(24) * np.pi / 12:
        look = unit_from_az_el(az, np.pi / 2 - off)
        x = steering_matrix(array, az, np.pi / 2 - off, FC) * awgn(rng, (1, 300), 1e3) + awgn(rng, (10, 300))
        (e,) = estimate_aoa(x, array, FC, bandwidth_hz=1e5)
        total.append(np.linalg.norm(unit_from_az_el(e.azimuth_rad, e.elevation_rad) - look) / sigma)
        assert abs(e.elevation_rad) <= np.pi / 2
    assert 0.6 < np.sqrt(np.mean(np.square(total))) < 1.4
    x = x + steering_matrix(array, 1.0, 0.4, FC) * awgn(rng, (1, 300), 1e3)
    both = np.array([unit_from_az_el(e.azimuth_rad, e.elevation_rad) for e in estimate_aoa(x, array, FC, bandwidth_hz=1e5, num_sources=2)])
    for want in (look, unit_from_az_el(1.0, 0.4)):
        assert np.linalg.norm(both - want, axis=1).min() < 5 * sigma


def test_direction_from_rendered_array_iq_uses_the_contract_sign():
    fs, k = 1e6, 9
    look = unit_from_az_el(4.0, 0.3)
    t = np.linspace(-0.01, 0.02, k)
    trk = PathTrack("los", "p", t, np.full(k, 1e-4), np.ones(k, complex), element_delay_s=np.tile(-(UCA @ look) / C_LIGHT_MPS, (k, 1)))
    y = render_path(ArrayWaveform(band_noise(8192, 0.8, 17), fs), trk, tx_carrier_hz=FC, rx_center_hz=FC, rx_rate_hz=fs, start_index=200, num_samples=4000, num_elements=8)
    (e,) = estimate_aoa(y + awgn(np.random.default_rng(1), y.shape, 1e-6), UCA, FC, bandwidth_hz=fs, elevation_range_rad=UPPER)
    assert (e.azimuth_rad, e.elevation_rad) == (pytest.approx(4.0, abs=1e-4), pytest.approx(0.3, abs=1e-4))
    (blind,) = estimate_aoa(y + awgn(np.random.default_rng(1), y.shape, 1e-6), UCA, FC, bandwidth_hz=fs)
    assert blind.ambiguity_ratio > 0.9  # a horizontal planar array cannot tell up from down


def test_calibration_errors_bias_until_calibrated_and_are_predicted():
    rng = np.random.default_rng(18)
    phase_sigma, trials = 0.15, 60
    nees = []
    for k in range(trials):
        resp, _ = random_array_errors(8, gain_sigma_db=0.5, phase_sigma_rad=phase_sigma, position_sigma_m=0.0, seed=k)
        x = steering_matrix(UCA, 1.0, 0.7, FC, response=resp) * awgn(rng, (1, 200), 1e3) + awgn(rng, (8, 200))
        (e,) = estimate_aoa(x, UCA, FC, bandwidth_hz=1e5, elevation_range_rad=UPPER, phase_sigma_rad=phase_sigma)
        d = np.array([e.azimuth_rad - 1.0, e.elevation_rad - 0.7])
        nees.append(d @ np.linalg.solve(e.cov, d))
    assert chi2.ppf(5e-4, 2 * trials) < np.sum(nees) < 1.25 * chi2.isf(5e-4, 2 * trials)  # gain errors add a little
    pilot = steering_matrix(UCA, 3.0, 0.2, FC, response=resp) * awgn(rng, (1, 200), 1e4) + awgn(rng, (8, 200))
    cal = calibrate_array(pilot, UCA, 3.0, 0.2, FC)
    np.testing.assert_allclose(cal, resp / resp[0], atol=0.01)
    (fixed,) = estimate_aoa(x, UCA, FC, bandwidth_hz=1e5, elevation_range_rad=UPPER, response=cal)
    assert np.hypot(fixed.azimuth_rad - 1.0, fixed.elevation_rad - 0.7) < 5e-3


def test_measurement_input_validation():
    x = band_noise(4096, 0.8, 1)
    kw = {"carrier_hz": FC, "delay_range_s": (-1e-5, 1e-5)}
    line = np.outer(np.arange(8) * 0.1, [1.0, 0, 0])
    snap = awgn(np.random.default_rng(1), (8, 100))
    for bad in (
        lambda: estimate_delay_doppler(x[:10], x, 1e6, **kw),
        lambda: estimate_delay_doppler(x * np.nan, x, 1e6, **kw),
        lambda: estimate_delay_doppler(np.zeros(4096), x, 1e6, **kw),
        lambda: estimate_delay_doppler(x, x, 1e6, carrier_hz=0.0, delay_range_s=(0, 1e-5)),
        lambda: estimate_delay_doppler(x, x, 1e6, carrier_hz=FC, delay_range_s=(1e-5, 0)),
        lambda: estimate_delay_doppler(x, x, 1e6, carrier_hz=FC, delay_range_s=(1.0, 1.001)),
        lambda: estimate_rssi(x, -1.0),
        lambda: estimate_aoa(snap, line, FC, bandwidth_hz=1e9),
        lambda: estimate_aoa(snap, line, FC, bandwidth_hz=1e5),
        lambda: estimate_aoa(snap[:, :4], line, FC, bandwidth_hz=1e5, elevation_range_rad=0.0),
        lambda: root_music(snap, 0.2, FC),
    ):
        with pytest.raises(ValueError):
            bad()
