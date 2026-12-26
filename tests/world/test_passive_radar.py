"""Passive radar: cancellation, range-Doppler maps, detection statistics and localisation against independent references."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from torchsig.world.antennas import ArrayGeometry
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, PathTrack
from torchsig.world.occlusion import make_target, target_tracks
from torchsig.world.passive_radar import (
    BistaticMeasurement,
    bearing_from_snapshot,
    bistatic_truth,
    cancel_clutter,
    channel_filter,
    detect_echoes,
    detect_targets,
    locate_target,
    range_doppler,
)
from torchsig.world.passive_radar.processing import _delay_gram
from torchsig.world.renderer import render_path
from torchsig.world.trajectories import WaypointTrajectory, static_lla

FS, FC = 4e6, 600e6


def noise(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def test_batched_gram_equals_the_explicit_delay_matrix():
    rng = np.random.default_rng(1)
    taps, length = 7, 60
    ref = noise(rng, length + taps - 1)
    x = np.stack([ref[taps - 1 - j : taps - 1 - j + length] for j in range(taps)], axis=1)
    np.testing.assert_allclose(_delay_gram(ref, taps, length), x.conj().T @ x, atol=1e-12)


def test_cancellation_reaches_the_noise_floor_and_keeps_moving_echoes():
    """Least squares with K taps over B samples leaves noise times 1 - K / B; an echo many notch widths away loses almost nothing."""
    rng = np.random.default_rng(2)
    n, sigma, amp = 400_000, 1e-2, 3e-2
    x = noise(rng, n)
    late = lambda d: np.concatenate([np.zeros(d), x[: n - d]])
    y = sum(a * late(d) for d, a in ((0, 1.0), (3, 0.4j), (17, -0.2)))
    echo = amp * late(9) * np.exp(2j * np.pi * 180.0 * np.arange(n) / FS)
    w = sigma * noise(rng, n)
    clean = cancel_clutter(y + w, x, FS, max_delay_s=24 / FS, batch_s=0.02)
    assert np.mean(np.abs(clean[1000:]) ** 2) == pytest.approx(sigma**2 * (1 - 25 / 80_000), rel=0.01)
    kept = cancel_clutter(np.stack([y + echo, y], axis=1), x, FS, max_delay_s=24 / FS, batch_s=0.02)
    assert np.mean(np.abs(kept[1000:, 0]) ** 2) == pytest.approx(amp**2, rel=0.05)
    assert np.mean(np.abs(kept[1000:, 1]) ** 2) < 1e-14


def test_a_direct_path_that_leads_the_reference_needs_taps_ahead_of_it():
    """An element met first by the wave: a 0.03 sample advance (1 m at 9 MS/s) of a signal filling 83 % of the rate, exact by FFT."""
    rng = np.random.default_rng(12)
    n, sigma = 200_000, 1e-3
    freq = np.fft.fftfreq(n)
    spec = np.fft.fft(noise(rng, n)) * (np.abs(freq) < 0.415)
    x, y = np.fft.ifft(spec), np.fft.ifft(spec * np.exp(2j * np.pi * freq * 0.03)) + sigma * noise(rng, n)
    left = {lead: np.mean(np.abs(cancel_clutter(y, x, FS, max_delay_s=20 / FS, max_lead_s=lead / FS, batch_s=0.025)[1000:-1000]) ** 2) / sigma**2 for lead in (0, 8)}
    assert left[0] > 10.0
    assert left[8] == pytest.approx(1.0, abs=0.05)
    with pytest.raises(ValueError, match="non-negative"):
        cancel_clutter(y, x, FS, max_delay_s=20 / FS, max_lead_s=-1 / FS)


def test_map_returns_amplitude_phase_delay_doppler_and_noise_level():
    rng = np.random.default_rng(3)
    n = 400_000
    x = 2.0 * noise(rng, n)
    a, d, f = 0.05 * np.exp(1.1j), 40, -90.0
    y = a * np.concatenate([np.zeros(d), x[:-d]]) * np.exp(2j * np.pi * f * np.arange(n) / FS)
    m = range_doppler(y, x, FS, max_delay_s=100 / FS, max_doppler_hz=200.0)
    i, k = np.unravel_index(np.argmax(m.power), m.power.shape)
    assert (i, m.doppler_hz[k]) == (d, pytest.approx(f, abs=1e-6))
    assert m.values[i, k] == pytest.approx(a, abs=0.03 * abs(a))  # 0.15 dB block loss at the Doppler limit
    w = range_doppler(noise(rng, n), x, FS, max_delay_s=100 / FS, max_doppler_hz=200.0)
    assert np.mean(w.power) == pytest.approx(w.equivalent_noise_bandwidth / (4.0 * n), rel=0.05)


def test_keystone_recovers_a_fast_target_rendered_by_the_scene_renderer():
    """An echo closing at 600 m/s in path length crosses 8 delay cells in one second; focusing must return its full amplitude."""
    rng = np.random.default_rng(4)
    n = int(1.0 * FS)
    spec = np.fft.fft(noise(rng, n + 40_000))
    spec[np.abs(np.fft.fftfreq(spec.size)) > 0.4] = 0.0
    src = ArrayWaveform(np.fft.ifft(spec) / 0.8**0.5, FS, start_index=-20_000)
    t = np.linspace(-0.01, 1.01, 50)
    opts = {"tx_carrier_hz": FC, "rx_center_hz": FC, "rx_rate_hz": FS, "start_index": 0, "num_samples": n}
    direct = render_path(src, PathTrack("los", "d", t, np.full(50, 1e-4), np.ones(50, complex)), **opts)[0]
    echo = render_path(src, PathTrack("scatter", "e", t, 1.3e-4 - 600.0 / C_LIGHT_MPS * t, np.full(50, 0.01 + 0j)), **opts)[0]
    f = FC * 600.0 / C_LIGHT_MPS
    kw = {"max_delay_s": 5e-5, "max_doppler_hz": 1500.0, "oversample": 4}
    focused, plain = range_doppler(echo, direct, FS, carrier_hz=FC, **kw), range_doppler(echo, direct, FS, **kw)
    i, k = np.unravel_index(np.argmax(focused.power), focused.power.shape)
    assert focused.delay_s[i] == pytest.approx(3e-5, abs=0.6 / FS)
    assert focused.doppler_hz[k] == pytest.approx(f, abs=0.3)
    assert 20 * np.log10(np.abs(focused.values).max() / 0.01) == pytest.approx(0.0, abs=0.3)
    assert 20 * np.log10(np.abs(plain.values).max() / 0.01) < -6.0


@pytest.mark.parametrize("elements", [1, 3])
def test_false_alarm_rate_in_noise(elements):
    rng = np.random.default_rng(5)
    n = 200_000
    m = range_doppler(noise(rng, n, elements)[:, 0] if elements == 1 else noise(rng, n, elements), noise(rng, n), FS, max_delay_s=300 / FS, max_doppler_hz=3000.0, oversample=1)
    count = len(detect_targets(m, bandwidth_hz=FS, pfa=1e-3, guard=(0, 0), training=(8, 8), max_detections=10**6))
    assert count == pytest.approx(1e-3 * m.power.size, rel=0.35)


def aircraft(speed: float = 200.0) -> WaypointTrajectory:
    return WaypointTrajectory.at_speed([(35.10, -100.20, 6000.0), (35.25, -99.90, 6000.0)], speed)


SITES = [static_lla(*p) for p in ((35.0, -100.0, 310.0), (35.3, -100.3, 500.0), (34.8, -99.7, 450.0), (35.2, -99.6, 480.0), (35.45, -99.95, 420.0))]


def test_truth_matches_the_target_scattering_tracks():
    target = aircraft()
    rx, tx = SITES[0], SITES[1]
    track = target_tracks(make_target("quadrotor", target), tx, rx, t_start_s=1.0, t_stop_s=2.0, carrier_hz=FC, forward=False)[0]
    delay, doppler = bistatic_truth(tx, target, rx, track.t_s, FC)
    base = np.linalg.norm(np.subtract(tx.position_ecef_m, rx.position_ecef_m)) / C_LIGHT_MPS
    np.testing.assert_allclose(track.delay_s - base, delay, atol=1e-9)
    np.testing.assert_allclose(-FC * np.gradient(track.delay_s, track.t_s)[1:-1], doppler[1:-1], atol=0.05)


def measure(target, sites, rng, s_tau=30e-9, s_fd=0.5):
    out = []
    for i, tx in enumerate(sites):
        fc = 500e6 + 30e6 * i
        d, f = bistatic_truth(tx, target, SITES[0], 0.0, fc)
        out.append(BistaticMeasurement(tx.position_ecef_m, SITES[0].position_ecef_m, fc, d[0] + s_tau * rng.standard_normal(), f[0] + s_fd * rng.standard_normal(), s_tau, s_fd))
    return out


def test_localisation_errors_agree_with_the_reported_covariance():
    target, rng = aircraft(), np.random.default_rng(6)
    p, v = (s[0] for s in target.state_ecef(np.zeros(1)))
    nees = []
    for _ in range(40):
        fix = locate_target(measure(target, SITES[1:], rng))
        candidates = [fix.position_ecef_m, *fix.alternatives]
        assert min(np.linalg.norm(c - p) for c in candidates) < 1500.0
        if np.linalg.norm(fix.position_ecef_m - p) < 1500.0:
            err = np.concatenate([fix.position_ecef_m - p, fix.velocity_mps - v])
            nees.append(err @ np.linalg.solve(fix.covariance, err))
    assert len(nees) > 30
    assert np.mean(nees) == pytest.approx(6.0, abs=5 * np.sqrt(12 / len(nees)))


def test_two_illuminators_with_known_height_and_input_checks():
    target, rng = aircraft(), np.random.default_rng(7)
    meas = measure(target, SITES[1:3], rng, 1e-9, 0.02)
    with pytest.raises(ValueError, match="three"):
        locate_target(meas)
    fix = locate_target(meas, height_m=(6000.0, 10.0))
    p = target.state_ecef(np.zeros(1))[0][0]
    assert min(np.linalg.norm(c - p) for c in (fix.position_ecef_m, *fix.alternatives)) < 60.0


def test_bearing_of_an_array_snapshot():
    array = ArrayGeometry.uca(8, 0.25)
    u = np.array([[np.cos(0.1) * np.cos(2.0), np.cos(0.1) * np.sin(2.0), np.sin(0.1)]])
    s = 0.2j * np.exp(-2j * np.pi * FC * array.element_delays(u)[0])
    az, level = bearing_from_snapshot(s, array.positions_m, FC, elevation_deg=np.degrees(0.1))
    assert az == pytest.approx(np.degrees(2.0), abs=0.1)
    assert level == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("separation_deg", [3.0, 10.0, 180.0])
def test_projecting_out_the_transmitter_does_not_bias_a_bearing_near_it(separation_deg):
    """Scatter against the bound for one plane wave plus an unknown amount of the transmitter's response, differentiated here."""
    rng = np.random.default_rng(13)
    pos, sigma, k = ArrayGeometry.uca(8, 0.25).positions_m, 10 ** (-35 / 20), 2.0 * np.pi * FC / C_LIGHT_MPS
    wave = lambda az: np.exp(1j * k * pos[:, :2] @ np.array([np.cos(az), np.sin(az)]))
    errors, bound = [], []
    for tx in rng.uniform(0.0, 2.0 * np.pi, 150):
        az = tx + np.radians(separation_deg)
        s, j = wave(az), wave(tx)
        mixed = s - 0.7 * np.exp(2j * np.pi * rng.uniform()) * j + sigma * noise(rng, 8)
        errors.append((bearing_from_snapshot(mixed, pos, FC, interference=j)[0] - np.degrees(az) + 180.0) % 360.0 - 180.0)
        nuisance, _ = np.linalg.qr(np.stack([s, j], axis=1))
        slope = (wave(az + 1e-6) - s) / 1e-6
        slope = slope - nuisance @ (nuisance.conj().T @ slope)
        bound.append(sigma**2 / (2.0 * np.sum(np.abs(slope) ** 2)))
    limit = np.degrees(np.sqrt(np.mean(bound)))
    assert abs(np.mean(errors)) < 4.0 * limit / np.sqrt(150) + 0.01
    assert 0.8 * limit < np.std(errors) < 1.3 * limit + 0.03  # 0.1 degree grid


def test_channel_filter_is_flat_inside_silent_outside_and_without_delay():
    n = np.arange(40_000)
    inside, outside = np.exp(2j * np.pi * 0.7e6 / FS * n), np.exp(2j * np.pi * -0.95e6 / FS * n)
    kept = channel_filter(np.stack([inside, outside], axis=1), FS, pass_hz=0.75e6, stop_hz=0.9e6)[2000:-2000]
    np.testing.assert_allclose(kept[:, 0], inside[2000:-2000], atol=1e-3)
    assert np.abs(kept[:, 1]).max() < 2e-4
    with pytest.raises(ValueError, match="pass_hz"):
        channel_filter(inside, FS, pass_hz=2.1e6, stop_hz=3e6)


def broadcast_with_pilots(n: int) -> np.ndarray:
    """Noise-like data with a carrier 11 dB down and a second component that repeats every 0.5 ms."""
    rng = np.random.default_rng(3)
    repeating = np.resize(noise(rng, round(5e-4 * FS)), n)
    return noise(rng, n) + 0.28 + 0.3 * repeating


def echo_of(x: np.ndarray, delay_s: float, doppler_hz: float, rate_hz_s: float = 0.0) -> np.ndarray:
    """Echo of a target whose Doppler belongs to its motion at the carrier ``FC``: fractional delay, range walk and phase."""
    n = np.arange(x.size)
    t = n / FS
    f = np.fft.fftfreq(x.size, 1.0 / FS)
    spectrum, out = np.fft.fft(x), np.zeros(x.size, dtype=complex)
    walk = delay_s - doppler_hz / FC * t
    edges = np.linspace(0, x.size, 65).astype(int)
    for a, b in pairwise(edges):
        out[a:b] = np.fft.ifft(spectrum * np.exp(-2j * np.pi * f * walk[(a + b) // 2]))[a:b]
    return out * np.exp(2j * np.pi * (doppler_hz * t + 0.5 * rate_hz_s * t**2))


def test_ghosts_of_a_strong_echo_are_removed_and_a_weak_target_among_them_is_found():
    """The carrier repeats an echo at every delay and the periodic part at multiples of 0.5 ms and 2 kHz."""
    n = round(0.1 * FS)
    x, rng = broadcast_with_pilots(n), np.random.default_rng(11)
    strong, weak, slow = (61.3e-6, 210.4), (140.7e-6, 212.0), (90.2e-6, 3.0)
    y = 50.0 * x + 0.12 * echo_of(x, *strong, rate_hz_s=12.0) + 0.012 * echo_of(x, *weak) + noise(rng, n)
    settings = {"bandwidth_hz": FS, "pfa": 1e-7, "guard": (3, 6), "training": (12, 24), "min_doppler_hz": 20.0}
    grid = {"max_delay_s": 5e-4, "max_doppler_hz": 600.0, "carrier_hz": FC}
    clutter = {"max_delay_s": 2e-5, "batch_s": 0.05}
    plain = detect_targets(range_doppler(cancel_clutter(y, x, FS, **clutter), x, FS, **grid), **settings)
    assert len(plain) > 10
    found = detect_echoes(y, x, FS, clutter=clutter, **grid, **settings)
    assert len(found) == 2
    for got, (delay, doppler) in zip(found, (strong, weak), strict=True):
        assert got.delay_s == pytest.approx(delay, abs=0.2 / FS)
        assert got.doppler_hz == pytest.approx(doppler, abs=1.5)
    hidden = detect_echoes(y + 0.3 * echo_of(x, *slow), x, FS, clutter=clutter, **grid, **settings)
    assert [round(d.delay_s * 1e6) for d in hidden] == [61, 141]  # an echo in the notch is neither reported nor leaves ghosts


def test_echo_removal_keeps_the_false_alarm_rate_and_two_close_targets():
    n = round(0.1 * FS)
    x, rng = broadcast_with_pilots(n), np.random.default_rng(12)
    settings = {"clutter": {"max_delay_s": 1e-5, "batch_s": 0.05}, "max_delay_s": 1e-4, "max_doppler_hz": 500.0, "carrier_hz": FC, "bandwidth_hz": FS, "pfa": 1e-7, "min_doppler_hz": 20.0}
    assert detect_echoes(50.0 * x + noise(rng, n), x, FS, **settings) == []
    pair = 50.0 * x + noise(rng, n) + 0.1 * echo_of(x, 5e-5, 150.0) + 0.08 * echo_of(x, 5e-5, 185.0)
    assert sorted(round(d.doppler_hz) for d in detect_echoes(pair, x, FS, **settings)) == [150, 185]


NOISE_GRID = {"max_delay_s": 6e-5, "max_doppler_hz": 1500.0, "bandwidth_hz": FS, "pfa": 1e-7, "min_doppler_hz": 100.0, "clutter": {"max_delay_s": 5e-6, "batch_s": 0.01}}


def bright(snr_db: float, n: int) -> float:
    """Amplitude of an echo with this level in the range-Doppler map (Hamming window) over unit noise."""
    return 10.0 ** (0.05 * snr_db) / np.sqrt(n / 1.36)


@pytest.mark.parametrize("sweep_cells", [2.9, 7.2])
def test_a_target_that_turns_past_the_radar_is_one_echo_at_its_mid_record_doppler(sweep_cells):
    fs, span = 1e6, 0.3
    n = round(fs * span)
    rng = np.random.default_rng(77)
    x, t = noise(rng, n), np.arange(n) / fs
    rate = sweep_cells / span**2
    turning = np.roll(x, 70) * np.exp(2j * np.pi * (-460.0 * t + 0.5 * rate * (t - 0.5 * span) ** 2))
    y = bright(40.0, n) * turning + noise(rng, n)
    (echo,) = detect_echoes(y, x, fs, clutter={"max_delay_s": 1e-5}, max_delay_s=2e-4, max_doppler_hz=700.0, bandwidth_hz=fs, pfa=1e-7, min_doppler_hz=8.0)
    assert echo.doppler_hz * span == pytest.approx(-460.0 * span, abs=0.05)
    assert echo.delay_s * fs == pytest.approx(70.0, abs=0.05)


def test_an_echo_between_grid_points_is_measured_to_a_small_part_of_a_cell_without_ghosts():
    n = 80_000
    rng = np.random.default_rng(21)
    x, f = noise(rng, n), np.fft.fftfreq(n, 1.0 / FS)
    delay, doppler = 90.45 / FS, 24.45 * FS / n
    late = np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * delay)) * np.exp(2j * np.pi * doppler * np.arange(n) / FS)
    (echo,) = detect_echoes(bright(55.0, n) * late + noise(rng, n), x, FS, **NOISE_GRID)
    assert echo.delay_s * FS == pytest.approx(90.45, abs=0.03)
    assert echo.doppler_hz * n / FS == pytest.approx(24.45, abs=0.03)


@pytest.mark.parametrize("elements", [1, 4, 24])
def test_an_array_reports_neither_its_noise_nor_an_interferer_as_echoes(elements):
    """The interferer is the same signal at every element, up to a phase, and unrelated to the reference."""
    n = 80_000
    rng = np.random.default_rng(9)
    x, y = noise(rng, n), noise(rng, n * elements).reshape(n, elements)
    assert detect_echoes(y, x, FS, **NOISE_GRID) == []
    phases = np.exp(2j * np.pi * rng.random(elements))
    loud = y + 20.0 * noise(rng, n)[:, None] * phases
    assert detect_echoes(loud, x, FS, **NOISE_GRID) == []
    rd = range_doppler(loud, x, FS, max_delay_s=6e-5, max_doppler_hz=1500.0)
    assert detect_targets(rd, bandwidth_hz=FS, pfa=1e-7) == []


def test_echoes_come_strongest_first_whatever_pass_found_them():
    n = 80_000
    rng = np.random.default_rng(5)
    x, t = noise(rng, n), np.arange(n) / FS
    places = [(40, 500.0, 60.0), (70, -500.0, 60.0), (100, 900.0, 60.0), (130, -900.0, 60.0), (160, 1300.0, 49.0)]
    y = noise(rng, n) + sum(bright(s, n) * np.roll(x, d) * np.exp(2j * np.pi * f * t) for d, f, s in places)
    found = detect_echoes(y, x, FS, **NOISE_GRID)
    assert len(found) == 5
    assert round(found[-1].delay_s * FS) == 160
    assert found[-1].snr_db == pytest.approx(49.0, abs=1.5)
    assert found[0].snr_db == pytest.approx(60.0, abs=1.5)


def test_a_silent_receiver_has_no_echoes():
    x = noise(np.random.default_rng(6), 80_000)
    assert detect_echoes(np.zeros(x.size, dtype=complex), x, FS, **NOISE_GRID) == []


@pytest.mark.parametrize(("walk_cells", "doppler"), [(-3.0, 15.0), (3.0, 15.0), (0.0, 24.9), (0.0, 25.1)])
def test_a_fast_target_of_a_burst_station_is_one_echo_at_its_mid_record_delay(walk_cells, doppler):
    """Doppler says nothing about the range walk here, because it is known modulo the burst rate only."""
    fs, period, bursts = 1e6, 20e-3, 15
    n, step = round(fs * period * bursts), round(fs * period)
    rng = np.random.default_rng(31)
    f = np.fft.fftfreq(step, 1.0 / fs)
    x, late = np.zeros((bursts, step), dtype=complex), np.zeros((bursts, step), dtype=complex)
    x[:, :280] = noise(rng, bursts * 280).reshape(bursts, 280)
    for k in range(bursts):
        delay = 60.0 + walk_cells * ((k + 0.5) / bursts - 0.5)
        late[k] = np.fft.ifft(np.fft.fft(x[k]) * np.exp(-2j * np.pi * f * delay / fs)) * np.exp(2j * np.pi * doppler * (k * step + np.arange(step)) / fs)
    y = 0.6 * late.ravel() + noise(rng, n)
    settings = {"max_delay_s": 2e-4, "max_doppler_hz": 25.0, "bandwidth_hz": fs, "pfa": 1e-7, "min_doppler_hz": 8.0, "doppler_period_hz": 50.0}
    (echo,) = detect_echoes(y, x.ravel(), fs, clutter={"max_delay_s": 1e-5}, **settings)
    assert echo.delay_s * fs == pytest.approx(60.0, abs=0.25)
    assert abs((echo.doppler_hz - doppler + 25.0) % 50.0 - 25.0) < 0.5
    assert abs(echo.doppler_hz) <= 25.0


def test_what_the_canceller_leaves_of_a_slow_target_is_not_reported():
    """The canceller works in batches of 0.1 s, so an echo at -1 Hz leaves peaks at -1 Hz plus multiples of 10 Hz."""
    fs, n = 2e5, 100_000
    rng = np.random.default_rng(8)
    x, t = noise(rng, n), np.arange(n) / fs
    y = noise(rng, n) + bright(58.0, n) * np.roll(x, 3) * np.exp(-2j * np.pi * t) + bright(35.0, n) * np.roll(x, 7) * np.exp(2j * np.pi * 12.0 * t)
    grid = {"max_delay_s": 5e-4, "max_doppler_hz": 100.0}
    settings = {"bandwidth_hz": fs, "pfa": 1e-7, "min_doppler_hz": 5.0}
    clutter = {"max_delay_s": 5e-5}
    rd = range_doppler(cancel_clutter(y, x, fs, **clutter), x, fs, **grid)
    remnants = [d for d in detect_targets(rd, **settings) if round(d.delay_s * fs) == 3]
    assert remnants
    (echo,) = detect_echoes(y, x, fs, clutter=clutter, **grid, **settings)
    assert echo.delay_s * fs == pytest.approx(7.0, abs=0.1)
    assert echo.doppler_hz == pytest.approx(12.0, abs=0.1)


def shifted(x: np.ndarray, delay: float, doppler: float, sweep: float = 0.0) -> np.ndarray:
    """Echo without range walk: delay in samples, Doppler in cycles per record at its middle and Doppler change over the record."""
    u = np.arange(x.size) / x.size
    late = np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * np.fft.fftfreq(x.size) * delay))
    return late * np.exp(2j * np.pi * (doppler * u + 0.5 * sweep * (u - 0.5) ** 2))


@pytest.mark.parametrize(("gap_cells", "sweep_cells", "other_db"), [(2.5, 0.0, 36.0), (4.0, 0.0, 36.0), (3.5, 6.0, 42.0), (5.0, 9.0, 42.0)])
def test_two_targets_in_one_delay_cell_are_two_echoes(gap_cells, sweep_cells, other_db):
    """The stronger one, also when it turns, draws neither the focusing search of the weaker one nor counts it as its own remnant."""
    fs, n = 1e5, 30_000
    rng = np.random.default_rng(500)
    x = noise(rng, n)
    y = noise(rng, n) + bright(45.0, n) * shifted(x, 20.3, 20.4, sweep_cells) + bright(other_db, n) * shifted(x, 20.3, 20.4 + gap_cells)
    found = detect_echoes(y, x, fs, clutter={"max_delay_s": 6e-5}, max_delay_s=6e-4, max_doppler_hz=150.0, bandwidth_hz=fs, pfa=1e-7, min_doppler_hz=8.0)
    assert sorted(d.doppler_hz * 0.3 - 20.4 for d in found) == pytest.approx([0.0, gap_cells], abs=0.35)
    np.testing.assert_allclose([d.delay_s * fs for d in found], 20.3, atol=0.3)


def test_every_target_of_a_dense_group_is_found():
    """Twelve of them take more than eight passes, and four in a row at one delay are not taken for one that turns."""
    fs, n = 1e5, 30_000
    rng = np.random.default_rng(40)
    x, y = noise(rng, n), noise(rng, n)
    places = [(20.3 + 2.5 * (i % 3), 10.2 + 3.0 * (i // 3) + 0.4 * (i % 3)) for i in range(12)]
    for delay, doppler in places:
        y += bright(45.0 + rng.uniform(-2.0, 2.0), n) * np.exp(2j * np.pi * rng.uniform()) * shifted(x, delay, doppler)
    found = detect_echoes(y, x, fs, clutter={"max_delay_s": 6e-5}, max_delay_s=6e-4, max_doppler_hz=150.0, bandwidth_hz=fs, pfa=1e-7, min_doppler_hz=8.0)
    assert len(found) == len(places)
    for delay, doppler in places:
        assert any(abs(d.delay_s * fs - delay) < 0.6 and abs(d.doppler_hz * 0.3 - doppler) < 0.7 for d in found)


@pytest.mark.parametrize("bend_cells", [10.0, 20.0])
def test_a_target_whose_doppler_rate_changes_is_one_echo(bend_cells):
    fs, n = 1e5, 30_000
    rng = np.random.default_rng(50)
    x, u = noise(rng, n), np.arange(n) / n - 0.5
    y = noise(rng, n) + bright(50.0, n) * shifted(x, 20.3, 12.4, 12.0) * np.exp(1j * np.pi / 3.0 * bend_cells * u**3)
    (echo,) = detect_echoes(y, x, fs, clutter={"max_delay_s": 6e-5}, max_delay_s=6e-4, max_doppler_hz=150.0, bandwidth_hz=fs, pfa=1e-7, min_doppler_hz=8.0)
    assert echo.doppler_hz * 0.3 == pytest.approx(12.4, abs=0.2)
    assert echo.snr_db == pytest.approx(50.0, abs=1.5)


def test_a_slow_echo_in_the_clutter_notch_does_not_hide_its_neighbour():
    """Its level is what the canceller left of it, not what it had before."""
    fs, n = 1e5, 30_000
    rng = np.random.default_rng(0)
    x = noise(rng, n)
    y = noise(rng, n) + bright(50.0, n) * shifted(x, 3.3, 0.6) + bright(35.0, n) * shifted(x, 5.8, 3.4)
    found = detect_echoes(y, x, fs, clutter={"max_delay_s": 6e-5}, max_delay_s=6e-4, max_doppler_hz=150.0, bandwidth_hz=fs, pfa=1e-7)
    assert any(abs(d.delay_s * fs - 5.8) < 0.6 and abs(d.doppler_hz * 0.3 - 3.4) < 0.7 for d in found)
    assert max(d.snr_db for d in found) < 50.0


@pytest.mark.parametrize(("sweeps", "other_db"), [((17.0, 0.0), 45.0), ((10.0, 10.0), 50.0)])
def test_a_target_beside_a_sharply_turning_one_is_an_echo_of_its_own(sweeps, other_db):
    """Neither a remnant of a turn at the end of the search range, nor a reason to take two that turn together for a row of others."""
    fs, n = 1e5, 30_000
    rng = np.random.default_rng(4104)
    x = noise(rng, n)
    y = noise(rng, n) + bright(50.0, n) * shifted(x, 20.3, 10.4, sweeps[0]) + bright(other_db, n) * np.exp(1j * rng.uniform(0.0, 6.28)) * shifted(x, 20.3, 14.4, sweeps[1])
    found = detect_echoes(y, x, fs, clutter={"max_delay_s": 6e-5}, max_delay_s=6e-4, max_doppler_hz=150.0, bandwidth_hz=fs, pfa=1e-7, min_doppler_hz=8.0)
    assert sorted(d.doppler_hz * 0.3 for d in found) == pytest.approx([10.4, 14.4], abs=0.4)


def test_two_fast_targets_of_a_burst_station_are_two_echoes():
    """Each sweeps half of its range walk to either side of its place, which leaves the other one outside."""
    fs, step, bursts = 1e6, 20_000, 15
    rng = np.random.default_rng(40)
    x = np.zeros((bursts, step), dtype=complex)
    x[:, :280] = noise(rng, bursts, 280)
    f, slow = np.fft.fftfreq(step, 1.0 / fs), (np.arange(bursts) + 0.5) / bursts - 0.5
    y = noise(rng, bursts * step)
    for middle, snr_db in ((60.3, 35.0), (62.8, 32.0)):
        delay = (middle + 2.0 * slow)[:, None] / fs
        late = np.fft.ifft(np.fft.fft(x, axis=1) * np.exp(-2j * np.pi * f * delay), axis=1).ravel()
        y += 10 ** (0.05 * snr_db) * np.sqrt(1.36 / (280 * bursts)) * late * np.exp(2j * np.pi * 15.0 * np.arange(late.size) / fs)
    settings = {"max_delay_s": 1.2e-4, "max_doppler_hz": 25.0, "bandwidth_hz": fs, "pfa": 1e-7, "min_doppler_hz": 8.0, "doppler_period_hz": 50.0}
    found = detect_echoes(y, x.ravel(), fs, clutter={"max_delay_s": 1e-5}, **settings)
    assert sorted(d.delay_s * fs for d in found) == pytest.approx([60.3, 62.8], abs=0.5)


def half_wave_line(elements: int, azimuth_deg: float) -> np.ndarray:
    return np.exp(1j * np.pi * np.arange(elements) * np.sin(np.radians(azimuth_deg)))


def test_an_interferer_does_not_mislead_the_focusing():
    fs, n = 2e5, 60_000
    for seed in range(900, 904):
        rng = np.random.default_rng(seed)
        x = noise(rng, n)
        y = noise(rng, n, 4) + 31.6 * noise(rng, n)[:, None] * half_wave_line(4, 50.0)
        delay, doppler = rng.uniform(15.0, 45.0), rng.uniform(5.0, 25.0)
        y += bright(20.0, n) * shifted(x, delay, doppler)[:, None] * half_wave_line(4, 20.0)
        (echo,) = detect_echoes(y, x, fs, clutter={"max_delay_s": 5e-5}, max_delay_s=3e-4, max_doppler_hz=100.0, bandwidth_hz=fs, pfa=1e-7, min_doppler_hz=8.0)
        assert echo.delay_s * fs == pytest.approx(delay, abs=0.3)
        assert echo.doppler_hz * 0.3 == pytest.approx(doppler, abs=0.3)


def test_a_weak_echo_beside_a_strong_one_from_elsewhere_keeps_its_own_bearing():
    """The snapshot must not hold the sidelobes of the strong echo, which exceed the weak one here."""
    fs, n = 1e5, 30_000
    for seed in range(33, 37):
        rng = np.random.default_rng(seed)
        spectrum = np.fft.fft(noise(rng, n)) * (np.abs(np.fft.fftfreq(n)) <= 0.25)
        x = np.fft.ifft(spectrum) * np.sqrt(2.0)
        y = noise(rng, n, 4)
        for snr_db, delay, doppler, azimuth in ((75.0, 17.3, 12.3, 20.0), (30.0, 29.6, -15.2, -30.0)):
            y += bright(snr_db, n) * shifted(x, delay, doppler)[:, None] * half_wave_line(4, azimuth)
        settings = {"max_delay_s": 4e-4, "max_doppler_hz": 100.0, "bandwidth_hz": 5e4, "pfa": 1e-7, "min_doppler_hz": 8.0, "guard": (6, 6), "training": (15, 24)}
        strong, weak = detect_echoes(y, x, fs, clutter={"max_delay_s": 5e-5}, **settings)
        assert weak.delay_s * fs == pytest.approx(29.6, abs=0.5)
        assert weak.doppler_hz * 0.3 == pytest.approx(-15.2, abs=0.3)
        for echo, azimuth in ((strong, 20.0), (weak, -30.0)):
            match = abs(np.vdot(half_wave_line(4, azimuth), echo.snapshot)) / (2.0 * np.linalg.norm(echo.snapshot))
            assert match > 0.99
