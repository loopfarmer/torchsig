"""Passive radar: cancellation, range-Doppler maps, detection statistics and localisation against independent references."""

from __future__ import annotations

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
