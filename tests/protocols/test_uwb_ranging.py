
"""HRP UWB receiver, channel models, interference and ranging mathematics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import upfirdn

from torchsig.protocols.uwb.channel import CHANNEL_MODELS, apply_multipath, body_blockage, saleh_valenzuela
from torchsig.protocols.uwb.fec import fcs16
from torchsig.protocols.uwb.interference import early_pulse_interference, wifi6e_center_hz, wifi6e_interference
from torchsig.protocols.uwb.phy import HrpConfig, frame_chips, modulate, pulse_taps
from torchsig.protocols.uwb.ranging import (
    RANGING_COUNTER_HZ,
    SPEED_OF_LIGHT,
    apply_antenna_delay,
    ds_twr,
    pdoa_angle,
    pdoa_phase,
    quantize_timestamp,
    ss_twr,
    ss_twr_drift_bias,
    tdoa_position,
)
from torchsig.protocols.uwb.receiver import receive
from torchsig.world.contracts import ArrayWaveform, PathTrack
from torchsig.world.renderer import render_paths

FS = 998.4e6
KEY = bytes.fromhex("4a5572bc90798c8e518d2449092f1b55")
SP1 = HrpConfig(sts_config=1, sts_key=KEY)
PSDU = bytes(range(18)) + fcs16(bytes(range(18)))


def _impaired(iq: np.ndarray, delay_samples: float, ppm: float, center_hz: float, snr_db: float, seed: int, pad: int = 600) -> np.ndarray:
    """Exact (FFT) fractional delay and carrier offset plus noise; ``ppm`` shifts the carrier only."""
    n = iq.size + 2 * pad
    spec = np.fft.fft(iq, n) * np.exp(-2j * np.pi * np.fft.fftfreq(n) * (pad + delay_samples))
    x = np.fft.ifft(spec) * np.exp(2j * np.pi * ppm * 1e-6 * center_hz / FS * np.arange(n))
    rng = np.random.default_rng(seed)
    return x + 10 ** (-snr_db / 20) / np.sqrt(2) * (rng.normal(size=n) + 1j * rng.normal(size=n))


@pytest.mark.parametrize(
    "config",
    [
        HrpConfig(),
        SP1,
        HrpConfig(sts_config=2, sts_key=KEY),
        HrpConfig(sts_config=3, sts_key=KEY),
        HrpConfig(channel=5, code_index=3, sfd=0, psr=64),
        HrpConfig(channel=8, code_index=1, sfd=0, psr=64, delta_l=64),
        HrpConfig(data_rate_mbps=0.85, sfd="long", psr=1024),
        HrpConfig(data_rate_mbps=27.24, phr_rate_mbps=6.81),
        HrpConfig(code_index=25, psr=32, mean_prf_mhz=124.8, sts_config=1, sts_segments=2, sts_segment_length=32, sts_key=KEY),
        HrpConfig(code_index=26, psr=32, mean_prf_mhz=124.8, constraint_length=7),
        HrpConfig(code_index=27, psr=32, mean_prf_mhz=249.6, sts_config=2, sts_segments=3, sts_segment_length=16, sts_key=KEY, sts_gap_index=1, sts_extra_gap=22),
        HrpConfig(code_index=28, psr=64, sfd=4, mean_prf_mhz=249.6, constraint_length=7),
    ],
    ids=lambda c: f"code{c.code_index}-prf{c.mean_prf_mhz}-K{c.constraint_length}-SP{c.sts_config}-{c.data_rate_mbps}",
)
def test_every_mode_decodes_and_times_within_20_ps(config):
    psdu = b"" if config.sts_config == 3 else PSDU
    frame = modulate(config, psdu)
    x = _impaired(frame.iq, 0.3217, 0.0, config.center_hz, 5.0, 3)
    rx = receive(x, config)
    truth = 600.3217 + frame.rmarker_sample
    assert rx.detected
    assert abs(rx.toa_sample - truth) / FS < 20e-12
    assert abs(rx.preamble_toa_sample - truth) / FS < 20e-12
    if config.sts_config:
        assert rx.sts_ok
    if psdu:
        assert rx.phr_ok
        assert rx.fcs_ok
        assert rx.psdu == psdu


def test_timing_noise_scales_like_the_cramer_rao_bound():
    """TOA variance against ``1 / (2 E/N0 beta^2)`` with the RMS bandwidth of the chip pulse and the STS energy."""
    frame = modulate(SP1, PSDU)
    f = np.fft.fftfreq(4096, 1 / FS)
    psd = np.abs(np.fft.fft(pulse_taps(2), 4096)) ** 2
    beta = 2 * np.pi * np.sqrt(np.sum(psd * f**2) / np.sum(psd))
    errors = []
    snr_db = -12.0
    for seed in range(24):
        rx = receive(_impaired(frame.iq, 0.41, 0.0, SP1.center_hz, snr_db, seed), SP1)
        assert rx.fcs_ok
        errors.append((rx.sts_toa_sample - 600.41 - frame.rmarker_sample) / FS)
    a, b = frame.layout["sts"]
    energy = np.sum(np.abs(frame.iq[2 * a : 2 * b]) ** 2)  # over noise power per sample = E/N0
    bound = 1 / np.sqrt(2 * energy * 10 ** (snr_db / 10)) / beta
    assert 0.6 * bound < np.std(errors) < 2.0 * bound
    assert abs(np.mean(errors)) < 5e-12


def test_carrier_offset_estimate_and_noise_only():
    frame = modulate(HrpConfig(), PSDU)
    for ppm in (-3.0, 2.0):  # without the matching time scaling only small offsets are consistent
        rx = receive(_impaired(frame.iq, 0.0, ppm, 7987.2e6, 0.0, 1), HrpConfig())
        assert rx.fcs_ok
        assert rx.cfo_hz == pytest.approx(ppm * 7987.2, abs=300)
        assert rx.power_w == pytest.approx(2.0, rel=0.05)  # unit signal plus unit noise
    noise = np.random.default_rng(0).normal(size=(2, 60000))
    assert not receive(noise[0] + 1j * noise[1], HrpConfig()).detected
    assert not receive(np.zeros(1000), HrpConfig()).detected


def test_early_random_pulses_shorten_only_the_unchecked_distance():
    """A noise-threshold detector takes the injected early peak as first path; the STS energy check exposes it."""
    chips, _ = frame_chips(SP1, PSDU)
    iq = upfirdn(pulse_taps(2), chips.astype(float), up=2)
    marker = modulate(SP1, PSDU).rmarker_sample
    shortened = []
    for seed in range(8):
        attack = early_pulse_interference(SP1, len(PSDU), 30e-9, 22.0, seed)
        rx = receive(_impaired(iq + attack, 0.0, 0.0, SP1.center_hz, 40.0, seed), SP1)
        assert rx.fcs_ok  # the data still decode: only timing is affected
        claimed = (rx.unchecked_sts_toa_sample - 600 - marker) / FS * SPEED_OF_LIGHT
        shortened.append(claimed < -1.0)
        if shortened[-1]:
            assert rx.sts_ok is False
            assert rx.sts_confidence < 4.5
    assert sum(shortened) >= 5
    clean = receive(_impaired(iq, 0.0, 0.0, SP1.center_hz, 40.0, 0), SP1)
    assert clean.sts_ok
    assert clean.sts_confidence > 50


def test_early_pulses_lead_by_the_requested_advance():
    on_time, early = (early_pulse_interference(SP1, len(PSDU), a / 499.2e6, 0.0, 3) for a in (0, 10))
    np.testing.assert_allclose(early[:-20], on_time[20:], atol=1e-9)  # ten chips, twenty samples
    first = next(i for i, v in enumerate(np.abs(on_time)) if v > 0.3)
    assert first >= 2 * (frame_chips(SP1, PSDU)[1]["sts"][0] + 512)


def test_wrong_sts_key_is_flagged():
    frame = modulate(SP1, PSDU)
    x = _impaired(frame.iq, 0.0, 0.0, SP1.center_hz, 10.0, 0)
    rx = receive(x, HrpConfig(sts_config=1, sts_key=bytes(16)))
    assert rx.fcs_ok
    assert rx.sts_ok is False
    assert rx.sts_confidence < 4.5


def test_wifi6e_interference_spectrum_and_processing_gain():
    """160 MHz channel 111 sits inside UWB channel 5; despreading still ranges 10 dB below it."""
    offset = wifi6e_center_hz(111) - 6489.6e6
    assert offset == pytest.approx(15.4e6)
    config = HrpConfig(channel=5, code_index=9, sts_config=1, sts_key=KEY)
    frame = modulate(config, PSDU)
    x = _impaired(frame.iq, 0.25, 0.0, config.center_hz, 10.0, 5)
    wifi = wifi6e_interference(x.size, FS, offset, 1)
    assert np.mean(np.abs(wifi) ** 2) == pytest.approx(1.0, abs=0.03)
    f, psd = np.fft.fftfreq(x.size, 1 / FS), np.abs(np.fft.fft(wifi)) ** 2
    assert psd[np.abs(f - offset) < 79.5e6].sum() / psd.sum() > 0.98
    papr = 10 * np.log10(np.max(np.abs(wifi) ** 2))
    assert papr > 8  # Gaussian-like envelope
    assert papr < 14
    rx = receive(x + 10 ** (10 / 20) * wifi, config)
    assert rx.detected
    assert rx.sts_ok
    assert abs(rx.toa_sample - 600.25 - frame.rmarker_sample) / FS < 60e-12
    bursty = wifi6e_interference(1_996_800, FS, 0.0, 2, duty=0.25, burst_s=100e-6)  # five periods
    assert np.mean(np.abs(bursty) > 0) == pytest.approx(0.25, abs=1e-3)
    with pytest.raises(ValueError, match="outside"):
        wifi6e_interference(100, FS, 450e6, 0)


def test_two_way_ranging_against_exact_clock_algebra():
    """Closed-form timestamps for two linear clocks: DS-TWR error is of order ffo * tof, SS-TWR of order ffo * reply."""
    tof, reply1, reply2 = 50e-9, 2e-3, 3.1e-3
    fa, fb = 20e-6, -20e-6
    round1, round2 = 2 * tof + reply1, 2 * tof + reply2
    estimate = ds_twr(round1 * (1 + fa), reply1 * (1 + fb), round2 * (1 + fb), reply2 * (1 + fa))
    assert abs(estimate - tof) < 21e-6 * tof
    single = ss_twr(round1 * (1 + fa), reply1 * (1 + fb))
    assert single - tof == pytest.approx(ss_twr_drift_bias(reply1, fa, fb), rel=1e-4)
    corrected = ss_twr(round1 * (1 + fa), reply1 * (1 + fb), (1 + fb) / (1 + fa) - 1)
    assert abs(corrected - tof) < 5e-12
    assert quantize_timestamp(1.0) * RANGING_COUNTER_HZ == round(RANGING_COUNTER_HZ)
    assert pytest.approx(15.65e-12, rel=1e-4) == 1 / RANGING_COUNTER_HZ


def test_antenna_delay_error_biases_range_by_half_the_total():
    tof, reply = 30e-9, 1e-3
    da, db = (0.4e-9, 0.6e-9), (-0.1e-9, 0.3e-9)
    poll_tx, resp_rx = apply_antenna_delay(0.0, 2 * tof + reply, *da)
    resp_tx, poll_rx = apply_antenna_delay(tof + reply, tof, *db)
    final_tx, _ = apply_antenna_delay(2 * tof + 2 * reply, 0.0, *da)
    _, final_rx = apply_antenna_delay(0.0, 3 * tof + 2 * reply, *db)
    ss = ss_twr(resp_rx - poll_tx, resp_tx - poll_rx)
    ds = ds_twr(resp_rx - poll_tx, resp_tx - poll_rx, final_rx - resp_tx, final_tx - resp_rx)
    assert ss - tof == pytest.approx(sum(da + db) / 2, abs=1e-15)
    assert ds - tof == pytest.approx(sum(da + db) / 2, abs=1e-14)


@pytest.mark.parametrize("angle_deg", [-50, -10, 25, 60])
def test_pdoa_angle_from_two_antennas(angle_deg):
    spacing = 0.018  # below half a wavelength in channel 9
    angle = np.deg2rad(angle_deg)
    frame = modulate(SP1, PSDU)
    lead = spacing * np.sin(angle) / SPEED_OF_LIGHT
    x = np.stack(
        [
            _impaired(frame.iq, 0.2, 0.0, SP1.center_hz, 10.0, 1),
            _impaired(frame.iq * np.exp(1j * pdoa_phase(angle, spacing, SP1.center_hz)), 0.2 - lead * FS, 0.0, SP1.center_hz, 10.0, 2),
        ]
    )
    rx = receive(x, SP1)
    assert np.rad2deg(pdoa_angle(rx.first_path, spacing, SP1.center_hz)) == pytest.approx(angle_deg, abs=1.5)
    assert np.isnan(pdoa_angle(np.array([1.0, -1.0]), 0.01, 7987.2e6))


def test_tdoa_solver_recovers_position_and_offset():
    anchors = np.array([[0, 0, 0], [10, 0, 1], [10, 8, 2.5], [0, 8, 3.0], [5, 4, 3.0]], dtype=float)
    truth, t0 = np.array([3.0, 5.5, 1.0]), 12.34e-9
    toa = np.linalg.norm(anchors - truth, axis=1) / SPEED_OF_LIGHT + t0
    x, offset = tdoa_position(anchors, toa, np.array([5.0, 4.0, 1.5]))
    np.testing.assert_allclose(x, truth, atol=1e-6)
    assert offset == pytest.approx(t0, abs=1e-14)
    with pytest.raises(ValueError, match="anchors"):
        tdoa_position(anchors[:3], toa[:3], truth)


# --- channels --------------------------------------------------------------------------------------------------------


def test_channel_mean_delay_matches_analytic_profile():
    """CM8 is one soft-onset cluster, so its ensemble mean excess delay is a ratio of elementary integrals."""
    p = CHANNEL_MODELS[8]
    a = p.decay_1 * p.rise / (p.decay_1 + p.rise)
    expected = (p.decay_1**2 - p.onset * a**2) / (p.decay_1 - p.onset * a)
    means = [saleh_valenzuela(8, seed).statistics()["mean_excess_s"] * 1e9 for seed in range(150)]
    assert np.mean(means) == pytest.approx(expected, rel=0.03)


def test_channel_ray_process_and_weak_start():
    """CM1 rays arrive at the mean spacing of its two-rate mixture; CM2 begins an average 1 / cluster rate late."""
    p = CHANNEL_MODELS[1]
    spacing = p.ray_mix / p.ray_rate_1 + (1 - p.ray_mix) / p.ray_rate_2
    counts = [np.sum(saleh_valenzuela(1, s).delay_s > 0) for s in range(300)]
    clusters = np.mean(np.maximum(1, np.random.default_rng(0).poisson(p.mean_clusters, 200000)))
    # Every cluster holds its first ray plus a renewal process over ten ray decay constants.
    expected = clusters * (1 + 10 * p.ray_decay / spacing) - 1
    assert np.mean(counts) == pytest.approx(expected, rel=0.08)
    starts = [saleh_valenzuela(2, s).delay_s[0] * 1e9 for s in range(600)]
    assert np.mean(starts) == pytest.approx(1 / CHANNEL_MODELS[2].cluster_rate, rel=0.12)


def test_tapped_clusters_end_where_the_next_begins():
    """CM7: rays 1 ns apart fill an exponential gap of mean 1 / rate, so a cluster holds 1 / (1 - exp(-rate)) on average."""
    p = CHANNEL_MODELS[7]
    clusters = p.mean_clusters + np.exp(-p.mean_clusters)  # a Poisson number, at least one
    counts = [saleh_valenzuela(7, s).delay_s.size for s in range(1500)]
    assert np.mean(counts) == pytest.approx(clusters / (1 - np.exp(-p.cluster_rate)), rel=0.05)


def test_channel_ordering_normalisation_and_path_loss():
    rms = {m: np.mean([saleh_valenzuela(m, s).statistics()["rms_s"] for s in range(60)]) for m in CHANNEL_MODELS}
    assert rms[6] > 2 * rms[5] > 2 * rms[1] > 2 * rms[3] * 0.9  # outdoor NLOS > outdoor LOS > residential > office
    for m in CHANNEL_MODELS:
        ch = saleh_valenzuela(m, 5)
        assert np.sum(np.abs(ch.gain) ** 2) == pytest.approx(1.0)
        assert np.all(np.diff(ch.delay_s) >= 0)
    near, far = (np.mean([20 * np.log10(np.linalg.norm(saleh_valenzuela(1, s, distance_m=d).gain)) for s in range(20)]) for d in (1.0, 10.0))
    assert near - far == pytest.approx(17.9)
    with pytest.raises(ValueError, match="1-9"):
        saleh_valenzuela(10, 0)


def test_apply_multipath_matches_exact_frequency_response():
    config = HrpConfig(psr=16)
    iq = modulate(config, b"").iq
    ch = saleh_valenzuela(1, 3)
    y = apply_multipath(iq, FS, ch)
    f = np.fft.fftfreq(y.size, 1 / FS)
    response = np.exp(-2j * np.pi * f[:, None] * ch.delay_s[None, :]) @ ch.gain
    exact = np.fft.ifft(np.fft.fft(iq, y.size) * response)
    assert np.linalg.norm(y - exact) / np.linalg.norm(exact) < 1e-3


def test_channel_taps_as_path_tracks_equal_the_convolution():
    """The documented mapping (tap delay on the envelope, line-of-sight delay on the carrier) through the path renderer."""
    iq = modulate(HrpConfig(psr=16), b"").iq
    ch = saleh_valenzuela(1, 3)
    los = 37 / FS
    t = np.linspace(-1e-6, iq.size / FS + 2e-6, 4)
    tracks = [
        PathTrack("scatter", str(i), t, np.full(4, los + d), np.full(4, g), phase_delay_s=np.full(4, los))
        for i, (d, g) in enumerate(zip(ch.delay_s, ch.gain, strict=True))
        if abs(g) > 1e-2
    ]
    fc = 7987.2e6
    y = render_paths(ArrayWaveform(iq, FS), tracks, tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=FS, start_index=37, num_samples=iq.size)[0]
    expected = apply_multipath(iq, FS, ch, extra=0) * np.exp(-2j * np.pi * fc * los)
    assert np.linalg.norm(y - expected) / np.linalg.norm(expected) < 0.05  # weak taps are left out


def test_line_of_sight_multipath_bias_stays_small_and_nlos_is_late():
    frame = modulate(SP1, PSDU)
    errors = {1: [], 2: []}
    for model, out in errors.items():
        for seed in range(12):
            y = apply_multipath(frame.iq, FS, saleh_valenzuela(model, seed), extra=400)
            rx = receive(_impaired(y, 0.0, 0.0, SP1.center_hz, 15.0, seed), SP1)
            assert rx.fcs_ok
            out.append((rx.toa_sample - 600 - frame.rmarker_sample) / FS)
    assert abs(np.median(errors[1])) < 0.15e-9
    assert np.median(errors[2]) > 1e-9  # the direct path is missing by construction


def test_body_blockage_limits():
    """Zero width leaves free space (Babinet), the geometry is symmetric, and a facing body costs 9 dB."""
    fc = 7987.2e6
    tx, rx = [0.0, 0.0], [6.0, 0.0]
    for y in (0.0, 0.05, 0.4):
        assert body_blockage(tx, rx, [3.0, y], fc, width_m=0.0).gain.sum() == pytest.approx(1.0, abs=1e-12)
    assert body_blockage(tx, rx, [3.0, 5.0], fc).gain.sum() == pytest.approx(1.0, abs=0.02)
    assert body_blockage(tx, rx, [9.0, 0.0], fc).gain.sum() == 1.0
    up, down = (body_blockage(tx, rx, [2.0, y], fc).gain.sum() for y in (0.13, -0.13))
    assert up == pytest.approx(down)
    centred = body_blockage(tx, rx, [3.0, 0.0], fc)
    # Independent check: subtract the Huygens integral over the strip from the free-space field (parabolic phase).
    x = np.linspace(-0.2, 0.2, 40001)
    wavelength = SPEED_OF_LIGHT / fc
    blocked = np.trapezoid(np.exp(-1j * np.pi / wavelength * x**2 * (1 / 3 + 1 / 3)), x)
    reference = 1 - np.exp(1j * np.pi / 4) * np.sqrt((1 / 3 + 1 / 3) / wavelength) * blocked
    assert centred.gain.sum() == pytest.approx(reference, abs=5e-3)
    assert np.all(centred.delay_s > 40e-12)
    # One edge exactly on the ray gives half the field.
    half = body_blockage(tx, rx, [3.0, 50.0], fc, width_m=100.0)
    assert abs(half.gain.sum()) == pytest.approx(0.5, abs=1e-3)
