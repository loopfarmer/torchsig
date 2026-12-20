"""Unit tests for orbital NTN Keplerian Doppler/rate physics and Watterson HF fading channel."""

from __future__ import annotations

import math

import numpy as np

from torchsig.content.sources import FormantSpeechProgramSource
from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, SceneManifest
from torchsig.geo.channels.orbital_ntn import OrbitalLinkSpec, OrbitalNTNChannelProvider
from torchsig.geo.channels.watterson import WattersonHFChannel, WattersonHFConfig
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter
from torchsig.sessions.clock import SessionClock


def test_orbital_ntn_no_double_doppler_and_zenith_rate() -> None:
    fc = 1.626e9
    # Circular Keplerian speed at h = 550 km is ~7585.3 m/s -> zenith rate = -(fc/c) * v_g^2 / h = -480.0 Hz/s
    link = OrbitalLinkSpec(
        altitude_m=550_000.0,
        elevation_deg=45.0,
        orbital_speed_mps=7_585.0,
        approach=True,
        include_earth_rotation=False,
    )
    scene = SceneManifest("orb_phys")
    tx = EndpointPose("sat", (0.0, 0.0, 0.0))
    rx = EndpointPose("ue", (0.0, 0.0, 0.0))
    prov = OrbitalNTNChannelProvider(link)

    t0 = prov.solve(scene, [tx], [rx], carrier_hz=fc, epoch_s=0.0)
    t1 = prov.solve(scene, [tx], [rx], carrier_hz=fc, epoch_s=1.0)
    _, c0 = t0.link_taps("ue", "sat")
    _, c1 = t1.link_taps("ue", "sat")

    # Compare average phase-derived frequency over [0, 1] s against Simpson integral of f_c * v_r(t) / c
    d0 = t0.delay_s[0, 0, 0, 0, 0]
    d1 = t1.delay_s[0, 0, 0, 0, 0]
    exact_cycles = -fc * (d1 - d0)
    # Check modulo-2pi agreement of complex phasors
    pred_phasor = np.exp(-2j * math.pi * fc * d1)
    assert abs(c1[0] / abs(c1[0]) - pred_phasor) < 1e-9
    phase_freq_hz = exact_cycles
    mean_doppler_hz = (
        link.doppler_hz(fc, epoch_s=0.0)
        + 4.0 * link.doppler_hz(fc, epoch_s=0.5)
        + link.doppler_hz(fc, epoch_s=1.0)
    ) / 6.0
    assert abs(phase_freq_hz - mean_doppler_hz) < 0.01

    # Check zenith Doppler rate at h=550 km, f_c=1.626 GHz within 2% of analytic -480 Hz/s
    zenith_link = OrbitalLinkSpec(
        altitude_m=550_000.0,
        elevation_deg=90.0,
        orbital_speed_mps=7_585.0,
        approach=True,
        include_earth_rotation=False,
    )
    v_orb = 7_585.0
    v_g = v_orb * (6_371_000.0 / (6_371_000.0 + 550_000.0))
    # Exact spherical-Earth second derivative d''(0) = (R_E / (R_E + h)) * v_orb^2 / h = v_orb * v_g / h
    analytic_zenith_rate = -(fc / C_LIGHT_MPS) * (v_orb * v_g) / 550_000.0
    measured_rate = zenith_link.doppler_rate_hz_s(fc, epoch_s=0.0)
    assert abs(measured_rate - analytic_zenith_rate) / abs(analytic_zenith_rate) < 0.005

    # Check TX position dependence (must not be ignored!)
    tx_off = EndpointPose("sat", (150.0, 0.0, 0.0))
    t_off = prov.solve(scene, [tx_off], [rx], carrier_hz=fc, epoch_s=0.0)
    assert t_off.delay_s[0, 0, 0, 0, 0] != t0.delay_s[0, 0, 0, 0, 0]


def test_watterson_hf_channel_rayleigh_and_determinism() -> None:
    fs = 6_000.0
    n = 12_000
    tx = np.ones(n, dtype=np.complex64)
    ch = WattersonHFChannel(WattersonHFConfig(regime="moderate", freq_offset_hz=15.0, seed=321))
    y1 = ch.apply(tx, fs)
    y2 = ch.apply(tx, fs)
    np.testing.assert_array_equal(y1, y2)
    env = np.abs(y1[64:].astype(np.complex128))
    cv = float(np.std(env) / max(float(np.mean(env)), 1e-12))
    assert 0.25 <= cv <= 0.75


def test_am_broadcast_optimod_and_nrsc_mask() -> None:
    fs = 48_000.0
    n = 48_000
    clock = SessionClock(1_000_000)
    src_plain = FormantSpeechProgramSource(sample_rate_hz=48_000, duration_s=1.5, speaker_seed=11)
    src_opt = FormantSpeechProgramSource(sample_rate_hz=48_000, duration_s=1.5, speaker_seed=11)
    em_plain = AMBroadcastEmitter(
        AMBroadcastConfig(emitter_id="am_p", mode="dsb", modulation_index=0.65),
        src_plain,
    )
    em_opt = AMBroadcastEmitter(
        AMBroadcastConfig(
            emitter_id="am_opt",
            mode="dsb",
            modulation_index=0.65,
            audio_compressor=True,
            nrsc_mask=True,
        ),
        src_opt,
    )
    iq_p, _, _ = em_plain.render_block(0, n, em_plain.initial_state(1), clock)
    iq_o, _, _ = em_opt.render_block(0, n, em_opt.initial_state(1), clock)
    # Remove carrier DC to compare audio modulation crest factor & NRSC out-of-band skirt beyond +/-10.2 kHz
    mod_p = np.abs(iq_p[2048:].astype(np.complex128))
    mod_o = np.abs(iq_o[2048:].astype(np.complex128))
    mod_p = mod_p - np.mean(mod_p)
    mod_o = mod_o - np.mean(mod_o)
    cf_p = float(np.max(np.abs(mod_p)) / max(float(np.sqrt(np.mean(mod_p**2))), 1e-12))
    cf_o = float(np.max(np.abs(mod_o)) / max(float(np.sqrt(np.mean(mod_o**2))), 1e-12))
    assert cf_o <= cf_p

    win = np.hanning(n - 2048)
    spec_o = np.abs(np.fft.fftshift(np.fft.fft(iq_o[2048:].astype(np.complex128) * win))) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(n - 2048, d=1.0 / fs))
    inband = float(np.mean(spec_o[np.abs(freqs) <= 5_000.0]))
    oob = float(np.mean(spec_o[np.abs(freqs) >= 11_000.0]))
    atten_db = 10.0 * math.log10(max(inband, 1e-24) / max(oob, 1e-24))
    assert atten_db >= 25.0
