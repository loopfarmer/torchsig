
"""Direct-sequence transmitters, receivers and blind detectors against theory, the world renderer and published vectors."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ive
from scipy.stats import expon

from torchsig.protocols.spread_spectrum import _pulses, codes
from torchsig.protocols.spread_spectrum import dsss as tx
from torchsig.protocols.spread_spectrum import dsss_receiver as rx
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, WaveformSource
from torchsig.world.renderer import render_path


def noise(rng, n, power=1.0):
    return np.sqrt(0.5 * power) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def test_crc_check_values():
    assert tx.crc16_ccitt(b"123456789") == 0x29B1


@pytest.mark.parametrize("pulse", _pulses.PULSES)
def test_unit_power_and_random_access(pulse):
    rng = np.random.default_rng(0)
    w = tx.DsssWaveform(tx.psk_symbols(rng.integers(0, 2, 6000), "qpsk"), 1.0e6, 7.3e6, pulse=pulse, chip_jitter=0.1, start_s=1e-6)
    assert isinstance(w, WaveformSource)
    full = w.read(-50, 25_000)
    assert np.mean(np.abs(full[500:21_000]) ** 2) == pytest.approx(1.0, abs=0.03)
    np.testing.assert_array_equal(np.concatenate([w.read(-50, 7000), w.read(6950, 18_000)]), full)


def test_rrc_and_gaussian_pulses_against_independent_forms():
    """RRC spectrum is the square root of a raised cosine; the Gaussian pulse is a filtered rectangle."""
    a, t = 0.35, _pulses.linear_pulse("rrc", 0.35)
    u = np.arange(t.lo, t.hi, 1 / 64)
    p = t(u)
    for f in (0.1, 0.4, 0.5, 0.6, 0.8):
        amp = abs(np.sum(p * np.exp(-2j * np.pi * f * u))) / 64
        rc = 1.0 if f < (1 - a) / 2 else 0.5 * (1 + np.cos(np.pi / a * (f - (1 - a) / 2))) if f < (1 + a) / 2 else 0.0
        assert amp**2 == pytest.approx(rc, abs=5e-3)
    q = _pulses.frequency_pulse(0.5)
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * 0.5)
    freq = lambda x: quad(lambda y: np.exp(-0.5 * ((x - y) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), 0, 1)[0]
    for x in (-0.2, 0.3, 1.1):
        assert q(np.array([x]))[0] == pytest.approx(quad(freq, -2, x)[0], abs=1e-6)


def test_code_and_carrier_doppler_agree_with_world_renderer():
    """A constant range rate applied by the renderer equals the waveform's own coherent Doppler."""
    fc, fs, rate, tau = 401e6, 8e6, -7.5e3 / C_LIGHT_MPS, 20.3e-6
    chips = tx.spread(tx.psk_symbols(np.random.default_rng(1).integers(0, 2, 400), "bpsk"), codes.bipolar(codes.gold_code(6, 9)))
    base = tx.DsssWaveform(chips, 2e6, fs)
    t = np.linspace(-1e-3, 0.03, 9)
    y = render_path(base, PathTrack("los", "p", t, tau + rate * t, np.ones(9, complex)), tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=0, num_samples=100_000)[0]
    own = replace(base, doppler_hz=-fc * rate, carrier_hz=fc, start_s=tau / (1 - rate), phase_rad=-2 * np.pi * ((fc * tau) % 1.0))
    z = own.read(0, 100_000)
    assert np.sqrt(np.mean(np.abs(y - z)[200:] ** 2)) < 2e-3
    with pytest.raises(ValueError):
        replace(base, doppler_hz=100.0)


def test_processing_gain():
    """Despreading raises the SNR by exactly chips per symbol times samples per chip."""
    rng, fs, rc = np.random.default_rng(2), 4e6, 1e6
    code = codes.bipolar(codes.gold_code(7, 4))
    w = tx.DsssWaveform(tx.spread(np.ones(3000), code), rc, fs)
    n = int(w.duration_s * fs)
    s = rx.despread(w.read(0, n) + noise(rng, n, 100.0), fs, code, rc, delay_s=0.0, num_symbols=2990)[5:]
    snr = np.mean(s.real) ** 2 / np.var(s)
    assert 10 * np.log10(snr) == pytest.approx(-20 + 10 * np.log10(127 * 4), abs=0.3)
    assert tx.processing_gain_db(1.023e6, 50.0) == pytest.approx(43.1, abs=0.02)


@pytest.mark.parametrize("scheme", tx.PSK_SCHEMES)
def test_bit_error_rate_matches_theory(scheme):
    rng, fs, rc, n_sym, ebn0 = np.random.default_rng(3), 4e6, 1e6, 30_000, 5.0
    bps = 2 if scheme.endswith("qpsk") else 1
    code = codes.bipolar(codes.gold_code(5, 3))
    bits = rng.integers(0, 2, n_sym * bps)
    w = tx.DsssWaveform(tx.spread(tx.psk_symbols(bits, scheme), code), rc, fs, start_s=3.3e-6)
    n = int((w.duration_s + 20e-6) * fs)
    y = w.read(0, n) + noise(rng, n, 31 * 4 / (bps * 10 ** (ebn0 / 10)))
    got = np.mean(tx.psk_bits(rx.despread(y, fs, code, rc, delay_s=3.3e-6, num_symbols=n_sym), scheme) != bits)
    assert got == pytest.approx(float(rx.psk_ber(ebn0, scheme)), rel=0.12)


def test_dqpsk_theory_against_integral():
    """Marcum form vs direct integration of Q1(a,b) = int_b^inf x exp(-(x^2+a^2)/2) I0(ax) dx."""
    for db in (0.0, 6.0, 9.0):
        g = 10 ** (db / 10)
        a, b = np.sqrt(2 * g * (1 - np.sqrt(0.5))), np.sqrt(2 * g * (1 + np.sqrt(0.5)))
        q1 = quad(lambda x, a: x * np.exp(-0.5 * (x - a) ** 2) * ive(0, a * x), b, b + 15, args=(a,))[0]
        assert float(rx.psk_ber(db, "dqpsk")) == pytest.approx(q1 - 0.5 * ive(0, a * b) * np.exp(-0.5 * (a - b) ** 2), rel=1e-6)


@pytest.mark.parametrize("scheme,offset", [("qpsk", True), ("qpsk", False)])
def test_offset_qpsk_half_sine_is_constant_envelope(scheme, offset):
    bits = np.random.default_rng(4).integers(0, 2, 2000)
    w = tx.DsssWaveform(tx.psk_symbols(bits, scheme), 1e6, 16e6, pulse="half_sine", offset_quadrature=offset)
    spread = np.std(np.abs(w.read(100, 15_000)))
    assert spread < 1e-3 if offset else spread > 0.2


def test_acquisition_false_alarm_and_accuracy():
    rng, fs, rc = np.random.default_rng(5), 4e6, 1e6
    template = tx.DsssWaveform(np.tile(codes.bipolar(codes.gold_code(5, 6)), 8).astype(complex), rc, fs)
    grid = 1300.0 * np.arange(-2, 3)
    false = np.mean([rx.acquire(noise(rng, 2500), template, grid, pfa=0.1, num_blocks=2).detected for _ in range(300)])
    assert 0.02 < false < 0.15  # the threshold assumes independent cells, so it is slightly conservative
    x = replace(template, start_s=101.37e-6, doppler_hz=1600.0, carrier_hz=2.4e9, phase_rad=2.0).read(0, 4000)
    hit = rx.acquire(x * 0.7 + noise(rng, 4000, 10 ** 0.3), template, grid, num_blocks=2)
    assert hit.detected
    assert hit.delay_s == pytest.approx(101.37e-6, abs=0.1e-6)
    assert hit.doppler_hz == pytest.approx(1600.0, abs=0.3 * 1300.0)
    assert hit.amplitude == pytest.approx(0.7, abs=0.12)


@pytest.mark.parametrize("samples_per_chip,doppler", [(4.0, 0.0), (5.3, 0.0), (8.0, -1500.0), (8.0, 1500.0)])
def test_rectangular_chip_acquisition_is_unbiased(samples_per_chip, doppler):
    """Hard edges quantise the arrival to one sample; the error must stay centred whatever grid the template edges fall on."""
    rng, rc = np.random.default_rng(21), 1e6
    fs = samples_per_chip * rc
    template = tx.DsssWaveform(np.tile(codes.bipolar(codes.gold_code(6, 2)), 32).astype(complex), rc, fs, pulse="rect", carrier_hz=400e6)
    error = []
    for start in rng.uniform(2e-6, 20e-6, 40):
        x = replace(template, start_s=start, doppler_hz=doppler).read(0, int(2060 * samples_per_chip))
        error.append((rx.acquire(x + noise(rng, x.size, 0.01), template, np.array([doppler])).delay_s - start) * fs)
    assert abs(np.mean(error)) < 0.2
    assert np.max(np.abs(error)) < 0.65


def test_despread_and_track_recover_the_carrier_phase():
    """100 kHz at 1 Mchip/s turns 18 degrees in half a chip, so the phase reference must be the chip centre."""
    fs, rc, fd, code = 8e6, 1e6, 100e3, codes.bipolar(codes.gold_code(5, 3))
    w = tx.DsssWaveform(np.tile(code, 1000).astype(complex), rc, fs, start_s=5.2e-6, doppler_hz=fd, carrier_hz=2.4e9, phase_rad=0.7)
    x = w.read(0, 31 * 1000 * 8)
    s = rx.despread(x, fs, code, rc, delay_s=5.2e-6, num_symbols=900, doppler_hz=fd, carrier_hz=2.4e9)
    np.testing.assert_allclose(np.angle(s), 0.7, atol=2e-3)
    trk = rx.track(x, fs, code, rc, delay_s=5.2e-6, doppler_hz=fd, num_symbols=900, carrier_hz=2.4e9, pll_bandwidth_hz=400.0)
    edge = trk.delay_s + np.arange(900) * 31e-6
    turn = np.exp(2j * (trk.phase_rad - 0.7 - 2 * np.pi * fd * edge))  # squared: BPSK loops lock at 0 or pi
    np.testing.assert_allclose(turn[300:], 1.0, atol=5e-3)


def test_first_and_last_chips_at_the_array_edges_are_used():
    y = np.arange(1.0, 9.0) + 0j
    np.testing.assert_allclose(rx.sample_at(y, np.arange(8.0)), y)
    assert not rx.sample_at(y, np.array([-0.5, 8.0])).any()
    s = rx.despread(tx.DsssWaveform(np.ones(8), 1e6, 4e6).read(0, 40), 4e6, np.ones(1), 1e6, delay_s=0.0, num_symbols=8)
    np.testing.assert_allclose(s, 1.0, atol=0.05)


def test_tracking_follows_code_doppler_and_dll_jitter_matches_theory():
    """Early-late DLL variance B*d/(2*C/N0) * (1 + 2/((2-d)*T*C/N0)) chips^2 for rectangular chips, d = 1 chip."""
    rng, fs, rc, fc, fd = np.random.default_rng(6), 16e6, 1e6, 400e6, 2500.0
    code, n_sym, band = codes.bipolar(codes.gold_code(5, 3)), 25_000, 200.0
    bits = rng.integers(0, 2, n_sym)
    w = tx.DsssWaveform(tx.spread(tx.psk_symbols(bits, "bpsk"), code), rc, fs, pulse="rect", start_s=3.3e-6, doppler_hz=fd, carrier_hz=fc)
    n = int((w.duration_s + 20e-6) * fs)
    cn0 = 10 ** 5.5
    trk = rx.track(
        w.read(0, n) + noise(rng, n, fs / cn0), fs, code, rc, delay_s=3.4e-6, doppler_hz=fd - 60.0, num_symbols=n_sym - 1, carrier_hz=fc, dll_bandwidth_hz=band, pll_bandwidth_hz=600.0, pulse="rect"
    )
    wrong = np.mean(tx.psk_bits(trk.symbols, "bpsk")[1000:] != bits[1000:-1])
    assert min(wrong, 1 - wrong) < 1e-3
    assert np.mean(trk.doppler_hz[5000:]) == pytest.approx(fd, abs=1.0)
    k = np.arange(5000, n_sym - 1)
    error = trk.delay_s[k] - (3.3e-6 + k * 31e-6 * (1 / (1 + fd / fc) - 1))
    assert abs(np.mean(error)) < 5e-9
    theory = np.sqrt(band / (2 * cn0) * (1 + 2 / (31e-6 * cn0))) / rc
    assert np.std(error) == pytest.approx(theory, rel=0.25)


def test_multicode_orthogonality_and_scrambling():
    rng = np.random.default_rng(7)
    data = [tx.psk_symbols(rng.integers(0, 2, 2 * n), "qpsk") for n in (64, 64, 32)]
    channel = [codes.ovsf(16, 1), codes.ovsf(16, 2), codes.ovsf(32, 16)]
    scramble = tx.psk_symbols(codes.keyed_long_code(1, 2048), "qpsk")
    chips = tx.multicode_chips(data, channel, gains=np.array([1.0, 0.5, 2.0]), scramble=scramble)
    assert np.mean(np.abs(chips) ** 2) == pytest.approx(1.0, rel=1e-9)
    clear = chips * np.conj(scramble)
    np.testing.assert_allclose(clear.reshape(-1, 16) @ channel[1] / 16, 0.5 * data[1] / np.sqrt(5.25), atol=1e-12)
    with pytest.raises(ValueError):
        tx.spread(np.ones(4), codes.gold_code(5, 0))


@pytest.mark.parametrize("pulse", ["rect", "rrc"])
def test_multiple_access_interference_matches_pursley(pulse):
    """Output SNR with random long codes vs Pursley 1977; the pulse factor has the closed forms 2/3 and 1 - rolloff/4."""
    fs, rc, sf, n_sym = 8e6, 1e6, 32, 3000
    assert _pulses.pulse_mui_factor(_pulses.linear_pulse("rect")) == pytest.approx(2 / 3, abs=1e-4)
    assert _pulses.pulse_mui_factor(_pulses.linear_pulse("rrc", 0.35)) == pytest.approx(1 - 0.35 / 4, abs=1e-4)
    long_codes = codes.bipolar(np.stack([codes.keyed_long_code(k, sf * n_sym) for k in range(7)]))
    power = np.array([0.0, 3.0, 3.0, 0.0, 6.0, 0.0, 3.0])
    users = tx.asynchronous_cdma(long_codes, chip_rate_hz=rc, sample_rate_hz=fs, num_symbols=n_sym, spreading_factor=sf, seed=8, pulse=pulse, powers_db=power, max_doppler_hz=2000.0, carrier_hz=2.4e9)
    assert [u.amplitude for u in users] == pytest.approx(list(10 ** (power / 20)))
    n = int(n_sym * sf / rc * fs)
    y = tx.sum_waveforms([u.waveform for u in users], [u.amplitude for u in users], 0, n)
    w = users[0].waveform
    s = rx.despread(y, fs, users[0].code, rc, delay_s=w.start_s, num_symbols=n_sym - 2, doppler_hz=w.doppler_hz, carrier_hz=2.4e9, spreading_factor=sf, pulse=pulse)
    d = (s * np.exp(-1j * w.phase_rad)).real * (1 - 2.0 * users[0].bits[: n_sym - 2])
    measured = 10 * np.log10(np.mean(d) ** 2 / np.var(d) / 2)
    assert measured == pytest.approx(rx.cdma_effective_ebn0_db(100.0, sf, power[1:], pulse=pulse), abs=0.6)


def test_near_far_and_successive_cancellation():
    """A 28 dB stronger user buries the weak one; cancelling it restores near single-user detection."""
    fs, rc, n_sym = 4e6, 1e6, 3000
    family = codes.bipolar(codes.gold_family(5)[[4, 9, 17]])
    users = tx.asynchronous_cdma(family, chip_rate_hz=rc, sample_rate_hz=fs, num_symbols=n_sym, seed=11, powers_db=np.array([0.0, 28.0, 14.0]))
    n = int((n_sym + 2) * 31 / rc * fs)
    y = tx.sum_waveforms([u.waveform for u in users], [u.amplitude for u in users], 0, n) + noise(np.random.default_rng(9), n, 31 * 4 / 10 ** 0.8)
    alone = rx.despread(y, fs, users[0].code, rc, delay_s=users[0].waveform.start_s, num_symbols=n_sym) * np.exp(-1j * users[0].waveform.phase_rad)
    before = np.mean(tx.psk_bits(alone, "bpsk") != users[0].bits)
    bits, residual = rx.successive_interference_cancellation(y, users)
    after = np.mean(bits[0] != users[0].bits)
    assert before > 0.1
    assert after < 3e-3
    assert np.mean(np.abs(residual[1000:-1000]) ** 2) == pytest.approx(31 * 4 / 10 ** 0.8, rel=0.05)
    assert np.std([tx.asynchronous_cdma(family, chip_rate_hz=rc, sample_rate_hz=fs, num_symbols=2, seed=s, power_control_sigma_db=2.0)[0].amplitude for s in range(200)]) > 0.15


def test_blind_line_detector_false_alarm_rate():
    rng, fs, n, trials = np.random.default_rng(12), 8e6, 8192, 400
    false = np.mean([rx.delay_multiply_detector(noise(rng, n), fs, delay_samples=4, band_hz=(0.6e6, 1.4e6), pfa=0.1).detected for _ in range(trials)])
    assert false == pytest.approx(0.1, abs=0.06)


@pytest.mark.parametrize("snr,n", [(0.1, 8192), (0.5, 512)])
def test_blind_line_detection_probability(snr, n):
    """Detections at the closed-form rate inside binomial error; at the higher SNR signal-times-noise dominates the background."""
    rng, fs, rc, trials = np.random.default_rng(12), 8e6, 1e6, 600
    chips = tx.psk_symbols(rng.integers(0, 2, 2 * 8192), "bpsk")
    hits, threshold = 0, expon.isf(0.01)
    k = round(rc * n / fs)
    for i in range(trials):
        w = tx.DsssWaveform(chips[i * 4 : i * 4 + n // 8 + 2], rc, fs, pulse="rect", phase_rad=float(i))
        x = np.sqrt(snr) * w.read(0, n + 4) + noise(rng, n + 4)
        z = x[4:] * np.conj(x[:-4])
        spec = np.abs(np.fft.fft(z)) ** 2
        near = np.r_[spec[k - 50 : k - 5], spec[k + 6 : k + 51]]
        hits += spec[k] / np.mean(near) > threshold
    theory = rx.delay_multiply_pd(snr, n, 0.01)
    assert 0.2 < theory < 0.95
    assert hits / trials == pytest.approx(theory, abs=0.08)


def test_blind_detectors_find_chip_rate_and_carrier():
    rng, fs, rc, fd, n = np.random.default_rng(13), 8e6, 1.25e6, 41e3, 1 << 17
    w = tx.DsssWaveform(tx.psk_symbols(rng.integers(0, 2, n), "bpsk"), rc, fs, doppler_hz=fd, carrier_hz=2.4e9)
    x = np.sqrt(0.2) * w.read(0, n) + noise(rng, n)
    line = rx.delay_multiply_detector(x, fs, delay_samples=0, band_hz=(0.5e6, 2e6))
    assert line.detected
    assert line.frequency_hz == pytest.approx(rc, abs=2 * fs / n + 30)
    carrier = rx.power_law_detector(x, fs, order=2, max_offset_hz=200e3)
    assert carrier.detected
    assert carrier.frequency_hz == pytest.approx(fd, abs=fs / n)
    cycles = np.arange(1.0e6, 1.5e6, 5 * fs / n) + (rc * (1 + fd / 2.4e9) - 1.0e6) % (5 * fs / n)
    best = rx.cyclic_correlation_detector(x, fs, cycles)
    assert best.detected
    assert best.frequency_hz == pytest.approx(rc, abs=60)
    quad_chips = tx.DsssWaveform(tx.psk_symbols(rng.integers(0, 2, n), "qpsk"), rc, fs, doppler_hz=fd, carrier_hz=2.4e9).read(0, n)
    assert not rx.power_law_detector(quad_chips, fs, order=2, max_offset_hz=200e3).detected
    assert rx.power_law_detector(quad_chips, fs, order=4, max_offset_hz=100e3).frequency_hz == pytest.approx(fd, abs=fs / n)


def test_cyclic_detector_false_alarm_rate():
    rng, fs = np.random.default_rng(14), 1e6
    cycles = np.linspace(50e3, 300e3, 40)
    false = np.mean([rx.cyclic_correlation_detector(noise(rng, 2048), fs, cycles, pfa=0.1).detected for _ in range(400)])
    assert false == pytest.approx(0.1, abs=0.05)


def test_low_probability_waveform():
    """20 dB below noise: the keyed receiver decodes, blind tests that find an ordinary short-code signal do not."""
    rng, fs, rc, sf, n_bits = np.random.default_rng(15), 4e6, 1e6, 1023, 260
    bits = rng.integers(0, 2, n_bits)
    kw = {"key": 77, "spreading_factor": sf, "chip_rate_hz": rc, "sample_rate_hz": fs}
    hidden, code = tx.low_probability_waveform(bits, chip_jitter=0.35, rate_wander=(0.3, 0.05), **kw)
    n = int(hidden.duration_s * fs)
    level = noise(rng, n, 100.0)
    s = rx.despread(hidden.read(0, n) + level, fs, code, rc, delay_s=0.0, num_symbols=n_bits - 1, spreading_factor=sf)
    assert np.mean(tx.psk_bits(s, "bpsk") != bits[:-1]) < 0.02
    plain = tx.DsssWaveform(tx.spread(tx.psk_symbols(bits, "bpsk"), codes.bipolar(codes.gold_code(10, 5)), sf), rc, fs)
    assert rx.power_law_detector(plain.read(0, n) * np.sqrt(10) + level, fs, order=2, max_offset_hz=50e3).detected
    assert not rx.power_law_detector(hidden.read(0, n) * np.sqrt(10) + level, fs, order=2, max_offset_hz=50e3).detected
    # noise-free chip-rate line of |x|^2 falls by the characteristic function of the dither, sinc(2 * 0.2)
    line = []
    for jitter in (0.0, 0.2):
        x = tx.low_probability_waveform(bits, chip_jitter=jitter, **kw)[0].read(0, n)
        line.append(abs(np.mean(np.abs(x) ** 2 * np.exp(-2j * np.pi * rc / fs * np.arange(n)))))
    assert line[1] / line[0] == pytest.approx(np.sinc(0.4), abs=0.03)


def test_telemetry_burst_round_trip_and_arrival_time():
    rng, fs, fc = np.random.default_rng(16), 8e6, 403e6
    cfg = tx.TelemetryBurstConfig()
    header, payload = tx.TelemetryHeader(77, 1234, 3), b"alt=21034;t=-41.2;rh=07"
    assert tx.TelemetryHeader.unpack(header.pack(23)) == (header, 23)
    w = tx.modulate_telemetry_burst(header, payload, fs, cfg, start_s=0.73123456e-3, doppler_hz=-1234.0, carrier_hz=fc, phase_rad=1.0)
    n = int((w.duration_s + 1.5e-3) * fs)
    x = w.read(0, n)
    assert abs(x[int(0.7312e-3 * fs)]) < 0.02
    p = rx.demodulate_telemetry_burst(x + noise(rng, n, 63 * 4 / 10**0.9), fs, cfg, carrier_hz=fc)
    assert p.crc_ok
    assert (p.header, p.payload) == (header, payload)
    # RMS bandwidth of the RRC pulse is about 0.29 chip rates: sigma = 1 / (2 pi B sqrt(2 E/N0)) = 7 ns here
    assert p.start_s == pytest.approx(0.73123456e-3, abs=30e-9)
    assert p.doppler_hz == pytest.approx(-1234.0, abs=5.0)
    assert p.snr_db == pytest.approx(9.0, abs=1.0)
    assert rx.demodulate_telemetry_burst(noise(rng, 40_000), fs, cfg) is None
