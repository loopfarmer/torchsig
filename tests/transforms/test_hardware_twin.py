"""Transmitter hardware twin against closed forms, published models and independent numerical methods."""

import json
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.signal import cheby1, freqs, lfilter, welch

import torchsig.transforms.hardware_twin as ht
from torchsig.transforms.functional import iq_imbalance
from torchsig.transforms.hardware_twin import (
    DEVICE_CLASSES,
    Burst,
    Dac,
    FingerprintedWaveform,
    HardwareTwin,
    IqModulator,
    Oscillator,
    OutputNetwork,
    PowerAmplifier,
    PowerRamp,
    Synthesizer,
    sample_population,
    split_hops,
)
from torchsig.world.contracts import ArrayWaveform, BurstWaveform, PathTrack, WaveformSource
from torchsig.world.renderer import render_path

SHARP = PowerRamp(0.0, 0.0)


class Tones:
    """Sum of analytic tones ``(freq_hz, amplitude)``."""

    def __init__(self, fs, *tones):
        self.sample_rate_hz, self.tones = fs, tones

    def read(self, start, count):
        k = np.arange(start, start + count)
        return sum(a * np.exp(2j * np.pi * np.mod(k * (f / self.sample_rate_hz), 1.0)) for f, a in self.tones)


def clean(**kw):
    """A twin with every impairment off; tests switch on one stage at a time."""
    base = {
        "dac": Dac(bits=16, inl_lsb=0.0, dnl_lsb=0.0),
        "iq": IqModulator(corner_hz=1e9),
        "synth": Synthesizer(inband_dbc_hz=-300.0, vco_1mhz_dbc_hz=-300.0, floor_dbc_hz=-300.0),
        "pa": PowerAmplifier(model="polynomial", ibo_db=20.0),
        "ramp": SHARP,
    }
    return HardwareTwin("clean", **{**base, **kw})


def ofdm(n_sym, *, nfft=64, used=52, up=4, seed=0):
    """Cyclic-prefix-free 64-QAM OFDM, band-limited by zero padding: ``(iq, symbols, carriers)``, unit power."""
    rng = np.random.default_rng(seed)
    qam = (2 * rng.integers(0, 8, (n_sym, used, 2)) - 7) @ np.array([1, 1j]) / np.sqrt(42)
    k = np.r_[-used // 2 : 0, 1 : used // 2 + 1]
    grid = np.zeros((n_sym, nfft * up), complex)
    grid[:, k] = qam
    x = np.fft.ifft(grid, axis=1) * nfft * up / np.sqrt(used)
    return x.ravel(), qam, k


def smooth(x, width=0.8):
    """Keep only the central ``width`` of the band."""
    return np.fft.ifft(np.fft.fft(x) * (np.abs(np.fft.fftfreq(x.size)) < width / 2))


def amp_at(y, f, fs):
    """Complex amplitude of a tone; ``f`` should complete whole cycles in ``y``."""
    return np.mean(y * np.exp(-2j * np.pi * np.mod(np.arange(y.size) * (f / fs), 1.0)))


def dbc(y, f, ref, fs):
    return 20 * np.log10(abs(amp_at(y, f, fs)) / abs(amp_at(y, ref, fs)))


# ---------------------------------------------------------------- access


@pytest.mark.parametrize("cls", ["ble_soc", "broadcast"])
def test_reads_are_bit_exact_for_any_split_and_order(cls):
    fs = 8e6
    x = ArrayWaveform(ofdm(200)[0].astype(np.complex64), fs)
    bursts = [Burst(200, 21_000, -1e6), Burst(30_000, 50_000, 1e6)]
    twin = sample_population(cls, 1, 5)[0]
    full = FingerprintedWaveform(x, twin, bursts=bursts).read(-100, 51_000)
    other = FingerprintedWaveform(x, twin, bursts=bursts)
    assert isinstance(other, WaveformSource)
    edges = [-100, -3, 0, 1, 16_383, 16_511, 20_001, 40_000, 50_900]
    parts = {i: other.read(a, b - a) for i, (a, b) in sorted(enumerate(pairwise(edges)), reverse=True)}
    np.testing.assert_array_equal(np.concatenate([parts[i] for i in range(len(parts))]), full)
    assert not full[:100].any()


def test_blocks_join_without_seams(monkeypatch):
    """The internal block length is an implementation detail: another one gives the same waveform."""
    x = ArrayWaveform(ofdm(200)[0], 8e6)
    twin = sample_population("broadcast", 1, 1)[0]
    ref = FingerprintedWaveform(x, twin).read(0, 40_000)
    monkeypatch.setattr(ht, "_BLOCK", 5000)
    w = FingerprintedWaveform(x, twin)
    assert w._block < 7000
    assert np.max(np.abs(w.read(0, 40_000) - ref)) < 2e-5


def test_clean_twin_is_transparent():
    x = smooth(ofdm(150)[0])
    y = FingerprintedWaveform(ArrayWaveform(x, 20e6), clean()).read(0, x.size)
    assert 10 * np.log10(np.mean(np.abs(y - x)[500:-500] ** 2)) < -75


# ---------------------------------------------------------------- converter and modulator


def test_dac_images_follow_the_zero_order_hold():
    """Images sit at f - m*f_dac and sinc droop makes their ratio |f / (f - m*f_dac)|."""
    fs, f_dac, f = 64e6, 16e6, 2e6
    y = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(dac=Dac(rate_hz=f_dac, bits=16, inl_lsb=0, dnl_lsb=0), iq=IqModulator(corner_hz=1e10))).read(0, 64_000)
    for m in (1, -1):
        assert dbc(y, f - m * f_dac, f, fs) == pytest.approx(20 * np.log10(abs(f / (f - m * f_dac))), abs=0.02)
    assert abs(amp_at(y, f, fs)) == pytest.approx(np.sinc(f / f_dac), abs=1e-3)


def test_dac_quantisation_noise_and_inl():
    """Full-scale tone: SQNR = 6.02 b + 1.76 dB. INL adds distortion at harmonics of the tone."""
    fs, n = 10e6, 64_000
    f = fs * 1237 / n
    y = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(dac=Dac(bits=8, backoff_db=0.05, inl_lsb=0, dnl_lsb=0))).read(0, n)
    err = y - amp_at(y, f, fs) * Tones(fs, (f, 1.0)).read(0, n)
    assert -10 * np.log10(np.mean(np.abs(err) ** 2)) == pytest.approx(6.02 * 8 + 1.76, abs=1.0)
    bent = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(dac=Dac(bits=8, backoff_db=0.05, inl_lsb=2.0, dnl_lsb=0))).read(0, n)
    assert max(dbc(bent, k * f, f, fs) for k in (2, -2, 3, -3)) > max(dbc(y, k * f, f, fs) for k in (2, -2, 3, -3)) + 10


def test_converter_errors_have_the_configured_size():
    """End-point INL and DNL from their definitions; an idle converter must not add to the LO leakage."""
    n = 1 << 14
    codes = np.arange(n) - n / 2
    inl = Dac(bits=14, inl_lsb=0.5, dnl_lsb=0.0).levels(3) * n / 2 - codes
    assert np.max(np.abs(inl - inl[:, :1]), axis=1) == pytest.approx(0.5, abs=0.01)
    both = Dac(bits=14, inl_lsb=0.5, dnl_lsb=0.2).levels(3) * n / 2 - codes
    assert np.std(np.diff(both), axis=1) == pytest.approx(0.2, rel=0.05)
    assert np.max(np.abs(both)) < 2.0
    silent = ArrayWaveform(np.zeros(1), 20e6)
    y = FingerprintedWaveform(silent, clean(dac=Dac(bits=6), iq=IqModulator(corner_hz=1e9, leak_dbc=-40.0))).read(0, 2000)
    assert 20 * np.log10(np.abs(y[1000])) == pytest.approx(-40.0, abs=0.01)


def test_source_wider_than_the_dac_is_rejected():
    with pytest.raises(ValueError, match="DAC can carry"):
        FingerprintedWaveform(Tones(64e6, (12e6, 1.0)), clean(dac=Dac(rate_hz=16e6))).read(0, 10)
    # A block that only catches the last samples of a narrowband burst must not be mistaken for a wideband source.
    w = FingerprintedWaveform(ArrayWaveform(np.ones(40_000), 64e6), clean(dac=Dac(rate_hz=16e6)), bursts=[(0, 40_000)])
    for tail in (3, 60):
        stop = w._block - w._guard + tail
        w = FingerprintedWaveform(ArrayWaveform(np.ones(stop), 64e6), w.twin, bursts=[(0, stop)])
        assert w.read(0, 40_000)[50 : stop - 50] == pytest.approx(1.0, abs=2e-2)


@pytest.mark.parametrize(("gain_db", "phase_deg"), [(0.5, 0.0), (0.0, 3.0), (-0.4, 2.0)])
def test_static_image_rejection_matches_textbook(gain_db, phase_deg):
    """IRR = (1 + 2 g cos(phi) + g^2) / (1 - 2 g cos(phi) + g^2)."""
    fs, f = 20e6, 1.25e6
    y = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(iq=IqModulator(corner_hz=1e9, gain_db=gain_db, phase_deg=phase_deg))).read(0, 64_000)
    g, c = 10 ** (gain_db / 20), np.cos(np.radians(phase_deg))
    assert -dbc(y, -f, f, fs) == pytest.approx(10 * np.log10((1 + 2 * g * c + g * g) / (1 - 2 * g * c + g * g)), abs=0.05)


def test_skew_makes_image_rejection_frequency_dependent():
    """A pure I/Q delay tau gives IRR = cot^2(pi f tau): 6 dB worse per octave."""
    fs, tau = 80e6, 100e-12
    twin = clean(iq=IqModulator(corner_hz=1e10, skew_s=tau))
    for f in (5e6, 10e6, 20e6):
        y = FingerprintedWaveform(Tones(fs, (f, 1.0)), twin).read(0, 32_000)
        expect = -20 * np.log10(np.tan(np.pi * f * tau))
        assert -dbc(y, -f, f, fs) == pytest.approx(expect, abs=0.3)
        assert twin.iq.image_rejection_db(f)[0] == pytest.approx(expect, abs=1e-3)


def test_static_phase_and_skew_combine_with_the_right_signs():
    """I = cos(w(t - tau/2)) at -phi/2 and Q = sin(w(t + tau/2)) at +phi/2 give, by Euler, cos(pi f tau + phi/2) at +f and j sin(pi f tau - phi/2) at -f."""
    fs, tau, phi = 80e6, 100e-12, np.radians(1.0)
    iq = IqModulator(corner_hz=1e11, skew_s=tau, phase_deg=1.0)
    for f in (-10e6, 5e6, 10e6):
        y = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(iq=iq)).read(0, 32_000)
        wanted, image = np.cos(np.pi * f * tau + phi / 2), 1j * np.sin(np.pi * f * tau - phi / 2)
        assert amp_at(y, f, fs) == pytest.approx(wanted, abs=1e-3)
        assert amp_at(y, -f, fs) == pytest.approx(image, abs=1e-4)
        assert iq.image_rejection_db(f)[0] == pytest.approx(20 * np.log10(abs(wanted / image)), abs=0.02)


def test_static_imbalance_agrees_with_the_block_transform():
    """Same sign convention as :func:`torchsig.transforms.functional.iq_imbalance`."""
    x = Tones(20e6, (1.25e6, 1.0)).read(0, 4000)
    ref = iq_imbalance(x, 0.6, np.radians(4.0), -400.0, 0.0, noise_power_db=0.0)
    y = FingerprintedWaveform(ArrayWaveform(x, 20e6), clean(iq=IqModulator(corner_hz=1e10, gain_db=0.6, phase_deg=4.0))).read(0, 4000)
    np.testing.assert_allclose(y[200:-200], ref[200:-200], atol=1e-3)


def test_filter_mismatch_image_matches_an_independent_filter_design():
    """I and Q low-pass filters 4 % apart in corner: image ratio |H_I - H_Q| / |H_I + H_Q| with SciPy's own Chebyshev design."""
    fs, corner = 80e6, 10e6
    twin = clean(iq=IqModulator(corner_hz=corner, order=3, ripple_db=0.2, corner_mismatch=0.04))
    for f in (2e6, 5e6, 9e6):
        hi, hq = (freqs(*cheby1(3, 0.2, 2 * np.pi * corner * k, analog=True), [2 * np.pi * f])[1][0] for k in (1.02, 0.98))
        y = FingerprintedWaveform(Tones(fs, (f, 1.0)), twin).read(0, 32_000)
        assert dbc(y, -f, f, fs) == pytest.approx(20 * np.log10(abs((hi - hq) / (hi + hq))), abs=0.05)


def test_converter_clock_spur_has_the_configured_level():
    fs = 20e6
    y = FingerprintedWaveform(Tones(fs, (1e6, 1.0)), clean(dac=Dac(bits=16, inl_lsb=0.0, dnl_lsb=0.0, clock_spur_hz=-4e6, clock_spur_dbc=-50.0))).read(0, 20_000)
    assert dbc(y, -4e6, 1e6, fs) == pytest.approx(-50.0, abs=0.05)
    assert dbc(y, 4e6, 1e6, fs) < -80


def test_leakage_and_counter_im3():
    fs, f = 20e6, 1.25e6
    y = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(iq=IqModulator(corner_hz=1e9, leak_dbc=-35.0, leak_phase_rad=0.7, cim3_dbc=-45.0))).read(0, 64_000)
    assert 20 * np.log10(abs(amp_at(y, 0.0, fs))) == pytest.approx(-35.0, abs=0.1)
    assert 20 * np.log10(abs(amp_at(y, -3 * f, fs))) == pytest.approx(-45.0, abs=0.1)
    assert dbc(y, 3 * f, f, fs) < -75
    assert np.angle(amp_at(y, 0, fs)) == pytest.approx(0.7, abs=0.01)


# ---------------------------------------------------------------- synthesiser


def test_phase_noise_psd_matches_mask():
    synth = Synthesizer(inband_dbc_hz=-85, inband_flicker_hz=2e3, loop_hz=30e3, vco_1mhz_dbc_hz=-105, vco_flicker_hz=300e3, floor_dbc_hz=-125)
    # The mask itself: plateau, then 1/f^3, 1/f^2, floor.
    level = lambda f: 10 * np.log10(synth.ssb_noise(np.array([f])))[0]
    assert level(1e6) == pytest.approx(10 * np.log10(10**-10.5 * 1.3 + 10**-12.5 + 10**-8.5 * (2 * 0.7 * 0.03) ** 2), abs=0.1)
    steep = Synthesizer(inband_dbc_hz=-300, loop_hz=1e3, vco_1mhz_dbc_hz=-105, vco_flicker_hz=1e7, floor_dbc_hz=-300)
    slope = np.diff(10 * np.log10(steep.ssb_noise(np.array([3e4, 3e5]))))[0]
    assert slope == pytest.approx(-30, abs=0.5)
    reference = Synthesizer(inband_dbc_hz=-85, inband_flicker_hz=2e3, vco_1mhz_dbc_hz=-300, floor_dbc_hz=-300)
    assert 10 * np.log10(reference.ssb_noise(200.0)) == pytest.approx(-85 + 10 * np.log10(1 + 2e3 / 200), abs=0.01)  # 1/f below its corner
    # Realised noise, measured on the radiated carrier.
    fs, n = 4e6, 1_500_000
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(synth=synth)).read(0, n)
    phi = np.unwrap(np.angle(y))
    checked = 0
    for seg, lo, hi in ((65_536, 1.5e3, 3e4), (4096, 2e4, 1.6e6)):
        f, p = welch(phi, fs, nperseg=seg, window="blackmanharris", detrend="linear")
        for a in np.geomspace(lo, hi / 1.4, 9):
            sel = (f >= a) & (f < 1.4 * a)
            measured = 10 * np.log10(np.mean(p[sel]) / 2)  # one-sided S_phi = 2 L(f)
            assert measured == pytest.approx(10 * np.log10(np.mean(synth.ssb_noise(f[sel]))), abs=1.3)
            checked += 1
    assert checked == 18
    # 6 dB per octave of carrier.
    assert 10 * np.log10(synth.ssb_noise(1e5, 2 * synth.carrier_hz) / synth.ssb_noise(1e5)) == pytest.approx(6.02, abs=0.01)


def test_radiated_phase_noise_scales_with_the_actual_carrier():
    """The loop multiplies phase, so twice the carrier doubles the same noise record."""
    twin = clean(synth=Synthesizer(carrier_hz=2.4e9, inband_dbc_hz=-100.0))
    low, high = (np.angle(FingerprintedWaveform(Tones(8e6, (0.0, 1.0)), twin, carrier_hz=f).read(0, 20_000)) for f in (2.4e9, 4.8e9))
    np.testing.assert_allclose(high, 2 * low, atol=2e-3 * np.std(high) + 1e-6)


def test_spurs_have_the_configured_level_and_offset():
    fs = 100e6
    synth = Synthesizer(carrier_hz=2402e6, ref_hz=25e6, loop_hz=2e6, inband_dbc_hz=-300, vco_1mhz_dbc_hz=-300, floor_dbc_hz=-300, ref_spur_dbc=-50, frac_spur_dbc=-40)
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(synth=synth), carrier_hz=2402e6).read(0, 100_000)
    for sign in (1, -1):
        assert dbc(y, sign * 25e6, 0, fs) == pytest.approx(-50, abs=0.1)
        assert dbc(y, sign * 2e6, 0, fs) == pytest.approx(-40 - 10 * np.log10(1 + 0.5**4), abs=0.1)  # 2402 = 96*25 + 2 MHz


def test_fractional_spur_follows_the_hop_channel():
    """25 MHz reference: channels 2402 and 2404 MHz sit 2 and 4 MHz above the 96th multiple."""
    fs = 40e6
    quiet = {"inband_dbc_hz": -300.0, "vco_1mhz_dbc_hz": -300.0, "floor_dbc_hz": -300.0}
    synth = Synthesizer(carrier_hz=2402e6, ref_hz=25e6, loop_hz=20e6, frac_spur_dbc=-40, lock_lead_s=1e-3, **quiet)
    bursts = [Burst(0, 20_000, 0.0), Burst(20_000, 40_000, 2e6)]
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(synth=synth, carrier_hz=2402e6), bursts=bursts).read(0, 40_000)
    first, second = y[2000:18_000], y[22_000:38_000]
    assert dbc(first, 2e6, 0.0, fs) == pytest.approx(-40, abs=0.1)
    assert dbc(first, 4e6, 0.0, fs) < -70
    assert dbc(second, 2e6 + 4e6, 2e6, fs) == pytest.approx(-40, abs=0.1)
    assert dbc(second, 2e6 + 2e6, 2e6, fs) < -70


def test_every_power_cycle_has_its_own_phase_noise():
    twin = sample_population("ble_soc", 1, 3)[0]
    source = ArrayWaveform(np.ones(20_000), 8e6)
    phase = [np.unwrap(np.angle(FingerprintedWaveform(source, twin.at(session=k)).read(500, 19_000))) for k in (1, 1, 2)]
    np.testing.assert_array_equal(phase[0], phase[1])
    assert abs(np.corrcoef(phase[0], phase[2])[0, 1]) < 0.3
    clocks = [twin.at(session=k).clock().error_s(np.array([1.0])) for k in (1, 2)]
    assert clocks[0] != clocks[1]


def test_lock_in_matches_loop_ode_and_stays_at_burst_edges():
    """Integrate the type-II loop (VCO plus PI filter) numerically for a VCO kick and for a retune."""
    fs, fn, z, step = 20e6, 50e3, 0.6, 30e3
    wn = 2 * np.pi * fn
    n = 4000
    t = np.arange(n) / fs
    sol = solve_ivp(lambda _t, s: [2 * np.pi * step - 2 * z * wn * s[0] - s[1], wn**2 * s[0]], (0, t[-1]), [0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
    quiet = {"loop_hz": fn, "damping": z, "inband_dbc_hz": -300.0, "vco_1mhz_dbc_hz": -300.0, "floor_dbc_hz": -300.0}
    bursts = [(1000, 1000 + n), (6000, 6000 + n)]
    for kind, sign in ({"pull_hz": step}, 1), ({"startup_step_hz": step}, -1):
        y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(synth=Synthesizer(**quiet, **kind)), bursts=bursts).read(0, 11_000)
        for s0, _ in bursts:
            np.testing.assert_allclose(np.angle(y[s0 + 60 : s0 + n - 60]), sign * sol.y[0][60:-60], atol=2e-3)
    # A hop is a retune by the change of LO offset, here -40 kHz -> +10 kHz -> +10 kHz.
    hops = [Burst(1000, 1000 + n, -4e4), Burst(6000, 6000 + n, 1e4), Burst(11_000, 11_000 + n, 1e4)]
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(synth=Synthesizer(**quiet)), bursts=hops).read(0, 16_000)
    for (s0, _, f0), change in zip(hops, (-4e4, 5e4, 0.0), strict=True):
        k = np.arange(s0 + 60, s0 + n - 60)
        np.testing.assert_allclose(np.angle(y[k] * np.exp(-2j * np.pi * f0 * k / fs)), -change / step * sol.y[0][60:-60], atol=2e-3)
    led = Synthesizer(**quiet, startup_step_hz=step, lock_lead_s=100e-6)
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(synth=led), bursts=bursts).read(1060, 1000)
    assert np.max(np.abs(np.angle(y))) < 1e-3


# ---------------------------------------------------------------- power amplifier


def cw_response(pa, level_db, fs=20e6):
    """Carrier transfer measured on the radiated output, with the output normalisation undone."""
    w = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(pa=replace(pa, ibo_db=-level_db)))
    return complex(np.mean(w.read(1000, 500))) * w._norm / w.twin.pa.drive


def test_rapp_compression_point_and_am_pm():
    p, (big_a, big_b, q1, q2) = 1.7, (-0.4, 0.8, 2.0, 3.0)
    pa = PowerAmplifier(smoothness=p, ampm=(big_a, big_b, q1, q2))
    expect = 20 * np.log10((10 ** (2 * p / 20) - 1) ** (1 / (2 * p)))  # solve (1 + a^2p)^(1/2p) = 10^(1/20)
    assert pa.p1db_db == pytest.approx(expect, abs=0.01)
    assert 20 * np.log10(abs(cw_response(pa, expect))) == pytest.approx(-1.0, abs=0.01)
    a = 10 ** (expect / 20)
    assert np.angle(cw_response(pa, expect)) == pytest.approx(big_a * a**q1 / (1 + (a / big_b) ** q2), abs=1e-3)


def test_saleh_matches_original_parameterisation():
    pa = DEVICE_CLASSES["satellite_twta"].nominal.pa
    r = np.array([0.1, 0.4, 0.9])
    amam, ampm = 2.1587 * r / (1 + 1.1517 * r**2), 4.0033 * r**2 / (1 + 9.1040 * r**2)
    g = pa.cw_gain(r * np.sqrt(1.1517))
    np.testing.assert_allclose(np.abs(g) * r, amam * 2 / 2.1587, rtol=1e-12)
    np.testing.assert_allclose(np.angle(g), ampm, rtol=1e-12)


def test_published_polynomials_have_sane_gain():
    """TR 38.803 fits are normalised to unit small-signal gain and stay monotone in amplitude over their range."""
    a = np.linspace(0.05, 0.9, 200)
    for terms, p1db in ((ht.GAAS_2G1_TERMS, -2.1), (ht.GAN_2G1_TERMS, -4.8)):
        pa = PowerAmplifier(model="polynomial", terms=terms)
        assert abs(pa.cw_gain(1e-4)) == pytest.approx(1.0, abs=1e-3)
        assert np.all(np.diff(np.abs(pa.cw_gain(a)) * a) > 0)
        assert pa.p1db_db == pytest.approx(p1db, abs=0.1)
    for technology in ("saleh", "rapp"):
        assert np.isfinite(PowerAmplifier(model=technology).p1db_db)


@pytest.mark.parametrize("c3", [-0.1 + 0.0j, -0.05 + 0.08j])
def test_two_tone_intercept(c3):
    """Model y = x + c3 x|x|^2 puts IM3 at |c3| a^2 relative to each tone, so IIP3 = -10 log10 |c3| per tone, slope 2 dB/dB."""
    fs, f1, f2 = 20e6, 1e6, 1.25e6
    pa = PowerAmplifier(model="polynomial", terms=((0, 0, 0, 1.0), (2, 0, 0, c3)))
    assert pa.iip3_db == pytest.approx(-10 * np.log10(abs(c3)), abs=0.01)
    for ibo in (15.0, 20.0):
        y = FingerprintedWaveform(Tones(fs, (f1, 1.0), (f2, 1.0)), clean(pa=replace(pa, ibo_db=ibo))).read(0, 64_000)
        for im in (2 * f1 - f2, 2 * f2 - f1):
            assert dbc(y, im, f1, fs) == pytest.approx(-2 * (pa.iip3_db + ibo), abs=0.3)


def test_memory_polynomial_against_direct_time_domain_sum():
    fs, os = 20e6, 4
    x = smooth(ofdm(300, seed=3)[0])
    pa = PowerAmplifier(model="polynomial", ibo_db=14.0, terms=(*ht.GAN_2G1_GMP_TERMS, (2, 1, 1, 0.1j), (3, 0, 1, -0.05)), memory_step_s=1 / (fs * os))
    y = FingerprintedWaveform(ArrayWaveform(x, fs), clean(pa=pa)).read(0, x.size)
    fine = np.fft.ifft(np.pad(np.fft.fftshift(np.fft.fft(x)), (3 * x.size // 2, 3 * x.size // 2)).take(np.arange(4 * x.size) - 2 * x.size, mode="wrap")) * os
    v = fine * 10 ** (-14 / 20)
    v = v / np.maximum(np.abs(v), 1)
    ref = np.zeros_like(v)
    for k, m, lag, c in pa.terms:
        ref += c * np.roll(v, m) * np.abs(np.roll(v, m + lag)) ** k
    band = np.abs(np.fft.fftfreq(ref.size)) < 0.5 / os
    ref = np.fft.ifft(np.fft.fft(ref) * band)[::os]
    sel = slice(1000, -1000)
    gain = np.vdot(ref[sel], y[sel]) / np.vdot(ref[sel], ref[sel])
    assert 10 * np.log10(np.mean(np.abs(y[sel] - gain * ref[sel]) ** 2) / np.mean(np.abs(y[sel]) ** 2)) < -50
    assert gain * pa.cw_gain(pa.drive) * pa.drive == pytest.approx(1.0, abs=1e-3)


def test_measured_memory_models_agree_with_their_memoryless_twins():
    """TR 38.803 gives two fits of one measurement, so a typing slip in either table shows up as a disagreement.

    At CW both must coincide. On the 40 MHz signal the memoryless fits miss the measurement by NMSE -31.5 (GaAs) and -34.5 dB
    (GaN), the memory fits by -38.1 and -40.6 dB. Least squares makes the improvement orthogonal, so the two fits differ by
    10 log10(10^-3.15 - 10^-3.81) = -32.6 dB and -35.7 dB for the signal of the report; ours only shares its bandwidth.
    """
    a = np.linspace(0.05, 0.95, 40)
    x = smooth(ofdm(400, used=62, up=2, seed=2)[0], 0.5)
    source = ArrayWaveform(x, 80e6)
    for static, memory, step, nmse in ((ht.GAAS_2G1_TERMS, ht.GAAS_2G1_GMP_TERMS, ht.GAAS_2G1_GMP_STEP_S, -32.6), (ht.GAN_2G1_TERMS, ht.GAN_2G1_GMP_TERMS, ht.GAN_2G1_GMP_STEP_S, -35.7)):
        plain, gmp = (PowerAmplifier(model="polynomial", ibo_db=10.0, terms=t, memory_step_s=step) for t in (static, memory))
        np.testing.assert_allclose(gmp.cw_gain(a), plain.cw_gain(a), rtol=0.025)
        y, z = (FingerprintedWaveform(source, clean(pa=pa)).read(1000, 40_000) for pa in (plain, gmp))
        g = np.vdot(y, z) / np.vdot(y, y)
        assert 10 * np.log10(np.mean(np.abs(z - g * y) ** 2) / np.mean(np.abs(z) ** 2)) == pytest.approx(nmse, abs=1.5)


def test_cross_terms_delay_the_signal_not_the_envelope():
    """TR 38.803 b_klm multiplies x(n-l) by |x(n-m)|^2k with m = 0; two tones make the two readings differ in IM3 phase."""
    fs, f1, f2, step = 20e6, 1e6, 3e6, 20e-9
    c = 0.5
    pa = PowerAmplifier(model="polynomial", ibo_db=10.0, terms=((0, 0, 0, 1.0), *ht._gmp({}, {1: (0.0, c)})), memory_step_s=step)
    w = FingerprintedWaveform(Tones(fs, (f1, 1.0), (f2, 1.0)), clean(pa=pa))
    y = w.read(0, 20_000)
    # x(t-T)|x(t)|^2 holds e^{j(2 f2 - f1)t} only as x_2(t-T) x_2(t) x_1*(t).
    expect = c * 10**-1.5 * np.exp(-2j * np.pi * f2 * step) / w._norm
    assert amp_at(y, 2 * f2 - f1, fs) == pytest.approx(expect, abs=0.01 * abs(expect))


def test_uwb_pulse_stream_is_not_crushed():
    """Pulses of an HRP preamble (one ternary chip in four, half of them zero) peak far above mean power."""
    rng = np.random.default_rng(4)
    chips = np.zeros(16_000)
    chips[::8] = rng.choice([-1.0, 0.0, 1.0], 2000, p=[0.25, 0.5, 0.25])
    x = smooth(chips, 0.6)
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    assert 20 * np.log10(np.abs(x).max()) > 9
    y = FingerprintedWaveform(ArrayWaveform(x, 998.4e6), DEVICE_CLASSES["uwb_soc"].nominal).read(0, x.size)
    g = np.vdot(x, y) / np.vdot(x, x)
    assert 10 * np.log10(np.mean(np.abs(y / g - x) ** 2)) < -21.5  # a 6-bit converter at 12 dB back-off would give -19.7
    assert 10 * np.log10(np.mean(np.abs(y) ** 2)) > -1.5


def test_bias_memory_against_recursive_filter():
    """Envelope low-pass realised by an independent one-pole recursion on a finely sampled two-tone."""
    fs, tau, c = 20e6, 0.4e-6, -0.02 + 0.03j
    src = Tones(fs, (-2e5, np.sqrt(0.5)), (3e5, np.sqrt(0.5)))
    y = FingerprintedWaveform(src, clean(pa=PowerAmplifier(model="polynomial", ibo_db=20, bias_tau_s=tau, bias_coeff=c))).read(0, 20_000)
    fine = Tones(fs * 8, *src.tones).read(-80_000, 240_000)
    a = np.exp(-1 / (8 * fs * tau))
    env = lfilter([(1 - a) / 2, (1 - a) / 2], [1, -a], np.abs(fine) ** 2)
    ref = (fine * (1 + c * env) / (1 + c))[80_000::8]
    np.testing.assert_allclose(y[100:-100], ref[100:-100], atol=1e-3)


def test_heat_and_traps_follow_the_burst_schedule():
    """Droop after t = G (1 - exp(-t/tau)); a gap lets the device recover by exp(-gap/tau)."""
    fs, n, gap = 1e6, 4000, 1000
    pa = PowerAmplifier(model="polynomial", ibo_db=20, thermal=((1e-3, -1.0, 6.0),))
    w = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(pa=pa), bursts=[(500, 500 + n), (500 + n + gap, 500 + 2 * n + gap)])
    y = w.read(0, 10_000)
    t = np.array([100, 1000, 3000])
    theta = 1 - np.exp(-t / 1000)
    np.testing.assert_allclose(20 * np.log10(np.abs(y[500 + t])), -theta, atol=2e-3)
    np.testing.assert_allclose(np.degrees(np.angle(y[500 + t])), 6 * theta, atol=2e-2)
    theta2 = 1 - (1 - (1 - np.exp(-4)) * np.exp(-1)) * np.exp(-t / 1000)
    np.testing.assert_allclose(20 * np.log10(np.abs(y[500 + n + gap + t])), -theta2, atol=2e-3)
    trap = replace(pa, thermal=(), trap_db=-0.5, trap_capture_s=10e-6, trap_release_s=10e-3)
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(pa=trap), bursts=w.bursts).read(0, 10_000)
    assert 20 * np.log10(abs(y[500 + n + gap + 60])) == pytest.approx(-0.5, abs=5e-3)
    assert np.all(np.abs(y[2000:4000]) < 0.9442)  # stays trapped at -0.5 dB
    # A 1 ms gap releases only 1 - exp(-0.1) of the traps, so the second burst starts already 0.45 dB down.
    plain = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(pa=replace(trap, trap_db=0.0)), bursts=w.bursts).read(0, 10_000)
    early = 500 + n + gap + 5
    assert 20 * np.log10(abs(y[early] / plain[early])) == pytest.approx(-0.5 * (1 - (1 - np.exp(-0.1)) * np.exp(-0.5)), abs=5e-3)


def test_antenna_echo_and_output_filter():
    """The mismatch is the sum of all round trips; the filter is one RC pole with its DC delay removed."""
    fs, half, rho, trip = 80e6, 60e6, 0.3 - 0.2j, 40e-9
    for f in (-15e6, 6e6, 20e6):
        w = 2 * np.pi * f
        echo = sum(rho**n * np.exp(-1j * w * n * trip) for n in range(60)) / sum(rho**n for n in range(60))
        rc = 1 / (2 * np.pi * half)
        y = FingerprintedWaveform(Tones(fs, (f, 1.0)), clean(output=OutputNetwork(half, rho, trip))).read(0, 16_000)
        assert amp_at(y, f, fs) == pytest.approx(echo * np.exp(1j * w * rc) / (1 + 1j * w * rc), abs=1e-3)


def test_harmonic_output_is_flagged_not_mixed_in():
    fs, f = 20e6, 1e6
    twin = clean(pa=PowerAmplifier(model="polynomial", ibo_db=20, harmonics_dbc=(-40.0, -55.0)))
    for k, level in ((2, -40.0), (3, -55.0)):
        y = FingerprintedWaveform(Tones(fs, (f, 1.0)), twin, harmonic=k).read(0, 20_000)
        assert 20 * np.log10(abs(amp_at(y, k * f, fs))) == pytest.approx(level, abs=0.05)


def test_oversampling_keeps_folded_products_out_of_band():
    x = ofdm(250, up=2)[0]
    twin = clean(pa=PowerAmplifier(ibo_db=6.0))
    y4, y8 = (FingerprintedWaveform(ArrayWaveform(x, 40e6), twin, oversample=k).read(500, 30_000) for k in (4, 8))
    err = 10 * np.log10(np.mean(np.abs(y4 - y8) ** 2) / np.mean(np.abs(y8) ** 2))
    assert err < -55


def evm_and_acpr(twin, fs, carrier=None):
    up, n_sym = 8, 60
    x, qam, k = ofdm(n_sym, up=up)
    y = FingerprintedWaveform(ArrayWaveform(x, fs, period=x.size), twin, carrier_hz=carrier).read(0, x.size)
    z = np.fft.fft(y.reshape(n_sym, -1), axis=1)[:, k]
    h = np.sum(z * qam.conj(), axis=0) / np.sum(np.abs(qam) ** 2, axis=0)
    common = np.sum(z / h * qam.conj(), axis=1, keepdims=True) / np.sum(np.abs(qam) ** 2, axis=1, keepdims=True)
    evm = 10 * np.log10(np.mean(np.abs(z / h / common - qam) ** 2) / np.mean(np.abs(qam) ** 2))
    bw = fs / up
    x = smooth(x, 1 / up)  # drop the symbol-edge side lobes
    y = FingerprintedWaveform(ArrayWaveform(x, fs, period=x.size), twin, carrier_hz=carrier).read(0, x.size)
    f, p = welch(y, fs, nperseg=1024, return_onesided=False)
    in_band, adjacent = np.abs(f) < 0.45 * bw, np.abs(np.abs(f) - bw) < 0.45 * bw
    return evm, 10 * np.log10(p[adjacent].sum() / 2 / p[in_band].sum())


def test_modulation_quality_and_regrowth_are_class_typical():
    """Wi-Fi 64-QAM needs EVM below -25 dB (IEEE 802.11 5/6-rate limit -27/-28); regrowth falls as drive is reduced."""
    evm, acpr = evm_and_acpr(DEVICE_CLASSES["wifi"].nominal, 160e6)
    assert -40 < evm < -27
    assert -50 < acpr < -28
    levels = []
    for ibo in (5.0, 8.0, 11.0):
        twin = clean(pa=PowerAmplifier(ibo_db=ibo, smoothness=2.0, ampm=(0.2, 1.0, 2.0, 2.0)))
        levels.append(evm_and_acpr(twin, 160e6)[1])
    assert levels[0] > levels[1] + 3
    assert levels[1] > levels[2] + 3
    broadcast = evm_and_acpr(DEVICE_CLASSES["broadcast"].nominal, 64e6)
    assert broadcast[0] < -25


# ---------------------------------------------------------------- ramps, hops, clock


def test_ramp_shape_and_silence_outside_bursts():
    fs = 20e6
    ramp = PowerRamp(10e-6, 5e-6, overshoot=0.1, ring_hz=100e3, ring_tau_s=10e-6, chirp_rad=0.5, chirp_tau_s=8e-6)
    y = FingerprintedWaveform(Tones(fs, (0.0, 1.0)), clean(ramp=ramp), bursts=[(2000, 12_000)]).read(0, 14_000)
    assert np.max(np.abs(y[:1980])) < 1e-3
    assert np.max(np.abs(y[12_020:])) < 1e-3
    a = np.abs(y)
    assert a[2100] == pytest.approx(0.5, abs=2e-3)  # raised cosine reaches half amplitude at half the rise time
    assert a[11_950] == pytest.approx(0.5, abs=2e-3)
    peak = 2000 + 200 + np.argmax(a[2200:3000])
    assert a[peak] == pytest.approx(1 + 0.1 * np.exp(-0.2249) * np.sin(2 * np.pi * 0.2249), abs=1e-3)  # exp(-u) sin(2 pi u) peaks at tan(2 pi u) = 2 pi
    assert np.angle(y[2160]) == pytest.approx(0.5 * np.exp(-1), abs=2e-3)  # 8 us after turn-on
    np.testing.assert_allclose(y[6000:11_800], 1.0, atol=2e-3)  # nothing but the edges


def test_ramp_shapes_apply_to_their_own_edge():
    """Half way up, sin^2 raised to the shape exponent is 2^-shape."""
    ramp = PowerRamp(10e-6, 10e-6, rise_shape=2.0, fall_shape=0.5)
    y = np.abs(FingerprintedWaveform(Tones(20e6, (0.0, 1.0)), clean(ramp=ramp), bursts=[(1000, 5000)]).read(0, 6000))
    assert y[1100] == pytest.approx(0.25, abs=2e-3)
    assert y[4900] == pytest.approx(0.5**0.5, abs=2e-3)


def test_synthesiser_hops_carry_leakage_with_them():
    fs, n = 8e6, 8000
    rng = np.random.default_rng(0)
    iq = smooth(np.exp(1j * np.cumsum(np.repeat(rng.choice([-1, 1], n // 8), 8)) * 0.1), 0.4)
    hopped = BurstWaveform(((0, iq, 2e6), (10_000, iq, -1e6)), fs)
    base, bursts = split_hops(hopped)
    locked = Synthesizer(inband_dbc_hz=-300, vco_1mhz_dbc_hz=-300, floor_dbc_hz=-300, lock_lead_s=1e-4)
    y = FingerprintedWaveform(base, clean(synth=locked), bursts=bursts).read(0, 18_000)
    np.testing.assert_allclose(y[100:7900], hopped.read(0, 18_000)[100:7900], atol=2e-3)
    np.testing.assert_allclose(y[10_100:17_900], hopped.read(0, 18_000)[10_100:17_900], atol=2e-3)
    leaky = clean(synth=locked, iq=IqModulator(corner_hz=1e9, leak_dbc=-20.0))
    silent = ArrayWaveform(np.zeros(1), fs)
    y = FingerprintedWaveform(silent, leaky, bursts=bursts).read(0, 18_000)
    assert abs(amp_at(y[1000:7000], 2e6, fs)) == pytest.approx(0.1, rel=0.02)
    assert abs(amp_at(y[1000:7000], 0.0, fs)) < 1e-3


def test_exported_clock_moves_carrier_and_symbol_rate_together():
    twin = clean(osc=Oscillator("ideal", initial_ppm=8.0, a1_ppm_per_k=0.2, a3_ppm_per_k3=1.05e-4), carrier_hz=2.4e9).at(temperature_c=45.0)
    ppm = 8.0 + 0.2 * 20 + 1.05e-4 * 8000
    clock = twin.clock(temperature_rate_k_per_s=0.5)
    assert clock.ffo == pytest.approx(ppm * 1e-6, rel=1e-12)
    d = 1e-3
    numeric = (twin.osc.ffo(45 + d) - twin.osc.ffo(45 - d)) / (2 * d) * 0.5
    assert clock.drift_per_s == pytest.approx(numeric, rel=1e-3)
    # Ageing: A ln(1 + B t) ppm, and the exported drift is its slope per second.
    aged = clean(osc=Oscillator("ideal", ageing_ppm=2.0, ageing_per_day=0.05)).at(age_days=20.0)
    assert aged.clock().ffo == pytest.approx(2e-6 * np.log(2.0), rel=1e-12)
    slope = (aged.osc.ffo(age_days=20.01) - aged.osc.ffo(age_days=19.99)) / (0.02 * 86_400)
    assert aged.clock().drift_per_s == pytest.approx(slope, rel=1e-4, abs=0.0)
    fs, f_bb = 4e6, 1e6
    t = np.linspace(-1e-3, 0.2, 9)
    y = render_path(
        FingerprintedWaveform(Tones(fs, (f_bb, 1.0)), twin), PathTrack("los", "p", t, np.full(9, 1e-6), np.ones(9, complex)),
        tx_carrier_hz=2.4e9, rx_center_hz=2.4e9, rx_rate_hz=fs, start_index=1000, num_samples=40_000, tx_clock=twin.clock(),
    )[0]
    f = np.polyfit(np.arange(y.size) / fs, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi)
    assert f == pytest.approx(f_bb + (2.4e9 + f_bb) * ppm * 1e-6, abs=1.0)


def test_rendered_level_and_turn_on_time_match_the_link():
    """Through the world renderer: RSSI is tx_power * gain^2 for an always-on carrier, and a burst arrives after its delay."""
    fs, delay, power, gain = 8e6, 12.3e-6, 5.0, 1e-3
    t = np.linspace(-1e-3, 0.05, 9)
    track = PathTrack("los", "p", t, np.full(9, delay), np.full(9, gain, complex))
    link = {"tx_carrier_hz": 6e8, "rx_center_hz": 6e8, "rx_rate_hz": fs, "tx_power_w": power}
    quiet = replace(DEVICE_CLASSES["broadcast"].nominal, synth=clean().synth, iq=IqModulator(corner_hz=1e9))
    carrier = Tones(fs, (0.0, 1.0))
    y = render_path(FingerprintedWaveform(carrier, quiet), track, start_index=1000, num_samples=20_000, **link)[0]
    assert 10 * np.log10(np.mean(np.abs(y) ** 2) / (power * gain**2)) == pytest.approx(0.0, abs=0.02)
    ramped = replace(quiet, pa=clean().pa, ramp=PowerRamp(10e-6, 10e-6))
    y = render_path(FingerprintedWaveform(carrier, ramped, bursts=[(1600, 16_000)]), track, start_index=0, num_samples=4000, **link)[0]
    half = np.interp(0.5 * np.sqrt(power) * gain, np.abs(y[:1780]), np.arange(1780)) / fs
    assert half == pytest.approx(1600 / fs + delay + 5e-6, abs=10e-9)


# ---------------------------------------------------------------- populations


def test_population_is_reproducible_and_classes_differ():
    a, b = sample_population("wifi", 3, 1), sample_population("wifi", 8, 1)
    assert a == b[:3]
    assert len({t.seed for t in b}) == 8
    assert sample_population("wifi", 1, 2)[0] != a[0]
    for name, cls in DEVICE_CLASSES.items():
        twins = sample_population(name, 6, 0)
        assert twins[0].device_class == name
        json.dumps(twins[0].to_metadata_dict(), allow_nan=False)
        rises = np.log([t.ramp.rise_s for t in twins])
        others = [abs(np.log(o.nominal.ramp.rise_s) - np.log(cls.nominal.ramp.rise_s)) for n, o in DEVICE_CLASSES.items() if n != name]
        assert np.std(rises) < 0.25
        assert np.median(others) > 3 * np.std(rises)
        assert np.isfinite(FingerprintedWaveform(ArrayWaveform(np.ones(100), 4 * cls.nominal.iq.corner_hz), twins[0]).read(0, 50)).all()


def test_slow_variation_is_small_reproducible_and_bounded_by_device_spread():
    twins = sample_population("wifi", 40, 3)
    day = [t.at(temperature_c=35.0, age_days=10, session=1) for t in twins]
    assert day[0] == twins[0].at(temperature_c=35.0, age_days=10, session=1)
    assert day[0] != twins[0].at(temperature_c=35.0, age_days=10, session=2)
    within = np.std([d.iq.phase_deg - t.iq.phase_deg for d, t in zip(day, twins)])
    assert 0.02 < within < 0.5 * np.std([t.iq.phase_deg for t in twins])
    hot, cold = (twins[0].at(temperature_c=t).pa.p1db_db + twins[0].at(temperature_c=t).pa.ibo_db for t in (85.0, -20.0))
    assert hot < cold - 0.5  # saturated power falls with temperature: less headroom above the same drive
    with pytest.raises(ValueError, match="reference device"):
        day[0].at(temperature_c=0.0)


def _features(y, x, fs, rise_window):
    """Explicit features of one capture with known data: CFO, widely-linear image, leakage, cubic term, turn-on shape."""
    n = 512
    prods = [np.vdot(x[s : s + n], y[s : s + n]) for s in range(1024, x.size - n, n)]
    cfo = np.angle(np.sum(np.array(prods[1:]) * np.conj(prods[:-1]))) * fs / (2 * np.pi * n)
    y = y * np.exp(-2j * np.pi * cfo * np.arange(y.size) / fs)
    s = np.arange(1024, x.size - 64)
    cols = [x[s - d] for d in range(-3, 6)]
    main = len(cols)
    cols += [np.conj(x[s]), np.ones(s.size), x[s] * np.abs(x[s]) ** 2]
    w = np.linalg.lstsq(np.stack(cols, 1), y[s], rcond=None)[0]
    h = w[:main]
    g = h[np.argmax(np.abs(h))]
    image, leak, cubic = w[main] / np.conj(g), w[main + 1] / abs(g), w[main + 2] / g
    edge = np.abs(y[:rise_window]) ** 2 / np.mean(np.abs(y[1024:]) ** 2)
    lateness = np.mean(edge)
    return np.array([cfo / 1e3, image.real * 1e2, image.imag * 1e2, 20 * np.log10(abs(leak)), cubic.real * 1e2, cubic.imag * 1e2, lateness * 10])


def _classify(train, test):
    """Nearest class mean under the pooled within-class covariance (LDA)."""
    means = train.mean(1)
    resid = (train - means[:, None]).reshape(-1, train.shape[-1])
    inv = np.linalg.inv(resid.T @ resid / len(resid) + 1e-9 * np.eye(train.shape[-1]))
    d = test[:, :, None] - means[None, None]
    return np.argmin(np.einsum("...i,ij,...j", d, inv, d), -1)


def _identification_accuracy(seed, n_dev=10, n_cap=6):
    """Accuracy of :func:`_classify` for one drawn population, by test condition."""
    fs, n = 80e6, 6000
    twins = sample_population("wifi", n_dev, seed)
    rng = np.random.default_rng(seed + 1000)
    x = ofdm(24)[0][:n]
    source = ArrayWaveform(x, fs)
    # Receivers: own oscillator (ppm), gain/phase imbalance and DC offset.
    receivers = [(0.3, 0.004 + 0.003j, 0.002), (-6.0, -0.03 + 0.025j, 0.012j)]

    def capture(twin, rx, echoes=(0.2, 0.1, 0.05)):
        y = FingerprintedWaveform(source, twin, bursts=[(0, n)], oversample=2).read(0, n).astype(complex)
        taps = np.array([1.0, *(rng.normal(size=2) @ np.array([1, 1j]) * a for a in echoes)])
        y = np.convolve(y, taps)[:n] * np.exp(2j * np.pi * rng.uniform())
        ppm, image, dc = receivers[rx]
        y *= np.exp(2j * np.pi * twin.carrier_hz * (twin.clock().ffo - ppm * 1e-6) * np.arange(n) / fs)
        y = y + image * np.conj(y) + dc
        y += rng.normal(size=(n, 2)) @ np.array([1, 1j]) * 10 ** (-28 / 20) / np.sqrt(2)
        return _features(y, x, fs, 64)

    def campaign(day, temps, rx, **kw):
        return np.array([[capture(t.at(temperature_c=rng.uniform(*temps), age_days=day, session=day * 100 + c), rx, **kw) for c in range(n_cap)] for t in twins])

    truth = np.arange(n_dev)[:, None]
    train, later, other = campaign(1, (22, 28), 0), campaign(8, (15, 40), 0), campaign(8, (15, 40), 1)
    again, echoed = campaign(2, (22, 28), 0), campaign(2, (22, 28), 0, echoes=(0.6, 0.4, 0.3))
    by_rx = np.stack([train.reshape(-1, 7), other.reshape(-1, 7)])
    return {
        "same_rx": np.mean(_classify(train, later) == truth),
        "other_rx": np.mean(_classify(train, other) == truth),
        "analogue": np.mean(_classify(train[..., 1:], again[..., 1:]) == truth),
        "echoed": np.mean(_classify(train[..., 1:], echoed[..., 1:]) == truth),
        "receiver": np.mean(_classify(by_rx[:, ::2], by_rx[:, 1::2]) == np.arange(2)[:, None]),
    }


def test_devices_are_separable_but_receiver_and_channel_confound(monkeypatch):
    """Fingerprints beat chance across days, are not perfect, and lose to a new receiver or stronger echoes.

    Averages over three populations; limits leave about two standard errors to the means of twelve (0.71, 0.04, 0.40, 0.21, 0.74).
    """
    monkeypatch.setattr(ht, "_BLOCK", 6000)  # one capture per block; test_blocks_join_without_seams shows the length does not matter
    runs = [_identification_accuracy(seed) for seed in range(3)]
    acc = {k: np.mean([r[k] for r in runs]) for k in runs[0]}
    assert 0.55 < acc["same_rx"] < 0.95  # chance is 0.1
    assert acc["other_rx"] < 0.25
    assert acc["echoed"] < acc["analogue"] - 0.08
    assert acc["receiver"] > 0.58  # chance is 0.5: "transmitter" features also carry the receiver


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "make",
    [
        lambda: Dac(bits=1),
        lambda: IqModulator(corner_hz=0.0),
        lambda: Synthesizer(damping=1.0),
        lambda: PowerAmplifier(terms=((2, 0, 0, 1.0),)),
        lambda: PowerAmplifier(model="tube"),
        lambda: OutputNetwork(reflection=1.0),
        lambda: PowerRamp(ring_hz=0.0),
        lambda: HardwareTwin(" "),
        lambda: sample_population("wifi", 0, 0),
        lambda: FingerprintedWaveform(Tones(1e6, (0, 1)), clean(), oversample=3),
        lambda: FingerprintedWaveform(Tones(1e6, (0, 1)), clean(), harmonic=4),
        lambda: FingerprintedWaveform(Tones(1e6, (0, 1)), clean(), bursts=[(0, 10), (5, 20)]),
        lambda: FingerprintedWaveform(Tones(1e6, (0, 1)), clean(), bursts=[(0, 10, 6e5)]),
        lambda: FingerprintedWaveform(Tones(1e6, (0, 1)), clean(), bursts=[(0, 10, 3e5)], harmonic=2),
        lambda: clean().at(session=0).at(session=1),
        lambda: FingerprintedWaveform(Tones(1e6, (0, 1)), clean(ramp=PowerRamp(1e-3, 1e-3)), bursts=[(0, 100)]),
    ],
)
def test_bad_configuration_raises(make):
    with pytest.raises(ValueError):
        make()
