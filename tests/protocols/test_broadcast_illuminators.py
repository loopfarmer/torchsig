"""What a passive radar sees: streaming behaviour, occupied bandwidth, envelope statistics and ambiguity-function artefacts."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
from scipy import fft as sp_fft
from scipy.optimize import brentq
from scipy.stats import ncx2

from torchsig.protocols import broadcast as bc
from torchsig.protocols.broadcast import drm
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, WaveformSource
from torchsig.world.renderer import render_path

SOURCES = {
    "dvbt": lambda: bc.DvbtSource(bc.DvbtConfig("8k", "64qam", "2/3", "1/4"), seed=1),
    "atsc1": lambda: bc.Atsc1Source(seed=1),
    "atsc3": lambda: bc.Atsc3Source(seed=1),
    "dab": lambda: bc.DabSource(seed=1),
    "isdbt": lambda: bc.IsdbtSource(seed=1),
    "hd_radio": lambda: bc.HdRadioSource(seed=1),
    "drm": lambda: bc.DrmSource(seed=1),
}


@lru_cache(maxsize=1)
def _signal(name: str) -> tuple[np.ndarray, float]:
    src = SOURCES[name]()
    return src.read(0, min(2 * src.frame_len, 1 << 21)), src.sample_rate_hz


def _correlation(iq: np.ndarray, lag: float, doppler: float = 0.0) -> float:
    """Normalised ambiguity function at one delay [samples, may be fractional] and Doppler [cycles/sample].

    Its standard deviation for noise-like signals is about ``1 / sqrt(duration * bandwidth)``, see :func:`_floor`.
    """
    whole = round(lag)
    ahead = iq if whole == lag else sp_fft.ifft(sp_fft.fft(iq) * np.exp(2j * np.pi * sp_fft.fftfreq(iq.size) * (lag - whole)))
    x = ahead[whole:] * np.conj(iq[: iq.size - whole])
    return float(np.abs(np.mean(x * np.exp(-2j * np.pi * doppler * np.arange(x.size)))) / np.mean(np.abs(iq) ** 2))


def _floor(iq: np.ndarray, fs: float, bandwidth_hz: float) -> float:
    """RMS sample correlation of band-limited noise with itself at a lag where the true correlation is zero."""
    return float(np.sqrt(fs / (iq.size * bandwidth_hz)))


@pytest.mark.parametrize("name", SOURCES)
def test_sources_stream_consistently(name: str) -> None:
    src = SOURCES[name]()
    assert isinstance(src, WaveformSource)
    n = src.frame_len
    whole = src.read(n - 700, 1500)
    assert whole.dtype == np.complex64
    fresh = SOURCES[name]()
    late = fresh.read(n + 300, 500)  # out of order, from a new instance
    early = fresh.read(n - 700, 1000)
    assert np.array_equal(np.concatenate([early, late]), whole)
    assert not np.any(src.read(-50, 50))
    assert np.mean(np.abs(src.frame(0)) ** 2) == pytest.approx(1.0, abs=0.02)
    assert np.mean(np.abs(src.frame(0) - src.frame(1)) ** 2) > 0.5  # payload is not repeated


def _raised_cosine_width_99(half_power_hz: float, alpha: float) -> float:
    """99 % power bandwidth of a raised-cosine power spectrum (a flat one for ``alpha = 0``).

    The power above ``(1/2 + alpha*u)*W`` is ``alpha*W/2 * (1/2 - u - cos(pi*u)/pi)``; each tail holds 0.5 %.
    """
    if alpha == 0.0:
        return 0.99 * half_power_hz
    u = brentq(lambda v: alpha / 2 * (0.5 - v - np.cos(np.pi * v) / np.pi) - 0.005, -0.5, 0.5)
    return half_power_hz * (1.0 + 2.0 * alpha * u)


@pytest.mark.parametrize(
    ("name", "half_power_hz", "alpha"),
    [("dvbt", 7.607e6, 0.0), ("atsc1", 5.381e6, 0.1152), ("atsc3", 5.832e6, 0.0), ("dab", 1.536e6, 0.0), ("isdbt", 5.571e6, 0.0)],
)
def test_occupied_bandwidth(name: str, half_power_hz: float, alpha: float) -> None:
    """OFDM spectra are flat; the radiated 8-VSB spectrum is a full raised cosine whose skirts end 6.0 MHz apart."""
    iq, fs = _signal(name)
    psd = np.fft.fftshift(np.abs(np.fft.fft(iq)) ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(iq.size, 1 / fs))
    if name == "atsc1":
        psd[np.abs(f - bc.ATSC1_PILOT_OFFSET_HZ) < 1e3] = 0.0  # pilot
    share = np.cumsum(psd) / psd.sum()
    width = f[np.searchsorted(share, 0.995)] - f[np.searchsorted(share, 0.005)]
    assert width == pytest.approx(_raised_cosine_width_99(half_power_hz, alpha), rel=0.005)


@pytest.mark.parametrize("name", ["dvbt", "atsc3", "dab", "isdbt"])
def test_ofdm_envelope_is_rayleigh(name: str) -> None:
    """P(|x|^2 > 7 dB above the mean) of a complex Gaussian is exp(-10^0.7) = 0.67 %."""
    iq, _ = _signal(name)
    power = np.abs(iq) ** 2
    power = power[power > 0]  # DAB null symbol
    assert np.mean(power > 10**0.7 * power.mean()) == pytest.approx(np.exp(-(10**0.7)), rel=0.12)


def test_drm_envelope_is_rician_around_its_references() -> None:
    """DRM spends 30 % of its power on fixed references with chirp-like phases, which lowers the peaks of the random cells.

    Given the reference waveform ``r(t)`` the rest is Gaussian, so the tail is the mean of a non-central chi-square one.
    """
    src = SOURCES["drm"]()
    power = np.abs(src.read(0, 40 * src.frame_len)) ** 2  # about 3000 independent peaks
    pilots = drm._layout("B", 3).pilots
    spec = np.zeros((len(pilots), 1024), dtype=complex)
    spec[:, np.arange(-103, 104)] = pilots
    r = np.fft.ifft(spec, axis=1) * 1024
    r = np.abs(np.concatenate([r[:, -256:], r], axis=1)) ** 2
    random_power = 206 - np.count_nonzero(pilots) / len(pilots)  # carrier 0 is unused and the other cells have unit power
    threshold = 10**0.7 * (random_power + r.mean())
    expected = np.mean(ncx2.sf(2 * threshold / random_power, 2, 2 * r / random_power))
    assert expected < 0.9 * np.exp(-(10**0.7))
    assert np.mean(power > 10**0.7) == pytest.approx(expected, rel=0.08)


@pytest.mark.parametrize(
    ("name", "useful", "guard", "tone_share"),
    [
        ("dvbt", 8192, 2048, 0.0),
        ("atsc3", 16384, 1024, 0.0),
        ("dab", 2048, 504, 0.0),
        ("isdbt", 8192, 1024, 0.0),
        # Mode B: three phase-continuous frequency references of power 2; 206 cells, of which 206/6 gain references and the 3
        # tones have power 2 instead of 1.
        ("drm", 1024, 256, 3 * 2 / (206 + 206 / 6 + 3)),
    ],
)
def test_guard_interval_peak(name: str, useful: int, guard: int, tone_share: float) -> None:
    """The cyclic prefix correlates over guard/(useful + guard) of the time, at the lag of one useful symbol.

    Carriers that keep their phase from symbol to symbol also correlate during the rest of the time.
    """
    iq, _ = _signal(name)
    prefix = guard / (useful + guard)
    assert _correlation(iq, useful) == pytest.approx(prefix + (1 - prefix) * tone_share, rel=0.08)
    assert _correlation(iq, useful + 40) < 0.1 * prefix + tone_share  # 40 samples are many resolution cells even in 10 kHz


def test_hd_radio_useful_symbol_peak() -> None:
    """The sin/cos edges of the 2160-sample pulse leave only 1/pi of the 112-sample prefix power at lag 2048.

    Consecutive symbols add the 22 reference subcarriers, because their system-control words are mostly zeros, i.e. mostly
    phase-continuous. Of each 32 bits 8 are fixed ones, the block count with its parity adds 2.5 on average and a non-zero
    reference subcarrier identification with its parity 2 (table 11-1).
    """
    src = bc.HdRadioSource(bc.HdRadioConfig(analog=False), seed=1)
    iq = src.read(0, 2 * src.frame_len)
    carrier = np.concatenate([np.arange(-546, -355, 19), np.arange(356, 547, 19)])
    zero_id = np.concatenate([np.arange(11) % 4 == 2, np.isin(np.arange(50, 61), (50, 55, 59))])
    mean_sign = 1 - 2 * np.where(zero_id, 10.5, 12.5) / 32
    overlap = (2048 - 2 * 112 * (1 - 2 / np.pi)) / 2048  # of a pulse with the next one shifted by 112 samples
    references = overlap * np.sum(mean_sign * np.exp(-2j * np.pi * carrier * 112 / 2048)) / 382
    expected = abs(112 / (np.pi * 2048) + references)
    floor = _floor(iq, src.sample_rate_hz, 382 * 363.4)
    assert 8 * floor > expected > 6 * floor
    assert _correlation(iq, 2048) == pytest.approx(expected, abs=3 * floor)


def test_dvbt_pilot_peaks() -> None:
    """Scattered pilots repeat every 12 carriers and step 3 carriers per symbol, so ambiguities sit at multiples of Tu/12.

    All carriers at equal power would cancel at these delays, hence only the boost of 16/9 - 1 counts. At Tu/3 every pilot
    (all on multiples of 3) is in phase. At Tu/12 the four scattered phases give a quarter turn per symbol, which moves the
    peak to a Doppler of a quarter of the symbol rate; there the 177 continual pilots, spread evenly over the four phases,
    cancel except where a scattered pilot takes their place.
    """
    iq, fs = _signal("dvbt")
    tu, ts = 8192, 10240
    scattered, continual = 6817 / 12, 177
    pilots = scattered + continual * 3 / 4  # a quarter of the continual pilots coincide with scattered ones
    total = 6817 + pilots * 7 / 9
    noise = _floor(iq, fs, 7.607e6)
    third = pilots * 7 / 9 / total * (1 - tu / 3 / ts)
    assert _correlation(iq, tu / 3) == pytest.approx(third, abs=4 * noise)
    assert _correlation(iq, tu / 3 + 40) < 4 * noise
    overlap = 1 - tu / 12 / ts
    twelfth = (scattered - continual / 4) * 7 / 9 / total * overlap * np.sinc(overlap / 4)  # sinc: turn within one symbol
    assert _correlation(iq, tu / 12) < 0.3 * twelfth
    assert _correlation(iq, tu / 12, 1 / (4 * ts)) == pytest.approx(twelfth, abs=4 * noise)
    assert _correlation(iq, tu / 12, -1 / (4 * ts)) < 4 * noise


def test_atsc1_pilot_and_sync_peaks() -> None:
    """Segment sync gives a 77.3 us comb and field sync a 24.2 ms one; the pilot is a constant pedestal in delay."""
    src = SOURCES["atsc1"]()
    iq, fs = src.read(0, 4 * src.frame_len), src.sample_rate_hz
    n = np.arange(iq.size)
    assert _correlation(iq, 1234) == pytest.approx(1.5625 / 22.5625, abs=0.004)  # 1.25^2 against 21 + 1.25^2
    tone = np.exp(2j * np.pi * bc.ATSC1_PILOT_OFFSET_HZ / fs * n)
    data = iq - np.mean(iq * np.conj(tone)) * tone
    noise = _floor(data, fs, fs / 2)
    assert 832 / fs == pytest.approx(77.3e-6, abs=1e-7)
    segment = 4 * 25 / (828 * 21 + 4 * 25)  # four +/-5 sync symbols per 832-symbol segment
    assert _correlation(data, 832) == pytest.approx(segment, abs=4 * noise)
    # From field to field: 313 segment syncs, PN511, two of the three PN63 less the alternating one, mode word and PN63 fill.
    field = (313 * 4 + 511 + 63 + 24 + 92) * 25 / (313 * 832 * 21)
    # The randomiser restarts in every field, so the constant packet headers (3 of 207 bytes) repeat too. Of the three trellis
    # bits only Z1 = X1, worth +/-2 of the level, follows the data directly; the other two depend on the coder state.
    headers = 3 / 207 * 2**2 / 21
    assert _correlation(data, 313 * 832) == pytest.approx(field + headers, abs=4 * noise)
    # The Hilbert pair of real symbols leaves sinc(k/2) at odd offsets k and nothing at even ones.
    assert _correlation(data, 313 * 832 + 6) < 4 * noise


def test_dab_frame_period_peak() -> None:
    """The phase reference and the repeated multiplex description return every 96 ms transmission frame."""
    iq, fs = _signal("dab")
    lag = round(96e-3 * fs)
    assert _correlation(iq, lag) > 5 * _correlation(iq, lag + 11)
    null = np.abs(iq[:2656]) ** 2
    assert null.max() == 0.0


@pytest.mark.parametrize("name", SOURCES)
def test_echo_is_found_at_its_bistatic_delay_and_doppler(name: str) -> None:
    """A 0.1 s dwell in the middle of a transmission compresses to one cell with the full time-bandwidth gain."""
    src = SOURCES[name]()
    fs, start, count, carrier = src.sample_rate_hz, int(0.7 * src.sample_rate_hz), 100 * int(1e-3 * src.sample_rate_hz), 200e6
    speed, lag = -75.0, 37  # bistatic range rate [m/s, closing] and delay [samples] at mid dwell; range walk 0.27 samples at most
    t = np.linspace(0.69, 0.81, 5)
    common = {"tx_carrier_hz": carrier, "rx_center_hz": carrier, "rx_rate_hz": fs, "start_index": start, "num_samples": count}
    direct = render_path(src, PathTrack("los", "direct", t, np.zeros(5), np.ones(5)), **common)[0]
    echo = render_path(src, PathTrack("scatter", "target", t, lag / fs + (t - 0.75) * speed / C_LIGHT_MPS, np.full(5, 1e-2)), **common)[0]
    rng = np.random.default_rng(0)
    noise = 1e-2 * (rng.normal(size=count) + 1j * rng.normal(size=count)) / np.sqrt(2)  # 0 dB before compression
    lags = np.arange(100)
    padded = np.concatenate([np.zeros(lags.size), direct])
    blocks = [np.sum(((echo + noise) * np.conj(padded[lags.size - k :][:count])).reshape(100, -1), axis=1) for k in lags]  # 1 ms each
    caf = np.abs(np.fft.fft(blocks, axis=1)) / (1e-2 * np.sum(np.abs(direct) ** 2))
    found_lag, found_bin = np.unravel_index(np.argmax(caf), caf.shape)
    doppler = np.fft.fftfreq(100, count / 100 / fs)[found_bin]
    assert doppler == pytest.approx(-carrier * speed / C_LIGHT_MPS, abs=5.1)  # 50.0 Hz, bins of 10 Hz
    assert found_lag == lag
    assert caf[found_lag, found_bin] == pytest.approx(1.0, abs=0.06)
