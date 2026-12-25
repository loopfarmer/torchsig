"""Weather-satellite downlinks: published words and tables, an outside JPEG decoder, and image recovery through the modem."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from scipy.signal import hilbert
from scipy.special import j0

from torchsig.protocols.satellite import apt, hrit, hrpt, lrpt
from torchsig.world.contracts import WaveformSource


def impair(iq: np.ndarray, fs: float, cfo_hz: float, sigma: float) -> np.ndarray:
    """Carrier offset and complex noise of total power ``sigma ** 2``."""
    rng = np.random.default_rng(0)
    n = np.arange(iq.size)
    return iq * np.exp(2j * np.pi * cfo_hz / fs * n) + sigma / np.sqrt(2.0) * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(float) - b.astype(float)) ** 2)))


def check_source(src: WaveformSource, start: int, whole: np.ndarray) -> None:
    """Protocol, unit power and independence of chunking."""
    assert isinstance(src, WaveformSource)
    assert whole.dtype == np.complex64
    assert np.mean(np.abs(whole) ** 2) == pytest.approx(1.0, abs=0.03)
    assert np.array_equal(np.concatenate([src.read(start, 777), src.read(start + 777, 1500)]), whole[:2277])


# --- APT ---------------------------------------------------------------------------------------------------------------------
def test_apt_line_layout_and_subcarrier() -> None:
    """KLM guide section 4.2: 2 lines/s of 2080 words, sync A 7 cycles at 1040 Hz, sync B 7 pulses at 832 pulses/s."""
    lines = apt.apt_lines(np.full((8, 909), 255, np.uint8), np.zeros((8, 909), np.uint8))
    assert lines.shape == (8, 2080)
    assert apt.APT_WORD_RATE_HZ / lines.shape[1] == 2.0
    for start, rate_hz in ((0, 1040.0), (1040, 832.0)):
        sync = lines[0, start : start + 39] > 128
        rises = np.flatnonzero(np.diff(sync.astype(int)) == 1)
        assert rises.size == 7
        assert np.ptp(rises) / 6 == apt.APT_WORD_RATE_HZ / rate_hz
    fs = 96e3
    iq = apt.APTSource(lines, fs).read(0, int(fs))
    audio = np.angle(iq[1:] * np.conj(iq[:-1])) * fs / (2.0 * np.pi)
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    assert np.argmax(spectrum) * fs / audio.size == pytest.approx(2400.0, abs=1.0)
    envelope = np.abs(hilbert(audio))
    white, black = (np.median(envelope[int(fs * a / 4160) : int(fs * b / 4160)]) for a, b in ((300, 800), (1340, 1840)))
    assert white == pytest.approx(17e3, rel=0.02)
    assert (white - black) / (white + black) == pytest.approx(0.87, abs=0.02)  # modulation index of section 4.2.2


def test_apt_image_recovery() -> None:
    a, b = apt.synthetic_scene(16, 909, 1), apt.synthetic_scene(16, 909, 2)
    fs = 96e3
    src = apt.APTSource(apt.apt_lines(a, b), fs)
    iq = src.read(-5000, int(9 * fs))
    check_source(src, -5000, iq)
    pic = apt.decode_apt(impair(iq, fs, 2000.0, 0.14), fs * (1 + 3e-5))
    assert len(pic.words) >= 16
    first = int(np.argmin([rms(pic.image_a[0], row) for row in a]))
    rows = (first + np.arange(len(pic.words))) % 16
    assert rms(pic.image_a, a[rows]) < 4.0
    assert rms(pic.image_b, b[rows]) < 4.0
    assert np.diff(pic.line_start_s) == pytest.approx(0.5, abs=2e-4)


# --- LRPT --------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("quality", [25, 60, 95])
def test_lrpt_segments_decode_in_an_outside_jpeg_decoder(quality: int) -> None:
    """Wrapped in the headers of a Pillow file, the coded strip opens in libjpeg and gives the same picture as our decoder."""
    strip = apt.synthetic_scene(8, 112, 5)
    buf = io.BytesIO()
    Image.fromarray(strip).save(buf, "JPEG", quality=quality)
    reference = Image.open(io.BytesIO(buf.getvalue()))
    assert np.array_equal(np.array(reference.quantization[0]).reshape(8, 8), lrpt.jpeg_quantisation(quality))
    raw = buf.getvalue()
    scan = raw.index(b"\xff\xda")
    header = raw[: scan + 2 + int.from_bytes(raw[scan + 2 : scan + 4], "big")]
    coded = lrpt.jpeg_encode_blocks(strip, quality)
    outside = np.array(Image.open(io.BytesIO(header + coded.replace(b"\xff", b"\xff\x00") + b"\xff\xd9")))
    ours = lrpt.jpeg_decode_blocks(coded, 14, quality)
    assert np.max(np.abs(outside.astype(int) - ours.astype(int))) <= 1
    assert rms(outside, strip) <= rms(np.array(reference), strip) + 0.1


@pytest.mark.parametrize("variant", ["M2", "M2-x"])
def test_lrpt_image_recovery(variant: str) -> None:
    images = {apid: apt.synthetic_scene(16, 1568, apid) for apid in (64, 65, 68)}
    fs = 150e3
    src, frames = lrpt.lrpt_source(images, sample_rate_hz=fs, variant=variant)
    iq = src.read(1234, int(1.9 * src.symbols.size / lrpt.LRPT_SYMBOL_RATE_HZ * fs))
    check_source(src, 1234, iq)
    got, decoded = lrpt.receive_lrpt(impair(iq, fs, 2900.0, 0.45), fs, variant=variant)
    assert len(decoded.good) == len(decoded.frames)
    assert {g.tobytes() for g in decoded.good} == {f.tobytes() for f in frames}
    for apid, image in images.items():
        assert rms(got[apid][:16], image) < 1.5


def coded_marker_positions(symbols: np.ndarray, word: int, skip: int = 14) -> np.ndarray:
    """Coded bits (I then Q, 1 = negative) at which a published 64-bit coded sync marker or its complement is sent.

    The first ``skip`` bits depend on the data before the marker and are not compared.
    """
    rails = symbols.real if np.allclose(symbols.imag, 0.0) else np.stack([symbols.real, symbols.imag], axis=1).ravel()
    marker = 1 - 2 * np.array([int(b) for b in f"{word:064b}"[skip:]])
    return np.flatnonzero(np.abs(np.correlate(np.where(rails > 0, 1, -1), marker, "valid")) == marker.size)


@pytest.mark.parametrize(("variant", "word"), [("M2", 0xFCA2B63DB00D9794), ("M2-x", 0xFC4EF4FD0CC2DF89)])
def test_lrpt_carries_the_coded_marker_open_receivers_search_for(variant: str, word: int) -> None:
    """SatDump's correlator words, i.e. generators 171/133 without the CCSDS inversion of the second one."""
    src, _ = lrpt.lrpt_source({64: apt.synthetic_scene(16, 1568, 1)}, sample_rate_hz=150e3, variant=variant)
    assert np.array_equal(coded_marker_positions(src.symbols, word), np.arange(0, 2 * src.symbols.size, 2 * 8192) + 14)


# --- HRPT --------------------------------------------------------------------------------------------------------------------
def test_hrpt_fixed_words_match_the_klm_guide() -> None:
    """Table 4.1.3.2-1, NOAA-N and -N': sync words, spare words 624-628 and 748-750, auxiliary sync words."""
    earth = np.arange(3 * 2048 * 5).reshape(3, 2048, 5) % 1024
    f = hrpt.hrpt_frames(earth)
    published = {1: "1010000100", 2: "0101101111", 3: "1101011100", 4: "0110011101", 5: "1000001111", 6: "0010010101", 624: "0100001001", 625: "0111101110", 626: "1110101010", 627: "0011101110"}
    published |= {628: "0010110000", 748: "1011011101", 749: "0001001110", 750: "1111001001", 10_991: "1111100010", 10_992: "1111110011", 10_993: "0110110101", 10_994: "1010111101", 11_089: "0111110000"}
    assert f.shape == (3, 11_090)
    for word, bits in published.items():
        assert {format(w, "010b") for w in f[:, word - 1]} == {bits}, word
    assert 6 * f.shape[1] * 10 == hrpt.HRPT_BIT_RATE_HZ  # six lines per second
    assert np.array_equal(f[:, 750:10_990].reshape(3, 2048, 5), earth)
    # channel-3 flag, word 7 bit 10: 1 = 3B on NOAA-N, -N' but 1 = 3A on NOAA-15 (address 7, table 4.1.3.1-1)
    flags = {(a, b): int(hrpt.hrpt_frames(earth[:1], spacecraft_address=a, channel_3b=b)[0, 6]) & 1 for a in (7, 15) for b in (False, True)}
    assert flags == {(7, False): 1, (7, True): 0, (15, False): 0, (15, True): 1}


def test_hrpt_carrier_and_frame_recovery() -> None:
    rng = np.random.default_rng(1)
    earth = np.stack([apt.synthetic_scene(3, 2048, i).astype(int) * 4 + i for i in range(5)], axis=-1)
    frames = hrpt.hrpt_frames(earth, ms_of_day=12_345_678, day_of_year=200, instrument_data=rng.integers(0, 256, (3, 520), dtype=np.uint8))
    fs = 2.8e6
    src = hrpt.HRPTSource(frames, fs)
    iq = src.read(-100_000, int(0.52 * fs))
    check_source(src, -100_000, iq)
    m = np.radians(67.0)  # residual carrier: cos(m), but J0(m) during the sinusoidal transitions, 1.5 per bit of 0.1 bit each
    assert abs(iq.mean()) == pytest.approx(0.85 * np.cos(m) + 0.15 * j0(m), abs=0.01)
    got = hrpt.receive_hrpt(impair(iq, fs, 31_234.0, 0.5), fs * (1 + 2e-5))
    assert len(got.words) >= 2
    for word, number in zip(got.words, got.minor_frame, strict=True):
        assert np.array_equal(word, frames[number - 1])
    assert np.diff(got.start_s) == pytest.approx(1 / 6, abs=1e-5)
    assert np.array_equal(got.ms_of_day, 12_345_678 + np.rint((got.minor_frame - 1) * 1000 / 6))


@pytest.mark.parametrize(("day", "leap", "after"), [(200, None, 201), (365, False, 1), (365, np.False_, 1), (365, True, 366), (366, None, 1), (366, True, 1)])
def test_hrpt_day_of_year_at_midnight(day: int, leap: bool | None, after: int) -> None:
    frames = hrpt.hrpt_frames(np.zeros((3, 2048, 5), dtype=int), day_of_year=day, ms_of_day=86_399_900, leap_year=leap)
    assert (frames[:, 8] >> 1).tolist() == [day, after, after]


def test_hrpt_day_after_365_is_not_guessed() -> None:
    dark = np.zeros((3, 2048, 5), dtype=int)
    with pytest.raises(ValueError, match="leap_year"):
        hrpt.hrpt_frames(dark, day_of_year=365, ms_of_day=86_399_900)
    with pytest.raises(ValueError, match="leap year"):
        hrpt.hrpt_frames(dark, day_of_year=366, leap_year=False)
    assert set(hrpt.hrpt_frames(dark, day_of_year=365, ms_of_day=86_399_000)[:, 8] >> 1) == {365}  # midnight not reached


def test_hrpt_is_periodic_for_any_sample_rate_and_scene_time() -> None:
    """5000 s in, at a rate whose exact ratio needs more than 64 bits, the signal still repeats every three frames."""
    frames = hrpt.hrpt_frames(np.zeros((3, 2048, 5), dtype=int))
    src = hrpt.HRPTSource(frames, 2_800_000.001)
    period = 2_800_000_001  # samples in 1000 s, i.e. in 6000 minor frames
    assert np.allclose(src.read(5 * period + 100, 2000), src.read(100, 2000), atol=1e-5)


def test_ahrpt_recovery() -> None:
    earth = np.stack([apt.synthetic_scene(2, 2048, i).astype(int) * 4 + i for i in range(5)], axis=-1)
    packets = hrpt.ahrpt_packets(earth)
    assert len(packets[0].to_bytes()) == 12_966
    fs = 4.2e6
    src, frames = hrpt.ahrpt_source(packets, sample_rate_hz=fs)
    iq = src.read(777, int(2.2 * len(frames) * 8192 / 1.5 / hrpt.AHRPT_SYMBOL_RATE_HZ * fs))
    check_source(src, 777, iq)
    got, decoded = hrpt.receive_ahrpt(impair(iq, fs, 40e3, 0.35), fs)
    assert len(decoded.good) == len(decoded.frames) > 0
    assert {g.tobytes() for g in decoded.good} <= {f.tobytes() for f in frames}
    lines = hrpt.ahrpt_images(got)
    assert len(lines) >= 2
    assert all(any(np.array_equal(line, e) for e in earth) for line in lines)


# --- HRIT --------------------------------------------------------------------------------------------------------------------
def test_hrit_carries_the_coded_marker_open_receivers_search_for() -> None:
    """HRIT sync words DAFEF4FD0CC2DF89 and, as its complement beyond the state-dependent bits, 03B10B02F33D2076 (goestools)."""
    src, _ = hrit.hrit_source({1: [hrit.lrit_image_file(apt.synthetic_scene(96, 200, 3), "A.lrit")]}, sample_rate_hz=1.6e6)
    assert np.array_equal(coded_marker_positions(src.symbols, 0xDAFEF4FD0CC2DF89), np.arange(0, src.symbols.size, 2 * 8192) + 14)


def test_hrit_files_recovered() -> None:
    image = apt.synthetic_scene(96, 200, 3)
    files = {1: [hrit.lrit_image_file(image, "A.lrit")], 20: [hrit.lrit_text_file("SEVERE WEATHER\n" * 40, "b.txt")]}
    raw = files[1][0].to_bytes()
    assert raw[:4] == b"\x00\x00\x10\x00"  # CGMS LRIT/HRIT global specification: header type 0, length 16, file type 0 = image
    assert int.from_bytes(raw[8:16], "big") == 8 * image.size
    fs = 1.6e6
    src, frames = hrit.hrit_source(files, sample_rate_hz=fs)
    iq = src.read(5000, int(2.2 * src.symbols.size / hrit.HRIT_SYMBOL_RATE_HZ * fs))
    check_source(src, 5000, iq)
    got, decoded = hrit.receive_hrit(impair(iq, fs, -7e3, 0.78), fs)
    assert len(decoded.good) == len(decoded.frames) >= len(frames)
    by_name = {g.name: g for g in got}
    assert np.array_equal(by_name["A.lrit"].image, image)
    assert by_name["b.txt"].data.startswith(b"SEVERE WEATHER\n")


def test_invalid_input_is_rejected() -> None:
    line = np.zeros((8, 909), np.uint8)
    bad = [
        lambda: apt.apt_lines(line, line[:, :900]),
        lambda: apt.APTSource(np.zeros((4, 100)), 96e3),
        lambda: apt.APTSource(apt.apt_lines(line, line), 20e3),
        lambda: apt.decode_apt(np.ones(1000), 96e3),
        lambda: lrpt.lrpt_packets({64: np.zeros((8, 100), np.uint8)}),
        lambda: lrpt.lrpt_source({64: np.zeros((8, 1568), np.uint8)}, sample_rate_hz=150e3, variant="M9"),
        lambda: hrpt.hrpt_frames(np.full((3, 2048, 5), 1024)),
        lambda: hrpt.HRPTSource(np.zeros((1, 11_090), np.uint16), 1e6),
        lambda: hrit.lrit_image_file(np.zeros(5, np.uint8), "x"),
        lambda: hrit.LRITFile.from_bytes(b"\x01" * 40),
    ]
    for call in bad:
        with pytest.raises(ValueError):
            call()
