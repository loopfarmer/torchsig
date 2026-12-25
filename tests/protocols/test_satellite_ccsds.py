"""CCSDS channel coding against the tables and worked examples of CCSDS 131.0-B-5 and against independent arithmetic."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from torchsig.protocols.satellite import ccsds
from torchsig.protocols.wifi.phy_11a import convolutional_encode_1_2
from torchsig.world.contracts import WaveformSource


def noisy(x: np.ndarray, sigma: float, *, cfo: float = 0.0, seed: int = 0) -> np.ndarray:
    """Add complex noise of total power ``sigma ** 2`` and a carrier offset in cycles per sample."""
    rng = np.random.default_rng(seed)
    return x * np.exp(2j * np.pi * cfo * np.arange(x.size) + 0.7j) + sigma / math.sqrt(2.0) * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))


# --- convolutional code ------------------------------------------------------------------------------------------------------
def test_encoder_is_the_ieee_802_11_code_with_swapped_and_inverted_outputs() -> None:
    """Both standards use 171/133 octal; CCSDS sends 171 first and inverts 133."""
    bits = np.random.default_rng(1).integers(0, 2, 500, dtype=np.uint8)
    wifi = convolutional_encode_1_2(bits).reshape(-1, 2)
    assert np.array_equal(ccsds.conv_encode(bits).reshape(-1, 2), np.stack([wifi[:, 1], 1 - wifi[:, 0]], axis=1))


@pytest.mark.parametrize(("rate", "free_distance", "ratio"), [("1/2", 10, 2.0), ("2/3", 6, 1.5), ("3/4", 5, 4 / 3), ("5/6", 4, 1.2), ("7/8", 3, 8 / 7)])
def test_free_distance_of_the_punctured_codes(rate: str, free_distance: int, ratio: float) -> None:
    """Known free distances of the punctured K=7 code (Yasuda et al. 1984), by exhaustion over short information words."""
    zero = ccsds.conv_encode(np.zeros(210, dtype=np.uint8), rate=rate)
    assert zero.size == pytest.approx(210 * ratio, abs=1)
    best = 99
    for start in range(7):
        for word in itertools.product((0, 1), repeat=8):
            bits = np.zeros(210, dtype=np.uint8)
            bits[70 + start : 79 + start] = (1, *word)
            best = min(best, int(np.sum(ccsds.conv_encode(bits, rate=rate) != zero)))
    assert best == free_distance


def test_soft_viterbi_reaches_the_union_bound() -> None:
    """The bit weights 36, 211, 1404, 11633 at distances 10, 12, 14, 16 bound the error rate tightly at 3.5 dB."""
    ebn0 = 10**0.35
    bound = sum(w * 0.5 * math.erfc(math.sqrt(d * 0.5 * ebn0)) for d, w in ((10, 36), (12, 211), (14, 1404), (16, 11_633)))
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, 1_500_000, dtype=np.uint8)
    soft = 1.0 - 2.0 * ccsds.conv_encode(bits) + rng.standard_normal(2 * bits.size) / math.sqrt(ebn0)
    ber = float(np.mean(ccsds.viterbi_decode(soft)[:-100] != bits[:-100]))
    assert 0.4 * bound < ber < 1.3 * bound


# --- Reed-Solomon ------------------------------------------------------------------------------------------------------------
def gf_mul(a: int, b: int) -> int:
    """Shift-and-add product in GF(256) with x^8 + x^7 + x^2 + x + 1."""
    out = 0
    while b:
        out ^= a * (b & 1)
        a = a << 1 ^ (0x187 if a & 0x80 else 0)
        b >>= 1
    return out


def gf_pow(a: int, n: int) -> int:
    out = 1
    for _ in range(n):
        out = gf_mul(out, a)
    return out


@pytest.mark.parametrize("e", [8, 16])
def test_reed_solomon_codewords_vanish_at_the_roots_of_the_standard(e: int) -> None:
    """Section 4.3: roots alpha^(11 j), j = 128 - E ... 127 + E."""
    word = ccsds.rs_encode(np.random.default_rng(3).integers(0, 256, 255 - 2 * e, dtype=np.uint8), e=e, dual_basis=False).ravel()
    assert word.size == 255
    for j in range(127 - e, 129 + e):
        root, value = gf_pow(gf_pow(2, 11), j), 0
        for c in word:
            value = gf_mul(value, root) ^ int(c)
        assert (value == 0) == (128 - e <= j <= 127 + e)


def test_dual_basis_matches_annex_f_and_libfec() -> None:
    """Worked example of annex F and the first entries of libfec's published conversion table."""
    _, _, to_dual, from_dual = ccsds._gf()
    assert from_dual[0b10111001] == 0b00101010
    assert to_dual[:16].tobytes().hex() == "007bafd499e2364dfa81552e6318ccb7"
    data = np.random.default_rng(4).integers(0, 256, 223, dtype=np.uint8)
    dual = ccsds.rs_encode(data)
    assert np.array_equal(from_dual[dual], ccsds.rs_encode(from_dual[data], dual_basis=False))


@pytest.mark.parametrize("interleave", [1, 2, 3, 4, 5])
def test_reed_solomon_corrects_16_symbols_per_codeword_and_flags_more(interleave: int) -> None:
    rng = np.random.default_rng(interleave)
    data = rng.integers(0, 256, (3, 223 * interleave), dtype=np.uint8)
    block = ccsds.rs_encode(data, interleave=interleave)
    assert np.array_equal(block[:, : data.shape[1]], data)
    block[0, 100 : 100 + 16 * interleave] ^= 0xA5  # a burst of 16 I symbols hits every codeword 16 times
    block[1, rng.choice(255, 16, replace=False) * interleave] ^= 0x3C
    block[2, np.arange(0, 17 * interleave, interleave)] ^= 0x77
    out, corrected = ccsds.rs_decode(block, interleave=interleave)
    assert np.array_equal(out[:2], data[:2])
    assert corrected[0].tolist() == [16] * interleave
    assert corrected[1].tolist() == [16] + [0] * (interleave - 1)
    assert corrected[2].tolist() == [-1] + [0] * (interleave - 1)


# --- framing -----------------------------------------------------------------------------------------------------------------
def test_randomiser_matches_the_standard_and_has_the_m_sequence_property() -> None:
    seq = ccsds.randomizer_sequence(510)
    assert "".join(map(str, seq[:40])) == "1111111101001000000011101100000010011010"  # section 10.4
    assert np.array_equal(seq[:255], seq[255:])
    chips = 1 - 2 * seq[:255].astype(int)
    assert {int(np.dot(chips, np.roll(chips, k))) for k in range(1, 255)} == {-1}


def test_sync_marker_crc_and_differential_code() -> None:
    assert ccsds.crc16_ccitt(b"123456789") == 0x29B1
    block = np.random.default_rng(5).integers(0, 256, (4, 1020), dtype=np.uint8)
    stream = ccsds.attach_sync(block)
    assert ccsds.bits_to_bytes(stream[:32]).hex() == "1acffc1d"
    shifted = np.concatenate([np.ones(13, dtype=np.uint8), 1 - stream])  # an inverted, unaligned stream
    assert ccsds.find_sync(shifted, 32 + 8160) == [(13 + 8192 * k, 1) for k in range(4)]
    bits = np.random.default_rng(6).integers(0, 2, 200, dtype=np.uint8)
    level = ccsds.nrzm_encode(bits)
    assert np.array_equal(np.diff(level.astype(int)) != 0, bits[1:] == 1)  # NRZ-M changes level for a one
    assert np.array_equal(ccsds.nrzm_decode(1 - level)[1:], bits[1:])


def test_space_packets_survive_segmentation_and_a_lost_frame() -> None:
    rng = np.random.default_rng(7)
    packets = [ccsds.SpacePacket(100 + i % 3, i, rng.bytes(int(rng.integers(1, 3000))), 3) for i in range(12)]
    raw = packets[0].to_bytes()
    assert int.from_bytes(raw[4:6], "big") + 7 == len(raw)  # CCSDS 133.0: length field is octets of the data field minus one
    frames = ccsds.aos_frames(packets, spacecraft_id=0x2A, vcid=5)
    head = int.from_bytes(frames[0, :2].tobytes(), "big")
    assert (head >> 14, head >> 6 & 255, head & 63) == (1, 0x2A, 5)  # AOS version number is binary 01
    assert ccsds.aos_packets(frames, 5) == packets
    assert ccsds.aos_packets(frames, 6) == []
    left = ccsds.aos_packets(np.delete(frames, 6, axis=0), 5)
    assert 6 <= len(left) < 12
    assert all(p in packets for p in left)


# --- modem -------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("bits_per_symbol", "offset_q", "nrzm", "rate"), [(1, False, True, "1/2"), (2, False, False, "1/2"), (2, True, True, "1/2"), (2, False, False, "3/4"), (2, True, False, None)])
def test_concatenated_link_under_offset_drift_and_noise(bits_per_symbol: int, offset_q: bool, nrzm: bool, rate: str | None) -> None:
    frames = np.random.default_rng(8).integers(0, 256, (3, 892), dtype=np.uint8)
    fs, rs = 190e3, 72e3
    symbols = ccsds.encode_concatenated(frames, bits_per_symbol=bits_per_symbol, interleave=4, rate=rate, nrzm=nrzm)
    src = ccsds.PSKStreamSource(symbols, rs, fs, 0.5, offset_q=offset_q)
    assert isinstance(src, WaveformSource)
    iq = src.read(-1000, int(1.6 * symbols.size * fs / rs))
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, abs=0.02)
    assert np.array_equal(src.read(500, 100), iq[1500:1600])
    rx = noisy(iq, 0.35, cfo=1234.5 / fs)
    soft = ccsds.receive_psk(rx, fs, rs * (1 + 2e-5), bits_per_symbol=bits_per_symbol, rolloff=0.5, offset_q=offset_q, max_cfo_hz=3000.0)
    got = ccsds.decode_concatenated(soft, bits_per_symbol=bits_per_symbol, block_bytes=1020, interleave=4, rate=rate, nrzm=nrzm)
    assert len(got.good) == len(got.frames) >= 3
    assert {g.tobytes() for g in got.good} == {f.tobytes() for f in frames}


def test_pulse_has_no_intersymbol_interference() -> None:
    """Nyquist: the matched-filter output at the symbol instants equals the symbols."""
    symbols = np.exp(0.5j * np.pi * (np.random.default_rng(9).integers(0, 4, 400) + 0.5))
    iq = ccsds.PSKStreamSource(symbols, 1e4, 8e4, 0.35).read(0, 3200).astype(complex)
    pulse = ccsds.PSKStreamSource(np.ones(1), 1e4, 8e4, 0.35, repeat=False).read(-96, 193).real / 8.0
    matched = np.fft.ifft(np.fft.fft(iq) * np.fft.fft(np.roll(np.pad(pulse, (0, 3200 - pulse.size)), -96)))
    assert np.max(np.abs(matched[::8] - symbols)) < 0.02


@pytest.mark.parametrize("offset_q", [False, True])
def test_stream_is_periodic_at_any_scene_time(offset_q: bool) -> None:
    """``start * numerator`` passes 64 bits after minutes at a fractional rate; the block must still repeat exactly."""
    symbols = np.exp(0.5j * np.pi * (np.random.default_rng(3).integers(0, 4, 500) + 0.5))
    src = ccsds.PSKStreamSource(symbols, 2_333_000.0, 4_200_000.001, 0.5, offset_q=offset_q)
    period = 4_200_000_001  # samples in 1000 s, which hold a whole number of 500-symbol blocks
    for turns in (-20, 3, 400):
        assert np.allclose(src.read(turns * period + 17, 3000), src.read(17, 3000), atol=1e-5)


@pytest.mark.parametrize("step", [Fraction(43_867_125_631, 997_000_001_000), Fraction(-437_500_000, 29_999_999_997)])
def test_tone_phase_is_exact_where_the_product_exceeds_64_bits(step: Fraction) -> None:
    """Rates that the Starlink comb and the outer Iridium channels can ask for, against unbounded integers."""
    for start in (-(10**12), 29_999_990_000, 996_999_990_000):
        assert ccsds._tone_cycles(step, start, 9).tolist() == [(start + i) * step.numerator % step.denominator for i in range(9)]


def test_frame_sync_prefers_the_exact_marker_to_a_chance_near_match() -> None:
    """A capture starting inside a frame shows about 1 % of the time a pattern within three bits of the marker first."""
    frame = 32 + 800
    bits = np.random.default_rng(4).integers(0, 2, 500 + 3 * frame, dtype=np.uint8)
    marker = ccsds.bytes_to_bits(ccsds.ASM.to_bytes(4, "big"))
    for k in range(3):
        bits[500 + k * frame :][:32] = marker
    bits[200:232] = marker
    bits[[203, 210, 229]] ^= 1
    assert ccsds.find_sync(bits, frame) == [(500 + k * frame, 0) for k in range(3)]


def test_invalid_input_is_rejected() -> None:
    bad = [
        lambda: ccsds.conv_encode(np.zeros(8, dtype=np.uint8), rate="4/5"),
        lambda: ccsds.viterbi_decode(np.array([1.0, np.nan])),
        lambda: ccsds.viterbi_decode(np.ones(3)),
        lambda: ccsds.rs_encode(bytes(224)),
        lambda: ccsds.rs_encode(bytes(10), e=4),
        lambda: ccsds.SpacePacket(5000, 0, b"x", 3).to_bytes(),
        lambda: ccsds.aos_frames([], spacecraft_id=300, vcid=0),
        lambda: ccsds.PSKStreamSource(np.ones(4), 1e3, 1e3, 0.5),
        lambda: ccsds.receive_psk(np.ones(10), 2e3, 1e3, bits_per_symbol=1, rolloff=0.5),
    ]
    for call in bad:
        with pytest.raises(ValueError):
            call()
