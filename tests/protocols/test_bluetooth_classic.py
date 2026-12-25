
"""Bluetooth BR/EDR baseband against the Core Specification 5.4 Vol 2 Part G sample data."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.bluetooth import classic
from torchsig.protocols.bluetooth.classic import BrPacket, br_symbols, hop_channel, modulate_br, receive_br, sync_word
from torchsig.protocols.uwb.fec import bits_to_bytes, bytes_to_bits
from torchsig.utils.dsp import srrc_taps


def _bits(text: str) -> np.ndarray:
    return np.array([int(c) for c in text if c in "01"], dtype=np.uint8)


def test_hop_sequence_sample_data():
    """Basic and adapted connection sequences for two addresses."""
    clocks = range(0x10, 0x10 + 64, 2)
    basic = "55 26 19 20 23 22 53 40 57 42 21 36 25 38 27 63 31 65 74 59 78 61 29 00 33 02 76 75 01 77 35 71"
    assert [hop_channel(0x2A96EF25, c) for c in clocks] == [int(v) for v in basic.split()]
    adapted = "55 55 50 50 23 23 53 53 57 57 52 52 25 25 27 27 31 31 74 74 78 78 29 29 33 33 76 76 32 32 35 35"
    assert [hop_channel(0x2A96EF25, c, used_channels=tuple(range(22, 79))) for c in clocks] == [int(v) for v in adapted.split()]
    basic = "20 60 53 62 55 66 06 64 08 68 57 70 59 74 10 72"
    assert [hop_channel(0x6587CBA9, c) for c in list(clocks)[:16]] == [int(v) for v in basic.split()]
    even = "20 20 52 52 54 54 06 06 08 08 56 56 58 58 10 10"
    assert [hop_channel(0x6587CBA9, c, used_channels=tuple(range(0, 79, 2))) for c in list(clocks)[:16]] == [int(v) for v in even.split()]


def test_hop_sequence_visits_channels_evenly():
    counts = np.bincount([hop_channel(0x2A96EF25, 4 * n) for n in range(79 * 400)], minlength=79)
    assert counts.min() > 0.8 * counts.mean()
    assert counts.max() < 1.2 * counts.mean()


@pytest.mark.parametrize(
    ("lap", "word"),
    [(0x000000, "7e7041e34000000d"), (0xFFFFFF, "e758b5227ffffff2"), (0x9E8B33, "475c58cc73345e72"), (0x9E8B34, "28ed3c34cb345e72"), (0x616CEC, "586a491f0dcda18d")],
)
def test_sync_word_sample_data(lap, word):
    assert "".join(map(str, sync_word(lap))) == f"{int(word, 16):064b}"


def test_header_and_payload_sample_data():
    fields = {"lap": 0, "uap": 0x47, "lt_addr": 3, "flow": 0, "arqn": 1, "seqn": 0, "whiten": False}
    dh1 = br_symbols(BrPacket("DH1", bytes([1, 2, 3, 4, 5]), **fields))[0][72:]
    np.testing.assert_array_equal(dh1[:54], _bits("111111000 000000111000 000111000 000111111000000000000000"))
    np.testing.assert_array_equal(dh1[54:], _bits("01110100 10000000 01000000 11000000 00100000 10100000 1110110000110110"))
    dm1 = br_symbols(BrPacket("DM1", bytes([1, 2, 3, 4, 5]), **fields))[0][72 + 54 :]
    expected = (
        "0111010010 11001 0000000100 01011 0000110000 11110 0000100000 00111 1010000011 01100 1011000011 00010 0110000000 10001"
    )
    np.testing.assert_array_equal(dm1, _bits(expected))
    assert bits_to_bytes(classic._crc16(bytes_to_bits(bytes.fromhex("4e010203040506070809")), 0x47)) == bytes.fromhex("6dd2")


@pytest.mark.parametrize(("uap", "info", "hec"), [(0x00, 0x123, 0xE1), (0x47, 0x123, 0x06), (0x00, 0x124, 0x32), (0x47, 0x11F, 0x12)])
def test_hec_sample_data(uap, info, hec):
    bits = np.array([info >> i & 1 for i in range(10)], dtype=np.uint8)
    assert bits_to_bytes(classic._hec(bits, uap)) == bytes([hec])


def test_fec23_corrects_any_single_error():
    rng = np.random.default_rng(0)
    info = rng.integers(0, 2, 10, dtype=np.uint8)
    code = classic._fec23(info)
    for i in range(15):
        damaged = code.copy()
        damaged[i] ^= 1
        np.testing.assert_array_equal(classic._fec23_decode(damaged), info)


# Differential phases in units of pi from the tables of Vol 2 Part A 3.2.1 (pi/4-DQPSK, 8DPSK), first bit sent on the left.
_EDR_PHASES = {
    "2-DH1": {"00": 1 / 4, "01": 3 / 4, "11": -3 / 4, "10": -1 / 4},
    "3-DH1": {"000": 0, "001": 1 / 4, "011": 1 / 2, "010": 3 / 4, "110": 1, "111": -3 / 4, "101": -1 / 2, "100": -1 / 4},
}


@pytest.mark.parametrize(("kind", "type_bits"), [("2-DH1", [0, 0, 1, 0]), ("3-DH1", [0, 0, 0, 1])])
def test_enhanced_rate_signal_against_the_specified_phases(kind, type_bits):
    """Phases read from the waveform 5 us after the 126 us access code and header: sync sequence, then the raw payload bits."""
    packet = BrPacket(kind, bytes([0x5A, 0xC3, 0x0F]), 0x9E8B33, 0x47, whiten=False)
    np.testing.assert_array_equal(br_symbols(packet)[0][72 + 9 : 72 + 21 : 3], type_bits)
    sps = 16
    iq = modulate_br(packet, sps * 1e6)
    z = np.convolve(iq, srrc_taps(sps, 8, 0.4), mode="same")[round((126 + 5 + 0.5) * sps) :: sps]
    steps = np.angle(z[1:] * np.conj(z[:-1])) / np.pi
    np.testing.assert_allclose(steps[:10], np.array([3, -3, 3, -3, 3, -3, -3, 3, 3, 3]) / 4, atol=0.03)
    # Two-octet payload header: LLID 2, FLOW 1, ten-bit length 3.
    payload = "".join(map(str, bytes_to_bits(bytes([2 | 1 << 2 | 3 << 3, 0, 0x5A, 0xC3, 0x0F]))))
    width = len(next(iter(_EDR_PHASES[kind])))
    for i in range(len(payload) // width):
        expected = _EDR_PHASES[kind][payload[width * i : width * (i + 1)]]
        assert abs(np.exp(1j * np.pi * (steps[10 + i] - expected)) - 1) < 0.1


@pytest.mark.parametrize("kind", ["DM1", "DH1", "2-DH1", "3-DH1"])
def test_iq_round_trip(kind):
    rng = np.random.default_rng(7)
    data = rng.bytes({"DM1": 17, "DH1": 27, "2-DH1": 54, "3-DH1": 83}[kind])
    packet = BrPacket(kind, data, 0x9E8B33, 0x47, clock=0x1234)
    fs = 8e6
    iq = modulate_br(packet, fs)
    assert iq.size / fs < 390e-6  # a single-slot packet leaves over 220 us to retune before the next 625 us slot
    x = np.concatenate([np.zeros(501), iq, np.zeros(300)]) * np.exp(2j * np.pi * 35e3 * np.arange(iq.size + 801) / fs)
    x += 0.05 * (rng.normal(size=x.size) + 1j * rng.normal(size=x.size))
    rx = receive_br(x, fs, kind, 0x9E8B33, 0x47, 0x1234)
    assert rx.header_ok
    assert rx.crc_ok
    assert rx.data == data
    assert rx.start_sample == pytest.approx(501, abs=2)
    assert not receive_br(x, fs, kind, 0x9E8B33, 0x46, 0x1234).crc_ok
    assert not receive_br(x, fs, kind, 0x616CEC, 0x47, 0x1234).detected


def test_invalid_arguments():
    with pytest.raises(ValueError, match="kind"):
        BrPacket("DH5", b"", 0, 0)
    with pytest.raises(ValueError, match="at most 27"):
        BrPacket("DH1", bytes(28), 0, 0)
    with pytest.raises(ValueError, match="24 bits"):
        sync_word(1 << 24)
