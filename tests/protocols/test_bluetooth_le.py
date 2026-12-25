
"""Bluetooth LE bit processing, link layer and IQ decoding against the Core Specification 5.4 sample data."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.bluetooth.le_link import (
    AuxPointer,
    adv_pdu,
    channel_center_hz,
    connect_ind,
    csa1_channel,
    csa2_channels,
    data_pdu,
    eddystone_uid,
    extended_adv_pdu,
    ibeacon,
    parse_ad,
    parse_aux_pointer,
    random_access_address,
)
from torchsig.protocols.bluetooth.le_phy import (
    LE_PHYS,
    LePacket,
    crc24,
    gfsk_frequency,
    le_air_time_s,
    le_symbols,
    modulate_le,
    receive_le,
    whitening_bits,
)
from torchsig.protocols.uwb.fec import bits_to_bytes, bytes_to_bits
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import ArrayWaveform, PathTrack
from torchsig.world.renderer import render_path


def _bits(text: str) -> np.ndarray:
    return np.array([int(c) for c in text if c in "01"], dtype=np.uint8)


@pytest.mark.parametrize(
    ("channel", "expected"),
    [
        (0, "00000010 01001101 00111101"),
        (37, "10110001 01001011 11101010"),
        (38, "01101011 10100011 00100010"),
        (39, "11111000 11101100 01010010"),
    ],
)
def test_whitening_sample_data(channel, expected):
    np.testing.assert_array_equal(whitening_bits(channel, 24), _bits(expected))


# Vol 6 Part C sections 3 and 4: complete packets, preamble to CRC, in transmission order.
_PACKETS = {
    "ADV_NONCONN_IND": (
        LePacket(adv_pdu("ADV_NONCONN_IND", 0xC1A2A3A4A5A6, b"\x01\x02\x03"), 38),
        "01010101 01101011 01111101 10010001 01110001 00101001 00110011 01000111 10100001 10111111 10111110 11000010 01110010 01011000 11100101 00110101 11110111 11110011 10100101",
    ),
    "AUX_ADV_IND": (
        LePacket(
            extended_adv_pdu(address=0xA9AAABACADAE, data_id=0xABC, set_id=0xE, tx_power_dbm=0xD6 - 256, data=bytes([5, 7, 9, 11, 13]), mode="connectable"), 7
        ),
        "01010101 01101011 01111101 10010001 01110001 00011100 01111110 01111011 11101111 00100101 00000010 10101001 01111001 10010100 00100000 11101100 11000110 01101001 11101101 11011101 01010011 00101000 01011100 01001001 00111110 11010100",
    ),
    "data": (
        LePacket(data_pdu(2, bytes([1, 2, 3, 4, 5]), nesn=1, sn=0, md=1), 16, access_address=0xAA08192B, crc_init=0xC4C181),
        "10101010 11010100 10011000 00010000 01010101 01100011 11011001 01001010 10001100 11011011 01111101 10111001 10110010 00101111 10011000",
    ),
    "control with CTE": (
        LePacket(
            data_pdu(3, b"\x01" + (((1 << 37) - 1) & ~sum(1 << c for c in (2, 5, 33, 34, 35, 36))).to_bytes(5, "little") + b"\x21\x43", sn=1, md=1, cte_info=0x85),
            29,
            access_address=0xAA173C42,
            crc_init=0xCD3F6C,
            cte_us=40,
        ),
        "01010101 01000010 00111100 11101000 01010101 01110010 10011100 00101001 10010010 10110010 00010001 11100000 00111000 11100010 00010011 00010111 10010111 00111110 11100011" + "1" * 40,
    ),
}


@pytest.mark.parametrize("name", _PACKETS)
def test_packet_sample_data(name):
    packet, expected = _PACKETS[name]
    symbols = le_symbols(packet)
    if name == "AUX_ADV_IND":
        # The published CRC was computed with the reserved ChSel header bit set although the printed PDU has it clear.
        np.testing.assert_array_equal(symbols[:-24], _bits(expected)[:-24])
        with_chsel = le_symbols(LePacket(bytes([packet.pdu[0] | 0x20]) + packet.pdu[1:], packet.channel))
        np.testing.assert_array_equal(with_chsel[-24:], _bits(expected)[-24:])
    else:
        np.testing.assert_array_equal(symbols, _bits(expected))
    assert le_air_time_s(len(packet.pdu), cte_us=packet.cte_us) == pytest.approx(symbols.size * 1e-6)


def test_coded_phy_sample_data():
    """Vol 6 Part C section 2: CRC, coding indicator and packet durations."""
    pdu = bytes([0x00, 0x03, 0x42, 0x4C, 0x45])
    assert bits_to_bytes(crc24(bytes_to_bits(pdu))) == bytes([0x29, 0x0A, 0xCE])
    s2, s8 = (le_symbols(LePacket(pdu, 37, phy=phy)) for phy in ("S2", "S8"))
    assert (s2.size, s8.size) == (510, 912)
    assert le_air_time_s(5, "S2") == pytest.approx(510e-6)
    assert le_air_time_s(5, "S8") == pytest.approx(912e-6)
    np.testing.assert_array_equal(s2[:80], np.tile(_bits("00111100"), 10))
    mapper = {0: "0011", 1: "1100"}
    for symbols, coded in ((s2, "0101001100"), (s8, "1011110000")):
        np.testing.assert_array_equal(symbols[80 + 256 : 80 + 296], _bits("".join(mapper[int(b)] for b in coded)))


def test_csa2_sample_data():
    """Vol 6 Part C section 3, access address 0x8E89BED6."""
    full = (1 << 37) - 1
    aa = 0x8E89BED6
    assert [csa2_channels(aa, n, full, subevents=4) for n in range(4)] == [[25, 1, 16, 36], [20, 36, 12, 34], [6, 18, 32, 21], [21, 4, 22, 8]]
    nine = [9, 10, 21, 22, 23, 33, 34, 35, 36]
    assert [csa2_channels(aa, n, nine, subevents=4) for n in (6, 7, 8)] == [[23, 35, 21, 36], [9, 22, 36, 33], [34, 9, 33, 10]]


def test_csa1_remaps_and_covers_all_channels():
    assert csa1_channel(0, 8, [0, 5, 9, 13, 24, 36]) == (9, 8)
    seen, last = [], 0
    for _ in range(37):
        channel, last = csa1_channel(last, 11, (1 << 37) - 1)
        seen.append(channel)
    assert sorted(seen) == list(range(37))


def test_channel_plan_is_2_mhz_grid():
    centres = sorted(channel_center_hz(c) for c in range(40))
    np.testing.assert_allclose(centres, 2402e6 + 2e6 * np.arange(40))
    assert [channel_center_hz(c) for c in (0, 10, 11, 36, 37, 38, 39)] == [2404e6, 2424e6, 2428e6, 2478e6, 2402e6, 2426e6, 2480e6]


def test_beacon_payloads_and_fields_round_trip():
    ib = ibeacon(bytes(range(16)), 0x0102, 0x0304, -59)
    assert ib.hex() == "0201061aff4c000215" + bytes(range(16)).hex() + "01020304c5"
    uid = eddystone_uid(b"\x11" * 10, b"\x22" * 6, -10)
    ads = parse_ad(uid)
    assert len(uid) == 31
    assert uid[7] == 0x17  # service data length in the Eddystone-UID definition
    assert ads[2] == (0x16, b"\xaa\xfe\x00\xf6" + b"\x11" * 10 + b"\x22" * 6 + b"\x00\x00")
    for pointer in (AuxPointer(12, 3.0e-3, "2M"), AuxPointer(5, 300e-3)):
        back = parse_aux_pointer(pointer.encode())
        assert (back.channel, back.phy) == (pointer.channel, pointer.phy)
        assert back.offset_s == pytest.approx(pointer.offset_s)
    pdu = connect_ind(1, 2, access_address=0x71764129, crc_init=0x123456, hop=9, interval_s=30e-3)
    assert len(pdu) == 36
    assert int.from_bytes(pdu[24:26], "little") == 24  # interval in 1.25 ms units


def test_connect_ind_and_aux_pointer_field_layout():
    """Octets written out from Vol 6 Part B figures 2.13 and 2.15 (LLData) and 2.3.4.5 (AuxPtr)."""
    pdu = connect_ind(
        0xC0C1C2C3C4C5, 0xD0D1D2D3D4D5, access_address=0x71764129, crc_init=0x123456, hop=9, interval_s=30e-3, window_offset_s=5e-3, window_size_s=2.5e-3, timeout_s=2.0
    )
    header = "e522"  # type 5, ChSel, TxAdd and RxAdd set; 34 octets
    lldata = "29417671" + "563412" + "02" + "0400" + "1800" + "0000" + "c800" + "ffffffff1f" + "09"
    assert pdu.hex() == header + "c5c4c3c2c1c0" + "d5d4d3d2d1d0" + lldata
    # Channel 12, 30 us units, 100 units, LE 2M: 12 + 100 * 2^8 + 1 * 2^21.
    assert AuxPointer(12, 3.0e-3, "2M").encode() == (0x20640C).to_bytes(3, "little")
    assert AuxPointer(5, 300e-3).encode() == (5 + (1 << 7) + (1000 << 8)).to_bytes(3, "little")


@pytest.mark.parametrize("phy", ["1M", "S8"])
def test_longest_packet_with_100_ppm_between_clocks(phy):
    """Symbol timing slips 1.7 us over the 17 ms LE Coded packet when both devices are 50 ppm off."""
    fs = 8e6
    pdu = data_pdu(2, np.random.default_rng(0).bytes(251))
    iq = modulate_le(LePacket(pdu, 21, access_address=0x71764129, phy=phy), fs)
    fc = channel_center_hz(21)
    track = PathTrack("los", "los", np.array([-1.0, 1.0]), np.zeros(2), np.ones(2, dtype=complex))
    for ppm in (-50e-6, 50e-6):
        x = render_path(
            ArrayWaveform(iq, fs, 500), track, tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=0, num_samples=iq.size + 1000,
            tx_clock=ClockModel(ffo=ppm), rx_clock=ClockModel(ffo=-ppm),
        )[0]  # fmt: skip
        rx = receive_le(x, fs, 21, access_address=0x71764129, phy=phy)
        assert rx.crc_ok
        assert rx.pdu == pdu


def test_gfsk_deviation_and_spectrum():
    """Alternating bits keep at least 80 % of the 00001111 deviation (Vol 6 Part A 3.1); power stays in the channel."""
    sps = 16
    slow = np.abs(gfsk_frequency(np.tile(_bits("00001111"), 8), sps))
    fast = np.abs(gfsk_frequency(np.tile(_bits("01"), 32), sps))
    centre = slice(8 * sps, -8 * sps)
    f1 = slow[centre].reshape(-1, sps)[1::4].mean()
    f2 = fast[centre].reshape(-1, sps)[:, sps // 2 - 1 : sps // 2 + 1].mean()
    assert f1 == pytest.approx(1.0, abs=0.01)
    assert 0.8 < f2 / f1 < 0.95
    iq = modulate_le(LePacket(bytes([2, 200]) + np.random.default_rng(0).bytes(200), 5), 16e6)
    np.testing.assert_allclose(np.abs(iq), 1.0, atol=1e-6)
    spec = np.abs(np.fft.fft(iq)) ** 2
    f = np.fft.fftfreq(iq.size, 1 / 16e6)
    assert spec[np.abs(np.abs(f) - 2e6) < 0.5e6].sum() / spec.sum() < 0.01  # -20 dBm/100 kHz class adjacent leakage


@pytest.mark.parametrize("phy", LE_PHYS)
def test_decoder_recovers_payload_with_offset_noise_and_timing(phy):
    fs = 8e6
    rng = np.random.default_rng(3)
    pdu = data_pdu(2, rng.bytes(27), sn=1)
    packet = LePacket(pdu, 21, access_address=0x71764129, crc_init=0x0ABCDE, phy=phy)
    iq = modulate_le(packet, fs)
    snr_db = {"1M": 18, "2M": 19, "S2": 10, "S8": 6}[phy]  # in the 1 or 2 MHz symbol-rate bandwidth
    noise = 10 ** (-snr_db / 20) * np.sqrt(fs / LE_PHYS[phy] / 2)
    for cfo, start in ((60e3, 777), (-90e3, 1234)):
        x = np.concatenate([np.zeros(start), iq, np.zeros(900)])
        x = x * np.exp(2j * np.pi * (1e6 + cfo) * np.arange(x.size) / fs)
        x += noise * (rng.normal(size=x.size) + 1j * rng.normal(size=x.size))
        rx = receive_le(x, fs, 21, access_address=0x71764129, crc_init=0x0ABCDE, phy=phy, offset_hz=1e6)
        assert rx.crc_ok
        assert rx.pdu == pdu
        assert rx.start_sample == pytest.approx(start, abs=1.0)
        assert rx.cfo_hz == pytest.approx(cfo, abs=12e3)
        assert 0.9 < rx.power_w < 1.05 + 2 * 10 ** (-snr_db / 10)  # unit signal plus the noise in the channel filter
        assert rx.coding == (phy if phy.startswith("S") else None)


@pytest.mark.parametrize(
    "bad",
    [
        0x8E89BED6,  # the advertising address
        0x8E89BED7,  # one bit away from it
        0x5D5D5D5D,  # four equal octets
        0x71764080,  # seven zeros in a row
        0x55555551,  # 29 transitions, more than 24
        0x0F764129,  # one transition in the six most significant bits
    ],
)
def test_random_access_address_rejects_forbidden_values(bad):
    """Vol 6 Part B 2.1.2, one violated rule at a time."""

    class Draws:
        values = iter([bad, 0x71764129])

        def integers(self, *_):
            return next(self.values)

    assert random_access_address(Draws()) == 0x71764129


def test_decoder_rejects_noise_wrong_address_and_wrong_crc_init():
    rng = np.random.default_rng(5)
    noise = rng.normal(size=40000) + 1j * rng.normal(size=40000)
    assert not receive_le(noise, 8e6, 37).detected
    iq = np.pad(modulate_le(LePacket(adv_pdu("ADV_IND", 5, b"\x02\x01\x06"), 37), 8e6), 200) + 0.01 * noise[: 8 * 152 + 400]
    assert receive_le(iq, 8e6, 37).crc_ok
    assert not receive_le(iq, 8e6, 37, crc_init=0x111111).crc_ok
    assert not receive_le(iq, 8e6, 38).crc_ok
    assert not receive_le(iq, 8e6, 37, access_address=0x71764129).detected


def test_invalid_arguments():
    with pytest.raises(ValueError, match="phy"):
        LePacket(b"\x00\x00", 0, phy="3M")
    with pytest.raises(ValueError, match="CTE"):
        LePacket(b"\x00\x00", 0, phy="S8", cte_us=16)
    with pytest.raises(ValueError, match="31 octets"):
        adv_pdu("ADV_IND", 1, bytes(32))
    with pytest.raises(ValueError, match="two data channels"):
        csa2_channels(1, 0, [3])
    with pytest.raises(ValueError, match="hop"):
        connect_ind(1, 2, access_address=1, crc_init=1, hop=3)
    with pytest.raises(ValueError, match="window size"):
        connect_ind(1, 2, access_address=1, crc_init=1, hop=5, window_size_s=10e-3)
    with pytest.raises(ValueError, match="timeout"):
        connect_ind(1, 2, access_address=1, crc_init=1, hop=5, interval_s=2.0)
