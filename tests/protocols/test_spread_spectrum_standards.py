
"""IEEE 802.11b, IEEE 802.15.4 and LR-FHSS against published tables and vectors, plus noisy round trips."""

import numpy as np
import pytest

from torchsig.protocols.spread_spectrum import fhss_receiver, ieee80211b, ieee802154, lr_fhss
from torchsig.protocols.spread_spectrum.dsss import bits_to_bytes, bytes_to_bits, psk_symbols


def noise(rng, n, power):
    return np.sqrt(0.5 * power) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def as_bits(text):
    return np.array([int(c) for c in text.replace(" ", "")], dtype=np.uint8)


# --------------------------------------------------------------------------------------------------------------------- 802.11b


def test_plcp_crc_example_of_the_standard():
    """802.11 15.2.3.6: SIGNAL 1 Mbit/s, SERVICE 0, LENGTH 192 us."""
    np.testing.assert_array_equal(ieee80211b.plcp_crc16(as_bits("0101 0000 0000 0000 0000 0011 0000 0000")), as_bits("0101 1011 0101 0111"))


def test_length_field_examples_of_the_standard():
    """802.11b table 'Example of LENGTH calculations for CCK' at 11 Mbit/s."""
    for octets, field in {1023: (744, 0), 1024: (745, 0), 1025: (746, 0), 1026: (747, 1)}.items():
        assert ieee80211b._length_field(octets, 11.0) == field
    for rate in (1.0, 2.0, 5.5, 11.0):
        assert all(ieee80211b._octets(us, rate, ext) == n for n in range(1, 2400) for us, ext in [ieee80211b._length_field(n, rate)])


def test_cck_code_words():
    j = 1j
    table = {0: [j, 1, j, -1, j, 1, -j, 1], 2: [-j, -1, -j, 1, j, 1, -j, 1], 1: [-j, 1, -j, -1, -j, 1, j, 1], 3: [j, -1, j, 1, -j, 1, j, 1]}  # d2 + 2*d3 -> table 15
    for row, chips in table.items():
        np.testing.assert_allclose(ieee80211b.cck_codewords(5.5)[row], chips, atol=1e-12)
    # minimum squared distance over all rotations: 8 at 11 Mbit/s and 16 at 5.5 Mbit/s (unit chips), i.e. coding gain over QPSK
    for rate, d2 in ((11.0, 8.0), (5.5, 16.0)):
        w = ieee80211b.cck_codewords(rate)
        full = np.concatenate([w * r for r in (1, 1j, -1, -1j)])
        gram = (full @ np.conj(full.T)).real
        assert np.min(16.0 - 2.0 * gram[~np.eye(len(full), dtype=bool)]) == pytest.approx(d2)


def test_scrambler_is_a_period_127_sequence_and_inverts():
    ones = ieee80211b.scramble_80211b(np.ones(1000, dtype=np.uint8))
    np.testing.assert_array_equal(ones[:873], ones[127:])
    np.testing.assert_array_equal(ieee80211b._descramble(ones)[7:], 1)


@pytest.mark.parametrize("rate,short", [(1.0, False), (2.0, False), (2.0, True), (5.5, False), (5.5, True), (11.0, False), (11.0, True)])
def test_80211b_round_trip(rate, short):
    rng, fs, fc = np.random.default_rng(int(10 * rate) + short), 40e6, 2.437e9
    psdu = ieee80211b.append_fcs32(rng.bytes(400))
    w = ieee80211b.modulate_80211b(psdu, fs, rate_mbps=rate, short_preamble=short, start_s=20.1234e-6, doppler_hz=-85e3, carrier_hz=fc)
    symbols = 192 if not short else 96
    assert w.duration_s == pytest.approx((symbols + np.ceil(8 * len(psdu) / rate)) * 1e-6, abs=2e-6)
    n = int((w.duration_s + 50e-6) * fs)
    p = ieee80211b.demodulate_80211b(w.read(0, n) + noise(rng, n, fs / 11e6 / 10**1.2), fs, carrier_hz=fc)
    assert p.fcs_ok
    assert (p.psdu, p.rate_mbps, p.short_preamble) == (psdu, rate, short)
    assert p.start_s == pytest.approx(20.1234e-6, abs=10e-9)
    assert p.cfo_hz == pytest.approx(-85e3, abs=500.0)


@pytest.mark.parametrize("short", [False, True])
def test_80211b_preamble_from_chips(short):
    """Read the chips with the printed Barker sequence, DBPSK rule, scrambler recursion, SFD and SIGNAL of the standard."""
    barker = np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1])  # leftmost chip first in time
    n_sync = 56 if short else 128
    chips = ieee80211b.encode_80211b(bytes(range(20)), 2.0, short_preamble=short).reshape(-1, 11)
    symbols = chips @ barker / 11
    np.testing.assert_allclose(np.abs(symbols), 1.0, atol=1e-12)
    scrambled = (np.diff(np.concatenate([[1.0], symbols[: n_sync + 16].real])) != 0).astype(np.uint8)
    line = np.concatenate([as_bits("1101100" if short else "0011011"), scrambled])  # seed as Z7 ... Z1, oldest bit first
    data = line[7:] ^ line[3:-4] ^ line[:-7]
    np.testing.assert_array_equal(data[:n_sync], 0 if short else 1)
    np.testing.assert_array_equal(data[n_sync:], as_bits("0000 0101 1100 1111" if not short else "1111 0011 1010 0000"))


def test_dqpsk_phase_table_of_the_standard():
    """802.11 2 Mbit/s table, (d0, d1) with d0 first in time: 00, 01, 11, 10 -> 0, pi/2, pi, 3 pi/2 (counter-clockwise)."""
    for bits, step in (("00", 1), ("01", 1j), ("11", -1), ("10", -1j)):
        np.testing.assert_allclose(psk_symbols(as_bits(bits), "dqpsk"), step, atol=1e-12)


def test_80211b_rejects_noise_and_bad_arguments():
    assert ieee80211b.demodulate_80211b(noise(np.random.default_rng(0), 20_000, 1.0), 22e6) is None
    with pytest.raises(ValueError):
        ieee80211b.encode_80211b(b"abc", 1.0, short_preamble=True)
    with pytest.raises(ValueError):
        ieee80211b.encode_80211b(b"abc", 6.0)


# --------------------------------------------------------------------------------------------------------------------- 802.15.4


def test_802154_chip_table_and_fcs():
    """Rows as printed in the CC2420 data sheet (table 3), C0 first; CRC-16/KERMIT check value."""
    rows = {
        0: "11011001110000110101001000101110",
        1: "11101101100111000011010100100010",
        7: "10011100001101010010001011101101",
        8: "10001100100101100000011101111011",
        15: "11001001011000000111011110111000",
    }
    for symbol, chips in rows.items():
        np.testing.assert_array_equal(ieee802154.CHIP_WORDS_802154[symbol], as_bits(chips))
    assert ieee802154.crc16_802154(b"123456789") == 0x2189


def test_802154_chips_alternate_between_rails():
    """Chip k is a half sine centred at (k + 1) * 0.5 us, on I for even k and Q for odd k, positive for a 1."""
    w = ieee802154.modulate_802154(b"", 8e6)
    x = w.read(0, 8 * 100)
    sent = as_bits("11011001110000110101001000101110")  # the preamble repeats symbol 0
    for k in range(64):
        value = x[4 * (k + 1)]
        rail = value.real if k % 2 == 0 else value.imag
        assert rail == pytest.approx(2.0 * sent[k % 32] - 1.0, abs=1e-5)


def test_802154_round_trip_below_noise():
    rng, fs = np.random.default_rng(1), 8e6
    mpdu = rng.bytes(60)
    w = ieee802154.modulate_802154(mpdu, fs, start_s=33.31e-6, doppler_hz=-70e3, carrier_hz=2.405e9, phase_rad=2.0)
    assert w.duration_s == pytest.approx((6 + 62) * 32e-6)
    n = int((w.duration_s + 90e-6) * fs)
    x = w.read(0, n)
    assert np.std(np.abs(x[400:10_000])) < 1e-3
    p = ieee802154.demodulate_802154(x + noise(rng, n, 10**0.3), fs)
    assert p.fcs_ok
    assert p.mpdu == mpdu
    assert p.start_s == pytest.approx(33.31e-6, abs=25e-9)
    assert p.cfo_hz == pytest.approx(-70e3, abs=200.0)


# --------------------------------------------------------------------------------------------------------------------- LR-FHSS


def test_lr_fhss_tables_match_reference_driver():
    """Lookup-table entries of Semtech's lr_fhss_mac.c, regenerated here from polynomials."""
    remainder = lambda byte, poly, width: lr_fhss._crc(bytes([byte]), poly, width) ^ lr_fhss._crc(b"\0", poly, width)
    assert [remainder(b, 0x755B, 16) for b in range(1, 8)] == [30043, 60086, 40941, 41015, 54636, 19073, 16346]
    assert [remainder(b, 0x2F, 8) for b in range(1, 8)] == [47, 94, 113, 188, 147, 226, 205]
    third = lr_fhss._outputs(lr_fhss._PAYLOAD_CODE) @ [4, 2, 1]
    assert third[:32].tolist() == [0, 7, 3, 4, 7, 0, 4, 3, 6, 1, 5, 2, 1, 6, 2, 5, 1, 6, 2, 5, 6, 1, 5, 2, 7, 0, 4, 3, 0, 7, 3, 4]
    assert third[-8:].tolist() == [4, 3, 7, 0, 3, 4, 0, 7]
    half = lr_fhss._outputs(lr_fhss._HEADER_CODE) @ [2, 1]
    assert half.tolist() == [0, 3, 1, 2, 2, 1, 3, 0, 2, 1, 3, 0, 0, 3, 1, 2, 3, 0, 2, 1, 1, 2, 0, 3, 1, 2, 0, 3, 3, 0, 2, 1]
    assert lr_fhss._HEADER_INTERLEAVER[:12].tolist() == [0, 18, 36, 54, 72, 4, 22, 40, 58, 76, 8, 26]
    assert sorted(lr_fhss._HEADER_INTERLEAVER) == list(range(80))
    for n in range(20, 2500, 7):
        assert np.array_equal(np.sort(lr_fhss._interleaver(n)), np.arange(n))


def test_lr_fhss_sequences_match_reference_driver():
    """Vectors from a separate transcription of the loops in lr_fhss_mac.c (whitening, interleaving, hop state machine)."""
    assert list(lr_fhss._whiten(bytes(12))) == [255, 239, 207, 143, 15, 30, 44, 88, 176, 113, 242, 229]
    assert lr_fhss._interleaver(26).tolist() == [0, 12, 24, 3, 15, 6, 18, 9, 21, 1, 13, 25, 4, 16, 7, 19, 10, 22, 2, 14, 5, 17, 8, 20, 11, 23]
    grids = {  # (bandwidth index, wide grid, hop sequence, headers)
        (2, False, 137, 3): [-3, -7, 2, 11, 15, -13, 5, -2],
        (4, False, 300, 2): [6, 4, -21, 26, 1, -28, 9, -24],
        (8, False, 201, 3): [-66, 14, 169, -42, 2, 171, 83, 105],
        (8, True, 77, 3): [2, 9, -26, 25, -18, 29, -20, -30],
    }
    for (index, wide, seq, headers), grid in grids.items():
        cfg = lr_fhss.LrFhssConfig(bandwidth_index=index, wide_grid=wide, hop_sequence_id=seq, header_count=headers)
        assert lr_fhss.lr_fhss_hop_grid(cfg, 8).tolist() == grid


def test_lr_fhss_header_fields():
    """Header bytes of lr_fhss_raw_header: length; cr, grid, hopping, bw; hop sequence; header countdown."""
    cfg = lr_fhss.LrFhssConfig("2/3", 8, 2, 0x155, wide_grid=False)
    for i, hop in enumerate(lr_fhss.encode_lr_fhss(bytes(9), cfg)[:2]):
        np.testing.assert_array_equal(hop[:2], 0)
        np.testing.assert_array_equal(hop[42:74], as_bits(f"{0x2C0F7995:032b}"))
        coded = np.empty(80)
        coded[lr_fhss._HEADER_INTERLEAVER] = 2.0 * np.concatenate([hop[2:42], hop[74:]]) - 1.0
        raw = bits_to_bytes(lr_fhss._viterbi(coded, lr_fhss._HEADER_CODE, tail_biting=True))
        assert raw[:4] == bytes([9, 1 << 3 | 1 << 2 | 1 << 1 | 1, 0x15, 0x5 << 4 | (1 - i) << 2])


def test_lr_fhss_decoder_survives_headers_that_pass_the_crc_by_chance():
    rng, cfg = np.random.default_rng(4), lr_fhss.LrFhssConfig()
    for _ in range(1500):  # about six of these pass the 8-bit CRC
        assert lr_fhss.decode_lr_fhss([rng.normal(size=114), rng.normal(size=50)]) is None
    soft = [2.0 * b - 1.0 for b in lr_fhss.encode_lr_fhss(b"payload", cfg)]
    wrong_length = 2.0 * lr_fhss.encode_lr_fhss(bytes(40), cfg)[0] - 1.0
    raw = bytes([7, 7, 0xE0, 0])  # bandwidth index 15 does not exist
    coded = lr_fhss._convolve(bytes_to_bits(raw + bytes([lr_fhss._crc(raw, 0x2F, 8)])), lr_fhss._HEADER_CODE, tail_biting=True)
    impossible = soft[0].copy()
    impossible[np.r_[2:42, 74:114]] = 2.0 * coded[lr_fhss._HEADER_INTERLEAVER] - 1.0
    for bad in (wrong_length, impossible):
        frame = lr_fhss.decode_lr_fhss([bad, *soft[1:]])
        assert frame is not None
        assert (frame.crc_ok, frame.payload) == (True, b"payload")


def test_lr_fhss_air_time_and_hop_grid():
    """Fragment count ceil((L + 3) / (6 CR)), 233.472 ms headers and 102.4 ms fragments (arXiv:2010.00491)."""
    for dr, headers, rate in ((8, 3, 1 / 3), (9, 2, 2 / 3)):
        for length in (5, 10, 50, 58):
            bits = lr_fhss.encode_lr_fhss(bytes(length), lr_fhss.LrFhssConfig.lorawan(dr))
            assert len(bits) - headers == np.ceil((length + 3) / (6 * rate) - 1e-9)
            assert bits[0].size / lr_fhss.LR_FHSS_BIT_RATE_HZ == pytest.approx(0.233472)
            assert bits[headers].size / lr_fhss.LR_FHSS_BIT_RATE_HZ == pytest.approx(0.1024)
    for index in (0, 2, 4, 6, 8):
        cfg = lr_fhss.LrFhssConfig(bandwidth_index=index, hop_sequence_id=201)
        one_period = lr_fhss.lr_fhss_hop_grid(cfg, cfg.num_grid)
        # XOR with a constant and discarding large values leaves every channel exactly once per LFSR period, except
        # the one hit by the zero state the LFSR never reaches
        assert np.unique(one_period).size >= cfg.num_grid - 1
        assert one_period.min() >= -cfg.num_grid // 2 - 1
        assert one_period.max() < cfg.num_grid // 2 + 1
    with pytest.raises(ValueError):
        lr_fhss.LrFhssConfig(bandwidth_index=2, hop_sequence_id=384)


def test_lr_fhss_over_the_air_with_lost_hops():
    rng, cfg = np.random.default_rng(3), lr_fhss.LrFhssConfig.lorawan(8, hop_sequence_id=137)
    payload = b"sonde 42 21034 m"
    w = lr_fhss.lr_fhss_waveform(payload, cfg, seed=5)
    table = w.table()
    assert np.ptp(table["carrier_hz"]) < 136.72e3
    assert set(np.round(np.diff(np.unique(table["carrier_hz"][3:])) / 3906.25, 6) % 1) <= {0.0}
    n = int((table["stop_s"][-1] + 0.01) * w.sample_rate_hz)
    y = w.read(0, n) + noise(rng, n, w.sample_rate_hz / 488.28 / 10**0.6)
    soft = [fhss_receiver.demodulate_hop(y, w.sample_rate_hz, h["carrier_hz"] - w.carrier_hz, h["symbol_s"], b.size, w.modulation, observation=3, soft=True) for h, b in zip(table, w.bits)]
    for lost in (0, 4, 7):  # first header and two payload fragments jammed
        soft[lost] = np.zeros_like(soft[lost])
    frame = lr_fhss.decode_lr_fhss(soft)
    assert frame.crc_ok
    assert frame.payload == payload
    assert (frame.config.coding_rate, frame.config.hop_sequence_id, frame.config.bandwidth_index) == ("1/3", 137, 2)
    assert lr_fhss.decode_lr_fhss([rng.normal(size=114) for _ in range(3)]) is None
    with pytest.raises(ValueError):
        bits_to_bytes(np.zeros(7, dtype=np.uint8))
