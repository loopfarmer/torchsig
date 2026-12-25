"""DVB-T, ATSC 1.0, ATSC 3.0 and ISDB-T against tables of the standards, structural identities and end-to-end reception."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from torchsig.protocols.broadcast import _coding as cc
from torchsig.protocols.broadcast import atsc1, atsc3, dvbt, isdbt


def _impair(iq: np.ndarray, fs: float, *, skip: int, cfo: float, snr_db: float, echo: complex = 0.0, delay: int = 20) -> np.ndarray:
    """Late start, carrier offset, one echo and complex noise at ``snr_db`` in the sample rate."""
    rng = np.random.default_rng(0)
    y = iq[skip:] * np.exp(2j * np.pi * cfo / fs * np.arange(iq.size - skip))
    y = y + echo * np.concatenate([np.zeros(delay), y[:-delay]])
    return y + (rng.normal(size=y.size) + 1j * rng.normal(size=y.size)) * 10 ** (-snr_db / 20) / np.sqrt(2.0)


def _packets_match(result: dict, truth: np.ndarray) -> float:
    """Fraction of wrong packets."""
    first, got = result["packet_index"], result["ts_packets"]
    assert len(got) > 100
    return float(np.mean((got != truth[first : first + len(got)]).any(axis=1)))


# --- DVB-T -------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bandwidth", "constellation", "rate", "guard", "mbps"),
    [  # EN 300 744 tables 17, E.3 and E.6
        (8, "qpsk", "1/2", "1/4", 4.98),
        (8, "16qam", "3/4", "1/16", 17.56),
        (8, "64qam", "7/8", "1/32", 31.67),
        (6, "64qam", "2/3", "1/8", 16.588),
        (7, "64qam", "5/6", "1/32", 26.390),
    ],
)
def test_dvbt_bit_rate_tables(bandwidth: int, constellation: str, rate: str, guard: str, mbps: float) -> None:
    for mode in ("2k", "4k", "8k"):
        cfg = dvbt.DvbtConfig(mode, constellation, rate, guard, bandwidth)
        assert cfg.useful_bitrate_bps / 1e6 == pytest.approx(mbps, abs=0.006)


def test_dvbt_carrier_counts_and_symbol_time() -> None:
    for mode, carriers, data, continual, tps in (("2k", 1705, 1512, 45, 17), ("4k", 3409, 3024, 89, 34), ("8k", 6817, 6048, 177, 68)):
        lay = dvbt._layout(mode)
        assert dvbt.DvbtConfig(mode).num_carriers == carriers
        assert {d.size for d in lay.data} == {data}
        assert (lay.continual.size, lay.tps.size) == (continual, tps)
        assert np.array_equal(np.sort(lay.permutation), np.arange(data))
    cfg = dvbt.DvbtConfig("8k")
    assert cfg.fft_len / cfg.sample_rate_hz == pytest.approx(896e-6)
    assert cfg.occupied_bandwidth_hz == pytest.approx(7.61e6, abs=5e3)


def test_dvbt_interleaver_example_of_annex_c() -> None:
    """Table C.1: input bit numbers carried by three carriers of an even 2K 64QAM symbol."""
    lay = dvbt._layout("2k")
    index = dvbt._cell_index("2k", 6, 0)
    for carrier, bits in ((1, (0, 381, 631, 256, 128, 509)), (2, (4602, 4983, 5233, 4858, 4730, 5111)), (1703, (8724, 8349, 8599, 8980, 8852, 8477))):
        assert tuple(index[np.flatnonzero(lay.data[0] == carrier)[0]]) == bits


def test_dvbt_energy_dispersal_and_tps_signalling() -> None:
    assert dvbt._dispersal()[0, :5].tolist() == [0xFF, 0x03, 0xF6, 0x08, 0x34]  # inverted sync, then the PRBS of figure 2
    cfg = dvbt.DvbtConfig("8k", "16qam", "3/4", "1/8", 8, 0xA55A)
    even, odd = dvbt._tps_block(cfg, 0), dvbt._tps_block(cfg, 1)
    assert np.array_equal(even[1:17] ^ odd[1:17], np.ones(16))
    assert "".join(map(str, even[1:17])) == "0011010111101110"
    generator = 0b100001101110111
    for block in (even, odd):  # BCH(67,53): the codeword polynomial is divisible by the generator
        remainder = 0
        for bit in block[1:].tolist():
            remainder = (remainder << 1) | bit
            if remainder >> 14:
                remainder ^= generator
        assert remainder == 0


@pytest.mark.parametrize(
    "cfg",
    [
        dvbt.DvbtConfig("2k", "64qam", "3/4", "1/32"),
        dvbt.DvbtConfig("2k", "qpsk", "7/8", "1/4", 7, 0xABCD),
        dvbt.DvbtConfig("4k", "qpsk", "5/6", "1/16"),
        dvbt.DvbtConfig("8k", "16qam", "1/2", "1/8", 6),
    ],
)
def test_dvbt_transport_stream_survives_channel(cfg: dvbt.DvbtConfig) -> None:
    iq, fs, truth = dvbt.modulate_dvbt(cfg, seed=3)
    y = _impair(iq, fs, skip=12345, cfo=3456.7, snr_db=30.0, echo=0.5j)
    r = dvbt.demodulate_dvbt(y, cfg)
    assert _packets_match(r, truth["ts_packets"]) == 0.0
    assert set(r["rs_corrected"].tolist()) == {0}
    assert r["cfo_hz"] == pytest.approx(3456.7, abs=3.0)
    assert r["mer_db"] > 24.0
    assert (r["tps"]["constellation"], r["tps"]["code_rate"], r["tps"]["guard"], r["tps"]["mode"]) == (cfg.constellation, cfg.code_rate, cfg.guard, cfg.mode)


@pytest.mark.parametrize(("constellation", "rate", "required_db"), [("qpsk", "1/2", 3.5), ("16qam", "1/2", 9.3), ("64qam", "2/3", 16.7), ("64qam", "7/8", 20.2)])
def test_dvbt_threshold_matches_table_a1(constellation: str, rate: str, required_db: float) -> None:
    """At the C/N of table A.1 (AWGN) the Viterbi output has a BER of 2e-4, a few tenths of a wrong byte per packet; a decibel is a factor of about ten."""
    cfg = dvbt.DvbtConfig("2k", constellation, rate, "1/32")
    iq, fs, truth = dvbt.modulate_dvbt(cfg)
    wide = 10 * np.log10(fs / cfg.occupied_bandwidth_hz)
    r = dvbt.demodulate_dvbt(_impair(iq, fs, skip=1, cfo=0.0, snr_db=required_db - wide), cfg)
    assert _packets_match(r, truth["ts_packets"]) == 0.0
    assert 0.05 < np.mean(r["rs_corrected"]) < 0.7


def test_dvbt_single_frequency_network() -> None:
    """Two synchronised transmitters with the same content add up as an ordinary echo inside the guard interval."""
    cfg = dvbt.DvbtConfig("2k", "16qam", "2/3", "1/4")
    a, b = dvbt.DvbtSource(cfg, seed=5), dvbt.DvbtSource(cfg, seed=5)
    n = a.frame_len + 5000
    y = a.read(0, n) + 0.8j * b.read(-300, n)
    r = dvbt.demodulate_dvbt(_impair(y, cfg.sample_rate_hz, skip=1, cfo=0.0, snr_db=30.0), cfg)
    assert _packets_match(r, np.concatenate([a.ts_packets(0), a.ts_packets(1)])) == 0.0


def test_dvbt_rejects_undefined_modes() -> None:
    for bad in ({"mode": "1k"}, {"guard": "1/5"}, {"bandwidth_mhz": 9}, {"code_rate": "4/5"}):
        with pytest.raises(ValueError):
            dvbt.DvbtConfig(**bad)


# --- ATSC 1.0 ---------------------------------------------------------------------------------------------------------------


def test_atsc1_rates_and_pilot() -> None:
    assert abs(atsc1.ATSC1_SYMBOL_RATE_HZ - 10.762238e6) < 0.5
    assert abs(3e6 + atsc1.ATSC1_PILOT_OFFSET_HZ - 309440.6) < 0.1
    iq, fs, truth = atsc1.modulate_atsc1(num_frames=2)
    assert truth["useful_bitrate_bps"] == pytest.approx(19.392658e6, abs=1.0)  # 19.39 Mbit/s transport stream
    assert truth["field_len"] / fs == pytest.approx(24.2e-3, abs=2e-5)
    tone = np.mean(iq * np.exp(-2j * np.pi * atsc1.ATSC1_PILOT_OFFSET_HZ / fs * np.arange(iq.size)))
    pilot = np.abs(tone) ** 2
    assert 10 * np.log10(pilot / (np.mean(np.abs(iq) ** 2) - pilot)) == pytest.approx(-11.3, abs=0.1)  # published pilot-to-data ratio


def test_atsc1_envelope_and_occupancy() -> None:
    iq, fs, _ = atsc1.modulate_atsc1()
    power = np.abs(iq) ** 2
    # A/54A: the 8-VSB envelope exceeds the average by 6.3 dB for 0.1 % of the time
    assert 10 * np.log10(np.quantile(power, 0.999) / np.mean(power)) == pytest.approx(6.3, abs=0.15)
    f, psd = np.fft.fftfreq(iq.size, 1 / fs), np.abs(np.fft.fft(iq)) ** 2
    assert psd[np.abs(f) > 3e6].sum() / psd.sum() < 1e-4

    def density(lo: float, hi: float) -> float:
        return float(np.median(psd[(f > lo) & (f < hi)]))

    flat = density(-2.0e6, 2.0e6)  # root-raised-cosine: half power a quarter of the symbol rate from the centre
    for side in (-1, 1):
        edge = side * fs / 4
        near = density(edge + 5e3, edge + 25e3) if side < 0 else density(edge - 25e3, edge - 5e3)
        assert 10 * np.log10(near / flat) == pytest.approx(-3.0, abs=0.6)


def test_atsc1_field_sync_sequences() -> None:
    sync = atsc1._field_sync(0)
    assert sync[:4].tolist() == [5, -5, -5, 5]
    for start, length in ((4, 511), (515, 63)):  # maximal-length property
        chips = np.sign(sync[start : start + length])
        corr = np.fft.ifft(np.abs(np.fft.fft(chips)) ** 2).real
        assert corr[0] == pytest.approx(length)
        assert np.allclose(corr[1:], -1.0)
    first, second = atsc1._field_sync(0), atsc1._field_sync(1)
    changed = np.flatnonzero(first != second)
    assert changed.min() >= 578
    assert changed.max() < 641
    assert np.array_equal(first[578:641], -second[578:641])


def test_atsc1_transport_stream_and_threshold() -> None:
    """Published 8-VSB threshold of visibility: 14.9 dB C/N in 6 MHz."""
    iq, fs, truth = atsc1.modulate_atsc1(num_frames=2, seed=1)
    wide = 10 * np.log10(fs / 6e6)
    r = atsc1.demodulate_atsc1(_impair(iq, fs, skip=5000, cfo=5123.4, snr_db=30.0))
    assert _packets_match(r, truth["ts_packets"]) == 0.0
    assert r["cfo_hz"] == pytest.approx(5123.4, abs=2.0)
    assert r["mer_db"] > 28.0
    assert _packets_match(atsc1.demodulate_atsc1(_impair(iq, fs, skip=5000, cfo=0.0, snr_db=15.6 - wide)), truth["ts_packets"]) == 0.0
    assert _packets_match(atsc1.demodulate_atsc1(_impair(iq, fs, skip=5000, cfo=0.0, snr_db=13.4 - wide)), truth["ts_packets"]) > 0.5


# --- ATSC 3.0 ---------------------------------------------------------------------------------------------------------------


def test_atsc3_bootstrap_structure() -> None:
    boot = atsc3.atsc3_bootstrap((0x13, 0x57, 0xC4)).reshape(4, 3072)
    n = np.arange(504)
    turn = np.exp(2j * np.pi * n / 2048)
    first = boot[0]  # C-A-B: 520 + 2048 + 504
    assert np.allclose(first[:520], first[2048:2568], atol=1e-9)
    ratio = first[2568:] * np.conj(first[2064:2568])
    assert np.allclose(np.angle(ratio * np.conj(turn) * np.exp(-1j * np.angle(ratio[0]))), 0.0, atol=1e-6)
    for symbol in boot[1:]:  # B-C-A: 504 + 520 + 2048
        c = symbol[504:1024]
        assert np.allclose(c, symbol[2552:3072], atol=1e-9)
        ratio = symbol[:504] * np.conj(c[:504])
        assert np.allclose(np.angle(ratio * turn * np.exp(-1j * np.angle(ratio[0]))), 0.0, atol=1e-6)
    spectrum = np.abs(np.fft.fft(boot[0, 520:2568])) ** 2
    used = np.fft.fftfreq(2048, 1 / 2048)[spectrum > 1e-9 * spectrum.max()]
    assert used.size == 1498  # 749 subcarriers on each side of an empty centre, 3 kHz apart: 4.5 MHz
    assert np.abs(used).max() == 749


def test_atsc3_bootstrap_signalling_is_a_cyclic_shift() -> None:
    """Symbol 1 with another word equals the same OFDM symbol cyclically shifted; neighbouring shifts differ by one bit."""
    words = sorted(range(256), key=atsc3._relative_shift)
    shifts = [atsc3._relative_shift(w) for w in words]
    assert shifts == list(range(4, 2048, 8))
    assert all((a ^ b).bit_count() == 1 for a, b in itertools.pairwise(words))
    a, b = (atsc3.atsc3_bootstrap((w, 0, 0))[3072 + 1024 : 6144] for w in (0x00, 0x9C))
    corr = np.abs(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))))
    assert int(np.argmax(corr)) == (atsc3._relative_shift(0x9C) - atsc3._relative_shift(0)) % 2048
    assert corr.max() == pytest.approx(np.sum(np.abs(a) ** 2), rel=1e-9)


@pytest.mark.parametrize(
    ("fft", "guard", "pilot", "data", "boundary"),
    [  # data cells per ordinary and per subframe-boundary symbol, as tabulated in an independent open-source modulator
        ("8k", 2048, (3, 2), 5711, 4560),
        ("8k", 192, (16, 4), 6753, 6432),
        ("16k", 1024, (6, 2), 12575, 11424),
        ("16k", 1024, (12, 4), 13437, 12576),
        ("32k", 4864, (3, 2), 22847, 18240),
        ("32k", 1024, (24, 2), 26879, 26304),
    ],
)
def test_atsc3_cell_counts(fft: str, guard: int, pilot: tuple[int, int], data: int, boundary: int) -> None:
    maps = atsc3._symbol_maps(atsc3.Atsc3Config(fft, guard, pilot))
    assert {maps[p].data.size for p in range(pilot[1])} == {data}
    assert maps["boundary"].data.size == boundary


@pytest.mark.parametrize(
    "cfg",
    [
        atsc3.Atsc3Config(num_symbols=20),
        atsc3.Atsc3Config("8k", 2048, (3, 2), 4, "16qam", 60, 7, 3, 2, 3),
        atsc3.Atsc3Config("32k", 4864, (3, 2), 2, "qpsk", 14, 8),
    ],
)
def test_atsc3_reception(cfg: atsc3.Atsc3Config) -> None:
    iq, fs, truth = atsc3.modulate_atsc3(cfg, 2)
    assert fs == {6: 6.912e6, 7: 8.064e6, 8: 9.216e6}[cfg.bandwidth_mhz]
    y = _impair(np.concatenate([iq[-4321:], iq]), fs, skip=1, cfo=1777.7, snr_db=35.0, echo=0.3j, delay=77)
    r = atsc3.demodulate_atsc3(y, cfg)
    assert tuple(r["signalling"]) == cfg.signalling
    assert np.array_equal(r["payload_bits"], truth["payload_bits"])
    assert r["start_sample"] == pytest.approx(4320, abs=2)
    assert r["cfo_hz"] == pytest.approx(1777.7, abs=15.0)
    assert r["mer_db"] > 26.0


def test_atsc3_rejects_pilots_wider_than_the_guard_allows() -> None:
    with pytest.raises(ValueError):
        atsc3.Atsc3Config("8k", 2048, (16, 2))


# --- ISDB-T -------------------------------------------------------------------------------------------------------------------


def test_isdbt_segment_prbs_and_rates() -> None:
    """Table 3-16 (PRBS register D1..D11 at the start of each mode 3 segment) and tables 3-3 and 3-4."""
    initial = {
        11: "11111111111", 9: "11011100101", 7: "10010100000", 5: "01110001001", 3: "00100011001", 1: "11100110110", 0: "00100001011",
        2: "11100111101", 4: "01101010011", 6: "10111010010", 8: "01100010010", 10: "11110100101", 12: "00010011100",
    }  # fmt: skip
    prbs = (isdbt._layout(True).sign < 0).astype(int)
    for position, segment in enumerate(isdbt._SEGMENT_ORDER):
        assert "".join(map(str, prbs[432 * position : 432 * position + 11])) == initial[int(segment)][::-1]  # D11 leaves first
    full = isdbt.IsdbtConfig("1/32", (isdbt.IsdbtLayer(13, "16qam", "1/2", 1),), partial_reception=False)
    assert full.useful_bitrate_bps(0) == pytest.approx(8.851e6, abs=1e3)
    one_seg = isdbt.IsdbtConfig("1/32", (isdbt.IsdbtLayer(1, "qpsk", "2/3", 4), isdbt.IsdbtLayer(12)))
    assert one_seg.useful_bitrate_bps(0) == pytest.approx(453.91e3, abs=10.0)
    assert full.occupied_bandwidth_hz == pytest.approx(5.572e6, abs=1e3)


def test_isdbt_hierarchical_reception() -> None:
    layer = isdbt.IsdbtLayer
    cfg = isdbt.IsdbtConfig("1/8", (layer(1, "qpsk", "2/3", 1), layer(5, "16qam", "7/8", 0), layer(7, "64qam", "5/6", 1)))
    iq, fs, truth = isdbt.modulate_isdbt(cfg, 3)
    r = isdbt.demodulate_isdbt(_impair(iq, fs, skip=54321, cfo=-2345.6, snr_db=32.0, echo=0.4j, delay=60), cfg)
    assert r["cfo_hz"] == pytest.approx(-2345.6, abs=2.0)
    assert r["mer_db"] > 26.0
    for spec, got, sent in zip(cfg.layers, r["layers"], truth["ts_packets"], strict=True):
        per = spec.packets_per_frame
        offsets = [k * per + r["packet_index"] for k in range(len(sent) // per)]
        start = next(o for o in offsets if np.array_equal(sent[o], got["ts_packets"][0]))
        assert np.array_equal(sent[start : start + len(got["ts_packets"])], got["ts_packets"])
        assert set(got["rs_corrected"].tolist()) == {0}


def test_isdbt_tmcc_code_is_a_difference_set_code() -> None:
    """Every valid TMCC word is a multiple of the generator, which itself divides x^273 + 1."""
    poly = isdbt._TMCC_POLY
    assert _gf2_mod((1 << 273) | 1, poly) == 0
    bits = isdbt._tmcc_bits(isdbt.IsdbtConfig(), 0)
    assert bits.size == 204
    assert _gf2_mod(int("".join(map(str, bits[20:].tolist())), 2), poly) == 0  # B20..B203: 102 information and 82 parity bits


def _gf2_mod(value: int, poly: int) -> int:
    while value.bit_length() >= poly.bit_length():
        value ^= poly << (value.bit_length() - poly.bit_length())
    return value


def test_transport_packets_are_seeded() -> None:
    assert np.array_equal(cc.random_ts_packets(1, 2, 3), cc.random_ts_packets(1, 2, 3))
    assert not np.array_equal(cc.random_ts_packets(1, 2, 3), cc.random_ts_packets(2, 2, 3))
