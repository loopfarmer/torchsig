"""DVB-T transmitter and reference receiver (ETSI EN 300 744 V1.6.2).

Implemented: 2K/4K/8K, QPSK/16QAM/64QAM, all five code rates and four guard intervals, 5/6/7/8 MHz elementary periods,
energy dispersal (4.3.1), RS(204,188) and Forney I=12 interleaving (4.3.2), punctured K=7 code (4.3.3), native bit and symbol
interleavers (4.3.4, F.3.1.1), mapping (4.3.5), scattered/continual pilots (4.5) and TPS with BCH(67,53) (4.6).

Omitted: hierarchical modulation, the DVB-H in-depth interleaver, MPE-FEC and time-slicing bits, and the transmitter's
output filter (clause 4.8.2 leaves its shape open), so the shoulders are those of plain OFDM. An SFN is several sources with
the same configuration and seed on different paths.

IQ is centred on the RF channel centre at the elementary rate ``1/T`` (64/7 MHz for 8 MHz) with unit mean power.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import fft as sp_fft

from torchsig.protocols.broadcast import _coding as cc

__all__ = ["DvbtConfig", "DvbtSource", "demodulate_dvbt", "modulate_dvbt"]

_MODES = {"2k": 2048, "4k": 4096, "8k": 8192}
_TPS_MODE = {"2k": (0, 0), "8k": (0, 1), "4k": (1, 0)}  # tables 15 and F.9
_CONSTELLATIONS = {"qpsk": 2, "16qam": 4, "64qam": 6}
_GUARDS = {"1/32": 32, "1/16": 16, "1/8": 8, "1/4": 4}  # order of table 14
_SYMBOLS_PER_FRAME = 68
_SUPERFRAME_SYMBOLS = 4 * _SYMBOLS_PER_FRAME
_RS_PARITY = 16
_RS_BYTES = cc.TS_PACKET_BYTES + _RS_PARITY
_FORNEY = (12, 17)
_FORNEY_PACKETS = 11  # (I - 1) * M * I bytes of interleaver memory, in 204-byte packets
_PILOT_AMP = 4.0 / 3.0
_BCH_POLY = 0b100001101110111  # x^14+x^9+x^8+x^6+x^5+x^4+x^2+x+1 (4.6.2.11)
_SYNC_ODD = np.array([int(c) for c in "0011010111101110"], dtype=np.uint8)
_TPS_BITS_WITH_CELL_ID = 31
_BIT_INTERLEAVE = (0, 63, 105, 42, 21, 84)
_BIT_BLOCK = 126

# Table 7 (8K); the 2K and 4K sets are the entries inside their carrier ranges (tables 7 and F.4). fmt: off
_CONTINUAL_8K = np.array([
    0, 48, 54, 87, 141, 156, 192, 201, 255, 279, 282, 333, 432, 450, 483, 525, 531, 618, 636, 714, 759, 765, 780, 804, 873, 888, 918, 939, 942, 969,
    984, 1050, 1101, 1107, 1110, 1137, 1140, 1146, 1206, 1269, 1323, 1377, 1491, 1683, 1704, 1752, 1758, 1791, 1845, 1860, 1896, 1905, 1959, 1983,
    1986, 2037, 2136, 2154, 2187, 2229, 2235, 2322, 2340, 2418, 2463, 2469, 2484, 2508, 2577, 2592, 2622, 2643, 2646, 2673, 2688, 2754, 2805, 2811,
    2814, 2841, 2844, 2850, 2910, 2973, 3027, 3081, 3195, 3387, 3408, 3456, 3462, 3495, 3549, 3564, 3600, 3609, 3663, 3687, 3690, 3741, 3840, 3858,
    3891, 3933, 3939, 4026, 4044, 4122, 4167, 4173, 4188, 4212, 4281, 4296, 4326, 4347, 4350, 4377, 4392, 4458, 4509, 4515, 4518, 4545, 4548, 4554,
    4614, 4677, 4731, 4785, 4899, 5091, 5112, 5160, 5166, 5199, 5253, 5268, 5304, 5313, 5367, 5391, 5394, 5445, 5544, 5562, 5595, 5637, 5643, 5730,
    5748, 5826, 5871, 5877, 5892, 5916, 5985, 6000, 6030, 6051, 6054, 6081, 6096, 6162, 6213, 6219, 6222, 6249, 6252, 6258, 6318, 6381, 6435, 6489,
    6603, 6795, 6816])
_TPS_8K = np.array([
    34, 50, 209, 346, 413, 569, 595, 688, 790, 901, 1073, 1219, 1262, 1286, 1469, 1594, 1687, 1738, 1754, 1913, 2050, 2117, 2273, 2299, 2392, 2494,
    2605, 2777, 2923, 2966, 2990, 3173, 3298, 3391, 3442, 3458, 3617, 3754, 3821, 3977, 4003, 4096, 4198, 4309, 4481, 4627, 4670, 4694, 4877, 5002,
    5095, 5146, 5162, 5321, 5458, 5525, 5681, 5707, 5800, 5902, 6013, 6185, 6331, 6374, 6398, 6581, 6706, 6799])
# Symbol-interleaver address generators (4.3.4.2, F.3.1.1.2.3): feedback taps of R' and R bit position of R' bits Nr-2 ... 0
_PERMUTATION = {
    "2k": ((0, 3), (0, 7, 5, 1, 8, 2, 6, 9, 3, 4)),
    "4k": ((0, 2), (7, 10, 5, 8, 1, 2, 4, 9, 0, 3, 6)),
    "8k": ((0, 1, 4, 6), (5, 11, 3, 0, 10, 8, 6, 9, 2, 4, 1, 7)),
}
# fmt: on


@dataclass(frozen=True)
class DvbtConfig:
    """DVB-T transmission parameters; ``cell_id`` is the 16-bit identifier carried in TPS (4.6.2.10)."""

    mode: str = "8k"
    constellation: str = "64qam"
    code_rate: str = "2/3"
    guard: str = "1/4"
    bandwidth_mhz: int = 8
    cell_id: int = 0

    def __post_init__(self) -> None:
        """Validate against the options of the standard."""
        for name, table in (("mode", _MODES), ("constellation", _CONSTELLATIONS), ("code_rate", cc.DVB_PUNCTURE), ("guard", _GUARDS)):
            if getattr(self, name) not in table:
                raise ValueError(f"{name} must be one of {sorted(table)}")
        if self.bandwidth_mhz not in (5, 6, 7, 8):
            raise ValueError("bandwidth_mhz must be 5, 6, 7 or 8")
        if not 0 <= self.cell_id < 1 << 16:
            raise ValueError("cell_id must fit in 16 bits")

    @property
    def fft_len(self) -> int:
        """Useful symbol length in samples."""
        return _MODES[self.mode]

    @property
    def guard_len(self) -> int:
        """Guard interval in samples."""
        return self.fft_len // _GUARDS[self.guard]

    @property
    def symbol_len(self) -> int:
        """Whole symbol length in samples."""
        return self.fft_len + self.guard_len

    @property
    def sample_rate_hz(self) -> float:
        """Elementary rate ``1/T``."""
        return 8e6 * self.bandwidth_mhz / 7.0

    @property
    def num_carriers(self) -> int:
        """Transmitted carriers ``K``."""
        return 213 * self.fft_len // 256 + 1

    @property
    def data_carriers(self) -> int:
        """Useful data carriers per symbol."""
        return 1512 * self.fft_len // 2048

    @property
    def bits_per_cell(self) -> int:
        """Coded bits per data carrier."""
        return _CONSTELLATIONS[self.constellation]

    @property
    def packets_per_superframe(self) -> int:
        """RS packets in a super-frame (table 16)."""
        num, den = map(int, self.code_rate.split("/"))
        return _SUPERFRAME_SYMBOLS * self.data_carriers * self.bits_per_cell * num // (den * 8 * _RS_BYTES)

    @property
    def occupied_bandwidth_hz(self) -> float:
        """Spacing between the outer carriers."""
        return (self.num_carriers - 1) * self.sample_rate_hz / self.fft_len

    @property
    def useful_bitrate_bps(self) -> float:
        """MPEG-TS rate before RS coding (table 17)."""
        return self.packets_per_superframe * cc.TS_PACKET_BYTES * 8 * self.sample_rate_hz / (_SUPERFRAME_SYMBOLS * self.symbol_len)


@dataclass(frozen=True)
class _Layout:
    """Carrier roles of one mode."""

    reference: np.ndarray  # PRBS bit w_k of every carrier
    continual: np.ndarray
    tps: np.ndarray
    scattered: tuple[np.ndarray, ...]  # per symbol index mod 4
    data: tuple[np.ndarray, ...]
    permutation: np.ndarray = field(repr=False)


@lru_cache(maxsize=3)
def _layout(mode: str) -> _Layout:
    cfg = DvbtConfig(mode=mode)
    k = np.arange(cfg.num_carriers)
    continual, tps = (table[: np.searchsorted(table, k.size)] for table in (_CONTINUAL_8K, _TPS_8K))
    scattered = tuple(k[3 * phase :: 12] for phase in range(4))
    data = tuple(np.setdiff1d(k, np.concatenate([s, continual, tps]), assume_unique=False) for s in scattered)
    return _Layout(cc.lfsr_sequence((9, 11), (1,) * 11, k.size), continual, tps, scattered, data, _symbol_permutation(mode))


def _symbol_permutation(mode: str) -> np.ndarray:
    """Permutation ``H(q)`` of the native symbol interleaver."""
    taps, wires = _PERMUTATION[mode]
    width, r, out = len(wires), 0, []
    for i in range(_MODES[mode]):
        if i == 2:  # noqa: PLR2004
            r = 1
        elif i > 2:  # noqa: PLR2004
            r = (r >> 1) | ((sum(r >> t for t in taps) & 1) << (width - 1))
        h = ((i & 1) << width) | sum(((r >> (width - 1 - j)) & 1) << w for j, w in enumerate(wires))
        out.append(h)
    h = np.array(out)
    return h[h < DvbtConfig(mode=mode).data_carriers]


@lru_cache(maxsize=1)
def _dispersal() -> np.ndarray:
    """XOR mask of eight 188-byte packets including the sync inversion (4.3.1)."""
    prbs = np.packbits(cc.lfsr_sequence((14, 15), tuple(map(int, "000000010101001")), 15 + 1503 * 8)[15:])
    mask = np.concatenate([[0xFF], prbs]).astype(np.uint8).reshape(8, cc.TS_PACKET_BYTES)
    mask[1:, 0] = 0
    return mask


@lru_cache(maxsize=16)
def _cell_index(mode: str, bits_per_cell: int, odd: int) -> np.ndarray:
    """``index[cell, y]``: position in one symbol's coded bits of bit ``y`` of the data cell sent on the ``cell``-th data carrier."""
    v, n = bits_per_cell, DvbtConfig(mode=mode).data_carriers
    di = np.arange(n * v)
    stream = (di % v) // (v // 2) + 2 * (di % (v // 2))
    source = np.empty((v, n), dtype=np.int64)
    source[stream, di // v] = di
    w = np.arange(n)
    words = np.stack([source[e, w - w % _BIT_BLOCK + (w % _BIT_BLOCK + _BIT_INTERLEAVE[e]) % _BIT_BLOCK] for e in range(v)], axis=1)
    h = _layout(mode).permutation
    if odd:
        return words[h]
    out = np.empty_like(words)
    out[h] = words
    return out


def _tps_block(cfg: DvbtConfig, frame: int) -> np.ndarray:
    """The 68 TPS bits of ``frame`` (0..3) in a super-frame; bit 0 is the DBPSK initialisation bit."""
    sync = _SYNC_ODD if frame % 2 == 0 else 1 - _SYNC_ODD
    length = 31 if cfg.cell_id else 23
    fields = [(length, 6), (frame, 2), (tuple(_CONSTELLATIONS).index(cfg.constellation), 2), (0, 3), (tuple(cc.DVB_PUNCTURE).index(cfg.code_rate), 3), (0, 3), (tuple(_GUARDS).index(cfg.guard), 2)]
    info = [int(b) for value, width in fields for b in f"{value:0{width}b}"]
    cell = (cfg.cell_id >> 8) if frame % 2 == 0 else cfg.cell_id & 0xFF
    info += [*_TPS_MODE[cfg.mode], *map(int, f"{cell:08b}"), *(0,) * 6]
    body = np.concatenate([sync, np.array(info, dtype=np.uint8)])
    return np.concatenate([[0], body, cc.bch_parity(body, _BCH_POLY)]).astype(np.uint8)


def _outer_encode(packets: np.ndarray, first_index: int) -> np.ndarray:
    """Randomised and RS-coded packets; ``first_index`` is the absolute packet count that sets the 8-packet phase."""
    phase = (first_index + np.arange(len(packets))) % 8
    return cc.rs_encode(packets ^ _dispersal()[phase], _RS_PARITY)


class DvbtSource(cc.FramedSource):
    """Continuous DVB-T transmission; one frame is one super-frame (272 symbols) with fresh transport packets.

    ``ts_packets(k)`` gives the packets of super-frame ``k`` (packet ``i`` enters the RS coder as absolute packet
    ``k * packets_per_superframe + i``; the outer interleaver delays the last bytes by 11 packets).
    """

    def __init__(self, config: DvbtConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or DvbtConfig()
        self.seed = int(seed)
        self.sample_rate_hz = self.config.sample_rate_hz
        self.frame_len = _SUPERFRAME_SYMBOLS * self.config.symbol_len

    def ts_packets(self, superframe: int) -> np.ndarray:
        """Transport packets ``(packets_per_superframe, 188)`` fed to super-frame ``superframe``."""
        return cc.random_ts_packets(self.seed, superframe, self.config.packets_per_superframe)

    def cells(self, superframe: int) -> np.ndarray:
        """Frequency-domain cells ``(272, K)`` of one super-frame."""
        cfg, lay = self.config, _layout(self.config.mode)
        per = cfg.packets_per_superframe
        warmup = _FORNEY_PACKETS + 1  # the extra packet supplies the convolutional-encoder memory
        previous = self.ts_packets(superframe - 1)[-warmup:]
        rs = _outer_encode(np.concatenate([previous, self.ts_packets(superframe)]), superframe * per - warmup)
        stream = np.unpackbits(cc.forney_interleave(rs.reshape(-1), *_FORNEY, history=_FORNEY_PACKETS * _RS_BYTES))
        head = 8 * _RS_BYTES
        coded = cc.puncture(cc.convolutional_encode(stream[head:], cc.DVB_POLYS, memory=stream[head - 6 : head]), np.array(cc.DVB_PUNCTURE[cfg.code_rate]))
        coded = coded.reshape(_SUPERFRAME_SYMBOLS, -1)

        grid = np.zeros((_SUPERFRAME_SYMBOLS, cfg.num_carriers), dtype=np.complex64)
        sign = 1.0 - 2.0 * lay.reference
        for odd in (0, 1):
            data = cc.gray_qam(coded[odd::2][:, _cell_index(cfg.mode, cfg.bits_per_cell, odd)], cfg.bits_per_cell).reshape(-1, cfg.data_carriers)
            for half in (0, 1):
                phase = odd + 2 * half
                rows = np.arange(phase, _SUPERFRAME_SYMBOLS, 4)
                grid[rows[:, None], lay.data[phase]] = data[half::2]
                grid[rows[:, None], lay.scattered[phase]] = _PILOT_AMP * sign[lay.scattered[phase]]
        grid[:, lay.continual] = _PILOT_AMP * sign[lay.continual]
        for frame in range(4):
            dbpsk = 1.0 - 2.0 * (np.cumsum(_tps_block(cfg, frame)) & 1)
            grid[frame * _SYMBOLS_PER_FRAME : (frame + 1) * _SYMBOLS_PER_FRAME, lay.tps] = dbpsk[:, None] * sign[lay.tps]
        return grid

    def _render(self, frame_index: int) -> np.ndarray:
        cfg = self.config
        spec = np.zeros((_SUPERFRAME_SYMBOLS, cfg.fft_len), dtype=np.complex64)
        bins = (np.arange(cfg.num_carriers) - (cfg.num_carriers - 1) // 2) % cfg.fft_len
        spec[:, bins] = self.cells(frame_index)
        pilots = cfg.num_carriers - cfg.data_carriers - _layout(cfg.mode).tps.size
        power = cfg.num_carriers + pilots * (_PILOT_AMP**2 - 1.0)
        x = sp_fft.ifft(spec, axis=1, overwrite_x=True) * np.float32(cfg.fft_len / np.sqrt(power))
        return np.concatenate([x[:, -cfg.guard_len :], x], axis=1).reshape(-1)


def modulate_dvbt(config: DvbtConfig | None = None, num_superframes: int = 1, *, seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)`` for ``num_superframes`` consecutive super-frames starting at packet 0.

    ``truth["ts_packets"]`` holds every transport packet that entered the coder; the last 11 leave the outer interleaver
    only in the following super-frame.
    """
    if num_superframes < 1:
        raise ValueError("num_superframes must be at least 1")
    src = DvbtSource(config, seed=seed)
    cfg = src.config
    truth = {
        "ts_packets": np.concatenate([src.ts_packets(k) for k in range(num_superframes)]),
        "packets_per_superframe": cfg.packets_per_superframe,
        "symbol_len": cfg.symbol_len,
        "superframe_len": src.frame_len,
        "tps_bits": np.stack([_tps_block(cfg, f) for f in range(4)]),
        "occupied_bandwidth_hz": cfg.occupied_bandwidth_hz,
        "useful_bitrate_bps": cfg.useful_bitrate_bps,
    }
    return np.concatenate([src.frame(k) for k in range(num_superframes)]), cfg.sample_rate_hz, truth


# --- Receiver ----------------------------------------------------------------------------------------------------------


def _tps_field(block: np.ndarray, first: int, last: int) -> int:
    """Value of TPS bits ``s_first ... s_last``; ``block`` starts at ``s_1``."""
    return int("".join(map(str, block[first - 1 : last])), 2)


def _decode_tps(y: np.ndarray, lay: _Layout) -> tuple[int, dict[str, Any]]:
    """Locate the frame from TPS; returns ``(symbol index of row 0 in its super-frame, decoded parameters)``."""
    diff = np.sum(y[1:, lay.tps] * np.conj(y[:-1, lay.tps]), axis=1).real
    bits = (diff < 0).astype(np.uint8)  # bits[i] is carried by symbol i + 1
    for i in range(bits.size - 67 + 1):
        block = bits[i : i + 67]
        inverted = np.array_equal(block[:16], 1 - _SYNC_ODD)
        if (inverted or np.array_equal(block[:16], _SYNC_ODD)) and np.array_equal(cc.bch_parity(block[:53], _BCH_POLY), block[53:]):
            frame = _tps_field(block, 23, 24)
            info = {
                "frame": frame,
                "constellation": tuple(_CONSTELLATIONS)[_tps_field(block, 25, 26)],
                "code_rate": tuple(cc.DVB_PUNCTURE)[_tps_field(block, 30, 32)],
                "guard": tuple(_GUARDS)[_tps_field(block, 36, 37)],
                "mode": {v: k for k, v in _TPS_MODE.items()}[(int(block[37]), int(block[38]))],
                "cell_id_byte": _tps_field(block, 40, 47),
            }
            return (frame * _SYMBOLS_PER_FRAME - i) % _SUPERFRAME_SYMBOLS, info
    raise ValueError("no valid TPS block found: at least 68 error-free symbols are needed")


def demodulate_dvbt(iq: np.ndarray, config: DvbtConfig) -> dict[str, Any]:
    """Blind-timing reference receiver for IQ at ``config.sample_rate_hz``.

    Handles any start sample, carrier offsets up to +/-32 carrier spacings, and static multipath inside the guard interval;
    it does not track sample-clock error or fast fading. Needs at least 69 whole symbols (one TPS block) and enough bits for one packet
    beyond the interleaver delay. Returns ``ts_packets``, ``packet_index`` (absolute index modulo
    ``packets_per_superframe`` of the first one), ``rs_corrected`` (bytes per packet, -1 if uncorrectable), ``mer_db``,
    ``cfo_hz``, ``start_sample`` and ``tps``.
    """
    cfg, lay = config, _layout(config.mode)
    iq = np.asarray(iq)
    start, frac = cc.guard_timing(iq, cfg.fft_len, cfg.guard_len)
    n, back = cfg.fft_len, cfg.guard_len // 4  # FFT window opened a quarter guard early to keep clear of the next symbol
    rows = (len(iq) - start) // cfg.symbol_len
    if rows <= _SYMBOLS_PER_FRAME:
        raise ValueError("capture must contain at least 69 whole symbols")
    t = np.arange(start, start + rows * cfg.symbol_len)
    x = (iq[t] * np.exp(-2j * np.pi * frac / n * t)).reshape(rows, cfg.symbol_len)[:, cfg.guard_len - back : cfg.guard_len - back + n]
    spec = sp_fft.fft(x, axis=1)
    centre = np.arange(cfg.num_carriers) - (cfg.num_carriers - 1) // 2
    head = spec[:64]
    score = [np.abs(np.sum(head[1:, (centre[lay.continual] + s) % n] * np.conj(head[:-1, (centre[lay.continual] + s) % n]))) for s in range(-32, 33)]
    shift = int(np.argmax(score)) - 32
    y = spec[:, (centre + shift) % n] * np.exp(-2j * np.pi * shift * cfg.guard_len / n * np.arange(rows))[:, None]
    first, tps = _decode_tps(y, lay)
    for name in ("constellation", "code_rate", "guard", "mode"):
        if tps[name] != getattr(cfg, name):
            raise ValueError(f"TPS signals {name}={tps[name]}, configuration says {getattr(cfg, name)}")
    y *= np.exp(-1j * np.angle(np.sum(y[:, lay.continual] * np.conj(y[:1, lay.continual]), axis=1)))[:, None]  # common phase
    channel = cc.scattered_channel(y, first, _PILOT_AMP * (1.0 - 2.0 * lay.reference), cfg.guard_len / n)
    eq, gain = y / channel, np.abs(channel) ** 2

    v = cfg.bits_per_cell
    soft = np.empty((rows, cfg.data_carriers * v), dtype=np.float32)
    data = np.empty((rows, cfg.data_carriers), dtype=np.complex128)
    for r in range(rows):
        sym = first + r
        carriers = lay.data[sym % 4]
        data[r] = eq[r, carriers]
        soft[r, _cell_index(cfg.mode, v, sym % 2)] = cc.qam_llr(data[r], v, gain[r, carriers])
    decided = cc.gray_qam(cc.qam_llr(data.reshape(-1), v) < 0, v)
    pattern = np.array(cc.DVB_PUNCTURE[cfg.code_rate])
    steps = soft.size * len(pattern) // int(pattern.sum())
    bits = cc.viterbi_decode(cc.depuncture(soft.reshape(-1), pattern, steps), cc.DVB_POLYS, start_state=0 if first == 0 and start == 0 else None)

    info_bits_per_symbol = steps // rows
    offset = first * info_bits_per_symbol
    skip = -offset % (8 * _RS_BYTES)  # to the next packet boundary, which also lies on interleaver branch 0
    stream = np.packbits(bits[skip : skip + (bits.size - skip) // (8 * _RS_BYTES) * 8 * _RS_BYTES])
    if stream.size <= _FORNEY_PACKETS * _RS_BYTES:
        raise ValueError("capture is shorter than the outer-interleaver delay")
    packets, corrected = cc.rs_decode(cc.deconvolve_interleave(stream, *_FORNEY).reshape(-1, _RS_BYTES), _RS_PARITY)
    phase = int(np.argmax([np.sum(packets[p::8, 0] == cc.TS_SYNC_BYTE ^ 0xFF) for p in range(8)]))  # inverted sync marks packet 0 of 8
    packets = packets ^ _dispersal()[(np.arange(len(packets)) - phase) % 8]
    return {
        "ts_packets": packets,
        "packet_index": (offset + skip) // (8 * _RS_BYTES) % cfg.packets_per_superframe,
        "rs_corrected": corrected,
        "mer_db": cc.mer_db(data.reshape(-1), decided),
        "cfo_hz": (shift + frac) * cfg.sample_rate_hz / n,
        "start_sample": start,
        "tps": tps,
    }
