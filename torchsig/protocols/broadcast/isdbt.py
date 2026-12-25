"""ISDB-T transmitter and reference receiver, 13 segments in transmission mode 3 (ARIB STD-B31 version 1.6-E2, chapter 3).

Implemented: up to three hierarchical layers with coherent modulation (QPSK/16QAM/64QAM), partial reception ("one-seg"), RS(204,188),
per-layer energy dispersal, byte interleaving and punctured K=7 code (3.3-3.8), all delay adjustments, bit interleaving and mapping
(3.9), time, inter-segment, rotation and randomising interleavers (3.11), scattered/continual pilots, TMCC with the shortened
(184,102) difference-set code and AC1 carriers with stuffing bits (3.12-3.15).

Omitted: modes 1 and 2, DQPSK segments, the re-multiplexer (each layer carries its own transport stream instead of sharing one with
null packets), parameter switching, AC payload and the emission filter of 4.4.

IQ is centred on carrier 2808 at the IFFT rate 512/63 MHz with unit mean power. The channel centre of the Japanese plan lies 1/7 MHz
above the nominal 6 MHz channel centre (see :func:`torchsig.protocols.broadcast.bands.isdbt_channel_hz`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import fft as sp_fft

from torchsig.protocols.broadcast import _coding as cc
from torchsig.sessions.clock import derive_seed

__all__ = ["ISDBT_SAMPLE_RATE_HZ", "IsdbtConfig", "IsdbtLayer", "IsdbtSource", "demodulate_isdbt", "modulate_isdbt"]

ISDBT_SAMPLE_RATE_HZ = 512e6 / 63
_FFT = 8192
_SYMBOLS = 204
_SEGMENTS = 13
_SEGMENT_DATA = 384
_SEGMENT_CARRIERS = 432
_CARRIERS = _SEGMENTS * _SEGMENT_CARRIERS + 1
_BOOST = 4.0 / 3.0  # pilots, TMCC and AC
_RS_BYTES = 204
_RS_PARITY = 16
_FORNEY = (12, 17)
_FORNEY_PACKETS = 11
_BIT_DELAY = 120  # longest bit-interleaver branch [carrier symbols]
_TIME_STEP, _TIME_SPAN = 5, 96
_TIME_ADJUST = {0: 0, 1: 109, 2: 14, 4: 28}  # table 3-12, mode 3 [symbols]
_GUARDS = {"1/32": 32, "1/16": 16, "1/8": 8, "1/4": 4}
_CONSTELLATIONS = {"qpsk": 2, "16qam": 4, "64qam": 6}
_TMCC_MODULATION = {"qpsk": 1, "16qam": 2, "64qam": 3}
_SEGMENT_ORDER = np.array([11, 9, 7, 5, 3, 1, 0, 2, 4, 6, 8, 10, 12])  # segment numbers in ascending frequency (fig. 3-32)
_TMCC_SYNC = np.array([int(b) for b in "0011010111101110"], dtype=np.uint8)
_TMCC_POLY = sum(1 << e for e in (82, 77, 76, 71, 67, 66, 56, 52, 48, 40, 36, 34, 24, 22, 18, 10, 4, 0))
_TMCC_INFO = 102
# fmt: off
_AC1 = np.array([  # table 3-15 (c); columns in ascending frequency
    (10, 20, 4, 98, 11, 76, 7, 61, 35, 8, 53, 74, 40),
    (28, 40, 89, 101, 101, 97, 89, 100, 79, 64, 83, 100, 89),
    (161, 182, 148, 118, 128, 112, 206, 119, 184, 115, 169, 143, 116),
    (191, 208, 197, 136, 148, 197, 209, 209, 205, 197, 208, 187, 172),
    (277, 251, 224, 269, 290, 256, 226, 236, 220, 314, 227, 292, 223),
    (316, 295, 280, 299, 316, 305, 244, 256, 305, 317, 317, 313, 305),
    (335, 400, 331, 385, 359, 332, 377, 398, 364, 334, 344, 328, 422),
    (425, 421, 413, 424, 403, 388, 407, 424, 413, 352, 364, 413, 425),
])
_TMCC = np.array([
    (70, 44, 83, 23, 86, 31, 101, 17, 49, 85, 25, 47, 61),
    (133, 155, 169, 178, 152, 191, 131, 194, 139, 209, 125, 157, 193),
    (233, 265, 301, 241, 263, 277, 286, 260, 299, 239, 302, 247, 317),
    (410, 355, 425, 341, 373, 409, 349, 371, 385, 394, 368, 407, 347),
])
_RANDOMISE = np.array([  # table 3-13 (c): carrier on which rotated data symbol i is sent
    62, 13, 371, 11, 285, 336, 365, 220, 226, 92, 56, 46, 120, 175, 298, 352, 172, 235, 53, 164, 368, 187, 125, 82, 5, 45, 173, 258, 135, 182,
    141, 273, 126, 264, 286, 88, 233, 61, 249, 367, 310, 179, 155, 57, 123, 208, 14, 227, 100, 311, 205, 79, 184, 185, 328, 77, 115, 277, 112, 20,
    199, 178, 143, 152, 215, 204, 139, 234, 358, 192, 309, 183, 81, 129, 256, 314, 101, 43, 97, 324, 142, 157, 90, 214, 102, 29, 303, 363, 261,
    31, 22, 52, 305, 301, 293, 177, 116, 296, 85, 196, 191, 114, 58, 198, 16, 167, 145, 119, 245, 113, 295, 193, 232, 17, 108, 283, 246, 64, 237,
    189, 128, 373, 302, 320, 239, 335, 356, 39, 347, 351, 73, 158, 276, 243, 99, 38, 287, 3, 330, 153, 315, 117, 289, 213, 210, 149, 383, 337,
    339, 151, 241, 321, 217, 30, 334, 161, 322, 49, 176, 359, 12, 346, 60, 28, 229, 265, 288, 225, 382, 59, 181, 170, 319, 341, 86, 251, 133, 344,
    361, 109, 44, 369, 268, 257, 323, 55, 317, 381, 121, 360, 260, 275, 190, 19, 63, 18, 248, 9, 240, 211, 150, 230, 332, 231, 71, 255, 350, 355,
    83, 87, 154, 218, 138, 269, 348, 130, 160, 278, 377, 216, 236, 308, 223, 254, 25, 98, 300, 201, 137, 219, 36, 325, 124, 66, 353, 169, 21, 35,
    107, 50, 106, 333, 326, 262, 252, 271, 263, 372, 136, 0, 366, 206, 159, 122, 188, 6, 284, 96, 26, 200, 197, 186, 345, 340, 349, 103, 84, 228,
    212, 2, 67, 318, 1, 74, 342, 166, 194, 33, 68, 267, 111, 118, 140, 195, 105, 202, 291, 259, 23, 171, 65, 281, 24, 165, 8, 94, 222, 331, 34,
    238, 364, 376, 266, 89, 80, 253, 163, 280, 247, 4, 362, 379, 290, 279, 54, 78, 180, 72, 316, 282, 131, 207, 343, 370, 306, 221, 132, 7, 148,
    299, 168, 224, 48, 47, 357, 313, 75, 104, 70, 147, 40, 110, 374, 69, 146, 37, 375, 354, 174, 41, 32, 304, 307, 312, 15, 272, 134, 242, 203,
    209, 380, 162, 297, 327, 10, 93, 42, 250, 156, 338, 292, 144, 378, 294, 329, 127, 270, 76, 95, 91, 244, 274, 27, 51,
])
# fmt: on


@dataclass(frozen=True)
class IsdbtLayer:
    """Hierarchical layer: number of segments, carrier modulation, inner code rate and time-interleaving length ``I``."""

    segments: int
    constellation: str = "64qam"
    code_rate: str = "3/4"
    interleave: int = 2

    def __post_init__(self) -> None:
        """Reject values without a TMCC code point."""
        if not 1 <= self.segments <= _SEGMENTS or self.constellation not in _CONSTELLATIONS or self.code_rate not in cc.DVB_PUNCTURE or self.interleave not in _TIME_ADJUST:
            raise ValueError(f"unsupported ISDB-T layer {self}")

    @property
    def bits_per_cell(self) -> int:
        """Coded bits per carrier symbol."""
        return _CONSTELLATIONS[self.constellation]

    @property
    def packets_per_frame(self) -> int:
        """Transport packets carried in one 204-symbol OFDM frame."""
        num, den = map(int, self.code_rate.split("/"))
        return _SEGMENT_DATA * self.segments * _SYMBOLS * self.bits_per_cell * num // (den * 8 * _RS_BYTES)


@dataclass(frozen=True)
class IsdbtConfig:
    """Guard interval and hierarchical layers A, B, C (13 segments in total); the default is a one-seg plus HDTV multiplex."""

    guard: str = "1/8"
    layers: tuple[IsdbtLayer, ...] = (IsdbtLayer(1, "qpsk", "2/3", 4), IsdbtLayer(12, "64qam", "3/4", 2))
    partial_reception: bool = True

    def __post_init__(self) -> None:
        """Validate the segment allocation."""
        if self.guard not in _GUARDS:
            raise ValueError(f"guard must be one of {tuple(_GUARDS)}")
        if not 1 <= len(self.layers) <= 3 or sum(x.segments for x in self.layers) != _SEGMENTS:  # noqa: PLR2004
            raise ValueError("one to three layers must share exactly 13 segments")
        if self.partial_reception and self.layers[0].segments != 1:
            raise ValueError("partial reception requires layer A to be segment 0 alone")

    @property
    def guard_len(self) -> int:
        """Guard interval [samples]."""
        return _FFT // _GUARDS[self.guard]

    @property
    def symbol_len(self) -> int:
        """Symbol length with guard interval [samples]."""
        return _FFT + self.guard_len

    @property
    def occupied_bandwidth_hz(self) -> float:
        """Width of the 5617 carriers [Hz]."""
        return _CARRIERS * ISDBT_SAMPLE_RATE_HZ / _FFT

    def useful_bitrate_bps(self, layer: int) -> float:
        """Transport-stream rate of one layer [bit/s] (table 3-3)."""
        return self.layers[layer].packets_per_frame * cc.TS_PACKET_BYTES * 8 * ISDBT_SAMPLE_RATE_HZ / (_SYMBOLS * self.symbol_len)


@dataclass(frozen=True)
class _Layout:
    """Reference signs and carrier roles; ``data[n mod 4][i]`` is the carrier of combined data symbol ``i``."""

    sign: np.ndarray
    tmcc: np.ndarray
    ac: np.ndarray
    data: tuple[np.ndarray, ...]


@lru_cache(maxsize=2)
def _layout(partial_reception: bool) -> _Layout:
    base = _SEGMENT_CARRIERS * np.argsort(_SEGMENT_ORDER)  # first carrier of segment 0..12
    tmcc = np.sort((_TMCC + _SEGMENT_CARRIERS * np.arange(_SEGMENTS)).ravel())
    ac = np.sort((_AC1 + _SEGMENT_CARRIERS * np.arange(_SEGMENTS)).ravel())
    flat = np.arange(_SEGMENTS * _SEGMENT_DATA)
    first = 1 if partial_reception else 0  # segment 0 keeps out of the inter-segment interleaver
    swapped = np.concatenate([flat[: first * _SEGMENT_DATA].reshape(first, _SEGMENT_DATA), flat[first * _SEGMENT_DATA :].reshape(_SEGMENT_DATA, -1).T])
    data = []
    for phase in range(4):
        carrier = np.empty(flat.size, dtype=np.int64)
        for seg in range(_SEGMENTS):
            absolute = base[seg] + np.arange(_SEGMENT_CARRIERS)
            free = np.setdiff1d(absolute, np.concatenate([absolute[3 * phase :: 12], tmcc, ac]))
            carrier[np.roll(swapped[seg], -seg)] = free[_RANDOMISE]
        data.append(carrier)
    return _Layout(1.0 - 2.0 * cc.lfsr_sequence((9, 11), (1,) * 11, _CARRIERS), tmcc, ac, tuple(data))


@lru_cache(maxsize=8)
def _dispersal(packets: int) -> np.ndarray:
    """XOR mask ``(packets, 204)`` of one frame; packets are ordered information, parity, next sync byte (left clear)."""
    period = cc.lfsr_sequence((14, 15), tuple(map(int, "000000010101001")), 15 + 0x7FFF)[15:]
    mask = np.packbits(np.resize(period, packets * _RS_BYTES * 8)).reshape(packets, _RS_BYTES)
    mask[:, -1] = 0
    return mask


def _bit_delays(bits_per_cell: int) -> np.ndarray:
    """Bit-interleaver delay of each mapper input [carrier symbols]."""
    return _BIT_DELAY * np.arange(bits_per_cell) // (bits_per_cell - 1)


def _time_delays(layer: IsdbtLayer) -> np.ndarray:
    """Delay adjustment plus time-interleaver delay of each data carrier of the layer [symbols]."""
    one = _TIME_ADJUST[layer.interleave] + layer.interleave * (np.arange(_SEGMENT_DATA) * _TIME_STEP % _TIME_SPAN)
    return np.tile(one, layer.segments)


def _tmcc_bits(cfg: IsdbtConfig, frame: int) -> np.ndarray:
    """TMCC bits B0..B203 of an OFDM frame; B0 is the differential reference."""
    info = [0, 0, 1, 1, 1, 1, 0, int(cfg.partial_reception)]
    for i in range(3):
        if i < len(cfg.layers):
            x = cfg.layers[i]
            word = f"{_TMCC_MODULATION[x.constellation]:03b}{tuple(cc.DVB_PUNCTURE).index(x.code_rate):03b}{tuple(_TIME_ADJUST).index(x.interleave):03b}{x.segments:04b}"
            info += map(int, word)
        else:
            info += [1] * 13
    info = np.array(info + [1] * (_TMCC_INFO - len(info)), dtype=np.uint8)  # no next information, reserved bits set
    return np.concatenate([[0], _TMCC_SYNC ^ (frame & 1), [0, 0, 0], info, cc.bch_parity(info, _TMCC_POLY)]).astype(np.uint8)


class IsdbtSource(cc.FramedSource):
    """Continuous ISDB-T transmission; one frame is 204 OFDM symbols.

    ``ts_packets(layer, k)`` are the packets entering the energy dispersal of that layer in frame ``k``. The standard's delay
    adjustments bring the last of them on air about three frames later. Each layer has its own packet stream.
    """

    def __init__(self, config: IsdbtConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or IsdbtConfig()
        self.seed = int(seed)
        self.sample_rate_hz = ISDBT_SAMPLE_RATE_HZ
        self.frame_len = _SYMBOLS * self.config.symbol_len
        self._cells: dict[tuple[int, int], np.ndarray] = {}

    def ts_packets(self, layer: int, frame: int) -> np.ndarray:
        """Transport packets ``(packets_per_frame, 188)`` of one layer."""
        sub = derive_seed(self.seed, "isdbt", "layer", layer)
        return cc.random_ts_packets(sub, frame, self.config.layers[layer].packets_per_frame, pid=0x100 + layer)

    def _coded_words(self, layer: int, frame: int) -> np.ndarray:
        """Punctured inner-code output of one frame as ``(cells, bits_per_cell)``."""
        cfg = self.config.layers[layer]
        rs = [np.roll(cc.rs_encode(self.ts_packets(layer, k), _RS_PARITY), -1, axis=1) ^ _dispersal(cfg.packets_per_frame) for k in (frame - 1, frame)]
        # delay adjustment plus interleaver last one frame: the interleaver takes packets N - 11 late
        entering = np.concatenate([rs[0], rs[1][:_FORNEY_PACKETS]]).reshape(-1)
        stream = np.unpackbits(cc.forney_interleave(entering, *_FORNEY, history=_FORNEY_PACKETS * _RS_BYTES))
        # the byte before a frame boundary is always a sync byte, so the encoder memory is known
        memory = np.unpackbits(np.array([cc.TS_SYNC_BYTE], dtype=np.uint8))[2:]
        coded = cc.convolutional_encode(stream, cc.DVB_POLYS, memory=memory)
        return cc.puncture(coded, np.array(cc.DVB_PUNCTURE[cfg.code_rate])).reshape(-1, cfg.bits_per_cell)

    def _layer_cells(self, layer: int, frame: int) -> np.ndarray:
        """Bit-interleaved, mapped cells ``(204, 384 * segments)`` before time interleaving."""
        key = (layer, frame)
        if key not in self._cells:
            cfg = self.config.layers[layer]
            two_symbols = 2 * _SEGMENT_DATA * cfg.segments  # delay adjustment plus bit interleaver
            words = np.concatenate([self._coded_words(layer, frame - 1)[-two_symbols:], self._coded_words(layer, frame)])
            index = np.arange(len(words) - two_symbols)[:, None] + _BIT_DELAY - _bit_delays(cfg.bits_per_cell)
            bits = np.take_along_axis(words, index, axis=0)
            self._cells[key] = cc.gray_qam(bits, cfg.bits_per_cell).astype(np.complex64).reshape(_SYMBOLS, -1)
            for old in [k for k in self._cells if k[0] == layer and abs(k[1] - frame) > 2]:  # noqa: PLR2004
                del self._cells[old]
        return self._cells[key]

    def cells(self, frame: int) -> np.ndarray:
        """Frequency-domain cells ``(204, 5617)`` of one OFDM frame, ascending frequency."""
        cfg, lay = self.config, _layout(self.config.partial_reception)
        parts = []
        for i, layer in enumerate(cfg.layers):
            delay = _time_delays(layer)
            back = -(-int(delay.max()) // _SYMBOLS)
            past = np.concatenate([self._layer_cells(i, k) for k in range(frame - back, frame + 1)])
            parts.append(np.take_along_axis(past, np.arange(_SYMBOLS)[:, None] + back * _SYMBOLS - delay, axis=0))
        data = np.concatenate(parts, axis=1)
        grid = np.zeros((_SYMBOLS, _CARRIERS), dtype=np.complex64)
        pilot = _BOOST * lay.sign
        for phase in range(4):
            rows = np.arange(phase, _SYMBOLS, 4)[:, None]
            grid[rows, lay.data[phase]] = data[phase::4]
            grid[phase::4, 3 * phase :: 12] = pilot[3 * phase :: 12]
        grid[:, -1] = pilot[-1]
        grid[:, lay.tmcc] = (1.0 - 2.0 * (np.cumsum(_tmcc_bits(cfg, frame)) & 1))[:, None] * pilot[lay.tmcc]
        grid[:, lay.ac] = (1.0 - 2.0 * (np.arange(_SYMBOLS) & 1))[:, None] * pilot[lay.ac]  # stuffing ones, DBPSK
        return grid

    def _render(self, frame_index: int) -> np.ndarray:
        spec = np.zeros((_SYMBOLS, _FFT), dtype=np.complex64)
        spec[:, np.arange(_CARRIERS) - _CARRIERS // 2] = self.cells(frame_index)
        data = _SEGMENTS * _SEGMENT_DATA
        x = sp_fft.ifft(spec, axis=1, overwrite_x=True) * np.float32(_FFT / np.sqrt(data + (_CARRIERS - data) * _BOOST**2))
        return np.concatenate([x[:, -self.config.guard_len :], x], axis=1).reshape(-1)


def modulate_isdbt(config: IsdbtConfig | None = None, num_frames: int = 1, *, seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)`` for OFDM frames 0..num_frames-1.

    ``truth["ts_packets"][layer]`` starts with the packets of frame ``truth["first_ts_frame"]`` (-3), the earliest ones still on
    air in frame 0.
    """
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1")
    src = IsdbtSource(config, seed=seed)
    cfg = src.config
    first = -3
    truth = {
        "ts_packets": [np.concatenate([src.ts_packets(i, k) for k in range(first, num_frames)]) for i in range(len(cfg.layers))],
        "first_ts_frame": first,
        "tmcc_bits": _tmcc_bits(cfg, 0),
        "symbol_len": cfg.symbol_len,
        "frame_len": src.frame_len,
        "occupied_bandwidth_hz": cfg.occupied_bandwidth_hz,
    }
    return np.concatenate([src.frame(k) for k in range(num_frames)]), ISDBT_SAMPLE_RATE_HZ, truth


# --- Receiver ------------------------------------------------------------------------------------------------------------


def _find_tmcc(bits: np.ndarray) -> tuple[int, int]:
    """Row of the symbol that carries B0 and the frame parity, from differentially decoded TMCC bits (``bits[r]`` is row ``r``)."""
    for r in range(bits.size - _SYMBOLS + 1):
        word = bits[r : r + _SYMBOLS]
        parity = int(word[1] ^ _TMCC_SYNC[0])
        if np.array_equal(word[1:17] ^ parity, _TMCC_SYNC) and np.array_equal(cc.bch_parity(word[20 : 20 + _TMCC_INFO], _TMCC_POLY), word[20 + _TMCC_INFO :]):
            return r, parity
    raise ValueError("no error-free TMCC frame found")


def _decode_layer(cells: np.ndarray, gain: np.ndarray, layer: IsdbtLayer) -> tuple[np.ndarray, np.ndarray]:
    """Packets and corrected-byte counts from frame-aligned ``(symbols, 384 * segments)`` cells of one layer."""
    v, delay = layer.bits_per_cell, _time_delays(layer)
    usable = len(cells) - int(delay.max())
    if usable <= 2:  # noqa: PLR2004
        raise ValueError("capture is shorter than the time interleaver")
    index = np.arange(usable)[:, None] + delay
    soft = cc.qam_llr(np.take_along_axis(cells, index, axis=0).reshape(-1), v, np.take_along_axis(gain, index, axis=0).reshape(-1))
    two_symbols = 2 * _SEGMENT_DATA * layer.segments
    words = np.take_along_axis(soft, np.arange(len(soft) - two_symbols)[:, None] + two_symbols - _BIT_DELAY + _bit_delays(v), axis=0)
    pattern = np.array(cc.DVB_PUNCTURE[layer.code_rate])
    packets = words.size * len(pattern) // int(pattern.sum()) // (8 * _RS_BYTES)
    steps = packets * 8 * _RS_BYTES
    if packets <= _FORNEY_PACKETS:
        raise ValueError("capture is shorter than the byte interleaver")
    llr = cc.depuncture(words.reshape(-1)[: -(-steps * int(pattern.sum()) // len(pattern))], pattern, steps)
    stream = np.packbits(cc.viterbi_decode(llr, cc.DVB_POLYS))
    rows = cc.deconvolve_interleave(stream, *_FORNEY).reshape(-1, _RS_BYTES)
    per_frame = layer.packets_per_frame
    clear = rows ^ _dispersal(per_frame)[(np.arange(len(rows)) + _FORNEY_PACKETS) % per_frame]
    return cc.rs_decode(np.roll(clear, 1, axis=1), _RS_PARITY)


def demodulate_isdbt(iq: np.ndarray, config: IsdbtConfig) -> dict[str, Any]:
    """Reference receiver for IQ at ``ISDBT_SAMPLE_RATE_HZ`` with any start sample.

    Handles carrier offsets up to +/-32 carrier spacings and static multipath inside the guard interval. Needs one whole OFDM
    frame after the first frame start plus the time-interleaver span of each layer. Returns ``layers`` (list of dicts
    with ``ts_packets`` and ``rs_corrected``), ``packet_index`` (index of each layer's first packet inside its transport
    frame), ``tmcc_bits``, ``mer_db``, ``cfo_hz`` and ``start_sample``.
    """
    cfg, lay = config, _layout(config.partial_reception)
    iq = np.asarray(iq)
    g = cfg.guard_len
    start, frac = cc.guard_timing(iq, _FFT, g)
    rows, back = (len(iq) - start) // cfg.symbol_len, g // 4
    if rows < _SYMBOLS:
        raise ValueError("capture must contain at least one whole OFDM frame")
    t = np.arange(start, start + rows * cfg.symbol_len)
    x = (iq[t] * np.exp(-2j * np.pi * frac / _FFT * t)).reshape(rows, cfg.symbol_len)[:, g - back : g - back + _FFT]
    spec = sp_fft.fft(x, axis=1)
    centre = np.arange(_CARRIERS) - _CARRIERS // 2

    def step(s: int) -> np.ndarray:
        tmcc = spec[:, (centre[lay.tmcc] + s) % _FFT]
        return np.sum(tmcc[1:] * np.conj(tmcc[:-1]), axis=1)

    shift = int(np.argmax([np.abs(step(s)).sum() for s in range(-32, 33)])) - 32
    y = spec[:, (centre + shift) % _FFT] * np.exp(-2j * np.pi * shift * g / _FFT * np.arange(rows))[:, None]
    flips = np.sign(np.sum(y[1:, lay.tmcc] * np.conj(y[:-1, lay.tmcc]), axis=1).real)
    first_row, parity = _find_tmcc(np.concatenate([[0], (flips < 0).astype(np.uint8)]))
    wiped = y[:, lay.tmcc] * np.concatenate([[1.0], np.cumprod(flips)])[:, None]
    y *= np.exp(-1j * np.angle(wiped @ np.conj(wiped[0])))[:, None]  # common phase
    channel = cc.scattered_channel(y, -first_row % _SYMBOLS, _BOOST * lay.sign, g / _FFT)
    data = np.empty((rows, _SEGMENTS * _SEGMENT_DATA), dtype=np.complex128)
    gain = np.empty(data.shape)
    for r in range(rows):
        carriers = lay.data[(r - first_row) % 4]
        data[r] = y[r, carriers] / channel[r, carriers]
        gain[r] = np.abs(channel[r, carriers]) ** 2
    error, layers, edge = 0.0, [], 0
    aligned = first_row % _SYMBOLS
    for layer in cfg.layers:
        part = slice(edge, edge + _SEGMENT_DATA * layer.segments)
        edge = part.stop
        decided = cc.gray_qam(cc.qam_llr(data[:, part].reshape(-1), layer.bits_per_cell) < 0, layer.bits_per_cell)
        error += float(np.sum(np.abs(data[:, part].reshape(-1) - decided) ** 2))
        packets, corrected = _decode_layer(data[aligned:, part], gain[aligned:, part], layer)
        layers.append({"ts_packets": packets, "rs_corrected": corrected})
    return {
        "layers": layers,
        "packet_index": _FORNEY_PACKETS,
        "frame_parity": parity ^ (first_row // _SYMBOLS & 1),
        "tmcc_bits": np.concatenate([[0], (flips[first_row : first_row + _SYMBOLS - 1] < 0).astype(np.uint8)]),
        "mer_db": float(10 * np.log10(data.size / max(error, 1e-30))),
        "cfo_hz": (shift + frac) * ISDBT_SAMPLE_RATE_HZ / _FFT,
        "start_sample": start,
    }
