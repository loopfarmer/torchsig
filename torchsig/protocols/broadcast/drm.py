"""DRM30 (robustness modes A-D, below 30 MHz) and DRM+ (mode E, VHF) transmitter and reference receiver (ETSI ES 201 980 V4.1.2).

Implemented: OFDM parameters, carrier sets and every reference cell with its tabulated or computed phase and boost (clause 8:
frequency, time, gain and AFS references), cell positions of the FAC, SDC and MSC, and the complete fast access channel (6.3,
7.2.2, 7.3): CRC-8, energy dispersal, punctured K=7 code, bit interleaving and mapping.

**The SDC and MSC cells are uncoded**: Gray QAM with seeded random bits. Multilevel coding, MSC cell interleaving, SDC content and
audio are omitted, as are hierarchical modulation and AM simulcast. The FAC therefore signals programme type 31 ("receivers
skip this broadcast", engineering test) and an invalid AFS index. Constellation points, power and the pilot structure are
those of a real transmission.

IQ is centred on the DRM reference frequency ``f_R`` (carrier 0, not the centre of the occupied band), at 48 kHz for modes A-D
and 192 kHz for mode E, with unit mean power.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import fft as sp_fft

from torchsig.protocols.broadcast import _coding as cc
from torchsig.sessions.clock import derive_seed

__all__ = ["DrmConfig", "DrmSource", "demodulate_drm", "modulate_drm"]


@dataclass(frozen=True)
class _Mode:
    """Robustness-mode constants: sizes in samples, tables 47, 49 and 58-60, and clause 8.4.4.3 phase matrices."""

    sample_rate_hz: float
    fft_len: int
    guard_len: int
    symbols: int  # per transmission frame
    frames: int  # per super frame
    sdc_symbols: int
    carriers: dict[int, tuple[int, int]]  # spectrum occupancy: (Kmin, Kmax)
    x: int
    y: int
    k0: int
    w: tuple[tuple[int, ...], ...]  # mode E: R matrix
    z: tuple[tuple[int, ...], ...]
    q: int | tuple[tuple[int, ...], ...]
    time_reference: dict[int, int]  # carrier: phase index in symbol 0
    frequency_reference: tuple[int, ...]
    fac: dict[int, tuple[int, ...]]  # symbol: carriers


def _pairs(text: str) -> dict[int, int]:
    values = [int(v) for v in text.split()]
    return dict(zip(values[::2], values[1::2], strict=True))


def _staircase(first_symbol: int, last_symbol: int, rows: tuple[tuple[int, ...], ...]) -> dict[int, tuple[int, ...]]:
    """FAC positions that repeat with period ``len(rows)`` symbols."""
    return {s: rows[(s - first_symbol) % len(rows)] for s in range(first_symbol, last_symbol + 1)}


# fmt: off
_MODES = {
    "A": _Mode(
        48e3, 1152, 128, 15, 3, 2, {0: (2, 102), 1: (2, 114), 2: (-102, 102), 3: (-114, 114), 4: (-98, 314), 5: (-110, 350)}, 4, 5, 2,
        ((228, 341, 455), (455, 569, 683), (683, 796, 910), (910, 0, 114), (114, 228, 341)),
        ((0, 81, 248), (18, 106, 106), (122, 116, 31), (129, 129, 39), (33, 32, 111)), 36,
        _pairs("17 973 18 205 19 717 21 264 28 357 29 357 32 952 33 440 39 856 40 88 41 88 53 68 54 836 55 836 56 836 60 1008 61 1008 63 752 71 215 72 215 73 727"),
        (18, 54, 72),
        {2: (26, 46, 66, 86), 3: (10, 30, 50, 70, 90), 4: (14, 22, 34, 62, 74, 94), 5: (26, 38, 58, 66, 78), 6: (22, 30, 42, 62, 70, 82),
         7: (26, 34, 46, 66, 74, 86), 8: (10, 30, 38, 50, 58, 70, 78, 90), 9: (14, 22, 34, 42, 62, 74, 82, 94), 10: (26, 38, 46, 66, 86),
         11: (10, 30, 50, 70, 90), 12: (14, 34, 74, 94), 13: (38, 58, 78)},
    ),
    "B": _Mode(
        48e3, 1024, 256, 15, 3, 2, {0: (1, 91), 1: (1, 103), 2: (-91, 91), 3: (-103, 103), 4: (-87, 279), 5: (-99, 311)}, 2, 3, 1,
        ((512, 0, 512, 0, 512), (0, 512, 0, 512, 0), (512, 0, 512, 0, 512)),
        ((0, 57, 164, 64, 12), (168, 255, 161, 106, 118), (25, 232, 132, 233, 38)), 12,
        _pairs("14 304 16 331 18 108 20 620 24 192 26 704 32 44 36 432 42 588 44 844 48 651 49 651 50 651 54 460 56 460 62 944 64 555 66 940 68 428"),
        (16, 48, 64),
        {2: (13, 25, 43, 55, 67), 3: (15, 27, 45, 57, 69), 4: (17, 29, 47, 59, 71), 5: (19, 31, 49, 61, 73), 6: (9, 21, 33, 51, 63, 75),
         7: (11, 23, 35, 53, 65, 77), 8: (13, 25, 37, 55, 67, 79), 9: (15, 27, 39, 57, 69, 81), 10: (17, 29, 41, 59, 71, 83),
         11: (19, 31, 43, 61, 73), 12: (21, 33, 45, 63, 75), 13: (23, 35, 47, 65, 77)},
    ),
    "C": _Mode(
        48e3, 704, 256, 20, 3, 3, {3: (-69, 69), 5: (-67, 213)}, 2, 2, 1,
        ((465, 372, 279, 186, 93, 0, 931, 838, 745, 652), (931, 838, 745, 652, 559, 465, 372, 279, 186, 93)),
        ((0, 76, 29, 76, 9, 190, 161, 248, 33, 108), (179, 178, 83, 253, 127, 105, 101, 198, 250, 145)), 12,
        _pairs("8 722 10 466 11 214 12 214 14 479 16 516 18 260 22 577 24 662 28 3 30 771 32 392 33 392 36 37 38 37 42 474 44 242 45 242 46 754"),
        (11, 33, 44),
        _staircase(3, 18, ((9, 21, 45, 57), (23, 35, 47), (13, 25, 37, 49), (15, 27, 39, 51), (5, 17, 29, 41, 53), (7, 19, 31, 43, 55))),
    ),
    "D": _Mode(
        48e3, 448, 352, 24, 3, 3, {3: (-44, 44), 5: (-43, 135)}, 1, 3, 1,
        ((366, 439, 512, 585, 658, 731, 805, 878), (731, 805, 878, 951, 0, 73, 146, 219), (73, 146, 219, 293, 366, 439, 512, 585)),
        ((0, 240, 17, 60, 220, 38, 151, 101), (110, 7, 78, 82, 175, 150, 106, 25), (165, 7, 252, 124, 253, 177, 197, 142)), 14,
        _pairs("5 636 6 124 7 788 8 788 9 200 11 688 12 152 14 920 15 920 17 644 18 388 20 652 21 1014 23 176 24 176 26 752 27 496 28 332 29 432 30 964 32 452"),
        (7, 21, 28),
        {3: (9, 18, 27)} | _staircase(4, 22, ((10, 19), (11, 20, 29), (12, 30), (13, 22, 31), (5, 14, 23, 32), (6, 15, 24, 33), (16, 25, 34), (8, 17, 26, 35), (9, 18, 27, 36)))
        | {13: (10, 19, 37), 22: (10, 19, 37)},
    ),
    "E": _Mode(
        192e3, 432, 48, 40, 4, 5, {0: (-106, 106)}, 4, 4, 2,
        ((39, 118, 197, 276, 354, 433, 39, 118, 197, 276), (37, 183, 402, 37, 183, 402, 37, 183, 402, 37),
         (110, 329, 475, 110, 329, 475, 110, 329, 475, 110), (79, 158, 236, 315, 394, 473, 79, 158, 236, 315)),
        ((473, 394, 315, 236, 158, 79, 0, 0, 0, 0), (183, 914, 402, 37, 475, 841, 768, 768, 987, 183),
         (549, 622, 475, 110, 37, 622, 256, 768, 329, 549), (79, 158, 236, 315, 394, 473, 158, 315, 473, 630)),
        ((329, 489, 894, 419, 607, 519, 1020, 942, 817, 939), (824, 1023, 74, 319, 225, 207, 348, 422, 395, 92),
         (959, 379, 7, 738, 500, 920, 440, 727, 263, 733), (907, 946, 924, 91, 189, 133, 910, 804, 1022, 433)),
        _pairs("-80 219 -79 475 -77 987 -53 652 -52 652 -51 140 -32 819 -31 819 12 907 13 907 14 651 21 903 22 391 23 903 40 203 41 203 42 203 67 797 68 29 79 508 80 508"),
        (),
        _staircase(5, 25, (tuple(range(-78, 83, 16)), tuple(range(-90, 87, 16)), tuple(range(-86, 91, 16)), tuple(range(-82, 79, 16)))) | {26: (-90, -74, -58)},
    ),
}
_AFS_CARRIERS = range(-106, 107, 4)
_AFS_PHASES = {  # table 61, (frame, symbol): phase index of carriers -106, -102, ... 106
    (0, 4): (134, 866, 588, 325, 77, 868, 649, 445, 256, 82, 946, 801, 671, 556, 455, 369, 298, 242, 200, 173, 161, 164, 181, 213, 260, 322, 398, 489, 595, 716, 851,
             1001, 142, 322, 516, 725, 949, 164, 417, 685, 968, 242, 554, 881, 199, 556, 927, 289, 690, 82, 512, 957, 393, 868),
    (3, 39): (115, 135, 194, 293, 431, 608, 825, 57, 353, 688, 38, 452, 905, 373, 905, 452, 39, 689, 354, 59, 827, 610, 433, 295, 197, 138, 118, 138, 197, 295, 433,
              610, 827, 59, 354, 689, 39, 452, 905, 373, 905, 452, 38, 688, 353, 57, 825, 608, 431, 293, 194, 135, 115, 134),
}
# fmt: on
_CONSTELLATIONS = {"4qam": 2, "16qam": 4, "64qam": 6}
_POLYS = (0o133, 0o171, 0o145, 0o133)  # b0..b3 of the rate-1/6 mother code; the FAC uses no others
_FAC_PUNCTURE = {"A": np.array([[1, 1], [1, 0], [1, 1]]), "E": np.array([[1, 1, 1, 1]])}
_FAC_BITS = {"A": 72, "E": 116}


@dataclass(frozen=True)
class DrmConfig:
    """Robustness mode A-E, spectrum occupancy index (table 48) and constellations.

    Occupancy 0-5 means 4.5, 5, 9, 10, 18, 20 kHz in modes A and B; modes C and D have 3 and 5 only; mode E has 0 (100 kHz).
    """

    mode: str = "B"
    occupancy: int = 3
    msc: str = "64qam"
    sdc: str = "16qam"
    service_id: int = 0x123456

    def __post_init__(self) -> None:
        """Reject combinations without a definition in the standard."""
        if self.mode not in _MODES or self.occupancy not in _MODES[self.mode].carriers:
            raise ValueError(f"mode {self.mode} with spectrum occupancy {self.occupancy} is not defined")
        msc, sdc = (("4qam", "16qam"), ("4qam",)) if self.mode == "E" else (("16qam", "64qam"), ("4qam", "16qam"))
        if self.msc not in msc or self.sdc not in sdc:
            raise ValueError(f"mode {self.mode} allows MSC {msc} and SDC {sdc}")
        if not 0 <= self.service_id < 1 << 24:
            raise ValueError("service_id is a 24-bit number")

    @property
    def sample_rate_hz(self) -> float:
        """IQ sample rate [Hz]."""
        return _MODES[self.mode].sample_rate_hz

    @property
    def symbol_len(self) -> int:
        """Symbol length with guard interval [samples]."""
        return _MODES[self.mode].fft_len + _MODES[self.mode].guard_len

    @property
    def superframe_len(self) -> int:
        """Transmission super frame [samples]: 1200 ms, or 400 ms in mode E."""
        m = _MODES[self.mode]
        return m.frames * m.symbols * self.symbol_len

    @property
    def occupied_band_hz(self) -> tuple[float, float]:
        """Lowest and highest carrier frequency relative to ``f_R`` [Hz]."""
        m = _MODES[self.mode]
        return tuple(k * m.sample_rate_hz / m.fft_len for k in m.carriers[self.occupancy])


@dataclass(frozen=True)
class _Layout:
    """Grid of one super frame, ``(symbols, carriers)`` from Kmin upwards; cell lists are flat indices in mapping order."""

    pilots: np.ndarray  # reference cell values, 0 elsewhere
    fac: np.ndarray  # (frames, cells)
    sdc: np.ndarray
    msc: np.ndarray


def _reference_phase(m: _Mode, s: int, k: int) -> int:
    """Gain-reference phase index in 1024ths of a cycle (8.4.4.3.1)."""
    n, row = s % m.y, s // m.y
    p = (k - m.k0 - n * m.x) // (m.x * m.y)
    if isinstance(m.q, tuple):
        return (p * p * m.w[n][row] + p * m.z[n][row] + m.q[n][row]) % 1024
    return (4 * m.z[n][row] + p * m.w[n][row] + p * p * (1 + s) * m.q) % 1024


@lru_cache(maxsize=8)
def _layout(mode: str, occupancy: int) -> _Layout:
    m = _MODES[mode]
    kmin, kmax = m.carriers[occupancy]
    phase = np.full((m.symbols, kmax - kmin + 1), -1)
    gain = np.zeros(phase.shape)
    edges = {kmin, kmin + m.x, kmax - m.x, kmax}  # table 59
    for s in range(m.symbols):
        spacing = m.x * m.y
        for k in range(kmin + (m.k0 + m.x * (s % m.y) - kmin) % spacing, kmax + 1, spacing):
            phase[s, k - kmin] = _reference_phase(m, s, k)
            gain[s, k - kmin] = 2.0 if k in edges else np.sqrt(2.0)
        for k in m.frequency_reference:
            flip = 512 if mode == "D" and s % 2 and k != m.frequency_reference[-1] else 0
            phase[s, k - kmin] = (m.time_reference[k] + flip) % 1024
            gain[s, k - kmin] = np.sqrt(2.0)
    for k, value in m.time_reference.items():
        phase[0, k - kmin] = value
        gain[0, k - kmin] = np.sqrt(2.0)
    grid = np.where(phase >= 0, gain * np.exp(2j * np.pi * phase / 1024), 0.0)
    fac_mask = np.zeros(grid.shape, dtype=bool)
    for s, carriers in m.fac.items():
        fac_mask[s, np.array(carriers) - kmin] = True
    if np.any(fac_mask & (phase >= 0)):
        raise RuntimeError("FAC and reference cells collide")
    pilots, fac_all = np.tile(grid, (m.frames, 1)), np.tile(fac_mask, (m.frames, 1))
    if mode == "E":
        for (frame, s), values in _AFS_PHASES.items():
            row = pilots[frame * m.symbols + s]
            for k, value in zip(_AFS_CARRIERS, values, strict=True):
                if row[k - kmin] == 0:  # gain references keep their boost
                    row[k - kmin] = np.exp(2j * np.pi * value / 1024)
    carriers = np.arange(kmin, kmax + 1)
    unused = np.abs(carriers) <= {"A": 1, "E": -1}.get(mode, 0)  # table 50
    free = (pilots == 0) & ~fac_all & ~unused
    sdc = free.copy()
    sdc[m.sdc_symbols :] = False
    return _Layout(pilots, np.flatnonzero(fac_all).reshape(m.frames, -1), np.flatnonzero(sdc), np.flatnonzero(free & ~sdc))


# --- Fast access channel ---------------------------------------------------------------------------------------------------


def _crc8(bits: np.ndarray) -> np.ndarray:
    """CRC of annex D with ``x^8 + x^4 + x^3 + x^2 + 1``: all-ones preset, inverted output, MSB first."""
    reg = 0xFF
    for bit in np.asarray(bits).tolist():
        top = (reg >> 7) ^ int(bit)
        reg = ((reg << 1) & 0xFF) ^ (0x1D if top else 0)
    return np.array([((reg ^ 0xFF) >> (7 - i)) & 1 for i in range(8)], dtype=np.uint8)


def _fac_bits(cfg: DrmConfig, frame: int) -> np.ndarray:
    """FAC block of transmission frame ``frame`` in the super frame, CRC included (6.3)."""
    vhf = cfg.mode == "E"
    last = _MODES[cfg.mode].frames - 1
    identity = 0b11 if frame == 0 else 0b10 if frame == last else 0b01
    msc = {"64qam": 0b00, "16qam": 0b00 if vhf else 0b11, "4qam": 0b11}[cfg.msc]
    # base layer, identity, RM flag, occupancy, long interleaving, MSC mode, SDC mode, one audio service, reconfiguration, toggle, rfu
    channel = f"0{identity:02b}{int(vhf)}{cfg.occupancy:03b}0{msc:02b}{int(cfg.sdc == '4qam' and not vhf)}0100000{int(vhf and frame % 2)}0"
    service = f"{cfg.service_id:024b}000000011111" + "0" * 7 + "0"  # short id 0, no CA, language 0, audio, programme type 31, no CA, rfa
    bits = np.array(list(map(int, channel + service * (2 if vhf else 1))), dtype=np.uint8)
    return np.concatenate([bits, _crc8(np.concatenate([bits, np.zeros(4 if vhf else 0, dtype=np.uint8)]))])


@lru_cache(maxsize=4)
def _bit_permutation(count: int) -> np.ndarray:
    """Interleaver of 7.3.3 for 4-QAM: output bit ``i`` is input bit ``result[i]``."""
    size = 1 << int(np.ceil(np.log2(count)))
    out = [0]
    while len(out) < count:
        value = (21 * out[-1] + size // 4 - 1) % size
        while value >= count:
            value = (21 * value + size // 4 - 1) % size
        out.append(value)
    return np.array(out)


def _dispersal(count: int) -> np.ndarray:
    return cc.lfsr_sequence((5, 9), (1,) * 9, 9 + count)[9:]


def _fac_encode(bits: np.ndarray, mode: str) -> np.ndarray:
    tail = np.concatenate([bits ^ _dispersal(bits.size), np.zeros(6, dtype=np.uint8)])
    pattern = _FAC_PUNCTURE[mode]
    coded = cc.puncture(cc.convolutional_encode(tail, _POLYS[: pattern.shape[1]]), pattern)
    return cc.gray_qam(coded[_bit_permutation(coded.size)], 2)


def _fac_decode(cells: np.ndarray, weight: np.ndarray, mode: str) -> tuple[np.ndarray, bool]:
    soft = np.empty(2 * cells.size, dtype=np.float32)
    soft[_bit_permutation(soft.size)] = cc.qam_llr(cells, 2, weight).reshape(-1)
    pattern = _FAC_PUNCTURE[mode]
    steps = _FAC_BITS[mode] + 6
    decoded = cc.viterbi_decode(cc.depuncture(soft, pattern, steps), _POLYS[: pattern.shape[1]], start_state=0, end_state=0)[:-6]
    bits = decoded ^ _dispersal(decoded.size)
    padding = np.zeros(4 if mode == "E" else 0, dtype=np.uint8)
    return bits, bool(np.array_equal(_crc8(np.concatenate([bits[:-8], padding])), bits[-8:]))


# --- Transmitter -------------------------------------------------------------------------------------------------------------


class DrmSource(cc.FramedSource):
    """Continuous DRM transmission; one frame is one transmission super frame with fresh SDC and MSC bits."""

    def __init__(self, config: DrmConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or DrmConfig()
        self.seed = int(seed)
        self.sample_rate_hz = self.config.sample_rate_hz
        self.frame_len = self.config.superframe_len

    def payload_bits(self, superframe: int) -> tuple[np.ndarray, np.ndarray]:
        """Uncoded SDC and MSC bits of one super frame in cell order (dummy MSC cells excluded)."""
        cfg = self.config
        lay = _layout(cfg.mode, cfg.occupancy)
        rng = np.random.default_rng(derive_seed(self.seed, "drm", "payload", superframe))
        useful = lay.msc.size // _MODES[cfg.mode].frames * _MODES[cfg.mode].frames
        return rng.integers(0, 2, lay.sdc.size * _CONSTELLATIONS[cfg.sdc], dtype=np.uint8), rng.integers(0, 2, useful * _CONSTELLATIONS[cfg.msc], dtype=np.uint8)

    def cells(self, superframe: int) -> np.ndarray:
        """Frequency-domain cells ``(symbols, carriers)`` of one super frame, from Kmin upwards."""
        cfg = self.config
        lay = _layout(cfg.mode, cfg.occupancy)
        sdc, msc = self.payload_bits(superframe)
        flat = lay.pilots.reshape(-1).copy()
        flat[lay.sdc] = cc.gray_qam(sdc, _CONSTELLATIONS[cfg.sdc])
        symbols = cc.gray_qam(msc, _CONSTELLATIONS[cfg.msc])
        unit = np.abs(cc.gray_qam(np.ones(_CONSTELLATIONS[cfg.msc], dtype=np.uint8), _CONSTELLATIONS[cfg.msc])[0].real)
        smallest = {"4qam": unit, "16qam": 1 / np.sqrt(10.0), "64qam": 1 / np.sqrt(42.0)}[cfg.msc]
        flat[lay.msc] = np.concatenate([symbols, smallest * np.array([1 + 1j, 1 - 1j])[: lay.msc.size - symbols.size]])  # table 46
        for frame, where in enumerate(lay.fac):
            flat[where] = _fac_encode(_fac_bits(cfg, frame), "E" if cfg.mode == "E" else "A")
        return flat.reshape(lay.pilots.shape)

    def _render(self, frame_index: int) -> np.ndarray:
        cfg, m = self.config, _MODES[self.config.mode]
        lay = _layout(cfg.mode, cfg.occupancy)
        cells = self.cells(frame_index)
        spec = np.zeros((len(cells), m.fft_len), dtype=np.complex128)
        spec[:, np.arange(cells.shape[1]) + m.carriers[cfg.occupancy][0]] = cells
        power = (np.sum(np.abs(lay.pilots) ** 2) + lay.fac.size + lay.sdc.size + lay.msc.size) / len(cells)
        x = sp_fft.ifft(spec, axis=1) * (m.fft_len / np.sqrt(power))
        return np.concatenate([x[:, -m.guard_len :], x], axis=1).reshape(-1)


def modulate_drm(config: DrmConfig | None = None, num_superframes: int = 1, *, seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)``; truth has ``sdc_bits`` and ``msc_bits`` per super frame and ``fac_bits`` per frame."""
    if num_superframes < 1:
        raise ValueError("num_superframes must be at least 1")
    src = DrmSource(config, seed=seed)
    cfg = src.config
    payload = [src.payload_bits(k) for k in range(num_superframes)]
    truth = {
        "sdc_bits": np.stack([p[0] for p in payload]),
        "msc_bits": np.stack([p[1] for p in payload]),
        "fac_bits": np.stack([_fac_bits(cfg, f) for f in range(_MODES[cfg.mode].frames)]),
        "superframe_len": cfg.superframe_len,
        "symbol_len": cfg.symbol_len,
        "occupied_band_hz": cfg.occupied_band_hz,
    }
    return np.concatenate([src.frame(k) for k in range(num_superframes)]), cfg.sample_rate_hz, truth


# --- Receiver ------------------------------------------------------------------------------------------------------------------


def demodulate_drm(iq: np.ndarray, config: DrmConfig, *, max_shift: int = 8) -> dict[str, Any]:
    """Recover complete super frames from IQ at ``config.sample_rate_hz`` with any start sample.

    Searches carrier offsets up to ``max_shift`` carrier spacings; the channel must be static over the capture and its delay
    spread inside the guard interval. Frame timing comes from the reference cells, super-frame timing from the FAC identity.
    Returns ``sdc_bits``, ``msc_bits`` ``(super frames, bits)``, ``fac_bits`` and ``fac_ok`` for every complete frame,
    ``mer_db``, ``cfo_hz`` and ``start_sample`` (first complete super frame).
    """
    cfg, m = config, _MODES[config.mode]
    lay = _layout(cfg.mode, cfg.occupancy)
    iq = np.asarray(iq)
    n, g, period = m.fft_len, m.guard_len, cfg.symbol_len
    start, frac = cc.guard_timing(iq, n, g)
    rows, back = (len(iq) - start) // period, g // 4
    if rows < 2 * m.symbols:
        raise ValueError("capture must contain at least two transmission frames")
    t = np.arange(start, start + rows * period)
    x = (iq[t] * np.exp(-2j * np.pi * frac / n * t)).reshape(rows, period)[:, g - back : g - back + n]
    spec = sp_fft.fft(x, axis=1)
    k = np.arange(m.carriers[cfg.occupancy][0], m.carriers[cfg.occupancy][1] + 1)
    frame_pilots = lay.pilots[m.symbols : 2 * m.symbols]  # an ordinary frame, free of AFS cells in every mode
    if cfg.mode != "E":
        frame_pilots = lay.pilots[: m.symbols]
    best = (-1.0, 0, 0)
    for shift in range(-max_shift, max_shift + 1):
        y = spec[:, (k + shift) % n] * np.exp(2j * np.pi * k * back / n)
        corr = np.zeros(m.symbols)
        for s in range(m.symbols):  # hypothesis: row 0 is symbol s of a frame
            expected = frame_pilots[(s + np.arange(m.symbols)) % m.symbols]
            corr[s] = np.sum(np.abs(np.sum(y[: m.symbols] * np.conj(expected), axis=1)))
        s = int(np.argmax(corr))
        best = max(best, (float(corr[s]), s, shift))
    first, shift = best[1:]
    y = spec[:, (k + shift) % n] * np.exp(2j * np.pi * k * back / n) * np.exp(-2j * np.pi * shift * g / n * np.arange(rows))[:, None]
    y = y[-first % m.symbols :]
    frames = len(y) // m.symbols
    y = y[: frames * m.symbols]
    pilots = np.tile(frame_pilots, (frames, 1))
    strongest = np.abs(pilots) > 0

    # common phase of each symbol against a first channel estimate, then the average channel of the capture
    power = np.sum(np.abs(pilots) ** 2, axis=0)
    known = np.flatnonzero(power)
    interpolator = cc.channel_interpolator(known, np.arange(k.size), (g / 2 - back) / n, g / n)
    phase = np.zeros(len(y))
    for _ in range(2):
        rotated = y * np.exp(-1j * phase)[:, None]
        channel = interpolator @ (np.sum(rotated * np.conj(pilots), axis=0)[known] / power[known])
        phase += np.angle(np.sum(rotated * strongest * np.conj(pilots * channel), axis=1))
    y *= np.exp(-1j * phase)[:, None]
    eq, gain = (y / channel).reshape(frames, -1), np.abs(np.broadcast_to(channel, y.shape)).reshape(frames, -1) ** 2
    kind = "E" if cfg.mode == "E" else "A"
    decoded = [_fac_decode(eq[f, lay.fac[0]], gain[f, lay.fac[0]], kind) for f in range(frames)]
    heads = [f for f in range(frames) if decoded[f][1] and tuple(decoded[f][0][1:3]) in {(0, 0), (1, 1)}]
    if not heads:
        raise ValueError("no FAC block marking the start of a super frame was decoded")
    head = heads[0] % m.frames
    whole = (frames - head) // m.frames
    if whole < 1:
        raise ValueError("no complete super frame in the capture")
    grid = eq[head : head + whole * m.frames].reshape(whole, -1)
    sdc, msc = grid[:, lay.sdc], grid[:, lay.msc[: lay.msc.size // m.frames * m.frames]]
    bits = [(cc.qam_llr(c.reshape(-1), v) < 0).astype(np.uint8) for c, v in ((sdc, _CONSTELLATIONS[cfg.sdc]), (msc, _CONSTELLATIONS[cfg.msc]))]
    return {
        "sdc_bits": bits[0].reshape(whole, -1),
        "msc_bits": bits[1].reshape(whole, -1),
        "fac_bits": np.stack([d[0] for d in decoded]),
        "fac_ok": np.array([d[1] for d in decoded]),
        "mer_db": cc.mer_db(msc.reshape(-1), cc.gray_qam(bits[1], _CONSTELLATIONS[cfg.msc])),
        "cfo_hz": (shift + frac) * cfg.sample_rate_hz / n,
        "start_sample": start + (-first % m.symbols + head * m.symbols) * period,
    }
