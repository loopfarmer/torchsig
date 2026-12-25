"""ATSC 3.0 bootstrap plus a single-PLP SISO frame, with a reference receiver (ATSC A/321 and A/322).

Implemented exactly: the four-symbol bootstrap (A/321: 6.144 MHz, 2048-point FFT, Zadoff-Chu root 137 of length 1499, PN seeds of
minor versions 0-7, cyclic-shift signalling, C-A-B and B-C-A time structure). It is evaluated as a trigonometric polynomial
directly on the post-bootstrap sample grid, so no resampling filter is involved.
Implemented for the rest of the frame (A/322): 6.912/8.064/9.216 MHz rates, 8K/16K/32K FFT, guard intervals, one preamble symbol
with the minimum carrier count, the scattered pilot patterns with their five boosts, common continual pilots, edge pilots,
the pilot reference sequence, and first/last subframe boundary symbols with null cells.

**The payload is uncoded**: cells are Gray square QAM carrying seeded random bits. Scrambling, BCH/LDPC, bit/cell/time/frequency
interleaving, non-uniform constellations, L1-Basic/L1-Detail (the preamble cells are random QPSK), LDM, MIMO/MISO, tone
reservation, carrier reduction and time-aligned frames are omitted. A real receiver will therefore find the bootstrap, lock to the
pilots and then fail to parse L1; spectra and ambiguity functions are those of a real frame.

Sources: the A/321 and A/322 texts could not be retrieved here. The bootstrap follows US patent 10,079,708 B2, which describes the same
structure, and agrees with the open gr-atsc3 transmitter. Pilot boosts, patterns and allowed guard/pattern pairs agree between gr-atsc3
and Garro et al., "Scattered Pilot Performance and Optimization for ATSC 3.0" (IEEE Trans. Broadcast., 2017), tables II-IV.
Continual-pilot positions, additional pilots, preamble boosts and the preamble_structure numbering rest on gr-atsc3 alone.

IQ is centred on the RF channel centre with unit mean power in every symbol.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from scipy import fft as sp_fft

from torchsig.protocols.broadcast import _coding as cc
from torchsig.sessions.clock import derive_seed

__all__ = ["Atsc3Config", "Atsc3Source", "atsc3_bootstrap", "demodulate_atsc3", "modulate_atsc3"]

_BASE_RATE_HZ = 384e3
_BSR = {6: 2, 7: 5, 8: 8}  # bsr_coefficient N; post-bootstrap rate (N + 16) * 384 kHz
_CONSTELLATIONS = {"qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8, "1024qam": 10}

# --- Bootstrap constants, in 6.144 MHz samples ---
_NB_FFT, _NB_B, _NB_C, _NB_SYMBOL = 2048, 504, 520, 3072
_N_ZC, _ZC_ROOT, _N_H = 1499, 137, 749
_PN_SEEDS = (0x019D, 0x00ED, 0x01E8, 0x00E8, 0x00FB, 0x0021, 0x0054, 0x00EC)
_SIGNAL_BITS = 8
_SHIFT_BITS = 11

# --- Subframe constants ---
_FFT = {"8k": 8192, "16k": 16384, "32k": 32768}
_CARRIERS = {"8k": (6913, 6529), "16k": (13825, 13057), "32k": (27649, 26113)}  # maximum (payload), minimum (first preamble symbol)
_GUARD_DX = {  # allowed D_X per guard interval [samples]; 32K allows D_Y = 2 only
    "8k": {192: (16, 32), 384: (8, 16), 512: (6, 12), 768: (4, 8), 1024: (3, 6), 1536: (4,), 2048: (3,)},
    "16k": {192: (32,), 384: (16, 32), 512: (12, 24), 768: (8, 16), 1024: (6, 12), 1536: (4, 8), 2048: (3, 6), 2432: (3, 6), 3072: (4,), 3648: (4,), 4096: (3,)},
    "32k": {192: (32,), 384: (32,), 512: (24,), 768: (16, 32), 1024: (12, 24), 1536: (8, 16), 2048: (6, 12), 2432: (6, 12), 3072: (3, 8), 3648: (3, 8), 4096: (3, 6), 4864: (3, 6)},
}
_PREAMBLE_ROW = {"8k": 0, "16k": 7, "32k": 18}
_PREAMBLE_DB = {
    "8k": {16: 5.3, 8: 3.6, 6: 2.9, 4: 1.8, 3: 0.9},
    "16k": {32: 6.8, 16: 5.3, 12: 4.6, 8: 3.6, 6: 2.9, 4: 2.1, 3: 1.3},
    "32k": {32: 6.8, 24: 6.2, 16: 5.3, 12: 4.6, 8: 4.0, 6: 3.2, 3: 1.3},
}
_SCATTERED_DB = {  # (D_X, D_Y): boost index 0..4
    (3, 2): (0.0, 0.0, 1.4, 2.2, 2.9),
    (3, 4): (0.0, 1.4, 2.9, 3.8, 4.4),
    (4, 2): (0.0, 0.6, 2.1, 3.0, 3.6),
    (4, 4): (0.0, 2.1, 3.6, 4.4, 5.1),
    (6, 2): (0.0, 1.6, 3.1, 4.0, 4.6),
    (6, 4): (0.0, 3.0, 4.5, 5.4, 6.0),
    (8, 2): (0.0, 2.2, 3.8, 4.6, 5.3),
    (8, 4): (0.0, 3.6, 5.1, 6.0, 6.6),
    (12, 2): (0.0, 3.2, 4.7, 5.6, 6.2),
    (12, 4): (0.0, 4.5, 6.0, 6.9, 7.5),
    (16, 2): (0.0, 3.8, 5.3, 6.2, 6.8),
    (16, 4): (0.0, 5.2, 6.7, 7.6, 8.2),
    (24, 2): (0.0, 4.7, 6.2, 7.1, 7.7),
    (24, 4): (0.0, 6.1, 7.6, 8.5, 9.1),
    (32, 2): (0.0, 5.4, 6.9, 7.7, 8.4),
    (32, 4): (0.0, 6.7, 8.2, 9.1, 9.7),
}
_CONTINUAL_DB = 8.52
_EXTRA = {  # additional continual pilots that keep the data-cell count constant; D_Y = 2 uses the first only
    "8k": {3: (1731, 2886, 5733), 4: (1732, 2888, 5724), 6: (1734, 2892, 5730), 8: (1736, 2896, 5720), 12: (1740, 2904, 5748), 16: (1744, 2912, 5744), 32: (1696, 2880, 5728)},
    "16k": {3: (3471, 5778, 11469), 4: (3460, 5768, 11452), 6: (3462, 5772, 11466), 8: (3464, 5776, 11448), 12: (3468, 5784, 11460), 16: (3472, 5792, 11440), 24: (3480, 5808, 11496), 32: (3488, 5824, 11488)},
    "32k": {3: (6939,), 6: (6942,), 8: (6920,), 12: (6924,), 16: (6928,), 24: (6936,), 32: (6944,)},
}
# fmt: off
_CONTINUAL_32K = np.array([
    236, 316, 356, 412, 668, 716, 868, 1100, 1228, 1268, 1340, 1396, 1876, 1916, 2140, 2236, 2548, 2644, 2716, 2860, 3004, 3164, 3236, 3436,
    3460, 3700, 3836, 4028, 4124, 4132, 4156, 4316, 4636, 5012, 5132, 5140, 5332, 5372, 5500, 5524, 5788, 6004, 6020, 6092, 6428, 6452, 6500,
    6740, 7244, 7316, 7372, 7444, 7772, 7844, 7924, 8020, 8164, 8308, 8332, 8348, 8788, 8804, 9116, 9140, 9292, 9412, 9436, 9604, 10076, 10204,
    10340, 10348, 10420, 10660, 10684, 10708, 11068, 11132, 11228, 11356, 11852, 11860, 11884, 12044, 12116, 12164, 12268, 12316, 12700, 12772,
    12820, 12988, 13300, 13340, 13564, 13780, 13868, 14084, 14308, 14348, 14660, 14828, 14876, 14948, 15332, 15380, 15484, 15532, 15604, 15764,
    15788, 15796, 16292, 16420, 16516, 16580, 16940, 16964, 16988, 17228, 17300, 17308, 17444, 17572, 18044, 18212, 18236, 18356, 18508, 18532,
    18844, 18860, 19300, 19316, 19340, 19484, 19628, 19724, 19804, 19876, 20204, 20276, 20332, 20404, 20908, 21148, 21196, 21220, 21556, 21628,
    21644, 21860, 22124, 22148, 22276, 22316, 22508, 22516, 22636, 23012, 23332, 23492, 23516, 23524, 23620, 23812, 23948, 24188, 24212, 24412,
    24484, 24644, 24788, 24932, 25004, 25100, 25412, 25508, 25732, 25772, 26252, 26308, 26380, 26420, 26548, 26780, 26932, 26980, 27236, 27292,
    27332, 27412,
])
# fmt: on
_CONTINUAL = {"32k": _CONTINUAL_32K, "16k": _CONTINUAL_32K[::2] // 2, "8k": _CONTINUAL_32K[::4] // 4}


@dataclass(frozen=True)
class Atsc3Config:
    """Bootstrap signalling and waveform parameters of a frame with one subframe.

    ``guard`` is in post-bootstrap samples, ``pilot`` is ``(D_X, D_Y)``, ``pilot_boost`` the index 0-4 of the A/322 boost
    table, ``num_symbols`` the payload symbols including the two boundary symbols, and ``l1_basic_mode`` (1-5) only sets
    the signalled preamble_structure.
    """

    fft: str = "16k"
    guard: int = 1024
    pilot: tuple[int, int] = (12, 4)
    pilot_boost: int = 1
    constellation: str = "64qam"
    num_symbols: int = 40
    bandwidth_mhz: int = 6
    ea_wake_up: int = 0
    minor_version: int = 0
    l1_basic_mode: int = 1

    def __post_init__(self) -> None:
        """Reject combinations that A/322 does not define."""
        if self.fft not in _FFT or self.constellation not in _CONSTELLATIONS or self.bandwidth_mhz not in _BSR:
            raise ValueError(f"unsupported FFT, constellation or bandwidth in {self}")
        if self.guard not in _GUARD_DX[self.fft] or self.pilot[0] not in _GUARD_DX[self.fft][self.guard]:
            raise ValueError(f"guard {self.guard} with pilot spacing {self.pilot[0]} is not allowed for {self.fft}")
        if self.pilot not in _SCATTERED_DB or (self.fft == "32k" and self.pilot[1] != 2):  # noqa: PLR2004
            raise ValueError(f"pilot pattern {self.pilot} is not allowed for {self.fft}")
        if self.pilot_boost not in range(5) or self.ea_wake_up not in range(4) or self.minor_version not in range(8) or self.l1_basic_mode not in range(1, 6):
            raise ValueError("pilot_boost 0-4, ea_wake_up 0-3, minor_version 0-7 and l1_basic_mode 1-5 are the defined ranges")
        if self.num_symbols < self.pilot[1] + 2:
            raise ValueError("the subframe needs at least D_Y + 2 symbols")
        if not 50e-3 <= self.frame_len / self.sample_rate_hz <= 5.0:  # noqa: PLR2004
            raise ValueError(f"frame lasts {1e3 * self.frame_len / self.sample_rate_hz:.1f} ms; A/322 allows 50 ms to 5 s")

    @property
    def sample_rate_hz(self) -> float:
        """Post-bootstrap (and IQ) sample rate [Hz]."""
        return (_BSR[self.bandwidth_mhz] + 16) * _BASE_RATE_HZ

    @property
    def fft_len(self) -> int:
        """Useful symbol length [samples]."""
        return _FFT[self.fft]

    @property
    def symbol_len(self) -> int:
        """Symbol length with guard interval [samples]."""
        return self.fft_len + self.guard

    @property
    def bootstrap_len(self) -> int:
        """Length of the 2 ms bootstrap [samples]."""
        return 4 * _NB_SYMBOL * (_BSR[self.bandwidth_mhz] + 16) // 16

    @property
    def frame_len(self) -> int:
        """Bootstrap, one preamble symbol and ``num_symbols`` payload symbols [samples]."""
        return self.bootstrap_len + (1 + self.num_symbols) * self.symbol_len

    @property
    def occupied_bandwidth_hz(self) -> float:
        """Width of the payload carriers [Hz]."""
        return _CARRIERS[self.fft][0] * self.sample_rate_hz / self.fft_len

    @property
    def preamble_dx(self) -> int:
        """Pilot spacing of the preamble symbol: the densest pattern of the guard interval, or 8 where the subframe uses it."""
        dx = min(_GUARD_DX[self.fft][self.guard])
        return 8 if self.fft == "32k" and self.guard in (3072, 3648) and self.pilot[0] == 8 else dx  # noqa: PLR2004

    @property
    def signalling(self) -> tuple[int, int, int]:
        """The 8-bit words of bootstrap symbols 1-3 (A/321 tables of clause 6)."""
        ms = 1e3 * self.frame_len / self.sample_rate_hz
        interval = next(x for x in range(31, -1, -1) if _min_time_ms(x) <= ms)
        rows = [(guard, dx) for guard, dxs in _GUARD_DX[self.fft].items() for dx in ((8, 3) if self.fft == "32k" and guard in (3072, 3648) else (min(dxs),))]
        structure = 5 * (_PREAMBLE_ROW[self.fft] + rows.index((self.guard, self.preamble_dx))) + self.l1_basic_mode - 1
        first = (self.ea_wake_up & 1) << 7 | interval << 2 | (self.bandwidth_mhz - 6)
        return first, (self.ea_wake_up >> 1) << 7 | _BSR[self.bandwidth_mhz], structure


def _min_time_ms(x: int) -> int:
    """Minimum time to the next frame of the same service [ms] for the 5-bit field ``x``."""
    base, step = ((50, 50), (500, 100), (1300, 200), (2900, 400))[x >> 3]
    return base + step * (x & 7)


# --- Bootstrap -----------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _bootstrap_sequences(minor_version: int) -> np.ndarray:
    """Frequency-domain sequences ``(4, 1499)`` on subcarriers -749..749 before cyclic shifting; the last symbol is inverted."""
    k = np.arange(_N_ZC)
    zc = np.exp(-1j * np.pi * _ZC_ROOT * (k * (k + 1) % (2 * _N_ZC)) / _N_ZC)
    register = [(_PN_SEEDS[minor_version] >> i) & 1 for i in range(16)]  # shifted out LSB first
    chips = 1.0 - 2.0 * cc.lfsr_sequence((1, 2, 15, 16), register, 4 * _N_H).reshape(4, _N_H)
    seq = zc * np.concatenate([chips, np.zeros((4, 1)), chips[:, ::-1]], axis=1) / np.sqrt(_N_ZC - 1)
    seq[3] *= -1.0
    return seq


def _relative_shift(word: int) -> int:
    """Gray-coded relative cyclic shift of an 8-bit signalling word [6.144 MHz samples]."""
    bits = np.array([(word >> (7 - i)) & 1 for i in range(_SIGNAL_BITS)])  # b0 is the most significant bit
    m = np.cumsum(bits) % 2  # m_10, m_9, ... m_3
    marker = 1 << (_SHIFT_BITS - 1 - _SIGNAL_BITS)
    return int(np.sum(m << np.arange(_SHIFT_BITS - 1, _SHIFT_BITS - 1 - _SIGNAL_BITS, -1))) + marker


def _shift_to_word(shift: int) -> int:
    """Inverse of :func:`_relative_shift` with rounding to the nearest legal shift."""
    m = [((shift & -8) >> i) & 1 for i in range(_SHIFT_BITS - 1, _SHIFT_BITS - 1 - _SIGNAL_BITS, -1)]
    bits = np.diff(np.concatenate([[0], m])) % 2
    return int("".join(map(str, bits)), 2)


def atsc3_bootstrap(signalling: tuple[int, int, int], *, minor_version: int = 0, bsr_coefficient: int = 0) -> np.ndarray:
    """Four bootstrap symbols (2 ms, unit power) sampled at ``(bsr_coefficient + 16) * 384`` kHz; 0 gives 6.144 MHz.

    ``signalling`` holds the 8-bit words of symbols 1-3.
    """
    if any(not 0 <= w < 1 << _SIGNAL_BITS for w in signalling):
        raise ValueError("signalling words are 8 bits")
    if not 0 <= bsr_coefficient <= 80:  # noqa: PLR2004
        raise ValueError("bsr_coefficient must lie in 0..80")
    k = np.arange(-_N_H, _N_H + 1)
    symbol_len = _NB_SYMBOL * (16 + bsr_coefficient) // 16
    t = np.arange(symbol_len) * 16 / (16 + bsr_coefficient)  # time in 6.144 MHz samples
    n_grid = _NB_FFT * (16 + bsr_coefficient) // 16
    shifts = np.cumsum([0, *(_relative_shift(w) for w in signalling)])
    out = []
    for n, seq in enumerate(_bootstrap_sequences(minor_version)):
        if n == 0:  # C-A-B: B repeats the last 504 samples of A one subcarrier higher
            parts = ((0, _NB_C, _NB_FFT - _NB_C, 0), (_NB_C, _NB_C + _NB_FFT, 0, 0), (_NB_C + _NB_FFT, _NB_SYMBOL, _NB_FFT - _NB_B, 1))
        else:  # B-C-A: B repeats the 504 samples of C one subcarrier lower
            parts = ((0, _NB_B, _NB_FFT - _NB_C, -1), (_NB_B, _NB_B + _NB_C, _NB_FFT - _NB_C, 0), (_NB_B + _NB_C, _NB_SYMBOL, 0, 0))
        y = np.empty(symbol_len, dtype=np.complex128)
        for begin, end, origin, offset in parts:
            sel = np.flatnonzero((t >= begin) & (t < end))
            spec = np.zeros(n_grid, dtype=np.complex128)
            spec[k] = seq * np.exp(2j * np.pi * k * (origin + t[sel[0]] - begin + shifts[n]) / _NB_FFT)
            wave = sp_fft.ifft(spec) * n_grid
            y[sel] = wave[: sel.size] * np.exp(2j * np.pi * offset * (t[sel] - _NB_C) / _NB_FFT)
        out.append(y)
    return np.concatenate(out)


# --- Subframe ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _SymbolMap:
    """Pilot carriers with their values, and payload carriers, of one symbol; index 0 is the lowest active carrier."""

    pilots: np.ndarray
    values: np.ndarray
    data: np.ndarray
    carriers: int


@lru_cache(maxsize=8)
def _symbol_maps(cfg: Atsc3Config) -> dict[str | int, _SymbolMap]:
    """Maps of the preamble symbol, the boundary symbols and the ``D_Y`` phases of ordinary symbols."""
    most, least = _CARRIERS[cfg.fft]
    register = [(0x1B >> i) & 1 for i in range(13)]
    sign = 1.0 - 2.0 * cc.lfsr_sequence((13, 12, 10, 9), register, most)
    dx, dy = cfg.pilot
    continual = _CONTINUAL[cfg.fft]

    def make(carriers: int, boosted: np.ndarray, boost_db: float) -> _SymbolMap:
        level = np.zeros(carriers)
        cp = continual - (most - carriers) // 2
        level[cp[(cp > 0) & (cp < carriers)]] = 10 ** (_CONTINUAL_DB / 20)
        level[boosted] = 10 ** (boost_db / 20)
        idx = np.flatnonzero(level)
        return _SymbolMap(idx, level[idx] * sign[idx], np.flatnonzero(level == 0), carriers)

    boost = _SCATTERED_DB[cfg.pilot][cfg.pilot_boost]
    extra = [0, most - 1, *_EXTRA[cfg.fft][dx][: 1 if dy == 2 else 3]]  # noqa: PLR2004
    maps: dict[str | int, _SymbolMap] = {phase: make(most, np.r_[np.arange(phase * dx, most, dx * dy), extra], boost) for phase in range(dy)}
    maps["boundary"] = make(most, np.r_[np.arange(0, most, dx), extra], boost)
    maps["preamble"] = make(least, np.arange(0, least, cfg.preamble_dx), _PREAMBLE_DB[cfg.fft][cfg.preamble_dx])
    return maps


def _null_cells(cfg: Atsc3Config) -> int:
    """Unmodulated cells of a boundary symbol: they offset its extra pilot power against an ordinary symbol."""
    maps = _symbol_maps(cfg)
    power = [np.sum(m.values**2) + m.data.size for m in (maps["boundary"], maps[0])]
    return round(power[0] - power[1])


def _frame_symbols(cfg: Atsc3Config) -> list[tuple[_SymbolMap, slice]]:
    """Map and used range of data carriers for the preamble and every payload symbol."""
    maps = _symbol_maps(cfg)
    nulls = _null_cells(cfg)
    edge = (maps["boundary"], slice(nulls // 2, maps["boundary"].data.size - (nulls + 1) // 2))
    inner = [(maps[n % cfg.pilot[1]], slice(None)) for n in range(1, cfg.num_symbols - 1)]
    return [(maps["preamble"], slice(None)), edge, *inner, edge]


def _cell_counts(cfg: Atsc3Config) -> np.ndarray:
    """Used data cells of the preamble and each payload symbol."""
    return np.array([m.data[used].size for m, used in _frame_symbols(cfg)])


class Atsc3Source(cc.FramedSource):
    """Continuous ATSC 3.0 emission; every frame carries fresh random payload bits."""

    def __init__(self, config: Atsc3Config | None = None, *, seed: int = 0) -> None:
        self.config = config or Atsc3Config()
        self.seed = int(seed)
        self.sample_rate_hz = self.config.sample_rate_hz
        self.frame_len = self.config.frame_len
        cfg = self.config
        self._bootstrap = atsc3_bootstrap(cfg.signalling, minor_version=cfg.minor_version, bsr_coefficient=_BSR[cfg.bandwidth_mhz])

    def payload_bits(self, frame: int) -> np.ndarray:
        """Uncoded bits of the payload cells of ``frame``, in cell order."""
        cfg = self.config
        rng = np.random.default_rng(derive_seed(self.seed, "atsc3", "payload", frame))
        return rng.integers(0, 2, int(_cell_counts(cfg)[1:].sum()) * _CONSTELLATIONS[cfg.constellation], dtype=np.uint8)

    def _render(self, frame_index: int) -> np.ndarray:
        cfg = self.config
        counts = _cell_counts(cfg)
        rng = np.random.default_rng(derive_seed(self.seed, "atsc3", "l1", frame_index))
        l1 = cc.gray_qam(rng.integers(0, 2, 2 * counts[0], dtype=np.uint8), 2)
        cells = np.concatenate([l1, cc.gray_qam(self.payload_bits(frame_index), _CONSTELLATIONS[cfg.constellation])])
        blocks = np.split(cells, np.cumsum(counts)[:-1])
        spec = np.zeros((counts.size, cfg.fft_len), dtype=np.complex64)
        for row, block, (m, used) in zip(spec, blocks, _frame_symbols(cfg), strict=True):
            bins = np.arange(m.carriers) - (m.carriers - 1) // 2
            row[bins[m.pilots]] = m.values
            row[bins[m.data[used]]] = block
            row *= cfg.fft_len / np.sqrt(np.sum(m.values**2) + block.size)
        x = sp_fft.ifft(spec, axis=1, overwrite_x=True)
        return np.concatenate([self._bootstrap, np.concatenate([x[:, -cfg.guard :], x], axis=1).reshape(-1)])


def modulate_atsc3(config: Atsc3Config | None = None, num_frames: int = 1, *, seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)``; ``truth["payload_bits"]`` is ``(num_frames, bits)`` of uncoded cell bits."""
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1")
    src = Atsc3Source(config, seed=seed)
    cfg = src.config
    truth = {
        "payload_bits": np.stack([src.payload_bits(k) for k in range(num_frames)]),
        "signalling": cfg.signalling,
        "frame_len": cfg.frame_len,
        "bootstrap_len": cfg.bootstrap_len,
        "symbol_len": cfg.symbol_len,
        "occupied_bandwidth_hz": cfg.occupied_bandwidth_hz,
    }
    return np.concatenate([src.frame(k) for k in range(num_frames)]), cfg.sample_rate_hz, truth


# --- Receiver ------------------------------------------------------------------------------------------------------------


def _acquire(iq: np.ndarray, cfg: Atsc3Config, max_cfo_hz: float) -> tuple[int, float]:
    """Start sample of the first complete frame and carrier offset [Hz] from bootstrap symbol 0, which carries no signalling."""
    fs = cfg.sample_rate_hz
    n0 = cfg.bootstrap_len // 4
    replica = atsc3_bootstrap(cfg.signalling, minor_version=cfg.minor_version, bsr_coefficient=_BSR[cfg.bandwidth_mhz])[:n0]
    window = iq[: cfg.frame_len + n0]
    size = sp_fft.next_fast_len(window.size + n0)
    spec = sp_fft.fft(window, size)
    t = np.arange(n0) / fs
    best = (-1.0, 0, 0.0)
    step = 1000.0  # half the inverse duration of the symbol
    for f in np.arange(-np.ceil(max_cfo_hz / step), np.ceil(max_cfo_hz / step) + 1) * step:
        corr = np.abs(sp_fft.ifft(spec * np.conj(sp_fft.fft(replica * np.exp(2j * np.pi * f * t), size)))[: window.size - n0 + 1])
        p = int(np.argmax(corr))
        best = max(best, (float(corr[p]), p, float(f)))
    start, coarse = best[1:]
    piece = window[start : start + n0] * np.conj(replica) * np.exp(-2j * np.pi * coarse * t)
    segments = piece[: n0 // 8 * 8].reshape(8, -1).sum(axis=1)
    fine = np.angle(np.sum(segments[1:] * np.conj(segments[:-1]))) / (2 * np.pi) * fs / (n0 // 8)
    return start, coarse + float(fine)


def _decode_signalling(boot: np.ndarray, cfg: Atsc3Config) -> tuple[int, ...]:
    """Signalling words from the cyclic-shift differences between successive bootstrap symbols."""
    n0 = boot.size // 4
    useful = _NB_FFT * n0 // _NB_SYMBOL
    k = np.arange(-_N_H, _N_H + 1)
    first = round(_NB_C * n0 / _NB_SYMBOL)
    z = []
    for n, seq in enumerate(_bootstrap_sequences(cfg.minor_version)):
        begin = n * n0 + (first if n == 0 else n0 - useful)
        z.append(sp_fft.fft(boot[begin : begin + useful])[k] * np.conj(seq))
    words = []
    for previous, current in pairwise(z):
        spec = np.zeros(_NB_FFT, dtype=np.complex128)
        spec[k] = np.conj(current * np.conj(previous))
        words.append(_shift_to_word(int(np.argmax(np.abs(sp_fft.ifft(spec))))))
    return tuple(words)


def demodulate_atsc3(iq: np.ndarray, config: Atsc3Config, *, max_cfo_hz: float = 3000.0) -> dict[str, Any]:
    """Recover the payload cells of every complete frame in IQ at ``config.sample_rate_hz``.

    Synchronises on the bootstrap, averages the channel seen by the pilots over each frame (so the channel must be static for a frame
    and its delay spread inside the guard interval) and slices each cell. Returns ``payload_bits`` ``(frames, bits)``, ``signalling``
    (decoded from the first bootstrap), ``mer_db``, ``cfo_hz`` and ``start_sample``.
    """
    cfg = config
    iq = np.asarray(iq)
    if iq.size < cfg.frame_len:
        raise ValueError("capture is shorter than one frame")
    start, cfo = _acquire(iq, cfg, max_cfo_hz)
    frames = (iq.size - start) // cfg.frame_len
    if frames < 1:
        raise ValueError("no complete frame in the capture")
    n, back = cfg.fft_len, cfg.guard // 4  # FFT window opened a quarter guard early
    symbols = _frame_symbols(cfg)[1:]
    centre = np.arange(_CARRIERS[cfg.fft][0]) - (_CARRIERS[cfg.fft][0] - 1) // 2
    v = _CONSTELLATIONS[cfg.constellation]
    bits, cells = [], []
    signalling: tuple[int, ...] = ()
    for f in range(frames):
        t = start + f * cfg.frame_len + np.arange(cfg.frame_len)
        x = iq[t] * np.exp(-2j * np.pi * cfo / cfg.sample_rate_hz * t)
        signalling = signalling or _decode_signalling(x[: cfg.bootstrap_len], cfg)
        body = x[cfg.bootstrap_len + cfg.symbol_len :].reshape(-1, cfg.symbol_len)[:, cfg.guard - back : cfg.guard - back + n]
        y = sp_fft.fft(body, axis=1)[:, centre] * np.exp(2j * np.pi * centre * back / n)
        total, weight = np.zeros(centre.size, dtype=np.complex128), np.zeros(centre.size)
        continual = _CONTINUAL[cfg.fft]
        y *= np.exp(-1j * np.angle(y[:, continual] @ np.conj(y[0, continual])))[:, None]  # residual carrier phase
        for row, (m, _) in zip(y, symbols, strict=True):
            total[m.pilots] += row[m.pilots] * m.values
            weight[m.pilots] += m.values**2
        known = np.flatnonzero(weight)
        y /= cc.channel_interpolator(known, np.arange(centre.size), (cfg.guard / 2 - back) / n, cfg.guard / n) @ (total[known] / weight[known])
        got = np.concatenate([row[m.data[used]] for row, (m, used) in zip(y, symbols, strict=True)])
        cells.append(got)
        bits.append((cc.qam_llr(got, v) < 0).astype(np.uint8).reshape(-1))
    received = np.concatenate(cells)
    return {
        "payload_bits": np.stack(bits),
        "signalling": signalling,
        "mer_db": cc.mer_db(received, cc.gray_qam(np.concatenate(bits), v)),
        "cfo_hz": cfo,
        "start_sample": start,
    }
