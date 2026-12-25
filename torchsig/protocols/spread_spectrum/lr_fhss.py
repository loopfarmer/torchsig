"""LR-FHSS: LoRa long-range frequency-hopping physical layer (LoRaWAN DR8-DR11 class), encoder and hard/soft decoder.

There is no open standard text for the bit level. Every constant here comes from Semtech's published reference driver
(``lr_fhss_mac.c``, ``lr_fhss_mac.h`` and ``sx126x_lr_fhss.c`` in Lora-net/sx126x_driver, Clear BSD), restated as
polynomials instead of lookup tables: payload CRC-16 0x755B, header CRC-8 0x2F, convolutional generators, whitening,
interleavers and the hop LFSR. Semtech AN1200.64 and Boquet et al., "LR-FHSS: Overview and Performance Analysis",
arXiv:2010.00491 give the air interface: GMSK with BT = 1 at 488.28125 bit/s, headers of 114 bits (233.472 ms) and
payload fragments of 50 bits (102.4 ms).

Not established from those sources: whether a 1 is the upper or lower GMSK frequency (upper is used here), the phase
between hops (random here), and the extra symbol the driver adds to the first header (omitted). The driver's alternate
half-bitrate header offset is included.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isqrt

import numpy as np
from numba import njit

from torchsig.protocols.spread_spectrum.dsss import bits_to_bytes, bytes_to_bits
from torchsig.protocols.spread_spectrum.fhss import HopModulation, HopWaveform, Synthesizer, assemble_hops

__all__ = ["LR_FHSS_BIT_RATE_HZ", "LrFhssConfig", "LrFhssFrame", "decode_lr_fhss", "encode_lr_fhss", "lr_fhss_hop_grid", "lr_fhss_waveform"]

LR_FHSS_BIT_RATE_HZ = 488.28125
_CHANNELS = (80, 176, 280, 376, 688, 792, 1480, 1584, 3120, 3224)  # per bandwidth index, in units of the bit rate
_WIDE_GRID_STEPS = 52  # 25.4 kHz grid; the narrow grid is 8 steps = 3.9 kHz
_NARROW_GRID_STEPS = 8
_RATES = {"5/6": 0, "2/3": 1, "1/2": 2, "1/3": 3}
_PUNCTURE = {"5/6": (1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0), "2/3": (1, 1, 0, 0, 1, 0), "1/2": (1, 1, 0), "1/3": (1, 1, 1)}
_SYNC_WORD = 0x2C0F7995
_HEADER_BITS = 114
_FRAGMENT_BITS = 48
_PAYLOAD_CODE = ((0o155, 0o117, 0o127), 6)  # generators over (state, new bit) and memory
_HEADER_CODE = ((0o35, 0o23), 4)
_HEADER_INTERLEAVER = np.concatenate([np.arange(a, 80, 18) for a in (0, 4, 8, 12, 16, 1, 5, 9, 13, 17, 2, 6, 10, 14, 3, 7, 11, 15)])


@dataclass(frozen=True)
class LrFhssConfig:
    """Transmission parameters; the default is LoRaWAN EU868 DR8 (137 kHz, rate 1/3, three headers)."""

    coding_rate: str = "1/3"
    bandwidth_index: int = 2
    header_count: int = 3
    hop_sequence_id: int = 0
    device_offset: int = 0
    wide_grid: bool = False
    sync_word: int = _SYNC_WORD

    def __post_init__(self) -> None:
        """Validate against the driver's limits."""
        if self.coding_rate not in _RATES:
            raise ValueError(f"coding_rate must be one of {sorted(_RATES)}")
        if not 0 <= self.bandwidth_index < len(_CHANNELS) or not 1 <= self.header_count <= 4:  # noqa: PLR2004
            raise ValueError("bandwidth_index must be 0..9 and header_count 1..4")
        if self.wide_grid and self.bandwidth_index < 6:  # noqa: PLR2004
            raise ValueError("the 25.4 kHz grid needs a bandwidth of at least 722 kHz (index 6)")
        half = self.grid_steps // 2
        if not -half <= self.device_offset < half:
            raise ValueError(f"device_offset must be in {-half}..{half - 1}")
        limit = 384 if self.wide_grid or self.bandwidth_index < 4 else 512  # noqa: PLR2004
        if not 0 <= self.hop_sequence_id < limit:
            raise ValueError(f"hop_sequence_id must be below {limit} for this bandwidth")

    @classmethod
    def lorawan(cls, data_rate: int, **changes: int) -> LrFhssConfig:
        """EU868 data rates DR8-DR11 of LoRaWAN RP002: 137 or 336 kHz, rate 1/3 with 3 headers or 2/3 with 2."""
        if data_rate not in {8, 9, 10, 11}:
            raise ValueError("LR-FHSS data rates are 8..11")
        robust = data_rate % 2 == 0
        return cls("1/3" if robust else "2/3", 2 if data_rate < 10 else 4, 3 if robust else 2, **changes)  # noqa: PLR2004

    @property
    def grid_steps(self) -> int:
        """Hop spacing in units of the bit rate."""
        return _WIDE_GRID_STEPS if self.wide_grid else _NARROW_GRID_STEPS

    @property
    def num_grid(self) -> int:
        """Number of hop channels available to one transmission."""
        return _CHANNELS[self.bandwidth_index] // self.grid_steps


def lr_fhss_hop_grid(config: LrFhssConfig, num_hops: int) -> np.ndarray:
    """Signed grid index of each hop, headers first (driver functions ``lr_fhss_get_hop_params``/``_next_freq_in_grid``)."""
    n_grid, seq = config.num_grid, config.hop_sequence_id
    state = 6
    if n_grid <= 62:  # noqa: PLR2004
        polynomial, seed = (33, 45, 48, 51, 54, 57)[seq >> 6], seq & 0x3F
        state = 56 if n_grid >= 60 else 6  # noqa: PLR2004
    elif n_grid <= 99:  # noqa: PLR2004
        polynomial, seed = (65, 68, 71, 72)[seq >> 7], seq & 0x7F
    elif n_grid <= 198:  # noqa: PLR2004
        polynomial, seed = (142, 149)[seq >> 8], seq & 0xFF
    else:
        polynomial, seed = 264, seq
    out = []
    for _ in range(4 - config.header_count + num_hops):  # fewer than four headers skip the first states
        hop = n_grid + 1
        while hop > n_grid:
            state = (state >> 1) ^ (polynomial if state & 1 else 0)
            hop = seed ^ state if seed != state else seed
        out.append(hop - 1)
    grid = np.array(out[4 - config.header_count :], dtype=np.int64)
    return np.where(grid < n_grid // 2, grid, grid - n_grid)


def _crc(data: bytes, polynomial: int, width: int) -> int:
    """MSB-first CRC preset to all ones."""
    mask = (1 << width) - 1
    crc = mask
    for byte in data:
        crc ^= byte << (width - 8)
        for _ in range(8):
            crc = ((crc << 1) ^ (polynomial if crc >> (width - 1) else 0)) & mask
    return crc


def _whiten(data: bytes, *, inverse: bool = False) -> bytes:
    lfsr, out = 0xFF, bytearray()
    for byte in data:
        u = byte ^ lfsr
        out.append(((byte & 0x0F) << 4 | byte >> 4) ^ lfsr if inverse else (u & 0x0F) << 4 | u >> 4)
        lfsr = ((lfsr << 1) & 0xFF) | (((lfsr >> 7) ^ (lfsr >> 5) ^ (lfsr >> 4) ^ (lfsr >> 3)) & 1)
    return bytes(out)


def _outputs(code: tuple[tuple[int, ...], int]) -> np.ndarray:
    """Coded bits for every register content ``2 * state + bit``."""
    generators, memory = code
    register = np.arange(1 << (memory + 1))
    return np.stack([np.bitwise_count(register & g) & 1 for g in generators], axis=1).astype(np.uint8)


def _convolve(bits: np.ndarray, code: tuple[tuple[int, ...], int], *, tail_biting: bool = False) -> np.ndarray:
    memory = code[1]
    history = np.concatenate([bits[-memory:] if tail_biting else np.zeros(memory, dtype=np.uint8), bits]).astype(np.int64)
    register = sum(history[memory - k : history.size - k] << k for k in range(memory + 1))
    return _outputs(code)[register].reshape(-1)


@njit(cache=True)
def _viterbi_core(soft: np.ndarray, outputs: np.ndarray, metric: np.ndarray) -> np.ndarray:
    steps, n_out = soft.shape
    n_state = metric.size
    half = n_state // 2
    came = np.zeros((steps, n_state), dtype=np.uint8)
    for t in range(steps):
        new = np.empty(n_state)
        for state in range(n_state):  # new state = (2 * old + bit) mod n_state, so old = state >> 1 with either MSB
            best = -np.inf
            for msb in range(2):
                old = (state >> 1) + msb * half
                register = 2 * old + (state & 1)
                m = metric[old]
                for k in range(n_out):
                    m += soft[t, k] if outputs[register, k] else -soft[t, k]
                if m > best:
                    best = m
                    came[t, state] = msb
            new[state] = best
        metric[:] = new
    state = int(np.argmax(metric))
    bits = np.empty(steps, dtype=np.uint8)
    for t in range(steps - 1, -1, -1):
        bits[t] = state & 1
        state = (state >> 1) + came[t, state] * half
    return bits


def _viterbi(soft: np.ndarray, code: tuple[tuple[int, ...], int], *, tail_biting: bool = False) -> np.ndarray:
    """Maximum-likelihood sequence for soft values (positive = 1). Tail-biting frames are decoded from three repetitions."""
    s = np.asarray(soft, dtype=np.float64).reshape(-1, len(code[0]))
    metric = np.zeros(1 << code[1])
    if tail_biting:
        return _viterbi_core(np.concatenate([s, s, s]), _outputs(code), metric)[len(s) : 2 * len(s)]
    metric[1:] = -np.inf
    return _viterbi_core(s, _outputs(code), metric)


def _interleaver(num_bits: int) -> np.ndarray:
    """Read order of the coded payload bits."""
    root = isqrt(num_bits - 1) + 1
    half, step = root // 2, 2 * root
    order = np.empty(num_bits, dtype=np.int64)
    pos = start = first = 0
    for i in range(num_bits):
        order[i] = pos
        pos += step
        if pos >= num_bits:
            start += half
            if start >= step:
                first += 1
                start = first
            pos = start
    return order


def _coded_length(payload_len: int, coding_rate: str) -> tuple[int, np.ndarray]:
    """Uncoded bit count (payload, CRC, tail) and the mask of transmitted rate-1/3 bits."""
    n = 8 * (payload_len + 2) + 6
    return n, np.resize(np.array(_PUNCTURE[coding_rate], dtype=bool), 3 * n)


def encode_lr_fhss(payload: bytes, config: LrFhssConfig | None = None) -> tuple[np.ndarray, ...]:
    """Channel bits of every hop: ``header_count`` headers of 114 bits, then fragments of up to 50 bits."""
    cfg = config or LrFhssConfig()
    if not 1 <= len(payload) <= 255:  # noqa: PLR2004
        raise ValueError("payload must hold 1..255 bytes")
    seq, bw = cfg.hop_sequence_id, cfg.bandwidth_index
    sync = bytes_to_bits(cfg.sync_word.to_bytes(4, "big"))
    guard = np.zeros(2, dtype=np.uint8)
    hops = []
    for i in range(cfg.header_count):
        raw = bytes(
            [
                len(payload),
                (_RATES[cfg.coding_rate] << 3) | (0 if cfg.wide_grid else 4) | 2 | (bw >> 3),
                ((bw & 7) << 5) | (seq >> 4),
                ((seq & 15) << 4) | ((cfg.header_count - i - 1) << 2),
            ]
        )
        coded = _convolve(bytes_to_bits(raw + bytes([_crc(raw, 0x2F, 8)])), _HEADER_CODE, tail_biting=True)[_HEADER_INTERLEAVER]
        hops.append(np.concatenate([guard, coded[:40], sync, coded[40:]]))
    white = _whiten(payload)
    _, mask = _coded_length(len(payload), cfg.coding_rate)
    bits = np.concatenate([bytes_to_bits(white + _crc(white, 0x755B, 16).to_bytes(2, "big")), np.zeros(6, dtype=np.uint8)])
    coded = _convolve(bits, _PAYLOAD_CODE)[mask]
    coded = coded[_interleaver(coded.size)]
    hops += [np.concatenate([guard, coded[k : k + _FRAGMENT_BITS]]) for k in range(0, coded.size, _FRAGMENT_BITS)]
    return tuple(hops)


@dataclass(frozen=True)
class LrFhssFrame:
    """Decoded frame. Header fields come from the first header with a good CRC."""

    payload: bytes
    crc_ok: bool
    config: LrFhssConfig


def decode_lr_fhss(hop_soft_bits: list[np.ndarray], *, sync_word: int = _SYNC_WORD) -> LrFhssFrame | None:
    """Decode soft values (positive = 1) of every hop in order, headers first; erased hops are arrays of zeros.

    Returns ``None`` when no header survives. The decoder reads coding rate, length and hop sequence from the header. Noise
    passes the 8-bit header CRC once in 256, so a header with impossible fields or the wrong frame length is skipped.
    """
    for soft in hop_soft_bits[:4]:
        if len(soft) != _HEADER_BITS:
            break
        s = np.asarray(soft, dtype=np.float64)
        coded = np.empty(80)
        coded[_HEADER_INTERLEAVER] = np.concatenate([s[2:42], s[74:114]])
        raw = bits_to_bytes(_viterbi(coded, _HEADER_CODE, tail_biting=True))
        if _crc(raw[:4], 0x2F, 8) != raw[4]:
            continue
        length = raw[0]
        n_headers = sum(len(h) == _HEADER_BITS for h in hop_soft_bits)
        rate = next(k for k, v in _RATES.items() if v == (raw[1] >> 3) & 3)
        try:
            cfg = LrFhssConfig(rate, ((raw[1] & 1) << 3) | raw[2] >> 5, n_headers, ((raw[2] & 31) << 4) | raw[3] >> 4, 0, not raw[1] & 4, sync_word)
        except ValueError:
            continue
        n, mask = _coded_length(length, rate)
        received = np.concatenate([np.asarray(h, dtype=np.float64)[2:] for h in hop_soft_bits[n_headers:]])
        m = int(np.count_nonzero(mask))
        if length == 0 or received.size != m:
            continue
        punctured = np.empty(m)
        punctured[_interleaver(m)] = received
        full = np.zeros(3 * n)
        full[mask] = punctured
        white = bits_to_bytes(_viterbi(full, _PAYLOAD_CODE)[: 8 * (length + 2)])
        ok = _crc(white[:-2], 0x755B, 16) == int.from_bytes(white[-2:], "big")
        return LrFhssFrame(_whiten(white[:-2], inverse=True), ok, cfg)
    return None


def lr_fhss_waveform(payload: bytes, config: LrFhssConfig | None = None, *, carrier_hz: float = 868.1e6, sample_rate_hz: float | None = None, start_s: float = 0.0, ffo: float = 0.0, seed: int = 0) -> HopWaveform:
    """Frame as a :class:`~torchsig.protocols.spread_spectrum.fhss.HopWaveform`; hops follow each other without a guard."""
    cfg = config or LrFhssConfig()
    bits = encode_lr_fhss(payload, cfg)
    n_grid, steps = cfg.num_grid, cfg.grid_steps
    grid = lr_fhss_hop_grid(cfg, len(bits))
    offset = -(grid * steps + cfg.device_offset + (1 + n_grid % 2) * steps // 2).astype(np.float64)
    header = np.arange(len(bits)) < cfg.header_count
    offset[header & ((cfg.header_count - np.arange(len(bits))) % 2 == 0)] += 0.5
    lengths = np.array([b.size for b in bits])
    start = start_s + np.concatenate([[0], np.cumsum(lengths)[:-1]]) / LR_FHSS_BIT_RATE_HZ
    return assemble_hops(
        grid + n_grid // 2,
        carrier_hz + offset * LR_FHSS_BIT_RATE_HZ,
        start,
        start,
        lengths,
        bits,
        HopModulation("gmsk", LR_FHSS_BIT_RATE_HZ, bt=1.0),
        Synthesizer(),
        sample_rate_hz=sample_rate_hz or ceil(1.5 * _CHANNELS[cfg.bandwidth_index]) * LR_FHSS_BIT_RATE_HZ,
        carrier_hz=carrier_hz,
        seed=seed,
        ffo=ffo,
    )
