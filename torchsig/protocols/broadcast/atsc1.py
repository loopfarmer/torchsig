"""ATSC 1.0 8-VSB transmitter and reference receiver (ATSC A/53 Part 2, section 5).

Implemented: data randomiser, RS(207,187), 52-segment convolutional byte interleaver, 12-way intrasegment-interleaved
rate-2/3 trellis code with precoder, segment sync, field sync (PN511, three PN63, mode word, 12 repeated symbols), in-phase
pilot of 1.25 and linear-phase root-raised-cosine VSB shaping (alpha = 0.1152).

Omitted: A/153 mobile and E-VSB services (their signalling symbols carry the plain PN63 continuation), 16-VSB, and any
transmitter non-linearity or adjacent-channel emission mask.

A trellis coder never forgets its input, so a stream of random data cannot be started in the middle. The transmitter here
steers up to 41 payload bits per frame such that all twelve coders return to state zero at every frame boundary. The result is an
ordinary A/53 stream in which any frame can be computed on its own.

IQ is centred on the 6 MHz channel centre and sampled at the symbol rate 4.5e6/286*684 = 10.762238 MHz (one complex sample per
symbol) with unit mean power. The spectrum is upright: the pilot lies at -fs/4, 309.441 kHz above the lower channel edge.

The A/53 text itself was not reachable while writing this; constants come from the open GNU Radio gr-dtv implementation and
are cross-checked in the tests by code distance, sequence and spectral properties.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numba import njit
from scipy import fft as sp_fft
from scipy import signal as sp_signal

from torchsig.protocols.broadcast import _coding as cc

__all__ = ["ATSC1_PILOT_OFFSET_HZ", "ATSC1_SYMBOL_RATE_HZ", "Atsc1Config", "Atsc1Source", "demodulate_atsc1", "modulate_atsc1"]

ATSC1_SYMBOL_RATE_HZ = 4.5e6 / 286.0 * 684.0
ATSC1_PILOT_OFFSET_HZ = -ATSC1_SYMBOL_RATE_HZ / 4.0  # relative to the channel centre
_ALPHA = 0.1152
_PILOT = 1.25
_SEGMENT = 832
_DATA_SYMBOLS = 828
_FIELD_SEGMENTS = 312  # data segments; one more carries the field sync
_FIELD_LEN = (_FIELD_SEGMENTS + 1) * _SEGMENT
_FRAME_PACKETS = 2 * _FIELD_SEGMENTS
_RS_PARITY = 20
_RS_BYTES = 207
_FORNEY = (52, 4)
_INTERLEAVER_SEGMENTS = 52  # (52 - 1) * 4 * 52 = 10608 bytes of memory rounded up to whole segments
_LANES = 12
_GROUPS_PER_SEGMENT = _DATA_SYMBOLS // _LANES
_FRAME_GROUPS = _FRAME_PACKETS * _GROUPS_PER_SEGMENT
_LEVELS = 2.0 * np.arange(8) - 7.0
_SEGMENT_SYNC = np.array([5.0, -5.0, -5.0, 5.0])
_MODE_8VSB = np.array([int(c) for c in "000010100101111101011010"], dtype=np.uint8)
_KNOWN_SYNC = _SEGMENT - _LANES  # field-sync symbols that do not depend on the data
_MIDDLE_PN63 = slice(4 + 511 + 63, 4 + 511 + 126)
_PULSE_HALF = 256
_STEERED_PACKET = 400  # a packet whose 207 bytes all leave the interleaver inside its own frame
_BALANCE_BYTE = 51  # payload byte of the last packet of a frame that falls on interleaver branch 0
_STEERING_RANK = 33  # 36 state bits less the 3 fixed by the RS root alpha^0 (all bytes of a codeword XOR to zero)
_EQ_HALF = 24
_RIDGE = 1e-4


@dataclass(frozen=True)
class Atsc1Config:
    """8-VSB has no transmission options; ``pilot_level`` (nominal 1.25) allows pilot-reduced or pilot-boosted stations."""

    pilot_level: float = _PILOT

    def __post_init__(self) -> None:
        """Validate the pilot."""
        if self.pilot_level < 0.0:
            raise ValueError("pilot_level must not be negative")

    @property
    def sample_rate_hz(self) -> float:
        """Symbol rate, also the sample rate."""
        return ATSC1_SYMBOL_RATE_HZ


# --- Sequences and index tables -------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _randomizer() -> np.ndarray:
    """PRBS bytes of one data field: ``X^16+X^13+X^12+X^11+X^7+X^6+X^3+X+1`` preloaded with 0xF180, clocked once per byte."""
    out = np.empty(_FIELD_SEGMENTS * (_RS_BYTES - _RS_PARITY), dtype=np.uint8)
    state = 0x018F  # 0xF180 with stage X^1 in the least significant position reversed
    for i in range(out.size):
        out[i] = sum(((state >> src) & 1) << bit for bit, src in enumerate((15, 13, 12, 9, 5, 4, 3, 2)))
        state = ((state ^ 0xA638) >> 1) | 0x8000 if state & 1 else state >> 1
    return out


@lru_cache(maxsize=2)
def _field_sync(field_index: int) -> np.ndarray:
    """The 820 data-independent symbols of the field-sync segment, levels +/-5; the middle PN63 is inverted in odd fields."""
    pn511 = cc.lfsr_sequence((2, 3, 5, 6, 8, 9), (0, 0, 0, 0, 0, 0, 0, 1, 0), 511)
    pn63 = cc.lfsr_sequence((5, 6), (1, 1, 1, 0, 0, 1), 63)
    middle = pn63 ^ (field_index & 1)
    bits = np.concatenate([pn511, pn63, middle, pn63, _MODE_8VSB, np.resize(pn63, 92)])
    return np.concatenate([_SEGMENT_SYNC, 10.0 * bits - 5.0])


@lru_cache(maxsize=1)
def _trellis_mux() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(byte, shift)`` feeding each coder ``[group, coder]`` over one frame and the coder that sends symbol ``[group, i]``.

    The coder order advances by four after each segment sync, and a coder keeps the byte it was loaded with until all four
    dibits are sent, MSB first.
    """
    group = np.arange(_FRAME_GROUPS)
    rotation = 4 * ((group // _GROUPS_PER_SEGMENT) % 3)
    chunk = group // 4
    coder = np.arange(_LANES)
    byte = 12 * chunk[:, None] + (coder[None, :] - rotation[4 * chunk][:, None]) % _LANES
    order = (rotation[:, None] + coder[None, :]) % _LANES
    return byte, 6 - 2 * (group % 4), order


@njit(cache=True)
def _trellis_encode(dibits: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Run the coders from state zero; ``state = (precoder, S1, S0)`` with ``Z0 = S0``."""
    state = np.zeros(dibits.shape[1], dtype=np.int64)
    for g in range(dibits.shape[0]):
        for e in range(dibits.shape[1]):
            s = state[e]
            x2, x1 = dibits[g, e] >> 1, dibits[g, e] & 1
            y2 = (s >> 2) ^ x2
            out[g, e] = (y2 << 2) | (x1 << 1) | (s & 1)
            state[e] = (y2 << 2) | ((s & 1) << 1) | (((s >> 1) & 1) ^ x1)
    return state


@njit(cache=True)
def _trellis_decode(soft: np.ndarray, levels: np.ndarray, out: np.ndarray) -> None:
    """Per-coder Viterbi decoding of ``[group, coder]`` symbol values into dibits, starting from an unknown state."""
    groups, lanes = soft.shape
    back = np.empty((groups, 8), dtype=np.uint8)  # previous state << 2 | dibit
    for e in range(lanes):
        metric = np.zeros(8)
        for g in range(groups):
            new = np.full(8, 1e30)
            for s in range(8):
                for d in range(4):
                    y2 = (s >> 2) ^ (d >> 1)
                    ns = (y2 << 2) | ((s & 1) << 1) | (((s >> 1) & 1) ^ (d & 1))
                    m = metric[s] + (soft[g, e] - levels[(y2 << 2) | ((d & 1) << 1) | (s & 1)]) ** 2
                    if m < new[ns]:
                        new[ns] = m
                        back[g, ns] = (s << 2) | d
            metric = new - new.min()
        s = np.int64(np.argmin(metric))
        for g in range(groups - 1, -1, -1):
            out[g, e] = back[g, s] & 3
            s = np.int64(back[g, s]) >> 2


@lru_cache(maxsize=1)
def _steering() -> tuple[np.ndarray, np.ndarray]:
    """Payload bit numbers of the steered packet and the GF(2) matrix that maps an end state to the flips cancelling it.

    Any codeword that lies wholly inside the frame leaves the XOR of the twelve coder states unchanged. That sum is therefore
    kept at zero separately, by :meth:`Atsc1Source._code_frame` balancing the bytes that spill into the next frame.
    """
    bits = np.arange(24, 8 * (_RS_BYTES - _RS_PARITY), 7)[:192]  # behind the three header bytes that follow the sync byte
    delta = np.zeros((bits.size, 8 * (_RS_BYTES - _RS_PARITY)), dtype=np.uint8)
    delta[np.arange(bits.size), bits] = 1
    words = cc.rs_encode(np.packbits(delta, axis=1), _RS_PARITY)
    position = _STEERED_PACKET * _RS_BYTES + np.arange(_RS_BYTES)
    position = position + (position % _FORNEY[0]) * _FORNEY[0] * _FORNEY[1]  # where each byte leaves the interleaver
    byte, shift, _ = _trellis_mux()
    effect = np.zeros((36, bits.size), dtype=np.uint8)
    for i, word in enumerate(words):
        stream = np.zeros(_FRAME_PACKETS * _RS_BYTES, dtype=np.uint8)
        stream[position] = word
        state = _trellis_encode((stream[byte] >> shift[:, None]) & 3, np.empty(byte.shape, dtype=np.uint8))
        effect[:, i] = ((state[:, None] >> np.arange(3)) & 1).reshape(-1)
    work = np.concatenate([effect, np.eye(36, dtype=np.uint8)], axis=1)
    pivots: list[int] = []
    for col in range(bits.size):
        row = len(pivots)
        hit = np.flatnonzero(work[row:, col])
        if hit.size == 0:
            continue
        work[[row, row + hit[0]]] = work[[row + hit[0], row]]
        others = np.flatnonzero(work[:, col])
        work[others[others != row]] ^= work[row]
        pivots.append(col)
        if len(pivots) == _STEERING_RANK:
            return bits[pivots], work[:_STEERING_RANK, bits.size :]
    raise RuntimeError("steering bits do not span the trellis state")


@lru_cache(maxsize=1)
def _pulse() -> np.ndarray:
    """Unit-energy root-raised-cosine low-pass, half-power at ``fs/4``, taps ``-_PULSE_HALF ... _PULSE_HALF``."""
    t = np.arange(-_PULSE_HALF, _PULSE_HALF + 1) / 2.0  # in periods of the equivalent rate fs/2
    a = _ALPHA
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (np.pi * t * (1 - (4 * a * t) ** 2))
    h[_PULSE_HALF] = 1.0 - a + 4 * a / np.pi  # 4*a*t = 1 falls between samples for this alpha
    h *= np.kaiser(h.size, 3.0)
    return h / np.sqrt(np.sum(h**2))


# --- Transmitter ----------------------------------------------------------------------------------------------------------


class Atsc1Source(cc.FramedSource):
    """Continuous 8-VSB transmission; one frame is one VSB data frame (two fields, 626 segments, 48.4 ms)."""

    sample_rate_hz = ATSC1_SYMBOL_RATE_HZ
    frame_len = 2 * _FIELD_LEN

    def __init__(self, config: Atsc1Config | None = None, *, seed: int = 0) -> None:
        self.config = config or Atsc1Config()
        self.seed = int(seed)
        self._coded = lru_cache(maxsize=4)(self._code_frame)

    def ts_packets(self, frame: int) -> np.ndarray:
        """The 624 transport packets of data frame ``frame``."""
        return self._coded(int(frame))[0]

    def _balanced_packets(self, frame: int) -> np.ndarray:
        """Random packets whose bytes still inside the interleaver at the frame end XOR to zero."""
        packets = cc.random_ts_packets(self.seed, frame, _FRAME_PACKETS)
        words = self._rs_words(packets).reshape(-1)
        n = np.arange(words.size)
        spill = words[n + (n % _FORNEY[0]) * _FORNEY[0] * _FORNEY[1] >= words.size]
        packets[-1, 1 + _BALANCE_BYTE] ^= np.bitwise_xor.reduce(spill)
        return packets

    def _rs_words(self, packets: np.ndarray) -> np.ndarray:
        return cc.rs_encode(packets[:, 1:] ^ np.tile(_randomizer(), 2).reshape(_FRAME_PACKETS, -1), _RS_PARITY)

    def _trellis(self, words: np.ndarray, previous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stream = np.concatenate([previous[-_INTERLEAVER_SEGMENTS:], words]).reshape(-1)
        stream = cc.forney_interleave(stream, *_FORNEY, history=_INTERLEAVER_SEGMENTS * _RS_BYTES)
        byte, shift, order = _trellis_mux()
        coded = np.empty(byte.shape, dtype=np.uint8)
        state = _trellis_encode((stream[byte] >> shift[:, None]) & 3, coded)
        return np.take_along_axis(coded, order, axis=1).reshape(_FRAME_PACKETS, _DATA_SYMBOLS), state

    def _code_frame(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Steered transport packets and the 3-bit trellis symbols ``(624, 828)`` of one frame."""
        previous = self._rs_words(self._balanced_packets(frame - 1))
        packets = self._balanced_packets(frame)
        _, state = self._trellis(self._rs_words(packets), previous)
        positions, solve = _steering()
        flips = np.zeros(8 * (_RS_BYTES - _RS_PARITY), dtype=np.uint8)
        flips[positions] = (solve @ ((state[:, None] >> np.arange(3)) & 1).reshape(-1)) & 1
        packets[_STEERED_PACKET, 1:] ^= np.packbits(flips)
        return packets, self._trellis(self._rs_words(packets), previous)[0]

    def symbols(self, frame: int) -> np.ndarray:
        """All ``2 * 313 * 832`` symbol levels of one frame, sync included and pilot excluded."""
        out = np.empty((2, _FIELD_SEGMENTS + 1, _SEGMENT))
        data = _LEVELS[self._coded(frame)[1]].reshape(2, _FIELD_SEGMENTS, _DATA_SYMBOLS)
        before = _LEVELS[self._coded(frame - 1)[1][-1, -_LANES:]]
        out[:, 1:, :4] = _SEGMENT_SYNC
        out[:, 1:, 4:] = data
        for f, tail in enumerate((before, data[0, -1, -_LANES:])):
            out[f, 0] = np.concatenate([_field_sync(f), tail])
        return out.reshape(-1)

    def _render(self, frame_index: int) -> np.ndarray:
        a = np.concatenate([self.symbols(frame_index - 1)[-_PULSE_HALF:], self.symbols(frame_index), self.symbols(frame_index + 1)[:_PULSE_HALF]]) + self.config.pilot_level
        n = frame_index * self.frame_len + np.arange(-_PULSE_HALF, self.frame_len + _PULSE_HALF)
        shifted = a * np.array([1, -1j, -1, 1j])[n % 4]  # pilot moved from 0 Hz to -fs/4
        sync = (4 * _FIELD_SEGMENTS + _SEGMENT) / _FIELD_LEN
        power = 21.0 * (1.0 - sync) + 25.0 * sync + self.config.pilot_level**2
        return sp_signal.oaconvolve(shifted, _pulse(), mode="valid") / np.sqrt(power)


def modulate_atsc1(config: Atsc1Config | None = None, num_frames: int = 1, *, seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)`` for ``num_frames`` VSB data frames.

    ``truth["symbols"]`` are the transmitted levels (symbol ``n`` is centred on sample ``n``) and ``truth["ts_packets"]`` the
    transport packets; the last 52 leave the byte interleaver partly in the next frame.
    """
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1")
    src = Atsc1Source(config, seed=seed)
    truth = {
        "ts_packets": np.concatenate([src.ts_packets(k) for k in range(num_frames)]),
        "symbols": np.concatenate([src.symbols(k) for k in range(num_frames)]),
        "frame_len": src.frame_len,
        "field_len": _FIELD_LEN,
        "segment_len": _SEGMENT,
        "pilot_offset_hz": ATSC1_PILOT_OFFSET_HZ,
        "useful_bitrate_bps": ATSC1_SYMBOL_RATE_HZ * _FRAME_PACKETS * cc.TS_PACKET_BYTES * 8 / src.frame_len,
    }
    return np.concatenate([src.frame(k) for k in range(num_frames)]), ATSC1_SYMBOL_RATE_HZ, truth


# --- Receiver -------------------------------------------------------------------------------------------------------------


def _pilot_lock(iq: np.ndarray) -> tuple[np.ndarray, float]:
    """Matched-filtered signal with the pilot moved to exactly 0 Hz and zero phase, and the pilot frequency found [Hz]."""
    n = np.arange(iq.size)
    y = iq * np.array([1, 1j, -1, -1j])[n % 4]
    spec = np.abs(sp_fft.fft(y * np.hanning(iq.size)))
    freq = sp_fft.fftfreq(iq.size)
    near = np.abs(freq) < 0.01  # noqa: PLR2004  (search range +/-1 % of the symbol rate, 107 kHz)
    coarse = freq[near][np.argmax(spec[near])]
    y = y * np.exp(-2j * np.pi * coarse * n)
    block = 2048
    lowpass = np.hanning(2 * block + 1)
    pilot = sp_signal.oaconvolve(y, lowpass / lowpass.sum(), mode="same")
    phase = np.unwrap(np.angle(pilot[::block]))
    residual = np.polyfit(n[::block], phase, 1)[0] / (2 * np.pi)
    y = y * np.exp(-1j * np.interp(n, n[::block], phase))
    taps = _pulse() * np.array([1, 1j, -1, -1j])[np.arange(-_PULSE_HALF, _PULSE_HALF + 1) % 4]
    return sp_signal.oaconvolve(y, taps, mode="same"), (coarse + residual) * ATSC1_SYMBOL_RATE_HZ


def demodulate_atsc1(iq: np.ndarray, config: Atsc1Config | None = None) -> dict[str, Any]:
    """Reference receiver for IQ at the symbol rate with any start sample, fractional delay and carrier offset below 100 kHz.

    Locks to the pilot, finds the field syncs, trains a 49-tap least-squares equaliser on each one (which also absorbs
    fractional timing and short static echoes), then decodes. The capture must hold two field periods (48.4 ms) or start
    on a field sync, and symbol-clock error is not tracked. Returns ``ts_packets``, ``packet_index`` (0 or 312: field of the first
    packet inside its frame), ``rs_corrected``, ``mer_db``, ``cfo_hz`` and ``start_sample``.
    """
    config = config or Atsc1Config()
    if config.pilot_level == 0.0:
        raise ValueError("the reference receiver needs the pilot")
    iq = np.asarray(iq, dtype=np.complex128)
    z, cfo = _pilot_lock(iq)
    template = _field_sync(0).copy()
    template[_MIDDLE_PN63] = 0.0
    corr = np.abs(sp_signal.oaconvolve(z - z.mean(), template[::-1], mode="valid"))
    folds = [corr[s : s + _FIELD_LEN] for s in range(0, corr.size, _FIELD_LEN)]
    start = int(np.argmax(sum(np.pad(f, (0, _FIELD_LEN - f.size)) for f in folds)))
    fields = (z.size - start) // _FIELD_LEN
    if fields < 1:
        raise ValueError("capture holds no whole data field")

    padded = np.pad(z, _EQ_HALF)
    soft = np.empty((fields, _FIELD_LEN))
    parity = np.empty(fields, dtype=np.int64)
    for f in range(fields):
        base = start + f * _FIELD_LEN
        window = np.lib.stride_tricks.sliding_window_view(padded[base : base + _FIELD_LEN + 2 * _EQ_HALF], 2 * _EQ_HALF + 1)
        train = np.concatenate([window[:_KNOWN_SYNC].real, window[:_KNOWN_SYNC].imag, np.ones((_KNOWN_SYNC, 1))], axis=1)
        gram = train.T @ train
        gram += _RIDGE * np.trace(gram) / len(gram) * np.eye(len(gram))
        fits = []
        for candidate in (0, 1):
            w = np.linalg.solve(gram, train.T @ _field_sync(candidate))
            fits.append((float(np.sum((train @ w - _field_sync(candidate)) ** 2)), w))
        parity[f] = int(fits[1][0] < fits[0][0])
        w = fits[parity[f]][1]
        taps = w[: 2 * _EQ_HALF + 1] - 1j * w[2 * _EQ_HALF + 1 : -1]
        segment = padded[base : base + _FIELD_LEN + 2 * _EQ_HALF]
        soft[f] = sp_signal.oaconvolve(segment, taps[::-1], mode="valid").real + w[-1]

    data = soft.reshape(fields, _FIELD_SEGMENTS + 1, _SEGMENT)[:, 1:, 4:].reshape(-1, _LANES)
    decided = np.clip(2.0 * np.round((data + 7.0) / 2.0) - 7.0, -7.0, 7.0)
    byte, _, order = (np.resize(t, (len(data), *t.shape[1:])) for t in _trellis_mux())
    byte = byte + (np.arange(len(data)) // _FRAME_GROUPS * _FRAME_PACKETS * _RS_BYTES)[:, None]
    lanes = np.empty_like(data)
    np.put_along_axis(lanes, order, data, axis=1)
    dibits = np.empty(data.shape, dtype=np.uint8)
    _trellis_decode(lanes, _LEVELS, dibits)
    stream = np.zeros(fields * _FIELD_SEGMENTS * _RS_BYTES, dtype=np.uint8)
    for quarter in range(4):  # the four dibits of a byte fall in four successive groups
        stream[byte[quarter::4]] |= dibits[quarter::4] << np.uint8(6 - 2 * quarter)
    stream = cc.deconvolve_interleave(stream, *_FORNEY)
    words, corrected = cc.rs_decode(stream[: stream.size // _RS_BYTES * _RS_BYTES].reshape(-1, _RS_BYTES), _RS_PARITY)
    payload = words ^ np.resize(_randomizer(), words.shape)
    return {
        "ts_packets": np.concatenate([np.full((len(payload), 1), cc.TS_SYNC_BYTE, dtype=np.uint8), payload], axis=1),
        "packet_index": int(parity[0]) * _FIELD_SEGMENTS,
        "rs_corrected": corrected,
        "mer_db": cc.mer_db(data, decided),
        "cfo_hz": cfo,
        "start_sample": start,
    }
