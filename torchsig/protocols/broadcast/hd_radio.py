"""FM HD Radio (IBOC) service mode MP1, all layer-1 processing, around an analogue FM host (NRSC-5; iBiquity SY_IDD_1011s rev. G).

Implemented: scrambler (8.2), tail-biting rate-2/5 punctured code (9.3), interleavers I and II of the primary main sidebands (10.2-10.4),
system-control sequences on the reference subcarriers (11), subcarrier mapping (12), pulse-shaped OFDM (13) and the spectral
inversion of the up-converter (14.2.2). The P1 and PIDS logical channels carry seeded random bits: layer 2, station
information and HDC audio are not modelled, so a consumer receiver would lock (L1) and find no programme.

Omitted: the extended hybrid and all-digital modes (MP2-MP11, MS1-MS4), the 4.458 s audio diversity between host and
sidebands (the random payload has no relation to the audio), and AM HD Radio.

IQ is centred on the channel frequency at 2048 * 363.373 Hz = 744187.5 Hz with unit mean power. "Lower" and "upper" below
refer to the radiated spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import fft as sp_fft
from scipy import signal as sp_signal

from torchsig.content.sources import AudioSourceProtocol
from torchsig.protocols.broadcast import _coding as cc
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter
from torchsig.sessions.clock import SessionClock, derive_seed
from torchsig.world.renderer import resample_at

if TYPE_CHECKING:
    from torchsig.world.contracts import WaveformSource

__all__ = ["HD_RADIO_SAMPLE_RATE_HZ", "FmStereoSource", "HdRadioConfig", "HdRadioSource", "demodulate_hd_radio", "modulate_hd_radio"]

_FFT = 2048
_CP = 112  # alpha = 7/128
_SYMBOL = _FFT + _CP
HD_RADIO_SAMPLE_RATE_HZ = _FFT * 1488375 / 4096
_ROWS = 512  # symbols per L1 frame
_BLOCK = 32
_P1_BITS, _PIDS_BITS = 146_176, 80
_POLYS = (0o133, 0o171, 0o165)
_PUNCTURE = np.array([[1, 1, 1], [1, 1, 0]])  # rate 2/5
_PARTITIONS, _BLOCKS, _COLUMNS = 20, 16, 36
_V = np.array([10, 2, 18, 6, 14, 8, 16, 0, 12, 4, 11, 3, 19, 7, 15, 9, 17, 1, 13, 5])
_REFERENCE = np.concatenate([np.arange(-546, -355, 19), np.arange(356, 547, 19)])  # reference subcarriers of MP1
_RSID = np.array([2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2])  # table 11-3, columns 0-10 and 50-60
_DATA = np.concatenate([np.arange(start, start + 18) for start in (*range(-545, -356, 19), *range(357, 529, 19))])  # table 12-3
_TAIL_WRAP = 120  # trellis steps repeated on each side of a tail-biting frame


@dataclass(frozen=True)
class HdRadioConfig:
    """Hybrid MP1 waveform; sideband powers are relative to the analogue host carrier.

    The default of -23 dBc per sideband is the original -20 dBc total; rules allow up to -10 dBc total and unequal
    sidebands. ``analog=False`` gives the digital sidebands alone.
    """

    lower_sideband_dbc: float = -23.0
    upper_sideband_dbc: float = -23.0
    analog: bool = True

    def __post_init__(self) -> None:
        """Reject levels that no longer describe a hybrid station."""
        if max(self.lower_sideband_dbc, self.upper_sideband_dbc) > 0.0:
            raise ValueError("sidebands may not exceed the host")
        if abs(self.lower_sideband_dbc - self.upper_sideband_dbc) > 10.0:  # noqa: PLR2004
            raise ValueError("sidebands may differ by at most 10 dB (5.3)")


class _MusicLikeProgramme(AudioSourceProtocol):
    """Endless seeded stereo programme: pink noise from 50 Hz to 15 kHz with a side signal 8 dB below the mid signal.

    It stands for dense music without pauses. ``rms`` applies to each channel (full scale is 1); the default gives an rms deviation
    near 18 kHz and a 99 % bandwidth near 100 kHz.
    """

    sample_rate_hz = 48_000
    channels = 2
    total_frames = None
    _TAPS = 4095

    def __init__(self, seed: int, *, rms: float = 0.12) -> None:
        self.seed = int(seed)
        f = np.arange(4097) * self.sample_rate_hz / 8192
        shape = np.where((f >= 50.0) & (f <= 15e3), 1.0 / np.sqrt(np.maximum(f, 50.0)), 0.0)  # noqa: PLR2004
        taps = np.roll(sp_fft.irfft(shape), self._TAPS // 2)[: self._TAPS] * np.hanning(self._TAPS)
        self._taps = taps * rms / np.sqrt(np.sum(taps**2))
        self._block = lru_cache(maxsize=3)(self._render_block)

    def _noise(self, block: int) -> np.ndarray:
        return np.random.default_rng(derive_seed(self.seed, "fm_programme", block)).normal(size=(2, self.sample_rate_hz))

    def _render_block(self, block: int) -> np.ndarray:
        """One second of PCM ``(48000, 2)``."""
        white = np.concatenate([self._noise(block - 1)[:, 1 - self._TAPS :], self._noise(block)], axis=1)
        mid, side = sp_signal.oaconvolve(white, self._taps[None, :], mode="valid", axes=1)
        side = side * 10 ** (-8.0 / 20.0)
        pcm = np.stack([mid + side, mid - side], axis=1) / np.sqrt(1.0 + 10 ** (-8.0 / 10.0))
        return np.clip(pcm, -1.0, 1.0).astype(np.float32)

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Return ``float32`` PCM of shape ``(num_frames, 2)``."""
        first, last = start_frame // self.sample_rate_hz, (start_frame + num_frames - 1) // self.sample_rate_hz
        pcm = np.concatenate([self._block(k) for k in range(first, last + 1)])
        return pcm[start_frame - first * self.sample_rate_hz :][:num_frames]


class FmStereoSource:
    """Random-access ``WaveformSource`` view of :class:`FMRDSStereoEmitter` (stereo FM with RDS).

    ``seed`` selects the default programme, endless music-like noise; it has no effect on a given ``audio`` source.
    The emitter is stateful, so its state is kept every ``block`` samples: the first read at index ``n`` renders everything
    before it once, later reads start at the nearest stored state.
    """

    def __init__(self, config: FMRDSConfig | None = None, audio: AudioSourceProtocol | None = None, *, seed: int = 0, block: int = 48_000) -> None:
        self.emitter = FMRDSStereoEmitter(config or FMRDSConfig("fm"), audio or _MusicLikeProgramme(seed))
        self.sample_rate_hz = self.emitter.native_sample_rate_hz
        self._block = int(block)
        self._clock = SessionClock()
        self._states = [self.emitter.initial_state(seed)]
        self._last: tuple[int, np.ndarray] | None = None

    def _render(self, index: int) -> np.ndarray:
        if self._last is None or self._last[0] != index:
            for k in range(min(index, len(self._states) - 1), index + 1):
                iq, state, _ = self.emitter.render_block(k * self._block, self._block, self._states[k], self._clock)
                if k + 1 == len(self._states):
                    self._states.append(state)
            self._last = (index, iq)
        return self._last[1]

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples starting at absolute index ``start``; zeros before index 0."""
        out = np.zeros(int(count), dtype=np.complex64)
        pos, stop = max(int(start), 0), int(start) + int(count)
        while pos < stop:
            k, offset = divmod(pos, self._block)
            n = min(self._block - offset, stop - pos)
            out[pos - start : pos - start + n] = self._render(k)[offset : offset + n]
            pos += n
        return out


@lru_cache(maxsize=1)
def _interleaver() -> tuple[np.ndarray, np.ndarray]:
    """Flat positions in the 512 x 720 PM matrix of the coded P1 bits and of the 16 coded PIDS frames."""

    def place(partition: np.ndarray, block: np.ndarray, k: np.ndarray) -> np.ndarray:
        row = k * 11 % _BLOCK
        column = (k * 11 + k // (_BLOCK * 9)) % _COLUMNS
        return (block * _BLOCK + row) * _PARTITIONS * _COLUMNS + partition * _COLUMNS + column

    i = np.arange(_P1_BITS * 5 // 2)
    part = _V[i % _PARTITIONS]
    p1 = place(part, (i // _PARTITIONS + part * 7) % _BLOCKS, i // (_PARTITIONS * _BLOCKS))
    b = _PIDS_BITS * 5 // 2
    j = np.arange(_BLOCKS * b)
    pids = place(_V[j % _PARTITIONS], j // b, j // _PARTITIONS % (b // _PARTITIONS) + i.size // (_PARTITIONS * _BLOCKS))
    return p1, pids


@lru_cache(maxsize=2)
def _scrambler(count: int) -> np.ndarray:
    period = cc.lfsr_sequence((2, 11), (1,) * 10 + (0,), 11 + 2047)[11:]
    return np.resize(period, count)


def _encode(bits: np.ndarray) -> np.ndarray:
    """Scramble and encode one transfer frame with the tail-biting rate-2/5 code."""
    s = bits ^ _scrambler(bits.size)
    return cc.puncture(cc.convolutional_encode(s, _POLYS, memory=s[-6:]), _PUNCTURE)


def _decode(llr: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_encode`; the frame is extended circularly instead of searching for the start state."""
    soft = cc.depuncture(llr, _PUNCTURE, llr.size * 2 // 5)
    circular = np.arange(-_TAIL_WRAP, len(soft) + _TAIL_WRAP) % len(soft)
    bits = cc.viterbi_decode(soft[circular], _POLYS)[_TAIL_WRAP:-_TAIL_WRAP]
    return bits ^ _scrambler(bits.size)


@lru_cache(maxsize=1)
def _system_control() -> np.ndarray:
    """System-control bits ``r`` of one frame, ``(512, 22)``, before differential encoding (table 11-1, reserved bits 0)."""
    out = np.empty((_ROWS, _RSID.size), dtype=np.uint8)
    for count in range(_BLOCKS):
        for col, rsid in enumerate(_RSID.tolist()):
            word = 0b0110010 << 25 | 1 << 22 | rsid << 20 | (rsid.bit_count() & 1) << 18 | count << 12 | (count.bit_count() & 1) << 11 | 0b11 << 9
            word |= 1 << 8 | 1 << 1  # P3ISI, PSMI = MP1; their parity bit is 0
            out[count * _BLOCK : (count + 1) * _BLOCK, col] = [(word >> (31 - n)) & 1 for n in range(_BLOCK)]
    return out


@lru_cache(maxsize=1)
def _reference_cells() -> np.ndarray:
    """Reference subcarrier values ``(512, 22)``; each 32-bit word has even weight, so every block starts from state 0."""
    return (2.0 * (np.cumsum(_system_control(), axis=0) & 1) - 1.0) * (1.0 + 1.0j) / np.sqrt(2.0)


class HdRadioSource(cc.FramedSource):
    """Continuous hybrid FM HD Radio station; one frame is one L1 frame (512 symbols, 1.486 s).

    ``host`` is the analogue FM signal as any ``WaveformSource`` of unit power (default :class:`FmStereoSource`).
    """

    def __init__(self, config: HdRadioConfig | None = None, *, seed: int = 0, host: WaveformSource | None = None) -> None:
        self.config = config or HdRadioConfig()
        self.seed = int(seed)
        self.sample_rate_hz = HD_RADIO_SAMPLE_RATE_HZ
        self.frame_len = _ROWS * _SYMBOL
        if host is not None and not self.config.analog:
            raise ValueError("a host signal needs analog=True")
        self.host = (host or FmStereoSource(seed=derive_seed(self.seed, "hd_radio", "host"))) if self.config.analog else None

    def payload(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """P1 bits ``(146176,)`` and PIDS bits ``(16, 80)`` of one L1 frame."""
        rng = np.random.default_rng(derive_seed(self.seed, "hd_radio", "payload", frame))
        return rng.integers(0, 2, _P1_BITS, dtype=np.uint8), rng.integers(0, 2, (_BLOCKS, _PIDS_BITS), dtype=np.uint8)

    def _render(self, frame_index: int) -> np.ndarray:
        cfg = self.config
        p1, pids = self.payload(frame_index)
        where_p1, where_pids = _interleaver()
        matrix = np.empty(where_p1.size + where_pids.size, dtype=np.uint8)
        matrix[where_p1] = _encode(p1)
        matrix[where_pids] = np.concatenate([_encode(row) for row in pids])
        iq_bits = matrix.reshape(_ROWS, -1, 2) * 2.0 - 1.0
        spec = np.zeros((_ROWS, _FFT), dtype=np.complex64)
        spec[:, _DATA] = (iq_bits[..., 0] + 1j * iq_bits[..., 1]) / np.sqrt(2.0)
        spec[:, _REFERENCE] = _reference_cells()
        per_side = _REFERENCE.size // 2 + _DATA.size // 2
        # Mean power of a unit subcarrier is N / (N + CP) because the pulse tapers. Negative subcarriers are radiated on
        # the upper side.
        power = (10 ** (cfg.lower_sideband_dbc / 10), 10 ** (cfg.upper_sideband_dbc / 10))
        spec[:, : _FFT // 2] *= np.sqrt(power[0] / per_side * _SYMBOL / _FFT)
        spec[:, _FFT // 2 :] *= np.sqrt(power[1] / per_side * _SYMBOL / _FFT)
        x = sp_fft.ifft(spec, axis=1, overwrite_x=True) * _FFT
        ramp = np.sin(np.pi * np.arange(_CP) / (2 * _CP)).astype(np.float32)
        x = np.conj(np.concatenate([x[:, :_CP] * ramp, x[:, _CP:], x[:, :_CP] * np.sqrt(1.0 - ramp**2)], axis=1).reshape(-1))
        if self.host is None:
            return x / np.sqrt(sum(power))
        ratio = Fraction(self.host.sample_rate_hz).limit_denominator(1000) / Fraction(HD_RADIO_SAMPLE_RATE_HZ)
        scaled = (frame_index * self.frame_len + np.arange(self.frame_len)) * ratio.numerator
        analog = resample_at(self.host, scaled // ratio.denominator, (scaled % ratio.denominator) / ratio.denominator)
        return (x + analog) / np.sqrt(1.0 + sum(power))


def modulate_hd_radio(
    config: HdRadioConfig | None = None, num_frames: int = 1, *, seed: int = 0, host: WaveformSource | None = None
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)``; truth has ``p1_bits`` ``(frames, 146176)`` and ``pids_bits`` ``(frames, 16, 80)``."""
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1")
    src = HdRadioSource(config, seed=seed, host=host)
    payload = [src.payload(k) for k in range(num_frames)]
    truth = {
        "p1_bits": np.stack([p[0] for p in payload]),
        "pids_bits": np.stack([p[1] for p in payload]),
        "frame_len": src.frame_len,
        "symbol_len": _SYMBOL,
    }
    return np.concatenate([src.frame(k) for k in range(num_frames)]), HD_RADIO_SAMPLE_RATE_HZ, truth


def demodulate_hd_radio(iq: np.ndarray) -> dict[str, Any]:
    """Recover the digital sidebands from IQ at ``HD_RADIO_SAMPLE_RATE_HZ`` with any start sample.

    The host is rejected only by filtering to 125-203 kHz and by OFDM processing gain. Assumes a static channel over the
    capture and offsets below 3 kHz; needs one complete L1 frame. Returns ``p1_bits``, ``pids_bits``, ``mer_db`` (against
    decided cells), ``cfo_hz`` and ``start_sample`` (first complete L1 frame).
    """
    base = np.conj(np.asarray(iq))
    freq = np.abs(sp_fft.fftfreq(base.size, 1.0 / HD_RADIO_SAMPLE_RATE_HZ))
    base = sp_fft.ifft(sp_fft.fft(base) * ((freq > 125e3) & (freq < 203e3)))  # noqa: PLR2004
    start, frac = cc.guard_timing(base, _FFT, _CP)
    rows = (base.size - start) // _SYMBOL
    if rows < _ROWS:
        raise ValueError("capture must contain one complete L1 frame (up to two frames of samples)")
    t = np.arange(start, start + rows * _SYMBOL)
    x = (base[t] * np.exp(-2j * np.pi * frac / _FFT * t)).reshape(rows, _SYMBOL)
    ramp = np.sin(np.pi * np.arange(_CP) / (2 * _CP))
    x[:, :_CP] = x[:, :_CP] * ramp + x[:, _FFT:] * np.sqrt(1.0 - ramp**2)
    spec = sp_fft.fft(x[:, :_FFT], axis=1)

    def bpsk_score(shift: int) -> float:
        d = spec[1:, _REFERENCE + shift] * np.conj(spec[:-1, _REFERENCE + shift])
        return float(np.abs(np.sum(d**2)) / np.sum(np.abs(d) ** 2))

    shift = max(range(-8, 9), key=bpsk_score)
    y = spec * np.exp(-2j * np.pi * shift * _CP / _FFT * np.arange(rows))[:, None]
    ref = y[:, _REFERENCE + shift]
    flips = np.sum((ref[1:] * np.conj(ref[:-1])).real[:, None, :] * _alignment_signs(rows), axis=(0, 2))
    first = int(np.argmax(flips))  # frame row of capture row 0
    ref = ref * np.conj(_reference_cells()[(first + np.arange(rows)) % _ROWS])
    drift = np.exp(-1j * np.angle(ref @ np.conj(ref[0])))
    drift *= np.exp(-1j * np.angle((ref * drift[:, None]) @ np.conj(np.mean(ref * drift[:, None], axis=0))))
    h_ref = np.mean(ref * drift[:, None], axis=0)
    h = np.interp(_DATA, _REFERENCE, h_ref.real) + 1j * np.interp(_DATA, _REFERENCE, h_ref.imag)
    cells = y[:, _DATA + shift] * drift[:, None] / h
    where_p1, where_pids = _interleaver()
    begin = -first % _ROWS
    p1, pids = [], []
    for row in range(begin, rows - _ROWS + 1, _ROWS):
        block = cells[row : row + _ROWS] * np.abs(h) ** 2
        soft = -np.stack([block.real, block.imag], axis=-1).reshape(-1)
        p1.append(_decode(soft[where_p1]))
        pids.append([_decode(part) for part in soft[where_pids].reshape(_BLOCKS, -1)])
    if not p1:
        raise ValueError("no complete L1 frame in the capture")
    decided = (np.sign(cells.real) + 1j * np.sign(cells.imag)) / np.sqrt(2.0)
    return {
        "p1_bits": np.stack(p1),
        "pids_bits": np.array(pids),
        "mer_db": cc.mer_db(cells, decided),
        "cfo_hz": -(shift + frac) * HD_RADIO_SAMPLE_RATE_HZ / _FFT,
        "start_sample": start + begin * _SYMBOL,
    }


def _alignment_signs(rows: int) -> np.ndarray:
    """Expected sign of each differential reference product, ``(rows - 1, 512 hypotheses, 22)``."""
    signs = 1 - 2 * _system_control().astype(np.int8)
    return signs[(np.arange(1, rows)[:, None] + np.arange(_ROWS)) % _ROWS]
