"""High-resolution AVHRR downlinks: NOAA HRPT (split-phase PM) and MetOp AHRPT (CCSDS QPSK).

NOAA HRPT: NOAA KLM User's Guide (April 2014 revision) section 4.1, tables 4.1.2-2 and 4.1.3.2-1 (NOAA-N, -N'). 665.4
kb/s split phase, +/-67 degree phase modulation, 1698.0/1702.5/1707.0 MHz; six 11 090-word minor frames per second,
each one AVHRR scan line of 2048 pixels in five channels, 10 bits. The NOAA spacecraft were decommissioned in 2025, so
this is a legacy signal.

MetOp AHRPT: CGMS "MetOp space communication protocols" description and EUMETSAT TD 18: 1701.3 MHz, 3.5 Mb/s, rate 3/4
convolutional code, QPSK at 7/3 Msym/s, root raised cosine 0.6, RS(255,223) interleave 4, AOS frames with a 2-byte
insert zone, AVHRR on VCID 9, APID 103 (channel 3A) or 104 (3B).

Limits: TIP/AIP/other-instrument contents are caller-supplied bytes or zeros; the AVHRR packet carries the earth view
only (position taken from open receivers), calibration words are zero. The Meteor-M variant is not implemented because
its frame format could not be confirmed from a primary source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .ccsds import DecodedFrames, PSKStreamSource, SpacePacket, aos_frames, aos_packets, decode_concatenated, encode_concatenated, receive_psk

__all__ = [
    "AHRPT_SYMBOL_RATE_HZ",
    "HRPT_BIT_RATE_HZ",
    "HRPT_FRAME_WORDS",
    "HRPT_SYNC_WORDS",
    "HRPTFrames",
    "HRPTSource",
    "ahrpt_images",
    "ahrpt_packets",
    "ahrpt_source",
    "hrpt_frames",
    "receive_ahrpt",
    "receive_hrpt",
]

HRPT_BIT_RATE_HZ = 665_400.0
HRPT_FRAME_WORDS = 11_090
HRPT_SYNC_WORDS = (0b1010000100, 0b0101101111, 0b1101011100, 0b0110011101, 0b1000001111, 0b0010010101)
HRPT_PHASE_RAD = math.radians(67.0)
_PIXELS, _CHANNELS, _EARTH = 2048, 5, 750  # earth view starts at word 751 (index 750)
_FRAME_BITS = 10 * HRPT_FRAME_WORDS
_SHORT_YEAR = 365
_EDGE = 0.1  # transition time of the phase modulator in bits (modelling choice)


@lru_cache(maxsize=1)
def _pn() -> np.ndarray:
    """1023-bit sequence of x^10 + x^5 + x^2 + x + 1; its first ten bits are auxiliary sync word 1 (guide, note 6)."""
    s = [1, 1, 1, 1, 1, 0, 0, 0, 1, 0]
    while len(s) < 1023:  # noqa: PLR2004
        s.append(s[-10] ^ s[-9] ^ s[-8] ^ s[-5])
    return np.array(s, dtype=np.uint8)


def _words(bits: np.ndarray) -> np.ndarray:
    return bits.reshape(-1, 10) @ (1 << np.arange(9, -1, -1))


def _word_bits(words: np.ndarray) -> np.ndarray:
    return ((np.asarray(words, dtype=np.int64).ravel()[:, None] >> np.arange(9, -1, -1)) & 1).astype(np.uint8).ravel()


def _parity_word(data: np.ndarray) -> np.ndarray:
    """TIP/AIP octets as HRPT words: 8 data bits, even parity, inverted first bit."""
    d = np.asarray(data, dtype=np.int64)
    parity = np.bitwise_xor.reduce((d[..., None] >> np.arange(8)) & 1, axis=-1)
    return d << 2 | parity << 1 | (1 - (d >> 7))


def hrpt_frames(earth: np.ndarray, *, first_minor_frame: int = 1, spacecraft_address: int = 15, channel_3b: bool = True, day_of_year: int = 1, ms_of_day: int = 0, leap_year: bool | None = None, instrument_data: np.ndarray | None = None) -> np.ndarray:
    """Build NOAA HRPT minor frames ``(lines, 11090)`` of 10-bit words from ``earth`` ``(lines, 2048, 5)`` (0..1023).

    ``instrument_data`` ``(lines, 520)`` uint8 fills the TIP (minor frame 1) and AIP (minor frame 3) words with parity;
    zeros by default. Minor frame 2 carries the spare PN pattern there. Successive lines are 1/6 s apart.
    ``spacecraft_address`` 7, 13 and 15 are the values open receivers map to NOAA-15, -18 and -19. The channel-3 flag (word
    7, bit 10) is 1 for channel 3A on NOAA-15 (table 4.1.3.1-1) and 1 for 3B on the others (table 4.1.3.2-1); the spare
    words always follow the latter table. ``leap_year`` says whether the year has a day 366; it is only needed when the lines
    run past midnight of day 365, because the time code carries no year.
    """
    e = np.asarray(earth)
    if e.ndim != 3 or e.shape[1:] != (_PIXELS, _CHANNELS) or e.min() < 0 or e.max() > 1023:  # noqa: PLR2004
        raise ValueError("earth must be (lines, 2048, 5) with values 0..1023")
    if not (1 <= first_minor_frame <= 3 and 0 <= spacecraft_address <= 15 and 1 <= day_of_year <= 366 and 0 <= ms_of_day < 86_400_000):  # noqa: PLR2004
        raise ValueError("first_minor_frame 1..3, spacecraft_address 0..15, day_of_year 1..366 and ms_of_day 0..86399999 are required")
    n = e.shape[0]
    data = np.zeros((n, 520), dtype=np.uint8) if instrument_data is None else np.asarray(instrument_data)
    if data.shape != (n, 520) or data.dtype != np.uint8:
        raise ValueError("instrument_data must be uint8 (lines, 520)")
    spare = _words(1 - np.resize(_pn(), 10 * (_EARTH - 6)))  # word 7 onwards
    out = np.zeros((n, HRPT_FRAME_WORDS), dtype=np.int64)
    out[:, :6] = HRPT_SYNC_WORDS
    minor = (first_minor_frame - 1 + np.arange(n)) % 3 + 1
    ms = ms_of_day + np.round(np.arange(n) * 1000.0 / 6.0).astype(np.int64)
    day, ms = day_of_year + ms // 86_400_000, ms % 86_400_000
    if day_of_year <= _SHORT_YEAR < day[-1] and leap_year is None:
        raise ValueError("the lines run past day 365: say whether the year is a leap_year")
    short = leap_year is not None and not leap_year  # also for numpy booleans
    if day_of_year > _SHORT_YEAR and short:
        raise ValueError("day_of_year 366 needs a leap year")
    day = (day - 1) % (_SHORT_YEAR if short else _SHORT_YEAR + 1) + 1
    out[:, 6] = 1 << 9 | minor << 7 | spacecraft_address << 3 | 1 << 1 | int(channel_3b != (spacecraft_address == 7))  # noqa: PLR2004
    out[:, 8] = day << 1
    out[:, 9] = 0b101 << 7 | ms >> 20
    out[:, 10], out[:, 11] = ms >> 10 & 1023, ms & 1023
    out[:, 103:_EARTH] = spare[103 - 6 :]
    filled = minor != 2  # noqa: PLR2004
    out[filled, 103:623] = _parity_word(data[filled])
    out[:, _EARTH : _EARTH + _PIXELS * _CHANNELS] = e.reshape(n, -1)
    out[:, 10_990:] = _words(np.resize(_pn(), 1000))
    return out.astype(np.uint16)


@dataclass(frozen=True)
class HRPTSource:
    """``WaveformSource`` repeating the frames as split-phase PM with a residual carrier; constant envelope.

    Data 0 is +67 then -67 degrees within the bit, data 1 the reverse. Phase transitions take 0.1 bit.
    """

    frames: np.ndarray
    sample_rate_hz: float
    _bits: np.ndarray = field(init=False, repr=False)
    _ratio: Fraction = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Serialise the words and freeze the exact half-bit rate."""
        if self.sample_rate_hz < 3.0 * HRPT_BIT_RATE_HZ:
            raise ValueError("sample_rate_hz must be at least three times the 665.4 kb/s bit rate")
        object.__setattr__(self, "_bits", _word_bits(self.frames))
        object.__setattr__(self, "_ratio", Fraction(2 * int(HRPT_BIT_RATE_HZ)) / Fraction(float(self.sample_rate_hz)).limit_denominator(1000))

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        num, den = self._ratio.numerator, self._ratio.denominator
        size = 2 * self._bits.size
        whole, phase = divmod(int(start) * num + den // 2, den)  # start * num can exceed 64 bits
        pos = phase + np.arange(int(count), dtype=np.int64) * num
        nearest = pos // den  # nearest half-bit boundary, counted from ``whole``
        distance = (pos - nearest * den) / den - 0.5  # half bits, -0.5..0.5
        nearest += whole % size

        def level(half: np.ndarray) -> np.ndarray:
            h = half % size
            return np.where((h & 1) ^ self._bits[h >> 1], -1.0, 1.0)

        before, after = level(nearest - 1), level(nearest)
        ramp = np.sin(0.5 * np.pi * np.clip(distance / _EDGE, -1.0, 1.0))
        return np.exp(1j * HRPT_PHASE_RAD * 0.5 * (before + after + (after - before) * ramp)).astype(np.complex64)


@dataclass(frozen=True)
class HRPTFrames:
    """Received minor frames: 10-bit ``words`` ``(n, 11090)``, start time of each and sync bit errors (of 60)."""

    words: np.ndarray
    start_s: np.ndarray
    sync_errors: np.ndarray

    @property
    def earth(self) -> np.ndarray:
        """Earth view ``(n, 2048, 5)``."""
        return self.words[:, _EARTH : _EARTH + _PIXELS * _CHANNELS].reshape(-1, _PIXELS, _CHANNELS)

    @property
    def minor_frame(self) -> np.ndarray:
        """Minor frame number 1..3."""
        return self.words[:, 6] >> 7 & 3

    @property
    def ms_of_day(self) -> np.ndarray:
        """Time code, milliseconds of day."""
        w = self.words.astype(np.int64)
        return (w[:, 9] & 127) << 20 | w[:, 10] << 10 | w[:, 11]

    @property
    def parity_ok(self) -> np.ndarray:
        """Fraction of TIP/AIP words with consistent parity; NaN in minor frame 2, which has none."""
        w = self.words[:, 103:623]
        ok = (w == _parity_word(w >> 2)).mean(axis=1)
        return np.where(self.minor_frame == 2, np.nan, ok)  # noqa: PLR2004


def _bit_metric(csum: np.ndarray, sps: float, first: float, n: int) -> np.ndarray:
    """First-half minus second-half integral of ``n`` bits starting at sample ``first``."""
    edge = np.minimum(first + sps * np.arange(2 * n + 1) / 2.0, csum.size - 1.001)
    k = edge.astype(np.int64)
    half = np.diff(csum[k] + (edge - k) * (csum[k + 1] - csum[k]))
    return half[0::2] - half[1::2]


def receive_hrpt(iq: np.ndarray, sample_rate_hz: float, *, max_cfo_hz: float = 60e3, max_sync_errors: int = 6) -> HRPTFrames:
    """Residual-carrier phase demodulator, split-phase matched filter with block timing, and frame synchroniser."""
    fs = float(sample_rate_hz)
    x = np.asarray(iq, dtype=np.complex128)
    sps = fs / HRPT_BIT_RATE_HZ
    block = 512
    if x.size < 4 * block * sps:
        raise ValueError("capture too short")
    seg = min(x.size, 1 << 18)
    size = 4 << math.ceil(math.log2(seg))
    spec = np.abs(np.fft.fft(x[:seg] * np.hanning(seg), size))
    f = np.fft.fftfreq(size, 1.0 / fs)
    cfo = f[int(np.argmax(np.where(np.abs(f) <= max_cfo_hz, spec, 0.0)))]
    x = x * np.exp(-2j * np.pi * cfo / fs * np.arange(x.size))
    step = round(256 * sps)  # carrier phase from 256-bit averages: the split-phase data has no power at DC
    m = x.size // step
    mean = x[: m * step].reshape(m, step).mean(axis=1)
    phase = np.interp(np.arange(x.size), (np.arange(m) + 0.5) * step, np.unwrap(np.angle(mean)))
    csum = np.concatenate([[0.0], np.cumsum((x * np.exp(-1j * phase)).imag)])
    trials = np.arange(32) / 32.0
    at = float(sps * trials[int(np.argmax([np.abs(_bit_metric(csum, sps, t * sps, 2 * block)).sum() for t in trials]))])
    metric, starts = [], []
    while at + (block + 2) * sps < x.size:
        score = [np.abs(_bit_metric(csum, sps, at + d * sps, block)).sum() if at + d * sps >= 0 else 0.0 for d in (-0.1, 0.0, 0.1)]
        curve = score[0] - 2.0 * score[1] + score[2]
        if curve < 0.0:
            at = max(at + 0.3 * sps * float(np.clip(0.05 * (score[0] - score[2]) / curve, -0.1, 0.1)), 0.0)
        metric.append(_bit_metric(csum, sps, at, block))
        starts.append(at)
        at += block * sps
    soft = np.concatenate(metric)
    bits = (soft < 0).astype(np.uint8)
    sync = 1.0 - 2.0 * _word_bits(np.array(HRPT_SYNC_WORDS))
    corr = np.correlate(1.0 - 2.0 * bits, sync, "valid")
    hits, nxt = [], 0
    for h in np.flatnonzero(corr >= sync.size - 2 * max_sync_errors):
        if h >= nxt and h + _FRAME_BITS <= bits.size:
            hits.append(int(h))
            nxt = h + _FRAME_BITS
    words = np.array([_words(bits[h : h + _FRAME_BITS]) for h in hits], dtype=np.uint16).reshape(-1, HRPT_FRAME_WORDS)
    start = np.array([(starts[h // block] + h % block * sps) / fs for h in hits])
    return HRPTFrames(words, start, np.array([int(sync.size - corr[h]) // 2 for h in hits], dtype=np.int64))


# --------------------------------------------------------------------------- MetOp AHRPT
AHRPT_SYMBOL_RATE_HZ = 7e6 / 3.0
_AHRPT_ROLLOFF, _AHRPT_VCID, _AVHRR_APID = 0.6, 9, 103
_AVHRR_DATA_BYTES, _AVHRR_FIRST_WORD = 12_944, 55


def ahrpt_packets(earth: np.ndarray, *, channel_3b: bool = True, day: int = 0, ms_of_day: int = 0) -> list[SpacePacket]:
    """AVHRR/3 high-rate packets (12 966 octets), one per scan line of ``earth`` ``(lines, 2048, 5)`` 10-bit values.

    Packet data field: time (day since 2000-01-01, ms, microseconds), 6-octet on-board time (zeros here), 12 944 octets
    of packed 10-bit words, and the vertical-parity checksum over the whole packet.
    """
    e = np.asarray(earth)
    if e.ndim != 3 or e.shape[1:] != (_PIXELS, _CHANNELS) or e.min() < 0 or e.max() > 1023:  # noqa: PLR2004
        raise ValueError("earth must be (lines, 2048, 5) with values 0..1023")
    out = []
    for i, line in enumerate(e):
        ms = ms_of_day + round(i * 1000.0 / 6.0)
        bits = np.zeros(8 * _AVHRR_DATA_BYTES, dtype=np.uint8)
        bits[10 * _AVHRR_FIRST_WORD : 10 * (_AVHRR_FIRST_WORD + line.size)] = _word_bits(line)
        head = (day + ms // 86_400_000).to_bytes(2, "big") + (ms % 86_400_000).to_bytes(4, "big") + bytes(8)
        body = head + np.packbits(bits).tobytes()
        draft = SpacePacket(_AVHRR_APID + int(channel_3b), i % 16_384, body + b"\0\0", 3, secondary_header=True).to_bytes()
        checksum = int(np.bitwise_xor.reduce(np.frombuffer(draft, dtype=">u2")))
        out.append(SpacePacket(_AVHRR_APID + int(channel_3b), i % 16_384, body + checksum.to_bytes(2, "big"), 3, secondary_header=True))
    return out


def ahrpt_images(packets: list[SpacePacket]) -> np.ndarray:
    """Earth view ``(lines, 2048, 5)`` of the AVHRR packets whose vertical parity is correct."""
    lines = []
    for p in packets:
        if p.apid not in (_AVHRR_APID, _AVHRR_APID + 1) or len(p.data) != 16 + _AVHRR_DATA_BYTES or np.bitwise_xor.reduce(np.frombuffer(p.to_bytes(), dtype=">u2")):
            continue
        bits = np.unpackbits(np.frombuffer(p.data, dtype=np.uint8, offset=14, count=_AVHRR_DATA_BYTES))
        lines.append(_words(bits[10 * _AVHRR_FIRST_WORD : 10 * (_AVHRR_FIRST_WORD + _PIXELS * _CHANNELS)]).reshape(_PIXELS, _CHANNELS))
    return np.array(lines, dtype=np.uint16).reshape(-1, _PIXELS, _CHANNELS)


def ahrpt_source(packets: list[SpacePacket], *, sample_rate_hz: float, spacecraft_id: int = 0x0B, vcid: int = _AHRPT_VCID) -> tuple[PSKStreamSource, np.ndarray]:
    """MetOp AHRPT source repeating ``packets`` on one virtual channel, and the ``(n, 892)`` transfer frames as truth.

    Spacecraft ID 0x0B is MetOp-1 (B), 0x0C MetOp-2 (A), 0x0D MetOp-3 (C).
    """
    frames = aos_frames(packets, spacecraft_id=spacecraft_id, vcid=vcid, insert=b"\0\0")
    symbols = encode_concatenated(frames, bits_per_symbol=2, interleave=4, rate="3/4")
    return PSKStreamSource(symbols, AHRPT_SYMBOL_RATE_HZ, sample_rate_hz, _AHRPT_ROLLOFF), frames


def receive_ahrpt(iq: np.ndarray, sample_rate_hz: float, *, vcid: int = _AHRPT_VCID, max_cfo_hz: float = 60e3) -> tuple[list[SpacePacket], DecodedFrames]:
    """Demodulate and decode AHRPT IQ; returns the packets of ``vcid`` and all transfer frames."""
    symbols = receive_psk(iq, sample_rate_hz, AHRPT_SYMBOL_RATE_HZ, bits_per_symbol=2, rolloff=_AHRPT_ROLLOFF, max_cfo_hz=max_cfo_hz)
    decoded = decode_concatenated(symbols, bits_per_symbol=2, block_bytes=1020, interleave=4, rate="3/4")
    return aos_packets(decoded.good, vcid, insert_bytes=2), decoded
