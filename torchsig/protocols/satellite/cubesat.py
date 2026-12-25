"""CubeSat beacons in the amateur 70 cm and 2 m bands: AX.25 over 1200 baud AFSK or 9600 baud G3RUH GMSK, and AX100.

Sources: AX.25 Link Access Protocol v2.2 (TAPR, 1998) sections 3.1-3.12 for the address field, bit stuffing, bit order and
frame check sequence (the reflected CRC-16 of ISO/IEC 13239); J. Miller G3RUH, "9600 Baud Packet Radio Modem Design" (1988)
for the self-synchronising scrambler ``1 + x^12 + x^17``; Bell 202 tones (mark 1200 Hz, space 2200 Hz). NRZ-I sends 0 as a
change. The GomSpace AX100 frame formats are those decoded by the gr-satellites project: "ASM" (sync word 930B51DE,
Golay(24,12) header with length and coding flags, conventional-basis RS(255,223), CCSDS randomiser) and "RS" (the same
sync word, a length octet and the RS code, all under the G3RUH scrambler). gr-satellites' tables list 1200/9600 baud AX.25
and AX100 for most active satellites.

Chosen defaults: Gaussian BT 0.5 and deviation of a quarter of the bit rate (GMSK) for 9600 baud, 3 kHz FM deviation for
AFSK. Satellites differ in both; no pre-emphasis is applied. CSP headers inside AX100 frames are left to the caller. CubeSats
that send CCSDS frames on BPSK are covered by :func:`torchsig.protocols.satellite.ccsds.encode_concatenated`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import scipy.fft
from numba import njit
from scipy.ndimage import gaussian_filter1d

from .ccsds import bits_to_bytes, bytes_to_bits, randomizer_sequence, rs_decode, rs_encode

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "AX100_SYNC",
    "AX25Frame",
    "FMBurstSource",
    "afsk_source",
    "ax25_bits",
    "ax25_decode",
    "ax100_decode",
    "ax100_encode",
    "crc16_x25",
    "g3ruh_descramble",
    "g3ruh_scramble",
    "gfsk_source",
    "golay24_decode",
    "golay24_encode",
    "hdlc_decode",
    "hdlc_encode",
    "nrzi_decode",
    "nrzi_encode",
    "receive_afsk",
    "receive_gfsk",
]

AFSK_BAUD_HZ, AFSK_MARK_HZ, AFSK_SPACE_HZ = 1200.0, 1200.0, 2200.0


# --------------------------------------------------------------------------- AX.25
def crc16_x25(data: bytes) -> int:
    """Reflected CRC-16 ``x^16 + x^12 + x^5 + 1``, all-ones preset, complemented; sent least significant octet first."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = crc >> 1 ^ (0x8408 if crc & 1 else 0)
    return crc ^ 0xFFFF


def _address(call: str, *, command: bool, last: bool) -> bytes:
    name, _, ssid = call.partition("-")
    number = int(ssid or 0)
    if not (1 <= len(name) <= 6 and name.isascii() and name.isalnum() and name == name.upper() and 0 <= number <= 15):  # noqa: PLR2004
        raise ValueError(f"invalid amateur address {call!r}")
    return bytes(c << 1 for c in name.ljust(6).encode("ascii")) + bytes([command << 7 | 0x60 | number << 1 | last])


def _call(field: bytes) -> str:
    name, ssid = bytes(c >> 1 for c in field[:6]).decode("ascii").rstrip(), field[6] >> 1 & 15
    return f"{name}-{ssid}" if ssid else name


@dataclass(frozen=True)
class AX25Frame:
    """AX.25 frame without repeaters; by default an unnumbered information (UI) command frame without layer 3."""

    destination: str
    source: str
    info: bytes
    control: int = 0x03
    pid: int = 0xF0

    def to_bytes(self) -> bytes:
        """Frame octets without flags and check sequence."""
        return _address(self.destination, command=True, last=False) + _address(self.source, command=False, last=True) + bytes([self.control, self.pid]) + self.info

    @classmethod
    def from_bytes(cls, raw: bytes) -> AX25Frame:
        """Parse a UI or I frame; raises ``ValueError`` for repeater paths and other frame types."""
        if len(raw) < 16 or raw[6] & 1 or not raw[13] & 1:  # noqa: PLR2004
            raise ValueError("not a two-address AX.25 frame with a protocol identifier")
        return cls(_call(raw[:7]), _call(raw[7:14]), raw[16:], raw[14], raw[15])


_FLAG = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8)


def hdlc_encode(frames: Sequence[bytes], *, preamble_flags: int = 32, closing_flags: int = 4) -> np.ndarray:
    """Add check sequences, send octets least significant bit first, insert a 0 after five 1s and delimit with flags."""
    if preamble_flags < 1 or closing_flags < 1:
        raise ValueError("at least one opening and one closing flag are required")
    out = [np.tile(_FLAG, preamble_flags)]
    for i, frame in enumerate(frames):
        text = "".join(f"{b:08b}"[::-1] for b in frame + crc16_x25(frame).to_bytes(2, "little")).replace("11111", "111110")
        out += [np.frombuffer(text.encode(), dtype=np.uint8) - 48, np.tile(_FLAG, closing_flags if i == len(frames) - 1 else 1)]
    return np.concatenate(out)


def hdlc_decode(bits: np.ndarray) -> list[bytes]:
    """Frames between flags whose length is whole octets and whose check sequence is correct (sequence removed)."""
    out = []
    for part in "".join("01"[b] for b in np.asarray(bits)).split("111111")[1:-1]:  # six 1s occur in flags only
        raw = part[1:-1].replace("111110", "11111")  # without the outer zeros, which belong to the flags
        if part[0:1] != "0" or len(raw) < 24 or len(raw) % 8:  # noqa: PLR2004
            continue
        data = bytes(int(raw[i : i + 8][::-1], 2) for i in range(0, len(raw), 8))
        if crc16_x25(data[:-2]) == int.from_bytes(data[-2:], "little"):
            out.append(data[:-2])
    return out


def nrzi_encode(bits: np.ndarray) -> np.ndarray:
    """Level changes for every 0 (starting from level 1)."""
    return (1 + np.cumsum(1 - np.asarray(bits, dtype=np.int64)) & 1).astype(np.uint8)


def nrzi_decode(levels: np.ndarray) -> np.ndarray:
    """Inverse of :func:`nrzi_encode`; insensitive to inversion except in the first bit."""
    v = np.asarray(levels, dtype=np.uint8)
    return 1 ^ v ^ np.concatenate([np.ones(1, dtype=np.uint8), v[:-1]])


@njit(cache=True)
def g3ruh_scramble(bits: np.ndarray) -> np.ndarray:
    """Multiplicative scrambler ``y[n] = x[n] ^ y[n-12] ^ y[n-17]`` starting from zeros."""
    y = np.zeros(bits.size, dtype=np.uint8)
    for n in range(bits.size):
        y[n] = bits[n] ^ (y[n - 12] if n >= 12 else 0) ^ (y[n - 17] if n >= 17 else 0)  # noqa: PLR2004
    return y


def g3ruh_descramble(bits: np.ndarray) -> np.ndarray:
    """Self-synchronising inverse of :func:`g3ruh_scramble`; wrong for the first 17 bits after joining a stream."""
    y = np.concatenate([np.zeros(17, dtype=np.uint8), np.asarray(bits, dtype=np.uint8)])
    return y[17:] ^ y[5:-12] ^ y[:-17]


def ax25_bits(frames: Sequence[AX25Frame], *, g3ruh: bool, preamble_flags: int = 32) -> np.ndarray:
    """Channel bits of a transmission: HDLC, optional G3RUH scrambler, NRZ-I."""
    bits = hdlc_encode([f.to_bytes() for f in frames], preamble_flags=preamble_flags)
    return nrzi_encode(g3ruh_scramble(bits) if g3ruh else bits)


def ax25_decode(soft: np.ndarray, *, g3ruh: bool) -> list[bytes]:
    """Frames in a stream of soft channel bits (positive = 1)."""
    bits = nrzi_decode(np.asarray(soft) > 0.0)
    return hdlc_decode(g3ruh_descramble(bits) if g3ruh else bits)


# --------------------------------------------------------------------------- AX100
AX100_SYNC = 0x930B51DE
_GOLAY_ROWS = (0x8ED, 0x1DB, 0x3B5, 0x769, 0xED1, 0xDA3, 0xB47, 0x68F, 0xD1D, 0xA3B, 0x477, 0xFFE)  # data masks of parity bits 11..0
_FLAG_SCRAMBLED, _FLAG_RS = 0x200, 0x400
_RS_PARITY, _MAX_PAYLOAD = 32, 223


@lru_cache(maxsize=1)
def _golay_book() -> np.ndarray:
    data = np.arange(4096, dtype=np.uint32)
    word = data.copy()
    for i, mask in enumerate(_GOLAY_ROWS):
        word |= (np.bitwise_count(data & mask) & 1).astype(np.uint32) << (23 - i)
    return word


def golay24_encode(data: int) -> int:
    """Extended Golay codeword of 12 bits: 12 parity bits, then the data."""
    if not 0 <= data < 4096:  # noqa: PLR2004
        raise ValueError("data must fit 12 bits")
    return int(_golay_book()[data])


def golay24_decode(word: int) -> int | None:
    """Correct up to three bit errors; ``None`` for a detected uncorrectable word."""
    distance = np.bitwise_count(_golay_book() ^ np.uint32(word))
    best = int(np.argmin(distance))
    return best if distance[best] <= 3 else None  # noqa: PLR2004


def ax100_encode(payload: bytes, *, mode: str = "ASM", preamble_bytes: int = 32) -> np.ndarray:
    """Channel bits (1 = positive deviation) of one AX100 frame of 1..223 octets, ``mode`` ``"ASM"`` or ``"RS"``.

    ``"RS"`` takes at most 222 octets: its one length octet counts itself and the 32 parity octets.
    """
    if not 1 <= len(payload) <= _MAX_PAYLOAD:
        raise ValueError("payload must hold 1..223 octets")
    if mode == "RS" and len(payload) == _MAX_PAYLOAD:
        raise ValueError("mode 'RS' carries at most 222 octets")
    coded = rs_encode(payload, dual_basis=False).tobytes()
    sync = AX100_SYNC.to_bytes(4, "big")
    preamble = b"\xaa" * preamble_bytes
    if mode == "ASM":
        body = bytes_to_bits(coded) ^ randomizer_sequence(8 * len(coded))
        header = golay24_encode(len(coded) | _FLAG_SCRAMBLED | _FLAG_RS).to_bytes(3, "big")
        return np.concatenate([bytes_to_bits(preamble + sync + header), body])
    if mode == "RS":
        return g3ruh_scramble(bytes_to_bits(preamble + sync + bytes([len(coded) + 1]) + coded))
    raise ValueError("mode must be 'ASM' or 'RS'")


def ax100_decode(soft: np.ndarray, *, mode: str = "ASM", max_sync_errors: int = 4) -> list[bytes]:
    """Payloads of the AX100 frames in a stream of soft channel bits; frames failing the RS code are dropped."""
    if mode not in {"ASM", "RS"}:
        raise ValueError("mode must be 'ASM' or 'RS'")
    hard = (np.asarray(soft) > 0.0).astype(np.uint8)
    bits = hard if mode == "ASM" else g3ruh_descramble(hard)
    marker = 2.0 * bytes_to_bits(AX100_SYNC.to_bytes(4, "big")) - 1.0
    out: list[bytes] = []
    if bits.size < marker.size:
        return out
    after = 0
    for h in np.flatnonzero(np.correlate(2.0 * bits - 1.0, marker, "valid") >= marker.size - 2 * max_sync_errors) + marker.size:
        if h < after:
            continue
        if mode == "ASM":
            header = golay24_decode(int(bits[h : h + 24] @ (1 << np.arange(23, -1, -1)))) if h + 24 <= bits.size else None
            size, start = (0 if header is None or not header & _FLAG_RS else header & 0xFF), h + 24
        else:
            header = None
            size, start = (int(bits[h : h + 8] @ (1 << np.arange(7, -1, -1))) - 1 if h + 8 <= bits.size else 0), h + 8
        body = bits[start : start + 8 * size]
        if size <= _RS_PARITY or body.size < 8 * size:
            continue
        if header is not None and header & _FLAG_SCRAMBLED:
            body = body ^ randomizer_sequence(body.size)
        data, corrected = rs_decode(bits_to_bytes(body), dual_basis=False)
        if corrected[0] >= 0:
            out.append(data.tobytes())
            after = start + 8 * size
    return out


# --------------------------------------------------------------------------- frequency modulation
@dataclass(frozen=True)
class FMBurstSource:
    """``WaveformSource`` of one constant-envelope burst starting at TX clock 0, optionally repeated every ``period_s``.

    ``phase_rad`` is the carrier phase tabulated at ``table_rate_hz``; it is interpolated linearly, so the table must be fine.
    """

    phase_rad: np.ndarray
    table_rate_hz: float
    sample_rate_hz: float
    period_s: float | None = None

    def __post_init__(self) -> None:
        """Validate rates and repetition."""
        if self.sample_rate_hz <= 0.0 or self.table_rate_hz <= 0.0:
            raise ValueError("rates must be positive")
        if self.period_s is not None and self.period_s < self.duration_s:
            raise ValueError("period_s is shorter than the burst")

    @property
    def duration_s(self) -> float:
        """Burst length."""
        return (len(self.phase_rad) - 1) / self.table_rate_hz

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        n = int(start) + np.arange(int(count), dtype=np.int64)
        t = n / self.sample_rate_hz
        if self.period_s is not None:
            t = np.where(n >= 0, np.mod(t, self.period_s), -1.0)
        on = (t >= 0.0) & (t < self.duration_s)
        out = np.zeros(n.size, dtype=np.complex64)
        out[on] = np.exp(1j * np.interp(t[on] * self.table_rate_hz, np.arange(len(self.phase_rad)), self.phase_rad))
        return out


def _integrate(frequency_hz: np.ndarray, rate_hz: float) -> np.ndarray:
    """Phase at the cell edges of a frequency given at the cell centres."""
    return 2.0 * np.pi / rate_hz * np.concatenate([[0.0], np.cumsum(frequency_hz)])


def gfsk_source(bits: np.ndarray, *, sample_rate_hz: float, bit_rate_hz: float = 9600.0, deviation_hz: float = 2400.0, bt: float = 0.5, period_s: float | None = None) -> FMBurstSource:
    """Gaussian-filtered FSK of channel bits (1 = ``+deviation_hz``); the default is GMSK."""
    if sample_rate_hz < 2.0 * (deviation_hz + 0.5 * bit_rate_hz):
        raise ValueError("sample_rate_hz is below the occupied (Carson) bandwidth")
    cells = 64
    level = np.repeat(2.0 * np.asarray(bits, dtype=np.float64) - 1.0, cells)
    level = gaussian_filter1d(level, cells * math.sqrt(math.log(2.0)) / (2.0 * math.pi * bt), mode="nearest", truncate=6.0)
    return FMBurstSource(_integrate(deviation_hz * level, cells * bit_rate_hz), cells * bit_rate_hz, sample_rate_hz, period_s)


def afsk_source(bits: np.ndarray, *, sample_rate_hz: float, fm_deviation_hz: float = 3000.0, period_s: float | None = None) -> FMBurstSource:
    """Bell 202 1200 baud continuous-phase AFSK of channel bits (1 = 1200 Hz) on an FM carrier."""
    if sample_rate_hz < 2.0 * (fm_deviation_hz + AFSK_SPACE_HZ):
        raise ValueError("sample_rate_hz is below the occupied (Carson) bandwidth")
    cells = 256
    rate = cells * AFSK_BAUD_HZ
    audio_phase = _integrate(np.repeat(np.where(np.asarray(bits) > 0, AFSK_MARK_HZ, AFSK_SPACE_HZ), cells), rate)
    return FMBurstSource(_integrate(fm_deviation_hz * np.sin(0.5 * (audio_phase[1:] + audio_phase[:-1])), rate), rate, sample_rate_hz, period_s)


def _low_pass(x: np.ndarray, fs: float, edge_hz: float) -> np.ndarray:
    """Zero-phase raised-cosine-edged low-pass, 20 % transition."""
    f = np.abs(scipy.fft.fftfreq(x.size, 1.0 / fs))
    return scipy.fft.ifft(scipy.fft.fft(x) * 0.5 * (1.0 + np.cos(np.pi * np.clip((f / edge_hz - 1.0) / 0.2, 0.0, 1.0))))


def _discriminate(iq: np.ndarray, fs: float, half_band_hz: float, max_cfo_hz: float) -> np.ndarray:
    """Instantaneous frequency in Hz with the carrier offset removed; zero where no signal is present.

    The offset is first taken as the centre of the ``2 half_band_hz`` wide window that holds most power, then twice as the
    midpoint of the extreme frequencies, filtering more tightly each time. Sample ``k`` is at time ``(k + 0.5) / fs``.
    """
    x = np.asarray(iq, dtype=np.complex128)
    n = np.arange(x.size)
    if max_cfo_hz > 0.0:
        f = scipy.fft.fftshift(scipy.fft.fftfreq(x.size, 1.0 / fs))
        csum = np.concatenate([[0.0], np.cumsum(scipy.fft.fftshift(np.abs(scipy.fft.fft(x)) ** 2))])
        width = round(min(half_band_hz / fs, 0.45) * x.size)
        k = np.arange(width, x.size - width)
        power = np.where(np.abs(f[k]) <= max_cfo_hz, csum[k + width] - csum[k - width], 0.0)
        x = x * np.exp(-2j * np.pi * float(f[k][np.argmax(power)]) / fs * n)
    for edge in (1.4, 0.9):
        y = _low_pass(x, fs, edge * half_band_hz)
        freq = np.angle(y[1:] * np.conj(y[:-1])) * fs / (2.0 * np.pi)
        level = gaussian_filter1d(np.abs(y[1:]) ** 2, 2.0 * fs / half_band_hz)
        on = level > 0.25 * np.percentile(level, 99.0)
        offset = 0.5 * float(np.sum(np.percentile(freq[on], (10.0, 90.0))))
        x = x * np.exp(-2j * np.pi * offset / fs * n)
    return np.where(on, freq - offset, 0.0)


def _bit_instants(metric: np.ndarray, sps: float) -> np.ndarray:
    """Sample ``metric`` once per bit; timing from the bit-rate line of its square over blocks of 256 bits."""
    n = np.arange(metric.size)
    line = metric**2 * np.exp(-2j * np.pi * n / sps)
    csum = np.concatenate([[0.0], np.cumsum(line)])
    half = round(128 * sps)
    grid = np.arange(0, metric.size, half)
    block = csum[np.minimum(grid + half, metric.size)] - csum[np.maximum(grid - half, 0)]
    strong = np.abs(block) > 0.1 * np.abs(block).max()
    tau = np.interp(n, grid[strong], np.unwrap(-np.angle(block[strong])) / (2.0 * np.pi))
    base = math.floor(tau[0])
    m = np.arange(1, int(metric.size / sps) - 1, dtype=np.float64)
    pos = (m + np.interp((m + 0.5) * sps, n, tau - base)) * sps
    return np.interp(pos, n, metric)


def _integrate_and_dump(x: np.ndarray, sps: float) -> np.ndarray:
    """Moving average over one bit, centred, for a non-integer number of samples per bit."""
    csum = np.concatenate([[0.0], np.cumsum(x)])
    edge = np.arange(csum.size, dtype=np.float64)
    centre = np.arange(x.size) + 0.5
    return (np.interp(centre + 0.5 * sps, edge, csum) - np.interp(centre - 0.5 * sps, edge, csum)) / sps


def receive_gfsk(iq: np.ndarray, sample_rate_hz: float, *, bit_rate_hz: float = 9600.0, deviation_hz: float = 2400.0, max_cfo_hz: float = 12e3) -> np.ndarray:
    """FM-discriminator receiver; soft channel bits (positive = 1) in units of the deviation.

    ``max_cfo_hz`` covers the +/-10 kHz Doppler shift of a low orbit at 435 MHz.
    """
    fs = float(sample_rate_hz)
    y = _discriminate(iq, fs, deviation_hz + 0.5 * bit_rate_hz, max_cfo_hz)
    return _bit_instants(_integrate_and_dump(y, fs / bit_rate_hz), fs / bit_rate_hz) / deviation_hz


def receive_afsk(iq: np.ndarray, sample_rate_hz: float, *, fm_deviation_hz: float = 3000.0, max_cfo_hz: float = 12e3) -> np.ndarray:
    """FM discriminator and non-coherent tone correlators one bit long; soft channel bits (positive = mark = 1)."""
    fs = float(sample_rate_hz)
    y = _discriminate(iq, fs, fm_deviation_hz + AFSK_SPACE_HZ, max_cfo_hz)
    sps = fs / AFSK_BAUD_HZ
    t = np.arange(y.size) / fs
    mark, space = (np.abs(_integrate_and_dump(y * np.exp(-2j * np.pi * tone * t), sps)) for tone in (AFSK_MARK_HZ, AFSK_SPACE_HZ))
    return _bit_instants((mark - space) / fm_deviation_hz, sps)
