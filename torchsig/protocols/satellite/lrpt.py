"""Meteor-M Low Rate Picture Transmission (LRPT), the digital 137 MHz imagery downlink of the MSU-MR radiometer.

Layers, bottom up: 72 ksym/s QPSK (Meteor-M No. 2) or OQPSK with NRZ-M differential coding (No. 2-2, 2-3, 2-4), root
raised cosine; rate 1/2 K=7 code with G2 *not* inverted (unlike CCSDS; the coded sync marker is the FCA2B63DB00D9794 that
open receivers search for, up to the QPSK phase); 1024-byte CADUs, randomised, RS(255,223) interleave 4 in the **conventional**
basis (not the CCSDS dual basis); AOS frames on virtual channel 5 with a 2-byte insert zone; space packets on APIDs
64-69 carrying 14 JPEG-coded 8 x 8 blocks each; 1568-pixel lines, 14 packets per 8-line strip.

The coding layers are CCSDS 131.0-B; the packet layout is the one open receivers (SatDump, medet) decode, consistent
with the CGMS LRPT/HRPT Global Specification for JPEG segments. The entropy coder is baseline JPEG, ITU-T T.81 annex K
tables K.1, K.3 and K.5, with DC prediction restarted in every packet.

Not known from a public primary source, hence chosen: roll-off 0.5 (used by open receivers), the byte content of the
telemetry packet (APID 70, sent here as zeros so that the 43-packet cycle is right) and the AOS spacecraft ID. The
80 ksym/s interleaved mode of the later spacecraft is not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.fft import dctn, idctn

from .ccsds import DecodedFrames, PSKStreamSource, SpacePacket, aos_frames, aos_packets, bytes_to_bits, decode_concatenated, encode_concatenated, receive_psk

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "LRPT_LINE_PIXELS",
    "LRPT_SYMBOL_RATE_HZ",
    "LRPT_VARIANTS",
    "LRPTVariant",
    "jpeg_decode_blocks",
    "jpeg_encode_blocks",
    "jpeg_quantisation",
    "lrpt_images",
    "lrpt_packets",
    "lrpt_source",
    "receive_lrpt",
]

LRPT_SYMBOL_RATE_HZ = 72_000.0
LRPT_LINE_PIXELS = 1568
_ROLLOFF, _VCID, _INSERT = 0.5, 5, b"\0\0"
_MCU, _BLOCKS, _SEGMENTS = 8, 14, 14
_TELEMETRY_APID, _FIRST_APID, _LAST_APID = 70, 64, 69
_FRAME_BYTES, _INTERLEAVE = 892, 4


@dataclass(frozen=True)
class LRPTVariant:
    """Modulation differences between spacecraft generations; ``carrier_hz`` is the usual primary channel."""

    carrier_hz: float
    offset_q: bool
    nrzm: bool


LRPT_VARIANTS: dict[str, LRPTVariant] = {
    "M2": LRPTVariant(137.1e6, offset_q=False, nrzm=False),
    "M2-x": LRPTVariant(137.9e6, offset_q=True, nrzm=True),
}

# --------------------------------------------------------------------------- baseline JPEG entropy coding (ITU-T T.81)
_Q50 = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
])
_DC_COUNTS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
_DC_VALUES = bytes(range(12))
_AC_COUNTS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D)
_AC_VALUES = bytes.fromhex(
    "01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a"
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aa"
    "b2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa"
)
_ZIGZAG = np.array(sorted(range(64), key=lambda i: (i // 8 + i % 8, i // 8 if (i // 8 + i % 8) % 2 else i % 8)))


@lru_cache(maxsize=2)
def _huffman(ac: bool) -> tuple[dict[int, str], dict[str, int]]:
    """Canonical code of table K.5 (AC) or K.3 (DC): ``value -> bit string`` and its inverse."""
    counts, values = (_AC_COUNTS, _AC_VALUES) if ac else (_DC_COUNTS, _DC_VALUES)
    enc, code, k = {}, 0, 0
    for length, n in enumerate(counts, start=1):
        for _ in range(n):
            enc[values[k]] = f"{code:0{length}b}"
            code, k = code + 1, k + 1
        code <<= 1
    return enc, {v: s for s, v in enc.items()}


def jpeg_quantisation(quality: int) -> np.ndarray:
    """8 x 8 luminance quantiser for a quality factor 20..100 (table K.1 scaled by ``5000/q`` or ``200 - 2q`` percent)."""
    if not 20 <= quality <= 100:  # noqa: PLR2004
        raise ValueError("quality must be in 20..100")
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality  # noqa: PLR2004
    return np.maximum(np.floor(_Q50 * scale / 100.0 + 0.5), 1.0).astype(np.int64)


def _magnitude(v: int) -> tuple[int, str]:
    size = abs(v).bit_length()
    return size, f"{v if v > 0 else v + (1 << size) - 1:0{size}b}" if size else ""


def jpeg_encode_blocks(strip: np.ndarray, quality: int) -> bytes:
    """Entropy-code an ``(8, 8 n)`` uint8 strip as ``n`` blocks, DC prediction starting at 0, padded with ones."""
    s = np.asarray(strip)
    if s.dtype != np.uint8 or s.ndim != 2 or s.shape[0] != _MCU or s.shape[1] % _MCU:  # noqa: PLR2004
        raise ValueError("strip must be uint8 with shape (8, 8 n)")
    blocks = s.astype(np.float64).reshape(8, -1, 8).transpose(1, 0, 2) - 128.0
    coeff = np.rint(dctn(blocks, axes=(1, 2), norm="ortho") / jpeg_quantisation(quality)).astype(np.int64).reshape(-1, 64)[:, _ZIGZAG]
    dc_code, ac_code = _huffman(ac=False)[0], _huffman(ac=True)[0]
    out, previous = [], 0
    for c in coeff.tolist():
        size, bits = _magnitude(c[0] - previous)
        previous = c[0]
        out.append(dc_code[size] + bits)
        run = 0
        for v in c[1 : max((i for i in range(64) if c[i]), default=0) + 1]:
            if v == 0:
                run += 1
                continue
            out.append(ac_code[0xF0] * (run // 16))
            size, bits = _magnitude(v)
            out.append(ac_code[run % 16 << 4 | size] + bits)
            run = 0
        if c[63] == 0:
            out.append(ac_code[0])
    text = "".join(out)
    text += "1" * (-len(text) % 8)
    return int(text, 2).to_bytes(len(text) // 8, "big")


def jpeg_decode_blocks(data: bytes, count: int, quality: int) -> np.ndarray:
    """Inverse of :func:`jpeg_encode_blocks`; ``(8, 8 count)`` uint8. Raises ``ValueError`` on an invalid code."""
    text = "".join("01"[b] for b in bytes_to_bits(data))
    dc_dec, ac_dec = _huffman(ac=False)[1], _huffman(ac=True)[1]
    at = 0

    def symbol(table: dict[str, int]) -> int:
        nonlocal at
        for length in range(2, 17):
            v = table.get(text[at : at + length])
            if v is not None:
                at += length
                return v
        raise ValueError("invalid Huffman code")

    def value(size: int) -> int:
        nonlocal at
        bits = text[at : at + size]
        if len(bits) != size:
            raise ValueError("truncated segment")
        at += size
        return 0 if not size else int(bits, 2) if bits[0] == "1" else int(bits, 2) - (1 << size) + 1

    coeff = np.zeros((count, 64), dtype=np.int64)
    dc = 0
    for block in coeff:
        dc += value(symbol(dc_dec))
        block[0] = dc
        k = 1
        while k < 64:  # noqa: PLR2004
            code = symbol(ac_dec)
            if code == 0:
                break
            k += code >> 4
            v = value(code & 15)
            if k > 63:  # noqa: PLR2004
                raise ValueError("coefficient index overflow")
            block[k] = v
            k += 1
    raster = np.empty_like(coeff)
    raster[:, _ZIGZAG] = coeff
    pixels = idctn(raster.reshape(-1, 8, 8) * jpeg_quantisation(quality), axes=(1, 2), norm="ortho") + 128.0
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8).transpose(1, 0, 2).reshape(8, -1)


# --------------------------------------------------------------------------- packets
def lrpt_packets(images: Mapping[int, np.ndarray], *, quality: int = 80, day: int = 0, ms_of_day: int = 0) -> list[SpacePacket]:
    """Packetise up to three ``(8 r, 1568)`` uint8 channel images keyed by APID 64..69 (MSU-MR channels 1..6).

    Each 8-line strip is one 43-packet cycle when three channels are sent: 14 segments per channel plus one telemetry
    packet. The packet time field (day, milliseconds, microseconds) advances by 8 lines at 6.5 lines/s.
    """
    channels = {int(k): np.asarray(v) for k, v in sorted(images.items())}
    shapes = {v.shape for v in channels.values()}
    if not 1 <= len(channels) <= 3 or len(shapes) != 1 or not all(_FIRST_APID <= k <= _LAST_APID for k in channels):  # noqa: PLR2004
        raise ValueError("one to three equally sized images keyed by APID 64..69 are required")
    ((height, width),) = shapes
    if width != LRPT_LINE_PIXELS or height % _MCU or not height:
        raise ValueError("images must be (8 r, 1568)")
    jpeg_quantisation(quality)
    packets: list[SpacePacket] = []
    step = _MCU * _BLOCKS
    for row in range(height // _MCU):
        ms = ms_of_day + round(row * _MCU / 6.5 * 1000.0)
        time = (day + ms // 86_400_000).to_bytes(2, "big") + (ms % 86_400_000).to_bytes(4, "big") + b"\0\0"
        for apid, img in channels.items():
            for seg in range(_SEGMENTS):
                strip = img[row * _MCU : (row + 1) * _MCU, seg * step : (seg + 1) * step]
                header = bytes([seg * _BLOCKS, 0, 0, 0xFF, 0xF0, quality])
                packets.append(SpacePacket(apid, len(packets) % 16_384, time + header + jpeg_encode_blocks(strip, quality), 3, secondary_header=True))
        packets.append(SpacePacket(_TELEMETRY_APID, len(packets) % 16_384, time + bytes(50), 3, secondary_header=True))
    return packets


def lrpt_images(packets: Sequence[SpacePacket]) -> dict[int, np.ndarray]:
    """Rebuild channel images from image packets; strips are placed by packet time, missing segments stay black."""
    segments: dict[int, dict[tuple[int, int], np.ndarray]] = {}
    for p in packets:
        d = p.data
        if not _FIRST_APID <= p.apid <= _LAST_APID or len(d) < 15 or d[9:13] != b"\0\0\xff\xf0" or d[8] % _BLOCKS or d[8] >= _BLOCKS * _SEGMENTS:  # noqa: PLR2004
            continue
        ms = int.from_bytes(d[:2], "big") * 86_400_000 + int.from_bytes(d[2:6], "big")
        try:
            segments.setdefault(p.apid, {})[ms, d[8] // _BLOCKS] = jpeg_decode_blocks(d[14:], _BLOCKS, d[13])
        except ValueError:
            continue
    times = [ms for seg in segments.values() for ms, _ in seg]
    if not times:
        return {}
    origin, period = min(times), _MCU / 6.5 * 1000.0
    rows = round((max(times) - origin) / period) + 1
    step = _MCU * _BLOCKS
    out = {}
    for apid, seg in segments.items():
        img = np.zeros((rows * _MCU, LRPT_LINE_PIXELS), dtype=np.uint8)
        for (ms, s), pixels in seg.items():
            row = round((ms - origin) / period)
            img[row * _MCU : (row + 1) * _MCU, s * step : (s + 1) * step] = pixels
        out[apid] = img
    return out


# --------------------------------------------------------------------------- signal
def lrpt_source(images: Mapping[int, np.ndarray], *, sample_rate_hz: float, variant: str = "M2", quality: int = 80, spacecraft_id: int = 0) -> tuple[PSKStreamSource, np.ndarray]:
    """LRPT ``WaveformSource`` repeating the images for ever, and the transmitted ``(n, 892)`` AOS frames as truth."""
    v = _variant(variant)
    frames = aos_frames(lrpt_packets(images, quality=quality), spacecraft_id=spacecraft_id, vcid=_VCID, insert=_INSERT)
    symbols = encode_concatenated(frames, bits_per_symbol=2, interleave=_INTERLEAVE, invert_g2=False, nrzm=v.nrzm, dual_basis=False)
    return PSKStreamSource(symbols, LRPT_SYMBOL_RATE_HZ, sample_rate_hz, _ROLLOFF, offset_q=v.offset_q), frames


def receive_lrpt(iq: np.ndarray, sample_rate_hz: float, *, variant: str = "M2", max_cfo_hz: float = 4000.0) -> tuple[dict[int, np.ndarray], DecodedFrames]:
    """Demodulate and decode LRPT IQ into channel images and Reed-Solomon-checked frames."""
    v = _variant(variant)
    symbols = receive_psk(iq, sample_rate_hz, LRPT_SYMBOL_RATE_HZ, bits_per_symbol=2, rolloff=_ROLLOFF, offset_q=v.offset_q, max_cfo_hz=max_cfo_hz)
    decoded = decode_concatenated(symbols, bits_per_symbol=2, block_bytes=1020, interleave=_INTERLEAVE, invert_g2=False, nrzm=v.nrzm, dual_basis=False)
    return lrpt_images(aos_packets(decoded.good, _VCID, insert_bytes=len(_INSERT))), decoded


def _variant(name: str) -> LRPTVariant:
    if name not in LRPT_VARIANTS:
        raise ValueError(f"variant must be one of {list(LRPT_VARIANTS)}")
    return LRPT_VARIANTS[name]
