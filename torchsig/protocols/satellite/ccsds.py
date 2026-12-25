"""CCSDS telemetry channel coding, framing and the linear-PSK modem shared by the satellite downlinks.

Coding follows CCSDS 131.0-B-5 (TM synchronization and channel coding): section 3 convolutional codes, section 4
Reed-Solomon, section 9 attached sync marker, section 10 pseudo-randomiser, annex F dual basis. Framing follows
CCSDS 732.0-B (AOS transfer frame with M_PDU data zone) and CCSDS 133.0-B (space packets).

Conventions: bits are ``uint8`` 0/1, most significant bit of each byte first. Soft values are real with
**positive = logic 0**, and logic 0 maps to +1 (BPSK) or to the positive I/Q rail (QPSK, first bit on I).

Not implemented: turbo/LDPC codes, sliced transfer frames, the 131071-bit randomiser added in issue 5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import scipy.fft
from numba import njit

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "ASM",
    "PUNCTURE_PATTERNS",
    "DecodedFrames",
    "PSKStreamSource",
    "SpacePacket",
    "aos_frames",
    "aos_packets",
    "attach_sync",
    "bits_to_bytes",
    "bytes_to_bits",
    "carrier_offset",
    "conv_encode",
    "crc16_ccitt",
    "cyclic_state",
    "decode_concatenated",
    "encode_concatenated",
    "find_sync",
    "nrzm_decode",
    "nrzm_encode",
    "psk_map",
    "randomizer_sequence",
    "receive_psk",
    "rs_decode",
    "rs_encode",
    "viterbi_decode",
]

ASM = 0x1ACFFC1D
_G1, _G2 = 0o171, 0o133
PUNCTURE_PATTERNS: dict[str, tuple[str, str]] = {  # (C1, C2) of CCSDS 131.0-B-5 table 3-1, 1 = transmitted
    "1/2": ("1", "1"),
    "2/3": ("10", "11"),
    "3/4": ("101", "110"),
    "5/6": ("10101", "11010"),
    "7/8": ("1000101", "1111010"),
}


def bytes_to_bits(data: bytes | np.ndarray) -> np.ndarray:
    """Unpack bytes MSB first into 0/1 ``uint8``."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8) if isinstance(data, bytes) else np.asarray(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Pack a multiple of eight bits MSB first."""
    b = np.asarray(bits, dtype=np.uint8)
    if b.size % 8:
        raise ValueError("bit count must be a multiple of 8")
    return np.packbits(b).tobytes()


@lru_cache(maxsize=1)
def _crc16_table() -> np.ndarray:
    t = np.arange(256, dtype=np.int64) << 8
    for _ in range(8):
        t = ((t << 1) ^ np.where(t & 0x8000, 0x1021, 0)) & 0xFFFF
    return t


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """CRC-16 ``x^16 + x^12 + x^5 + 1``, all-ones preset, no reflection (CCSDS frame error control)."""
    table, crc = _crc16_table(), init
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ int(table[(crc >> 8) ^ b])
    return crc


# --------------------------------------------------------------------------- convolutional code
@njit(cache=True)
def _parity(x: int) -> int:
    x ^= x >> 4
    x ^= x >> 2
    x ^= x >> 1
    return x & 1


@njit(cache=True)
def _conv(bits: np.ndarray, state: int, invert: int) -> np.ndarray:
    out = np.empty(2 * bits.size, dtype=np.uint8)
    for i in range(bits.size):
        reg = (int(bits[i]) << 6) | state
        out[2 * i] = _parity(reg & _G1)
        out[2 * i + 1] = _parity(reg & _G2) ^ invert
        state = reg >> 1
    return out


def _keep_mask(rate: str, steps: int) -> np.ndarray:
    if rate not in PUNCTURE_PATTERNS:
        raise ValueError(f"rate must be one of {list(PUNCTURE_PATTERNS)}")
    c1, c2 = PUNCTURE_PATTERNS[rate]
    pattern = np.array([[a == "1", b == "1"] for a, b in zip(c1, c2, strict=True)]).ravel()
    return np.resize(pattern, 2 * steps)


def conv_encode(bits: np.ndarray, *, rate: str = "1/2", invert_g2: bool | None = None, state: int = 0) -> np.ndarray:
    """K=7 (171, 133) convolutional encoder, G1 symbol first; returns 0/1 symbols.

    ``invert_g2`` defaults to the CCSDS rule: inverted for the basic rate 1/2, not inverted when punctured. ``state``
    holds the six previous input bits, newest in bit 5 (see :func:`cyclic_state`).
    """
    b = np.ascontiguousarray(bits, dtype=np.uint8)
    out = _conv(b, int(state), int(rate == "1/2" if invert_g2 is None else invert_g2))
    return out if rate == "1/2" else out[_keep_mask(rate, b.size)]


def cyclic_state(bits: np.ndarray) -> int:
    """Encoder state that makes the coded stream of an endlessly repeated ``bits`` block seamless."""
    tail = np.asarray(bits)[-6:]
    return int(sum(int(b) << i for i, b in enumerate(tail)))


@njit(cache=True, nogil=True)
def _viterbi(soft: np.ndarray, invert: int, start: int, end: int) -> np.ndarray:
    n = soft.size // 2
    sg1, sg2 = np.empty(128), np.empty(128)
    for reg in range(128):
        sg1[reg] = 1.0 - 2.0 * _parity(reg & _G1)
        sg2[reg] = 1.0 - 2.0 * (_parity(reg & _G2) ^ invert)
    metric = np.zeros(64)
    if start >= 0:
        metric[:] = -1e18
        metric[start] = 0.0
    new = np.empty(64)
    choice = np.empty(n, dtype=np.uint64)
    for i in range(n):
        a, b = soft[2 * i], soft[2 * i + 1]
        word = np.uint64(0)
        for s in range(64):  # new state s: newest bit in bit 5; its two predecessors differ in the bit shifted out
            reg = s << 1
            m0 = metric[reg & 63] + a * sg1[reg] + b * sg2[reg]
            m1 = metric[(reg | 1) & 63] + a * sg1[reg | 1] + b * sg2[reg | 1]
            if m1 > m0:
                new[s] = m1
                word |= np.uint64(1) << np.uint64(s)
            else:
                new[s] = m0
        choice[i] = word
        top = new.max()
        for s in range(64):
            metric[s] = new[s] - top
    s = int(np.argmax(metric)) if end < 0 else end
    bits = np.empty(n, dtype=np.uint8)
    for i in range(n - 1, -1, -1):
        bits[i] = s >> 5
        s = ((s << 1) & 63) | int((choice[i] >> np.uint64(s)) & np.uint64(1))
    return bits


def viterbi_decode(soft: np.ndarray, *, rate: str = "1/2", invert_g2: bool | None = None, start_state: int | None = None, end_state: int | None = None) -> np.ndarray:
    """Maximum-likelihood soft decoding of :func:`conv_encode` output (positive soft value = logic 0).

    Erased (punctured) symbols count as zero. Unknown start/end states are left free, which makes the last ~35 bits
    unreliable. Use ``start_state=0, end_state=0`` for blocks closed with six zero tail bits.
    """
    s = np.asarray(soft, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("soft values must be finite")
    if rate != "1/2":
        c1, c2 = PUNCTURE_PATTERNS[rate]
        kept = c1.count("1") + c2.count("1")
        steps = (s.size // kept) * len(c1)
        full = np.zeros(2 * steps)
        full[_keep_mask(rate, steps)] = s[: steps // len(c1) * kept]
        s = full
    if s.size % 2:
        raise ValueError("rate 1/2 needs an even number of soft symbols")
    inv = int(rate == "1/2" if invert_g2 is None else invert_g2)
    return _viterbi(np.ascontiguousarray(s), inv, -1 if start_state is None else int(start_state), -1 if end_state is None else int(end_state))


# --------------------------------------------------------------------------- Reed-Solomon
_FIELD = 0x187  # x^8 + x^7 + x^2 + x + 1
_PRIM = 11  # code roots are powers of alpha^11
_DUAL_ROWS = (0x8D, 0xEF, 0xEC, 0x86, 0xFA, 0x99, 0xAF, 0x7B)  # dual-basis images of alpha^7 .. alpha^0 (annex F)


@lru_cache(maxsize=1)
def _gf() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    exp, log = np.zeros(512, dtype=np.int64), np.zeros(256, dtype=np.int64)
    x = 1
    for i in range(255):
        exp[i], log[x] = x, i
        x <<= 1
        if x & 0x100:
            x ^= _FIELD
    exp[255:510] = exp[:255]
    to_dual = np.zeros(256, dtype=np.uint8)
    for v in range(256):
        for b in range(8):
            if v >> (7 - b) & 1:
                to_dual[v] ^= _DUAL_ROWS[b]
    from_dual = np.empty(256, dtype=np.uint8)
    from_dual[to_dual] = np.arange(256, dtype=np.uint8)
    return exp, log, to_dual, from_dual


@lru_cache(maxsize=2)
def _rs_generator(e: int) -> np.ndarray:
    """Generator polynomial ``prod (x - alpha^(11 j)), j = 128-E .. 127+E``, highest power first."""
    exp, log, _, _ = _gf()
    g = [1]
    for j in range(128 - e, 128 + e):
        root = int(log[exp[_PRIM * j % 255]])
        nxt = [*g, 0]
        for i, c in enumerate(g):
            if c:
                nxt[i + 1] ^= int(exp[(log[c] + root) % 255])
        g = nxt
    return np.array(g, dtype=np.int64)


@njit(cache=True)
def _rs_parity(data: np.ndarray, gen: np.ndarray, exp: np.ndarray, log: np.ndarray) -> np.ndarray:
    r = gen.size - 1
    out = np.zeros((data.shape[0], r), dtype=np.uint8)
    for c in range(data.shape[0]):
        reg = np.zeros(r, dtype=np.int64)
        for i in range(data.shape[1]):
            fb = int(data[c, i]) ^ reg[0]
            for j in range(r):
                nxt = reg[j + 1] if j + 1 < r else 0
                g = gen[j + 1]
                reg[j] = nxt ^ (exp[log[fb] + log[g]] if fb and g else 0)
        for j in range(r):
            out[c, j] = reg[j]
    return out


@njit(cache=True)
def _rs_fix(cw: np.ndarray, e: int, exp: np.ndarray, log: np.ndarray, corrected: np.ndarray) -> None:
    """Berlekamp-Massey, exhaustive root search and Forney's formula on full 255-byte codewords (in place)."""
    r = 2 * e
    first = 128 - e
    for c in range(cw.shape[0]):
        syn = np.zeros(r, dtype=np.int64)
        for j in range(r):
            step = _PRIM * (first + j) % 255
            acc = 0
            for i in range(255):
                acc = (exp[log[acc] + step] if acc else 0) ^ int(cw[c, i])
            syn[j] = acc
        if not syn.any():
            corrected[c] = 0
            continue
        lam, prev = np.zeros(r + 1, dtype=np.int64), np.zeros(r + 1, dtype=np.int64)
        lam[0] = prev[0] = 1
        length, gap, b = 0, 1, 1
        for n in range(r):
            d = syn[n]
            for i in range(1, length + 1):
                if lam[i] and syn[n - i]:
                    d ^= exp[log[lam[i]] + log[syn[n - i]]]
            if d == 0:
                gap += 1
                continue
            old = lam.copy()
            q = (log[d] - log[b]) % 255
            for i in range(r + 1 - gap):
                if prev[i]:
                    lam[i + gap] ^= exp[log[prev[i]] + q]
            if 2 * length <= n:
                length, prev, b, gap = n + 1 - length, old, d, 1
            else:
                gap += 1
        corrected[c] = -1
        if length > e:
            continue
        pos = np.zeros(e, dtype=np.int64)
        found = 0
        for p in range(255):  # power of x of a candidate error; its locator is beta^p with beta = alpha^11
            xi = (-_PRIM * p) % 255
            acc = 0
            for i in range(length + 1):
                if lam[i]:
                    acc ^= exp[(log[lam[i]] + xi * i) % 255]
            if acc == 0:
                if found < e:
                    pos[found] = p
                found += 1
        if found != length:
            continue
        omega = np.zeros(r, dtype=np.int64)
        for i in range(r):
            for j in range(min(i, length) + 1):
                if lam[j] and syn[i - j]:
                    omega[i] ^= exp[log[lam[j]] + log[syn[i - j]]]
        for k in range(found):
            p = pos[k]
            xi = (-_PRIM * p) % 255
            num = den = 0
            for i in range(r):
                if omega[i]:
                    num ^= exp[(log[omega[i]] + xi * i) % 255]
            for i in range(1, length + 1, 2):
                if lam[i]:
                    den ^= exp[(log[lam[i]] + xi * (i - 1)) % 255]
            if num:
                cw[c, 254 - p] ^= exp[(log[num] - log[den] + _PRIM * p * (1 - first)) % 255]
        corrected[c] = found


def rs_encode(data: np.ndarray | bytes, *, interleave: int = 1, e: int = 16, dual_basis: bool = True) -> np.ndarray:
    """Append Reed-Solomon parity to one transfer frame or a ``(frames, bytes)`` array.

    Code (255, 255-2E) with E = 16 or 8, symbol interleaving ``interleave`` 1-8 (4.3.5). Shorter frames are encoded with
    leading virtual fill, which is not transmitted. ``dual_basis=False`` uses the conventional polynomial basis.
    """
    d = np.frombuffer(data, dtype=np.uint8) if isinstance(data, bytes) else np.asarray(data, dtype=np.uint8)
    one = d.ndim == 1
    d = np.atleast_2d(d)
    _check_rs(d.shape[1] + 2 * e * interleave, interleave, e)
    exp, log, to_dual, from_dual = _gf()
    words = d.reshape(d.shape[0], -1, interleave).transpose(0, 2, 1).reshape(d.shape[0] * interleave, -1)
    par = _rs_parity(np.ascontiguousarray(from_dual[words] if dual_basis else words), _rs_generator(e), exp, log)
    par = (to_dual[par] if dual_basis else par).reshape(d.shape[0], interleave, 2 * e).transpose(0, 2, 1).reshape(d.shape[0], -1)
    out = np.concatenate([d, par], axis=1)
    return out[0] if one else out


def rs_decode(blocks: np.ndarray | bytes, *, interleave: int = 1, e: int = 16, dual_basis: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Correct codeblocks made by :func:`rs_encode`.

    Returns ``(data, corrected)`` where ``corrected`` has shape ``(..., interleave)`` and counts repaired bytes per
    codeword, -1 marking an uncorrectable codeword (its bytes are returned unchanged).
    """
    b = np.frombuffer(blocks, dtype=np.uint8) if isinstance(blocks, bytes) else np.asarray(blocks, dtype=np.uint8)
    one = b.ndim == 1
    b = np.atleast_2d(b)
    _check_rs(b.shape[1], interleave, e)
    exp, log, to_dual, from_dual = _gf()
    words = b.reshape(b.shape[0], -1, interleave).transpose(0, 2, 1).reshape(b.shape[0] * interleave, -1)
    fill = 255 - words.shape[1]
    full = np.zeros((words.shape[0], 255), dtype=np.uint8)
    full[:, fill:] = from_dual[words] if dual_basis else words
    fixed = full.copy()
    corrected = np.zeros(words.shape[0], dtype=np.int64)
    _rs_fix(fixed, e, exp, log, corrected)
    bad = np.any(fixed[:, :fill], axis=1)  # a "correction" inside the virtual fill is a decoding failure
    fixed[bad], corrected[bad] = full[bad], -1
    data = fixed[:, fill : 255 - 2 * e]
    data = (to_dual[data] if dual_basis else data).reshape(b.shape[0], interleave, -1).transpose(0, 2, 1).reshape(b.shape[0], -1)
    corrected = corrected.reshape(b.shape[0], interleave)
    return (data[0], corrected[0]) if one else (data, corrected)


def _check_rs(block_bytes: int, interleave: int, e: int) -> None:
    if e not in {8, 16}:
        raise ValueError("E must be 8 or 16")
    if not 1 <= interleave <= 8:  # noqa: PLR2004
        raise ValueError("interleave must be 1..8")
    if block_bytes % interleave or not 2 * e < block_bytes // interleave <= 255:  # noqa: PLR2004
        raise ValueError(f"a codeblock of {block_bytes} bytes does not fit {interleave} shortened RS(255,{255 - 2 * e}) codewords")


# --------------------------------------------------------------------------- randomiser, sync marker, line codes
@lru_cache(maxsize=1)
def _randomizer_period() -> np.ndarray:
    reg = [1] * 8
    out = np.empty(255, dtype=np.uint8)
    for i in range(255):  # h(x) = x^8 + x^7 + x^5 + x^3 + 1
        out[i] = reg[0]
        reg = [*reg[1:], reg[0] ^ reg[3] ^ reg[5] ^ reg[7]]
    return out


def randomizer_sequence(bits: int) -> np.ndarray:
    """First ``bits`` bits of the 255-bit pseudo-randomiser, restarted at every codeblock (FF 48 0E C0 9A 0D ...)."""
    return np.resize(_randomizer_period(), int(bits))


def attach_sync(blocks: np.ndarray, *, randomize: bool = True, asm: int = ASM) -> np.ndarray:
    """Randomise ``(frames, bytes)`` codeblocks and prefix each with the 32-bit sync marker; returns channel bits."""
    b = np.atleast_2d(np.asarray(blocks, dtype=np.uint8))
    bits = np.unpackbits(b, axis=1)
    if randomize:
        bits = bits ^ randomizer_sequence(bits.shape[1])
    marker = np.tile(bytes_to_bits(asm.to_bytes(4, "big")), (b.shape[0], 1))
    return np.concatenate([marker, bits], axis=1).ravel()


def find_sync(bits: np.ndarray, frame_bits: int, *, asm: int = ASM, max_errors: int = 3) -> list[tuple[int, int]]:
    """Locate sync markers in hard bits: ``(index, inverted)`` of every marker followed by a whole frame.

    ``frame_bits`` is the distance between markers. Of overlapping hits the one with fewer bit errors counts, the first if equal.
    """
    x = 1 - 2 * np.asarray(bits, dtype=np.int8).astype(np.float64)
    ref = 1.0 - 2.0 * bytes_to_bits(asm.to_bytes(4, "big"))
    if x.size < frame_bits:
        return []
    corr = np.correlate(x, ref, "valid")
    hits = np.flatnonzero(np.abs(corr) >= ref.size - 2 * max_errors)
    out: list[tuple[int, int]] = []
    following = 0
    for h in hits:
        if h + frame_bits > x.size:
            break
        if h < following:
            if abs(corr[h]) <= abs(corr[out[-1][0]]):
                continue
            out.pop()
        out.append((int(h), int(corr[h] < 0)))
        following = h + frame_bits
    return out


def nrzm_encode(bits: np.ndarray, *, initial: int = 0) -> np.ndarray:
    """NRZ-L to NRZ-M: the level changes for every 1."""
    return (np.cumsum(np.asarray(bits, dtype=np.int64)) + int(initial)).astype(np.uint8) & 1


def nrzm_decode(bits: np.ndarray, *, initial: int = 0) -> np.ndarray:
    """NRZ-M to NRZ-L; insensitive to inversion of the stream (except the first bit)."""
    b = np.asarray(bits, dtype=np.uint8)
    return b ^ np.concatenate([np.array([initial], dtype=np.uint8), b[:-1]])


# --------------------------------------------------------------------------- AOS frames and space packets
_IDLE_APID = 0x7FF
_AOS_HEADER, _MPDU_HEADER, _PACKET_HEADER = 6, 2, 6


@dataclass(frozen=True)
class SpacePacket:
    """CCSDS 133.0-B space packet. ``data`` is the packet data field, including any secondary header."""

    apid: int
    sequence_count: int
    data: bytes
    sequence_flags: int = 3
    secondary_header: bool = False

    def to_bytes(self) -> bytes:
        """Serialise primary header plus data field."""
        if not (0 <= self.apid <= _IDLE_APID and 0 <= self.sequence_flags <= 3 and 1 <= len(self.data) <= 65_536):  # noqa: PLR2004
            raise ValueError("APID 0..2047, sequence flags 0..3 and 1..65536 data bytes are required")
        w0 = int(self.secondary_header) << 11 | self.apid
        return b"".join(v.to_bytes(2, "big") for v in (w0, self.sequence_flags << 14 | self.sequence_count % 16_384, len(self.data) - 1)) + self.data


def aos_frames(packets: Sequence[SpacePacket], *, spacecraft_id: int, vcid: int, frame_bytes: int = 892, insert: bytes = b"", first_count: int = 0) -> np.ndarray:
    """Multiplex space packets into AOS transfer frames (VCDUs) with an M_PDU zone; ``(frames, frame_bytes)`` uint8.

    Header: version ``01``, 8-bit spacecraft ID, 6-bit VCID, 24-bit counter, zero signalling byte. ``insert`` is the
    insert zone. The first-header pointer is 0x7FF when no packet starts in a frame. The last frame is completed with
    an idle packet.
    """
    if not (0 <= spacecraft_id <= 255 and 0 <= vcid <= 63):  # noqa: PLR2004
        raise ValueError("spacecraft_id must fit 8 bits and vcid 6 bits")
    zone = frame_bytes - _AOS_HEADER - len(insert) - _MPDU_HEADER
    if zone <= _PACKET_HEADER:
        raise ValueError("frame too short")
    blob, starts = bytearray(), []
    for p in packets:
        starts.append(len(blob))
        blob += p.to_bytes()
    gap = -len(blob) % zone
    if gap:
        starts.append(len(blob))
        while gap <= _PACKET_HEADER:
            gap += zone
        blob += SpacePacket(_IDLE_APID, 0, bytes(gap - _PACKET_HEADER)).to_bytes()
    st = np.array(starts, dtype=np.int64)
    out = np.empty((len(blob) // zone, frame_bytes), dtype=np.uint8)
    for i in range(out.shape[0]):
        k = int(np.searchsorted(st, i * zone))
        pointer = int(st[k]) - i * zone if k < st.size and st[k] < (i + 1) * zone else 0x7FF
        head = (1 << 14 | spacecraft_id << 6 | vcid).to_bytes(2, "big") + ((first_count + i) % (1 << 24)).to_bytes(3, "big") + b"\0"
        out[i] = np.frombuffer(head + insert + pointer.to_bytes(2, "big") + bytes(blob[i * zone : (i + 1) * zone]), dtype=np.uint8)
    return out


def aos_packets(frames: np.ndarray, vcid: int, *, insert_bytes: int = 0) -> list[SpacePacket]:
    """Reassemble the space packets of one virtual channel, resynchronising after counter gaps; idle packets dropped."""
    out: list[SpacePacket] = []
    buf = bytearray()
    synced, last = False, None
    for f in np.atleast_2d(np.asarray(frames, dtype=np.uint8)):
        raw = f.tobytes()
        if raw[1] & 0x3F != vcid:
            continue
        count = int.from_bytes(raw[2:5], "big")
        if last is not None and count != (last + 1) % (1 << 24):
            synced = False
        last = count
        at = _AOS_HEADER + insert_bytes
        pointer = int.from_bytes(raw[at : at + 2], "big") & 0x7FF
        zone = raw[at + 2 :]
        if synced:
            buf += zone
        elif pointer < len(zone):
            buf, synced = bytearray(zone[pointer:]), True
        while synced and len(buf) >= _PACKET_HEADER:
            size = _PACKET_HEADER + int.from_bytes(buf[4:6], "big") + 1
            if len(buf) < size:
                break
            w0, w1 = int.from_bytes(buf[:2], "big"), int.from_bytes(buf[2:4], "big")
            if w0 & 0x7FF != _IDLE_APID:
                out.append(SpacePacket(w0 & 0x7FF, w1 & 0x3FFF, bytes(buf[_PACKET_HEADER:size]), w1 >> 14, bool(w0 >> 11 & 1)))
            del buf[:size]
    return out


# --------------------------------------------------------------------------- linear PSK modem
def psk_map(bits: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    """BPSK (1) or Gray QPSK (2, first bit on I) with unit symbol power; logic 0 is positive."""
    b = 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)
    if bits_per_symbol == 1:
        return b.astype(np.complex128)
    if bits_per_symbol != 2 or b.size % 2:  # noqa: PLR2004
        raise ValueError("bits_per_symbol must be 1 or 2 and divide the bit count")
    return (b[0::2] + 1j * b[1::2]) / math.sqrt(2.0)


_TABLE_STEPS = 1024
_SPAN = 12


@lru_cache(maxsize=16)
def _rrc_table(rolloff: float) -> np.ndarray:
    """Unit-energy root-raised-cosine pulse on ``[-SPAN, SPAN]`` symbols, ``_TABLE_STEPS`` points per symbol."""
    t = np.arange(-_SPAN * _TABLE_STEPS, _SPAN * _TABLE_STEPS + 2) / _TABLE_STEPS
    a = rolloff
    if a == 0.0:
        return np.sinc(t)
    den = np.pi * t * (1.0 - (4.0 * a * t) ** 2)
    singular = np.isclose(den, 0.0, atol=1e-9)
    h = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / np.where(singular, 1.0, den)
    h[singular] = a / math.sqrt(2) * ((1 + 2 / np.pi) * math.sin(np.pi / (4 * a)) + (1 - 2 / np.pi) * math.cos(np.pi / (4 * a)))
    h[_SPAN * _TABLE_STEPS] = 1.0 - a + 4.0 * a / np.pi
    return h


@njit(cache=True, nogil=True)
def _shape_kernel(symbols: np.ndarray, first: int, repeat: bool, num: int, den: int, phase: int, count: int, half: int, table: np.ndarray, out: np.ndarray) -> None:
    """Add ``sum_m a[m] p(x - m)`` at ``x = (phase + i*num)/den - half/2`` symbols, with exact integer sample phase."""
    n = symbols.size
    for i in range(count):
        pos = 2 * (phase + i * num) - half * den  # in units of 1/(2 den) symbol
        whole = pos // (2 * den)
        frac = (pos - whole * 2 * den) / (2 * den)
        acc = 0.0 + 0.0j
        for j in range(-_SPAN + 1, _SPAN + 1):
            m = whole + j - first
            if repeat:
                m %= n
            elif m < 0 or m >= n:
                continue
            u = (frac - j + _SPAN) * _TABLE_STEPS
            k = int(u)
            acc += symbols[m] * (table[k] + (u - k) * (table[k + 1] - table[k]))
        out[i] += acc


def _shape(symbols: np.ndarray, first: int, repeat: bool, num: int, den: int, start: int, count: int, half: int, table: np.ndarray, out: np.ndarray) -> None:
    """Shape from absolute sample ``start``; ``start * num`` can exceed 64 bits, so it is reduced before the kernel."""
    whole, phase = divmod(int(start) * num, den)
    _shape_kernel(symbols, first - whole, repeat, num, den, phase, count, half, table, out)


def _tone_cycles(step: Fraction, start: int, count: int) -> np.ndarray:
    """Phase ``step * n`` modulo one cycle at samples ``n = start ...``, exact for any start (numerator over ``step.denominator``)."""
    num, den = step.numerator % step.denominator, step.denominator
    return (int(start) * num % den + np.arange(int(count), dtype=np.int64) * num) % den


@dataclass(frozen=True)
class PSKStreamSource:
    """Root-raised-cosine linear modulation as a random-access ``WaveformSource`` at any sample rate.

    Symbol ``m`` peaks at ``m / symbol_rate_hz`` on the transmitter clock. ``offset_q`` delays the Q rail by half a symbol
    (OQPSK). With ``repeat`` the block is transmitted for ever, in both time directions; otherwise the signal is zero
    outside it. Unit-power symbols give unit average power. The pulse is truncated at +/-12 symbols.
    """

    symbols: np.ndarray
    symbol_rate_hz: float
    sample_rate_hz: float
    rolloff: float
    offset_q: bool = False
    repeat: bool = True
    _ratio: Fraction = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the pulse and freeze the exact symbols-per-sample ratio."""
        if not 0.0 <= self.rolloff <= 1.0:
            raise ValueError("rolloff must be in [0, 1]")
        if self.sample_rate_hz < self.symbol_rate_hz * (1.0 + self.rolloff):
            raise ValueError("sample_rate_hz is below the occupied bandwidth and would alias")
        ratio = Fraction(float(self.symbol_rate_hz)).limit_denominator(1000) / Fraction(float(self.sample_rate_hz)).limit_denominator(1000)
        object.__setattr__(self, "_ratio", ratio)
        object.__setattr__(self, "symbols", np.ascontiguousarray(self.symbols, dtype=np.complex128))

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        out = np.zeros(int(count), dtype=np.complex128)
        num, den = self._ratio.numerator, self._ratio.denominator
        table = _rrc_table(float(self.rolloff))
        if self.offset_q:
            _shape(self.symbols.real.astype(np.complex128), 0, self.repeat, num, den, int(start), out.size, 0, table, out)
            _shape(1j * self.symbols.imag, 0, self.repeat, num, den, int(start), out.size, 1, table, out)
        else:
            _shape(self.symbols, 0, self.repeat, num, den, int(start), out.size, 0, table, out)
        return out.astype(np.complex64)


@njit(cache=True, nogil=True)
def _cubic(y: np.ndarray, pos: np.ndarray) -> np.ndarray:
    out = np.zeros(pos.size, dtype=np.complex128)
    for i in range(pos.size):
        k = int(np.floor(pos[i]))
        if k < 1 or k + 2 >= y.size:
            continue
        u = pos[i] - k
        a, b, c, d = y[k - 1], y[k], y[k + 1], y[k + 2]
        out[i] = b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))
    return out


def _blockwise(line: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Unwrapped phase of a coherent line averaged over overlapping blocks, with block-centre sample positions."""
    hop = max(block // 2, 1)
    csum = np.concatenate([[0.0], np.cumsum(line)])
    lo = np.arange(0, max(line.size - block, 0) + 1, hop)
    hi = np.minimum(lo + block, line.size)
    return 0.5 * (lo + hi - 1), np.unwrap(np.angle(csum[hi] - csum[lo]))


def carrier_offset(x: np.ndarray, sample_rate_hz: float, *, band_hz: float, max_cfo_hz: float, power: int, lines_hz: tuple[float, ...] = (0.0,)) -> float:
    """Carrier offset from the discrete lines of ``x ** power``, expected at ``lines_hz`` for a centred signal.

    The signal occupies ``+/-band_hz`` and is interpolated first, so that the power does not alias onto the lines. Several
    lines are found jointly, as the shift that puts energy on all of them, and then measured one by one.
    """
    n = x.size
    up = max(1, math.ceil(2.0 * power * (band_hz + max_cfo_hz) / sample_rate_hz))
    spec = scipy.fft.fft(x) * (np.abs(scipy.fft.fftfreq(n, 1.0 / sample_rate_hz)) < band_hz + max_cfo_hz)
    mag = np.abs(scipy.fft.fft(scipy.fft.ifft(_pad_spectrum(spec, up)) ** power))
    bin_hz = sample_rate_hz / n
    shift = np.arange(-math.ceil(power * max_cfo_hz / bin_hz), math.ceil(power * max_cfo_hz / bin_hz) + 1)
    near = np.maximum(mag, np.maximum(np.roll(mag, 1), np.roll(mag, -1)))
    best = int(shift[np.argmax(np.min([near[(shift + round(c / bin_hz)) % mag.size] for c in lines_hz], axis=0))])
    total = 0.0
    for c in lines_hz:
        around = best + round(c / bin_hz) + np.arange(-2, 3)
        k = int(around[np.argmax(mag[around % mag.size])])
        a, b, d = (mag[(k + j) % mag.size] for j in (-1, 0, 1))
        total += (k + 0.5 * (a - d) / (a - 2.0 * b + d + 1e-300)) * bin_hz - c
    return total / (power * len(lines_hz))


def receive_psk(
    iq: np.ndarray, sample_rate_hz: float, symbol_rate_hz: float, *, bits_per_symbol: int, rolloff: float, offset_q: bool = False, max_cfo_hz: float = 0.0, block_symbols: int = 256
) -> np.ndarray:
    """Matched filter, open-loop timing and carrier recovery; returns one complex value per symbol (unit mean power).

    Carrier frequency comes from the spectral line of the 2nd (BPSK, OQPSK) or 4th power (QPSK), searched within
    ``max_cfo_hz``; timing from the symbol-rate line of the squared envelope (OQPSK: from the pair of lines of the
    squared signal). Both are tracked over ``block_symbols`` so clock drift and Doppler rate are followed. The result has
    the usual unresolved rotation of ``2 pi / M``.
    """
    fs, rs = float(sample_rate_hz), float(symbol_rate_hz)
    x = np.asarray(iq, dtype=np.complex128)
    if x.size < 4 * block_symbols * fs / rs:
        raise ValueError("capture too short for block_symbols")
    n = x.size
    f = scipy.fft.fftfreq(n, 1.0 / fs)
    edge = 0.5 * rs * (1.0 + rolloff)
    up = max(1, math.ceil(8.0 * rs / fs))
    t = np.arange(n) / fs
    power = 2 if bits_per_symbol == 1 or offset_q else 4
    if max_cfo_hz > 0.0:
        lines = (rs, -rs) if offset_q else (0.0,)  # OQPSK squares to a pair of lines at +/- the symbol rate
        x = x * np.exp(-2j * np.pi * carrier_offset(x, fs, band_hz=edge, max_cfo_hz=max_cfo_hz, power=power, lines_hz=lines) * t)
    af = np.abs(f)
    ramp = np.clip((af - 0.5 * rs * (1.0 - rolloff)) / max(rolloff * rs, 1e-12), 0.0, 1.0)
    y = scipy.fft.ifft(_pad_spectrum(scipy.fft.fft(x) * np.cos(0.5 * np.pi * ramp) * (af < edge), up))
    sps = fs * up / rs
    block = round(block_symbols * sps)
    rot = np.exp(-2j * np.pi * np.arange(y.size) / sps)
    if offset_q:
        sq = y**2
        centre, upper = _blockwise(sq * rot, block)
        _, lower = _blockwise(sq * np.conj(rot), block)
        tau_cycles = -(upper - lower) / (4.0 * np.pi)  # I^2 - Q^2 peaks when the I rail is at its symbol instant
        phase = 0.25 * (upper + lower)
    else:
        centre, line = _blockwise(np.abs(y) ** 2 * rot, block)
        tau_cycles = -line / (2.0 * np.pi)
    shift = math.floor(tau_cycles[0])
    m = np.arange(1, int(y.size / sps) - 1)
    pos = m * sps
    for _ in range(2):
        pos = (m + np.interp(pos, centre, tau_cycles - shift)) * sps
    keep = pos < y.size - 3 - 0.5 * sps
    pos = pos[keep]
    if offset_q:
        ph = np.interp(pos, centre, phase)
        ph_q = np.interp(pos + 0.5 * sps, centre, phase)
        s = (_cubic(y, pos) * np.exp(-1j * ph)).real + 1j * (_cubic(y, pos + 0.5 * sps) * np.exp(-1j * ph_q)).imag
    else:
        s = _cubic(y, pos)
        v = s**power
        c2, ph = _blockwise(v, min(block_symbols, v.size))
        s = s * np.exp(-1j * (np.interp(np.arange(s.size), c2, ph) - (np.pi if power == 4 else 0.0)) / power)  # noqa: PLR2004
    return s / math.sqrt(float(np.mean(np.abs(s) ** 2)))


def _pad_spectrum(spec: np.ndarray, up: int) -> np.ndarray:
    """Zero-pad a spectrum for band-limited interpolation by ``up``."""
    if up == 1:
        return spec
    n = spec.size
    out = np.zeros(n * up, dtype=np.complex128)
    pos = (n + 1) // 2
    out[:pos], out[-(n - pos) :] = spec[:pos], spec[pos:]
    return out * up


# --------------------------------------------------------------------------- concatenated-code receiver
@dataclass(frozen=True)
class DecodedFrames:
    """Frames recovered by :func:`decode_concatenated`: data ``(n, bytes)`` and corrected symbols ``(n, interleave)``."""

    frames: np.ndarray
    corrected: np.ndarray

    @property
    def good(self) -> np.ndarray:
        """Frames whose every codeword decoded."""
        return self.frames[np.all(self.corrected >= 0, axis=1)]


def encode_concatenated(
    frames: np.ndarray, *, bits_per_symbol: int, interleave: int, rate: str | None = "1/2", invert_g2: bool | None = None, nrzm: bool = False, randomize: bool = True, e: int = 16, dual_basis: bool = True
) -> np.ndarray:
    """Reed-Solomon, randomiser, sync marker, NRZ-M and convolutional coding of ``(frames, bytes)``; PSK symbols.

    The result may be transmitted cyclically: the convolutional encoder starts in its final state, and the block is
    repeated as often as needed to close the differential encoder, the puncture pattern and the symbol mapping.
    """
    bits = attach_sync(rs_encode(frames, interleave=interleave, e=e, dual_basis=dual_basis), randomize=randomize)
    if nrzm:
        if bits.sum() % 2:
            bits = np.tile(bits, 2)
        bits = nrzm_encode(bits)
    if rate is not None:
        bits = np.tile(bits, math.lcm(bits.size, len(PUNCTURE_PATTERNS[rate][0])) // bits.size)
        bits = conv_encode(bits, rate=rate, invert_g2=invert_g2, state=cyclic_state(bits))
    return psk_map(np.tile(bits, 1 + bits.size % bits_per_symbol), bits_per_symbol)


def _soft_stream(symbols: np.ndarray, bits_per_symbol: int, rotation: int) -> np.ndarray:
    s = symbols * (1j**-rotation)
    return s.real if bits_per_symbol == 1 else np.stack([s.real, s.imag], axis=1).ravel()


def decode_concatenated(
    symbols: np.ndarray, *, bits_per_symbol: int, block_bytes: int, interleave: int, rate: str | None = "1/2", invert_g2: bool | None = None, nrzm: bool = False, randomized: bool = True, e: int = 16, dual_basis: bool = True
) -> DecodedFrames:
    """Viterbi (skipped for ``rate=None``), frame sync, de-randomise and Reed-Solomon decode a symbol stream.

    Tries the QPSK 90-degree ambiguity and every puncture alignment on a short prefix, keeping the hypothesis whose
    re-encoded decisions agree best with the received signs. 180-degree ambiguity is resolved by the sync marker.
    ``block_bytes`` is the codeblock length after the sync marker.
    """
    best_score, stream = -math.inf, np.empty(0)
    period = 1 if rate is None else sum(p.count("1") for p in PUNCTURE_PATTERNS[rate])
    for rotation in range(bits_per_symbol):
        soft = _soft_stream(np.asarray(symbols), bits_per_symbol, rotation)
        for offset in range(period):
            if rate is None:
                trial = (soft < 0).astype(np.uint8)
                score = float(len(find_sync(nrzm_decode(trial) if nrzm else trial, 32 + 8 * block_bytes)))
            else:
                probe = soft[offset : offset + 6000 // period * period]
                hard = 1.0 - 2.0 * conv_encode(viterbi_decode(probe, rate=rate, invert_g2=invert_g2), rate=rate, invert_g2=invert_g2)
                probe = probe[: hard.size]
                score = float(np.mean(probe[200:-200] * hard[200:-200]))
            if score > best_score:
                best_score, stream = score, soft[offset:]
    bits = (stream < 0).astype(np.uint8) if rate is None else viterbi_decode(stream[: stream.size // period * period], rate=rate, invert_g2=invert_g2)
    if nrzm:
        bits = nrzm_decode(bits)
    size = 8 * block_bytes
    hits = find_sync(bits, 32 + size)
    if not hits:
        return DecodedFrames(np.empty((0, block_bytes - 2 * e * interleave), dtype=np.uint8), np.empty((0, interleave), dtype=np.int64))
    rows = np.stack([bits[h + 32 : h + 32 + size] ^ inv for h, inv in hits])
    if randomized:
        rows = rows ^ randomizer_sequence(size)
    return DecodedFrames(*rs_decode(np.packbits(rows, axis=1), interleave=interleave, e=e, dual_basis=dual_basis))
