"""Scrambled timestamp sequence (STS) generation: AES-128 (FIPS-197) counter-mode DRBG of IEEE Std 802.15.4z, 16.2.9.

The 128-bit ``V`` is ``VUpper96 || VCounter``; the 32-bit counter (big-endian) steps by one per 128 pulses. Output bits
are taken most significant first, bit 0 giving a ``+1`` pulse and bit 1 a ``-1`` pulse.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BLOCK_PULSES", "advance_v", "aes128_encrypt", "sts_pulses"]

BLOCK_PULSES = 128
_AES_BLOCK = 16
_AES_ROUNDS = 10


def _affine(s: int) -> int:
    out = 0x63
    for r in range(5):
        out ^= ((s << r) | (s >> (8 - r))) & 0xFF
    return out


def _make_sbox() -> np.ndarray:
    exp, x = [], 1
    for _ in range(255):  # powers of the generator 3 in GF(2^8) mod x^8 + x^4 + x^3 + x + 1
        exp.append(x)
        x ^= (x << 1) ^ (0x11B if x & 0x80 else 0)
    log = {v: i for i, v in enumerate(exp)}
    return np.array([_affine(exp[-log[v] % 255] if v else 0) for v in range(256)], dtype=np.uint8)


_SBOX = _make_sbox()
# Column-major state: byte i sits in row i % 4, column i // 4; ShiftRows rotates row r left by r columns.
_SHIFT_ROWS = np.array([(i + 4 * (i % 4)) % _AES_BLOCK for i in range(_AES_BLOCK)])


def _xtime(a: np.ndarray) -> np.ndarray:
    return ((a << 1) ^ np.where(a & 0x80, 0x1B, 0)).astype(np.uint8)


def _key_schedule(key: bytes) -> np.ndarray:
    words = [np.frombuffer(key, dtype=np.uint8)[4 * i : 4 * i + 4] for i in range(4)]
    rcon = np.array([1, 0, 0, 0], dtype=np.uint8)
    for i in range(4, 4 * (_AES_ROUNDS + 1)):
        w = words[-1]
        if i % 4 == 0:
            w = _SBOX[np.roll(w, -1)] ^ rcon
            rcon = _xtime(rcon)
        words.append(words[i - 4] ^ w)
    return np.concatenate(words).reshape(_AES_ROUNDS + 1, _AES_BLOCK)


def aes128_encrypt(key: bytes, blocks: np.ndarray) -> np.ndarray:
    """Encrypt ``(N, 16)`` uint8 blocks independently (ECB) with a 16-byte key. Not constant-time: simulation only."""
    if len(key) != _AES_BLOCK:
        raise ValueError("AES-128 needs a 16-byte key")
    round_keys = _key_schedule(bytes(key))
    s = np.asarray(blocks, dtype=np.uint8) ^ round_keys[0]
    for rnd in range(1, _AES_ROUNDS + 1):
        s = _SBOX[s][:, _SHIFT_ROWS]
        if rnd < _AES_ROUNDS:
            c = s.reshape(-1, 4, 4)
            total = np.bitwise_xor.reduce(c, axis=2)[:, :, None]
            s = (c ^ total ^ _xtime(c ^ np.roll(c, -1, axis=2))).reshape(-1, _AES_BLOCK)
        s = s ^ round_keys[rnd]
    return s


def advance_v(v: bytes, blocks: int) -> bytes:
    """``V`` after ``blocks`` DRBG steps (only the 32-bit counter moves, modulo 2^32)."""
    if len(v) != _AES_BLOCK:
        raise ValueError("V must be 16 bytes")
    return v[:12] + ((int.from_bytes(v[12:], "big") + int(blocks)) % (1 << 32)).to_bytes(4, "big")


def sts_pulses(key: bytes, v: bytes, count: int) -> np.ndarray:
    """First ``count`` STS pulse polarities (int8, +1/-1) for a key and initial ``V``."""
    n_block = -(-int(count) // BLOCK_PULSES)
    blocks = np.frombuffer(b"".join(advance_v(v, i) for i in range(n_block)), dtype=np.uint8).reshape(-1, _AES_BLOCK)
    bits = np.unpackbits(aes128_encrypt(key, blocks).ravel())[: int(count)]
    return 1 - 2 * bits.astype(np.int8)
