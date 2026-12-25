"""HRP UWB channel coding: RS(63,55), convolutional codes with a soft Viterbi decoder, PHR SECDED and the 2-octet FCS.

IEEE Std 802.15.4 clauses 7.2.11 (FCS), 16.2.7 (PHR) and 16.3.3 (RS, convolutional). Bits are uint8 arrays in
transmission order; octets are sent LSB first. :func:`conv_encode` and :func:`viterbi_decode` take any rate-1/2 code.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = [
    "K3_POLYS",
    "K7_POLYS",
    "bits_to_bytes",
    "bytes_to_bits",
    "conv_encode",
    "fcs16",
    "llr_to_metrics",
    "rs_decode",
    "rs_encode",
    "rs_encoded_bits",
    "secded_correct",
    "secded_parity",
    "viterbi_decode",
]

K3_POLYS = (0b010, 0b101)  # (g0, g1), MSB = current input bit
K7_POLYS = (0o133, 0o171)

_INFO_BITS, _PARITY_SYMS, _SYM_BITS = 330, 8, 6
_N = 63
_PHR_INFO = 13


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Octets to bits, LSB of each octet first."""
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8), bitorder="little")


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Inverse of :func:`bytes_to_bits`; the length must be a multiple of 8."""
    if len(bits) % 8:
        raise ValueError("bit count must be a multiple of 8")
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes()


def fcs16(data: bytes) -> bytes:
    """2-octet FCS ``x^16 + x^12 + x^5 + 1``, zero initial state, ready to append (802.15.4, 7.2.11)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8408 if crc & 1 else 0)
    return crc.to_bytes(2, "little")


# ---- Reed-Solomon (63, 55) over GF(64), x^6 + x + 1, roots alpha^1 .. alpha^8 ----


def _gf_tables() -> tuple[list[int], list[int]]:
    exp, log, x = [0] * (2 * _N), [0] * (_N + 1), 1
    for i in range(_N):
        exp[i] = exp[i + _N] = x
        log[x] = i
        x <<= 1
        if x > _N:
            x ^= 0x43
    return exp, log


_EXP, _LOG = _gf_tables()


def _mul(a: int, b: int) -> int:
    return _EXP[_LOG[a] + _LOG[b]] if a and b else 0


def _poly_eval(coeffs: list[int], x: int) -> int:
    """Horner evaluation, highest degree first."""
    acc = 0
    for c in coeffs:
        acc = _mul(acc, x) ^ c
    return acc


def _generator() -> list[int]:
    g = [1]
    for k in range(1, _PARITY_SYMS + 1):
        g = [a ^ _mul(b, _EXP[k]) for a, b in zip([*g, 0], [0, *g], strict=True)]
    return g


_GEN = _generator()


def _to_symbols(bits: np.ndarray) -> list[int]:
    return (np.asarray(bits, dtype=np.int64).reshape(-1, _SYM_BITS) @ (1 << np.arange(_SYM_BITS))).tolist()


def _to_bits(symbols: list[int]) -> np.ndarray:
    return ((np.array(symbols, dtype=np.int64)[:, None] >> np.arange(_SYM_BITS)) & 1).astype(np.uint8).ravel()


def rs_encoded_bits(info_bits: int) -> int:
    """Coded length: 48 parity bits per started block of 330 information bits."""
    return info_bits + _PARITY_SYMS * _SYM_BITS * -(-info_bits // _INFO_BITS)


def rs_encode(bits: np.ndarray) -> np.ndarray:
    """Systematic shortened RS encoding, block by block (16.3.3.2)."""
    out = []
    for a in range(0, len(bits), _INFO_BITS):
        block = np.asarray(bits[a : a + _INFO_BITS], dtype=np.uint8)
        rem = [0] * _PARITY_SYMS
        for s in _to_symbols(np.concatenate([np.zeros(_INFO_BITS - block.size, dtype=np.uint8), block])):
            fb = s ^ rem[0]
            rem = [r ^ _mul(fb, g) for r, g in zip([*rem[1:], 0], _GEN[1:], strict=True)]
        out += [block, _to_bits(rem)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.uint8)


def _rs_correct(word: list[int]) -> tuple[list[int], int]:
    """Berlekamp-Massey / Chien / Forney; returns the corrected word and error count, or ``-1`` when uncorrectable."""
    synd = [_poly_eval(word, _EXP[k]) for k in range(1, _PARITY_SYMS + 1)]
    if not any(synd):
        return word, 0
    lam, prev, size, shift, scale = [1], [1], 0, 1, 1  # locator polynomials, lowest degree first
    for n in range(_PARITY_SYMS):
        delta = synd[n]
        for i in range(1, min(size, len(lam) - 1) + 1):
            delta ^= _mul(lam[i], synd[n - i])
        if delta == 0:
            shift += 1
            continue
        factor = _EXP[(_LOG[delta] - _LOG[scale]) % _N]
        step = [0] * shift + [_mul(factor, c) for c in prev]
        width = max(len(lam), len(step))
        new = [(lam[i] if i < len(lam) else 0) ^ (step[i] if i < len(step) else 0) for i in range(width)]
        if 2 * size <= n:
            prev, size, scale, shift = lam, n + 1 - size, delta, 1
        else:
            shift += 1
        lam = new
    if size > _PARITY_SYMS // 2:
        return word, -1
    roots = [p for p in range(_N) if _poly_eval(lam[::-1], _EXP[(-p) % _N]) == 0]  # error at power p
    if len(roots) != size:
        return word, -1
    omega = [0] * _PARITY_SYMS
    for i, s in enumerate(synd):
        for j, c in enumerate(lam):
            if i + j < _PARITY_SYMS:
                omega[i + j] ^= _mul(s, c)
    odd = [c if i % 2 else 0 for i, c in enumerate(lam)][1:]  # formal derivative in characteristic 2
    fixed = list(word)
    for p in roots:
        xinv = _EXP[(-p) % _N]
        denom = _poly_eval(odd[::-1], xinv)
        if denom == 0:
            return word, -1
        fixed[_N - 1 - p] ^= _EXP[(_LOG[_poly_eval(omega[::-1], xinv)] - _LOG[denom]) % _N] if _poly_eval(omega[::-1], xinv) else 0
    return fixed, size


def rs_decode(bits: np.ndarray, info_bits: int) -> tuple[np.ndarray, int]:
    """Decode to ``info_bits`` bits. Returns ``(bits, corrected_symbols)``; the count is -1 if any block failed."""
    if len(bits) != rs_encoded_bits(info_bits):
        raise ValueError(f"expected {rs_encoded_bits(info_bits)} coded bits for {info_bits} information bits, got {len(bits)}")
    out, total, pos = [], 0, 0
    for a in range(0, info_bits, _INFO_BITS):
        n = min(_INFO_BITS, info_bits - a)
        stop = pos + n + _PARITY_SYMS * _SYM_BITS
        word, count = _rs_correct(_to_symbols(np.concatenate([np.zeros(_INFO_BITS - n, dtype=np.uint8), bits[pos:stop]])))
        out.append(_to_bits(word)[_INFO_BITS - n : _INFO_BITS])
        total = -1 if count < 0 or total < 0 else total + count
        pos = stop
    return (np.concatenate(out) if out else np.empty(0, dtype=np.uint8)), total


# ---- Convolutional codes ----


def conv_encode(bits: np.ndarray, polys: tuple[int, int], constraint: int) -> tuple[np.ndarray, np.ndarray]:
    """Rate-1/2 feed-forward encoder from the zero state; append ``constraint - 1`` zeros yourself to terminate."""
    x = np.concatenate([np.zeros(constraint - 1, dtype=np.uint8), np.asarray(bits, dtype=np.uint8)])
    outs = []
    for poly in polys:
        acc = np.zeros(len(bits), dtype=np.uint8)
        for d in range(constraint):
            if (poly >> (constraint - 1 - d)) & 1:
                acc ^= x[constraint - 1 - d : x.size - d]
        outs.append(acc)
    return outs[0], outs[1]


def llr_to_metrics(llr0: np.ndarray, llr1: np.ndarray) -> np.ndarray:
    """Branch rewards ``(N, 4)`` for independent soft bits (positive = bit 0), indexed by ``2*a0 + a1``."""
    return np.stack([llr0 + llr1, llr0 - llr1, -llr0 + llr1, -llr0 - llr1], axis=1)


@njit(cache=True)
def _viterbi(metrics: np.ndarray, out_index: np.ndarray, terminated: bool, bits: np.ndarray) -> None:
    n_state = out_index.shape[0]
    half = n_state // 2
    score = np.full(n_state, -np.inf)
    score[0] = 0.0
    choice = np.empty((metrics.shape[0], n_state), dtype=np.uint8)
    for n in range(metrics.shape[0]):
        new = np.empty(n_state)
        for state in range(n_state):  # state holds the last K-1 inputs, newest in the MSB
            u = state // half
            p0 = 2 * (state % half)
            m0 = score[p0] + metrics[n, out_index[p0, u]]
            m1 = score[p0 + 1] + metrics[n, out_index[p0 + 1, u]]
            choice[n, state] = m1 > m0
            new[state] = max(m0, m1)
        score = new
    state = 0 if terminated else int(np.argmax(score))
    for n in range(metrics.shape[0] - 1, -1, -1):
        bits[n] = state // half
        state = 2 * (state % half) + choice[n, state]


def viterbi_decode(metrics: np.ndarray, polys: tuple[int, int], constraint: int, *, terminated: bool = True) -> np.ndarray:
    """Maximum-likelihood input bits (tail included) from branch rewards ``(N, 4)`` indexed by output pair ``2*a0 + a1``.

    Taking pair rewards rather than bit LLRs lets BPM-BPSK symbols, whose two coded bits are not independent, be decoded
    without loss.
    """
    regs = (np.arange(2)[None, :] << (constraint - 1)) | np.arange(1 << (constraint - 1))[:, None]
    parity = [np.bitwise_count(regs & p) & 1 for p in polys]
    bits = np.empty(len(metrics), dtype=np.uint8)
    _viterbi(np.asarray(metrics, dtype=np.float64), (2 * parity[0] + parity[1]).astype(np.int64), terminated, bits)
    return bits


# ---- PHR single-error-correct, double-error-detect code ----

# Information bits (transmission order) covered by check bits 15, 16, 17 and 18; bit 14 = b11 ^ b12, bit 13 = overall parity.
_CHECKS = {14: (11, 12), 15: (4, 5, 6, 7, 8, 9, 10), 16: (1, 2, 3, 7, 8, 9, 10), 17: (0, 2, 3, 5, 6, 9, 10, 12), 18: (0, 1, 3, 4, 6, 8, 10, 11)}


def secded_parity(info: np.ndarray) -> np.ndarray:
    """Six check bits (transmission positions 13-18) of the 13 PHR information bits (16.2.7)."""
    info = np.asarray(info, dtype=np.uint8)
    if info.shape != (_PHR_INFO,):
        raise ValueError("the PHR has 13 information bits")
    checks = [int(info[list(idx)].sum()) & 1 for idx in _CHECKS.values()]
    return np.array([(int(info.sum()) + sum(checks)) & 1, *checks], dtype=np.uint8)


def _syndrome(word: np.ndarray) -> tuple[int, ...]:
    return tuple((secded_parity(word[:_PHR_INFO]) ^ word[_PHR_INFO:]).tolist())


_SINGLE_ERRORS = {_syndrome(row): i for i, row in enumerate(np.eye(19, dtype=np.uint8))}


def secded_correct(word: np.ndarray) -> tuple[np.ndarray, bool]:
    """Correct one bit error in the 19-bit PHR; ``False`` flags a detected uncorrectable word."""
    word = np.array(word, dtype=np.uint8)
    syndrome = _syndrome(word)
    if any(syndrome):
        if syndrome not in _SINGLE_ERRORS:
            return word, False
        word[_SINGLE_ERRORS[syndrome]] ^= 1
    return word, True
