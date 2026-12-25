"""Channel-coding and framing blocks shared by the digital broadcast modulators.

Bits are ``uint8`` 0/1 arrays, bytes are sent MSB first, and soft values are log-likelihood ratios that are positive for
bit 0 (an erasure is exactly 0).
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy.sparse import csr_array

from torchsig.sessions.clock import derive_seed

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "DVB_POLYS",
    "DVB_PUNCTURE",
    "FramedSource",
    "bch_parity",
    "channel_interpolator",
    "convolutional_encode",
    "crc16_ccitt",
    "deconvolve_interleave",
    "depuncture",
    "forney_interleave",
    "gray_qam",
    "guard_timing",
    "lfsr_sequence",
    "mer_db",
    "puncture",
    "qam_llr",
    "random_ts_packets",
    "rs_decode",
    "rs_encode",
    "scattered_channel",
    "viterbi_decode",
]

TS_PACKET_BYTES = 188
TS_SYNC_BYTE = 0x47
DVB_POLYS = (0o171, 0o133)  # EN 300 744 4.3.3, STD-B31 3.8
DVB_PUNCTURE = {  # rows are successive (X, Y) pairs; same order as the code-rate signalling of both standards
    "1/2": ((1, 1),),
    "2/3": ((1, 1), (0, 1)),
    "3/4": ((1, 1), (0, 1), (1, 0)),
    "5/6": ((1, 1), (0, 1), (1, 0), (0, 1), (1, 0)),
    "7/8": ((1, 1), (0, 1), (0, 1), (0, 1), (1, 0), (0, 1), (1, 0)),
}
_GF_POLY = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1, common to EN 300 744, A/53, STD-B31 and EN 300 401
_GF_ORDER = 255
_MAX_VITERBI_STATES = 64


class FramedSource:
    """Continuous ``WaveformSource`` made of equal-length frames that are rendered on demand.

    Subclasses set ``sample_rate_hz`` and ``frame_len`` and implement :meth:`_render`, which must depend only on the
    frame index and the configuration/seed. Indices below zero read as zeros. Only the last few frames are kept.
    """

    sample_rate_hz: float
    frame_len: int
    _CACHE_FRAMES = 3

    def _render(self, frame_index: int) -> np.ndarray:
        raise NotImplementedError

    def frame(self, frame_index: int) -> np.ndarray:
        """Return complex64 IQ of one whole frame."""
        cache: OrderedDict[int, np.ndarray] = self.__dict__.setdefault("_frames", OrderedDict())
        if frame_index in cache:
            cache.move_to_end(frame_index)
            return cache[frame_index]
        iq = self._render(frame_index).astype(np.complex64)
        if iq.shape != (self.frame_len,):
            raise RuntimeError(f"frame has {iq.shape} samples, expected {self.frame_len}")
        cache[frame_index] = iq
        while len(cache) > self._CACHE_FRAMES:
            cache.popitem(last=False)
        return iq

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples starting at absolute index ``start``."""
        start, count = int(start), int(count)
        out = np.zeros(count, dtype=np.complex64)
        pos = max(start, 0)
        while pos < start + count:
            k, offset = divmod(pos, self.frame_len)
            n = min(self.frame_len - offset, start + count - pos)
            out[pos - start : pos - start + n] = self.frame(k)[offset : offset + n]
            pos += n
        return out


def random_ts_packets(seed: int, block_index: int, count: int, *, pid: int = 0x100) -> np.ndarray:
    """``(count, 188)`` MPEG-2 transport packets (ISO/IEC 13818-1 header, random payload) for payload block ``block_index``."""
    rng = np.random.default_rng(derive_seed(seed, "broadcast_ts", "payload", block_index))
    ts = rng.integers(0, 256, (count, TS_PACKET_BYTES), dtype=np.uint8)
    ts[:, 0] = TS_SYNC_BYTE
    ts[:, 1] = pid >> 8
    ts[:, 2] = pid & 0xFF
    ts[:, 3] = 0x10 | ((block_index * count + np.arange(count)) & 0x0F)  # payload only, continuity counter
    return ts


def lfsr_sequence(taps: Sequence[int], initial: Sequence[int], count: int) -> np.ndarray:
    """Binary recursion ``s[n] = XOR s[n - t]`` for ``t`` in ``taps``; the output starts with ``initial`` (oldest first).

    A generator drawn with its output at the last delay stage gives this sequence directly; one whose output is the
    feedback node gives it from index ``len(initial)`` on.
    """
    m = len(initial)
    if max(taps) != m:
        raise ValueError("the longest tap must equal the register length")
    s = np.zeros(max(count, m), dtype=np.uint8)
    s[:m] = initial
    for n in range(m, s.size):
        s[n] = np.bitwise_xor.reduce(s[n - np.asarray(taps)])
    return s[:count]


def crc16_ccitt(data: np.ndarray, *, init: int = 0xFFFF, xor_out: int = 0xFFFF) -> int:
    """CRC with ``x^16 + x^12 + x^5 + 1``, MSB first (EN 300 401 annex E uses all-ones preset and complemented output)."""
    reg = init
    for byte in np.asarray(data, dtype=np.uint8).tolist():
        reg ^= byte << 8
        for _ in range(8):
            reg = ((reg << 1) ^ 0x1021 if reg & 0x8000 else reg << 1) & 0xFFFF
    return reg ^ xor_out


def bch_parity(bits: np.ndarray, generator: int) -> np.ndarray:
    """Systematic cyclic-code parity: remainder of ``bits(x) * x^deg(g)`` divided by ``generator`` (binary integer), MSB first."""
    degree = generator.bit_length() - 1
    value = int("".join(map(str, np.asarray(bits, dtype=np.uint8).tolist())), 2) << degree
    while value.bit_length() > degree:
        value ^= generator << (value.bit_length() - degree - 1)
    return np.array([(value >> i) & 1 for i in range(degree - 1, -1, -1)], dtype=np.uint8)


# --- Reed-Solomon over GF(256), generator roots alpha^0 ... alpha^(n-k-1), alpha = 2 -----------------------------------


def _gf_tables() -> tuple[np.ndarray, np.ndarray]:
    exp = np.zeros(512, dtype=np.int64)
    x = 1
    for i in range(_GF_ORDER):
        exp[i] = x
        x = (x << 1) ^ (_GF_POLY if x & 0x80 else 0)
    exp[_GF_ORDER:] = exp[np.arange(_GF_ORDER, 512) % _GF_ORDER]
    log = np.zeros(256, dtype=np.int64)
    log[exp[:_GF_ORDER]] = np.arange(_GF_ORDER)
    return exp, log


_EXP, _LOG = _gf_tables()


@lru_cache(maxsize=8)
def _rs_generator_log(parity: int) -> np.ndarray:
    g = [1]
    for i in range(parity):  # multiply by (x + alpha^i), highest power first
        root = int(_EXP[i])
        shifted = [0, *(int(_EXP[_LOG[c] + _LOG[root]]) if c else 0 for c in g)]
        g = [a ^ b for a, b in zip([*g, 0], shifted, strict=True)]
    return _LOG[np.array(g[1:])]  # monic; no coefficient of these generators is zero


@njit(cache=True)
def _rs_parity(msg: np.ndarray, gen_log: np.ndarray, exp: np.ndarray, log: np.ndarray, out: np.ndarray) -> None:
    p = gen_log.size
    for b in range(msg.shape[0]):
        reg = np.zeros(p, dtype=np.uint8)
        for i in range(msg.shape[1]):
            fb = msg[b, i] ^ reg[0]
            for j in range(p - 1):
                reg[j] = reg[j + 1]
            reg[p - 1] = 0
            if fb:
                lf = log[fb]
                for j in range(p):
                    reg[j] ^= exp[lf + gen_log[j]]
        out[b] = reg


def rs_encode(messages: np.ndarray, parity: int) -> np.ndarray:
    """Append ``parity`` Reed-Solomon bytes to each row of ``(B, k)`` messages (shortened code, zeros implied in front)."""
    msg = np.ascontiguousarray(messages, dtype=np.uint8)
    if msg.shape[1] + parity > _GF_ORDER:
        raise ValueError("Reed-Solomon codeword longer than 255 bytes")
    out = np.empty((msg.shape[0], parity), dtype=np.uint8)
    _rs_parity(msg, _rs_generator_log(parity), _EXP, _LOG, out)
    return np.concatenate([msg, out], axis=1)


@njit(cache=True)
def _rs_correct(cw: np.ndarray, parity: int, exp: np.ndarray, log: np.ndarray, errors: np.ndarray) -> None:  # Berlekamp-Massey, Chien, Forney
    n = cw.shape[1]
    for b in range(cw.shape[0]):
        syn = np.zeros(parity, dtype=np.int64)
        for i in range(parity):
            s = 0
            for j in range(n):
                s = (exp[log[s] + i] if s else 0) ^ cw[b, j]
            syn[i] = s
        if not syn.any():
            continue
        lam = np.zeros(parity + 2, dtype=np.int64)
        prev = np.zeros(parity + 2, dtype=np.int64)
        lam[0] = prev[0] = 1
        length, m, last = 0, 1, 1
        for r in range(parity):
            d = syn[r]
            for i in range(1, length + 1):
                if lam[i] and syn[r - i]:
                    d ^= exp[log[lam[i]] + log[syn[r - i]]]
            if d == 0:
                m += 1
                continue
            tmp = lam.copy()
            scale = (log[d] - log[last]) % 255
            for i in range(parity + 2 - m):
                if prev[i]:
                    lam[i + m] ^= exp[log[prev[i]] + scale]
            if 2 * length <= r:
                length, prev, last, m = r + 1 - length, tmp, d, 1
            else:
                m += 1
        omega = np.zeros(parity, dtype=np.int64)
        for i in range(parity):
            for j in range(min(i, length) + 1):
                if lam[j] and syn[i - j]:
                    omega[i] ^= exp[log[lam[j]] + log[syn[i - j]]]
        found = 0
        fixed = cw[b].copy()
        for j in range(n):
            inv = (255 - (n - 1 - j)) % 255  # log of X^-1 for the error locator X = alpha^(n-1-j)
            v = w = dv = 0
            for i in range(length + 1):
                if lam[i]:
                    term = exp[(log[lam[i]] + i * inv) % 255]
                    v ^= term
                    if i & 1:
                        dv ^= term
            if v:
                continue
            for i in range(parity):
                if omega[i]:
                    w ^= exp[(log[omega[i]] + i * inv) % 255]
            if dv == 0:
                break
            found += 1
            if w:  # e = X * Omega(X^-1) / Lambda'(X^-1); dv = Lambda'(X^-1) * X^-1, so the X factors cancel (first root alpha^0)
                fixed[j] ^= exp[(log[w] - log[dv]) % 255]
        if found == length and 2 * length <= parity:
            errors[b] = length
            cw[b] = fixed
        else:
            errors[b] = -1


def rs_decode(codewords: np.ndarray, parity: int) -> tuple[np.ndarray, np.ndarray]:
    """Correct ``(B, n)`` codewords; returns ``(messages (B, n - parity), corrected_bytes (B,))`` with -1 where decoding failed."""
    cw = np.array(codewords, dtype=np.uint8, order="C")
    errors = np.zeros(cw.shape[0], dtype=np.int64)
    _rs_correct(cw, parity, _EXP, _LOG, errors)
    return cw[:, :-parity], errors


# --- Byte interleaving -----------------------------------------------------------------------------------------------


def forney_interleave(data: np.ndarray, branches: int, depth: int, *, history: int) -> np.ndarray:
    """Convolutional interleaver: symbol ``i`` is delayed by ``(i mod branches) * depth`` commutator turns.

    ``data[0]`` must fall on branch 0 and its first ``history`` symbols are only the interleaver memory: the output starts
    with the symbol that leaves the interleaver at input index ``history``.
    """
    n = np.arange(history, len(data))
    src = n - (n % branches) * depth * branches
    if src.min(initial=0) < 0:
        raise ValueError(f"interleaver needs at least {(branches - 1) * depth * branches} symbols of history")
    return data[src]


def deconvolve_interleave(data: np.ndarray, branches: int, depth: int) -> np.ndarray:
    """Undo :func:`forney_interleave`; ``data[0]`` must fall on branch 0. The result starts at the first complete symbol.

    Output index ``i`` is transmitter input index ``i`` counted from the symbol that entered at ``data[0]``, and the last
    ``(branches - 1) * depth * branches`` symbols, still inside the transmit interleaver, are dropped.
    """
    n = np.arange(len(data) - (branches - 1) * depth * branches)
    return data[n + (n % branches) * depth * branches]


# --- Convolutional codes ---------------------------------------------------------------------------------------------


def convolutional_encode(bits: np.ndarray, polys: Sequence[int], *, constraint: int = 7, memory: np.ndarray | None = None) -> np.ndarray:
    """Feed-forward rate ``1/len(polys)`` encoder returning ``(len(bits), len(polys))`` bits.

    The most significant bit of each generator taps the current input. ``memory`` holds the ``constraint - 1`` preceding
    input bits, oldest first (default zeros).
    """
    bits = np.asarray(bits, dtype=np.uint8)
    past = np.zeros(constraint - 1, dtype=np.uint8) if memory is None else np.asarray(memory, dtype=np.uint8)
    if past.size != constraint - 1:
        raise ValueError("memory must hold constraint - 1 bits")
    x = np.concatenate([past, bits])
    out = np.zeros((bits.size, len(polys)), dtype=np.uint8)
    for j, g in enumerate(polys):
        for delay in range(constraint):
            if (g >> (constraint - 1 - delay)) & 1:
                out[:, j] ^= x[constraint - 1 - delay : x.size - delay]
    return out


def puncture(coded: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Keep the bits of ``(N, n)`` coded output where the repeating ``(P, n)`` pattern is 1, in transmission order."""
    keep = np.resize(np.asarray(pattern, dtype=bool), coded.shape)
    return coded[keep]


def depuncture(soft: np.ndarray, pattern: np.ndarray, steps: int) -> np.ndarray:
    """Spread received soft bits back to ``(steps, n)`` with zeros (erasures) at punctured positions."""
    keep = np.resize(np.asarray(pattern, dtype=bool), (steps, np.shape(pattern)[1]))
    out = np.zeros(keep.shape, dtype=np.float32)
    out[keep] = soft
    return out


@njit(cache=True)
def _viterbi(llr: np.ndarray, out_word: np.ndarray, m: int, start: int, end: int, bits: np.ndarray) -> int:
    steps, n_out = llr.shape
    n_state = 1 << m
    metric = np.zeros(n_state, dtype=np.float32)
    if start >= 0:
        metric[:] = -1e9
        metric[start] = 0.0
    new = np.empty(n_state, dtype=np.float32)
    decisions = np.zeros(steps, dtype=np.uint64)
    branch = np.empty(1 << n_out, dtype=np.float32)
    for t in range(steps):
        for w in range(1 << n_out):
            acc = np.float32(0.0)
            for j in range(n_out):
                acc += -llr[t, j] if (w >> (n_out - 1 - j)) & 1 else llr[t, j]
            branch[w] = acc
        word = np.uint64(0)
        best = np.float32(-1e30)
        for ns in range(n_state):
            s0 = (ns << 1) & (n_state - 1)
            b = ns >> (m - 1)
            a0 = metric[s0] + branch[out_word[b, s0]]
            a1 = metric[s0 | 1] + branch[out_word[b, s0 | 1]]
            if a1 > a0:
                word |= np.uint64(1) << np.uint64(ns)
                a0 = a1
            new[ns] = a0
            best = max(best, a0)
        decisions[t] = word
        for s in range(n_state):
            metric[s] = new[s] - best
    s = end if end >= 0 else int(np.argmax(metric))
    for t in range(steps - 1, -1, -1):
        bits[t] = s >> (m - 1)
        s = ((s << 1) & (n_state - 1)) | int((decisions[t] >> np.uint64(s)) & np.uint64(1))
    return s


def viterbi_decode(llr: np.ndarray, polys: Sequence[int], *, constraint: int = 7, start_state: int | None = None, end_state: int | None = None) -> np.ndarray:
    """Maximum-likelihood sequence decoding of ``(N, n)`` soft values for :func:`convolutional_encode`."""
    m = constraint - 1
    if (1 << m) > _MAX_VITERBI_STATES:
        raise ValueError("constraint length above 7 is not supported")
    reg = np.arange(2 << m).reshape(2, 1 << m)
    out_word = np.zeros((2, 1 << m), dtype=np.int64)
    for g in polys:
        out_word = (out_word << 1) | (np.bitwise_count(reg & g) & 1)
    soft = np.ascontiguousarray(llr, dtype=np.float32)
    bits = np.empty(soft.shape[0], dtype=np.uint8)
    _viterbi(soft, out_word, m, -1 if start_state is None else start_state, -1 if end_state is None else end_state, bits)
    return bits


# --- Constellations ----------------------------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _gray_pam(bits: int) -> np.ndarray:
    """Amplitude of each ``bits``-bit word: reflected Gray code from ``+(L-1)`` (all zeros) down to ``-(L-1)``."""
    i = np.arange(1 << bits)
    table = np.empty(i.size)
    table[i ^ (i >> 1)] = i.size - 1 - 2 * i
    return table


def gray_qam(bits: np.ndarray, bits_per_cell: int) -> np.ndarray:
    """Unit-energy Gray QAM of EN 300 744 fig. 9a / STD-B31: even-numbered bits set I, odd-numbered bits set Q, 0 is positive."""
    v = np.asarray(bits, dtype=np.int64).reshape(-1, bits_per_cell)
    half = bits_per_cell // 2
    weight = 1 << np.arange(half - 1, -1, -1)
    pam = _gray_pam(half)
    z = pam[v[:, 0::2] @ weight] + 1j * pam[v[:, 1::2] @ weight]
    return z / np.sqrt(2.0 * np.mean(pam**2))


def qam_llr(cells: np.ndarray, bits_per_cell: int, weight: np.ndarray | float = 1.0) -> np.ndarray:
    """Max-log soft bits ``(N, bits_per_cell)`` of equalised cells; ``weight`` is the per-cell SNR."""
    half = bits_per_cell // 2
    pam = _gray_pam(half)
    pam = pam / np.sqrt(2.0 * np.mean(pam**2))
    word = np.arange(1 << half)
    out = np.empty((cells.size, bits_per_cell), dtype=np.float32)
    for axis, x in enumerate((cells.real, cells.imag)):
        d2 = (x[:, None] - pam[None, :]) ** 2
        for b in range(half):
            one = ((word >> (half - 1 - b)) & 1).astype(bool)
            out[:, 2 * b + axis] = (d2[:, one].min(axis=1) - d2[:, ~one].min(axis=1)) * weight
    return out


def mer_db(cells: np.ndarray, reference: np.ndarray) -> float:
    """Modulation error ratio ``10*log10(sum|ref|^2 / sum|cells - ref|^2)``."""
    err = np.sum(np.abs(cells - reference) ** 2)
    return float(10.0 * np.log10(np.sum(np.abs(reference) ** 2) / max(err, 1e-30)))


# --- OFDM reception ------------------------------------------------------------------------------------------------------


def guard_timing(iq: np.ndarray, fft_len: int, guard_len: int) -> tuple[int, float]:
    """Start of the first whole symbol and fractional carrier offset [carrier spacings] from guard-interval correlation."""
    period = fft_len + guard_len
    product = iq[:-fft_len] * np.conj(iq[fft_len:])
    whole = (len(product) - guard_len) // period
    if whole < 1:
        raise ValueError("capture is shorter than two OFDM symbols")
    csum = np.concatenate([[0], np.cumsum(product[: whole * period + guard_len], dtype=np.complex128)])
    corr = (csum[guard_len:] - csum[:-guard_len])[: whole * period].reshape(whole, period).sum(axis=0)
    start = int(np.argmax(np.abs(corr)))
    return start, float(-np.angle(corr[start]) / (2 * np.pi))


def channel_interpolator(known: np.ndarray, points: np.ndarray, centre: float, span: float) -> csr_array:
    """Matrix ``W`` with ``H(points) = W @ H(known)`` for a channel whose delays fill ``centre +/- span/2`` [useful symbols].

    Linear minimum-mean-square interpolation over the 16 nearest pilots for a uniform delay profile and 30 dB pilot SNR; it
    stays accurate for echoes up to the guard interval, where linear interpolation fails.
    """
    taps = min(16, known.size)
    first = np.clip(np.searchsorted(known, points) - taps // 2, 0, known.size - taps)
    column = first[:, None] + np.arange(taps)
    k = known[column]
    covariance = np.sinc(span * (k[:, :, None] - k[:, None, :])) + 1e-3 * np.eye(taps)
    lag = points[:, None] - k
    weight = np.linalg.solve(covariance, np.sinc(span * lag)[..., None])[..., 0] * np.exp(-2j * np.pi * centre * lag)
    return csr_array((weight.reshape(-1), column.reshape(-1), np.arange(points.size + 1) * taps), shape=(points.size, known.size))


def scattered_channel(y: np.ndarray, first_symbol: int, pilot: np.ndarray, guard: float) -> np.ndarray:
    """Channel at every carrier from pilots on carriers ``3 * (n mod 4) + 12 p`` of symbol ``n`` (EN 300 744 4.5.3, STD-B31 3.13.1).

    ``y`` is ``(symbols, carriers)`` with common phase drift removed, ``first_symbol`` the index ``n`` of its first row and
    ``pilot`` the transmitted pilot value of every carrier. Pilots are held from the nearest symbol; delays between 0 and
    ``guard`` [useful symbols] after the start of the FFT window are interpolated.
    """
    rows, k = y.shape
    every3 = np.arange(0, k, 3)
    held = np.zeros((rows, every3.size), dtype=np.complex128)
    phase = (first_symbol + np.arange(rows)) % 4
    for r in range(rows):
        for p in range(4):
            source = next(r + d for d in (0, -1, 1, -2, 2, -3, 3) if 0 <= r + d < rows and phase[r + d] == p)
            held[r, p::4] = y[source, 3 * p :: 12] / pilot[3 * p :: 12]
    return (channel_interpolator(every3, np.arange(k), guard / 2, guard) @ held.T).T
