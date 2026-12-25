"""Spreading, scrambling and synchronisation codes.

Binary codes are ``uint8`` arrays of 0/1; :func:`bipolar` maps ``0 -> +1`` and ``1 -> -1`` so that XOR becomes
multiplication. An LFSR is described by the exponents of its characteristic polynomial, e.g. ``(5, 2, 0)`` for
``x^5 + x^2 + 1``, which generates ``a[t+5] = a[t+2] ^ a[t]``.

Sources: Sarwate & Pursley, "Crosscorrelation properties of pseudorandom and related sequences", Proc. IEEE 68(5), 1980
(m-sequences, preferred pairs, Gold and Kasami sets); Golay 1961 (complementary pairs); Chu 1972 (polyphase codes);
3GPP TS 25.213 section 4.3.1.1 (OVSF tree); Rushanan 2007 and IS-GPS-800 section 3.2.2.1.1 (Weil and L1C codes).
"""

from __future__ import annotations

from math import gcd

import numpy as np
from numba import njit

__all__ = [
    "BARKER_CODES",
    "PREFERRED_PAIRS",
    "PRIMITIVE_POLYNOMIALS",
    "aperiodic_correlation",
    "barker",
    "bipolar",
    "golay_pair",
    "gold_code",
    "gold_family",
    "gps_l1c_code",
    "kasami_large_set",
    "kasami_small_set",
    "keyed_long_code",
    "m_sequence",
    "ovsf",
    "periodic_correlation",
    "preferred_decimations",
    "walsh_hadamard",
    "weil_code",
    "zadoff_chu",
]

PRIMITIVE_POLYNOMIALS: dict[int, tuple[int, ...]] = {
    2: (2, 1, 0),
    3: (3, 1, 0),
    4: (4, 1, 0),
    5: (5, 2, 0),
    6: (6, 1, 0),
    7: (7, 1, 0),
    8: (8, 4, 3, 2, 0),
    9: (9, 4, 0),
    10: (10, 3, 0),
    11: (11, 2, 0),
    12: (12, 6, 4, 1, 0),
    13: (13, 4, 3, 1, 0),
    14: (14, 10, 6, 1, 0),
    15: (15, 1, 0),
    16: (16, 12, 3, 1, 0),
    17: (17, 3, 0),
    18: (18, 7, 0),
    19: (19, 5, 2, 1, 0),
    20: (20, 3, 0),
    21: (21, 2, 0),
    22: (22, 1, 0),
    23: (23, 5, 0),
    24: (24, 7, 2, 1, 0),
}

# Preferred pairs in common use. The last degree-10 pair is GPS G1/G2 (time-reversed with respect to the way
# IS-GPS-200 writes the polynomials, because the exponents here are those of the characteristic polynomial).
PREFERRED_PAIRS: dict[int, tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]] = {
    5: (((5, 2, 0), (5, 4, 3, 2, 0)),),
    6: (((6, 1, 0), (6, 5, 2, 1, 0)),),
    7: (((7, 3, 0), (7, 3, 2, 1, 0)), ((7, 3, 2, 1, 0), (7, 5, 4, 3, 2, 1, 0))),
    9: (((9, 4, 0), (9, 6, 4, 3, 0)), ((9, 6, 4, 3, 0), (9, 8, 4, 1, 0))),
    10: (((10, 3, 0), (10, 8, 3, 2, 0)), ((10, 7, 0), (10, 8, 7, 4, 2, 1, 0))),
    11: (((11, 2, 0), (11, 8, 5, 2, 0)), ((11, 8, 5, 2, 0), (11, 10, 3, 2, 0))),
}

BARKER_CODES: dict[int, str] = {2: "10", 3: "110", 4: "1101", 5: "11101", 7: "1110010", 11: "11100010010", 13: "1111100110101"}

_MIN_DEGREE = 2
_MAX_DEGREE = 40
_QUARTER = 4
_L1C_LEGENDRE = 10_223
_L1C_INSERT = (0, 1, 1, 0, 1, 0, 0)


@njit(cache=True)
def _lfsr(degree: int, mask: int, state: int, length: int) -> np.ndarray:
    out = np.empty(length, dtype=np.uint8)
    for t in range(length):
        out[t] = state & 1
        x = state & mask
        fb = 0
        while x:
            fb ^= 1
            x &= x - 1
        state = (state >> 1) | (fb << (degree - 1))
    return out


def m_sequence(polynomial: int | tuple[int, ...], length: int | None = None, *, initial_state: int | None = None) -> np.ndarray:
    """LFSR output bits.

    Args:
        polynomial: Exponents of the characteristic polynomial, or a degree to use :data:`PRIMITIVE_POLYNOMIALS`.
        length: Number of bits; default is one period ``2^n - 1`` of a primitive polynomial.
        initial_state: Bit ``i`` is output bit ``i``; default all ones.
    """
    if isinstance(polynomial, int):
        if polynomial not in PRIMITIVE_POLYNOMIALS:
            raise ValueError(f"no tabulated primitive polynomial of degree {polynomial}")
        polynomial = PRIMITIVE_POLYNOMIALS[polynomial]
    n = max(polynomial)
    if min(polynomial) != 0 or not _MIN_DEGREE <= n <= _MAX_DEGREE or len(set(polynomial)) != len(polynomial):
        raise ValueError("polynomial must list distinct exponents including 0, with degree 2..40")
    period = (1 << n) - 1
    state = period if initial_state is None else int(initial_state)
    if not 0 < state <= period:
        raise ValueError(f"initial_state must be in 1..{period}")
    return _lfsr(n, sum(1 << e for e in polynomial if e < n), state, period if length is None else int(length))


def bipolar(bits: np.ndarray) -> np.ndarray:
    """Map bits ``0 -> +1.0``, ``1 -> -1.0``."""
    return 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)


def _decimate(seq: np.ndarray, q: int) -> np.ndarray:
    n = len(seq)
    return seq[(np.arange(n, dtype=np.int64) * q) % n]


def _require_preferred_degree(degree: int) -> None:
    if degree % _QUARTER == 0 or degree < 3:  # noqa: PLR2004
        raise ValueError("preferred pairs do not exist for degrees divisible by 4 (or below 3)")


def preferred_decimations(degree: int) -> tuple[int, ...]:
    """Decimations ``q`` for which ``(u, u[q])`` is a preferred pair (Gold ``2^k+1`` and Kasami-Welch ``2^2k-2^k+1``).

    Requires ``degree / gcd(degree, k)`` odd, and ``gcd = 1`` (odd degree) or ``2`` (degree = 2 mod 4), Sarwate & Pursley
    theorem 1. Equivalent decimations (same cyclotomic coset) are returned once.
    """
    _require_preferred_degree(degree)
    period = (1 << degree) - 1
    want = 1 if degree % 2 else 2
    found: dict[int, int] = {}
    for k in range(1, degree):
        if gcd(degree, k) != want:
            continue
        for q in ((1 << k) + 1, (1 << (2 * k)) - (1 << k) + 1):
            coset = min((q << i) % period for i in range(degree))
            if coset != 1:
                found.setdefault(coset, coset)
    return tuple(sorted(found))


def _shift_family(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rows ``u ^ T^k v`` for every distinct cyclic shift ``k`` of ``v`` (delay by ``k`` chips)."""
    reps = len(u) // len(v)
    return np.stack([u ^ np.tile(np.roll(v, k), reps) for k in range(len(v))])


def _pair(degree: int, pair: int) -> tuple[np.ndarray, np.ndarray]:
    if degree not in PREFERRED_PAIRS:
        raise ValueError(f"no preferred pair for degree {degree}; available {sorted(PREFERRED_PAIRS)}")
    p, q = PREFERRED_PAIRS[degree][pair]
    return m_sequence(p), m_sequence(q)


def gold_code(degree: int, index: int, *, pair: int = 0) -> np.ndarray:
    """One Gold code of period ``2^degree - 1``: index 0 and 1 are the two m-sequences, ``2+k`` is ``a ^ delay(b, k)``."""
    if not 0 <= index <= 1 << degree:
        raise ValueError(f"Gold index must be in 0..{1 << degree}")
    a, b = _pair(degree, pair)
    return (a, b)[index] if index < 2 else a ^ np.roll(b, index - 2)  # noqa: PLR2004


def gold_family(degree: int, *, pair: int = 0) -> np.ndarray:
    """All ``2^n + 1`` Gold codes, shape ``(2^n + 1, 2^n - 1)``, ordered as :func:`gold_code`."""
    a, b = _pair(degree, pair)
    return np.vstack([a, b, _shift_family(a, b)])


def kasami_small_set(degree: int) -> np.ndarray:
    """Small Kasami set: ``2^(n/2)`` codes with correlation bounded by ``2^(n/2) + 1`` (meets the Welch bound)."""
    if degree % 2:
        raise ValueError("Kasami sets need an even degree")
    u = m_sequence(degree)
    short = _decimate(u, (1 << (degree // 2)) + 1)[: (1 << (degree // 2)) - 1]
    return np.vstack([u, _shift_family(u, short)])


def kasami_large_set(degree: int) -> np.ndarray:
    """Large Kasami set for ``degree = 2 mod 4``: ``2^(n/2) * (2^n + 1)`` codes with ``|theta| <= 2^((n+2)/2) + 1``."""
    if degree % _QUARTER != 2 or degree < 6:  # noqa: PLR2004
        raise ValueError("the large Kasami set is implemented for degree = 2 mod 4, from 6 up")
    u = m_sequence(degree)
    v = _decimate(u, (1 << ((degree + 2) // 2)) + 1)
    short = _decimate(u, (1 << (degree // 2)) + 1)[: (1 << (degree // 2)) - 1]
    gold = np.vstack([u, v, _shift_family(u, v)])
    return np.vstack([gold] + [_shift_family(g, short) for g in gold])


def walsh_hadamard(order: int) -> np.ndarray:
    """Hadamard matrix of ``+1/-1`` rows in natural (Sylvester) order; ``order`` must be a power of two."""
    if order < 1 or order & (order - 1):
        raise ValueError("order must be a power of two")
    k = np.arange(order)
    return 1.0 - 2.0 * (np.bitwise_count(k[:, None] & k[None, :]) & 1)


def ovsf(spreading_factor: int, index: int) -> np.ndarray:
    """Orthogonal variable spreading factor code ``C(ch, SF, index)`` in ``+1/-1`` (3GPP TS 25.213 figure 4)."""
    if spreading_factor < 1 or spreading_factor & (spreading_factor - 1) or not 0 <= index < spreading_factor:
        raise ValueError("spreading_factor must be a power of two and 0 <= index < spreading_factor")
    code = np.ones(1)
    for bit in range(spreading_factor.bit_length() - 2, -1, -1):
        code = np.concatenate([code, -code if (index >> bit) & 1 else code])
    return code


def barker(length: int) -> np.ndarray:
    """Barker code as bits (aperiodic sidelobes at most 1)."""
    if length not in BARKER_CODES:
        raise ValueError(f"Barker codes exist for lengths {sorted(BARKER_CODES)}")
    return np.array([int(c) for c in BARKER_CODES[length]], dtype=np.uint8)


def golay_pair(log2_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Golay complementary pair in ``+1/-1``: aperiodic autocorrelations sum to ``2N`` at zero lag and 0 elsewhere."""
    if log2_length < 0:
        raise ValueError("log2_length must be non-negative")
    a = b = np.ones(1)
    for _ in range(log2_length):
        a, b = np.concatenate([a, b]), np.concatenate([a, -b])
    return a, b


def zadoff_chu(length: int, root: int) -> np.ndarray:
    """Zadoff-Chu sequence ``exp(-j*pi*u*n*(n + N mod 2)/N)``; ``gcd(root, length)`` must be 1."""
    if length < 1 or gcd(length, root) != 1:
        raise ValueError("root must be coprime with length")
    n = np.arange(length, dtype=np.int64)
    return np.exp(-1j * np.pi * ((root * n * (n + length % 2)) % (2 * length)) / length)


def _is_prime(p: int) -> bool:
    return p > 1 and all(p % k for k in range(2, int(p**0.5) + 1))


def weil_code(prime: int, index: int) -> np.ndarray:
    """Weil code ``L[t] ^ L[t + index]`` of prime period, ``L`` = 1 at the non-zero quadratic residues."""
    if prime == 2 or not _is_prime(prime):  # noqa: PLR2004
        raise ValueError("Weil codes need an odd prime length")
    if not 1 <= index <= (prime - 1) // 2:
        raise ValueError(f"Weil index must be in 1..{(prime - 1) // 2}")
    legendre = np.zeros(prime, dtype=np.uint8)
    legendre[(np.arange(1, prime, dtype=np.int64) ** 2) % prime] = 1
    return legendre ^ np.roll(legendre, -index)


def gps_l1c_code(weil_index: int, insertion_index: int) -> np.ndarray:
    """GPS L1C ranging code of 10230 chips: Weil code of period 10223 with ``0110100`` inserted (IS-GPS-800 3.2.2.1.1).

    ``insertion_index`` is 1-based, as tabulated in IS-GPS-800.
    """
    if not 1 <= insertion_index <= _L1C_LEGENDRE:
        raise ValueError(f"insertion_index must be in 1..{_L1C_LEGENDRE}")
    return np.insert(weil_code(_L1C_LEGENDRE, weil_index), insertion_index - 1, np.array(_L1C_INSERT, dtype=np.uint8))


def keyed_long_code(seed: int, length: int) -> np.ndarray:
    """Aperiodic keyed code bits (PCG64): no repetition for a receiver to exploit. Not cryptographically secure."""
    return np.random.default_rng(seed).integers(0, 2, int(length), dtype=np.uint8)


def periodic_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``theta[k] = sum_t a[t + k] * conj(b[t])`` over one common period (``a``, ``b`` are bipolar or complex)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("sequences must have the same period")
    r = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b)))
    return r if np.iscomplexobj(a) or np.iscomplexobj(b) else r.real


def aperiodic_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full aperiodic correlation, lags ``-(len(b)-1) .. len(a)-1``."""
    return np.correlate(np.asarray(a), np.asarray(b), mode="full")
