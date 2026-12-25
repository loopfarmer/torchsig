"""Frequency-hop sequence generators and their Hamming-correlation measures.

Sequences are ``int64`` arrays of channel indices ``0 .. q-1``. Sources: Lempel & Greenberger, IEEE Trans. Inf. Theory
20(1), 1974 (optimal m-sequence families and the lower bound); Reed 1971 and Solomon 1973 (polynomial hop patterns);
Shaar & Davies 1984 (one-coincidence sets); Costas 1984 and Golomb & Taylor 1984 (Welch construction); Bluetooth Core
specification, Vol 6 Part B 4.5.8.2 (modulo remapping of unused channels).
"""

from __future__ import annotations

import numpy as np

from torchsig.protocols.spread_spectrum.codes import m_sequence
from torchsig.sessions.clock import derive_seed

__all__ = [
    "adaptive_remap",
    "block_hop_sequence",
    "coset_net",
    "costas_sidelobe",
    "hamming_correlation",
    "keyed_hop_sequence",
    "lempel_greenberger_bound",
    "lempel_greenberger_sequence",
    "lfsr_hop_sequence",
    "reed_solomon_sequence",
    "welch_costas_sequence",
]


def keyed_hop_sequence(key: int, num_channels: int, length: int, *, min_separation: int = 0) -> np.ndarray:
    """Independent uniform hops from a keyed PRNG; consecutive hops differ by at least ``min_separation`` channels."""
    if num_channels < 1 or not 0 <= 2 * min_separation < max(num_channels, 1) + 1:
        raise ValueError("min_separation must be at most half of num_channels")
    rng = np.random.default_rng(derive_seed(key, "fhss", "keyed_sequence"))
    if not min_separation:
        return rng.integers(0, num_channels, length)
    # a uniform step on the ring outside the excluded zone keeps every channel equally likely
    steps = rng.integers(min_separation, num_channels - min_separation + 1, length)
    steps[0] = rng.integers(0, num_channels)
    return np.cumsum(steps) % num_channels


def lfsr_hop_sequence(polynomial: int | tuple[int, ...], num_channels: int, length: int, *, initial_state: int | None = None) -> np.ndarray:
    """Hop word = LFSR register contents, clocked once per hop, reduced modulo ``num_channels``.

    One period visits every non-zero register state once, so channel counts differ by at most one or two.
    """
    degree = polynomial if isinstance(polynomial, int) else max(polynomial)
    if num_channels > (1 << degree) - 1:
        raise ValueError("the LFSR has fewer states than channels")
    bits = m_sequence(polynomial, length + degree - 1, initial_state=initial_state).astype(np.int64)
    words = sum(bits[i : i + length] << i for i in range(degree))
    return words % num_channels


def lempel_greenberger_sequence(degree: int, word_bits: int, offset: int = 0) -> np.ndarray:
    """Optimal family member: ``word_bits`` consecutive m-sequence bits XOR ``offset``, period ``2^degree - 1``.

    The ``2^word_bits`` offsets give sequences over ``2^word_bits`` channels whose out-of-phase Hamming autocorrelation is
    at most ``2^(degree-word_bits) - 1`` and whose Hamming cross-correlation is at most ``2^(degree-word_bits)``.
    """
    if not 1 <= word_bits <= degree or not 0 <= offset < 1 << word_bits:
        raise ValueError("need 1 <= word_bits <= degree and 0 <= offset < 2^word_bits")
    bits = m_sequence(degree).astype(np.int64)
    return sum(np.roll(bits, -i) << i for i in range(word_bits)) ^ offset


def _primitive_root(p: int) -> int:
    if p < 3 or any(p % k == 0 for k in range(2, int(p**0.5) + 1)):  # noqa: PLR2004
        raise ValueError("p must be an odd prime")
    factors = [f for f in range(2, p) if (p - 1) % f == 0 and all(f % k for k in range(2, int(f**0.5) + 1))]
    return next(g for g in range(2, p) if all(pow(g, (p - 1) // f, p) != 1 for f in factors)) if p > 3 else 2  # noqa: PLR2004


def _powers(p: int) -> np.ndarray:
    g = _primitive_root(p)
    return np.array([pow(g, j, p) for j in range(p - 1)], dtype=np.int64)


def reed_solomon_sequence(p: int, coefficients: tuple[int, ...]) -> np.ndarray:
    """Polynomial ``c0 + c1*x + ...`` over GF(p) evaluated at the powers of a primitive root: ``p`` channels, period ``p-1``.

    Two members of degree at most ``d`` that are not cyclic shifts of each other coincide at most ``d`` times at any
    shift. With ``c1 = 1`` and ``c0 = 0..p-1`` this is a one-coincidence set of ``p`` nets.
    """
    x = _powers(p)
    out = np.zeros_like(x)
    for c in reversed(coefficients):
        out = (out * x + c) % p
    return out


def welch_costas_sequence(p: int, shift: int = 0) -> np.ndarray:
    """Exponential Welch Costas array of order ``p - 1``: a permutation of ``0 .. p-2`` with at most one ambiguity hit."""
    return np.roll(_powers(p), -shift) - 1


def coset_net(base: np.ndarray, num_channels: int, net: int) -> np.ndarray:
    """Member ``net`` of the coset ``base + Z_q``: synchronous nets sharing ``base`` never collide."""
    if not 0 <= net < num_channels:
        raise ValueError("net must be in 0..num_channels-1")
    return (np.asarray(base, dtype=np.int64) + net) % num_channels


def adaptive_remap(sequence: np.ndarray, used_channels: np.ndarray) -> np.ndarray:
    """Adaptive hopping: hops on unused channels move to ``used[index mod len(used)]``; hops on used channels stay."""
    used = np.unique(np.asarray(used_channels, dtype=np.int64))
    if used.size == 0:
        raise ValueError("at least one channel must remain in use")
    seq = np.asarray(sequence, dtype=np.int64)
    return np.where(np.isin(seq, used), seq, used[seq % used.size])


def block_hop_sequence(key: int, num_blocks: int, channels_per_block: int, hops_per_block: int, length: int) -> np.ndarray:
    """Band hopping: ``hops_per_block`` keyed hops inside one block of channels, then a jump to a different block."""
    if num_blocks < 2 or min(channels_per_block, hops_per_block) < 1:  # noqa: PLR2004
        raise ValueError("need at least two blocks and positive block sizes")
    visits = -(-length // hops_per_block)
    blocks = keyed_hop_sequence(derive_seed(key, "fhss", "blocks"), num_blocks, visits, min_separation=1)
    inner = keyed_hop_sequence(derive_seed(key, "fhss", "inner"), channels_per_block, length)
    return np.repeat(blocks, hops_per_block)[:length] * channels_per_block + inner


def hamming_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Coincidences ``H[k] = #{t : a[(t + k) mod L] == b[t]}`` for every cyclic shift ``k``."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("sequences must have the same period")
    size = a.size
    return np.array([np.count_nonzero(np.roll(a, -k) == b) for k in range(size)])


def lempel_greenberger_bound(length: int, num_channels: int) -> int:
    """Lower bound on the maximum out-of-phase Hamming autocorrelation of any sequence."""
    eps = length % num_channels
    return -(-((length - eps) * (length + eps - num_channels)) // (num_channels * (length - 1)))


def costas_sidelobe(permutation: np.ndarray) -> int:
    """Largest number of coincidences of a hop pattern with any non-zero time and frequency shift of itself."""
    p = np.asarray(permutation, dtype=np.int64)
    return max(int(np.unique(p[k:] - p[:-k], return_counts=True)[1].max()) for k in range(1, p.size))
