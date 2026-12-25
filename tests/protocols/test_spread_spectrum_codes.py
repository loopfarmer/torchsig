
"""Spreading codes against published sequences, algebraic theory and correlation bounds."""

import numpy as np
import pytest

from torchsig.protocols.gnss.gps_l1ca import generate_ca_code
from torchsig.protocols.spread_spectrum import codes as c


def _poly_mulmod(a, b, mod, n):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a >> n & 1:
            a ^= mod
    return out


def _x_power(e, mod, n):
    out, base = 1, 2
    while e:
        if e & 1:
            out = _poly_mulmod(out, base, mod, n)
        base = _poly_mulmod(base, base, mod, n)
        e >>= 1
    return out


def _prime_factors(m):
    f, p = set(), 2
    while p * p <= m:
        while m % p == 0:
            f.add(p)
            m //= p
        p += 1
    return f | ({m} if m > 1 else set())


@pytest.mark.parametrize("n", sorted(c.PRIMITIVE_POLYNOMIALS))
def test_tabulated_polynomials_are_primitive(n):
    """Order of x in GF(2)[x]/f is exactly 2^n - 1 (independent of any LFSR code)."""
    mod = sum(1 << e for e in c.PRIMITIVE_POLYNOMIALS[n])
    order = (1 << n) - 1
    assert _x_power(order, mod, n) == 1
    assert all(_x_power(order // p, mod, n) != 1 for p in _prime_factors(order) if order // p > 1)


@pytest.mark.parametrize("n", [3, 5, 8, 11, 20])
def test_m_sequence_period_balance_and_autocorrelation(n):
    bits = c.m_sequence(n)
    period = (1 << n) - 1
    assert bits.size == period
    assert bits.sum() == 1 << (n - 1)
    np.testing.assert_array_equal(c.m_sequence(n, 2 * period)[period:], bits)
    theta = c.periodic_correlation(c.bipolar(bits), c.bipolar(bits))
    assert theta[0] == pytest.approx(period)
    np.testing.assert_allclose(theta[1:], -1.0, atol=1e-3)


@pytest.mark.parametrize("n", [5, 6, 7, 9, 10, 11])
def test_preferred_pairs_are_three_valued(n):
    period, t = (1 << n) - 1, (1 << ((n + 2) // 2)) + 1
    pairs = [(c.m_sequence(p), c.m_sequence(q)) for p, q in c.PREFERRED_PAIRS[n]]
    u = c.m_sequence(n)
    pairs += [(u, u[np.arange(period) * q % period]) for q in c.preferred_decimations(n)]
    for a, b in pairs:
        theta = np.round(c.periodic_correlation(c.bipolar(a), c.bipolar(b))).astype(int)
        assert set(theta) == {-1, -t, t - 2}
        # Parseval over all shifts: sum theta = (sum a)(sum b) = 1, sum theta^2 = N^2 + N - 1
        assert theta.sum() == 1
        assert np.sum(theta**2) == period**2 + period - 1


def test_gold_family_bound_and_degree_restriction():
    family = c.bipolar(c.gold_family(5))
    assert family.shape == (33, 31)
    spec = np.fft.fft(family, axis=1)
    cross = np.round(np.fft.ifft(spec[:, None] * np.conj(spec[None]), axis=2).real).astype(int)
    off = cross[~np.eye(33, dtype=bool)]
    assert set(off.ravel()) == {-9, -1, 7}
    np.testing.assert_array_equal(c.gold_code(5, 7), c.gold_family(5)[7])
    with pytest.raises(ValueError):
        c.gold_code(8, 0)
    with pytest.raises(ValueError):
        c.preferred_decimations(12)


def test_gold_generator_reproduces_gps_ca_codes():
    """IS-GPS-200 table 3-Ia: G2 delays of PRN 1-5 are 5, 6, 7, 8 and 17 chips."""
    for prn, delay in zip(range(1, 6), (5, 6, 7, 8, 17)):
        np.testing.assert_array_equal(c.bipolar(c.gold_code(10, 2 + delay, pair=1)), generate_ca_code(prn))


@pytest.mark.parametrize("n", [6, 8, 10])
def test_small_kasami_set_meets_welch_bound(n):
    codes = c.bipolar(c.kasami_small_set(n))
    s = (1 << (n // 2)) + 1
    assert codes.shape == (1 << (n // 2), (1 << n) - 1)
    spec = np.fft.fft(codes, axis=1)
    cross = np.round(np.fft.ifft(spec[:, None] * np.conj(spec[None]), axis=2).real).astype(int)
    peak = (1 << n) - 1
    assert set(cross.ravel()) == {-s, -1, s - 2, peak}
    m, length = codes.shape
    welch = length * np.sqrt((m - 1) / (m * length - 1))
    assert s <= 1.1 * welch + 1


def test_large_kasami_set():
    codes = c.bipolar(c.kasami_large_set(6))
    assert codes.shape == (8 * 65, 63)
    assert len(np.unique(codes, axis=0)) == 520
    spec = np.fft.fft(codes, axis=1)
    values = set()
    for i in range(0, 520, 13):
        cross = np.round(np.fft.ifft(spec[i] * np.conj(spec), axis=1).real).astype(int)
        cross[i, 0] = -1
        values |= set(cross.ravel())
    assert values == {-17, -9, -1, 7, 15}


def test_walsh_and_ovsf():
    h = c.walsh_hadamard(16)
    np.testing.assert_array_equal(h @ h.T, 16 * np.eye(16))
    tree = np.array([c.ovsf(4, k) for k in range(4)])
    np.testing.assert_array_equal(tree, [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])  # TS 25.213 figure 4
    # inside every parent symbol, C(4,1) is orthogonal to exactly the SF-16 codes of the other branches
    leaf = np.array([c.ovsf(16, k) for k in range(16)]).reshape(16, 4, 4)
    hit = np.abs(leaf @ c.ovsf(4, 1)).sum(axis=1) > 0
    np.testing.assert_array_equal(np.flatnonzero(hit), [4, 5, 6, 7])


@pytest.mark.parametrize("n", sorted(c.BARKER_CODES))
def test_barker_sidelobes(n):
    r = c.aperiodic_correlation(c.bipolar(c.barker(n)), c.bipolar(c.barker(n)))
    assert r[n - 1] == n
    assert np.max(np.abs(np.delete(r, n - 1))) <= 1


def test_golay_and_zadoff_chu_ideal_correlation():
    a, b = c.golay_pair(7)
    total = c.aperiodic_correlation(a, a) + c.aperiodic_correlation(b, b)
    assert total[127] == 256
    assert not np.delete(total, 127).any()
    z = c.zadoff_chu(139, 25)
    np.testing.assert_allclose(np.abs(c.periodic_correlation(z, z))[1:], 0.0, atol=1e-9)
    np.testing.assert_allclose(np.abs(c.periodic_correlation(z, c.zadoff_chu(139, 40))), np.sqrt(139), rtol=1e-9)
    with pytest.raises(ValueError):
        c.zadoff_chu(12, 3)


def test_gps_l1c_codes_match_published_octal_chips():
    """IS-GPS-800 table 3.2-2, PRN 1: first and last 24 chips of L1CP and L1CD."""
    octal = lambda bits: format(int("".join(map(str, bits)), 2), "08o")
    for index, insertion, first, last in ((5111, 412, "05752067", "20173742"), (5097, 181, "77001425", "52231646")):
        code = c.gps_l1c_code(index, insertion)
        assert code.size == 10230
        assert (octal(code[:24]), octal(code[-24:])) == (first, last)


def test_weil_autocorrelation_bound():
    """Rushanan 2007: Weil code correlations are bounded by 2*sqrt(p) + 5."""
    p = 1019
    a, b = (c.bipolar(c.weil_code(p, k)) for k in (100, 317))
    bound = 2 * np.sqrt(p) + 5
    assert np.max(np.abs(c.periodic_correlation(a, a)[1:])) <= bound
    assert np.max(np.abs(c.periodic_correlation(a, b))) <= bound


def test_keyed_long_code_is_reproducible_and_white():
    a = c.bipolar(c.keyed_long_code(5, 1 << 16))
    np.testing.assert_array_equal(a, c.bipolar(c.keyed_long_code(5, 1 << 16)))
    r = c.periodic_correlation(a, a)[1:]
    assert np.std(r) == pytest.approx(np.sqrt(a.size), rel=0.05)
    assert np.max(np.abs(r)) < 6 * np.sqrt(a.size)


def test_large_kasami_set_needs_a_real_preferred_pair():
    with pytest.raises(ValueError):
        c.kasami_large_set(2)
