"""Shared broadcast coding blocks against algebraic properties, exhaustive decoding and published CRC check values."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from torchsig.protocols.broadcast import _coding as cc


def _gf_mul(a: int, b: int) -> int:
    """Carry-less multiplication modulo x^8+x^4+x^3+x^2+1, written without tables."""
    out = 0
    while b:
        out ^= a if b & 1 else 0
        a = (a << 1) ^ (0x11D if a & 0x80 else 0)
        b >>= 1
    return out


@pytest.mark.parametrize("parity", [16, 20])
def test_reed_solomon_codewords_have_the_required_roots_and_correct_up_to_half_the_parity(parity: int) -> None:
    rng = np.random.default_rng(1)
    msg = rng.integers(0, 256, (20, 187), dtype=np.uint8)
    code = cc.rs_encode(msg, parity)
    root = 1
    for _ in range(parity):  # c(alpha^i) = 0 for i = 0..parity-1, by Horner
        value = 0
        for byte in code[0].tolist():
            value = _gf_mul(value, root) ^ byte
        assert value == 0
        root = _gf_mul(root, 2)
    for errors in (0, 1, parity // 2):
        bad = code.copy()
        for row in bad:
            where = rng.choice(code.shape[1], errors, replace=False)
            row[where] ^= rng.integers(1, 256, errors, dtype=np.uint8)
        decoded, corrected = cc.rs_decode(bad, parity)
        assert np.array_equal(decoded, msg)
        assert set(corrected.tolist()) == {errors}
    bad = code.copy()
    bad[:, : parity // 2 + 1] ^= 0x5A
    assert np.all(cc.rs_decode(bad, parity)[1] == -1)


def test_convolutional_code_has_free_distance_ten_and_viterbi_is_maximum_likelihood() -> None:
    polys = (0o171, 0o133)
    weights = [int(cc.convolutional_encode(np.array([*map(int, f"{word:012b}"), *(0,) * 6], dtype=np.uint8), polys).sum()) for word in range(1, 4096)]
    assert min(weights) == 10  # textbook free distance of the K = 7, rate 1/2 code
    rng = np.random.default_rng(2)
    words = np.array(list(itertools.product((0, 1), repeat=8)), dtype=np.uint8)
    book = np.array([1.0 - 2.0 * cc.convolutional_encode(np.concatenate([w, np.zeros(6, dtype=np.uint8)]), polys) for w in words]).reshape(256, -1)
    for _ in range(50):
        soft = book[rng.integers(256)] + rng.normal(0.0, 1.5, book.shape[1])
        best = words[np.argmax(book @ soft)]
        decoded = cc.viterbi_decode(soft.reshape(-1, 2).astype(np.float32), polys, start_state=0, end_state=0)
        assert np.array_equal(decoded[:8], best)


def test_crc16_check_value() -> None:
    assert cc.crc16_ccitt(np.frombuffer(b"123456789", dtype=np.uint8)) == 0xD64E  # CRC-16/GENIBUS catalogue value


def test_forney_interleaver_delays_each_branch_by_its_multiple() -> None:
    branches, depth = 12, 17
    history = (branches - 1) * depth * branches
    data = np.arange(3 * history, dtype=np.int64)
    out = cc.forney_interleave(data, branches, depth, history=history)
    lag = np.arange(history, data.size) - out
    assert np.array_equal(lag, (np.arange(out.size) % branches) * depth * branches)
    back = cc.deconvolve_interleave(out, branches, depth)
    assert np.array_equal(np.diff(back), np.ones(back.size - 1))


@pytest.mark.parametrize("bits", [2, 4, 6, 8])
def test_qam_has_unit_power_and_gray_neighbours(bits: int) -> None:
    labels = np.array(list(itertools.product((0, 1), repeat=bits)), dtype=np.uint8)
    points = cc.gray_qam(labels.reshape(-1), bits).reshape(-1)
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1.0)
    distance = np.abs(points[:, None] - points[None, :])
    step = np.min(distance[distance > 1e-9])
    a, b = np.nonzero(np.isclose(distance, step, rtol=1e-3))
    assert np.all((labels[a] ^ labels[b]).sum(axis=1) == 1)
    assert np.array_equal((cc.qam_llr(points, bits) < 0).reshape(-1, bits), labels.astype(bool))
