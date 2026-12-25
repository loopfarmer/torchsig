"""Passive radar signal processing: clutter cancellation, range-Doppler maps and detection.

Notation: the reference ``x`` is the illuminator's signal as received directly, the surveillance signal is
``y[n] = sum_k a_k x[n - d_k] exp(j 2 pi f_k n / fs)`` plus noise. Delays are therefore relative to the direct path and Doppler is
the shift relative to it (negative for a growing bistatic range).

References: Colone et al., "A Multistage Processing Algorithm for Disturbance Removal and Target Detection in Passive Bistatic
Radar", IEEE Trans. AES 45(2), 2009 (batched extensive cancellation); Malanowski, "Signal Processing for Passive Bistatic
Radar", 2019 (batched correlation, range migration); Perry et al., IEEE Trans. AES 35(1), 1999 (keystone transform).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import fft as sfft
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.signal import get_window

__all__ = ["Detection", "RangeDopplerMap", "cancel_clutter", "detect_targets", "range_doppler"]

_WORKERS = 2
_MIN_BLOCKS = 4


def _pair(surveillance: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    y, x = np.asarray(surveillance), np.asarray(reference)
    single = y.ndim == 1
    y = y[:, None] if single else y
    if x.ndim != 1 or y.ndim != 2 or y.shape[0] != x.size:  # noqa: PLR2004
        raise ValueError("reference must be (N,) and surveillance (N,) or (N, M)")
    return y, x, single


def cancel_clutter(
    surveillance: np.ndarray, reference: np.ndarray, sample_rate_hz: float, *, max_delay_s: float, max_lead_s: float = 0.0, batch_s: float = 0.1, loading: float = 1e-9
) -> np.ndarray:
    """Remove the direct path and stationary clutter with delays ``[0, max_delay_s]`` by batched least squares.

    Each batch projects the surveillance signal onto the orthogonal complement of the delayed references. Anything whose phase
    moves by much less than a turn per batch is removed too: the Doppler notch is about ``1 / batch_s`` wide between its
    3 dB points. ``loading`` is diagonal loading relative to the reference energy. The first ``max_delay_s`` of the record lacks
    reference history; it is treated as silent.

    Args:
        surveillance: ``(N,)`` or ``(N, M)`` for ``M`` array elements, each cancelled independently.
        reference: ``(N,)`` reference signal, time aligned with the direct path.
        sample_rate_hz: Common sample rate.
        max_delay_s: Largest clutter delay relative to the direct path.
        max_lead_s: How far the filter reaches ahead of the reference. An array element that the wave meets before the reference
            antenna needs its lead plus a few samples, because a fractional advance spreads over several taps on both sides;
            without them the direct path stays about 30 dB above the noise and its ambiguities look like targets.
        batch_s: Batch length.
        loading: Relative diagonal loading.
    """
    y, x, single = _pair(surveillance, reference)
    lead = round(max_lead_s * sample_rate_hz)
    taps = round(max_delay_s * sample_rate_hz) + lead + 1
    n = x.size
    batch = min(round(batch_s * sample_rate_hz), n)
    if max_delay_s < 0.0 or max_lead_s < 0.0 or batch < 2 * taps:
        raise ValueError("batch_s must be at least twice max_delay_s + max_lead_s, and both non-negative")
    edges = np.linspace(0, n, max(1, n // batch) + 1).astype(int)
    padded = np.concatenate([np.zeros(taps - 1, dtype=np.complex128), x[lead:], np.zeros(lead)])
    out = np.empty(y.shape, dtype=np.complex64)
    for a, b in pairwise(edges):
        ref = padded[a : b + taps - 1]  # ref[taps - 1 + i] is x[a + i]
        size = sfft.next_fast_len(ref.size + taps)
        spectrum = sfft.fft(ref, size, workers=_WORKERS)
        seg = y[a:b].astype(np.complex128)
        late = np.zeros((ref.size, seg.shape[1]), dtype=np.complex128)
        late[taps - 1 :] = seg
        cross = sfft.ifft(sfft.fft(late, size, axis=0, workers=_WORKERS) * np.conj(spectrum)[:, None], axis=0, workers=_WORKERS)[:taps]
        gram = _delay_gram(ref, taps, b - a)
        gram[np.diag_indices(taps)] += loading * gram[0, 0].real + np.finfo(float).tiny
        weights = cho_solve(cho_factor(gram, lower=True), cross)
        model = sfft.ifft(sfft.fft(weights, size, axis=0, workers=_WORKERS) * spectrum[:, None], axis=0, workers=_WORKERS)
        out[a:b] = seg - model[taps - 1 : ref.size]
    return out[:, 0] if single else out


def _delay_gram(ref: np.ndarray, taps: int, length: int) -> np.ndarray:
    """``G[i, j] = sum_n conj(x[n - i]) x[n - j]`` over one batch, exact at its edges (each diagonal is a running update)."""
    newest = ref[taps - 1 :]
    size = sfft.next_fast_len(ref.size + taps)
    late = np.zeros(ref.size, dtype=np.complex128)
    late[taps - 1 :] = newest
    row = np.conj(sfft.ifft(sfft.fft(late, size, workers=_WORKERS) * np.conj(sfft.fft(ref, size, workers=_WORKERS)), workers=_WORKERS)[:taps])
    before, last = ref[taps - 1 :: -1][1:], ref[length + taps - 2 :: -1][: taps - 1]  # x[a - 1 - i] and x[b - 1 - i]
    gram = np.empty((taps, taps), dtype=np.complex128)
    gram[0] = row
    for i in range(taps - 1):
        gram[i + 1, i + 1 :] = gram[i, i : taps - 1] + np.conj(before[i]) * before[i:] - np.conj(last[i]) * last[i:]
    upper = np.triu(gram)
    return upper + np.conj(np.triu(gram, 1)).T


@dataclass(frozen=True)
class RangeDopplerMap:
    """Echo amplitude relative to the reference on a delay-Doppler grid.

    ``values`` is ``(D, F)`` or ``(D, F, M)``: an echo ``a x[n - d] exp(j 2 pi f n / fs)`` peaks at ``a`` (complex, phase at the first
    sample). ``equivalent_noise_bandwidth`` of the slow-time window is in bins.
    """

    values: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    duration_s: float
    equivalent_noise_bandwidth: float

    @property
    def power(self) -> np.ndarray:
        """Power ``(D, F)`` summed over array elements."""
        p = np.abs(self.values) ** 2
        return p if p.ndim == 2 else p.sum(axis=-1)  # noqa: PLR2004


def range_doppler(
    surveillance: np.ndarray,
    reference: np.ndarray,
    sample_rate_hz: float,
    *,
    max_delay_s: float,
    max_doppler_hz: float,
    carrier_hz: float | None = None,
    window: str | tuple[str, float] = "hamming",
    oversample: int = 2,
) -> RangeDopplerMap:
    """Cross-ambiguity map by batched correlation and a slow-time transform over the whole record.

    With ``carrier_hz`` (the RF frequency of 0 Hz) range migration is removed by a keystone transform: an echo whose Doppler comes
    from motion stays in one delay cell, evaluated at the first sample, however long the record. Batches are short enough that
    a target at ``max_doppler_hz`` loses 0.15 dB. ``oversample`` refines the Doppler grid beyond ``1 / duration``.
    """
    y, x, single = _pair(surveillance, reference)
    if max_doppler_hz <= 0.0 or max_delay_s < 0.0 or oversample < 1:
        raise ValueError("max_doppler_hz must be positive, max_delay_s non-negative and oversample at least 1")
    delays = round(max_delay_s * sample_rate_hz) + 1
    length = max(1, math.floor(0.1 * sample_rate_hz / max_doppler_hz))
    blocks = x.size // length
    if blocks < _MIN_BLOCKS:
        raise ValueError("record too short for max_doppler_hz")
    duration = blocks * length / sample_rate_hz
    history = np.concatenate([np.zeros(delays - 1, dtype=np.complex128), x[: blocks * length]])
    size = sfft.next_fast_len(length + 2 * (delays - 1) + 1)
    compressed = np.empty((blocks, delays, y.shape[1]), dtype=np.complex128)
    group = max(1, 4_000_000 // (size * y.shape[1]))
    for g in range(0, blocks, group):
        rows = np.arange(g, min(g + group, blocks))
        ref = history[rows[:, None] * length + np.arange(length + delays - 1)]
        seg = y[: blocks * length].reshape(blocks, length, -1)[rows]
        late = np.zeros((rows.size, length + delays - 1, y.shape[1]), dtype=np.complex128)
        late[:, delays - 1 :] = seg
        product = sfft.fft(late, size, axis=1, workers=_WORKERS) * np.conj(sfft.fft(ref, size, axis=1, workers=_WORKERS))[..., None]
        compressed[rows] = sfft.ifft(product, axis=1, workers=_WORKERS)[:, :delays]
    taper = get_window(window, blocks, fftbins=False)
    compressed *= taper[:, None, None] / (np.mean(taper) * np.sum(np.abs(x[: blocks * length]) ** 2))
    half = math.ceil(max_doppler_hz * duration * oversample)
    doppler = np.arange(-half, half + 1) / (duration * oversample)
    step = 1.0 / (blocks * oversample)  # cycles per block between Doppler bins
    if carrier_hz is None:
        values = _slow_time(compressed.reshape(blocks, -1).T, np.full(delays * y.shape[1], step), half).reshape(delays, y.shape[1], -1)
    else:
        bins = sfft.next_fast_len(2 * delays)
        spectrum = sfft.fft(compressed, bins, axis=1, workers=_WORKERS)
        scale = 1.0 + sfft.fftfreq(bins, 1.0 / sample_rate_hz) / carrier_hz  # an echo turns faster at the top of the band
        moved = _slow_time(spectrum.reshape(blocks, -1).T, np.repeat(step * scale, y.shape[1]), half).reshape(bins, y.shape[1], -1)
        values = sfft.ifft(moved, axis=0, workers=_WORKERS)[:delays]
    values = values * np.exp(-1j * np.pi * doppler * (length - 1) / sample_rate_hz)  # phase centre of a block to its first sample
    values = np.moveaxis(values, 1, 2)
    enbw = float(blocks * np.sum(taper**2) / np.sum(taper) ** 2)
    return RangeDopplerMap((values[..., 0] if single else values).astype(np.complex64), np.arange(delays) / sample_rate_hz, doppler, duration, enbw)


def _slow_time(rows: np.ndarray, step: np.ndarray, half: int) -> np.ndarray:
    """``sum_b rows[:, b] exp(-j 2 pi b step m)`` for ``m = -half .. half`` by Bluestein's algorithm, with one step per row."""
    count, bins = rows.shape[1], 2 * half + 1
    size = sfft.next_fast_len(count + bins - 1)
    out = np.empty((rows.shape[0], bins), dtype=np.complex128)
    b, m = np.arange(count, dtype=np.float64), np.arange(bins, dtype=np.float64)
    lag = np.arange(-(count - 1), bins, dtype=np.float64)
    group = max(1, 4_000_000 // size)
    for g in range(0, rows.shape[0], group):
        s = step[g : g + group, None]
        head = rows[g : g + group] * np.exp(1j * np.pi * s * (2.0 * half * b - b * b))
        kernel = np.zeros((s.shape[0], size), dtype=np.complex128)
        kernel[:, lag.astype(int) % size] = np.exp(1j * np.pi * s * lag * lag)
        conv = sfft.ifft(sfft.fft(head, size, axis=1, workers=_WORKERS) * sfft.fft(kernel, axis=1, workers=_WORKERS), axis=1, workers=_WORKERS)
        out[g : g + group] = conv[:, :bins] * np.exp(-1j * np.pi * s * m * m)
    return out


@dataclass(frozen=True)
class Detection:
    """One echo. Standard deviations are the high-SNR limits for a flat band and an untapered record.

    ``snapshot`` holds the complex amplitude at each array element, ready for bearing estimation.
    """

    delay_s: float
    doppler_hz: float
    snr_db: float
    delay_sigma_s: float
    doppler_sigma_hz: float
    snapshot: np.ndarray


def detect_targets(
    rd_map: RangeDopplerMap,
    *,
    bandwidth_hz: float,
    pfa: float = 1e-6,
    guard: tuple[int, int] = (3, 6),
    training: tuple[int, int] = (12, 24),
    min_doppler_hz: float = 0.0,
    max_detections: int = 50,
) -> list[Detection]:
    """Cell-averaging CFAR followed by a local-maximum test and quadratic interpolation, strongest first.

    ``guard`` and ``training`` are half-widths in (delay, Doppler) cells. ``bandwidth_hz`` is the occupied bandwidth, which sets how
    many training cells are independent and the delay accuracy. ``pfa`` holds per cell in homogeneous noise. For an array the
    power is summed over elements and the threshold follows the gamma distribution of that sum.
    """
    from scipy.stats import f as f_distribution  # noqa: PLC0415 - scipy.stats is slow to import

    power = rd_map.power
    elements = 1 if rd_map.values.ndim == 2 else rd_map.values.shape[2]  # noqa: PLR2004
    if any(t <= g for g, t in zip(guard, training, strict=True)):
        raise ValueError("training half-widths must exceed the guard half-widths")
    outer, inner = [2 * t + 1 for t in training], [2 * g + 1 for g in guard]
    area_out, area_in = math.prod(outer), math.prod(inner)
    valid = np.ones_like(power)
    cells = uniform_filter(valid, outer, mode="constant") * area_out - uniform_filter(valid, inner, mode="constant") * area_in
    total = uniform_filter(power.astype(np.float64), outer, mode="constant") * area_out - uniform_filter(power.astype(np.float64), inner, mode="constant") * area_in
    noise = np.maximum(total / cells, np.finfo(float).tiny)
    fs = 1.0 / (rd_map.delay_s[1] - rd_map.delay_s[0])
    df = rd_map.doppler_hz[1] - rd_map.doppler_hz[0]
    independent = min(1.0, bandwidth_hz / fs) * min(1.0, df * rd_map.duration_s / rd_map.equivalent_noise_bandwidth)
    factor = f_distribution.isf(pfa, 2 * elements, 2 * elements * np.maximum(cells * independent, 1.0))
    peak = power == maximum_filter(power, size=inner, mode="constant")
    hits = np.argwhere(peak & (power > factor * noise) & (np.abs(rd_map.doppler_hz)[None, :] >= min_doppler_hz))
    hits = hits[np.argsort(-power[hits[:, 0], hits[:, 1]])][:max_detections]
    out = []
    for i, k in hits:
        di, dk = _vertex(power[max(i - 1, 0) : i + 2, k]), _vertex(power[i, max(k - 1, 0) : k + 2])
        snr = float(power[i, k] / noise[i, k]) * elements
        root = math.sqrt(2.0 * max(snr - elements, 1.0))
        out.append(
            Detection(
                float(rd_map.delay_s[i] + di / fs),
                float(rd_map.doppler_hz[k] + dk * df),
                10.0 * math.log10(snr),
                math.sqrt(12.0) / (2.0 * math.pi * bandwidth_hz * root),
                math.sqrt(12.0) / (2.0 * math.pi * rd_map.duration_s * root),
                np.atleast_1d(rd_map.values[i, k]).copy(),
            )
        )
    return out


def _vertex(p: np.ndarray) -> float:
    """Offset of a parabola's maximum through three log powers; 0 at the map's edge."""
    if p.size != 3 or np.any(p <= 0.0):  # noqa: PLR2004
        return 0.0
    a, b, c = np.log(p)
    curve = a - 2.0 * b + c
    return float(np.clip(0.5 * (a - c) / curve, -0.5, 0.5)) if curve < 0.0 else 0.0
