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
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import fft as sfft
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.signal import firwin, get_window, kaiserord, oaconvolve

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["Detection", "RangeDopplerMap", "cancel_clutter", "channel_filter", "detect_echoes", "detect_targets", "range_doppler"]

_WORKERS = 2
_BATCH_S = 0.1
_MIN_BLOCKS = 4
_PEER_DB = 10.0  # echoes this close to the strongest one are modelled together with it
_MAX_REFINEMENTS = 4
_SETTLED = 0.03  # resolution cells
_SETTLED_TURN = 0.1  # cells of Doppler or delay over the record
_MARGIN = 512  # samples around a section of the record that a fractional delay needs
_SEGMENTS = 128  # partial correlations of the focusing search
_MAX_SWEEP = 16.0  # largest Doppler change over the record in the search, in cells
_WHOLE = 0.45  # least part of the energy in the Doppler band of a turn that one turning target must explain; one of an equal pair has half
_TURNING = 3.0  # Doppler change over the record in cells from which that of the rate is fitted too
_MAX_WALK = 4.0  # largest delay change over the record in the search without carrier, in cells
_STOPBAND_DB = 80.0


def channel_filter(signal: np.ndarray, sample_rate_hz: float, *, pass_hz: float, stop_hz: float) -> np.ndarray:
    """Low-pass along the first axis, flat to ``pass_hz`` and 80 dB down from ``stop_hz`` (both one-sided), without delay.

    The surveillance and reference signals need the same filter: a neighbouring station in both correlates with itself, and the
    canceller, which models one propagation channel per reference, cannot remove two stations at once.
    """
    x = np.asarray(signal)
    stop_hz = min(stop_hz, 0.5 * sample_rate_hz)
    if not 0.0 < pass_hz < stop_hz:
        raise ValueError("need 0 < pass_hz < stop_hz, and pass_hz below half the sample rate")
    taps, beta = kaiserord(_STOPBAND_DB, (stop_hz - pass_hz) / (0.5 * sample_rate_hz))
    response = firwin(taps | 1, 0.5 * (pass_hz + stop_hz), window=("kaiser", beta), fs=sample_rate_hz)
    return oaconvolve(x, response.reshape(-1, *[1] * (x.ndim - 1)), mode="full", axes=0)[taps // 2 :][: x.shape[0]].astype(np.complex64)


def _pair(surveillance: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    y, x = np.asarray(surveillance), np.asarray(reference)
    single = y.ndim == 1
    y = y[:, None] if single else y
    if x.ndim != 1 or y.ndim != 2 or y.shape[0] != x.size:  # noqa: PLR2004
        raise ValueError("reference must be (N,) and surveillance (N,) or (N, M)")
    return y, x, single


def cancel_clutter(
    surveillance: np.ndarray, reference: np.ndarray, sample_rate_hz: float, *, max_delay_s: float, max_lead_s: float = 0.0, batch_s: float = _BATCH_S, loading: float = 1e-9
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
    power is summed over elements and the threshold follows the gamma distribution of that sum. Noise that the elements share,
    such as an interfering station, is decorrelated first; ``snapshot`` keeps the amplitudes as received.
    """
    from scipy.stats import f as f_distribution  # noqa: PLC0415 - scipy.stats is slow to import

    white = _whitened(rd_map, _whitening(rd_map))
    power, elements = white.power, _elements(white)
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
    return _measure(white, hits, noise, bandwidth_hz, rd_map.values)[:max_detections]


def _elements(rd_map: RangeDopplerMap) -> int:
    return 1 if rd_map.values.ndim == 2 else rd_map.values.shape[2]  # noqa: PLR2004


def _whitening(rd_map: RangeDopplerMap) -> np.ndarray:
    """Matrix ``(M, M)`` that makes the noise of the array elements independent at its mean level.

    An interferer arrives from one direction, so its noise adds up coherently and would exceed any threshold for independent
    elements. Echoes are left out of the covariance, judged with the covariance itself.
    """
    if _elements(rd_map) == 1:
        return np.ones((1, 1), dtype=np.complex64)
    z = rd_map.values.reshape(-1, rd_map.values.shape[2]).astype(np.complex128)
    keep = np.ones(len(z), dtype=bool)
    for _ in range(3):
        used = z[keep]
        values, vectors = np.linalg.eigh(used.T @ np.conj(used) / len(used))
        matrix = np.conj(vectors) / np.sqrt(np.maximum(values, 1e-12 * values[-1] + np.finfo(float).tiny))
        level = np.sum(np.abs(z @ matrix) ** 2, axis=1)
        keep = level <= 4.0 * np.median(level)
    return (matrix * math.sqrt(max(float(np.mean(values)), 0.0))).astype(np.complex64)


def _whitened(rd_map: RangeDopplerMap, matrix: np.ndarray) -> RangeDopplerMap:
    return rd_map if len(matrix) == 1 else replace(rd_map, values=(rd_map.values @ matrix).astype(np.complex64))


def _quality(snr: float, elements: int, bandwidth_hz: float, duration_s: float) -> dict[str, float]:
    """Level and thermal standard deviations of an echo whose summed power is ``snr`` times the noise of one element."""
    root = math.sqrt(2.0 * max(snr - elements, 1.0))
    scale = math.sqrt(12.0) / (2.0 * math.pi * root)
    return {"snr_db": 10.0 * math.log10(max(snr, np.finfo(float).tiny)), "delay_sigma_s": scale / bandwidth_hz, "doppler_sigma_hz": scale / duration_s}


def _measure(rd_map: RangeDopplerMap, hits: np.ndarray, noise: np.ndarray, bandwidth_hz: float, received: np.ndarray) -> list[Detection]:
    """Delay, Doppler and level of the map's peaks ``hits`` ``(K, 2)``, strongest first; ``received`` are the unwhitened values."""
    power, elements = rd_map.power, _elements(rd_map)
    step_s, df = rd_map.delay_s[1] - rd_map.delay_s[0], rd_map.doppler_hz[1] - rd_map.doppler_hz[0]
    out = []
    for i, k in hits[np.argsort(-power[hits[:, 0], hits[:, 1]])]:
        di, dk = _vertex(power[max(i - 1, 0) : i + 2, k]), _vertex(power[i, max(k - 1, 0) : k + 2])
        quality = _quality(float(power[i, k] / noise[i, k]) * elements, elements, bandwidth_hz, rd_map.duration_s)
        place = {"delay_s": float(rd_map.delay_s[i] + di * step_s), "doppler_hz": float(rd_map.doppler_hz[k] + dk * df)}
        out.append(Detection(**place, **quality, snapshot=np.atleast_1d(received[i, k]).copy()))
    return out


def _noise_level(rd_map: RangeDopplerMap) -> float:
    """Noise power summed over the elements, from the median of the whole map."""
    from scipy.special import gammaincinv  # noqa: PLC0415 - only needed here

    elements = _elements(rd_map)
    return max(float(np.median(rd_map.power)) * elements / float(gammaincinv(elements, 0.5)), np.finfo(float).tiny)


def _loud_echoes(rd_map: RangeDopplerMap, matrix: np.ndarray, bandwidth_hz: float, threshold_db: float, pfa: float) -> list[Detection]:
    """Peaks that stand out of the whole map's noise level, at any Doppler.

    A local estimate would not do: several echoes close together raise it for each other, and an echo that is missed here leaves
    its ghosts behind. The threshold is ``threshold_db`` over the noise of one element, but at least 3 dB over that for ``pfa``.
    """
    from scipy.special import gammainccinv  # noqa: PLC0415 - only needed here

    white = _whitened(rd_map, matrix)
    power, elements, noise = white.power, _elements(white), _noise_level(white)
    level = max(max(10.0 ** (0.1 * threshold_db), 2.0 * float(gammainccinv(elements, pfa))) * noise / elements, 10.0 ** (-0.1 * _PEER_DB) * float(power.max()))
    step_s, df = rd_map.delay_s[1] - rd_map.delay_s[0], rd_map.doppler_hz[1] - rd_map.doppler_hz[0]
    cell = (2 * math.ceil(0.5 / (bandwidth_hz * step_s)) + 1, 2 * math.ceil(0.5 / (rd_map.duration_s * df)) + 1)
    hits = np.argwhere((power > level) & (power == maximum_filter(power, size=cell, mode="constant")))
    return _measure(white, hits, np.full_like(power, noise), bandwidth_hz, rd_map.values)


def _vertex(p: np.ndarray) -> float:
    """Offset of a parabola's maximum through three log powers; 0 at the map's edge."""
    if p.size != 3 or np.any(p <= 0.0):  # noqa: PLR2004
        return 0.0
    a, b, c = np.log(p)
    curve = a - 2.0 * b + c
    return float(np.clip(0.5 * (a - c) / curve, -0.5, 0.5)) if curve < 0.0 else 0.0


def detect_echoes(
    surveillance: np.ndarray,
    reference: np.ndarray,
    sample_rate_hz: float,
    *,
    clutter: Mapping[str, float],
    max_delay_s: float,
    max_doppler_hz: float,
    bandwidth_hz: float,
    carrier_hz: float | None = None,
    pfa: float = 1e-6,
    guard: tuple[int, int] = (3, 6),
    training: tuple[int, int] = (12, 24),
    min_doppler_hz: float = 0.0,
    max_detections: int = 50,
    strong_db: float = 16.0,
    max_strong: int = 16,
    doppler_period_hz: float = math.inf,
) -> list[Detection]:
    """Clutter cancellation and detection that is not misled by the ambiguities of the waveform, strongest echo first.

    A pilot tone or a periodic pilot pattern repeats every echo at other delays and Dopplers, some 20 to 30 dB down. Echoes above
    ``strong_db`` are therefore modelled as delayed, Doppler-shifted copies of the reference, fitted jointly by least squares
    and removed before the next search, so that neither their ghosts nor their sidelobes remain (the multistage idea of Colone et
    al.). The model follows a target whose Doppler changes during the record; the Doppler reported is that of the middle. A
    candidate that the joint fit does not need is a ghost itself and is dropped, and so is one within the Doppler sweep of a
    turning target if it is 10 dB weaker. Strong echoes below ``min_doppler_hz`` are removed as well but not reported, and at most
    ``max_strong`` echoes are modelled. The ``snapshot`` of a modelled echo is free of the others.

    Dopplers that differ by ``doppler_period_hz``, the burst rate of an illuminator that transmits in bursts, belong to the same
    echo and are given within half of it around 0; without ``carrier_hz`` the delay is that of the middle of the record. The other
    arguments are those of :func:`cancel_clutter` (as ``clutter``), :func:`range_doppler` and :func:`detect_targets`.
    """
    y, x, _ = _pair(surveillance, reference)
    clean = cancel_clutter(y, x, sample_rate_hz, **clutter)
    grid: dict[str, Any] = {"max_delay_s": max_delay_s, "max_doppler_hz": max_doppler_hz, "carrier_hz": carrier_hz}
    strong: list[_Echo] = []
    model = _JointFit(clean)
    left, span = clean, x.size / sample_rate_hz
    while True:  # every pass models at least one echo
        rd = range_doppler(left, x, sample_rate_hz, **grid)
        matrix = _whitening(rd)
        loud = _loud_echoes(rd, matrix, bandwidth_hz, strong_db, pfa)[: max_strong - len(strong)]
        if not loud:
            break
        cell = (1.0 / bandwidth_hz, 1.5 / rd.duration_s, doppler_period_hz)
        reach = ((2.0 if carrier_hz else 0.5 * _MAX_WALK + 2.0) * cell[0], (0.5 * _MAX_SWEEP + 1.0) / span, doppler_period_hz)  # of _focus
        added: list[_Echo] = []
        clear = left @ matrix
        for i, d in enumerate(loud):
            # A sidelobe of a stronger echo, or a peak from which the focusing would move onto it, waits until that one is removed
            if any(_beside(d, s, math.inf, *cell[1:]) or _beside(d, s, *reach) for s in loud[:i]) or any(e.covers(d, 2.0 * cell[0], *cell[1:], span) for e in added):
                continue
            slow = _slow_origin(clear, x, sample_rate_hz, d, carrier_hz, clutter)
            echo = _focus(clear, x, sample_rate_hz, d, carrier_hz, bandwidth_hz) if slow is None else _Echo(slow)
            added.append(replace(echo, patch=any(e.leaves(slow or d, *cell, span) for e in strong), matrix=matrix))
        moved = list(range(len(strong), len(strong) + len(added)))
        strong += added
        single = [k for k, e in enumerate(strong) if not any(e.covers(s.seen, *cell, span) or s.covers(e.seen, *cell, span) for s in strong if s is not e)]
        for step in range(_MAX_REFINEMENTS + 1):
            for k in moved:
                model.put(k, cancel_clutter(_echo_basis(x, sample_rate_hz, strong[k], carrier_hz), x, sample_rate_hz, **clutter))
            weights = model.solve()
            better = {k: _refined(strong[k], weights[k] @ matrix, sample_rate_hz, span, bandwidth_hz, carrier_hz) for k in single}
            moved = [k for k, echo in better.items() if echo is not None]
            last = not moved or step == _MAX_REFINEMENTS  # the fit is that of the echoes as they are now
            for k, echo in better.items():
                strong[k] = replace(strong[k] if last or echo is None else echo, settled=echo is None)
            if last:
                break
        left = model.residual(weights)
    noise, energy = _noise_level(_whitened(rd, matrix)) / y.shape[1], float(np.sum(np.abs(x) ** 2))
    found: list[_Echo] = []
    for k, echo in enumerate(strong):
        own = model.part(k, weights)
        if not echo.patch and np.sum(np.abs(own @ echo.matrix) ** 2) / energy >= 0.25 * np.sum(np.abs(echo.seen.snapshot @ echo.matrix) ** 2):
            snapshot = model.amplitude(k, left + own)  # the map in which it was found still held the sidelobes of all others
            level = float(np.sum(np.abs(snapshot @ matrix) ** 2)) / noise * model.energy(k) / energy  # what the canceller left of it
            found.append(replace(echo, seen=replace(echo.seen, snapshot=snapshot, **_quality(level, y.shape[1], bandwidth_hz, rd.duration_s))))
    found += [_Echo(d) for d in detect_targets(rd, bandwidth_hz=bandwidth_hz, pfa=pfa, guard=guard, training=training, max_detections=4 * max_detections)]
    bin_hz = float(rd.doppler_hz[1] - rd.doppler_hz[0])
    found = sorted((e for e in found if abs(e.seen.doppler_hz) >= min_doppler_hz - 0.5 * bin_hz), key=lambda e: -e.seen.snr_db)
    box = (max(guard[0] / sample_rate_hz, 1.0 / bandwidth_hz), max(guard[1] * bin_hz, 1.5 / rd.duration_s), doppler_period_hz, span)
    kept = [e.seen for i, e in enumerate(found) if not any(s.covers(e.seen, *box) and e.seen.snr_db < s.seen.snr_db - _PEER_DB for s in found[:i])]
    return [replace(d, doppler_hz=math.remainder(d.doppler_hz, doppler_period_hz)) for d in kept[:max_detections]]


_COLUMNS = 6


def _beside(a: Detection, b: Detection, delay_s: float, doppler_hz: float, period_hz: float) -> bool:
    return abs(a.delay_s - b.delay_s) <= delay_s and abs(math.remainder(a.doppler_hz - b.doppler_hz, period_hz)) <= doppler_hz


@dataclass(frozen=True)
class _Echo:
    """A modelled echo: Doppler rate (Hz/s) at the middle of the record, its change (Hz/s^2) and, without carrier, the delay change.

    A ``patch`` is what an unresolved neighbour or a manoeuvre leaves of another echo: modelled as well, but not reported.
    ``matrix`` whitens the map in which the echo was found, and ``settled`` tells that the fit has no more corrections to it.
    """

    seen: Detection
    rate_hz_s: float = 0.0
    jerk_hz_s2: float = 0.0
    walk_s: float = 0.0
    patch: bool = False
    settled: bool = False
    matrix: np.ndarray | None = None

    def covers(self, d: Detection, delay_s: float, doppler_hz: float, period_hz: float, span_s: float) -> bool:
        """Whether ``d`` lies within the given distance of the cells that this echo sweeps during the record."""
        return _beside(d, self.seen, delay_s + 0.5 * abs(self.walk_s), doppler_hz + 0.5 * abs(self.rate_hz_s) * span_s, period_hz)

    def leaves(self, d: Detection, delay_s: float, doppler_hz: float, period_hz: float, span_s: float) -> bool:
        """Whether a peak ``d`` that remains after this echo's removal belongs to it: beside its centre, or weak within its sweep."""
        near = _beside(d, self.seen, delay_s, doppler_hz, period_hz)
        too_fast = abs(self.rate_hz_s) * span_s**2 >= _MAX_SWEEP - 1.0 and not self.settled  # beyond the search: a poor model
        return near or ((too_fast or d.snr_db < self.seen.snr_db - _PEER_DB) and self.covers(d, delay_s, doppler_hz, period_hz, span_s))


class _JointFit:
    """Least-squares fit of all echo models to the data. An echo that moves costs only its own products."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = data
        self._blocks: list[np.ndarray] = []
        self._gram = np.zeros((0, 0), dtype=np.complex128)
        self._cross = np.zeros((0, data.shape[1]), dtype=np.complex128)

    def put(self, k: int, block: np.ndarray) -> None:
        """Set or append the columns of echo ``k``."""
        if k == len(self._blocks):
            self._blocks.append(block)
            self._gram = np.pad(self._gram, (0, _COLUMNS))
            self._cross = np.pad(self._cross, ((0, _COLUMNS), (0, 0)))
        self._blocks[k] = block
        rows, turned = slice(_COLUMNS * k, _COLUMNS * (k + 1)), np.conj(block.T)
        self._cross[rows] = turned @ self._data
        for j, other in enumerate(self._blocks):
            columns = slice(_COLUMNS * j, _COLUMNS * (j + 1))
            self._gram[rows, columns] = turned @ other
            self._gram[columns, rows] = np.conj(self._gram[rows, columns].T)

    def solve(self) -> np.ndarray:
        """Weights ``(K, columns, M)`` from the normal equations with unit columns; directions without energy are left out."""
        energy = np.diag(self._gram).real
        scale = np.sqrt(np.where(energy > 0.0, energy, 1.0))  # an unused column must not turn rounding errors into a weight
        values, vectors = np.linalg.eigh(self._gram / np.outer(scale, scale))
        use = values > 1e-4 * values[-1]
        weights = (vectors[:, use] / values[use]) @ (np.conj(vectors[:, use].T) @ (self._cross / scale[:, None])) / scale[:, None]
        return weights.reshape(len(self._blocks), _COLUMNS, -1).astype(np.complex64)

    def part(self, k: int, weights: np.ndarray) -> np.ndarray:
        """Fitted signal of echo ``k``."""
        return self._blocks[k] @ weights[k]

    def amplitude(self, k: int, signal: np.ndarray) -> np.ndarray:
        """Amplitude ``(M,)`` of echo ``k`` in ``signal``, from its first column alone."""
        copy = self._blocks[k][:, 0]
        return np.conj(copy) @ signal / self.energy(k)

    def energy(self, k: int) -> float:
        """Energy of the unit echo ``k`` after cancellation, next to nothing in the clutter notch."""
        return max(float(self._gram[_COLUMNS * k, _COLUMNS * k].real), np.finfo(np.float32).tiny)

    def residual(self, weights: np.ndarray) -> np.ndarray:
        """Data without all fitted echoes."""
        left = self._data.copy()
        for k in range(len(self._blocks)):
            left -= self.part(k, weights)
        return left


def _echo_basis(x: np.ndarray, fs: float, echo: _Echo, carrier_hz: float | None) -> np.ndarray:
    """Unit echo and its first-order changes with Doppler, Doppler rate, delay, delay rate and change of the Doppler rate ``(N, 6)``.

    They absorb estimation errors, the extent of the target and the turning of its line of sight. With ``carrier_hz`` the range
    walk follows from the Doppler and the delay is that of the first sample; without it is ``walk_s`` about the middle.
    """
    n, d = x.size, echo.seen
    t = np.arange(n) / fs
    walk_s, origin = (-d.doppler_hz / carrier_hz * t[-1], 0.0) if carrier_hz else (echo.walk_s, 0.5)
    copy, slope = np.empty(n, dtype=np.complex128), np.empty(n, dtype=np.complex128)
    late = math.ceil((d.delay_s + abs(walk_s)) * fs) + 64
    edges = np.linspace(0, n, max(1, math.ceil(8.0 * abs(walk_s) * fs)) + 1).astype(int)
    for a, b in pairwise(edges):  # linear interpolation between copies at most an eighth of a sample apart
        first, last = max(a - late - _MARGIN, 0), min(b + _MARGIN, n)
        piece = x[first:last].astype(np.complex128)
        ramp = np.sin(0.5 * np.pi * (np.arange(_MARGIN) + 0.5) / _MARGIN) ** 2  # a hard cut would ring in the delayed copy
        if first > 0:
            piece[:_MARGIN] *= ramp
        if last < n:
            piece[-_MARGIN:] *= ramp[::-1]
        size = sfft.next_fast_len(piece.size + late)
        spectrum, f = sfft.fft(piece, size, workers=_WORKERS), sfft.fftfreq(size, 1.0 / fs)
        towards = (np.arange(a, b) - a) / (b - a)
        copy[a:b] = slope[a:b] = 0.0
        for node, weight in ((a, 1.0 - towards), (b, towards)):
            moved = spectrum * np.exp(-2j * np.pi * f * (d.delay_s + walk_s * (node / n - origin)))
            copy[a:b] += weight * sfft.ifft(moved, workers=_WORKERS)[a - first : b - first]
            slope[a:b] += weight * sfft.ifft(moved * (-2j * np.pi * f / fs), workers=_WORKERS)[a - first : b - first]
    late = t - 0.5 * t[-1]
    turn = np.exp(2j * np.pi * (d.doppler_hz * t + echo.rate_hz_s * late**2 / 2.0 + echo.jerk_hz_s2 * late**3 / 6.0))
    centred = 2.0 * t / t[-1] - 1.0
    copy, slope = copy * turn, slope * turn
    bend = (centred**3 - 0.6 * centred) * copy if abs(echo.rate_hz_s) * t[-1] ** 2 >= _TURNING else np.zeros_like(copy)  # it would absorb close neighbours
    return np.stack([copy, centred * copy, (centred**2 - 1.0 / 3.0) * copy, slope, centred * slope, bend], axis=1).astype(np.complex64)


def _slow_origin(left: np.ndarray, x: np.ndarray, fs: float, seen: Detection, carrier_hz: float | None, clutter: Mapping[str, float]) -> Detection | None:
    """The echo in the clutter notch of which a map peak is only a remnant, or ``None`` if the peak is an echo of its own.

    The canceller removes most of a slow echo in each batch separately. What is left jumps from batch to batch and peaks at the
    echo's Doppler plus multiples of the batch rate, the nearest ones first.
    """
    batch_rate = max(1, x.size // min(round(clutter.get("batch_s", _BATCH_S) * fs), x.size)) * fs / x.size
    if seen.delay_s > clutter["max_delay_s"] or not 0.25 * batch_rate < abs(seen.doppler_hz) <= 1.5 * batch_rate:
        return None
    slow = replace(seen, doppler_hz=seen.doppler_hz - math.copysign(batch_rate, seen.doppler_hz))
    gains = []
    for d in (seen, slow):
        copy = cancel_clutter(_echo_basis(x, fs, _Echo(d), carrier_hz)[:, 0], x, fs, **clutter)
        gains.append(float(np.sum(np.abs(np.conj(copy) @ left) ** 2)) / max(float(np.sum(np.abs(copy) ** 2)), np.finfo(np.float32).tiny))
    return slow if gains[1] > gains[0] else None


def _focus(left: np.ndarray, x: np.ndarray, fs: float, seen: Detection, carrier_hz: float | None, bandwidth_hz: float) -> _Echo:
    """Doppler rate and, without carrier, delay change that focus a map peak best, from correlations over parts of the record.

    The first-order terms of the fit only converge within about a cell, and the peak of a manoeuvring target may lie several
    cells off its Doppler in the middle of the record.
    """
    span = x.size / fs
    start = _Echo(seen)
    step = x.size // _SEGMENTS
    if step == 0:
        return start
    copy = _echo_basis(x, fs, start, carrier_hz)[:, 0]
    u = (np.arange(_SEGMENTS) + 0.5) / _SEGMENTS - 0.5
    reach = 0 if carrier_hz else math.ceil((0.5 * _MAX_WALK + 0.5) * fs / bandwidth_hz) + 8
    lags = np.arange(-reach, reach + 1)
    parts = np.stack([(np.conj(np.roll(copy, lag))[: _SEGMENTS * step, None] * left[: _SEGMENTS * step]).reshape(_SEGMENTS, step, -1).sum(axis=1) for lag in lags])
    sweeps = np.arange(-_MAX_SWEEP, _MAX_SWEEP + 0.25, 0.5)
    bins = 8 * _SEGMENTS
    shift = np.fft.fftfreq(bins, 1.0 / _SEGMENTS)
    possible = np.abs(shift)[None] <= 0.5 * np.abs(sweeps)[:, None] + 1.0
    chirps = np.exp(-1j * np.pi * sweeps[:, None] * u**2)[..., None]
    walks = [(0.0, 0.0)] if carrier_hz else [(w, q) for w in np.arange(-_MAX_WALK, _MAX_WALK + 0.5).tolist() for q in (0.0, -0.5, 0.5)]
    best, choice = 0.0, start
    for walk, offset in walks:  # in resolution cells
        part = np.einsum("ls,lsm->sm", np.sinc((walk * u + offset) * fs / bandwidth_hz - lags[:, None]), parts)
        power = np.sum(np.abs(np.fft.fft(part[None] * chirps, bins, axis=1)) ** 2, axis=-1)
        level = np.where(possible, power, 0.0)
        # Several targets in a row look like one that turns, but a single turn does not focus all of them. At the end of the
        # search nothing can be said, since the target may turn faster than that.
        plain, middle = power[sweeps == 0.0][0], shift[np.argmax(level, axis=1)]
        held = (np.abs(shift[None] - middle[:, None]) <= 0.5 * np.abs(sweeps)[:, None] + 1.5) @ np.maximum(plain - np.median(plain), 0.0) * _SEGMENTS / bins
        level[(sweeps != 0.0) & (np.abs(sweeps) < _MAX_SWEEP - 1.0) & (level.max(axis=1) < _WHOLE * held)] = 0.0
        level[sweeps != 0.0] /= 1.6  # two close targets are more likely than a manoeuvre that gains little
        level /= 1.0 if walk == offset == 0.0 else 1.02
        i, k = np.unravel_index(np.argmax(level), level.shape)
        if level[i, k] > best:
            best = level[i, k]
            turned = sweeps[i] != 0.0
            place = replace(seen, delay_s=max(seen.delay_s + offset / bandwidth_hz, 0.0), doppler_hz=seen.doppler_hz + (float(shift[k]) / span if turned else 0.0))
            choice = _Echo(place, float(sweeps[i]) / span**2, walk_s=walk / bandwidth_hz)
    return choice


def _refined(echo: _Echo, weights: np.ndarray, fs: float, span_s: float, bandwidth_hz: float, carrier_hz: float | None) -> _Echo | None:
    """The echo moved by the errors that its fitted first-order terms ``(6, M)`` show, or ``None`` if they are negligible.

    A step is at most half a cell in delay and Doppler, one cell over the record in their rates and six in the change of the rate.
    """
    own = float(np.sum(np.abs(weights[0]) ** 2))
    if own == 0.0:
        return None
    ratio = np.conj(weights[0]) @ weights.T / own
    delay, doppler = ratio[3].real / fs * bandwidth_hz, ratio[1].imag / np.pi  # resolution cells
    sweep, walk = 4.0 * ratio[2].imag / np.pi, 0.0 if carrier_hz else 2.0 * ratio[4].real / fs * bandwidth_hz
    bend = 24.0 * ratio[5].imag / np.pi  # cells per record squared: a sixth of the phase effect of ``sweep``
    if max(abs(delay), abs(doppler)) <= _SETTLED and max(abs(sweep), abs(walk), abs(bend) / 6.0) <= _SETTLED_TURN:
        return None
    bend = float(np.clip(bend, -6.0, 6.0))
    doppler -= bend / 40.0  # the fitted cubic has no slope on average, ``jerk_hz_s2`` none in the middle
    delay, doppler = (float(np.clip(v, -0.5, 0.5)) for v in (delay, doppler))
    sweep, walk = (float(np.clip(v, -1.0, 1.0)) for v in (sweep, walk))
    d = echo.seen
    seen = replace(d, delay_s=max(d.delay_s + delay / bandwidth_hz, 0.0), doppler_hz=d.doppler_hz + doppler / span_s)
    return replace(echo, seen=seen, rate_hz_s=echo.rate_hz_s + sweep / span_s**2, jerk_hz_s2=echo.jerk_hz_s2 + bend / span_s**3, walk_s=echo.walk_s + walk / bandwidth_hz)
