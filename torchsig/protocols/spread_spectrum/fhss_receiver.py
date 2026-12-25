"""Frequency-hopping receivers: hop detection, de-interleaving of emitters, dehopped demodulation and time delay.

Sample ``n`` of every ``iq`` argument is taken at ``n / sample_rate_hz`` and 0 Hz is ``center_hz``. Hop tables passed in
need the fields ``start_s``, ``stop_s`` and ``carrier_hz``, so both transmitter truth (:meth:`HopWaveform.table`) and
the output of :func:`detect_hops` work.

Phase and delay
---------------
Hop ``k`` at RF ``f_k`` delayed by ``tau`` arrives with phase ``-2*pi*f_k*tau``. Differencing two receivers removes the
transmitter's phase, whatever it does between hops, so *time difference* of arrival can always be combined over a wide
hop set provided each receiver keeps its own phase across hops (one wideband digitiser, or a retuned receiver with
phase memory). Measuring *time* of arrival against a replica compares with the transmitter's own phase, and then hop
phases must be predictable (``coherent`` or ``continuous`` synthesiser); random hop phase destroys the synthetic
bandwidth. :func:`hop_delays` plus :func:`synthetic_bandwidth_delay` cover both cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise, product
from math import ceil
from typing import TYPE_CHECKING

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import binary_closing, label
from scipy.signal import firwin, oaconvolve
from scipy.special import xlogy
from scipy.stats import chi2

from torchsig.protocols.spread_spectrum import _pulses
from torchsig.protocols.spread_spectrum.dsss import psk_bits
from torchsig.protocols.spread_spectrum.dsss_receiver import sample_at

if TYPE_CHECKING:
    from torchsig.protocols.spread_spectrum.fhss import HopModulation

__all__ = [
    "DELAY_DTYPE",
    "DETECTION_DTYPE",
    "EmitterEstimate",
    "SyntheticDelay",
    "demodulate_hop",
    "demodulate_hops",
    "detect_hops",
    "estimate_channel_raster",
    "estimate_hop_period",
    "extract_hop",
    "hop_delays",
    "hop_transient_hz",
    "sort_hops",
    "synthetic_bandwidth_delay",
]

DETECTION_DTYPE = np.dtype([("start_s", "f8"), ("stop_s", "f8"), ("carrier_hz", "f8"), ("bandwidth_hz", "f8"), ("snr_db", "f8")])
DELAY_DTYPE = np.dtype([("carrier_hz", "f8"), ("delay_s", "f8"), ("phasor", "c16"), ("coherence", "f8")])
_TWO_PI = 2.0 * np.pi
_PROFILE_BINS = 64


def extract_hop(iq: np.ndarray, sample_rate_hz: float, offset_hz: float, start_s: float, stop_s: float, bandwidth_hz: float) -> tuple[np.ndarray, float, float]:
    """Mix ``offset_hz`` to zero (phase referenced to time zero), low-pass and decimate one time interval.

    Returns ``(samples, rate_hz, first_sample_time_s)``. The output is flat over ``bandwidth_hz`` and oversampled at least
    four times when the input allows it. Times outside ``iq`` read as zeros.
    """
    fs = float(sample_rate_hz)
    a = int(np.floor(start_s * fs))
    x, rate = _extract(iq, fs, offset_hz, a, (stop_s - start_s) * fs, bandwidth_hz)
    return x, rate, a / fs


def _extract(iq: np.ndarray, fs: float, offset_hz: float, a: int, length: float, bandwidth_hz: float) -> tuple[np.ndarray, float]:
    """:func:`extract_hop` from sample index ``a`` over ``length`` input samples."""
    d = max(1, int(fs / (4.0 * bandwidth_hz)))
    count = ceil(length / d) + 1
    half = 8 * d if d > 1 else 0
    idx = np.arange(a - half, a + (count - 1) * d + half + 1)
    x = np.zeros(idx.size, dtype=np.complex128)
    ok = (idx >= 0) & (idx < len(iq))
    x[ok] = np.asarray(iq)[idx[ok]]
    x *= np.exp(-1j * _TWO_PI * np.mod(idx * (offset_hz / fs), 1.0))
    if d > 1:
        x = oaconvolve(x, firwin(2 * half + 1, 0.8 / d), mode="valid")[::d]  # pass 0.32, stop 0.5 of the output rate
    return x, fs / d


# ---------------------------------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------------------------------


def detect_hops(
    iq: np.ndarray, sample_rate_hz: float, center_hz: float, *, resolution_hz: float, min_duration_s: float, pfa: float = 1e-5, merge_hz: float = 0.0, max_occupancy: float = 0.5
) -> np.ndarray:
    """Blind hop detection: Hann spectrogram, per-bin noise floor, threshold, connected regions, edge refinement.

    Args:
        iq: Complex baseband.
        sample_rate_hz: Rate of ``iq``.
        center_hz: RF frequency of 0 Hz.
        resolution_hz: Bin width; best near the hop bandwidth divided by two or three.
        min_duration_s: Shorter regions are discarded (interference spikes, false cells).
        pfa: False-alarm probability of one spectrogram cell in noise.
        merge_hz: Bridge gaps of this width inside one hop (wide-shift FSK shows two separate tones).
        max_occupancy: Largest fraction of time any bin may be occupied; sets the quantile used for the noise floor.

    Returns:
        ``DETECTION_DTYPE`` rows sorted by start. Edges are half-power crossings; ``carrier_hz`` is the
        midpoint of the upper and lower instantaneous frequencies.
        Hops on adjacent channels that touch in time without a guard merge into one region.
    """
    fs = float(sample_rate_hz)
    n = max(8, 2 * round(0.5 * fs / resolution_hz))
    step = max(1, n // 4)
    window = np.hanning(n + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(iq), n)[::step]
    power = np.abs(sfft.fftshift(sfft.fft(frames * window, axis=1), axes=1)) ** 2
    q = 0.5 * (1.0 - max_occupancy)
    # median of the noise-only cells when the bin is occupied for max_occupancy of the time; reads up to 4 dB high then
    floor = np.quantile(power, q, axis=0) / -np.log1p(-q)
    floor = np.maximum(floor, 1e-3 * np.median(floor) + np.finfo(float).tiny)
    hit = power > -np.log(pfa) * floor
    bridge = ceil(merge_hz * n / fs)
    if bridge > 1:
        hit |= binary_closing(hit, structure=np.ones((1, bridge + 1)))
    regions, count = label(hit, structure=np.ones((3, 3)))
    rows, cols = np.nonzero(hit)
    tag = regions[rows, cols]
    order = np.argsort(tag, kind="stable")
    rows, cols, tag = rows[order], cols[order], tag[order]
    cuts = np.searchsorted(tag, np.arange(1, count + 2))
    out = []
    for a, b in pairwise(cuts):
        r, c = rows[a:b], cols[a:b]
        t0, t1 = r.min() * step, r.max() * step + n
        if (t1 - t0 - n) / fs < min_duration_s - n / fs or b - a < 3:  # noqa: PLR2004
            continue
        weight = np.maximum(power[r, c] - floor[c], 0.0)
        centroid = (float(np.sum(weight * c) / np.sum(weight)) - n / 2) * fs / n
        width = float(c.max() - c.min() + 1) * fs / n
        row = _refine(iq, fs, centroid, width, t0 / fs, t1 / fs, resolution_hz)
        if row is not None and row[1] - row[0] >= min_duration_s:
            out.append((row[0], row[1], center_hz + row[2], width, row[3]))
    return np.sort(np.array(out, dtype=DETECTION_DTYPE), order="start_s")


def _refine(iq: np.ndarray, fs: float, offset: float, width: float, t0: float, t1: float, resolution: float) -> tuple[float, float, float, float] | None:
    """Half-power edges and centroid from the band-limited envelope."""
    pad = 2.0 / resolution
    x, rate, first = extract_hop(iq, fs, offset, t0 - pad, t1 + pad, width)
    span = max(1, round(rate / width))
    envelope = np.convolve(np.abs(x) ** 2, np.ones(span) / span, mode="same")
    inside = np.zeros(x.size, dtype=bool)
    lo, hi = int((t0 + 0.25 * (t1 - t0) - first) * rate), int((t0 + 0.75 * (t1 - t0) - first) * rate) + 1
    inside[lo:hi] = True
    level = float(np.median(envelope[lo:hi]))
    outside = np.concatenate([envelope[: max(1, int(0.5 * pad * rate))], envelope[-max(1, int(0.5 * pad * rate)) :]])
    noise = float(np.median(outside[outside > 0.0])) if np.any(outside > 0.0) else 0.0
    above = envelope > 0.5 * (level + noise)
    middle = (lo + hi) // 2
    gap = np.flatnonzero(~above)
    left, right = gap[gap < middle], gap[gap > middle]
    if level <= noise:
        return None
    reach = round(8.0 * rate / width)  # shorter dips are data transitions or noise, not edges
    i0 = _edge(above, left[::-1], reach, -1) if left.size else 0
    i1 = _edge(above, right, reach, 1) if right.size else x.size
    core = x[i0:i1]
    if core.size < 4:  # noqa: PLR2004
        return None
    snr = float(10.0 * np.log10((level - noise) / max(noise, 1e-300)))
    return first + i0 / rate, first + i1 / rate, offset + _center_frequency(core, rate, span), snr


def _center_frequency(x: np.ndarray, rate: float, lag: int) -> float:
    """Midpoint between the mean upper and mean lower instantaneous frequency.

    Unlike the power centroid it does not move with the balance of ones and zeros in an FSK burst.
    """
    lag = min(lag, x.size // 2)
    turn = x[lag:] * np.conj(x[:-lag])
    mean = np.angle(np.sum(turn))
    f = np.angle(turn * np.exp(-1j * mean)) * rate / (_TWO_PI * lag)
    w = np.abs(turn)
    middle = 0.0
    for _ in range(4):
        up = f > middle
        if up.all() or not up.any():
            break
        middle = 0.5 * (np.average(f[up], weights=w[up]) + np.average(f[~up], weights=w[~up]))
    return float(mean * rate / (_TWO_PI * lag) + middle)


def _edge(above: np.ndarray, gaps: np.ndarray, reach: int, sign: int) -> int:
    """First gap sample (moving outwards) that starts ``reach`` samples mostly below threshold."""
    for g in gaps:
        nxt = above[max(0, g - reach) : g + 1] if sign < 0 else above[g : g + reach]
        if np.mean(nxt) < 0.2:  # noqa: PLR2004
            return int(g + 1 if sign < 0 else g)
    return 0 if sign < 0 else above.size


def _fold(values: np.ndarray, low: float, high: float) -> tuple[float, float, float]:
    """Period in ``[low, high]`` that best aligns ``values``: ``(period, offset, resultant)``. Prefers the longest period."""
    v = np.asarray(values, dtype=np.float64)
    v0, span = v.min(), np.ptp(v)
    if v.size < 3 or span <= 0.0:  # noqa: PLR2004
        raise ValueError("need at least three distinct values")
    freq = np.arange(max(1.0 / high, 2.0 / span), 1.0 / low + 0.125 / span, 0.125 / span)
    r = np.empty(freq.size)
    for a in range(0, freq.size, 4096):
        r[a : a + 4096] = np.abs(np.mean(np.exp(1j * _TWO_PI * np.outer(freq[a : a + 4096], v - v0)), axis=1))
    k = int(np.argmax(r > 0.95 * r.max()))
    while k + 1 < r.size and r[k + 1] > r[k]:
        k += 1
    f = float(freq[k])
    for scale in (0.02, 0.0004):
        fine = f + scale / span * np.arange(-10, 11)
        f = float(fine[np.argmax(np.abs(np.sum(np.exp(1j * _TWO_PI * np.outer(fine, v - v0)), axis=1)))])
    z = np.mean(np.exp(1j * _TWO_PI * f * (v - v0)))
    return 1.0 / f, float(v0 + np.angle(z) / (_TWO_PI * f)), float(np.abs(z))


_HARMONICS = 8


def _on_clock(v: np.ndarray, period: float, tolerance: float) -> tuple[int, float]:
    """Largest number of times inside one ``2 * tolerance`` window of the folded time axis, and where that window starts."""
    phase = np.sort(np.mod(v, period))
    count = np.searchsorted(np.concatenate([phase, phase + period]), phase + 2.0 * tolerance, side="right") - np.arange(v.size)
    k = int(np.argmax(count))
    return int(count[k]), float(phase[k])


def _fills_slots(slot: np.ndarray, longest: int) -> bool:
    """G-test that occupied slots are spread evenly over the classes modulo 2 ... ``longest``.

    Several slow hoppers that happen to fit one faster clock leave some classes empty and fail.
    """
    for k in range(2, min(longest, slot.size // 3) + 1):
        c = np.bincount(slot % k, minlength=k)
        if chi2.sf(2.0 * np.sum(xlogy(c, c * k / slot.size)), k - 1) < 1e-4:  # noqa: PLR2004
            return False
    return True


def _dominant_clock(start: np.ndarray, low: float, high: float, tolerance: float) -> tuple[np.ndarray, float]:
    """``(mask, period)`` of the most significant hop clock among start times; an empty mask when nothing beats chance.

    Candidate periods maximise the summed power of the first eight harmonics of the start-time spectrum (the Z^2_m
    statistic, Buccheri et al. 1983), which unlike one harmonic does not cancel when emitters share a period. Each is
    scored by the Poisson log-likelihood ratio of its fullest phase window: a multiple of the true period loses hits and
    a sub-multiple gains chance hits, so the true period scores highest. Candidates that leave whole slot classes empty
    are skipped (`_fills_slots`).
    """
    v = start - start.min()
    span = float(v.max())
    none = np.zeros(start.size, dtype=bool)
    if span <= 2.0 * low:
        return none, 0.0
    df, dt = 0.25 / (_HARMONICS * span), low / (4 * _HARMONICS)
    nfft = sfft.next_fast_len(int(np.ceil(1.0 / (df * dt))), real=True)
    df = 1.0 / (nfft * dt)
    power = np.abs(sfft.rfft(np.bincount(np.round(v / dt).astype(np.int64)).astype(np.float64), nfft)) ** 2
    k = np.arange(int(np.ceil(max(1.0 / high, 2.0 / span) / df)), int(1.0 / (low * df)) + 1)
    z = np.sum([power[h * k] for h in range(1, _HARMONICS + 1)], axis=0)
    peak = np.flatnonzero((z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:])) + 1
    peak = peak[np.argsort(z[peak])[::-1][:64]]
    trials = v.size * span / tolerance  # windows times distinguishable periods, an upper bound
    ranked = []
    for f in df * k[peak]:
        step = tolerance * f / span
        best = (0.0, 0.0, 1.0)
        for fine in f + step * np.arange(-np.ceil(df / step), np.ceil(df / step) + 1):
            hits, phase = _on_clock(v, 1.0 / fine, tolerance)
            chance = 2.0 * tolerance * fine * v.size
            if hits > chance:
                best = max(best, (float(hits * np.log(hits / chance) - hits + chance), phase, 1.0 / float(fine)))
        ranked.append(best)
    for score, phase, period in sorted(ranked, reverse=True):
        if score < np.log(trials / 1e-3):
            break
        member = np.mod(v - phase + 1e-12, period) <= 2.0 * tolerance + 2e-12
        if _fills_slots(np.floor((v[member] - phase + 1e-12) / period).astype(np.int64), int(high / period)):
            return member, period
    return none, 0.0


def estimate_hop_period(start_s: np.ndarray, *, min_period_s: float, max_period_s: float) -> tuple[float, float, float]:
    """Hop period, epoch and phase-locking value (1 = every start on the grid) from hop start times; missing hops are fine."""
    return _fold(start_s, min_period_s, max_period_s)


def estimate_channel_raster(carrier_hz: np.ndarray, *, min_spacing_hz: float, max_spacing_hz: float) -> tuple[float, float, np.ndarray]:
    """Channel spacing, raster origin and the sorted occupied channel numbers (relative to the lowest) of a hop set."""
    spacing, origin, _ = _fold(carrier_hz, min_spacing_hz, max_spacing_hz)
    index = np.unique(np.round((np.asarray(carrier_hz) - origin) / spacing).astype(np.int64))
    return spacing, origin + spacing * float(index[0]), index - index[0]


# ---------------------------------------------------------------------------------------------------------------------
# Sorting hops to emitters
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EmitterEstimate:
    """One sorted hopper. ``offset_ppm`` is its carrier error against the given channel raster (NaN without a raster)."""

    period_s: float
    epoch_s: float
    offset_ppm: float
    num_hops: int


def sort_hops(
    hops: np.ndarray,
    *,
    min_period_s: float,
    max_period_s: float,
    timing_tolerance_s: float,
    raster: tuple[float, float] | None = None,
    ppm_tolerance: float = 1.0,
    min_hops: int = 6,
) -> tuple[np.ndarray, list[EmitterEstimate]]:
    """Assign hops to emitters by hop clock and, for hoppers sharing a clock, by carrier offset.

    The most significant hop clock (start times within ``timing_tolerance_s`` of it) is taken first; its group is then
    split wherever the carrier offset from ``raster = (spacing_hz, origin_hz)`` jumps by more than ``ppm_tolerance``.
    Explained hops are removed and the search repeats. Returns a label per hop (-1 = unassigned) and one estimate per
    label. Hoppers that share both clock and carrier offset are not separable here and stay merged; a
    visible hop pattern that repeats within ``max_period_s`` looks like several slower hoppers.
    """
    labels = np.full(hops.size, -1, dtype=np.int64)
    ppm = np.full(hops.size, np.nan)
    if raster is not None:
        spacing, origin = raster
        residual = hops["carrier_hz"] - origin
        ppm = 1e6 * (residual - spacing * np.round(residual / spacing)) / hops["carrier_hz"]
    found: list[EmitterEstimate] = []
    rest = np.arange(hops.size)
    while rest.size >= min_hops:
        member, period = _dominant_clock(hops["start_s"][rest], min_period_s, max_period_s, timing_tolerance_s)
        if np.count_nonzero(member) < min_hops:
            break
        group = rest[member]
        order = group[np.argsort(ppm[group])]
        parts = np.split(order, np.flatnonzero(np.diff(ppm[order]) > ppm_tolerance) + 1) if raster is not None else [order]
        for part in parts:
            if part.size < min_hops:
                continue
            t = np.sort(hops["start_s"][part])
            slot = np.round((t - t[0]) / period).astype(np.int64)
            slot //= max(1, int(np.gcd.reduce(slot)))
            fit_period, epoch = np.polyfit(slot, t, 1)
            labels[part] = len(found)
            found.append(EmitterEstimate(float(fit_period), float(epoch), float(np.median(ppm[part])), int(part.size)))
        rest = rest[~member]
    return labels, found


def hop_transient_hz(iq: np.ndarray, sample_rate_hz: float, center_hz: float, hop: np.void, *, window_s: float, bandwidth_hz: float) -> float:
    """Mean frequency over the first ``window_s`` of a hop minus the mean over the rest.

    A synthesiser still settling at key-up shows here. The value depends on the size of the preceding frequency step, so
    compare distributions over many hops. Data modulation adds scatter of about ``deviation / sqrt(symbols in window)``.
    """
    x, rate, first = extract_hop(iq, sample_rate_hz, float(hop["carrier_hz"]) - center_hz, float(hop["start_s"]), float(hop["stop_s"]), bandwidth_hz)
    k = round((float(hop["start_s"]) + window_s - first) * rate)
    if not 1 < k < x.size - 2:
        raise ValueError("window_s must be shorter than the hop")
    turn = x[1:] * np.conj(x[:-1])
    f = np.angle(turn) * rate / _TWO_PI
    w = np.abs(turn)
    return float(np.average(f[: k - 1], weights=w[: k - 1]) - np.average(f[k - 1 :], weights=w[k - 1 :]))


# ---------------------------------------------------------------------------------------------------------------------
# Dehopped demodulation
# ---------------------------------------------------------------------------------------------------------------------


def demodulate_hop(iq: np.ndarray, sample_rate_hz: float, offset_hz: float, symbol_s: float, num_symbols: int, modulation: HopModulation, *, observation: int = 1, soft: bool = False) -> np.ndarray:
    """Demodulate one hop whose first symbol starts at ``symbol_s`` on carrier ``offset_hz`` from 0 Hz.

    CPM hops use non-coherent maximum-likelihood block detection (Osborne & Luntz 1974) over ``observation`` symbols (odd);
    ``observation=1`` is the classic non-coherent orthogonal FSK receiver. PSK hops need pilots, which set the phase;
    chirp hops take the largest dechirped bin. ``num_symbols`` excludes pilots. With ``soft`` a binary CPM hop returns
    correlation differences (positive = 1) instead of bits.
    """
    m, rs = modulation, modulation.symbol_rate_hz
    if m.kind == "tone":
        raise ValueError("a tone hop carries no data")
    if observation < 1 or observation % 2 == 0:
        raise ValueError("observation must be a positive odd number")
    total = num_symbols + m.pilot_symbols
    band = m.bandwidth_hz * (1.0 if m.kind in {"bpsk", "qpsk", "chirp"} else 1.6)
    guard = 13.0 / (rs * (1 if m.code is None else len(m.code))) if m.kind in {"bpsk", "qpsk"} else (observation + 1) / rs
    x, rate, first = extract_hop(iq, sample_rate_hz, offset_hz, symbol_s - guard, symbol_s + total / rs + guard, band)
    if m.kind in {"bpsk", "qpsk"}:
        if not m.pilot_symbols:
            raise ValueError("psk hops need pilot_symbols for their phase reference")
        code = np.ones(1) if m.code is None else np.asarray(m.code, dtype=np.float64)
        chip = 1.0 / (rs * code.size)
        table = _pulses.linear_pulse("rrc", m.rolloff)
        t = first + np.arange(x.size) / rate
        chips = np.empty(total * code.size, dtype=np.complex128)
        for k in range(chips.size):
            edge = symbol_s + k * chip
            a, b = np.searchsorted(t, (edge + table.lo * chip, edge + table.hi * chip))
            p = table((t[a:b] - edge) / chip)
            chips[k] = np.dot(x[a:b], p)
        sym = chips.reshape(total, code.size) @ code
        sym *= np.exp(-1j * np.angle(np.sum(sym[: m.pilot_symbols])))
        return psk_bits(sym[m.pilot_symbols :], m.kind)
    if m.kind == "chirp" and rate > 1.1 * band:
        x = np.convolve(x, firwin(129, 0.5 * band, fs=rate), mode="same")  # one sample per chirp chip must not fold noise
    sps = 1 << m.chirp_bits if m.kind == "chirp" else max(8, int(rate / rs))
    pad = 0 if m.kind == "chirp" else observation // 2
    # integrate with equally weighted samples at (k + 1/2)/sps; chirps use exact Nyquist samples
    grid = (np.arange((total + 2 * pad) * sps) + (0.0 if m.kind == "chirp" else 0.5)) / sps - pad
    y = sample_at(x, (symbol_s + grid / rs - first) * rate)
    if m.kind == "chirp":
        up = m.evaluate(np.zeros(m.chirp_bits, dtype=np.uint8), np.arange(sps) / sps)
        values = np.argmax(np.abs(sfft.fft(y.reshape(total, sps) * np.conj(up), axis=1)), axis=1)
        return ((values[:, None] >> np.arange(m.chirp_bits - 1, -1, -1)) & 1).astype(np.uint8).reshape(-1)
    return _cpm_block_detect(y, sps, total, m, observation, soft=soft)


def _cpm_block_detect(y: np.ndarray, sps: int, total: int, m: HopModulation, observation: int, *, soft: bool) -> np.ndarray:
    levels = np.array([-1.0, 1.0]) if m.bits_per_symbol == 1 else np.array([1.0, 3.0, -1.0, -3.0])
    patterns = np.array(list(product(range(levels.size), repeat=observation)))
    # neighbours beyond the window are averaged over by treating them as absent (exact for full-response pulses)
    grid = (np.arange(observation * sps) + 0.5) / sps
    refs = np.array([np.exp(-1j * _pulses.cpm_phase(grid, levels[p], m.index_h, m.phase_table)) for p in patterns])
    windows = np.lib.stride_tricks.sliding_window_view(y, observation * sps)[::sps][:total]
    metric = np.abs(windows @ refs.T)
    middle = patterns[:, observation // 2]
    score = np.stack([metric[:, middle == v].max(axis=1) for v in range(levels.size)], axis=1)
    if soft:
        if levels.size != 2:  # noqa: PLR2004
            raise ValueError("soft output is available for binary CPM only")
        return (score[:, 1] - score[:, 0]) / sps
    best = np.argmax(score, axis=1)
    return best.astype(np.uint8) if levels.size == 2 else np.stack([best >> 1, best & 1], axis=1).astype(np.uint8).reshape(-1)  # noqa: PLR2004


def demodulate_hops(iq: np.ndarray, sample_rate_hz: float, center_hz: float, table: np.ndarray, modulation: HopModulation, *, observation: int = 1) -> list[np.ndarray | None]:
    """Demodulate every hop of a truth table that lies in band and inside ``iq``; other entries are ``None``."""
    end = len(iq) / sample_rate_hz
    out: list[np.ndarray | None] = []
    for hop in table:
        usable = hop["in_band"] and hop["start_s"] >= 0.0 and hop["stop_s"] <= end
        ramp = float(hop["symbol_s"] - hop["start_s"])
        num = round((float(hop["stop_s"] - hop["start_s"]) - 2.0 * ramp) * modulation.symbol_rate_hz) - modulation.pilot_symbols
        out.append(demodulate_hop(iq, sample_rate_hz, float(hop["carrier_hz"]) - center_hz, float(hop["symbol_s"]), num, modulation, observation=observation) if usable else None)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Delay
# ---------------------------------------------------------------------------------------------------------------------


def hop_delays(
    iq: np.ndarray, reference: np.ndarray, sample_rate_hz: float, center_hz: float, hops: np.ndarray, *, bandwidth_hz: float, max_delay_s: float, coarse_delay_s: float = 0.0
) -> np.ndarray:
    """Delay of ``iq`` against ``reference`` for every hop, within ``coarse_delay_s +/- max_delay_s``.

    ``reference`` is another receiver's capture (time difference of arrival, ``start_s``/``stop_s`` on its clock) or a
    replica rendered from the transmitter model (time of arrival). Positive means ``iq`` is later. ``phasor`` is the
    correlation peak with phase ``-2*pi*f*tau`` at the hop carrier ``f``, ready for :func:`synthetic_bandwidth_delay`;
    ``coherence`` is its magnitude normalised to 0..1.
    """
    fs = float(sample_rate_hz)
    shift = round(coarse_delay_s * fs)
    out = np.zeros(hops.size, dtype=DELAY_DTYPE)
    for i, hop in enumerate(hops):
        f, a = float(hop["carrier_hz"]) - center_hz, int(np.floor((float(hop["start_s"]) - max_delay_s) * fs))
        length = (float(hop["stop_s"] - hop["start_s"]) + 2.0 * max_delay_s) * fs
        x, rate = _extract(iq, fs, f, a + shift, length, bandwidth_hz)  # exactly `shift` samples apart
        r, _ = _extract(reference, fs, f, a, length, bandwidth_hz)
        n = min(x.size, r.size)
        up = 8
        nfft = sfft.next_fast_len(2 * n)
        spec = sfft.fft(x[:n], nfft) * np.conj(sfft.fft(r[:n], nfft))
        wide = np.zeros(up * nfft, dtype=np.complex128)
        k = sfft.fftfreq(nfft, 1.0 / nfft).astype(np.int64)
        wide[k] = spec
        corr = sfft.ifft(wide) * up
        reach = max(2, int(max_delay_s * rate * up))
        lags = np.arange(-reach, reach + 1)
        c = corr[lags]
        p = int(np.clip(np.argmax(np.abs(c)), 1, c.size - 2))
        y0, y1, y2 = np.abs(c[p - 1 : p + 2])
        curve = y0 - 2.0 * y1 + y2
        frac = 0.5 * (y0 - y2) / curve if curve < 0.0 else 0.0
        norm = np.sqrt(np.sum(np.abs(x[:n]) ** 2) * np.sum(np.abs(r[:n]) ** 2))
        out[i] = (hop["carrier_hz"], shift / fs + (lags[p] + np.clip(frac, -0.5, 0.5)) / (rate * up), c[p], abs(c[p]) / max(norm, 1e-300))
    return out


@dataclass(frozen=True)
class SyntheticDelay:
    """Result of coherent combination across hops.

    ``coherence`` is the length of the combined phasor relative to the sum of magnitudes: near 1 when hop phases follow
    one delay, about ``1/sqrt(hops)`` (times the search gain) when they are random. ``sidelobe`` is the highest rival peak
    relative to the main one, so values near 1 warn of an ambiguity.
    """

    delay_s: float
    coherence: float
    sidelobe: float


def synthetic_bandwidth_delay(carrier_hz: np.ndarray, phasors: np.ndarray, *, search_s: tuple[float, float]) -> SyntheticDelay:
    """Maximise ``|sum_k z_k exp(+j*2*pi*f_k*tau)|`` over ``search_s``: a delay estimate with the bandwidth of the hop set.

    Accuracy approaches ``1 / (2*pi*f_rms*sqrt(2*SNR))`` with ``f_rms`` the RMS spread of the carriers and ``SNR`` the total
    energy ratio. Regular channel spacing ``df`` repeats the peak every ``1/df``, so restrict the search with the
    ordinary per-hop delay.
    """
    f = np.asarray(carrier_hz, dtype=np.float64)
    z = np.asarray(phasors, dtype=np.complex128)
    f0 = float(np.average(f, weights=np.abs(z)))
    span = float(np.ptp(f))
    if f.size < 2 or span <= 0.0 or search_s[1] <= search_s[0]:  # noqa: PLR2004
        raise ValueError("need at least two distinct carriers and an increasing search interval")
    tau = np.arange(search_s[0], search_s[1] + 0.05 / span, 0.05 / span)
    amb = np.empty(tau.size)
    for a in range(0, tau.size, 4096):
        amb[a : a + 4096] = np.abs(np.exp(1j * _TWO_PI * np.outer(tau[a : a + 4096], f - f0)) @ z)
    k = int(np.argmax(amb))
    best = float(tau[k])
    for scale in (5e-3, 5e-4, 5e-5):
        fine = best + scale / span * np.arange(-10, 11)
        best = float(fine[np.argmax(np.abs(np.exp(1j * _TWO_PI * np.outer(fine, f - f0)) @ z))])
    lo = hi = k
    while lo > 0 and amb[lo - 1] < amb[lo]:
        lo -= 1
    while hi < amb.size - 1 and amb[hi + 1] < amb[hi]:
        hi += 1
    rest = np.concatenate([amb[:lo], amb[hi + 1 :]])
    return SyntheticDelay(best, float(amb[k] / np.sum(np.abs(z))), float(rest.max() / amb[k]) if rest.size else 0.0)
