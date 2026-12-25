"""TDOA/FDOA, TOA and RSSI measurement from complex baseband IQ, each with its predicted error.

Signal model. Two receivers tuned to the same ``f_c`` hear one emission; ``D(t)`` is the later arrival at receiver ``i`` of what
reached the reference at ``t``. Exactly (delay, Doppler, time dilation and range migration together)::

    y_i(t + D(t)) = a * y_ref(t) * exp(-j 2 pi f_c D(t)),   D(t) = D0 + D1 (t - t_c) + D2 (t - t_c)^2 / 2,   FDOA = -f_c D1

The estimator searches a coarse cross-ambiguity surface, then repeatedly resamples ``y_i`` along the current ``D(t)`` and applies
Newton steps to the residual delay and Doppler, i.e. it maximises the wideband ambiguity function. That is maximum likelihood for
a noise-free reference or a flat in-band spectrum (S. Stein, IEEE Trans. ASSP 29(3), 1981); for strongly coloured spectra a
spectrally weighted correlator would be better, and ``band_hz`` should at least exclude empty spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.fft
from scipy.stats import chi2

from torchsig.world.contracts import ArrayWaveform
from torchsig.world.geolocation.bounds import rms_width
from torchsig.world.renderer import resample_at

__all__ = ["AmbiguitySurface", "DelayDopplerEstimate", "RssiEstimate", "cross_ambiguity", "detect_delay_doppler", "estimate_delay_doppler", "estimate_rssi", "estimate_toa"]

_MIN_SAMPLES = 64
_MIN_COARSE_BLOCK = 4096
_MIN_BAND_BINS = 6
_FINE_BLOCKS = 64
_FINE_ROUNDS = 3
_DOPPLER_PADDING = 16  # two short bursts T apart have sidelobes 1 / T away that are almost as high as the peak
_NEWTON_STEPS = 6
_RELAX_ROUNDS = 3
_DOPPLER_BATCH = 32
_RSSI_BLOCKS = 32


@dataclass(frozen=True)
class DelayDopplerEstimate:
    """One correlation peak. ``cov`` orders ``(delay_s, doppler_hz)``; its Doppler part is zero when Doppler was not searched.

    ``delay_s`` holds at ``epoch_s`` seconds after the first reference sample. ``cov`` is a robust (sandwich) estimate from the
    phase scatter across time-frequency cells, so it follows actual spectrum, fading, bursts and interference. ``output_snr`` is
    Stein's post-integration ``B T g`` (``2 E / N0`` for a clean template) inferred from the measured ``coherence`` (magnitude
    squared); with the RMS bandwidth and duration it gives the textbook ``crlb_delay_s`` / ``crlb_doppler_hz``.
    ``false_alarm_probability`` is the chance that noise alone gives such a peak anywhere in the searched window, for signals
    that fill the band and the capture. It says nothing about which of several nearly equal ambiguity peaks is the right one.
    """

    delay_s: float
    doppler_hz: float
    cov: np.ndarray
    epoch_s: float
    output_snr: float
    coherence: float
    rms_bandwidth_hz: float
    rms_duration_s: float
    false_alarm_probability: float

    @property
    def crlb_delay_s(self) -> float:
        """Stein's TDOA bound at the measured output SNR."""
        return 1.0 / (2.0 * np.pi * self.rms_bandwidth_hz * np.sqrt(self.output_snr))

    @property
    def crlb_doppler_hz(self) -> float:
        """Stein's FDOA bound at the measured output SNR."""
        return 1.0 / (2.0 * np.pi * self.rms_duration_s * np.sqrt(self.output_snr))


@dataclass(frozen=True)
class AmbiguitySurface:
    """Non-coherently averaged ``|CAF|^2`` ``(doppler, delay)``, at most 1, which a noise-free match to the strongest stretch of ``iq`` reaches."""

    delay_s: np.ndarray
    doppler_hz: np.ndarray
    power: np.ndarray
    block_s: float


def _checked(iq: np.ndarray, ref: np.ndarray, sample_rate_hz: float, carrier_hz: float) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.asarray(iq, dtype=np.complex128), np.asarray(ref, dtype=np.complex128)
    if y.ndim != 1 or x.ndim != 1 or min(y.size, x.size) < _MIN_SAMPLES:
        raise ValueError(f"iq and reference must be one-dimensional with at least {_MIN_SAMPLES} samples")
    if sample_rate_hz <= 0.0 or carrier_hz <= 0.0:
        raise ValueError("sample_rate_hz and carrier_hz must be positive")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))) or not y.any() or not x.any():
        raise ValueError("iq and reference must be finite and not all zero")
    return y, x


def band_mask(freq_hz: np.ndarray, band_hz: tuple[float, float] | None) -> np.ndarray:
    """Which FFT bins lie inside ``band_hz`` (all of them for ``None``)."""
    if band_hz is None:
        return np.ones(freq_hz.size, dtype=bool)
    mask = (freq_hz >= band_hz[0]) & (freq_hz <= band_hz[1])
    if mask.sum() < 2:  # noqa: PLR2004
        raise ValueError("band_hz covers fewer than two frequency bins")
    return mask


def cross_ambiguity(
    iq: np.ndarray,
    ref: np.ndarray,
    sample_rate_hz: float,
    *,
    carrier_hz: float,
    delay_range_s: tuple[float, float],
    doppler_range_hz: tuple[float, float] | None = None,
    doppler_rate_hz_s: float = 0.0,
    block_s: float | None = None,
    band_hz: tuple[float, float] | None = None,
) -> AmbiguitySurface:
    """Cross-ambiguity surface at whole-sample delays, with range migration between blocks removed for every Doppler bin.

    Blocks of ``block_s`` are integrated coherently (Doppler resolution ``1 / block_s``) and their powers added. Longer blocks
    find weaker signals and cost more. The default is one block without a Doppler search, else about the delay window length.
    A known ``doppler_rate_hz_s`` is removed; delay and Doppler then refer to the centre of the reference.
    """
    y, x = _checked(iq, ref, sample_rate_hz, carrier_hz)
    lag0, lag1 = int(np.floor(delay_range_s[0] * sample_rate_hz)), int(np.ceil(delay_range_s[1] * sample_rate_hz))
    if lag1 < lag0:
        raise ValueError("delay_range_s must be increasing")
    n_lag = lag1 - lag0 + 1
    size = min(x.size, max(n_lag, _MIN_COARSE_BLOCK)) if block_s is None and doppler_range_hz is not None else x.size
    if block_s is not None:
        size = int(np.clip(round(block_s * sample_rate_hz), _MIN_SAMPLES, x.size))
    lo, hi = (0.0, 0.0) if doppler_range_hz is None else doppler_range_hz
    if hi < lo:
        raise ValueError("doppler_range_hz must be increasing")
    # Delay grows by -doppler / f_c per second: follow it with whole-sample shifts of each block's lag window.
    half_s = 0.5 * x.size / sample_rate_hz
    margin = int(np.ceil((max(abs(lo), abs(hi)) + 0.5 * abs(doppler_rate_hz_s) * half_s) * half_s / carrier_hz * sample_rate_hz)) + 1
    width = n_lag + 2 * margin
    n_fft = scipy.fft.next_fast_len(max(size + width, 2 * size))
    freq = scipy.fft.fftfreq(n_fft, 1.0 / sample_rate_hz)
    bin_hz = sample_rate_hz / n_fft
    shifts = np.arange(int(np.floor(lo / bin_hz)), int(np.ceil(hi / bin_hz)) + 1)
    num = np.zeros((shifts.size, n_lag))
    energy = 0.0
    for start in range(0, max(x.size - size // 2, 1), size):
        block = x[start : start + size]
        t = (np.arange(start, start + block.size) - 0.5 * (x.size - 1)) / sample_rate_hz
        mid = 0.5 * (t[0] + t[-1])
        chirp = np.exp(1j * np.pi * doppler_rate_hz_s * t * t)  # gives the reference the known Doppler drift, band and all
        mask = band_mask(freq - doppler_rate_hz_s * mid, band_hz)
        a, b = start + lag0 - margin, start + lag0 - margin + block.size + width - 1
        seg = np.zeros(b - a, dtype=np.complex64)
        if min(b, y.size) > max(a, 0):
            seg[max(a, 0) - a : min(b, y.size) - a] = y[max(a, 0) : min(b, y.size)]
        fx = scipy.fft.fft((block * chirp).astype(np.complex64), n_fft) * mask
        rolled = np.lib.stride_tricks.sliding_window_view(np.concatenate([fx, fx]).conj(), n_fft)
        fy = scipy.fft.fft(seg, n_fft)
        total = np.concatenate([[0.0], np.cumsum(np.abs(seg) ** 2, dtype=np.float64)])
        energy += float(np.sum(np.abs(block) ** 2) * np.max(total[block.size :] - total[: -block.size]))  # strongest stretch a lag can select
        drift = np.rint(-(shifts * bin_hz + 0.5 * doppler_rate_hz_s * mid) * mid / carrier_hz * sample_rate_hz).astype(np.int64)
        for part in np.array_split(np.arange(shifts.size), 1 + shifts.size // _DOPPLER_BATCH):
            lagged = scipy.fft.ifft(fy * rolled[(-shifts[part]) % n_fft], axis=1)
            for row, line in zip(part, lagged, strict=True):
                first = margin + drift[row]
                num[row] += np.abs(line[first : first + n_lag]) ** 2
    return AmbiguitySurface(np.arange(lag0, lag1 + 1) / sample_rate_hz, shifts * bin_hz, num / max(energy, np.finfo(float).tiny), size / sample_rate_hz)


def _read_at(x: np.ndarray, fs: float, pos: np.ndarray) -> np.ndarray:
    """``x`` at fractional sample positions, zero outside the capture."""
    whole = np.floor(pos)
    return resample_at(ArrayWaveform(x, fs), whole.astype(np.int64), pos - whole)


def resample_along(y: np.ndarray, num_ref: int, fs: float, fc: float, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``y(t + D(t)) exp(+j 2 pi f_c D(t))`` on the reference's sample grid, and which samples exist.

    ``d`` is ``(D0, D1, D2)`` about the centre of the ``num_ref`` reference samples. The result is phase-aligned with the reference.
    """
    n = np.arange(num_ref)
    t = (n - 0.5 * (num_ref - 1)) / fs
    delay = d[0] + d[1] * t + 0.5 * d[2] * t * t
    pos = n + delay * fs
    valid = (pos >= 0.0) & (pos <= y.size - 1)
    if valid.sum() < _MIN_SAMPLES:
        raise ValueError("captures do not overlap at this delay")
    w = _read_at(y, fs, pos) * np.exp(2j * np.pi * np.mod(fc * delay, 1.0))
    return np.where(valid, w, 0.0), valid


class _Aligned:
    """Cross-spectra ``(segment, block, frequency)`` of ``iq`` resampled along ``D(t)`` against the reference."""

    def __init__(self, y: np.ndarray, x: np.ndarray, fs: float, fc: float, d: np.ndarray, block: int, per_segment: int, band_hz: tuple[float, float] | None) -> None:
        w, valid = resample_along(y, x.size, fs, fc, d)
        freq = scipy.fft.fftfreq(block, 1.0 / fs)
        mask = band_mask(freq, band_hz)
        n_block = int(np.ceil(x.size / block))
        n_seg = max(round(n_block / per_segment), 1)
        per_segment = int(np.ceil(n_block / n_seg))
        shape = (n_seg, per_segment, block)

        def spectra(v: np.ndarray) -> np.ndarray:
            return scipy.fft.fft(np.pad(v, (0, n_seg * per_segment * block - v.size)).reshape(shape), axis=-1)[..., mask] / np.sqrt(block)

        fw, fx = spectra(w), spectra(np.where(valid, x, 0.0))
        self.cross = fw * fx.conj()
        self.energy = np.sum(np.abs(fw) ** 2, axis=(1, 2)) * np.sum(np.abs(fx) ** 2, axis=(1, 2))
        self.count = np.pad(valid, (0, n_seg * per_segment * block - x.size)).reshape(n_seg, -1).sum(axis=1) * mask.mean()
        self.freq = freq[mask]
        self.time = ((np.arange(n_seg * per_segment) + 0.5) * block - 0.5 * x.size).reshape(n_seg, per_segment) / fs
        self.block_s = block / fs

    def search(self, fs: float, doppler_limit_hz: float) -> np.ndarray:
        """Best residual ``(delay, doppler)`` on a grid of +/- 1.25 samples and ``+/- doppler_limit_hz``."""
        dd = np.arange(-5, 6) * 0.25 / fs
        slow = self.cross @ np.exp(2j * np.pi * np.outer(self.freq, dd))
        if doppler_limit_hz == 0.0:
            return np.array([dd[np.argmax(np.sum(np.abs(slow.sum(axis=1)) ** 2, axis=0))], 0.0])
        n_fft = _DOPPLER_PADDING * slow.shape[1]
        nu = scipy.fft.fftfreq(n_fft, self.block_s)
        power = np.sum(np.abs(scipy.fft.fft(slow, n_fft, axis=1)) ** 2, axis=0)
        power[np.abs(nu) > doppler_limit_hz] = -1.0
        i, j = np.unravel_index(np.argmax(power), power.shape)
        return np.array([dd[j], nu[i]])

    def newton(self, step: np.ndarray, *, fit_doppler: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Polish ``step`` and return ``(step, covariance, curvature, per-segment |sum|)``."""
        q = 2 if fit_doppler else 1
        slope = [-2.0 * np.pi * self.freq, 2.0 * np.pi * self.time[..., None]][:q]
        for last in [False] * _NEWTON_STEPS + [True]:
            z = self.cross * np.exp(2j * np.pi * (self.freq * step[0] - self.time[..., None] * step[1]))
            total = z.sum(axis=(1, 2), keepdims=True)
            z = z * np.exp(-1j * np.angle(total))
            mean = [np.sum(a * z.real, axis=(1, 2), keepdims=True) / np.maximum(np.abs(total), np.finfo(float).tiny) for a in slope]
            c = [a - m for a, m in zip(slope, mean, strict=True)]
            curv = np.array([[np.sum(a * b * z.real) for a in c] for b in c])
            if np.linalg.eigvalsh(curv / np.sqrt(np.outer(np.abs(np.diag(curv)), np.abs(np.diag(curv)))))[0] <= 0.0:
                raise ValueError("no usable correlation peak: the ambiguity surface is not concave there")
            if last:
                meat = np.array([[np.sum(a * b * z.imag**2) for a in c] for b in c])
                inv = np.linalg.inv(curv)
                return step, inv @ meat @ inv, curv, np.abs(total[:, 0, 0])
            move = np.linalg.solve(curv, np.array([np.sum(a * z.imag) for a in c]))
            step = step + np.pad(move, (0, 2 - q))
        raise AssertionError


def _fine_layout(num_ref: int, fs: float, block_s: float, coherent_s: float | None, band_hz: tuple[float, float] | None, *, fit_doppler: bool) -> tuple[int, int]:
    """``(samples per coherent segment, samples per fine block)``; blocks are short enough for the leftover Doppler."""
    segment = num_ref if coherent_s is None else int(np.clip(round(coherent_s * fs), _MIN_SAMPLES, num_ref))
    coarse = min(round(block_s * fs), segment)
    block = scipy.fft.next_fast_len(int(max(coarse // 8 if fit_doppler else segment // _FINE_BLOCKS, 16)))
    if band_mask(scipy.fft.fftfreq(block, 1.0 / fs), band_hz).sum() < _MIN_BAND_BINS:
        raise ValueError("band_hz is too narrow a part of the sample rate for this block length: decimate the captures or raise coarse_block_s")
    return segment, block


def _false_alarm(rho: np.ndarray, n: np.ndarray, delay_span: float, doppler_span: float) -> float:
    """Expected number of noise peaks above the observed one over a window (clipped to 1).

    Per segment ``-2 (n - 1) ln(1 - rho)`` is chi-square with two degrees of freedom under noise; the sum is a smooth chi-square
    field whose excursions over a rectangle are counted by K. Worsley, Adv. Appl. Prob. 26(1), 1994 (S. Rice's level-crossing
    rate in one dimension). Spans are in units of ``1 / (2 pi RMS width)`` of the conjugate variable.
    """
    level, nu = -2.0 * float(np.sum((n - 1.0) * np.log1p(-rho))), 2 * rho.size
    edges = (delay_span + doppler_span) * np.sqrt(level / (2.0 * np.pi))
    area = delay_span * doppler_span * max(level - nu + 1.0, 0.0) / (2.0 * np.pi)
    return min(1.0, float(chi2.sf(level, nu) + 2.0 * chi2.pdf(level, nu) * (edges + area)))


def _measure_peak(y: np.ndarray, x: np.ndarray, fs: float, fc: float, start: tuple[float, float], *, surface: AmbiguitySurface, rate: float, layout: tuple[int, int], band_hz: tuple[float, float] | None, fit_doppler: bool) -> tuple[DelayDopplerEstimate, np.ndarray]:
    d = np.array([start[0], -start[1] / fc, -rate / fc])
    segment, block = layout
    limit = 1.0 / surface.block_s if fit_doppler else 0.0
    for k in range(_FINE_ROUNDS):
        al = _Aligned(y, x, fs, fc, d, block, max(round(segment / block), 1), band_hz)
        step = al.search(fs, limit) if k == 0 else np.zeros(2)
        step, cov, curv, peak = al.newton(step, fit_doppler=fit_doppler)
        d = d + np.array([step[0], -step[1] / fc, 0.0])
    rho = np.clip(peak**2 / np.maximum(al.energy, np.finfo(float).tiny), 0.0, 1.0 - 1e-12)
    n = np.maximum(al.count, 2.0)
    excess = np.maximum(rho - (1.0 - rho) / (n - 1.0), 1e-12)  # remove the 1/n coherence that noise alone shows
    snr = float(np.sum(2.0 * n * excess / (1.0 - excess)))
    flat = 2.0 * np.pi / np.sqrt(12.0)
    p_fa = _false_alarm(rho, n, flat * al.freq.size / block * fs * np.ptp(surface.delay_s), flat * segment / fs * np.ptp(surface.doppler_hz))
    width = np.sqrt(np.diag(curv) / peak.sum()) / (2.0 * np.pi)
    if not fit_doppler:
        cov = np.array([[cov[0, 0], 0.0], [0.0, 0.0]])
        width = np.array([width[0], rms_width(np.abs(x) ** 2, np.arange(x.size) / fs)])
    est = DelayDopplerEstimate(float(d[0]), float(-fc * d[1]), cov, 0.5 * (x.size - 1) / fs, snr, float(np.average(rho, weights=n)), float(width[0]), float(width[1]), p_fa)
    return est, d


def _copy_along(y: np.ndarray, x: np.ndarray, fs: float, fc: float, d: np.ndarray, segment_s: float | None) -> np.ndarray:
    """Least-squares copy of the reference along ``D(t)`` (gain per coherent segment) contained in ``y``."""
    u = np.arange(y.size) / fs - 0.5 * (x.size - 1) / fs  # receiver time on the reference's centred axis
    t = u - d[0]
    for _ in range(4):
        t = u - (d[0] + d[1] * t + 0.5 * d[2] * t * t)
    copy = _read_at(x, fs, t * fs + 0.5 * (x.size - 1)) * np.exp(-2j * np.pi * np.mod(fc * (u - t), 1.0))
    out = np.zeros_like(y)
    size = y.size if segment_s is None else max(round(segment_s * fs), _MIN_SAMPLES)
    for a in range(0, y.size, size):
        c = copy[a : a + size]
        e = np.vdot(c, c).real
        if e > 0.0:
            out[a : a + size] = np.vdot(c, y[a : a + size]) / e * c
    return out


def detect_delay_doppler(
    iq: np.ndarray,
    ref: np.ndarray,
    sample_rate_hz: float,
    *,
    carrier_hz: float,
    delay_range_s: tuple[float, float],
    doppler_range_hz: tuple[float, float] | None = None,
    doppler_rate_hz_s: float = 0.0,
    coherent_s: float | None = None,
    coarse_block_s: float | None = None,
    band_hz: tuple[float, float] | None = None,
    max_peaks: int = 8,
    max_false_alarm: float = 1e-3,
) -> list[DelayDopplerEstimate]:
    """Every significant peak, strongest first, for several co-channel emitters or resolvable multipath.

    Peaks are found one at a time and the matching copy of the reference is subtracted before the next search, after which all of
    them are measured again without the others (RELAX: J. Li and P. Stoica, IEEE Trans. SP 44(2), 1996), so correlation sidelobes
    are not reported as further emitters and do not shift the weaker or neighbouring ones. Emitters closer than about ``1 / B`` in delay and
    ``1 / T`` in Doppler merge. Parameters are those of :func:`estimate_delay_doppler`.
    """
    y, x = _checked(iq, ref, sample_rate_hz, carrier_hz)
    if coherent_s is not None and coherent_s <= 0.0:
        raise ValueError("coherent_s must be positive")
    block = coarse_block_s if coherent_s is None else min(coherent_s, coarse_block_s or coherent_s)
    fit_doppler = doppler_range_hz is not None
    found: list[DelayDopplerEstimate] = []
    copies: list[np.ndarray] = []  # y holds what is left after subtracting them
    while len(found) < max_peaks and y.any():
        surface = cross_ambiguity(y, x, sample_rate_hz, carrier_hz=carrier_hz, delay_range_s=delay_range_s, doppler_range_hz=doppler_range_hz, doppler_rate_hz_s=doppler_rate_hz_s, block_s=block, band_hz=band_hz)
        i, j = np.unravel_index(np.argmax(surface.power), surface.power.shape)
        if surface.power[i, j] <= 0.0:  # iq is silent over the whole search window
            break
        setup = {
            "surface": surface,
            "rate": doppler_rate_hz_s,
            "layout": _fine_layout(x.size, sample_rate_hz, surface.block_s, coherent_s, band_hz, fit_doppler=fit_doppler),
            "band_hz": band_hz,
            "fit_doppler": fit_doppler,
        }
        try:
            est, d = _measure_peak(y, x, sample_rate_hz, carrier_hz, (surface.delay_s[j], surface.doppler_hz[i]), **setup)
        except ValueError:
            break
        if est.false_alarm_probability > max_false_alarm:
            break
        found.append(est)
        if max_peaks == 1:
            break
        copies.append(_copy_along(y, x, sample_rate_hz, carrier_hz, d, coherent_s))
        y = y - copies[-1]
        for k in list(range(len(found))) * (_RELAX_ROUNDS if len(found) > 1 else 0):
            rest = y + copies[k]
            try:
                found[k], d = _measure_peak(rest, x, sample_rate_hz, carrier_hz, (found[k].delay_s, found[k].doppler_hz), **setup)
            except ValueError:
                continue
            copies[k] = _copy_along(rest, x, sample_rate_hz, carrier_hz, d, coherent_s)
            y = rest - copies[k]
    return found


def estimate_delay_doppler(
    iq: np.ndarray,
    ref: np.ndarray,
    sample_rate_hz: float,
    *,
    carrier_hz: float,
    delay_range_s: tuple[float, float],
    doppler_range_hz: tuple[float, float] | None = None,
    doppler_rate_hz_s: float = 0.0,
    coherent_s: float | None = None,
    coarse_block_s: float | None = None,
    band_hz: tuple[float, float] | None = None,
) -> DelayDopplerEstimate:
    """TDOA (and FDOA when ``doppler_range_hz`` is given) of ``iq`` relative to ``ref`` captured from the same clock instant.

    ``carrier_hz`` is the centre frequency both receivers are tuned to; it ties delay drift to Doppler. ``delay_range_s`` and
    ``doppler_range_hz`` bound the search (milliseconds and tens of kilohertz are fine). ``doppler_rate_hz_s`` removes a known
    Doppler rate, needed once ``rate * T^2`` approaches 1. ``coherent_s`` splits the capture into segments with independent
    unknown phase whose powers add (non-coherent integration); the default integrates everything coherently. ``coarse_block_s``
    trades acquisition sensitivity against time, see :func:`cross_ambiguity`. ``band_hz`` limits the correlation to occupied
    baseband frequencies; keep it within +/- 0.45 of the sample rate, since the interpolator rolls off towards Nyquist and a signal
    filling the whole rate is biased by up to 0.02 samples. A short burst should be cut out of a long capture: the noise around it
    has more leverage on the Doppler than the burst itself, and then ``cov`` is unreliable too. Check ``false_alarm_probability``
    before believing the result.
    """
    found = detect_delay_doppler(
        iq,
        ref,
        sample_rate_hz,
        carrier_hz=carrier_hz,
        delay_range_s=delay_range_s,
        doppler_range_hz=doppler_range_hz,
        doppler_rate_hz_s=doppler_rate_hz_s,
        coherent_s=coherent_s,
        coarse_block_s=coarse_block_s,
        band_hz=band_hz,
        max_peaks=1,
        max_false_alarm=np.inf,
    )
    if not found:
        raise ValueError("no usable correlation peak in the search window")
    return found[0]


def estimate_toa(
    iq: np.ndarray,
    template: np.ndarray,
    sample_rate_hz: float,
    *,
    carrier_hz: float,
    delay_range_s: tuple[float, float] | None = None,
    doppler_range_hz: tuple[float, float] | None = None,
    coherent_s: float | None = None,
    band_hz: tuple[float, float] | None = None,
) -> DelayDopplerEstimate:
    """Matched-filter arrival time of ``template`` sample 0, in seconds after ``iq`` sample 0 (``epoch_s`` is then 0).

    ``template`` is the transmitted baseband at the receiver's centre frequency. The window defaults to every full overlap.
    """
    window = (0.0, (np.size(iq) - np.size(template)) / sample_rate_hz) if delay_range_s is None else delay_range_s
    est = estimate_delay_doppler(iq, template, sample_rate_hz, carrier_hz=carrier_hz, delay_range_s=window, doppler_range_hz=doppler_range_hz, coherent_s=coherent_s, band_hz=band_hz)
    shift = np.array([[1.0, est.epoch_s / carrier_hz], [0.0, 1.0]])  # D(0) = D(epoch) + doppler / f_c * epoch
    return replace(est, delay_s=est.delay_s + est.doppler_hz * est.epoch_s / carrier_hz, cov=shift @ est.cov @ shift.T, epoch_s=0.0)


@dataclass(frozen=True)
class RssiEstimate:
    """Noise-subtracted signal power; ``-inf`` dBm with infinite sigma when nothing exceeds the noise."""

    power_dbm: float
    sigma_db: float
    snr: float


def estimate_rssi(iq: np.ndarray, noise_power_w: float, *, noise_independent_samples: float = np.inf) -> RssiEstimate:
    """Received signal power from IQ in root-watts, after subtracting the known noise power in the same bandwidth.

    ``sigma_db`` comes from the scatter of 32 block averages (so it includes modulation and fast fading) plus the uncertainty of a
    noise estimate made from ``noise_independent_samples``. It does not include shadowing or gain calibration errors.
    """
    x = np.asarray(iq)
    if x.ndim != 1 or x.size < _MIN_SAMPLES or noise_power_w < 0.0:
        raise ValueError("iq must be one-dimensional with at least 64 samples and noise_power_w non-negative")
    blocks = np.array([np.mean(np.abs(b) ** 2) for b in np.array_split(x, _RSSI_BLOCKS)])
    signal = float(np.mean(np.abs(x) ** 2)) - noise_power_w
    if signal <= 0.0:
        return RssiEstimate(-np.inf, np.inf, 0.0)
    var = blocks.var(ddof=1) / _RSSI_BLOCKS + noise_power_w**2 / noise_independent_samples
    return RssiEstimate(10.0 * np.log10(signal) + 30.0, 10.0 / np.log(10.0) * float(np.sqrt(var)) / signal, signal / noise_power_w if noise_power_w else np.inf)
