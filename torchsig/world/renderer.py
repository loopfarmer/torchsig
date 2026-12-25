"""Retarded-time IQ renderer: evaluates each transmitter's waveform at the instant it left the antenna.

For receiver sample ``n`` taken at true time ``t`` and a path with group delay ``tau`` and carrier delay ``tau_c``::

    y(t) = sum_p g_p(t) * s(T_tx(t - tau_p)) * exp(j*2*pi*[f_tx*T_tx(t - tau_c) - f_rx*T_rx(t)])

with ``T_x`` the clock readings. Delay, Doppler, Doppler rate, code/carrier coherence, time dilation and inter-receiver
TDOA/FDOA are all consequences of this one expression, so none of them can be applied twice or drift apart. Any delay is
supported at no extra memory cost (a GEO link needs the same work as a 1 m link).
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline

from torchsig.world.clocks import ClockModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.world.contracts import PathTrack, WaveformSource

__all__ = ["knot_spline", "render_path", "render_paths", "resample_at"]

_PHASES = 1024
_ZERO_CROSSINGS = 16
_KAISER_BETA = 9.0
_MAX_HALF_TAPS = 65_536
_CHUNK = 65_536
_WIDE = 32  # widest ratio of source rate to pass band whose kernels are kept in number
_DOPPLER_STEPS = 64  # the pass band follows the Doppler shift in steps of this fraction of the receiver rate


# Reassociation lets the tap loop vectorise; every sample still sums the same taps in the same order whatever the call split.
@njit(cache=True, nogil=True, fastmath={"reassoc", "contract", "nsz"})
def _interp_core(src: np.ndarray, src_index0: int, whole: np.ndarray, frac: np.ndarray, table: np.ndarray, half: int, out: np.ndarray) -> None:
    """Interpolate at ``whole + frac``; the caller guarantees that ``src`` holds every tap."""
    n_phase = table.shape[0] - 1
    n_tap = table.shape[1]
    for i in range(whole.size):
        x = frac[i] * n_phase
        ip = min(int(x), n_phase - 1)  # frac rounds to 1.0 for a position just below an integer
        w = x - ip
        base = whole[i] - half + 1 - src_index0
        lower, upper, s = table[ip], table[ip + 1], src[base : base + n_tap]
        re = im = 0.0
        for k in range(n_tap):
            hr = lower[k].real + w * (upper[k].real - lower[k].real)
            hi = lower[k].imag + w * (upper[k].imag - lower[k].imag)
            re += s[k].real * hr - s[k].imag * hi
            im += s[k].real * hi + s[k].imag * hr
        out[i] = complex(re, im)


def _design_kernel(src_rate: float, center_hz: float, width_hz: float) -> tuple[np.ndarray, int]:
    """Polyphase table of a complex band-pass interpolator passing ``center +/- width/2`` of the source baseband."""
    rel = width_hz / src_rate
    half = math.ceil(_ZERO_CROSSINGS / rel)
    if half > _MAX_HALF_TAPS:
        raise ValueError(f"receiver bandwidth is {1.0 / rel:.0f}x narrower than the source; pre-decimate the waveform")
    k = np.arange(-half + 1, half + 1, dtype=np.float64)
    phase = np.arange(_PHASES + 1, dtype=np.float64)[:, None] / _PHASES
    u = k[None, :] - phase  # source-sample offset of each tap from the evaluation instant
    win = np.i0(_KAISER_BETA * np.sqrt(np.clip(1.0 - (u / half) ** 2, 0.0, 1.0))) / np.i0(_KAISER_BETA)
    # h(t - k): passing f_c needs exp(+j*2*pi*f_c*(t - k)) = exp(-j*2*pi*f_c*u)
    table = rel * np.sinc(rel * u) * win * np.exp(-2j * np.pi * (center_hz / src_rate) * u)
    dc = np.sum(table * np.exp(2j * np.pi * (center_hz / src_rate) * u), axis=1, keepdims=True).real
    table = (table / dc).astype(np.complex128)
    table.flags.writeable = False  # shared between calls
    return table, half


# A table takes about 0.5 MB times src_rate / width, so those of narrow receivers are not hoarded.
_wide_kernel, _narrow_kernel = lru_cache(maxsize=32)(_design_kernel), lru_cache(maxsize=2)(_design_kernel)


def _band_kernel(src_rate: float, center_hz: float, width_hz: float) -> tuple[np.ndarray, int]:
    """Cached :func:`_design_kernel`."""
    return (_wide_kernel if src_rate <= _WIDE * width_hz else _narrow_kernel)(src_rate, center_hz, width_hz)


def resample_at(source: WaveformSource, whole: np.ndarray, frac: np.ndarray, *, center_hz: float = 0.0, width_hz: float | None = None) -> np.ndarray:
    """Band-limited evaluation of ``source`` at fractional sample positions ``whole + frac`` (``0 <= frac < 1``); zeros where it is silent."""
    width = float(source.sample_rate_hz if width_hz is None else width_hz)
    table, half = _band_kernel(float(source.sample_rate_hz), float(center_hz), width)
    out = _resample_with(source, whole, frac, table, half)
    return np.zeros(whole.size, dtype=np.complex128) if out is None else out


def _resample_with(source: WaveformSource, whole: np.ndarray, frac: np.ndarray, table: np.ndarray, half: int) -> np.ndarray | None:
    lo = int(whole.min()) - half + 1
    hi = int(whole.max()) + half + 1
    src = np.ascontiguousarray(source.read(lo, hi - lo), dtype=np.complex128)
    if not src.any():
        return None  # silent between bursts
    out = np.empty(whole.size, dtype=np.complex128)
    _interp_core(src, lo, whole.astype(np.int64), frac.astype(np.float64), table, half, out)
    return out


def knot_spline(x: np.ndarray, y: np.ndarray) -> CubicSpline:
    """Interpolant applied to every :class:`PathTrack` array; resample tracks and derive truth with this same function."""
    k = len(x)
    if k >= 4:  # noqa: PLR2004
        return CubicSpline(x, y, axis=0)
    return CubicSpline(x, y, axis=0, bc_type="natural")


def _exact_rate(rate_hz: float) -> Fraction:
    return Fraction(rate_hz).limit_denominator(1_000_000)


def _pass_band(offset_hz: float, src_rate: float, rx_rate: float) -> tuple[float, float] | None:
    """Part of the source baseband that lands inside the receiver's Nyquist band: ``(center, width)``."""
    lo = max(-0.5 * src_rate, -0.5 * rx_rate - offset_hz)
    hi = min(0.5 * src_rate, 0.5 * rx_rate - offset_hz)
    return None if hi - lo <= 1e-6 * rx_rate else (0.5 * (lo + hi), hi - lo)


def render_path(
    source: WaveformSource,
    track: PathTrack,
    *,
    tx_carrier_hz: float,
    rx_center_hz: float,
    rx_rate_hz: float,
    start_index: int,
    num_samples: int,
    tx_power_w: float = 1.0,
    tx_clock: ClockModel | None = None,
    rx_clock: ClockModel | None = None,
    num_elements: int = 1,
) -> np.ndarray:
    """Render one path into ``(num_elements, num_samples)`` complex128 antenna-port IQ (amplitude in sqrt-watts).

    ``start_index`` is the receiver's absolute sample counter: sample ``n`` is taken when its clock reads ``n / rx_rate_hz``.
    Output is independent of how a capture is split into calls.
    """
    n_total = int(num_samples)
    out = np.zeros((int(num_elements), n_total), dtype=np.complex128)
    offset_hz = float(tx_carrier_hz) - float(rx_center_hz)
    if n_total == 0:
        return out
    tx_clock = tx_clock or ClockModel()
    rx_clock = rx_clock or ClockModel()
    f_src, f_rx = _exact_rate(source.sample_rate_hz), _exact_rate(rx_rate_hz)
    f_off = Fraction(float(tx_carrier_hz)) - Fraction(float(rx_center_hz))

    delay = knot_spline(track.t_s, np.asarray(track.delay_s, dtype=np.float64))
    carrier = delay if track.phase_delay_s is None else knot_spline(track.t_s, track.carrier_delay_s)
    gain = knot_spline(track.t_s, np.asarray(track.gain, dtype=np.complex128))
    elem = None if track.element_delay_s is None else knot_spline(track.t_s, np.asarray(track.element_delay_s, dtype=np.float64))
    t_lo, t_hi = float(track.t_s[0]), float(track.t_s[-1])
    slack = 2.0 / float(rx_rate_hz) + 1e-9
    amp = math.sqrt(float(tx_power_w))

    first_chunk = int(start_index) // _CHUNK
    last_chunk = (int(start_index) + n_total - 1) // _CHUNK
    for c in range(first_chunk, last_chunk + 1):  # chunk grid is absolute, so results do not depend on the call split
        a, b = max(c * _CHUNK, int(start_index)), min((c + 1) * _CHUNK, int(start_index) + n_total)
        n0 = c * _CHUNK
        t_ref = Fraction(n0) / f_rx  # receiver clock reading at the chunk origin, exact
        # Doppler and clock offsets decide which part of the source lands in the receiver's band
        t_band = np.clip(float(t_ref) - rx_clock.error_s(float(t_ref)), t_lo, t_hi)
        slope = float(carrier(t_band, 1))
        shift_hz = float(tx_carrier_hz) * float(tx_clock.rate(t_band - carrier(t_band)) * (1.0 - slope) - slope - rx_clock.rate(t_band))
        step_hz = float(rx_rate_hz) / _DOPPLER_STEPS
        band = _pass_band(offset_hz + step_hz * round(shift_hz / step_hz), float(source.sample_rate_hz), float(rx_rate_hz))
        if band is None:
            continue
        table, half = _band_kernel(float(source.sample_rate_hz), *band)
        local = np.arange(a - n0, b - n0, dtype=np.float64) / float(f_rx)
        t_clock = float(t_ref) + local
        x_rx = rx_clock.error_s(t_clock)
        x_rx = rx_clock.error_s(t_clock - x_rx)  # clock error at the true time by fixed-point steps; what is left is
        x_rx = rx_clock.error_s(t_clock - x_rx)  # offset * ffo**3, under 1e-14 s for 1 s and 20 ppm
        t_true = t_clock - x_rx
        if t_true[0] < t_lo - slack or t_true[-1] > t_hi + slack:
            raise ValueError(f"path {track.path_id!r} covers [{t_lo}, {t_hi}] s but samples need [{t_true[0]}, {t_true[-1]}] s")
        g = gain(t_true) * amp
        tau0, tau_c0 = delay(t_true), carrier(t_true)
        dtau = None if elem is None else elem(t_true)
        src_ref = t_ref * f_src
        src_ref_whole = src_ref.numerator // src_ref.denominator
        src_ref_frac = float(src_ref - src_ref_whole)
        mix_ref = float((t_ref * f_off) % 1)
        shared: np.ndarray | None = None
        for m in range(out.shape[0]):
            extra = 0.0 if dtau is None else dtau[:, m]
            if shared is None or dtau is not None:
                tau, tau_c = tau0 + extra, tau_c0 + extra
                x_tx = tx_clock.error_s(t_true - tau)
                pos = src_ref_frac + float(f_src) * (local - x_rx - tau + x_tx)
                whole = np.floor(pos)
                s = _resample_with(source, whole.astype(np.int64) + src_ref_whole, pos - whole, table, half)
                if s is None:
                    shared = None
                    continue
                # f_tx*(t - tau_c + x_tx) - f_rx*(t + x_rx), with t = clock - x_rx and the common f_off*t_ref removed exactly
                cycles = mix_ref + offset_hz * local + float(tx_carrier_hz) * (x_tx - tau_c - x_rx)
                shared = s * np.exp(2j * np.pi * np.mod(cycles, 1.0))
            out[m, a - int(start_index) : b - int(start_index)] = shared * (g if g.ndim == 1 else g[:, m])
    return out


def render_paths(source: WaveformSource, tracks: Sequence[PathTrack], **kwargs: float) -> np.ndarray:
    """Coherent sum of :func:`render_path` over ``tracks``."""
    if not tracks:
        return np.zeros((int(kwargs.get("num_elements", 1)), int(kwargs["num_samples"])), dtype=np.complex128)
    return sum(render_path(source, trk, **kwargs) for trk in tracks)  # type: ignore[arg-type]
