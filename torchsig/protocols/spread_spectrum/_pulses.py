"""Closed-form chip/symbol pulses evaluated at arbitrary instants.

Every waveform in this package is ``sum_k a[k] * p(u - k)`` (linear) or ``exp(j*pi*h*sum_k a[k] * q(u - k))`` (CPM) with
``u`` the continuous time in chips. Evaluating that sum directly at each output sample gives exact random access, any
non-integer number of samples per chip, chip-rate Doppler and fractional delays without resampling.

Chip ``k`` occupies ``[k, k + 1)``; every linear pulse is centred on ``k + 0.5`` and has unit energy per chip.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import erf

__all__ = ["PULSES", "PulseTable", "cpm_phase", "frequency_pulse", "linear_pulse", "linear_pulse_train", "pulse_mui_factor"]

PULSES = ("rect", "rrc", "half_sine", "gaussian")
_CELLS = 2048  # table cells per chip; linear interpolation error < 1e-6 for every smooth pulse
_RRC_SPAN = 12
_GAUSS_SPAN = 3
_NO_JITTER = np.empty(0)


@dataclass(frozen=True)
class PulseTable:
    """Piecewise-linear pulse on ``[lo, hi)`` chips: ``value`` at each cell start and ``slope`` per cell."""

    lo: int
    hi: int
    value: np.ndarray
    slope: np.ndarray

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """Evaluate the pulse (zero outside its support)."""
        x = (np.asarray(u, dtype=np.float64) - self.lo) * _CELLS
        i = np.clip(np.floor(x).astype(np.int64), 0, self.value.size - 1)
        return np.where((x >= 0) & (x < self.value.size), self.value[i] + (x - i) * self.slope[i], 0.0)


def _rrc(t: np.ndarray, a: float) -> np.ndarray:
    """Unit-energy root-raised-cosine impulse response, ``t`` in symbols."""
    den = np.pi * t * (1.0 - (4.0 * a * t) ** 2)
    singular = np.abs(den) < 1e-9  # noqa: PLR2004
    safe = np.where(singular, 1.0, den)
    out = (np.sin(np.pi * t * (1.0 - a)) + 4.0 * a * t * np.cos(np.pi * t * (1.0 + a))) / safe
    out = np.where(np.abs(t) < 1e-6, 1.0 + a * (4.0 / np.pi - 1.0), out)  # noqa: PLR2004
    edge = a / np.sqrt(2.0) * ((1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * a)) + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * a)))
    return np.where(singular & (np.abs(t) >= 1e-6), edge, out)  # noqa: PLR2004


def _gauss_ramp(x: np.ndarray, bt: float) -> np.ndarray:
    """Integral from ``-inf`` to ``x`` of the unit step filtered by a Gaussian of bandwidth-time product ``bt``."""
    s = np.sqrt(np.log(2.0)) / (2.0 * np.pi * bt)
    return 0.5 * x * (1.0 + erf(x / (s * np.sqrt(2.0)))) + s / np.sqrt(2.0 * np.pi) * np.exp(-0.5 * (x / s) ** 2)


def _table(lo: int, hi: int, samples: np.ndarray) -> PulseTable:
    return PulseTable(lo, hi, samples[:-1].copy(), np.diff(samples))


@lru_cache(maxsize=64)
def linear_pulse(kind: str, rolloff: float = 0.35, bt: float = 0.5) -> PulseTable:
    """Chip pulse table: ``rect``, ``rrc`` (truncated to +/-12 chips), ``half_sine`` (one chip long) or ``gaussian`` (filtered rect)."""
    if kind == "rect":
        return PulseTable(0, 1, np.ones(_CELLS), np.zeros(_CELLS))
    if kind == "half_sine":
        return _table(0, 1, np.sqrt(2.0) * np.sin(np.pi * np.arange(_CELLS + 1) / _CELLS))
    if kind == "rrc":
        if not 0.0 < rolloff <= 1.0:
            raise ValueError("rolloff must be in (0, 1]")
        lo, hi = -_RRC_SPAN, _RRC_SPAN + 1
        u = lo + np.arange((hi - lo) * _CELLS + 1) / _CELLS
        return _table(lo, hi, _rrc(u - 0.5, rolloff))
    if kind == "gaussian":
        if bt < 0.2:  # noqa: PLR2004
            raise ValueError("gaussian chip pulses need bt >= 0.2")
        lo, hi = -_GAUSS_SPAN, _GAUSS_SPAN + 1
        u = lo + np.arange((hi - lo) * _CELLS + 1) / _CELLS
        s = np.sqrt(np.log(2.0)) / (2.0 * np.pi * bt)
        p = 0.5 * (erf(u / (s * np.sqrt(2.0))) - erf((u - 1.0) / (s * np.sqrt(2.0))))
        return _table(lo, hi, p / np.sqrt(np.sum(p**2) / _CELLS))
    raise ValueError(f"unknown pulse {kind!r}; choose from {PULSES}")


@lru_cache(maxsize=16)
def frequency_pulse(bt: float | None) -> PulseTable:
    """CPM phase pulse ``q(u)`` rising from 0 to 1: linear over one symbol, or Gaussian-filtered with product ``bt``."""
    if bt is None:
        return PulseTable(0, 1, np.arange(_CELLS) / _CELLS, np.full(_CELLS, 1.0 / _CELLS))
    if bt < 0.2:  # noqa: PLR2004
        raise ValueError("Gaussian CPM needs bt >= 0.2")
    lo, hi = -_GAUSS_SPAN, _GAUSS_SPAN + 1
    u = lo + np.arange((hi - lo) * _CELLS + 1) / _CELLS
    return _table(lo, hi, _gauss_ramp(u, bt) - _gauss_ramp(u - 1.0, bt))


def pulse_mui_factor(table: PulseTable) -> float:
    """``integral R(tau)^2 dtau / R(0)^2`` of the pulse autocorrelation: 2/3 for rect, ``1 - rolloff/4`` for RRC."""
    p = table.value + 0.5 * table.slope
    r = np.fft.irfft(np.abs(np.fft.rfft(p, 2 * p.size)) ** 2)
    return float(np.sum(r**2) / (_CELLS * r[0] ** 2))


@njit(cache=True, nogil=True)
def _pulse_sum(u: np.ndarray, sym: np.ndarray, jitter: np.ndarray, wrap: bool, lo: int, hi: int, value: np.ndarray, slope: np.ndarray, out: np.ndarray) -> None:
    n_sym = sym.size
    n_cell = value.size
    pad = 1 if jitter.size else 0
    for i in range(u.size):
        base = int(np.floor(u[i]))
        acc = 0.0 + 0.0j
        for k in range(base - hi + 1 - pad, base - lo + 1 + pad):
            j = k
            if wrap:
                j = k % n_sym
            elif k < 0 or k >= n_sym:
                continue
            x = u[i] - k
            if pad:
                x -= jitter[j]
            x = (x - lo) * _CELLS
            if x < 0.0 or x >= n_cell:
                continue
            c = int(x)
            acc += sym[j] * (value[c] + (x - c) * slope[c])
        out[i] = acc


def linear_pulse_train(u: np.ndarray, symbols: np.ndarray, table: PulseTable, *, jitter: np.ndarray | None = None, wrap: bool = False) -> np.ndarray:
    """``sum_k symbols[k] * p(u - k - jitter[k])`` at every ``u`` (chips); ``wrap`` repeats the symbols for ever."""
    u = np.ascontiguousarray(u, dtype=np.float64)
    out = np.empty(u.size, dtype=np.complex128)
    _pulse_sum(u, np.ascontiguousarray(symbols, dtype=np.complex128), _NO_JITTER if jitter is None else jitter, wrap, table.lo, table.hi, table.value, table.slope, out)
    return out


def cpm_phase(u: np.ndarray, symbols: np.ndarray, mod_index: float, table: PulseTable) -> np.ndarray:
    """CPM phase ``pi*h*sum_k a[k]*q(u - k)`` in radians, zero before the first symbol."""
    done = np.concatenate([[0.0], np.cumsum(symbols, dtype=np.float64)])  # symbols whose phase pulse has already reached 1
    passed = np.clip(np.floor(u).astype(np.int64) - table.hi + 1, 0, done.size - 1)
    return np.pi * mod_index * (linear_pulse_train(u, symbols, table).real + done[passed])
