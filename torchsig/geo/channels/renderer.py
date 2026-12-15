"""Stateful fractional-delay channel renderer and carrier-phase-stripped moving-link interpolation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.geo.channels.base import PathTable

__all__ = [
    "ChannelRenderer",
    "StatefulFractionalDelayLine",
    "interpolate_moving_path_tables",
]


def _fractional_delay_kernel(frac: float, num_taps: int, beta: float) -> np.ndarray:
    """Return Kaiser-windowed sinc FIR kernel delaying input by ``half + frac`` samples."""
    half = num_taps // 2
    k = np.arange(num_taps, dtype=np.float64) - float(half)
    win = np.kaiser(num_taps, float(beta))
    h = np.sinc(k - float(frac)) * win
    s = float(np.sum(h))
    if abs(s) > 0.0:
        h /= s
    return h


class StatefulFractionalDelayLine:
    """Causal multi-tap fractional delay line preserving ring history across arbitrary chunks.

    Every sample passes through a fixed causal pipeline offset ``pipeline_latency_samples = num_taps // 2``
    so any physical delay ``delay_s >= 0`` (even sub-sample delays like ``0.667`` samples at 20 MS/s)
    is realized strictly causally without needing future chunk lookahead and while preserving exact
    inter-path / inter-receiver differential delays and frequency-domain phase slope ``-2*pi*f*tau``.
    """

    def __init__(
        self,
        sample_rate_hz: float,
        *,
        num_taps: int = 63,
        kaiser_beta: float = 8.0,
    ) -> None:
        if sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if num_taps < 3 or num_taps % 2 == 0:  # noqa: PLR2004
            raise ValueError("num_taps must be an odd integer >= 3")
        self.sample_rate_hz = float(sample_rate_hz)
        self.num_taps = int(num_taps)
        self.half = self.num_taps // 2
        self.kaiser_beta = float(kaiser_beta)
        self.pipeline_latency_s = self.half / self.sample_rate_hz
        self._history = np.zeros(0, dtype=np.complex128)
        self._kernel_cache: dict[float, np.ndarray] = {}

    def _get_kernel(self, frac: float) -> np.ndarray:
        key = round(float(frac), 12)
        if key not in self._kernel_cache:
            self._kernel_cache[key] = _fractional_delay_kernel(frac, self.num_taps, self.kaiser_beta)
        return self._kernel_cache[key]

    def reset(self) -> None:
        """Clear saved history buffer."""
        self._history = np.zeros(0, dtype=np.complex128)

    def apply_paths(
        self,
        tx_iq: np.ndarray,
        delays_s: Sequence[float] | np.ndarray,
        coeffs: Sequence[complex] | np.ndarray,
    ) -> np.ndarray:
        """Apply coherent sum of delayed/scaled paths preserving history for future chunks."""
        arr = np.asarray(tx_iq)
        n = arr.size
        if n == 0:
            return np.empty(0, dtype=np.complex64)
        work = arr.astype(np.complex128, copy=False).reshape(-1)
        delays = np.asarray(delays_s, dtype=np.float64).reshape(-1)
        gains = np.asarray(coeffs, dtype=np.complex128).reshape(-1)
        if delays.size != gains.size:
            raise ValueError("delays_s and coeffs must have equal length")

        if delays.size == 0:
            max_need = self.num_taps
        else:
            max_delay_samp = math.floor(float(np.max(delays)) * self.sample_rate_hz)
            max_need = max_delay_samp + self.num_taps - 1

        # Pad past history on left with zeros up to max_need if needed, then slice last max_need
        hist = np.concatenate([np.zeros(max_need - self._history.size, dtype=np.complex128), self._history]) if self._history.size < max_need else self._history[-max_need:]

        ext = np.concatenate([hist, work])
        hist_offset = hist.size
        out = np.zeros(n, dtype=np.complex128)
        n_idx = np.arange(n, dtype=np.int64)[:, None]
        tap_idx = np.arange(self.num_taps, dtype=np.int64)[None, :]

        for d_sec, gain in zip(delays, gains, strict=True):
            if abs(gain) == 0.0:
                continue
            d_samp = float(d_sec) * self.sample_rate_hz
            if d_samp < 0.0:
                raise ValueError(f"Physical delay must be non-negative, got {d_sec}")
            d_int = math.floor(d_samp)
            frac = d_samp - float(d_int)
            h = self._get_kernel(frac)
            # Sample n requires ext[hist_offset + n - d_int - k] for k in 0..num_taps-1
            gather_idx = hist_offset + n_idx - d_int - tap_idx
            delayed = ext[gather_idx] @ h
            out += gain * delayed

        if max_need > 0:
            self._history = ext[-max_need:].copy()
        return out.astype(np.complex64)

    def snapshot(self) -> dict[str, Any]:
        """Serialize delay-line ring history."""
        return {"history": self._history.copy()}

    def restore(self, state: dict[str, Any]) -> None:
        """Restore delay-line ring history."""
        self._history = np.asarray(state["history"], dtype=np.complex128).copy()


def interpolate_moving_path_tables(
    kf_times_s: np.ndarray,
    kf_tables: Sequence[PathTable],
    sample_times_s: np.ndarray,
    *,
    rx_id: str,
    tx_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate delays and carrier-phase-stripped complex gains across keyframes.

    Prevents phasor cancellation on moving links when ``|delta_tau * carrier_hz| > 0.25`` by:
      1. Stripping ``exp(-j * 2 * pi * f_c * tau)`` from keyframe coefficients.
      2. Cubic-spline interpolating ``tau(t)`` and linearly interpolating the slow envelope.
      3. Re-applying exact ``exp(-j * 2 * pi * f_c * tau(t))`` at every sample timestamp ``t``.
    """
    t_kf = np.asarray(kf_times_s, dtype=np.float64)
    t_out = np.asarray(sample_times_s, dtype=np.float64)
    if t_kf.size < 2 or len(kf_tables) != t_kf.size:  # noqa: PLR2004
        raise ValueError("kf_times_s and kf_tables must align and contain at least 2 keyframes")

    carrier_hz = float(kf_tables[0].carrier_hz)
    n_paths = kf_tables[0].delay_s.shape[-1]
    taus_kf = np.zeros((t_kf.size, n_paths), dtype=np.float64)
    coeffs_kf = np.zeros((t_kf.size, n_paths), dtype=np.complex128)
    valid_all = np.ones((t_kf.size, n_paths), dtype=bool)

    for ki, tbl in enumerate(kf_tables):
        r_idx = tbl.rx_ids.index(rx_id)
        t_idx = tbl.tx_ids.index(tx_id)
        taus_kf[ki] = tbl.delay_s[r_idx, 0, t_idx, 0]
        coeffs_kf[ki] = tbl.coeff[r_idx, 0, t_idx, 0]
        valid_all[ki] = tbl.valid[r_idx, 0, t_idx, 0]

    # Only interpolate paths active across all keyframes for coherent trajectory check
    active = np.all(valid_all, axis=0)
    p_idx = np.flatnonzero(active)
    n_active = p_idx.size
    n_s = t_out.size
    delays_out = np.zeros((n_active, n_s), dtype=np.float64)
    gains_out = np.zeros((n_active, n_s), dtype=np.complex128)

    two_pi_fc = 2.0 * math.pi * carrier_hz
    for out_i, p in enumerate(p_idx):
        tau_p = taus_kf[:, p]
        env_p = coeffs_kf[:, p] * np.exp(+1j * two_pi_fc * tau_p)
        cs = CubicSpline(t_kf, tau_p, bc_type="natural")
        tau_s = cs(t_out)
        env_s = np.interp(t_out, t_kf, env_p.real) + 1j * np.interp(t_out, t_kf, env_p.imag)
        delays_out[out_i] = tau_s
        gains_out[out_i] = env_s * np.exp(-1j * two_pi_fc * tau_s)

    return delays_out, gains_out


class ChannelRenderer:
    """Apply a :class:`PathTable` (static or moving) to a transmitter complex baseband signal."""

    def __init__(self, sample_rate_hz: float, *, num_taps: int = 63, kaiser_beta: float = 8.0) -> None:
        self.delay_line = StatefulFractionalDelayLine(sample_rate_hz, num_taps=num_taps, kaiser_beta=kaiser_beta)

    @property
    def pipeline_latency_samples(self) -> int:
        """Constant causal FIR filter half-length latency in samples."""
        return self.delay_line.half

    @property
    def pipeline_latency_s(self) -> float:
        """Constant causal FIR filter latency in seconds."""
        return self.delay_line.pipeline_latency_s

    def apply(self, tx_iq: np.ndarray, path_table: PathTable, *, tx_id: str, rx_id: str) -> np.ndarray:
        """Propagate ``tx_iq`` across all valid paths between ``tx_id`` and ``rx_id``."""
        delays, coeffs = path_table.link_taps(rx_id, tx_id)
        return self.delay_line.apply_paths(tx_iq, delays, coeffs)

    def apply_moving(
        self,
        tx_iq: np.ndarray,
        kf_times_s: np.ndarray,
        kf_tables: Sequence[PathTable],
        sample_times_s: np.ndarray,
        *,
        tx_id: str,
        rx_id: str,
    ) -> np.ndarray:
        """Propagate ``tx_iq`` through a continuous time-varying moving link using stripped envelope interpolation."""
        arr = np.asarray(tx_iq, dtype=np.complex128).reshape(-1)
        delays_out, gains_out = interpolate_moving_path_tables(kf_times_s, kf_tables, sample_times_s, rx_id=rx_id, tx_id=tx_id)
        if delays_out.shape[0] == 0:
            return np.zeros(arr.size, dtype=np.complex64)
        out = np.zeros(arr.size, dtype=np.complex128)
        fs = self.delay_line.sample_rate_hz
        idx_samples = np.arange(arr.size, dtype=np.float64)
        # Cubic interpolation of tx_iq evaluated at delayed sample coordinate n - (tau(t) - tau_0)*fs
        # while applying exact time-varying RF carrier phase gains_out[p, n].
        for p in range(delays_out.shape[0]):
            d_samp = delays_out[p] * fs
            src_idx = idx_samples - d_samp
            re_i = np.interp(src_idx, idx_samples, arr.real, left=0.0, right=0.0)
            im_i = np.interp(src_idx, idx_samples, arr.imag, left=0.0, right=0.0)
            out += gains_out[p] * (re_i + 1j * im_i)
        return out.astype(np.complex64)

    def snapshot(self) -> dict[str, Any]:
        """Serialize internal delay-line state."""
        return self.delay_line.snapshot()

    def restore(self, state: dict[str, Any]) -> None:
        """Restore internal delay-line state."""
        self.delay_line.restore(state)
