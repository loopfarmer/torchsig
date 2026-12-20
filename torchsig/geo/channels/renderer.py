"""Stateful fractional-delay channel renderer and carrier-phase-stripped moving-link interpolation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.geo.channels.base import PathTable

__all__ = [
    "ChannelRenderer",
    "SessionLinkChannelApplier",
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
        tap_len = self.num_taps

        for d_sec, gain in zip(delays, gains, strict=True):
            if abs(gain) == 0.0:
                continue
            d_samp = float(d_sec) * self.sample_rate_hz
            if d_samp < 0.0:
                raise ValueError(f"Physical delay must be non-negative, got {d_sec}")
            d_int = math.floor(d_samp)
            frac = d_samp - float(d_int)
            h = self._get_kernel(frac)
            # Slice ext covering ext[hist_offset + i - d_int - k] for i in [0, n), k in [0, tap_len)
            s_lo = hist_offset - d_int - (tap_len - 1)
            s_hi = hist_offset + n - d_int
            seg = ext[s_lo:s_hi]
            if n >= 256:  # noqa: PLR2004
                delayed = sp_signal.oaconvolve(seg, h, mode="valid")
            else:
                delayed = np.convolve(seg, h, mode="valid")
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

    # Interpolate each path across its contiguous valid keyframe segments with smooth
    # birth/death cosine crossfades so moving LOS <-> NLOS transitions stay continuous.
    n_kf = t_kf.size
    n_s = t_out.size
    two_pi_fc = 2.0 * math.pi * carrier_hz
    delays_list: list[np.ndarray] = []
    gains_list: list[np.ndarray] = []
    fade_len = min(32, max(2, n_s // 16))

    for p in range(n_paths):
        v_p = valid_all[:, p]
        if not np.any(v_p):
            continue
        # Find contiguous True runs in v_p
        k = 0
        while k < n_kf:
            if not v_p[k]:
                k += 1
                continue
            k_end = k
            while k_end + 1 < n_kf and v_p[k_end + 1]:
                k_end += 1
            seg_t = t_kf[k : k_end + 1]
            tau_p = taus_kf[k : k_end + 1, p]
            env_p = coeffs_kf[k : k_end + 1, p] * np.exp(+1j * two_pi_fc * tau_p)

            if seg_t.size == 1:
                t_lo = t_kf[max(0, k - 1)]
                t_hi = t_kf[min(n_kf - 1, k + 1)]
                mask_s = (t_out >= t_lo) & (t_out <= t_hi)
                tau_s = np.full(n_s, float(tau_p[0]), dtype=np.float64)
                env_s = np.zeros(n_s, dtype=np.complex128)
                env_s[mask_s] = env_p[0]
            else:
                if seg_t.size >= 3:  # noqa: PLR2004
                    cs = CubicSpline(seg_t, tau_p, bc_type="natural")
                    tau_s = cs(np.clip(t_out, seg_t[0], seg_t[-1]))
                else:
                    tau_s = np.interp(t_out, seg_t, tau_p)
                in_seg = (t_out >= seg_t[0]) & (t_out <= seg_t[-1])
                env_r = np.interp(t_out, seg_t, env_p.real, left=0.0, right=0.0)
                env_i = np.interp(t_out, seg_t, env_p.imag, left=0.0, right=0.0)
                env_s = np.where(in_seg, env_r + 1j * env_i, 0.0 + 0.0j)

            # Cosine taper only on interior birth/death edges (not at global t_kf[0]/[-1])
            active_idx = np.flatnonzero(np.abs(env_s) > 0.0)
            if active_idx.size > 0:
                if k > 0:
                    f_n = min(fade_len, active_idx.size)
                    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, f_n + 1) / (f_n + 1)))
                    env_s[active_idx[:f_n]] *= ramp
                if k_end < n_kf - 1:
                    f_n = min(fade_len, active_idx.size)
                    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(f_n, 0, -1) / (f_n + 1)))
                    env_s[active_idx[-f_n:]] *= ramp
                delays_list.append(tau_s)
                gains_list.append(env_s * np.exp(-1j * two_pi_fc * tau_s))
            k = k_end + 1

    if not delays_list:
        return np.zeros((0, n_s), dtype=np.float64), np.zeros((0, n_s), dtype=np.complex128)
    return np.stack(delays_list, axis=0), np.stack(gains_list, axis=0)


def _catmull_rom_resample(sig: np.ndarray, src_idx: np.ndarray) -> np.ndarray:
    """Evaluate complex signal ``sig`` at continuous indices ``src_idx`` via 4-point Catmull-Rom cubic interpolation."""
    n = sig.size
    if n == 0 or src_idx.size == 0:
        return np.zeros(src_idx.size, dtype=np.complex128)
    i1 = np.floor(src_idx).astype(np.int64)
    u = src_idx - i1.astype(np.float64)
    valid = (i1 >= 0) & (i1 < n)
    i0 = np.clip(i1 - 1, 0, n - 1)
    ic = np.clip(i1, 0, n - 1)
    i2 = np.clip(i1 + 1, 0, n - 1)
    i3 = np.clip(i1 + 2, 0, n - 1)
    p0 = sig[i0]
    p1 = sig[ic]
    p2 = sig[i2]
    p3 = sig[i3]
    u2 = u * u
    u3 = u2 * u
    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )
    out = np.where(valid, out, 0.0 + 0.0j)
    return out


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
        # 4-point Catmull-Rom cubic interpolation of tx_iq evaluated at delayed sample coordinate
        # n - tau(t)*fs while applying exact time-varying RF carrier phase gains_out[p, n].
        for p in range(delays_out.shape[0]):
            d_samp = delays_out[p] * fs
            src_idx = idx_samples - d_samp
            out += gains_out[p] * _catmull_rom_resample(arr, src_idx)
        return out.astype(np.complex64)

    def snapshot(self) -> dict[str, Any]:
        """Serialize internal delay-line state."""
        return self.delay_line.snapshot()

    def restore(self, state: dict[str, Any]) -> None:
        """Restore internal delay-line state."""
        self.delay_line.restore(state)


class SessionLinkChannelApplier:
    """Adapter plugging static or moving :class:`ChannelRenderer` links into ``SessionRenderer.link_appliers``."""

    def __init__(
        self,
        sample_rate_hz: float,
        *,
        tx_id: str,
        rx_id: str,
        path_table: PathTable | None = None,
        kf_times_s: np.ndarray | None = None,
        kf_tables: Sequence[PathTable] | None = None,
        num_taps: int = 63,
        kaiser_beta: float = 8.0,
    ) -> None:
        if path_table is None and (kf_times_s is None or kf_tables is None):
            raise ValueError("Provide either path_table (static) or both kf_times_s and kf_tables (moving)")
        self.sample_rate_hz = float(sample_rate_hz)
        self.tx_id = str(tx_id)
        self.rx_id = str(rx_id)
        self.path_table = path_table
        self.kf_times_s = None if kf_times_s is None else np.asarray(kf_times_s, dtype=np.float64)
        self.kf_tables = None if kf_tables is None else tuple(kf_tables)
        self.renderer = ChannelRenderer(sample_rate_hz, num_taps=num_taps, kaiser_beta=kaiser_beta)

    def process(self, tx_iq: np.ndarray, *, start_sample: int = 0) -> np.ndarray:
        """Apply the static or moving link channel to ``tx_iq`` starting at ``start_sample``."""
        arr = np.asarray(tx_iq, dtype=np.complex64).reshape(-1)
        if self.kf_times_s is not None and self.kf_tables is not None:
            t_s = (np.arange(arr.size, dtype=np.float64) + float(start_sample)) / self.sample_rate_hz
            return self.renderer.apply_moving(
                arr,
                self.kf_times_s,
                self.kf_tables,
                t_s,
                tx_id=self.tx_id,
                rx_id=self.rx_id,
            )
        assert self.path_table is not None
        return self.renderer.apply(arr, self.path_table, tx_id=self.tx_id, rx_id=self.rx_id)

    def snapshot(self) -> dict[str, Any]:
        """Serialize internal delay-line state."""
        return self.renderer.snapshot()

    def restore(self, state: dict[str, Any]) -> None:
        """Restore internal delay-line state."""
        self.renderer.restore(state)
