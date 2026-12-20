"""Stateful FIR filters, SOS IIR filters, and checkpointable exact rational polyphase resamplers."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from scipy import signal as sp_signal

__all__ = [
    "StatefulFIRFilter",
    "StatefulIIRFilter",
    "StatefulRationalResampler",
    "apply_sfo_ppm",
]


def apply_sfo_ppm(arr: np.ndarray, sfo_ppm: float) -> np.ndarray:
    """Apply small continuous sample-clock offset (ppm) via Kaiser-windowed sinc interpolation."""
    n = arr.size
    if n == 0 or abs(float(sfo_ppm)) <= 0.0:
        return arr
    t_out = np.arange(n, dtype=np.float64) / (1.0 + float(sfo_ppm) * 1e-6)
    half = 8
    k = np.arange(-half, half + 1, dtype=np.float64)
    center = np.floor(t_out).astype(np.int64)
    frac = (t_out - center)[:, None] - k[None, :]
    win = np.i0(6.5 * np.sqrt(np.maximum(0.0, 1.0 - (frac / (half + 1.0)) ** 2))) / np.i0(6.5)
    weights = np.sinc(frac) * win
    weights /= np.sum(weights, axis=1, keepdims=True)
    idx = np.clip(center[:, None] + k[None, :].astype(np.int64), 0, n - 1)
    return np.sum(arr[idx] * weights, axis=1)


class StatefulFIRFilter:
    """Causal FIR filter preserving ``lfilter`` state ``zi`` across arbitrary chunk sizes."""

    def __init__(self, taps: np.ndarray, *, group_delay_samples: float | None = None) -> None:
        coeffs = np.asarray(taps, dtype=np.float64).reshape(-1)
        if coeffs.size == 0:
            raise ValueError("FIR taps cannot be empty")
        self.taps = coeffs
        self.group_delay_samples = float(0.5 * (coeffs.size - 1) if group_delay_samples is None else group_delay_samples)
        self._zi = np.zeros(max(0, coeffs.size - 1), dtype=np.complex128)

    def reset(self) -> None:
        """Reset internal filter memory to zero."""
        self._zi = np.zeros(max(0, self.taps.size - 1), dtype=np.complex128)

    def required_input_count(self, num_output_samples: int) -> int:
        """Return exact number of new input samples needed to produce ``num_output_samples``."""
        if num_output_samples < 0:
            raise ValueError("num_output_samples must be >= 0")
        if num_output_samples == 0:
            return 0
        if self.is_identity:
            needed_global = self._next_m + num_output_samples
            return max(0, needed_global - self._global_in_idx)
        m_last = self._next_m + num_output_samples - 1
        needed_global = (m_last * self.down) // self.up + 1
        return max(0, needed_global - self._global_in_idx)

    def process_exact(self, data: np.ndarray, num_output_samples: int) -> np.ndarray:
        """Consume ``data`` and emit exactly ``num_output_samples`` continuous output samples."""
        if num_output_samples < 0:
            raise ValueError("num_output_samples must be >= 0")
        arr = np.asarray(data)
        if arr.ndim != 1:
            raise ValueError(f"StatefulRationalResampler expects 1D array, got shape {arr.shape}")
        if self.is_identity:
            if arr.size != num_output_samples:
                raise ValueError(f"Identity resampler expected {num_output_samples} inputs, got {arr.size}")
            self._global_in_idx += arr.size
            self._next_m += num_output_samples
            return arr.copy()

        was_complex = np.iscomplexobj(arr)
        work = arr.astype(np.complex128 if was_complex else np.float64, copy=False)
        hist = self._history if was_complex else self._history.real

        m_start = self._next_m
        m_stop = m_start + num_output_samples
        if num_output_samples == 0:
            y = np.empty(0, dtype=work.dtype)
        else:
            m_last = m_stop - 1
            q_last = (m_last * self.down) // self.up
            in_end = self._global_in_idx + work.size
            if q_last >= in_end:
                raise ValueError(f"Insufficient input samples ({work.size}) to produce {num_output_samples} outputs (need up to q={q_last}, have in_end={in_end})")
            ext = np.concatenate([hist, work])
            m_arr = np.arange(m_start, m_stop, dtype=np.int64)
            prod = m_arr * self.down
            q_arr = prod // self.up
            r_arr = prod % self.up
            q_local = q_arr - self._global_in_idx + self._hist_len
            p_offsets = np.arange(self.phase_len, dtype=np.int64)[None, :]
            samples_mat = ext[q_local[:, None] - p_offsets]
            branches = self._poly[r_arr]
            y = np.sum(branches * samples_mat, axis=1)

        if self._hist_len > 0 and arr.size > 0:
            combined = np.concatenate([self._history, arr.astype(np.complex128, copy=False)])
            self._history = combined[-self._hist_len :].copy()
        self._global_in_idx += arr.size
        self._next_m = m_stop

        if was_complex:
            return y.astype(np.complex64 if arr.dtype == np.complex64 else np.complex128, copy=False)
        return y.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)

    def process(self, data: np.ndarray) -> np.ndarray:
        """Filter ``data`` while carrying state across calls, preserving input real/complex precision class."""
        arr = np.asarray(data)
        if arr.size == 0:
            return arr.copy()
        was_complex = np.iscomplexobj(arr)
        work = arr.astype(np.complex128 if was_complex else np.float64, copy=False)
        zi = self._zi if was_complex else self._zi.real.copy()
        if self.taps.size == 1:
            y = self.taps[0] * work
        else:
            y, zf = sp_signal.lfilter(self.taps, [1.0], work, zi=zi)
            self._zi = np.asarray(zf, dtype=np.complex128)
        if was_complex:
            return y.astype(np.complex64 if arr.dtype == np.complex64 else np.complex128, copy=False)
        return y.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)

    def snapshot(self) -> dict[str, Any]:
        """Serialize filter state for checkpoints."""
        return {"zi": self._zi.copy()}

    def restore(self, state: dict[str, Any]) -> None:
        """Restore filter state from a snapshot."""
        self._zi = np.asarray(state["zi"], dtype=np.complex128).copy()


class StatefulIIRFilter:
    """Second-order-sections IIR filter preserving ``sosfilt`` state across chunks."""

    def __init__(self, sos: np.ndarray) -> None:
        arr = np.asarray(sos, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6:  # noqa: PLR2004
            raise ValueError(f"Expected SOS matrix of shape (n_sections, 6), got {arr.shape}")
        self.sos = arr
        self._zi = np.zeros((arr.shape[0], 2), dtype=np.complex128)

    def reset(self) -> None:
        """Reset internal SOS state to zero."""
        self._zi = np.zeros((self.sos.shape[0], 2), dtype=np.complex128)

    def required_input_count(self, num_output_samples: int) -> int:
        """Return exact number of new input samples needed to produce ``num_output_samples``."""
        if num_output_samples < 0:
            raise ValueError("num_output_samples must be >= 0")
        if num_output_samples == 0:
            return 0
        if self.is_identity:
            needed_global = self._next_m + num_output_samples
            return max(0, needed_global - self._global_in_idx)
        m_last = self._next_m + num_output_samples - 1
        needed_global = (m_last * self.down) // self.up + 1
        return max(0, needed_global - self._global_in_idx)

    def process_exact(self, data: np.ndarray, num_output_samples: int) -> np.ndarray:
        """Consume ``data`` and emit exactly ``num_output_samples`` continuous output samples."""
        if num_output_samples < 0:
            raise ValueError("num_output_samples must be >= 0")
        arr = np.asarray(data)
        if arr.ndim != 1:
            raise ValueError(f"StatefulRationalResampler expects 1D array, got shape {arr.shape}")
        if self.is_identity:
            if arr.size != num_output_samples:
                raise ValueError(f"Identity resampler expected {num_output_samples} inputs, got {arr.size}")
            self._global_in_idx += arr.size
            self._next_m += num_output_samples
            return arr.copy()

        was_complex = np.iscomplexobj(arr)
        work = arr.astype(np.complex128 if was_complex else np.float64, copy=False)
        hist = self._history if was_complex else self._history.real

        m_start = self._next_m
        m_stop = m_start + num_output_samples
        if num_output_samples == 0:
            y = np.empty(0, dtype=work.dtype)
        else:
            m_last = m_stop - 1
            q_last = (m_last * self.down) // self.up
            in_end = self._global_in_idx + work.size
            if q_last >= in_end:
                raise ValueError(f"Insufficient input samples ({work.size}) to produce {num_output_samples} outputs (need up to q={q_last}, have in_end={in_end})")
            ext = np.concatenate([hist, work])
            m_arr = np.arange(m_start, m_stop, dtype=np.int64)
            prod = m_arr * self.down
            q_arr = prod // self.up
            r_arr = prod % self.up
            q_local = q_arr - self._global_in_idx + self._hist_len
            p_offsets = np.arange(self.phase_len, dtype=np.int64)[None, :]
            samples_mat = ext[q_local[:, None] - p_offsets]
            branches = self._poly[r_arr]
            y = np.sum(branches * samples_mat, axis=1)

        if self._hist_len > 0 and arr.size > 0:
            combined = np.concatenate([self._history, arr.astype(np.complex128, copy=False)])
            self._history = combined[-self._hist_len :].copy()
        self._global_in_idx += arr.size
        self._next_m = m_stop

        if was_complex:
            return y.astype(np.complex64 if arr.dtype == np.complex64 else np.complex128, copy=False)
        return y.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)

    def process(self, data: np.ndarray) -> np.ndarray:
        """Filter ``data`` while carrying SOS state across calls."""
        arr = np.asarray(data)
        if arr.size == 0:
            return arr.copy()
        was_complex = np.iscomplexobj(arr)
        work = arr.astype(np.complex128 if was_complex else np.float64, copy=False)
        zi = self._zi if was_complex else self._zi.real.copy()
        y, zf = sp_signal.sosfilt(self.sos, work, zi=zi)
        self._zi = np.asarray(zf, dtype=np.complex128)
        if was_complex:
            return y.astype(np.complex64 if arr.dtype == np.complex64 else np.complex128, copy=False)
        return y.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)

    def snapshot(self) -> dict[str, Any]:
        """Serialize SOS filter state."""
        return {"zi": self._zi.copy()}

    def restore(self, state: dict[str, Any]) -> None:
        """Restore SOS filter state."""
        self._zi = np.asarray(state["zi"], dtype=np.complex128).copy()


class StatefulRationalResampler:
    """Exact checkpointable polyphase FIR resampler for rational rate ratios ``out_rate / in_rate``.

    Guarantees chunked vs one-shot equivalence across arbitrary prime/odd block sizes by
    retaining exact input history and global output sample phase ``next_m``.
    """

    def __init__(
        self,
        in_rate_hz: float | Fraction,
        out_rate_hz: float | Fraction,
        *,
        taps_per_phase: int = 24,
        kaiser_beta: float = 7.0,
        max_denominator: int = 10000,
    ) -> None:
        r_in = in_rate_hz if isinstance(in_rate_hz, Fraction) else Fraction(str(in_rate_hz))
        r_out = out_rate_hz if isinstance(out_rate_hz, Fraction) else Fraction(str(out_rate_hz))
        if r_in <= 0 or r_out <= 0:
            raise ValueError("Input and output sample rates must be positive")
        ratio = (r_out / r_in).limit_denominator(max_denominator)
        self.up = ratio.numerator
        self.down = ratio.denominator
        self.in_rate_hz = r_in
        self.out_rate_hz = r_out
        self.is_identity = self.up == 1 and self.down == 1

        self.phase_len = int(taps_per_phase)
        if self.phase_len < 2:  # noqa: PLR2004
            raise ValueError("taps_per_phase must be >= 2")

        if self.is_identity:
            self._poly = np.ones((1, 1), dtype=np.float64)
            self._hist_len = 0
        else:
            total_taps = self.up * self.phase_len
            max_rate = max(self.up, self.down)
            fc = 0.45 / float(max_rate)
            # Design symmetric prototype in upsampled domain scaled so passband gain is 1.0
            proto = sp_signal.firwin(total_taps, 2.0 * fc, window=("kaiser", float(kaiser_beta)))
            proto = (proto / np.sum(proto)) * float(self.up)
            # Arrange poly[r, p] = proto[r + p * up] so branch r computes sum_p poly[r, p] * x[q - p]
            self._poly = proto.reshape(self.phase_len, self.up).T.copy()
            # Keep full phase_len history so when m_start shares q = global_in_idx - 1 with prior block,
            # q_local - (phase_len - 1) stays >= 0 (never wraps to negative numpy index).
            self._hist_len = self.phase_len

        self._history = np.zeros(self._hist_len, dtype=np.complex128)
        self._global_in_idx = 0
        self._next_m = 0

    @property
    def input_cursor(self) -> int:
        """Current consumed input sample index."""
        return int(self._global_in_idx)

    def reset(self) -> None:
        """Reset history buffer and phase indices."""
        self._history = np.zeros(self._hist_len, dtype=np.complex128)
        self._global_in_idx = 0
        self._next_m = 0

    def required_input_count(self, num_output_samples: int) -> int:
        """Return exact number of new input samples needed to produce ``num_output_samples``."""
        if num_output_samples < 0:
            raise ValueError("num_output_samples must be >= 0")
        if num_output_samples == 0:
            return 0
        if self.is_identity:
            needed_global = self._next_m + num_output_samples
            return max(0, needed_global - self._global_in_idx)
        m_last = self._next_m + num_output_samples - 1
        needed_global = (m_last * self.down) // self.up + 1
        return max(0, needed_global - self._global_in_idx)

    def process_exact(self, data: np.ndarray, num_output_samples: int) -> np.ndarray:
        """Consume ``data`` and emit exactly ``num_output_samples`` continuous output samples."""
        if num_output_samples < 0:
            raise ValueError("num_output_samples must be >= 0")
        arr = np.asarray(data)
        if arr.ndim != 1:
            raise ValueError(f"StatefulRationalResampler expects 1D array, got shape {arr.shape}")
        if self.is_identity:
            if arr.size != num_output_samples:
                raise ValueError(f"Identity resampler expected {num_output_samples} inputs, got {arr.size}")
            self._global_in_idx += arr.size
            self._next_m += num_output_samples
            return arr.copy()

        was_complex = np.iscomplexobj(arr)
        work = arr.astype(np.complex128 if was_complex else np.float64, copy=False)
        hist = self._history if was_complex else self._history.real

        m_start = self._next_m
        m_stop = m_start + num_output_samples
        if num_output_samples == 0:
            y = np.empty(0, dtype=work.dtype)
        else:
            m_last = m_stop - 1
            q_last = (m_last * self.down) // self.up
            in_end = self._global_in_idx + work.size
            if q_last >= in_end:
                raise ValueError(f"Insufficient input samples ({work.size}) to produce {num_output_samples} outputs (need up to q={q_last}, have in_end={in_end})")
            ext = np.concatenate([hist, work])
            m_arr = np.arange(m_start, m_stop, dtype=np.int64)
            prod = m_arr * self.down
            q_arr = prod // self.up
            r_arr = prod % self.up
            q_local = q_arr - self._global_in_idx + self._hist_len
            p_offsets = np.arange(self.phase_len, dtype=np.int64)[None, :]
            samples_mat = ext[q_local[:, None] - p_offsets]
            branches = self._poly[r_arr]
            y = np.sum(branches * samples_mat, axis=1)

        if self._hist_len > 0 and arr.size > 0:
            combined = np.concatenate([self._history, arr.astype(np.complex128, copy=False)])
            self._history = combined[-self._hist_len :].copy()
        self._global_in_idx += arr.size
        self._next_m = m_stop

        if was_complex:
            return y.astype(np.complex64 if arr.dtype == np.complex64 else np.complex128, copy=False)
        return y.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)

    def process(self, data: np.ndarray) -> np.ndarray:
        """Resample next contiguous input block preserving exact phase and boundary continuity."""
        arr = np.asarray(data)
        if arr.ndim != 1:
            raise ValueError(f"StatefulRationalResampler expects 1D array, got shape {arr.shape}")
        if arr.size == 0:
            return arr.copy()
        if self.is_identity:
            self._global_in_idx += arr.size
            self._next_m += arr.size
            return arr.copy()

        was_complex = np.iscomplexobj(arr)
        work = arr.astype(np.complex128 if was_complex else np.float64, copy=False)
        hist = self._history if was_complex else self._history.real

        n_in = work.size
        in_end = self._global_in_idx + n_in
        # Produce all output indices m where floor(m * down / up) < in_end
        max_m_plus_1 = ((in_end * self.up) - 1) // self.down + 1
        m_start = self._next_m
        m_stop = max(m_start, max_m_plus_1)

        if m_stop == m_start:
            y = np.empty(0, dtype=work.dtype)
        else:
            ext = np.concatenate([hist, work])
            m_arr = np.arange(m_start, m_stop, dtype=np.int64)
            prod = m_arr * self.down
            q_arr = prod // self.up
            r_arr = prod % self.up
            q_local = q_arr - self._global_in_idx + self._hist_len
            p_offsets = np.arange(self.phase_len, dtype=np.int64)[None, :]
            samples_mat = ext[q_local[:, None] - p_offsets]
            branches = self._poly[r_arr]
            y = np.sum(branches * samples_mat, axis=1)

        # Update trailing history of length hist_len
        if self._hist_len > 0:
            combined = np.concatenate([self._history, arr.astype(np.complex128, copy=False)])
            self._history = combined[-self._hist_len :].copy()
        self._global_in_idx = in_end
        self._next_m = m_stop

        if was_complex:
            return y.astype(np.complex64 if arr.dtype == np.complex64 else np.complex128, copy=False)
        return y.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)

    def snapshot(self) -> dict[str, Any]:
        """Serialize resampler state for random-seek checkpoints."""
        return {
            "history": self._history.copy(),
            "global_in_idx": int(self._global_in_idx),
            "next_m": int(self._next_m),
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Restore resampler state from checkpoint."""
        self._history = np.asarray(state["history"], dtype=np.complex128).copy()
        self._global_in_idx = int(state["global_in_idx"])
        self._next_m = int(state["next_m"])
