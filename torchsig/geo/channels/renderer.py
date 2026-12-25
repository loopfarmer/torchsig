"""Stateful fractional-delay channel renderer and carrier-phase-stripped moving-link interpolation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numba import njit
from scipy import signal as sp_signal
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment

from torchsig.geo.channels.base import C_LIGHT_MPS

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


_TABLE_PHASES = 1024  # rows of the varying-delay kernel table; linear interpolation between rows errs by about -115 dB
_FADE_SAMPLES = 32  # length of the cross-fade when a path appears or disappears


# Reassociation lets the tap loop vectorise; each output sample sums the same taps in the same order however the input is cut
@njit(cache=True, nogil=True, fastmath={"reassoc", "contract", "nsz"})
def _varying_delay_core(ext: np.ndarray, hist: int, delays: np.ndarray, gains: np.ndarray, table: np.ndarray, out: np.ndarray) -> None:
    """Add ``sum_p gains[p, n] * (ext * h)(n + hist - delays[p, n])`` to ``out``; ``table`` has one kernel per 1/1024 sample."""
    phases, taps = table.shape[0] - 1, table.shape[1]
    for p in range(delays.shape[0]):
        for n in range(delays.shape[1]):
            g = gains[p, n]
            if g == 0.0:
                continue
            d = delays[p, n]
            whole = math.floor(d)
            row = (d - whole) * phases
            r = min(int(row), phases - 1)
            w = row - r
            newest = n + hist - int(whole)
            re = im = 0.0
            for k in range(taps):
                h = table[r, k] + w * (table[r + 1, k] - table[r, k])
                x = ext[newest - k]
                re += h * x.real
                im += h * x.imag
            out[n] += g * complex(re, im)


class StatefulFractionalDelayLine:
    """Causal multi-tap fractional delay line preserving ring history across arbitrary chunks.

    Every sample passes through a fixed causal pipeline offset ``pipeline_latency_samples = num_taps // 2``
    so any physical delay ``delay_s >= 0`` (even sub-sample delays like ``0.667`` samples at 20 MS/s)
    is realized strictly causally without needing future chunk lookahead and while preserving exact
    inter-path / inter-receiver differential delays and frequency-domain phase slope ``-2*pi*f*tau``.
    Constant and time-varying delays use the same kernel, latency and history. With the default 63 taps the
    interpolation error is below -75 dB for signals within 0.4 of the sample rate either side of zero.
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
        self._table: np.ndarray | None = None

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

        ext, hist_offset = self._extend(work, max_need)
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
            convolve = sp_signal.oaconvolve if n >= 256 else np.convolve  # noqa: PLR2004
            out += gain * convolve(seg, h, mode="valid")

        return out.astype(np.complex64)

    def apply_varying(self, tx_iq: np.ndarray, delays_s: np.ndarray, gains: np.ndarray, *, max_delay_s: float = 0.0) -> np.ndarray:
        """Coherent sum of paths whose delay and complex gain change with every sample.

        ``delays_s`` and ``gains`` have shape ``(paths, samples)`` and hold the state at the physical time of each output
        sample, which is ``pipeline_latency_s`` before the time of the sample's position in the stream. ``max_delay_s``
        is the largest delay any later chunk will ask for: that much input is kept, so chunking does not change the output.
        """
        work = np.asarray(tx_iq, dtype=np.complex128).reshape(-1)
        delays = np.atleast_2d(np.asarray(delays_s, dtype=np.float64)) * self.sample_rate_hz
        g = np.atleast_2d(np.asarray(gains, dtype=np.complex128))
        if delays.shape != g.shape or (delays.size and delays.shape[1] != work.size):
            raise ValueError("delays_s and gains must both have shape (paths, tx_iq.size)")
        if work.size == 0:
            return np.empty(0, dtype=np.complex64)
        used = delays[g != 0.0]
        if used.size and not float(np.min(used)) >= 0.0:
            raise ValueError(f"Physical delay must be non-negative, got {float(np.min(used)) / self.sample_rate_hz}")
        longest = max(float(max_delay_s) * self.sample_rate_hz, float(np.max(used)) if used.size else 0.0)
        ext, hist = self._extend(work, math.floor(longest) + self.num_taps - 1)
        out = np.zeros(work.size, dtype=np.complex128)
        if used.size:
            if self._table is None:
                self._table = np.stack([_fractional_delay_kernel(q / _TABLE_PHASES, self.num_taps, self.kaiser_beta) for q in range(_TABLE_PHASES + 1)])
            _varying_delay_core(ext, hist, delays, g, self._table, out)
        return out.astype(np.complex64)

    def _extend(self, work: np.ndarray, need: int) -> tuple[np.ndarray, int]:
        """Input with at least ``need`` samples of the past (zeros before the first) in front, and how many; keeps the new past."""
        hist = np.concatenate([np.zeros(max(0, need - self._history.size), dtype=np.complex128), self._history])
        ext = np.concatenate([hist, work])
        self._history = ext[ext.size - hist.size :].copy()
        return ext, hist.size

    def snapshot(self) -> dict[str, Any]:
        """Serialize delay-line ring history."""
        return {"history": self._history.copy()}

    def restore(self, state: dict[str, Any]) -> None:
        """Restore delay-line ring history."""
        self._history = np.asarray(state["history"], dtype=np.complex128).copy()


_MAX_PATH_SPEED_MPS = 10_000.0  # fastest change of path length taken for one physical path
# Assignment cost [s] marking an impossible keyframe-to-keyframe path match
_NO_MATCH_COST = 1e6


def _slot_interactions(tbl: PathTable, r_idx: int, t_idx: int) -> np.ndarray | None:
    """Return ``(depth, n_paths)`` interaction codes for one link, or ``None`` when the layout is unknown."""
    inter = tbl.interactions
    if inter is None:
        return None
    if inter.ndim == 6:  # noqa: PLR2004
        return np.asarray(inter[:, r_idx, 0, t_idx, 0])
    if inter.ndim == 4:  # noqa: PLR2004  (Sionna synthetic_array collapses the antenna axes)
        return np.asarray(inter[:, r_idx, t_idx])
    return None


def _associate_path_tracks(
    t_kf: np.ndarray,
    kf_tables: Sequence[PathTable],
    rx_id: str,
    tx_id: str,
    max_path_speed_mps: float,
) -> list[dict[int, tuple[int, int, int]]]:
    """Group path slots into physical tracks ``{keyframe: (rx_index, tx_index, slot)}``.

    Uses ``PathTable.path_ids`` when every table provides them. Otherwise (e.g. Sionna RT) successive
    keyframes are matched by minimum predicted-delay error among paths with identical interaction types,
    rejecting any match that would need the path length to change faster than ``max_path_speed_mps``.
    """
    links = [(tbl.rx_ids.index(rx_id), tbl.tx_ids.index(tx_id)) for tbl in kf_tables]
    if all(tbl.path_ids is not None for tbl in kf_tables):
        by_id: dict[tuple[int, int], dict[int, tuple[int, int, int]]] = {}
        for ki, (tbl, (r_i, t_i)) in enumerate(zip(kf_tables, links, strict=True)):
            seen: dict[int, int] = {}
            for p in np.flatnonzero(tbl.valid[r_i, 0, t_i, 0]):
                pid = int(tbl.path_ids[r_i, 0, t_i, 0, p])  # type: ignore[index]
                occ = seen.get(pid, 0)
                seen[pid] = occ + 1
                by_id.setdefault((pid, occ), {})[ki] = (r_i, t_i, int(p))
        return list(by_id.values())

    tracks: list[dict[int, tuple[int, int, int]]] = []
    active: list[int] = []
    for ki, (tbl, (r_i, t_i)) in enumerate(zip(kf_tables, links, strict=True)):
        slots = np.flatnonzero(tbl.valid[r_i, 0, t_i, 0])
        matched: dict[int, int] = {}
        if active and slots.size:
            dt = float(t_kf[ki] - t_kf[ki - 1])
            gate_s = float(max_path_speed_mps) * dt / C_LIGHT_MPS + 1e-12
            inter = _slot_interactions(tbl, r_i, t_i)
            cost = np.full((len(active), slots.size), _NO_MATCH_COST)
            for ai, tr_i in enumerate(active):
                pr, pt, ps = tracks[tr_i][ki - 1]
                prev = kf_tables[ki - 1]
                tau_prev = float(prev.delay_s[pr, 0, pt, 0, ps])
                tau_pred = tau_prev
                if ki - 2 in tracks[tr_i]:
                    qr, qt, qs = tracks[tr_i][ki - 2]
                    slope = (tau_prev - float(kf_tables[ki - 2].delay_s[qr, 0, qt, 0, qs])) / float(t_kf[ki - 1] - t_kf[ki - 2])
                    tau_pred += slope * dt
                inter_prev = _slot_interactions(prev, pr, pt)
                for si, s in enumerate(slots):
                    tau_s = float(tbl.delay_s[r_i, 0, t_i, 0, s])
                    if abs(tau_s - tau_prev) > gate_s:
                        continue
                    same_depth = inter is not None and inter_prev is not None and inter.shape[0] == inter_prev.shape[0]
                    if same_depth and not np.array_equal(inter[:, s], inter_prev[:, ps]):
                        continue
                    cost[ai, si] = abs(tau_s - tau_pred)
            for ai, si in zip(*linear_sum_assignment(cost), strict=True):
                if cost[ai, si] < _NO_MATCH_COST:
                    matched[int(si)] = active[int(ai)]
        nxt: list[int] = []
        for si, s in enumerate(slots):
            tr_i = matched.get(si, -1)
            if tr_i < 0:
                tr_i = len(tracks)
                tracks.append({})
            tracks[tr_i][ki] = (r_i, t_i, int(s))
            nxt.append(tr_i)
        active = nxt
    return tracks


def interpolate_moving_path_tables(
    kf_times_s: np.ndarray,
    kf_tables: Sequence[PathTable],
    sample_times_s: np.ndarray,
    *,
    rx_id: str,
    tx_id: str,
    max_path_speed_mps: float = _MAX_PATH_SPEED_MPS,
    fade_s: float | None = None,
    edge_slack_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate delays and carrier-phase-stripped complex gains across keyframes.

    Prevents phasor cancellation on moving links when ``|delta_tau * carrier_hz| > 0.25`` by:
      1. Associating slots across keyframes by physical path identity (never by delay-sorted slot index).
      2. Stripping ``exp(-j * 2 * pi * f_c * tau)`` from keyframe coefficients.
      3. Cubic-spline interpolating ``tau(t)`` and linearly interpolating the slow envelope.
      4. Re-applying exact ``exp(-j * 2 * pi * f_c * tau(t))`` at every sample timestamp ``t``.

    Tables may hold different numbers of paths. A path that appears or disappears between two keyframes is
    extrapolated to the interval midpoint and cross-faded there, so LOS <-> NLOS transitions neither drop
    out nor sweep between unrelated delays. Returns one row per contiguous path segment.

    ``fade_s`` is the cross-fade duration (default 32 sample intervals). Sample times more than ``edge_slack_s``
    (default one sample interval) outside the keyframes raise :class:`ValueError`; within it the end slopes are continued.
    """
    t_kf = np.asarray(kf_times_s, dtype=np.float64)
    t_out = np.asarray(sample_times_s, dtype=np.float64)
    if t_kf.size < 2 or len(kf_tables) != t_kf.size:  # noqa: PLR2004
        raise ValueError("kf_times_s and kf_tables must align and contain at least 2 keyframes")

    n_kf = t_kf.size
    n_s = t_out.size
    two_pi_fc = 2.0 * math.pi * float(kf_tables[0].carrier_hz)
    step_s = float(t_out[1] - t_out[0]) if n_s > 1 else 0.0
    fade_s = _FADE_SAMPLES * step_s if fade_s is None else float(fade_s)
    slack_s = (step_s if edge_slack_s is None else float(edge_slack_s)) + 1e-9
    if n_s and (float(np.min(t_out)) < t_kf[0] - slack_s or float(np.max(t_out)) > t_kf[-1] + slack_s):
        raise ValueError(f"sample times {float(np.min(t_out))}..{float(np.max(t_out))} s lie outside the keyframes {t_kf[0]}..{t_kf[-1]} s")

    def _gate(t_a: float, t_b: float) -> np.ndarray:
        """Raised-cosine 0 -> 1 step centred on the midpoint of keyframe interval ``[t_a, t_b]``."""
        width = max(min(fade_s, 0.5 * (t_b - t_a)), 1e-15)
        x = np.clip((t_out - 0.5 * (t_a + t_b)) / width + 0.5, 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * x))

    delays_list: list[np.ndarray] = []
    gains_list: list[np.ndarray] = []

    for track in _associate_path_tracks(t_kf, kf_tables, rx_id, tx_id, max_path_speed_mps):
        kfs = sorted(track)
        for run in np.split(np.asarray(kfs), np.flatnonzero(np.diff(kfs) > 1) + 1):
            k0, k1 = int(run[0]), int(run[-1])
            seg_t = t_kf[k0 : k1 + 1]
            idx = [(kf_tables[int(k)], *track[int(k)]) for k in run]
            tau_p = np.array([tb.delay_s[r, 0, t, 0, p] for tb, r, t, p in idx], dtype=np.float64)
            env_p = np.array([tb.coeff[r, 0, t, 0, p] for tb, r, t, p in idx], dtype=np.complex128) * np.exp(1j * two_pi_fc * tau_p)

            t_c = np.clip(t_out, seg_t[0], seg_t[-1])
            if seg_t.size >= 3:  # noqa: PLR2004
                cs = CubicSpline(seg_t, tau_p)  # not-a-knot: zero end curvature would bend the Doppler of a curved approach
                tau_s = cs(t_c)
                slope_lo, slope_hi = float(cs(seg_t[0], 1)), float(cs(seg_t[-1], 1))
            elif seg_t.size == 2:  # noqa: PLR2004
                tau_s = np.interp(t_c, seg_t, tau_p)
                slope_lo = slope_hi = float((tau_p[1] - tau_p[0]) / (seg_t[1] - seg_t[0]))
            else:
                tau_s = np.full(n_s, float(tau_p[0]), dtype=np.float64)
                tb, r, t, p = idx[0]
                slope_lo = slope_hi = 0.0 if tb.delay_rate is None else float(tb.delay_rate[r, 0, t, 0, p])
            # Continue along the end slope so Doppler is preserved up to the birth/death midpoint
            tau_s = tau_s + slope_lo * np.minimum(t_out - seg_t[0], 0.0) + slope_hi * np.maximum(t_out - seg_t[-1], 0.0)
            env_s = np.interp(t_c, seg_t, env_p.real) + 1j * np.interp(t_c, seg_t, env_p.imag)

            weight = np.ones(n_s)
            if k0 > 0:
                weight = weight * _gate(float(t_kf[k0 - 1]), float(t_kf[k0]))
            if k1 < n_kf - 1:
                weight = weight * (1.0 - _gate(float(t_kf[k1]), float(t_kf[k1 + 1])))
            if not np.any(weight > 0.0):
                continue
            delays_list.append(tau_s)
            gains_list.append(weight * env_s * np.exp(-1j * two_pi_fc * tau_s))

    if not delays_list:
        return np.zeros((0, n_s), dtype=np.float64), np.zeros((0, n_s), dtype=np.complex128)
    return np.stack(delays_list, axis=0), np.stack(gains_list, axis=0)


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

    def apply(self, tx_iq: np.ndarray, path_table: PathTable, *, tx_id: str, rx_id: str, freq_offset_hz: float = 0.0) -> np.ndarray:
        """Propagate ``tx_iq`` across all valid paths between ``tx_id`` and ``rx_id``.

        ``freq_offset_hz`` is the RF frequency at which ``tx_iq`` is centred, relative to the carrier of the path table.
        """
        delays, coeffs = path_table.link_taps(rx_id, tx_id)
        if freq_offset_hz:
            coeffs = np.asarray(coeffs) * np.exp(-2j * np.pi * freq_offset_hz * np.asarray(delays))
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
        freq_offset_hz: float = 0.0,
    ) -> np.ndarray:
        """Propagate ``tx_iq`` through a time-varying link whose keyframes are interpolated to every sample.

        The output lags by ``pipeline_latency_samples``, like :meth:`apply`: sample ``i`` is what a receiver sees at
        ``sample_times_s[i] - pipeline_latency_s``. Consecutive calls continue the stream, so the output does not depend on
        how it is cut into chunks. ``freq_offset_hz`` is as in :meth:`apply`.
        """
        arr = np.asarray(tx_iq, dtype=np.complex128).reshape(-1)
        fs = self.delay_line.sample_rate_hz
        latency_s = self.pipeline_latency_s
        delays, gains = interpolate_moving_path_tables(
            kf_times_s, kf_tables, np.asarray(sample_times_s, dtype=np.float64) - latency_s, rx_id=rx_id, tx_id=tx_id, fade_s=_FADE_SAMPLES / fs, edge_slack_s=latency_s + 1.0 / fs
        )
        if freq_offset_hz:
            gains = gains * np.exp(-2j * np.pi * freq_offset_hz * delays)
        links = [tbl.link_taps(rx_id, tx_id)[0] for tbl in kf_tables]
        longest = max((float(np.max(d)) for d in links if np.size(d)), default=0.0)
        # Room for the path between keyframes to be longer than at them, at the greatest speed the tracks may have
        longest += _MAX_PATH_SPEED_MPS / C_LIGHT_MPS * float(np.max(np.diff(kf_times_s)))
        return self.delay_line.apply_varying(arr, delays, gains, max_delay_s=longest)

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
        return self.renderer.apply(arr, cast("PathTable", self.path_table), tx_id=self.tx_id, rx_id=self.rx_id)

    def snapshot(self) -> dict[str, Any]:
        """Serialize internal delay-line state."""
        return self.renderer.snapshot()

    def restore(self, state: dict[str, Any]) -> None:
        """Restore internal delay-line state."""
        self.renderer.restore(state)
