"""Error-controlled time knots and exact resampling of path tracks."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from torchsig.world.frames import unit
from torchsig.world.renderer import knot_spline  # the renderer's own interpolant: resampling must reproduce what it would evaluate

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchsig.world.contracts import PathTrack

__all__ = ["adaptive_knots", "resample_track"]

_PROBES = (0.21, 0.5, 0.83)  # unequal spacing: no fringe rate aliases onto all three
_MIN_STEP_S = 1e-7


def adaptive_knots(func: Callable[[np.ndarray], np.ndarray], knots_s: np.ndarray, tol: np.ndarray | float, *, max_knots: int = 400_000) -> tuple[np.ndarray, np.ndarray]:
    """Refine ``knots_s`` until a cubic spline of ``func`` is within ``tol`` at three probes inside every interval.

    ``func(t)`` returns ``(N, C)`` real or complex columns; ``tol`` is absolute, scalar or per column. A failing interval is
    split at its probes and its neighbours are re-checked. Raises when ``max_knots`` would be exceeded.
    """
    t = np.unique(np.asarray(knots_s, dtype=np.float64))
    y = func(t)
    active = np.ones(t.size - 1, dtype=bool)
    while active.any():
        left, step = t[:-1][active], np.diff(t)[active]
        probe = (left[:, None] + step[:, None] * np.array(_PROBES)).ravel()
        value = func(probe)
        error = np.abs(knot_spline(t, y)(probe) - value) / tol
        bad = np.any(error.reshape(left.size, -1) > 1.0, axis=1) & (step > _MIN_STEP_S)
        if not bad.any():
            break
        keep = np.repeat(bad, len(_PROBES))
        dirty = np.zeros(t.size - 1, dtype=bool)
        dirty[np.flatnonzero(active)[bad]] = True
        dirty = dirty | np.append(dirty[1:], False) | np.append(False, dirty[:-1])
        old = t
        t = np.concatenate([old, probe[keep]])
        order = np.argsort(t)
        t, y = t[order], np.concatenate([y, value[keep]])[order]
        if t.size > max_knots:
            raise ValueError(f"more than {max_knots} knots needed over [{old[0]}, {old[-1]}] s; shorten the track or raise max_knots")
        active = dirty[np.searchsorted(old, t[:-1], side="right") - 1]
    return t, y


def resample_track(track: PathTrack, t_s: np.ndarray) -> PathTrack:
    """Evaluate every field of ``track`` at ``t_s`` with the renderer's spline.

    When ``t_s`` contains the original knots the new cubic spline is the same function, so delay and carrier phase are
    unchanged to rounding.
    """
    t = np.asarray(t_s, dtype=np.float64)

    def at(y: np.ndarray | None) -> np.ndarray | None:
        return None if y is None else knot_spline(track.t_s, np.asarray(y))(t)

    return replace(
        track,
        t_s=t,
        delay_s=at(track.delay_s),
        gain=at(np.asarray(track.gain, dtype=np.complex128)),
        phase_delay_s=at(track.phase_delay_s),
        element_delay_s=at(track.element_delay_s),
        aoa_ecef=None if track.aoa_ecef is None else unit(at(track.aoa_ecef)),
        aod_ecef=None if track.aod_ecef is None else unit(at(track.aod_ecef)),
    )
