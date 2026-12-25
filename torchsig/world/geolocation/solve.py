"""Emitter position, velocity and nuisance estimation from mixed TDOA/FDOA/AOA/TOA/FOA/RSSI observations.

:func:`locate` minimises the generalised least-squares cost with a batched Levenberg-Marquardt from many starting points: the
closed-form spherical intersection (J. Smith and J. Abel, IEEE Trans. ASSP 35(12), 1987) when it applies, and a polar grid over
the search area with all conditionally linear parameters solved out. Every distinct minimum that explains the data nearly as well
as the best one is returned, so hyperbolic ambiguity is visible instead of being resolved by luck.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2 as chi2_dist

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import ecef_to_lla, lla_to_ecef
from torchsig.world.geolocation.bounds import clock_incidence, position_covariance_enu
from torchsig.world.geolocation.model import STATE_SIZE, Observations, free_indices, jacobian, make_state, residual

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["ClockSync", "Solution", "locate", "locate_robust", "spherical_intersection", "synchronise_clocks"]

_XYZ = 3
_MAX_ITER = 200
_FULL_ITER = 60  # after this many, only starts that can still matter go on
_MAX_STARTS = 24
_BASIN_RATIO = 0.3
_AZIMUTHS = 32
_RADII = 24
_MEAN_EARTH_RADIUS_M = 6_371_008.8
_MAX_SEARCH_M = 2.5e6
_AMBIGUITY_CHI2 = 25.0
_MERGE_CHI2 = 1.0
_CONVERGED_CHI2 = 1e-3
_CONDITION_LIMIT = 1e14
_LINEAR_SCALE = np.array([np.inf, np.inf, np.inf, 1e3, 1e3, 1e3, 1.0, 1e5, 200.0, 2.0])
_ANGLE_KINDS = ("az", "el", "cone", "rssi")


@dataclass(frozen=True)
class Solution:
    """One minimum of the cost. ``cov`` orders the ``free`` state indices; ``chi2`` has ``dof`` degrees of freedom.

    ``alternatives`` holds other minima whose cost is within 25 of the best (likelihood ratio above 4e-6), best first;
    minima within one sigma of each other count as one. Near-singular geometry can list several points of one flat valley.
    ``excluded_receivers`` lists receivers removed as outliers by :func:`locate_robust`.
    """

    state: np.ndarray
    cov: np.ndarray
    free: np.ndarray
    chi2: float
    dof: int
    alternatives: tuple[Solution, ...] = ()
    excluded_receivers: tuple[int, ...] = ()

    @property
    def position_ecef_m(self) -> np.ndarray:
        """Emitter ECEF position."""
        return self.state[:3]

    @property
    def velocity_mps(self) -> np.ndarray:
        """Emitter ECEF velocity."""
        return self.state[3:6]

    @property
    def lla(self) -> np.ndarray:
        """Geodetic latitude, longitude (deg) and height (m)."""
        return ecef_to_lla(self.state[:3])

    @property
    def position_cov_enu(self) -> np.ndarray:
        """East-north-up position covariance (position is always free)."""
        return position_covariance_enu(self.cov, self.state[:3])

    @property
    def p_value(self) -> float:
        """Probability of a cost at least this large if the model is right (1 when nothing is left to test)."""
        return float(chi2_dist.sf(self.chi2, self.dof)) if self.dof > 0 else 1.0

    @property
    def ambiguous(self) -> bool:
        """Whether another solution explains the data comparably well."""
        return bool(self.alternatives)


def _whitener(obs: Observations, nuisance: np.ndarray | None) -> np.ndarray:
    """``L`` with ``L^T L = C^-1``, projected orthogonal to unknown constants entering through ``nuisance`` ``(n, q)``."""
    d = np.sqrt(np.diag(obs.cov))
    white = np.linalg.solve(np.linalg.cholesky(obs.cov / np.outer(d, d)), np.diag(1.0 / d))
    if nuisance is None or nuisance.shape[1] == 0:
        return white
    a = white @ nuisance
    q, _ = np.linalg.qr(a / np.linalg.norm(a, axis=0), mode="complete")
    return q[:, nuisance.shape[1] :].T @ white


def _normal(obs: Observations, white: np.ndarray, x: np.ndarray, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whitened Jacobian ``(S, k, p)`` and residual ``(S, k)``."""
    return white @ jacobian(obs, x, free), residual(obs, x) @ white.T


def _solve_scaled(h: np.ndarray, g: np.ndarray, damping: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diagonal(h, axis1=-2, axis2=-1), np.finfo(float).tiny))
    a = h / (d[..., :, None] * d[..., None, :]) + damping[..., None, None] * np.eye(d.shape[-1])
    return np.linalg.solve(a, (g / d)[..., None])[..., 0] / d


def _levenberg(obs: Observations, white: np.ndarray, x: np.ndarray, free: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched damped Gauss-Newton; returns final states, costs and whether each start reached a minimum.

    Every step is also tried with its second-order correction (M. Transtrum and J. Sethna, arXiv:1201.5885, 2012): valleys such as a
    tightly known height follow the curved Earth, and tangent steps alone crawl along them for hundreds of iterations.
    """
    x = x.copy()
    lam = np.full(len(x), 1e-3)
    live = np.arange(len(x))
    j, r = _normal(obs, white, x, free)
    cost = np.sum(r**2, axis=-1)
    left = np.zeros(len(x))  # cost decrease still to come
    for k in range(_MAX_ITER):
        h, g = np.swapaxes(j, -1, -2) @ j, np.einsum("sij,si->sj", j, r)
        step = _solve_scaled(h, g, lam[live])
        trial = np.repeat(x[live][None], 2, axis=0)
        trial[:, :, free] += step
        bend = residual(obs, trial[0]) @ white.T - r + np.einsum("sij,sj->si", j, step)
        trial[1][:, free] += _solve_scaled(h, np.einsum("sij,si->sj", j, bend), lam[live])
        new = np.sum((residual(obs, trial) @ white.T) ** 2, axis=-1)
        new = np.where(np.isfinite(new), new, np.inf)
        pick = np.argmin(new, axis=0), np.arange(live.size)
        trial, new = trial[pick], new[pick]
        better = new <= cost[live]
        gain = np.einsum("si,si->s", step, g)  # cost decrease the linear model expects, in chi-square units
        x[live[better]], cost[live[better]] = trial[better], new[better]
        lam[live] = np.where(better, np.maximum(lam[live] * 0.1, 1e-12), lam[live] * 8.0)
        keep = (gain > 1e-9 + 1e-13 * cost[live]) & (lam[live] < 1e12)  # noqa: PLR2004
        if k >= _FULL_ITER:
            late = keep & (cost[live] > cost.min() + _AMBIGUITY_CHI2)
            left[live[late]] = np.inf
            keep &= ~late
        live = live[keep]
        if not live.size:
            break
        j, r = _normal(obs, white, x[live], free)
    if live.size:
        g = np.einsum("sij,si->sj", j, r)
        left[live] = np.einsum("si,si->s", _solve_scaled(np.swapaxes(j, -1, -2) @ j, g, np.full(live.size, 1e-12)), g)
    return x, cost, left < _CONVERGED_CHI2


def _solve_linear_part(obs: Observations, white: np.ndarray, x: np.ndarray, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve velocity, power, exponent, offset and time for fixed positions (they enter linearly, or very nearly so).

    Returns the states and the whitened Jacobian ``(S, k, q)`` of the solved entries.
    """
    rest = free[free >= _XYZ]
    if not rest.size:
        return x, np.zeros((len(x), white.shape[0], 0))
    j, r = _normal(obs, white, x, rest)
    h = np.swapaxes(j, -1, -2) @ j + np.diag(1.0 / _LINEAR_SCALE[rest] ** 2)
    x = x.copy()
    x[:, rest] += _solve_scaled(h, np.einsum("sij,si->sj", j, r), np.zeros(len(x)))
    return x, j


def spherical_intersection(rx_ecef_m: np.ndarray, tdoa_s: np.ndarray, ref: int = 0) -> np.ndarray:
    """Closed-form TDOA fix from at least four receivers; returns the zero, one or two consistent positions ``(k, 3)``.

    Straight-line vacuum geometry without Sagnac or motion, equal weights: a starting point, not a final answer. ``tdoa_s`` orders
    the receivers other than ``ref``. Receivers near one plane leave the height poorly determined.
    """
    r = np.asarray(rx_ecef_m, dtype=np.float64)
    if r.shape[0] < _XYZ + 1 or np.size(tdoa_s) != r.shape[0] - 1:
        raise ValueError("need at least four receivers and one TDOA per non-reference receiver")
    b = np.delete(r, ref, axis=0) - r[ref]
    d = C_LIGHT_MPS * np.asarray(tdoa_s, dtype=np.float64)
    # |s - b_i| = R + d_i  with  R = |s|   =>   b_i . s = (|b_i|^2 - d_i^2) / 2 - d_i R   =>   s = p - q R
    p, q = np.linalg.lstsq(b, np.column_stack([0.5 * (np.sum(b * b, axis=1) - d * d), d]), rcond=None)[0].T
    qa, qb, qc = q @ q - 1.0, -2.0 * p @ q, p @ p
    disc = qb * qb - 4.0 * qa * qc
    if disc < 0.0 or qa == 0.0:
        return np.zeros((0, _XYZ))
    roots = (-qb + np.array([1.0, -1.0]) * np.sqrt(disc)) / (2.0 * qa)
    good = [rad for rad in roots if rad > 0.0 and rad + d.min() >= 0.0]
    return np.array([r[ref] + p - q * rad for rad in good]).reshape(-1, _XYZ)


def _search_area(obs: Observations, center: np.ndarray | None, radius_m: float | None) -> tuple[np.ndarray, float]:
    pos = obs.receivers.position_ecef_m
    lla = ecef_to_lla(pos.mean(axis=0) if center is None else np.asarray(center, dtype=np.float64))
    if radius_m is None:
        base = np.max(np.linalg.norm(pos[:, None] - pos[None], axis=-1))
        horizon = np.sqrt(2.0 * _MEAN_EARTH_RADIUS_M * max(ecef_to_lla(pos)[:, 2].max(), 0.0))
        radius_m = min(max(2.0 * base, 1.5 * horizon, 50e3), _MAX_SEARCH_M)
    if radius_m <= 0.0:
        raise ValueError("search_radius_m must be positive")
    return lla, float(radius_m)


def _polar_grid(lla: np.ndarray, radius_m: float, heights_m: Sequence[float]) -> np.ndarray:
    """ECEF points ``(height, radius, azimuth, 3)`` along great circles from the centre."""
    ang = np.geomspace(radius_m / 300.0, radius_m, _RADII)[:, None] / _MEAN_EARTH_RADIUS_M
    az = np.arange(_AZIMUTHS) * 2.0 * np.pi / _AZIMUTHS
    lat0, lon0 = np.radians(lla[0]), np.radians(lla[1])
    lat = np.arcsin(np.clip(np.sin(lat0) * np.cos(ang) + np.cos(lat0) * np.sin(ang) * np.cos(az), -1.0, 1.0))
    lon = lon0 + np.arctan2(np.sin(az) * np.sin(ang) * np.cos(lat0), np.cos(ang) - np.sin(lat0) * np.sin(lat))
    return np.stack([lla_to_ecef(np.stack([np.degrees(lat), np.degrees(lon), np.full_like(lat, h)], axis=-1)) for h in heights_m])


def _grid_starts(obs: Observations, white: np.ndarray, base: np.ndarray, free: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Local minima of the variable-projection cost over the grid, and points whose own Gauss-Newton step stays nearby.

    With nanosecond data the basins are far narrower than the grid, so one minimum can hide on the slope of another; a step
    much shorter than the distance to the grid centre (which sets the point spacing) reveals a solution next to the point.
    """
    x = np.broadcast_to(base, (*grid.shape[:-1], STATE_SIZE)).copy()
    x[..., :3] = grid
    x, linear = _solve_linear_part(obs, white, x.reshape(-1, STATE_SIZE), free)
    j, r = _normal(obs, white, x, free[:_XYZ])
    j = np.concatenate([j, linear], axis=-1)
    cost = np.sum(r**2, axis=-1).reshape(grid.shape[:-1])
    padded = np.pad(cost, ((0, 0), (1, 1), (0, 0)), constant_values=np.inf)
    neighbours = np.stack([np.roll(padded, shift, axis=2)[:, 1 + dr : 1 + dr + _RADII] for dr in (-1, 0, 1) for shift in (-1, 0, 1) if dr or shift])
    order = np.flatnonzero((cost <= neighbours.min(axis=0)).ravel())
    lowest = order[np.argsort(cost.ravel()[order], kind="stable")][:_MAX_STARTS]
    step = _solve_scaled(np.swapaxes(j, -1, -2) @ j, np.einsum("sij,si->sj", j, r), np.full(len(x), 1e-6))[:, :_XYZ]
    ratio = np.linalg.norm(step, axis=-1) / np.linalg.norm(grid - grid[:, :1].mean(axis=2, keepdims=True), axis=-1).ravel()
    close = np.argsort(ratio, kind="stable")[:_MAX_STARTS]
    return x[np.union1d(lowest, close[ratio[close] < _BASIN_RATIO])]


def _covariance(obs: Observations, white: np.ndarray, x: np.ndarray, free: np.ndarray) -> np.ndarray | None:
    j = white @ jacobian(obs, x, free)
    d = np.linalg.norm(j, axis=0)
    if not np.all(d > 0.0):
        return None
    h = (j / d).T @ (j / d)
    return None if np.linalg.cond(h) > _CONDITION_LIMIT else np.linalg.inv(h) / np.outer(d, d)


def locate(
    obs: Observations,
    *,
    free: Sequence[str] = ("position",),
    initial: np.ndarray | None = None,
    default_state: np.ndarray | None = None,
    search_center_ecef_m: np.ndarray | None = None,
    search_radius_m: float | None = None,
    heights_m: Sequence[float] = (0.0, 10e3, 30e3),
    min_height_m: float = -1000.0,
    nuisance: np.ndarray | None = None,
) -> Solution:
    """Generalised least-squares fix; see :class:`Solution` for ambiguity reporting.

    ``free`` names what to estimate (:data:`~torchsig.world.geolocation.model.FREE_GROUPS`); everything else stays at
    ``default_state``. ``initial`` ``(10,)`` or ``(S, 10)`` replaces the global search by those starting points. The search covers a
    disc around the receivers' centroid (default radius: twice the largest baseline, or beyond the receivers' horizon) at
    ``heights_m``, replaced by the constrained height if there is a ``height`` row. Solutions below ``min_height_m`` or more
    than three radii away are discarded. ``nuisance`` ``(n, q)`` columns are unknown constants to eliminate.

    Raises ``ValueError`` if the data cannot determine the free parameters anywhere.
    """
    idx = free_indices(free)
    if "position" not in free:
        raise ValueError("free must include position")
    white = _whitener(obs, nuisance)
    dof = white.shape[0] - idx.size
    if dof < 0:
        raise ValueError(f"{white.shape[0]} independent measurements cannot determine {idx.size} parameters")
    base = make_state(np.zeros(3)) if default_state is None else np.array(default_state, dtype=np.float64)
    if initial is not None:
        starts = np.atleast_2d(np.array(initial, dtype=np.float64))
        limit = np.inf
        center = starts[0, :3]
    else:
        lla, radius = _search_area(obs, search_center_ecef_m, search_radius_m)
        level = obs.kind == "height"
        starts = _grid_starts(obs, white, base, idx, _polar_grid(lla, radius, [float(obs.value[level][0])] if level.any() else heights_m))
        rows = np.flatnonzero(obs.kind == "tdoa")
        if nuisance is None and rows.size >= _XYZ and np.all(obs.ref[rows] == obs.ref[rows[0]]) and np.unique(obs.rx[rows]).size == rows.size:
            order = np.concatenate([[obs.ref[rows[0]]], obs.rx[rows]])
            fix = spherical_intersection(obs.receivers.position_ecef_m[order], obs.value[rows])
            if len(fix):
                extra = np.tile(base, (len(fix), 1))
                extra[:, :3] = fix
                starts = np.vstack([starts, _solve_linear_part(obs, white, extra, idx)[0]])
        limit = 3.0 * radius
        center = lla_to_ecef(np.array([lla[0], lla[1], 0.0]))
    x, cost, converged = _levenberg(obs, white, starts, idx)
    cost[~converged] = np.inf  # a point still sliding down a valley is not a solution

    found: list[Solution] = []
    observable = False
    for i in np.argsort(cost, kind="stable"):
        if found and cost[i] > found[0].chi2 + _AMBIGUITY_CHI2:
            break
        pos = x[i, :3]
        if not np.isfinite(cost[i]) or ecef_to_lla(pos)[2] < min_height_m or np.linalg.norm(pos - center) > limit + max(heights_m):
            continue
        if any(_same(x[i], s) for s in found):
            continue
        cov = _covariance(obs, white, x[i], idx)
        if cov is None:
            continue
        observable = True
        found.append(Solution(x[i], cov, idx, float(cost[i]), dof))
    if not found:
        if not converged.any():
            raise ValueError("no starting point converged; give a better initial state")
        raise ValueError("no solution inside the search area" if observable else "no admissible solution: the geometry does not determine the free parameters, or every fix is outside the search area")
    return replace(found[0], alternatives=tuple(found[1:]))


def _same(x: np.ndarray, other: Solution) -> bool:
    delta = x[:3] - other.state[:3]
    return bool(np.linalg.norm(delta) < 1.0 or delta @ np.linalg.solve(other.cov[:3, :3], delta) < _MERGE_CHI2)


def _receiver_columns(obs: Observations, rx: int) -> np.ndarray:
    """Nuisance columns that make every measurement of receiver ``rx`` uninformative (also where it is the reference)."""
    pair, single = np.isin(obs.kind, ("tdoa", "fdoa")), np.isin(obs.kind, ("toa", "foa", *_ANGLE_KINDS)) & (obs.rx == rx)
    sign = np.where(pair, (obs.rx == rx) * 1.0 - (obs.ref == rx) * 1.0, 0.0)
    cols = [np.where(obs.kind == kind, sign, 0.0) for kind in ("tdoa", "fdoa")]
    cols += list(np.eye(len(obs))[single])
    return np.array([c for c in cols if np.any(c)]).reshape(-1, len(obs)).T


def locate_robust(obs: Observations, *, max_excluded: int = 2, min_p_value: float = 1e-3, **options) -> Solution:
    """:func:`locate` with fault detection and exclusion of receivers whose data are inconsistent (NLOS, bad clock, spoofed).

    If the chi-square test fails, subsets of one, then two, ... receivers are treated as having unknown biases on all their
    measurements (which handles a faulty TDOA reference as well), and the most consistent smallest subset wins. A subset
    leaving no redundancy cannot be tested and is skipped. If nothing passes, the full solution is returned: check ``p_value``.
    Shares the RAIM limitation that equal numbers of consistent and inconsistent receivers cannot be told apart.
    """
    full = locate(obs, **options)
    if full.p_value >= min_p_value:
        return full
    active = sorted({int(i) for i in np.concatenate([obs.rx, obs.ref]) if i >= 0})
    for size in range(1, max_excluded + 1):
        best: Solution | None = None
        for subset in combinations(active, size):
            columns = np.hstack([_receiver_columns(obs, j) for j in subset])
            columns = columns[:, _independent_columns(columns)]
            if len(obs) - columns.shape[1] <= full.free.size:
                continue
            try:
                trial = locate(obs, nuisance=columns, **options)
            except ValueError:
                continue
            if best is None or trial.p_value > best.p_value or (trial.p_value == best.p_value and trial.chi2 < best.chi2):
                best = replace(trial, excluded_receivers=subset)
        if best is not None and best.p_value >= min_p_value:
            return best
    return full


def _independent_columns(a: np.ndarray) -> list[int]:
    keep: list[int] = []
    for k in range(a.shape[1]):
        if np.linalg.matrix_rank(a[:, [*keep, k]]) > len(keep):
            keep.append(k)
    return keep


@dataclass(frozen=True)
class ClockSync:
    """Receiver clock errors relative to receiver ``ref``: ``x_i(t) - x_ref(t) = offset_s[i] + rate[i] * (t - epoch_s)``.

    ``cov`` ``(2M, 2M)`` orders all offsets, then all rates; entries of ``ref`` are zero.
    """

    ref: int
    epoch_s: float
    offset_s: np.ndarray
    rate: np.ndarray
    cov: np.ndarray = field(repr=False)

    def correct(self, obs: Observations) -> Observations:
        """Remove the estimated clock errors from ``tdoa``/``fdoa``/``toa``/``foa`` rows and add their uncertainty to ``cov``."""
        h = clock_design(obs, self.epoch_s)
        return replace(obs, value=obs.value - h @ np.concatenate([self.offset_s, self.rate]), cov=obs.cov + h @ self.cov @ h.T)


def clock_design(obs: Observations, epoch_s: float) -> np.ndarray:
    """``(n, 2M)`` sensitivities of the rows to all receiver clock offsets at ``epoch_s`` followed by all clock rates."""
    offset, rate = clock_incidence(obs)
    return np.hstack([offset, offset * (obs.receivers.time_s - epoch_s) + rate])


def synchronise_clocks(anchors: Sequence[tuple[Observations, np.ndarray]], *, fit_rate: bool = True) -> ClockSync:
    """Inter-receiver clock offset and rate from emitters of known state (broadcast towers, own beacons, satellites).

    Each entry pairs the ``tdoa`` (and optionally ``fdoa``) observations of one anchor at one epoch with its true
    ``make_state`` vector; receivers must be the same platforms in the same order throughout. A receiver clock ``x(t)`` late
    makes arrivals look ``x`` late, and ``dx/dt`` lowers every received frequency by ``f_c dx/dt``. The anchor's own clock cancels.
    Common errors that differ between anchor and target paths (multipath, unmodelled refraction) do not cancel.
    """
    if not anchors:
        raise ValueError("need at least one anchor observation")
    first = anchors[0][0]
    ref, m = int(first.ref[0]), len(first.receivers)
    if any(not set(o.kind.tolist()) <= {"tdoa", "fdoa"} or len(o.receivers) != m for o, _ in anchors):
        raise ValueError("anchor observations must be tdoa/fdoa rows of the same receivers")
    epoch = float(np.mean([o.receivers.time_s[ref] for o, _ in anchors]))
    keep = np.array([i for i in range(2 * m) if i % m != ref and (fit_rate or i < m)])
    info, rhs = np.zeros((keep.size, keep.size)), np.zeros(keep.size)
    for obs, state in anchors:
        white = _whitener(obs, None)
        a = white @ clock_design(obs, epoch)[:, keep]
        info += a.T @ a
        rhs += a.T @ (white @ residual(obs, state))
    d = np.sqrt(np.diag(info))
    if not np.all(d > 0.0) or np.linalg.cond(info / np.outer(d, d)) > _CONDITION_LIMIT:
        raise ValueError("clock parameters are not observable: every receiver needs an anchor TDOA, and rates need FDOA or several epochs")
    small = np.linalg.inv(info / np.outer(d, d)) / np.outer(d, d)
    est, cov = np.zeros(2 * m), np.zeros((2 * m, 2 * m))
    est[keep] = small @ rhs
    cov[np.ix_(keep, keep)] = small
    return ClockSync(ref, epoch, est[:m], est[m:], cov)
