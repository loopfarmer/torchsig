"""Observation model shared by the geolocation solvers and error bounds.

Geometry
--------
Everything is ECEF with light-time, Earth rotation (Sagnac) and motion of both ends. An emission leaving ``s(t_e)`` reaches a
receiver at ``r(t_e + tau)`` when::

    c * tau = |r - s| + (omega_E / c) * (s_x * r_y - s_y * r_x) + c * excess(s, r)

The Sagnac term is the first-order form used for GNSS (IS-GPS-200 user algorithm); the neglected second order is below 5 mm
out to GEO. ``excess`` is an optional caller-supplied medium delay (see :func:`exponential_excess_delay`).

Sign conventions
----------------
* TDOA of receiver ``i`` against ``ref``: ``D(t) = t_i - t``, the later arrival at ``i`` of the emission that reached ``ref`` at
  time ``t`` (the epoch ``receivers.time_s[ref]``).
* FDOA is ``-f_c * dD/dt``: positive when the emitter closes faster on ``i`` than on ``ref``. This is exactly what a
  cross-ambiguity function between two receivers tuned to ``f_c`` measures.
* Azimuth/elevation/cone angles are of the direction receiver -> emitter in the receiver's own ``axes`` (default local ENU:
  azimuth clockwise from the second axis, "north"). ``cone`` is the angle from the first axis (a linear array along it).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import block_diag

from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, Trajectory
from torchsig.world.frames import OMEGA_EARTH_RAD_S, WGS84_A_M, ecef_to_lla, enu_rotation, unit
from torchsig.world.renderer import knot_spline

__all__ = [
    "FREE_GROUPS",
    "KINDS",
    "STATE_SIZE",
    "ExcessDelay",
    "Observations",
    "Receivers",
    "exponential_excess_delay",
    "free_indices",
    "jacobian",
    "make_state",
    "observe",
    "predict",
    "residual",
    "stack",
    "tdoa_covariance",
    "track_tdoa_fdoa",
]

ExcessDelay = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""``excess(tx_ecef (N, 3), rx_ecef (N, 3)) -> (N,)`` seconds of delay beyond vacuum light time."""

STATE_SIZE = 10
FREE_GROUPS: dict[str, tuple[int, ...]] = {
    "position": (0, 1, 2),
    "velocity": (3, 4, 5),
    "emission_time_s": (6,),
    "freq_offset_hz": (7,),
    "ref_power_dbm": (8,),
    "path_loss_exponent": (9,),
}
_PAIR = ("tdoa", "fdoa")
_DELAY = ("tdoa", "fdoa", "toa", "foa")
_PRIORS = {name: idx[0] for name, idx in FREE_GROUPS.items() if len(idx) == 1}
KINDS = ("tdoa", "fdoa", "toa", "foa", "rssi", "az", "el", "cone", "height", "climb_rate", *_PRIORS)
_NO_RECEIVER = ("height", "climb_rate", *_PRIORS)
_NEEDS_CARRIER = ("fdoa", "foa")
_STEP = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1e-6, 1.0, 0.1, 0.01])
_XYZ = 3
_LIGHT_ITERATIONS = 4
_EXCESS_RATE_STEP_S = 0.05


@dataclass(frozen=True)
class Receivers:
    """Platform states: ``M`` ECEF positions (m), velocities (m/s), the receive time each refers to, and body axes.

    One physical platform observed at several times is several entries, so a single moving receiver can geolocate too. Motion
    around ``time_s`` is linear in ECEF, which is ample over the differential light times involved. ``axes`` ``(M, 3, 3)`` has
    the receiver's axes as rows in ECEF and defaults to local east, north, up.
    """

    position_ecef_m: np.ndarray
    velocity_mps: np.ndarray | None = None
    time_s: np.ndarray | None = None
    axes: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Fill defaults and validate shapes."""
        pos = np.array(self.position_ecef_m, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != _XYZ or not np.all(np.isfinite(pos)):  # noqa: PLR2004
            raise ValueError("position_ecef_m must be a finite (M, 3) array")
        m = pos.shape[0]
        vel = np.zeros_like(pos) if self.velocity_mps is None else np.array(self.velocity_mps, dtype=np.float64)
        t = np.zeros(m) if self.time_s is None else np.broadcast_to(np.asarray(self.time_s, dtype=np.float64), (m,)).copy()
        lla = ecef_to_lla(pos)
        axes = enu_rotation(lla[:, 0], lla[:, 1]) if self.axes is None else np.array(self.axes, dtype=np.float64)
        if vel.shape != pos.shape or axes.shape != (m, _XYZ, _XYZ):
            raise ValueError("velocity_mps must be (M, 3) and axes (M, 3, 3)")
        if not all(np.all(np.isfinite(a)) for a in (vel, t, axes)):
            raise ValueError("velocity_mps, time_s and axes must be finite")
        for name, value in (("position_ecef_m", pos), ("velocity_mps", vel), ("time_s", t), ("axes", axes)):
            object.__setattr__(self, name, value)

    @classmethod
    def from_trajectories(cls, trajectories: Sequence[Trajectory], t_s: float = 0.0) -> Receivers:
        """Sample any world trajectories at the common receive time ``t_s``."""
        states = [traj.state_ecef(np.array([float(t_s)])) for traj in trajectories]
        return cls(np.array([p[0] for p, _ in states]), np.array([v[0] for _, v in states]), np.full(len(states), float(t_s)))

    def __len__(self) -> int:
        """Number of receiver entries."""
        return self.position_ecef_m.shape[0]


@dataclass(frozen=True)
class Observations:
    """Rows of mixed measurements with one joint covariance.

    ``kind[k]`` is one of :data:`KINDS`; ``rx``/``ref`` index ``receivers`` (``-1`` where unused). Units are SI: seconds, hertz,
    radians, metres, except ``rssi``/``ref_power_dbm`` in dBm. Emission time (and ``toa`` values) count on the same axis as
    ``receivers.time_s``; the emitter state refers to time zero of that axis. Rows named after a nuisance parameter, ``height``
    (ellipsoidal, m) and ``climb_rate`` (m/s up) are soft constraints. Build with :func:`observe` and combine with :func:`stack`.
    """

    receivers: Receivers
    kind: np.ndarray
    rx: np.ndarray
    ref: np.ndarray
    value: np.ndarray
    cov: np.ndarray
    carrier_hz: float | None = None
    excess_delay: ExcessDelay | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Reject rows that would silently be mis-modelled."""
        n, m = self.value.size, len(self.receivers)
        if not n or any(a.shape != (n,) for a in (self.kind, self.rx, self.ref, self.value)) or self.cov.shape != (n, n):
            raise ValueError("kind, rx, ref and value need equal non-zero length n and cov must be (n, n)")
        if not set(self.kind.tolist()) <= set(KINDS):
            raise ValueError(f"unknown measurement kind in {sorted(set(self.kind.tolist()) - set(KINDS))}; use {KINDS}")
        used, pair = ~np.isin(self.kind, _NO_RECEIVER), np.isin(self.kind, _PAIR)
        if np.any(used & ((self.rx < 0) | (self.rx >= m))) or np.any(pair & ((self.ref < 0) | (self.ref >= m) | (self.ref == self.rx))):
            raise ValueError("receiver index out of range, or a pair row compares a receiver with itself")
        if np.any(np.isin(self.kind, _NEEDS_CARRIER)) and not (self.carrier_hz or 0.0) > 0.0:
            raise ValueError("fdoa and foa rows need a positive carrier_hz")
        if not np.all(np.isfinite(self.value)) or not np.allclose(self.cov, self.cov.T, rtol=1e-9, atol=0.0):
            raise ValueError("values must be finite and cov symmetric")
        d = np.sqrt(np.diag(self.cov))
        if not np.all(d > 0.0) or np.linalg.eigvalsh(self.cov / np.outer(d, d))[0] <= 0.0:
            raise ValueError("cov must be positive definite")

    def __len__(self) -> int:
        """Number of scalar measurements."""
        return self.value.size

    def with_values(self, value: np.ndarray) -> Observations:
        """Same geometry and covariance with other measured values."""
        return replace(self, value=np.array(value, dtype=np.float64))

    def simulated(self, state: np.ndarray, rng: np.random.Generator) -> Observations:
        """Truth at ``state`` plus Gaussian errors drawn from ``cov`` (for Monte Carlo studies)."""
        d = np.sqrt(np.diag(self.cov))
        noise = d * (np.linalg.cholesky(self.cov / np.outer(d, d)) @ rng.standard_normal(len(self)))
        return self.with_values(predict(self, state) + noise)


def observe(
    receivers: Receivers,
    kind: str,
    value: np.ndarray | float,
    *,
    sigma: np.ndarray | float | None = None,
    cov: np.ndarray | None = None,
    rx: Sequence[int] | np.ndarray | None = None,
    ref: int = 0,
    carrier_hz: float | None = None,
    excess_delay: ExcessDelay | None = None,
) -> Observations:
    """Rows of one ``kind`` with either standard deviations ``sigma`` or a full ``cov``.

    ``rx`` defaults to every receiver (every one except ``ref`` for ``tdoa``/``fdoa``). TDOAs that share a noisy reference are
    correlated: pass ``cov=tdoa_covariance(...)`` for them.
    """
    single = kind in _NO_RECEIVER
    if rx is None:
        rx = [-1] if single else [i for i in range(len(receivers)) if kind not in _PAIR or i != ref]
    index = np.atleast_1d(np.asarray(rx, dtype=np.int64))
    n = index.size
    if (sigma is None) == (cov is None):
        raise ValueError("give exactly one of sigma and cov")
    full = np.diag(np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,)) ** 2) if cov is None else np.array(cov, dtype=np.float64)
    refs = np.full(n, ref if kind in _PAIR else -1, dtype=np.int64)
    values = np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)).copy()
    return Observations(receivers, np.full(n, kind, dtype=object), index, refs, values, full, carrier_hz, excess_delay)


def stack(*parts: Observations) -> Observations:
    """Concatenate mutually independent observation sets of the same receivers."""
    first = parts[0]
    if any(p.receivers is not first.receivers for p in parts):
        raise ValueError("all parts must share one Receivers object")
    carriers = {p.carrier_hz for p in parts if p.carrier_hz is not None}
    media = [p.excess_delay for p in parts if p.excess_delay is not None]
    if len(carriers) > 1 or any(m is not media[0] for m in media):
        raise ValueError("parts disagree on carrier_hz or excess_delay")
    if media and any(p.excess_delay is None and np.any(np.isin(p.kind, _DELAY)) for p in parts):
        raise ValueError("excess_delay must be given for every part with delay or Doppler rows, or for none")
    return Observations(
        first.receivers,
        *(np.concatenate([getattr(p, name) for p in parts]) for name in ("kind", "rx", "ref", "value")),
        block_diag(*(p.cov for p in parts)),
        carriers.pop() if carriers else None,
        media[0] if media else None,
    )


def tdoa_covariance(sigma: np.ndarray, ref: int = 0) -> np.ndarray:
    """Covariance of ``x_i - x_ref`` (rows ordered as in :func:`observe`) from per-receiver ``sigma`` ``(M,)`` of ``x``.

    For TDOAs correlated against one reference capture, ``sigma[i]`` is :func:`~torchsig.world.geolocation.bounds.crlb_toa_s` at
    receiver ``i``'s own ``E / N0``: the reference noise is common to every row. (The noise-noise term of low SNR is not shared.)
    """
    var = np.asarray(sigma, dtype=np.float64) ** 2
    return np.diag(np.delete(var, ref)) + var[ref]


def make_state(
    position_ecef_m: np.ndarray,
    velocity_mps: np.ndarray | None = None,
    *,
    emission_time_s: float = 0.0,
    freq_offset_hz: float = 0.0,
    ref_power_dbm: float = 0.0,
    path_loss_exponent: float = 2.0,
) -> np.ndarray:
    """Emitter state vector ``(10,)``; ``ref_power_dbm`` is the received power extrapolated to 1 m."""
    vel = np.zeros(_XYZ) if velocity_mps is None else np.asarray(velocity_mps, dtype=np.float64)
    return np.concatenate([np.asarray(position_ecef_m, dtype=np.float64), vel, [emission_time_s, freq_offset_hz, ref_power_dbm, path_loss_exponent]])


def free_indices(free: Sequence[str]) -> np.ndarray:
    """State indices of the named :data:`FREE_GROUPS`."""
    if isinstance(free, str) or not set(free) <= set(FREE_GROUPS):
        raise ValueError(f"free must be a sequence of names from {tuple(FREE_GROUPS)}")
    return np.array(sorted(i for name in set(free) for i in FREE_GROUPS[name]), dtype=np.int64)


def _path_m(s: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.linalg.norm(r - s, axis=-1) + OMEGA_EARTH_RAD_S / C_LIGHT_MPS * (s[..., 0] * r[..., 1] - s[..., 1] * r[..., 0])


def _medium(excess: ExcessDelay, s: np.ndarray, r: np.ndarray) -> np.ndarray:
    s, r = np.broadcast_arrays(s, r)
    return np.asarray(excess(s.reshape(-1, _XYZ), r.reshape(-1, _XYZ)), dtype=np.float64).reshape(s.shape[:-1])


def _light_time(obs: Observations, p: np.ndarray, v: np.ndarray, idx: np.ndarray, t: np.ndarray, *, forward: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve one leg for ``t`` = emission time (``forward``) or reception time; return ``(tau, s(t_e), r(t_r))``."""
    rcv = obs.receivers
    r0, vr, tr = rcv.position_ecef_m[idx], rcv.velocity_mps[idx], rcv.time_s[idx]
    tau = np.zeros(np.broadcast_shapes(p.shape[:-1], t.shape, idx.shape))
    medium = 0.0
    for k in range(_LIGHT_ITERATIONS):
        te, tar = (t, t + tau) if forward else (t - tau, t)
        s, r = p + v * np.asarray(te)[..., None], r0 + vr * np.asarray(tar - tr)[..., None]
        if k == 1 and obs.excess_delay is not None:  # the medium changes negligibly over the later sub-metre corrections
            medium = _medium(obs.excess_delay, s, r)
        tau = _path_m(s, r) / C_LIGHT_MPS + medium
    return tau, *np.broadcast_arrays(s, r)


def _dilation(obs: Observations, s: np.ndarray, r: np.ndarray, vs: np.ndarray, vr: np.ndarray) -> np.ndarray:
    """``d t_receive / d t_emit`` of one leg."""
    u = unit(r - s)
    k = OMEGA_EARTH_RAD_S / C_LIGHT_MPS
    along_r = np.sum(u * vr, axis=-1) + k * (s[..., 0] * vr[..., 1] - s[..., 1] * vr[..., 0])
    along_s = -np.sum(u * vs, axis=-1) + k * (vs[..., 0] * r[..., 1] - vs[..., 1] * r[..., 0])
    if obs.excess_delay is not None:
        h = _EXCESS_RATE_STEP_S
        along_r = along_r + C_LIGHT_MPS * (_medium(obs.excess_delay, s, r + vr * h) - _medium(obs.excess_delay, s, r - vr * h)) / (2.0 * h)
        along_s = along_s + C_LIGHT_MPS * (_medium(obs.excess_delay, s + vs * h, r) - _medium(obs.excess_delay, s - vs * h, r)) / (2.0 * h)
    return (C_LIGHT_MPS + along_s) / (C_LIGHT_MPS - along_r)


def predict(obs: Observations, state: np.ndarray) -> np.ndarray:
    """Noise-free measurement values for emitter ``state`` ``(..., 10)``; returns ``(..., n)``."""
    state = np.asarray(state, dtype=np.float64)
    if state.shape[-1] != STATE_SIZE:
        raise ValueError("state must have 10 entries; use make_state")
    st = state.reshape(-1, STATE_SIZE)
    p, v = st[:, None, :3], st[:, None, 3:6]
    out = np.empty((st.shape[0], len(obs)))
    rcv, kind = obs.receivers, obs.kind

    pair = np.flatnonzero(np.isin(kind, _PAIR))
    if pair.size:
        ref, rx = obs.ref[pair], obs.rx[pair]
        t = rcv.time_s[ref]
        tau0, s, r0 = _light_time(obs, p, v, ref, t, forward=False)
        tau1, _, r1 = _light_time(obs, p, v, rx, t - tau0, forward=True)
        val = tau1 - tau0
        fd = kind[pair] == "fdoa"
        if fd.any():
            ratio = _dilation(obs, s[:, fd], r1[:, fd], v, rcv.velocity_mps[rx[fd]]) / _dilation(obs, s[:, fd], r0[:, fd], v, rcv.velocity_mps[ref[fd]])
            val[:, fd] = -obs.carrier_hz * (ratio - 1.0)
        out[:, pair] = val

    toa = np.flatnonzero(kind == "toa")
    if toa.size:
        out[:, toa] = st[:, 6:7] + _light_time(obs, p, v, obs.rx[toa], st[:, 6:7], forward=True)[0]

    direct = np.flatnonzero(np.isin(kind, ("foa", "rssi", "az", "el", "cone")))
    if direct.size:
        rx, k = obs.rx[direct], kind[direct]
        _, s, r = _light_time(obs, p, v, rx, rcv.time_s[rx], forward=False)
        look = s - r
        val = np.empty(look.shape[:-1])
        w = k == "foa"
        if w.any():
            val[:, w] = (obs.carrier_hz + st[:, 7:8]) / _dilation(obs, s[:, w], r[:, w], v, rcv.velocity_mps[rx[w]]) - obs.carrier_hz
        w = k == "rssi"
        val[:, w] = st[:, 8:9] - 10.0 * st[:, 9:10] * np.log10(np.linalg.norm(look[:, w], axis=-1))
        body = np.einsum("nij,bnj->bni", rcv.axes[rx], look)
        val[:, k == "az"] = np.mod(np.arctan2(body[..., 0], body[..., 1]), 2.0 * np.pi)[:, k == "az"]
        val[:, k == "el"] = np.arctan2(body[..., 2], np.hypot(body[..., 0], body[..., 1]))[:, k == "el"]
        val[:, k == "cone"] = np.arctan2(np.hypot(body[..., 1], body[..., 2]), body[..., 0])[:, k == "cone"]
        out[:, direct] = val

    for i in np.flatnonzero(np.isin(kind, _NO_RECEIVER)):
        if kind[i] in _PRIORS:
            out[:, i] = st[:, _PRIORS[kind[i]]]
            continue
        lla = ecef_to_lla(st[:, :3])
        out[:, i] = lla[:, 2] if kind[i] == "height" else np.sum(enu_rotation(lla[:, 0], lla[:, 1])[:, 2] * st[:, 3:6], axis=-1)
    return out.reshape(*state.shape[:-1], len(obs))


def _wrap_azimuth(obs: Observations, diff: np.ndarray) -> np.ndarray:
    return np.where(obs.kind == "az", np.mod(diff + np.pi, 2.0 * np.pi) - np.pi, diff)


def residual(obs: Observations, state: np.ndarray) -> np.ndarray:
    """Measured minus predicted, azimuths wrapped to ``[-pi, pi)``."""
    return _wrap_azimuth(obs, obs.value - predict(obs, state))


def jacobian(obs: Observations, state: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Central-difference ``d predict / d state[free]``, shape ``(..., n, p)``. Meant for ranges above a few metres."""
    state = np.asarray(state, dtype=np.float64)
    step = np.zeros((free.size, STATE_SIZE))
    step[np.arange(free.size), free] = _STEP[free]
    hi, lo = predict(obs, state[..., None, :] + step), predict(obs, state[..., None, :] - step)
    return np.swapaxes(_wrap_azimuth(obs, hi - lo) / (2.0 * _STEP[free])[:, None], -1, -2)


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_ATMOSPHERE_TOP_M = WGS84_A_M + 100e3


def exponential_excess_delay(tx_ecef: np.ndarray, rx_ecef: np.ndarray, *, surface_n_units: float = 315.0, scale_height_m: float = 7350.0) -> np.ndarray:
    """Excess delay (s) of the ITU-R P.453 reference atmosphere ``N(h) = 315 exp(-h / 7.35 km)`` along the straight chord.

    Integrated numerically over ellipsoidal height below 100 km. Ray bending is ignored and chord points below the ellipsoid
    use the surface value, so near-horizon ground paths are approximate; pass a ray-traced function where that matters.
    """
    a, b = np.atleast_2d(np.asarray(tx_ecef, dtype=np.float64)), np.atleast_2d(np.asarray(rx_ecef, dtype=np.float64))
    d = b - a
    length = np.linalg.norm(d, axis=-1)
    dd = np.maximum(length**2, 1e-12)
    mid = -np.sum(a * d, axis=-1) / dd  # chord parameter closest to the geocentre; clip the chord to the atmosphere sphere
    half2 = mid**2 - (np.sum(a * a, axis=-1) - _ATMOSPHERE_TOP_M**2) / dd
    half = np.sqrt(np.maximum(half2, 0.0))
    lo, hi = np.clip(mid - half, 0.0, 1.0), np.clip(mid + half, 0.0, 1.0)
    frac = 0.5 * (lo + hi)[:, None] + 0.5 * (hi - lo)[:, None] * _NODES
    h = np.maximum(ecef_to_lla(a[:, None, :] + frac[..., None] * d[:, None, :])[..., 2], 0.0)
    mean_n = np.sum(_WEIGHTS * np.exp(-h / scale_height_m), axis=-1) * 0.5 * (hi - lo)
    return surface_n_units * 1e-6 * mean_n * length / C_LIGHT_MPS


def track_tdoa_fdoa(track: PathTrack, ref_track: PathTrack, t_s: np.ndarray, carrier_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """True ``(tdoa_s, fdoa_hz)`` between two rendered paths of one emitter, in this module's conventions.

    ``t_s`` is receive time at the reference. TDOA uses the group delay and FDOA the carrier delay of the tracks.
    """
    t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))

    def leg(use_carrier: bool) -> tuple[np.ndarray, np.ndarray]:
        spl = [knot_spline(x.t_s, x.carrier_delay_s if use_carrier else x.delay_s) for x in (track, ref_track)]
        te = t - spl[1](t)
        arrival = te + spl[0](t)
        for _ in range(_LIGHT_ITERATIONS):
            arrival = te + spl[0](arrival)
        if any(np.min(at) < x.t_s[0] or np.max(at) > x.t_s[-1] for x, at in ((ref_track, t), (track, arrival))):
            raise ValueError("t_s lies outside the time span covered by the tracks")
        # arrival - te = tau_i(arrival) and t - te = tau_ref(t), so d arrival / dt = (1 - tau_ref') / (1 - tau_i')
        return arrival - t, (1.0 - spl[1](t, 1)) / (1.0 - spl[0](arrival, 1)) - 1.0

    return leg(use_carrier=False)[0], -float(carrier_hz) * leg(use_carrier=True)[1]
