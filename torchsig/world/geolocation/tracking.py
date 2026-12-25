"""Iterated extended Kalman filter for a moving emitter seen through any mix of observations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2

from torchsig.world.frames import ecef_to_lla, enu_rotation
from torchsig.world.geolocation.model import FREE_GROUPS, Observations, free_indices, jacobian, residual

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torchsig.world.geolocation.solve import Solution

__all__ = ["EmitterTracker", "TrackUpdate"]

_ITERATIONS = 5
_MOTION = 6


@dataclass(frozen=True)
class TrackUpdate:
    """Outcome of one update: normalised innovation squared against ``dof`` degrees of freedom, and whether it was used."""

    nis: float
    dof: int
    accepted: bool


class EmitterTracker:
    """Nearly-constant-velocity track in ECEF with white-noise acceleration, plus random-walk nuisance states.

    ``free`` must contain ``position`` and ``velocity``; other groups (``freq_offset_hz``, ``ref_power_dbm``,
    ``path_loss_exponent``) become slowly varying states with variance growth ``nuisance_psd[name]`` per second. ``accel_psd`` is
    the acceleration noise density in m^2/s^3, a scalar or east, north, up. The iterated update relinearises around the
    posterior mode, which matters when a prior is wide compared with the curvature of the measurement surfaces.
    """

    def __init__(
        self,
        state: np.ndarray,
        cov: np.ndarray,
        *,
        time_s: float = 0.0,
        free: tuple[str, ...] = ("position", "velocity"),
        accel_psd: float | tuple[float, float, float] = 1.0,
        nuisance_psd: Mapping[str, float] | None = None,
        gate_probability: float = 1e-5,
    ) -> None:
        if not {"position", "velocity"} <= set(free) or "emission_time_s" in free:
            raise ValueError("free must include position and velocity and cannot include emission_time_s (use tdoa rows)")
        extra = dict(nuisance_psd or {})
        if not set(extra) <= set(free) - {"position", "velocity"}:
            raise ValueError("nuisance_psd names a state that is not free")
        self.free = free_indices(free)
        self.state = np.array(state, dtype=np.float64)
        self.cov = np.array(cov, dtype=np.float64)
        if self.cov.shape != (self.free.size, self.free.size) or np.linalg.eigvalsh(self.cov)[0] <= 0.0:
            raise ValueError("cov must be a positive definite matrix over the free states")
        self.time_s = float(time_s)
        self.accel_psd = np.broadcast_to(np.asarray(accel_psd, dtype=np.float64), (3,)).copy()
        self.nuisance_var_rate = np.zeros(self.free.size)
        for name, psd in extra.items():
            self.nuisance_var_rate[np.flatnonzero(self.free == FREE_GROUPS[name][0])] = psd
        if np.any(self.accel_psd < 0.0) or np.any(self.nuisance_var_rate < 0.0):
            raise ValueError("process noise densities must be non-negative")
        self.gate_probability = float(gate_probability)

    @classmethod
    def from_solution(cls, solution: Solution, *, velocity_sigma_mps: float = 100.0, **options) -> EmitterTracker:
        """Start from a fix; velocity gets zero-mean uncertainty ``velocity_sigma_mps`` per axis if the fix did not estimate it.

        The solution refers to time zero of its receivers' time axis; pass ``time_s`` if later updates use another axis.
        """
        if solution.free.size >= _MOTION and np.array_equal(solution.free[:_MOTION], np.arange(_MOTION)):
            cov = solution.cov
        else:
            rest = solution.free[3:]
            cov = np.zeros((solution.free.size + 3,) * 2)
            at = np.concatenate([np.arange(3), np.arange(_MOTION, _MOTION + rest.size)])
            cov[np.ix_(at, at)] = solution.cov
            cov[np.arange(3, 6), np.arange(3, 6)] = velocity_sigma_mps**2
        names = ["position", "velocity", *(n for n, i in FREE_GROUPS.items() if len(i) == 1 and i[0] in solution.free)]
        return cls(solution.state, cov, free=tuple(names), **options)

    def predict_to(self, time_s: float) -> None:
        """Propagate the state and covariance forward to ``time_s``."""
        dt = float(time_s) - self.time_s
        if dt < 0.0:
            raise ValueError("cannot predict backwards")
        n = self.free.size
        f = np.eye(n)
        f[:3, 3:6] = dt * np.eye(3)
        lla = ecef_to_lla(self.state[:3])
        r = enu_rotation(lla[0], lla[1])
        accel = r.T @ np.diag(self.accel_psd) @ r
        q = np.diag(self.nuisance_var_rate * dt)
        q[:6, :6] += np.kron(np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]]), accel)
        self.state[:3] += dt * self.state[3:6]
        self.cov = f @ self.cov @ f.T + q
        self.time_s = float(time_s)

    def update(self, obs: Observations, *, time_s: float | None = None) -> TrackUpdate:
        """Predict to ``time_s`` (default: the latest ``receivers.time_s``) and assimilate ``obs``, unless it fails the gate."""
        if np.any(obs.kind == "toa"):
            raise ValueError("toa rows need an emission time per burst; form tdoa rows instead")
        self.predict_to(float(np.max(obs.receivers.time_s)) if time_s is None else time_s)
        local = replace(obs, receivers=replace(obs.receivers, time_s=obs.receivers.time_s - self.time_s))
        prior = self.state.copy()
        x = prior.copy()
        h = jacobian(local, x, self.free)
        r = residual(local, x)
        s = h @ self.cov @ h.T + obs.cov
        nis = float(r @ np.linalg.solve(s, r))
        if nis > chi2.isf(self.gate_probability, r.size):
            return TrackUpdate(nis, r.size, accepted=False)
        for _ in range(_ITERATIONS):
            gain = np.linalg.solve(h @ self.cov @ h.T + obs.cov, h @ self.cov).T
            new = prior.copy()
            new[self.free] += gain @ (r + h @ (x - prior)[self.free])
            x = new
            h, r = jacobian(local, x, self.free), residual(local, x)
        gain = np.linalg.solve(h @ self.cov @ h.T + obs.cov, h @ self.cov).T
        k = np.eye(self.free.size) - gain @ h
        self.cov = k @ self.cov @ k.T + gain @ obs.cov @ gain.T
        self.state = x
        return TrackUpdate(nis, r.size, accepted=True)
