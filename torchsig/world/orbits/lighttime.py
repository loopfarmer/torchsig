"""Exact light-time (including Earth rotation / Sagnac) between two trajectories.

The wave travels in a straight line at ``c`` in the inertial frame that coincides with the ECEF axes at the instant of
reception, so ``c * tau = |R3(omega_e * tau) r_tx(t_rx - tau) - r_rx(t_rx)|`` with ``r`` in ECEF (IS-GPS-200 section
20.3.3.4.3.4). Not modelled: Shapiro delay (< 25 mm to GEO), aberration of the arrival direction from the receiver's own
speed (``v/c`` rad), refraction and any atmospheric delay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import OMEGA_EARTH_RAD_S, unit

if TYPE_CHECKING:
    from torchsig.world.contracts import Trajectory

__all__ = ["LightTime", "light_time", "rotate_earth"]


@dataclass(frozen=True)
class LightTime:
    """Vacuum light-time solution at ``K`` receive times (metres, seconds, ECEF unit vectors)."""

    delay_s: np.ndarray  # (K,) light time
    delay_rate: np.ndarray  # (K,) d(delay)/d(receive time); negative while closing
    tx_ecef_rx_frame: np.ndarray  # (K, 3) transmitter at EMISSION, in the ECEF axes of the RECEPTION instant
    rx_ecef: np.ndarray  # (K, 3) receiver at reception
    aoa_ecef: np.ndarray  # (K, 3) receiver -> apparent transmitter, ECEF axes of the reception instant
    aod_ecef: np.ndarray  # (K, 3) transmitter -> receiver, ECEF axes of the EMISSION instant


def rotate_earth(v: np.ndarray, dt_s: np.ndarray | float) -> np.ndarray:
    """Re-express an inertially fixed vector, given in ECEF axes, in the ECEF axes ``dt_s`` seconds later."""
    v = np.asarray(v, dtype=np.float64)
    a = OMEGA_EARTH_RAD_S * np.asarray(dt_s, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0], v[..., 2] * np.ones_like(c)], axis=-1)


def _inertial_velocity(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Inertial velocity ``v + omega x r`` in the instantaneous ECEF axes."""
    out = np.array(vel, dtype=np.float64)
    out[..., 0] -= OMEGA_EARTH_RAD_S * pos[..., 1]
    out[..., 1] += OMEGA_EARTH_RAD_S * pos[..., 0]
    return out


def light_time(tx: Trajectory, rx: Trajectory, t_rx_s: np.ndarray | float, *, iterations: int = 4) -> LightTime:
    """Solve emission time, delay and its analytic rate for each receive time ``t_rx_s`` ``(K,)``.

    Fixed-point iteration contracts by about ``v/c`` (1e-5) per pass; the default converges below 1 um for any satellite.
    ``delay_rate`` relies on the velocities the trajectories return, so those must be true derivatives. Coincident points give
    zero delay and zero direction vectors.
    """
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    t = np.atleast_1d(np.asarray(t_rx_s, dtype=np.float64))
    r_rx, v_rx = rx.state_ecef(t)
    tau = np.zeros_like(t)
    for _ in range(iterations + 1):
        p, v = tx.state_ecef(t - tau)
        p_rx = rotate_earth(p, tau)
        d = p_rx - r_rx
        rho = np.linalg.norm(d, axis=-1)
        if not np.all(np.isfinite(rho)):
            raise ValueError("trajectory returned a non-finite state inside the light-time window")
        last, tau = tau, rho / C_LIGHT_MPS
    u = unit(d)
    u_dot_vt = np.sum(u * rotate_earth(_inertial_velocity(p, v), last), axis=-1)
    u_dot_vr = np.sum(u * _inertial_velocity(r_rx, v_rx), axis=-1)
    return LightTime(tau, (u_dot_vt - u_dot_vr) / (C_LIGHT_MPS + u_dot_vt), p_rx, r_rx, u, rotate_earth(-u, -tau))
