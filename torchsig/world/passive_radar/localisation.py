"""Bistatic geometry: truth from trajectories, target position and velocity from several illuminators, and array bearings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import ecef_to_lla, enu_rotation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.world.contracts import Trajectory

__all__ = ["BistaticFix", "BistaticMeasurement", "bearing_from_snapshot", "bistatic_truth", "locate_target"]

_DISTINCT_M = 100.0


def bistatic_truth(tx: Trajectory, target: Trajectory, rx: Trajectory, t_s: np.ndarray, carrier_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Delay (s) and Doppler (Hz) of a target's echo relative to the direct path, for stationary transmitter and receiver.

    Light time inside the geometry is ignored: over 100 km it displaces a 250 m/s aircraft by less than 0.1 m.
    """
    t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
    (a, _), (p, v), (b, _) = tx.state_ecef(t), target.state_ecef(t), rx.state_ecef(t)
    path, rate = _path(p, v, a, b)
    return (path - np.linalg.norm(a - b, axis=-1)) / C_LIGHT_MPS, -carrier_hz / C_LIGHT_MPS * rate


def _path(p: np.ndarray, v: np.ndarray, tx: np.ndarray, rx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d1, d2 = p - tx, p - rx
    r1, r2 = np.linalg.norm(d1, axis=-1), np.linalg.norm(d2, axis=-1)
    return r1 + r2, np.sum(v * (d1 / r1[..., None] + d2 / r2[..., None]), axis=-1)


@dataclass(frozen=True)
class BistaticMeasurement:
    """One echo of one illuminator at one receiver; delay and Doppler are relative to the direct path."""

    tx_ecef_m: tuple[float, float, float]
    rx_ecef_m: tuple[float, float, float]
    carrier_hz: float
    delay_s: float
    doppler_hz: float
    delay_sigma_s: float
    doppler_sigma_hz: float


@dataclass(frozen=True)
class BistaticFix:
    """Target state with its covariance ``(6, 6)`` in ECEF, and the other solutions that fit about as well."""

    position_ecef_m: np.ndarray
    velocity_mps: np.ndarray
    covariance: np.ndarray
    chi2: float
    alternatives: tuple[np.ndarray, ...]

    @property
    def lla(self) -> np.ndarray:
        """Latitude, longitude (deg) and ellipsoidal height (m)."""
        return ecef_to_lla(self.position_ecef_m)


def locate_target(
    measurements: Sequence[BistaticMeasurement],
    *,
    height_m: tuple[float, float] | None = None,
    max_height_m: float = 15_000.0,
    min_height_m: float = -100.0,
    search_radius_m: float = 60_000.0,
    speed_sigma_mps: tuple[float, float] | None = None,
) -> BistaticFix:
    """Weighted least-squares position and velocity from at least three bistatic measurements (two with a known height).

    ``height_m = (value, sigma)`` adds an ellipsoidal-height constraint with level flight (vertical rate 0 +- 5 m/s).
    ``speed_sigma_mps = (horizontal, vertical)`` adds a weak expectation of 0 +- that for the velocity components, which rules out
    impossible speeds near a station and bounds the velocity where the Dopplers leave it open; it counts in ``chi2`` and the
    covariance. Low stations hardly see the height of a low target, and without the vertical limit the fit trades a wrong height
    for a climb that does not exist. With fewer than three Dopplers the velocity is an order of magnitude only.

    The search starts from a grid of azimuths, ranges and heights around the first receiver; every distinct minimum within a
    chi-square of 9 of the best one is returned in ``alternatives``, because ellipsoid intersections are often ambiguous. Minima
    below ``min_height_m`` (ellipsoidal) are left out: give the ground's height, under which the mirror image of a low target lies.
    """
    if len(measurements) < (2 if height_m else 3):
        raise ValueError("need at least three bistatic measurements, or two with height_m")
    tx, rx = np.array([m.tx_ecef_m for m in measurements]), np.array([m.rx_ecef_m for m in measurements])
    path = np.array([m.delay_s for m in measurements]) * C_LIGHT_MPS + np.linalg.norm(tx - rx, axis=1)
    lam = C_LIGHT_MPS / np.array([m.carrier_hz for m in measurements])
    rate = -np.array([m.doppler_hz for m in measurements]) * lam
    s_path = np.array([m.delay_sigma_s for m in measurements]) * C_LIGHT_MPS
    s_rate = np.array([m.doppler_sigma_hz for m in measurements]) * lam
    origin = rx[0]
    lla0 = ecef_to_lla(origin)
    axes = enu_rotation(lla0[0], lla0[1])
    limits = axes / np.repeat(speed_sigma_mps, (2, 1))[:, None] if speed_sigma_mps else None
    speed = 100.0  # scales velocity so that the solver sees comparable columns

    def split(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return origin + state[:3] @ axes, speed * state[3:] @ axes

    def residual(state: np.ndarray) -> np.ndarray:
        p, v = split(state * np.array([1e3, 1e3, 1e3, 1.0, 1.0, 1.0]))
        q, qd = _path(p, v, tx, rx)
        parts = [(q - path) / s_path, (qd - rate) / s_rate]
        if limits is not None:
            parts.append(limits @ v)
        if height_m:
            lla = ecef_to_lla(p)
            up = enu_rotation(lla[0], lla[1])[2]
            parts.append(np.array([(lla[2] - height_m[0]) / height_m[1], v @ up / 5.0]))
        return np.concatenate(parts)

    def jacobian(state: np.ndarray) -> np.ndarray:
        p, v = split(state * np.array([1e3, 1e3, 1e3, 1.0, 1.0, 1.0]))
        slope, turn = np.zeros((len(path), 3)), np.zeros((len(path), 3))
        for site in (tx, rx):
            ray = p - site
            r = np.linalg.norm(ray, axis=1, keepdims=True)
            u = ray / r
            slope += u
            turn += (v - (u @ v)[:, None] * u) / r
        parts = [np.hstack([slope, 0.0 * slope]) / s_path[:, None], np.hstack([turn, slope]) / s_rate[:, None]]
        if limits is not None:
            parts.append(np.hstack([np.zeros((3, 3)), limits]))
        if height_m:  # the turning of the local vertical with position (1 / Earth radius) is left out
            lla = ecef_to_lla(p)
            up = enu_rotation(lla[0], lla[1])[2]
            parts.append(np.vstack([np.concatenate([up / height_m[1], np.zeros(3)]), np.concatenate([np.zeros(3), up / 5.0])]))
        full = np.vstack(parts)
        return np.hstack([1e3 * full[:, :3] @ axes.T, speed * full[:, 3:] @ axes.T])

    heights = [height_m[0] - lla0[2]] if height_m else [200.0, 0.3 * max_height_m, 0.8 * max_height_m]
    starts = [
        np.array([r * np.sin(az), r * np.cos(az), h, 0.0, 0.0, 0.0]) / 1e3
        for az in np.arange(12) * np.pi / 6.0
        for r in search_radius_m * np.array([0.05, 0.2, 0.6])
        for h in heights
    ]
    cost = [float(np.sum(residual(s)[: len(measurements)] ** 2)) for s in starts]
    found: list[tuple[float, np.ndarray, np.ndarray]] = []
    for i in np.argsort(cost)[:24]:
        fit = least_squares(residual, starts[i], jacobian, method="lm", x_scale="jac", max_nfev=400)
        p, _ = split(fit.x * np.array([1e3, 1e3, 1e3, 1.0, 1.0, 1.0]))
        height = ecef_to_lla(p)[2]
        if not np.isfinite(fit.cost) or not min_height_m <= height <= 1.5 * max_height_m:
            continue
        if all(np.linalg.norm((fit.x - x)[:3]) * 1e3 > _DISTINCT_M for _, x, _ in found) or not found:
            found.append((2.0 * fit.cost, fit.x, fit.jac))
        else:
            k = int(np.argmin([np.linalg.norm((fit.x - x)[:3]) for _, x, _ in found]))
            if 2.0 * fit.cost < found[k][0]:
                found[k] = (2.0 * fit.cost, fit.x, fit.jac)
    if not found:
        raise ValueError("no solution within the height limits")
    found.sort(key=lambda item: item[0])
    chi2, best, jac = found[0]
    scale = np.concatenate([np.full(3, 1e3), np.full(3, speed)])
    turn = np.kron(np.eye(2), axes)
    try:
        cov = np.linalg.inv(jac.T @ jac) * np.outer(scale, scale)
    except np.linalg.LinAlgError:
        raise ValueError("geometry does not determine the target state") from None
    p, v = split(best * np.array([1e3, 1e3, 1e3, 1.0, 1.0, 1.0]))
    others = tuple(split(x * np.array([1e3, 1e3, 1e3, 1.0, 1.0, 1.0]))[0] for c, x, _ in found[1:] if c < chi2 + 9.0)
    return BistaticFix(p, v, turn.T @ cov @ turn, chi2, others)


def bearing_from_snapshot(snapshot: np.ndarray, positions_m: np.ndarray, carrier_hz: float, *, elevation_deg: float = 0.0, step_deg: float = 0.1, interference: np.ndarray | None = None) -> tuple[float, float]:
    """Azimuth of the strongest beam from a detection's array snapshot, in the array's own axes.

    ``positions_m`` ``(M, 3)`` are element positions (x forward, y left, z up). Returns the azimuth in degrees from +x towards +y
    and the normalised beam response, 1 for a single plane wave. A linear array along y cannot tell front from back.

    ``interference`` is an array response ``(M,)`` to be projected out first. Pass that of the direct path (``surveillance @
    conj(reference)``) when the reference antenna also hears the target: cancelling the direct path then leaves a copy of the
    echo that arrives from the TRANSMITTER, which biases the bearing by up to tens of degrees. The projection itself adds no bias,
    even close to the transmitter's bearing, but it costs one element: the noise error grows as 1 / separation there, and
    arrays of four or fewer elements get ambiguous bearings with a response close to 1.
    """
    s, pos = np.asarray(snapshot, dtype=np.complex128), np.asarray(positions_m, dtype=np.float64)
    if pos.shape != (s.size, 3) or s.size < 2:  # noqa: PLR2004
        raise ValueError("positions_m must be (M, 3) with M >= 2 elements matching the snapshot")
    az, el = np.radians(np.arange(-180.0, 180.0, step_deg)), np.radians(elevation_deg)
    towards = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.full(az.size, np.sin(el))], axis=1)
    steering = np.exp(2j * np.pi * carrier_hz / C_LIGHT_MPS * towards @ pos.T)
    if interference is not None:
        j = np.asarray(interference, dtype=np.complex128)
        j = j / np.linalg.norm(j)
        s = s - j * np.vdot(j, s)
        steering = steering - np.outer(steering @ np.conj(j), j)
    energy = np.sum(np.abs(steering) ** 2, axis=1)
    usable = energy > 1e-3 * s.size  # directions that cannot be told from the interference
    level = np.where(usable, np.abs(np.conj(steering) @ s) ** 2 / (np.where(usable, energy, 1.0) * np.sum(np.abs(s) ** 2)), 0.0)
    k = int(np.argmax(level))
    return float(np.degrees(az[k])), float(level[k])
