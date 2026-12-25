"""Narrowband array response in the ``torchsig.world`` conventions, with calibration errors.

A plane wave from unit direction ``u`` (receiver -> emitter) reaches element ``p`` earlier by ``p . u / c``, so its response is
``exp(+j 2 pi f p . u / c)``, which is what the renderer produces from ``element_delay_s = -p . u / c``. Angles are azimuth
clockwise from the second axis ("north") and elevation from the first two axes' plane, in the frame of the element positions.
"""

from __future__ import annotations

import numpy as np

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import unit_from_az_el

__all__ = ["check_positions", "phase_error_covariance", "random_array_errors", "steering_derivatives", "steering_matrix"]

_XYZ = 3
_CONDITION_LIMIT = 1e7


def check_positions(positions_m: np.ndarray, freq_hz: float) -> np.ndarray:
    """Validated ``(M, 3)`` element positions."""
    p = np.asarray(positions_m, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != _XYZ or p.shape[0] < 2:  # noqa: PLR2004
        raise ValueError("positions_m must be (M >= 2, 3)")
    if freq_hz <= 0.0:
        raise ValueError("freq_hz must be positive")
    return p


def steering_matrix(positions_m: np.ndarray, azimuth_rad: np.ndarray, elevation_rad: np.ndarray, freq_hz: float, *, response: np.ndarray | None = None) -> np.ndarray:
    """Array response ``(M, K)`` for ``K`` directions, optionally times the per-element complex ``response`` ``(M,)``."""
    p = check_positions(positions_m, freq_hz)
    a = np.exp(2j * np.pi * freq_hz / C_LIGHT_MPS * (p @ unit_from_az_el(*np.broadcast_arrays(np.atleast_1d(azimuth_rad), np.atleast_1d(elevation_rad))).T))
    return a if response is None else a * np.asarray(response)[:, None]


def _phase_slopes(p: np.ndarray, az: np.ndarray, el: np.ndarray, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
    k = 2.0 * np.pi * freq_hz / C_LIGHT_MPS
    du_az = np.stack([np.cos(az) * np.cos(el), -np.sin(az) * np.cos(el), np.zeros_like(az)])
    du_el = np.stack([-np.sin(az) * np.sin(el), -np.cos(az) * np.sin(el), np.cos(el)])
    return k * p @ du_az, k * p @ du_el


def steering_derivatives(positions_m: np.ndarray, azimuth_rad: np.ndarray, elevation_rad: np.ndarray, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """``(d a / d az, d a / d el)``, each ``(M, K)``."""
    p = check_positions(positions_m, freq_hz)
    az, el = np.broadcast_arrays(np.atleast_1d(np.asarray(azimuth_rad, dtype=np.float64)), np.atleast_1d(np.asarray(elevation_rad, dtype=np.float64)))
    a = steering_matrix(p, az, el, freq_hz)
    s_az, s_el = _phase_slopes(p, az, el, freq_hz)
    return 1j * s_az * a, 1j * s_el * a


def phase_error_covariance(positions_m: np.ndarray, azimuth_rad: float, elevation_rad: float, freq_hz: float, phase_sigma_rad: float, *, fit_elevation: bool = True) -> np.ndarray:
    """Covariance of ``(az, el)`` caused by independent per-element phase calibration errors (single source, small errors).

    Does not average down with integration time, so it sets the floor of a direction finder.
    """
    p = check_positions(positions_m, freq_hz)
    slopes = _phase_slopes(p, np.array([float(azimuth_rad)]), np.array([float(elevation_rad)]), freq_hz)
    j = np.hstack(slopes if fit_elevation else slopes[:1])
    j = j - j.mean(axis=0)
    size = np.linalg.norm(j, axis=0)
    if not np.all(size > 0.0) or np.linalg.cond(j / size) > _CONDITION_LIMIT:
        raise ValueError("angles are not observable with this array (linear or planar geometry); set fit_elevation=False or move the look direction")
    return phase_sigma_rad**2 * np.linalg.inv(j.T @ j)


def random_array_errors(num_elements: int, *, gain_sigma_db: float, phase_sigma_rad: float, position_sigma_m: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``(response (M,), position_error_m (M, 3))`` of an imperfectly calibrated array."""
    rng = np.random.default_rng(seed)
    gain = 10.0 ** (rng.normal(0.0, gain_sigma_db, num_elements) / 20.0)
    return gain * np.exp(1j * rng.normal(0.0, phase_sigma_rad, num_elements)), rng.normal(0.0, position_sigma_m, (num_elements, _XYZ))
