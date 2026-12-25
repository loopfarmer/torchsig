"""Direction finding from array IQ: MUSIC, root-MUSIC, Capon, conventional beamforming and phase interferometry.

Sources: R. Schmidt, IEEE Trans. AP 34(3), 1986 (MUSIC); A. Barabell, ICASSP 1983 (root-MUSIC); J. Capon, Proc. IEEE 57(8),
1969; M. Wax and T. Kailath, IEEE Trans. ASSP 33(2), 1985 (MDL source count). All assume a narrowband plane wave: the call
fails when the signal decorrelates across the aperture. Fully coherent multipath defeats the subspace methods (no smoothing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import unit_from_az_el
from torchsig.world.geolocation.arrays import check_positions, phase_error_covariance, steering_matrix
from torchsig.world.geolocation.bounds import crlb_aoa

__all__ = ["DirectionEstimate", "aoa_spectrum", "calibrate_array", "count_sources", "estimate_aoa", "root_music"]

_METHODS = ("music", "capon", "bartlett", "interferometer")
_MAX_APERTURE_BANDWIDTH = 0.1
_MAX_GRID_STEP = np.radians(2.0)
_REFINEMENTS = 12
_MAX_GRID = 4_000_000


@dataclass(frozen=True)
class DirectionEstimate:
    """One direction in the array frame (radians). ``cov`` orders ``(az, el)`` and is ``(1, 1)`` when elevation was fixed.

    ``ambiguity_ratio`` is the strongest unreported spectrum peak relative to this one: near 1 means a grating lobe or
    front-back/up-down ambiguity explains the data equally well.
    """

    azimuth_rad: float
    elevation_rad: float
    cov: np.ndarray
    snr: float
    ambiguity_ratio: float


def _covariance(snapshots: np.ndarray) -> np.ndarray:
    x = np.asarray(snapshots, dtype=np.complex128)
    if x.ndim != 2 or x.shape[1] < x.shape[0]:  # noqa: PLR2004
        raise ValueError("snapshots must be (elements, samples) with at least as many samples as elements")
    return x @ x.conj().T / x.shape[1]


def count_sources(snapshots: np.ndarray) -> int:
    """Number of incoherent sources by minimum description length (white equal-power element noise)."""
    lam = np.maximum(np.linalg.eigvalsh(_covariance(snapshots))[::-1], np.finfo(float).tiny)
    m, n = lam.size, np.shape(snapshots)[1]
    k = np.arange(m)
    fit = np.array([(m - i) * n * (np.log(lam[i:].mean()) - np.log(lam[i:]).mean()) for i in k])
    return int(np.argmin(fit + 0.5 * k * (2 * m - k) * np.log(n)))


def aoa_spectrum(cov: np.ndarray, steering: np.ndarray, *, method: str = "music", num_sources: int = 1) -> np.ndarray:
    """Angular spectrum ``(K,)`` of array covariance ``cov`` over ``steering`` ``(M, K)``; larger is more likely."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    m = cov.shape[0]
    norm = np.sum(np.abs(steering) ** 2, axis=0)
    if method == "bartlett":
        return np.real(np.sum(steering.conj() * (cov @ steering), axis=0)) / norm
    if method == "capon":
        return norm / np.real(np.sum(steering.conj() * np.linalg.solve(cov, steering), axis=0))
    if not 1 <= num_sources < m or (method == "interferometer" and num_sources > 1):
        raise ValueError("MUSIC needs 1 <= num_sources < elements; the interferometer resolves a single source")
    vec = np.linalg.eigh(cov)[1]
    if method == "interferometer":
        phase = np.exp(1j * np.angle(vec[:, -1]))
        ideal = steering / np.abs(steering)
        return np.abs(phase.conj() @ ideal) ** 2 / m**2
    noise = vec[:, : m - num_sources].conj().T @ steering
    return norm / np.maximum(np.sum(np.abs(noise) ** 2, axis=0), np.finfo(float).tiny)


def _tangent(start: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """``(az, el)`` of the directions ``offsets`` ``(n, 2)`` away from ``start`` along its azimuth and elevation unit vectors.

    Unlike steps in the angles themselves this stays regular at the poles.
    """
    az, el = start
    basis = np.array([[np.cos(az), -np.sin(az), 0.0], [-np.sin(az) * np.sin(el), -np.cos(az) * np.sin(el), np.cos(el)]])
    v = unit_from_az_el(az, el) + offsets @ basis
    return np.stack([np.arctan2(v[:, 0], v[:, 1]), np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))], axis=-1)


def _refine(fun, x: np.ndarray, step: float) -> np.ndarray:
    """Maximise a smooth function near ``x`` by repeated quadratic fits on a shrinking stencil."""
    q = x.size
    eye = np.eye(q)
    pairs = [(i, j) for i in range(q) for j in range(i + 1, q)]
    offsets = np.vstack([np.zeros((1, q)), eye, -eye, *[(eye[i] + eye[j])[None] for i, j in pairs]])
    h = step
    for _ in range(_REFINEMENTS):
        f = fun(x + h * offsets)
        grad = 0.5 * (f[1 : q + 1] - f[q + 1 : 2 * q + 1])
        hess = np.diag(f[1 : q + 1] + f[q + 1 : 2 * q + 1] - 2.0 * f[0])
        for n, (i, j) in enumerate(pairs):
            hess[i, j] = hess[j, i] = f[2 * q + 1 + n] - f[1 + i] - f[1 + j] + f[0]
        move = np.clip(np.linalg.solve(-hess, grad), -1.0, 1.0) if np.linalg.eigvalsh(hess)[-1] < 0.0 else offsets[np.argmax(f)]
        x = x + h * move
        h = max(0.4 * h, 0.01 * step)
    return x


def estimate_aoa(
    snapshots: np.ndarray,
    positions_m: np.ndarray,
    freq_hz: float,
    *,
    bandwidth_hz: float,
    num_sources: int = 1,
    method: str = "music",
    azimuth_range_rad: tuple[float, float] = (0.0, 2.0 * np.pi),
    elevation_range_rad: tuple[float, float] | float = (-np.pi / 2.0, np.pi / 2.0),
    response: np.ndarray | None = None,
    phase_sigma_rad: float = 0.0,
) -> list[DirectionEstimate]:
    """Directions of the ``num_sources`` strongest emitters in ``(M, N)`` array IQ, strongest spectrum peak first.

    ``response`` is the calibrated per-element complex response and ``phase_sigma_rad`` its remaining phase uncertainty, which
    enters ``cov``. Pass a single elevation to solve for azimuth only (needed for linear arrays); restrict the range to the
    upper half for a horizontal planar array, which cannot tell up from down. ``cov`` is the unconditional CRLB at the
    estimated SNRs with ``N`` independent samples: attained by MUSIC and a single-source beamformer, optimistic for
    ``interferometer`` at low SNR and for oversampled signals.
    """
    p = check_positions(positions_m, freq_hz)
    aperture = float(np.max(np.linalg.norm(p[:, None] - p[None], axis=-1)))
    if aperture * bandwidth_hz / C_LIGHT_MPS > _MAX_APERTURE_BANDWIDTH:
        raise ValueError(f"signal is not narrowband over the {aperture:.3g} m aperture; channelise it first")
    r = _covariance(snapshots)
    if r.shape[0] != p.shape[0]:
        raise ValueError("snapshots and positions_m disagree on the number of elements")
    fit_el = not np.isscalar(elevation_range_rad)
    step = min(_MAX_GRID_STEP, 0.2 * C_LIGHT_MPS / freq_hz / aperture)
    full_circle = azimuth_range_rad[1] - azimuth_range_rad[0] >= 2.0 * np.pi - 1e-9
    n_az = int(np.ceil((azimuth_range_rad[1] - azimuth_range_rad[0]) / step)) + 1
    az = np.linspace(*azimuth_range_rad, n_az, endpoint=not full_circle)
    el = np.array([float(elevation_range_rad)]) if not fit_el else np.linspace(*elevation_range_rad, int(np.ceil((elevation_range_rad[1] - elevation_range_rad[0]) / step)) + 1)
    if az.size * el.size > _MAX_GRID:
        raise ValueError("search grid too large for this aperture; narrow the angular range")

    def spectrum(points: np.ndarray) -> np.ndarray:
        elev = points[:, 1] if fit_el else np.full(len(points), el[0])
        return aoa_spectrum(r, steering_matrix(p, points[:, 0], elev, freq_hz, response=response), method=method, num_sources=num_sources)

    grid = np.stack(np.meshgrid(az, el, indexing="ij"), axis=-1).reshape(-1, 2)
    value = np.concatenate([spectrum(part) for part in np.array_split(grid, 1 + grid.shape[0] // 100_000)]).reshape(az.size, el.size)
    is_peak = value >= maximum_filter(value, size=3, mode=("wrap" if full_circle else "nearest", "nearest"))
    pole = np.abs(el) > np.pi / 2.0 - 1e-9  # one direction, whatever the azimuth
    is_peak[0, pole] = is_peak[:, pole].any(axis=0)
    is_peak[1:, pole] = False
    order = np.flatnonzero(is_peak.ravel())
    order = order[np.argsort(-value.ravel()[order], kind="stable")]
    peaks: list[np.ndarray] = []
    heights: list[float] = []
    for i in order[: 8 * num_sources + 24]:
        if fit_el:
            start = grid[i]
            x = _tangent(start, _refine(lambda q, start=start: -1.0 / spectrum(_tangent(start, q)), np.zeros(2), step)[None])[0]
        else:
            x = _refine(lambda q: -1.0 / spectrum(q), grid[i, :1], step)
        look = unit_from_az_el(x[0], x[1] if fit_el else el[0])
        if all(np.linalg.norm(look - unit_from_az_el(y[0], y[1] if fit_el else el[0])) > step for y in peaks):
            peaks.append(x)
            heights.append(float(spectrum(x[None])[0]))
    if len(peaks) < num_sources:
        raise ValueError(f"found {len(peaks)} spectrum peaks for {num_sources} sources (closer than the array resolves, or coherent)")
    rank = np.argsort(heights)[::-1]
    best = [peaks[i] for i in rank[:num_sources]]
    runner_up = heights[rank[num_sources]] if len(peaks) > num_sources else 0.0

    az_hat = np.array([x[0] for x in best])
    el_hat = np.array([x[1] if fit_el else el[0] for x in best])
    noise = float(np.mean(np.linalg.eigvalsh(r)[: p.shape[0] - num_sources]))
    pinv = np.linalg.pinv(steering_matrix(p, az_hat, el_hat, freq_hz, response=response))
    snr = np.maximum(np.real(np.diag(pinv @ (r - noise * np.eye(p.shape[0])) @ pinv.conj().T)) / noise, 1e-6)
    cov = crlb_aoa(p, az_hat, el_hat, freq_hz, snr, np.shape(snapshots)[1], fit_elevation=fit_el)
    out = []
    for k in range(num_sources):
        sel = [k, k + num_sources] if fit_el else [k]
        c = cov[np.ix_(sel, sel)]
        if phase_sigma_rad > 0.0:
            c = c + phase_error_covariance(p, az_hat[k], el_hat[k], freq_hz, phase_sigma_rad, fit_elevation=fit_el)
        out.append(DirectionEstimate(float(np.mod(az_hat[k], 2.0 * np.pi)), float(el_hat[k]), c, float(snr[k]), runner_up / heights[rank[k]]))
    return out


def root_music(snapshots: np.ndarray, spacing_m: float, freq_hz: float, *, num_sources: int = 1) -> np.ndarray:
    """Cone angles (radians from the array axis, ascending) for a uniform linear array with element ``m`` at ``m * spacing_m``.

    Feed them to the solver as ``cone`` rows; a linear array cannot resolve rotation about its own axis.
    """
    r = _covariance(snapshots)
    m = r.shape[0]
    kd = 2.0 * np.pi * freq_hz * spacing_m / C_LIGHT_MPS
    if not 0.0 < kd <= np.pi * (1.0 + 1e-9):
        raise ValueError("spacing_m must be positive and at most half a wavelength")
    if not 1 <= num_sources < m:
        raise ValueError("need 1 <= num_sources < elements")
    vec = np.linalg.eigh(r)[1][:, : m - num_sources]
    proj = vec @ vec.conj().T
    # a(z)^H P a(z) with a_m = z^m: the coefficient of z^l is the sum of the l-th diagonal
    roots = np.roots([np.trace(proj, offset=k) for k in range(m - 1, -m, -1)])
    inside = roots[np.abs(roots) <= 1.0]
    nearest = inside[np.argsort(1.0 - np.abs(inside))[:num_sources]]
    return np.sort(np.arccos(np.clip(np.angle(nearest) / kd, -1.0, 1.0)))


def calibrate_array(snapshots: np.ndarray, positions_m: np.ndarray, azimuth_rad: float, elevation_rad: float, freq_hz: float) -> np.ndarray:
    """Per-element complex response ``(M,)`` relative to element 0, from one strong emitter in a known direction."""
    v = np.linalg.eigh(_covariance(snapshots))[1][:, -1] / steering_matrix(positions_m, azimuth_rad, elevation_rad, freq_hz)[:, 0]
    if np.abs(v[0]) < 1e-6 * np.abs(v).max():
        raise ValueError("element 0 receives no signal and cannot be the reference")
    return v / v[0]
