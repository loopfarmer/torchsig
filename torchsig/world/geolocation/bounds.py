"""Cramer-Rao bounds for single measurements and for the emitter position/velocity they support.

Sources: S. Stein, "Algorithms for ambiguity function processing", IEEE Trans. ASSP 29(3), 1981 (TDOA/FDOA);
C. Knapp and G. Carter, "The generalized correlation method for estimation of time delay", IEEE Trans. ASSP 24(4), 1976
(arbitrary spectra); P. Stoica and A. Nehorai, "Performance study of conditional and unconditional direction-of-arrival
estimation", IEEE Trans. ASSP 38(10), 1990 (AOA). SNRs are linear power ratios, bandwidths complex-baseband hertz.

A CRLB is a small-error bound: below the threshold SNR (output SNR of roughly 15 dB, more for long search windows) estimators
pick wrong correlation peaks and do far worse. Position bounds are likewise first order in the measurement errors.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import ecef_to_lla, enu_rotation
from torchsig.world.geolocation.arrays import steering_derivatives, steering_matrix
from torchsig.world.geolocation.model import STATE_SIZE, ExcessDelay, Observations, Receivers, free_indices, jacobian, make_state, observe, predict, stack, tdoa_covariance

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "ErrorEllipse",
    "circular_error_probable",
    "crlb_aoa",
    "crlb_fdoa_hz",
    "crlb_rssi_db",
    "crlb_state",
    "crlb_tdoa_from_spectra",
    "crlb_tdoa_s",
    "crlb_toa_s",
    "effective_snr",
    "error_ellipse",
    "error_map",
    "gdop_map",
    "position_covariance_enu",
    "rms_width",
    "with_receiver_errors",
]

_DB = 10.0 / np.log(10.0)
_XYZ = 3
_CONDITION_LIMIT = 1e14
_ROUNDING = 1e-12


def rms_width(weight: np.ndarray, axis: np.ndarray) -> float:
    """Standard deviation of ``axis`` under density ``weight``.

    With a power spectrum over hertz this is the RMS bandwidth (``B / sqrt(12)`` when flat); with instantaneous power over
    seconds it is the RMS duration (``T / sqrt(12)`` for constant power).
    """
    w, x = np.asarray(weight, dtype=np.float64), np.asarray(axis, dtype=np.float64)
    total = w.sum()
    if np.any(w < 0.0) or total <= 0.0:
        raise ValueError("weight must be non-negative with a positive sum")
    return float(np.sqrt(np.sum(w * (x - np.sum(w * x) / total) ** 2) / total))


def effective_snr(snr_a: float, snr_b: float) -> float:
    """Stein's effective input SNR: ``1/g = (1/a + 1/b + 1/(a b)) / 2``. ``snr_b=inf`` is a noise-free reference (``2 a``)."""
    if snr_a <= 0.0 or snr_b <= 0.0:
        raise ValueError("SNRs must be positive")
    return 2.0 / (1.0 / snr_a + 1.0 / snr_b + 1.0 / snr_a / snr_b)


def crlb_tdoa_s(snr_a: float, snr_b: float, bandwidth_hz: float, duration_s: float, *, rms_bandwidth_hz: float | None = None) -> float:
    """TDOA standard deviation ``1 / (2 pi beta sqrt(B T g))`` (Stein eq. for a signal filling the noise bandwidth ``B``)."""
    beta = bandwidth_hz / np.sqrt(12.0) if rms_bandwidth_hz is None else rms_bandwidth_hz
    return float(1.0 / (2.0 * np.pi * beta * np.sqrt(bandwidth_hz * duration_s * effective_snr(snr_a, snr_b))))


def crlb_fdoa_hz(snr_a: float, snr_b: float, bandwidth_hz: float, duration_s: float, *, rms_duration_s: float | None = None) -> float:
    """FDOA standard deviation ``1 / (2 pi T_rms sqrt(B T g))``; ``T_rms = T / sqrt(12)`` for constant power."""
    t_rms = duration_s / np.sqrt(12.0) if rms_duration_s is None else rms_duration_s
    return float(1.0 / (2.0 * np.pi * t_rms * np.sqrt(bandwidth_hz * duration_s * effective_snr(snr_a, snr_b))))


def crlb_toa_s(energy_to_noise_density: float, rms_bandwidth_hz: float) -> float:
    """TOA standard deviation against a known template with unknown carrier phase: ``1 / (2 pi beta sqrt(2 E/N0))``."""
    if energy_to_noise_density <= 0.0 or rms_bandwidth_hz <= 0.0:
        raise ValueError("energy_to_noise_density and rms_bandwidth_hz must be positive")
    return float(1.0 / (2.0 * np.pi * rms_bandwidth_hz * np.sqrt(2.0 * energy_to_noise_density)))


def crlb_tdoa_from_spectra(signal_psd: np.ndarray, noise_psd_a: np.ndarray, noise_psd_b: np.ndarray, freq_hz: np.ndarray, duration_s: float) -> float:
    """TDOA bound for a Gaussian signal of arbitrary spectrum (Knapp-Carter), unknown inter-channel phase.

    Each frequency carries phase information ``2 C / (1 - C)`` with ``C`` the magnitude-squared coherence. ``freq_hz`` must be a
    uniform baseband grid in any order. Reaching this bound needs spectral weighting; a plain correlator reaches it only for flat spectra.
    """
    s, a, b, f = (np.asarray(x, dtype=np.float64) for x in np.broadcast_arrays(signal_psd, noise_psd_a, noise_psd_b, freq_hz))
    step = np.diff(np.sort(f))
    if not np.allclose(step, step[0], rtol=1e-6, atol=0.0):
        raise ValueError("freq_hz must be a uniform grid")
    info = 2.0 * s**2 / (s * a + s * b + a * b)  # C / (1 - C) with C = s^2 / ((s + a)(s + b))
    weight = info * step[0] * duration_s
    return float(1.0 / (2.0 * np.pi * rms_width(weight, f) * np.sqrt(weight.sum())))


def crlb_aoa(positions_m: np.ndarray, azimuth_rad: np.ndarray, elevation_rad: np.ndarray, freq_hz: float, snr: np.ndarray, snapshots: float, *, fit_elevation: bool = True) -> np.ndarray:
    """Unconditional (stochastic) direction bound for ``K`` uncorrelated sources on an arbitrary narrowband array.

    ``positions_m`` ``(M, 3)`` in the frame of the angles, ``snr`` per element per source, unknown source and noise powers.
    Returns the covariance ordered ``(az_1..az_K, el_1..el_K)`` (azimuths only when ``fit_elevation`` is false).
    """
    az, el = np.atleast_1d(np.asarray(azimuth_rad, dtype=np.float64)), np.atleast_1d(np.asarray(elevation_rad, dtype=np.float64))
    p = np.diag(np.broadcast_to(np.asarray(snr, dtype=np.float64), az.shape)).astype(np.complex128)
    a = steering_matrix(positions_m, az, el, freq_hz)
    d_az, d_el = steering_derivatives(positions_m, az, el, freq_hz)
    d = np.hstack([d_az, d_el]) if fit_elevation else d_az
    m = a.shape[0]
    if az.size >= m:
        raise ValueError("need more elements than sources")
    proj = np.eye(m) - a @ np.linalg.pinv(a)
    r = a @ p @ a.conj().T + np.eye(m)
    g = p @ a.conj().T @ np.linalg.solve(r, a) @ p
    q = d.shape[1] // az.size
    fim = 2.0 * snapshots * np.real((d.conj().T @ proj @ d) * np.tile(g, (q, q)).T)
    scale = np.sqrt(np.diag(fim))
    if not np.all(scale > 0.0) or np.linalg.cond(fim / np.outer(scale, scale)) > _CONDITION_LIMIT:
        raise ValueError("angles are not observable with this array (linear or planar geometry); set fit_elevation=False or move the look direction")
    return np.linalg.inv(fim)


def crlb_rssi_db(snr: float, independent_samples: float, *, shadowing_db: float = 0.0) -> float:
    """Standard deviation in dB of noise-subtracted power of a Gaussian signal plus log-normal ``shadowing_db``.

    ``var(S_hat) = (S + N)^2 / n`` with the noise power known. For ranging, ``sigma_d / d = ln(10) / 10 * sigma_dB / exponent``.
    """
    if snr <= 0.0 or independent_samples <= 0.0:
        raise ValueError("snr and independent_samples must be positive")
    return float(np.hypot(shadowing_db, _DB * (1.0 + 1.0 / snr) / np.sqrt(independent_samples)))


def with_receiver_errors(
    obs: Observations,
    state: np.ndarray,
    *,
    position_sigma_m: np.ndarray | float = 0.0,
    velocity_sigma_mps: np.ndarray | float = 0.0,
    clock_sigma_s: np.ndarray | float = 0.0,
    clock_rate_sigma: np.ndarray | float = 0.0,
) -> Observations:
    """Add the (correlated) effect of receiver position, velocity and clock uncertainty at ``state`` to ``obs.cov``.

    Sigmas are per receiver and per axis, scalar or ``(M,)``. The errors are treated as unknown constants that the solver does not
    estimate, so the enlarged covariance is what both the solver weights and the bound should use.
    """
    m, rcv = len(obs.receivers), obs.receivers
    if any(np.any(np.asarray(s) < 0.0) for s in (position_sigma_m, velocity_sigma_mps, clock_sigma_s, clock_rate_sigma)):
        raise ValueError("receiver error sigmas must be non-negative")
    extra = np.zeros_like(obs.cov)
    for name, sigma, step in (("position_ecef_m", position_sigma_m, 1.0), ("velocity_mps", velocity_sigma_mps, 0.1)):
        for i, s in enumerate(np.broadcast_to(np.asarray(sigma, dtype=np.float64), (m,))):
            for axis in range(_XYZ if s > 0.0 else 0):
                shift = np.zeros((m, _XYZ))
                shift[i, axis] = step
                hi, lo = (predict(replace(obs, receivers=replace(rcv, **{name: getattr(rcv, name) + sgn * shift})), state) for sgn in (1.0, -1.0))
                j = np.where(obs.kind == "az", np.mod(hi - lo + np.pi, 2.0 * np.pi) - np.pi, hi - lo) / (2.0 * step)
                extra += s**2 * np.outer(j, j)
    offset, rate = clock_incidence(obs)
    for h, sigma in ((offset, clock_sigma_s), (rate, clock_rate_sigma)):
        extra += (h * np.broadcast_to(np.asarray(sigma, dtype=np.float64), (m,)) ** 2) @ h.T
    return replace(obs, cov=obs.cov + extra)


def clock_incidence(obs: Observations) -> tuple[np.ndarray, np.ndarray]:
    """``(n, M)`` sensitivities of the rows to receiver clock offset (s) and fractional rate.

    A receiver clock that reads ``t + x(t)`` stamps arrivals ``x`` late and sees every carrier shifted by ``-f_c dx/dt``.
    """
    n, m = len(obs), len(obs.receivers)
    sign = np.zeros((n, m))
    rows = np.arange(n)
    has_rx, has_ref = np.isin(obs.kind, ("tdoa", "fdoa", "toa", "foa")), np.isin(obs.kind, ("tdoa", "fdoa"))
    sign[rows[has_rx], obs.rx[has_rx]] = 1.0
    sign[rows[has_ref], obs.ref[has_ref]] = -1.0
    delay, freq = np.isin(obs.kind, ("tdoa", "toa")), np.isin(obs.kind, ("fdoa", "foa"))
    return sign * delay[:, None], -(obs.carrier_hz or 0.0) * sign * freq[:, None]


def crlb_state(obs: Observations, state: np.ndarray, *, free: Sequence[str] = ("position",)) -> np.ndarray:
    """Bound ``(J^T C^-1 J)^-1`` on the ``free`` state entries at ``state`` ``(..., 10)`` (measured values are ignored).

    Positions/velocities are ECEF. Entries are ``inf`` on the diagonal (``nan`` elsewhere) where the geometry is unobservable.
    """
    idx = free_indices(free)
    d = np.sqrt(np.diag(obs.cov))
    j = np.linalg.solve(np.linalg.cholesky(obs.cov / np.outer(d, d)), jacobian(obs, state, idx) / d[:, None])
    scale = np.linalg.norm(j, axis=-2)
    seen = np.all(scale > 0.0, axis=-1)
    q = j / np.where(scale > 0.0, scale, 1.0)[..., None, :]
    fim = np.swapaxes(q, -1, -2) @ q
    seen &= np.linalg.cond(fim) < _CONDITION_LIMIT
    cov = np.full(fim.shape, np.nan)
    cov[..., np.arange(idx.size), np.arange(idx.size)] = np.inf
    cov[seen] = np.linalg.inv(fim[seen]) / (scale[..., :, None] * scale[..., None, :])[seen]
    return cov


def position_covariance_enu(cov_ecef: np.ndarray, position_ecef_m: np.ndarray) -> np.ndarray:
    """Rotate the leading 3x3 ECEF position block of a state covariance to east, north, up at the position."""
    lla = ecef_to_lla(position_ecef_m)
    r = enu_rotation(lla[..., 0], lla[..., 1])
    return r @ np.asarray(cov_ecef)[..., :3, :3] @ np.swapaxes(r, -1, -2)


@dataclass(frozen=True)
class ErrorEllipse:
    """Probability ellipse of a 2-D Gaussian error; ``azimuth_rad`` is the major axis, clockwise from north, in ``[0, pi)``."""

    semi_major_m: float
    semi_minor_m: float
    azimuth_rad: float
    probability: float


def _horizontal(cov_en: np.ndarray) -> np.ndarray:
    c = np.asarray(cov_en, dtype=np.float64)[:2, :2]
    if c.shape != (2, 2) or not np.all(np.isfinite(c)) or np.linalg.eigvalsh(c)[0] < -_ROUNDING * np.trace(c):
        raise ValueError("need a finite positive semi-definite east-north covariance")
    return c


def error_ellipse(cov_en: np.ndarray, probability: float = 0.95) -> ErrorEllipse:
    """Ellipse containing ``probability`` of a zero-mean Gaussian with (at least) 2x2 east-north covariance."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be in (0, 1)")
    lam, vec = np.linalg.eigh(_horizontal(cov_en))
    lam = np.maximum(lam, 0.0)
    k = np.sqrt(-2.0 * np.log1p(-probability))  # chi-square quantile with two degrees of freedom
    return ErrorEllipse(float(k * np.sqrt(lam[1])), float(k * np.sqrt(lam[0])), float(np.mod(np.arctan2(vec[0, 1], vec[1, 1]), np.pi)), probability)


_CEP_NODES, _CEP_WEIGHTS = np.polynomial.legendre.leggauss(200)
_CEP_SIN, _CEP_COS = np.sin(0.5 * np.pi * _CEP_NODES), np.cos(0.5 * np.pi * _CEP_NODES)


def circular_error_probable(cov_en: np.ndarray, probability: float = 0.5) -> float:
    """Radius of the circle holding ``probability`` of the error, by exact integration of the elliptical Gaussian."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be in (0, 1)")
    lam = np.linalg.eigvalsh(_horizontal(cov_en))
    major = np.sqrt(lam[1])
    if major <= 0.0:
        return 0.0
    ratio = max(np.sqrt(max(lam[0], 0.0)) / major, 1e-9)

    def inside(r: float) -> float:  # integrate over the major axis x = r sin(theta); the minor axis integral is an erf
        density = np.exp(-0.5 * (r * _CEP_SIN) ** 2) * erf(r * _CEP_COS / (np.sqrt(2.0) * ratio)) * r * _CEP_COS
        return float(np.sum(_CEP_WEIGHTS * density) * 0.5 * np.pi / np.sqrt(2.0 * np.pi))

    return float(major * brentq(lambda r: inside(r) - probability, 0.0, 12.0))


def error_map(obs: Observations, points_ecef_m: np.ndarray, *, free: Sequence[str] = ("position",), state: np.ndarray | None = None) -> np.ndarray:
    """East-north-up position covariance ``(..., 3, 3)`` if the emitter were at each of ``points_ecef_m`` ``(..., 3)``.

    ``state`` supplies the non-position entries. Constraint rows such as ``height`` take part through their covariance only.
    """
    if "position" not in free:
        raise ValueError("free must include position")
    pts = np.asarray(points_ecef_m, dtype=np.float64)
    states = np.broadcast_to(make_state(np.zeros(3)) if state is None else np.asarray(state, dtype=np.float64), (*pts.shape[:-1], STATE_SIZE)).copy()
    states[..., :3] = pts
    cov = crlb_state(obs, states, free=free)[..., :3, :3]
    blind = ~np.all(np.isfinite(cov), axis=(-1, -2))
    cov[blind] = np.eye(3)
    enu = position_covariance_enu(cov, pts)
    enu[blind] = np.where(np.eye(3, dtype=bool), np.inf, np.nan)
    return enu


def gdop_map(receivers: Receivers, points_ecef_m: np.ndarray, *, known_height: bool = False, excess_delay: ExcessDelay | None = None) -> dict[str, np.ndarray]:
    """Geometric, horizontal and vertical dilution of precision for TDOA with equal, independent TOA errors at every receiver.

    Multiply by ``c * sigma_toa`` for metres. ``known_height`` pins the ellipsoidal height (ground emitters).
    """
    obs = observe(receivers, "tdoa", 0.0, cov=tdoa_covariance(np.full(len(receivers), 1.0 / C_LIGHT_MPS)), excess_delay=excess_delay)
    if known_height:
        obs = stack(obs, observe(receivers, "height", 0.0, sigma=1e-3))
    var = np.diagonal(error_map(obs, points_ecef_m), axis1=-2, axis2=-1)
    return {"gdop": np.sqrt(var.sum(axis=-1)), "hdop": np.sqrt(var[..., 0] + var[..., 1]), "vdop": np.sqrt(var[..., 2])}
