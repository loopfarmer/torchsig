"""Direct position determination: the emitter position that best explains the IQ of all receivers at once.

A. Weiss, "Direct position determination of narrowband radio frequency transmitters", IEEE Signal Processing Letters 11(5), 2004.
For an unknown signal in white noise with unknown path gains the likelihood of position ``p`` is the largest eigenvalue of the
Gram matrix ``Q(p)`` of the delay- and Doppler-aligned, noise-normalised captures. Using all receiver pairs jointly it still works
when the individual cross-correlations are too weak to pick a peak. Single emitter; not robust to NLOS.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import TYPE_CHECKING

import numpy as np
import scipy.fft
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import ecef_to_lla, enu_to_ecef, lla_to_ecef
from torchsig.world.geolocation.measure import band_mask, cross_ambiguity, resample_along
from torchsig.world.geolocation.model import ExcessDelay, Observations, Receivers, make_state, observe, predict, stack
from torchsig.world.geolocation.solve import ClockSync, clock_design

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["DirectFix", "direct_position"]

_GRID = 48
_BEAM = 1500
_CANDIDATES = 6
_BLOCKS = 32
_PLANE = 2


@dataclass(frozen=True)
class DirectFix:
    """DPD result. ``cov_enu`` is ``(2, 2)`` east-north, or ``(3, 3)`` when the height was fitted.

    ``margin`` is the log-likelihood advantage over the best of the competing positions examined (at least two correlation
    lengths ``c / B`` apart); small values mean the fix is ambiguous or below threshold. ``snr`` is the sum over receivers of the estimated in-band SNRs.
    """

    position_ecef_m: np.ndarray
    cov_enu: np.ndarray
    log_likelihood: float
    margin: float
    snr: float


class _Geometry:
    """Delay and Doppler of every receiver against receiver 0 for trial positions."""

    def __init__(self, receivers: Receivers, carrier_hz: float, velocity_mps: np.ndarray, excess_delay: ExcessDelay | None, sync: ClockSync | None) -> None:
        self.rows: Observations = stack(*(observe(receivers, kind, 0.0, sigma=1.0, carrier_hz=carrier_hz, excess_delay=excess_delay) for kind in ("tdoa", "fdoa")))
        self.bias = 0.0 if sync is None else clock_design(self.rows, sync.epoch_s) @ np.concatenate([sync.offset_s, sync.rate])
        self.velocity = velocity_mps
        self.time_s = receivers.time_s[0]

    def __call__(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(delay (P, M), doppler (P, M))``; the emitter passes ``points`` at the capture centre."""
        state = np.tile(make_state(np.zeros(3), self.velocity), (len(points), 1))
        state[:, :3] = points - self.velocity * self.time_s
        value = predict(self.rows, state) + self.bias
        half = value.shape[1] // 2
        zero = np.zeros((len(points), 1))
        return np.hstack([zero, value[:, :half]]), np.hstack([zero, value[:, half:]])


def _surface_points(lla: np.ndarray, en: np.ndarray, height_m: float) -> np.ndarray:
    """East-north offsets projected onto the ellipsoid surface of constant height."""
    out = ecef_to_lla(enu_to_ecef(np.column_stack([en, np.zeros(len(en))]), (lla[0], lla[1], height_m)))
    out[:, 2] = height_m
    return lla_to_ecef(out)


def _coarse(y: np.ndarray, noise: np.ndarray, fs: float, carrier_hz: float, geo: _Geometry, lla: np.ndarray, radius_m: float, height_m: float, band_hz: tuple[float, float] | None) -> tuple[np.ndarray, float]:
    """Beam search over shrinking cells scored by the largest pair correlations anywhere inside each cell.

    Returns the best mutually distant cell centres (east, north) and the final cell half-width.
    """
    half = radius_m / _GRID
    side = (np.arange(_GRID) - 0.5 * (_GRID - 1)) * 2.0 * half
    cells = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1).reshape(-1, 2)
    corners = np.array([(0, 0), *product((-1, 1), repeat=2)], dtype=np.float64)
    duration = y.shape[1] / fs
    width = fs if band_hz is None else band_hz[1] - band_hz[0]
    pairs = list(combinations(range(y.shape[0]), 2))
    tables: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    while True:
        pts = _surface_points(lla, (cells[:, None] + half * corners).reshape(-1, 2), height_m)
        delay, dop = (v.reshape(len(cells), len(corners), -1) for v in geo(pts))
        diff = [(delay[..., n] - delay[..., m], dop[..., n] - dop[..., m]) for m, n in pairs]
        if not tables:
            for (m, n), (d, f) in zip(pairs, diff, strict=True):
                wide = f.max() - f.min() > 0.25 / duration or max(abs(f.max()), abs(f.min())) > 0.25 / duration
                window = (float(f.min()), float(f.max())) if wide else None
                s = cross_ambiguity(y[n], y[m], fs, carrier_hz=carrier_hz, delay_range_s=(float(d.min()) - 2.0 / fs, float(d.max()) + 2.0 / fs), doppler_range_hz=window, block_s=duration, band_hz=band_hz)
                gain = np.prod([np.mean(np.abs(y[k]) ** 2) / noise[k] for k in (m, n)])
                tables.append((s.power * gain, s.delay_s, s.doppler_hz))
        score = np.zeros(len(cells))
        for (table, lag, bins), (d, f) in zip(tables, diff, strict=True):
            bin_hz = bins[1] - bins[0] if bins.size > 1 else np.inf
            reach = [int(np.ceil(0.5 * np.max(np.ptp(f, axis=1)) / bin_hz)), int(np.ceil(0.5 * np.max(np.ptp(d, axis=1)) * fs))]
            best = maximum_filter(table, size=[2 * r + 1 for r in reach], mode="constant")
            i = np.clip(np.rint((f[:, 0] - bins[0]) / bin_hz), 0, bins.size - 1).astype(np.int64)
            j = np.clip(np.rint((d[:, 0] - lag[0]) * fs), 0, lag.size - 1).astype(np.int64)
            score += best[i, j]
        order = np.argsort(-score, kind="stable")
        if 2.0 * half * 2.0 / C_LIGHT_MPS < 0.5 / width:
            break
        half *= 0.5
        cells = (cells[order[:_BEAM], None] + half * corners[1:]).reshape(-1, 2)
    picked: list[np.ndarray] = []
    for cell in cells[order]:
        if all(np.linalg.norm(cell - c) > 2.0 * C_LIGHT_MPS / width for c in picked):
            picked.append(cell)
            if len(picked) == _CANDIDATES:
                break
    return np.array(picked), half


def direct_position(
    iq: np.ndarray,
    sample_rate_hz: float,
    receivers: Receivers,
    *,
    carrier_hz: float,
    noise_power_w: np.ndarray | float,
    center_ecef_m: np.ndarray,
    radius_m: float,
    height_m: float = 0.0,
    fit_height: bool = False,
    velocity_mps: np.ndarray | None = None,
    excess_delay: ExcessDelay | None = None,
    sync: ClockSync | None = None,
    band_hz: tuple[float, float] | None = None,
) -> DirectFix:
    """Locate one emitter from simultaneous captures ``iq`` ``(M, N)`` without intermediate TDOA/FDOA picks.

    ``receivers.time_s`` must be the common receive time of the capture centre. The search covers a square of half-width
    ``radius_m`` around ``center_ecef_m`` at ellipsoidal ``height_m``; ``fit_height`` (four or more receivers) then also refines
    height, for which ``height_m`` must be right to about a correlation width. ``velocity_mps`` (ECEF) is an assumed emitter
    velocity. ``noise_power_w`` is the noise in the full sample-rate bandwidth. Every lag inside the search area must fall within
    the captures, i.e. they must be much longer than ``radius_m / c``. The covariance is the observed information, reduced by
    ``snr / (1 + snr)`` for the noise in the unknown signal's estimate (exact for a flat spectrum).
    """
    y = np.asarray(iq, dtype=np.complex128)
    m = len(receivers)
    if y.ndim != 2 or y.shape[0] != m or m < 3:  # noqa: PLR2004
        raise ValueError("iq must be (M, N) with one row for each of at least three receivers")
    if fit_height and m <= 3:  # noqa: PLR2004
        raise ValueError("fit_height needs at least four receivers")
    if np.ptp(receivers.time_s) != 0.0:
        raise ValueError("receivers.time_s must be one common capture-centre time")
    noise = np.broadcast_to(np.asarray(noise_power_w, dtype=np.float64), (m,))
    if np.any(noise <= 0.0) or radius_m <= 0.0:
        raise ValueError("noise_power_w and radius_m must be positive")
    fs, n_samp = float(sample_rate_hz), y.shape[1]
    if n_samp / fs < 4.0 * radius_m / C_LIGHT_MPS:
        raise ValueError("captures are too short for the delay spread of this search radius")
    geo = _Geometry(receivers, carrier_hz, np.zeros(3) if velocity_mps is None else np.asarray(velocity_mps, dtype=np.float64), excess_delay, sync)
    lla = ecef_to_lla(np.asarray(center_ecef_m, dtype=np.float64))
    block = scipy.fft.next_fast_len(max(n_samp // _BLOCKS, 16))
    freq = scipy.fft.fftfreq(block, 1.0 / fs)
    mask = band_mask(freq, band_hz)
    n_block = int(np.ceil(n_samp / block))
    time = ((np.arange(n_block) + 0.5) * block - 0.5 * n_samp) / fs
    q = 3 if fit_height else _PLANE

    def climb(start: np.ndarray, size: float) -> tuple[float, np.ndarray, np.ndarray, Callable[[np.ndarray], float]]:
        """Align every capture at ``start`` and maximise the likelihood over local east, north (, up) offsets."""
        frame = tuple(ecef_to_lla(start))
        d0, f0 = geo(start[None])
        spec = np.empty((m, n_block, int(mask.sum())), dtype=np.complex128)
        for k in range(m):
            w, _ = resample_along(y[k], n_samp, fs, carrier_hz, np.array([d0[0, k], -f0[0, k] / carrier_hz, 0.0]))
            spec[k] = (scipy.fft.fft(np.pad(w, (0, n_block * block - n_samp)).reshape(n_block, block), axis=1) / np.sqrt(block * noise[k]))[:, mask]

        def likelihood(offset: np.ndarray) -> float:
            d, f = geo(enu_to_ecef(np.pad(offset, (0, 3 - q))[None], frame))
            turn = np.exp(-2j * np.pi * (f - f0)[0, :, None] * time)[:, :, None] * np.exp(2j * np.pi * (d - d0)[0, :, None] * freq[mask])[:, None, :]
            a = (spec * turn).reshape(m, -1)
            return float(np.linalg.eigvalsh(a @ a.conj().T)[-1])

        simplex = np.vstack([np.zeros(q), size * np.eye(q)])
        res = minimize(lambda v: -likelihood(v), np.zeros(q), method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 1e-4 * size, "fatol": 1e-5, "maxiter": 200 * q})
        return -float(res.fun), enu_to_ecef(np.pad(res.x, (0, 3 - q)), frame), res.x, likelihood

    cells, half = _coarse(y, noise, fs, carrier_hz, geo, lla, radius_m, height_m, band_hz)
    fits = sorted((climb(p, half) for p in _surface_points(lla, cells, height_m)), key=lambda t: -t[0])
    other = [value for value, p, _, _ in fits[1:] if np.linalg.norm(p - fits[0][1]) > half]
    top, place, x, likelihood = climb(fits[0][1], 0.1 * half)  # realigned at the answer, so block edges cost nothing

    info = _curvature(likelihood, x, np.full(q, 0.1 * half))
    info = _curvature(likelihood, x, np.minimum(1.5 / np.sqrt(np.maximum(np.diag(info), 1e-30)), half))
    if np.linalg.eigvalsh(info)[0] <= 0.0:
        raise ValueError("likelihood is not peaked at the best position: SNR too low or geometry unobservable")
    total_snr = max(top / (n_samp * mask.mean()) - 1.0, 1e-6)
    return DirectFix(place, np.linalg.inv(info) * (1.0 + total_snr) / total_snr, top, top - max(other) if other else np.inf, total_snr)


def _curvature(fun: Callable[[np.ndarray], float], x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Negative Hessian by central differences."""
    q = x.size
    out = np.empty((q, q))
    e = np.diag(h)
    for i in range(q):
        for j in range(i, q):
            f = [fun(x + a * e[i] + b * e[j]) for a, b in product((1, -1), repeat=2)]
            out[i, j] = out[j, i] = -(f[0] - f[1] - f[2] + f[3]) / (4.0 * h[i] * h[j])
    return out
