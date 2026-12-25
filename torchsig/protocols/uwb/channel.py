"""IEEE 802.15.4a UWB multipath channels CM1-CM9 and through-body blockage.

The cluster model follows A. F. Molisch et al., "IEEE 802.15.4a channel model - final report", IEEE 802.15-04-0662-02, using
the parameter values of the report's own reference code (which differ from the report's tables for a few CM4-CM7 entries;
the code generated the published statistics). Delays are relative to the first path, gains are complex amplitudes with unit
mean total power before shadowing; each path can be passed on as one constant-delay path track.

Limits: no frequency dependence of the path gain across a 499.2 MHz channel, no spatial or temporal correlation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import fresnel

from torchsig.protocols.uwb.ranging import SPEED_OF_LIGHT

__all__ = ["CHANNEL_MODELS", "MultipathChannel", "SvParameters", "apply_multipath", "body_blockage", "saleh_valenzuela"]

_KERNEL_HALF = 24  # samples each side of the band-limited interpolation kernel


@dataclass(frozen=True)
class SvParameters:
    """Modified Saleh-Valenzuela parameters; rates in 1/ns, decay constants in ns, spreads in dB or natural-log units.

    ``ray_mode``: "poisson" for the mixed Poisson process, "tapped" for a regular tapped delay line. ``shape``: "clusters",
    "weak_start" (clusters that begin an exponentially distributed time after the line-of-sight instant) or "rising" (the
    first cluster has a soft onset; with tapped rays it is the only one). ``fading_scope``: which first paths use the fixed Nakagami factor ``m_first`` ("none", "first", "cluster").
    Path loss is ``pl0_db + 10 * pl_exponent * log10(d / 1 m)``.
    """

    name: str
    cluster_rate: float
    mean_clusters: float
    ray_rate_1: float
    ray_rate_2: float
    ray_mix: float
    cluster_decay: float
    ray_decay: float
    ray_decay_slope: float
    cluster_sigma_db: float
    shape: str
    nakagami_mean: float
    nakagami_sigma: float
    fading_scope: str
    m_first: float
    shadowing_db: float
    pl0_db: float
    pl_exponent: float
    ray_mode: str = "poisson"
    rise: float = 0.0
    decay_1: float = 0.0
    onset: float = 0.0


CHANNEL_MODELS = {
    1: SvParameters("residential LOS", 0.047, 3, 1.54, 0.15, 0.095, 22.61, 12.53, 0, 2.75, "clusters", 0.67, 0.28, "none", 0, 2.22, 43.9, 1.79),
    2: SvParameters("residential NLOS", 0.12, 3.5, 1.77, 0.15, 0.045, 26.27, 17.5, 0, 2.93, "weak_start", 0.69, 0.32, "none", 0, 3.51, 48.7, 4.58),
    3: SvParameters("office LOS", 0.016, 5.4, 0.19, 2.97, 0.0184, 14.6, 6.4, 0, 3.0, "clusters", 0.42, 0.31, "cluster", 3, 0, 35.4, 1.63),
    4: SvParameters("office NLOS", 0.19, 3.1, 0.11, 2.09, 0.0096, 19.8, 11.2, 0, 3.0, "rising", 0.5, 0.25, "none", 0, 3.9, 57.9, 3.07, rise=15.21, decay_1=11.84, onset=0.78),
    5: SvParameters("outdoor LOS", 0.0448, 13.6, 0.13, 2.41, 0.0078, 31.7, 3.7, 0, 3.0, "clusters", 0.77, 0.78, "cluster", 3, 0.83, 45.6, 1.76),
    6: SvParameters("outdoor NLOS", 0.0243, 10.5, 0.15, 1.13, 0.062, 104.7, 9.3, 0, 3.0, "weak_start", 0.56, 0.25, "none", 0, 2, 73.0, 2.5),
    7: SvParameters("industrial LOS", 0.0709, 4.75, 1, 1, 1, 13.47, 0.615, 0.926, 4.32, "clusters", 0.36, 1.13, "first", 12.99, 6, 56.7, 1.2, ray_mode="tapped"),
    8: SvParameters("industrial NLOS", 0.089, 1, 1, 1, 1, 5.83, 0.3, 0.44, 2.88, "rising", 0.3, 1.15, "none", 0, 6, 56.7, 2.15, ray_mode="tapped", rise=47.23, decay_1=84.15, onset=0.99),
    9: SvParameters("open outdoor NLOS", 0.0305, 3.31, 0.0225, 1, 1, 56.0, 0.92, 0, 3.0, "weak_start", 4.1, 2.5, "none", 0, 3.96, 48.96, 1.58),
}


@dataclass(frozen=True)
class MultipathChannel:
    """Discrete impulse response: ascending ``delay_s`` relative to the line of sight, complex amplitude ``gain``.

    ``gain`` is the complex baseband gain at the carrier, so it already holds each path's carrier phase. In a path track use
    line-of-sight delay plus ``delay_s`` as the envelope delay and the line-of-sight delay alone as the phase delay.
    """

    delay_s: np.ndarray
    gain: np.ndarray

    def statistics(self) -> dict[str, float]:
        """Mean excess delay and RMS delay spread (s, from the first path) and counts of significant paths."""
        p = np.abs(self.gain) ** 2
        t = self.delay_s - self.delay_s[0]
        mean = np.sum(p * t) / p.sum()
        ordered = np.sort(p)[::-1]
        return {
            "mean_excess_s": float(mean),
            "rms_s": float(np.sqrt(np.sum(p * (t - mean) ** 2) / p.sum())),
            "paths_10db": int(np.sum(p >= p.max() / 10)),
            "paths_85pct": int(np.searchsorted(np.cumsum(ordered), 0.85 * p.sum()) + 1),
        }


def _ray_delays(p: SvParameters, limit_ns: float, rng: np.random.Generator) -> np.ndarray:
    """Ray delays (ns) of one cluster, starting at 0."""
    if p.ray_mode == "tapped":
        return np.arange(0.0, limit_ns, 1.0 / p.ray_rate_1)
    n = int(limit_ns * max(p.ray_rate_1, p.ray_rate_2) * 1.5) + 64
    mean = np.where(rng.random(n) < p.ray_mix, 1.0 / p.ray_rate_1, 1.0 / p.ray_rate_2)
    t = np.concatenate([[0.0], np.cumsum(rng.exponential(mean))])
    return t[t < limit_ns]


def saleh_valenzuela(model: int, seed: int, *, distance_m: float | None = None) -> MultipathChannel:
    """One realisation of CM ``model`` (1-9).

    With ``distance_m`` the gains include mean path loss and shadowing; without it the total power is normalised to one.
    """
    if model not in CHANNEL_MODELS:
        raise ValueError(f"model must be 1-9, got {model}")
    if distance_m is not None and distance_m <= 0:
        raise ValueError("distance_m must be positive")
    p = CHANNEL_MODELS[model]
    rng = np.random.default_rng(seed)
    count = 1 if p.shape == "rising" and p.ray_mode == "tapped" else max(1, int(rng.poisson(p.mean_clusters)))
    # Tapped clusters end where the next one begins, so the last needs one more arrival (as in the report's code).
    arrivals = np.concatenate([[0.0], np.cumsum(rng.exponential(1.0 / p.cluster_rate, count))])
    delays, powers, fading = [], [], []
    for i, tc in enumerate(arrivals[:-1]):
        gamma = p.ray_decay_slope * tc + p.ray_decay
        soft = p.shape == "rising" and i == 0
        limit = 10.0 * (p.decay_1 if soft else gamma)
        if p.ray_mode == "tapped" and not soft:
            limit = arrivals[i + 1] - tc
        tr = _ray_delays(p, limit, rng)
        cluster = 10 ** ((10 * np.log10(np.exp(-tc / p.cluster_decay)) + p.cluster_sigma_db * rng.standard_normal()) / 10)
        if soft:
            scale = (p.decay_1 + p.rise) / p.decay_1 / (p.decay_1 + p.rise * (1 - p.onset))
            power = cluster * (1 - p.onset * np.exp(-tr / p.rise)) * np.exp(-tr / p.decay_1) * scale
        else:
            power = cluster / gamma * np.exp(-tr / gamma) / (p.ray_mix * p.ray_rate_1 + (1 - p.ray_mix) * p.ray_rate_2 + 1)
        m = np.exp(p.nakagami_mean + p.nakagami_sigma * rng.standard_normal(tr.size))
        if p.fading_scope == "cluster" or (p.fading_scope == "first" and i == 0):
            m[0] = p.m_first
        delays.append(tc + tr)
        powers.append(power)
        fading.append(m)
    t, power, m = (np.concatenate(v) for v in (delays, powers, fading))
    gain = np.sqrt(rng.gamma(m, power / m)) * np.exp(2j * np.pi * rng.random(t.size))
    order = np.argsort(t)
    t, gain = t[order], gain[order]
    if p.shape == "weak_start":
        t = t + rng.exponential(1.0 / p.cluster_rate)
    gain = gain / np.sqrt(np.sum(np.abs(gain) ** 2))
    if distance_m is not None:
        loss_db = p.pl0_db + 10 * p.pl_exponent * np.log10(distance_m) + p.shadowing_db * rng.standard_normal()
        gain = gain * 10 ** (-loss_db / 20)
    return MultipathChannel(t * 1e-9, gain)


def apply_multipath(iq: np.ndarray, sample_rate_hz: float, channel: MultipathChannel, *, extra: int | None = None) -> np.ndarray:
    """Band-limited convolution of ``iq`` with ``channel``; appends ``extra`` samples (default: the channel's length).

    Uses a windowed-sinc kernel, accurate for signals below about 0.9 of the Nyquist frequency.
    """
    delay = channel.delay_s * sample_rate_hz
    tail = int(np.ceil(delay.max())) + _KERNEL_HALF if extra is None else extra
    k = np.arange(-_KERNEL_HALF, int(np.ceil(delay.max())) + _KERNEL_HALF + 1)
    u = k[:, None] - delay[None, :]
    window = np.i0(8.0 * np.sqrt(np.clip(1.0 - (u / _KERNEL_HALF) ** 2, 0.0, 1.0))) / np.i0(8.0)
    fir = (np.sinc(u) * window * (np.abs(u) < _KERNEL_HALF)) @ channel.gain
    return np.pad(fftconvolve(iq, fir), (0, max(0, tail)))[_KERNEL_HALF : _KERNEL_HALF + iq.size + tail]


def _knife_edge(v: float) -> complex:
    """Field past an absorbing half plane relative to free space, ``v`` positive in shadow (ITU-R P.526 section 4.1)."""
    s, c = fresnel(v)
    return complex(0.5 * (1 + 1j) * ((0.5 - c) - 1j * (0.5 - s)))


def body_blockage(tx_m: np.ndarray, rx_m: np.ndarray, body_m: np.ndarray, center_hz: float, *, width_m: float = 0.4) -> MultipathChannel:
    """Diffraction of the direct path around a person, modelled as an absorbing strip of ``width_m`` facing the path.

    Positions are 2-D plan coordinates. Each side of the strip contributes a knife-edge field delayed by its detour; for a
    side on which the direct path is clear the line of sight appears as its own tap and the edge term is the remainder.
    Gains are relative to free space. Limits: no creeping wave, no transmission through the body, far-field strip.
    """
    tx, rx, body = (np.asarray(v, dtype=np.float64) for v in (tx_m, rx_m, body_m))
    axis = rx - tx
    d = float(np.hypot(*axis))
    if d <= 0 or width_m < 0:
        raise ValueError("tx and rx must differ and width_m must be non-negative")
    u = axis / d
    along, across = float((body - tx) @ u), float((body - tx) @ np.array([-u[1], u[0]]))
    if not 0 < along < d:
        return MultipathChannel(np.zeros(1), np.ones(1, dtype=np.complex128))
    wavelength = SPEED_OF_LIGHT / center_hz
    delays, gains = [], []
    # Obstacle extent above the direct ray for the wave passing on the + side and on the - side.
    for h in (across + width_m / 2, width_m / 2 - across):
        excess = np.hypot(along, h) + np.hypot(d - along, h) - d
        v = np.sign(h) * 2 * np.sqrt(excess / wavelength)
        field = _knife_edge(v)
        if v < 0:
            delays.append(0.0)
            gains.append(1.0 + 0j)
            field -= 1.0
        delays.append(excess / SPEED_OF_LIGHT)
        gains.append(field)
    order = np.argsort(delays, kind="stable")
    return MultipathChannel(np.array(delays)[order], np.array(gains)[order])
