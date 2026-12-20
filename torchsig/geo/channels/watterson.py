"""ITU-R F.1487 / CCIR-520 Watterson HF ionospheric fading channel model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import signal as sp_signal

__all__ = ["WATTERSON_PRESETS", "WattersonHFChannel", "WattersonHFConfig"]

WattersonRegime = Literal["good", "moderate", "poor"]

WATTERSON_PRESETS: dict[WattersonRegime, tuple[float, float]] = {
    # (differential_delay_s, two_sigma_doppler_spread_hz) per ITU-R F.1487 / CCIR-520
    "good": (0.0005, 0.10),
    "moderate": (0.0010, 0.50),
    "poor": (0.0020, 1.00),
}


@dataclass(frozen=True)
class WattersonHFConfig:
    """Configuration for a 2-path Watterson CCIR-520 Rayleigh HF channel."""

    regime: WattersonRegime = "moderate"
    differential_delay_s: float | None = None
    doppler_spread_hz: float | None = None
    path_power_ratio: float = 1.0
    freq_offset_hz: float = 0.0
    seed: int = 0


_MIN_POWER_EPS = 1e-18


class WattersonHFChannel:
    """Time-varying 2-path Gaussian-Doppler Rayleigh HF fading channel (Watterson 1970 / ITU-R F.1487)."""

    def __init__(self, config: WattersonHFConfig | None = None) -> None:
        self.config = config or WattersonHFConfig()
        base_delay_s, base_spread_hz = WATTERSON_PRESETS[self.config.regime]
        self.differential_delay_s = (
            float(self.config.differential_delay_s)
            if self.config.differential_delay_s is not None
            else base_delay_s
        )
        self.doppler_spread_hz = (
            float(self.config.doppler_spread_hz)
            if self.config.doppler_spread_hz is not None
            else base_spread_hz
        )

    def _gaussian_doppler_process(self, num_samples: int, fs_hz: float, rng: np.random.Generator) -> np.ndarray:
        """Synthesize unit-variance complex circular Gaussian process with Gaussian Doppler PSD."""
        w = (rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)) / math.sqrt(2.0)
        fd = max(0.02, self.doppler_spread_hz)
        # Keep filter compact at low HF rates while capturing slow ionospheric fading correlation time
        sigma_s = 1.0 / (math.pi * fd)
        sigma_samp = max(2.0, min(float(num_samples), sigma_s * fs_hz))
        half = min(max(8, round(3.0 * sigma_samp)), max(8, num_samples // 2))
        k = np.arange(-half, half + 1, dtype=np.float64)
        h = np.exp(-0.5 * (k / sigma_samp) ** 2)
        h /= max(1e-12, math.sqrt(float(np.sum(h**2))))
        out = sp_signal.fftconvolve(w, h, mode="same")
        p = float(np.mean(np.abs(out) ** 2))
        if p > _MIN_POWER_EPS:
            out /= math.sqrt(p)
        return out

    def apply(self, iq: np.ndarray, sample_rate_hz: float, *, start_sample: int = 0) -> np.ndarray:
        """Apply 2-path Watterson HF fading + optional residual CFO to baseband ``iq``."""
        x = np.asarray(iq, dtype=np.complex128).reshape(-1)
        n = x.size
        if n == 0:
            return np.empty(0, dtype=np.complex64)
        fs = float(sample_rate_hz)
        rng = np.random.default_rng(int(self.config.seed))

        g0 = self._gaussian_doppler_process(n, fs, rng)
        g1 = self._gaussian_doppler_process(n, fs, rng)
        p_ratio = max(0.0, float(self.config.path_power_ratio))
        w0 = math.sqrt(1.0 / (1.0 + p_ratio))
        w1 = math.sqrt(p_ratio / (1.0 + p_ratio))

        d_samp = max(0, round(self.differential_delay_s * fs))
        x_del = np.zeros_like(x)
        if d_samp == 0:
            x_del[:] = x
        elif d_samp < n:
            x_del[d_samp:] = x[:-d_samp]

        y = w0 * g0 * x + w1 * g1 * x_del
        if abs(float(self.config.freq_offset_hz)) > 0.0:
            t = (start_sample + np.arange(n, dtype=np.float64)) / fs
            y = y * np.exp(2j * math.pi * float(self.config.freq_offset_hz) * t)
        return y.astype(np.complex64)
