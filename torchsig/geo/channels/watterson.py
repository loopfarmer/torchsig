"""Two-path Watterson HF ionospheric fading channel (ITU-R F.1487).

Each path is multiplied by an independent complex Gaussian process with zero mean, unit mean power and a Gaussian Doppler
power spectrum. The frequency spread is the full width ``2 sigma`` of that spectrum (F.1487 Annex 1 eq. 2). The model was
validated for channels up to about 12 kHz wide. Magneto-ionic splitting (a second Gaussian line per path), a specular ground
wave and additive noise are not included; F.1487 Annex 3 leaves the first out as well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from torchsig.receivers.frontend_impairments import counter_draws

__all__ = ["WATTERSON_PRESETS", "WattersonHFChannel", "WattersonHFConfig"]

WattersonRegime = Literal[
    "good",
    "moderate",
    "poor",
    "low_quiet",
    "low_moderate",
    "low_disturbed",
    "mid_quiet",
    "mid_moderate",
    "mid_disturbed",
    "mid_disturbed_nvis",
    "high_quiet",
    "high_moderate",
    "high_disturbed",
]

WATTERSON_PRESETS: dict[WattersonRegime, tuple[float, float]] = {
    # (differential_delay_s, two_sigma_doppler_spread_hz); the first three are the names of the former CCIR Rec. 520
    "good": (0.0005, 0.10),
    "moderate": (0.0010, 0.50),
    "poor": (0.0020, 1.00),
    # ITU-R F.1487 Annex 3, by latitude and ionospheric condition
    "low_quiet": (0.0005, 0.5),
    "low_moderate": (0.002, 1.5),
    "low_disturbed": (0.006, 10.0),
    "mid_quiet": (0.0005, 0.1),
    "mid_moderate": (0.001, 0.5),
    "mid_disturbed": (0.002, 1.0),
    "mid_disturbed_nvis": (0.007, 1.0),
    "high_quiet": (0.001, 0.5),
    "high_moderate": (0.003, 10.0),
    "high_disturbed": (0.007, 30.0),
}

# Independent draws per standard deviation of the fading kernel, and kernel half length in draws (4.7 standard deviations)
_DRAWS_PER_SIGMA = 1.5
_HALF_KERNEL = 7


@dataclass(frozen=True)
class WattersonHFConfig:
    """Two-path channel: a preset, optionally with its delay [s] or ``2 sigma`` spread [Hz] replaced.

    ``path_power_ratio`` is the mean power of the delayed path over that of the first; the two add up to unit mean gain.
    """

    regime: WattersonRegime = "moderate"
    differential_delay_s: float | None = None
    doppler_spread_hz: float | None = None
    path_power_ratio: float = 1.0
    freq_offset_hz: float = 0.0
    seed: int = 0


class WattersonHFChannel:
    """Time-varying two-path Gaussian-Doppler Rayleigh fading (Watterson et al. 1970, ITU-R F.1487)."""

    def __init__(self, config: WattersonHFConfig | None = None) -> None:
        self.config = config or WattersonHFConfig()
        delay_s, spread_hz = WATTERSON_PRESETS[self.config.regime]
        self.differential_delay_s = float(delay_s if self.config.differential_delay_s is None else self.config.differential_delay_s)
        self.doppler_spread_hz = float(spread_hz if self.config.doppler_spread_hz is None else self.config.doppler_spread_hz)
        if min(self.differential_delay_s, self.doppler_spread_hz, self.config.path_power_ratio) < 0.0:
            raise ValueError("differential_delay_s, doppler_spread_hz and path_power_ratio must be >= 0")
        self._past = np.zeros(0, dtype=np.complex128)
        self._next_sample = 0

    def fading_gain(self, path: int, num_samples: int, sample_rate_hz: float, *, start_sample: int = 0) -> np.ndarray:
        """Complex gain of ``path`` (0 or 1) at samples ``start_sample ...``: unit mean power over time, set by the seed alone.

        Independent Gaussian draws at a fixed spacing are smoothed by a Gaussian kernel. A power spectrum with standard
        deviation ``s = spread / 2`` needs a kernel with standard deviation ``1 / (2 sqrt(2) pi s)`` seconds.
        """
        if self.doppler_spread_hz == 0.0:
            draw = counter_draws(self.config.seed, "watterson", str(path), 0, 1)[0]
            return np.full(num_samples, complex(draw[0], draw[1]) * math.sqrt(0.5))
        sigma_s = 1.0 / (math.sqrt(2.0) * math.pi * self.doppler_spread_hz)
        u = (start_sample + np.arange(num_samples, dtype=np.float64)) * _DRAWS_PER_SIGMA / (sigma_s * float(sample_rate_hz))
        whole = np.floor(u).astype(np.int64)
        first, last = int(whole[0]) - _HALF_KERNEL, int(whole[-1]) + _HALF_KERNEL + 1
        draws = counter_draws(self.config.seed, "watterson", str(path), first, last - first + 1)
        w = draws[:, 0] + 1j * draws[:, 1]
        gain = np.zeros(num_samples, dtype=np.complex128)
        for k in range(-_HALF_KERNEL, _HALF_KERNEL + 2):
            gain += w[whole + k - first] * np.exp(-0.5 * ((u - whole - k) / _DRAWS_PER_SIGMA) ** 2)
        return gain / math.sqrt(2.0 * math.sqrt(math.pi) * _DRAWS_PER_SIGMA)

    def apply(self, iq: np.ndarray, sample_rate_hz: float, *, start_sample: int = 0) -> np.ndarray:
        """Apply the fading and the optional frequency offset to baseband ``iq``.

        ``start_sample`` is the absolute index of the first sample. A call that starts where the previous one ended continues
        the delayed path; any other call starts from silence. The differential delay is rounded to a sample.
        """
        x = np.asarray(iq, dtype=np.complex128).reshape(-1)
        if x.size == 0:
            return np.empty(0, dtype=np.complex64)
        fs = float(sample_rate_hz)
        delay = round(self.differential_delay_s * fs)
        if start_sample == 0 or start_sample != self._next_sample or self._past.size != delay:
            self._past = np.zeros(delay, dtype=np.complex128)
        stream = np.concatenate([self._past, x])
        self._past = stream[x.size :].copy()
        self._next_sample = start_sample + x.size

        ratio = float(self.config.path_power_ratio)
        g0, g1 = (self.fading_gain(p, x.size, fs, start_sample=start_sample) for p in (0, 1))
        y = (g0 * x + math.sqrt(ratio) * g1 * stream[: x.size]) / math.sqrt(1.0 + ratio)
        if self.config.freq_offset_hz:
            t = (start_sample + np.arange(x.size, dtype=np.float64)) / fs
            y = y * np.exp(2j * math.pi * float(self.config.freq_offset_hz) * t)
        return y.astype(np.complex64)
