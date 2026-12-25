"""Oscillator / timebase models shared by every transmitter and receiver in a world scene."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from torchsig.sessions.clock import derive_seed

__all__ = ["OSCILLATOR_PRESETS", "ClockModel"]

# (white FM Allan deviation at 1 s, random-walk FM coefficient [1/s per sqrt(s)], typical |fractional offset|)
OSCILLATOR_PRESETS: dict[str, tuple[float, float, float]] = {
    "ideal": (0.0, 0.0, 0.0),
    "h_maser": (1e-13, 1e-17, 1e-14),
    "cesium": (5e-12, 1e-16, 1e-13),
    "rubidium": (1e-11, 1e-14, 5e-11),
    "gpsdo": (2e-11, 1e-13, 1e-11),
    "ocxo": (1e-11, 1e-12, 1e-8),
    "tcxo": (1e-10, 1e-10, 5e-7),
    "xo": (1e-9, 1e-9, 1e-5),
}


@dataclass
class ClockModel:
    """Clock whose reading is ``t + x(t)`` with ``x(t) = offset + ffo*t + drift*t^2/2 + noise(t)``.

    ``ffo > 0`` is a FAST clock. A fast transmitter emits above nominal; a fast receiver sees every signal shifted by
    ``-f_c * ffo``. The same ``x(t)`` drives sample timing AND carrier phase, so code and carrier stay coherent.

    ``random_walk_fm`` is the step coefficient ``q`` of the frequency walk, whose Allan deviation is ``q * sqrt(tau / 3)``. The
    receivers' ``allan_dev_1s`` is that deviation at 1 s instead, so ``random_walk_fm = sqrt(3) * allan_dev_1s``.
    """

    offset_s: float = 0.0
    ffo: float = 0.0
    drift_per_s: float = 0.0
    white_fm_adev_1s: float = 0.0
    random_walk_fm: float = 0.0
    seed: int = 0
    noise_step_s: float = 1e-3
    horizon_s: float = 60.0
    _spline: CubicSpline | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the noise grid."""
        if self.noise_step_s <= 0.0 or self.horizon_s <= 0.0:
            raise ValueError("noise_step_s and horizon_s must be positive")

    @classmethod
    def from_preset(cls, name: str, *, seed: int, horizon_s: float = 60.0, disciplined: bool = False, offset_sigma_s: float = 0.0, noise_step_s: float = 1e-3) -> ClockModel:
        """Draw one clock of a named oscillator class (``disciplined`` removes the static frequency offset)."""
        if name not in OSCILLATOR_PRESETS:
            raise KeyError(f"unknown oscillator {name!r}; choose from {sorted(OSCILLATOR_PRESETS)}")
        adev, rwfm, ffo_sigma = OSCILLATOR_PRESETS[name]
        rng = np.random.default_rng(derive_seed(seed, "clock_static", name))
        return cls(
            offset_s=float(rng.normal(0.0, offset_sigma_s)) if offset_sigma_s > 0.0 else 0.0,
            ffo=0.0 if disciplined else float(rng.normal(0.0, ffo_sigma)) if ffo_sigma > 0.0 else 0.0,
            white_fm_adev_1s=adev,
            random_walk_fm=rwfm,
            seed=int(seed),
            horizon_s=horizon_s,
            noise_step_s=noise_step_s,
        )

    def _noise(self) -> CubicSpline | None:
        if self.white_fm_adev_1s <= 0.0 and self.random_walk_fm <= 0.0:
            return None
        if self._spline is None:
            dt = self.noise_step_s
            n = int(np.ceil(self.horizon_s / dt)) + 3
            rng = np.random.default_rng(derive_seed(self.seed, "clock_noise", "x"))
            # White FM: time error is a random walk with sigma_x(tau) = adev * sqrt(tau). Random-walk FM: frequency steps.
            white, walk = rng.standard_normal((2, n))
            y = np.cumsum(walk) * self.random_walk_fm * np.sqrt(dt)
            x = np.cumsum(white) * self.white_fm_adev_1s * np.sqrt(dt) + np.cumsum(y) * dt
            self._spline = CubicSpline(np.arange(n) * dt - dt, x - x[1])  # zero noise at t = 0
        return self._spline

    def error_s(self, t_s: np.ndarray | float) -> np.ndarray:
        """Clock error ``x(t)`` in seconds.

        Noise is zero before ``t = 0`` (light leaving a satellite just before the scene starts) and undefined, hence an
        error, beyond ``horizon_s``. The deterministic terms hold at all times.
        """
        t = np.asarray(t_s, dtype=np.float64)
        x = self.offset_s + self.ffo * t + 0.5 * self.drift_per_s * t * t
        spline = self._noise()
        return x if spline is None else x + spline(self._noise_time(t))

    def _noise_time(self, t: np.ndarray) -> np.ndarray:
        if t.size and t.max() > self.horizon_s + self.noise_step_s:
            raise ValueError(f"clock noise is defined up to horizon_s = {self.horizon_s} s; asked for {t.max()} s")
        return np.maximum(t, 0.0)

    def rate(self, t_s: np.ndarray | float) -> np.ndarray:
        """Instantaneous fractional frequency error ``dx/dt``."""
        t = np.asarray(t_s, dtype=np.float64)
        y = self.ffo + self.drift_per_s * t
        spline = self._noise()
        return y if spline is None else y + np.where(t < 0.0, 0.0, spline(self._noise_time(t), 1))
