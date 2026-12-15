"""Stateful TX hardware fingerprint wrapper preserving conducted power and continuous LO phase."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, derive_seed
from torchsig.transforms import functional as F  # noqa: N812

if TYPE_CHECKING:
    from torchsig.transforms.transmitter_profile import TransmitterProfile

__all__ = ["StatefulTransmitterProfile"]

_MIN_TAPER_LEN = 2


@dataclass
class _TXProfileState:
    cfo_acc: dict[str, float]
    drift_freq_hz: float
    rng_state: dict[str, Any]


class StatefulTransmitterProfile:
    """Wrap :class:`TransmitterProfile` for continuous streaming with calibrated power.

    Key fixes over stateless :meth:`TransmitterProfile.apply_to_iq`:
      1. Enforces ``auto_scale=False`` so conducted Watt power levels are preserved.
      2. Carries continuous LO frequency/phase drift across block boundaries (no reset per block).
      3. Applies TX PA rise/fall ramps only when ``is_burst_start`` / ``is_burst_end`` are True.
    """

    def __init__(
        self,
        profile: TransmitterProfile,
        *,
        sample_rate_hz: float,
        carrier_freq_hz: float = 2.4e9,
        seed: int = 0,
    ) -> None:
        if sample_rate_hz <= 0.0 or carrier_freq_hz <= 0.0:
            raise ValueError("sample_rate_hz and carrier_freq_hz must be positive")
        self.profile = replace(profile, auto_scale=False, phase_noise_degrees=0.0, lo_drift_ppm=0.0)
        self.raw_profile = profile
        self.sample_rate_hz = float(sample_rate_hz)
        self.carrier_freq_hz = float(carrier_freq_hz)
        self.seed = int(seed)

        self._acc = PhaseAccumulator(0.0)
        self._rng = np.random.default_rng(derive_seed(self.seed, "tx_profile", profile.tx_id))
        self._drift_freq_hz = 0.0

    def apply(
        self,
        iq: np.ndarray,
        *,
        is_burst_start: bool = False,
        is_burst_end: bool = False,
    ) -> np.ndarray:
        """Apply calibrated PA/IMD/IQ impairments + continuous LO phase noise and drift."""
        arr = np.asarray(iq, dtype=np.complex64).reshape(-1)
        n = arr.size
        if n == 0:
            return arr.copy()

        work = arr.copy()
        if self.raw_profile.ramp_fraction > 0.0 and n >= 4:  # noqa: PLR2004
            rise_len = min(n // 2, round(n * self.raw_profile.ramp_fraction * (1.0 + self.raw_profile.ramp_asymmetry)))
            fall_len = min(n - rise_len, n // 2, round(n * self.raw_profile.ramp_fraction * (1.0 - self.raw_profile.ramp_asymmetry)))
            if is_burst_start and rise_len >= _MIN_TAPER_LEN:
                rise = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, rise_len + 1) / (rise_len + 1)))).astype(np.float32)
                work[:rise_len] *= rise
            if is_burst_end and fall_len >= _MIN_TAPER_LEN:
                fall = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, fall_len + 1) / (fall_len + 1)))).astype(np.float32)
                work[-fall_len:] *= fall[::-1]

        # Memoryless calibrated PA + IMD + IQ imbalance without auto_scale normalization
        work = F.nonlinear_amplifier(
            work,
            gain=self.raw_profile.pa_gain,
            psat_backoff=self.raw_profile.pa_psat_backoff,
            phi_max=self.raw_profile.pa_phi_max,
            phi_slope=self.raw_profile.pa_phi_slope,
            auto_scale=False,
        )
        if self.raw_profile.imd3_coeff != 0.0:
            work = F.intermodulation_products(work, coeffs=np.array([1.0, 0.0, self.raw_profile.imd3_coeff]))
        work = F.iq_imbalance(
            work,
            amplitude_imbalance=self.raw_profile.iq_amplitude_imbalance_db,
            phase_imbalance=self.raw_profile.iq_phase_imbalance_rad,
            dc_offset_db=self.raw_profile.iq_dc_offset_db,
            dc_offset_phase_rads=self.raw_profile.iq_dc_offset_phase_rad,
            noise_power_db=None,
        ).astype(np.complex128)

        # Continuous phase noise + slow LO random-walk frequency drift
        phase = np.zeros(n, dtype=np.float64)
        if abs(self._drift_freq_hz) > 0.0 or self.raw_profile.lo_drift_ppm > 0.0:
            # Update random-walk drift per block bounded by lo_drift_ppm
            max_df = self.carrier_freq_hz * (self.raw_profile.lo_drift_ppm * 1e-6)
            if self.raw_profile.lo_drift_ppm > 0.0:
                step_sigma = max_df * 0.05
                self._drift_freq_hz = float(np.clip(self._drift_freq_hz + self._rng.normal(0.0, step_sigma), -max_df, max_df))
            phase += self._acc.advance_radians(n, self._drift_freq_hz, self.sample_rate_hz)

        if self.raw_profile.phase_noise_degrees > 0.0:
            pn_rad = self._rng.normal(0.0, math.radians(self.raw_profile.phase_noise_degrees), size=n)
            phase += pn_rad

        work *= np.exp(1j * phase)
        return work.astype(np.complex64).reshape(iq.shape)

    def snapshot(self) -> _TXProfileState:
        """Capture internal phase and RNG state."""
        return _TXProfileState(
            cfo_acc=self._acc.snapshot(),
            drift_freq_hz=self._drift_freq_hz,
            rng_state=self._rng.bit_generator.state,
        )

    def restore(self, state: _TXProfileState) -> None:
        """Restore internal phase and RNG state."""
        self._acc.restore(state.cfo_acc)
        self._drift_freq_hz = float(state.drift_freq_hz)
        self._rng.bit_generator.state = state.rng_state
