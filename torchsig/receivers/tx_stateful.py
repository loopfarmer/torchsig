"""Stateful TX hardware fingerprint wrapper preserving conducted power and continuous LO phase."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.signal import lfilter

from torchsig.sessions.clock import PhaseAccumulator, derive_seed
from torchsig.transforms import functional as F  # noqa: N812

if TYPE_CHECKING:
    from torchsig.transforms.transmitter_profile import TransmitterProfile

__all__ = ["StatefulTransmitterProfile"]

_MIN_TAPER_LEN = 2
_DRIFT_STEP_S = 1e-3
_PLL_BANDWIDTH_HZ = 100e3


@dataclass
class _TXProfileState:
    cfo_acc: dict[str, float]
    drift_freq_hz: float
    rng_state: dict[str, Any]
    drift_rng_state: dict[str, Any]
    phase_noise_rad: float | None
    reference_power: float | None
    samples: int


class StatefulTransmitterProfile:
    """Wrap :class:`TransmitterProfile` for continuous streaming with calibrated power.

    Key fixes over stateless :meth:`TransmitterProfile.apply_to_iq`:
      1. Conducted Watt levels are preserved. PA saturation, the cubic term and LO leakage (here dBc) are set against
         the mean power of the first non-silent block and then stay fixed, as in a device with a fixed drive level.
      2. LO phase, frequency drift and phase noise continue across blocks. Drift walks once per millisecond of signal and
         phase noise has its configured RMS inside a 100 kHz loop bandwidth, so neither depends on the block length.
      3. TX PA rise/fall ramps are applied only when ``is_burst_start`` / ``is_burst_end`` are True.

    Ramp lengths are still a fraction of the block that carries the edge (the profile has no ramp time), and drift does not
    stretch symbol timing. :mod:`torchsig.transforms.hardware_twin` models both.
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
        self._drift_rng = np.random.default_rng(derive_seed(self.seed, "tx_profile_drift", profile.tx_id))
        self._drift_freq_hz = 0.0
        self._phase_noise_rad: float | None = None
        self._reference_power: float | None = None
        self._samples = 0

    def apply(
        self,
        iq: np.ndarray,
        *,
        is_burst_start: bool = False,
        is_burst_end: bool = False,
    ) -> np.ndarray:
        """Apply calibrated IQ/PA/IMD impairments + continuous LO phase noise and drift."""
        arr = np.asarray(iq, dtype=np.complex64).reshape(-1)
        n = arr.size
        if n == 0:
            return arr.copy()
        power = float(np.mean(np.abs(arr) ** 2))
        if not math.isfinite(power):
            raise ValueError("iq must be finite")
        if self._reference_power is None and power > 0.0:
            self._reference_power = power
        reference = self._reference_power
        phase = self._lo_phase(n)
        if reference is None:
            return np.zeros(np.shape(iq), dtype=np.complex64)

        prof = self.raw_profile
        # Unit reference power from here on. The noise-floor argument makes ``dc_offset_db`` a level relative to it.
        work = F.iq_imbalance(
            arr / math.sqrt(reference),
            amplitude_imbalance=prof.iq_amplitude_imbalance_db,
            phase_imbalance=prof.iq_phase_imbalance_rad,
            dc_offset_db=prof.iq_dc_offset_db,
            dc_offset_phase_rads=prof.iq_dc_offset_phase_rad,
            noise_power_db=10.0 * math.log10(n),
        )
        if prof.ramp_fraction > 0.0 and n >= 4:  # noqa: PLR2004
            rise_len = min(n // 2, round(n * prof.ramp_fraction * (1.0 + prof.ramp_asymmetry)))
            fall_len = min(n - rise_len, n // 2, round(n * prof.ramp_fraction * (1.0 - prof.ramp_asymmetry)))
            if is_burst_start and rise_len >= _MIN_TAPER_LEN:
                rise = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, rise_len + 1) / (rise_len + 1)))).astype(np.float32)
                work[:rise_len] *= rise
            if is_burst_end and fall_len >= _MIN_TAPER_LEN:
                fall = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, fall_len + 1) / (fall_len + 1)))).astype(np.float32)
                work[-fall_len:] *= fall[::-1]

        # ``nonlinear_amplifier`` measures saturation from the block mean; undo that so Psat stays with the device.
        block_power = float(np.mean(np.abs(work) ** 2))
        if block_power > 0.0:
            work = F.nonlinear_amplifier(
                work,
                gain=prof.pa_gain,
                psat_backoff=prof.pa_psat_backoff / block_power,
                phi_max=prof.pa_phi_max,
                phi_slope=prof.pa_phi_slope,
                auto_scale=False,
            )
        work = work * (1.0 + prof.imd3_coeff * np.abs(work) ** 2) * np.exp(1j * phase) * math.sqrt(reference)
        return work.astype(np.complex64).reshape(np.shape(iq))

    def _lo_phase(self, n: int) -> np.ndarray:
        """Advance drift and phase noise by ``n`` samples and return the LO phase in radians."""
        phase = np.zeros(n, dtype=np.float64)
        max_df = self.carrier_freq_hz * self.raw_profile.lo_drift_ppm * 1e-6
        if max_df > 0.0:
            step = max(1, round(self.sample_rate_hz * _DRIFT_STEP_S))
            done = 0
            while done < n:
                used = (self._samples + done) % step
                if used == 0:
                    self._drift_freq_hz = float(np.clip(self._drift_freq_hz + self._drift_rng.normal(0.0, 0.05 * max_df), -max_df, max_df))
                take = min(n - done, step - used)
                phase[done : done + take] = self._acc.advance_radians(take, self._drift_freq_hz, self.sample_rate_hz)
                done += take
        self._samples += n

        sigma = math.radians(self.raw_profile.phase_noise_degrees)
        if sigma > 0.0:
            # First-order loop: flat below the loop bandwidth, 1/f^2 above, stationary RMS ``sigma``.
            pole = math.exp(-2.0 * math.pi * _PLL_BANDWIDTH_HZ / self.sample_rate_hz)
            if self._phase_noise_rad is None:
                self._phase_noise_rad = float(self._rng.normal(0.0, sigma))
            drive = self._rng.normal(0.0, sigma * math.sqrt(1.0 - pole * pole), size=n)
            noise, _ = lfilter([1.0], [1.0, -pole], drive, zi=[pole * self._phase_noise_rad])
            self._phase_noise_rad = float(noise[-1])
            phase += noise
        return phase

    def snapshot(self) -> _TXProfileState:
        """Capture internal phase, reference level and RNG state."""
        return _TXProfileState(
            cfo_acc=self._acc.snapshot(),
            drift_freq_hz=self._drift_freq_hz,
            rng_state=self._rng.bit_generator.state,
            drift_rng_state=self._drift_rng.bit_generator.state,
            phase_noise_rad=self._phase_noise_rad,
            reference_power=self._reference_power,
            samples=self._samples,
        )

    def restore(self, state: _TXProfileState) -> None:
        """Restore a :meth:`snapshot`."""
        self._acc.restore(state.cfo_acc)
        self._drift_freq_hz = float(state.drift_freq_hz)
        self._rng.bit_generator.state = state.rng_state
        self._drift_rng.bit_generator.state = state.drift_rng_state
        self._phase_noise_rad = state.phase_noise_rad
        self._reference_power = state.reference_power
        self._samples = state.samples
