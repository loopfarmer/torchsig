"""Persistent RF transmitter hardware profiles for emitter fingerprint and coherent OTA simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

import torchsig.transforms.functional as F  # noqa: N812 - conventional functional API alias
from torchsig.transforms.transforms import SignalTransform
from torchsig.utils.dsp import TorchSigComplexDataType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.signals.signal_types import Signal

__all__ = ["TransmitterProfile", "TransmitterProfilePool", "TransmitterProfileTransform"]

SeverityLevel = Literal["mild", "moderate", "strong"]
AssignmentMode = Literal["random", "round_robin", "by_class"]

_MIN_RAMP_SIGNAL_LEN = 4
_MIN_TAPER_LEN = 2

_SEVERITY_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "mild": {
        "pa_psat_backoff": (4.0, 10.0),
        "pa_phi_max": (0.02, 0.10),
        "iq_amp": (-0.3, 0.3),
        "iq_phase": (-0.03, 0.03),
        "dc_db": (-55.0, -35.0),
        "phase_noise": (0.05, 0.4),
        "lo_drift": (0.05, 0.5),
        "ramp_asymmetry": (-0.2, 0.2),
        "imd3": (0.0, 0.04),
    },
    "moderate": {
        "pa_psat_backoff": (2.0, 6.0),
        "pa_phi_max": (0.05, 0.25),
        "iq_amp": (-1.0, 1.0),
        "iq_phase": (-0.10, 0.10),
        "dc_db": (-45.0, -25.0),
        "phase_noise": (0.2, 1.2),
        "lo_drift": (0.2, 2.0),
        "ramp_asymmetry": (-0.35, 0.35),
        "imd3": (0.02, 0.10),
    },
    "strong": {
        "pa_psat_backoff": (1.2, 3.0),
        "pa_phi_max": (0.15, 0.45),
        "iq_amp": (-2.5, 2.5),
        "iq_phase": (-0.22, 0.22),
        "dc_db": (-35.0, -18.0),
        "phase_noise": (0.6, 2.5),
        "lo_drift": (0.8, 5.0),
        "ramp_asymmetry": (-0.45, 0.45),
        "imd3": (0.06, 0.20),
    },
}


@dataclass(frozen=True)
class TransmitterProfile:
    """Persistent RF hardware fingerprint parameters bound to a transmitter ID.

    Encapsulates coupled TX impairments (burst turn-on/off ramp asymmetry,
    AM/AM + AM/PM PA nonlinearity, third-order IMD, I/Q gain/phase/DC
    imbalance, LO phase noise, and LO frequency drift) so multiple bursts or
    carrier retunes from the same device share consistent hardware signatures.

    This is a light block transform without a sample rate, so several terms are not physical in absolute units:

    * phase noise is white from sample to sample (a synthesiser's falls with offset frequency);
    * ``lo_drift_ppm`` is the per-sample step of a random phase walk in ppm of the *sample* rate, not of a carrier, and
      it does not stretch symbol timing;
    * ramps last a fraction of whatever block is passed, PA saturation and output level follow the block mean, and the
      DC offset is set against the block's noise floor;
    * the PA has no memory and the IQ imbalance is the same at every frequency.

    Use :class:`torchsig.transforms.hardware_twin.HardwareTwin` when these matter.
    """

    tx_id: str
    pa_gain: float = 1.0
    pa_psat_backoff: float = 4.0
    pa_phi_max: float = 0.15
    pa_phi_slope: float = 0.05
    iq_amplitude_imbalance_db: float = 0.0
    iq_phase_imbalance_rad: float = 0.0
    iq_dc_offset_db: float = -40.0
    iq_dc_offset_phase_rad: float = 0.0
    phase_noise_degrees: float = 0.5
    lo_drift_ppm: float = 0.5
    ramp_asymmetry: float = 0.0
    ramp_fraction: float = 0.02
    imd3_coeff: float = 0.0
    auto_scale: bool = True

    def __post_init__(self) -> None:
        """Validate physical parameter ranges."""
        if not isinstance(self.tx_id, str) or not self.tx_id.strip():
            raise ValueError("tx_id must be a non-empty string")
        numeric_fields = (
            self.pa_gain,
            self.pa_psat_backoff,
            self.pa_phi_max,
            self.pa_phi_slope,
            self.iq_amplitude_imbalance_db,
            self.iq_phase_imbalance_rad,
            self.iq_dc_offset_db,
            self.iq_dc_offset_phase_rad,
            self.phase_noise_degrees,
            self.lo_drift_ppm,
            self.ramp_asymmetry,
            self.ramp_fraction,
            self.imd3_coeff,
        )
        if not all(np.isfinite(float(val)) for val in numeric_fields):
            raise ValueError("TransmitterProfile numeric parameters must be finite")
        if self.pa_gain <= 0.0:
            raise ValueError("pa_gain must be positive")
        if self.pa_psat_backoff <= 0.0:
            raise ValueError("pa_psat_backoff must be positive")
        if self.phase_noise_degrees < 0.0:
            raise ValueError("phase_noise_degrees must be non-negative")
        if self.lo_drift_ppm < 0.0:
            raise ValueError("lo_drift_ppm must be non-negative")
        if not -0.5 <= self.ramp_asymmetry <= 0.5:  # noqa: PLR2004
            raise ValueError("ramp_asymmetry must be in [-0.5, 0.5]")
        if not 0.0 <= self.ramp_fraction <= 0.25:  # noqa: PLR2004
            raise ValueError("ramp_fraction must be in [0.0, 0.25]")

    @classmethod
    def sample(
        cls,
        tx_id: str,
        rng: np.random.Generator | None = None,
        *,
        severity: SeverityLevel = "moderate",
    ) -> TransmitterProfile:
        """Sample a distinct hardware profile from severity-calibrated ranges."""
        if severity not in _SEVERITY_RANGES:
            raise ValueError(f"Unsupported severity {severity!r}; expected one of {tuple(_SEVERITY_RANGES)}")
        if rng is None:
            rng = np.random.default_rng()
        bounds = _SEVERITY_RANGES[severity]
        return cls(
            tx_id=tx_id,
            pa_gain=float(rng.uniform(0.9, 1.1)),
            pa_psat_backoff=float(rng.uniform(*bounds["pa_psat_backoff"])),
            pa_phi_max=float(rng.uniform(*bounds["pa_phi_max"])),
            pa_phi_slope=float(rng.uniform(0.02, 0.08)),
            iq_amplitude_imbalance_db=float(rng.uniform(*bounds["iq_amp"])),
            iq_phase_imbalance_rad=float(rng.uniform(*bounds["iq_phase"])),
            iq_dc_offset_db=float(rng.uniform(*bounds["dc_db"])),
            iq_dc_offset_phase_rad=float(rng.uniform(-np.pi, np.pi)),
            phase_noise_degrees=float(rng.uniform(*bounds["phase_noise"])),
            lo_drift_ppm=float(rng.uniform(*bounds["lo_drift"])),
            ramp_asymmetry=float(rng.uniform(*bounds["ramp_asymmetry"])),
            ramp_fraction=float(rng.uniform(0.01, 0.04)),
            imd3_coeff=float(rng.uniform(*bounds["imd3"])),
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize hardware profile parameters into a JSON/YAML-safe dictionary."""
        return asdict(self)

    def apply_to_iq(
        self,
        data: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
        noise_power_db: float | None = None,
    ) -> np.ndarray:
        """Apply the chain in physical order: IQ modulator, power ramp, PA, then LO phase (which commutes with the PA)."""
        arr = np.asarray(data, dtype=TorchSigComplexDataType)
        if arr.size == 0:
            return arr
        if rng is None:
            rng = np.random.default_rng()

        iq = arr.reshape(-1).copy()
        n = iq.size

        iq = F.iq_imbalance(
            iq,
            amplitude_imbalance=self.iq_amplitude_imbalance_db,
            phase_imbalance=self.iq_phase_imbalance_rad,
            dc_offset_db=self.iq_dc_offset_db,
            dc_offset_phase_rads=self.iq_dc_offset_phase_rad,
            noise_power_db=noise_power_db,
        )

        if self.ramp_fraction > 0.0 and n >= _MIN_RAMP_SIGNAL_LEN:
            rise_len = min(n // 2, round(n * self.ramp_fraction * (1.0 + self.ramp_asymmetry)))
            fall_len = min(n - rise_len, n // 2, round(n * self.ramp_fraction * (1.0 - self.ramp_asymmetry)))
            if rise_len >= _MIN_TAPER_LEN:
                rise = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, rise_len + 1) / (rise_len + 1)))).astype(np.float32)
                iq[:rise_len] *= rise
            if fall_len >= _MIN_TAPER_LEN:
                fall = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, fall_len + 1) / (fall_len + 1)))).astype(np.float32)
                iq[-fall_len:] *= fall[::-1]

        iq = F.nonlinear_amplifier(
            iq,
            gain=self.pa_gain,
            psat_backoff=self.pa_psat_backoff,
            phi_max=self.pa_phi_max,
            phi_slope=self.pa_phi_slope,
            auto_scale=self.auto_scale,
        )
        if self.imd3_coeff != 0.0:
            iq = F.intermodulation_products(iq, coeffs=np.array([1.0, 0.0, self.imd3_coeff]))

        if self.phase_noise_degrees > 0.0:
            iq = F.carrier_phase_noise(iq, phase_noise_degrees=self.phase_noise_degrees, rng=rng)
        if self.lo_drift_ppm > 0.0:
            iq = F.carrier_frequency_drift(iq, drift_ppm=self.lo_drift_ppm, rng=rng)

        return iq.astype(TorchSigComplexDataType, copy=False).reshape(arr.shape)


def _extract_noise_power_db(signal: Signal) -> float | None:
    try:
        val = float(signal["noise_power_db"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


class TransmitterProfileTransform(SignalTransform):
    """Apply a single fixed :class:`TransmitterProfile` and stamp ``tx_id`` metadata."""

    def __init__(
        self,
        profile: TransmitterProfile,
        *,
        tx_index: int | None = None,
        record_profile_metadata: bool = True,
        **kwargs: Any,
    ) -> None:
        if not isinstance(profile, TransmitterProfile):
            raise TypeError(f"profile must be a TransmitterProfile, got {type(profile).__name__}")
        super().__init__(data_dtype=TorchSigComplexDataType, **kwargs)
        self.profile = profile
        self.tx_index = tx_index
        self.record_profile_metadata = bool(record_profile_metadata)

    def __apply__(self, signal: Signal) -> Signal:
        """Apply the configured hardware profile and attach emitter identity metadata."""
        signal.data = self.profile.apply_to_iq(
            signal.data,
            rng=self.random_generator,
            noise_power_db=_extract_noise_power_db(signal),
        )
        signal["tx_id"] = self.profile.tx_id
        if self.tx_index is not None:
            signal["tx_index"] = int(self.tx_index)
        if self.record_profile_metadata:
            signal["tx_profile"] = self.profile.to_metadata_dict()
        return signal


class TransmitterProfilePool(SignalTransform):
    """Apply a persistent pool of TX hardware profiles and label ``tx_id`` / ``tx_index``.

    Supports ``assignment`` modes ``"random"``, ``"round_robin"``, and
    ``"by_class"``, plus optional pinning via :meth:`set_active_tx`.
    """

    def __init__(
        self,
        profiles: Sequence[TransmitterProfile],
        *,
        assignment: AssignmentMode = "random",
        active_tx_id: str | None = None,
        record_profile_metadata: bool = True,
        **kwargs: Any,
    ) -> None:
        profile_list = list(profiles)
        if not profile_list:
            raise ValueError("profiles must not be empty")
        if any(not isinstance(p, TransmitterProfile) for p in profile_list):
            raise TypeError("all elements in profiles must be TransmitterProfile instances")
        tx_ids = [p.tx_id for p in profile_list]
        if len(set(tx_ids)) != len(tx_ids):
            raise ValueError("profiles must have unique tx_id values")
        if assignment not in {"random", "round_robin", "by_class"}:
            raise ValueError(f"Unsupported assignment mode {assignment!r}")

        super().__init__(data_dtype=TorchSigComplexDataType, **kwargs)
        self.profiles = profile_list
        self._id_to_index = {p.tx_id: idx for idx, p in enumerate(profile_list)}
        self.assignment = assignment
        self.active_tx_id: str | None = None
        self.set_active_tx(active_tx_id)
        self.record_profile_metadata = bool(record_profile_metadata)
        self._cursor = 0

    @classmethod
    def from_count(
        cls,
        num_transmitters: int,
        *,
        prefix: str = "tx",
        severity: SeverityLevel = "moderate",
        seed: int | None = None,
        assignment: AssignmentMode = "random",
        record_profile_metadata: bool = True,
        **kwargs: Any,
    ) -> TransmitterProfilePool:
        """Create a deterministic pool of ``num_transmitters`` sampled hardware profiles."""
        if isinstance(num_transmitters, bool) or not isinstance(num_transmitters, int) or num_transmitters < 1:
            raise ValueError("num_transmitters must be an integer >= 1")
        pool_rng = np.random.default_rng(seed)
        profiles = [
            TransmitterProfile.sample(f"{prefix}-{idx:03d}", rng=pool_rng, severity=severity)
            for idx in range(num_transmitters)
        ]
        return cls(
            profiles,
            assignment=assignment,
            record_profile_metadata=record_profile_metadata,
            seed=seed,
            **kwargs,
        )

    def seed(self, seed: int) -> None:
        """Restart the assignment sequence and impairment RNG together."""
        super().seed(seed)
        self._cursor = 0

    def set_active_tx(self, tx_id: str | None) -> None:
        """Pin (or unpin when ``None``) a specific transmitter ID across subsequent bursts."""
        if tx_id is not None and tx_id not in self._id_to_index:
            raise KeyError(f"Unknown tx_id {tx_id!r}; available: {list(self._id_to_index)}")
        self.active_tx_id = tx_id

    def _select_index(self, signal: Signal) -> int:
        if self.active_tx_id is not None:
            return self._id_to_index[self.active_tx_id]
        if self.assignment == "round_robin":
            idx = self._cursor % len(self.profiles)
            self._cursor += 1
            return idx
        if self.assignment == "by_class":
            try:
                key = str(signal["class_name"])
            except (AttributeError, KeyError):
                key = ""
            total = sum((pos + 1) * ord(ch) for pos, ch in enumerate(key))
            return total % len(self.profiles)
        return int(self.random_generator.integers(0, len(self.profiles)))

    def __apply__(self, signal: Signal) -> Signal:
        """Select a transmitter profile, apply its hardware impairments, and record emitter fingerprint labels."""
        idx = self._select_index(signal)
        profile = self.profiles[idx]
        signal.data = profile.apply_to_iq(
            signal.data,
            rng=self.random_generator,
            noise_power_db=_extract_noise_power_db(signal),
        )
        signal["tx_id"] = profile.tx_id
        signal["tx_index"] = int(idx)
        if self.record_profile_metadata:
            signal["tx_profile"] = profile.to_metadata_dict()
        return signal
