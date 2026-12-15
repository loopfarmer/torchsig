"""Experimental frequency-hopping spread-spectrum signal generation.

This module extends the prototype CW-tone FHSS generator with per-hop waveform
modulation (``gfsk``, ``2fsk``, ``4fsk``, ``2msk``, ``bpsk``, ``qpsk``, plus
legacy ``tone``), configurable PRI/dwell/guard timing, explicit frequency
channel plans, partial in-band hop visibility, per-hop metadata, and a
multi-emitter FHSS + interferer occlusion generator.

Import it directly from :mod:`torchsig.signals.builders.fhss`; it remains
intentionally absent from TorchSIG's public signal lists and registries.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.signals.builder import BaseSignalGenerator
from torchsig.signals.builders.constellation import constellation_modulator
from torchsig.signals.builders.fsk import fsk_modulator
from torchsig.signals.signal_types import Signal
from torchsig.utils.dsp import (
    TorchSigComplexDataType,
    frequency_hopping_offsets,
    frequency_shift,
    time_varying_frequency_shift,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "SUPPORTED_HOP_MODULATIONS",
    "FHSSHopMetadata",
    "FrequencyHoppingSignalGenerator",
    "MultiEmitterFHSSGenerator",
    "frequency_hopping_modulator",
]

SUPPORTED_HOP_MODULATIONS: tuple[str, ...] = (
    "tone",
    "gfsk",
    "2fsk",
    "4fsk",
    "2msk",
    "bpsk",
    "qpsk",
)
_MODULATED_DEFAULTS: tuple[str, ...] = ("gfsk", "2fsk", "4fsk", "2msk", "bpsk", "qpsk")
_DEFAULT_EMITTER_COUNT = 2
_MIN_CHANNELS = 2
_MIN_RAMP_LEN = 2


@dataclass(frozen=True)
class FHSSHopMetadata:
    """Time-frequency and modulation metadata for a single FHSS hop."""

    emitter_id: int
    hop_index: int
    start_in_samples: int
    duration_in_samples: int
    center_freq_hz: float
    bandwidth_hz: float
    hop_modulation: str
    in_band: bool
    occluded: bool = False
    pri_in_samples: int | None = None
    channel_index: int | None = None

    def to_signal(self, sample_rate: float, class_name: str | None = None) -> Signal:
        """Convert this hop record into an annotation-only :class:`Signal`."""
        return Signal(
            data=np.empty(0, dtype=TorchSigComplexDataType),
            start_in_samples=int(self.start_in_samples),
            duration_in_samples=int(self.duration_in_samples),
            center_freq=float(self.center_freq_hz),
            bandwidth=float(self.bandwidth_hz),
            sample_rate=float(sample_rate),
            class_name=class_name or f"fhss-{self.hop_modulation}",
            emitter_id=int(self.emitter_id),
            hop_index=int(self.hop_index),
            hop_modulation=self.hop_modulation,
            in_band=bool(self.in_band),
            occluded=bool(self.occluded),
            pri_in_samples=self.pri_in_samples,
            channel_index=self.channel_index,
        )


def _frequency_hopping_tone(
    num_samples: int,
    sample_rate: float,
    frequency_span: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a hopped unit tone and the frequency offsets used."""
    frequency_offsets = frequency_hopping_offsets(
        num_samples,
        frequency_span,
        rng,
    )
    tone = np.ones(num_samples, dtype=TorchSigComplexDataType)
    return time_varying_frequency_shift(tone, frequency_offsets, sample_rate), frequency_offsets


def _extract_legacy_hop_metadata(
    frequency_offsets: np.ndarray,
    emitter_id: int,
) -> list[FHSSHopMetadata]:
    """Build hop metadata segments from a piecewise-constant offset array."""
    if frequency_offsets.size == 0:
        return []
    changes = np.flatnonzero(np.diff(frequency_offsets) != 0.0) + 1
    starts = np.concatenate(([0], changes))
    stops = np.concatenate((changes, [frequency_offsets.size]))
    hops: list[FHSSHopMetadata] = []
    for hop_idx, (s0, s1) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
        hops.append(
            FHSSHopMetadata(
                emitter_id=emitter_id,
                hop_index=hop_idx,
                start_in_samples=int(s0),
                duration_in_samples=int(s1 - s0),
                center_freq_hz=float(frequency_offsets[s0]),
                bandwidth_hz=1.0,
                hop_modulation="tone",
                in_band=True,
                occluded=False,
                pri_in_samples=None,
                channel_index=None,
            )
        )
    return hops


def _synthesize_hop_baseband(
    hop_modulation: str,
    dwell_samples: int,
    hop_bw: float,
    sample_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a unit-RMS complex baseband waveform for one FHSS hop."""
    if hop_modulation == "tone":
        return np.ones(dwell_samples, dtype=TorchSigComplexDataType)
    if hop_modulation == "gfsk":
        iq = fsk_modulator(2, "gfsk", bandwidth=hop_bw, sample_rate=sample_rate, num_samples=dwell_samples, rng=rng)
    elif hop_modulation == "2fsk":
        iq = fsk_modulator(2, "fsk", bandwidth=hop_bw, sample_rate=sample_rate, num_samples=dwell_samples, rng=rng)
    elif hop_modulation == "4fsk":
        iq = fsk_modulator(4, "fsk", bandwidth=hop_bw, sample_rate=sample_rate, num_samples=dwell_samples, rng=rng)
    elif hop_modulation == "2msk":
        iq = fsk_modulator(2, "msk", bandwidth=hop_bw, sample_rate=sample_rate, num_samples=dwell_samples, rng=rng)
    elif hop_modulation in {"bpsk", "qpsk"}:
        iq = constellation_modulator(
            hop_modulation,
            "srrc",
            bandwidth=hop_bw,
            sample_rate=sample_rate,
            num_samples=dwell_samples,
            alpha_rolloff=0.35,
            rng=rng,
        )
    else:
        raise ValueError(f"Unsupported hop_modulation: {hop_modulation!r}; expected one of {SUPPORTED_HOP_MODULATIONS}")

    iq_c = np.asarray(iq, dtype=TorchSigComplexDataType).reshape(-1)
    mean_power = float(np.mean(iq_c.real.astype(np.float64) ** 2 + iq_c.imag.astype(np.float64) ** 2))
    if mean_power > 0.0:
        iq_c = (iq_c / np.sqrt(mean_power)).astype(TorchSigComplexDataType, copy=False)
    return iq_c


def _apply_edge_ramp(iq: np.ndarray, ramp_samples: int) -> np.ndarray:
    if ramp_samples <= 0 or iq.size < _MIN_RAMP_LEN:
        return iq
    r = min(int(ramp_samples), iq.size // 2)
    if r <= 0:
        return iq
    taper = (0.5 * (1.0 - np.cos(np.pi * np.arange(1, r + 1, dtype=np.float32) / (r + 1)))).astype(np.float32)
    out = iq.copy()
    out[:r] *= taper
    out[-r:] *= taper[::-1]
    return out


def _build_channel_plan(
    sample_rate: float,
    bandwidth: float,
    hop_bw: float,
    num_channels: int,
    *,
    allow_out_of_band_hops: bool,
    in_band_fraction: float,
) -> np.ndarray:
    half_sr = 0.5 * sample_rate
    in_band_half = max(0.0, 0.5 * bandwidth - 0.5 * hop_bw)
    if not allow_out_of_band_hops:
        if in_band_half <= 0.0:
            return np.zeros(num_channels, dtype=np.float64)
        return np.linspace(-in_band_half, in_band_half, num_channels, dtype=np.float64)

    n_in = max(1, round(num_channels * in_band_fraction))
    n_out = max(1, num_channels - n_in)
    if n_in + n_out > num_channels:
        n_in = max(1, num_channels - 1)
        n_out = num_channels - n_in

    in_freqs = np.linspace(-in_band_half, in_band_half, n_in, dtype=np.float64) if n_in > 1 else np.array([0.0], dtype=np.float64)
    oob_min = half_sr + 0.5 * hop_bw + 0.02 * sample_rate
    oob_max = oob_min + max(0.15 * sample_rate, hop_bw)
    half_neg = n_out // 2
    half_pos = n_out - half_neg
    neg_oob = -np.linspace(oob_max, oob_min, half_neg, dtype=np.float64) if half_neg > 0 else np.empty(0, dtype=np.float64)
    pos_oob = np.linspace(oob_min, oob_max, half_pos, dtype=np.float64) if half_pos > 0 else np.empty(0, dtype=np.float64)
    return np.sort(np.concatenate([neg_oob, in_freqs, pos_oob]))


def frequency_hopping_modulator(
    num_samples: int,
    sample_rate: float,
    bandwidth: float,
    rng: np.random.Generator | None = None,
    *,
    hop_modulation: str = "tone",
    hop_bandwidth: float | None = None,
    pri_in_samples: int | None = None,
    dwell_in_samples: int | None = None,
    frequency_plan: Sequence[float] | np.ndarray | None = None,
    num_channels: int | None = None,
    allow_out_of_band_hops: bool = False,
    in_band_fraction: float = 0.65,
    ramp_samples: int = 0,
    emitter_id: int = 0,
    return_hop_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[FHSSHopMetadata]]:
    """Generate a frequency-hopping spread-spectrum waveform.

    When called with the original four positional arguments and default keyword
    options, preserves the exact phase-continuous CW-tone behavior. Supplying
    ``hop_modulation``, timing (``pri_in_samples`` / ``dwell_in_samples``),
    or channel plans upgrades generation to modulated bursts, guard intervals,
    partial out-of-band visibility, and per-hop metadata.

    Args:
        num_samples: Number of IQ samples to generate.
        sample_rate: IQ sample rate in Hz.
        bandwidth: Full frequency span in which hop frequencies are selected.
        rng: Random number generator used for reproducible generation.
        hop_modulation: Per-hop modulation in :data:`SUPPORTED_HOP_MODULATIONS`.
        hop_bandwidth: Occupied bandwidth per hop (Hz). Defaults sensibly from
            ``sample_rate`` and ``bandwidth`` when omitted.
        pri_in_samples: Pulse Repetition Interval (start-to-start samples).
        dwell_in_samples: Active dwell duration per hop (<= ``pri_in_samples``).
        frequency_plan: Explicit candidate hop center frequencies (Hz).
        num_channels: Number of uniformly spaced hop channels when generating a plan.
        allow_out_of_band_hops: Permit out-of-band hops that remain silent in
            the receiver IQ window while still recorded with ``in_band=False``.
        in_band_fraction: Expected fraction of in-band hops when
            ``allow_out_of_band_hops=True`` and ``frequency_plan`` is None.
        ramp_samples: Raised-cosine edge taper length applied to each hop burst.
        emitter_id: Emitter index stamped into returned :class:`FHSSHopMetadata`.
        return_hop_metadata: Return ``(waveform, list[FHSSHopMetadata])``.

    Returns:
        Complex IQ samples, or ``(waveform, hop_metadata)`` when
        ``return_hop_metadata=True``.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    if bandwidth > sample_rate:
        raise ValueError("bandwidth must not exceed sample_rate")
    if hop_modulation not in SUPPORTED_HOP_MODULATIONS:
        raise ValueError(f"Unsupported hop_modulation {hop_modulation!r}; expected one of {SUPPORTED_HOP_MODULATIONS}")
    if not 0.0 < in_band_fraction <= 1.0:
        raise ValueError("in_band_fraction must be in (0, 1]")
    if ramp_samples < 0:
        raise ValueError("ramp_samples must be non-negative")
    if pri_in_samples is not None and pri_in_samples < 1:
        raise ValueError("pri_in_samples must be >= 1")
    if dwell_in_samples is not None and dwell_in_samples < 1:
        raise ValueError("dwell_in_samples must be >= 1")
    if pri_in_samples is not None and dwell_in_samples is not None and dwell_in_samples > pri_in_samples:
        raise ValueError("dwell_in_samples must not exceed pri_in_samples")
    if num_channels is not None and num_channels < _MIN_CHANNELS:
        raise ValueError("num_channels must be >= 2")

    if rng is None:
        rng = np.random.default_rng()

    use_legacy_path = (
        hop_modulation == "tone"
        and hop_bandwidth is None
        and pri_in_samples is None
        and dwell_in_samples is None
        and frequency_plan is None
        and num_channels is None
        and not allow_out_of_band_hops
        and ramp_samples == 0
    )
    if use_legacy_path:
        waveform, offsets = _frequency_hopping_tone(num_samples, sample_rate, bandwidth, rng)
        if not return_hop_metadata:
            return waveform
        return waveform, _extract_legacy_hop_metadata(offsets, emitter_id=emitter_id)

    # Resolve per-hop occupied bandwidth (must be <= sample_rate / 2 for modulators)
    if hop_bandwidth is None:
        if hop_modulation == "tone":
            eff_hop_bw = min(bandwidth * 0.1, sample_rate * 0.05)
        else:
            default_n_ch = num_channels if num_channels is not None else 8
            eff_hop_bw = min(bandwidth / max(default_n_ch, 2), 0.2 * sample_rate, 0.45 * sample_rate)
            eff_hop_bw = max(eff_hop_bw, 0.01 * sample_rate)
    else:
        eff_hop_bw = float(hop_bandwidth)
        if eff_hop_bw <= 0.0:
            raise ValueError("hop_bandwidth must be positive")
        if hop_modulation != "tone" and eff_hop_bw > 0.5 * sample_rate:
            raise ValueError("hop_bandwidth must not exceed sample_rate / 2 for modulated hops")
        if eff_hop_bw > sample_rate:
            raise ValueError("hop_bandwidth must not exceed sample_rate")

    # Resolve PRI & dwell timing
    if pri_in_samples is None and dwell_in_samples is None:
        num_hops = int(rng.integers(2, 17))
        pri = max(1, num_samples // num_hops)
        dwell = pri
    elif pri_in_samples is not None and dwell_in_samples is None:
        pri = int(pri_in_samples)
        dwell = pri
    elif pri_in_samples is None and dwell_in_samples is not None:
        dwell = int(dwell_in_samples)
        pri = dwell
    else:
        pri = int(pri_in_samples)  # type: ignore[arg-type]
        dwell = int(dwell_in_samples)  # type: ignore[arg-type]

    # Resolve candidate frequency channel plan
    if frequency_plan is not None:
        plan = np.asarray(list(frequency_plan), dtype=np.float64).reshape(-1)
        if plan.size == 0:
            raise ValueError("frequency_plan must not be empty")
    elif num_channels is not None or allow_out_of_band_hops:
        n_ch = num_channels if num_channels is not None else 8
        plan = _build_channel_plan(
            sample_rate,
            bandwidth,
            eff_hop_bw,
            n_ch,
            allow_out_of_band_hops=allow_out_of_band_hops,
            in_band_fraction=in_band_fraction,
        )
    else:
        in_band_half = max(0.0, 0.5 * bandwidth - 0.5 * eff_hop_bw)
        plan = np.linspace(-in_band_half, in_band_half, 16, dtype=np.float64)

    half_sr = 0.5 * sample_rate
    in_band_mask = (np.abs(plan) + 0.5 * (eff_hop_bw if hop_modulation != "tone" else 0.0)) <= (half_sr + 1e-6)
    if not np.isfinite(plan).all():
        raise ValueError("frequency_plan must contain finite frequencies")
    if not allow_out_of_band_hops and not in_band_mask.all():
        raise ValueError("frequency_plan exceeds the receiver band. Set allow_out_of_band_hops=True to permit silent hops.")
    in_band_indices = np.flatnonzero(in_band_mask)
    oob_indices = np.flatnonzero(~in_band_mask)

    output = np.zeros(num_samples, dtype=TorchSigComplexDataType)
    hops: list[FHSSHopMetadata] = []
    hop_idx = 0
    start = 0

    while start < num_samples:
        dur = min(dwell, num_samples - start)
        if allow_out_of_band_hops and in_band_indices.size > 0 and oob_indices.size > 0 and frequency_plan is None:
            choose_in_band = bool(rng.random() < in_band_fraction)
            pool = in_band_indices if choose_in_band else oob_indices
            ch_idx = int(pool[int(rng.integers(0, pool.size))])
        else:
            ch_idx = int(rng.integers(0, plan.size))

        fc = float(plan[ch_idx])
        is_in_band = bool(in_band_mask[ch_idx])
        reported_bw = 1.0 if hop_modulation == "tone" else float(eff_hop_bw)

        if is_in_band:
            hop_bb = _synthesize_hop_baseband(hop_modulation, dur, eff_hop_bw, sample_rate, rng)
            hop_bb = _apply_edge_ramp(hop_bb, ramp_samples)
            hop_rf = frequency_shift(hop_bb, fc, sample_rate).astype(TorchSigComplexDataType, copy=False)
            output[start : start + dur] += hop_rf

        hops.append(
            FHSSHopMetadata(
                emitter_id=int(emitter_id),
                hop_index=hop_idx,
                start_in_samples=int(start),
                duration_in_samples=int(dur),
                center_freq_hz=fc,
                bandwidth_hz=reported_bw,
                hop_modulation=hop_modulation,
                in_band=is_in_band,
                occluded=False,
                pri_in_samples=pri,
                channel_index=ch_idx,
            )
        )
        hop_idx += 1
        start += pri

    if not return_hop_metadata:
        return output
    return output, hops


def _optional_meta(obj: Any, name: str, *, default: Any = None) -> Any:
    try:
        return obj[name]
    except (AttributeError, KeyError):
        return default


def _boxes_overlap(
    s0_a: int,
    dur_a: int,
    fc_a: float,
    bw_a: float,
    s0_b: int,
    dur_b: int,
    fc_b: float,
    bw_b: float,
) -> bool:
    s1_a = s0_a + dur_a
    s1_b = s0_b + dur_b
    if min(s1_a, s1_b) <= max(s0_a, s0_b):
        return False
    f0_a, f1_a = fc_a - 0.5 * bw_a, fc_a + 0.5 * bw_a
    f0_b, f1_b = fc_b - 0.5 * bw_b, fc_b + 0.5 * bw_b
    return min(f1_a, f1_b) > max(f0_a, f0_b)


class FrequencyHoppingSignalGenerator(BaseSignalGenerator):
    """Generate an experimental FHSS signal with configurable per-hop modulation and timing.

    Warning:
        This generator is an in-progress prototype. It is intentionally absent
        from TorchSIG's signal lists, generator registries, and configuration
        choices, and its API may change before public graduation.
    """

    def __init__(self, **kwargs: dict[str, Any]) -> None:
        """Initialize the generator using standard dataset metadata plus optional FHSS settings."""
        super().__init__(**kwargs)
        self.required_metadata_fields = [
            "sample_rate",
            "bandwidth_min",
            "bandwidth_max",
            "signal_duration_in_samples_min",
            "signal_duration_in_samples_max",
        ]
        self.set_default_class_name("fhss")

    def generate(self) -> Signal:
        """Generate an FHSS waveform (legacy tone or modulated hops based on metadata)."""
        num_samples = int(
            self.random_generator.integers(
                self["signal_duration_in_samples_min"],
                self["signal_duration_in_samples_max"] + 1,
            )
        )
        bandwidth = float(
            self.random_generator.uniform(
                self["bandwidth_min"],
                self["bandwidth_max"],
            )
        )
        sample_rate = float(self["sample_rate"])

        hop_modulation = _optional_meta(self, "hop_modulation", default="tone")
        hop_bandwidth = _optional_meta(self, "hop_bandwidth", default=None)
        pri_in_samples = _optional_meta(self, "pri_in_samples", default=None)
        dwell_in_samples = _optional_meta(self, "dwell_in_samples", default=None)
        frequency_plan = _optional_meta(self, "frequency_plan", default=None)
        num_channels = _optional_meta(self, "num_channels", default=None)
        allow_out_of_band_hops = bool(_optional_meta(self, "allow_out_of_band_hops", default=False))
        in_band_fraction = float(_optional_meta(self, "in_band_fraction", default=0.65))
        ramp_samples = int(_optional_meta(self, "ramp_samples", default=0))
        emit_hop_components = bool(_optional_meta(self, "emit_hop_components", default=False))

        uses_extended_options = any(
            (
                hop_modulation != "tone",
                hop_bandwidth is not None,
                pri_in_samples is not None,
                dwell_in_samples is not None,
                frequency_plan is not None,
                num_channels is not None,
                allow_out_of_band_hops,
                ramp_samples != 0,
                emit_hop_components,
            )
        )
        if not uses_extended_options:
            data, frequency_offsets = _frequency_hopping_tone(
                num_samples,
                sample_rate,
                bandwidth,
                self.random_generator,
            )
            lower_offset = float(np.min(frequency_offsets))
            upper_offset = float(np.max(frequency_offsets))
            return Signal(
                data=data,
                center_freq=(lower_offset + upper_offset) / 2,
                bandwidth=upper_offset - lower_offset,
            )

        data, hop_metadata = frequency_hopping_modulator(
            num_samples,
            sample_rate,
            bandwidth,
            self.random_generator,
            hop_modulation=str(hop_modulation),
            hop_bandwidth=hop_bandwidth,
            pri_in_samples=pri_in_samples,
            dwell_in_samples=dwell_in_samples,
            frequency_plan=frequency_plan,
            num_channels=num_channels,
            allow_out_of_band_hops=allow_out_of_band_hops,
            in_band_fraction=in_band_fraction,
            ramp_samples=ramp_samples,
            return_hop_metadata=True,
        )
        in_band_hops = [h for h in hop_metadata if h.in_band]
        if in_band_hops:
            lower_edge = min(h.center_freq_hz - 0.5 * h.bandwidth_hz for h in in_band_hops)
            upper_edge = max(h.center_freq_hz + 0.5 * h.bandwidth_hz for h in in_band_hops)
        else:
            lower_edge, upper_edge = -0.5 * bandwidth, 0.5 * bandwidth
        components = [h.to_signal(sample_rate) for h in in_band_hops] if emit_hop_components else []
        return Signal(
            data=data,
            component_signals=components,
            center_freq=0.5 * (lower_edge + upper_edge),
            bandwidth=max(1.0, upper_edge - lower_edge),
            hop_modulation=str(hop_modulation),
            pri_in_samples=pri_in_samples,
            dwell_in_samples=dwell_in_samples,
            hop_metadata=hop_metadata,
        )


class MultiEmitterFHSSGenerator(BaseSignalGenerator):
    """Generate multi-emitter FHSS scenes with optional occluding interferers."""

    def __init__(self, **kwargs: dict[str, Any]) -> None:
        """Initialize a multi-emitter FHSS generator."""
        super().__init__(**kwargs)
        self.required_metadata_fields = [
            "sample_rate",
            "signal_duration_in_samples_min",
            "signal_duration_in_samples_max",
        ]
        self.set_default_class_name("fhss-multi")

    def _build_default_emitters(self, num_emitters: int, num_samples: int, sample_rate: float) -> list[dict[str, Any]]:
        emitters: list[dict[str, Any]] = []
        base_pri = max(48, min(num_samples // 4, 240))
        for idx in range(num_emitters):
            pri = base_pri + idx * max(24, base_pri // 3)
            dwell = max(24, round(0.65 * pri))
            mod = str(_MODULATED_DEFAULTS[idx % len(_MODULATED_DEFAULTS)])
            hop_bw = float(min(0.12 * sample_rate, 0.45 * sample_rate))
            emitters.append(
                {
                    "emitter_id": idx,
                    "hop_modulation": mod,
                    "hop_bandwidth": hop_bw,
                    "pri_in_samples": pri,
                    "dwell_in_samples": dwell,
                    "num_channels": 8,
                    "bandwidth": float(0.8 * sample_rate),
                    "amplitude": float(self.random_generator.uniform(0.7, 1.3)),
                    "start_offset_samples": int(self.random_generator.integers(0, max(1, pri // 2))),
                }
            )
        return emitters

    def _generate_interferers(
        self,
        output: np.ndarray,
        num_samples: int,
        sample_rate: float,
    ) -> list[dict[str, Any]]:
        count = int(_optional_meta(self, "interferer_count", default=0))
        if count <= 0:
            return []

        interf_bw_min = float(_optional_meta(self, "interferer_bandwidth_min", default=0.08 * sample_rate))
        interf_bw_max = float(_optional_meta(self, "interferer_bandwidth_max", default=0.20 * sample_rate))
        interf_amp = float(_optional_meta(self, "interferer_amplitude", default=1.2))
        explicit_boxes = _optional_meta(self, "interferers", default=None)

        boxes: list[dict[str, Any]] = []
        for idx in range(count):
            if explicit_boxes is not None and idx < len(explicit_boxes):
                spec = explicit_boxes[idx]
                s0 = int(spec.get("start_in_samples", 0))
                dur = int(spec.get("duration_in_samples", num_samples - s0))
                bw = float(spec.get("bandwidth_hz", 0.5 * (interf_bw_min + interf_bw_max)))
                fc = float(spec.get("center_freq_hz", 0.0))
                amp = float(spec.get("amplitude", interf_amp))
            else:
                dur = int(self.random_generator.integers(max(32, num_samples // 4), num_samples + 1))
                s0 = int(self.random_generator.integers(0, max(1, num_samples - dur + 1)))
                bw = float(self.random_generator.uniform(interf_bw_min, max(interf_bw_min, interf_bw_max)))
                max_fc = max(0.0, 0.45 * sample_rate - 0.5 * bw)
                fc = float(self.random_generator.uniform(-max_fc, max_fc))
                amp = interf_amp

            dur = min(dur, num_samples - s0)
            if dur <= 0:
                continue
            iq_bb = constellation_modulator(
                "qpsk",
                "srrc",
                bandwidth=min(bw, 0.49 * sample_rate),
                sample_rate=sample_rate,
                num_samples=dur,
                alpha_rolloff=0.35,
                rng=self.random_generator,
            )
            mean_p = float(np.mean(np.abs(iq_bb) ** 2))
            if mean_p > 0.0:
                iq_bb = iq_bb / np.sqrt(mean_p)
            iq_rf = (amp * frequency_shift(iq_bb, fc, sample_rate)).astype(TorchSigComplexDataType, copy=False)
            output[s0 : s0 + dur] += iq_rf
            boxes.append(
                {
                    "start_in_samples": int(s0),
                    "duration_in_samples": int(dur),
                    "center_freq_hz": float(fc),
                    "bandwidth_hz": float(bw),
                    "amplitude": float(amp),
                }
            )
        return boxes

    def generate(self) -> Signal:
        """Synthesize a composite multi-emitter FHSS scene with occlusion annotations."""
        sample_rate = float(self["sample_rate"])
        num_samples = int(
            self.random_generator.integers(
                self["signal_duration_in_samples_min"],
                self["signal_duration_in_samples_max"] + 1,
            )
        )
        emitters_cfg = _optional_meta(self, "emitters", default=None)
        if emitters_cfg is None:
            num_emitters = int(_optional_meta(self, "num_emitters", default=_DEFAULT_EMITTER_COUNT))
            emitter_specs = self._build_default_emitters(num_emitters, num_samples, sample_rate)
        else:
            emitter_specs = [dict(spec) for spec in emitters_cfg]

        output = np.zeros(num_samples, dtype=TorchSigComplexDataType)
        all_hops: list[FHSSHopMetadata] = []
        emitter_summaries: list[dict[str, Any]] = []

        for idx, spec in enumerate(emitter_specs):
            em_id = int(spec.get("emitter_id", idx))
            offset = int(spec.get("start_offset_samples", 0))
            active_len = num_samples - offset
            if active_len <= 0:
                continue
            em_bw = float(spec.get("bandwidth", _optional_meta(self, "bandwidth_max", default=0.8 * sample_rate)))
            em_mod = str(spec.get("hop_modulation", _MODULATED_DEFAULTS[idx % len(_MODULATED_DEFAULTS)]))
            em_iq, em_hops = frequency_hopping_modulator(
                active_len,
                sample_rate,
                min(em_bw, sample_rate),
                self.random_generator,
                hop_modulation=em_mod,
                hop_bandwidth=spec.get("hop_bandwidth"),
                pri_in_samples=spec.get("pri_in_samples"),
                dwell_in_samples=spec.get("dwell_in_samples"),
                frequency_plan=spec.get("frequency_plan"),
                num_channels=spec.get("num_channels"),
                allow_out_of_band_hops=bool(spec.get("allow_out_of_band_hops", False)),
                in_band_fraction=float(spec.get("in_band_fraction", 0.65)),
                ramp_samples=int(spec.get("ramp_samples", 0)),
                emitter_id=em_id,
                return_hop_metadata=True,
            )
            amp = float(spec.get("amplitude", 1.0))
            output[offset : offset + active_len] += (amp * em_iq).astype(TorchSigComplexDataType, copy=False)
            shifted_hops = [replace(h, start_in_samples=h.start_in_samples + offset) for h in em_hops]
            all_hops.extend(shifted_hops)
            emitter_summaries.append(dict(spec, emitter_id=em_id, start_offset_samples=offset))

        interferer_boxes = self._generate_interferers(output, num_samples, sample_rate)

        # Compute time-frequency occlusion flags across interferers and co-channel emitters
        in_band_hops = [h for h in all_hops if h.in_band]
        annotated_hops: list[FHSSHopMetadata] = []
        for hop in all_hops:
            if not hop.in_band:
                annotated_hops.append(hop)
                continue
            hit_interf = any(
                _boxes_overlap(
                    hop.start_in_samples,
                    hop.duration_in_samples,
                    hop.center_freq_hz,
                    hop.bandwidth_hz,
                    box["start_in_samples"],
                    box["duration_in_samples"],
                    box["center_freq_hz"],
                    box["bandwidth_hz"],
                )
                for box in interferer_boxes
            )
            hit_other_emitter = any(
                other.emitter_id != hop.emitter_id
                and _boxes_overlap(
                    hop.start_in_samples,
                    hop.duration_in_samples,
                    hop.center_freq_hz,
                    hop.bandwidth_hz,
                    other.start_in_samples,
                    other.duration_in_samples,
                    other.center_freq_hz,
                    other.bandwidth_hz,
                )
                for other in in_band_hops
            )
            annotated_hops.append(replace(hop, occluded=hit_interf or hit_other_emitter))

        emit_hop_components = bool(_optional_meta(self, "emit_hop_components", default=True))
        components = [h.to_signal(sample_rate) for h in annotated_hops if h.in_band] if emit_hop_components else []

        snr_db = _optional_meta(self, "snr_db", default=None)
        if snr_db is not None:
            sig_power = float(np.mean(output.real.astype(np.float64) ** 2 + output.imag.astype(np.float64) ** 2))
            if sig_power > 0.0:
                noise_std = np.sqrt(sig_power / (2.0 * (10.0 ** (float(snr_db) / 10.0))))
                noise = noise_std * (self.random_generator.standard_normal(num_samples) + 1j * self.random_generator.standard_normal(num_samples))
                output = (output + noise).astype(TorchSigComplexDataType, copy=False)

        return Signal(
            data=output,
            component_signals=components,
            center_freq=0.0,
            bandwidth=sample_rate,
            hop_metadata=annotated_hops,
            emitter_configs=emitter_summaries,
            interferer_boxes=interferer_boxes,
        )
