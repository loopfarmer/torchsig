"""Stateful continuous AM Broadcast (DSB/DSB-SC) and SSB (USB/LSB) transmitters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import signal as sp_signal

from torchsig.sessions.resampler import StatefulFIRFilter, StatefulIIRFilter, StatefulRationalResampler
from torchsig.sessions.schemas import EventRecord

if TYPE_CHECKING:
    from torchsig.content.sources import AudioSourceProtocol
    from torchsig.sessions.clock import SessionClock

__all__ = [
    "AMBroadcastConfig",
    "AMBroadcastEmitter",
    "AMBroadcastMode",
]

AMBroadcastMode = Literal["dsb", "dsb-sc", "usb", "lsb"]
_VALID_AM_MODES = {"dsb", "dsb-sc", "usb", "lsb"}


def _design_causal_hilbert_pair(num_taps: int = 63, kaiser_beta: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Build matched-delay real FIR + Type-III causal Hilbert FIR pair."""
    if num_taps < 5 or num_taps % 2 == 0:  # noqa: PLR2004
        raise ValueError("num_taps must be odd and >= 5")
    half = num_taps // 2
    h_real = np.zeros(num_taps, dtype=np.float64)
    h_real[half] = 1.0

    m = np.arange(num_taps, dtype=np.float64) - float(half)
    win = np.kaiser(num_taps, float(kaiser_beta))
    h_hilb = np.zeros(num_taps, dtype=np.float64)
    odd = (np.abs(m) % 2.0) == 1.0
    h_hilb[odd] = (2.0 / (math.pi * m[odd])) * win[odd]
    # Normalize gain at normalized mid-band frequency w = pi/2 where ideal |H(jw)| = 1
    mid_resp = abs(np.sum(h_hilb * np.exp(-1j * (math.pi * 0.5) * np.arange(num_taps, dtype=np.float64))))
    if mid_resp > 0.0:
        h_hilb /= mid_resp
    return h_real, h_hilb


@dataclass(frozen=True)
class AMBroadcastConfig:
    """Configuration for a continuous AM broadcast (DSB/DSB-SC/USB/LSB) station."""

    emitter_id: str
    mode: AMBroadcastMode = "dsb"
    center_freq_hz: float = 1_000_000.0
    native_sample_rate_hz: float = 48_000.0
    audio_low_hz: float = 300.0
    audio_high_hz: float = 2700.0
    modulation_index: float = 0.65
    allow_overmodulation: bool = False
    ref_peak: float = 1.0
    carrier_amplitude: float = 1.0
    hilbert_taps: int | None = None
    audio_compressor: bool = False
    nrsc_mask: bool = False

    def __post_init__(self) -> None:
        """Validate AM/SSB broadcast parameters."""
        if not self.emitter_id or not self.emitter_id.strip():
            raise ValueError("emitter_id must be non-empty")
        if self.mode not in _VALID_AM_MODES:
            raise ValueError(f"Unsupported AM mode {self.mode!r}; expected one of {sorted(_VALID_AM_MODES)}")
        if self.native_sample_rate_hz <= 0.0:
            raise ValueError("native_sample_rate_hz must be positive")
        if self.modulation_index <= 0.0:
            raise ValueError("modulation_index must be positive")
        if self.mode == "dsb" and self.modulation_index > 1.0 and not self.allow_overmodulation:
            raise ValueError(
                f"DSB modulation_index={self.modulation_index} > 1.0 causes envelope inversion unless allow_overmodulation=True"
            )
        if self.ref_peak <= 0.0 or self.carrier_amplitude <= 0.0:
            raise ValueError("ref_peak and carrier_amplitude must be positive")


class AMBroadcastEmitter:
    """Continuous-stateful AM DSB, DSB-SC, USB, and LSB emitter implementing ``StatefulEmitter``."""

    def __init__(self, config: AMBroadcastConfig, audio_source: AudioSourceProtocol) -> None:
        self.config = config
        self.emitter_id = config.emitter_id
        self.native_sample_rate_hz = float(config.native_sample_rate_hz)
        self.center_freq_hz = float(config.center_freq_hz)
        self.audio_source = audio_source
        self._audio_sr = float(audio_source.sample_rate_hz)

        # Bandpass audio conditioning within Nyquist of both source and RF baseband grid
        default_hi = 9_500.0 if config.nrsc_mask else float(config.audio_high_hz)
        hi_cand = min(float(config.audio_high_hz), default_hi) if config.nrsc_mask else float(config.audio_high_hz)
        hi_limit = min(hi_cand, 0.45 * min(self._audio_sr, self.native_sample_rate_hz))
        lo_limit = max(30.0, min(float(config.audio_low_hz), 0.5 * hi_limit))
        sos_bp = sp_signal.butter(6 if config.nrsc_mask else 4, [lo_limit, hi_limit], btype="bandpass", fs=self._audio_sr, output="sos")
        self._bp_proto = StatefulIIRFilter(sos_bp)
        self._nrsc_pre_sos: np.ndarray | None = None
        if config.nrsc_mask:
            # 75 us NRSC-1 MW high-frequency boost filter in audio domain (discrete bilinear)
            tau = 75e-6
            b_pre, a_pre = sp_signal.bilinear([tau, 1.0], [tau * 0.15, 1.0], fs=self._audio_sr)
            self._nrsc_pre_sos = sp_signal.tf2sos(b_pre, a_pre)
        self._nrsc_proto = StatefulIIRFilter(self._nrsc_pre_sos) if self._nrsc_pre_sos is not None else None
        self._res_proto = StatefulRationalResampler(round(self._audio_sr), round(self.native_sample_rate_hz))
        hilb_taps = (
            int(config.hilbert_taps)
            if config.hilbert_taps is not None
            else max(63, round(0.015 * self.native_sample_rate_hz) | 1)
        )
        h_real, h_hilb = _design_causal_hilbert_pair(hilb_taps)
        self._h_real = h_real
        self._h_hilb = h_hilb
        self._delay_proto = StatefulFIRFilter(h_real)
        self._hilb_proto = StatefulFIRFilter(h_hilb)

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Create checkpointable zero-sample initial filter and resampler state."""
        return {
            "seed": int(seed),
            "bp": self._bp_proto.snapshot(),
            "nrsc": None if self._nrsc_proto is None else self._nrsc_proto.snapshot(),
            "res": self._res_proto.snapshot(),
            "delay": self._delay_proto.snapshot(),
            "hilb": self._hilb_proto.snapshot(),
            "comp_env": 0.25,
        }

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render ``[start_sample, start_sample + num_samples)`` of continuous AM/SSB complex IQ."""
        res = StatefulRationalResampler(round(self._audio_sr), round(self.native_sample_rate_hz))
        res.restore(state["res"])
        bp = StatefulIIRFilter(self._bp_proto.sos)
        bp.restore(state["bp"])
        nrsc = StatefulIIRFilter(self._nrsc_pre_sos) if self._nrsc_pre_sos is not None else None
        if nrsc is not None and state.get("nrsc") is not None:
            nrsc.restore(state["nrsc"])
        delay_fir = StatefulFIRFilter(self._h_real)
        hilb_fir = StatefulFIRFilter(self._h_hilb)
        delay_fir.restore(state["delay"])
        hilb_fir.restore(state["hilb"])

        in_start = res.input_cursor
        in_count = res.required_input_count(num_samples)
        comp_env = float(state.get("comp_env", 0.25))
        if in_count > 0:
            pcm = self.audio_source.read_frames(in_start, in_count)
            mono = pcm[:, 0].astype(np.float64) if pcm.shape[1] == 1 else np.mean(pcm.astype(np.float64), axis=1)
            mono_bp = bp.process(mono)
            if nrsc is not None:
                mono_bp = nrsc.process(mono_bp)
            if self.config.audio_compressor:
                # Optimod-style broadcast dynamics leveling + soft clipper
                a_c = 1.0 - math.exp(-1.0 / max(1.0, 0.025 * self._audio_sr))
                p_au = mono_bp * mono_bp
                env_a, comp_env = sp_signal.lfilter([a_c], [1.0, -(1.0 - a_c)], p_au, zi=np.array([(1.0 - a_c) * comp_env]))
                comp_env = float(env_a[-1]) if env_a.size else comp_env
                gain_a = np.minimum(4.5, 0.35 / np.sqrt(np.maximum(env_a, 1e-6)))
                mono_bp = np.tanh(mono_bp * gain_a * 1.35)
        else:
            mono_bp = np.empty(0, dtype=np.float64)

        msg = res.process_exact(mono_bp, num_samples).astype(np.float64) / float(self.config.ref_peak)
        # Keep exact matched delay on both real and SSB branches for chunk parity & group-delay consistency
        x_d = delay_fir.process(msg)
        x_h = hilb_fir.process(msg)

        amp = float(self.config.carrier_amplitude)
        m = float(self.config.modulation_index)
        mode = self.config.mode

        if mode == "dsb":
            iq = (amp * (1.0 + m * x_d)).astype(np.complex64)
        elif mode == "dsb-sc":
            iq = (amp * m * x_d).astype(np.complex64)
        elif mode == "usb":
            iq = (amp * m * (x_d + 1j * x_h)).astype(np.complex64)
        else:  # lsb
            iq = (amp * m * (x_d - 1j * x_h)).astype(np.complex64)

        span = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)
        events = [
            EventRecord(
                event_id=f"{self.emitter_id}:am_{mode}:{start_sample}",
                emitter_id=self.emitter_id,
                kind=f"am_broadcast_{mode}",
                start_tick=span.start,
                stop_tick=span.stop,
                metadata={"mode": mode, "modulation_index": m},
            )
        ]
        next_state = {
            "seed": state["seed"],
            "bp": bp.snapshot(),
            "nrsc": None if nrsc is None else nrsc.snapshot(),
            "res": res.snapshot(),
            "delay": delay_fir.snapshot(),
            "hilb": hilb_fir.snapshot(),
            "comp_env": comp_env,
        }
        return iq, next_state, events
