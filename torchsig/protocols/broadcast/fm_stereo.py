"""ITU-R BS.450 stateful Stereo FM multiplex + IEC 62106 57 kHz RDS broadcast transmitter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import signal as sp_signal

from torchsig.sessions.clock import PhaseAccumulator, SessionClock
from torchsig.sessions.resampler import StatefulIIRFilter, StatefulRationalResampler
from torchsig.sessions.schemas import EventRecord

if TYPE_CHECKING:
    from torchsig.content.sources import AudioSourceProtocol

__all__ = [
    "RDS_BITRATE_HZ",
    "RDS_OFFSETS",
    "FMRDSConfig",
    "FMRDSStereoEmitter",
    "build_rds_bitstream",
    "rds_crc10",
]

RDS_BITRATE_HZ = 1187.5  # Exactly 57000 / 48 Hz
RDS_POLY = 0x5B9  # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
RDS_OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "D": 0x1B4}


def rds_crc10(data16: int, offset_word: int) -> int:
    """Compute IEC 62106 26-bit block = (16-bit data << 10) | ((crc10(data) ^ offset_word))."""
    reg = (data16 & 0xFFFF) << 10
    for shift in range(25, 9, -1):
        if (reg >> shift) & 1:
            reg ^= RDS_POLY << (shift - 10)
    check = (reg & 0x3FF) ^ (offset_word & 0x3FF)
    return ((data16 & 0xFFFF) << 10) | check


def _encode_rds_group(b1: int, b2: int, b3: int, b4: int) -> list[int]:
    """Encode 4 x 16-bit RDS words into 104 MSB-first bits with A/B/C/D checkwords."""
    blocks = (
        rds_crc10(b1, RDS_OFFSETS["A"]),
        rds_crc10(b2, RDS_OFFSETS["B"]),
        rds_crc10(b3, RDS_OFFSETS["C"]),
        rds_crc10(b4, RDS_OFFSETS["D"]),
    )
    bits: list[int] = []
    for word in blocks:
        bits.extend((word >> bit_idx) & 1 for bit_idx in range(25, -1, -1))
    return bits


def build_rds_bitstream(
    *,
    pi_code: int = 0x54A1,
    pty: int = 10,
    ps_name: str = "TESTFM  ",
    radio_text: str = "TORCHSIG SESSION\r",
) -> np.ndarray:
    """Build deterministic repeating IEC 62106 Group 0A (PS) + Group 2A (RadioText) bits."""
    ps_padded = ps_name.ljust(8)[:8].encode("ascii", errors="replace")
    rt_raw = radio_text.encode("ascii", errors="replace")
    rt_padded = rt_raw.ljust(64, b" ") if len(rt_raw) < 64 else rt_raw[:64]  # noqa: PLR2004

    all_bits: list[int] = []
    # 4 Group 0A frames (2 PS characters per group -> 8-char PS)
    for seg in range(4):
        b1 = pi_code
        # Group 0A: group_type=0, version=0 (A), TP=0, PTY, TA=0, M/S=1 (Music), DI=1 (Stereo), C=seg
        b2 = (0 << 12) | ((pty & 0x1F) << 5) | (1 << 3) | (1 << 2) | (seg & 0x03)
        b3 = pi_code  # AF filler/PI repeat
        b4 = (ps_padded[2 * seg] << 8) | ps_padded[2 * seg + 1]
        all_bits.extend(_encode_rds_group(b1, b2, b3, b4))

    # 8 Group 2A frames (4 RT chars per group -> 32 chars covering message clearly)
    n_rt_groups = min(16, (len(radio_text) + 3) // 4 + 1)
    for seg in range(n_rt_groups):
        b1 = pi_code
        # Group 2A: group_type=2, version=0 (A), A/B=0, seg
        b2 = (2 << 12) | ((pty & 0x1F) << 5) | (seg & 0x0F)
        b3 = (rt_padded[4 * seg] << 8) | rt_padded[4 * seg + 1]
        b4 = (rt_padded[4 * seg + 2] << 8) | rt_padded[4 * seg + 3]
        all_bits.extend(_encode_rds_group(b1, b2, b3, b4))

    return np.asarray(all_bits, dtype=np.uint8)


def _design_preemphasis_sos(sample_rate_hz: float, tau_us: float) -> np.ndarray:
    """Design digital pre-emphasis IIR filter (exact analog zero at 1/(2*pi*tau), HF pole at 22 kHz)."""
    if tau_us <= 0.0:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    tau1 = float(tau_us) * 1e-6
    tau2 = 1.0 / (2.0 * math.pi * 22_000.0)
    b_s = [tau1, 1.0]
    a_s = [tau2, 1.0]
    b_z, a_z = sp_signal.bilinear(b_s, a_s, fs=float(sample_rate_hz))
    return sp_signal.tf2sos(b_z, a_z)


@dataclass(frozen=True)
class FMRDSConfig:
    """Configuration for a stateful stereo FM + RDS broadcast station."""

    emitter_id: str
    center_freq_hz: float = 99_500_000.0
    native_sample_rate_hz: float = 480_000.0
    peak_deviation_hz: float = 75_000.0
    preemphasis_us: float = 75.0
    pilot_level: float = 0.09
    rds_level: float = 0.05
    audio_level: float = 0.42
    pi_code: int = 0x54A1
    ps_name: str = "TESTFM  "
    radio_text: str = "TORCHSIG SESSION\r"


class FMRDSStereoEmitter:
    """Stateful ITU-R BS.450 Stereo FM + IEC 62106 RDS emitter implementing ``StatefulEmitter``."""

    def __init__(self, config: FMRDSConfig, audio_source: AudioSourceProtocol) -> None:
        self.config = config
        self.emitter_id = config.emitter_id
        self.native_sample_rate_hz = float(config.native_sample_rate_hz)
        self.center_freq_hz = float(config.center_freq_hz)
        self.audio_source = audio_source

        self._audio_sr = float(audio_source.sample_rate_hz)
        self._pre_l_proto = StatefulIIRFilter(_design_preemphasis_sos(self._audio_sr, config.preemphasis_us))
        self._pre_r_proto = StatefulIIRFilter(_design_preemphasis_sos(self._audio_sr, config.preemphasis_us))
        lpf_b = sp_signal.butter(6, min(15_000.0, 0.45 * self._audio_sr), fs=self._audio_sr, output="sos")
        self._lpf_l_proto = StatefulIIRFilter(lpf_b)
        self._lpf_r_proto = StatefulIIRFilter(lpf_b)
        self._res_l_proto = StatefulRationalResampler(round(self._audio_sr), round(self.native_sample_rate_hz))
        self._res_r_proto = StatefulRationalResampler(round(self._audio_sr), round(self.native_sample_rate_hz))
        self._rds_bits = build_rds_bitstream(
            pi_code=config.pi_code,
            ps_name=config.ps_name,
            radio_text=config.radio_text,
        )

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Return fresh deterministic checkpointable state for tick 0."""
        return {
            "seed": int(seed),
            "pre_l": self._pre_l_proto.snapshot(),
            "pre_r": self._pre_r_proto.snapshot(),
            "lpf_l": self._lpf_l_proto.snapshot(),
            "lpf_r": self._lpf_r_proto.snapshot(),
            "res_l": self._res_l_proto.snapshot(),
            "res_r": self._res_r_proto.snapshot(),
            "pilot_acc": PhaseAccumulator(0.0).snapshot(),
            "fm_cycles_mod_1": 0.0,
        }

    def _render_rds_baseband(self, start_sample: int, num_samples: int) -> np.ndarray:
        """Render exact sample-indexed differential Manchester RDS baseband signal."""
        # Map each sample to exact RDS symbol index + half-symbol phase via continuous time
        idx = np.arange(start_sample, start_sample + num_samples, dtype=np.float64)
        bit_pos = (idx / self.native_sample_rate_hz) * RDS_BITRATE_HZ
        bit_idx = np.floor(bit_pos).astype(np.int64)
        frac = bit_pos - bit_idx

        # Cumulative XOR parity mod 2 of self._rds_bits cleanly indexed per absolute bit index
        bits = self._rds_bits
        n_bits = bits.size
        group_parity = int(np.sum(bits)) & 1
        cum = np.cumsum(bits, dtype=np.int64) & 1

        q = bit_idx // n_bits
        r = bit_idx % n_bits
        # Raw differential bit stream before biphase
        diff_bit = ((q * group_parity) + cum[r]) & 1

        # Smooth cosine-weighted Manchester biphase pulse: sym = +1/-1 over first half, -1/+1 over second half
        polarity = np.where(diff_bit == 1, 1.0, -1.0)
        pulse = np.sin(2.0 * np.pi * frac)  # Smooth, zero-mean odd biphase pulse on [0, 1) with tight 2.4 kHz BW!
        return polarity * pulse

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render ``[start_sample, start_sample + num_samples)`` of stereo FM+RDS IQ coherently."""
        res_l = StatefulRationalResampler(round(self._audio_sr), round(self.native_sample_rate_hz))
        res_r = StatefulRationalResampler(round(self._audio_sr), round(self.native_sample_rate_hz))
        res_l.restore(state["res_l"])
        res_r.restore(state["res_r"])

        pre_l = StatefulIIRFilter(self._pre_l_proto.sos)
        pre_r = StatefulIIRFilter(self._pre_r_proto.sos)
        lpf_l = StatefulIIRFilter(self._lpf_l_proto.sos)
        lpf_r = StatefulIIRFilter(self._lpf_r_proto.sos)
        pre_l.restore(state["pre_l"])
        pre_r.restore(state["pre_r"])
        lpf_l.restore(state["lpf_l"])
        lpf_r.restore(state["lpf_r"])

        in_start = res_l._global_in_idx  # noqa: SLF001 - exact resampler cursor
        in_count = res_l.required_input_count(num_samples)

        if in_count > 0:
            pcm = self.audio_source.read_frames(in_start, in_count)
            ch_l = pcm[:, 0].astype(np.float64)
            ch_r = pcm[:, 1].astype(np.float64) if pcm.shape[1] >= 2 else ch_l.copy()  # noqa: PLR2004
            ch_l = lpf_l.process(pre_l.process(ch_l))
            ch_r = lpf_r.process(pre_r.process(ch_r))
        else:
            ch_l = np.empty(0, dtype=np.float64)
            ch_r = np.empty(0, dtype=np.float64)

        l_hi = res_l.process_exact(ch_l, num_samples).astype(np.float64)
        r_hi = res_r.process_exact(ch_r, num_samples).astype(np.float64)

        pilot_acc = PhaseAccumulator()
        pilot_acc.restore(state["pilot_acc"])
        phi_19 = pilot_acc.advance_radians(num_samples, 19_000.0, self.native_sample_rate_hz)

        sum_lr = l_hi + r_hi
        diff_lr = l_hi - r_hi
        pilot = self.config.pilot_level * np.sin(phi_19)
        stereo_dsb = self.config.audio_level * (diff_lr * np.sin(2.0 * phi_19))
        rds_bb = self._render_rds_baseband(start_sample, num_samples)
        rds_57 = self.config.rds_level * (rds_bb * np.cos(3.0 * phi_19))

        mpx = self.config.audio_level * sum_lr + pilot + stereo_dsb + rds_57

        # Continuous-phase FM integration in float64 cycles_mod_1
        c0 = float(state["fm_cycles_mod_1"])
        d_cycles = mpx * (float(self.config.peak_deviation_hz) / self.native_sample_rate_hz)
        cum = c0 + np.cumsum(d_cycles, dtype=np.float64)
        phases_cycles = np.mod(np.concatenate(([c0], cum[:-1])), 1.0)
        iq = np.exp(2j * np.pi * phases_cycles).astype(np.complex64)
        next_c0 = float(np.mod(cum[-1], 1.0)) if cum.size > 0 else c0

        span = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)
        events = [
            EventRecord(
                event_id=f"{self.emitter_id}:program:{start_sample}",
                emitter_id=self.emitter_id,
                kind="fm_stereo_rds_segment",
                start_tick=span.start,
                stop_tick=span.stop,
                metadata={"ps": self.config.ps_name, "rt": self.config.radio_text.strip()},
            )
        ]

        next_state = {
            "seed": state["seed"],
            "pre_l": pre_l.snapshot(),
            "pre_r": pre_r.snapshot(),
            "lpf_l": lpf_l.snapshot(),
            "lpf_r": lpf_r.snapshot(),
            "res_l": res_l.snapshot(),
            "res_r": res_r.snapshot(),
            "pilot_acc": pilot_acc.snapshot(),
            "fm_cycles_mod_1": next_c0,
        }
        return iq, next_state, events
