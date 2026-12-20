"""433.92 MHz OOK weather sensor (Nexus-TH, `rtl_433` protocol 19) emitter and PPM decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

__all__ = [
    "OOK_CARRIER_HZ",
    "NexusTHConfig",
    "NexusTHOOKEmitter",
    "decode_nexus_th_frame",
    "encode_nexus_th_bits",
]

OOK_CARRIER_HZ = 433_920_000.0
_PULSE_US = 500.0
_ZERO_GAP_US = 1000.0
_ONE_GAP_US = 2000.0
_SYNC_GAP_US = 4000.0
_NEXUS_BITS_PER_WORD = 36
_MIN_ENVELOPE_THR = 1e-4
_SYNC_DETECT_MIN_US = 3000.0
_ONE_DETECT_MIN_US = 1500.0
_ZERO_DETECT_MIN_US = 700.0


def encode_nexus_th_bits(
    sensor_id: int = 0x5A,
    *,
    channel: int = 1,
    battery_ok: bool = True,
    temperature_c: float = 21.5,
    humidity_pct: int = 48,
) -> np.ndarray:
    """Encode a 36-bit Nexus-TH frame matching `rtl_433` protocol 19.

    Frame format (MSB-first):
      - bits 0..7:   8-bit `sensor_id`
      - bit  8:      `battery_ok` (`1` = OK, `0` = low)
      - bit  9:      const `0`
      - bits 10..11: `channel - 1` (`0..2` for channels 1..3)
      - bits 12..23: signed 12-bit `round(temperature_c * 10)`
      - bits 24..27: const `0xF`
      - bits 28..35: 8-bit unsigned `humidity_pct`
    """
    ch_code = (int(channel) - 1) & 0x3
    temp_tenths = round(float(temperature_c) * 10.0) & 0xFFF
    hum = int(humidity_pct) & 0xFF
    word = (
        ((int(sensor_id) & 0xFF) << 28)
        | ((1 if battery_ok else 0) << 27)
        | (0 << 26)
        | (ch_code << 24)
        | (temp_tenths << 12)
        | (0xF << 8)
        | hum
    )
    return np.array([(word >> (35 - idx)) & 1 for idx in range(36)], dtype=np.uint8)


@dataclass(frozen=True)
class NexusTHConfig:
    """Configuration for `NexusTHOOKEmitter`."""

    sensor_id: int = 0x5A
    channel: int = 1
    battery_ok: bool = True
    temperature_c: float = 21.5
    humidity_pct: int = 48
    repeats_per_burst: int = 6
    burst_period_s: float = 0.5
    native_sample_rate_hz: float = 250_000.0
    center_freq_hz: float = 0.0
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.85
    noise_std: float = 0.01


class NexusTHOOKEmitter:
    """Stateful 433.92 MHz Nexus-TH OOK PPM emitter decodable by `rtl_433`."""

    def __init__(self, emitter_id: str, config: NexusTHConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or NexusTHConfig()
        self.native_sample_rate_hz = float(self.config.native_sample_rate_hz)
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._bits = encode_nexus_th_bits(
            sensor_id=self.config.sensor_id,
            channel=self.config.channel,
            battery_ok=self.config.battery_ok,
            temperature_c=self.config.temperature_c,
            humidity_pct=self.config.humidity_pct,
        )
        self._burst_env = self._build_burst()
        self._lead_samples = max(64, round(0.01 * self.native_sample_rate_hz))
        self._period_samples = max(
            self._burst_env.size + round(0.02 * self.native_sample_rate_hz),
            round(self.config.burst_period_s * self.native_sample_rate_hz),
        )

    def _us_to_samples(self, us: float) -> int:
        return max(1, round(us * 1e-6 * self.native_sample_rate_hz))

    def _build_burst(self) -> np.ndarray:
        n_pulse = self._us_to_samples(_PULSE_US)
        n_zero = self._us_to_samples(_ZERO_GAP_US)
        n_one = self._us_to_samples(_ONE_GAP_US)
        n_sync = self._us_to_samples(_SYNC_GAP_US)

        segs: list[np.ndarray] = []
        ones = np.ones(n_pulse, dtype=np.float64)
        zeros_0 = np.zeros(n_zero, dtype=np.float64)
        zeros_1 = np.zeros(n_one, dtype=np.float64)
        zeros_sync = np.zeros(n_sync, dtype=np.float64)

        for _ in range(max(3, int(self.config.repeats_per_burst))):
            for bit in self._bits:
                segs.append(ones)
                segs.append(zeros_1 if int(bit) == 1 else zeros_0)
            segs.append(ones)
            segs.append(zeros_sync)
        return np.concatenate(segs)

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Build deterministic initial state."""
        derived = derive_seed(seed, "emitter", self.emitter_id)
        rng = np.random.default_rng(derived)
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        return {
            "carrier_acc": PhaseAccumulator(phase0).snapshot(),
            "rng_state": rng.bit_generator.state,
        }

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: Any,
        clock: SessionClock,
    ) -> tuple[np.ndarray, Any, list[EventRecord]]:
        """Render ``[start_sample, start_sample + num_samples)`` of Nexus-TH OOK frames."""
        if num_samples <= 0:
            return np.empty(0, dtype=np.complex64), state, []

        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]

        envelope = np.zeros(num_samples, dtype=np.float64)
        burst_len = self._burst_env.size
        block_end = start_sample + num_samples
        first_idx = max(0, (start_sample - self._lead_samples - burst_len) // self._period_samples)
        last_idx = max(-1, (block_end - self._lead_samples) // self._period_samples)
        events: list[EventRecord] = []
        block_ticks = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)

        for k in range(first_idx, last_idx + 1):
            b_start = self._lead_samples + k * self._period_samples
            b_end = b_start + burst_len
            ov_start = max(start_sample, b_start)
            ov_end = min(block_end, b_end)
            if ov_end <= ov_start:
                continue
            envelope[ov_start - start_sample : ov_end - start_sample] += self._burst_env[ov_start - b_start : ov_end - b_start]
            ev_span = clock.sample_interval_to_ticks(ov_start, ov_end - ov_start, self.native_sample_rate_hz)
            events.append(
                EventRecord(
                    event_id=f"{self.emitter_id}_ook{k}",
                    emitter_id=self.emitter_id,
                    kind="nexus_th_ook_burst",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={
                        "sensor_id": int(self.config.sensor_id),
                        "channel": int(self.config.channel),
                        "temperature_c": float(self.config.temperature_c),
                        "humidity_pct": int(self.config.humidity_pct),
                        "burst_index": k,
                    },
                )
            )

        carrier_acc = PhaseAccumulator()
        carrier_acc.restore(state["carrier_acc"])
        osc = carrier_acc.advance_complex(num_samples, float(self.config.carrier_offset_hz), self.native_sample_rate_hz, dtype=np.complex128)
        sig = float(self.config.amplitude) * envelope * osc
        if self.config.noise_std > 0.0:
            n_scale = float(self.config.noise_std) / math.sqrt(2.0)
            draws = rng.standard_normal((num_samples, 2))
            sig = sig + n_scale * (draws[:, 0] + 1j * draws[:, 1])

        next_state = {
            "carrier_acc": carrier_acc.snapshot(),
            "rng_state": rng.bit_generator.state,
        }
        return sig.astype(np.complex64), next_state, events


def _decode_word36(bits: list[int]) -> dict[str, Any] | None:
    if len(bits) != _NEXUS_BITS_PER_WORD:
        return None
    if bits[9] != 0 or bits[24:28] != [1, 1, 1, 1]:
        return None
    sensor_id = 0
    for b in bits[0:8]:
        sensor_id = (sensor_id << 1) | b
    battery_ok = bool(bits[8])
    channel = ((bits[10] << 1) | bits[11]) + 1
    temp_raw = 0
    for b in bits[12:24]:
        temp_raw = (temp_raw << 1) | b
    if temp_raw & 0x800:
        temp_raw -= 0x1000
    humidity = 0
    for b in bits[28:36]:
        humidity = (humidity << 1) | b
    return {
        "sensor_id": sensor_id,
        "battery_ok": battery_ok,
        "channel": channel,
        "temperature_c": temp_raw / 10.0,
        "humidity_pct": humidity,
        "bits": np.asarray(bits, dtype=np.uint8),
    }


def decode_nexus_th_frame(iq: np.ndarray, sample_rate_hz: float) -> list[dict[str, Any]]:
    """Independent envelope-sliced Nexus-TH OOK PPM demodulator."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    mag = np.abs(sig)
    thr = 0.5 * (float(np.percentile(mag, 20)) + float(np.percentile(mag, 98)))
    if thr < _MIN_ENVELOPE_THR:
        return []
    hi = mag > thr

    # Extract alternating high/low run durations in microseconds
    edges = np.flatnonzero(hi[1:] != hi[:-1]) + 1
    bounds = np.concatenate([[0], edges, [hi.size]])
    us_per_sample = 1e6 / float(sample_rate_hz)

    rows: list[list[int]] = []
    cur_bits: list[int] = []
    for k in range(bounds.size - 1):
        s0 = int(bounds[k])
        s1 = int(bounds[k + 1])
        dur_us = (s1 - s0) * us_per_sample
        is_hi = bool(hi[s0])
        if is_hi:
            continue
        if dur_us >= _SYNC_DETECT_MIN_US:
            if len(cur_bits) == _NEXUS_BITS_PER_WORD:
                rows.append(cur_bits)
            cur_bits = []
        elif _ONE_DETECT_MIN_US <= dur_us < _SYNC_DETECT_MIN_US:
            cur_bits.append(1)
        elif _ZERO_DETECT_MIN_US <= dur_us < _ONE_DETECT_MIN_US:
            cur_bits.append(0)
    if len(cur_bits) == _NEXUS_BITS_PER_WORD:
        rows.append(cur_bits)

    decoded: list[dict[str, Any]] = []
    for r in rows:
        parsed = _decode_word36(r)
        if parsed is not None:
            decoded.append(parsed)
    return decoded
