"""ITU-R M.1371-5 AIS 9600 bps GMSK (`BT=0.4`) burst emitter, HDLC/NRZI codec, and NMEA exporter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "AIS_BAUD_RATE_HZ",
    "AIS_CARRIER_HZ",
    "AISConfig",
    "AISGMSKEmitter",
    "ais_crc16",
    "bits_to_nmea_aivdm",
    "decode_ais_frame",
    "encode_ais_type1_bits",
]

AIS_CARRIER_HZ = 161_975_000.0  # Channel 87B (161.975 MHz)
AIS_BAUD_RATE_HZ = 9_600.0
AIS_BT = 0.4
_HDLC_FLAG_BITS = (0, 1, 1, 1, 1, 1, 1, 0)
_TRAINING_BITS = tuple((0, 1) * 12)  # 24-bit alternating training sequence
_AIS_TYPE1_BITS = 168
_HDLC_STUFF_RUN = 5
_AIS_6BIT_LOW_MAX = 40
_AIS_MIN_SPS = 4
_AIS_MIN_SYM_WINDOW = 180
_AIS_MIN_RAW_FRAME_BITS = 176
_AIS_MIN_UNSTUFFED_BITS = 184


def ais_crc16(bits: Sequence[int]) -> int:
    """Compute ITU-R M.1371 reflected CCITT CRC-16 (`0x8408`, init `0xFFFF`, final XOR `0xFFFF`)."""
    crc = 0xFFFF
    for bit in bits:
        b = int(bit) & 1
        if (crc & 1) ^ b:
            crc = (crc >> 1) ^ 0x8408
        else:
            crc >>= 1
    return crc ^ 0xFFFF


def _append_unsigned(out: list[int], val: int, width: int) -> None:
    out.extend((int(val) >> shift) & 1 for shift in range(width - 1, -1, -1))


def _append_signed(out: list[int], val: int, width: int) -> None:
    mask = (1 << width) - 1
    _append_unsigned(out, int(val) & mask, width)


def encode_ais_type1_bits(
    mmsi: int,
    *,
    lat_deg: float = 37.8044,
    lon_deg: float = -122.2712,
    sog_knots: float = 12.4,
    cog_deg: float = 185.0,
    true_heading: int = 184,
    nav_status: int = 0,
) -> np.ndarray:
    """Build a 168-bit ITU-R M.1371 Type 1 position report payload (MSB-first within fields)."""
    bits: list[int] = []
    _append_unsigned(bits, 1, 6)  # Message Type 1
    _append_unsigned(bits, 0, 2)  # Repeat Indicator
    _append_unsigned(bits, mmsi, 30)
    _append_unsigned(bits, nav_status & 0xF, 4)
    _append_signed(bits, 0, 8)  # ROT = 0
    _append_unsigned(bits, min(1022, max(0, round(float(sog_knots) * 10.0))), 10)
    _append_unsigned(bits, 1, 1)  # Position accuracy = 1 (high)
    _append_signed(bits, round(float(lon_deg) * 600_000.0), 28)
    _append_signed(bits, round(float(lat_deg) * 600_000.0), 27)
    _append_unsigned(bits, round((float(cog_deg) % 360.0) * 10.0) % 3600, 12)
    _append_unsigned(bits, int(true_heading) % 360, 9)
    _append_unsigned(bits, 30, 6)  # Time stamp second
    _append_unsigned(bits, 0, 2)  # Maneuver indicator
    _append_unsigned(bits, 0, 3)  # Spare
    _append_unsigned(bits, 0, 1)  # RAIM
    _append_unsigned(bits, 0, 19)  # SOTDMA radio status
    if len(bits) != _AIS_TYPE1_BITS:
        raise AssertionError(f"AIS Type 1 payload must be 168 bits, got {len(bits)}")
    return np.asarray(bits, dtype=np.uint8)


def _wire_order_bytes(payload_bits: Sequence[int]) -> list[int]:
    """Convert MSB-first field bits per octet to ITU-R M.1371 LSB-first transmission bits."""
    out: list[int] = []
    n = len(payload_bits)
    for start in range(0, n, 8):
        byte_bits = payload_bits[start : start + 8]
        out.extend(int(b) & 1 for b in reversed(byte_bits))
    return out


def _unwire_order_bytes(wire_bits: Sequence[int]) -> list[int]:
    """Recover big-endian field bit order per octet from LSB-first wire bits."""
    out: list[int] = []
    n = (len(wire_bits) // 8) * 8
    for start in range(0, n, 8):
        octet = wire_bits[start : start + 8]
        out.extend(int(b) & 1 for b in reversed(octet))
    return out


def _bit_stuff(bits: Sequence[int]) -> list[int]:
    stuffed: list[int] = []
    ones = 0
    for b in bits:
        bit = int(b) & 1
        stuffed.append(bit)
        if bit == 1:
            ones += 1
            if ones == _HDLC_STUFF_RUN:
                stuffed.append(0)
                ones = 0
        else:
            ones = 0
    return stuffed


def _bit_unstuff(bits: Sequence[int]) -> list[int]:
    out: list[int] = []
    ones = 0
    skip_next = False
    for b in bits:
        bit = int(b) & 1
        if skip_next:
            skip_next = False
            ones = 0
            continue
        out.append(bit)
        if bit == 1:
            ones += 1
            if ones == _HDLC_STUFF_RUN:
                skip_next = True
        else:
            ones = 0
    return out


def _nrzi_encode(bits: Sequence[int], initial_level: int = 1) -> np.ndarray:
    """Encode AIS NRZI (`0` transitions sign, `1` holds level)."""
    level = int(initial_level)
    out = np.empty(len(bits), dtype=np.float64)
    for idx, b in enumerate(bits):
        if (int(b) & 1) == 0:
            level = -level
        out[idx] = float(level)
    return out


def _gaussian_gmsk_pulse(bt: float, sps: int, span_symbols: int = 4) -> np.ndarray:
    """Build normalized Gaussian GMSK frequency-shaping pulse integrated to unit symbol area."""
    sigma = math.sqrt(math.log(2.0)) / (2.0 * math.pi * float(bt))
    t = np.arange(-span_symbols * sps // 2, span_symbols * sps // 2 + 1, dtype=np.float64) / float(sps)
    # Approximate Gaussian MSK rectangle-convolved pulse
    q_hi = 0.5 * (1.0 - np.vectorize(math.erf)((t - 0.5) / (math.sqrt(2.0) * sigma)))
    q_lo = 0.5 * (1.0 - np.vectorize(math.erf)((t + 0.5) / (math.sqrt(2.0) * sigma)))
    g = np.abs(q_hi - q_lo)
    g /= np.sum(g)
    return g


def build_ais_hdlc_wire_bits(payload_bits: Sequence[int]) -> np.ndarray:
    """Frame AIS payload with LSB-first octet order, CCITT CRC-16, bit stuffing, HDLC flags, and training."""
    wire_payload = _wire_order_bytes(payload_bits)
    crc = ais_crc16(wire_payload)
    # ITU-R M.1371 transmits FCS high byte then low byte, inverted & LSB-first?
    # Reflected CCITT CRC is transmitted LSB-first directly over the bit stream!
    fcs_bits = [(crc >> i) & 1 for i in range(16)]
    stuffed = _bit_stuff([*wire_payload, *fcs_bits])
    ramp_zeros = (0, 0, 0, 0)
    full = [*ramp_zeros, *_TRAINING_BITS, *_HDLC_FLAG_BITS, *stuffed, *_HDLC_FLAG_BITS, 0, 0, 0, 0]
    return np.asarray(full, dtype=np.uint8)


def bits_to_nmea_aivdm(payload_bits: Sequence[int], *, channel: str = "A") -> str:
    """Encode 168-bit AIS payload into an ASCII-armored `!AIVDM` NMEA-0183 sentence."""
    bits = [int(b) & 1 for b in payload_bits]
    pad = (-len(bits)) % 6
    padded = [*bits, *([0] * pad)]
    chars: list[str] = []
    for i in range(0, len(padded), 6):
        val = 0
        for b in padded[i : i + 6]:
            val = (val << 1) | b
        ascii_code = val + 48 if val < _AIS_6BIT_LOW_MAX else val + 56
        chars.append(chr(ascii_code))
    body = f"AIVDM,1,1,,{channel},{''.join(chars)},{pad}"
    csum = 0
    for ch in body:
        csum ^= ord(ch)
    return f"!{body}*{csum:02X}"


@dataclass(frozen=True)
class AISConfig:
    """Configuration for `AISGMSKEmitter`."""

    mmsi: int = 366987654
    lat_deg: float = 37.8044
    lon_deg: float = -122.2712
    sog_knots: float = 12.4
    cog_deg: float = 185.0
    true_heading: int = 184
    burst_period_s: float = 0.04
    native_sample_rate_hz: float = 96_000.0
    center_freq_hz: float = 0.0
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.9
    noise_std: float = 0.005


class AISGMSKEmitter:
    """Stateful ITU-R M.1371 AIS GMSK (`9600 bps`, `BT=0.4`, `h=0.5`) burst emitter."""

    def __init__(self, emitter_id: str, config: AISConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or AISConfig()
        self.native_sample_rate_hz = float(self.config.native_sample_rate_hz)
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._sps = round(self.native_sample_rate_hz / AIS_BAUD_RATE_HZ)
        if self._sps < _AIS_MIN_SPS or not math.isclose(self._sps * AIS_BAUD_RATE_HZ, self.native_sample_rate_hz, abs_tol=1e-6):
            raise ValueError("AIS emitter requires native_sample_rate_hz = k * 9600 Hz (k >= 4)")
        self._payload_bits = encode_ais_type1_bits(
            self.config.mmsi,
            lat_deg=self.config.lat_deg,
            lon_deg=self.config.lon_deg,
            sog_knots=self.config.sog_knots,
            cog_deg=self.config.cog_deg,
            true_heading=self.config.true_heading,
        )
        self._wire_bits = build_ais_hdlc_wire_bits(self._payload_bits)
        self._burst_iq = self._modulate_gmsk(self._wire_bits)
        self._lead_samples = max(48, round(0.002 * self.native_sample_rate_hz))
        self._period_samples = max(self._burst_iq.size + 10 * self._sps, round(self.config.burst_period_s * self.native_sample_rate_hz))

    def _modulate_gmsk(self, wire_bits: np.ndarray) -> np.ndarray:
        nrz = _nrzi_encode(wire_bits, initial_level=1)
        impulse = np.zeros(nrz.size * self._sps, dtype=np.float64)
        impulse[:: self._sps] = nrz
        gauss = _gaussian_gmsk_pulse(AIS_BT, self._sps, span_symbols=4)
        freq_pulse = np.convolve(impulse, gauss, mode="same") * self._sps
        # h = 0.5 => cumulative phase change pi/2 per unit symbol integral
        phase = np.cumsum(freq_pulse) * (0.5 * math.pi / float(self._sps))
        burst = np.exp(1j * phase)
        taper = min(self._sps, 16)
        if taper > 1:
            ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(taper) / float(taper)))
            burst[:taper] *= ramp
            burst[-taper:] *= ramp[::-1]
        return burst.astype(np.complex128)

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
        """Render ``[start_sample, start_sample + num_samples)`` of AIS Type 1 GMSK bursts."""
        if num_samples <= 0:
            return np.empty(0, dtype=np.complex64), state, []

        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]

        sig = np.zeros(num_samples, dtype=np.complex128)
        burst_len = self._burst_iq.size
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
            sig[ov_start - start_sample : ov_end - start_sample] += self._burst_iq[ov_start - b_start : ov_end - b_start]
            ev_span = clock.sample_interval_to_ticks(ov_start, ov_end - ov_start, self.native_sample_rate_hz)
            events.append(
                EventRecord(
                    event_id=f"{self.emitter_id}_ais{k}",
                    emitter_id=self.emitter_id,
                    kind="ais_type1_burst",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={"mmsi": int(self.config.mmsi), "msg_type": 1, "burst_index": k},
                )
            )

        carrier_acc = PhaseAccumulator()
        carrier_acc.restore(state["carrier_acc"])
        osc = carrier_acc.advance_complex(num_samples, float(self.config.carrier_offset_hz), self.native_sample_rate_hz, dtype=np.complex128)
        sig = float(self.config.amplitude) * sig * osc
        if self.config.noise_std > 0.0:
            n_scale = float(self.config.noise_std) / math.sqrt(2.0)
            draws = rng.standard_normal((num_samples, 2))
            sig = sig + n_scale * (draws[:, 0] + 1j * draws[:, 1])

        next_state = {
            "carrier_acc": carrier_acc.snapshot(),
            "rng_state": rng.bit_generator.state,
        }
        return sig.astype(np.complex64), next_state, events


def _bits_to_uint(bits: Sequence[int]) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | (int(b) & 1)
    return val


def _bits_to_sint(bits: Sequence[int]) -> int:
    val = _bits_to_uint(bits)
    w = len(bits)
    if val >= (1 << (w - 1)):
        val -= 1 << w
    return val


def decode_ais_frame(iq: np.ndarray, sample_rate_hz: float) -> list[dict[str, Any]]:
    """Independent GMSK quadrature-discriminator + HDLC/CRC-16 AIS receiver."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    sps = max(4, round(float(sample_rate_hz) / AIS_BAUD_RATE_HZ))
    env = np.abs(sig)
    thr = max(float(np.max(env)) * 0.35, 1e-4)
    active = env > thr
    # Find contiguous active burst segments
    idx = 0
    results: list[dict[str, Any]] = []
    flag_pat = list(_HDLC_FLAG_BITS)
    while idx < sig.size:
        if not active[idx]:
            idx += 1
            continue
        start = idx
        while idx < sig.size and (active[idx] or (idx + 2 * sps < sig.size and np.any(active[idx : idx + 2 * sps]))):
            idx += 1
        end = idx
        if end - start < 180 * sps:
            continue
        seg = sig[start:end]
        # FM discriminator instantaneous phase difference per sample
        dphi = np.angle(seg[1:] * np.conj(seg[:-1]))
        # Estimate minor carrier frequency offset from burst mean phase derivative after coarse burst lock
        # Wait: average dphi over first-order active interior gives CFO only if balanced, so test symbol-spaced phase offsets:
        best_res: dict[str, Any] | None = None
        for phase in range(sps):
            # Integrate discriminator over 1-symbol window centered at sample + phase
            sym_dphi = [
                float(np.sum(dphi[s - sps // 2 : s + (sps - sps // 2)]))
                for s in range(phase + sps, dphi.size - sps, sps)
            ]
            if len(sym_dphi) < _AIS_MIN_SYM_WINDOW:
                continue
            arr = np.asarray(sym_dphi, dtype=np.float64)
            # Remove small DC offset due to carrier frequency offset using 10%/90% mid-level
            mid = 0.5 * (float(np.percentile(arr, 15)) + float(np.percentile(arr, 85)))
            levels = (arr > mid).astype(np.int8) * 2 - 1
            # NRZI decode: same sign -> 1, sign flip -> 0
            nrzi_bits = [1 if levels[i] == levels[i - 1] else 0 for i in range(1, levels.size)]
            # Search for start/end HDLC 0x7E flags
            flag_starts = [i for i in range(len(nrzi_bits) - 8) if nrzi_bits[i : i + 8] == flag_pat]
            for f0_i in range(len(flag_starts) - 1):
                s0 = flag_starts[f0_i] + 8
                s1 = flag_starts[f0_i + 1]
                if s1 - s0 < _AIS_MIN_RAW_FRAME_BITS:
                    continue
                unstuffed = _bit_unstuff(nrzi_bits[s0:s1])
                if len(unstuffed) < _AIS_MIN_UNSTUFFED_BITS:
                    continue
                wire_payload = unstuffed[:-16]
                rx_fcs_bits = unstuffed[-16:]
                rx_crc = 0
                for bit_i, b in enumerate(rx_fcs_bits):
                    rx_crc |= int(b) << bit_i
                calc_crc = ais_crc16(wire_payload)
                if rx_crc == calc_crc:
                    payload_bits = _unwire_order_bytes(wire_payload)
                    msg_type = _bits_to_uint(payload_bits[0:6])
                    mmsi = _bits_to_uint(payload_bits[8:38])
                    sog = _bits_to_uint(payload_bits[50:60]) / 10.0
                    lon = _bits_to_sint(payload_bits[61:89]) / 600_000.0
                    lat = _bits_to_sint(payload_bits[89:116]) / 600_000.0
                    cog = _bits_to_uint(payload_bits[116:128]) / 10.0
                    nmea = bits_to_nmea_aivdm(payload_bits)
                    best_res = {
                        "sample_start": start,
                        "crc_ok": True,
                        "msg_type": msg_type,
                        "mmsi": mmsi,
                        "lat_deg": lat,
                        "lon_deg": lon,
                        "sog_knots": sog,
                        "cog_deg": cog,
                        "nmea": nmea,
                        "payload_bits": np.asarray(payload_bits, dtype=np.uint8),
                    }
                    break
            if best_res is not None:
                break
        if best_res is not None:
            results.append(best_res)
    return results
