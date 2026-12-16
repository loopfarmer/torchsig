"""RTCA DO-260B / Mode-S ADS-B 1090ES emitter, CRC-24 builder, and IQ decoder."""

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
    "ADSB_CARRIER_HZ",
    "ADSB_CHIP_RATE_HZ",
    "ADSB_DF17_FRAME_BITS",
    "ADSB1090ESEmitter",
    "ADSBConfig",
    "decode_adsb_frame",
    "encode_adsb_airborne_position",
    "encode_adsb_ident",
    "mode_s_crc24",
]

ADSB_CARRIER_HZ = 1_090_000_000.0
ADSB_CHIP_RATE_HZ = 2_000_000.0  # 0.5 us PPM half-bit slots
ADSB_DF17_FRAME_BITS = 112
_MODE_S_PREAMBLE_CHIPS = np.array(
    [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
    dtype=np.float64,
)
_MODE_S_CRC_POLY = 0x1FFF409
_AIS_CALLSIGN_CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"
_ADSB_ALT_MIN_FT = -1000.0
_MIN_MODES_BITS = 32
_DF17_DATA_BITS = 88
_DF_EXTENDED_SQUITTER = 17
_MAX_CPR_LAT_DEG = 87.0
_MIN_COS2_DENOM = 1e-12
_PREAMBLE_ONE_THRESH = 0.5
_TC_IDENT_MAX = 4


def mode_s_crc24(bits: Sequence[int]) -> int:
    """Compute the 24-bit Mode-S CRC (`0xFFF409`) over the first `len(bits) - 24` bits."""
    bit_list = [int(b) & 1 for b in bits]
    if len(bit_list) < _MIN_MODES_BITS:
        raise ValueError("Mode-S frame must contain at least 32 bits")
    n_data = len(bit_list) - 24
    buf = bytearray((len(bit_list) + 7) // 8)
    for i in range(n_data):
        if bit_list[i]:
            buf[i >> 3] |= 1 << (7 - (i & 7))
    n_bytes = n_data // 8
    crc = 0
    for i in range(n_bytes):
        crc ^= int(buf[i]) << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= _MODE_S_CRC_POLY
    return crc & 0xFFFFFF


def _pack_bits(val: int, width: int) -> list[int]:
    return [(int(val) >> (width - 1 - i)) & 1 for i in range(width)]


def _finalize_df17(header_and_me: list[int]) -> np.ndarray:
    if len(header_and_me) != _DF17_DATA_BITS:
        raise ValueError(f"Expected 88 bits before Mode-S CRC-24, got {len(header_and_me)}")
    full = [*header_and_me, *([0] * 24)]
    crc = mode_s_crc24(full)
    full[88:112] = _pack_bits(crc, 24)
    return np.asarray(full, dtype=np.uint8)


def _cpr_nl(lat_deg: float) -> int:
    lat = abs(float(lat_deg))
    if lat >= _MAX_CPR_LAT_DEG:
        return 1
    nz = 15.0
    num = 1.0 - math.cos(math.pi / (2.0 * nz))
    den = math.cos(math.radians(lat)) ** 2
    if den <= _MIN_COS2_DENOM:
        return 1
    arg = 1.0 - num / den
    if arg <= -1.0:
        return 1
    if arg >= 1.0:
        return 59
    return max(1, math.floor(2.0 * math.pi / math.acos(arg)))


def _encode_cpr(lat_deg: float, lon_deg: float, *, odd: bool) -> tuple[int, int]:
    nb = 17
    scale = float(1 << nb)
    i_flag = 1 if odd else 0
    dlat = 360.0 / (4.0 * 15.0 - i_flag)
    yz = math.floor(scale * ((lat_deg % dlat) / dlat) + 0.5)
    rlat = dlat * ((yz / scale) + math.floor(lat_deg / dlat))
    nl = _cpr_nl(rlat)
    ni = max(1, nl - i_flag)
    dlon = 360.0 / ni
    xz = math.floor(scale * ((lon_deg % dlon) / dlon) + 0.5)
    return int(yz) & ((1 << nb) - 1), int(xz) & ((1 << nb) - 1)


def encode_adsb_airborne_position(
    icao24: int,
    *,
    altitude_ft: float = 10_000.0,
    lat_deg: float = 37.6213,
    lon_deg: float = -122.3790,
    odd: bool = False,
    capability: int = 5,
    type_code: int = 11,
) -> np.ndarray:
    """Build a valid 112-bit DF=17 Extended Squitter Airborne Position frame."""
    q_bit = 1
    n_alt = max(0, round((float(altitude_ft) - _ADSB_ALT_MIN_FT) / 25.0))
    # Insert Q=1 bit at bit index 4 (12-bit altitude: upper 7 bits | Q=1 | lower 4 bits)
    alt12 = ((n_alt & ~0x0F) << 1) | (q_bit << 4) | (n_alt & 0x0F)
    lat_cpr, lon_cpr = _encode_cpr(lat_deg, lon_deg, odd=odd)

    bits: list[int] = []
    bits.extend(_pack_bits(17, 5))  # DF=17
    bits.extend(_pack_bits(capability & 0x7, 3))
    bits.extend(_pack_bits(icao24 & 0xFFFFFF, 24))
    bits.extend(_pack_bits(type_code & 0x1F, 5))  # TC=11
    bits.extend(_pack_bits(0, 2))  # SS
    bits.append(0)  # SAF / NICsb
    bits.extend(_pack_bits(alt12, 12))
    bits.append(0)  # Time
    bits.append(1 if odd else 0)  # CPR F flag
    bits.extend(_pack_bits(lat_cpr, 17))
    bits.extend(_pack_bits(lon_cpr, 17))
    return _finalize_df17(bits)


def encode_adsb_ident(
    icao24: int,
    *,
    callsign: str = "TORCH1",
    emitter_category: int = 0,
    capability: int = 5,
) -> np.ndarray:
    """Build a valid 112-bit DF=17 Aircraft Identification (`TC=4`) frame."""
    cleaned = callsign.upper().ljust(8)[:8]
    bits: list[int] = []
    bits.extend(_pack_bits(17, 5))
    bits.extend(_pack_bits(capability & 0x7, 3))
    bits.extend(_pack_bits(icao24 & 0xFFFFFF, 24))
    bits.extend(_pack_bits(4, 5))  # TC=4
    bits.extend(_pack_bits(emitter_category & 0x7, 3))
    for ch in cleaned:
        idx = _AIS_CALLSIGN_CHARSET.find(ch)
        if idx < 0:
            idx = 32  # space
        bits.extend(_pack_bits(idx, 6))
    return _finalize_df17(bits)


@dataclass(frozen=True)
class ADSBConfig:
    """Configuration for `ADSB1090ESEmitter`."""

    icao24: int = 0xA1B2C3
    callsign: str = "TORCH1"
    altitude_ft: float = 12_500.0
    lat_deg: float = 37.6213
    lon_deg: float = -122.3790
    squitter_period_s: float = 0.02
    native_sample_rate_hz: float = 2_000_000.0
    center_freq_hz: float = 0.0
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.85
    noise_std: float = 0.015


class ADSB1090ESEmitter:
    """Stateful DF=17 ADS-B 1090ES PPM burst emitter compatible with `dump1090-mutability`."""

    def __init__(self, emitter_id: str, config: ADSBConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or ADSBConfig()
        self.native_sample_rate_hz = float(self.config.native_sample_rate_hz)
        self.center_freq_hz = float(self.config.center_freq_hz)
        if self.native_sample_rate_hz < ADSB_CHIP_RATE_HZ:
            raise ValueError("ADS-B emitter requires native_sample_rate_hz >= 2_000_000.0")
        self._spc = round(self.native_sample_rate_hz / ADSB_CHIP_RATE_HZ)
        if not math.isclose(self._spc * ADSB_CHIP_RATE_HZ, self.native_sample_rate_hz, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("ADS-B native_sample_rate_hz must be an integer multiple of 2_000_000 Hz")
        self._period_samples = max(480 * self._spc, round(self.config.squitter_period_s * self.native_sample_rate_hz))
        self._lead_samples = max(64 * self._spc, round(0.002 * self.native_sample_rate_hz))
        self._frames = [
            encode_adsb_ident(self.config.icao24, callsign=self.config.callsign),
            encode_adsb_airborne_position(
                self.config.icao24,
                altitude_ft=self.config.altitude_ft,
                lat_deg=self.config.lat_deg,
                lon_deg=self.config.lon_deg,
                odd=False,
            ),
            encode_adsb_airborne_position(
                self.config.icao24,
                altitude_ft=self.config.altitude_ft,
                lat_deg=self.config.lat_deg,
                lon_deg=self.config.lon_deg,
                odd=True,
            ),
        ]
        self._bursts = [self._modulate_frame(bits) for bits in self._frames]

    def _modulate_frame(self, bits: np.ndarray) -> np.ndarray:
        chips = np.empty(16 + 2 * bits.size, dtype=np.float64)
        chips[:16] = _MODE_S_PREAMBLE_CHIPS
        for idx, bit in enumerate(bits):
            pos = 16 + 2 * idx
            if int(bit) == 1:
                chips[pos] = 1.0
                chips[pos + 1] = 0.0
            else:
                chips[pos] = 0.0
                chips[pos + 1] = 1.0
        if self._spc == 1:
            return chips
        return np.repeat(chips, self._spc)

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
        """Render ``[start_sample, start_sample + num_samples)`` of ADS-B 1090ES bursts."""
        if num_samples <= 0:
            return np.empty(0, dtype=np.complex64), state, []

        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]

        envelope = np.zeros(num_samples, dtype=np.float64)
        burst_len = self._bursts[0].size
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
            burst = self._bursts[k % len(self._bursts)]
            envelope[ov_start - start_sample : ov_end - start_sample] += burst[ov_start - b_start : ov_end - b_start]
            ev_span = clock.sample_interval_to_ticks(ov_start, ov_end - ov_start, self.native_sample_rate_hz)
            frame_kind = ("ident", "pos_even", "pos_odd")[k % 3]
            events.append(
                EventRecord(
                    event_id=f"{self.emitter_id}_sq{k}",
                    emitter_id=self.emitter_id,
                    kind="adsb_df17_burst",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={
                        "icao24": f"{self.config.icao24:06X}",
                        "df": 17,
                        "subtype": frame_kind,
                        "squitter_index": k,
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


def decode_adsb_frame(iq: np.ndarray, sample_rate_hz: float) -> list[dict[str, Any]]:
    """Independent envelope-correlation ADS-B 1090ES DF=17 decoder with CRC-24 check."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    spc = max(1, round(float(sample_rate_hz) / ADSB_CHIP_RATE_HZ))
    mag = np.abs(sig)
    template = np.repeat(np.where(_MODE_S_PREAMBLE_CHIPS > _PREAMBLE_ONE_THRESH, 1.0, -0.5), spc)
    burst_len = 240 * spc
    if mag.size < burst_len:
        return []

    corr = np.correlate(mag, template, mode="valid")
    peak_floor = max(float(np.median(mag)) * 3.0 * spc, 1e-6)
    decoded: list[dict[str, Any]] = []
    seen_starts: list[int] = []
    # Scan peaks in descending correlation magnitude with non-maximum suppression
    order = np.argsort(corr)[::-1]
    for idx_np in order:
        idx = int(idx_np)
        if corr[idx] < peak_floor:
            break
        if idx + burst_len > mag.size:
            continue
        if any(abs(idx - s) < 120 * spc for s in seen_starts):
            continue
        data_seg = mag[idx + 16 * spc : idx + burst_len].reshape(ADSB_DF17_FRAME_BITS, 2 * spc)
        first_half = np.mean(data_seg[:, :spc], axis=1)
        second_half = np.mean(data_seg[:, spc:], axis=1)
        bits = (first_half > second_half).astype(np.uint8)
        rx_crc = 0
        for b in bits[88:112]:
            rx_crc = (rx_crc << 1) | int(b)
        calc_crc = mode_s_crc24(bits)
        df = 0
        for b in bits[:5]:
            df = (df << 1) | int(b)
        if rx_crc == calc_crc and df == _DF_EXTENDED_SQUITTER:
            seen_starts.append(idx)
            icao = 0
            for b in bits[8:32]:
                icao = (icao << 1) | int(b)
            tc = 0
            for b in bits[32:37]:
                tc = (tc << 1) | int(b)
            entry: dict[str, Any] = {
                "sample_start": idx,
                "df": df,
                "icao24": f"{icao:06X}",
                "type_code": tc,
                "crc_ok": True,
                "bits": bits,
            }
            if 1 <= tc <= _TC_IDENT_MAX:
                chars: list[str] = []
                for c_i in range(8):
                    val = 0
                    for b in bits[40 + 6 * c_i : 46 + 6 * c_i]:
                        val = (val << 1) | int(b)
                    chars.append(_AIS_CALLSIGN_CHARSET[val] if val < len(_AIS_CALLSIGN_CHARSET) else " ")
                entry["callsign"] = "".join(chars).strip()
            decoded.append(entry)
    decoded.sort(key=lambda item: int(item["sample_start"]))
    return decoded
