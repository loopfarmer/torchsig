"""IS-GPS-200 GPS L1 C/A Gold-code generator, continuous emitter, and FFT acquisition verifier."""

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
    "GPS_L1CA_CHIP_RATE_HZ",
    "GPS_L1CA_CODE_LEN",
    "GPS_L1_CARRIER_HZ",
    "GPSConstellationEmitter",
    "GPSL1CAConfig",
    "GPSL1CAEmitter",
    "acquire_gps_l1ca",
    "build_lnav_subframe_1",
    "encode_lnav_word_30",
    "generate_ca_code",
]

GPS_L1_CARRIER_HZ = 1_575_420_000.0
GPS_L1CA_CHIP_RATE_HZ = 1_023_000.0
GPS_L1CA_CODE_LEN = 1023
GPS_L1CA_NAV_BIT_HZ = 50.0
_TLM_PREAMBLE = (1, 0, 0, 0, 1, 0, 1, 1)  # 0x8B

# IS-GPS-200 Table 3-Ia G2 phase-selector taps (1-indexed) for PRNs 1..32
_G2_TAPS: dict[int, tuple[int, int]] = {
    1: (2, 6),
    2: (3, 7),
    3: (4, 8),
    4: (5, 9),
    5: (1, 9),
    6: (2, 10),
    7: (1, 8),
    8: (2, 9),
    9: (3, 10),
    10: (2, 3),
    11: (3, 4),
    12: (5, 6),
    13: (6, 7),
    14: (7, 8),
    15: (8, 9),
    16: (9, 10),
    17: (1, 4),
    18: (2, 5),
    19: (3, 6),
    20: (4, 7),
    21: (5, 8),
    22: (6, 9),
    23: (1, 3),
    24: (4, 6),
    25: (5, 7),
    26: (6, 8),
    27: (7, 9),
    28: (8, 10),
    29: (1, 6),
    30: (2, 7),
    31: (3, 8),
    32: (4, 9),
}


def generate_ca_bits(prn: int) -> np.ndarray:
    """Return 1023 binary `{0, 1}` IS-GPS-200 C/A chips for satellite PRN `1..32`."""
    prn_i = int(prn)
    if prn_i not in _G2_TAPS:
        raise ValueError(f"Unsupported GPS L1 C/A PRN {prn}; expected integer in 1..32")
    s1, s2 = _G2_TAPS[prn_i]
    g1 = [1] * 10
    g2 = [1] * 10
    chips = np.empty(GPS_L1CA_CODE_LEN, dtype=np.uint8)
    for idx in range(GPS_L1CA_CODE_LEN):
        chips[idx] = g1[9] ^ g2[s1 - 1] ^ g2[s2 - 1]
        fb1 = g1[2] ^ g1[9]
        fb2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1 = [fb1, *g1[:-1]]
        g2 = [fb2, *g2[:-1]]
    return chips


def generate_ca_code(prn: int) -> np.ndarray:
    """Return BPSK `float64` C/A spreading chips in `{+1.0, -1.0}` (`0 -> +1`, `1 -> -1`)."""
    bits = generate_ca_bits(prn)
    return np.where(bits == 0, 1.0, -1.0).astype(np.float64)


@dataclass(frozen=True)
class GPSL1CAConfig:
    """Configuration for a continuous IS-GPS-200 GPS L1 C/A navigation signal."""

    emitter_id: str
    prn: int = 1
    center_freq_hz: float = GPS_L1_CARRIER_HZ
    native_sample_rate_hz: float = 4_092_000.0
    doppler_hz: float = 0.0
    code_phase_chips: float = 0.0
    amplitude: float = 1.0
    use_valid_lnav: bool = True
    emit_epoch_events: bool = True
    lnav_seed: int = 2026

    def __post_init__(self) -> None:
        """Validate GPS L1 C/A parameters."""
        if not self.emitter_id or not self.emitter_id.strip():
            raise ValueError("emitter_id must be non-empty")
        if int(self.prn) not in _G2_TAPS:
            raise ValueError("prn must be in 1..32")
        if self.native_sample_rate_hz <= 0.0:
            raise ValueError("native_sample_rate_hz must be positive")
        if self.amplitude <= 0.0:
            raise ValueError("amplitude must be positive")


class GPSL1CAEmitter:
    """Stateful continuous GPS L1 C/A emitter implementing ``StatefulEmitter``."""

    def __init__(self, config: GPSL1CAConfig) -> None:
        self.config = config
        self.emitter_id = config.emitter_id
        self.native_sample_rate_hz = float(config.native_sample_rate_hz)
        self.center_freq_hz = float(config.center_freq_hz)
        self._chips = generate_ca_code(config.prn)
        # L1 carrier Doppler compresses/stretches the 1.023 Mchip/s code clock proportionally
        self._chip_rate_hz = GPS_L1CA_CHIP_RATE_HZ * (1.0 + float(config.doppler_hz) / GPS_L1_CARRIER_HZ)
        # Build deterministic LNAV bit sequence prefixed by valid parity-checked IS-GPS-200 Subframe 1
        if config.use_valid_lnav:
            sf_bits = build_lnav_subframe_1(tow_count=12345, prn=int(config.prn))
            self._nav_bits = np.where(sf_bits == 0, 1.0, -1.0)
        else:
            rng = np.random.default_rng(derive_seed(config.lnav_seed, "lnav", config.emitter_id, config.prn))
            rest = rng.integers(0, 2, size=512, dtype=np.int64)
            self._nav_bits = np.where(np.concatenate([np.asarray(_TLM_PREAMBLE, dtype=np.int64), rest]) == 0, 1.0, -1.0)

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Create zero-sample initial carrier-Doppler NCO and epoch state."""
        _ = seed
        return {"carrier_acc": PhaseAccumulator(0.0).snapshot()}

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render exact sample-indexed GPS L1 C/A baseband IQ over ``[start_sample, start_sample + num_samples)``."""
        if start_sample < 0 or num_samples < 0:
            raise ValueError("start_sample and num_samples must be non-negative")
        if num_samples == 0:
            return np.empty(0, dtype=np.complex64), state, []

        idx = np.arange(start_sample, start_sample + num_samples, dtype=np.float64)
        total_chips = float(self.config.code_phase_chips) + idx * (self._chip_rate_hz / self.native_sample_rate_hz)
        chip_indices = np.floor(total_chips).astype(np.int64)
        epoch_indices = np.floor_divide(chip_indices, GPS_L1CA_CODE_LEN)
        code_vals = self._chips[np.mod(chip_indices, GPS_L1CA_CODE_LEN)]

        # 20 C/A epochs (20 ms) per 50 bps LNAV navigation data bit
        bit_indices = np.floor_divide(epoch_indices, 20)
        nav_vals = self._nav_bits[np.mod(bit_indices, self._nav_bits.size)]

        carrier_acc = PhaseAccumulator()
        carrier_acc.restore(state["carrier_acc"])
        osc = carrier_acc.advance_complex(num_samples, float(self.config.doppler_hz), self.native_sample_rate_hz, dtype=np.complex128)
        iq = (float(self.config.amplitude) * code_vals * nav_vals * osc).astype(np.complex64)

        events: list[EventRecord] = []
        if self.config.emit_epoch_events:
            ep_start = int(epoch_indices[0])
            ep_end = int(epoch_indices[-1])
            block_ticks = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)
            for ep in range(ep_start, ep_end + 1):
                s_begin = max(0.0, (float(ep * GPS_L1CA_CODE_LEN) - float(self.config.code_phase_chips)) * (self.native_sample_rate_hz / self._chip_rate_hz))
                s_finish = max(s_begin + 1.0, (float((ep + 1) * GPS_L1CA_CODE_LEN) - float(self.config.code_phase_chips)) * (self.native_sample_rate_hz / self._chip_rate_hz))
                i0 = max(start_sample, round(s_begin))
                i1 = min(start_sample + num_samples, round(s_finish))
                if i1 <= i0:
                    continue
                ev_span = clock.sample_interval_to_ticks(i0, i1 - i0, self.native_sample_rate_hz)
                events.append(
                    EventRecord(
                        event_id=f"{self.emitter_id}_prn{self.config.prn}_ep{ep}",
                        emitter_id=self.emitter_id,
                        kind="gps_l1ca_epoch",
                        start_tick=ev_span.start,
                        stop_tick=ev_span.stop,
                        partial_left=ev_span.start <= block_ticks.start and round(s_begin) < start_sample,
                        partial_right=ev_span.stop >= block_ticks.stop and round(s_finish) > start_sample + num_samples,
                        metadata={"prn": int(self.config.prn), "epoch_index": ep, "nav_bit_index": ep // 20},
                    )
                )

        next_state = {"carrier_acc": carrier_acc.snapshot()}
        return iq, next_state, events


def acquire_gps_l1ca(
    iq: np.ndarray,
    sample_rate_hz: float,
    prn: int,
    *,
    doppler_grid_hz: Sequence[float] | None = None,
    coherent_ms: int = 4,
) -> dict[str, float]:
    """Independent FFT parallel code-phase / Doppler acquisition verifier reading only IQ."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    n_1ms = round(1e-3 * float(sample_rate_hz))
    n_use = min(sig.size, n_1ms * max(1, int(coherent_ms)))
    n_ms_used = max(1, n_use // n_1ms)
    n_tot = n_ms_used * n_1ms
    if n_tot < n_1ms:
        raise ValueError("Need at least 1 ms of samples for GPS L1 C/A acquisition")
    seg = sig[:n_tot]

    chips = generate_ca_code(prn)
    idx_1ms = np.arange(n_1ms, dtype=np.float64)
    local_code = chips[np.mod(np.floor(idx_1ms * (GPS_L1CA_CHIP_RATE_HZ / float(sample_rate_hz))).astype(np.int64), GPS_L1CA_CODE_LEN)]
    local_fft_conj = np.conj(np.fft.fft(local_code))

    grid = np.arange(-5000.0, 5001.0, 250.0) if doppler_grid_hz is None else np.asarray(doppler_grid_hz, dtype=np.float64)
    t_all = np.arange(n_tot, dtype=np.float64) / float(sample_rate_hz)

    best_peak = -1.0
    best_doppler = 0.0
    best_sample_lag = 0
    all_peaks: list[np.ndarray] = []
    for fd in grid:
        wiped = seg * np.exp(-2j * np.pi * float(fd) * t_all)
        blocks = wiped.reshape(n_ms_used, n_1ms)
        coh = np.sum(blocks, axis=0)
        corr = np.abs(np.fft.ifft(np.fft.fft(coh) * local_fft_conj))
        all_peaks.append(corr)
        pk_idx = int(np.argmax(corr))
        pk_val = float(corr[pk_idx])
        if pk_val > best_peak:
            best_peak = pk_val
            best_doppler = float(fd)
            best_sample_lag = pk_idx

    flat = np.concatenate(all_peaks)
    med = max(1e-18, float(np.median(flat)))
    peak_to_med_db = 20.0 * math.log10(max(1e-18, best_peak) / med)
    # Positive lag index corresponds to delay -> initial code_phase = (N - lag) % N -> chips
    code_phase_chips = ((n_1ms - best_sample_lag) % n_1ms) * (GPS_L1CA_CHIP_RATE_HZ / float(sample_rate_hz))
    code_phase_chips %= GPS_L1CA_CODE_LEN
    return {
        "code_phase_chips": float(code_phase_chips),
        "doppler_hz": best_doppler,
        "peak_to_median_db": peak_to_med_db,
        "peak_value": best_peak,
    }


def _solve_zero_parity_bits(data22: int, d29_prev: int, d30_prev: int) -> int:
    """Solve bits 23..24 of a 24-bit LNAV source word so transmitted D29=0 and D30=0."""
    for tail2 in range(4):
        cand = ((int(data22) & 0x3FFFFF) << 2) | tail2
        word = encode_lnav_word_30(cand, d29_prev=d29_prev, d30_prev=d30_prev)
        if int(word[28]) == 0 and int(word[29]) == 0:
            return cand
    raise AssertionError("Failed to zero LNAV word bits 29..30")


def encode_lnav_word_30(
    data24: int,
    *,
    d29_prev: int = 0,
    d30_prev: int = 0,
) -> np.ndarray:
    """Encode a 24-bit IS-GPS-200 LNAV source word into a 30-bit parity-checked transmitted word."""
    d29_s = int(d29_prev) & 1
    d30_s = int(d30_prev) & 1
    # 1-indexed source bits d[1..24] where d[1] is MSB
    d = [0, *(((int(data24) >> (23 - idx)) & 1) for idx in range(24))]
    d25 = d29_s ^ d[1] ^ d[2] ^ d[3] ^ d[5] ^ d[6] ^ d[10] ^ d[11] ^ d[12] ^ d[13] ^ d[14] ^ d[17] ^ d[18] ^ d[20] ^ d[23]
    d26 = d30_s ^ d[2] ^ d[3] ^ d[4] ^ d[6] ^ d[7] ^ d[11] ^ d[12] ^ d[13] ^ d[14] ^ d[15] ^ d[18] ^ d[19] ^ d[21] ^ d[24]
    d27 = d29_s ^ d[1] ^ d[3] ^ d[4] ^ d[5] ^ d[7] ^ d[8] ^ d[12] ^ d[13] ^ d[14] ^ d[15] ^ d[16] ^ d[19] ^ d[20] ^ d[22]
    d28 = d30_s ^ d[2] ^ d[4] ^ d[5] ^ d[6] ^ d[8] ^ d[9] ^ d[13] ^ d[14] ^ d[15] ^ d[16] ^ d[17] ^ d[20] ^ d[21] ^ d[23]
    d29 = d30_s ^ d[1] ^ d[3] ^ d[5] ^ d[6] ^ d[7] ^ d[9] ^ d[10] ^ d[14] ^ d[15] ^ d[16] ^ d[17] ^ d[18] ^ d[21] ^ d[22] ^ d[24]
    d30 = d29_s ^ d[3] ^ d[5] ^ d[6] ^ d[8] ^ d[9] ^ d[10] ^ d[11] ^ d[13] ^ d[15] ^ d[19] ^ d[22] ^ d[23] ^ d[24]
    tx_data = [d[idx] ^ d30_s for idx in range(1, 25)]
    return np.asarray([*tx_data, d25, d26, d27, d28, d29, d30], dtype=np.uint8)


def build_lnav_subframe_1(*, tow_count: int = 12345, prn: int = 1, week_number: int = 2345) -> np.ndarray:
    """Build a 300-bit IS-GPS-200 Subframe 1 (TLM + HOW + Words 3..10) with valid Hamming parity."""
    words: list[np.ndarray] = []
    # Word 1: TLM (8-bit preamble 0x8B, 14-bit TLM message, 2 reserved zeros)
    w1_data24 = (0x8B << 16) | 0x0000
    w1 = encode_lnav_word_30(w1_data24, d29_prev=0, d30_prev=0)
    words.append(w1)

    # Word 2: HOW (17-bit TOW truncated count, alert=0, anti-spoof=0, subframe_id=1, 2 parity-zero bits)
    how22 = ((int(tow_count) & 0x1FFFF) << 5) | (0 << 4) | (0 << 3) | 1
    w2_data24 = _solve_zero_parity_bits(how22, int(w1[28]), int(w1[29]))
    w2 = encode_lnav_word_30(w2_data24, d29_prev=int(w1[28]), d30_prev=int(w1[29]))
    words.append(w2)

    # Words 3..9: Subframe 1 clock/health parameters
    d29, d30 = int(w2[28]), int(w2[29])
    w3_data24 = ((int(week_number) & 0x3FF) << 14) | (1 << 12) | (0 << 8) | ((int(prn) & 0x3F) << 2)
    payload_words = [
        w3_data24,
        0x120000,
        0x000000,
        0x000000,
        0x000000,
        ((int(prn) & 0xFF) << 16) | 0x0400,
        0x000000,
    ]
    for data24 in payload_words:
        w = encode_lnav_word_30(data24, d29_prev=d29, d30_prev=d30)
        words.append(w)
        d29, d30 = int(w[28]), int(w[29])

    # Word 10: parity-zeroing trailer so next subframe TLM starts with D29*=0, D30*=0
    w10_data24 = _solve_zero_parity_bits(0x000000, d29, d30)
    words.append(encode_lnav_word_30(w10_data24, d29_prev=d29, d30_prev=d30))
    return np.concatenate(words)


class GPSConstellationEmitter:
    """Coherent multi-SV GPS L1 C/A constellation combiner implementing ``StatefulEmitter``."""

    def __init__(
        self,
        emitter_id: str,
        satellites: Sequence[GPSL1CAConfig],
    ) -> None:
        if not satellites:
            raise ValueError("GPSConstellationEmitter requires at least one satellite")
        self.emitter_id = str(emitter_id)
        self._sats = [GPSL1CAEmitter(cfg) for cfg in satellites]
        self.native_sample_rate_hz = float(self._sats[0].native_sample_rate_hz)
        self.center_freq_hz = float(self._sats[0].center_freq_hz)
        for sat in self._sats[1:]:
            if not math.isclose(sat.native_sample_rate_hz, self.native_sample_rate_hz, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError("All constellation satellites must share native_sample_rate_hz")
            if not math.isclose(sat.center_freq_hz, self.center_freq_hz, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError("All constellation satellites must share center_freq_hz")

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Build per-SV initial states."""
        return {"sat_states": [sat.initial_state(seed) for sat in self._sats]}

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render coherent sum of all GPS L1 C/A satellites over ``[start_sample, start_sample + num_samples)``."""
        acc = np.zeros(num_samples, dtype=np.complex128)
        next_states: list[dict[str, Any]] = []
        events: list[EventRecord] = []
        for sat, st in zip(self._sats, state["sat_states"], strict=True):
            iq_s, st_next, evs = sat.render_block(start_sample, num_samples, st, clock)
            acc += iq_s.astype(np.complex128)
            next_states.append(st_next)
            events.extend(evs)
        return acc.astype(np.complex64), {"sat_states": next_states}, events
