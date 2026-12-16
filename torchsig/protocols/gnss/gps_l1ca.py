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
    "GPSL1CAConfig",
    "GPSL1CAEmitter",
    "acquire_gps_l1ca",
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
        # Build deterministic LNAV bit sequence prefixed by 0x8B TLM preamble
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
