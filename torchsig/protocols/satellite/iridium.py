"""Iridium L-band Ring Alert (`1626.270833 MHz`, `25 ksym/s` QPSK + `RRC alpha=0.4`) emitter and decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

__all__ = [
    "IRIDIUM_RA_CARRIER_HZ",
    "IRIDIUM_SYMBOL_RATE_HZ",
    "IridiumRingAlertConfig",
    "IridiumRingAlertEmitter",
    "decode_iridium_ring_alert",
]

IRIDIUM_RA_CARRIER_HZ = 1_626_270_833.0
IRIDIUM_SYMBOL_RATE_HZ = 25_000.0
IRIDIUM_RRC_ROLLOFF = 0.4
_UW_SYMBOLS = np.array([1, 1, -1, 1, -1, -1, 1, -1, -1, -1, 1, 1], dtype=np.complex128)  # 12-symbol BPSK unique word
_QPSK_MAP = (
    (1.0 + 1.0j) / math.sqrt(2.0),
    (-1.0 + 1.0j) / math.sqrt(2.0),
    (1.0 - 1.0j) / math.sqrt(2.0),
    (-1.0 - 1.0j) / math.sqrt(2.0),
)
_QPSK_CONSTELLATION = np.asarray(_QPSK_MAP, dtype=np.complex128)
_TAU_ZERO_EPS = 1e-12
_RRC_SINGULARITY_EPS = 1e-9
_IRIDIUM_MIN_SPS = 2
_IRIDIUM_MIN_DATA_SYMS = 16
_IRIDIUM_MIN_BYTES = 4


def _rrc_taps(rolloff: float, sps: int, span_symbols: int = 8) -> np.ndarray:
    """Root-raised-cosine FIR taps normalized for unit passband energy."""
    n_taps = span_symbols * sps + 1
    half = n_taps // 2
    t = (np.arange(n_taps, dtype=np.float64) - half) / float(sps)
    h = np.zeros(n_taps, dtype=np.float64)
    a = float(rolloff)
    for idx, tau in enumerate(t):
        if abs(tau) < _TAU_ZERO_EPS:
            h[idx] = 1.0 - a + (4.0 * a / math.pi)
        elif a > 0.0 and abs(abs(4.0 * a * tau) - 1.0) < _RRC_SINGULARITY_EPS:
            h[idx] = (a / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * a))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * a))
            )
        else:
            num = math.sin(math.pi * tau * (1.0 - a)) + 4.0 * a * tau * math.cos(math.pi * tau * (1.0 + a))
            den = math.pi * tau * (1.0 - (4.0 * a * tau) ** 2)
            h[idx] = num / den
    h /= math.sqrt(float(np.sum(h**2)))
    return h


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= int(byte) << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def _encode_ring_alert_symbols(payload: bytes) -> np.ndarray:
    body = bytes([len(payload) & 0xFF]) + payload + _crc16_ccitt(payload).to_bytes(2, "big")
    syms: list[complex] = [
        _QPSK_MAP[(int(byte) >> shift) & 0x3]
        for byte in body
        for shift in (6, 4, 2, 0)
    ]
    return np.asarray(syms, dtype=np.complex128)


@dataclass(frozen=True)
class IridiumRingAlertConfig:
    """Configuration for `IridiumRingAlertEmitter`."""

    beam_id: int = 17
    payload: bytes = b"IRIDIUM_RA_PAGE_01"
    burst_period_s: float = 0.09
    native_sample_rate_hz: float = 200_000.0
    center_freq_hz: float = IRIDIUM_RA_CARRIER_HZ
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.9
    noise_std: float = 0.005


class IridiumRingAlertEmitter:
    """Stateful Iridium L-band Ring Alert burst emitter (`25 ksym/s` QPSK + `RRC alpha=0.4`)."""

    def __init__(self, emitter_id: str, config: IridiumRingAlertConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or IridiumRingAlertConfig()
        self.native_sample_rate_hz = float(self.config.native_sample_rate_hz)
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._sps = round(self.native_sample_rate_hz / IRIDIUM_SYMBOL_RATE_HZ)
        if not math.isclose(self._sps * IRIDIUM_SYMBOL_RATE_HZ, self.native_sample_rate_hz, abs_tol=1e-6):
            raise ValueError("IridiumRingAlertEmitter requires native_sample_rate_hz = k * 25_000 Hz")
        self._rrc = _rrc_taps(IRIDIUM_RRC_ROLLOFF, self._sps, span_symbols=8)
        self._cw_syms = 64
        self._data_syms = _encode_ring_alert_symbols(self.config.payload)
        self._burst_iq = self._build_burst()
        self._lead_samples = max(64, round(0.004 * self.native_sample_rate_hz))
        self._period_samples = max(
            self._burst_iq.size + 16 * self._sps,
            round(self.config.burst_period_s * self.native_sample_rate_hz),
        )

    def _build_burst(self) -> np.ndarray:
        cw = np.ones(self._cw_syms, dtype=np.complex128)
        all_syms = np.concatenate([cw, _UW_SYMBOLS, self._data_syms])
        upsampled = np.zeros(all_syms.size * self._sps, dtype=np.complex128)
        upsampled[:: self._sps] = all_syms
        return np.convolve(upsampled, self._rrc, mode="full") * math.sqrt(float(self._sps))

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
        """Render ``[start_sample, start_sample + num_samples)`` of Iridium Ring Alert bursts."""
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
                    event_id=f"{self.emitter_id}_ra{k}",
                    emitter_id=self.emitter_id,
                    kind="iridium_ring_alert",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={"beam_id": int(self.config.beam_id), "burst_index": k},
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


def decode_iridium_ring_alert(iq: np.ndarray, sample_rate_hz: float) -> list[dict[str, Any]]:
    """Independent RRC matched-filter + CW CFO recovery + UW-synchronized Iridium QPSK decoder."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    sps = round(float(sample_rate_hz) / IRIDIUM_SYMBOL_RATE_HZ)
    if sps < _IRIDIUM_MIN_SPS:
        raise ValueError("Sample rate too low for Iridium Ring Alert")
    rrc = _rrc_taps(IRIDIUM_RRC_ROLLOFF, sps, span_symbols=8)
    mf = np.convolve(sig, rrc[::-1], mode="same") / math.sqrt(float(sps))

    env = np.abs(mf)
    thr = max(float(np.max(env)) * 0.4, 1e-4)
    active = env > thr
    uw_len = _UW_SYMBOLS.size
    min_burst_len = (64 + uw_len + 16) * sps
    results: list[dict[str, Any]] = []
    idx = 0
    while idx < mf.size:
        if not active[idx]:
            idx += 1
            continue
        start = idx
        while idx < mf.size and (active[idx] or (idx + 3 * sps < mf.size and np.any(active[idx : idx + 3 * sps]))):
            idx += 1
        end = idx
        if end - start < min_burst_len:
            continue
        seg = mf[start:end]
        # Estimate coarse CFO across CW preamble interior
        cw_slice = seg[12 * sps : 52 * sps]
        dphi_mean = float(np.angle(np.vdot(cw_slice[:-1], cw_slice[1:])))
        t_seg = np.arange(seg.size, dtype=np.float64)
        seg_corr = seg * np.exp(-1j * dphi_mean * t_seg)

        best_uw_pos = -1
        best_uw_corr = 0.0 + 0.0j
        for pos in range(40 * sps, min(seg_corr.size - uw_len * sps - 16 * sps, 90 * sps)):
            syms_cand = seg_corr[pos : pos + uw_len * sps : sps]
            cval = complex(np.vdot(_UW_SYMBOLS, syms_cand))
            if abs(cval) > abs(best_uw_corr):
                best_uw_corr = cval
                best_uw_pos = pos
        if best_uw_pos < 0:
            continue

        # Normalize complex rotation from unique word correlation
        phase_ref = best_uw_corr / max(1e-12, abs(best_uw_corr))
        data_start = best_uw_pos + uw_len * sps
        data_syms = seg_corr[data_start::sps] * np.conj(phase_ref)
        if data_syms.size < _IRIDIUM_MIN_DATA_SYMS:
            continue
        # Demap QPSK symbols to byte sequence (length byte + payload + 2-byte CRC-16)
        dists = np.abs(data_syms[:, None] - _QPSK_CONSTELLATION[None, :])
        dibits = np.argmin(dists, axis=1)
        n_bytes = dibits.size // 4
        raw_bytes = bytearray(n_bytes)
        for b_i in range(n_bytes):
            raw_bytes[b_i] = (
                ((int(dibits[4 * b_i]) & 0x3) << 6)
                | ((int(dibits[4 * b_i + 1]) & 0x3) << 4)
                | ((int(dibits[4 * b_i + 2]) & 0x3) << 2)
                | (int(dibits[4 * b_i + 3]) & 0x3)
            )
        if n_bytes < _IRIDIUM_MIN_BYTES:
            continue
        pay_len = int(raw_bytes[0])
        if 1 + pay_len + 2 > len(raw_bytes):
            continue
        rx_payload = bytes(raw_bytes[1 : 1 + pay_len])
        rx_crc = int.from_bytes(raw_bytes[1 + pay_len : 3 + pay_len], "big")
        calc_crc = _crc16_ccitt(rx_payload)
        if rx_crc == calc_crc:
            results.append(
                {
                    "sample_start": start,
                    "cfo_hz_est": dphi_mean * float(sample_rate_hz) / (2.0 * math.pi),
                    "payload": rx_payload,
                    "crc_ok": True,
                }
            )
    return results
