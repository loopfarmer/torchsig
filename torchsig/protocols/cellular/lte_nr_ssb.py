"""3GPP TS 38.211 5G NR Synchronization Signal Block (SSB) PSS/SSS emitter and PCI detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

__all__ = [
    "NR_SSB_DEFAULT_CARRIER_HZ",
    "NR_SSB_SCS_HZ",
    "NRSSBConfig",
    "NRSSBEmitter",
    "detect_nr_ssb_pci",
    "generate_nr_pss",
    "generate_nr_sss",
]

NR_SSB_DEFAULT_CARRIER_HZ = 3_500_000_000.0
NR_SSB_SCS_HZ = 15_000.0
_SSB_LEN_SEQ = 127
_SSB_SUBCARRIER_OFFSET = 56  # k = 56..182 inside 240 SSB subcarriers
_N_ID_2_COUNT = 3
_N_ID_1_COUNT = 336
_N_FFT = 256
_CP_LEN = 18  # uniform ~4.69 us CP -> clean symbol spacing at 3.84 MS/s
_MIN_CHANNEL_MAG = 1e-12


def generate_nr_pss(n_id_2: int) -> np.ndarray:
    """Generate 3GPP TS 38.211 §7.4.2.2 127-length BPSK PSS sequence (`N_ID_2 in {0, 1, 2}`)."""
    n2 = int(n_id_2)
    if n2 not in (0, 1, 2):
        raise ValueError(f"N_ID_2 must be in {{0, 1, 2}}; got {n_id_2}")
    x = np.zeros(_SSB_LEN_SEQ, dtype=np.int64)
    x[:7] = [0, 1, 1, 0, 1, 1, 1]
    for i in range(_SSB_LEN_SEQ - 7):
        x[i + 7] = (x[i + 4] + x[i]) % 2
    n = np.arange(_SSB_LEN_SEQ, dtype=np.int64)
    m = (n + 43 * n2) % _SSB_LEN_SEQ
    return (1.0 - 2.0 * x[m]).astype(np.float64)


def generate_nr_sss(n_id_1: int, n_id_2: int) -> np.ndarray:
    """Generate 3GPP TS 38.211 §7.4.2.3 127-length Gold SSS sequence (`N_ID_1 in 0..335`, `N_ID_2 in 0..2`)."""
    n1 = int(n_id_1)
    n2 = int(n_id_2)
    if not (0 <= n1 < _N_ID_1_COUNT):
        raise ValueError(f"N_ID_1 must be in 0..335; got {n_id_1}")
    if n2 not in (0, 1, 2):
        raise ValueError(f"N_ID_2 must be in {{0, 1, 2}}; got {n_id_2}")

    x0 = np.zeros(_SSB_LEN_SEQ, dtype=np.int64)
    x1 = np.zeros(_SSB_LEN_SEQ, dtype=np.int64)
    x0[:7] = [1, 0, 0, 0, 0, 0, 0]
    x1[:7] = [1, 0, 0, 0, 0, 0, 0]
    for i in range(_SSB_LEN_SEQ - 7):
        x0[i + 7] = (x0[i + 4] + x0[i]) % 2
        x1[i + 7] = (x1[i + 1] + x1[i]) % 2

    m0 = 15 * (n1 // 112) + 5 * n2
    m1 = n1 % 112
    n = np.arange(_SSB_LEN_SEQ, dtype=np.int64)
    return ((1.0 - 2.0 * x0[(n + m0) % _SSB_LEN_SEQ]) * (1.0 - 2.0 * x1[(n + m1) % _SSB_LEN_SEQ])).astype(np.float64)


def _ssb_bins() -> np.ndarray:
    """Return FFT bin indices corresponding to the 240 centered SSB subcarriers in a 256-pt FFT."""
    # Map k = 0..239 symmetrically around DC (-120..-1, +1..+120) so bin 0 stays clean DC
    neg = (_N_FFT + np.arange(-120, 0)) % _N_FFT
    pos = np.arange(1, 121)
    return np.concatenate([neg, pos])


def _ofdm_symbol_from_grid(subcarriers_240: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    bins = _ssb_bins()
    freq = np.zeros(_N_FFT, dtype=np.complex128)
    freq[bins] = subcarriers_240
    time_no_cp = np.fft.ifft(freq) * math.sqrt(_N_FFT)
    cp = time_no_cp[-_CP_LEN:]
    sym = np.concatenate([cp, time_no_cp])
    if normalize:
        rms = math.sqrt(float(np.mean(np.abs(sym) ** 2)))
        if rms > 0:
            sym /= rms
    return sym


@dataclass(frozen=True)
class NRSSBConfig:
    """Configuration for `NRSSBEmitter` (`3GPP TS 38.211` 4-symbol SSB)."""

    n_id_1: int = 48
    n_id_2: int = 1  # PCI = 3*48 + 1 = 145
    ssb_period_s: float = 0.01
    scs_hz: float = NR_SSB_SCS_HZ
    center_freq_hz: float = NR_SSB_DEFAULT_CARRIER_HZ
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.85
    noise_std: float = 0.005

    @property
    def pci(self) -> int:
        """Physical Cell Identity ``3 * N_ID_1 + N_ID_2`` (`0..1007`)."""
        return 3 * int(self.n_id_1) + int(self.n_id_2)


class NRSSBEmitter:
    """Stateful 3GPP 5G NR 4-symbol SSB emitter (`PSS` + `PBCH` + `SSS` + `PBCH`)."""

    def __init__(self, emitter_id: str, config: NRSSBConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or NRSSBConfig()
        self.native_sample_rate_hz = float(_N_FFT * self.config.scs_hz)  # 3.84 MS/s for 15 kHz SCS
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._ssb_iq = self._build_ssb_burst()
        self._lead_samples = _N_FFT
        self._period_samples = max(
            self._ssb_iq.size + _N_FFT,
            round(self.config.ssb_period_s * self.native_sample_rate_hz),
        )

    def _build_ssb_burst(self) -> np.ndarray:
        rng = np.random.default_rng(derive_seed(38211, "pbch", self.emitter_id, self.config.pci))
        pss = generate_nr_pss(self.config.n_id_2)
        sss = generate_nr_sss(self.config.n_id_1, self.config.n_id_2)
        qpsk = np.asarray([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)

        def _pbch_grid() -> np.ndarray:
            return qpsk[rng.integers(0, 4, size=240)]

        # Symbol 0: PSS on centered 127 subcarriers (56..182)
        grid0 = np.zeros(240, dtype=np.complex128)
        grid0[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ] = pss

        # Symbol 1: PBCH
        grid1 = _pbch_grid()

        # Symbol 2: PBCH outer subcarriers + SSS on k=56..182
        grid2 = _pbch_grid()
        grid2[48:_SSB_SUBCARRIER_OFFSET] = 0.0
        grid2[_SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ : 192] = 0.0
        grid2[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ] = sss

        # Symbol 3: PBCH
        grid3 = _pbch_grid()

        return np.concatenate(
            [
                _ofdm_symbol_from_grid(grid0),
                _ofdm_symbol_from_grid(grid1),
                _ofdm_symbol_from_grid(grid2),
                _ofdm_symbol_from_grid(grid3),
            ]
        )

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
        """Render ``[start_sample, start_sample + num_samples)`` of periodic 5G NR SSBs."""
        if num_samples <= 0:
            return np.empty(0, dtype=np.complex64), state, []

        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]

        sig = np.zeros(num_samples, dtype=np.complex128)
        burst_len = self._ssb_iq.size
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
            sig[ov_start - start_sample : ov_end - start_sample] += self._ssb_iq[ov_start - b_start : ov_end - b_start]
            ev_span = clock.sample_interval_to_ticks(ov_start, ov_end - ov_start, self.native_sample_rate_hz)
            events.append(
                EventRecord(
                    event_id=f"{self.emitter_id}_ssb{k}",
                    emitter_id=self.emitter_id,
                    kind="nr_ssb_burst",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={
                        "n_id_1": int(self.config.n_id_1),
                        "n_id_2": int(self.config.n_id_2),
                        "pci": int(self.config.pci),
                        "burst_index": k,
                    },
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


def detect_nr_ssb_pci(
    iq: np.ndarray,
    sample_rate_hz: float,
    *,
    scs_hz: float = NR_SSB_SCS_HZ,
) -> dict[str, Any]:
    """Independent time/frequency PSS + Gold SSS detector recovering ``(n_id_2, n_id_1, pci)``."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    expected_fs = _N_FFT * float(scs_hz)
    if not math.isclose(float(sample_rate_hz), expected_fs, rel_tol=1e-6, abs_tol=1.0):
        raise ValueError(f"detect_nr_ssb_pci expects sample_rate_hz={expected_fs}, got {sample_rate_hz}")

    sym_len = _N_FFT + _CP_LEN
    if sig.size < 4 * sym_len:
        raise ValueError("Signal too short to hold one 4-symbol NR SSB")

    # Correlate against each N_ID_2 PSS time-domain waveform
    pss_refs = []
    for n2 in range(_N_ID_2_COUNT):
        g = np.zeros(240, dtype=np.complex128)
        g[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ] = generate_nr_pss(n2)
        pss_refs.append(_ofdm_symbol_from_grid(g))

    best_n2 = 0
    best_pos = 0
    best_score = -1.0
    for n2, ref in enumerate(pss_refs):
        # Match full OFDM symbol with cyclic prefix
        corr = np.abs(np.correlate(sig, ref, mode="valid"))
        pk_idx = int(np.argmax(corr))
        pk_val = float(corr[pk_idx])
        if pk_val > best_score:
            best_score = pk_val
            best_n2 = n2
            best_pos = pk_idx

    # Check if detected PSS fits full 4-symbol SSB; extract symbol 0 (PSS) & symbol 2 (SSS)
    bins = _ssb_bins()[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ]
    pss_sym = sig[best_pos + _CP_LEN : best_pos + _CP_LEN + _N_FFT]
    sss_offset = best_pos + 2 * sym_len
    if sss_offset + sym_len > sig.size:
        raise ValueError("Detected PSS near end of capture before symbol 2 SSS")
    sss_sym = sig[sss_offset + _CP_LEN : sss_offset + _CP_LEN + _N_FFT]

    y_pss = np.fft.fft(pss_sym)[bins]
    y_sss = np.fft.fft(sss_sym)[bins]
    # Channel/phase equalization across identical 127 subcarriers using detected PSS
    pss_seq = generate_nr_pss(best_n2)
    h_est = y_pss / pss_seq
    y_sss_eq = y_sss / np.where(np.abs(h_est) > _MIN_CHANNEL_MAG, h_est, 1.0)

    sss_scores = np.array(
        [float(np.real(np.vdot(generate_nr_sss(n1, best_n2), y_sss_eq))) for n1 in range(_N_ID_1_COUNT)],
        dtype=np.float64,
    )
    best_n1 = int(np.argmax(sss_scores))
    sss_peak = float(sss_scores[best_n1])
    sss_med = max(1e-12, float(np.median(np.abs(sss_scores))))
    return {
        "sample_start": best_pos,
        "n_id_2": best_n2,
        "n_id_1": best_n1,
        "pci": 3 * best_n1 + best_n2,
        "pss_corr_peak": best_score,
        "sss_peak_to_median_db": 20.0 * math.log10(max(1e-12, abs(sss_peak)) / sss_med),
    }
