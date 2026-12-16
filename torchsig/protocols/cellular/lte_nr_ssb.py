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
    "NR_SSB_SAMPLE_RATE_HZ",
    "NR_SSB_SCS_HZ",
    "NRSSBConfig",
    "NRSSBEmitter",
    "detect_nr_ssb_pci",
    "generate_nr_pbch_dmrs",
    "generate_nr_pss",
    "generate_nr_sss",
]

NR_SSB_DEFAULT_CARRIER_HZ = 3_500_000_000.0
NR_SSB_SCS_HZ = 30_000.0
NR_SSB_SAMPLE_RATE_HZ = 7_680_000.0
_SSB_LEN_SEQ = 127
_SSB_NUM_SC = 240
_SSB_SUBCARRIER_OFFSET = 56  # k = 56..182 inside 240 SSB subcarriers
_N_ID_2_COUNT = 3
_N_ID_1_COUNT = 336
_N_FFT = 256
_SCS_30K_THRESHOLD_HZ = 22_500.0
_MIN_CHANNEL_MAG = 1e-12
_GOLD_NC = 1600
_PBCH_DMRS_SC_COUNT = 144


def _cp_lengths_for_scs(scs_hz: float) -> tuple[int, int, int, int]:
    """TS 38.211 normal CP lengths at Nfft=256 (matching ``py3gpp.nrOFDMDemodulate``)."""
    # At SampleRate = 256*scs_hz: N_cp1 = (144*2^-mu + 16)*(256*scs/30.72e6), N_cp2 = 144*2^-mu*(256*scs/30.72e6)
    if float(scs_hz) >= _SCS_30K_THRESHOLD_HZ:
        return (22, 18, 18, 18)
    return (20, 18, 18, 18)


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


def generate_nr_pbch_dmrs(pci: int, i_bar_ssb: int = 0) -> np.ndarray:
    """Generate 3GPP TS 38.211 §7.4.1.4.1 144-symbol QPSK PBCH-DMRS sequence."""
    cell_id = int(pci)
    if not 0 <= cell_id <= 1007:  # noqa: PLR2004
        raise ValueError(f"pci must be in 0..1007; got {pci}")
    issb = int(i_bar_ssb) & 0x7
    c_init = (1 << 11) * (issb + 1) * (cell_id // 4 + 1) + (1 << 6) * (issb + 1) + (cell_id % 4)
    n_seq = 2 * _PBCH_DMRS_SC_COUNT
    total = _GOLD_NC + n_seq
    x0 = np.zeros(total, dtype=np.int64)
    x1 = np.zeros(total, dtype=np.int64)
    x0[0] = 1
    for i in range(31):
        x1[i] = (c_init >> i) & 1
    for n in range(total - 31):
        x0[n + 31] = (x0[n + 3] + x0[n]) & 1
        x1[n + 31] = (x1[n + 3] + x1[n + 2] + x1[n + 1] + x1[n]) & 1
    c = (x0[_GOLD_NC:] + x1[_GOLD_NC:]) & 1
    return ((1.0 - 2.0 * c[0::2]) + 1j * (1.0 - 2.0 * c[1::2])).astype(np.complex128) / math.sqrt(2.0)


def _ssb_bins(*, dc_null: bool = False) -> np.ndarray:
    """Return FFT bin indices for the 240 centered SSB subcarriers (`-120..+119`, contiguous in NR)."""
    if dc_null:
        neg = (_N_FFT + np.arange(-120, 0)) % _N_FFT
        pos = np.arange(1, 121)
        return np.concatenate([neg, pos])
    return (_N_FFT + np.arange(-120, 120)) % _N_FFT


def _ofdm_symbol_from_grid(subcarriers_240: np.ndarray, *, cp_len: int = 18, normalize: bool = True) -> np.ndarray:
    bins = _ssb_bins(dc_null=False)
    freq = np.zeros(_N_FFT, dtype=np.complex128)
    freq[bins] = subcarriers_240
    time_no_cp = np.fft.ifft(freq) * math.sqrt(_N_FFT)
    cp = time_no_cp[-cp_len:]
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
    i_bar_ssb: int = 0
    center_freq_hz: float = NR_SSB_DEFAULT_CARRIER_HZ
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.85
    noise_std: float = 0.0

    @property
    def pci(self) -> int:
        """Physical Cell Identity ``3 * N_ID_1 + N_ID_2`` (`0..1007`)."""
        return 3 * int(self.n_id_1) + int(self.n_id_2)


class NRSSBEmitter:
    """Stateful 3GPP 5G NR 4-symbol SSB emitter (`PSS` + `PBCH/DMRS` + `SSS` + `PBCH/DMRS`)."""

    def __init__(self, emitter_id: str, config: NRSSBConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or NRSSBConfig()
        self.native_sample_rate_hz = float(_N_FFT * self.config.scs_hz)  # 7.68 MS/s (30 kHz) or 3.84 MS/s (15 kHz)
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._cp_lengths = _cp_lengths_for_scs(self.config.scs_hz)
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
        dmrs = generate_nr_pbch_dmrs(self.config.pci, self.config.i_bar_ssb)
        v = self.config.pci % 4
        qpsk = np.asarray([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)

        def _pbch_grid() -> np.ndarray:
            return qpsk[rng.integers(0, 4, size=_SSB_NUM_SC)]

        # Symbol 0: PSS on centered 127 subcarriers (56..182)
        grid0 = np.zeros(_SSB_NUM_SC, dtype=np.complex128)
        grid0[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ] = pss

        # Symbol 1: PBCH payload + TS 38.211 PBCH-DMRS (v, v+4, ..., 236+v)
        grid1 = _pbch_grid()
        dmrs1_idx = np.arange(v, _SSB_NUM_SC, 4)
        grid1[dmrs1_idx] = dmrs[:60]

        # Symbol 2: PBCH outer subcarriers + PBCH-DMRS + SSS on k=56..182
        grid2 = _pbch_grid()
        dmrs2_idx = np.concatenate([np.arange(v, 48, 4), np.arange(192 + v, _SSB_NUM_SC, 4)])
        grid2[dmrs2_idx] = dmrs[60:84]
        grid2[48:_SSB_SUBCARRIER_OFFSET] = 0.0
        grid2[_SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ : 192] = 0.0
        grid2[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ] = sss

        # Symbol 3: PBCH payload + TS 38.211 PBCH-DMRS (v, v+4, ..., 236+v)
        grid3 = _pbch_grid()
        dmrs3_idx = np.arange(v, _SSB_NUM_SC, 4)
        grid3[dmrs3_idx] = dmrs[84:144]

        cp0, cp1, cp2, cp3 = self._cp_lengths
        return np.concatenate(
            [
                _ofdm_symbol_from_grid(grid0, cp_len=cp0),
                _ofdm_symbol_from_grid(grid1, cp_len=cp1),
                _ofdm_symbol_from_grid(grid2, cp_len=cp2),
                _ofdm_symbol_from_grid(grid3, cp_len=cp3),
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
    max_cfo_hz: float = 5_000.0,
    cfo_step_hz: float = 500.0,
    min_pss_norm_corr: float = 0.38,
) -> dict[str, Any]:
    """Independent time/frequency PSS (with CFO search) + Gold SSS detector recovering ``(n_id_2, n_id_1, pci)``."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    expected_fs = _N_FFT * float(scs_hz)
    if not math.isclose(float(sample_rate_hz), expected_fs, rel_tol=1e-6, abs_tol=1.0):
        raise ValueError(f"detect_nr_ssb_pci expects sample_rate_hz={expected_fs}, got {sample_rate_hz}")

    cp0, cp1, cp2, cp3 = _cp_lengths_for_scs(scs_hz)
    sym0_len = _N_FFT + cp0
    sym1_len = _N_FFT + cp1
    sym2_len = _N_FFT + cp2
    sym3_len = _N_FFT + cp3
    if sig.size < sym0_len + sym1_len + sym2_len + sym3_len:
        raise ValueError("Signal too short to hold one 4-symbol NR SSB")

    pss_refs = []
    for n2 in range(_N_ID_2_COUNT):
        g = np.zeros(_SSB_NUM_SC, dtype=np.complex128)
        g[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ] = generate_nr_pss(n2)
        pss_refs.append(_ofdm_symbol_from_grid(g, cp_len=cp0))

    ref_len = pss_refs[0].size
    # Sliding window signal energy for normalized correlation thresholding (noise-floor invariant)
    pwr = np.abs(sig) ** 2
    csum = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(pwr)])
    win_energy = np.maximum(1e-18, csum[ref_len:] - csum[:-ref_len])
    cfo_grid = np.arange(-max_cfo_hz, max_cfo_hz + 0.5 * cfo_step_hz, max(100.0, float(cfo_step_hz))) if max_cfo_hz > 0.0 else np.array([0.0])
    t_ref = np.arange(ref_len, dtype=np.float64) / expected_fs

    best_n2 = 0
    best_pos = 0
    best_score = -1.0
    best_norm = -1.0
    best_cfo_hz = 0.0
    for cfo in cfo_grid:
        osc = np.exp(2j * math.pi * float(cfo) * t_ref)
        for n2, base_ref in enumerate(pss_refs):
            ref = base_ref * osc
            ref_norm = max(1e-12, float(np.linalg.norm(ref)))
            corr = np.abs(np.correlate(sig, ref, mode="valid"))
            ncorr = corr / (ref_norm * np.sqrt(win_energy))
            pk_idx = int(np.argmax(ncorr))
            pk_norm = float(ncorr[pk_idx])
            if pk_norm > best_norm:
                best_norm = pk_norm
                best_score = float(corr[pk_idx])
                best_n2 = n2
                best_pos = pk_idx
                best_cfo_hz = float(cfo)

    t_all = np.arange(sig.size, dtype=np.float64) / expected_fs
    sig_cfo = sig * np.exp(-2j * math.pi * best_cfo_hz * t_all)

    bins = _ssb_bins(dc_null=False)[_SSB_SUBCARRIER_OFFSET : _SSB_SUBCARRIER_OFFSET + _SSB_LEN_SEQ]
    pss_sym = sig_cfo[best_pos + cp0 : best_pos + sym0_len]
    sss_offset = best_pos + sym0_len + sym1_len
    if sss_offset + sym2_len > sig.size:
        raise ValueError("Detected PSS near end of capture before symbol 2 SSS")
    sss_sym = sig_cfo[sss_offset + cp2 : sss_offset + sym2_len]

    y_pss = np.fft.fft(pss_sym)[bins]
    y_sss = np.fft.fft(sss_sym)[bins]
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
    min_sss_p2m_db = 10.0
    sss_p2m_db = 20.0 * math.log10(max(1e-12, abs(sss_peak)) / sss_med)
    detected = bool(best_norm >= min_pss_norm_corr and sss_p2m_db >= min_sss_p2m_db)
    return {
        "detected": detected,
        "sample_start": best_pos,
        "n_id_2": best_n2,
        "n_id_1": best_n1,
        "pci": 3 * best_n1 + best_n2,
        "cfo_est_hz": best_cfo_hz,
        "pss_corr_peak": best_score,
        "pss_norm_corr": best_norm,
        "sss_peak_to_median_db": sss_p2m_db,
    }
