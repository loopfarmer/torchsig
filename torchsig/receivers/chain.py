"""Shared nonlinear RF receiver chain operating on the coherent receiver-wide mixture."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import signal as sp_signal

from torchsig.receivers.power import (
    PowerPlane,
    dbm_to_watts,
    iq_dbfs,
    thermal_noise_power_watts,
    watts_to_dbm,
)
from torchsig.sessions.clock import PhaseAccumulator, derive_seed
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.resampler import StatefulFIRFilter, StatefulRationalResampler
from torchsig.transforms import functional as F  # noqa: N812

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["ReceiverChain", "ReceiverConfig", "ReceiverOutput"]


@dataclass(frozen=True)
class ReceiverConfig:
    """Hardware parameterization for a calibrated shared receiver front end."""

    receiver_id: str
    center_freq_hz: float
    sample_rate_hz: float
    frontend_rate_hz: float | None = None
    preselection_bw_hz: float | None = None
    noise_figure_db: float = 5.0
    noise_temp_k: float = 290.0
    lna_gain_db: float = 20.0
    lna_p1db_dbm: float = -15.0
    lna_phi_max_rad: float = 0.08
    cfo_hz: float = 0.0
    phase_noise_deg: float = 0.0
    iq_amp_imbalance_db: float = 0.0
    iq_phase_imbalance_rad: float = 0.0
    agc_enabled: bool = True
    agc_target_dbfs: float = -18.0
    agc_alpha: float = 1e-2
    agc_min_gain_db: float = -40.0
    agc_max_gain_db: float = 60.0
    adc_full_scale_dbm: float = 0.0
    adc_bits: int = 12
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate receiver config fields."""
        if not self.receiver_id or not self.receiver_id.strip():
            raise ValueError("receiver_id must be non-empty")
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if self.frontend_rate_hz is not None and self.frontend_rate_hz < self.sample_rate_hz:
            raise ValueError("frontend_rate_hz must be >= sample_rate_hz")
        if self.adc_bits < 2:  # noqa: PLR2004
            raise ValueError("adc_bits must be >= 2")

    @property
    def resolved_frontend_rate_hz(self) -> float:
        """Wideband front-end sample rate before channel filtering and decimation."""
        return float(self.frontend_rate_hz) if self.frontend_rate_hz is not None else float(self.sample_rate_hz)


@dataclass(frozen=True)
class ReceiverOutput:
    """Digitized receiver output with explicit power-plane calibration and clipping telemetry."""

    iq: np.ndarray
    power_plane: PowerPlane
    sample_rate_hz: float
    center_freq_hz: float
    clipped_fraction: float
    agc_gain_db_mean: float
    agc_gain_db_min: float
    agc_gain_db_final: float
    pre_adc_power_dbm: float
    post_adc_dbfs: float
    thermal_noise_power_w: float
    c_n0_estimates_dbhz: dict[str, float] = field(default_factory=dict)


class ReceiverChain:
    """Shared analog front end + causal AGC + ADC applied ONCE to the receiver-wide mixture.

    Processing stages:
      1. Optional frequency translation + preselection filter at ``frontend_rate_hz``.
      2. Coherent sum of all admitted signals (Watts power convention: ``mean(|x|^2) = P_W``).
      3. Thermal noise kTB*F across the active frontend bandwidth.
      4. Shared LNA gain + smooth tanh saturation anchored to ``lna_p1db_dbm`` (no auto_scale).
      5. RX CFO, phase noise, and IQ imbalance.
      6. Stateful causal feedforward AGC preserving exponential power-tracker state across chunks.
      7. Channel anti-alias LPF + rational decimation to ``sample_rate_hz``.
      8. Hard ADC saturation at ``adc_full_scale_dbm`` (tracking ``clipped_fraction``) + quantization.
    """

    def __init__(self, config: ReceiverConfig) -> None:
        self.config = config
        self.frontend_rate = config.resolved_frontend_rate_hz
        self._cfo_acc = PhaseAccumulator(0.0)
        self._shift_accs: dict[str, PhaseAccumulator] = {}
        self._preselect_filters: dict[str, StatefulFIRFilter] = {}

        if config.preselection_bw_hz is not None and config.preselection_bw_hz < self.frontend_rate * 0.95:
            cutoff_norm = min(0.95, float(config.preselection_bw_hz) / self.frontend_rate)
            taps = sp_signal.firwin(63, cutoff_norm)
            self._shared_preselect: StatefulFIRFilter | None = StatefulFIRFilter(taps)
        else:
            self._shared_preselect = None

        self._resampler = StatefulRationalResampler(self.frontend_rate, config.sample_rate_hz)
        self._agc_zi = np.zeros(1, dtype=np.float64)
        self._agc_initialized = False
        self._agc_gain_db_last = 0.0

    def register_effects(self, ledger: EffectLedger) -> None:
        """Declare single ownership of all receiver effects on ``ledger``."""
        owner = f"receiver_chain:{self.config.receiver_id}"
        ledger.claim_many(
            (
                EffectKind.RX_PRESELECTION,
                EffectKind.RX_NOISE,
                EffectKind.RX_NONLINEARITY,
                EffectKind.RX_AGC,
                EffectKind.RX_CFO,
                EffectKind.RX_ADC,
            ),
            owner=owner,
            stage="receiver",
        )

    def _apply_lna(self, iq_w: np.ndarray) -> np.ndarray:
        g_lin = 10.0 ** (float(self.config.lna_gain_db) / 20.0)
        # Approximate input P1dB -> output saturation amplitude (~P1dB + 1 dB at output)
        p_out_sat_w = dbm_to_watts(float(self.config.lna_p1db_dbm) + float(self.config.lna_gain_db) + 1.0)
        v_sat = math.sqrt(max(1e-24, p_out_sat_w))
        v_in = iq_w.astype(np.complex128, copy=False) * g_lin
        mag = np.abs(v_in)
        safe_mag = np.maximum(mag, 1e-24)
        comp_mag = v_sat * np.tanh(mag / v_sat)
        if abs(self.config.lna_phi_max_rad) > 0.0:
            am_pm = float(self.config.lna_phi_max_rad) * np.tanh((mag / v_sat) ** 2)
            factor = (comp_mag / safe_mag) * np.exp(1j * am_pm)
        else:
            factor = comp_mag / safe_mag
        return np.where(mag > 0.0, v_in * factor, 0.0 + 0.0j)

    def _apply_causal_agc(self, iq_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_inst = iq_w.real * iq_w.real + iq_w.imag * iq_w.imag
        if not self.config.agc_enabled:
            zeros_db = np.zeros_like(p_inst, dtype=np.float64)
            return iq_w, zeros_db

        alpha = float(np.clip(self.config.agc_alpha, 1e-6, 1.0))
        if not self._agc_initialized:
            init_level = max(float(np.mean(p_inst[: min(64, p_inst.size)])), 1e-24)
            self._agc_zi = np.array([(1.0 - alpha) * init_level], dtype=np.float64)
            self._agc_initialized = True

        # Causal 1st-order EMA: env[n] = alpha * p[n] + (1 - alpha) * env[n-1]
        env, self._agc_zi = sp_signal.lfilter([alpha], [1.0, -(1.0 - alpha)], p_inst, zi=self._agc_zi)
        env = np.maximum(env, 1e-24)

        target_w = dbm_to_watts(float(self.config.adc_full_scale_dbm) + float(self.config.agc_target_dbfs))
        desired_gain_db = 10.0 * np.log10(target_w / env)
        gain_db = np.clip(desired_gain_db, float(self.config.agc_min_gain_db), float(self.config.agc_max_gain_db))
        self._agc_gain_db_last = float(gain_db[-1])
        gain_lin = np.power(10.0, gain_db / 20.0)
        return iq_w * gain_lin, gain_db

    def process_components(
        self,
        components: Mapping[str, np.ndarray],
        *,
        component_freqs_hz: Mapping[str, float] | None = None,
        block_index: int = 0,
    ) -> ReceiverOutput:
        """Mix pre-propagated antenna-port components through the shared nonlinear receiver chain."""
        if not components:
            raise ValueError("components mapping cannot be empty")
        lengths = {np.asarray(v).size for v in components.values()}
        if len(lengths) != 1:
            raise ValueError(f"All receiver-input components must have equal length, got {lengths}")
        n_fe = next(iter(lengths))

        mix = np.zeros(n_fe, dtype=np.complex128)
        comp_powers_w: dict[str, float] = {}
        for comp_id, raw in components.items():
            sig = np.asarray(raw, dtype=np.complex128).reshape(-1)
            f_tx = float(component_freqs_hz[comp_id]) if component_freqs_hz and comp_id in component_freqs_hz else self.config.center_freq_hz
            f_off = f_tx - float(self.config.center_freq_hz)
            if abs(f_off) > 0.0:
                acc = self._shift_accs.setdefault(comp_id, PhaseAccumulator(0.0))
                sig = sig * acc.advance_complex(n_fe, f_off, self.frontend_rate, dtype=np.complex128)
            comp_powers_w[comp_id] = float(np.mean(sig.real * sig.real + sig.imag * sig.imag)) if n_fe > 0 else 0.0
            mix += sig

        if self._shared_preselect is not None:
            mix = self._shared_preselect.process(mix)

        # Thermal noise at antenna/LNA input across active frontend noise bandwidth
        n_bw = float(self.config.preselection_bw_hz) if self.config.preselection_bw_hz else self.frontend_rate
        noise_w = thermal_noise_power_watts(n_bw, temp_k=self.config.noise_temp_k, noise_figure_db=self.config.noise_figure_db)
        # Scale variance by noise power over frontend grid; N0 = noise_w / n_bw
        n0_w_per_hz = noise_w / n_bw
        rng = np.random.default_rng(derive_seed(self.config.seed, "rx_noise", self.config.receiver_id, block_index))
        sigma_axis = math.sqrt(0.5 * n0_w_per_hz * self.frontend_rate)
        noise = rng.normal(0.0, sigma_axis, size=n_fe) + 1j * rng.normal(0.0, sigma_axis, size=n_fe)
        mix_noisy = mix + noise

        # Estimate carrier-to-noise-density ratio C/N0 (dB-Hz) per component at input
        c_n0: dict[str, float] = {}
        for comp_id, p_w in comp_powers_w.items():
            if p_w > 0.0 and n0_w_per_hz > 0.0:
                c_n0[comp_id] = 10.0 * math.log10(p_w / n0_w_per_hz)
            else:
                c_n0[comp_id] = -300.0

        # Shared LNA nonlinearity (operates on total mixture so strong signals compress weak ones)
        after_lna = self._apply_lna(mix_noisy)

        # Shared RX CFO + phase noise
        rx_phase = np.zeros(n_fe, dtype=np.float64)
        if abs(self.config.cfo_hz) > 0.0:
            rx_phase += self._cfo_acc.advance_radians(n_fe, self.config.cfo_hz, self.frontend_rate)
        if self.config.phase_noise_deg > 0.0:
            rx_phase += rng.normal(0.0, math.radians(self.config.phase_noise_deg), size=n_fe)
        after_lo = after_lna * np.exp(1j * rx_phase)

        if abs(self.config.iq_amp_imbalance_db) > 0.0 or abs(self.config.iq_phase_imbalance_rad) > 0.0:
            after_lo = F.iq_imbalance(
                after_lo.astype(np.complex64),
                amplitude_imbalance=self.config.iq_amp_imbalance_db,
                phase_imbalance=self.config.iq_phase_imbalance_rad,
                dc_offset_db=-200.0,
                dc_offset_phase_rads=0.0,
            ).astype(np.complex128)

        # Stateful causal AGC
        after_agc, agc_gain_db = self._apply_causal_agc(after_lo)

        # Channel decimation to target output sample_rate_hz
        at_rx_rate = self._resampler.process(after_agc) if not self._resampler.is_identity else after_agc
        pre_adc_dbm = watts_to_dbm(float(np.mean(np.abs(at_rx_rate) ** 2))) if at_rx_rate.size else -300.0

        # ADC hard saturation & full-scale quantization
        v_fs = math.sqrt(max(1e-24, dbm_to_watts(float(self.config.adc_full_scale_dbm))))
        norm_re = at_rx_rate.real / v_fs
        norm_im = at_rx_rate.imag / v_fs
        clipped_mask = (np.abs(norm_re) > 1.0) | (np.abs(norm_im) > 1.0)
        clipped_fraction = float(np.mean(clipped_mask)) if norm_re.size else 0.0

        norm_re = np.clip(norm_re, -1.0, 1.0)
        norm_im = np.clip(norm_im, -1.0, 1.0)
        step = 2.0 / float((1 << self.config.adc_bits) - 1)
        q_re = np.round(norm_re / step) * step
        q_im = np.round(norm_im / step) * step
        adc_out = (q_re + 1j * q_im).astype(np.complex64)

        return ReceiverOutput(
            iq=adc_out,
            power_plane=PowerPlane.ADC_DBFS,
            sample_rate_hz=float(self.config.sample_rate_hz),
            center_freq_hz=float(self.config.center_freq_hz),
            clipped_fraction=clipped_fraction,
            agc_gain_db_mean=float(np.mean(agc_gain_db)) if agc_gain_db.size else 0.0,
            agc_gain_db_min=float(np.min(agc_gain_db)) if agc_gain_db.size else 0.0,
            agc_gain_db_final=self._agc_gain_db_last,
            pre_adc_power_dbm=pre_adc_dbm,
            post_adc_dbfs=iq_dbfs(adc_out, full_scale_amplitude=1.0),
            thermal_noise_power_w=noise_w,
            c_n0_estimates_dbhz=c_n0,
        )

    def process(self, antenna_mix_iq: np.ndarray, *, block_index: int = 0) -> ReceiverOutput:
        """Process an already-summed antenna-port IQ block through the shared receiver."""
        return self.process_components({"mix": antenna_mix_iq}, block_index=block_index)

    def snapshot(self) -> dict[str, Any]:
        """Serialize receiver state for SessionRenderer checkpoints."""
        return {
            "cfo_acc": self._cfo_acc.snapshot(),
            "shift_accs": {k: v.snapshot() for k, v in self._shift_accs.items()},
            "preselect": None if self._shared_preselect is None else self._shared_preselect.snapshot(),
            "resampler": self._resampler.snapshot(),
            "agc_zi": self._agc_zi.copy(),
            "agc_initialized": self._agc_initialized,
            "agc_gain_db_last": self._agc_gain_db_last,
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Restore receiver state from checkpoint."""
        self._cfo_acc.restore(state["cfo_acc"])
        self._shift_accs = {}
        for k, s in state["shift_accs"].items():
            acc = PhaseAccumulator()
            acc.restore(s)
            self._shift_accs[k] = acc
        if self._shared_preselect is not None and state["preselect"] is not None:
            self._shared_preselect.restore(state["preselect"])
        self._resampler.restore(state["resampler"])
        self._agc_zi = np.asarray(state["agc_zi"], dtype=np.float64).copy()
        self._agc_initialized = bool(state["agc_initialized"])
        self._agc_gain_db_last = float(state["agc_gain_db_last"])
