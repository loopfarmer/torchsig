"""Shared nonlinear RF receiver chain operating on the coherent receiver-wide mixture."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numba import njit
from scipy import signal as sp_signal
from scipy.optimize import nnls

from torchsig.geo.channels.renderer import StatefulFractionalDelayLine
from torchsig.receivers.frontend_impairments import (
    OOBBurstSpec,
    RFLimiterConfig,
    apply_pin_limiter,
    apply_wideband_lna_with_oob,
    counter_draws,
    synthesize_oob_envelope,
)
from torchsig.receivers.power import (
    PowerPlane,
    dbm_to_watts,
    iq_dbfs,
    thermal_noise_power_watts,
    watts_to_dbm,
)
from torchsig.sessions.clock import PhaseAccumulator
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.resampler import StatefulFIRFilter, StatefulIIRFilter, StatefulRationalResampler
from torchsig.transforms import functional as F  # noqa: N812

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["RWFM_STEP_PER_ADEV", "ReceiverChain", "ReceiverConfig", "ReceiverOutput"]

# Random-walk FM whose fractional frequency has variance q^2 t has the Allan variance q^2 tau / 3 (IEEE Std 1139), so an
# Allan deviation of 1 at 1 s takes q = sqrt(3). Specs hand on the Allan deviation; only code that draws steps applies this.
RWFM_STEP_PER_ADEV = math.sqrt(3.0)
_MIN_ENV_POWER = 1e-24
_PRESELECT_TAPS = 63
_DRIFT_PEDESTAL_SAMPLES = 32
# Samples over which a cold AGC start averages power before the configured attack/decay take over
_AGC_WARMUP_SAMPLES = 256


@njit(cache=True)
def _agc_envelope_loop(
    p_inst: np.ndarray,
    env0: float,
    hang0: int,
    a_att: float,
    a_dec: float,
    hang_samples: int,
    warm0: int = _AGC_WARMUP_SAMPLES,
) -> tuple[np.ndarray, float, int]:
    n = p_inst.size
    env_arr = np.empty(n, dtype=np.float64)
    env = float(env0)
    hang = int(hang0)
    for i in range(n):
        pv = float(p_inst[i])
        # Cold start: running mean of the first samples, so gain never hinges on one instantaneous power
        k = warm0 + i
        if k < _AGC_WARMUP_SAMPLES:
            env = env + max(1.0 / (k + 1.0), a_att) * (pv - env)
        elif pv >= env:
            env = env + a_att * (pv - env)
            hang = hang_samples
        elif hang > 0:
            hang -= 1
        else:
            env = env + a_dec * (pv - env)
        env = max(env, _MIN_ENV_POWER)
        env_arr[i] = env
    return env_arr, env, hang


def _agc_steady_state_envelope(p_inst: np.ndarray, a_att: float, a_dec: float) -> float:
    """Envelope at which attack and decay balance for the power distribution ``p_inst`` (hang ignored).

    Solves ``a_att * E[max(p - e, 0)] = a_dec * E[max(e - p, 0)]``, which is monotonic in ``e``.
    """
    p = np.asarray(p_inst, dtype=np.float64)
    lo, hi = float(np.min(p)), float(np.max(p))
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        d = p - mid
        if a_att * float(np.sum(np.maximum(d, 0.0))) > a_dec * float(np.sum(np.maximum(-d, 0.0))):
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-4 * hi:
            break
    return max(0.5 * (lo + hi), _MIN_ENV_POWER)


# Offsets [Hz] at which a phase-noise mask is given, and the largest misfit accepted there
_PN_OFFSETS_HZ = (1e3, 1e4, 1e5)
_PN_MAX_MISFIT_DB = 1.5


def _phase_noise_filters(mask_dbc_hz: tuple[float, float, float], fs_hz: float) -> list[tuple[float, np.ndarray]]:
    """Independent first- and second-order noise processes whose summed spectrum follows a phase-noise mask.

    ``mask_dbc_hz`` is the single-sideband noise ``L(f)`` at 1, 10 and 100 kHz, which for small angles is the two-sided
    spectral density of the phase in rad^2/Hz (IEEE Std 1139). It is joined by straight lines in log-log scale and fitted by
    a random walk (1/f^2), low-pass noise with one or two poles, and white noise. Returns ``(rms of the driving noise,
    recursive filter coefficients)`` for each process that is needed.
    """
    f = np.geomspace(_PN_OFFSETS_HZ[0], _PN_OFFSETS_HZ[-1], 13)
    level = np.interp(np.log10(f), np.log10(_PN_OFFSETS_HZ), mask_dbc_hz)
    in_band = f < 0.45 * fs_hz
    if not np.any(in_band):
        raise ValueError(f"a phase-noise mask from 1 kHz needs a front-end rate above {f[0] / 0.45:.0f} Hz, got {fs_hz}")
    f, target = f[in_band], 10.0 ** (level[in_band] / 10.0)
    poles = [1.0] + [math.exp(-2.0 * math.pi * fc / fs_hz) for fc in (1e3, 3e3, 1e4, 3e4, 1e5)]
    recursions = [np.array([1.0])] + [np.array([1.0, -p]) for p in poles] + [np.array([1.0, -2.0 * p, p * p]) for p in poles[1:]]
    recursions.append(np.array([1.0, -2.0 * math.exp(-600.0 * math.pi / fs_hz), math.exp(-1200.0 * math.pi / fs_hz)]))
    z1 = np.exp(-2j * np.pi * f / fs_hz)
    shapes = np.stack([1.0 / np.abs(np.polynomial.polynomial.polyval(z1, a)) ** 2 / fs_hz for a in recursions], axis=1)
    anchors = np.isin(np.arange(f.size), (0, 6, 12))
    weight = np.where(anchors, 10.0, 1.0) / target
    scale = 1.0 / np.max(shapes * weight[:, None], axis=0)
    variance = nnls(shapes * weight[:, None] * scale, weight * target)[0] * scale
    misfit = 10.0 * np.log10(np.maximum(shapes @ variance, 1e-300) / target)[anchors]
    if np.max(np.abs(misfit)) > _PN_MAX_MISFIT_DB:
        raise ValueError(f"phase-noise mask {mask_dbc_hz} dBc/Hz at 1/10/100 kHz cannot be modelled (misfit {np.round(misfit, 1)} dB); it must not rise with offset or fall faster than 40 dB per decade")
    return [(math.sqrt(v), a) for v, a in zip(variance, recursions, strict=True) if v > 0.0]


@dataclass(frozen=True)
class ReceiverConfig:
    """Hardware parameterization for a calibrated shared receiver front end.

    ``lna_p1db_dbm`` and ``lna_iip2_dbm`` are referred to the LNA input. The tanh AM-AM curve fixes the third-order
    intercept at 9.0 dB above the 1 dB compression point. ``phase_noise_psd_dbc_hz`` is ``L(f)`` in dBc/Hz at 1, 10 and
    100 kHz offset; between the points it is a straight line in log-log scale and beyond 100 kHz it does not rise.
    ``phase_noise_deg`` is white phase jitter [deg rms] over the front-end band. Receivers that are given the same
    ``lo_seed`` (and front-end rate) share one oscillator: identical phase noise and random-walk FM, but independent
    thermal noise. By default every receiver has its own.
    """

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
    lna_iip2_dbm: float | None = None
    cfo_hz: float = 0.0
    cfo_drift_hz_per_s: float = 0.0
    clock_offset_s: float = 0.0
    clock_drift_ppb: float = 0.0
    couple_clock_to_lo: bool = True
    allan_dev_1s: float = 0.0  # Allan deviation at 1 s of random-walk FM; the fractional frequency steps by N(0, RWFM_STEP_PER_ADEV * allan_dev_1s * sqrt(dt))
    clock_common_floor_s: float = 0.0
    phase_noise_deg: float = 0.0
    phase_noise_psd_dbc_hz: tuple[float, float, float] | None = None
    lo_seed: int | None = None
    iq_amp_imbalance_db: float = 0.0
    iq_phase_imbalance_rad: float = 0.0
    dc_offset_dbfs: float | None = None
    dc_offset_phase_rad: float = 0.0
    agc_enabled: bool = True
    agc_target_dbfs: float = -18.0
    agc_attack_s: float | None = None
    agc_decay_s: float | None = None
    agc_hang_s: float = 0.0
    agc_alpha: float | None = None
    agc_min_gain_db: float = -40.0
    agc_max_gain_db: float = 60.0
    adc_full_scale_dbm: float = 0.0
    adc_bits: int = 12
    adc_enob: float | None = None
    adc_dither_lsb: float = 0.0
    if_filter_profile: Literal["none", "saw_usrp_b205", "butter_if"] = "none"
    if_cutoff_ratio: float = 0.78
    if_order: int = 4
    if_ripple_db: float = 0.4
    limiter_config: RFLimiterConfig | None = None
    oob_bursts: tuple[OOBBurstSpec, ...] = ()
    oob_channel_index: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate receiver config fields."""
        if not self.receiver_id or not self.receiver_id.strip():
            raise ValueError("receiver_id must be non-empty")
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if self.frontend_rate_hz is not None and self.frontend_rate_hz < self.sample_rate_hz:
            raise ValueError("frontend_rate_hz must be >= sample_rate_hz")
        if self.allan_dev_1s < 0.0:
            raise ValueError("allan_dev_1s must be >= 0.0")
        if self.adc_bits < 2:  # noqa: PLR2004
            raise ValueError("adc_bits must be >= 2")
        if self.adc_enob is not None and self.adc_enob < 1.5:  # noqa: PLR2004
            raise ValueError("adc_enob must be >= 1.5")
        if self.clock_common_floor_s < 0.0:
            raise ValueError("clock_common_floor_s must be >= 0.0")
        if self.clock_common_floor_s + self.clock_offset_s < -1e-15:  # noqa: PLR2004
            raise ValueError("clock_common_floor_s + clock_offset_s must be >= 0.0 for causal clock-offset simulation")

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
    frontend_telemetry: dict[str, float] = field(default_factory=dict)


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
            taps = sp_signal.firwin(_PRESELECT_TAPS, cutoff_norm)
            self._shared_preselect: StatefulFIRFilter | None = StatefulFIRFilter(taps)
        else:
            self._shared_preselect = None

        self._resampler = StatefulRationalResampler(self.frontend_rate, config.sample_rate_hz)
        # Optional causal clock-offset delay line (only allocated when non-zero)
        self._clock_delay_s = max(0.0, float(config.clock_common_floor_s) + float(config.clock_offset_s))
        self._clock_delay_line: StatefulFractionalDelayLine | None = None
        self._clock_pedestal = 0
        if self._clock_delay_s > 0.0 or config.clock_drift_ppb:
            self._clock_delay_line = StatefulFractionalDelayLine(self.frontend_rate, num_taps=63, kaiser_beta=8.0)
            # A slow clock makes the delay shrink with time; the pedestal keeps it causal without a common floor
            self._clock_pedestal = _DRIFT_PEDESTAL_SAMPLES if config.clock_drift_ppb else 0
        self._if_fir: StatefulFIRFilter | None = None
        self._if_iir: StatefulIIRFilter | None = None
        if config.if_filter_profile == "saw_usrp_b205":
            # Models analog TIA/BBF + halfband/CIC passband droop (about 9 dB at Nyquist for the default cutoff), unity gain at DC
            b_tap = float(np.clip(0.245 + 0.12 * (0.78 - float(config.if_cutoff_ratio)), 0.08, 0.36))
            h_saw = np.array([b_tap, 1.0, b_tap], dtype=np.float64)
            h_saw /= float(np.sum(h_saw))
            self._if_fir = StatefulFIRFilter(h_saw)
        elif config.if_filter_profile == "butter_if":
            wn = float(np.clip(config.if_cutoff_ratio, 0.15, 0.95))
            if float(config.if_ripple_db) > 0.05:  # noqa: PLR2004
                sos_if = sp_signal.cheby1(max(2, int(config.if_order)), float(config.if_ripple_db), wn, btype="low", output="sos")
            else:
                sos_if = sp_signal.butter(max(2, int(config.if_order)), wn, btype="low", output="sos")
            self._if_iir = StatefulIIRFilter(sos_if)
        self._agc_env_level = 1e-24
        self._agc_hang_rem = 0
        self._agc_initialized = False
        self._agc_warm_count = 0
        self._agc_gain_db_last = 0.0
        self._lo_key = (config.seed, config.receiver_id) if config.lo_seed is None else (config.lo_seed, "shared_lo")
        self._pn_filters = [] if config.phase_noise_psd_dbc_hz is None else _phase_noise_filters(config.phase_noise_psd_dbc_hz, self.frontend_rate)
        self._pn_state = [np.zeros(a.size - 1) for _, a in self._pn_filters]
        self._limiter_env = 0.0
        self._rwfm_eps = 0.0
        self._rwfm_phase_rad = 0.0
        self._fe_sample_cursor = 0
        self._rx_sample_cursor = 0

    @property
    def clock_latency_samples(self) -> int:
        """Front-end samples by which the clock-offset stage lags on top of ``clock_common_floor_s + clock_offset_s``."""
        return 0 if self._clock_delay_line is None else self._clock_delay_line.half + self._clock_pedestal

    @property
    def group_delay_s(self) -> float:
        """Processing delay of the chain [s]: clock stage, preselector, decimator and FIR IF filter (all linear phase).

        The minimum-phase ``"butter_if"`` filter is dispersive and not included.
        """
        delay = float(self.clock_latency_samples)
        if self._shared_preselect is not None:
            delay += 0.5 * (_PRESELECT_TAPS - 1)
        if not self._resampler.is_identity:
            delay += 0.5 * (self._resampler.phase_len - 1.0 / self._resampler.up)
        return delay / self.frontend_rate + (1.0 / self.config.sample_rate_hz if self._if_fir is not None else 0.0)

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

    def _apply_lna(
        self,
        iq_w: np.ndarray,
        *,
        oob_amp_w: np.ndarray | None = None,
        fe_start: int = 0,
    ) -> tuple[np.ndarray, dict[str, float]]:
        return apply_wideband_lna_with_oob(
            iq_w,
            self.frontend_rate,
            lna_gain_db=self.config.lna_gain_db,
            lna_p1db_dbm=self.config.lna_p1db_dbm,
            lna_phi_max_rad=self.config.lna_phi_max_rad,
            lna_iip2_dbm=self.config.lna_iip2_dbm,
            oob_amp_w=oob_amp_w,
            noise_temp_k=self.config.noise_temp_k,
            noise_figure_db=self.config.noise_figure_db,
            seed=int(self.config.seed),
            start_sample=fe_start,
        )

    def _apply_causal_agc(
        self,
        iq_w: np.ndarray,
        sample_rate_hz: float,
        prime_window: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        p_inst = iq_w.real * iq_w.real + iq_w.imag * iq_w.imag
        if not self.config.agc_enabled or iq_w.size == 0:
            zeros_db = np.zeros_like(p_inst, dtype=np.float64)
            return iq_w, zeros_db

        if self.config.agc_attack_s is not None or self.config.agc_decay_s is not None:
            tau_att = max(1e-5, float(self.config.agc_attack_s if self.config.agc_attack_s is not None else 0.010))
            tau_dec = max(tau_att, float(self.config.agc_decay_s if self.config.agc_decay_s is not None else 0.250))
            a_att = 1.0 - math.exp(-1.0 / (max(sample_rate_hz, 1.0) * tau_att))
            a_dec = 1.0 - math.exp(-1.0 / (max(sample_rate_hz, 1.0) * tau_dec))
            hang_samples = max(0, round(float(self.config.agc_hang_s) * sample_rate_hz))
        elif self.config.agc_alpha is not None:
            alpha = float(np.clip(self.config.agc_alpha, 1e-6, 1.0))
            a_att = alpha
            a_dec = alpha
            hang_samples = 0
        else:
            tau_att = 0.010
            tau_dec = 0.250
            a_att = 1.0 - math.exp(-1.0 / (max(sample_rate_hz, 1.0) * tau_att))
            a_dec = 1.0 - math.exp(-1.0 / (max(sample_rate_hz, 1.0) * tau_dec))
            hang_samples = 0

        if not self._agc_initialized:
            # Cold start averages sample by sample, so chunked and one-shot histories are identical for any block size
            self._agc_env_level = max(float(p_inst[0]), 1e-24)
            self._agc_warm_count = 0
            if prime_window is not None:
                seg = p_inst[max(0, int(prime_window[0])) : max(0, int(prime_window[1]))]
                if seg.size:
                    self._agc_env_level = _agc_steady_state_envelope(seg, a_att, a_dec)
                    self._agc_warm_count = _AGC_WARMUP_SAMPLES
            self._agc_hang_rem = 0
            self._agc_initialized = True

        env, env_last, hang_last = _agc_envelope_loop(
            np.ascontiguousarray(p_inst, dtype=np.float64),
            float(self._agc_env_level),
            int(self._agc_hang_rem),
            float(a_att),
            float(a_dec),
            int(hang_samples),
            int(self._agc_warm_count),
        )
        self._agc_warm_count = min(_AGC_WARMUP_SAMPLES, self._agc_warm_count + p_inst.size)
        self._agc_env_level = float(env_last)
        self._agc_hang_rem = int(hang_last)

        target_w = dbm_to_watts(float(self.config.adc_full_scale_dbm) + float(self.config.agc_target_dbfs))
        desired_gain_db = 10.0 * np.log10(target_w / np.maximum(env, 1e-24))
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
        start_sample: int | None = None,
        agc_prime_window: tuple[int, int] | None = None,
    ) -> ReceiverOutput:
        """Mix pre-propagated antenna-port components through the shared nonlinear receiver chain.

        ``component_freqs_hz`` are RF carriers. Like any sampled system the front end folds a carrier more than half of
        ``frontend_rate_hz`` away from ``center_freq_hz`` into its band: leave such components out, raise the rate, or use
        ``oob_bursts``.

        ``agc_prime_window=(a, b)`` starts an uninitialized AGC settled on output samples ``[a, b)`` of this
        block, modelling a receiver that was already running. It looks ahead, so use it for one-shot renders only.
        """
        if not components:
            raise ValueError("components mapping cannot be empty")
        lengths = {np.asarray(v).size for v in components.values()}
        if len(lengths) != 1:
            raise ValueError(f"All receiver-input components must have equal length, got {lengths}")
        n_fe = next(iter(lengths))

        continues = start_sample is None or int(start_sample) == self._fe_sample_cursor
        if start_sample is not None:
            fe_start = int(start_sample)
            self._fe_sample_cursor = fe_start + n_fe
        elif block_index != 0:
            fe_start = int(block_index) * max(1, n_fe)
            self._fe_sample_cursor = fe_start + n_fe
        else:
            fe_start = int(self._fe_sample_cursor)
            self._fe_sample_cursor += n_fe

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

        # Optional per-site clock offset (static causal fractional delay) and SRO drift
        # Convention: positive clock_offset_s means the receiver's local clock reads ahead
        # of true UTC by clock_offset_s, so arriving wavefronts appear shifted later by +clock_offset_s
        # inside the nominal-UTC-aligned sample stream. Applied before noise so noise floor stays stationary.
        if self._clock_delay_line is not None and n_fe > 0:
            t_abs = (np.arange(n_fe, dtype=np.float64) + float(fe_start)) / self.frontend_rate
            delay = self._clock_delay_s + self._clock_pedestal / self.frontend_rate + float(self.config.clock_drift_ppb) * 1e-9 * t_abs
            if min(delay[0], delay[-1]) < 0.0:
                raise ValueError("clock drift needs a negative delay by the end of this block; raise clock_common_floor_s")
            # The delay changes by far less than this over any later block, so the kept past is always long enough
            longest = float(max(delay[0], delay[-1])) + 2.0 * abs(float(delay[-1] - delay[0])) + 64.0 / self.frontend_rate
            if self.config.clock_drift_ppb:
                mix = self._clock_delay_line.apply_varying(mix, delay, np.ones(n_fe), max_delay_s=longest).astype(np.complex128)
            else:
                mix = self._clock_delay_line.apply_paths(mix, [self._clock_delay_s], [1.0 + 0.0j]).astype(np.complex128)

        # Optional wideband OOB burst envelope + RF limiter before LNA
        fe_tel: dict[str, float] = {}
        oob_amp_w: np.ndarray | None = None
        if self.config.oob_bursts:
            oob_amp_w, oob_mask = synthesize_oob_envelope(
                n_fe,
                self.frontend_rate,
                self.config.oob_bursts,
                start_sample=fe_start,
                channel_index=int(self.config.oob_channel_index),
                seed=int(self.config.seed),
            )
            fe_tel["oob_active_fraction"] = float(np.mean(oob_mask)) if n_fe else 0.0
        if self.config.limiter_config is not None and self.config.limiter_config.enabled:
            mix, lim_tel = apply_pin_limiter(
                mix,
                self.frontend_rate,
                self.config.limiter_config,
                oob_amp_w=oob_amp_w,
                envelope_state=self._limiter_env,
            )
            self._limiter_env = lim_tel["limiter_envelope_sqrt_w"]
            fe_tel.update(lim_tel)
            if oob_amp_w is not None and bool(np.any(oob_amp_w > 0.0)):
                # Limiter also clamps OOB burst amplitude entering the LNA!
                il_lin = 10.0 ** (-float(self.config.limiter_config.insertion_loss_db) / 20.0)
                v_lim = math.sqrt(max(1e-24, dbm_to_watts(float(self.config.limiter_config.threshold_dbm))))
                p_k = max(1.0, float(self.config.limiter_config.knee_sharpness))
                oob_amp_w = il_lin * oob_amp_w / np.power(1.0 + np.power(np.minimum(oob_amp_w / v_lim, 1e6), 2.0 * p_k), 1.0 / (2.0 * p_k))

        # Thermal noise at antenna/LNA input across active frontend noise bandwidth
        n_bw = float(self.config.preselection_bw_hz) if self.config.preselection_bw_hz else self.frontend_rate
        noise_w = thermal_noise_power_watts(n_bw, temp_k=self.config.noise_temp_k, noise_figure_db=self.config.noise_figure_db)
        n0_w_per_hz = noise_w / n_bw
        sigma_axis = math.sqrt(0.5 * n0_w_per_hz * self.frontend_rate)
        noise_draws = counter_draws(self.config.seed, "rx_noise", self.config.receiver_id, fe_start, n_fe, cols=2)
        noise = sigma_axis * (noise_draws[:, 0] + 1j * noise_draws[:, 1])
        mix_noisy = mix + noise

        # Estimate carrier-to-noise-density ratio C/N0 (dB-Hz) per component at input
        c_n0: dict[str, float] = {}
        for comp_id, p_w in comp_powers_w.items():
            if p_w > 0.0 and n0_w_per_hz > 0.0:
                c_n0[comp_id] = 10.0 * math.log10(p_w / n0_w_per_hz)
            else:
                c_n0[comp_id] = -300.0

        # Shared LNA nonlinearity (operates on total mixture + OOB bursts so strong signals compress weak ones)
        after_lna, lna_tel = self._apply_lna(mix_noisy, oob_amp_w=oob_amp_w, fe_start=fe_start)
        fe_tel.update(lna_tel)

        # Shared RX CFO (+ optional clock-coupled LO offset & linear drift) + phase noise
        eff_cfo_hz = float(self.config.cfo_hz)
        if self.config.couple_clock_to_lo and abs(float(self.config.clock_drift_ppb)) > 0.0:
            # A fast oscillator (+ppb) tunes the LO high, so every received carrier lands LOW at baseband
            eff_cfo_hz -= float(self.config.center_freq_hz) * (float(self.config.clock_drift_ppb) * 1e-9)
        rx_phase = np.zeros(n_fe, dtype=np.float64)
        if abs(eff_cfo_hz) > 0.0:
            rx_phase += self._cfo_acc.advance_radians(n_fe, eff_cfo_hz, self.frontend_rate)
        if self.config.allan_dev_1s > 0.0 and n_fe > 0:
            # Oscillator wander moves the LO phase; its sampling-time error (sub-ps per capture) is neglected
            rw = counter_draws(self._lo_key[0], "rx_rwfm", self._lo_key[1], fe_start, n_fe, cols=1)[:, 0]
            eps = self._rwfm_eps + np.cumsum(rw) * RWFM_STEP_PER_ADEV * float(self.config.allan_dev_1s) / math.sqrt(self.frontend_rate)
            wander = self._rwfm_phase_rad - 2.0 * math.pi * float(self.config.center_freq_hz) * np.cumsum(eps) / self.frontend_rate
            self._rwfm_eps = float(eps[-1])
            self._rwfm_phase_rad = float(wander[-1])
            rx_phase += wander
        if abs(float(self.config.cfo_drift_hz_per_s)) > 0.0 and n_fe > 0:
            t_abs = (np.arange(n_fe, dtype=np.float64) + float(fe_start)) / self.frontend_rate
            rx_phase += math.pi * float(self.config.cfo_drift_hz_per_s) * (t_abs * t_abs)
        if self.config.phase_noise_deg > 0.0:
            jitter = counter_draws(self._lo_key[0], "rx_pn", self._lo_key[1], fe_start, n_fe, cols=2)
            rx_phase += jitter[:, 0] * math.radians(self.config.phase_noise_deg)
        if self._pn_filters and n_fe > 0:
            drive = counter_draws(self._lo_key[0], "rx_pn_mask", self._lo_key[1], fe_start, n_fe, cols=len(self._pn_filters))
            for i, (rms, recursion) in enumerate(self._pn_filters):
                part, self._pn_state[i] = sp_signal.lfilter([1.0], recursion, rms * drive[:, i], zi=self._pn_state[i])
                rx_phase += part
        after_lo = after_lna * np.exp(1j * rx_phase)

        if abs(self.config.iq_amp_imbalance_db) > 0.0 or abs(self.config.iq_phase_imbalance_rad) > 0.0:
            after_lo = F.iq_imbalance(
                after_lo.astype(np.complex64),
                amplitude_imbalance=self.config.iq_amp_imbalance_db,
                phase_imbalance=self.config.iq_phase_imbalance_rad,
                dc_offset_db=-200.0,
                dc_offset_phase_rads=0.0,
            ).astype(np.complex128)

        # Channel decimation to target output sample_rate_hz BEFORE IF filter & AGC
        at_rx_rate = self._resampler.process(after_lo) if not self._resampler.is_identity else after_lo
        if self._if_fir is not None:
            at_rx_rate = self._if_fir.process(at_rx_rate)
        elif self._if_iir is not None:
            at_rx_rate = self._if_iir.process(at_rx_rate)

        # Stateful causal post-decimation time-domain AGC
        after_agc, agc_gain_db = self._apply_causal_agc(at_rx_rate, float(self.config.sample_rate_hz), agc_prime_window)
        n_rx = after_agc.size
        rx_start = self._rx_sample_cursor if continues else round(fe_start * float(self.config.sample_rate_hz) / self.frontend_rate)
        self._rx_sample_cursor = rx_start + n_rx

        if self.config.dc_offset_dbfs is not None and n_rx > 0:
            v_fs_dc = math.sqrt(max(1e-24, dbm_to_watts(float(self.config.adc_full_scale_dbm))))
            dc_amp = v_fs_dc * (10.0 ** (float(self.config.dc_offset_dbfs) / 20.0))
            dc_ph = float(self.config.dc_offset_phase_rad)
            after_agc = after_agc + dc_amp * complex(math.cos(dc_ph), math.sin(dc_ph))

        pre_adc_dbm = watts_to_dbm(float(np.mean(np.abs(after_agc) ** 2))) if n_rx else -300.0

        # ADC hard saturation & full-scale quantization (+ optional ENOB / TPDF dither)
        v_fs = math.sqrt(max(1e-24, dbm_to_watts(float(self.config.adc_full_scale_dbm))))
        norm_re = after_agc.real / v_fs
        norm_im = after_agc.imag / v_fs
        # Mid-tread converter with 2^bits codes: -1 ... 1 - step of full scale
        eff_bits = float(self.config.adc_enob) if self.config.adc_enob is not None else float(self.config.adc_bits)
        step = 2.0 / 2.0**eff_bits
        clipped_mask = (np.maximum(norm_re, norm_im) > 1.0 - 0.5 * step) | (np.minimum(norm_re, norm_im) < -1.0 - 0.5 * step)
        clipped_fraction = float(np.mean(clipped_mask)) if norm_re.size else 0.0

        if self.config.adc_dither_lsb > 0.0 and n_rx > 0:
            u = counter_draws(self.config.seed, "rx_dither", self.config.receiver_id, rx_start, n_rx, cols=4, uniform=True)
            dither_scale = float(self.config.adc_dither_lsb) * step
            norm_re = norm_re + dither_scale * (u[:, 0] + u[:, 1])
            norm_im = norm_im + dither_scale * (u[:, 2] + u[:, 3])

        q_re = np.clip(np.round(norm_re / step) * step, -1.0, 1.0 - step)
        q_im = np.clip(np.round(norm_im / step) * step, -1.0, 1.0 - step)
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
            frontend_telemetry=fe_tel,
        )

    def process(
        self,
        antenna_mix_iq: np.ndarray,
        *,
        block_index: int = 0,
        start_sample: int | None = None,
    ) -> ReceiverOutput:
        """Process an already-summed antenna-port IQ block through the shared receiver."""
        return self.process_components({"mix": antenna_mix_iq}, block_index=block_index, start_sample=start_sample)

    def snapshot(self) -> dict[str, Any]:
        """Serialize receiver state for SessionRenderer checkpoints."""
        return {
            "cfo_acc": self._cfo_acc.snapshot(),
            "shift_accs": {k: v.snapshot() for k, v in self._shift_accs.items()},
            "preselect": None if self._shared_preselect is None else self._shared_preselect.snapshot(),
            "if_fir": None if self._if_fir is None else self._if_fir.snapshot(),
            "if_iir": None if self._if_iir is None else self._if_iir.snapshot(),
            "resampler": self._resampler.snapshot(),
            "agc_env_level": float(self._agc_env_level),
            "agc_hang_rem": int(self._agc_hang_rem),
            "agc_initialized": self._agc_initialized,
            "agc_warm_count": int(self._agc_warm_count),
            "agc_gain_db_last": self._agc_gain_db_last,
            "pn_state": [z.copy() for z in self._pn_state],
            "limiter_env": float(self._limiter_env),
            "rwfm_eps": float(self._rwfm_eps),
            "rwfm_phase_rad": float(self._rwfm_phase_rad),
            "fe_sample_cursor": int(self._fe_sample_cursor),
            "rx_sample_cursor": int(self._rx_sample_cursor),
            "clock_delay": None if self._clock_delay_line is None else self._clock_delay_line.snapshot(),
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
        if self._if_fir is not None and state.get("if_fir") is not None:
            self._if_fir.restore(state["if_fir"])
        if self._if_iir is not None and state.get("if_iir") is not None:
            self._if_iir.restore(state["if_iir"])
        self._resampler.restore(state["resampler"])
        self._agc_env_level = float(state["agc_env_level"])
        self._agc_hang_rem = int(state["agc_hang_rem"])
        self._agc_initialized = bool(state["agc_initialized"])
        self._agc_gain_db_last = float(state["agc_gain_db_last"])
        self._agc_warm_count = int(state.get("agc_warm_count", _AGC_WARMUP_SAMPLES))
        self._pn_state = [np.array(z, dtype=np.float64) for z in state["pn_state"]]
        self._limiter_env = float(state["limiter_env"])
        self._rwfm_eps = float(state.get("rwfm_eps", 0.0))
        self._rwfm_phase_rad = float(state.get("rwfm_phase_rad", 0.0))
        self._fe_sample_cursor = int(state.get("fe_sample_cursor", 0))
        self._rx_sample_cursor = int(state.get("rx_sample_cursor", 0))
        if self._clock_delay_line is not None and state.get("clock_delay") is not None:
            self._clock_delay_line.restore(state["clock_delay"])
