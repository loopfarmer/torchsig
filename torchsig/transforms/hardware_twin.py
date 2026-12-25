"""Persistent transmitter hardware twin: one device's analogue chain, applied to any random-access baseband.

Stages run in physical order on an internally oversampled grid::

    DAC -> reconstruction filter -> IQ modulator -> LO -> PA (memory, bias, heat, traps) -> power ramp -> output filter

Who owns what (nothing is applied twice)
----------------------------------------
* **Carrier frequency offset, its drift and the symbol/chip-rate error** come from one crystal and are NOT applied here.
  :meth:`HardwareTwin.clock` exports them as a :class:`torchsig.world.clocks.ClockModel`; hand it to the renderer as
  ``tx_clock`` and carrier and timing move together. The clock's random part covers offsets below 500 Hz (its default
  1 ms noise grid).
* **Synthesiser phase** (PLL noise above 500 Hz, spurs, lock-in and PA-pulling transients, LO hops) belongs to this module.
  It moves the carrier only: a PLL does not modulate the DAC clock.
* Bulk filter latency is removed, so a twin does not move time-of-arrival truth. Dispersion and antenna mismatch within the
  band remain and shift a correlation peak by up to a few percent of the reciprocal bandwidth (3.5 ns for 18 MHz through
  the ``drone_video`` filters, 30 ps for UWB).
* Output is normalised so a constant-envelope input at unit power leaves with unit power: at burst start for a burst
  schedule, in the settled state when always on. A signal with peaks loses what its PA compresses (tenths of a dB in the
  linear classes, 1 to 2 dB in those meant for constant envelopes). Absolute power is the scene's ``tx_power_w``.
* All levels (LO leakage, counter-IM3, converter and PA back-off) are relative to mean power while transmitting.

Known limits: heat and trap states follow the burst schedule, not the instantaneous envelope; the PLL transient is the
linear second-order response (no cycle slipping); antenna mismatch filters the output but does not pull the PA's load line.
Preset numbers are representative engineering values, not measurements of a product. Only the PA models with a cited source
are published data, and presets for other bands reuse those 2.1 GHz fits.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
from scipy import fft as sfft
from scipy.signal import cheb1ap, firwin, upfirdn
from scipy.special import erfc

from torchsig.sessions.clock import derive_seed

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.world.clocks import ClockModel
    from torchsig.world.contracts import BurstWaveform, WaveformSource

__all__ = [
    "DEVICE_CLASSES",
    "GAAS_2G1_GMP_STEP_S",
    "GAAS_2G1_GMP_TERMS",
    "GAAS_2G1_TERMS",
    "GAN_2G1_GMP_STEP_S",
    "GAN_2G1_GMP_TERMS",
    "GAN_2G1_TERMS",
    "Burst",
    "Dac",
    "DeviceClass",
    "FingerprintedWaveform",
    "HardwareTwin",
    "IqModulator",
    "Oscillator",
    "OutputNetwork",
    "PowerAmplifier",
    "PowerRamp",
    "Synthesizer",
    "sample_population",
    "split_hops",
]

# GMP terms are (envelope power k, signal delay m, envelope lag l, coefficient) for c * w(t-m*T) * |w(t-(m+l)*T)|^k.
Term = tuple[int, int, int, complex]


def _gmp(diagonal: dict[int, tuple[complex, ...]], cross: dict[int, tuple[complex, ...]]) -> tuple[Term, ...]:
    """TR 38.803 tables ``a_kl`` on ``x(n-l)|x(n-l)|^2k`` and ``b_kl0`` on ``x(n-l)|x(n)|^2k`` as :data:`Term` tuples."""
    return (
        *((2 * k, m, 0, c) for m, column in diagonal.items() for k, c in enumerate(column)),
        *((2 * k, m, -m, c) for m, column in cross.items() for k, c in enumerate(column)),
    )


# Models measured at 2.1 GHz with 40 MHz signals, 3GPP TR 38.803 V14.5.0 A.1: input amplitude in [0, 1], unit small-signal
# gain. ``*_TERMS`` are the memoryless fits, ``*_GMP_TERMS`` the generalised memory polynomials in delays of one sample of
# the measurement rate, ``*_GMP_STEP_S``. Their delays are centred on the aligned output, so some are negative.
GAAS_2G1_TERMS: tuple[Term, ...] = _gmp(
    {0: (-0.618347 - 0.785905j, 2.0831 - 1.69506j, -14.7229 + 16.8335j, 61.6423 - 76.9171j, -145.139 + 184.765j, 190.61 - 239.371j, -130.184 + 158.957j, 36.0047 - 42.5192j)}, {}
)
GAN_2G1_TERMS: tuple[Term, ...] = _gmp({0: (0.999952 - 0.00981788j, -0.0618171 + 0.118845j, -1.69917 - 0.464933j, 3.27962 + 0.829737j, -1.80821 - 0.454331j)}, {})
GAAS_2G1_GMP_STEP_S = 1.0 / 307.2e6
GAAS_2G1_GMP_TERMS: tuple[Term, ...] = _gmp(
    {
        2: (0.0145707 + 0.00223568j, 0.0166021 + 0.0884597j, -0.170987 - 0.889998j, 0.398012 + 4.25717j, -0.922915 - 11.5296j, 1.51648 + 16.8822j, -1.31708 - 12.4992j, 0.443603 + 3.66282j),
        1: (-0.0730384 - 0.0608598j, 0.316437 - 0.130488j, -2.64289 + 1.95766j, 13.9617 - 8.92706j, -35.9884 + 25.271j, 49.5323 - 38.9777j, -34.8388 + 30.1032j, 9.83576 - 9.12289j),
        0: (-0.369392 - 0.616894j, 0.582141 - 1.54129j, -4.2332 + 13.9746j, 15.4346 - 56.4738j, -34.026 + 106.817j, 42.3779 - 83.2642j, -26.6004 + 5.86237j, 6.4982 + 15.2082j),
        -1: (-0.109009 - 0.0382752j, 1.34619 - 0.303139j, -7.57533 + 2.07457j, 30.8214 - 7.83883j, -71.9119 + 13.7515j, 94.7172 - 10.8742j, -65.1891 + 3.05573j, 18.1882 + 0.14561j),
        -2: (0.0913878 + 0.029207j, -0.205695 - 0.0047561j, 0.436792 + 0.098933j, -0.0447736 + 0.802472j, -1.91069 - 3.64271j, 3.53201 + 6.10853j, -2.64467 - 4.81807j, 0.741402 + 1.46945j),
    },
    {
        1: (-0.0732748 - 0.0617029j, 1.04861 + 0.216692j, -7.53774 - 2.85579j, 29.348 + 11.8762j, -68.0727 - 19.8783j, 92.0079 + 4.93057j, -66.4247 + 17.5978j, 19.6384 - 12.2782j),
        -1: (-0.108885 - 0.0392921j, -0.65351 - 0.122316j, 2.7747 + 3.26333j, -6.41902 - 23.391j, 9.68476 + 79.745j, -10.5191 - 141.613j, 6.89414 + 125.231j, -1.92908 - 43.441j),
    },
)
GAN_2G1_GMP_STEP_S = 1.0 / 200e6
GAN_2G1_GMP_TERMS: tuple[Term, ...] = _gmp(
    {
        2: (-0.0625941 - 0.0142818j, 0.0956533 + 0.00900184j, -0.197256 - 0.0252242j, 0.235044 + 0.0097242j, -0.101881 + 0.00776414j),
        1: (0.176832 + 0.0265921j, -0.411554 - 0.0417628j, 0.795672 + 0.146965j, -0.904609 - 0.134671j, 0.364885 + 0.0256412j),
        0: (0.930707 - 0.0506493j, -0.134627 + 0.195504j, -1.4589 - 0.410569j, 2.97014 + 0.552334j, -1.66244 - 0.229841j),
        -1: (-0.000408452 + 0.0188736j, 0.573671 - 0.0891485j, -1.43878 - 0.0446107j, 1.88831 + 0.11494j, -0.898231 - 0.0576903j),
        -2: (-0.114268 + 0.0207177j, -0.163861 - 0.0420654j, 0.454916 + 0.223106j, -0.606208 - 0.294749j, 0.279233 + 0.126344j),
    },
    {
        -3: (0.0946171 - 0.0134503j, -0.22721 + 0.102407j, 0.825701 - 0.485074j, -1.35047 + 0.945727j, 0.754396 - 0.612916j),
        3: (-0.0238986 + 0.00753547j, 0.224223 - 0.0511775j, -0.811315 + 0.176395j, 1.31147 - 0.269401j, -0.699496 + 0.152096j),
    },
)

_PN_F_MIN_HZ = 500.0  # below this the oscillator's ClockModel owns the noise
_PN_FRAME = 4096
_PN_DECIM = 16
_PN_PAD = 8
_PN_FIR = firwin(2 * _PN_DECIM * _PN_PAD + 1, 1.0 / _PN_DECIM, window=("kaiser", 9.0)) * _PN_DECIM
_EDGE = 0.02  # Gaussian-smoothed band edge, fraction of the source rate
_EDGE_GUARD = 300  # source samples: three edge filters, each below 1e-14 after 100 samples
_SETTLE = 16.0  # time constants kept as guard: exp(-16) = 1e-7
_BLOCK = 16_384
_CACHE_BLOCKS = 16
_MAX_DAC_ALIAS = 0.05
_MIN_CHECKED = 256.0  # unit-power samples needed to judge bandwidth: a clipped burst edge alone looks wideband


def _db(x: float) -> float:
    return 10.0 ** (x / 20.0)


def _cycles(start: int, count: int, freq_hz: float, rate_hz: float) -> np.ndarray:
    """Phase in cycles of a tone referenced to sample 0; the offset at ``start`` is exact at any index."""
    step = Fraction(freq_hz) / Fraction(rate_hz)
    return float(step * start % 1) + float(step) * np.arange(count, dtype=np.float64)


class Burst(NamedTuple):
    """PA-on interval ``[start, stop)`` in source samples and the LO offset used during it."""

    start: int
    stop: int
    lo_offset_hz: float = 0.0


@dataclass(frozen=True)
class Dac:
    """Zero-order-hold DAC pair, two's-complement codes. Full scale sits ``backoff_db`` above unit RMS.

    ``inl_lsb`` is the peak of a random bow-plus-S error curve and ``dnl_lsb`` the RMS of random code-to-code step errors.
    Code 0 gives exactly zero: the static offset of the real part is included in ``IqModulator.leak_dbc``.

    The rate is snapped to an integer multiple or fraction of the source rate (at most the internal rate). ``None`` stands
    for an interpolating DAC with inverse-sinc correction: codes are quantised once per source sample, without images or droop.
    """

    rate_hz: float | None = None
    bits: int = 12
    backoff_db: float = 12.0
    inl_lsb: float = 0.5
    dnl_lsb: float = 0.2
    clock_spur_hz: float = 0.0
    clock_spur_dbc: float = -math.inf

    def __post_init__(self) -> None:
        """Validate."""
        if not 2 <= self.bits <= 16:  # noqa: PLR2004
            raise ValueError("bits must be in [2, 16]")
        if self.rate_hz is not None and self.rate_hz <= 0.0:
            raise ValueError("rate_hz must be positive")

    def levels(self, seed: int) -> np.ndarray:
        """Output level of every code (most negative first) for the I and Q converters, ``(2, 2**bits)``, in units of full scale."""
        n = 1 << self.bits
        rng = np.random.default_rng(derive_seed(seed, "dac", "inl"))
        u = np.linspace(-1.0, 1.0, n)
        out = np.empty((2, n))
        for row in out:
            bow, ess = rng.normal(0.0, 1.0, 2)
            shape = bow * (1.0 - u**2) + ess * 2.598 * u * (1.0 - u**2)
            row[:] = np.arange(n) + self.inl_lsb * shape / np.max(np.abs(shape)) + rng.normal(0.0, self.dnl_lsb / math.sqrt(2.0), n)
            row -= row[n // 2]
        return out * (2.0 / n)


@dataclass(frozen=True)
class IqModulator:
    """Baseband low-pass pair and quadrature mixer.

    The filters are Chebyshev-I (``order``, ``ripple_db``, pass-band edge ``corner_hz``). I and Q differ by a static gain and
    phase, a time skew and a corner mismatch, so image rejection depends on frequency. ``cim3_dbc`` is the counter third-order
    product a unit-power tone at ``f`` leaves at ``-3f``; ``leak_dbc`` is LO leakage relative to unit signal power.
    """

    corner_hz: float = 10e6
    order: int = 3
    ripple_db: float = 0.1
    gain_db: float = 0.0
    phase_deg: float = 0.0
    skew_s: float = 0.0
    corner_mismatch: float = 0.0
    leak_dbc: float = -math.inf
    leak_phase_rad: float = 0.0
    cim3_dbc: float = -math.inf

    def __post_init__(self) -> None:
        """Validate."""
        if self.corner_hz <= 0.0 or self.order < 1 or self.ripple_db <= 0.0 or abs(self.corner_mismatch) >= 1.0:
            raise ValueError("corner_hz and ripple_db must be positive, order >= 1 and |corner_mismatch| < 1")

    def branch_response(self, f_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Complex I and Q branch gains including static imbalance, with the nominal DC group delay removed."""
        _, poles, _ = cheb1ap(self.order, self.ripple_db)
        delay = float(np.sum(1.0 / -poles).real) / (2.0 * np.pi * self.corner_hz)
        out = []
        for sign in (1.0, -1.0):
            s = 1j * f_hz / (self.corner_hz * (1.0 + 0.5 * sign * self.corner_mismatch))
            h = np.prod([p / (p - s) for p in poles], axis=0)
            h = h * np.exp(2j * np.pi * f_hz * (delay - 0.5 * sign * self.skew_s))
            out.append(h * _db(0.5 * sign * self.gain_db) * np.exp(-0.5j * sign * math.radians(self.phase_deg)))
        return out[0], out[1]

    def image_rejection_db(self, f_hz: np.ndarray | float) -> np.ndarray:
        """Wanted-to-image power ratio for a baseband tone at ``f_hz`` (its image appears at ``-f_hz``)."""
        f = np.atleast_1d(np.asarray(f_hz, dtype=np.float64))
        (gi, gq), (mi, mq) = self.branch_response(f), self.branch_response(-f)
        return 20.0 * np.log10(np.abs(gi + gq) / np.maximum(np.abs(mi - mq), 1e-300))

    @property
    def settling_s(self) -> float:
        """Slowest time constant of the filters."""
        _, poles, _ = cheb1ap(self.order, self.ripple_db)
        return 1.0 / (2.0 * np.pi * self.corner_hz * (1.0 - 0.5 * abs(self.corner_mismatch)) * float(np.min(-poles.real)))


@dataclass(frozen=True)
class Synthesizer:
    """Type-II second-order PLL. All levels hold at ``carrier_hz`` and scale by ``20 log10`` to another carrier.

    ``inband_dbc_hz`` (with a 1/f corner) is low-pass filtered and the VCO noise (Leeson: 1/f^2 fixed at 1 MHz, 1/f^3 below
    ``vco_flicker_hz``) high-pass filtered by the loop; ``floor_dbc_hz`` adds the buffer floor. Before every burst the loop
    is retuned ``lock_lead_s`` early by the LO hop plus ``startup_step_hz``; PA turn-on then kicks the VCO by ``pull_hz``.
    """

    carrier_hz: float = 2.44e9
    ref_hz: float = 32e6
    inband_dbc_hz: float = -90.0
    inband_flicker_hz: float = 1e3
    loop_hz: float = 100e3
    damping: float = 0.7
    vco_1mhz_dbc_hz: float = -120.0
    vco_flicker_hz: float = 200e3
    floor_dbc_hz: float = -150.0
    ref_spur_dbc: float = -math.inf
    frac_spur_dbc: float = -math.inf
    startup_step_hz: float = 0.0
    lock_lead_s: float = 0.0
    pull_hz: float = 0.0

    def __post_init__(self) -> None:
        """Validate."""
        if min(self.carrier_hz, self.ref_hz, self.loop_hz) <= 0.0 or not 0.0 < self.damping < 1.0:
            raise ValueError("carrier_hz, ref_hz and loop_hz must be positive and damping in (0, 1)")

    def error_response(self, f_hz: np.ndarray) -> np.ndarray:
        """VCO-noise transfer ``E = s^2 / (s^2 + 2*zeta*wn*s + wn^2)``; the reference path is ``1 - E``."""
        s = 1j * np.asarray(f_hz, dtype=np.float64) / self.loop_hz
        return s * s / (s * s + 2.0 * self.damping * s + 1.0)

    def ssb_noise(self, f_hz: np.ndarray, carrier_hz: float | None = None) -> np.ndarray:
        """Single-sideband phase noise L(f) as a linear ratio per Hz (equals the two-sided PSD of phase in rad^2/Hz)."""
        f = np.abs(np.asarray(f_hz, dtype=np.float64))
        e = self.error_response(f)
        reference = 10.0 ** (self.inband_dbc_hz / 10.0) * (1.0 + self.inband_flicker_hz / f)
        vco = 10.0 ** (self.vco_1mhz_dbc_hz / 10.0) * (1e6 / f) ** 2 * (1.0 + self.vco_flicker_hz / f)
        total = np.abs(1.0 - e) ** 2 * reference + np.abs(e) ** 2 * vco + 10.0 ** (self.floor_dbc_hz / 10.0)
        return total * ((carrier_hz or self.carrier_hz) / self.carrier_hz) ** 2

    def step_phase_rad(self, t_s: np.ndarray, step_hz: float) -> np.ndarray:
        """Loop phase error ``t_s`` after a frequency step (Gardner, Phaselock Techniques, type-II transient)."""
        wn = 2.0 * np.pi * self.loop_hz
        wd = wn * math.sqrt(1.0 - self.damping**2)
        return 2.0 * np.pi * step_hz / wd * np.exp(-self.damping * wn * t_s) * np.sin(wd * t_s)

    def spurs(self, carrier_hz: float) -> tuple[tuple[float, float], ...]:
        """``(offset_hz, dBc)`` of the reference spur and of the integer-boundary fractional spur at ``carrier_hz``.

        The loop filter is taken to cut the latter by 40 dB per decade beyond twice the loop bandwidth (illustrative).
        """
        scale = 20.0 * math.log10(carrier_hz / self.carrier_hz)
        boundary = abs(carrier_hz - round(carrier_hz / self.ref_hz) * self.ref_hz)
        rolloff = -10.0 * math.log10(1.0 + (boundary / (2.0 * self.loop_hz)) ** 4)
        found = ((self.ref_hz, self.ref_spur_dbc + scale), (boundary, self.frac_spur_dbc + scale + rolloff))
        return tuple((f, level) for f, level in found if f > 0.0 and math.isfinite(level))


@dataclass(frozen=True)
class Oscillator:
    """Crystal reference. Fractional error = initial + a1*dT + a3*dT^3 + A*ln(1 + B*days), all in ppm.

    The cubic is the AT-cut law (a3 near 1.05e-4 ppm/K^3 uncompensated; a TCXO keeps a small residual). The logarithmic
    ageing law is the one of MIL-PRF-55310. ``kind`` selects the noise of :data:`torchsig.world.clocks.OSCILLATOR_PRESETS`.
    """

    kind: str = "tcxo"
    initial_ppm: float = 0.0
    a1_ppm_per_k: float = 0.0
    a3_ppm_per_k3: float = 0.0
    turnover_c: float = 25.0
    ageing_ppm: float = 0.0
    ageing_per_day: float = 0.05

    def ffo(self, temperature_c: float = 25.0, age_days: float = 0.0) -> float:
        """Fractional frequency error (dimensionless, positive = fast)."""
        d = temperature_c - self.turnover_c
        return 1e-6 * (self.initial_ppm + self.a1_ppm_per_k * d + self.a3_ppm_per_k3 * d**3 + self.ageing_ppm * math.log1p(self.ageing_per_day * age_days))

    def drift_per_s(self, temperature_c: float, age_days: float, temperature_rate_k_per_s: float) -> float:
        """Time derivative of :meth:`ffo` for a temperature ramp plus ageing."""
        d = temperature_c - self.turnover_c
        thermal = (self.a1_ppm_per_k + 3.0 * self.a3_ppm_per_k3 * d * d) * temperature_rate_k_per_s
        ageing = self.ageing_ppm * self.ageing_per_day / (1.0 + self.ageing_per_day * age_days) / 86_400.0
        return 1e-6 * (thermal + ageing)


@dataclass(frozen=True)
class PowerAmplifier:
    """Bounded static nonlinearity followed by generalised-memory-polynomial terms, bias memory, heat and traps.

    A unit-power input drives the amplifier ``ibo_db`` below normalised amplitude 1, which is Rapp saturation, the Saleh
    output peak or the edge of a polynomial's fitted range (inputs beyond it are clipped there).

    * ``rapp``: ``g = (1 + a^2p)^(-1/2p)``; ``saleh``: ``g = 2/(1 + a^2)``; ``polynomial``: ``g = min(1, 1/a)``.
    * AM/PM for all: ``A*a^q1 / (1 + (a/B)^q2)`` radians with ``ampm = (A, B, q1, q2)`` (modified Rapp; Saleh for q = 2).
    * ``terms`` follow Morgan et al., IEEE Trans. Signal Process. 54(10), 2006, with delays in steps of ``memory_step_s``;
      delays may be negative, as in models fitted to time-aligned output.
    * ``bias_coeff`` multiplies the envelope power (unit = nominal) low-passed with ``bias_tau_s`` (video-bandwidth memory).
    * ``thermal`` holds Foster sections ``(tau_s, gain_db, phase_deg)`` reached after long transmission. The trap changes gain
      by ``trap_db``, fills with ``trap_capture_s`` while on and empties with ``trap_release_s`` while off (GaN drain lag).
    * ``harmonics_dbc`` are the levels at 2 and 3 times the carrier; render them with ``FingerprintedWaveform(harmonic=k)``.
    """

    technology: str = "generic"
    model: Literal["rapp", "saleh", "polynomial"] = "rapp"
    ibo_db: float = 10.0
    smoothness: float = 2.0
    ampm: tuple[float, float, float, float] = (0.0, 1.0, 2.0, 2.0)
    terms: tuple[Term, ...] = ((0, 0, 0, 1.0 + 0.0j),)
    memory_step_s: float = 0.0
    bias_tau_s: float = 0.0
    bias_coeff: complex = 0.0j
    thermal: tuple[tuple[float, float, float], ...] = ()
    trap_db: float = 0.0
    trap_capture_s: float = 1e-6
    trap_release_s: float = 1e-3
    harmonics_dbc: tuple[float, float] = (-50.0, -60.0)

    def __post_init__(self) -> None:
        """Validate."""
        if self.model not in {"rapp", "saleh", "polynomial"}:
            raise ValueError(f"unknown PA model {self.model!r}")
        if self.smoothness <= 0.0 or self.ampm[1] <= 0.0 or self.memory_step_s < 0.0 or self.bias_tau_s < 0.0:
            raise ValueError("smoothness and the AM/PM knee must be positive; time constants must not be negative")
        if any(k < 0 for k, *_ in self.terms) or not any(k == 0 for k, *_ in self.terms):
            raise ValueError("terms need k >= 0 and at least one linear (k = 0) term")
        if min(self.trap_capture_s, self.trap_release_s, *(tau for tau, *_ in self.thermal)) <= 0.0:
            raise ValueError("thermal and trap time constants must be positive")

    def limit(self, v: np.ndarray) -> np.ndarray:
        """Static AM/AM and AM/PM of normalised input ``v``."""
        a = np.abs(v)
        if self.model == "rapp":
            g = (1.0 + a ** (2.0 * self.smoothness)) ** (-0.5 / self.smoothness)
        elif self.model == "saleh":
            g = 2.0 / (1.0 + a * a)
        else:
            g = 1.0 / np.maximum(a, 1.0)
        gain, knee, q1, q2 = self.ampm
        return v * g * np.exp(1j * gain * a**q1 / (1.0 + (a / knee) ** q2)) if gain else v * g

    def cw_gain(self, amplitude: np.ndarray | float) -> np.ndarray:
        """Complex gain for a settled carrier-frequency tone of normalised input amplitude (1 = saturation)."""
        a = np.asarray(amplitude, dtype=np.float64)
        w = self.limit(a.astype(np.complex128))
        y = sum(c * w * np.abs(w) ** k for k, _, _, c in self.terms)
        return y / a * (1.0 + self.bias_coeff * np.abs(w) ** 2 / self.drive**2)

    @property
    def drive(self) -> float:
        """Normalised RMS input amplitude."""
        return _db(-self.ibo_db)

    @property
    def p1db_db(self) -> float:
        """Input power of 1 dB gain compression, dB relative to normalised amplitude 1."""
        a = np.geomspace(1e-3, 10.0 if self.model != "polynomial" else 1.0, 20_001)
        loss = 20.0 * np.log10(np.abs(self.cw_gain(a)) / abs(self.cw_gain(1e-4)))
        below = np.nonzero(loss <= -1.0)[0]
        if below.size == 0:
            raise ValueError("this amplifier does not reach 1 dB compression within its fitted range")
        return float(20.0 * np.log10(a[below[0]]))

    @property
    def iip3_db(self) -> float:
        """Per-tone input third-order intercept, dB relative to amplitude 1 (``inf`` when there is no cubic term)."""
        a = 1e-3
        cubic = abs(self.cw_gain(a) / self.cw_gain(1e-6) - 1.0) / a**2
        return math.inf if cubic < 1e-2 else -10.0 * math.log10(cubic)  # noqa: PLR2004 - below 1e-2 only rounding is left


@dataclass(frozen=True)
class OutputNetwork:
    """Single-tuned output filter (``half_bandwidth_hz``) and antenna mismatch.

    ``reflection`` is the product of source and antenna reflection coefficients and ``round_trip_s`` the feeder echo delay.
    """

    half_bandwidth_hz: float = math.inf
    reflection: complex = 0.0j
    round_trip_s: float = 0.0

    def __post_init__(self) -> None:
        """Validate."""
        if self.half_bandwidth_hz <= 0.0 or abs(self.reflection) >= 1.0 or self.round_trip_s < 0.0:
            raise ValueError("half_bandwidth_hz must be positive, |reflection| < 1 and round_trip_s >= 0")

    def response(self, f_hz: np.ndarray) -> np.ndarray:
        """Complex gain versus offset from the carrier, unity at the carrier, DC group delay of the filter removed."""
        x = f_hz / self.half_bandwidth_hz
        echo = (1.0 - self.reflection) / (1.0 - self.reflection * np.exp(-2j * np.pi * f_hz * self.round_trip_s))
        return np.exp(1j * x) / (1.0 + 1j * x) * echo

    @property
    def settling_s(self) -> float:
        """Slowest time constant."""
        rho = abs(self.reflection)
        echo = self.round_trip_s / -math.log(rho) if rho and self.round_trip_s else 0.0
        return 1.0 / (2.0 * np.pi * self.half_bandwidth_hz) + echo


@dataclass(frozen=True)
class PowerRamp:
    """Turn-on and turn-off envelope. The rise starts at the burst start and the fall ends at the burst stop.

    Edges are ``sin^2(pi*u/2)`` raised to a shape exponent. The rise is followed by a damped ring (peak near ``overshoot``) and
    the carrier phase settles by ``chirp_rad`` with ``chirp_tau_s``.
    """

    rise_s: float = 2e-6
    fall_s: float = 2e-6
    rise_shape: float = 1.0
    fall_shape: float = 1.0
    overshoot: float = 0.0
    ring_hz: float = 200e3
    ring_tau_s: float = 2e-6
    chirp_rad: float = 0.0
    chirp_tau_s: float = 5e-6

    def __post_init__(self) -> None:
        """Validate."""
        if min(self.rise_s, self.fall_s) < 0.0 or min(self.rise_shape, self.fall_shape, self.ring_hz, self.ring_tau_s, self.chirp_tau_s) <= 0.0:
            raise ValueError("ramp times must not be negative; shapes, ring and time constants must be positive")

    def envelope(self, t_on_s: np.ndarray, t_left_s: np.ndarray) -> np.ndarray:
        """Complex envelope ``t_on_s`` after the burst start and ``t_left_s`` before its stop."""
        up = np.clip(t_on_s / max(self.rise_s, 1e-15), 0.0, 1.0)
        down = np.clip(t_left_s / max(self.fall_s, 1e-15), 0.0, 1.0)
        edge = np.sin(0.5 * np.pi * up) ** (2.0 * self.rise_shape) * np.sin(0.5 * np.pi * down) ** (2.0 * self.fall_shape)
        after = np.maximum(t_on_s - self.rise_s, 0.0)
        ring = 1.0 + self.overshoot * np.exp(-after / self.ring_tau_s) * np.sin(2.0 * np.pi * self.ring_hz * after)
        return edge * ring * np.exp(1j * self.chirp_rad * np.exp(-np.maximum(t_on_s, 0.0) / self.chirp_tau_s))


# Slow variation of one device (illustrative): per kelvin with a device-specific sign and size, and per power cycle.
_IQ_GAIN_DB_PER_K, _IQ_PHASE_DEG_PER_K, _LEAK_PER_K, _PSAT_DB_PER_K = 0.002, 0.01, 0.004, -0.01
_IQ_GAIN_DB_SESSION, _IQ_PHASE_DEG_SESSION, _LEAK_SESSION = 0.02, 0.1, 0.15


@dataclass(frozen=True)
class HardwareTwin:
    """All persistent parameters of one transmitter.

    ``seed`` fixes the converter tables; ``seed`` and ``session`` (power cycle) together fix the oscillator and synthesiser
    noise. Captures meant to be independent must therefore use different sessions, see :meth:`at`.
    """

    tx_id: str
    device_class: str = "custom"
    seed: int = 0
    carrier_hz: float = 2.44e9
    dac: Dac = field(default_factory=Dac)
    iq: IqModulator = field(default_factory=IqModulator)
    synth: Synthesizer = field(default_factory=Synthesizer)
    osc: Oscillator = field(default_factory=Oscillator)
    pa: PowerAmplifier = field(default_factory=PowerAmplifier)
    output: OutputNetwork = field(default_factory=OutputNetwork)
    ramp: PowerRamp = field(default_factory=PowerRamp)
    temperature_c: float = 25.0
    age_days: float = 0.0
    session: int | None = None

    def __post_init__(self) -> None:
        """Validate."""
        if not self.tx_id.strip() or self.carrier_hz <= 0.0:
            raise ValueError("tx_id must not be blank and carrier_hz must be positive")

    def at(self, *, temperature_c: float = 25.0, age_days: float = 0.0, session: int | None = None) -> HardwareTwin:
        """Return the same device at another temperature, age and power cycle. Call it on the 25 C reference device.

        Temperature moves IQ balance, LO leakage and saturated power with device-specific coefficients. Each ``session``
        (power cycle) re-runs the transmitter's own calibration, leaves a slightly different residual and draws new
        oscillator and phase noise.
        """
        if self.temperature_c != 25.0 or self.age_days != 0.0 or self.session is not None:  # noqa: PLR2004
            raise ValueError("at() must be called on the reference device (25 C, age 0, no session)")
        dt = temperature_c - 25.0
        tc = np.random.default_rng(derive_seed(self.seed, "tempco", "iq")).normal(size=4) * dt
        ses = np.zeros(4) if session is None else np.random.default_rng(derive_seed(self.seed, "session", "iq", session)).normal(size=4)
        leak = _db(self.iq.leak_dbc) * np.exp(1j * self.iq.leak_phase_rad)
        leak *= 1.0 + _LEAK_PER_K * complex(tc[2], tc[3]) + _LEAK_SESSION * complex(ses[2], ses[3])
        iq = replace(
            self.iq,
            gain_db=float(self.iq.gain_db + _IQ_GAIN_DB_PER_K * tc[0] + _IQ_GAIN_DB_SESSION * ses[0]),
            phase_deg=float(self.iq.phase_deg + _IQ_PHASE_DEG_PER_K * tc[1] + _IQ_PHASE_DEG_SESSION * ses[1]),
            leak_dbc=float(20.0 * np.log10(abs(leak))) if leak else -math.inf,
            leak_phase_rad=float(np.angle(leak)),
        )
        return replace(self, iq=iq, pa=replace(self.pa, ibo_db=self.pa.ibo_db + _PSAT_DB_PER_K * dt), temperature_c=temperature_c, age_days=age_days, session=session)

    def clock(self, *, horizon_s: float = 60.0, temperature_rate_k_per_s: float = 0.0, offset_s: float = 0.0) -> ClockModel:
        """Reference oscillator as the one ``tx_clock`` that shifts carrier AND symbol timing."""
        from torchsig.world.clocks import OSCILLATOR_PRESETS, ClockModel  # noqa: PLC0415 - transforms stay importable without torchsig.world

        adev, rwfm, _ = OSCILLATOR_PRESETS[self.osc.kind]
        return ClockModel(
            offset_s=offset_s,
            ffo=self.osc.ffo(self.temperature_c, self.age_days),
            drift_per_s=self.osc.drift_per_s(self.temperature_c, self.age_days, temperature_rate_k_per_s),
            white_fm_adev_1s=adev,
            random_walk_fm=rwfm,
            seed=derive_seed(self.noise_seed, "oscillator", "noise"),
            horizon_s=horizon_s,
        )

    @property
    def noise_seed(self) -> int:
        """Seed of everything random in one power cycle."""
        return derive_seed(self.seed, "power_cycle", "noise", 0 if self.session is None else self.session + 1)

    def to_metadata_dict(self) -> dict[str, Any]:
        """JSON-safe parameters; complex numbers become ``[real, imag]``."""

        def safe(v: Any) -> Any:
            if isinstance(v, dict):
                return {k: safe(x) for k, x in v.items()}
            if isinstance(v, (tuple, list)):
                return [safe(x) for x in v]
            if isinstance(v, complex):
                return [v.real, v.imag]
            return None if isinstance(v, float) and not math.isfinite(v) else v

        return safe(asdict(self))


class _PhaseNoise:
    """Random-access stationary Gaussian phase with a given PSD.

    Layer 0 runs at the full rate and every further layer 16 times slower; each owns a separate band. Inside a layer,
    independently seeded spectral frames overlap by half under a sine window (whose squares sum to 1).
    """

    def __init__(self, synth: Synthesizer, carrier_hz: float, rate_hz: float, seed: int) -> None:
        self._seed = seed
        self._amp: list[np.ndarray] = []
        self._win = np.sin(np.pi * (np.arange(_PN_FRAME) + 0.5) / _PN_FRAME)
        rate, top = rate_hz, math.inf
        while top > _PN_F_MIN_HZ:
            f = np.fft.rfftfreq(_PN_FRAME, 1.0 / rate)
            low = max(rate / 64.0, _PN_F_MIN_HZ)
            amp = np.zeros(f.size)
            band = (f >= low) & (f < top)
            band[-1] = False
            amp[band] = np.sqrt(0.5 * _PN_FRAME * rate * synth.ssb_noise(f[band], carrier_hz))
            self._amp.append(amp)
            rate, top = rate / _PN_DECIM, low

    def read(self, start: int, count: int, layer: int = 0) -> np.ndarray:
        """Phase in radians on the absolute grid of ``layer``."""
        hop = _PN_FRAME // 2
        first, last = start // hop - 1, (start + count - 1) // hop
        buf = np.zeros((last - first + 2) * hop)
        for m in range(first, last + 1):
            re, im = np.random.default_rng(derive_seed(self._seed, "pll", str(layer), m)).standard_normal((2, hop + 1))
            buf[(m - first) * hop :][:_PN_FRAME] += self._win * sfft.irfft(self._amp[layer] * (re + 1j * im), _PN_FRAME)
        out = buf[start - first * hop :][:count]
        if layer + 1 < len(self._amp):
            lo = start // _PN_DECIM - _PN_PAD
            hi = (start + count - 1) // _PN_DECIM + _PN_PAD + 2
            slow = upfirdn(_PN_FIR, self.read(lo, hi - lo, layer + 1), _PN_DECIM)
            out = out + slow[start - lo * _PN_DECIM + _PN_DECIM * _PN_PAD :][:count]
        return out


class FingerprintedWaveform:
    """A :class:`~torchsig.world.contracts.WaveformSource` as radiated by one hardware twin.

    Args:
        source: Clean baseband, unit average power while transmitting. Content above about 0.44 of its sample rate is rolled off.
        twin: Device. Pass ``twin.clock()`` to the renderer separately.
        bursts: PA-on intervals in source samples, sorted and disjoint. Outside them the output is off. ``None`` means the
            transmitter has been on for ever: no ramps, no lock-in, no droop.
        carrier_hz: Actual carrier (default the twin's); sets phase-noise scaling and, with the LO hop, the fractional spur.
        oversample: Internal rate multiple (2, 4 or 8). At 4, products up to 7th order cannot alias into the output band.
        harmonic: 1 for the wanted signal; 2 or 3 for the harmonic radiated at that multiple of the carrier (give the
            renderer ``tx_carrier_hz = harmonic * carrier_hz``). It is band-limited to the source rate.

    Work is done on a fixed absolute block grid, so reads are bit-identical for any order or chunking.
    """

    def __init__(
        self,
        source: WaveformSource,
        twin: HardwareTwin,
        *,
        bursts: Sequence[Burst | tuple[int, int] | tuple[int, int, float]] | None = None,
        carrier_hz: float | None = None,
        oversample: int = 4,
        harmonic: int = 1,
    ) -> None:
        if oversample not in {2, 4, 8}:
            raise ValueError("oversample must be 2, 4 or 8")
        if harmonic not in {1, 2, 3}:
            raise ValueError("harmonic must be 1, 2 or 3")
        self.source, self.twin, self.harmonic = source, twin, harmonic
        self.sample_rate_hz = fs = float(source.sample_rate_hz)
        self.carrier_hz = float(twin.carrier_hz if carrier_hz is None else carrier_hz)
        self.bursts = None if bursts is None else tuple(Burst(*b) for b in bursts)
        self._os = oversample
        self._rate = fs * oversample
        self._levels = twin.dac.levels(twin.seed)
        self._noise = _PhaseNoise(twin.synth, self.carrier_hz, self._rate, twin.noise_seed)
        self._spur_phases = np.random.default_rng(derive_seed(twin.noise_seed, "spur", "phase")).uniform(0.0, 1.0, 3)
        self._dac_step, self._dac_hz = self._snap_dac()

        pa = twin.pa
        self._polys: dict[tuple[int, int], np.ndarray] = {}  # (signal delay, envelope delay) -> coefficients of |w|^k
        order = max(k for k, *_ in pa.terms)
        for k, m, lag, c in pa.terms:
            key = (m, m + lag if k else m) if pa.memory_step_s else (0, 0)
            self._polys.setdefault(key, np.zeros(1 + order, dtype=np.complex128))[k] += c
        longest = max(abs(m) for key in self._polys for m in key)
        memory = _SETTLE * (twin.iq.settling_s + twin.output.settling_s + pa.bias_tau_s) + longest * pa.memory_step_s + abs(twin.iq.skew_s)
        guard = _EDGE_GUARD + math.ceil(memory * fs)
        length = sfft.next_fast_len(max(_BLOCK, 4 * guard) + 2 * guard)
        self._guard, self._block = guard, length - 2 * guard
        self._norm = complex(pa.cw_gain(pa.drive)) * pa.drive
        self._prepare_filters(length)
        self._prepare_bursts()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples from absolute index ``start``; indices below 0 are zero."""
        start, count = int(start), int(count)
        out = np.zeros(count, dtype=np.complex64)
        lo, hi = max(start, 0), start + count
        for b in range(lo // self._block, -(-hi // self._block)):
            s0 = b * self._block
            i, j = max(lo, s0), min(hi, s0 + self._block)
            out[i - start : j - start] = self._cached(b)[i - s0 : j - s0]
        return out

    def _cached(self, b: int) -> np.ndarray:
        hit = self._cache.get(b)
        if hit is None:
            hit = self._cache[b] = self._render(b * self._block)
            if len(self._cache) > _CACHE_BLOCKS:
                self._cache.popitem(last=False)
        return hit

    def _snap_dac(self) -> tuple[int, float]:
        """Hold length in internal samples and the resulting update rate."""
        ratio = 1.0 if self.twin.dac.rate_hz is None else self.twin.dac.rate_hz / self.sample_rate_hz
        up = max((m for m in (1, 2, 4, 8) if m <= min(ratio, self._os)), default=0)
        step = self._os // up if up else self._os * round(1.0 / ratio)
        return step, self._rate / step

    def _prepare_filters(self, length: int) -> None:
        f = sfft.fftfreq(length * self._os, 1.0 / self._rate)
        x = f / self.sample_rate_hz
        # Unit pass-band falling as a Gaussian-smoothed step at +/- fs/2 (compact in time, so blocks join without seams).
        z = (np.abs(x) - 0.5) / _EDGE
        edge = 0.5 * erfc(np.clip(z, -7.0, 7.0))
        self._interp = edge * self._os
        gi, gq = self.twin.iq.branch_response(f)
        hold = (edge if self.twin.dac.rate_hz is None else np.sinc(f / self._dac_hz)) * self._dac_step
        self._h_same, self._h_image = 0.5 * hold * (gi + gq), 0.5 * hold * (gi - gq)
        self._f = f
        self._h_out = edge * self.twin.output.response(f)

    def _prepare_bursts(self) -> None:
        """Validate the schedule and carry heat and trap states from burst to burst."""
        pa, fs = self.twin.pa, self.sample_rate_hz
        self._taus = np.array([[tau, tau] for tau, *_ in pa.thermal] + [[pa.trap_capture_s, pa.trap_release_s]])
        self._droop = np.array([math.log(10.0) / 20.0 * g + 1j * math.radians(p) for _, g, p in pa.thermal] + [math.log(10.0) / 20.0 * pa.trap_db])
        if self.bursts is None:
            return
        shortest = (self.twin.ramp.rise_s + self.twin.ramp.fall_s) * fs
        state = np.zeros(len(self._taus))
        states, steps = [], []
        previous: Burst | None = None
        for b in self.bursts:
            if b.stop - b.start < max(shortest, 1.0):
                raise ValueError(f"burst {b} is shorter than the {shortest:.1f}-sample power ramps")
            if self.harmonic * abs(b.lo_offset_hz) > 0.5 * fs:
                raise ValueError(f"burst {b} hops outside the source band at harmonic {self.harmonic}")
            if previous is not None:
                if b.start < previous.stop:
                    raise ValueError("bursts must be sorted and must not overlap")
                state = state * np.exp(-(b.start - previous.stop) / fs / self._taus[:, 1])
            states.append(state)
            steps.append(b.lo_offset_hz - (previous.lo_offset_hz if previous else 0.0) + self.twin.synth.startup_step_hz)
            state = 1.0 - (1.0 - state) * np.exp(-(b.stop - b.start) / fs / self._taus[:, 0])
            previous = b
        self._states, self._steps = states, steps
        self._starts = np.array([b.start for b in self.bursts], dtype=np.int64)
        self._stops = np.array([b.stop for b in self.bursts], dtype=np.int64)

    def _schedule(self, start: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        """LO phase (rad) and complex output gate on internal samples; ``start`` is an internal index."""
        phase, gate = np.zeros(count), np.zeros(count, dtype=np.complex128)
        if self.bursts is None:
            gate[:] = 1.0
            return self._spur_phase(start, count, self.carrier_hz), gate
        synth, os = self.twin.synth, self._os
        for i in range(*self._intersecting(start, count)):
            b = self.bursts[i]
            lo, hi = max(b.start * os, start), min(b.stop * os, start + count)
            t = np.arange(lo - b.start * os, hi - b.start * os, dtype=np.float64) / self._rate
            sel = slice(lo - start, hi - start)
            # The loop lags a retune by its phase error; a PA kick on the VCO shows up directly.
            phase[sel] = synth.step_phase_rad(t, synth.pull_hz) - synth.step_phase_rad(t + synth.lock_lead_s, self._steps[i])
            phase[sel] += self._spur_phase(lo, hi - lo, self.carrier_hz + b.lo_offset_hz)
            if b.lo_offset_hz:
                phase[sel] += 2.0 * np.pi * _cycles(lo, hi - lo, b.lo_offset_hz, self._rate)
            left = (b.stop - b.start) / self.sample_rate_hz - t
            droop = sum(d * (1.0 - (1.0 - s0) * np.exp(-t / tau)) for d, s0, (tau, _) in zip(self._droop, self._states[i], self._taus, strict=True) if d)
            gate[sel] = self.twin.ramp.envelope(t, left) * np.exp(droop)
        return phase, gate

    def _spur_phase(self, start: int, count: int, carrier_hz: float) -> np.ndarray:
        """Synthesiser spurs as phase modulation: a line at ``dBc`` on each side needs ``2 * 10^(dBc/20)`` rad peak."""
        phase = np.zeros(count)
        for i, (f, level) in enumerate(self.twin.synth.spurs(carrier_hz)):
            if f < 0.5 * self._rate:
                phase += 2.0 * _db(level) * np.cos(2.0 * np.pi * (_cycles(start, count, f, self._rate) + self._spur_phases[i]))
        return phase

    def _intersecting(self, start: int, count: int) -> tuple[int, int]:
        """Range of burst numbers overlapping an internal-sample window."""
        return int(np.searchsorted(self._stops * self._os, start, side="right")), int(np.searchsorted(self._starts * self._os, start + count, side="left"))

    def _render(self, first: int) -> np.ndarray:
        """One output block starting at source sample ``first``."""
        twin, os = self.twin, self._os
        start = first - self._guard
        length = self._f.size // os
        i0, n = start * os, self._f.size
        if self.bursts is not None:
            a, b = self._intersecting(i0, n)
            if a >= b:
                return np.zeros(self._block, dtype=np.complex64)

        # DAC: quantised impulses whose spectrum repeats at the update rate, after ideal digital interpolation if needed.
        x = np.asarray(self.source.read(start, length), dtype=np.complex128)
        if self._dac_step > os:
            power = np.abs(sfft.fft(x)) ** 2
            outside = power[np.abs(sfft.fftfreq(length)) > 0.5 * os / self._dac_step].sum()
            energy = power.sum()
            if energy > _MIN_CHECKED * length and outside > _MAX_DAC_ALIAS * energy:
                raise ValueError(f"source occupies more than the {self._dac_hz:.3g} Hz DAC can carry; hop with Burst.lo_offset_hz or raise dac.rate_hz")
        held = np.zeros(n, dtype=np.complex128)
        grid = slice(-i0 % self._dac_step, None, self._dac_step)
        if self._dac_step < os:
            held[grid] = self._quantise(sfft.ifft(np.tile(sfft.fft(x), os) * self._interp)[grid])
        else:
            decim = self._dac_step // os
            held[grid] = self._quantise(x[-start % decim :: decim])

        # Reconstruction filters and IQ imbalance: same-side plus conjugate-image response, i.e. two real FIR branches.
        spec = sfft.fft(held)
        mirrored = np.conj(np.roll(spec[::-1], 1))
        u = sfft.ifft(self._h_same * spec + self._h_image * mirrored)
        iq = twin.iq
        if math.isfinite(iq.cim3_dbc):
            u -= 4.0 * _db(iq.cim3_dbc) * (u.real**3 + 1j * u.imag**3)
        if math.isfinite(iq.leak_dbc):
            u += _db(iq.leak_dbc) * np.exp(1j * iq.leak_phase_rad)
        if twin.dac.clock_spur_hz and math.isfinite(twin.dac.clock_spur_dbc):
            u += _db(twin.dac.clock_spur_dbc) * np.exp(2j * np.pi * (_cycles(i0, n, twin.dac.clock_spur_hz, self._rate) + self._spur_phases[2]))

        phase, gate = self._schedule(i0, n)
        phase += self._noise.read(i0, n)
        y = self._amplify(u * np.exp(1j * phase)) * gate / self._norm
        if self.harmonic > 1:
            y = _db(twin.pa.harmonics_dbc[self.harmonic - 2]) * y**self.harmonic
        y = sfft.ifft(sfft.fft(y) * self._h_out)
        return y[self._guard * os : (self._guard + self._block) * os : os].astype(np.complex64)

    def _quantise(self, x: np.ndarray) -> np.ndarray:
        dac = self.twin.dac
        full, n = _db(dac.backoff_db), 1 << dac.bits
        code = [np.clip(np.rint((rail / full + 1.0) * (n / 2)), 0, n - 1).astype(np.int64) for rail in (x.real, x.imag)]
        return full * (self._levels[0][code[0]] + 1j * self._levels[1][code[1]])

    def _amplify(self, u: np.ndarray) -> np.ndarray:
        pa = self.twin.pa
        w = pa.limit(u * pa.drive)
        late = {0: w}
        spec = sfft.fft(w) if len(self._polys) > 1 else None
        for m in {m for key in self._polys for m in key} - {0}:
            late[m] = sfft.ifft(spec * np.exp(-2j * np.pi * self._f * m * pa.memory_step_s))
        power = {m: (z.real**2 + z.imag**2) for m, z in late.items()}
        y = np.zeros(u.size, dtype=np.complex128)
        for (m, envelope), poly in self._polys.items():
            step = 1 if poly[1::2].any() else 2
            y += late[m] * np.polynomial.polynomial.polyval(power[envelope] ** (step / 2), poly[::step])
        if pa.bias_coeff:
            y *= 1.0 + pa.bias_coeff * sfft.ifft(sfft.fft(power[0]) / (1.0 + 2j * np.pi * self._f * pa.bias_tau_s)).real / pa.drive**2
        return y


def split_hops(waveform: BurstWaveform) -> tuple[BurstWaveform, tuple[Burst, ...]]:
    """Separate a frequency-hopping :class:`~torchsig.world.contracts.BurstWaveform` into un-hopped baseband and LO hops.

    A synthesiser-hopped radio leaks and images around the *hopped* carrier, so its twin must see the baseband before the
    hop: ``base, bursts = split_hops(w); FingerprintedWaveform(base, twin, bursts=bursts)``.
    """
    ordered = sorted(waveform.bursts, key=lambda b: b[0])
    base = replace(waveform, bursts=tuple((s0, iq, 0.0) for s0, iq, _ in ordered))
    return base, tuple(Burst(int(s0), int(s0) + len(iq), float(f0)) for s0, iq, f0 in ordered)


@dataclass(frozen=True)
class DeviceClass:
    """Nominal device plus production spread: ``"stage.field" -> ("add" | "scale", sigma)``.

    ``add`` is Gaussian in the field's unit; ``scale`` multiplies by ``exp(sigma * gauss)``.
    """

    nominal: HardwareTwin
    spread: dict[str, tuple[Literal["add", "scale"], float]] = field(default_factory=dict)

    def sample(self, tx_id: str, seed: int) -> HardwareTwin:
        """Draw one device; the same ``seed`` always gives the same device."""
        rng = np.random.default_rng(derive_seed(seed, "device", self.nominal.device_class))
        changes: dict[str, dict[str, Any]] = {}
        for key, (kind, sigma) in {**_COMMON_SPREAD, **self.spread}.items():
            stage, name = key.split(".")
            value = getattr(getattr(self.nominal, stage), name)
            g = sigma * float(rng.normal())
            changes.setdefault(stage, {})[name] = value + g if kind == "add" else value * math.exp(g)
        changes["iq"]["leak_phase_rad"] = float(rng.uniform(-np.pi, np.pi))
        gain, *knee = self.nominal.pa.ampm
        cubic = complex(*(0.01 * rng.normal(size=2)))
        changes["pa"]["ampm"] = (gain * math.exp(0.15 * float(rng.normal())), *knee)
        changes["pa"]["terms"] = (*self.nominal.pa.terms, (2, 0, 0, cubic))
        changes["pa"]["thermal"] = tuple((tau * math.exp(0.15 * float(rng.normal())), g * math.exp(0.2 * float(rng.normal())), p) for tau, g, p in self.nominal.pa.thermal)
        changes["output"] = {"reflection": complex(*(0.03 * rng.normal(size=2))), "round_trip_s": self.nominal.output.round_trip_s}
        stages = {stage: replace(getattr(self.nominal, stage), **kw) for stage, kw in changes.items()}
        return replace(self.nominal, tx_id=tx_id, seed=derive_seed(seed, "device_noise", tx_id), **stages)


_COMMON_SPREAD: dict[str, tuple[Literal["add", "scale"], float]] = {
    "iq.corner_hz": ("scale", 0.05),
    "iq.gain_db": ("add", 0.15),
    "iq.phase_deg": ("add", 1.0),
    "iq.corner_mismatch": ("add", 0.01),
    "iq.leak_dbc": ("add", 3.0),
    "iq.cim3_dbc": ("add", 2.0),
    "synth.inband_dbc_hz": ("add", 1.0),
    "synth.vco_1mhz_dbc_hz": ("add", 1.0),
    "synth.loop_hz": ("scale", 0.1),
    "synth.ref_spur_dbc": ("add", 3.0),
    "synth.frac_spur_dbc": ("add", 3.0),
    "synth.startup_step_hz": ("scale", 0.2),
    "synth.pull_hz": ("scale", 0.3),
    "osc.initial_ppm": ("add", 1.0),
    "osc.a1_ppm_per_k": ("add", 0.01),
    "osc.ageing_ppm": ("add", 0.3),
    "pa.ibo_db": ("add", 0.3),
    "pa.smoothness": ("scale", 0.08),
    "pa.memory_step_s": ("scale", 0.1),
    "ramp.rise_s": ("scale", 0.1),
    "ramp.fall_s": ("scale", 0.1),
    "ramp.rise_shape": ("scale", 0.1),
    "ramp.fall_shape": ("scale", 0.1),
    "ramp.overshoot": ("scale", 0.3),
    "ramp.ring_hz": ("scale", 0.1),
    "ramp.chirp_rad": ("add", 0.03),
}

# Saleh (IEEE Trans. Commun. 29(11), 1981) TWT fit alpha_a, beta_a = 2.1587, 1.1517; alpha_phi, beta_phi = 4.0033, 9.1040,
# rescaled so that the output peak is at input amplitude 1.
_SALEH_AMPM = (4.0033 / 1.1517, math.sqrt(1.1517 / 9.1040), 2.0, 2.0)
_XO = {"kind": "xo", "a3_ppm_per_k3": 1.05e-4}


def _nominal(name: str, carrier_hz: float, *, dac: Dac, iq: dict, synth: dict, osc: dict, pa: PowerAmplifier, ramp: PowerRamp, output: OutputNetwork) -> HardwareTwin:
    return HardwareTwin(name, name, 0, carrier_hz, dac, IqModulator(**iq), Synthesizer(carrier_hz=carrier_hz, **synth), Oscillator(**osc), pa, output, ramp)


DEVICE_CLASSES: dict[str, DeviceClass] = {
    c.nominal.device_class: c
    for c in (
        DeviceClass(
            _nominal(
                "ble_soc", 2.44e9,
                dac=Dac(rate_hz=16e6, bits=8, inl_lsb=0.5),
                iq={"corner_hz": 2e6, "leak_dbc": -38.0, "cim3_dbc": -45.0},
                synth={"ref_hz": 32e6, "inband_dbc_hz": -84.0, "loop_hz": 80e3, "vco_1mhz_dbc_hz": -112.0, "ref_spur_dbc": -55.0, "frac_spur_dbc": -45.0, "startup_step_hz": 2e6, "lock_lead_s": 15e-6, "pull_hz": 25e3},
                osc=_XO,
                pa=PowerAmplifier("cmos", ibo_db=1.0, smoothness=2.0, ampm=(0.25, 1.0, 2.0, 2.0), harmonics_dbc=(-42.0, -45.0)),
                output=OutputNetwork(60e6, round_trip_s=0.3e-9),
                ramp=PowerRamp(2.0e-6, 1.5e-6, overshoot=0.04, ring_hz=250e3, ring_tau_s=2e-6, chirp_rad=0.2, chirp_tau_s=4e-6),
            ),
            {"osc.initial_ppm": ("add", 8.0), "osc.a1_ppm_per_k": ("add", 0.1)},
        ),
        DeviceClass(
            _nominal(
                "wifi", 5.5e9,
                dac=Dac(rate_hz=160e6, bits=10),
                iq={"corner_hz": 25e6, "order": 5, "ripple_db": 0.2, "leak_dbc": -38.0, "cim3_dbc": -52.0},
                synth={"ref_hz": 40e6, "inband_dbc_hz": -101.0, "loop_hz": 150e3, "vco_1mhz_dbc_hz": -118.0, "ref_spur_dbc": -60.0, "frac_spur_dbc": -55.0, "startup_step_hz": 1e6, "lock_lead_s": 20e-6, "pull_hz": 10e3},
                osc={**_XO, "a3_ppm_per_k3": 0.8e-4},
                pa=PowerAmplifier(
                    "gaas", "polynomial", ibo_db=11.0, terms=GAAS_2G1_GMP_TERMS, memory_step_s=GAAS_2G1_GMP_STEP_S, bias_tau_s=0.3e-6, bias_coeff=0.004 + 0.003j, thermal=((40e-6, -0.15, 0.8), (2e-3, -0.2, 0.5)), harmonics_dbc=(-45.0, -50.0)
                ),
                output=OutputNetwork(250e6, round_trip_s=1e-9),
                ramp=PowerRamp(0.4e-6, 0.3e-6, overshoot=0.05, ring_hz=1.5e6, ring_tau_s=0.4e-6, chirp_rad=0.08, chirp_tau_s=1.5e-6),
            ),
            {"osc.initial_ppm": ("add", 5.0), "osc.a1_ppm_per_k": ("add", 0.1), "iq.skew_s": ("add", 30e-12)},
        ),
        DeviceClass(
            _nominal(
                "lora_iot", 868.3e6,
                dac=Dac(rate_hz=8e6, bits=10),
                iq={"corner_hz": 400e3, "leak_dbc": -45.0, "cim3_dbc": -50.0},
                synth={"ref_hz": 32e6, "inband_dbc_hz": -95.0, "loop_hz": 40e3, "vco_1mhz_dbc_hz": -122.0, "ref_spur_dbc": -60.0, "frac_spur_dbc": -52.0, "startup_step_hz": 300e3, "lock_lead_s": 40e-6, "pull_hz": 8e3},
                osc=_XO,
                pa=PowerAmplifier("cmos", ibo_db=0.0, smoothness=1.8, ampm=(0.2, 1.0, 2.0, 2.0), thermal=((8e-3, -0.2, 1.5),), harmonics_dbc=(-45.0, -48.0)),
                output=OutputNetwork(20e6, round_trip_s=0.5e-9),
                ramp=PowerRamp(40e-6, 35e-6, overshoot=0.02, ring_hz=15e3, ring_tau_s=30e-6, chirp_rad=0.25, chirp_tau_s=60e-6),
            ),
            {"osc.initial_ppm": ("add", 8.0), "osc.a1_ppm_per_k": ("add", 0.1)},
        ),
        DeviceClass(
            _nominal(
                "handheld_vhf_uhf", 155e6,
                dac=Dac(rate_hz=1e6, bits=12),
                iq={"corner_hz": 25e3, "leak_dbc": -50.0, "cim3_dbc": -55.0},
                synth={"ref_hz": 12.8e6, "inband_dbc_hz": -88.0, "loop_hz": 1.5e3, "vco_1mhz_dbc_hz": -148.0, "vco_flicker_hz": 5e3, "floor_dbc_hz": -160.0, "ref_spur_dbc": -75.0, "startup_step_hz": 60e3, "lock_lead_s": 1.5e-3, "pull_hz": 900.0},
                osc={"kind": "tcxo"},
                pa=PowerAmplifier("ldmos", ibo_db=0.0, smoothness=3.0, ampm=(0.15, 1.0, 2.0, 2.0), thermal=((0.05, -0.2, 1.0), (3.0, -0.5, 2.0)), harmonics_dbc=(-62.0, -65.0)),
                output=OutputNetwork(4e6, round_trip_s=2e-9),
                ramp=PowerRamp(1.5e-3, 1.0e-3, overshoot=0.08, ring_hz=500.0, ring_tau_s=1e-3, chirp_rad=0.5, chirp_tau_s=3e-3),
            ),
            {"osc.initial_ppm": ("add", 0.8), "osc.a1_ppm_per_k": ("add", 0.015)},
        ),
        DeviceClass(
            _nominal(
                "adsb_transponder", 1090e6,
                dac=Dac(rate_hz=16e6, bits=8),
                iq={"corner_hz": 6e6, "leak_dbc": -45.0, "cim3_dbc": -45.0},
                synth={"ref_hz": 10e6, "inband_dbc_hz": -92.0, "loop_hz": 30e3, "vco_1mhz_dbc_hz": -125.0, "ref_spur_dbc": -60.0, "startup_step_hz": 200e3, "lock_lead_s": 50e-6, "pull_hz": 40e3},
                osc={"kind": "xo"},
                pa=PowerAmplifier("ldmos_pulsed", ibo_db=-2.0, smoothness=2.5, ampm=(0.3, 1.0, 2.0, 2.0), thermal=((60e-6, -0.6, 4.0), (2e-3, -0.3, 1.0)), harmonics_dbc=(-60.0, -65.0)),
                output=OutputNetwork(15e6, round_trip_s=10e-9),
                ramp=PowerRamp(0.08e-6, 0.12e-6, overshoot=0.1, ring_hz=3e6, ring_tau_s=0.2e-6, chirp_rad=0.3, chirp_tau_s=5e-6),
            ),
            {"osc.initial_ppm": ("add", 40.0), "osc.a1_ppm_per_k": ("add", 0.2)},
        ),
        DeviceClass(
            _nominal(
                "drone_video", 5.8e9,
                dac=Dac(rate_hz=120e6, bits=10),
                iq={"corner_hz": 12e6, "order": 5, "leak_dbc": -34.0, "cim3_dbc": -48.0},
                synth={"ref_hz": 40e6, "inband_dbc_hz": -96.0, "loop_hz": 120e3, "vco_1mhz_dbc_hz": -114.0, "ref_spur_dbc": -55.0, "frac_spur_dbc": -48.0, "startup_step_hz": 2e6, "lock_lead_s": 25e-6, "pull_hz": 20e3},
                osc=_XO,
                pa=PowerAmplifier("gaas", "polynomial", ibo_db=9.0, terms=GAAS_2G1_GMP_TERMS, memory_step_s=GAAS_2G1_GMP_STEP_S, bias_tau_s=0.5e-6, bias_coeff=0.008 + 0.005j, thermal=((100e-6, -0.2, 1.0), (10e-3, -0.4, 1.5)), harmonics_dbc=(-38.0, -42.0)),
                output=OutputNetwork(300e6, round_trip_s=1.5e-9),
                ramp=PowerRamp(1.0e-6, 0.8e-6, overshoot=0.08, ring_hz=800e3, ring_tau_s=0.8e-6, chirp_rad=0.15, chirp_tau_s=3e-6),
            ),
            {"osc.initial_ppm": ("add", 5.0), "osc.a1_ppm_per_k": ("add", 0.1), "iq.skew_s": ("add", 40e-12)},
        ),
        DeviceClass(
            _nominal(
                "satellite_twta", 11.7e9,
                dac=Dac(rate_hz=None, bits=12),
                iq={"corner_hz": 150e6, "order": 5, "leak_dbc": -45.0, "cim3_dbc": -55.0},
                synth={"ref_hz": 100e6, "inband_dbc_hz": -98.0, "loop_hz": 100e3, "vco_1mhz_dbc_hz": -118.0, "ref_spur_dbc": -65.0},
                osc={"kind": "ocxo"},
                pa=PowerAmplifier("twta", "saleh", ibo_db=6.0, ampm=_SALEH_AMPM, thermal=((0.5, -0.1, 1.0),), harmonics_dbc=(-60.0, -60.0)),
                output=OutputNetwork(200e6, round_trip_s=5e-9),
                ramp=PowerRamp(20e-6, 20e-6, overshoot=0.01, ring_hz=50e3, ring_tau_s=20e-6),
            ),
            {"osc.initial_ppm": ("add", 0.05), "osc.a1_ppm_per_k": ("add", 0.0005), "osc.ageing_ppm": ("add", 0.02), "iq.skew_s": ("add", 10e-12)},
        ),
        DeviceClass(
            _nominal(
                "uwb_soc", 6489.6e6,
                dac=Dac(rate_hz=None, bits=8, backoff_db=18.0, inl_lsb=0.3),  # a pulse stream peaks 8 to 12 dB above its mean power
                iq={"corner_hz": 450e6, "leak_dbc": -32.0, "cim3_dbc": -64.0},
                synth={"ref_hz": 38.4e6, "inband_dbc_hz": -92.0, "loop_hz": 400e3, "vco_1mhz_dbc_hz": -108.0, "ref_spur_dbc": -50.0, "startup_step_hz": 5e6, "lock_lead_s": 5e-6, "pull_hz": 50e3},
                osc=_XO,
                pa=PowerAmplifier("cmos", ibo_db=16.0, smoothness=1.5, ampm=(0.2, 1.0, 2.0, 2.0), harmonics_dbc=(-35.0, -40.0)),
                output=OutputNetwork(500e6, round_trip_s=0.4e-9),
                ramp=PowerRamp(30e-9, 30e-9, overshoot=0.05, ring_hz=20e6, ring_tau_s=30e-9, chirp_rad=0.1, chirp_tau_s=0.3e-6),
            ),
            {"osc.initial_ppm": ("add", 5.0), "osc.a1_ppm_per_k": ("add", 0.1), "iq.skew_s": ("add", 3e-12)},
        ),
        DeviceClass(
            _nominal(
                "broadcast", 600e6,
                dac=Dac(rate_hz=None, bits=14),
                iq={"corner_hz": 12e6, "order": 5, "ripple_db": 0.05, "leak_dbc": -60.0, "cim3_dbc": -65.0},
                synth={"ref_hz": 10e6, "inband_dbc_hz": -112.0, "loop_hz": 5e3, "vco_1mhz_dbc_hz": -148.0, "vco_flicker_hz": 5e3, "floor_dbc_hz": -160.0, "ref_spur_dbc": -80.0},
                osc={"kind": "gpsdo"},
                pa=PowerAmplifier(
                    "gan", "polynomial", ibo_db=11.0, terms=GAN_2G1_GMP_TERMS, memory_step_s=GAN_2G1_GMP_STEP_S,
                    bias_tau_s=1e-6, bias_coeff=0.004 + 0.002j, thermal=((1e-3, -0.1, 0.5), (0.2, -0.3, 1.0)), trap_db=-0.4, trap_capture_s=2e-6, trap_release_s=20e-3, harmonics_dbc=(-70.0, -75.0),
                ),
                output=OutputNetwork(8e6, round_trip_s=120e-9),
                ramp=PowerRamp(50e-6, 50e-6, overshoot=0.01, ring_hz=20e3, ring_tau_s=50e-6),
            ),
            {"iq.gain_db": ("add", 0.02), "iq.phase_deg": ("add", 0.1), "osc.initial_ppm": ("add", 1e-5), "osc.a1_ppm_per_k": ("add", 0.0), "osc.ageing_ppm": ("add", 0.0)},
        ),
    )
}


def sample_population(device_class: str, count: int, seed: int) -> list[HardwareTwin]:
    """Draw ``count`` devices of one class, named ``<class>-000`` upward; device ``i`` does not depend on ``count``."""
    if device_class not in DEVICE_CLASSES:
        raise KeyError(f"unknown device class {device_class!r}; choose from {sorted(DEVICE_CLASSES)}")
    if count < 1:
        raise ValueError("count must be at least 1")
    return [DEVICE_CLASSES[device_class].sample(f"{device_class}-{i:03d}", derive_seed(seed, "population", device_class, i)) for i in range(count)]
