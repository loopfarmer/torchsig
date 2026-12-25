"""Frequency-hopping transmitters with the imperfections a receiver actually sees.

A :class:`HopWaveform` is a table of hops plus per-hop bits, evaluated in closed form at any instant. Nothing is stored at
the output rate, so a hop set spanning hundreds of MHz costs memory only for its table, and :meth:`HopWaveform.view`
gives the same transmission as seen through a narrower receiver band, synthesising only the hops that fall inside.
Both satisfy ``torchsig.world.contracts.WaveformSource``.

One reference oscillator drives everything: ``ffo`` moves every carrier in proportion to its RF frequency and scales the
hop and symbol clocks by the same factor. In a world scene leave it at zero and give the emitter a clock model instead.

Transmitter model
-----------------
* Synthesiser: type-2 second-order PLL. After a retune the frequency error is
  ``step * exp(-z*w*t) * (cos(wd*t) - z/sqrt(1-z^2)*sin(wd*t))`` and its phase integral
  ``2*pi*step * exp(-z*w*t) * sin(wd*t)/wd`` (Gardner, "Phaselock Techniques"). Whatever is left when the power
  amplifier keys up is transmitted.
* Carrier phase per hop: ``coherent`` (phase memory, every channel behaves as if it had always been running),
  ``continuous`` (a single NCO, phase carried across the retune) or ``random`` (PLL relocks at an arbitrary phase).
* Reference spurs: sinusoidal phase modulation, giving a symmetric pair of sidebands at the stated level.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, floor

import numpy as np

from torchsig.protocols.spread_spectrum import _pulses
from torchsig.protocols.spread_spectrum.dsss import psk_symbols, spread
from torchsig.protocols.spread_spectrum.hop_sequences import coset_net, keyed_hop_sequence
from torchsig.sessions.clock import derive_seed

__all__ = [
    "HOP_DTYPE",
    "HOP_MODULATIONS",
    "ChannelPlan",
    "HopModulation",
    "HopNetwork",
    "HopWaveform",
    "Synthesizer",
    "assemble_hops",
    "build_hopper",
    "build_network",
    "check_fcc_15_247",
    "etsi_868_plan",
    "fcc_915_plan",
    "follower_interferer",
    "ism_2400_plan",
    "uniform_plan",
]

HOP_MODULATIONS = ("tone", "2fsk", "4fsk", "gfsk", "4gfsk", "msk", "gmsk", "bpsk", "qpsk", "chirp")
_CPM = {"2fsk", "4fsk", "gfsk", "4gfsk", "msk", "gmsk"}
_GAUSSIAN = {"gfsk", "4gfsk", "gmsk"}
_HALF_INDEX = {"msk", "gmsk"}
_DIBIT_LEVEL = np.array([1.0, 3.0, -1.0, -3.0])  # Gray: 00, 01, 10, 11, as in P25 and DMR
_TWO_PI = 2.0 * np.pi

HOP_DTYPE = np.dtype(
    [
        ("index", "i8"),  # hop number, also the row of the bit store
        ("channel", "i4"),
        ("tune_s", "f8"),  # synthesiser retune command
        ("start_s", "f8"),  # power amplifier key-up
        ("stop_s", "f8"),
        ("symbol_s", "f8"),  # leading edge of the first symbol
        ("carrier_hz", "f8"),
        ("previous_hz", "f8"),  # carrier before the retune
        ("phase_rad", "f8"),
        ("amplitude", "f8"),
        ("settle_s", "f8"),  # retune to within tolerance
        ("key_up_error_hz", "f8"),  # residual synthesiser error at key-up
    ]
)


@dataclass(frozen=True, eq=False)
class HopModulation:
    """Modulation inside a hop.

    Attributes:
        kind: One of :data:`HOP_MODULATIONS`.
        symbol_rate_hz: Data symbol rate.
        mod_index: CPM index ``h``; adjacent tones are ``h * symbol_rate`` apart (fixed at 0.5 for msk and gmsk).
        bt: Gaussian filter product for gfsk, 4gfsk and gmsk.
        rolloff: RRC roll-off for bpsk and qpsk.
        pilot_symbols: Known ``+1`` symbols at the start of every bpsk/qpsk hop.
        code: ``+1/-1`` spreading code for hybrid DS/FH (bpsk/qpsk only), one period per symbol.
        chirp_bits: Bits per symbol of cyclic-shift chirp keying; the chirp sweeps ``symbol_rate * 2^chirp_bits``.
    """

    kind: str = "gfsk"
    symbol_rate_hz: float = 50e3
    mod_index: float = 1.0
    bt: float = 0.5
    rolloff: float = 0.35
    pilot_symbols: int = 0
    code: np.ndarray | None = None
    chirp_bits: int = 7

    def __post_init__(self) -> None:
        """Validate parameter combinations."""
        if self.kind not in HOP_MODULATIONS:
            raise ValueError(f"unknown hop modulation {self.kind!r}; choose from {HOP_MODULATIONS}")
        if self.symbol_rate_hz <= 0.0 or self.mod_index <= 0.0:
            raise ValueError("symbol_rate_hz and mod_index must be positive")
        if self.kind not in {"bpsk", "qpsk"} and (self.code is not None or self.pilot_symbols):
            raise ValueError("spreading codes and pilots apply to bpsk and qpsk hops only")
        if self.kind == "chirp" and not 2 <= self.chirp_bits <= 14:  # noqa: PLR2004
            raise ValueError("chirp_bits must be in 2..14")

    @property
    def index_h(self) -> float:
        """Effective CPM modulation index."""
        return 0.5 if self.kind in _HALF_INDEX else self.mod_index

    @property
    def bits_per_symbol(self) -> int:
        """Data bits per symbol."""
        return {"tone": 0, "4fsk": 2, "4gfsk": 2, "qpsk": 2, "chirp": self.chirp_bits}.get(self.kind, 1)

    @property
    def bandwidth_hz(self) -> float:
        """Nominal occupied bandwidth: Carson's rule for FSK, ``(1 + rolloff) * rate`` for PSK, the sweep for chirps."""
        rs = self.symbol_rate_hz
        if self.kind == "tone":
            return 0.0
        if self.kind in _CPM:
            return rs * (self.index_h * (2**self.bits_per_symbol - 1) + 1.0)
        if self.kind == "chirp":
            return rs * 2**self.chirp_bits
        return rs * (1.0 + self.rolloff) * (1 if self.code is None else len(self.code))

    @property
    def phase_table(self) -> _pulses.PulseTable:
        """CPM phase pulse."""
        return _pulses.frequency_pulse(self.bt if self.kind in _GAUSSIAN else None)

    def levels(self, bits: np.ndarray) -> np.ndarray:
        """CPM symbol levels: binary 0 -> -1, 1 -> +1; dibits 01, 00, 10, 11 -> +3, +1, -1, -3."""
        bits = np.asarray(bits, dtype=np.int64)
        return 2.0 * bits - 1.0 if self.bits_per_symbol == 1 else _DIBIT_LEVEL[2 * bits[0::2] + bits[1::2]]

    def chirp_values(self, bits: np.ndarray) -> np.ndarray:
        """Chirp symbol numbers, first bit most significant."""
        return np.asarray(bits, dtype=np.int64).reshape(-1, self.chirp_bits) @ (1 << np.arange(self.chirp_bits - 1, -1, -1))

    def evaluate(self, bits: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Unit-power complex envelope at times ``u`` in symbols after the first symbol edge."""
        if self.kind == "tone":
            return np.ones(u.size, dtype=np.complex128)
        if self.kind in _CPM:
            return np.exp(1j * _pulses.cpm_phase(u, self.levels(bits), self.index_h, self.phase_table))
        if self.kind == "chirp":
            return self._chirp(self.chirp_values(bits), u)
        sym = np.concatenate([np.ones(self.pilot_symbols, dtype=np.complex128), psk_symbols(bits, self.kind)])
        table = _pulses.linear_pulse("rrc", self.rolloff)
        if self.code is None:
            return _pulses.linear_pulse_train(u, sym, table)
        return _pulses.linear_pulse_train(u * len(self.code), spread(sym, self.code), table)

    def _chirp(self, values: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Up-chirps starting at ``value/N - 1/2`` of the sweep and wrapping once; phase is continuous at the wrap."""
        n = 1 << self.chirp_bits
        k = np.clip(np.floor(u).astype(np.int64), 0, values.size - 1)
        x = np.clip(u - k, 0.0, 1.0) * n
        s = values[k]
        return np.exp(1j * _TWO_PI * ((s / n - 0.5) * x + x * x / (2 * n) - np.maximum(x - (n - s), 0.0)))


@dataclass(frozen=True)
class Synthesizer:
    """Frequency synthesiser behaviour shared by all hops of one transmitter.

    ``natural_freq_hz=None`` means an ideal instantaneous retune. ``spurs`` holds ``(offset_hz, level_dbc)`` pairs, each
    producing sidebands at plus and minus the offset.
    """

    phase: str = "random"
    natural_freq_hz: float | None = None
    damping: float = 0.7
    tolerance_hz: float = 1e3
    spurs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        """Validate loop parameters."""
        if self.phase not in {"random", "continuous", "coherent"}:
            raise ValueError("phase must be 'random', 'continuous' or 'coherent'")
        if not 0.0 < self.damping < 1.0 or self.tolerance_hz <= 0.0 or (self.natural_freq_hz is not None and self.natural_freq_hz <= 0.0):
            raise ValueError("need 0 < damping < 1 and positive natural_freq_hz and tolerance_hz")
        if any(level > -10.0 for _, level in self.spurs):  # noqa: PLR2004
            raise ValueError("spur levels must be at most -10 dBc (small-angle phase modulation)")

    def _loop(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        wn = _TWO_PI * float(self.natural_freq_hz or 0.0)
        wd = wn * np.sqrt(1.0 - self.damping**2)
        return np.exp(-self.damping * wn * t_s), wd * t_s, wd

    def frequency_error(self, step_hz: np.ndarray, t_s: np.ndarray) -> np.ndarray:
        """Residual frequency ``t_s >= 0`` after a retune; ``step_hz`` is old minus new carrier."""
        if self.natural_freq_hz is None:
            return np.zeros(np.broadcast(step_hz, t_s).shape)
        decay, x, _ = self._loop(np.asarray(t_s, dtype=np.float64))
        return step_hz * decay * (np.cos(x) - self.damping / np.sqrt(1.0 - self.damping**2) * np.sin(x))

    def error_bound(self, step_hz: np.ndarray, t_s: np.ndarray) -> np.ndarray:
        """Largest ``|frequency_error|`` at ``t_s`` or any later time (envelope of the decaying oscillation)."""
        if self.natural_freq_hz is None:
            return np.zeros(np.broadcast(step_hz, t_s).shape)
        return np.abs(step_hz) * self._loop(np.asarray(t_s, dtype=np.float64))[0] / np.sqrt(1.0 - self.damping**2)

    def phase_error(self, step_hz: float, t_s: np.ndarray) -> np.ndarray:
        """Integral of :meth:`frequency_error` in radians."""
        if self.natural_freq_hz is None or step_hz == 0.0:
            return np.zeros(np.shape(t_s))
        decay, x, wd = self._loop(t_s)
        return _TWO_PI * step_hz * decay * np.sin(x) / wd

    def settling_time(self, step_hz: np.ndarray) -> np.ndarray:
        """Time after which the error envelope stays below ``tolerance_hz``."""
        step = np.abs(np.asarray(step_hz, dtype=np.float64))
        if self.natural_freq_hz is None:
            return np.zeros(step.shape)
        ratio = np.maximum(step / (self.tolerance_hz * np.sqrt(1.0 - self.damping**2)), 1.0)
        return np.log(ratio) / (self.damping * _TWO_PI * self.natural_freq_hz)


@dataclass(frozen=True, eq=False)
class HopWaveform:
    """Hopping transmission as a random-access source, 0 Hz = ``carrier_hz``.

    Build it with :func:`build_hopper` or :func:`assemble_hops`. Times in ``hops`` are read on the transmitter's own
    oscillator and carriers are nominal; :meth:`table` converts both to true values.
    """

    hops: np.ndarray
    bits: tuple[np.ndarray, ...]
    modulation: HopModulation
    synthesizer: Synthesizer
    carrier_hz: float
    sample_rate_hz: float
    ramp_s: float = 0.0
    ffo: float = 0.0

    def __post_init__(self) -> None:
        """Validate rates and ordering."""
        if self.sample_rate_hz <= 0.0 or self.ramp_s < 0.0:
            raise ValueError("sample_rate_hz must be positive and ramp_s non-negative")
        if np.any(self.hops["start_s"][1:] < self.hops["stop_s"][:-1] - 1e-12):
            raise ValueError("hops of one transmitter must not overlap in time")

    @property
    def occupied_bandwidth_hz(self) -> float:
        """Bandwidth reserved around each carrier when deciding visibility (modulation plus the furthest spur)."""
        return self.modulation.bandwidth_hz * 1.5 + 2.0 * max((abs(o) for o, _ in self.synthesizer.spurs), default=0.0)

    def view(self, center_hz: float, passband_hz: float, sample_rate_hz: float | None = None) -> HopWaveform:
        """The same transmission around ``center_hz``, free of aliases inside ``center_hz +/- passband_hz/2``.

        Only hops touching the passband are kept. A synthesiser that keys up while still sweeping outside the output band
        is silent until it enters; that cut splatters into the passband some 25 dB below the sweep itself. The rate must leave room for a hop on the passband edge to alias
        outside the passband: at least ``passband + occupied bandwidth``. Phases agree with the parent, so give the
        renderer ``tx_carrier_hz = center_hz`` and a receiver bandwidth of at most ``passband_hz``.
        """
        occupied = self.occupied_bandwidth_hz
        rate = float(sample_rate_hz or 1.25 * passband_hz + occupied)
        if rate < passband_hz + occupied:
            raise ValueError(f"sample_rate_hz must be at least {passband_hz + occupied} Hz for this passband")
        offset = np.abs(self.hops["carrier_hz"] * (1.0 + self.ffo) - center_hz)
        reach = occupied + 2.0 * self.synthesizer.error_bound(self.hops["previous_hz"] - self.hops["carrier_hz"], self.hops["start_s"] - self.hops["tune_s"])
        return replace(self, hops=self.hops[offset <= 0.5 * (passband_hz + reach)], carrier_hz=float(center_hz), sample_rate_hz=rate)

    def table(self, center_hz: float | None = None, bandwidth_hz: float | None = None) -> np.ndarray:
        """Per-hop truth in true time and frequency, with an ``in_band`` flag for a receiver at ``center_hz``.

        A hop is in band when its nominal occupied bandwidth lies wholly inside ``center_hz +/- bandwidth_hz/2`` (default: this waveform's band).
        """
        center = self.carrier_hz if center_hz is None else center_hz
        width = self.sample_rate_hz if bandwidth_hz is None else bandwidth_hz
        out = np.empty(self.hops.size, dtype=np.dtype([*HOP_DTYPE.descr, ("in_band", "?")]))
        for name in HOP_DTYPE.names or ():
            out[name] = self.hops[name]
        for name in ("tune_s", "start_s", "stop_s", "symbol_s", "settle_s"):
            out[name] /= 1.0 + self.ffo
        for name in ("carrier_hz", "previous_hz"):
            out[name] *= 1.0 + self.ffo
        out["in_band"] = np.abs(out["carrier_hz"] - center) + 0.5 * self.modulation.bandwidth_hz <= 0.5 * width
        return out

    def _render_hop(self, hop: np.void, t_s: np.ndarray) -> np.ndarray:
        """Samples of one hop at true transmitter times ``t_s`` that all lie inside it."""
        t_osc = t_s * (1.0 + self.ffo)
        f = float(hop["carrier_hz"])
        cycles = np.mod((f - self.carrier_hz) * t_s, 1.0) + np.mod(f * self.ffo * t_s, 1.0)
        phase = _TWO_PI * cycles + hop["phase_rad"] + self.synthesizer.phase_error(float(hop["previous_hz"] - f), t_osc - hop["tune_s"])
        for offset, level in self.synthesizer.spurs:
            phase = phase + 2.0 * 10.0 ** (level / 20.0) * np.sin(_TWO_PI * np.mod(offset * t_osc, 1.0))
        out = self.modulation.evaluate(self.bits[int(hop["index"])], (t_osc - hop["symbol_s"]) * self.modulation.symbol_rate_hz)
        out = out * (hop["amplitude"] * np.exp(1j * phase))
        step, offset = float(hop["previous_hz"] - f), f * (1.0 + self.ffo) - self.carrier_hz
        if abs(offset) + self.synthesizer.error_bound(step, hop["start_s"] - hop["tune_s"]) > 0.5 * self.sample_rate_hz:
            # a synthesiser still sweeping outside the Nyquist band must not fold back into it
            sweep = offset + self.synthesizer.frequency_error(step, t_osc - hop["tune_s"])
            out[np.abs(sweep) > 0.5 * self.sample_rate_hz] = 0.0
        if self.ramp_s:
            edge = np.clip(np.minimum(t_osc - hop["start_s"], hop["stop_s"] - t_osc) / self.ramp_s, 0.0, 1.0)
            out *= 0.5 - 0.5 * np.cos(np.pi * edge)
        return out

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples from absolute index ``start``."""
        lo, hi = int(start), int(start) + int(count)
        fs, scale = self.sample_rate_hz, 1.0 + self.ffo
        out = np.zeros(int(count), dtype=np.complex64)
        first = int(np.searchsorted(self.hops["stop_s"], lo / fs * scale, side="right"))
        last = int(np.searchsorted(self.hops["start_s"], hi / fs * scale, side="left"))
        for hop in self.hops[first:last]:
            a = max(lo, ceil(hop["start_s"] / scale * fs))
            b = min(hi, ceil(hop["stop_s"] / scale * fs))
            if b > a:
                out[a - lo : b - lo] = self._render_hop(hop, np.arange(a, b, dtype=np.float64) / fs)
        return out


def assemble_hops(
    channels: np.ndarray,
    carriers_hz: np.ndarray,
    tune_s: np.ndarray,
    start_s: np.ndarray,
    num_symbols: np.ndarray,
    bits: tuple[np.ndarray, ...],
    modulation: HopModulation,
    synthesizer: Synthesizer,
    *,
    sample_rate_hz: float,
    carrier_hz: float,
    seed: int,
    ramp_s: float = 0.0,
    ffo: float = 0.0,
    amplitude: np.ndarray | float = 1.0,
) -> HopWaveform:
    """Low-level constructor from per-hop arrays (irregular dwell, external hop schedules)."""
    n = len(carriers_hz)
    hops = np.zeros(n, dtype=HOP_DTYPE)
    hops["index"], hops["channel"], hops["carrier_hz"] = np.arange(n), channels, carriers_hz
    hops["tune_s"], hops["start_s"], hops["amplitude"] = tune_s, start_s, amplitude
    hops["symbol_s"] = hops["start_s"] + ramp_s
    hops["stop_s"] = hops["symbol_s"] + np.asarray(num_symbols) / modulation.symbol_rate_hz + ramp_s
    hops["previous_hz"] = np.concatenate([hops["carrier_hz"][:1], hops["carrier_hz"][:-1]])
    if np.any(hops["start_s"] < hops["tune_s"]):
        raise ValueError("a hop cannot key up before its retune")
    step = hops["previous_hz"] - hops["carrier_hz"]
    if synthesizer.phase == "random":
        hops["phase_rad"] = np.random.default_rng(derive_seed(seed, "fhss", "phase")).uniform(0.0, _TWO_PI, n)
    elif synthesizer.phase == "continuous":
        hops["phase_rad"] = _TWO_PI * np.mod(np.cumsum(np.mod(step * hops["tune_s"], 1.0)), 1.0)
    hops["settle_s"] = synthesizer.settling_time(step)
    hops["key_up_error_hz"] = synthesizer.frequency_error(step, hops["start_s"] - hops["tune_s"])
    return HopWaveform(hops, bits, modulation, synthesizer, float(carrier_hz), float(sample_rate_hz), ramp_s, ffo)


def build_hopper(
    channels_hz: np.ndarray,
    sequence: np.ndarray,
    *,
    slot_s: float,
    symbols_per_hop: int,
    modulation: HopModulation,
    synthesizer: Synthesizer | None = None,
    guard_s: float = 0.0,
    ramp_s: float = 0.0,
    hops_per_symbol: int = 1,
    time_positions: int = 1,
    jitter_s: float = 0.0,
    ripple_db: float = 0.0,
    ripple_period_hz: float = 50e6,
    ffo: float = 0.0,
    start_s: float = 0.0,
    carrier_hz: float | None = None,
    sample_rate_hz: float | None = None,
    data_bits: np.ndarray | None = None,
    seed: int = 0,
) -> HopWaveform:
    """Regular slotted hopper, one hop per entry of ``sequence``.

    Args:
        channels_hz: RF centre frequency of every channel.
        sequence: Channel index of each hop.
        slot_s: Hop period.
        symbols_per_hop: Data-bearing symbols per dwell (pilots come on top); must be 1 for fast hopping.
        modulation: Per-hop modulation. For fast hopping its symbol rate is the chip rate, i.e. one over the dwell.
        synthesizer: Synthesiser behaviour (default: ideal retune, random phase).
        guard_s: Delay from retune (slot start) to power amplifier key-up.
        ramp_s: Raised-cosine power ramp before the first and after the last symbol.
        hops_per_symbol: Fast hopping diversity: this many consecutive hops repeat the same symbol.
        time_positions: Time hopping: the burst takes one of this many equally spaced positions in the free slot time.
        jitter_s: RMS Gaussian key-up jitter per hop (truncated so that bursts stay inside their slot).
        ripple_db: Peak of a sinusoidal gain ripple across the band with period ``ripple_period_hz`` and seeded phase.
        ripple_period_hz: Frequency period of the ripple.
        ffo: Fractional error of the transmitter's one oscillator.
        start_s: Start of slot 0.
        carrier_hz: Frequency mapped to 0 Hz; default the middle of the channel set.
        sample_rate_hz: Output rate; default 1.25 times the hop span plus the occupied bandwidth.
        data_bits: Payload bits, consumed hop by hop; default seeded random bits.
        seed: Seed of data, phases, jitter, time positions and ripple phase.
    """
    channels_hz = np.asarray(channels_hz, dtype=np.float64)
    sequence = np.asarray(sequence, dtype=np.int64)
    if sequence.size == 0 or sequence.min() < 0 or sequence.max() >= channels_hz.size:
        raise ValueError("sequence must hold valid channel indices")
    if min(symbols_per_hop, hops_per_symbol, time_positions) < 1 or min(guard_s, ramp_s, jitter_s) < 0.0:
        raise ValueError("counts must be at least 1 and times non-negative")
    if hops_per_symbol > 1 and symbols_per_hop != 1:
        raise ValueError("fast hopping sends one symbol per hop")
    n = sequence.size
    total_symbols = symbols_per_hop + modulation.pilot_symbols
    slack = slot_s - guard_s - 2.0 * ramp_s - total_symbols / modulation.symbol_rate_hz
    if slack < -1e-12:  # noqa: PLR2004
        raise ValueError(f"burst exceeds the slot by {-slack} s")
    rng = {name: np.random.default_rng(derive_seed(seed, "fhss", name)) for name in ("data", "jitter", "position", "ripple")}
    slots = start_s + np.arange(n) * slot_s
    delay = np.zeros(n)
    if time_positions > 1:
        delay = rng["position"].integers(0, time_positions, n) * slack / (time_positions - 1)
    if jitter_s:
        delay = np.clip(delay + rng["jitter"].normal(0.0, jitter_s, n), 0.0, max(slack, 0.0)) if time_positions > 1 else _centred_jitter(rng["jitter"], jitter_s, n, slack)
    per_hop = symbols_per_hop * modulation.bits_per_symbol
    n_blocks = ceil(n / hops_per_symbol)
    data = rng["data"].integers(0, 2, n_blocks * per_hop, dtype=np.uint8) if data_bits is None else np.asarray(data_bits, dtype=np.uint8)
    if data.size < n_blocks * per_hop:
        raise ValueError(f"data_bits must hold at least {n_blocks * per_hop} bits")
    blocks = data[: n_blocks * per_hop].reshape(n_blocks, per_hop)
    carriers = channels_hz[sequence]
    gain = ripple_db * np.sin(_TWO_PI * carriers / ripple_period_hz + rng["ripple"].uniform(0.0, _TWO_PI)) if ripple_db else np.zeros(n)
    center = 0.5 * float(channels_hz.min() + channels_hz.max()) if carrier_hz is None else float(carrier_hz)
    wave = assemble_hops(
        sequence,
        carriers,
        slots,
        slots + guard_s + delay,
        np.full(n, total_symbols),
        tuple(blocks[k // hops_per_symbol] for k in range(n)),
        modulation,
        synthesizer or Synthesizer(),
        sample_rate_hz=sample_rate_hz or 1.0,
        carrier_hz=center,
        seed=seed,
        ramp_s=ramp_s,
        ffo=ffo,
        amplitude=10.0 ** (gain / 20.0),
    )
    span = 2.0 * float(np.max(np.abs(channels_hz - center))) + wave.occupied_bandwidth_hz
    if sample_rate_hz is None:
        return replace(wave, sample_rate_hz=1.25 * span)
    if sample_rate_hz < span:
        raise ValueError(f"sample_rate_hz must be at least {span} Hz to hold the hop set without aliasing; use view() for a narrower receiver")
    return wave


def _centred_jitter(rng: np.random.Generator, sigma: float, n: int, slack: float) -> np.ndarray:
    """Jitter about the middle of the free slot time."""
    if slack < 6.0 * sigma:
        raise ValueError("jitter needs at least six sigma of free slot time")
    return 0.5 * slack + np.clip(rng.normal(0.0, sigma, n), -0.5 * slack, 0.5 * slack)


# ---------------------------------------------------------------------------------------------------------------------
# Channel plans
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ChannelPlan:
    """Named set of hop channels."""

    name: str
    centers_hz: np.ndarray
    spacing_hz: float


def uniform_plan(start_hz: float, stop_hz: float, spacing_hz: float, *, name: str = "uniform") -> ChannelPlan:
    """Channels of width ``spacing_hz`` filling ``[start_hz, stop_hz]``, e.g. a 30-88 or 225-400 MHz hop band."""
    n = floor((stop_hz - start_hz) / spacing_hz + 1e-9)
    if spacing_hz <= 0.0 or n < 1:
        raise ValueError("band must hold at least one channel")
    return ChannelPlan(name, start_hz + spacing_hz * (np.arange(n) + 0.5), float(spacing_hz))


def fcc_915_plan(num_channels: int = 50) -> ChannelPlan:
    """902-928 MHz divided evenly; 47 CFR 15.247(a)(1)(i) needs 50 channels (25 if the 20 dB bandwidth is >= 250 kHz)."""
    if num_channels < 25:  # noqa: PLR2004
        raise ValueError("47 CFR 15.247 needs at least 25 channels in 902-928 MHz")
    return replace(uniform_plan(902e6, 928e6, 26e6 / num_channels), name=f"fcc-915-{num_channels}")


def ism_2400_plan() -> ChannelPlan:
    """79 channels of 1 MHz at ``2402 + k`` MHz, the Bluetooth BR/EDR raster."""
    return ChannelPlan("ism-2400-79", 2402e6 + 1e6 * np.arange(79), 1e6)


def etsi_868_plan() -> ChannelPlan:
    """863-870 MHz in 70 channels of 100 kHz.

    European short-range rules are quoted by secondary sources as requiring at least 47 hop channels here; the text of
    ERC Recommendation 70-03 was not checked, so this is a raster, not a compliance statement.
    """
    return uniform_plan(863e6, 870e6, 100e3, name="etsi-868-70")


def check_fcc_15_247(table: np.ndarray, bandwidth_hz: float, plan: ChannelPlan) -> list[str]:
    """Violations of the channel-count, separation and average-occupancy limits of 47 CFR 15.247(a)(1).

    ``bandwidth_hz`` is the 20 dB bandwidth of a hop. Power limits and pseudorandomness are not checked.
    """
    f = float(np.median(plan.centers_hz))
    n = plan.centers_hz.size
    if 902e6 <= f <= 928e6:  # noqa: PLR2004
        narrow = bandwidth_hz < 250e3  # noqa: PLR2004
        need, window, widest = (50, 20.0, 250e3) if narrow else (25, 10.0, 500e3)
    elif 2400e6 <= f <= 2483.5e6:  # noqa: PLR2004
        need, window, widest = 15, 0.4 * n, np.inf
    elif 5725e6 <= f <= 5850e6:  # noqa: PLR2004
        need, window, widest = 75, 30.0, 1e6
    else:
        raise ValueError("15.247 covers 902-928, 2400-2483.5 and 5725-5850 MHz")
    issues = []
    if n < need:
        issues.append(f"{n} hop channels, at least {need} required")
    if bandwidth_hz > widest:
        issues.append(f"20 dB bandwidth {bandwidth_hz:.0f} Hz exceeds {widest:.0f} Hz")
    if plan.spacing_hz < max(25e3, bandwidth_hz) - 1e-6:
        issues.append("carrier separation is below the larger of 25 kHz and the 20 dB bandwidth")
    worst = 0.0  # some window of greatest occupancy starts at a hop start
    for channel in np.unique(table["channel"]):
        rows = table[table["channel"] == channel]
        edges = np.column_stack([rows["start_s"], rows["stop_s"]]).ravel()
        on = np.cumsum(np.column_stack([np.zeros(rows.size), rows["stop_s"] - rows["start_s"]]).ravel())
        worst = max(worst, float(np.max(np.interp(rows["start_s"] + window, edges, on) - on[::2])))
    if worst > 0.4 + 1e-6:
        issues.append(f"{worst:.3f} s on one channel within {window:g} s, limit 0.4 s")
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# Networks and interference
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HopNetwork:
    """Several hoppers on one frequency reference and sample rate; itself a random-access source."""

    hoppers: tuple[HopWaveform, ...]
    amplitudes: np.ndarray = field(default_factory=lambda: np.ones(1))

    def __post_init__(self) -> None:
        """Require a common output grid."""
        if len({(h.sample_rate_hz, h.carrier_hz) for h in self.hoppers}) != 1:
            raise ValueError("hoppers must share sample_rate_hz and carrier_hz")
        object.__setattr__(self, "amplitudes", np.broadcast_to(np.asarray(self.amplitudes, dtype=np.float64), (len(self.hoppers),)))

    @property
    def sample_rate_hz(self) -> float:
        """Common sample rate."""
        return self.hoppers[0].sample_rate_hz

    @property
    def carrier_hz(self) -> float:
        """Common frequency reference."""
        return self.hoppers[0].carrier_hz

    def view(self, center_hz: float, passband_hz: float, sample_rate_hz: float | None = None) -> HopNetwork:
        """Every hopper through the same narrower band; see :meth:`HopWaveform.view`."""
        rate = sample_rate_hz or 1.25 * passband_hz + max(h.occupied_bandwidth_hz for h in self.hoppers)
        return HopNetwork(tuple(h.view(center_hz, passband_hz, rate) for h in self.hoppers), self.amplitudes)

    def read(self, start: int, count: int) -> np.ndarray:
        """Weighted sum of all hoppers."""
        out = np.zeros(int(count), dtype=np.complex128)
        for a, h in zip(self.amplitudes, self.hoppers, strict=True):
            out += a * h.read(start, count)
        return out.astype(np.complex64)

    def collisions(self) -> list[np.ndarray]:
        """Per hopper, a flag for every hop that overlaps another hopper's hop in time and in occupied bandwidth."""
        tables = [h.table() for h in self.hoppers]
        flags = [np.zeros(t.size, dtype=bool) for t in tables]
        for i, a in enumerate(tables):
            for j, b in enumerate(tables):
                if i == j:
                    continue
                lo = np.searchsorted(b["stop_s"], a["start_s"] + 1e-12, side="right")
                hi = np.searchsorted(b["start_s"], a["stop_s"] - 1e-12, side="left")
                reach = 0.5 * (self.hoppers[i].modulation.bandwidth_hz + self.hoppers[j].modulation.bandwidth_hz)
                for depth in range(int(np.max(hi - lo, initial=0))):
                    k = np.minimum(lo + depth, b.size - 1)
                    flags[i] |= (lo + depth < hi) & (np.abs(a["carrier_hz"] - b["carrier_hz"][k]) < reach)
        return flags


def build_network(plan: ChannelPlan, num_hoppers: int, num_hops: int, *, orthogonal: bool, seed: int, amplitudes: np.ndarray | float = 1.0, **hopper_args: object) -> HopNetwork:
    """Network of hoppers sharing a channel plan; ``hopper_args`` go to :func:`build_hopper`.

    Orthogonal nets are slot-synchronous and use different offsets of one base sequence, so they never collide.
    Non-orthogonal nets hop independently and start at a random time within one slot.
    """
    q = plan.centers_hz.size
    if orthogonal and num_hoppers > q:
        raise ValueError("cannot have more orthogonal nets than channels")
    slot = float(hopper_args["slot_s"])  # type: ignore[arg-type]
    rng = np.random.default_rng(derive_seed(seed, "fhss", "network"))
    base = keyed_hop_sequence(seed, q, num_hops)
    nets = rng.permutation(q)[:num_hoppers] if orthogonal else np.zeros(num_hoppers, dtype=int)
    hoppers = []
    for i in range(num_hoppers):
        own = derive_seed(seed, "fhss_hopper", str(i))
        sequence = coset_net(base, q, int(nets[i])) if orthogonal else keyed_hop_sequence(own, q, num_hops)
        start = 0.0 if orthogonal else float(rng.uniform(0.0, slot))
        hoppers.append(build_hopper(plan.centers_hz, sequence, seed=own, start_s=start, **hopper_args))  # type: ignore[arg-type]
    return HopNetwork(tuple(hoppers), np.asarray(amplitudes, dtype=np.float64))


def follower_interferer(victim: HopWaveform, *, reaction_s: float, bandwidth_hz: float, seed: int) -> HopWaveform:
    """Interferer that re-tunes to every victim hop ``reaction_s`` after it appears and stays until the hop ends.

    For receiver stress tests. ``reaction_s`` is the total lag seen at the receiver: detection, retune and extra path
    delay. The signal is noise-like QPSK of the given bandwidth. Hops shorter than the reaction time are untouched.
    """
    if reaction_s < 0.0 or bandwidth_hz <= 0.0:
        raise ValueError("reaction_s must be non-negative and bandwidth_hz positive")
    modulation = HopModulation("qpsk", bandwidth_hz / 1.35)
    lag = reaction_s * (1.0 + victim.ffo)
    count = np.floor((victim.hops["stop_s"] - victim.hops["start_s"] - lag) * modulation.symbol_rate_hz).astype(np.int64)
    hit = np.flatnonzero(count >= 1)
    if hit.size == 0:
        raise ValueError("reaction time exceeds every dwell")
    rows, count = victim.hops[hit], count[hit]
    rng = np.random.default_rng(derive_seed(seed, "fhss", "follower"))
    bits = tuple(np.split(rng.integers(0, 2, 2 * int(count.sum()), dtype=np.uint8), 2 * np.cumsum(count)[:-1]))
    start = rows["start_s"] + lag
    return assemble_hops(
        rows["channel"], rows["carrier_hz"], start, start, count, bits, modulation, Synthesizer(), sample_rate_hz=victim.sample_rate_hz, carrier_hz=victim.carrier_hz, seed=seed, ffo=victim.ffo
    )
