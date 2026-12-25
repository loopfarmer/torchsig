"""Direct-sequence spread spectrum transmitters.

A :class:`DsssWaveform` stores chips, not IQ. It is evaluated in continuous time, so chip rate, start time and Doppler
need no relation to the sample rate, and it satisfies ``torchsig.world.contracts.WaveformSource`` (random access, unit
average power). Code and carrier share one oscillator: with ``carrier_hz`` given, a carrier offset ``doppler_hz`` also
scales the chip rate by ``1 + doppler_hz / carrier_hz``. Inside a world scene leave ``doppler_hz`` at zero, because the
renderer owns Doppler.

Rectangular chips are ideal and therefore not band-limited: their sidelobes alias at any finite sample rate. Use ``rrc``,
``gaussian`` or ``half_sine`` where spectral purity matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from torchsig.protocols.spread_spectrum import _pulses
from torchsig.protocols.spread_spectrum.codes import bipolar, gold_code, keyed_long_code
from torchsig.sessions.clock import derive_seed

__all__ = [
    "PSK_SCHEMES",
    "CdmaUser",
    "DsssWaveform",
    "TelemetryBurstConfig",
    "TelemetryHeader",
    "asynchronous_cdma",
    "bits_to_bytes",
    "bytes_to_bits",
    "crc16_ccitt",
    "low_probability_waveform",
    "modulate_telemetry_burst",
    "multicode_chips",
    "processing_gain_db",
    "psk_bits",
    "psk_symbols",
    "spread",
    "sum_waveforms",
]

PSK_SCHEMES = ("bpsk", "qpsk", "dbpsk", "dqpsk")
_DQPSK_STEP = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}  # quarter turns, IEEE 802.11 (d0, d1) table
_DQPSK_BITS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)


def processing_gain_db(chip_rate_hz: float, bit_rate_hz: float) -> float:
    """Processing gain ``10*log10(chip rate / bit rate)``."""
    return float(10.0 * np.log10(chip_rate_hz / bit_rate_hz))


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: polynomial 0x1021, preset 0xFFFF, MSB first, no final XOR (check value 0x29B1)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def bytes_to_bits(data: bytes, *, lsb_first: bool = False) -> np.ndarray:
    """Unpack bytes to a ``uint8`` bit array."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little" if lsb_first else "big")


def bits_to_bytes(bits: np.ndarray, *, lsb_first: bool = False) -> bytes:
    """Pack a whole number of octets."""
    if len(bits) % 8:
        raise ValueError("bit count must be a multiple of 8")
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little" if lsb_first else "big").tobytes()


def psk_symbols(bits: np.ndarray, scheme: str, *, reference: complex = 1.0) -> np.ndarray:
    """Map bits to unit-magnitude symbols.

    ``bpsk``: 0 -> +1, 1 -> -1. ``qpsk``: Gray, first bit on I, second on Q. ``dbpsk``/``dqpsk``: phase steps of the IEEE
    802.11 tables (1 -> pi; 00, 01, 11, 10 -> 0, pi/2, pi, 3pi/2) accumulated from ``reference``, which is not emitted.
    """
    bits = np.asarray(bits, dtype=np.uint8)
    if scheme not in PSK_SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {PSK_SCHEMES}")
    if scheme.endswith("qpsk") and bits.size % 2:
        raise ValueError("QPSK needs an even number of bits")
    if scheme == "bpsk":
        return bipolar(bits).astype(np.complex128)
    if scheme == "qpsk":
        return (bipolar(bits[0::2]) + 1j * bipolar(bits[1::2])) / np.sqrt(2.0)
    steps = 2 * bits.astype(np.int64) if scheme == "dbpsk" else np.array([_DQPSK_STEP[a, b] for a, b in bits.reshape(-1, 2).tolist()], dtype=np.int64)
    return reference * np.array([1, 1j, -1, -1j])[np.cumsum(steps) % 4]


def psk_bits(symbols: np.ndarray, scheme: str, *, reference: complex = 1.0) -> np.ndarray:
    """Hard decisions inverse to :func:`psk_symbols`; differential schemes compare neighbouring symbols."""
    s = np.asarray(symbols, dtype=np.complex128)
    if scheme == "bpsk":
        return (s.real < 0).astype(np.uint8)
    if scheme == "qpsk":
        return np.column_stack([s.real < 0, s.imag < 0]).astype(np.uint8).reshape(-1)
    if scheme not in PSK_SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {PSK_SCHEMES}")
    d = s * np.conj(np.concatenate([[reference], s[:-1]]))
    if scheme == "dbpsk":
        return (d.real < 0).astype(np.uint8)
    return _DQPSK_BITS[np.round(np.angle(d) / (np.pi / 2)).astype(np.int64) % 4].reshape(-1)


def spread(symbols: np.ndarray, code: np.ndarray, spreading_factor: int | None = None) -> np.ndarray:
    """Chips ``symbols[k // SF] * code[k mod len(code)]``.

    ``code`` is ``+1/-1`` or complex. ``spreading_factor`` defaults to the code length (short code); a longer code than the
    spreading factor gives long-code spreading in which every symbol sees a different segment.
    """
    symbols, code = np.asarray(symbols), np.asarray(code)
    if code.size and not np.any(code):
        raise ValueError("code is all zero: pass bipolar(bits), not bits")
    if code.dtype.kind in "ub":
        raise ValueError("code must be bipolar or complex, not 0/1 bits; use bipolar(bits)")
    sf = len(code) if spreading_factor is None else int(spreading_factor)
    if sf < 1:
        raise ValueError("spreading_factor must be at least 1")
    k = np.arange(symbols.size * sf)
    return symbols[k // sf] * code[k % code.size]


def multicode_chips(streams: list[np.ndarray], codes: list[np.ndarray], *, gains: np.ndarray | None = None, scramble: np.ndarray | None = None) -> np.ndarray:
    """Sum of synchronous code channels of one transmitter (e.g. OVSF), scrambled together, normalised to unit power.

    Channels may use different spreading factors as long as they all span the same number of chips.
    """
    if len(streams) != len(codes) or not streams:
        raise ValueError("need one code per stream")
    g = np.ones(len(codes)) if gains is None else np.asarray(gains, dtype=np.float64)
    parts = [a * spread(s, c) for a, s, c in zip(g, streams, codes, strict=True)]
    if len({p.size for p in parts}) != 1:
        raise ValueError("all code channels must span the same number of chips")
    chips = sum(parts) / np.sqrt(np.sum(g**2))
    return chips if scramble is None else chips * np.resize(np.asarray(scramble), chips.size)


@dataclass(frozen=True, eq=False)
class DsssWaveform:
    """Continuous-time chip stream with random-access sampling.

    Attributes:
        chips: Complex chips with unit mean power.
        chip_rate_hz: Chip rate of the (undisturbed) chip clock.
        sample_rate_hz: Output rate; any ratio to the chip rate is allowed.
        pulse: ``rect``, ``rrc``, ``half_sine`` or ``gaussian``.
        rolloff: RRC roll-off.
        bt: Gaussian bandwidth-time product.
        offset_quadrature: Delay the imaginary rail by half a chip (O-QPSK).
        start_s: Time of the leading edge of chip 0 on the transmitter clock.
        repeat: Repeat the chips for ever, before and after ``start_s``.
        doppler_hz: Carrier frequency offset; needs ``carrier_hz`` so that the chip clock scales with it.
        carrier_hz: RF carrier that shares the oscillator with the chip clock.
        phase_rad: Carrier phase at time zero.
        chip_jitter: Half width, in chips, of an independent uniform timing dither of every chip (< 1).
        rate_wander: ``(peak_chips, period_s)`` of a sinusoidal chip-clock phase modulation.
        ramp_chips: Raised-cosine power ramp applied over the first and last ``ramp_chips`` chips.
        seed: Seed of the chip dither.
    """

    chips: np.ndarray
    chip_rate_hz: float
    sample_rate_hz: float
    pulse: str = "rrc"
    rolloff: float = 0.35
    bt: float = 0.5
    offset_quadrature: bool = False
    start_s: float = 0.0
    repeat: bool = False
    doppler_hz: float = 0.0
    carrier_hz: float | None = None
    phase_rad: float = 0.0
    chip_jitter: float = 0.0
    rate_wander: tuple[float, float] | None = None
    ramp_chips: float = 0.0
    seed: int = 0
    _table: _pulses.PulseTable = field(init=False, repr=False)
    _jitter: np.ndarray | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and build the pulse table."""
        if self.chip_rate_hz <= 0.0 or self.sample_rate_hz <= 0.0:
            raise ValueError("chip_rate_hz and sample_rate_hz must be positive")
        if np.ndim(self.chips) != 1 or np.size(self.chips) == 0:
            raise ValueError("chips must be a non-empty one-dimensional array")
        if self.doppler_hz and not self.carrier_hz:
            raise ValueError("doppler_hz needs carrier_hz: the chip clock and the carrier share one oscillator")
        if not 0.0 <= self.chip_jitter < 1.0:
            raise ValueError("chip_jitter must be in [0, 1) chips")
        if self.repeat and self.ramp_chips:
            raise ValueError("power ramps apply to bursts, not to a repeated waveform")
        if self.sample_rate_hz < self.chip_rate_hz:
            raise ValueError("sample_rate_hz below the chip rate would alias the main lobe")
        object.__setattr__(self, "_table", _pulses.linear_pulse(self.pulse, self.rolloff, self.bt))
        rng = np.random.default_rng(derive_seed(self.seed, "dsss", "chip_jitter"))
        object.__setattr__(self, "_jitter", rng.uniform(-self.chip_jitter, self.chip_jitter, np.size(self.chips)) if self.chip_jitter else None)

    @property
    def duration_s(self) -> float:
        """Nominal length of one pass through the chips."""
        return np.size(self.chips) / self.chip_rate_hz

    def _chip_phase(self, t_s: np.ndarray) -> np.ndarray:
        eta = self.doppler_hz / self.carrier_hz if self.carrier_hz else 0.0
        u = (t_s - self.start_s) * self.chip_rate_hz * (1.0 + eta)
        if self.rate_wander is not None:
            peak, period = self.rate_wander
            u = u + peak * np.sin(2.0 * np.pi * (t_s - self.start_s) / period)
        return u

    def at(self, t_s: np.ndarray) -> np.ndarray:
        """Complex128 baseband at arbitrary transmitter times ``t_s`` (seconds)."""
        t = np.asarray(t_s, dtype=np.float64)
        u = self._chip_phase(t)
        kw = {"jitter": self._jitter, "wrap": self.repeat}
        chips = np.asarray(self.chips, dtype=np.complex128)
        if self.offset_quadrature:
            y = _pulses.linear_pulse_train(u, chips.real, self._table, **kw) + 1j * _pulses.linear_pulse_train(u - 0.5, chips.imag, self._table, **kw)
        else:
            y = _pulses.linear_pulse_train(u, chips, self._table, **kw)
        if self.ramp_chips:
            edge = np.clip(np.minimum(u, chips.size - u) / self.ramp_chips, 0.0, 1.0)
            y = y * (0.5 - 0.5 * np.cos(np.pi * edge))
        if self.doppler_hz or self.phase_rad:
            y = y * np.exp(1j * (2.0 * np.pi * np.mod(self.doppler_hz * t, 1.0) + self.phase_rad))
        return y

    def read(self, start: int, count: int) -> np.ndarray:
        """Return ``count`` complex64 samples from absolute index ``start``."""
        return self.at(np.arange(int(start), int(start) + int(count), dtype=np.float64) / self.sample_rate_hz).astype(np.complex64)


def sum_waveforms(waveforms: list[DsssWaveform], amplitudes: np.ndarray, start: int, count: int) -> np.ndarray:
    """Weighted sum of ``read(start, count)`` over waveforms sharing one sample rate."""
    if len({w.sample_rate_hz for w in waveforms}) != 1:
        raise ValueError("waveforms must share one sample rate")
    return sum(a * w.read(start, count).astype(np.complex128) for a, w in zip(amplitudes, waveforms, strict=True))


@dataclass(frozen=True, eq=False)
class CdmaUser:
    """Truth of one asynchronous CDMA user: ``bits`` on ``waveform`` at linear ``amplitude``."""

    waveform: DsssWaveform
    amplitude: float
    code: np.ndarray
    spreading_factor: int
    scheme: str
    bits: np.ndarray


def asynchronous_cdma(
    codes: np.ndarray,
    *,
    chip_rate_hz: float,
    sample_rate_hz: float,
    num_symbols: int,
    seed: int,
    spreading_factor: int | None = None,
    scheme: str = "bpsk",
    pulse: str = "rrc",
    rolloff: float = 0.35,
    powers_db: np.ndarray | None = None,
    power_control_sigma_db: float = 0.0,
    max_doppler_hz: float = 0.0,
    carrier_hz: float | None = None,
) -> list[CdmaUser]:
    """One continuous user per row of ``codes`` (``+1/-1``) with random symbol delay, carrier phase and Doppler.

    ``powers_db`` are nominal received powers; ``power_control_sigma_db`` adds the log-normal error of imperfect power
    control. Sum the users with ``sum_waveforms([u.waveform ...], [u.amplitude ...], start, count)``.
    """
    codes = np.atleast_2d(codes)
    sf = codes.shape[1] if spreading_factor is None else int(spreading_factor)
    nominal = np.zeros(len(codes)) if powers_db is None else np.asarray(powers_db, dtype=np.float64)
    if nominal.shape != (len(codes),):
        raise ValueError("powers_db needs one entry per user")
    users = []
    for i, code in enumerate(codes):
        rng = np.random.default_rng(derive_seed(seed, "cdma_user", str(i)))
        bits = rng.integers(0, 2, num_symbols * (2 if scheme.endswith("qpsk") else 1), dtype=np.uint8)
        wave = DsssWaveform(
            spread(psk_symbols(bits, scheme), code, sf),
            chip_rate_hz,
            sample_rate_hz,
            pulse=pulse,
            rolloff=rolloff,
            start_s=float(rng.uniform(0.0, sf / chip_rate_hz)),
            phase_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
            doppler_hz=float(rng.uniform(-max_doppler_hz, max_doppler_hz)) if max_doppler_hz else 0.0,
            carrier_hz=carrier_hz,
        )
        level = nominal[i] + rng.normal(0.0, power_control_sigma_db)
        users.append(CdmaUser(wave, float(10.0 ** (level / 20.0)), code, sf, scheme, bits))
    return users


def low_probability_waveform(
    bits: np.ndarray,
    *,
    key: int,
    spreading_factor: int,
    chip_rate_hz: float,
    sample_rate_hz: float,
    chip_jitter: float = 0.0,
    rate_wander: tuple[float, float] | None = None,
    pulse: str = "rrc",
    rolloff: float = 0.35,
) -> tuple[DsssWaveform, np.ndarray]:
    """BPSK on a keyed, never-repeating QPSK chip stream, for operation far below the noise floor.

    Returns the waveform and the complex code a cooperating receiver needs. The complex code leaves no squared-carrier
    line; ``chip_jitter`` scales the chip-rate line amplitude by ``sinc(2 * chip_jitter)`` and ``rate_wander`` smears it.
    """
    n = np.size(bits) * int(spreading_factor)
    code = psk_symbols(keyed_long_code(derive_seed(key, "dsss", "long_code"), 2 * n), "qpsk")
    chips = spread(psk_symbols(bits, "bpsk"), code, spreading_factor)
    wave = DsssWaveform(
        chips, chip_rate_hz, sample_rate_hz, pulse=pulse, rolloff=rolloff, chip_jitter=chip_jitter, rate_wander=rate_wander, seed=derive_seed(key, "dsss", "dither")
    )
    return wave, code


@dataclass(frozen=True)
class TelemetryBurstConfig:
    """Short-code BPSK telemetry burst, in the style of small balloon trackers.

    Format defined here (not a published standard): unmodulated preamble (code repeated), 16-bit sync word, 6-byte header,
    payload, CRC-16/CCITT-FALSE over header and payload, one tail bit to ramp down on; every bit is one full period of a
    Gold code.
    """

    chip_rate_hz: float = 2.0e6
    code_degree: int = 6
    code_index: int = 2
    preamble_symbols: int = 32
    sync_word: int = 0xEB90
    ramp_chips: float = 32.0
    pulse: str = "rrc"
    rolloff: float = 0.35

    def __post_init__(self) -> None:
        """Validate the ranges the receiver relies on."""
        if self.preamble_symbols < 8 or not 0 <= self.sync_word <= 0xFFFF:  # noqa: PLR2004
            raise ValueError("preamble_symbols must be >= 8 and sync_word a 16-bit value")
        if self.ramp_chips > self.code.size:
            raise ValueError("power ramp must fit inside one symbol")

    @property
    def code(self) -> np.ndarray:
        """Bipolar spreading code."""
        return bipolar(gold_code(self.code_degree, self.code_index))

    @property
    def bit_rate_hz(self) -> float:
        """Bit rate, one bit per code period."""
        return self.chip_rate_hz / self.code.size


@dataclass(frozen=True)
class TelemetryHeader:
    """Six header bytes: sender id (2), sequence number (2), message type (1), payload length (1), big-endian."""

    sender: int
    sequence: int
    message_type: int = 0

    def pack(self, payload_length: int) -> bytes:
        """Serialise with the payload length."""
        if not (0 <= self.sender <= 0xFFFF and 0 <= self.sequence <= 0xFFFF and 0 <= self.message_type <= 0xFF and 0 <= payload_length <= 0xFF):  # noqa: PLR2004
            raise ValueError("header field out of range")
        return self.sender.to_bytes(2, "big") + self.sequence.to_bytes(2, "big") + bytes([self.message_type, payload_length])

    @classmethod
    def unpack(cls, raw: bytes) -> tuple[TelemetryHeader, int]:
        """Parse six bytes into ``(header, payload_length)``."""
        return cls(int.from_bytes(raw[0:2], "big"), int.from_bytes(raw[2:4], "big"), raw[4]), raw[5]


def modulate_telemetry_burst(header: TelemetryHeader, payload: bytes, sample_rate_hz: float, config: TelemetryBurstConfig | None = None, **waveform_args: float) -> DsssWaveform:
    """Build one burst; extra arguments (``start_s``, ``doppler_hz``, ``carrier_hz``, ...) go to :class:`DsssWaveform`."""
    cfg = config or TelemetryBurstConfig()
    body = header.pack(len(payload)) + payload
    frame = cfg.sync_word.to_bytes(2, "big") + body + crc16_ccitt(body).to_bytes(2, "big")
    bits = np.concatenate([np.zeros(cfg.preamble_symbols, dtype=np.uint8), bytes_to_bits(frame), [0]]).astype(np.uint8)
    base = DsssWaveform(spread(psk_symbols(bits, "bpsk"), cfg.code), cfg.chip_rate_hz, sample_rate_hz, pulse=cfg.pulse, rolloff=cfg.rolloff, ramp_chips=cfg.ramp_chips)
    return replace(base, **waveform_args) if waveform_args else base
