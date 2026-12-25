"""Iridium simplex downlink of a whole constellation: when, where and on which beam each satellite bursts.

Every 90 ms TDMA frame (2250 symbols at 25 ksym/s) starts with the simplex slot. In it a satellite sends one ring alert,
stepping through its 48 spot beams so that each beam is served every 4.32 s (iridium-toolkit documentation), and may send
messaging bursts on the four messaging channels. Channel plan: 12 channels of 1/24 MHz from 1626.0 MHz, ring alert on
channel 7 (1626.270833 MHz), messaging on 3, 4, 10 and 11, the others guard channels (sigidwiki.com "Iridium").

Ring alerts come from :func:`~torchsig.protocols.satellite.iridium.encode_iridium_ra_bits` and carry the satellite position
in units of 4 km. The longest one (twelve 64-bit page fields) ends 508 symbols or 20.32 ms after the slot starts, the commonly
quoted length of the simplex slot.

**Simplifications.** The beam order, its phase in each satellite and the page contents are not published: they are arbitrary
functions of ``seed``. Messaging bursts have the real burst shape but random symbols after the unique word. Real ring
alerts alternate between satellite and beam-centre positions; here it is always the satellite. Spot-beam gains must be
supplied, since they depend on the receiver. Duplex (traffic) slots are not generated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import scipy.signal

from torchsig.sessions.clock import derive_seed

from .ccsds import _rrc_table, _shape, _tone_cycles
from .iridium import _UW_SYMBOLS, IRIDIUM_RRC_ROLLOFF, IRIDIUM_SYMBOL_RATE_HZ, IridiumRingAlertConfig, _decode_burst, _encode_ring_alert_symbols, _matched_filter

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.world.contracts import Trajectory

__all__ = [
    "IRIDIUM_BEAMS",
    "IRIDIUM_FRAME_S",
    "IRIDIUM_SIMPLEX_CENTER_HZ",
    "IridiumBurst",
    "IridiumRingAlert",
    "IridiumSimplexSource",
    "iridium_fleet",
    "iridium_simplex_channel_hz",
    "receive_iridium_ring_alerts",
]

IRIDIUM_FRAME_S = 0.09
IRIDIUM_BEAMS = 48
IRIDIUM_SIMPLEX_CENTER_HZ = 1626.25e6
_FRAME_SYMBOLS, _PREAMBLE, _POSITION_UNIT_M = 2250, 64, 4000.0
_RING_ALERT, _MESSAGING = 7, (3, 4, 10, 11)
_GUARD = 12  # pulse length on either side, symbols
_MAX_BURST = 508
_MAX_PAYLOAD = 41
_ONCE = False
_SPS = 8  # receiver samples per symbol


def iridium_simplex_channel_hz(channel: int) -> float:
    """Centre frequency of simplex channel 1..12."""
    if not 1 <= channel <= 12:  # noqa: PLR2004
        raise ValueError("channel must be in 1..12")
    return 1626e6 + (2 * channel - 1) * 1e6 / 48.0


@dataclass(frozen=True)
class IridiumBurst:
    """Truth of one burst; ``start_s`` is the TX-clock time of its first symbol. ``payload`` is ``None`` for messaging."""

    frame: int
    channel: int
    start_s: float
    beam_id: int
    position_4km: tuple[int, int, int] | None
    payload: bytes | None
    symbols: np.ndarray


@dataclass(frozen=True)
class IridiumSimplexSource:
    """Simplex bursts of one satellite as a ``WaveformSource`` centred on 1626.25 MHz, unit power within a burst.

    ``beam_weights`` are the 48 amplitude gains of the spot beams towards the receiver, relative to the beam that
    ``tx_power_w`` refers to (default: all 1, i.e. every burst equally loud). ``messaging_load`` is the probability that a
    messaging channel is used in a frame. ``slot_offset_symbols`` places frame 0 on the transmitter clock.
    """

    satellite_id: int
    trajectory: Trajectory
    sample_rate_hz: float = 500e3
    beam_weights: tuple[float, ...] | None = None
    messaging_load: float = 0.0
    slot_offset_symbols: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate identity, weights and bandwidth."""
        if not 0 <= self.satellite_id <= 127 or not 0.0 <= self.messaging_load <= 1.0 or not 0 <= self.slot_offset_symbols < _FRAME_SYMBOLS:  # noqa: PLR2004
            raise ValueError("satellite_id 0..127, messaging_load 0..1 and slot_offset_symbols 0..2249 are required")
        if self.beam_weights is not None and len(self.beam_weights) != IRIDIUM_BEAMS:
            raise ValueError("beam_weights must hold 48 amplitudes")
        outer = _MESSAGING[-1] if self.messaging_load else _RING_ALERT
        if self.sample_rate_hz < 2.0 * (iridium_simplex_channel_hz(outer) - IRIDIUM_SIMPLEX_CENTER_HZ) + IRIDIUM_SYMBOL_RATE_HZ * (1.0 + IRIDIUM_RRC_ROLLOFF):
            raise ValueError("sample_rate_hz does not cover the channels in use")

    def bursts(self, frame: int) -> list[IridiumBurst]:
        """Every burst of TDMA frame ``frame`` (non-negative), ring alert first."""
        first = derive_seed(self.seed, "iridium", f"beam-{self.satellite_id}") % IRIDIUM_BEAMS
        beam = (first + frame) % IRIDIUM_BEAMS + 1
        rng = np.random.default_rng(derive_seed(self.seed, "iridium", f"burst-{self.satellite_id}", frame))
        start = (frame * _FRAME_SYMBOLS + self.slot_offset_symbols) / IRIDIUM_SYMBOL_RATE_HZ
        pos, _ = self.trajectory.state_ecef(np.array([start]))
        unit = np.rint(pos[0] / _POSITION_UNIT_M)
        if np.any(np.abs(unit) > 2047):  # noqa: PLR2004
            raise ValueError("satellite position does not fit the ring alert field")
        xyz = (int(unit[0]), int(unit[1]), int(unit[2]))
        payload = rng.bytes(int(rng.integers(1, _MAX_PAYLOAD + 1)))
        preamble = np.concatenate([np.ones(_PREAMBLE, dtype=np.complex128), _UW_SYMBOLS])
        data = _encode_ring_alert_symbols(IridiumRingAlertConfig(beam_id=beam, sat_id=self.satellite_id, pos_xyz=xyz, payload=payload))
        out = [IridiumBurst(frame, _RING_ALERT, start, beam, xyz, payload, np.concatenate([preamble, data]))]
        for channel in _MESSAGING:
            busy, target, length = rng.random() < self.messaging_load, int(rng.integers(1, IRIDIUM_BEAMS + 1)), int(rng.integers(100, _MAX_BURST - preamble.size + 1))
            if busy:
                out.append(IridiumBurst(frame, channel, start, target, None, None, np.concatenate([preamble, 1j ** rng.integers(0, 4, length)])))
        return out

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        start, count = int(start), int(count)
        fs = Fraction(float(self.sample_rate_hz)).limit_denominator(1000)
        ratio = Fraction(int(IRIDIUM_SYMBOL_RATE_HZ)) / fs
        table = _rrc_table(IRIDIUM_RRC_ROLLOFF)
        out = np.zeros(count, dtype=np.complex128)
        lo, hi = start * ratio - self.slot_offset_symbols, (start + count) * ratio - self.slot_offset_symbols
        for frame in range(max(0, math.floor((lo - _MAX_BURST - _GUARD) / _FRAME_SYMBOLS)), math.floor((hi + _GUARD) / _FRAME_SYMBOLS) + 1):
            first = frame * _FRAME_SYMBOLS + self.slot_offset_symbols
            a = max(start, math.floor((first - _GUARD) / ratio))
            b = min(start + count, math.ceil((first + _MAX_BURST + _GUARD) / ratio))
            if a >= b:
                continue
            for burst in self.bursts(frame):
                weight = 1.0 if self.beam_weights is None else self.beam_weights[burst.beam_id - 1]
                part = np.zeros(b - a, dtype=np.complex128)
                _shape(burst.symbols * weight, first, _ONCE, ratio.numerator, ratio.denominator, a, part.size, 0, table, part)
                step = Fraction((2 * burst.channel - 13) * 1_000_000, 48) / fs  # channel offset from the simplex centre, cycles per sample
                out[a - start : b - start] += part * np.exp(2j * np.pi / step.denominator * _tone_cycles(step, a, b - a))
        return out.astype(np.complex64)


def iridium_fleet(trajectories: Sequence[Trajectory], **settings: float) -> list[IridiumSimplexSource]:
    """One source per satellite, numbered from 1 in the given order; ``settings`` are passed to every source.

    Use with the trajectories of ``torchsig.world.orbits.constellations.iridium``. All satellites share the frame timing,
    as in the real system, so two satellites in view overlap in time and differ in Doppler shift.
    """
    return [IridiumSimplexSource(i, trajectory, **settings) for i, trajectory in enumerate(trajectories, start=1)]


# --------------------------------------------------------------------------- receiver
@dataclass(frozen=True)
class IridiumRingAlert:
    """Decoded ring alert: preamble start on the receiver clock, carrier offset from the channel centre and contents."""

    start_s: float
    offset_hz: float
    satellite_id: int
    beam_id: int
    position_ecef_m: tuple[float, float, float]
    payload: bytes


def receive_iridium_ring_alerts(iq: np.ndarray, sample_rate_hz: float, *, center_hz: float = IRIDIUM_SIMPLEX_CENTER_HZ, max_cfo_hz: float = 40e3) -> list[IridiumRingAlert]:
    """Find and decode ring alerts under Doppler (+/-37 kHz for this orbit) by searching for the unmodulated preambles.

    Preambles are taken from a short-time spectrum in order of strength; each is centred, matched
    filtered and decoded. Overlapping bursts are separated by frequency only.
    """
    fs = _SPS * IRIDIUM_SYMBOL_RATE_HZ
    x = np.asarray(iq, dtype=np.complex128)
    x = x * np.exp(-2j * np.pi * np.mod((iridium_simplex_channel_hz(_RING_ALERT) - center_hz) / sample_rate_hz * np.arange(x.size), 1.0))
    rate = Fraction(fs) / Fraction(float(sample_rate_hz)).limit_denominator(1000)
    if max(rate.numerator, rate.denominator) > 10_000:  # noqa: PLR2004
        raise ValueError("sample_rate_hz must be a simple fraction of 200 kHz")
    x = scipy.signal.resample_poly(x, rate.numerator, rate.denominator)
    window, hop, size = 384, 64, 2048  # 48 of the 64 preamble symbols
    if x.size < window:
        return []
    view = np.lib.stride_tricks.sliding_window_view(x, window)[::hop]
    f = np.fft.fftfreq(size, 1.0 / fs)
    keep = np.flatnonzero(np.abs(f) <= max_cfo_hz)
    power = np.abs(np.fft.fft(view * np.hanning(window), size, axis=1)[:, keep]) ** 2
    floor = 20.0 * float(np.median(power)) / math.log(2.0) + 1e-6 * float(power.max())
    out: list[IridiumRingAlert] = []
    while power.max() > floor:
        row, col = np.unravel_index(int(np.argmax(power)), power.shape)
        offset, at = float(f[keep[col]]), int(row) * hop
        a = max(0, at - 8 * _SPS)
        piece = x[a : a + (_MAX_BURST + 32) * _SPS]
        d = _decode_burst(_matched_filter(piece * np.exp(-2j * np.pi * offset / fs * np.arange(piece.size)), _SPS), _SPS)
        if d is not None:
            position = tuple(_POSITION_UNIT_M * v for v in d["pos_xyz"])
            out.append(IridiumRingAlert((a + d["uw_sample"]) / fs - _PREAMBLE / IRIDIUM_SYMBOL_RATE_HZ, offset + d["cfo_hz_est"], d["sat_id"], d["beam_id"], position, d["payload"]))
        near = np.abs(f[keep] - offset) < 5e3  # noqa: PLR2004
        power[max(0, row - 80) : row + 81, near] = 0.0
    return sorted(out, key=lambda r: r.start_s)
