"""Waveform sources that connect existing emitters to a world scene, and pulsed or swept signals that stress receivers.

All follow :class:`~torchsig.world.contracts.WaveformSource`: random access, reproducible, unit power while transmitting.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.sessions.clock import SessionClock, derive_seed

if TYPE_CHECKING:
    from torchsig.sessions.engine import StatefulEmitter

__all__ = ["ChirpRadarSource", "EmitterSource", "PulsePairSource", "SweptToneSource"]

_CACHE = 4


class EmitterSource:
    """Random-access view of any :class:`~torchsig.sessions.engine.StatefulEmitter` (FM, AM, AIS, ADS-B, LoRa, 5G NR, Wi-Fi, ...).

    Emitters carry state forward, so a state is kept every ``block`` samples: the first read at index ``n`` renders everything
    before it once, later reads restart from the nearest state. Amplitude is scaled so that the on-air power measured over
    the first ``calibrate_blocks`` blocks that contain signal is 1.
    """

    def __init__(self, emitter: StatefulEmitter, *, seed: int = 0, block: int = 32_768, calibrate_blocks: int = 1, search_blocks: int = 400) -> None:
        self.emitter = emitter
        self.sample_rate_hz = float(emitter.native_sample_rate_hz)
        self._block = int(block)
        self._clock = SessionClock()
        self._states: list[Any] = [emitter.initial_state(seed)]
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._scale = 1.0
        power, count, found = 0.0, 0, 0
        for k in range(search_blocks):
            p = np.abs(self._render(k)) ** 2
            on = p > 1e-3 * p.max(initial=0.0)
            if on.any():
                power, count, found = power + float(p[on].sum()), count + int(on.sum()), found + 1
            if found == calibrate_blocks:
                break
        if not found:
            raise ValueError(f"emitter {emitter.emitter_id!r} is silent for its first {search_blocks * self._block / self.sample_rate_hz:.3g} s")
        self._scale = math.sqrt(count / power)

    def _render(self, index: int) -> np.ndarray:
        if index not in self._cache:
            for k in range(min(index, len(self._states) - 1), index + 1):
                iq, state, _ = self.emitter.render_block(k * self._block, self._block, self._states[k], self._clock)
                if k + 1 == len(self._states):
                    self._states.append(state)
            self._cache[index] = iq
            if len(self._cache) > _CACHE:
                self._cache.popitem(last=False)
        return self._cache[index]

    def read(self, start: int, count: int) -> np.ndarray:
        """Samples from absolute index ``start``; zeros before index 0."""
        out = np.zeros(int(count), dtype=np.complex64)
        pos, stop = max(int(start), 0), int(start) + int(count)
        while pos < stop:
            k, offset = divmod(pos, self._block)
            n = min(self._block - offset, stop - pos)
            out[pos - start : pos - start + n] = self._scale * self._render(k)[offset : offset + n]
            pos += n
        return out


@dataclass(frozen=True)
class PulsePairSource:
    """DME/TACAN-style Gaussian pulse pairs at random times, the main interference to GNSS L5/E5 at altitude.

    Pulses are 3.5 us wide at half amplitude with 12 us (X mode) or 30 us (Y mode reply) between the two (ICAO Annex 10 vol. I,
    3.5.4.1.3 and 3.5.4.4.1). Pairs start as a Poisson process of ``pairs_per_s`` (a DME ground beacon averages up to 2700,
    a TACAN 3600) thinned by the beacon's 60 us dead time. Unit PEAK power, so the scene's ``power_w`` is the peak power.
    """

    sample_rate_hz: float
    pairs_per_s: float = 2700.0
    spacing_s: float = 12e-6
    half_amplitude_s: float = 3.5e-6
    offset_hz: float = 0.0
    seed: int = 0

    _FRAME_S = 1e-2
    _DEAD_S = 60e-6

    def __post_init__(self) -> None:
        """Validate rates."""
        if self.sample_rate_hz <= 0.0 or not 0.0 < self.pairs_per_s < 0.5 / self._DEAD_S:
            raise ValueError("sample_rate_hz must be positive and pairs_per_s below 8333")
        if abs(self.offset_hz) >= 0.5 * self.sample_rate_hz:
            raise ValueError("offset_hz must lie inside the source band")

    def pair_times(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Start times (s) of the pairs in one 10 ms frame and the carrier phase of each."""
        rng = np.random.default_rng(derive_seed(self.seed, "pulse_pairs", "times", frame))
        live = self.pairs_per_s / (1.0 - self.pairs_per_s * self._DEAD_S)  # Poisson rate whose thinned mean is pairs_per_s
        gaps = self._DEAD_S + rng.exponential(1.0 / live, math.ceil(6.0 * live * self._FRAME_S) + 8)
        t = np.cumsum(gaps) - self._DEAD_S
        t = t[t < self._FRAME_S - self._DEAD_S]
        return frame * self._FRAME_S + t, rng.uniform(0.0, 2.0 * np.pi, t.size)

    def read(self, start: int, count: int) -> np.ndarray:
        """See :class:`~torchsig.world.contracts.WaveformSource`."""
        fs = self.sample_rate_hz
        out = np.zeros(int(count), dtype=np.complex128)
        reach = 3.0 * self.half_amplitude_s
        width = self.half_amplitude_s / (2.0 * math.sqrt(math.log(2.0)))
        for frame in range(math.floor((start / fs - self.spacing_s - 2 * reach) / self._FRAME_S), math.floor((start + count) / fs / self._FRAME_S) + 1):
            for t0, phase in zip(*self.pair_times(frame), strict=True):
                for centre in (t0 + reach, t0 + reach + self.spacing_s):
                    a, b = max(math.ceil((centre - reach) * fs), start), min(math.floor((centre + reach) * fs) + 1, start + count)
                    if a < b:
                        out[a - start : b - start] += np.exp(-(((np.arange(a, b) / fs - centre) / width) ** 2) + 1j * phase)
        if self.offset_hz:
            out *= np.exp(2j * np.pi * np.mod(np.arange(start, start + count) * (self.offset_hz / fs), 1.0))
        return out.astype(np.complex64)


@dataclass(frozen=True)
class ChirpRadarSource:
    """Pulsed linear-FM radar, unit peak power, with an optional staggered repetition interval and scanning-beam envelope.

    ``pri_s`` lists the intervals that repeat in turn. ``scan_s`` with ``beam_dwell_s`` multiplies the field by a Gaussian beam of
    that two-way-independent half-power dwell once per rotation, which is how a search radar appears to a fixed receiver.
    """

    sample_rate_hz: float
    pulse_s: float = 20e-6
    bandwidth_hz: float = 2e6
    pri_s: tuple[float, ...] = (1e-3,)
    scan_s: float | None = None
    beam_dwell_s: float = 0.03
    first_look_s: float = 0.0

    def __post_init__(self) -> None:
        """Validate timing."""
        if self.pulse_s <= 0.0 or not self.pri_s or min(self.pri_s) <= self.pulse_s or not 0.0 <= self.bandwidth_hz <= self.sample_rate_hz:
            raise ValueError("pulses must be shorter than every interval and fit the sample rate")
        if self.scan_s is not None and not (self.scan_s > 0.0 and self.beam_dwell_s > 0.0):
            raise ValueError("scan_s and beam_dwell_s must be positive")

    def read(self, start: int, count: int) -> np.ndarray:
        """See :class:`~torchsig.world.contracts.WaveformSource`."""
        t = (np.arange(start, start + count) + 1e-6) / self.sample_rate_hz  # the bias keeps rounding off the pulse edges
        edges = np.concatenate([[0.0], np.cumsum(self.pri_s)])
        within = np.mod(t, edges[-1])
        since = within - edges[np.clip(np.searchsorted(edges, within, side="right") - 1, 0, len(self.pri_s) - 1)]
        on = since < self.pulse_s
        out = np.zeros(int(count), dtype=np.complex128)
        s = since[on]
        out[on] = np.exp(1j * np.pi * self.bandwidth_hz * (s * s / self.pulse_s - s))
        if self.scan_s:
            off = np.mod(t[on] - self.first_look_s + 0.5 * self.scan_s, self.scan_s) - 0.5 * self.scan_s
            out[on] *= np.exp(-2.0 * math.log(2.0) * (off / self.beam_dwell_s) ** 2)
        return out.astype(np.complex64)


@dataclass(frozen=True)
class SweptToneSource:
    """Constant-envelope sawtooth sweep of ``width_hz`` every ``period_s``; ``width_hz = 0`` is a plain carrier at ``offset_hz``."""

    sample_rate_hz: float
    width_hz: float = 0.0
    period_s: float = 10e-6
    offset_hz: float = 0.0

    def __post_init__(self) -> None:
        """Validate the sweep."""
        if self.period_s <= 0.0 or abs(self.offset_hz) + 0.5 * abs(self.width_hz) > 0.5 * self.sample_rate_hz:
            raise ValueError("the sweep must fit inside the sample rate and period_s be positive")

    def read(self, start: int, count: int) -> np.ndarray:
        """See :class:`~torchsig.world.contracts.WaveformSource`."""
        n = np.arange(start, start + count, dtype=np.float64)
        s = np.mod(n / self.sample_rate_hz, self.period_s)
        cycles = np.mod(n * (self.offset_hz / self.sample_rate_hz), 1.0) + 0.5 * self.width_hz * (s * s / self.period_s - s)
        return np.exp(2j * np.pi * cycles).astype(np.complex64)
