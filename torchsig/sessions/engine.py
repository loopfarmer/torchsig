"""Stateful session rendering engine supporting one-shot, chunked, checkpoint-seek, and sharded runs."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, TickInterval, derive_seed
from torchsig.sessions.resampler import StatefulRationalResampler
from torchsig.sessions.schemas import (
    EventRecord,
    ReceiverSpec,
    RenderedBlock,
    SessionCheckpoint,
    SessionConfig,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from torchsig.sessions.ledger import EffectLedger

__all__ = ["SessionRenderer", "StatefulEmitter"]


class StatefulEmitter(Protocol):
    """Contract for deterministic block-streaming emitters."""

    emitter_id: str
    native_sample_rate_hz: float
    center_freq_hz: float

    def initial_state(self, seed: int) -> Any:
        """Create fresh deterministic initial state."""
        ...

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: Any,
        clock: SessionClock,
    ) -> tuple[np.ndarray, Any, list[EventRecord]]:
        """Render ``[start_sample, start_sample + num_samples)`` returning ``(iq, next_state, events)``."""
        ...


def _copy_state(state: Any) -> Any:
    return copy.deepcopy(state)


class SessionRenderer:
    """Compile a session once and render deterministically across chunks, seekers, and workers.

    Wait-free determinism rules:
      1. Each emitter timeline depends strictly on ``(session.seed, emitter_id)``.
      2. Adding receivers, changing worker shards, or requesting smaller windows never
         alters any emitter's emitted symbols, events, or RF samples.
      3. Periodic checkpoints enable exact random-window seeking matching one-shot execution.
    """

    def __init__(
        self,
        config: SessionConfig,
        emitters: Mapping[str, StatefulEmitter],
        *,
        ledger: EffectLedger | None = None,
        link_appliers: Mapping[tuple[str, str], Any] | None = None,
        receiver_processors: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.clock = SessionClock(tick_rate_hz=config.tick_rate_hz)
        self.emitters = dict(emitters)
        missing = {e.emitter_id for e in config.emitters} - set(self.emitters.keys())
        if missing:
            raise ValueError(f"Missing StatefulEmitter implementations for: {sorted(missing)}")
        self._rx_map: dict[str, ReceiverSpec] = {r.receiver_id: r for r in config.receivers}
        self._emitter_spec_map = {e.emitter_id: e for e in config.emitters}
        self.ledger = ledger
        self.link_appliers = dict(link_appliers or {})
        self.receiver_processors = dict(receiver_processors or {})

        # Pre-build per-(emitter, receiver) stateful resamplers + frequency shifters when needed
        self._resampler_proto: dict[tuple[str, str], StatefulRationalResampler] = {}
        self._shift_proto: dict[tuple[str, str], PhaseAccumulator] = {}
        for rx in config.receivers:
            target_rate = rx.frontend_rate_hz or rx.sample_rate_hz
            for em in config.emitters:
                key = (em.emitter_id, rx.receiver_id)
                self._resampler_proto[key] = StatefulRationalResampler(em.native_sample_rate_hz, target_rate)
                self._shift_proto[key] = PhaseAccumulator(0.0)

        self._checkpoints: list[SessionCheckpoint] = []

    def initial_checkpoint(self) -> SessionCheckpoint:
        """Build the exact tick-0 session checkpoint."""
        emitter_states = {}
        for em in self.config.emitters:
            seed = derive_seed(self.config.seed, "emitter", em.emitter_id)
            emitter_states[em.emitter_id] = self.emitters[em.emitter_id].initial_state(seed)

        link_states = {}
        for em in self.config.emitters:
            for rx in self.config.receivers:
                key = (em.emitter_id, rx.receiver_id)
                lstate: dict[str, Any] = {
                    "resampler": self._resampler_proto[key].snapshot(),
                    "shifter": self._shift_proto[key].snapshot(),
                }
                if key in self.link_appliers and hasattr(self.link_appliers[key], "snapshot"):
                    lstate["channel"] = self.link_appliers[key].snapshot()
                link_states[key] = lstate

        rx_states = {}
        for rx in self.config.receivers:
            proc = self.receiver_processors.get(rx.receiver_id)
            if proc is not None and hasattr(proc, "snapshot"):
                rx_states[rx.receiver_id] = proc.snapshot()
            else:
                rx_states[rx.receiver_id] = None

        return SessionCheckpoint(
            tick=0,
            emitter_states=emitter_states,
            link_states=link_states,
            receiver_states=rx_states,
        )

    def _step_from_state(
        self,
        rx_id: str,
        start_sample: int,
        num_samples: int,
        ckpt: SessionCheckpoint,
        *,
        include_stems: bool = True,
    ) -> tuple[RenderedBlock, SessionCheckpoint]:
        """Advance state coherently from ``start_sample`` by ``num_samples`` on receiver ``rx_id``."""
        rx = self._rx_map[rx_id]
        span_ticks = self.clock.sample_interval_to_ticks(start_sample, num_samples, rx.sample_rate_hz)

        # Render each emitter independently over its matching sample range if aligned, or native span
        em_states = _copy_state(ckpt.emitter_states)
        l_states = _copy_state(ckpt.link_states)
        rx_states = _copy_state(ckpt.receiver_states)

        stems: dict[str, np.ndarray] = {}
        all_events: list[EventRecord] = []
        antenna_mix = np.zeros(num_samples, dtype=np.complex128)

        for em_spec in self.config.emitters:
            em_id = em_spec.emitter_id
            em_obj = self.emitters[em_id]
            key = (em_id, rx_id)

            resampler = copy.deepcopy(self._resampler_proto[key])
            resampler.restore(l_states[key]["resampler"])
            em_start = resampler._global_in_idx  # noqa: SLF001 - exact input stream cursor
            em_count = resampler.required_input_count(num_samples)

            if em_count > 0:
                tx_iq, next_em_state, em_events = em_obj.render_block(
                    em_start,
                    em_count,
                    em_states[em_id],
                    self.clock,
                )
                em_states[em_id] = next_em_state
                for ev in em_events:
                    ev_span = TickInterval(ev.start_tick, ev.stop_tick)
                    if ev_span.overlaps(span_ticks):
                        all_events.append(
                            EventRecord(
                                event_id=ev.event_id,
                                emitter_id=ev.emitter_id,
                                kind=ev.kind,
                                start_tick=ev.start_tick,
                                stop_tick=ev.stop_tick,
                                payload_sha256=ev.payload_sha256,
                                partial_left=ev.partial_left or (ev.start_tick < span_ticks.start),
                                partial_right=ev.partial_right or (ev.stop_tick > span_ticks.stop),
                                metadata=ev.metadata,
                            )
                        )
            else:
                tx_iq = np.empty(0, dtype=np.complex64)

            rx_component = resampler.process_exact(tx_iq, num_samples)
            l_states[key]["resampler"] = resampler.snapshot()

            # Apply link channel applier if attached
            if key in self.link_appliers:
                applier = copy.deepcopy(self.link_appliers[key])
                if "channel" in l_states[key] and hasattr(applier, "restore"):
                    applier.restore(l_states[key]["channel"])
                rx_component = applier.process(rx_component, start_sample=start_sample)
                if hasattr(applier, "snapshot"):
                    l_states[key]["channel"] = applier.snapshot()

            # Frequency shift (f_c_tx - f_c_rx) onto receiver grid
            f_off = em_spec.center_freq_hz - rx.center_freq_hz
            shifter = PhaseAccumulator()
            shifter.restore(l_states[key]["shifter"])
            if abs(f_off) > 0.0 and num_samples > 0:
                osc = shifter.advance_complex(num_samples, f_off, rx.sample_rate_hz, dtype=np.complex128)
                rx_component = (rx_component.astype(np.complex128, copy=False) * osc).astype(np.complex64)
            l_states[key]["shifter"] = shifter.snapshot()

            if include_stems:
                stems[em_id] = rx_component.astype(np.complex64, copy=False)
            antenna_mix += rx_component.astype(np.complex128, copy=False)

        antenna_c64 = antenna_mix.astype(np.complex64)
        clipped_frac = 0.0
        power_plane = "antenna_port"
        post_rx = antenna_c64

        proc = self.receiver_processors.get(rx_id)
        if proc is not None:
            proc_copy = copy.deepcopy(proc)
            if rx_states[rx_id] is not None and hasattr(proc_copy, "restore"):
                proc_copy.restore(rx_states[rx_id])
            rx_out = proc_copy.process(antenna_c64, block_index=start_sample // max(1, num_samples))
            if hasattr(proc_copy, "snapshot"):
                rx_states[rx_id] = proc_copy.snapshot()
            post_rx = rx_out.iq
            clipped_frac = float(getattr(rx_out, "clipped_fraction", 0.0))
            power_plane = str(getattr(rx_out, "power_plane", "post_agc_baseband"))

        next_ckpt = SessionCheckpoint(
            tick=span_ticks.stop,
            emitter_states=em_states,
            link_states=l_states,
            receiver_states=rx_states,
        )
        block = RenderedBlock(
            receiver_id=rx_id,
            start_sample=start_sample,
            num_samples=num_samples,
            sample_rate_hz=rx.sample_rate_hz,
            center_freq_hz=rx.center_freq_hz,
            post_rx_iq=post_rx,
            antenna_iq=antenna_c64 if include_stems else None,
            pre_mix_stems=stems,
            events=tuple(sorted(all_events, key=lambda ev: (ev.start_tick, ev.event_id))),
            power_plane=power_plane,
            clipped_fraction=clipped_frac,
        )
        return block, next_ckpt

    def build_checkpoints(self, rx_id: str, total_samples: int) -> list[tuple[int, SessionCheckpoint]]:
        """Precompute periodic checkpoints along ``[0, total_samples)`` for O(step) random seeks."""
        stride = self.config.checkpoint_interval_samples
        ckpt = self.initial_checkpoint()
        out: list[tuple[int, SessionCheckpoint]] = [(0, ckpt)]
        pos = 0
        while pos + stride < total_samples:
            _, ckpt = self._step_from_state(rx_id, pos, stride, ckpt, include_stems=False)
            pos += stride
            out.append((pos, ckpt))
        return out

    def render_chunks(
        self,
        rx_id: str,
        total_samples: int,
        chunk_size: int,
        *,
        include_stems: bool = True,
    ) -> list[RenderedBlock]:
        """Sequentially render ``[0, total_samples)`` in blocks of size ``chunk_size``."""
        if total_samples <= 0 or chunk_size <= 0:
            raise ValueError("total_samples and chunk_size must be positive")
        ckpt = self.initial_checkpoint()
        blocks: list[RenderedBlock] = []
        pos = 0
        while pos < total_samples:
            take = min(chunk_size, total_samples - pos)
            block, ckpt = self._step_from_state(rx_id, pos, take, ckpt, include_stems=include_stems)
            blocks.append(block)
            pos += take
        return blocks

    def render_window(
        self,
        rx_id: str,
        start_sample: int,
        num_samples: int,
        *,
        checkpoints: Sequence[tuple[int, SessionCheckpoint]] | None = None,
        include_stems: bool = True,
    ) -> RenderedBlock:
        """Render an arbitrary window ``[start_sample, start_sample + num_samples)`` from checkpoints."""
        if start_sample < 0 or num_samples <= 0:
            raise ValueError("start_sample must be >= 0 and num_samples > 0")
        if checkpoints:
            # Find greatest checkpoint sample <= start_sample
            base_pos, base_ckpt = checkpoints[0]
            for cp_pos, cp_obj in checkpoints:
                if cp_pos <= start_sample:
                    base_pos, base_ckpt = cp_pos, cp_obj
                else:
                    break
        else:
            base_pos, base_ckpt = 0, self.initial_checkpoint()

        ckpt = base_ckpt
        if start_sample > base_pos:
            _, ckpt = self._step_from_state(rx_id, base_pos, start_sample - base_pos, ckpt, include_stems=False)
        block, _ = self._step_from_state(rx_id, start_sample, num_samples, ckpt, include_stems=include_stems)
        return block

    def iter_sharded(
        self,
        rx_id: str,
        windows: Sequence[tuple[int, int]],
        *,
        worker_id: int = 0,
        num_workers: int = 1,
        checkpoints: Sequence[tuple[int, SessionCheckpoint]] | None = None,
    ) -> Iterator[tuple[int, RenderedBlock]]:
        """Yield ``(window_index, RenderedBlock)`` deterministically for shard ``worker_id / num_workers``."""
        if num_workers < 1 or not (0 <= worker_id < num_workers):
            raise ValueError("Invalid worker_id / num_workers shard parameters")
        for idx in range(worker_id, len(windows), num_workers):
            s0, count = windows[idx]
            yield idx, self.render_window(rx_id, s0, count, checkpoints=checkpoints)
