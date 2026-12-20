"""Tests for SessionClock, EffectLedger, StatefulRationalResampler, and SessionRenderer parity."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, TickInterval, derive_seed
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import DuplicateEffectError, EffectKind, EffectLedger
from torchsig.sessions.resampler import StatefulFIRFilter, StatefulIIRFilter, StatefulRationalResampler
from torchsig.sessions.schemas import EmitterSpec, EventRecord, ReceiverSpec, SessionConfig


def test_clock_intervals_and_phase_accumulator_stability() -> None:
    clk = SessionClock(1_000_000_000)
    iv0 = clk.sample_interval_to_ticks(0, 100, 480_000)
    iv1 = clk.sample_interval_to_ticks(100, 100, 480_000)
    assert iv0.stop == iv1.start
    assert not iv0.overlaps(iv1)
    assert iv0.intersect(TickInterval(iv0.start - 5, iv0.start + 10)).length == 10

    # 1,000 s phase accumulation check in chunks vs direct
    sr = 100_000.0
    freq = 12_345.67
    acc = PhaseAccumulator(0.125)
    # 10 chunks of 100 s -> 1e8 samples
    for _ in range(10):
        acc.advance_radians(10_000_000, freq, sr)
    tail_phi = acc.advance_radians(16, freq, sr)
    expected_cycles = (0.125 + (100_000_000 + np.arange(16, dtype=np.float64)) * (freq / sr)) % 1.0
    expected_phi = 2.0 * np.pi * expected_cycles
    d_phi = np.angle(np.exp(1j * (tail_phi - expected_phi)))
    assert np.max(np.abs(d_phi)) < 1e-6


def test_stateful_filters_and_resamplers_prime_chunk_parity() -> None:
    rng = np.random.default_rng(1234)
    n_total = 48_000
    x = (rng.normal(0, 0.5, n_total) + 1j * rng.normal(0, 0.5, n_total)).astype(np.complex64)

    # FIR
    from scipy import signal as sp_sig

    taps = sp_sig.firwin(33, 0.25)
    fir_one = StatefulFIRFilter(taps).process(x)
    fir_chunked = StatefulFIRFilter(taps)
    y_fir = np.concatenate([fir_chunked.process(x[i : i + 7919]) for i in range(0, n_total, 7919)])
    assert np.max(np.abs(fir_one - y_fir)) <= 1e-6

    # IIR
    sos = sp_sig.butter(4, 0.2, output="sos")
    iir_one = StatefulIIRFilter(sos).process(x)
    iir_chunked = StatefulIIRFilter(sos)
    y_iir = np.concatenate([iir_chunked.process(x[i : i + 7919]) for i in range(0, n_total, 7919)])
    assert np.max(np.abs(iir_one - y_iir)) <= 1e-6

    # Rational resampler: integer (10x) and non-integer rational (44100 -> 480000 => 160/147)
    for in_sr, out_sr in ((48_000, 480_000), (44_100, 480_000)):
        n_in = 44_100
        xin = (np.cos(2 * np.pi * 1000 * np.arange(n_in) / in_sr) + 1j * np.sin(2 * np.pi * 1500 * np.arange(n_in) / in_sr)).astype(np.complex64)
        one_shot = StatefulRationalResampler(Fraction(in_sr), Fraction(out_sr)).process(xin)
        chunker = StatefulRationalResampler(Fraction(in_sr), Fraction(out_sr))
        parts = [chunker.process(xin[i : min(n_in, i + 7919)]) for i in range(0, n_in, 7919)]
        cat = np.concatenate(parts)
        assert cat.shape == one_shot.shape
        assert float(np.max(np.abs(cat - one_shot))) <= 1e-5


@dataclass
class _ToneEmitter:
    emitter_id: str
    native_sample_rate_hz: float
    center_freq_hz: float
    tone_hz: float
    active_samples: tuple[int, int]

    def initial_state(self, seed: int) -> dict[str, Any]:
        return {"seed": seed, "phase": {"cycles_mod_1": (seed % 997) / 997.0}}

    def render_block(self, start_sample: int, num_samples: int, state: dict[str, Any], clock: SessionClock) -> tuple[np.ndarray, Any, list[EventRecord]]:
        acc = PhaseAccumulator()
        acc.restore(state["phase"])
        iq = 0.5 * acc.advance_complex(num_samples, self.tone_hz, self.native_sample_rate_hz, dtype=np.complex64)
        idx = np.arange(start_sample, start_sample + num_samples)
        a0, a1 = self.active_samples
        mask = (idx >= a0) & (idx < a1)
        iq = np.where(mask, iq, 0.0 + 0.0j).astype(np.complex64)
        ev_interval = clock.sample_interval_to_ticks(a0, a1 - a0, self.native_sample_rate_hz)
        events = [
            EventRecord(
                event_id=f"{self.emitter_id}:burst_0",
                emitter_id=self.emitter_id,
                kind="tone_burst",
                start_tick=ev_interval.start,
                stop_tick=ev_interval.stop,
                payload_sha256="ab" * 32,
            )
        ]
        return iq, {"seed": state["seed"], "phase": acc.snapshot()}, events


def test_session_renderer_oneshot_chunked_checkpoint_and_workers_parity() -> None:
    cfg = SessionConfig(
        session_id="test_sess_01",
        seed=20261214,
        duration_s=0.1,
        checkpoint_interval_samples=10000,
        emitters=(
            EmitterSpec("em_a", "tone", center_freq_hz=99_500_000.0, native_sample_rate_hz=48_000.0),
            EmitterSpec("em_b", "tone", center_freq_hz=99_600_000.0, native_sample_rate_hz=96_000.0),
        ),
        receivers=(
            ReceiverSpec("rx_0", center_freq_hz=99_500_000.0, sample_rate_hz=480_000.0),
            ReceiverSpec("rx_1", center_freq_hz=99_550_000.0, sample_rate_hz=480_000.0),
        ),
    )
    emitters = {
        "em_a": _ToneEmitter("em_a", 48_000.0, 99_500_000.0, 1200.0, (200, 4200)),
        "em_b": _ToneEmitter("em_b", 96_000.0, 99_600_000.0, -3400.0, (1000, 8500)),
    }
    renderer = SessionRenderer(cfg, emitters)
    total_samples = 48_000

    one_shot = renderer.render_chunks("rx_0", total_samples, total_samples)[0]
    chunked = renderer.render_chunks("rx_0", total_samples, 7919)
    cat_iq = np.concatenate([b.post_rx_iq for b in chunked])
    assert float(np.max(np.abs(one_shot.post_rx_iq - cat_iq))) <= 1e-5

    # Checkpoint-backed random window matches exact slice of one-shot
    ckpts = renderer.build_checkpoints("rx_0", total_samples)
    win = renderer.render_window("rx_0", 12_345, 7919, checkpoints=ckpts)
    assert float(np.max(np.abs(win.post_rx_iq - one_shot.post_rx_iq[12_345 : 12_345 + 7919]))) <= 1e-5
    assert [(e.event_id, e.emitter_id) for e in win.events] == [(e.event_id, e.emitter_id) for e in renderer.render_window("rx_0", 12_345, 7919).events]

    # Worker invariance: 1, 2, 4 workers yield identical reassembled windows & event IDs
    windows = [(i * 4000, 4000) for i in range(8)]
    ref = [blk for _, blk in renderer.iter_sharded("rx_0", windows, worker_id=0, num_workers=1, checkpoints=ckpts)]
    for nw in (2, 4):
        reassembled = {
            idx: blk
            for wid in range(nw)
            for idx, blk in renderer.iter_sharded("rx_0", windows, worker_id=wid, num_workers=nw, checkpoints=ckpts)
        }
        for idx, blk_ref in enumerate(ref):
            np.testing.assert_array_equal(reassembled[idx].post_rx_iq, blk_ref.post_rx_iq)
            assert [e.event_id for e in reassembled[idx].events] == [e.event_id for e in blk_ref.events]

    assert derive_seed(1, "emitter", "em_a") != derive_seed(1, "emitter", "em_b")


def test_effect_ledger_rejects_duplicate_and_allows_residual() -> None:
    ledger = EffectLedger()
    ledger.claim(EffectKind.PATH_LOSS, owner="sionna_rt", stage="channel")
    with pytest.raises(DuplicateEffectError, match="already owned"):
        ledger.claim(EffectKind.PATH_LOSS, owner="legacy_path_loss", stage="geo_transform")
    # Explicit residual is permitted
    ledger.claim(EffectKind.PATH_LOSS, owner="excess_shadowing", stage="residual", residual=True)
    assert len(ledger.owners(EffectKind.PATH_LOSS)) == 2
