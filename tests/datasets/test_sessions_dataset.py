"""Tests for SessionMaterializer, SessionWindowDataset, SQLite sidecar, EffectLedger GPU guard, and CLI compile/render."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from torch.utils.data import DataLoader

from torchsig.cli.session import main as session_cli_main
from torchsig.content.sources import SyntheticStereoProgramSource
from torchsig.datasets.sessions import (
    SessionMaterializationItem,
    SessionMaterializer,
    SessionWindowDataset,
    validate_gpu_impairments_ledger,
)
from torchsig.datasets.split_manifest import load_split_manifest
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter
from torchsig.sessions.clock import PhaseAccumulator, SessionClock
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import DuplicateEffectError, EffectKind, EffectLedger
from torchsig.sessions.schemas import EmitterSpec, EventRecord, ReceiverSpec, SessionConfig
from torchsig.transforms.gpu_transforms import BatchedTorchImpairments

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class _ToneEmitter:
    emitter_id: str
    native_sample_rate_hz: float
    center_freq_hz: float
    tone_hz: float

    def initial_state(self, seed: int) -> dict[str, Any]:
        return {"seed": seed, "phase": {"cycles_mod_1": 0.0}}

    def render_block(self, start_sample: int, num_samples: int, state: dict[str, Any], clock: SessionClock) -> tuple[np.ndarray, Any, list[EventRecord]]:
        acc = PhaseAccumulator()
        acc.restore(state["phase"])
        iq = 0.5 * acc.advance_complex(num_samples, self.tone_hz, self.native_sample_rate_hz, dtype=np.complex64)
        span = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)
        events = [
            EventRecord(
                event_id=f"{self.emitter_id}:pkt:{start_sample}",
                emitter_id=self.emitter_id,
                kind="tone",
                start_tick=span.start,
                stop_tick=span.stop,
                payload_sha256="cc" * 32,
            )
        ]
        return iq, {"seed": state["seed"], "phase": acc.snapshot()}, events


def _make_renderer(session_id: str, seed: int) -> SessionRenderer:
    cfg = SessionConfig(
        session_id=session_id,
        seed=seed,
        duration_s=0.1,
        checkpoint_interval_samples=4096,
        emitters=(
            EmitterSpec("em0", "tone", 99_500_000.0, 48_000.0),
            EmitterSpec("em1", "tone", 99_550_000.0, 48_000.0),
        ),
        receivers=(ReceiverSpec("rx0", 99_500_000.0, 48_000.0),),
    )
    ledger = EffectLedger()
    ledger.claim(EffectKind.RX_NOISE, owner="session_channel", stage="receiver")
    return SessionRenderer(
        cfg,
        {"em0": _ToneEmitter("em0", 48_000.0, 99_500_000.0, 500.0), "em1": _ToneEmitter("em1", 48_000.0, 99_550_000.0, -700.0)},
        ledger=ledger,
    )


def test_session_materializer_splits_truth_levels_workers_and_ledger(tmp_path: Path) -> None:
    r_tr = _make_renderer("sess_train", 1)
    r_va = _make_renderer("sess_val", 2)
    r_te = _make_renderer("sess_test", 3)

    # Reject shared session_id across splits
    mat = SessionMaterializer(window_samples=1024, stride_samples=1024, truth_level="full", max_stems=2, collection_id="demo_col")
    with pytest.raises(ValueError, match="multiple splits"):
        mat.materialize(
            tmp_path / "bad",
            [
                SessionMaterializationItem(r_tr, "rx0", 4096, split="train"),
                SessionMaterializationItem(r_tr, "rx0", 4096, split="test"),
            ],
        )

    out_root = tmp_path / "mat_col"
    mat.materialize(
        out_root,
        [
            SessionMaterializationItem(r_tr, "rx0", 4096, split="train", class_name="tone", class_index=0),
            SessionMaterializationItem(r_va, "rx0", 2048, split="validation", class_name="tone", class_index=0),
            SessionMaterializationItem(r_te, "rx0", 2048, split="test", class_name="tone", class_index=0),
        ],
    )
    manifest = load_split_manifest(out_root / "split_manifest.yaml")
    assert manifest.train.length == 4
    assert manifest.validation.length == 2
    assert manifest.test.length == 2

    # Summary vs events vs full + DataLoader num_workers=0 vs 2
    ds_sum = SessionWindowDataset.from_materialized(out_root / "train", truth_level="summary")
    assert "events" not in ds_sum[0]
    assert "stems" not in ds_sum[0]

    dl0 = list(DataLoader(ds_sum, batch_size=2, num_workers=0))
    dl2 = list(DataLoader(ds_sum, batch_size=2, num_workers=2))
    for b0, b2 in zip(dl0, dl2, strict=True):
        np.testing.assert_array_equal(b0["iq"].numpy(), b2["iq"].numpy())
        np.testing.assert_array_equal(b0["window_id"].numpy(), b2["window_id"].numpy())

    ds_full = SessionWindowDataset.from_materialized(out_root / "train", truth_level="full")
    s0 = ds_full[0]
    assert s0["stems"].shape == (2, 1024)
    assert bool(np.all(s0["stem_mask"]))
    assert len(s0["events"]) >= 1

    # Compare materialized IQ against checkpoint-backed on-demand dataset
    ckpts = r_tr.build_checkpoints("rx0", 4096)
    ds_ondemand = SessionWindowDataset.from_renderer(r_tr, "rx0", [(1024, 1024)], checkpoints=ckpts, truth_level="full")
    np.testing.assert_allclose(ds_full[1]["iq"], ds_ondemand[0]["iq"], atol=1e-5)

    # Ledger guard: reject BatchedTorchImpairments claiming RX_NOISE when session already owns RX_NOISE
    gpu_imp = BatchedTorchImpairments(snr_db_bounds=(0.0, 20.0), p_fading=0.0, p_nonlinear_amp=0.0, p_phase_noise=0.0, p_freq_drift=0.0)
    with pytest.raises(DuplicateEffectError, match="already owned"):
        SessionWindowDataset.from_materialized(out_root / "train", truth_level="summary", gpu_impairments=gpu_imp)
    # Residual explicitly allowed
    ds_res = SessionWindowDataset.from_materialized(out_root / "train", truth_level="summary", gpu_impairments=gpu_imp, allow_residual_impairments=True)
    assert len(ds_res) == 4
    res_led = validate_gpu_impairments_ledger(gpu_imp, ds_full.sidecar.get_merged_ledger(), allow_residual=True)  # type: ignore[union-attr]
    assert len(res_led.owners(EffectKind.RX_NOISE)) == 2
    ds_sum.close()
    ds_full.close()
    ds_res.close()


def test_session_cli_compile_and_render(tmp_path: Path) -> None:
    cfg = SessionConfig(
        session_id="cli_fm_demo",
        seed=42,
        duration_s=0.5,
        checkpoint_interval_samples=48000,
        emitters=(EmitterSpec("studio", "fm.broadcast.stereo.rds", 99_500_000.0, 480_000.0),),
        receivers=(ReceiverSpec("rx0", 99_500_000.0, 480_000.0),),
    )
    cfg_path = tmp_path / "session.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    # Sanity-check FM emitter works cleanly with compile & render CLI
    _ = FMRDSStereoEmitter(FMRDSConfig("studio"), SyntheticStereoProgramSource(duration_s=0.5))
    plan_path = tmp_path / "plan.json"
    assert session_cli_main(["compile", str(cfg_path), "--output", str(plan_path), "--window-samples", "48000"]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["receivers"][0]["num_windows"] == 5

    out_dir = tmp_path / "rendered_structured"
    assert session_cli_main(["render", str(cfg_path), "--output", str(out_dir), "--format", "structured", "--window-samples", "48000"]) == 0
    ds = SessionWindowDataset.from_materialized(out_dir / "train", truth_level="events")
    assert len(ds) == 5
    ds.close()
