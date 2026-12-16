"""Tests for PR 07 local structured episodes, loopback adapter, real speech cache, and replay."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import soundfile as sf
from torch.utils.data import DataLoader

from torchsig.content.corpus_manifest import (
    CalibrationMeta,
    CaptureProvenance,
    CorpusAssetEntry,
    CorpusManifest,
    compute_file_sha256,
)
from torchsig.content.episodes import (
    EpisodeAudioCache,
    LocalLLMEpisodeAdapter,
    SeededTemplateEpisodeGenerator,
    build_structured_episode_request,
    validate_episode_payload,
)
from torchsig.content.split_audit import assert_no_split_leakage
from torchsig.datasets.sessions import (
    SessionMaterializationItem,
    SessionMaterializer,
    SessionWindowDataset,
)
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_episode_schema_validation_and_forbidden_rf_keys() -> None:
    req = build_structured_episode_request("community_garden", "Schedule Thursday irrigation.")
    assert req["response_format"]["json_schema"]["name"] == "content_episode_v1"
    assert req["response_format"]["json_schema"]["strict"] is True

    valid_payload: dict[str, Any] = {
        "scenario": "community_garden",
        "turns": [
            {"speaker": "A", "text": "Water bed three at dusk.", "delivery": "casual", "pause_after_ms": 250},
            {"speaker": "B", "text": "Copy, bed three at dusk.", "delivery": "confirmation", "pause_after_ms": 400},
        ],
        "attachment": {"kind": "csv", "title": "Schedule", "body": "bed,time\n3,dusk\n"},
    }
    ep = validate_episode_payload(valid_payload, episode_id="unit_ok")
    assert len(ep.digest) == 64

    bad_payload = dict(valid_payload)
    bad_payload["attachment"] = {"kind": "csv", "title": "Bad", "body": "x,y\n1,2\n", "snr_db": 15}
    with pytest.raises(ValueError, match="forbidden"):
        validate_episode_payload(bad_payload)


def test_loopback_llm_adapter_mock_server_and_gates() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        LocalLLMEpisodeAdapter("http://example.com/v1/chat/completions")

    response_obj = {
        "scenario": "community_garden",
        "turns": [
            {"speaker": "A", "text": "Tomatoes need compost.", "delivery": "casual", "pause_after_ms": 220},
            {"speaker": "B", "text": "Adding two buckets now.", "delivery": "confirmation", "pause_after_ms": 310},
        ],
        "attachment": {"kind": "plain_text", "title": "Compost", "body": "Added two buckets to tomato bed."},
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": json.dumps(response_obj)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = LocalLLMEpisodeAdapter(f"http://127.0.0.1:{port}/v1/chat/completions", timeout_s=5.0)
        with pytest.raises(RuntimeError, match="allow_generation=False"):
            adapter.generate("community_garden", "Make schedule", allow_generation=False)
        ep = adapter.generate("community_garden", "Make schedule", allow_generation=True, fallback_to_template=False, seed=7)
        assert ep.turns[0].text == "Tomatoes need compost."
        assert ep.attachment["kind"] == "plain_text"
    finally:
        srv.shutdown()
        srv.server_close()

    # Closed port falls back deterministically when enabled
    fallback_adapter = LocalLLMEpisodeAdapter(f"http://127.0.0.1:{port}/v1/chat/completions", timeout_s=0.5)
    ep_fb = fallback_adapter.generate("harbor_ferry", "Ferry note", fallback_to_template=True, seed=11)
    assert ep_fb.scenario == "harbor_ferry"


def test_real_speech_cache_offline_replay_fm_session_and_manifest_audit(tmp_path: Path) -> None:
    ep = SeededTemplateEpisodeGenerator().generate("community_garden", seed=42)
    cache = EpisodeAudioCache(tmp_path / "ep_cache")

    with pytest.raises(FileNotFoundError):
        cache.get_or_render(ep, allow_generation=False)

    art = cache.get_or_render(ep, allow_generation=True, backend="auto", sample_rate_hz=48_000, channels=2)
    assert art.total_frames > 48_000
    assert len(art.turn_timings) == len(ep.turns)

    pcm, sr = sf.read(art.wav_path, dtype="float32")
    assert sr == 48_000
    assert pcm.shape == (art.total_frames, 2)

    # Verify non-zero active speech and exact digital silence during trailing turn pauses
    first = art.turn_timings[0]
    speech_slice = pcm[first.start_frame : first.start_frame + first.speech_frames]
    pause_slice = pcm[first.start_frame + first.speech_frames : first.start_frame + first.total_frames]
    assert float(np.sqrt(np.mean(speech_slice**2))) > 0.01
    assert float(np.max(np.abs(pause_slice))) == 0.0

    # Inference-disabled replay hits cache and verifies WAV SHA-256
    art_replayed = cache.get_or_render(ep, allow_generation=False)
    assert art_replayed.wav_sha256 == art.wav_sha256

    payload_src = cache.to_payload_source(ep)
    assert ep.attachment["body"].encode("utf-8") == payload_src.data

    # Register cached WAV into CorpusManifest and pass SplitAuditor
    manifest = CorpusManifest(
        collection_id="pr07_speech_test",
        assets=(
            CorpusAssetEntry(
                asset_id="ep_garden_train",
                path=str(art.wav_path),
                sha256=compute_file_sha256(art.wav_path),
                split="train",
                episode_id=ep.digest,
                speaker_id="spk_garden_pair_a_b",
                provenance=CaptureProvenance(source_name=f"episode_cache:{art.backend}", redistributable=True),
                calibration=CalibrationMeta(power_plane="pcm_normalized", sample_format="pcm_16", sample_rate_hz=48_000.0),
                evidence_level="independently_decoded",
            ),
        ),
    )
    assert_no_split_leakage(manifest)

    # Replay identically into FM+RDS SessionRenderer -> SessionMaterializer -> DataLoader(num_workers=2)
    src_a = cache.to_audio_source(art, end_policy="loop")
    src_b = cache.to_audio_source(art_replayed, end_policy="loop")
    em_cfg = FMRDSConfig(emitter_id="fm0", center_freq_hz=98_500_000.0, native_sample_rate_hz=480_000.0, ps_name="GARDEN07")
    win_samples = 4096
    total_samples = 2 * win_samples

    def _build_renderer(src: Any, sid: str) -> SessionRenderer:
        cfg = SessionConfig(
            session_id=sid,
            seed=777,
            duration_s=0.1,
            emitters=(EmitterSpec("fm0", "fm.broadcast.stereo.rds", 98_500_000.0, 480_000.0),),
            receivers=(ReceiverSpec("rx0", 98_500_000.0, 480_000.0),),
            checkpoint_interval_samples=win_samples,
        )
        return SessionRenderer(cfg, {"fm0": FMRDSStereoEmitter(em_cfg, src)})

    mat = SessionMaterializer(window_samples=win_samples, stride_samples=win_samples, truth_level="summary")
    mat.materialize(
        tmp_path / "mat_a",
        [SessionMaterializationItem(_build_renderer(src_a, "sess_a"), "rx0", total_samples, split="train", class_name="fm", class_index=0)],
    )
    mat.materialize(
        tmp_path / "mat_b",
        [SessionMaterializationItem(_build_renderer(src_b, "sess_b"), "rx0", total_samples, split="train", class_name="fm", class_index=0)],
    )

    ds_a = SessionWindowDataset.from_materialized(tmp_path / "mat_a" / "train", truth_level="summary")
    ds_b = SessionWindowDataset.from_materialized(tmp_path / "mat_b" / "train", truth_level="summary")
    try:
        batches_a = list(DataLoader(ds_a, batch_size=2, num_workers=2))
        batches_b = list(DataLoader(ds_b, batch_size=2, num_workers=0))
        np.testing.assert_array_equal(batches_a[0]["iq"].numpy(), batches_b[0]["iq"].numpy())
    finally:
        ds_a.close()
        ds_b.close()
