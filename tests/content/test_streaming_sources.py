"""Tests for streaming audio sources, playlists, byte payloads, and content episodes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from torchsig.content.sources import (
    BytePayloadSource,
    ContentEpisode,
    PlaylistAudioSource,
    PlaylistSegment,
    StreamingAudioSource,
    SyntheticStereoProgramSource,
)


def test_streaming_audio_source_preserves_stereo_dynamics_and_seeking(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    left = 0.8 * np.sin(2.0 * np.pi * 1000.0 * t)
    right = 0.2 * np.sin(2.0 * np.pi * 2500.0 * t)
    # Put true silence in the middle quarter
    left[6000:12000] = 0.0
    right[6000:12000] = 0.0
    pcm = np.column_stack([left, right]).astype(np.float32)
    wav_path = tmp_path / "stereo.wav"
    sf.write(wav_path, pcm, sr, subtype="FLOAT")

    src = StreamingAudioSource(wav_path, end_policy="silence")
    assert src.channels == 2
    assert src.sample_rate_hz == sr

    silence = src.read_frames(6000, 6000)
    assert silence.shape == (6000, 2)
    assert np.max(np.abs(silence)) == 0.0

    past_end = src.read_frames(sr // 2 - 100, 300)
    assert np.max(np.abs(past_end[100:])) == 0.0

    # Stereo balance is preserved (not normalized per-window)
    active = src.read_frames(0, 4800)
    rms_l = float(np.sqrt(np.mean(active[:, 0] ** 2)))
    rms_r = float(np.sqrt(np.mean(active[:, 1] ** 2)))
    assert rms_l > 3.0 * rms_r


def test_playlist_random_seek_matches_contiguous_render(tmp_path: Path) -> None:
    sr = 48000
    seg_a = SyntheticStereoProgramSource(sample_rate_hz=sr, duration_s=0.25, left_freq_hz=800.0, right_freq_hz=1200.0)
    wav_path = tmp_path / "seg_b.wav"
    t = np.arange(sr // 4, dtype=np.float32) / sr
    sf.write(wav_path, np.column_stack([0.5 * np.cos(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)]), sr, subtype="FLOAT")
    seg_b = StreamingAudioSource(wav_path)

    playlist = PlaylistAudioSource([PlaylistSegment(seg_a, 12000), PlaylistSegment(seg_b, 12000)])
    full = playlist.read_frames(0, 24000)
    # Seek directly across boundary
    cross = playlist.read_frames(11500, 1500)
    np.testing.assert_allclose(cross, full[11500:13000], atol=1e-7)


def test_byte_payload_and_content_episode_validation() -> None:
    payload = BytePayloadSource.from_deterministic_pattern(512, seed=7)
    chunks = payload.chunks(120)
    assert b"".join(c for _, c in chunks) == payload.data

    import os

    ep_env = os.environ.get("TORCHSIG_EXAMPLE_EPISODE_JSON")
    example_path = Path(ep_env) if ep_env else None
    raw = json.loads(example_path.read_text(encoding="utf-8")) if (example_path and example_path.is_file()) else {
        "scenario": "community_garden",
        "turns": [{"speaker": "A", "text": "Hello", "delivery": "casual", "pause_after_ms": 200}],
        "attachment": {"kind": "csv", "title": "Plan", "body": "a,b\n1,2\n"},
    }
    ep = ContentEpisode.from_dict(raw)
    assert len(ep.digest) == 64

    bad = dict(raw)
    bad["center_freq_hz"] = 99.5e6
    with pytest.raises(ValueError, match="forbidden|cannot contain RF keys"):
        ContentEpisode.from_dict(bad)
