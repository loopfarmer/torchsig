"""Dynamics-preserving streaming audio, byte payload, and structured content episode sources."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "BytePayloadSource",
    "ContentEpisode",
    "EpisodeTurn",
    "FormantSpeechProgramSource",
    "PlaylistAudioSource",
    "PlaylistSegment",
    "StreamingAudioSource",
    "SyntheticStereoProgramSource",
]

EndPolicy = Literal["silence", "error", "loop"]
_FORBIDDEN_EPISODE_KEYS = frozenset({"center_freq", "center_freq_hz", "snr_db", "sample_rate", "bandwidth", "modulation", "protocol", "iq_data"})


class AudioSourceProtocol:
    """Common interface for seekable, dynamics-preserving PCM sources."""

    sample_rate_hz: int
    channels: int
    total_frames: int | None

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Return ``float32`` PCM of shape ``(num_frames, channels)``."""
        raise NotImplementedError


class StreamingAudioSource(AudioSourceProtocol):
    """Exact frame-seekable PCM reader preserving stereo channels and natural dynamics.

    Unlike legacy :class:`~torchsig.signals.builders.audio_baseband.AudioBasebandSource`,
    this reader never downmixes stereo to mono and never applies per-window RMS
    normalization (which would inflate silent pauses to full scale).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        end_policy: EndPolicy = "silence",
        gain: float = 1.0,
    ) -> None:
        if end_policy not in {"silence", "error", "loop"}:
            raise ValueError(f"Unsupported end_policy {end_policy!r}")
        if not np.isfinite(gain) or gain < 0.0:
            raise ValueError(f"gain must be finite and non-negative, got {gain}")
        self.path = Path(path)
        info = sf.info(self.path)
        if int(info.frames) <= 0:
            raise ValueError(f"Audio file has zero frames: {self.path}")
        self.sample_rate_hz = int(info.samplerate)
        self.channels = int(info.channels)
        self.total_frames = int(info.frames)
        self.end_policy: EndPolicy = end_policy
        self.gain = float(gain)

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Read contiguous ``(num_frames, channels)`` ``float32`` PCM starting at ``start_frame``."""
        if start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {start_frame}")
        if num_frames <= 0:
            raise ValueError(f"num_frames must be > 0, got {num_frames}")

        out = np.zeros((num_frames, self.channels), dtype=np.float32)
        if self.end_policy == "error" and start_frame + num_frames > self.total_frames:
            raise EOFError(f"Requested [{start_frame}, {start_frame + num_frames}) exceeds {self.total_frames} frames in {self.path}")

        if self.end_policy != "loop":
            if start_frame >= self.total_frames:
                return out
            take = min(num_frames, self.total_frames - start_frame)
            raw, _ = sf.read(self.path, frames=take, start=start_frame, dtype="float32", always_2d=True)
            out[: raw.shape[0]] = raw * self.gain
            return out

        # Exact modulo looping across checkpoints
        written = 0
        cursor = start_frame % self.total_frames
        while written < num_frames:
            take = min(num_frames - written, self.total_frames - cursor)
            raw, _ = sf.read(self.path, frames=take, start=cursor, dtype="float32", always_2d=True)
            out[written : written + raw.shape[0]] = raw * self.gain
            written += raw.shape[0]
            cursor = 0
        return out


@dataclass(frozen=True)
class PlaylistSegment:
    """Single item in a deterministic playlist."""

    source: AudioSourceProtocol
    duration_frames: int


class PlaylistAudioSource(AudioSourceProtocol):
    """Concatenate deterministic audio/silence segments with exact random seek parity."""

    def __init__(self, segments: Sequence[PlaylistSegment], *, end_policy: EndPolicy = "silence") -> None:
        if not segments:
            raise ValueError("PlaylistAudioSource requires at least one segment")
        if end_policy not in {"silence", "error", "loop"}:
            raise ValueError(f"Unsupported end_policy {end_policy!r}")
        srs = {int(seg.source.sample_rate_hz) for seg in segments}
        chs = {int(seg.source.channels) for seg in segments}
        if len(srs) != 1 or len(chs) != 1:
            raise ValueError(f"All playlist segments must share sample_rate_hz and channels; got srs={srs}, chs={chs}")
        for seg in segments:
            if seg.duration_frames <= 0:
                raise ValueError("PlaylistSegment.duration_frames must be positive")

        self.segments = tuple(segments)
        self.sample_rate_hz = next(iter(srs))
        self.channels = next(iter(chs))
        self.end_policy: EndPolicy = end_policy
        self._bounds: list[tuple[int, int, AudioSourceProtocol]] = []
        cursor = 0
        for seg in self.segments:
            stop = cursor + int(seg.duration_frames)
            self._bounds.append((cursor, stop, seg.source))
            cursor = stop
        self.total_frames = cursor

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Read ``(num_frames, channels)`` spanning arbitrary segment boundaries without state drift."""
        if start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {start_frame}")
        if num_frames <= 0:
            raise ValueError(f"num_frames must be > 0, got {num_frames}")

        if self.total_frames is None:
            raise RuntimeError("PlaylistAudioSource total_frames must be initialized")
        if self.end_policy == "error" and start_frame + num_frames > self.total_frames:
            raise EOFError("Requested range exceeds playlist duration")

        out = np.zeros((num_frames, self.channels), dtype=np.float32)
        if self.end_policy == "loop":
            written = 0
            abs_pos = start_frame
            while written < num_frames:
                pos_mod = abs_pos % self.total_frames
                take_loop = min(num_frames - written, self.total_frames - pos_mod)
                self._fill_linear(out[written : written + take_loop], pos_mod, take_loop)
                written += take_loop
                abs_pos += take_loop
            return out

        self._fill_linear(out, start_frame, num_frames)
        return out

    def _fill_linear(self, dst: np.ndarray, start_frame: int, num_frames: int) -> None:
        end_frame = start_frame + num_frames
        for seg_start, seg_stop, src in self._bounds:
            if seg_stop <= start_frame or seg_start >= end_frame:
                continue
            ov_start = max(start_frame, seg_start)
            ov_stop = min(end_frame, seg_stop)
            take = ov_stop - ov_start
            if take > 0:
                local_start = ov_start - seg_start
                dst_start = ov_start - start_frame
                dst[dst_start : dst_start + take] = src.read_frames(local_start, take)


class SyntheticStereoProgramSource(AudioSourceProtocol):
    """Offline deterministic stereo PCM test program with tones, sweep, modulated speech-like burst, and true silence.

    Segments (periodic or tiled across ``total_frames``):
      - Segment A (L=1000 Hz tone, R=0): checks L->R separation
      - Segment B (L=0, R=2500 Hz tone): checks R->L separation
      - Segment C (true digital silence 0.0): verifies dynamics preservation
      - Segment D (stereo linear sweep + AM voice-cadence envelope): dynamic level check
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 48000,
        duration_s: float = 5.0,
        left_freq_hz: float = 1000.0,
        right_freq_hz: float = 2500.0,
        amplitude: float = 0.7,
        channels: int = 2,
        include_silence: bool = True,
    ) -> None:
        if sample_rate_hz <= 0 or duration_s <= 0:
            raise ValueError("sample_rate_hz and duration_s must be positive")
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        self.sample_rate_hz = int(sample_rate_hz)
        self.channels = int(channels)
        self.total_frames = round(duration_s * self.sample_rate_hz)
        self.left_freq_hz = float(left_freq_hz)
        self.right_freq_hz = float(right_freq_hz)
        self.amplitude = float(amplitude)
        self.include_silence = bool(include_silence)

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Render exact sample-indexed PCM frames regardless of block offset."""
        if start_frame < 0 or num_frames <= 0:
            raise ValueError("start_frame must be >= 0 and num_frames > 0")
        idx = np.arange(start_frame, start_frame + num_frames, dtype=np.float64)
        in_bounds = idx < float(self.total_frames)
        t = idx / float(self.sample_rate_hz)

        # Piecewise deterministic layout (all keyed to absolute sample index `idx`)
        # 0..30%: L only; 30..60%: R only; 60..75%: true silence (if enabled); 75..100%: dual L+R tones
        frac = np.clip(idx / max(1.0, float(self.total_frames)), 0.0, 1.0)
        left = np.zeros_like(t)
        right = np.zeros_like(t)

        silence_start = 0.60
        m_left_only = (frac < 0.30) & in_bounds  # noqa: PLR2004
        m_right_only = (frac >= 0.30) & (frac < silence_start) & in_bounds  # noqa: PLR2004
        silence_end = 0.75 if self.include_silence else silence_start
        m_both = (frac >= silence_end) & in_bounds

        l_wave = self.amplitude * np.sin(2.0 * np.pi * self.left_freq_hz * t)
        r_wave = self.amplitude * np.sin(2.0 * np.pi * self.right_freq_hz * t)

        left[m_left_only] = l_wave[m_left_only]
        right[m_right_only] = r_wave[m_right_only]
        left[m_both] = 0.6 * l_wave[m_both]
        right[m_both] = 0.6 * r_wave[m_both]

        if self.channels == 1:
            return (0.5 * (left + right)).astype(np.float32)[:, None]
        return np.column_stack([left, right]).astype(np.float32)


class FormantSpeechProgramSource(AudioSourceProtocol):
    """Deterministic sample-indexed synthetic speech source with realistic formants, pitch, and pauses.

    Generates natural 300-2800 Hz vocal-tract resonances (voiced harmonic formants F1/F2/F3
    interleaved with unvoiced fricative bursts and real silent pauses) keyed strictly by
    absolute sample index so random seeks match sequential rendering.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 48_000,
        duration_s: float = 5.0,
        speaker_seed: int = 2026,
        f0_hz: float = 135.0,
        channels: int = 1,
        syllable_s: float = 0.18,
        pause_probability: float = 0.28,
        amplitude: float = 0.75,
        syllable_overlap: float = 0.0,
    ) -> None:
        if sample_rate_hz <= 0 or duration_s <= 0.0:
            raise ValueError("sample_rate_hz and duration_s must be positive")
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        self.sample_rate_hz = int(sample_rate_hz)
        self.channels = int(channels)
        self.total_frames = round(duration_s * self.sample_rate_hz)
        self.speaker_seed = int(speaker_seed)
        self.f0_hz = float(f0_hz)
        self.syllable_s = float(syllable_s)
        self.pause_probability = float(pause_probability)
        self.amplitude = float(amplitude)
        self.syllable_overlap = float(np.clip(syllable_overlap, 0.0, 0.49))

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Synthesize sample-indexed speech PCM for ``[start_frame, start_frame + num_frames)``."""
        if start_frame < 0 or num_frames <= 0:
            raise ValueError("start_frame must be >= 0 and num_frames > 0")

        syl_samples = max(64, round(self.syllable_s * self.sample_rate_hz))
        out = np.zeros(num_frames, dtype=np.float64)
        nyq = 0.45 * float(self.sample_rate_hz)

        pos = 0
        while pos < num_frames:
            abs_idx = start_frame + pos
            if abs_idx >= self.total_frames:
                break
            syl_id = abs_idx // syl_samples
            syl_off = abs_idx % syl_samples
            take = min(num_frames - pos, syl_samples - syl_off, self.total_frames - abs_idx)

            rng_syl = np.random.default_rng((self.speaker_seed * 1_000_003 + syl_id * 97_999) & 0xFFFFFFFF)
            u_kind = float(rng_syl.random())
            u_env = np.linspace(syl_off, syl_off + take, take, endpoint=False, dtype=np.float64) / float(syl_samples)
            t_local = np.arange(abs_idx, abs_idx + take, dtype=np.float64) / float(self.sample_rate_hz)

            if u_kind < self.pause_probability:
                seg = np.zeros(take, dtype=np.float64)
            else:
                # Smooth syllable envelope; optional overlap-floor avoids deep zero-crossings between adjacent syllables
                if self.syllable_overlap > 0.0:
                    floor = float(self.syllable_overlap)
                    env = floor + (1.0 - floor) * (np.sin(np.pi * np.clip(u_env, 0.0, 1.0)) ** 0.85)
                else:
                    env = np.sin(np.pi * np.clip(u_env, 0.0, 1.0)) ** 1.4
                gain = float(rng_syl.uniform(0.45, 1.0)) * self.amplitude
                is_voiced = u_kind >= (self.pause_probability + 0.18 * (1.0 - self.pause_probability))
                if is_voiced:
                    f0 = self.f0_hz * float(rng_syl.uniform(0.88, 1.15))
                    f1 = min(nyq * 0.9, float(rng_syl.uniform(350.0, 750.0)))
                    f2 = min(nyq * 0.9, float(rng_syl.uniform(950.0, 2150.0)))
                    f3 = min(nyq * 0.9, float(rng_syl.uniform(2250.0, 2750.0)))
                    wave = np.zeros(take, dtype=np.float64)
                    w_sq = 0.0
                    # Sum harmonics weighted by 3-formant vocal tract envelope
                    n_harm = max(3, int(min(nyq, 2800.0) // max(50.0, f0)))
                    for h_k in range(1, n_harm + 1):
                        fk = h_k * f0
                        tilt = 1.0 / (float(h_k) ** 0.75)
                        w_f1 = 1.0 / (1.0 + ((fk - f1) / 110.0) ** 2)
                        w_f2 = 0.75 / (1.0 + ((fk - f2) / 160.0) ** 2)
                        w_f3 = 0.40 / (1.0 + ((fk - f3) / 220.0) ** 2)
                        w = tilt * (0.25 + w_f1 + w_f2 + w_f3)
                        phi0 = float(rng_syl.uniform(0.0, 2.0 * np.pi))
                        wave += w * np.sin(2.0 * np.pi * fk * t_local + phi0)
                        w_sq += 0.5 * w * w
                    rms = math.sqrt(w_sq)
                    if rms > 0.0:
                        wave *= gain / (2.4 * rms)
                    seg = env * wave
                else:
                    # Unvoiced fricative band [1600, min(nyq, 2750)] Hz
                    wave = np.zeros(take, dtype=np.float64)
                    f_lo = min(1600.0, nyq * 0.6)
                    f_hi = min(2750.0, nyq * 0.95)
                    for fc in np.linspace(f_lo, max(f_lo + 100.0, f_hi), 10):
                        phi0 = float(rng_syl.uniform(0.0, 2.0 * np.pi))
                        wave += np.sin(2.0 * np.pi * fc * t_local + phi0)
                    rms = math.sqrt(5.0)
                    wave *= (0.35 * gain) / (2.0 * rms)
                    seg = env * wave

            out[pos : pos + take] = seg
            pos += take

        out_f32 = np.clip(out, -1.0, 1.0).astype(np.float32)
        if self.channels == 1:
            return out_f32[:, None]
        return np.column_stack([out_f32, out_f32]).astype(np.float32)


class BytePayloadSource:
    """Deterministic byte source with stable SHA-256 verification and offset slicing."""

    def __init__(self, data: bytes, *, content_id: str = "payload") -> None:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("BytePayloadSource requires bytes")
        if not data:
            raise ValueError("BytePayloadSource data cannot be empty")
        self.data = bytes(data)
        self.content_id = str(content_id)
        self.sha256 = hashlib.sha256(self.data).hexdigest()

    @classmethod
    def from_deterministic_pattern(cls, size_bytes: int, *, seed: int = 20261214, content_id: str = "deterministic-bytes") -> BytePayloadSource:
        """Create reproducible incompressible-like bytes without external files."""
        if size_bytes <= 0:
            raise ValueError("size_bytes must be positive")
        rng = np.random.default_rng(seed)
        payload = rng.integers(0, 256, size=size_bytes, dtype=np.uint8).tobytes()
        return cls(payload, content_id=content_id)

    def chunks(self, chunk_size: int) -> list[tuple[int, bytes]]:
        """Split payload into ``(seq_idx, chunk_bytes)`` pieces."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        return [(idx, self.data[pos : pos + chunk_size]) for idx, pos in enumerate(range(0, len(self.data), chunk_size))]


@dataclass(frozen=True)
class EpisodeTurn:
    """One conversational or program turn in a content episode."""

    speaker: str
    text: str
    delivery: str
    pause_after_ms: int


@dataclass(frozen=True)
class ContentEpisode:
    """Validated application-only episode record (explicitly forbidding RF parameters)."""

    scenario: str
    turns: tuple[EpisodeTurn, ...]
    attachment: dict[str, str]
    episode_id: str = "ep_v1"

    def __post_init__(self) -> None:
        """Validate episode scenario, turns, and forbidden RF keys."""
        if not self.scenario or not self.scenario.strip():
            raise ValueError("scenario must be non-empty")
        if not self.turns:
            raise ValueError("ContentEpisode requires at least one turn")
        for key in self.attachment:
            if key in _FORBIDDEN_EPISODE_KEYS:
                raise ValueError(f"RF parameter {key!r} is forbidden inside ContentEpisode")

    @property
    def digest(self) -> str:
        """Canonical SHA-256 digest of the episode contents."""
        canonical = json.dumps(
            {
                "scenario": self.scenario,
                "turns": [
                    {
                        "speaker": t.speaker,
                        "text": t.text,
                        "delivery": t.delivery,
                        "pause_after_ms": t.pause_after_ms,
                    }
                    for t in self.turns
                ],
                "attachment": self.attachment,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, episode_id: str = "ep_v1") -> ContentEpisode:
        """Parse and validate a content episode dict (rejecting any embedded RF parameters)."""
        bad_keys = set(data.keys()) & _FORBIDDEN_EPISODE_KEYS
        if bad_keys:
            raise ValueError(f"ContentEpisode cannot contain RF keys: {sorted(bad_keys)}")
        turns = tuple(
            EpisodeTurn(
                speaker=str(item["speaker"]),
                text=str(item["text"]),
                delivery=str(item["delivery"]),
                pause_after_ms=int(item["pause_after_ms"]),
            )
            for item in data["turns"]
        )
        attachment = {str(k): str(v) for k, v in data.get("attachment", {}).items()}
        return cls(scenario=str(data["scenario"]), turns=turns, attachment=attachment, episode_id=episode_id)
