"""Local structured-output content adapters, speech synthesis caching, and offline replay."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

from torchsig.content.corpus_manifest import compute_file_sha256
from torchsig.content.sources import (
    _FORBIDDEN_EPISODE_KEYS,
    BytePayloadSource,
    ContentEpisode,
    FormantSpeechProgramSource,
    StreamingAudioSource,
)

__all__ = [
    "CONTENT_EPISODE_V1_SCHEMA",
    "EpisodeAudioArtifact",
    "EpisodeAudioCache",
    "LocalLLMEpisodeAdapter",
    "SeededTemplateEpisodeGenerator",
    "TurnTiming",
    "build_structured_episode_request",
    "validate_episode_payload",
]

AudioBackend = Literal["auto", "macos_say", "formant"]

_VALID_ATTACHMENT_KINDS = frozenset({"plain_text", "csv"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

CONTENT_EPISODE_V1_SCHEMA: dict[str, Any] = {
    "name": "content_episode_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "scenario": {"type": "string", "minLength": 1, "maxLength": 64},
            "turns": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "properties": {
                        "speaker": {"type": "string", "enum": ["A", "B"]},
                        "text": {"type": "string", "minLength": 1, "maxLength": 240},
                        "delivery": {"type": "string", "enum": ["casual", "question", "confirmation"]},
                        "pause_after_ms": {"type": "integer", "minimum": 50, "maximum": 5000},
                    },
                    "required": ["speaker", "text", "delivery", "pause_after_ms"],
                    "additionalProperties": False,
                },
            },
            "attachment": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["plain_text", "csv"]},
                    "title": {"type": "string", "minLength": 1, "maxLength": 80},
                    "body": {"type": "string", "minLength": 8, "maxLength": 2048},
                },
                "required": ["kind", "title", "body"],
                "additionalProperties": False,
            },
        },
        "required": ["scenario", "turns", "attachment"],
        "additionalProperties": False,
    },
}

_TEMPLATE_SCENARIOS: dict[str, list[dict[str, Any]]] = {
    "community_garden": [
        {
            "turns": [
                ("A", "Can you water the raised beds near the north gate Thursday morning?", "question", 420),
                ("B", "Thursday works. Wait, are the herb planters included too?", "question", 260),
                ("A", "Just the tomato plots by the shed. I will handle the herb border.", "casual", 540),
                ("B", "Got it, tomato plots by the shed on Thursday morning.", "confirmation", 680),
            ],
            "attachment": {
                "kind": "csv",
                "title": "Thursday morning garden roster",
                "body": "volunteer,crop,bed\nA,herbs,gate\nB,tomatoes,shed\n",
            },
        },
        {
            "turns": [
                ("A", "Did the mulch delivery arrive behind the tool shed?", "question", 360),
                ("B", "Yes, twelve bags stacked beside the rainwater barrel.", "casual", 320),
                ("A", "Great, let us spread four bags along the berry walkway.", "confirmation", 620),
            ],
            "attachment": {
                "kind": "csv",
                "title": "Mulch allocation log",
                "body": "zone,bags,status\nwalkway,4,scheduled\nreserve,8,stored\n",
            },
        },
    ],
    "harbor_ferry": [
        {
            "turns": [
                ("A", "Is the footbridge dock clear for the nine fifteen boarding?", "question", 390),
                ("B", "Clear now. The maintenance cart moved back behind the ticket kiosk.", "casual", 310),
                ("A", "Copy, opening the east gangway for foot passengers first.", "confirmation", 700),
            ],
            "attachment": {
                "kind": "csv",
                "title": "Morning crossing manifest",
                "body": "departure,pier,notes\n09:15,east,foot_passengers_first\n10:30,east,standard\n",
            },
        },
    ],
    "trail_maintenance": [
        {
            "turns": [
                ("A", "How far past the cedar bridge did the drainage crew clear?", "question", 450),
                ("B", "To the second switchback marker, roughly six hundred meters uphill.", "casual", 280),
                ("A", "Alright, the afternoon team can carry gravel buckets from there.", "confirmation", 640),
            ],
            "attachment": {
                "kind": "plain_text",
                "title": "West ridge trail note",
                "body": "Cleared culverts up to switchback marker two. Gravel drop requested before noon.",
            },
        },
    ],
    "library_bookclub": [
        {
            "turns": [
                ("A", "Did we move Tuesday evening's reading circle to room three B?", "question", 410),
                ("B", "Yes, room three B has the larger table and extra folding chairs.", "casual", 250),
                ("A", "Perfect, I will post a reminder slip at the front return desk.", "confirmation", 650),
            ],
            "attachment": {
                "kind": "csv",
                "title": "Reading circle room update",
                "body": "day,room,seats\nTuesday,3B,14\nThursday,2A,10\n",
            },
        },
    ],
}


def _scan_forbidden_keys(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in _FORBIDDEN_EPISODE_KEYS:
                return kl
            nested = _scan_forbidden_keys(v)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _scan_forbidden_keys(item)
            if nested is not None:
                return nested
    return None


def build_structured_episode_request(
    scenario: str,
    prompt: str,
    *,
    model: str = "local-model",
    temperature: float = 0.6,
    max_tokens: int = 1200,
) -> dict[str, Any]:
    """Build an OpenAI-compatible LM Studio structured-output JSON request payload."""
    if not scenario or not scenario.strip():
        raise ValueError("scenario must be non-empty")
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    return {
        "model": str(model),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Write original fictional application content. Use the given schema only. "
                    "Use no real names, addresses, callsigns, station IDs, URLs or RF settings. "
                    "Do not generate executable instructions. Return only a JSON object."
                ),
            },
            {"role": "user", "content": f"Scenario: {scenario.strip()}. {prompt.strip()}"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": CONTENT_EPISODE_V1_SCHEMA,
        },
    }


def validate_episode_payload(payload: dict[str, Any], *, episode_id: str = "ep_v1") -> ContentEpisode:
    """Strictly validate a structured episode dict and reject any embedded RF fields."""
    if not isinstance(payload, dict):
        raise TypeError("Episode payload must be a dict")
    forbidden = _scan_forbidden_keys(payload)
    if forbidden is not None:
        raise ValueError(f"RF parameter {forbidden!r} is forbidden anywhere inside a content episode")

    allowed_top = {"scenario", "turns", "attachment"}
    extra_top = set(payload.keys()) - allowed_top
    if extra_top:
        raise ValueError(f"Unexpected top-level episode fields: {sorted(extra_top)}")
    missing_top = allowed_top - set(payload.keys())
    if missing_top:
        raise ValueError(f"Missing required episode fields: {sorted(missing_top)}")

    raw_turns = payload["turns"]
    min_turns, max_turns = 1, 12
    if not isinstance(raw_turns, list) or not (min_turns <= len(raw_turns) <= max_turns):
        raise ValueError(f"turns must be a list of {min_turns}..{max_turns} turns")

    min_pause_ms, max_pause_ms = 50, 5000
    for idx, turn in enumerate(raw_turns):
        if not isinstance(turn, dict):
            raise TypeError(f"turn[{idx}] must be a dict")
        if set(turn.keys()) != {"speaker", "text", "delivery", "pause_after_ms"}:
            raise ValueError(f"turn[{idx}] has invalid fields: {sorted(turn.keys())}")
        if not str(turn["text"]).strip():
            raise ValueError(f"turn[{idx}].text cannot be empty")
        pause = int(turn["pause_after_ms"])
        if not (min_pause_ms <= pause <= max_pause_ms):
            raise ValueError(f"turn[{idx}].pause_after_ms={pause} outside [{min_pause_ms}, {max_pause_ms}]")

    att = payload["attachment"]
    if not isinstance(att, dict) or set(att.keys()) != {"kind", "title", "body"}:
        raise ValueError("attachment must contain exactly {'kind', 'title', 'body'}")
    if att["kind"] not in _VALID_ATTACHMENT_KINDS:
        raise ValueError(f"attachment.kind must be one of {sorted(_VALID_ATTACHMENT_KINDS)}")
    if not str(att["title"]).strip() or len(str(att["body"])) < 4:  # noqa: PLR2004
        raise ValueError("attachment title and body must be non-empty")

    return ContentEpisode.from_dict(payload, episode_id=episode_id)


class SeededTemplateEpisodeGenerator:
    """Deterministic offline generator producing application-only :class:`ContentEpisode` records."""

    def __init__(self, scenarios: tuple[str, ...] | None = None) -> None:
        self.scenarios = scenarios if scenarios is not None else tuple(sorted(_TEMPLATE_SCENARIOS))

    def generate(self, scenario: str | None = None, *, seed: int = 0) -> ContentEpisode:
        """Generate a validated deterministic :class:`ContentEpisode` from ``seed``."""
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        sc_name = self.scenarios[int(rng.integers(0, len(self.scenarios)))] if scenario is None else str(scenario).strip()
        if sc_name not in _TEMPLATE_SCENARIOS:
            available = sorted(_TEMPLATE_SCENARIOS)
            raise ValueError(f"Unknown template scenario {sc_name!r}; expected one of {available}")

        variants = _TEMPLATE_SCENARIOS[sc_name]
        chosen = variants[int(rng.integers(0, len(variants)))]
        turns = [
            {
                "speaker": spk,
                "text": txt,
                "delivery": dlv,
                "pause_after_ms": int(np.clip(pause_ms + int(rng.integers(-40, 41)), 50, 5000)),
            }
            for spk, txt, dlv, pause_ms in chosen["turns"]
        ]
        payload = {
            "scenario": sc_name,
            "turns": turns,
            "attachment": dict(chosen["attachment"]),
        }
        return validate_episode_payload(payload, episode_id=f"{sc_name}_{seed}")


class LocalLLMEpisodeAdapter:
    """Loopback OpenAI-compatible / LM Studio structured-output adapter with strict offline gates."""

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:1234/v1/chat/completions",
        *,
        model: str = "local-model",
        timeout_s: float = 10.0,
        allow_remote: bool = False,
    ) -> None:
        parsed = urllib.parse.urlparse(endpoint_url)
        host = (parsed.hostname or "").lower()
        if not allow_remote and host not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"Refusing non-loopback endpoint {endpoint_url!r}; pass allow_remote=True to override intentionally"
            )
        self.endpoint_url = endpoint_url
        self.model = str(model)
        self.timeout_s = float(timeout_s)
        self._template_gen = SeededTemplateEpisodeGenerator()

    def generate(
        self,
        scenario: str,
        prompt: str,
        *,
        allow_generation: bool = True,
        fallback_to_template: bool = True,
        seed: int = 0,
    ) -> ContentEpisode:
        """Query local LLM endpoint or raise when ``allow_generation=False``."""
        if not allow_generation:
            raise RuntimeError("LLM inference is disabled (allow_generation=False); replay cached episodes only")

        req_body = build_structured_episode_request(scenario, prompt, model=self.model)
        data_bytes = json.dumps(req_body).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - scheme/host validated in __init__ (loopback default)
            self.endpoint_url,
            data=data_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
                raw_resp = json.loads(resp.read().decode("utf-8"))
            content_str = raw_resp["choices"][0]["message"]["content"]
            payload = json.loads(content_str) if isinstance(content_str, str) else dict(content_str)
            return validate_episode_payload(payload, episode_id=f"llm_{scenario}_{seed}")
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, ValueError) as exc:
            if not fallback_to_template:
                raise RuntimeError(f"Local LLM episode generation failed: {exc}") from exc
            sc_use = scenario if scenario in _TEMPLATE_SCENARIOS else "community_garden"
            return self._template_gen.generate(sc_use, seed=seed)


@dataclass(frozen=True)
class TurnTiming:
    """Measured rendered PCM frame boundaries (plus trailing silence) for one episode turn."""

    speaker: str
    start_frame: int
    speech_frames: int
    pause_frames: int

    @property
    def total_frames(self) -> int:
        """Total frames occupied by speech + trailing silence pause."""
        return self.speech_frames + self.pause_frames


@dataclass(frozen=True)
class EpisodeAudioArtifact:
    """Digest-verified offline audio artifact derived from one :class:`ContentEpisode`."""

    episode_digest: str
    wav_path: Path
    sample_rate_hz: int
    channels: int
    total_frames: int
    duration_s: float
    turn_timings: tuple[TurnTiming, ...]
    backend: str
    wav_sha256: str


def _render_say_wav(text: str, out_wav: Path, *, voice: str, sample_rate_hz: int) -> None:
    cmd = [
        "say",
        "-v",
        voice,
        "-o",
        str(out_wav),
        f"--data-format=LEI16@{sample_rate_hz}",
        "--file-format=WAVE",
        text,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if res.returncode != 0:
        fallback_cmd = [
            "say",
            "-o",
            str(out_wav),
            f"--data-format=LEI16@{sample_rate_hz}",
            "--file-format=WAVE",
            text,
        ]
        subprocess.run(fallback_cmd, capture_output=True, text=True, check=True)  # noqa: S603


class EpisodeAudioCache:
    """Digest-keyed offline cache mapping :class:`ContentEpisode` to measured WAV + metadata."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_dir(self, episode_digest: str) -> Path:
        return self.cache_dir / episode_digest[:24]

    def has_cached(self, episode: ContentEpisode) -> bool:
        """Return True when both cached WAV and metadata sidecar exist for ``episode``."""
        d = self._entry_dir(episode.digest)
        return (d / "audio.wav").is_file() and (d / "artifact.json").is_file()

    def load_cached(self, episode: ContentEpisode) -> EpisodeAudioArtifact:
        """Load and checksum-verify a cached :class:`EpisodeAudioArtifact` without rendering."""
        d = self._entry_dir(episode.digest)
        wav_path = d / "audio.wav"
        meta_path = d / "artifact.json"
        if not wav_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Episode digest {episode.digest[:12]} not found in cache {self.cache_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = compute_file_sha256(wav_path)
        if actual_sha != meta["wav_sha256"]:
            raise ValueError(f"Cached audio SHA-256 mismatch for {wav_path}")
        timings = tuple(
            TurnTiming(
                speaker=str(t["speaker"]),
                start_frame=int(t["start_frame"]),
                speech_frames=int(t["speech_frames"]),
                pause_frames=int(t["pause_frames"]),
            )
            for t in meta["turn_timings"]
        )
        return EpisodeAudioArtifact(
            episode_digest=str(meta["episode_digest"]),
            wav_path=wav_path,
            sample_rate_hz=int(meta["sample_rate_hz"]),
            channels=int(meta["channels"]),
            total_frames=int(meta["total_frames"]),
            duration_s=float(meta["duration_s"]),
            turn_timings=timings,
            backend=str(meta["backend"]),
            wav_sha256=actual_sha,
        )

    def get_or_render(
        self,
        episode: ContentEpisode,
        *,
        allow_generation: bool = True,
        backend: AudioBackend = "auto",
        sample_rate_hz: int = 48_000,
        channels: int = 2,
    ) -> EpisodeAudioArtifact:
        """Return cached audio artifact or synthesize once when ``allow_generation=True``."""
        if channels not in {1, 2}:
            raise ValueError("channels must be 1 or 2")
        if self.has_cached(episode):
            return self.load_cached(episode)
        if not allow_generation:
            raise FileNotFoundError(
                f"Cached audio missing for episode {episode.digest[:12]} and allow_generation=False"
            )

        say_bin = shutil.which("say")
        resolved_backend: Literal["macos_say", "formant"]
        if backend == "auto":
            resolved_backend = "macos_say" if say_bin is not None else "formant"
        elif backend == "macos_say":
            if say_bin is None:
                raise RuntimeError("Requested backend='macos_say' but 'say' executable is unavailable")
            resolved_backend = "macos_say"
        elif backend == "formant":
            resolved_backend = "formant"
        else:
            raise ValueError(f"Unsupported backend {backend!r}")

        entry_dir = self._entry_dir(episode.digest)
        entry_dir.mkdir(parents=True, exist_ok=True)
        wav_path = entry_dir / "audio.wav"
        meta_path = entry_dir / "artifact.json"
        ep_path = entry_dir / "episode.json"

        chunks: list[np.ndarray] = []
        timings: list[TurnTiming] = []
        cursor = 0
        speaker_voices = {"A": "Samantha", "B": "Daniel"}
        speaker_f0 = {"A": 195.0, "B": 118.0}
        speaker_pan = {"A": (0.85, 0.45), "B": (0.45, 0.85)}

        with tempfile.TemporaryDirectory(prefix="torchsig_ep_tts_") as tmp:
            tmp_dir = Path(tmp)
            for idx, turn in enumerate(episode.turns):
                if resolved_backend == "macos_say":
                    turn_wav = tmp_dir / f"turn_{idx}.wav"
                    _render_say_wav(
                        turn.text,
                        turn_wav,
                        voice=speaker_voices.get(turn.speaker, "Samantha"),
                        sample_rate_hz=sample_rate_hz,
                    )
                    mono, _sr = sf.read(turn_wav, dtype="float32", always_2d=False)
                    if mono.ndim > 1:
                        mono = np.mean(mono, axis=1).astype(np.float32)
                else:
                    est_s = max(0.35, len(turn.text.split()) * 0.28)
                    src = FormantSpeechProgramSource(
                        sample_rate_hz=sample_rate_hz,
                        duration_s=est_s,
                        speaker_seed=int.from_bytes(hashlib.blake2b(f"{episode.digest}:{idx}".encode(), digest_size=4).digest(), "little"),
                        f0_hz=speaker_f0.get(turn.speaker, 145.0),
                        channels=1,
                        pause_probability=0.08,
                        amplitude=0.75,
                    )
                    mono = src.read_frames(0, src.total_frames)[:, 0]

                if channels == 1:
                    speech_pcm = mono[:, None].astype(np.float32)
                else:
                    g_l, g_r = speaker_pan.get(turn.speaker, (0.7, 0.7))
                    speech_pcm = np.column_stack([mono * g_l, mono * g_r]).astype(np.float32)

                speech_frames = int(speech_pcm.shape[0])
                pause_frames = round(turn.pause_after_ms * float(sample_rate_hz) / 1000.0)
                pause_pcm = np.zeros((pause_frames, channels), dtype=np.float32)

                chunks.append(speech_pcm)
                if pause_frames > 0:
                    chunks.append(pause_pcm)
                timings.append(
                    TurnTiming(
                        speaker=turn.speaker,
                        start_frame=cursor,
                        speech_frames=speech_frames,
                        pause_frames=pause_frames,
                    )
                )
                cursor += speech_frames + pause_frames

        full_pcm = np.vstack(chunks).astype(np.float32)
        peak = float(np.max(np.abs(full_pcm))) if full_pcm.size else 0.0
        max_target = 0.92
        if peak > 0.0:
            full_pcm = (full_pcm * (max_target / peak)).astype(np.float32)

        sf.write(wav_path, full_pcm, sample_rate_hz, subtype="PCM_16")
        wav_sha = compute_file_sha256(wav_path)
        total_frames = int(full_pcm.shape[0])
        duration_s = float(total_frames) / float(sample_rate_hz)

        ep_record = {
            "episode_id": episode.episode_id,
            "episode_digest": episode.digest,
            "scenario": episode.scenario,
            "turns": [asdict(t) for t in episode.turns],
            "attachment": episode.attachment,
        }
        ep_path.write_text(json.dumps(ep_record, indent=2) + "\n", encoding="utf-8")

        meta_record = {
            "episode_digest": episode.digest,
            "sample_rate_hz": sample_rate_hz,
            "channels": channels,
            "total_frames": total_frames,
            "duration_s": duration_s,
            "turn_timings": [asdict(t) for t in timings],
            "backend": resolved_backend,
            "wav_sha256": wav_sha,
        }
        meta_path.write_text(json.dumps(meta_record, indent=2) + "\n", encoding="utf-8")

        return EpisodeAudioArtifact(
            episode_digest=episode.digest,
            wav_path=wav_path,
            sample_rate_hz=sample_rate_hz,
            channels=channels,
            total_frames=total_frames,
            duration_s=duration_s,
            turn_timings=tuple(timings),
            backend=resolved_backend,
            wav_sha256=wav_sha,
        )

    @staticmethod
    def to_audio_source(artifact: EpisodeAudioArtifact, *, end_policy: Literal["silence", "error", "loop"] = "silence", gain: float = 1.0) -> StreamingAudioSource:
        """Open a dynamics-preserving :class:`StreamingAudioSource` over a cached episode WAV."""
        return StreamingAudioSource(artifact.wav_path, end_policy=end_policy, gain=gain)

    @staticmethod
    def to_payload_source(episode: ContentEpisode) -> BytePayloadSource:
        """Convert an episode's application attachment into a :class:`BytePayloadSource`."""
        body = str(episode.attachment["body"]).encode("utf-8")
        return BytePayloadSource(body, content_id=f"{episode.episode_id}_attachment")
