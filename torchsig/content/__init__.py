"""Content sources, corpus qualification manifests, and split-leakage auditing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import corpus_manifest as corpus_manifest
    from . import episodes as episodes
    from . import sources as sources
    from . import split_audit as split_audit
    from .corpus_manifest import CalibrationMeta as CalibrationMeta
    from .corpus_manifest import CaptureProvenance as CaptureProvenance
    from .corpus_manifest import CorpusAssetEntry as CorpusAssetEntry
    from .corpus_manifest import CorpusManifest as CorpusManifest
    from .corpus_manifest import EvidenceLevel as EvidenceLevel
    from .episodes import CONTENT_EPISODE_V1_SCHEMA as CONTENT_EPISODE_V1_SCHEMA
    from .episodes import EpisodeAudioArtifact as EpisodeAudioArtifact
    from .episodes import EpisodeAudioCache as EpisodeAudioCache
    from .episodes import LocalLLMEpisodeAdapter as LocalLLMEpisodeAdapter
    from .episodes import SeededTemplateEpisodeGenerator as SeededTemplateEpisodeGenerator
    from .episodes import TurnTiming as TurnTiming
    from .episodes import build_structured_episode_request as build_structured_episode_request
    from .episodes import validate_episode_payload as validate_episode_payload
    from .sources import BytePayloadSource as BytePayloadSource
    from .sources import ContentEpisode as ContentEpisode
    from .sources import FormantSpeechProgramSource as FormantSpeechProgramSource
    from .sources import PlaylistAudioSource as PlaylistAudioSource
    from .sources import PlaylistSegment as PlaylistSegment
    from .sources import StreamingAudioSource as StreamingAudioSource
    from .sources import SyntheticStereoProgramSource as SyntheticStereoProgramSource
    from .split_audit import SplitAuditReport as SplitAuditReport
    from .split_audit import SplitLeakageError as SplitLeakageError
    from .split_audit import SplitViolation as SplitViolation
    from .split_audit import assert_no_split_leakage as assert_no_split_leakage
    from .split_audit import audit_corpus_splits as audit_corpus_splits

_EXPORTS = {
    "corpus_manifest": ("torchsig.content.corpus_manifest", None),
    "episodes": ("torchsig.content.episodes", None),
    "sources": ("torchsig.content.sources", None),
    "split_audit": ("torchsig.content.split_audit", None),
    "CalibrationMeta": ("torchsig.content.corpus_manifest", "CalibrationMeta"),
    "CaptureProvenance": ("torchsig.content.corpus_manifest", "CaptureProvenance"),
    "CorpusAssetEntry": ("torchsig.content.corpus_manifest", "CorpusAssetEntry"),
    "CorpusManifest": ("torchsig.content.corpus_manifest", "CorpusManifest"),
    "EvidenceLevel": ("torchsig.content.corpus_manifest", "EvidenceLevel"),
    "CONTENT_EPISODE_V1_SCHEMA": ("torchsig.content.episodes", "CONTENT_EPISODE_V1_SCHEMA"),
    "EpisodeAudioArtifact": ("torchsig.content.episodes", "EpisodeAudioArtifact"),
    "EpisodeAudioCache": ("torchsig.content.episodes", "EpisodeAudioCache"),
    "LocalLLMEpisodeAdapter": ("torchsig.content.episodes", "LocalLLMEpisodeAdapter"),
    "SeededTemplateEpisodeGenerator": ("torchsig.content.episodes", "SeededTemplateEpisodeGenerator"),
    "TurnTiming": ("torchsig.content.episodes", "TurnTiming"),
    "build_structured_episode_request": ("torchsig.content.episodes", "build_structured_episode_request"),
    "validate_episode_payload": ("torchsig.content.episodes", "validate_episode_payload"),
    "BytePayloadSource": ("torchsig.content.sources", "BytePayloadSource"),
    "ContentEpisode": ("torchsig.content.sources", "ContentEpisode"),
    "FormantSpeechProgramSource": ("torchsig.content.sources", "FormantSpeechProgramSource"),
    "PlaylistAudioSource": ("torchsig.content.sources", "PlaylistAudioSource"),
    "PlaylistSegment": ("torchsig.content.sources", "PlaylistSegment"),
    "StreamingAudioSource": ("torchsig.content.sources", "StreamingAudioSource"),
    "SyntheticStereoProgramSource": ("torchsig.content.sources", "SyntheticStereoProgramSource"),
    "SplitAuditReport": ("torchsig.content.split_audit", "SplitAuditReport"),
    "SplitLeakageError": ("torchsig.content.split_audit", "SplitLeakageError"),
    "SplitViolation": ("torchsig.content.split_audit", "SplitViolation"),
    "assert_no_split_leakage": ("torchsig.content.split_audit", "assert_no_split_leakage"),
    "audit_corpus_splits": ("torchsig.content.split_audit", "audit_corpus_splits"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load content modules and symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
