"""Qualified corpus manifests with provenance, calibration metadata, and checksum validation."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

__all__ = [
    "CORPUS_MANIFEST_SCHEMA_VERSION",
    "CalibrationMeta",
    "CaptureProvenance",
    "CorpusAssetEntry",
    "CorpusManifest",
    "EvidenceLevel",
    "compute_file_sha256",
]

CORPUS_MANIFEST_SCHEMA_VERSION = 1

EvidenceLevel = Literal[
    "measured",
    "independently_decoded",
    "reference_vector_checked",
    "approximate",
    "unknown",
]
SplitName = Literal["train", "validation", "test"]

_VALID_EVIDENCE = {
    "measured",
    "independently_decoded",
    "reference_vector_checked",
    "approximate",
    "unknown",
}
_VALID_SPLITS = {"train", "validation", "test"}


def compute_file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into memory."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True)
class CaptureProvenance:
    """Origin and distribution metadata for a recorded or generated corpus asset."""

    source_name: str
    source_url: str = ""
    license: str = "unknown"
    attribution: str = ""
    redistributable: bool = False

    def __post_init__(self) -> None:
        """Validate provenance fields."""
        if not self.source_name or not isinstance(self.source_name, str):
            raise ValueError("source_name must be a non-empty string")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaptureProvenance:
        """Construct from a serialized mapping."""
        return cls(
            source_name=str(data["source_name"]),
            source_url=str(data.get("source_url", "")),
            license=str(data.get("license", "unknown")),
            attribution=str(data.get("attribution", "")),
            redistributable=bool(data.get("redistributable", False)),
        )


@dataclass(frozen=True)
class CalibrationMeta:
    """Physical measurement and digitization metadata for a qualified RF capture or audio asset."""

    power_plane: str = "unknown"
    sample_format: str = "unknown"
    sample_rate_hz: float | None = None
    center_freq_hz: float | None = None
    gain_state: str = "unknown"
    calibration_uncertainty_db: float | None = None

    def __post_init__(self) -> None:
        """Validate calibration sample rate."""
        if self.sample_rate_hz is not None and self.sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationMeta:
        """Construct from a serialized mapping."""
        sr = data.get("sample_rate_hz")
        fc = data.get("center_freq_hz")
        unc = data.get("calibration_uncertainty_db")
        return cls(
            power_plane=str(data.get("power_plane", "unknown")),
            sample_format=str(data.get("sample_format", "unknown")),
            sample_rate_hz=None if sr is None else float(sr),
            center_freq_hz=None if fc is None else float(fc),
            gain_state=str(data.get("gain_state", "unknown")),
            calibration_uncertainty_db=None if unc is None else float(unc),
        )


@dataclass(frozen=True)
class CorpusAssetEntry:
    """Single qualified recording, capture, or media fixture in a corpus manifest."""

    asset_id: str
    path: str
    sha256: str
    split: SplitName
    parent_capture_id: str | None = None
    episode_id: str | None = None
    device_id: str | None = None
    receiver_id: str | None = None
    speaker_id: str | None = None
    site_id: str | None = None
    day_id: str | None = None
    provenance: CaptureProvenance = field(default_factory=lambda: CaptureProvenance(source_name="local"))
    calibration: CalibrationMeta = field(default_factory=CalibrationMeta)
    evidence_level: EvidenceLevel = "unknown"
    notes: str = ""

    def __post_init__(self) -> None:
        """Validate asset identifier, checksum digest, split, and evidence level."""
        if not self.asset_id or not self.asset_id.strip():
            raise ValueError("asset_id must be a non-empty string")
        if not self.path or not self.path.strip():
            raise ValueError("path must be a non-empty string")
        if not self.sha256 or len(self.sha256) != 64:  # noqa: PLR2004
            raise ValueError(f"sha256 must be a 64-char hex digest, got {self.sha256!r}")
        if self.split not in _VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)}, got {self.split!r}")
        if self.evidence_level not in _VALID_EVIDENCE:
            raise ValueError(f"evidence_level must be one of {sorted(_VALID_EVIDENCE)}, got {self.evidence_level!r}")

    def resolve_path(self, base_dir: str | Path | None = None) -> Path:
        """Resolve asset path, treating relative paths as relative to ``base_dir``."""
        p = Path(self.path)
        if p.is_absolute() or base_dir is None:
            return p
        return Path(base_dir) / p

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry to a JSON/YAML-safe dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorpusAssetEntry:
        """Parse an entry from a mapping."""
        return cls(
            asset_id=str(data["asset_id"]),
            path=str(data["path"]),
            sha256=str(data["sha256"]),
            split=data["split"],
            parent_capture_id=data.get("parent_capture_id"),
            episode_id=data.get("episode_id"),
            device_id=data.get("device_id"),
            receiver_id=data.get("receiver_id"),
            speaker_id=data.get("speaker_id"),
            site_id=data.get("site_id"),
            day_id=data.get("day_id"),
            provenance=CaptureProvenance.from_dict(data.get("provenance", {"source_name": "local"})),
            calibration=CalibrationMeta.from_dict(data.get("calibration", {})),
            evidence_level=data.get("evidence_level", "unknown"),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class CorpusManifest:
    """Versioned collection of qualified assets and pending external candidates."""

    collection_id: str
    assets: tuple[CorpusAssetEntry, ...]
    schema_version: int = CORPUS_MANIFEST_SCHEMA_VERSION
    pending_qualification: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Validate corpus manifest schema version and unique asset IDs."""
        if self.schema_version != CORPUS_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported corpus manifest schema_version {self.schema_version}")
        if not self.collection_id or not self.collection_id.strip():
            raise ValueError("collection_id must be a non-empty string")
        asset_ids = [a.asset_id for a in self.assets]
        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError("CorpusManifest asset_ids must be unique")

    def verify_checksums(self, *, base_dir: str | Path | None = None) -> dict[str, bool]:
        """Verify SHA-256 digests on disk for every asset entry."""
        results: dict[str, bool] = {}
        for asset in self.assets:
            resolved = asset.resolve_path(base_dir)
            if not resolved.is_file():
                raise FileNotFoundError(f"Corpus asset {asset.asset_id!r} missing at {resolved}")
            actual = compute_file_sha256(resolved)
            if actual != asset.sha256:
                raise ValueError(f"Checksum mismatch for {asset.asset_id!r}: expected {asset.sha256}, got {actual}")
            results[asset.asset_id] = True
        return results

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a YAML/JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "collection_id": self.collection_id,
            "assets": [a.to_dict() for a in self.assets],
            "pending_qualification": list(self.pending_qualification),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorpusManifest:
        """Deserialize and validate a manifest mapping."""
        return cls(
            schema_version=int(data.get("schema_version", CORPUS_MANIFEST_SCHEMA_VERSION)),
            collection_id=str(data["collection_id"]),
            assets=tuple(CorpusAssetEntry.from_dict(item) for item in data.get("assets", [])),
            pending_qualification=tuple(dict(item) for item in data.get("pending_qualification", [])),
        )

    def save(self, path: str | Path) -> None:
        """Write manifest as deterministic YAML."""
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CorpusManifest:
        """Load and validate a manifest from YAML."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"Expected mapping in corpus manifest {path}")
        return cls.from_dict(raw)
