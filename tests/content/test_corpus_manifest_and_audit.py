"""Tests for corpus qualification manifests and split-leakage auditing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from torchsig.content.corpus_manifest import (
    CalibrationMeta,
    CaptureProvenance,
    CorpusAssetEntry,
    CorpusManifest,
    compute_file_sha256,
)
from torchsig.content.split_audit import SplitLeakageError, assert_no_split_leakage, audit_corpus_splits


def _entry(
    asset_id: str,
    split: str,
    *,
    sha256: str,
    parent_capture_id: str | None = None,
    receiver_id: str | None = None,
    episode_id: str | None = None,
    path: str = "dummy.bin",
) -> CorpusAssetEntry:
    return CorpusAssetEntry(
        asset_id=asset_id,
        path=path,
        sha256=sha256,
        split=split,  # type: ignore[arg-type]
        parent_capture_id=parent_capture_id,
        receiver_id=receiver_id,
        episode_id=episode_id,
        provenance=CaptureProvenance(source_name="unit_test", license="MIT", redistributable=True),
        calibration=CalibrationMeta(power_plane="adc_dbfs", sample_format="ci16_le", sample_rate_hz=1e6),
        evidence_level="measured",
    )


def test_corpus_manifest_yaml_round_trip_and_checksum(tmp_path: Path) -> None:
    asset_file = tmp_path / "capture.bin"
    asset_file.write_bytes(b"torchsig-rf-sample-bytes")
    digest = compute_file_sha256(asset_file)

    manifest = CorpusManifest(
        collection_id="test_corpus",
        assets=(_entry("a0", "train", sha256=digest, parent_capture_id="cap0", path=asset_file.name),),
    )
    out_yaml = tmp_path / "corpus.yaml"
    manifest.save(out_yaml)

    reloaded = CorpusManifest.load(out_yaml)
    assert reloaded == manifest
    assert reloaded.verify_checksums(base_dir=tmp_path) == {"a0": True}

    asset_file.write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        reloaded.verify_checksums(base_dir=tmp_path)


def test_split_auditor_detects_parent_receiver_episode_and_digest_leakage() -> None:
    d0 = "0" * 64
    d1 = "1" * 64
    d2 = "2" * 64

    clean = CorpusManifest(
        collection_id="clean",
        assets=(
            _entry("a0", "train", sha256=d0, parent_capture_id="cap_a", receiver_id="rx_a", episode_id="ep_a"),
            _entry("a1", "test", sha256=d1, parent_capture_id="cap_b", receiver_id="rx_b", episode_id="ep_b"),
        ),
    )
    report = assert_no_split_leakage(clean)
    assert report.passed
    assert report.split_counts == {"train": 1, "validation": 0, "test": 1}

    leaked = CorpusManifest(
        collection_id="leaked",
        assets=(
            _entry("a0", "train", sha256=d0, parent_capture_id="cap_shared", receiver_id="rx_shared", episode_id="ep_a"),
            _entry("a1", "test", sha256=d0, parent_capture_id="cap_shared", receiver_id="rx_shared", episode_id="ep_a"),
            _entry("a2", "validation", sha256=d2, parent_capture_id="cap_c", receiver_id="rx_c", episode_id="ep_c"),
        ),
    )
    audit = audit_corpus_splits(leaked)
    assert not audit.passed
    leaked_fields = {v.field_name for v in audit.violations}
    assert {"parent_capture_id", "receiver_id", "episode_id", "sha256"} <= leaked_fields
    with pytest.raises(SplitLeakageError, match="Split leakage detected"):
        assert_no_split_leakage(leaked)
