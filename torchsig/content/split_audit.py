"""Split-leakage auditing for corpus manifests and dataset split collections."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.content.corpus_manifest import CorpusManifest
    from torchsig.datasets.split_manifest import DatasetSplitManifest

__all__ = [
    "DEFAULT_GROUP_FIELDS",
    "SplitAuditReport",
    "SplitLeakageError",
    "SplitViolation",
    "assert_no_split_leakage",
    "audit_corpus_splits",
    "audit_split_manifest_and_corpus",
]

DEFAULT_GROUP_FIELDS: tuple[str, ...] = (
    "parent_capture_id",
    "episode_id",
    "device_id",
    "receiver_id",
    "speaker_id",
    "sha256",
)


class SplitLeakageError(ValueError):
    """Raised when a corpus or dataset split shares protected group identifiers across splits."""


@dataclass(frozen=True)
class SplitViolation:
    """Single cross-split group collision discovered by the auditor."""

    field_name: str
    value: str
    splits: tuple[str, ...]
    asset_ids: tuple[str, ...]


@dataclass(frozen=True)
class SplitAuditReport:
    """Result of auditing split isolation across a corpus manifest."""

    collection_id: str
    passed: bool
    split_counts: dict[str, int]
    checked_fields: tuple[str, ...]
    violations: tuple[SplitViolation, ...]


def audit_corpus_splits(
    manifest: CorpusManifest,
    group_fields: Sequence[str] = DEFAULT_GROUP_FIELDS,
) -> SplitAuditReport:
    """Verify zero cross-split intersection on non-null group identifiers and checksums."""
    split_counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    index: dict[str, dict[str, list[tuple[str, str]]]] = {field: defaultdict(list) for field in group_fields}

    for asset in manifest.assets:
        split_counts[asset.split] = split_counts.get(asset.split, 0) + 1
        for field in group_fields:
            raw_val = getattr(asset, field)
            if raw_val is not None and str(raw_val).strip():
                index[field][str(raw_val)].append((asset.split, asset.asset_id))

    violations: list[SplitViolation] = []
    for field in group_fields:
        for val, entries in sorted(index[field].items()):
            splits = tuple(sorted({s for s, _ in entries}))
            if len(splits) > 1:
                asset_ids = tuple(sorted({aid for _, aid in entries}))
                violations.append(
                    SplitViolation(
                        field_name=field,
                        value=val,
                        splits=splits,
                        asset_ids=asset_ids,
                    )
                )

    return SplitAuditReport(
        collection_id=manifest.collection_id,
        passed=len(violations) == 0,
        split_counts=split_counts,
        checked_fields=tuple(group_fields),
        violations=tuple(violations),
    )


def assert_no_split_leakage(
    manifest: CorpusManifest,
    group_fields: Sequence[str] = DEFAULT_GROUP_FIELDS,
) -> SplitAuditReport:
    """Audit ``manifest`` and raise :class:`SplitLeakageError` on any violation."""
    report = audit_corpus_splits(manifest, group_fields=group_fields)
    if not report.passed:
        summary = "; ".join(f"{v.field_name}={v.value!r} in splits={v.splits} (assets={v.asset_ids})" for v in report.violations)
        raise SplitLeakageError(f"Split leakage detected in corpus {manifest.collection_id!r}: {summary}")
    return report


def audit_split_manifest_and_corpus(
    split_manifest: DatasetSplitManifest,
    corpus_manifest: CorpusManifest,
    *,
    group_fields: Sequence[str] = DEFAULT_GROUP_FIELDS,
) -> dict[str, Any]:
    """Cross-check a logical dataset split manifest alongside a corpus qualification manifest."""
    report = assert_no_split_leakage(corpus_manifest, group_fields=group_fields)
    return {
        "split_collection_id": split_manifest.collection_id,
        "corpus_collection_id": corpus_manifest.collection_id,
        "layout": split_manifest.layout,
        "audit_passed": report.passed,
        "split_counts": report.split_counts,
    }
