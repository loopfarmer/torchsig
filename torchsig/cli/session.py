"""CLI entry point for validating, inspecting, and verifying TorchSig sessions and corpus manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from torchsig.content.corpus_manifest import CorpusManifest
from torchsig.content.split_audit import assert_no_split_leakage, audit_corpus_splits
from torchsig.sessions.schemas import SessionConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the ``torchsig-session`` argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a session config or corpus manifest YAML/JSON file.")
    p_val.add_argument("path", type=Path, help="Path to config or manifest file.")
    p_val.add_argument("--kind", choices=("auto", "session", "corpus"), default="auto")
    p_val.add_argument("--check-files", action="store_true", help="Verify asset checksums when validating a corpus manifest.")

    p_insp = sub.add_parser("inspect", help="Print structured summary of a session config or corpus manifest.")
    p_insp.add_argument("path", type=Path, help="Path to config or manifest file.")

    p_ver = sub.add_parser("verify", help="Verify split isolation and optional external decoder availability.")
    p_ver.add_argument("path", type=Path, help="Path to corpus manifest YAML/JSON file.")
    p_ver.add_argument("--check-files", action="store_true", help="Verify SHA-256 digests on disk.")
    return parser


def _load_mapping(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping at root of {path}")
    return data


def _infer_kind(data: dict) -> str:
    if "assets" in data and "collection_id" in data:
        return "corpus"
    if "emitters" in data or str(data.get("schema", "")).startswith("torchsig.session"):
        return "session"
    raise ValueError("Unable to infer file kind; specify --kind session or --kind corpus")


def main(argv: Sequence[str] | None = None) -> int:
    """Execute ``torchsig-session`` CLI subcommand."""
    args = build_parser().parse_args(argv)
    data = _load_mapping(args.path)

    if args.command == "validate":
        kind = _infer_kind(data) if args.kind == "auto" else args.kind
        if kind == "corpus":
            manifest = CorpusManifest.from_dict(data)
            report = assert_no_split_leakage(manifest)
            if args.check_files:
                manifest.verify_checksums()
            print(json.dumps({"status": "ok", "kind": "corpus", "collection_id": manifest.collection_id, "assets": len(manifest.assets), "audit_passed": report.passed}))
        else:
            cfg = SessionConfig.from_dict(data)
            print(json.dumps({"status": "ok", "kind": "session", "session_id": cfg.session_id, "schema": cfg.schema_version, "emitters": len(cfg.emitters), "receivers": len(cfg.receivers)}))
        return 0

    if args.command == "inspect":
        kind = _infer_kind(data)
        if kind == "corpus":
            manifest = CorpusManifest.from_dict(data)
            report = audit_corpus_splits(manifest)
            print(json.dumps({"kind": "corpus", "collection_id": manifest.collection_id, "num_assets": len(manifest.assets), "splits": report.split_counts, "audit_passed": report.passed}, indent=2))
        else:
            cfg = SessionConfig.from_dict(data)
            print(json.dumps(cfg.to_dict(), indent=2))
        return 0

    if args.command == "verify":
        manifest = CorpusManifest.from_dict(data)
        report = assert_no_split_leakage(manifest)
        checksums = manifest.verify_checksums() if args.check_files else {}
        print(json.dumps({"status": "ok", "collection_id": manifest.collection_id, "split_counts": report.split_counts, "checksums_verified": len(checksums)}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
