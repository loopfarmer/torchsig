"""CLI entry point for validating, compiling, rendering, inspecting, and verifying TorchSig sessions and corpus manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from torchsig.content.corpus_manifest import CorpusManifest
from torchsig.content.sources import SyntheticStereoProgramSource
from torchsig.content.split_audit import assert_no_split_leakage, audit_corpus_splits
from torchsig.datasets.sessions import SessionMaterializationItem, SessionMaterializer
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.schemas import SessionConfig
from torchsig.utils.file_handlers.sigmf import SigMFStreamWriter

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

    p_comp = sub.add_parser("compile", help="Compile a session config into a validated execution plan JSON.")
    p_comp.add_argument("path", type=Path, help="Path to SessionConfig YAML/JSON file.")
    p_comp.add_argument("--output", required=True, type=Path, help="Destination JSON plan path.")
    p_comp.add_argument("--window-samples", type=int, default=48000, help="Window length in receiver samples.")
    p_comp.add_argument("--stride-samples", type=int, default=None, help="Window stride in receiver samples.")

    p_ren = sub.add_parser("render", help="Render a session config to SigMF or StructuredHDF5+SQLite shards.")
    p_ren.add_argument("path", type=Path, help="Path to SessionConfig YAML/JSON file.")
    p_ren.add_argument("--output", required=True, type=Path, help="Output file stem (sigmf) or directory (structured).")
    p_ren.add_argument("--format", choices=("sigmf", "structured"), default="structured")
    p_ren.add_argument("--rx-id", default=None, help="Target receiver ID (defaults to first receiver).")
    p_ren.add_argument("--window-samples", type=int, default=48000)
    p_ren.add_argument("--stride-samples", type=int, default=None)
    p_ren.add_argument("--truth-level", choices=("summary", "events", "full"), default="events")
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


def _build_default_emitter(em_spec: Any, duration_s: float) -> Any:
    if em_spec.profile.startswith("fm.broadcast"):
        audio = SyntheticStereoProgramSource(sample_rate_hz=48_000, duration_s=max(0.5, duration_s))
        fm_cfg = FMRDSConfig(
            emitter_id=em_spec.emitter_id,
            center_freq_hz=em_spec.center_freq_hz,
            native_sample_rate_hz=em_spec.native_sample_rate_hz,
        )
        return FMRDSStereoEmitter(fm_cfg, audio)
    if em_spec.profile.startswith("am.broadcast"):
        from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter  # noqa: PLC0415

        mode = em_spec.profile.split(".")[-1]
        if mode not in {"dsb", "dsb-sc", "usb", "lsb"}:
            mode = "dsb"
        audio = SyntheticStereoProgramSource(sample_rate_hz=round(em_spec.native_sample_rate_hz), duration_s=max(0.5, duration_s), channels=1)
        am_cfg = AMBroadcastConfig(
            emitter_id=em_spec.emitter_id,
            mode=mode,  # type: ignore[arg-type]
            center_freq_hz=em_spec.center_freq_hz,
            native_sample_rate_hz=em_spec.native_sample_rate_hz,
        )
        return AMBroadcastEmitter(am_cfg, audio)
    raise ValueError(f"Unsupported CLI emitter profile {em_spec.profile!r}; use Python SessionRenderer for custom emitters")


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

    if args.command == "compile":
        cfg = SessionConfig.from_dict(data)
        stride = args.window_samples if args.stride_samples is None else int(args.stride_samples)
        rx_plans = []
        for rx in cfg.receivers:
            total_samps = round(cfg.duration_s * rx.sample_rate_hz)
            n_win = max(0, (total_samps - args.window_samples) // stride + 1) if total_samps >= args.window_samples else 0
            rx_plans.append(
                {
                    "receiver_id": rx.receiver_id,
                    "sample_rate_hz": rx.sample_rate_hz,
                    "total_samples": total_samps,
                    "num_windows": n_win,
                    "raw_iq_bytes": total_samps * 8,
                }
            )
        plan = {"schema": cfg.schema_version, "session_id": cfg.session_id, "duration_s": cfg.duration_s, "receivers": rx_plans}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0

    if args.command == "render":
        cfg = SessionConfig.from_dict(data)
        rx_id = args.rx_id or cfg.receivers[0].receiver_id
        rx_spec = next(r for r in cfg.receivers if r.receiver_id == rx_id)
        emitters = {e.emitter_id: _build_default_emitter(e, cfg.duration_s) for e in cfg.emitters}
        ledger = EffectLedger()
        ledger.claim(EffectKind.CARRIER_PHASE, owner="session_cli", stage="session")
        renderer = SessionRenderer(cfg, emitters, ledger=ledger)
        total_samples = round(cfg.duration_s * rx_spec.sample_rate_hz)

        if args.format == "sigmf":
            with SigMFStreamWriter(args.output, sample_rate_hz=rx_spec.sample_rate_hz, center_freq_hz=rx_spec.center_freq_hz) as w:
                for blk in renderer.render_chunks(rx_id, total_samples, max(args.window_samples, cfg.checkpoint_interval_samples)):
                    w.write_chunk(blk.post_rx_iq)
            print(json.dumps({"status": "ok", "format": "sigmf", "samples": total_samples, "output": str(args.output)}))
        else:
            mat = SessionMaterializer(
                window_samples=args.window_samples,
                stride_samples=args.stride_samples,
                truth_level=args.truth_level,
                max_stems=len(cfg.emitters),
                collection_id=cfg.session_id,
            )
            res = mat.materialize(args.output, [SessionMaterializationItem(renderer=renderer, rx_id=rx_id, total_samples=total_samples, split="train")])
            print(json.dumps({"status": "ok", "format": "structured", **res}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
