"""Session materialization into StructuredHDF5 + SQLite sidecars and PyTorch Datasets."""

from __future__ import annotations

import json
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from torch.utils.data import Dataset

from torchsig.__init__ import __version__ as _torchsig_version
from torchsig.datasets.split_manifest import (
    DatasetSplitManifest,
    ManifestProvenance,
    SplitManifestEntry,
    save_split_manifest,
)
from torchsig.datasets.structured import StructuredHDF5Dataset
from torchsig.sessions.clock import TickInterval
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.schemas import EventRecord
from torchsig.utils.file_handlers import StructuredHDF5Writer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.sessions.engine import SessionRenderer
    from torchsig.sessions.schemas import SessionCheckpoint
    from torchsig.transforms.gpu_transforms import BatchedTorchImpairments

__all__ = [
    "SessionMaterializationItem",
    "SessionMaterializer",
    "SessionSidecarIndex",
    "SessionWindowDataset",
    "TruthLevel",
    "validate_gpu_impairments_ledger",
]

TruthLevel = Literal["summary", "events", "full"]
SplitRole = Literal["train", "validation", "test"]
_VALID_TRUTH_LEVELS = {"summary", "events", "full"}
_VALID_SPLITS = {"train", "validation", "test"}


def validate_gpu_impairments_ledger(
    impairments: BatchedTorchImpairments,
    ledger: EffectLedger,
    *,
    allow_residual: bool = False,
) -> EffectLedger:
    """Enforce single-ownership between compiled session effects and ``BatchedTorchImpairments``."""
    combined = EffectLedger().merge(ledger)
    effects: list[EffectKind] = []
    if float(getattr(impairments, "p_fading", 0.0)) > 0.0:
        effects.append(EffectKind.MULTIPATH)
    if float(getattr(impairments, "p_nonlinear_amp", 0.0)) > 0.0:
        effects.append(EffectKind.RX_NONLINEARITY)
    if float(getattr(impairments, "p_phase_noise", 0.0)) > 0.0 or float(getattr(impairments, "p_freq_drift", 0.0)) > 0.0:
        effects.append(EffectKind.RX_CFO)
    if getattr(impairments, "snr_db_bounds", None) is not None:
        effects.append(EffectKind.RX_NOISE)

    for eff in effects:
        combined.claim(
            eff,
            owner="BatchedTorchImpairments",
            stage="gpu_augmentation",
            residual=allow_residual,
        )
    return combined


def _ledger_from_json(raw_json: str) -> EffectLedger:
    data = json.loads(raw_json) if raw_json else {}
    ledger = EffectLedger()
    for claims in data.values():
        for c in claims:
            ledger.claim(
                c["effect"],
                owner=c["owner"],
                stage=c["stage"],
                residual=bool(c.get("residual", False)),
                notes=str(c.get("notes", "")),
            )
    return ledger


class SessionSidecarIndex:
    """Process-safe SQLite sidecar index storing session headers, window offsets, and events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._conn_pid: int | None = None

    def _connect(self) -> sqlite3.Connection:
        pid = os.getpid()
        if self._conn is not None and self._conn_pid == pid:
            return self._conn
        if self._conn is not None:
            self._conn.close()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        self._conn = conn
        self._conn_pid = pid
        return conn

    def initialize_schema(self) -> None:
        """Create indexed SQLite tables if they do not exist."""
        conn = self._connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                rx_id TEXT NOT NULL,
                sample_rate_hz REAL NOT NULL,
                center_freq_hz REAL NOT NULL,
                power_plane TEXT NOT NULL,
                ledger_json TEXT NOT NULL,
                config_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS windows (
                window_id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                rx_id TEXT NOT NULL,
                start_sample INTEGER NOT NULL,
                num_samples INTEGER NOT NULL,
                start_tick INTEGER NOT NULL,
                stop_tick INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                class_index INTEGER NOT NULL,
                clipped_fraction REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                event_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                window_id INTEGER NOT NULL,
                event_id TEXT NOT NULL,
                emitter_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                start_tick INTEGER NOT NULL,
                stop_tick INTEGER NOT NULL,
                payload_sha256 TEXT,
                partial_left INTEGER NOT NULL,
                partial_right INTEGER NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_window ON events(window_id);
            CREATE INDEX IF NOT EXISTS idx_events_id ON events(event_id);
            """
        )
        conn.commit()

    def insert_session(
        self,
        *,
        session_id: str,
        rx_id: str,
        sample_rate_hz: float,
        center_freq_hz: float,
        power_plane: str,
        ledger: EffectLedger | None,
        config_dict: dict[str, Any],
    ) -> None:
        """Record session-level provenance, config, and effect ownership ledger."""
        conn = self._connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO sessions(session_id, rx_id, sample_rate_hz, center_freq_hz, power_plane, ledger_json, config_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                rx_id,
                float(sample_rate_hz),
                float(center_freq_hz),
                power_plane,
                json.dumps(ledger.to_dict() if ledger is not None else {}, sort_keys=True),
                json.dumps(config_dict, sort_keys=True),
            ),
        )
        conn.commit()

    def insert_window(
        self,
        *,
        window_id: int,
        session_id: str,
        rx_id: str,
        start_sample: int,
        num_samples: int,
        start_tick: int,
        stop_tick: int,
        class_name: str,
        class_index: int,
        clipped_fraction: float,
        events: Sequence[EventRecord],
    ) -> None:
        """Insert a window index row and its intersecting :class:`EventRecord` rows."""
        conn = self._connect()
        conn.execute(
            """
            INSERT INTO windows(window_id, session_id, rx_id, start_sample, num_samples, start_tick, stop_tick, class_name, class_index, clipped_fraction)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(window_id),
                session_id,
                rx_id,
                int(start_sample),
                int(num_samples),
                int(start_tick),
                int(stop_tick),
                str(class_name),
                int(class_index),
                float(clipped_fraction),
            ),
        )
        if events:
            conn.executemany(
                """
                INSERT INTO events(window_id, event_id, emitter_id, kind, start_tick, stop_tick, payload_sha256, partial_left, partial_right, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        int(window_id),
                        ev.event_id,
                        ev.emitter_id,
                        ev.kind,
                        int(ev.start_tick),
                        int(ev.stop_tick),
                        ev.payload_sha256,
                        int(ev.partial_left),
                        int(ev.partial_right),
                        json.dumps(ev.metadata, sort_keys=True),
                    )
                    for ev in events
                ],
            )
        conn.commit()

    def get_window_events(self, window_id: int) -> tuple[EventRecord, ...]:
        """Fetch all :class:`EventRecord` items indexed for ``window_id``."""
        conn = self._connect()
        rows = conn.execute(
            """
            SELECT event_id, emitter_id, kind, start_tick, stop_tick, payload_sha256, partial_left, partial_right, metadata_json
            FROM events WHERE window_id = ? ORDER BY start_tick ASC, event_id ASC
            """,
            (int(window_id),),
        ).fetchall()
        return tuple(
            EventRecord(
                event_id=str(r["event_id"]),
                emitter_id=str(r["emitter_id"]),
                kind=str(r["kind"]),
                start_tick=int(r["start_tick"]),
                stop_tick=int(r["stop_tick"]),
                payload_sha256=r["payload_sha256"],
                partial_left=bool(r["partial_left"]),
                partial_right=bool(r["partial_right"]),
                metadata=json.loads(r["metadata_json"]) if r["metadata_json"] else {},
            )
            for r in rows
        )

    def get_window_meta(self, window_id: int) -> dict[str, Any]:
        """Return window metadata row as a dictionary."""
        conn = self._connect()
        row = conn.execute("SELECT * FROM windows WHERE window_id = ?", (int(window_id),)).fetchone()
        if row is None:
            raise KeyError(f"Window {window_id} not found in sidecar {self.db_path}")
        return dict(row)

    def get_merged_ledger(self) -> EffectLedger:
        """Merge effect ownership claims across all sessions recorded in this split."""
        conn = self._connect()
        rows = conn.execute("SELECT DISTINCT ledger_json FROM sessions").fetchall()
        merged = EffectLedger()
        for row in rows:
            led = _ledger_from_json(row["ledger_json"])
            for claims in led._claims.values():  # noqa: SLF001 - merge unique owner claims cleanly
                for c in claims:
                    if not merged.has_owner(c.effect):
                        merged.claim(c.effect, owner=c.owner, stage=c.stage, residual=c.residual, notes=c.notes)
        return merged

    def close(self) -> None:
        """Close the active SQLite connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            self._conn_pid = None

    def __getstate__(self) -> dict[str, Any]:
        """Serialize SQLite path for worker unpickling."""
        return {"db_path": self.db_path}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore SQLite path and reset per-process connection."""
        self.db_path = Path(state["db_path"])
        self._conn = None
        self._conn_pid = None


@dataclass(frozen=True)
class SessionMaterializationItem:
    """Single compiled session slice scheduled for materialization."""

    renderer: SessionRenderer
    rx_id: str
    total_samples: int
    split: SplitRole = "train"
    class_name: str = "unknown"
    class_index: int = 0

    def __post_init__(self) -> None:
        """Validate item split role and sample count."""
        if self.split not in _VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)}, got {self.split!r}")
        if self.total_samples <= 0:
            raise ValueError("total_samples must be positive")


class SessionMaterializer:
    """Materialize compiled sessions into StructuredHDF5 tensors + SQLite sidecars."""

    def __init__(
        self,
        *,
        window_samples: int,
        stride_samples: int | None = None,
        truth_level: TruthLevel = "events",
        max_stems: int = 0,
        batch_size: int = 32,
        collection_id: str = "torchsig_session_collection",
    ) -> None:
        if window_samples <= 0:
            raise ValueError("window_samples must be positive")
        stride = window_samples if stride_samples is None else int(stride_samples)
        if stride <= 0:
            raise ValueError("stride_samples must be positive")
        if truth_level not in _VALID_TRUTH_LEVELS:
            raise ValueError(f"Unsupported truth_level {truth_level!r}")
        if max_stems < 0:
            raise ValueError("max_stems must be >= 0")

        self.window_samples = int(window_samples)
        self.stride_samples = stride
        self.truth_level: TruthLevel = truth_level
        self.max_stems = int(max_stems)
        self.batch_size = int(batch_size)
        self.collection_id = str(collection_id)

    def _materialize_split(
        self,
        split_dir: Path,
        items: Sequence[SessionMaterializationItem],
    ) -> int:
        split_dir.mkdir(parents=True, exist_ok=True)
        include_stems = self.truth_level == "full" and self.max_stems > 0
        global_win_id = 0
        batch_idx = 0
        batch_buf: list[dict[str, Any]] = []

        # Note: StructuredHDF5Writer.setup() recreates split_dir, so open sidecar.sqlite inside the context.
        with StructuredHDF5Writer(split_dir) as writer:
            sidecar = SessionSidecarIndex(split_dir / "sidecar.sqlite")
            sidecar.initialize_schema()
            for item in items:
                renderer = item.renderer
                cfg = renderer.config
                rx_spec = next(r for r in cfg.receivers if r.receiver_id == item.rx_id)
                chunk_len = max(self.window_samples, cfg.checkpoint_interval_samples)
                blocks = renderer.render_chunks(
                    item.rx_id,
                    item.total_samples,
                    chunk_len,
                    include_stems=include_stems,
                )
                iq_all = np.concatenate([b.post_rx_iq for b in blocks]).astype(np.complex64, copy=False)
                power_plane = blocks[0].power_plane if blocks else "antenna_port"
                sidecar.insert_session(
                    session_id=cfg.session_id,
                    rx_id=item.rx_id,
                    sample_rate_hz=rx_spec.sample_rate_hz,
                    center_freq_hz=rx_spec.center_freq_hz,
                    power_plane=power_plane,
                    ledger=renderer.ledger,
                    config_dict=cfg.to_dict(),
                )

                # Deduplicate events across contiguous chunks by event_id
                ev_map: dict[str, EventRecord] = {}
                for b in blocks:
                    for ev in b.events:
                        ev_map.setdefault(ev.event_id, ev)
                all_events = tuple(sorted(ev_map.values(), key=lambda e: (e.start_tick, e.event_id)))

                stem_keys = tuple(e.emitter_id for e in cfg.emitters)[: self.max_stems]
                stem_arrays: dict[str, np.ndarray] = {}
                if include_stems:
                    for sk in stem_keys:
                        stem_arrays[sk] = np.concatenate([b.pre_mix_stems[sk] for b in blocks]).astype(np.complex64, copy=False)

                for s0 in range(0, item.total_samples - self.window_samples + 1, self.stride_samples):
                    s1 = s0 + self.window_samples
                    win_iq = iq_all[s0:s1]
                    win_span = renderer.clock.sample_interval_to_ticks(s0, self.window_samples, rx_spec.sample_rate_hz)

                    if self.truth_level == "summary":
                        win_events: tuple[EventRecord, ...] = ()
                    else:
                        win_events = tuple(
                            EventRecord(
                                event_id=ev.event_id,
                                emitter_id=ev.emitter_id,
                                kind=ev.kind,
                                start_tick=ev.start_tick,
                                stop_tick=ev.stop_tick,
                                payload_sha256=ev.payload_sha256,
                                partial_left=ev.start_tick < win_span.start,
                                partial_right=ev.stop_tick > win_span.stop,
                                metadata=ev.metadata,
                            )
                            for ev in all_events
                            if TickInterval(ev.start_tick, ev.stop_tick).overlaps(win_span)
                        )

                    mean_clip = float(np.mean([b.clipped_fraction for b in blocks])) if blocks else 0.0
                    sidecar.insert_window(
                        window_id=global_win_id,
                        session_id=cfg.session_id,
                        rx_id=item.rx_id,
                        start_sample=s0,
                        num_samples=self.window_samples,
                        start_tick=win_span.start,
                        stop_tick=win_span.stop,
                        class_name=item.class_name,
                        class_index=item.class_index,
                        clipped_fraction=mean_clip,
                        events=win_events,
                    )

                    sample_rec: dict[str, Any] = {
                        "iq": win_iq,
                        "window_id": np.int64(global_win_id),
                        "start_sample": np.int64(s0),
                        "class_index": np.int64(item.class_index),
                        "clipped_fraction": np.float32(mean_clip),
                    }
                    if include_stems:
                        stems_mat = np.zeros((self.max_stems, self.window_samples), dtype=np.complex64)
                        stem_mask = np.zeros(self.max_stems, dtype=np.bool_)
                        for k_idx, sk in enumerate(stem_keys):
                            stems_mat[k_idx] = stem_arrays[sk][s0:s1]
                            stem_mask[k_idx] = True
                        sample_rec["stems"] = stems_mat
                        sample_rec["stem_mask"] = stem_mask

                    batch_buf.append(sample_rec)
                    global_win_id += 1
                    if len(batch_buf) >= self.batch_size:
                        writer.write(batch_idx, batch_buf)
                        batch_buf.clear()
                        batch_idx += 1

            if batch_buf:
                writer.write(batch_idx, batch_buf)
                batch_buf.clear()

        sidecar.close()
        return global_win_id

    def materialize(
        self,
        root: str | Path,
        items: Sequence[SessionMaterializationItem],
    ) -> dict[str, Any]:
        """Materialize splits beneath ``root`` and emit ``split_manifest.yaml`` if all 3 splits exist."""
        if not items:
            raise ValueError("SessionMaterializer requires at least one SessionMaterializationItem")

        # Audit zero shared session_id across splits
        sess_to_splits: dict[str, set[str]] = defaultdict(set)
        by_split: dict[str, list[SessionMaterializationItem]] = defaultdict(list)
        for item in items:
            sess_to_splits[item.renderer.config.session_id].add(item.split)
            by_split[item.split].append(item)

        for sid, splits in sess_to_splits.items():
            if len(splits) > 1:
                raise ValueError(f"Session {sid!r} appears in multiple splits: {sorted(splits)}")

        out_root = Path(root)
        out_root.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}
        for split_name in sorted(by_split.keys()):
            counts[split_name] = self._materialize_split(out_root / split_name, by_split[split_name])

        if set(counts.keys()) == {"train", "validation", "test"}:
            manifest = DatasetSplitManifest(
                collection_id=self.collection_id,
                layout="physical",
                provenance=ManifestProvenance(producer="torchsig.sessions.materializer", producer_version=_torchsig_version),
                train=SplitManifestEntry(
                    name="train",
                    dataset_id=f"{self.collection_id}_train",
                    path="train",
                    storage_backend="structured_hdf5",
                    length=counts["train"],
                    generation_seed=items[0].renderer.config.seed,
                ),
                validation=SplitManifestEntry(
                    name="validation",
                    dataset_id=f"{self.collection_id}_validation",
                    path="validation",
                    storage_backend="structured_hdf5",
                    length=counts["validation"],
                    generation_seed=items[0].renderer.config.seed,
                ),
                test=SplitManifestEntry(
                    name="test",
                    dataset_id=f"{self.collection_id}_test",
                    path="test",
                    storage_backend="structured_hdf5",
                    length=counts["test"],
                    generation_seed=items[0].renderer.config.seed,
                ),
            )
            save_split_manifest(manifest, out_root / "split_manifest.yaml")

        return {"root": str(out_root), "counts": counts, "truth_level": self.truth_level}


class SessionWindowDataset(Dataset):
    """Unified fast PyTorch Dataset over materialized StructuredHDF5+SQLite OR checkpointed renderer."""

    def __init__(
        self,
        *,
        mode: Literal["materialized", "on_demand"],
        truth_level: TruthLevel,
        hdf5_dataset: StructuredHDF5Dataset | None = None,
        sidecar: SessionSidecarIndex | None = None,
        renderer: SessionRenderer | None = None,
        rx_id: str | None = None,
        windows: Sequence[tuple[int, int]] = (),
        checkpoints: Sequence[tuple[int, SessionCheckpoint]] | None = None,
        class_index: int = 0,
    ) -> None:
        self.mode = mode
        self.truth_level = truth_level
        self.hdf5_dataset = hdf5_dataset
        self.sidecar = sidecar
        self.renderer = renderer
        self.rx_id = rx_id
        self.windows = tuple(windows)
        self.checkpoints = checkpoints
        self.class_index = int(class_index)

    @classmethod
    def from_materialized(
        cls,
        split_dir: str | Path,
        *,
        truth_level: TruthLevel = "summary",
        gpu_impairments: BatchedTorchImpairments | None = None,
        allow_residual_impairments: bool = False,
    ) -> SessionWindowDataset:
        """Open a materialized split directory (``data.h5`` + ``sidecar.sqlite``)."""
        if truth_level not in _VALID_TRUTH_LEVELS:
            raise ValueError(f"Unsupported truth_level {truth_level!r}")
        root = Path(split_dir)
        sidecar = SessionSidecarIndex(root / "sidecar.sqlite")
        if gpu_impairments is not None:
            session_ledger = sidecar.get_merged_ledger()
            validate_gpu_impairments_ledger(gpu_impairments, session_ledger, allow_residual=allow_residual_impairments)
        hdf5_ds = StructuredHDF5Dataset(root)
        return cls(
            mode="materialized",
            truth_level=truth_level,
            hdf5_dataset=hdf5_ds,
            sidecar=sidecar,
        )

    @classmethod
    def from_renderer(
        cls,
        renderer: SessionRenderer,
        rx_id: str,
        windows: Sequence[tuple[int, int]],
        *,
        checkpoints: Sequence[tuple[int, SessionCheckpoint]] | None = None,
        truth_level: TruthLevel = "events",
        class_index: int = 0,
    ) -> SessionWindowDataset:
        """Create a checkpoint-backed on-demand dataset querying ``renderer.render_window``."""
        if truth_level not in _VALID_TRUTH_LEVELS:
            raise ValueError(f"Unsupported truth_level {truth_level!r}")
        return cls(
            mode="on_demand",
            truth_level=truth_level,
            renderer=renderer,
            rx_id=rx_id,
            windows=windows,
            checkpoints=checkpoints,
            class_index=class_index,
        )

    def __len__(self) -> int:
        """Return total number of session windows in the dataset."""
        if self.mode == "materialized":
            if self.hdf5_dataset is None:
                raise RuntimeError("hdf5_dataset must be initialized in materialized mode")
            return len(self.hdf5_dataset)
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Fetch IQ tensor and truth metadata according to ``self.truth_level``."""
        if self.mode == "materialized":
            if self.hdf5_dataset is None:
                raise RuntimeError("hdf5_dataset must be initialized in materialized mode")
            rec = dict(self.hdf5_dataset[idx])
            if self.truth_level != "summary" and self.sidecar is not None:
                win_id = int(rec["window_id"])
                events = self.sidecar.get_window_events(win_id)
                # Serialize summary fields as Python tuples/strings cleanly for PyTorch collation / eval
                rec["events"] = [ev.to_dict() for ev in events]
            if self.truth_level != "full":
                rec.pop("stems", None)
                rec.pop("stem_mask", None)
            return rec

        if self.renderer is None or self.rx_id is None:
            raise RuntimeError("renderer and rx_id must be initialized in on_demand mode")
        s0, count = self.windows[idx]
        blk = self.renderer.render_window(
            self.rx_id,
            s0,
            count,
            checkpoints=self.checkpoints,
            include_stems=(self.truth_level == "full"),
        )
        out: dict[str, Any] = {
            "iq": blk.post_rx_iq,
            "window_id": np.int64(idx),
            "start_sample": np.int64(s0),
            "class_index": np.int64(self.class_index),
            "clipped_fraction": np.float32(blk.clipped_fraction),
        }
        if self.truth_level != "summary":
            out["events"] = [ev.to_dict() for ev in blk.events]
        if self.truth_level == "full" and blk.pre_mix_stems:
            out["stems"] = np.stack(list(blk.pre_mix_stems.values()), axis=0)
            out["stem_mask"] = np.ones(len(blk.pre_mix_stems), dtype=np.bool_)
        return out

    def close(self) -> None:
        """Release underlying HDF5 and SQLite handles."""
        if self.hdf5_dataset is not None:
            self.hdf5_dataset.close()
        if self.sidecar is not None:
            self.sidecar.close()
