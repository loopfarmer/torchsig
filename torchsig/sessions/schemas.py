"""Versioned schemas for session compilation, checkpoints, events, and rendered blocks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "SESSION_SCHEMA_VERSION",
    "EmitterSpec",
    "EventRecord",
    "ReceiverSpec",
    "RenderedBlock",
    "SessionCheckpoint",
    "SessionConfig",
]

SESSION_SCHEMA_VERSION = "torchsig.session.v1"


@dataclass(frozen=True)
class EventRecord:
    """Protocol, burst, or source timeline event anchored to integer session ticks."""

    event_id: str
    emitter_id: str
    kind: str
    start_tick: int
    stop_tick: int
    payload_sha256: str | None = None
    partial_left: bool = False
    partial_right: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate event IDs and tick bounds."""
        if not self.event_id or not self.emitter_id or not self.kind:
            raise ValueError("event_id, emitter_id, and kind must be non-empty")
        if self.stop_tick < self.start_tick:
            raise ValueError("stop_tick must be >= start_tick")

    def to_dict(self) -> dict[str, Any]:
        """Serialize event record to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class EmitterSpec:
    """Declarative specification of one transmitter in a compiled session."""

    emitter_id: str
    profile: str
    center_freq_hz: float
    native_sample_rate_hz: float
    tx_power_dbm: float = 0.0

    def __post_init__(self) -> None:
        """Validate emitter ID, profile, and sample rate."""
        if not self.emitter_id or not self.profile:
            raise ValueError("emitter_id and profile must be non-empty")
        if self.native_sample_rate_hz <= 0.0:
            raise ValueError("native_sample_rate_hz must be positive")


@dataclass(frozen=True)
class ReceiverSpec:
    """Declarative specification of one observer in a compiled session."""

    receiver_id: str
    center_freq_hz: float
    sample_rate_hz: float
    frontend_rate_hz: float | None = None
    preselection_bw_hz: float | None = None

    def __post_init__(self) -> None:
        """Validate receiver ID and sample rate."""
        if not self.receiver_id:
            raise ValueError("receiver_id must be non-empty")
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")


@dataclass(frozen=True)
class SessionConfig:
    """Top-level configuration for a deterministic compiled session."""

    session_id: str
    seed: int
    duration_s: float
    emitters: tuple[EmitterSpec, ...]
    receivers: tuple[ReceiverSpec, ...]
    tick_rate_hz: int = 1_000_000_000
    checkpoint_interval_samples: int = 65536
    schema_version: str = SESSION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate session configuration invariants and unique IDs."""
        if self.schema_version != SESSION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported session schema_version {self.schema_version!r}")
        if not self.session_id or not self.session_id.strip():
            raise ValueError("session_id must be non-empty")
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive")
        if self.tick_rate_hz <= 0:
            raise ValueError("tick_rate_hz must be positive")
        if self.checkpoint_interval_samples <= 0:
            raise ValueError("checkpoint_interval_samples must be positive")
        if not self.emitters:
            raise ValueError("SessionConfig requires at least one emitter")
        if not self.receivers:
            raise ValueError("SessionConfig requires at least one receiver")
        if len({e.emitter_id for e in self.emitters}) != len(self.emitters):
            raise ValueError("Emitter IDs must be unique")
        if len({r.receiver_id for r in self.receivers}) != len(self.receivers):
            raise ValueError("Receiver IDs must be unique")

    def to_dict(self) -> dict[str, Any]:
        """Serialize session config to YAML/JSON-safe dictionary."""
        return {
            "schema": self.schema_version,
            "session_id": self.session_id,
            "seed": self.seed,
            "duration_s": self.duration_s,
            "tick_rate_hz": self.tick_rate_hz,
            "checkpoint_interval_samples": self.checkpoint_interval_samples,
            "emitters": [asdict(e) for e in self.emitters],
            "receivers": [asdict(r) for r in self.receivers],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionConfig:
        """Parse and validate a session config mapping."""
        schema = str(data.get("schema", data.get("schema_version", SESSION_SCHEMA_VERSION)))
        emitters = tuple(
            EmitterSpec(
                emitter_id=str(e["emitter_id"]),
                profile=str(e["profile"]),
                center_freq_hz=float(e["center_freq_hz"]),
                native_sample_rate_hz=float(e["native_sample_rate_hz"]),
                tx_power_dbm=float(e.get("tx_power_dbm", 0.0)),
            )
            for e in data["emitters"]
        )
        receivers = tuple(
            ReceiverSpec(
                receiver_id=str(r["receiver_id"]),
                center_freq_hz=float(r["center_freq_hz"]),
                sample_rate_hz=float(r["sample_rate_hz"]),
                frontend_rate_hz=None if r.get("frontend_rate_hz") is None else float(r["frontend_rate_hz"]),
                preselection_bw_hz=None if r.get("preselection_bw_hz") is None else float(r["preselection_bw_hz"]),
            )
            for r in data["receivers"]
        )
        return cls(
            schema_version=schema,
            session_id=str(data.get("session_id", "session_default")),
            seed=int(data["seed"]),
            duration_s=float(data["duration_s"]),
            emitters=emitters,
            receivers=receivers,
            tick_rate_hz=int(data.get("tick_rate_hz", 1_000_000_000)),
            checkpoint_interval_samples=int(data.get("checkpoint_interval_samples", 65536)),
        )


@dataclass(frozen=True)
class SessionCheckpoint:
    """Immutable state snapshot enabling O(step) random window seeks."""

    tick: int
    emitter_states: dict[str, Any]
    link_states: dict[tuple[str, str], Any]
    receiver_states: dict[str, Any]


@dataclass(frozen=True)
class RenderedBlock:
    """Synchronized output of rendering a session window for one receiver."""

    receiver_id: str
    start_sample: int
    num_samples: int
    sample_rate_hz: float
    center_freq_hz: float
    post_rx_iq: np.ndarray
    antenna_iq: np.ndarray | None = None
    pre_mix_stems: dict[str, np.ndarray] = field(default_factory=dict)
    omitted_stems: tuple[str, ...] = ()
    events: tuple[EventRecord, ...] = ()
    power_plane: str = "antenna_port"
    clipped_fraction: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
