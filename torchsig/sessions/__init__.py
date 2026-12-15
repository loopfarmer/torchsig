"""Deterministic session clock, effect ledger, stateful DSP, and rendering engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import clock as clock
    from . import engine as engine
    from . import ledger as ledger
    from . import resampler as resampler
    from . import schemas as schemas
    from .clock import PhaseAccumulator as PhaseAccumulator
    from .clock import SessionClock as SessionClock
    from .clock import TickInterval as TickInterval
    from .clock import derive_seed as derive_seed
    from .engine import SessionRenderer as SessionRenderer
    from .engine import StatefulEmitter as StatefulEmitter
    from .ledger import DuplicateEffectError as DuplicateEffectError
    from .ledger import EffectClaim as EffectClaim
    from .ledger import EffectKind as EffectKind
    from .ledger import EffectLedger as EffectLedger
    from .resampler import StatefulFIRFilter as StatefulFIRFilter
    from .resampler import StatefulIIRFilter as StatefulIIRFilter
    from .resampler import StatefulRationalResampler as StatefulRationalResampler
    from .schemas import SESSION_SCHEMA_VERSION as SESSION_SCHEMA_VERSION
    from .schemas import EmitterSpec as EmitterSpec
    from .schemas import EventRecord as EventRecord
    from .schemas import ReceiverSpec as ReceiverSpec
    from .schemas import RenderedBlock as RenderedBlock
    from .schemas import SessionCheckpoint as SessionCheckpoint
    from .schemas import SessionConfig as SessionConfig

_EXPORTS = {
    "clock": ("torchsig.sessions.clock", None),
    "engine": ("torchsig.sessions.engine", None),
    "ledger": ("torchsig.sessions.ledger", None),
    "resampler": ("torchsig.sessions.resampler", None),
    "schemas": ("torchsig.sessions.schemas", None),
    "PhaseAccumulator": ("torchsig.sessions.clock", "PhaseAccumulator"),
    "SessionClock": ("torchsig.sessions.clock", "SessionClock"),
    "TickInterval": ("torchsig.sessions.clock", "TickInterval"),
    "derive_seed": ("torchsig.sessions.clock", "derive_seed"),
    "SessionRenderer": ("torchsig.sessions.engine", "SessionRenderer"),
    "StatefulEmitter": ("torchsig.sessions.engine", "StatefulEmitter"),
    "DuplicateEffectError": ("torchsig.sessions.ledger", "DuplicateEffectError"),
    "EffectClaim": ("torchsig.sessions.ledger", "EffectClaim"),
    "EffectKind": ("torchsig.sessions.ledger", "EffectKind"),
    "EffectLedger": ("torchsig.sessions.ledger", "EffectLedger"),
    "StatefulFIRFilter": ("torchsig.sessions.resampler", "StatefulFIRFilter"),
    "StatefulIIRFilter": ("torchsig.sessions.resampler", "StatefulIIRFilter"),
    "StatefulRationalResampler": ("torchsig.sessions.resampler", "StatefulRationalResampler"),
    "SESSION_SCHEMA_VERSION": ("torchsig.sessions.schemas", "SESSION_SCHEMA_VERSION"),
    "EmitterSpec": ("torchsig.sessions.schemas", "EmitterSpec"),
    "EventRecord": ("torchsig.sessions.schemas", "EventRecord"),
    "ReceiverSpec": ("torchsig.sessions.schemas", "ReceiverSpec"),
    "RenderedBlock": ("torchsig.sessions.schemas", "RenderedBlock"),
    "SessionCheckpoint": ("torchsig.sessions.schemas", "SessionCheckpoint"),
    "SessionConfig": ("torchsig.sessions.schemas", "SessionConfig"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load session modules and symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
