"""Protocol engines, service signaling, and verified physical-layer emitters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import base as base
    from . import broadcast as broadcast
    from . import gnss as gnss
    from . import wifi as wifi
    from .base import EvidenceReport as EvidenceReport
    from .base import FrameEvent as FrameEvent
    from .base import ProtocolProfile as ProtocolProfile
    from .base import ProtocolRegistry as ProtocolRegistry
    from .base import StackTrace as StackTrace

_EXPORTS = {
    "base": ("torchsig.protocols.base", None),
    "broadcast": ("torchsig.protocols.broadcast", None),
    "gnss": ("torchsig.protocols.gnss", None),
    "wifi": ("torchsig.protocols.wifi", None),
    "EvidenceReport": ("torchsig.protocols.base", "EvidenceReport"),
    "FrameEvent": ("torchsig.protocols.base", "FrameEvent"),
    "ProtocolProfile": ("torchsig.protocols.base", "ProtocolProfile"),
    "ProtocolRegistry": ("torchsig.protocols.base", "ProtocolRegistry"),
    "StackTrace": ("torchsig.protocols.base", "StackTrace"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load protocol modules and symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
