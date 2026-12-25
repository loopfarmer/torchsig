"""Protocol engines, service signaling, and verified physical-layer emitters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import aviation as aviation
    from . import base as base
    from . import bluetooth as bluetooth
    from . import broadcast as broadcast
    from . import cellular as cellular
    from . import gnss as gnss
    from . import iot as iot
    from . import maritime as maritime
    from . import satellite as satellite
    from . import spectrum_suite as spectrum_suite
    from . import spread_spectrum as spread_spectrum
    from . import uwb as uwb
    from . import wifi as wifi
    from .base import EvidenceReport as EvidenceReport
    from .base import FrameEvent as FrameEvent
    from .base import ProtocolProfile as ProtocolProfile
    from .base import ProtocolRegistry as ProtocolRegistry
    from .base import StackTrace as StackTrace

_EXPORTS = {
    "aviation": ("torchsig.protocols.aviation", None),
    "base": ("torchsig.protocols.base", None),
    "bluetooth": ("torchsig.protocols.bluetooth", None),
    "broadcast": ("torchsig.protocols.broadcast", None),
    "cellular": ("torchsig.protocols.cellular", None),
    "gnss": ("torchsig.protocols.gnss", None),
    "iot": ("torchsig.protocols.iot", None),
    "maritime": ("torchsig.protocols.maritime", None),
    "satellite": ("torchsig.protocols.satellite", None),
    "spectrum_suite": ("torchsig.protocols.spectrum_suite", None),
    "spread_spectrum": ("torchsig.protocols.spread_spectrum", None),
    "uwb": ("torchsig.protocols.uwb", None),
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
