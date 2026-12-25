"""TorchSig package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import content as content
    from . import datasets as datasets
    from . import geo as geo
    from . import protocols as protocols
    from . import receivers as receivers
    from . import sessions as sessions
    from . import signals as signals
    from . import transforms as transforms
    from . import utils as utils
    from . import world as world

__version__ = "3.0.0.dev0"
__all__ = ["__version__", "content", "datasets", "geo", "protocols", "receivers", "sessions", "signals", "transforms", "utils", "world"]
_EXPORTS = {name: (f"{__name__}.{name}", None) for name in __all__ if name != "__version__"}


def __getattr__(name: str) -> Any:
    """Load top-level packages on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
