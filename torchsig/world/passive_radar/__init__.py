"""Passive bistatic radar on signals of opportunity: clutter cancellation, range-Doppler maps, detection and localisation."""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_MODULES = {
    "localisation": ("BistaticFix", "BistaticMeasurement", "bearing_from_snapshot", "bistatic_truth", "locate_target"),
    "processing": ("Detection", "RangeDopplerMap", "cancel_clutter", "channel_filter", "detect_echoes", "detect_targets", "range_doppler"),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
