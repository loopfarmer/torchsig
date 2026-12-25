"""Ready-made scenes that combine the world packages. Every site and fleet is synthetic."""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_MODULES = {
    "balloon_mesh": ("BalloonMesh", "BalloonMeshConfig", "PositionReport", "decode_reports", "locate_balloon"),
    "beacons": ("BeaconRoom", "PositionFix", "RoomReflections", "Walk"),
    "passive_radar": ("SERVICES", "Illuminator", "PassiveRadarSite", "Service", "StaticClutter"),
    "regional_spectrum": ("RegionalSpectrum", "Squitter", "StationLevel"),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
