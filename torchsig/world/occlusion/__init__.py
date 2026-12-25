"""Obstruction and scattering by objects and by the Earth.

``silhouettes`` gives moving bodies a projected outline; ``fresnel`` turns an outline into a diffracted field;
``forward_scatter`` applies that to a line of sight; ``targets`` adds bistatic and micro-Doppler echoes; ``rough_surface``
covers sea and ground reflection; ``earth`` the horizon; ``meteor`` ionised trails.
"""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_MODULES = {
    "earth": ("EarthOcclusion", "smooth_earth_loss_db"),
    "forward_scatter": ("LINK_BUDGET_PRESETS", "ForwardScatterBudget", "OcclusionEffect", "forward_scatter_budget"),
    "meteor": ("MeteorScatter", "MeteorTrail", "meteor_track"),
    "rough_surface": ("RoughSurface", "SurfaceScatter", "delay_doppler_map", "diffuse_tracks", "specular_point", "specular_track"),
    "silhouettes": ("Body",),
    "targets": ("EllipsoidRCS", "ScatteringCentre", "Swerling", "Target", "TargetScatter", "make_target", "target_tracks"),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names}
_EXPORTS |= {module: (f"{__name__}.{module}", None) for module in (*_MODULES, "fresnel", "sampling")}

__all__ = [
    "LINK_BUDGET_PRESETS",
    "Body",
    "EarthOcclusion",
    "EllipsoidRCS",
    "ForwardScatterBudget",
    "MeteorScatter",
    "MeteorTrail",
    "OcclusionEffect",
    "RoughSurface",
    "ScatteringCentre",
    "SurfaceScatter",
    "Swerling",
    "Target",
    "TargetScatter",
    "delay_doppler_map",
    "diffuse_tracks",
    "earth",
    "forward_scatter",
    "forward_scatter_budget",
    "fresnel",
    "make_target",
    "meteor",
    "meteor_track",
    "rough_surface",
    "sampling",
    "silhouettes",
    "smooth_earth_loss_db",
    "specular_point",
    "specular_track",
    "target_tracks",
    "targets",
]


def __getattr__(name: str) -> Any:
    """Load on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
