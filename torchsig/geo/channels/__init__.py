"""Physical channel propagation providers, immutable path tables, and fractional-delay renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import analytical as analytical
    from . import base as base
    from . import materials as materials
    from . import orbital_ntn as orbital_ntn
    from . import renderer as renderer
    from . import scenes as scenes
    from . import sionna_rt as sionna_rt
    from .analytical import AnalyticalChannelProvider as AnalyticalChannelProvider
    from .analytical import PlanarReflector as PlanarReflector
    from .base import ChannelProvider as ChannelProvider
    from .base import EndpointPose as EndpointPose
    from .base import PathTable as PathTable
    from .base import SceneManifest as SceneManifest
    from .materials import MATERIAL_REVISION as MATERIAL_REVISION
    from .materials import RadioMaterialSpec as RadioMaterialSpec
    from .materials import get_itu_material as get_itu_material
    from .materials import list_itu_materials as list_itu_materials
    from .orbital_ntn import OrbitalLinkSpec as OrbitalLinkSpec
    from .orbital_ntn import OrbitalNTNChannelProvider as OrbitalNTNChannelProvider
    from .orbital_ntn import curved_earth_slant_range_m as curved_earth_slant_range_m
    from .renderer import ChannelRenderer as ChannelRenderer
    from .renderer import StatefulFractionalDelayLine as StatefulFractionalDelayLine
    from .renderer import interpolate_moving_path_tables as interpolate_moving_path_tables
    from .scenes import build_indoor_scene as build_indoor_scene
    from .scenes import build_moving_trajectory_poses as build_moving_trajectory_poses
    from .scenes import build_ridge_scene as build_ridge_scene
    from .scenes import build_street_scene as build_street_scene
    from .sionna_rt import SionnaRTChannelProvider as SionnaRTChannelProvider

_EXPORTS = {
    "analytical": ("torchsig.geo.channels.analytical", None),
    "base": ("torchsig.geo.channels.base", None),
    "materials": ("torchsig.geo.channels.materials", None),
    "orbital_ntn": ("torchsig.geo.channels.orbital_ntn", None),
    "renderer": ("torchsig.geo.channels.renderer", None),
    "scenes": ("torchsig.geo.channels.scenes", None),
    "sionna_rt": ("torchsig.geo.channels.sionna_rt", None),
    "AnalyticalChannelProvider": ("torchsig.geo.channels.analytical", "AnalyticalChannelProvider"),
    "PlanarReflector": ("torchsig.geo.channels.analytical", "PlanarReflector"),
    "ChannelProvider": ("torchsig.geo.channels.base", "ChannelProvider"),
    "EndpointPose": ("torchsig.geo.channels.base", "EndpointPose"),
    "PathTable": ("torchsig.geo.channels.base", "PathTable"),
    "SceneManifest": ("torchsig.geo.channels.base", "SceneManifest"),
    "MATERIAL_REVISION": ("torchsig.geo.channels.materials", "MATERIAL_REVISION"),
    "RadioMaterialSpec": ("torchsig.geo.channels.materials", "RadioMaterialSpec"),
    "get_itu_material": ("torchsig.geo.channels.materials", "get_itu_material"),
    "list_itu_materials": ("torchsig.geo.channels.materials", "list_itu_materials"),
    "OrbitalLinkSpec": ("torchsig.geo.channels.orbital_ntn", "OrbitalLinkSpec"),
    "OrbitalNTNChannelProvider": ("torchsig.geo.channels.orbital_ntn", "OrbitalNTNChannelProvider"),
    "curved_earth_slant_range_m": ("torchsig.geo.channels.orbital_ntn", "curved_earth_slant_range_m"),
    "ChannelRenderer": ("torchsig.geo.channels.renderer", "ChannelRenderer"),
    "StatefulFractionalDelayLine": ("torchsig.geo.channels.renderer", "StatefulFractionalDelayLine"),
    "interpolate_moving_path_tables": ("torchsig.geo.channels.renderer", "interpolate_moving_path_tables"),
    "build_indoor_scene": ("torchsig.geo.channels.scenes", "build_indoor_scene"),
    "build_moving_trajectory_poses": ("torchsig.geo.channels.scenes", "build_moving_trajectory_poses"),
    "build_ridge_scene": ("torchsig.geo.channels.scenes", "build_ridge_scene"),
    "build_street_scene": ("torchsig.geo.channels.scenes", "build_street_scene"),
    "SionnaRTChannelProvider": ("torchsig.geo.channels.sionna_rt", "SionnaRTChannelProvider"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load channel propagation modules and classes on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
