"""Physical channel propagation providers, immutable path tables, and fractional-delay renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import analytical as analytical
    from . import atmosphere as atmosphere
    from . import base as base
    from . import geometric_rt as geometric_rt
    from . import materials as materials
    from . import orbital_ntn as orbital_ntn
    from . import renderer as renderer
    from . import scenes as scenes
    from . import sionna_rt as sionna_rt
    from .analytical import AnalyticalChannelProvider as AnalyticalChannelProvider
    from .analytical import PlanarReflector as PlanarReflector
    from .atmosphere import TroposphereConfig as TroposphereConfig
    from .base import ChannelProvider as ChannelProvider
    from .base import EndpointPose as EndpointPose
    from .base import PathTable as PathTable
    from .base import SceneManifest as SceneManifest
    from .geometric_rt import GeometricRTChannelProvider as GeometricRTChannelProvider
    from .geometric_rt import INTERACTION_DIFFUSE as INTERACTION_DIFFUSE
    from .geometric_rt import resolve_rt_provider as resolve_rt_provider
    from .materials import BUILDING_STYLES as BUILDING_STYLES
    from .materials import ITU_MATERIALS as ITU_MATERIALS
    from .materials import MATERIAL_REVISION as MATERIAL_REVISION
    from .materials import BuildingStyleSpec as BuildingStyleSpec
    from .materials import RadioMaterialSpec as RadioMaterialSpec
    from .materials import get_building_style as get_building_style
    from .materials import get_itu_material as get_itu_material
    from .materials import list_building_styles as list_building_styles
    from .materials import list_itu_materials as list_itu_materials
    from .orbital_ntn import OrbitalLinkSpec as OrbitalLinkSpec
    from .orbital_ntn import OrbitalNTNChannelProvider as OrbitalNTNChannelProvider
    from .orbital_ntn import curved_earth_slant_range_m as curved_earth_slant_range_m
    from .renderer import ChannelRenderer as ChannelRenderer
    from .renderer import SessionLinkChannelApplier as SessionLinkChannelApplier
    from .renderer import StatefulFractionalDelayLine as StatefulFractionalDelayLine
    from .renderer import interpolate_moving_path_tables as interpolate_moving_path_tables
    from .scenes import SYNTHETIC_BROADCAST_TOWERS as SYNTHETIC_BROADCAST_TOWERS
    from .scenes import SYNTHETIC_ORIGIN_LLA as SYNTHETIC_ORIGIN_LLA
    from .scenes import MultiSiteLayout as MultiSiteLayout
    from .scenes import build_asymmetric_jammed_tdoa_scene as build_asymmetric_jammed_tdoa_scene
    from .scenes import build_canyon_compound_tdoa_scene as build_canyon_compound_tdoa_scene
    from .scenes import build_cluttered_indoor_scene as build_cluttered_indoor_scene
    from .scenes import build_cluttered_urban_scene as build_cluttered_urban_scene
    from .scenes import build_indoor_hallway_scene as build_indoor_hallway_scene
    from .scenes import build_indoor_scene as build_indoor_scene
    from .scenes import build_moving_trajectory_poses as build_moving_trajectory_poses
    from .scenes import build_ridge_scene as build_ridge_scene
    from .scenes import build_street_scene as build_street_scene
    from .scenes import build_synthetic_building_scene as build_synthetic_building_scene
    from .scenes import build_synthetic_pcl_c2_scene as build_synthetic_pcl_c2_scene
    from .scenes import build_synthetic_rural_scene as build_synthetic_rural_scene
    from .scenes import build_synthetic_urban_scene as build_synthetic_urban_scene
    from .scenes import build_terrain_valley_tdoa_scene as build_terrain_valley_tdoa_scene
    from .scenes import build_wide_area_urban_tdoa_scene as build_wide_area_urban_tdoa_scene
    from .scenes import compute_virtual_anchors as compute_virtual_anchors
    from .scenes import extract_scene_reflectors as extract_scene_reflectors
    from .scenes import sample_terrain_elevation_m as sample_terrain_elevation_m
    from .sionna_rt import SionnaRTChannelProvider as SionnaRTChannelProvider

_EXPORTS = {
    "analytical": ("torchsig.geo.channels.analytical", None),
    "atmosphere": ("torchsig.geo.channels.atmosphere", None),
    "base": ("torchsig.geo.channels.base", None),
    "geometric_rt": ("torchsig.geo.channels.geometric_rt", None),
    "materials": ("torchsig.geo.channels.materials", None),
    "orbital_ntn": ("torchsig.geo.channels.orbital_ntn", None),
    "renderer": ("torchsig.geo.channels.renderer", None),
    "scenes": ("torchsig.geo.channels.scenes", None),
    "sionna_rt": ("torchsig.geo.channels.sionna_rt", None),
    "AnalyticalChannelProvider": ("torchsig.geo.channels.analytical", "AnalyticalChannelProvider"),
    "PlanarReflector": ("torchsig.geo.channels.analytical", "PlanarReflector"),
    "TroposphereConfig": ("torchsig.geo.channels.atmosphere", "TroposphereConfig"),
    "ChannelProvider": ("torchsig.geo.channels.base", "ChannelProvider"),
    "EndpointPose": ("torchsig.geo.channels.base", "EndpointPose"),
    "PathTable": ("torchsig.geo.channels.base", "PathTable"),
    "SceneManifest": ("torchsig.geo.channels.base", "SceneManifest"),
    "GeometricRTChannelProvider": ("torchsig.geo.channels.geometric_rt", "GeometricRTChannelProvider"),
    "INTERACTION_DIFFUSE": ("torchsig.geo.channels.geometric_rt", "INTERACTION_DIFFUSE"),
    "resolve_rt_provider": ("torchsig.geo.channels.geometric_rt", "resolve_rt_provider"),
    "BUILDING_STYLES": ("torchsig.geo.channels.materials", "BUILDING_STYLES"),
    "ITU_MATERIALS": ("torchsig.geo.channels.materials", "ITU_MATERIALS"),
    "MATERIAL_REVISION": ("torchsig.geo.channels.materials", "MATERIAL_REVISION"),
    "BuildingStyleSpec": ("torchsig.geo.channels.materials", "BuildingStyleSpec"),
    "RadioMaterialSpec": ("torchsig.geo.channels.materials", "RadioMaterialSpec"),
    "get_building_style": ("torchsig.geo.channels.materials", "get_building_style"),
    "get_itu_material": ("torchsig.geo.channels.materials", "get_itu_material"),
    "list_building_styles": ("torchsig.geo.channels.materials", "list_building_styles"),
    "list_itu_materials": ("torchsig.geo.channels.materials", "list_itu_materials"),
    "OrbitalLinkSpec": ("torchsig.geo.channels.orbital_ntn", "OrbitalLinkSpec"),
    "OrbitalNTNChannelProvider": ("torchsig.geo.channels.orbital_ntn", "OrbitalNTNChannelProvider"),
    "curved_earth_slant_range_m": ("torchsig.geo.channels.orbital_ntn", "curved_earth_slant_range_m"),
    "ChannelRenderer": ("torchsig.geo.channels.renderer", "ChannelRenderer"),
    "SessionLinkChannelApplier": ("torchsig.geo.channels.renderer", "SessionLinkChannelApplier"),
    "StatefulFractionalDelayLine": ("torchsig.geo.channels.renderer", "StatefulFractionalDelayLine"),
    "interpolate_moving_path_tables": ("torchsig.geo.channels.renderer", "interpolate_moving_path_tables"),
    "SYNTHETIC_BROADCAST_TOWERS": ("torchsig.geo.channels.scenes", "SYNTHETIC_BROADCAST_TOWERS"),
    "SYNTHETIC_ORIGIN_LLA": ("torchsig.geo.channels.scenes", "SYNTHETIC_ORIGIN_LLA"),
    "MultiSiteLayout": ("torchsig.geo.channels.scenes", "MultiSiteLayout"),
    "build_asymmetric_jammed_tdoa_scene": ("torchsig.geo.channels.scenes", "build_asymmetric_jammed_tdoa_scene"),
    "build_canyon_compound_tdoa_scene": ("torchsig.geo.channels.scenes", "build_canyon_compound_tdoa_scene"),
    "build_cluttered_indoor_scene": ("torchsig.geo.channels.scenes", "build_cluttered_indoor_scene"),
    "build_cluttered_urban_scene": ("torchsig.geo.channels.scenes", "build_cluttered_urban_scene"),
    "build_indoor_hallway_scene": ("torchsig.geo.channels.scenes", "build_indoor_hallway_scene"),
    "build_indoor_scene": ("torchsig.geo.channels.scenes", "build_indoor_scene"),
    "build_moving_trajectory_poses": ("torchsig.geo.channels.scenes", "build_moving_trajectory_poses"),
    "build_ridge_scene": ("torchsig.geo.channels.scenes", "build_ridge_scene"),
    "build_street_scene": ("torchsig.geo.channels.scenes", "build_street_scene"),
    "build_synthetic_building_scene": ("torchsig.geo.channels.scenes", "build_synthetic_building_scene"),
    "build_synthetic_pcl_c2_scene": ("torchsig.geo.channels.scenes", "build_synthetic_pcl_c2_scene"),
    "build_synthetic_rural_scene": ("torchsig.geo.channels.scenes", "build_synthetic_rural_scene"),
    "build_synthetic_urban_scene": ("torchsig.geo.channels.scenes", "build_synthetic_urban_scene"),
    "build_terrain_valley_tdoa_scene": ("torchsig.geo.channels.scenes", "build_terrain_valley_tdoa_scene"),
    "build_wide_area_urban_tdoa_scene": ("torchsig.geo.channels.scenes", "build_wide_area_urban_tdoa_scene"),
    "compute_virtual_anchors": ("torchsig.geo.channels.scenes", "compute_virtual_anchors"),
    "extract_scene_reflectors": ("torchsig.geo.channels.scenes", "extract_scene_reflectors"),
    "sample_terrain_elevation_m": ("torchsig.geo.channels.scenes", "sample_terrain_elevation_m"),
    "SionnaRTChannelProvider": ("torchsig.geo.channels.sionna_rt", "SionnaRTChannelProvider"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load channel propagation modules and classes on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
