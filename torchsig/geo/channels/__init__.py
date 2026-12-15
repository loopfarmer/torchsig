"""Physical channel propagation providers, immutable path tables, and fractional-delay renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import analytical as analytical
    from . import base as base
    from . import renderer as renderer
    from . import sionna_rt as sionna_rt
    from .analytical import AnalyticalChannelProvider as AnalyticalChannelProvider
    from .analytical import PlanarReflector as PlanarReflector
    from .base import ChannelProvider as ChannelProvider
    from .base import EndpointPose as EndpointPose
    from .base import PathTable as PathTable
    from .base import SceneManifest as SceneManifest
    from .renderer import ChannelRenderer as ChannelRenderer
    from .renderer import StatefulFractionalDelayLine as StatefulFractionalDelayLine
    from .renderer import interpolate_moving_path_tables as interpolate_moving_path_tables
    from .sionna_rt import SionnaRTChannelProvider as SionnaRTChannelProvider

_EXPORTS = {
    "analytical": ("torchsig.geo.channels.analytical", None),
    "base": ("torchsig.geo.channels.base", None),
    "renderer": ("torchsig.geo.channels.renderer", None),
    "sionna_rt": ("torchsig.geo.channels.sionna_rt", None),
    "AnalyticalChannelProvider": ("torchsig.geo.channels.analytical", "AnalyticalChannelProvider"),
    "PlanarReflector": ("torchsig.geo.channels.analytical", "PlanarReflector"),
    "ChannelProvider": ("torchsig.geo.channels.base", "ChannelProvider"),
    "EndpointPose": ("torchsig.geo.channels.base", "EndpointPose"),
    "PathTable": ("torchsig.geo.channels.base", "PathTable"),
    "SceneManifest": ("torchsig.geo.channels.base", "SceneManifest"),
    "ChannelRenderer": ("torchsig.geo.channels.renderer", "ChannelRenderer"),
    "StatefulFractionalDelayLine": ("torchsig.geo.channels.renderer", "StatefulFractionalDelayLine"),
    "interpolate_moving_path_tables": ("torchsig.geo.channels.renderer", "interpolate_moving_path_tables"),
    "SionnaRTChannelProvider": ("torchsig.geo.channels.sionna_rt", "SionnaRTChannelProvider"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load channel propagation modules and classes on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
