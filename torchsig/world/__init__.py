"""Region-scale physical world simulation that drives TorchSig as its IQ engine.

``torchsig.world`` is purely additive: nothing in the existing generators, datasets, sessions or
``torchsig.geo`` packages imports it. It owns *where things are and what the medium does* (orbits,
trajectories, atmosphere, occlusion, clocks) and turns that into per-link delay/phase/gain tracks which
:mod:`torchsig.world.renderer` applies to ordinary TorchSig waveforms.
"""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

__all__ = [
    "antennas",
    "atmosphere",
    "catalogs",
    "clocks",
    "contracts",
    "epoch",
    "export",
    "frames",
    "geolocation",
    "occlusion",
    "orbits",
    "passive_radar",
    "renderer",
    "scenarios",
    "scene",
    "sources",
    "stress",
    "trajectories",
]
_EXPORTS = {name: (f"{__name__}.{name}", None) for name in __all__}


def __getattr__(name: str) -> Any:
    """Load world modules on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
