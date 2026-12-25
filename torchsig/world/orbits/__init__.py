"""Satellite orbits and ephemerides as ``Trajectory`` objects.

``lighttime`` solves emission time; ``tle`` holds SGP4/SDP4 with TLE and OMM input; ``broadcast_ephemeris`` the GNSS and SBAS
navigation-message orbits and clocks; ``files`` the RINEX, SP3 and YUMA readers; ``constellations`` nominal synthetic
constellations with batched visibility; ``visibility`` passes, Sun, eclipses and footprints.
"""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_NAMES = {
    "broadcast_ephemeris": ("BroadcastTrajectory", "GlonassEphemeris", "KeplerEphemeris", "SatelliteClock", "SbasEphemeris", "select_ephemeris"),
    "constellations": ("Constellation", "Satellite", "visible_satellites"),
    "files": ("parse_rinex_nav", "parse_sp3", "parse_yuma"),
    "gnsstime": (),
    "lighttime": ("LightTime", "light_time"),
    "sgp4": (),
    "tle": ("MeanElements", "Sgp4Trajectory", "parse_omm", "parse_tle", "parse_tle_file"),
    "visibility": ("look_angles", "predict_passes"),
}
_EXPORTS = {module: (f"{__name__}.{module}", None) for module in _NAMES} | {name: (f"{__name__}.{module}", name) for module, names in _NAMES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load orbit modules and symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
