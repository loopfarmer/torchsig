"""Global Navigation Satellite System (GNSS) verified physical-layer emitters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import gps_l1ca as gps_l1ca
    from .gps_l1ca import GPS_L1_CARRIER_HZ as GPS_L1_CARRIER_HZ
    from .gps_l1ca import GPS_L1CA_CHIP_RATE_HZ as GPS_L1CA_CHIP_RATE_HZ
    from .gps_l1ca import GPSConstellationEmitter as GPSConstellationEmitter
    from .gps_l1ca import GPSL1CAConfig as GPSL1CAConfig
    from .gps_l1ca import GPSL1CAEmitter as GPSL1CAEmitter
    from .gps_l1ca import acquire_gps_l1ca as acquire_gps_l1ca
    from .gps_l1ca import build_lnav_subframe_1 as build_lnav_subframe_1
    from .gps_l1ca import encode_lnav_word_30 as encode_lnav_word_30
    from .gps_l1ca import generate_ca_code as generate_ca_code

_EXPORTS = {
    "gps_l1ca": ("torchsig.protocols.gnss.gps_l1ca", None),
    "GPS_L1CA_CHIP_RATE_HZ": ("torchsig.protocols.gnss.gps_l1ca", "GPS_L1CA_CHIP_RATE_HZ"),
    "GPS_L1_CARRIER_HZ": ("torchsig.protocols.gnss.gps_l1ca", "GPS_L1_CARRIER_HZ"),
    "GPSConstellationEmitter": ("torchsig.protocols.gnss.gps_l1ca", "GPSConstellationEmitter"),
    "GPSL1CAConfig": ("torchsig.protocols.gnss.gps_l1ca", "GPSL1CAConfig"),
    "GPSL1CAEmitter": ("torchsig.protocols.gnss.gps_l1ca", "GPSL1CAEmitter"),
    "acquire_gps_l1ca": ("torchsig.protocols.gnss.gps_l1ca", "acquire_gps_l1ca"),
    "build_lnav_subframe_1": ("torchsig.protocols.gnss.gps_l1ca", "build_lnav_subframe_1"),
    "encode_lnav_word_30": ("torchsig.protocols.gnss.gps_l1ca", "encode_lnav_word_30"),
    "generate_ca_code": ("torchsig.protocols.gnss.gps_l1ca", "generate_ca_code"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load GNSS protocol symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
