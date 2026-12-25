"""Global Navigation Satellite System (GNSS) signals.

``gps_l1ca`` is the stand-alone GPS L1 C/A emitter. ``l1_constellation`` holds random-access sources of every open signal for
scenes with real orbits, ``nav_messages`` and ``sbas`` the messages they carry and the matching decoders.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import gps_l1ca as gps_l1ca
    from . import l1_constellation as l1_constellation
    from . import nav_messages as nav_messages
    from . import sbas as sbas
    from .gps_l1ca import GPS_L1_CARRIER_HZ as GPS_L1_CARRIER_HZ
    from .gps_l1ca import GPS_L1CA_CHIP_RATE_HZ as GPS_L1CA_CHIP_RATE_HZ
    from .gps_l1ca import GPSConstellationEmitter as GPSConstellationEmitter
    from .gps_l1ca import GPSL1CAConfig as GPSL1CAConfig
    from .gps_l1ca import GPSL1CAEmitter as GPSL1CAEmitter
    from .gps_l1ca import acquire_gps_l1ca as acquire_gps_l1ca
    from .gps_l1ca import build_lnav_subframe_1 as build_lnav_subframe_1
    from .gps_l1ca import encode_lnav_word_30 as encode_lnav_word_30
    from .gps_l1ca import generate_ca_code as generate_ca_code
    from .l1_constellation import GNSS_SIGNALS as GNSS_SIGNALS
    from .l1_constellation import GNSSComponent as GNSSComponent
    from .l1_constellation import GNSSSignalSource as GNSSSignalSource
    from .l1_constellation import GNSSSignalSpec as GNSSSignalSpec
    from .l1_constellation import NavMessage as NavMessage
    from .l1_constellation import PseudoRandomSymbols as PseudoRandomSymbols
    from .l1_constellation import acquire_gnss as acquire_gnss
    from .l1_constellation import beidou_b1i_code as beidou_b1i_code
    from .l1_constellation import beidou_b2a_code as beidou_b2a_code
    from .l1_constellation import beidou_b2a_pilot_secondary as beidou_b2a_pilot_secondary
    from .l1_constellation import broadcast_clock_model as broadcast_clock_model
    from .l1_constellation import galileo_e1_code as galileo_e1_code
    from .l1_constellation import galileo_e5_code as galileo_e5_code
    from .l1_constellation import galileo_e5_secondary as galileo_e5_secondary
    from .l1_constellation import glonass_l1of_carrier_hz as glonass_l1of_carrier_hz
    from .l1_constellation import glonass_st_code as glonass_st_code
    from .l1_constellation import gnss_carrier_hz as gnss_carrier_hz
    from .l1_constellation import gnss_signal_source as gnss_signal_source
    from .l1_constellation import gps_l1c_code as gps_l1c_code
    from .l1_constellation import gps_l1c_overlay as gps_l1c_overlay
    from .l1_constellation import gps_l2c_code as gps_l2c_code
    from .l1_constellation import gps_l5_code as gps_l5_code
    from .l1_constellation import sbas_l1_code as sbas_l1_code
    from .l1_constellation import track_gnss as track_gnss
    from .nav_messages import CNAVMessage as CNAVMessage
    from .nav_messages import D1Message as D1Message
    from .nav_messages import FNAVMessage as FNAVMessage
    from .nav_messages import GNAVMessage as GNAVMessage
    from .nav_messages import INAVMessage as INAVMessage
    from .nav_messages import LNAVMessage as LNAVMessage
    from .nav_messages import NavFrame as NavFrame
    from .nav_messages import crc24q as crc24q
    from .nav_messages import decode_cnav as decode_cnav
    from .nav_messages import decode_d1 as decode_d1
    from .nav_messages import decode_fnav as decode_fnav
    from .nav_messages import decode_gnav as decode_gnav
    from .nav_messages import decode_inav as decode_inav
    from .nav_messages import decode_lnav as decode_lnav
    from .nav_messages import glonass_minus_gps_s as glonass_minus_gps_s
    from .nav_messages import merge_ephemeris as merge_ephemeris
    from .sbas import SBASCorrections as SBASCorrections
    from .sbas import SBASL1Message as SBASL1Message
    from .sbas import SBASL5Message as SBASL5Message
    from .sbas import decode_sbas_l1 as decode_sbas_l1
    from .sbas import decode_sbas_l5 as decode_sbas_l5
    from .sbas import igp_location as igp_location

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
_NAMES = {
    "l1_constellation": (
        "GNSS_SIGNALS",
        "GNSSComponent",
        "GNSSSignalSource",
        "GNSSSignalSpec",
        "NavMessage",
        "PseudoRandomSymbols",
        "acquire_gnss",
        "beidou_b1i_code",
        "beidou_b2a_code",
        "beidou_b2a_pilot_secondary",
        "broadcast_clock_model",
        "galileo_e1_code",
        "galileo_e5_code",
        "galileo_e5_secondary",
        "glonass_l1of_carrier_hz",
        "glonass_st_code",
        "gnss_carrier_hz",
        "gnss_signal_source",
        "gps_l1c_code",
        "gps_l1c_overlay",
        "gps_l2c_code",
        "gps_l5_code",
        "sbas_l1_code",
        "track_gnss",
    ),
    "nav_messages": (
        "CNAVMessage",
        "D1Message",
        "FNAVMessage",
        "GNAVMessage",
        "INAVMessage",
        "LNAVMessage",
        "NavFrame",
        "crc24q",
        "decode_cnav",
        "decode_d1",
        "decode_fnav",
        "decode_gnav",
        "decode_inav",
        "decode_lnav",
        "glonass_minus_gps_s",
        "merge_ephemeris",
    ),
    "sbas": ("SBASCorrections", "SBASL1Message", "SBASL5Message", "decode_sbas_l1", "decode_sbas_l5", "igp_location"),
}
_EXPORTS |= {module: (f"{__name__}.{module}", None) for module in _NAMES} | {name: (f"{__name__}.{module}", name) for module, names in _NAMES.items() for name in names}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load GNSS protocol symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
