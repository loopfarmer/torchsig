"""Aviation protocols (Mode-S / ADS-B 1090ES)."""

from .adsb import (
    ADSB_CARRIER_HZ,
    ADSB_CHIP_RATE_HZ,
    ADSB_DF17_FRAME_BITS,
    ADSB1090ESEmitter,
    ADSBConfig,
    decode_adsb_frame,
    encode_adsb_airborne_position,
    encode_adsb_ident,
    mode_s_crc24,
)

__all__ = [
    "ADSB_CARRIER_HZ",
    "ADSB_CHIP_RATE_HZ",
    "ADSB_DF17_FRAME_BITS",
    "ADSB1090ESEmitter",
    "ADSBConfig",
    "decode_adsb_frame",
    "encode_adsb_airborne_position",
    "encode_adsb_ident",
    "mode_s_crc24",
]
