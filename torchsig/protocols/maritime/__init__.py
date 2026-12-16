"""Maritime protocols (ITU-R M.1371 AIS GMSK)."""

from .ais import (
    AIS_BAUD_RATE_HZ,
    AIS_CARRIER_HZ,
    AISConfig,
    AISGMSKEmitter,
    ais_crc16,
    bits_to_nmea_aivdm,
    decode_ais_frame,
    encode_ais_type1_bits,
)

__all__ = [
    "AIS_BAUD_RATE_HZ",
    "AIS_CARRIER_HZ",
    "AISConfig",
    "AISGMSKEmitter",
    "ais_crc16",
    "bits_to_nmea_aivdm",
    "decode_ais_frame",
    "encode_ais_type1_bits",
]
