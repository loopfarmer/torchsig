"""Satellite protocols (Iridium L-band Ring Alert)."""

from .iridium import (
    IRIDIUM_RA_CARRIER_HZ,
    IRIDIUM_SYMBOL_RATE_HZ,
    IridiumRingAlertConfig,
    IridiumRingAlertEmitter,
    decode_iridium_ring_alert,
)

__all__ = [
    "IRIDIUM_RA_CARRIER_HZ",
    "IRIDIUM_SYMBOL_RATE_HZ",
    "IridiumRingAlertConfig",
    "IridiumRingAlertEmitter",
    "decode_iridium_ring_alert",
]
