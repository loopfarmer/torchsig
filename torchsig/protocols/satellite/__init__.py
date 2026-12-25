"""Satellite downlinks: weather (APT, HRPT, LRPT, HRIT), Orbcomm, Iridium, CubeSat and Starlink-like transmitters.

Every service has a random-access ``WaveformSource`` (``torchsig.world.contracts``), the transmitted contents as truth and
a receiver that recovers them. ``catalog`` lists carriers, power and implementation status.
"""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_NAMES = {
    "apt": ("APTSource", "apt_lines", "decode_apt", "synthetic_scene"),
    "catalog": ("SATELLITE_DOWNLINKS", "SatelliteDownlink"),
    "ccsds": ("PSKStreamSource", "SpacePacket", "decode_concatenated", "encode_concatenated", "receive_psk"),
    "cubesat": ("AX25Frame", "afsk_source", "ax25_bits", "ax25_decode", "ax100_decode", "ax100_encode", "gfsk_source", "receive_afsk", "receive_gfsk"),
    "hrit": ("LRITFile", "hrit_source", "lrit_image_file", "lrit_text_file", "receive_hrit"),
    "hrpt": ("HRPTSource", "ahrpt_images", "ahrpt_packets", "ahrpt_source", "hrpt_frames", "receive_ahrpt", "receive_hrpt"),
    "iridium": ("IRIDIUM_RA_CARRIER_HZ", "IRIDIUM_SYMBOL_RATE_HZ", "IridiumRingAlertConfig", "IridiumRingAlertEmitter", "decode_iridium_ring_alert"),
    "iridium_schedule": ("IRIDIUM_SIMPLEX_CENTER_HZ", "IridiumSimplexSource", "iridium_fleet", "receive_iridium_ring_alerts"),
    "lrpt": ("lrpt_images", "lrpt_source", "receive_lrpt"),
    "orbcomm": ("ORBCOMM_CHANNELS_HZ", "OrbcommEphemeris", "orbcomm_ephemerides", "orbcomm_frames", "orbcomm_source", "receive_orbcomm"),
    "starlink_dl": ("STARLINK_SAMPLE_RATE_HZ", "StarlinkSource", "StarlinkToneSource", "starlink_channel_hz", "track_starlink"),
}
_EXPORTS = {module: (f"{__name__}.{module}", None) for module in _NAMES} | {name: (f"{__name__}.{module}", name) for module, names in _NAMES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load downlink modules and symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
