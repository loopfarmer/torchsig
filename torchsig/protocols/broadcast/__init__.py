"""Broadcast transmitters: AM, stereo FM+RDS, HD Radio, DAB, DVB-T, ATSC 1.0, ATSC 3.0, ISDB-T and DRM, plus band plans."""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter, AMBroadcastMode
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter, rds_crc10

_MODULES = {
    "atsc1": ("ATSC1_PILOT_OFFSET_HZ", "ATSC1_SYMBOL_RATE_HZ", "Atsc1Config", "Atsc1Source", "demodulate_atsc1", "modulate_atsc1"),
    "atsc3": ("Atsc3Config", "Atsc3Source", "atsc3_bootstrap", "demodulate_atsc3", "modulate_atsc3"),
    "bands": ("BROADCAST_BANDS", "BroadcastBand", "atsc1_pilot_hz", "atsc_channel_for_hz", "atsc_channel_hz", "australia_uhf_channel_hz", "bistatic_range_resolution_m", "dab_block_for_hz", "dab_block_hz", "dvbt_uhf_channel_for_hz", "dvbt_uhf_channel_hz", "dvbt_vhf_channel_hz", "isdbt_channel_hz", "us_fm_channel_for_hz", "us_fm_channel_hz"),
    "dab": ("DAB_SAMPLE_RATE_HZ", "DabConfig", "DabSource", "DabSubchannel", "demodulate_dab", "modulate_dab"),
    "drm": ("DrmConfig", "DrmSource", "demodulate_drm", "modulate_drm"),
    "dvbt": ("DvbtConfig", "DvbtSource", "demodulate_dvbt", "modulate_dvbt"),
    "hd_radio": ("HD_RADIO_SAMPLE_RATE_HZ", "FmStereoSource", "HdRadioConfig", "HdRadioSource", "demodulate_hd_radio", "modulate_hd_radio"),
    "isdbt": ("ISDBT_SAMPLE_RATE_HZ", "IsdbtConfig", "IsdbtLayer", "IsdbtSource", "demodulate_isdbt", "modulate_isdbt"),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names}

__all__ = ["AMBroadcastConfig", "AMBroadcastEmitter", "AMBroadcastMode", "FMRDSConfig", "FMRDSStereoEmitter", "rds_crc10", *_EXPORTS]  # noqa: PLE0604


def __getattr__(name: str) -> Any:
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    return lazy_dir(globals(), _EXPORTS)
