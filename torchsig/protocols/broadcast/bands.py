"""Terrestrial broadcast band plans: channel number <-> frequency, and what each band offers a passive radar.

Channel rasters: US television 47 CFR 73.603 (channels 2-36), US FM 47 CFR 73.201 (channels 201-300), European television VHF
band III (7 MHz) and UHF (8 MHz), Australian UHF (7 MHz), DAB blocks 5A-13F including 10N, 11N, 12N, and ISDB-T UHF in Japan
and Brazil, whose carrier sits 1/7 MHz above the channel centre.

Frequencies are the exact nominal values. ``erp_w``, ``height_m`` and ``polarisation`` describe one strong main transmitter:
``erp_basis`` says whether the power is a regulatory maximum or just a representative round figure chosen for simulation, which
must not be quoted as data about any real station.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from torchsig.protocols.broadcast.atsc1 import ATSC1_SYMBOL_RATE_HZ

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "BROADCAST_BANDS",
    "BroadcastBand",
    "atsc1_pilot_hz",
    "atsc_channel_for_hz",
    "atsc_channel_hz",
    "australia_uhf_channel_hz",
    "bistatic_range_resolution_m",
    "dab_block_for_hz",
    "dab_block_hz",
    "dvbt_uhf_channel_for_hz",
    "dvbt_uhf_channel_hz",
    "dvbt_vhf_channel_hz",
    "isdbt_channel_hz",
    "us_fm_channel_for_hz",
    "us_fm_channel_hz",
]

_C = 299_792_458.0
_US_TV_FIRST = {2: 57.0, 5: 79.0, 7: 177.0, 14: 473.0}  # first channel of each contiguous run: centre [MHz]
_DAB_FIRST = {5: 174.928, 6: 181.936, 7: 188.928, 8: 195.936, 9: 202.928, 10: 209.936, 11: 216.928, 12: 223.936}  # block A [MHz]
_DAB_BLOCKS_KHZ = {f"{n}{'ABCD'[i]}": round(first * 1e3) + 1712 * i for n, first in _DAB_FIRST.items() for i in range(4)}
_DAB_BLOCKS_KHZ |= {"10N": 210096, "11N": 217088, "12N": 224096}
_DAB_BLOCKS_KHZ |= {"13A": 230784, "13B": 232496, "13C": 234208, "13D": 235776, "13E": 237488, "13F": 239200}


def _check(channel: int, low: int, high: int, what: str) -> None:
    if channel != int(channel) or not low <= channel <= high:
        raise ValueError(f"{what} channels are {low}-{high}, got {channel}")


def _nearest(frequency_hz: float, table: dict, width_hz: float, what: str) -> int | str:
    """Entry whose centre is closest; the frequency must lie inside that channel."""
    name = min(table, key=lambda key: abs(table[key] - frequency_hz))
    if abs(table[name] - frequency_hz) > width_hz / 2:
        raise ValueError(f"{frequency_hz / 1e6:.3f} MHz is in no {what} channel")
    return name


def atsc_channel_hz(channel: int) -> float:
    """Centre frequency [Hz] of US television channel 2-36 (6 MHz wide, gaps at 72-76, 88-174 and 216-470 MHz)."""
    _check(channel, 2, 36, "US television")
    first = max(n for n in _US_TV_FIRST if n <= channel)
    return (_US_TV_FIRST[first] + 6.0 * (channel - first)) * 1e6


def atsc_channel_for_hz(frequency_hz: float) -> int:
    """US television channel containing a frequency."""
    return int(_nearest(frequency_hz, {n: atsc_channel_hz(n) for n in range(2, 37)}, 6e6, "US television"))


def atsc1_pilot_hz(channel: int) -> float:
    """Nominal 8-VSB pilot frequency [Hz]: a quarter of the symbol rate below the channel centre."""
    return atsc_channel_hz(channel) - ATSC1_SYMBOL_RATE_HZ / 4.0


def us_fm_channel_hz(channel: int) -> float:
    """Centre frequency [Hz] of US FM channel 201-300 (88.1-107.9 MHz, 200 kHz raster)."""
    _check(channel, 201, 300, "US FM")
    return 88.1e6 + 200e3 * (channel - 201)


def us_fm_channel_for_hz(frequency_hz: float) -> int:
    """US FM channel containing a frequency."""
    return int(_nearest(frequency_hz, {n: us_fm_channel_hz(n) for n in range(201, 301)}, 200e3, "US FM"))


def dvbt_uhf_channel_hz(channel: int) -> float:
    """Centre frequency [Hz] of European UHF channel 21-69 (8 MHz); 49 and above were reassigned to mobile services."""
    _check(channel, 21, 69, "European UHF")
    return (474.0 + 8.0 * (channel - 21)) * 1e6


def dvbt_uhf_channel_for_hz(frequency_hz: float) -> int:
    """European UHF channel containing a frequency."""
    return int(_nearest(frequency_hz, {n: dvbt_uhf_channel_hz(n) for n in range(21, 70)}, 8e6, "European UHF"))


def dvbt_vhf_channel_hz(channel: int) -> float:
    """Centre frequency [Hz] of European band III channel E5-E12 (7 MHz)."""
    _check(channel, 5, 12, "European VHF band III")
    return (177.5 + 7.0 * (channel - 5)) * 1e6


def australia_uhf_channel_hz(channel: int) -> float:
    """Centre frequency [Hz] of Australian UHF channel 28-51 (7 MHz)."""
    _check(channel, 28, 51, "Australian UHF")
    return (529.5 + 7.0 * (channel - 28)) * 1e6


def dab_block_hz(block: str) -> float:
    """Centre frequency [Hz] of a DAB band III block such as ``"5A"``."""
    if block not in _DAB_BLOCKS_KHZ:
        raise ValueError(f"unknown DAB block {block!r}")
    return _DAB_BLOCKS_KHZ[block] * 1e3


def dab_block_for_hz(frequency_hz: float) -> str:
    """DAB block with the closest centre; the frequency must lie within its 1.536 MHz ensemble."""
    return str(_nearest(frequency_hz, {name: khz * 1e3 for name, khz in _DAB_BLOCKS_KHZ.items()}, 1.536e6, "DAB"))


def isdbt_channel_hz(channel: int, region: str = "japan") -> float:
    """ISDB-T carrier [Hz] of UHF channel 13-52 (``japan``) or 14-51 (``brazil``): channel centre plus 1/7 MHz."""
    ranges = {"japan": (13, 52), "brazil": (14, 51)}
    if region not in ranges:
        raise ValueError("region must be 'japan' or 'brazil'")
    _check(channel, *ranges[region], f"ISDB-T {region}")
    return (473.0 + 1.0 / 7.0 + 6.0 * (channel - ranges[region][0])) * 1e6


def bistatic_range_resolution_m(bandwidth_hz: float, bistatic_angle_rad: float | None = None) -> float:
    """Resolution of a passive radar [m]: ``c/B`` in bistatic range (path difference), or the equivalent target spacing.

    With ``bistatic_angle_rad`` the result is ``c / (2 B cos(beta/2))`` along the bisector; it diverges towards forward scatter.
    """
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth must be positive")
    if bistatic_angle_rad is None:
        return _C / bandwidth_hz
    if not 0 <= bistatic_angle_rad < math.pi:
        raise ValueError("bistatic angle must be in [0, pi)")
    return _C / (2.0 * bandwidth_hz * math.cos(bistatic_angle_rad / 2.0))


@dataclass(frozen=True)
class BroadcastBand:
    """One service in one band; ``channel_hz(name)`` gives the centre of each entry of ``channels``."""

    name: str
    region: str
    system: str
    channels: tuple[int | str, ...]
    channel_hz: Callable[..., float]
    channel_width_hz: float
    bandwidth_hz: float
    """Bandwidth occupied by the signal, which sets the range resolution."""
    erp_w: float
    erp_basis: str
    height_m: float
    """Antenna height above average terrain."""
    polarisation: str
    source: str
    """Waveform class in :mod:`torchsig.protocols.broadcast`."""

    @property
    def low_hz(self) -> float:
        """Lowest channel edge."""
        return min(self.channel_hz(c) for c in self.channels) - self.channel_width_hz / 2

    @property
    def high_hz(self) -> float:
        """Highest channel edge."""
        return max(self.channel_hz(c) for c in self.channels) + self.channel_width_hz / 2

    @property
    def range_resolution_m(self) -> float:
        """Bistatic range resolution ``c/B`` [m]."""
        return bistatic_range_resolution_m(self.bandwidth_hz)


_FCC_TV = "maximum of 47 CFR 73.614 at this height"
_NOMINAL = "representative value"
_ATSC1_BW = ATSC1_SYMBOL_RATE_HZ / 2.0  # between the half-power points of the root-raised-cosine edges
_DVBT_CARRIERS = 6816  # between the outermost 8k carriers; spacing = channel width / 7168
_US_UHF = tuple(range(14, 37))

BROADCAST_BANDS: dict[str, BroadcastBand] = {
    band.name: band
    for band in (
        # FM: programme dependent; ~100 kHz for busy stereo programme and far less in speech pauses
        BroadcastBand("fm_us", "US", "FM stereo + RDS", tuple(range(201, 301)), us_fm_channel_hz, 200e3, 100e3, 100e3, "class C maximum, 47 CFR 73.211", 600.0, "circular", "FmStereoSource"),
        BroadcastBand("hd_radio_us", "US", "HD Radio hybrid", tuple(range(201, 301)), us_fm_channel_hz, 200e3, 396.8e3, 100e3, "class C maximum, 47 CFR 73.211 (analogue host)", 600.0, "circular", "HdRadioSource"),
        BroadcastBand("dab_band3", "Europe", "DAB", tuple(_DAB_BLOCKS_KHZ), dab_block_hz, 1.712e6, 1.536e6, 10e3, _NOMINAL, 200.0, "vertical", "DabSource"),
        BroadcastBand("dvbt_vhf_eu", "Europe", "DVB-T 7 MHz", tuple(range(5, 13)), dvbt_vhf_channel_hz, 7e6, _DVBT_CARRIERS * 7e6 / 7168, 50e3, _NOMINAL, 300.0, "horizontal", "DvbtSource"),
        BroadcastBand("dvbt_uhf_eu", "Europe", "DVB-T 8 MHz", tuple(range(21, 49)), dvbt_uhf_channel_hz, 8e6, _DVBT_CARRIERS * 8e6 / 7168, 100e3, _NOMINAL, 300.0, "horizontal", "DvbtSource"),
        BroadcastBand("dvbt_uhf_au", "Australia", "DVB-T 7 MHz", tuple(range(28, 52)), australia_uhf_channel_hz, 7e6, _DVBT_CARRIERS * 7e6 / 7168, 200e3, _NOMINAL, 300.0, "horizontal", "DvbtSource"),
        BroadcastBand("atsc_vhf_low", "US", "ATSC 1.0 8-VSB", tuple(range(2, 7)), atsc_channel_hz, 6e6, _ATSC1_BW, 45e3, _FCC_TV + ", zones II and III", 305.0, "horizontal", "Atsc1Source"),
        BroadcastBand("atsc_vhf_high", "US", "ATSC 1.0 8-VSB", tuple(range(7, 14)), atsc_channel_hz, 6e6, _ATSC1_BW, 160e3, _FCC_TV + ", zones II and III", 305.0, "horizontal", "Atsc1Source"),
        BroadcastBand("atsc_uhf", "US", "ATSC 1.0 8-VSB", _US_UHF, atsc_channel_hz, 6e6, _ATSC1_BW, 1e6, _FCC_TV, 365.0, "horizontal", "Atsc1Source"),
        BroadcastBand("atsc3_uhf", "US", "ATSC 3.0", _US_UHF, atsc_channel_hz, 6e6, 6912 * 843.75, 1e6, _FCC_TV, 365.0, "elliptical", "Atsc3Source"),
        BroadcastBand("isdbt_uhf_jp", "Japan", "ISDB-T", tuple(range(13, 53)), isdbt_channel_hz, 6e6, 39e6 / 7, 50e3, _NOMINAL, 300.0, "horizontal", "IsdbtSource"),
    )
}
