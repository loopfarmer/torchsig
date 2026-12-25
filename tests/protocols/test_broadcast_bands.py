"""Band plans against published channel frequencies and power limits."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import pytest

from torchsig.protocols import broadcast
from torchsig.protocols.broadcast import bands

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("function", "channel", "mhz"),
    [
        (bands.atsc_channel_hz, 2, 57.0),
        (bands.atsc_channel_hz, 4, 69.0),
        (bands.atsc_channel_hz, 5, 79.0),
        (bands.atsc_channel_hz, 7, 177.0),
        (bands.atsc_channel_hz, 13, 213.0),
        (bands.atsc_channel_hz, 14, 473.0),
        (bands.atsc_channel_hz, 36, 605.0),
        (bands.us_fm_channel_hz, 201, 88.1),
        (bands.us_fm_channel_hz, 300, 107.9),
        (bands.dvbt_uhf_channel_hz, 21, 474.0),
        (bands.dvbt_uhf_channel_hz, 48, 690.0),
        (bands.dvbt_vhf_channel_hz, 5, 177.5),
        (bands.dvbt_vhf_channel_hz, 12, 226.5),
        (bands.australia_uhf_channel_hz, 28, 529.5),
        (bands.australia_uhf_channel_hz, 51, 690.5),
        (bands.isdbt_channel_hz, 13, 473.142857),
        (bands.isdbt_channel_hz, 52, 707.142857),
        (bands.dab_block_hz, "5A", 174.928),
        (bands.dab_block_hz, "9C", 206.352),
        (bands.dab_block_hz, "10N", 210.096),
        (bands.dab_block_hz, "12D", 229.072),
        (bands.dab_block_hz, "13D", 235.776),
        (bands.dab_block_hz, "13F", 239.200),
    ],
)
def test_known_channel_frequencies(function: Callable, channel: int | str, mhz: float) -> None:
    assert function(channel) == pytest.approx(mhz * 1e6, abs=0.5)


def test_channel_lookup_inverts_the_raster() -> None:
    pairs = (
        (bands.atsc_channel_for_hz, bands.atsc_channel_hz, range(2, 37)),
        (bands.us_fm_channel_for_hz, bands.us_fm_channel_hz, range(201, 301)),
        (bands.dvbt_uhf_channel_for_hz, bands.dvbt_uhf_channel_hz, range(21, 70)),
        (bands.dab_block_for_hz, bands.dab_block_hz, bands.BROADCAST_BANDS["dab_band3"].channels),
    )
    for inverse, forward, channels in pairs:
        assert [inverse(forward(c)) for c in channels] == list(channels)
    assert bands.atsc_channel_for_hz(470.309441e6) == 14
    for hz in (74e6, 100e6, 300e6, 700e6):
        with pytest.raises(ValueError):
            bands.atsc_channel_for_hz(hz)


def test_channels_outside_the_plan_are_rejected() -> None:
    for function, channel in ((bands.atsc_channel_hz, 37), (bands.atsc_channel_hz, 1), (bands.dvbt_vhf_channel_hz, 13), (bands.dab_block_hz, "14A"), (bands.us_fm_channel_hz, 200.5)):
        with pytest.raises(ValueError):
            function(channel)


def test_dab_blocks_keep_the_guard_bands_of_the_plan() -> None:
    """1.536 MHz ensembles never overlap, except the N blocks that replace their A neighbours."""
    centres = sorted(bands.dab_block_hz(b) for b in bands.BROADCAST_BANDS["dab_band3"].channels if not str(b).endswith("N"))
    gaps = [b - a - 1.536e6 for a, b in itertools.pairwise(centres)]
    assert len(centres) == 38
    assert min(gaps) == pytest.approx(32e3)  # 13C-13D, the narrowest gap of the plan
    assert sorted(gaps)[1] == pytest.approx(176e3)
    assert all(hz % 16e3 == 0 for hz in centres)  # 16 kHz raster


def test_pilot_frequency_and_range_resolution() -> None:
    assert bands.atsc1_pilot_hz(14) == pytest.approx(470.309441e6, abs=1.0)
    assert bands.bistatic_range_resolution_m(1.536e6) == pytest.approx(195.2, abs=0.05)
    mono = bands.bistatic_range_resolution_m(7.61e6, 0.0)
    assert mono == pytest.approx(299792458.0 / 7.61e6 / 2)
    assert bands.bistatic_range_resolution_m(7.61e6, math.radians(120.0)) == pytest.approx(2 * mono)
    with pytest.raises(ValueError):
        bands.bistatic_range_resolution_m(1e6, math.pi)


def test_band_table_is_consistent() -> None:
    edges = {
        "fm_us": (88, 108), "atsc_vhf_low": (54, 88), "atsc_vhf_high": (174, 216), "atsc_uhf": (470, 608),
        "dvbt_uhf_eu": (470, 694), "dvbt_vhf_eu": (174, 230), "dvbt_uhf_au": (526, 694),
    }  # fmt: skip
    for name, (low, high) in edges.items():
        band = bands.BROADCAST_BANDS[name]
        assert (band.low_hz / 1e6, band.high_hz / 1e6) == pytest.approx((low, high))
    for band in bands.BROADCAST_BANDS.values():
        assert hasattr(broadcast, band.source)
    assert bands.BROADCAST_BANDS["dvbt_uhf_eu"].range_resolution_m == pytest.approx(39.4, abs=0.05)
    assert bands.BROADCAST_BANDS["dab_band3"].bandwidth_hz == broadcast.DabConfig().occupied_bandwidth_hz
    assert bands.BROADCAST_BANDS["dvbt_uhf_eu"].bandwidth_hz == pytest.approx(broadcast.DvbtConfig().occupied_bandwidth_hz, abs=5e3)
    assert bands.BROADCAST_BANDS["atsc3_uhf"].bandwidth_hz == pytest.approx(broadcast.Atsc3Config().occupied_bandwidth_hz, abs=5e3)
    assert bands.BROADCAST_BANDS["isdbt_uhf_jp"].bandwidth_hz == pytest.approx(broadcast.IsdbtConfig().occupied_bandwidth_hz, abs=5e3)
