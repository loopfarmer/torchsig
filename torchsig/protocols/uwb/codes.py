"""HRP UWB ternary code tables, channel plan and the scrambler (IEEE Std 802.15.4 clause 16, 4z amendment).

Sequences are written ``+ 0 -`` in transmission order. Table values were checked two ways: every preamble code has a
perfect periodic autocorrelation (the defining Ipatov property), and full packets built from them equal the IEEE
P802.15-20-0002-01-004z test vectors chip for chip (see the tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CHANNELS", "CHIP_RATE_HZ", "PREAMBLE_CODES", "SFD_SEQUENCES", "UwbChannelPlan", "code_allowed", "preamble_code", "scrambler_bits", "sfd_sequence"]

CHIP_RATE_HZ = 499.2e6  # peak PRF


@dataclass(frozen=True)
class UwbChannelPlan:
    """One 499.2 MHz channel: centre frequency and the preamble codes the standard assigns to it (length 31)."""

    center_hz: float
    codes31: tuple[int, int]


CHANNELS: dict[int, UwbChannelPlan] = {
    5: UwbChannelPlan(6489.6e6, (3, 4)),
    6: UwbChannelPlan(6988.8e6, (5, 6)),
    8: UwbChannelPlan(7488.0e6, (1, 2)),
    9: UwbChannelPlan(7987.2e6, (3, 4)),
}

# Length 31: codes 1-8; length 127: codes 9-24 (13-16 and 21-24 for dynamic preamble selection); length 91: codes 25-32 (HPRF).
PREAMBLE_CODES: dict[int, str] = {
    1: "-0000+0-0+++0+-000+-+++00-+0-00",
    2: "0+0+-0+0+000-++0-+---00+00++000",
    3: "-+0++000-+-++00++0+00-0000-0+0-",
    4: "0000+-00-00-++++0+-+000+0-0++0-",
    5: "-0+-00+++-+000-+0+++0-0+0000-00",
    6: "++00+00---+-0++-000+0+0-+0+0000",
    7: "+0000+-0+0+00+000+0++---0-+00-+",
    8: "0+00-0-0++0000--+00-+0++-++0+00",
    9: "+00+000-0--00--+0+0+00-+-++0+0000++-000+00-00--0-+0+0--0-+++0++000+-0+00-0++-0+++00-+00+0+0-0++-+--+000000+00000-+0000-0-000--+",
    10: "++00+0-+00+00+000000-000-00--000-0+-+0-0+-0-+00000+-00++0-0+00--+00++-+0+-0+0000-0-0-0-++-+0+00+0+000-+0+++000----+++0000+++0--",
    11: "-+-0000+00--00000-0+0+0+-0+00+00+0-00-+++00+000-+0+0-0000+++++-+0+--0+-0++--0-000+0-+00+0+----000-000000-+00+-0++000++-00++-0-0",
    12: "-+0++000000-0+0-+0---+-++00-+0++0+0+0+000-00-00-+00+-++000-+-0-++0-0++++0-00-0++00+0+00++-00+000+-000-0--+0000-0000--0+00000+--",
    13: "+000--0000--++0-++++0-0++0+0-00-+0++00++-0++0+-+0-00+00-0--000-+-00+0000-0++-00000+-0-000000-00-+-++-+000-0+0+0+++-00--00+0+000",
    14: "+000++0-0+0-00+-0-+0-00+0+0000+0+-0000++00+0+++++-+0-0+-0--+0++--000---0+000+0+0-+-000000+-+-0--00++000-00+00++-00--++-00-00000",
    15: "0+-00+0-000-++0000---++000+0+-0-+00-+000--0-00--0--+++-+0-++00+-++0+00000+0-0+++-00+00+000-0000+00--+0++0+0+0-00-0-+-0+0++00000",
    16: "++0000+000+00+--0+-++0-000--00+-0+00++000+++00+0+0-0-+-0-0+00+00+0++----+00++--+0+-0--+000000-0-0000-+0--00+00000+-++000-0-+0+0",
    17: "+--000-0-0000+-00000+000000+--+-++0-0+0+00+-00+++0-++0-00+0-+000++0+++-0--0+0+-0--00-00+000-++0000+0++-+-00+0+0+--00--0-000+00+",
    18: "--0+++0000+++----000+++0+-000+0+00+0+-++-0-0-0-0000+0-+0+-++00+--00+0-0++00-+00000+-0-+0-0+-+0-000--00-000-000000+00+00+-0+00++",
    19: "-0-++00-++000++0-+00+-000000-000----+0+00+-0+000-0--++0-+0--+0+-+++++0000-0+0+-000+00+++-00-0+00+00+0-+0+0+0-00000--00+0000-+-0",
    20: "--+00000+0--0000-0000+--0-000-+000+00-++00+0+00++0-00-0++++0-0++-0-+-000++-+00+-00-00-000+0+0+0++0+-00++-+---0+-0+0-000000++0+-",
    21: "+0+00--00-+++0+0+0-000+-++-+-00-000000-0-+00000-++0-0000+00-+-000--0-00+00-0+-+0++0-++00++0+-00-0+0++0-0++++-0++--0000--000+000",
    22: "0-00-++--00-++00+00-000++00--0-+-+000000-+-0+0+000+0---000--++0+--0-+0-0+-+++++0+00++0000-+0+0000+0+00-0+-0-+00-0+0-0++000+0000",
    23: "000++0+0-+-0-00-0+0+0++0+--00+0000-000+00+00-+++0-0+00000+0++-+00++-0+-+++--0--00-0--000+-00+-0-+0+000++---0000++-000-0+00-+000",
    24: "+0+-0-000++-+00000+00--0+-0000-0-000000+--0-+0+--++00+----++0+00+00+0-0-+-0-0+0+00+++000++00+0-+00--000-0++-+0--+00+000+0000++0",
    25: "-0++++--+--+-++++-+---++--++++++-++-+00+--+0--+0+++++--+++--0--0+-+----0-+-+-+0+--++-+-+++0",
    26: "++0+-+---+++++-+-++--+--++---+-0+++0-++++-+0+0--0+-++-++++++--+-++00+++--0+-----+-0+-+-+---",
    27: "+++--+++---+-+-0-+--0++-+-+0-++++++++++--+--++-++0++-+-+--+--+++---0-+++-0+00---++-+--0-++0",
    28: "+++++--+++-++---+-+--0++---+-+0+-----+0+++--+-+--+-++-++++0-0-++00+-+++-++-+0-+0--+---+++0+",
    29: "+-0--+-++--0++00++-++-----++++++-0+--+-++--+-+++--+++++++-+++0+-+-0-0-++---+0---++0-+-+-++-",
    30: "-++0--0++-00--++-++-+--+++++---+++-+-0+-+-+0+++++-+++-+++-+0------++-++-+0----+-+-0+0+-+++-",
    31: "-+-++0+++--++-0++00--++--+++-+------0+++-+++++--+-++---+-+---+-+0-+--0+0+-++-++0+-+--0+++++",
    32: "-+++++++++++---+-++--++00-+-+0-+-0-++--+++-+++0--0++-+-+-0---++-0----++++-+-0+0-+-++-++--+-",
}

# Key: phyHrpUwbSfdSelector 0-4 (0 is the short 802.15.4a SFD); "long" is the 64-symbol 110 kb/s SFD.
SFD_SEQUENCES: dict[int | str, str] = {
    0: "0+0-+00-",
    1: "--+-",
    2: "---+--+-",
    3: "-----++--+-+--+-",
    4: "-------+--+--+-+-+---++---+-++--",
    "long": "0+0-+00-0+0-+00--00+0-0+0+000-0-0-00+0--0-+0000++00---+-++0000++",
}

_LFSR_LEN = 15
_CODES_WIDEBAND_ONLY = frozenset({7, 8, *range(17, 21)})
_LEN31_CODES = range(1, 9)


def _ternary(text: str) -> np.ndarray:
    return np.array(["-0+".index(c) - 1 for c in text], dtype=np.int8)


def preamble_code(index: int) -> np.ndarray:
    """Ternary preamble code ``index`` (1-32) as int8 values in {-1, 0, 1}."""
    if index not in PREAMBLE_CODES:
        raise ValueError(f"preamble code index must be 1-32, got {index}")
    return _ternary(PREAMBLE_CODES[index])


def code_allowed(index: int, channel: int) -> bool:
    """Whether the standard permits preamble code ``index`` on 499.2 MHz-wide ``channel``."""
    if index in _LEN31_CODES:
        return index in CHANNELS[channel].codes31
    return index in PREAMBLE_CODES and index not in _CODES_WIDEBAND_ONLY


def sfd_sequence(selector: int | str) -> np.ndarray:
    """Ternary SFD (one value per preamble symbol)."""
    if selector not in SFD_SEQUENCES:
        raise ValueError(f"unknown SFD {selector!r}; choose from {list(SFD_SEQUENCES)}")
    return _ternary(SFD_SEQUENCES[selector])


def scrambler_bits(code_index: int, count: int) -> np.ndarray:
    """First ``count`` outputs of the time-hopping / polarity scrambler ``1 + D^14 + D^15`` (802.15.4, 16.3.2).

    The 15-bit state is the first 15 non-zero elements of the preamble code with ``-1`` read as 0.
    """
    code = preamble_code(code_index)
    buf = np.empty(_LFSR_LEN + max(int(count), 0), dtype=np.uint8)
    buf[:_LFSR_LEN] = code[code != 0][:_LFSR_LEN] > 0
    for a in range(_LFSR_LEN, buf.size, _LFSR_LEN - 1):  # s[n] = s[n-14] ^ s[n-15]: 14 outputs per step
        b = min(a + _LFSR_LEN - 1, buf.size)
        buf[a:b] = buf[a - 14 : b - 14] ^ buf[a - 15 : b - 15]
    return buf[_LFSR_LEN:]
