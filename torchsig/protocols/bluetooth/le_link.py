"""Bluetooth LE link layer: channel map, PDUs, channel selection and beacon payloads.

Bluetooth Core Specification 5.4, Vol 6 Part B: 1.4.1 (channels), 2.3 and 2.4 (PDUs), 4.5.8 (channel selection). Device
addresses are integers as printed (most significant octet first). No link-layer state machine or encryption.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import numpy as np

from torchsig.protocols.bluetooth.le_phy import ADV_ACCESS_ADDRESS

__all__ = [
    "ADV_CHANNELS",
    "ADV_TYPES",
    "T_IFS_S",
    "AuxPointer",
    "ad_structure",
    "adv_pdu",
    "channel_center_hz",
    "connect_ind",
    "csa1_channel",
    "csa2_channels",
    "data_pdu",
    "eddystone_uid",
    "extended_adv_pdu",
    "ibeacon",
    "parse_ad",
    "parse_aux_pointer",
    "random_access_address",
]

T_IFS_S = 150e-6
ADV_CHANNELS = (37, 38, 39)
_ADV_MHZ = {37: 2402, 38: 2426, 39: 2480}
ADV_TYPES = {"ADV_IND": 0, "ADV_DIRECT_IND": 1, "ADV_NONCONN_IND": 2, "SCAN_REQ": 3, "SCAN_RSP": 4, "CONNECT_IND": 5, "ADV_SCAN_IND": 6}
_EXTENDED_TYPE = 7
_ADV_MODES = {"none": 0, "connectable": 1, "scannable": 2}
_DATA_CHANNELS = 37
_PHY_FIELD = {"1M": 0, "2M": 1, "S2": 2, "S8": 2}


def channel_center_hz(channel: int) -> float:
    """RF centre frequency of LE channel index 0-39."""
    if channel in _ADV_MHZ:
        return _ADV_MHZ[channel] * 1e6
    if not 0 <= channel < _DATA_CHANNELS:
        raise ValueError("channel index must be 0-39")
    return (2404 + 2 * channel + (2 if channel > 10 else 0)) * 1e6  # noqa: PLR2004


def _address(value: int) -> bytes:
    return value.to_bytes(6, "little")


def ad_structure(ad_type: int, data: bytes) -> bytes:
    """One advertising data structure (Vol 3 Part C 11): length, type, data."""
    if len(data) > 254:  # noqa: PLR2004
        raise ValueError("AD data is at most 254 octets")
    return bytes([len(data) + 1, ad_type]) + data


def parse_ad(data: bytes) -> list[tuple[int, bytes]]:
    """Split advertising data into ``(type, data)`` pairs; a zero length ends it early."""
    out, i = [], 0
    while i < len(data) and data[i]:
        out.append((data[i + 1], data[i + 2 : i + 1 + data[i]]))
        i += 1 + data[i]
    return out


def adv_pdu(kind: str, address: int, data: bytes = b"", *, random_address: bool = True, csa2: bool = False) -> bytes:
    """Legacy advertising PDU of ``kind`` (a non-directed key of :data:`ADV_TYPES`) from ``address``."""
    if kind not in ("ADV_IND", "ADV_NONCONN_IND", "ADV_SCAN_IND", "SCAN_RSP"):
        raise ValueError(f"unsupported legacy advertising PDU {kind!r}")
    if len(data) > 31:  # noqa: PLR2004
        raise ValueError("legacy advertising data is at most 31 octets")
    header = ADV_TYPES[kind] | (csa2 << 5) | (random_address << 6)
    return bytes([header, 6 + len(data)]) + _address(address) + data


@dataclass(frozen=True)
class AuxPointer:
    """AuxPtr field: ``offset_s`` from the start of the packet holding it to the start of the auxiliary packet.

    The field is rounded down: the auxiliary packet starts within one offset unit after the encoded time.
    """

    channel: int
    offset_s: float
    phy: str = "1M"

    def encode(self) -> bytes:
        """Three octets; offsets below 245.7 ms use 30 us units, longer ones 300 us (Vol 6 Part B 2.3.4.5)."""
        coarse = self.offset_s >= 245.7e-3  # noqa: PLR2004
        units = int(self.offset_s / (300e-6 if coarse else 30e-6) + 1e-6)
        if not 0 <= self.channel < _DATA_CHANNELS or not units * (10 if coarse else 1) >= 10 or units > 0x1FFF:  # noqa: PLR2004
            raise ValueError("aux channel is 0-36 and the offset 300 us to 2.4573 s")
        return (self.channel | coarse << 7 | units << 8 | _PHY_FIELD[self.phy] << 21).to_bytes(3, "little")


def parse_aux_pointer(field: bytes) -> AuxPointer:
    """Inverse of :meth:`AuxPointer.encode` (LE Coded is reported as ``"S8"``)."""
    v = int.from_bytes(field, "little")
    return AuxPointer(v & 0x3F, (v >> 8 & 0x1FFF) * (300e-6 if v >> 7 & 1 else 30e-6), ("1M", "2M", "S8")[v >> 21])


def extended_adv_pdu(
    *,
    address: int | None = None,
    random_address: bool = False,
    set_id: int = 0,
    data_id: int = 0,
    aux: AuxPointer | None = None,
    tx_power_dbm: int | None = None,
    data: bytes = b"",
    mode: str = "none",
) -> bytes:
    """Common Extended Advertising Payload PDU: ADV_EXT_IND when ``aux`` is given on a primary channel, else AUX_ADV_IND.

    ``mode`` is "none", "connectable" or "scannable". The AdvDataInfo field is always present.
    """
    flags, fields = 1 << 3, b""
    if address is not None:
        flags |= 1
        fields += _address(address)
    if not 0 <= set_id < 16 or not 0 <= data_id < 4096:  # noqa: PLR2004
        raise ValueError("set_id is 4 bits and data_id 12 bits")
    fields += (data_id | set_id << 12).to_bytes(2, "little")
    if aux is not None:
        flags |= 1 << 4
        fields += aux.encode()
    if tx_power_dbm is not None:
        flags |= 1 << 6
        fields += tx_power_dbm.to_bytes(1, "little", signed=True)
    payload = bytes([1 + len(fields) | _ADV_MODES[mode] << 6, flags]) + fields + data
    if len(payload) > 255:  # noqa: PLR2004
        raise ValueError("extended advertising payload exceeds 255 octets")
    return bytes([_EXTENDED_TYPE | (random_address << 6), len(payload)]) + payload


def connect_ind(
    initiator: int,
    advertiser: int,
    *,
    access_address: int,
    crc_init: int,
    hop: int,
    interval_s: float = 7.5e-3,
    window_offset_s: float = 0.0,
    window_size_s: float = 1.25e-3,
    timeout_s: float = 1.0,
    channel_map: int = (1 << 37) - 1,
    random_addresses: bool = True,
    csa2: bool = True,
) -> bytes:
    """CONNECT_IND PDU (Vol 6 Part B 2.3.3.1). Times are rounded to the field units (1.25 ms, timeout 10 ms)."""
    if not 5 <= hop <= 16:  # noqa: PLR2004
        raise ValueError("hop must be 5-16")
    units = [round(v / 1.25e-3) for v in (window_size_s, window_offset_s, interval_s)]
    if not 6 <= units[2] <= 3200 or not 1 <= units[0] <= min(8, units[2] - 1) or not 0 <= units[1] <= units[2]:  # noqa: PLR2004
        raise ValueError("connection interval 7.5 ms-4 s, window size 1.25-10 ms and shorter than the interval, window offset within the interval")
    if not max(0.1, 2 * interval_s) <= timeout_s <= 32.0:  # noqa: PLR2004
        raise ValueError("supervision timeout is 100 ms-32 s and at least twice the interval")
    body = _address(initiator) + _address(advertiser) + access_address.to_bytes(4, "little") + crc_init.to_bytes(3, "little")
    body += bytes([units[0]]) + units[1].to_bytes(2, "little") + units[2].to_bytes(2, "little") + bytes(2)
    body += round(timeout_s / 10e-3).to_bytes(2, "little") + channel_map.to_bytes(5, "little") + bytes([hop])
    header = ADV_TYPES["CONNECT_IND"] | (csa2 << 5) | (random_addresses << 6) | (random_addresses << 7)
    return bytes([header, len(body)]) + body


def random_access_address(rng: np.random.Generator) -> int:
    """Connection access address meeting the LE 1M rules of Vol 6 Part B 2.1.2."""
    while True:
        value = int(rng.integers(0, 1 << 32))
        bits = f"{value:032b}"
        changes = [a != b for a, b in pairwise(bits)]
        octets = {value >> s & 0xFF for s in (0, 8, 16, 24)}
        runs_ok = "0000000" not in bits and "1111111" not in bits
        if runs_ok and len(octets) > 1 and (value ^ ADV_ACCESS_ADDRESS).bit_count() > 1 and sum(changes) <= 24 and sum(changes[:5]) >= 2:  # noqa: PLR2004
            return value


def data_pdu(llid: int, payload: bytes = b"", *, sn: int = 0, nesn: int = 0, md: int = 0, cte_info: int | None = None) -> bytes:
    """Data channel PDU. ``llid``: 1 continuation or empty, 2 start of an L2CAP PDU, 3 control. ``cte_info``: CTEInfo octet."""
    if llid not in (1, 2, 3) or len(payload) > 251:  # noqa: PLR2004
        raise ValueError("llid is 1-3 and the payload at most 251 octets")
    header = llid | nesn << 2 | sn << 3 | md << 4 | (cte_info is not None) << 5
    return bytes([header, len(payload)]) + (b"" if cte_info is None else bytes([cte_info])) + payload


def _used_channels(channel_map: int | Iterable[int]) -> list[int]:
    used = [c for c in range(_DATA_CHANNELS) if channel_map >> c & 1] if isinstance(channel_map, int) else sorted(set(channel_map))
    if len(used) < 2 or not 0 <= used[0] <= used[-1] < _DATA_CHANNELS:  # noqa: PLR2004
        raise ValueError("the channel map needs at least two data channels in 0-36")
    return used


def csa1_channel(last_unmapped: int, hop: int, channel_map: int | Sequence[int]) -> tuple[int, int]:
    """Channel Selection Algorithm #1: ``(channel, unmapped channel)`` of the next connection event."""
    used = _used_channels(channel_map)
    unmapped = (last_unmapped + hop) % _DATA_CHANNELS
    return (unmapped if unmapped in used else used[unmapped % len(used)]), unmapped


def _permute(v: int) -> int:
    """Reverse the bits within each of the two octets."""
    return int(f"{v >> 8:08b}"[::-1], 2) << 8 | int(f"{v & 0xFF:08b}"[::-1], 2)


def csa2_channels(access_address: int, counter: int, channel_map: int | Sequence[int], *, subevents: int = 1) -> list[int]:
    """Channel Selection Algorithm #2 for event ``counter``: the event's channel, then those of isochronous subevents."""
    used = _used_channels(channel_map)
    n = len(used)
    channel_id = access_address >> 16 ^ access_address & 0xFFFF

    def mam(a: int) -> int:
        return (17 * a + channel_id) & 0xFFFF

    prn = counter ^ channel_id
    for _ in range(3):
        prn = mam(_permute(prn))
    lu = prn
    prn_e = prn ^ channel_id
    unmapped = prn_e % _DATA_CHANNELS
    index = used.index(unmapped) if unmapped in used else n * prn_e >> 16
    channels = [used[index]]
    d = max(1, min(3, n - 5), min(11, (n - 10) // 2))
    for _ in range(subevents - 1):
        lu = mam(_permute(lu))
        prn_se = lu ^ channel_id
        index = (index + d + (prn_se * (n - 2 * d + 1) >> 16)) % n
        channels.append(used[index])
    return channels


def ibeacon(uuid: bytes, major: int, minor: int, power_at_1m_dbm: int) -> bytes:
    """Advertising data of an iBeacon-format proximity beacon (30 octets)."""
    if len(uuid) != 16:  # noqa: PLR2004
        raise ValueError("uuid must be 16 octets")
    body = b"\x4c\x00\x02\x15" + uuid + major.to_bytes(2, "big") + minor.to_bytes(2, "big") + power_at_1m_dbm.to_bytes(1, "big", signed=True)
    return ad_structure(0x01, b"\x06") + ad_structure(0xFF, body)


def eddystone_uid(namespace: bytes, instance: bytes, power_at_0m_dbm: int) -> bytes:
    """Advertising data of an Eddystone-UID frame (31 octets)."""
    if len(namespace) != 10 or len(instance) != 6:  # noqa: PLR2004
        raise ValueError("namespace is 10 octets and instance 6")
    frame = b"\x00" + power_at_0m_dbm.to_bytes(1, "big", signed=True) + namespace + instance + bytes(2)
    return ad_structure(0x01, b"\x06") + ad_structure(0x03, b"\xaa\xfe") + ad_structure(0x16, b"\xaa\xfe" + frame)
