"""Bluetooth LE to UWB hand-off: a tag is discovered over LE, agrees a UWB session, then exchanges ranging frames.

The builder walks the message sequence in event order. Every transmission is scheduled in the sending device's OWN clock:
as an offset from something that device received, or from its own earlier events. It returns, per device and radio band,
bursts ``(start_index, iq, freq_offset_hz)`` where sample ``start_index`` is radiated when that device's clock reads
``start_index / sample_rate_hz``, which are the constructor arguments of a burst waveform source, plus truth. In a world
scene give each transmitter and receiver the trajectory and clock of its :class:`Device`, capture a short window around
:meth:`HandoffSession.arrival_reading_s`, and leave out the receiving device's own transmitters: radios are half duplex and
the scene refuses a link shorter than a wavelength.

Discovery is either a legacy advertisement answered by a connection (CONNECT_IND, then LL data PDUs carrying ATT writes) or
an extended advertisement (ADV_EXT_IND pointing to AUX_ADV_IND). UWB follows FiRa-LIKE blocks of 2400 RSTU slots: it uses
the public slot and block vocabulary, but message formats, session-parameter encoding and STS counters are this module's own
and are not interoperable with FiRa or CCC devices.

Limits: propagation used for scheduling is line of sight at the geometry given; receive instants used to schedule replies
and to fill report fields are the true ones rounded to the ranging counter, not estimates from received IQ; no packet loss,
no retransmission, no LE encryption (so the parameters are sent in clear), ATT_MTU taken as already raised above 23 octets; LE and UWB share one oscillator per device.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np

from torchsig.protocols.bluetooth.le_link import (
    ADV_CHANNELS,
    T_IFS_S,
    AuxPointer,
    ad_structure,
    adv_pdu,
    channel_center_hz,
    connect_ind,
    csa2_channels,
    data_pdu,
    extended_adv_pdu,
    random_access_address,
)
from torchsig.protocols.bluetooth.le_phy import LePacket, le_air_time_s, modulate_le
from torchsig.protocols.uwb.codes import CHIP_RATE_HZ, SFD_SEQUENCES
from torchsig.protocols.uwb.fec import fcs16
from torchsig.protocols.uwb.phy import HrpConfig, modulate
from torchsig.protocols.uwb.ranging import RANGING_COUNTER_HZ, SPEED_OF_LIGHT, ds_twr, quantize_timestamp, ss_twr
from torchsig.sessions.clock import derive_seed

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from torchsig.world.contracts import Trajectory

__all__ = [
    "BLE_CARRIER_HZ",
    "RSTU_S",
    "Device",
    "HandoffSession",
    "RadioBursts",
    "SessionEvent",
    "UwbSessionParameters",
    "build_handoff_session",
    "mac_frame",
    "twr_ranges",
]

BLE_CARRIER_HZ = 2441e6  # centre of the 2402-2480 MHz channel set
RSTU_S = 416 / CHIP_RATE_HZ
METHODS = ("ds-twr", "ss-twr", "ul-tdoa", "dl-tdoa")
_MESSAGE = {"poll": 1, "response": 2, "final": 3, "report": 4, "blink": 5, "dl-anchor": 6}
_TEST_COMPANY = b"\xff\xff"  # company identifier 0xFFFF, reserved for tests
_L2CAP_ATT = 0x0004
_ATT_WRITE_COMMAND, _ATT_NOTIFICATION = 0x52, 0x1B
_LL_FRAGMENT = 27
_AUX_OFFSET_S = 3e-3
_PARAMETER_FORMAT = "<IBBBBHHHHHBHHHBBBHBBB"
_SFD_KEYS = tuple(SFD_SEQUENCES)


class _Clock(Protocol):
    def error_s(self, t_s: np.ndarray) -> np.ndarray:
        """Clock reading minus true time."""


@dataclass(frozen=True)
class Device:
    """A radio device. ``position_m`` is a Cartesian position, a function of true time returning one, or a world trajectory.

    All devices of a session must use the same Cartesian frame. ``clock`` needs ``error_s(t)`` (reading minus true time); ``None`` is a perfect clock.
    """

    name: str
    position_m: Sequence[float] | Callable[[float], Sequence[float]] | Trajectory
    clock: _Clock | None = None

    def position(self, t_s: float) -> np.ndarray:
        """Position at true time ``t_s``."""
        if hasattr(self.position_m, "state_ecef"):
            return self.position_m.state_ecef(np.array([t_s]))[0][0]
        return np.asarray(self.position_m(t_s) if callable(self.position_m) else self.position_m, dtype=np.float64)

    def reading(self, t_s: float) -> float:
        """Clock reading at true time ``t_s``."""
        return t_s if self.clock is None else t_s + float(np.asarray(self.clock.error_s(np.array([t_s]))).ravel()[0])

    def true_time(self, reading_s: float) -> float:
        """True time at which the clock shows ``reading_s``."""
        t = reading_s
        for _ in range(6):  # contraction by the frequency error, below 1e-4 per step
            t = reading_s - (self.reading(t) - t)
        return t


@dataclass(frozen=True)
class UwbSessionParameters:
    """What the LE exchange conveys. ``phy.sts_v`` is ignored: :meth:`frame_config` derives it per frame."""

    session_id: int = 1
    phy: HrpConfig = field(default_factory=lambda: HrpConfig(sts_config=1))
    method: str = "ds-twr"
    slot_rstu: int = 2400
    block_ms: int = 100
    blocks: int = 1
    start_offset_ms: int = 10

    def __post_init__(self) -> None:
        """Validate the ranging schedule."""
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if not 0 <= self.session_id < 1 << 32 or not 0 < self.slot_rstu < 1 << 16 or not 0 < self.block_ms < 1 << 16:
            raise ValueError("session_id is 32 bits; slot_rstu and block_ms are positive 16-bit values")
        if not 0 < self.blocks < 1 << 16 or not 0 < self.start_offset_ms < 1 << 16:
            raise ValueError("blocks and start_offset_ms are positive 16-bit values")
        if self.phy.sts_config == 3:  # noqa: PLR2004
            raise ValueError("the session's messages need a packet format with a payload (not SP3)")

    @property
    def slot_s(self) -> float:
        """Slot duration."""
        return self.slot_rstu * RSTU_S

    def encode(self) -> bytes:
        """Compact out-of-band form (module-specific layout, 50 octets): everything but ``phy.sts_v``."""
        p = self.phy
        fields = (self.session_id, p.channel, p.code_index, p.sts_config, METHODS.index(self.method), p.psr, self.slot_rstu, self.block_ms, self.blocks, self.start_offset_ms)
        rates = (round(100 * p.data_rate_mbps), round(100 * (p.phr_rate_mbps or 0)), round(10 * p.mean_prf_mhz))
        shape = (p.constraint_length, p.ranging, p.sts_segments, p.sts_segment_length, p.sts_extra_gap, p.sts_gap_index, p.delta_l)
        return b"\x01" + struct.pack(_PARAMETER_FORMAT, *fields, _SFD_KEYS.index(p.sfd), *rates, *shape) + p.sts_key

    @classmethod
    def decode(cls, data: bytes) -> UwbSessionParameters:
        """Inverse of :meth:`encode`."""
        size = 1 + struct.calcsize(_PARAMETER_FORMAT)
        if len(data) != size + 16 or data[0] != 1:
            raise ValueError("not a version 1 session-parameter block")
        sid, channel, code, sts, method, psr, slot, block, blocks, start, sfd, rate, phr, prf, k, ranging, segments, length, gap, index, delta_l = struct.unpack(_PARAMETER_FORMAT, data[1:size])
        phy = HrpConfig(
            channel=channel,
            code_index=code,
            psr=psr,
            sfd=_SFD_KEYS[sfd],
            data_rate_mbps=rate / 100,
            phr_rate_mbps=phr / 100 or None,
            mean_prf_mhz=prf / 10,
            constraint_length=k,
            ranging=bool(ranging),
            sts_config=sts,
            sts_segments=segments,
            sts_segment_length=length,
            sts_key=data[size:],
            sts_extra_gap=gap,
            sts_gap_index=index,
            delta_l=delta_l,
        )
        return cls(sid, phy, METHODS[method], slot, block, blocks, start)

    def frame_config(self, block: int, slot: int) -> HrpConfig:
        """PHY format of one frame, with an STS seed unique to session, block and slot (counter part starts at 0)."""
        return replace(self.phy, sts_v=struct.pack(">IIII", self.session_id, block, slot, 0))


@dataclass(frozen=True)
class RadioBursts:
    """Transmissions of one device in one band, ready for a burst waveform source at ``sample_rate_hz``."""

    carrier_hz: float
    sample_rate_hz: float
    bursts: tuple[tuple[int, np.ndarray, float], ...]


@dataclass(frozen=True)
class SessionEvent:
    """One transmitted packet. ``marker`` is the RMARKER for UWB and the packet start for LE.

    ``marker_index`` is its sample index in the sender's burst source; ``marker_time_s`` the true transmit instant.
    ``channel`` is the LE channel index or the UWB channel number; ``block`` and ``slot`` are -1 for LE.
    """

    device: str
    band: str
    kind: str
    channel: int
    marker_index: int
    marker_time_s: float
    air_time_s: float
    payload: bytes
    block: int = -1
    slot: int = -1
    access_address: int = 0
    crc_init: int = 0


@dataclass(frozen=True)
class HandoffSession:
    """Everything the devices transmit, in time order, with truth. ``radios`` is keyed by ``(device name, "ble"|"uwb")``."""

    devices: dict[str, Device]
    tag: str
    anchors: tuple[str, ...]
    parameters: UwbSessionParameters
    events: tuple[SessionEvent, ...]
    radios: dict[tuple[str, str], RadioBursts]

    def delay_s(self, a: str, b: str, t_s: float) -> float:
        """Line-of-sight delay between two devices for a transmission at true time ``t_s``."""
        return _delay(self.devices[a], self.devices[b], t_s)

    def arrival_reading_s(self, event: SessionEvent, receiver: str) -> float:
        """True arrival of ``event``'s marker at ``receiver``, as that device's clock shows it."""
        return self.devices[receiver].reading(event.marker_time_s + self.delay_s(event.device, receiver, event.marker_time_s))


def _delay(a: Device, b: Device, t_s: float) -> float:
    return float(np.linalg.norm(a.position(t_s) - b.position(t_s))) / SPEED_OF_LIGHT


def mac_frame(sequence: int, source: int, destination: int, payload: bytes, *, pan_id: int = 0xCAFE) -> bytes:
    """IEEE 802.15.4 data frame with 16-bit addresses, compressed PAN ID and FCS."""
    header = b"\x41\x88" + bytes([sequence & 0xFF]) + pan_id.to_bytes(2, "little") + destination.to_bytes(2, "little") + source.to_bytes(2, "little")
    return header + payload + fcs16(header + payload)


def _ticks(*durations_s: float) -> bytes:
    """Durations as 40-bit ranging-counter values."""
    return b"".join(round(d * RANGING_COUNTER_HZ).to_bytes(5, "little") for d in durations_s)


class _Recorder:
    """Accumulates bursts and events; converts between sender clocks, true time and sample indices."""

    def __init__(self, devices: dict[str, Device], ble_rate_hz: float, osr: int) -> None:
        self.devices, self.ble_rate_hz, self.osr = devices, ble_rate_hz, osr
        self.events: list[SessionEvent] = []
        self.bursts: dict[tuple[str, str], list[tuple[int, np.ndarray, float]]] = {}

    def ble(self, device: str, kind: str, reading_s: float, packet: LePacket) -> SessionEvent:
        """Send an LE packet whose first symbol starts at ``reading_s`` on the sender's clock."""
        index = round(reading_s * self.ble_rate_hz)
        offset = channel_center_hz(packet.channel) - BLE_CARRIER_HZ
        self.bursts.setdefault((device, "ble"), []).append((index, modulate_le(packet, self.ble_rate_hz), offset))
        t = self.devices[device].true_time(index / self.ble_rate_hz)
        air = le_air_time_s(len(packet.pdu), packet.phy)
        event = SessionEvent(device, "ble", kind, packet.channel, index, t, air, packet.pdu, access_address=packet.access_address, crc_init=packet.crc_init)
        self.events.append(event)
        return event

    def ble_end(self, event: SessionEvent, receiver: str) -> float:
        """Receiver clock reading at the end of an LE packet."""
        rx = self.devices[receiver]
        return rx.reading(event.marker_time_s + event.air_time_s + _delay(self.devices[event.device], rx, event.marker_time_s))

    def uwb_marker(self, reading_s: float) -> tuple[int, float]:
        """Sample index and exact reading of an RMARKER scheduled at ``reading_s``."""
        index = round(reading_s * self.osr * CHIP_RATE_HZ)
        return index, index / (self.osr * CHIP_RATE_HZ)

    def uwb(self, device: str, kind: str, marker_index: int, config: HrpConfig, psdu: bytes, block: int, slot: int) -> SessionEvent:
        """Send a UWB frame whose RMARKER is sample ``marker_index``."""
        frame = modulate(config, psdu, osr=self.osr)
        self.bursts.setdefault((device, "uwb"), []).append((marker_index - frame.rmarker_sample, frame.iq, 0.0))
        t = self.devices[device].true_time(marker_index / frame.sample_rate_hz)
        event = SessionEvent(device, "uwb", kind, config.channel, marker_index, t, frame.iq.size / frame.sample_rate_hz, psdu, block, slot)
        self.events.append(event)
        return event

    def arrival(self, event: SessionEvent, receiver: str) -> float:
        """Receiver timestamp of a UWB marker, rounded to the ranging counter."""
        rx = self.devices[receiver]
        return quantize_timestamp(rx.reading(event.marker_time_s + _delay(self.devices[event.device], rx, event.marker_time_s)))


def _advertise(rec: _Recorder, tag: str, address: int, start_s: float, events: int, interval_s: float, rng: np.random.Generator) -> SessionEvent:
    """Legacy ADV_IND events; returns the last PDU, sent on the last primary channel."""
    data = ad_structure(0x01, b"\x06") + ad_structure(0xFF, _TEST_COMPANY + b"UWB")
    pdu = adv_pdu("ADV_IND", address, data, csa2=True)
    step = le_air_time_s(len(pdu)) + 2 * T_IFS_S + le_air_time_s(36)  # leaves room for a CONNECT_IND
    t = start_s
    event = None
    for _ in range(events):
        for k, channel in enumerate(ADV_CHANNELS):
            event = rec.ble(tag, "ADV_IND", t + k * step, LePacket(pdu, channel))
        t += interval_s + rng.uniform(0.0, 10e-3)  # advDelay
    return event


def _connect_and_configure(rec: _Recorder, tag: str, central: str, addresses: dict[str, int], last_adv: SessionEvent, parameters: UwbSessionParameters, rng: np.random.Generator) -> float:
    """Connection set-up and ATT exchange. Returns the tag's reading at the final connection event's anchor point."""
    access = random_access_address(rng)
    crc_init, interval_s = int(rng.integers(0, 1 << 24)), 30e-3
    request = connect_ind(addresses[central], addresses[tag], access_address=access, crc_init=crc_init, hop=7, interval_s=interval_s)
    sent = rec.ble(central, "CONNECT_IND", rec.ble_end(last_adv, central) + T_IFS_S, LePacket(request, last_adv.channel))
    anchor = rec.devices[central].reading(sent.marker_time_s) + sent.air_time_s + 1.25e-3  # transmitWindowDelay

    def att(opcode: int, handle: int, value: bytes) -> list[tuple[int, bytes]]:
        att_pdu = bytes([opcode]) + handle.to_bytes(2, "little") + value
        l2cap = len(att_pdu).to_bytes(2, "little") + _L2CAP_ATT.to_bytes(2, "little") + att_pdu
        parts = [l2cap[i : i + _LL_FRAGMENT] for i in range(0, len(l2cap), _LL_FRAGMENT)]
        return [(2 if i == 0 else 1, p) for i, p in enumerate(parts)]

    # Event 0 carries the parameters from the central; event 1 the tag's confirmation. Event 1 is the UWB time reference.
    queues = {central: [att(_ATT_WRITE_COMMAND, 0x0021, parameters.encode()), []], tag: [[], att(_ATT_NOTIFICATION, 0x0023, b"\x00")]}
    bit, reference = 0, 0.0
    for counter in range(2):
        channel = csa2_channels(access, counter, (1 << 37) - 1)[0]
        when = anchor + counter * interval_s
        down, up = queues[central][counter], queues[tag][counter]
        rounds = max(len(down), len(up), 1)
        for i in range(rounds):
            more = int(i + 1 < rounds)
            for sender, receiver, queue in ((central, tag, down), (tag, central, up)):
                llid, payload = queue[i] if i < len(queue) else (1, b"")
                nesn = bit if sender == central else 1 - bit
                pdu = data_pdu(llid, payload, sn=bit, nesn=nesn, md=more)
                event = rec.ble(sender, "LL_DATA", when, LePacket(pdu, channel, access_address=access, crc_init=crc_init))
                if i == 0 and sender == central:
                    reference = rec.devices[tag].reading(event.marker_time_s + _delay(rec.devices[central], rec.devices[tag], event.marker_time_s))
                when = rec.ble_end(event, receiver) + T_IFS_S
            bit ^= 1
    return reference


def _extended_advertise(rec: _Recorder, tag: str, address: int, start_s: float, parameters: UwbSessionParameters, rng: np.random.Generator) -> float:
    """ADV_EXT_IND on the primary channels and one AUX_ADV_IND with the parameters; returns the tag's AUX start reading."""
    aux_channel = int(rng.integers(0, 37))
    step = 1.25e-3
    aux_at = start_s + 2 * step + _AUX_OFFSET_S
    data_id = int(rng.integers(0, 4096))
    for k, channel in enumerate(ADV_CHANNELS):
        pointer = AuxPointer(aux_channel, aux_at - (start_s + k * step))
        rec.ble(tag, "ADV_EXT_IND", start_s + k * step, LePacket(extended_adv_pdu(data_id=data_id, set_id=1, aux=pointer), channel))
    # The pointer only resolves 30 us, so receivers time the session from the auxiliary packet itself.
    data = ad_structure(0xFF, _TEST_COMPANY + parameters.encode())
    pdu = extended_adv_pdu(address=address, random_address=True, data_id=data_id, set_id=1, data=data)
    event = rec.ble(tag, "AUX_ADV_IND", aux_at, LePacket(pdu, aux_channel))
    return rec.devices[tag].reading(event.marker_time_s)


def _ranging_block(rec: _Recorder, tag: str, anchors: tuple[str, ...], short: dict[str, int], parameters: UwbSessionParameters, block: int, start_s: float) -> None:
    """One ranging block that begins when the tag's clock reads ``start_s``."""
    slot_s = parameters.slot_s

    def send(device: str, kind: str, slot: int, index: int, to: str | None, body: bytes) -> SessionEvent:
        psdu = mac_frame(block * 16 + slot, short[device], 0xFFFF if to is None else short[to], bytes([_MESSAGE[kind]]) + body)
        event = rec.uwb(device, kind, index, parameters.frame_config(block, slot), psdu, block, slot)
        if event.air_time_s > slot_s:
            raise ValueError(f"the {event.air_time_s * 1e3:.2f} ms {kind} frame does not fit a {slot_s * 1e3:.2f} ms slot")
        return event

    header = struct.pack("<HB", block, len(anchors))
    if parameters.method == "ul-tdoa":
        send(tag, "blink", 0, rec.uwb_marker(start_s)[0], None, header)
        return
    if parameters.method == "dl-tdoa":  # anchors share a time base and take turns
        for slot, anchor in enumerate(anchors):
            index, at = rec.uwb_marker(start_s + slot * slot_s)
            send(anchor, "dl-anchor", slot, index, None, header + round(at * RANGING_COUNTER_HZ).to_bytes(6, "little"))
        return
    poll_index, poll_at = rec.uwb_marker(start_s)
    poll = send(tag, "poll", 0, poll_index, None, header)
    round1, answered = [], []
    for slot, anchor in enumerate(anchors, start=1):
        heard = rec.arrival(poll, anchor)
        index, at = rec.uwb_marker(heard + slot * slot_s)
        response = send(anchor, "response", slot, index, tag, _ticks(at - heard))
        got = rec.arrival(response, tag)
        round1.append(got - poll_at)
        answered.append((anchor, heard, at, got))
    if parameters.method == "ss-twr":
        return
    slot = len(anchors) + 1
    index, at = rec.uwb_marker(start_s + slot * slot_s)
    final = send(tag, "final", slot, index, None, b"".join(_ticks(r, at - got) for r, (_, _, _, got) in zip(round1, answered, strict=True)))
    for k, (anchor, heard, replied, _) in enumerate(answered, start=1):
        got = rec.arrival(final, anchor)
        report = _ticks(replied - heard, got - replied)
        send(anchor, "report", slot + k, rec.uwb_marker(got + k * slot_s)[0], tag, report)


def build_handoff_session(
    tag: Device,
    anchors: Sequence[Device],
    parameters: UwbSessionParameters | None = None,
    *,
    discovery: str = "connection",
    start_s: float = 1e-3,
    advertising_events: int = 2,
    advertising_interval_s: float = 100e-3,
    ble_rate_hz: float = 96e6,
    osr: int = 2,
    seed: int = 0,
) -> HandoffSession:
    """Simulate discovery, hand-off and ranging of ``tag`` against ``anchors``.

    ``discovery`` is "connection" (the first anchor connects after ``advertising_events`` events) or "extended" (one
    extended advertising event carries the parameters). ``start_s`` is the tag's clock reading at its first advertisement.
    For "dl-tdoa" anchors are assumed synchronised and start at the instant their clocks show the tag's block start.
    """
    parameters = parameters or UwbSessionParameters()
    if discovery not in ("connection", "extended"):
        raise ValueError("discovery must be 'connection' or 'extended'")
    names = [tag.name, *(a.name for a in anchors)]
    if not anchors or len(set(names)) != len(names):
        raise ValueError("need at least one anchor and unique device names")
    slots = {"ds-twr": 2 * len(anchors) + 2, "ss-twr": len(anchors) + 1, "ul-tdoa": 1, "dl-tdoa": len(anchors)}[parameters.method]
    if slots * parameters.slot_s > parameters.block_ms * 1e-3:
        raise ValueError(f"{slots} slots of {parameters.slot_s * 1e3:.2f} ms do not fit a {parameters.block_ms} ms block")
    if ble_rate_hz < 80e6:  # noqa: PLR2004
        raise ValueError("ble_rate_hz must cover the 80 MHz band")
    if start_s < 1e-3 or advertising_events < 1:  # noqa: PLR2004
        raise ValueError("start_s must be at least 1 ms and advertising_events at least 1")

    rng = np.random.default_rng(derive_seed(seed, "uwb_handoff", tag.name))
    devices = {d.name: d for d in (tag, *anchors)}
    # Random static addresses: two most significant bits set.
    addresses = {n: int(rng.integers(0, 1 << 46)) | 3 << 46 for n in names}
    short = {n: i + 1 for i, n in enumerate(names)}
    rec = _Recorder(devices, ble_rate_hz, osr)
    if discovery == "connection":
        last = _advertise(rec, tag.name, addresses[tag.name], start_s, advertising_events, advertising_interval_s, rng)
        reference = _connect_and_configure(rec, tag.name, anchors[0].name, addresses, last, parameters, rng)
    else:
        reference = _extended_advertise(rec, tag.name, addresses[tag.name], start_s, parameters, rng)
    first = reference + parameters.start_offset_ms * 1e-3
    for block in range(parameters.blocks):
        _ranging_block(rec, tag.name, tuple(names[1:]), short, parameters, block, first + block * parameters.block_ms * 1e-3)

    rates = {"ble": (BLE_CARRIER_HZ, ble_rate_hz), "uwb": (parameters.phy.center_hz, osr * CHIP_RATE_HZ)}
    radios = {key: RadioBursts(*rates[key[1]], tuple(sorted(b, key=lambda v: v[0]))) for key, b in rec.bursts.items()}
    hand_off_end = max(e.marker_time_s + e.air_time_s for e in rec.events if e.band == "ble")
    if any(devices[n].true_time(radios[n, band].bursts[0][0] / rates[band][1]) < hand_off_end for n, band in radios if band == "uwb"):
        raise ValueError("start_offset_ms is too short: the first UWB frame would begin before the LE exchange ends")
    events = tuple(sorted(rec.events, key=lambda e: e.marker_time_s))
    return HandoffSession(devices, tag.name, tuple(names[1:]), parameters, events, radios)


def twr_ranges(session: HandoffSession, arrivals: Mapping[tuple[str, SessionEvent], float], clock_offsets: Mapping[tuple[str, SessionEvent], float] | None = None) -> list[dict[str, float | str | int]]:
    """Two-way ranges from measured timestamps, one entry per block and anchor.

    ``arrivals[(receiver, event)]`` is the RMARKER time on the receiver's clock (seconds), for example ``(first_index +
    toa_sample) / rate``. Entries hold ``ss_m`` (single-sided, uncorrected), ``ss_corrected_m`` when
    ``clock_offsets`` gives the measured carrier offset of the response at the tag, ``ds_m`` when a final frame exists, and the
    true distance ``truth_m`` at the poll.
    """
    rate = session.radios[session.tag, "uwb"].sample_rate_hz
    messages = {(e.block, e.kind, e.device): e for e in session.events if e.band == "uwb"}
    out = []
    for (block, kind, anchor), response in messages.items():
        if kind != "response":
            continue
        poll, final = messages[block, "poll", session.tag], messages.get((block, "final", session.tag))
        round1 = arrivals[session.tag, response] - poll.marker_index / rate
        reply1 = response.marker_index / rate - arrivals[anchor, poll]
        row = {"block": block, "anchor": anchor, "truth_m": session.delay_s(session.tag, anchor, poll.marker_time_s) * SPEED_OF_LIGHT}
        row["ss_m"] = ss_twr(round1, reply1) * SPEED_OF_LIGHT
        if clock_offsets is not None:
            row["ss_corrected_m"] = ss_twr(round1, reply1, clock_offsets[session.tag, response]) * SPEED_OF_LIGHT
        if final is not None:
            reply2 = final.marker_index / rate - arrivals[session.tag, response]
            row["ds_m"] = ds_twr(round1, reply1, arrivals[anchor, final] - response.marker_index / rate, reply2) * SPEED_OF_LIGHT
        out.append(row)
    return out
