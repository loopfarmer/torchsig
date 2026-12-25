"""Orbcomm subscriber downlink: 4800 b/s SDPSK between 137 and 138 MHz.

Signal: symmetric differential PSK, data 1 advancing the carrier phase by 90 degrees and data 0 retarding it, raised-cosine
filtered, right-hand circular ("ORBCOMM System Overview" A80TD0008 rev. G, section 4.4.1 and appendix D, which also gives
the channels and the 12 dBW EIRP of appendix C). Roll-off 0.4, split between transmitter and receiver, is what open
receivers and C. Solenthaler et al., "OrbID", SpaceSec 2025 (arXiv:2503.02118) use.

Framing (OrbID section II-D; packet fields as decoded by the SatDump and ORBCOMM-receiver projects): one-second minor frames
of 600 octets, sent least significant bit first, made of 12-octet packets (24 for the ephemeris), each closed by two
Fletcher check octets that bring both modulo-256 sums to zero. Multi-octet numbers are least significant octet first.

Not established from an open source, hence chosen: the content of the synchronisation packet's four "fixed" octets (sent
as zero), the modulus of its minor frame counter (256 here), the fill octets (random, so that the receiver keeps symbol
timing), and the order of packets behind the synchronisation packet. Message packets carry caller-supplied octets without
the operator's inner message format. The 57.6 kb/s gateway link and the 9600 b/s mode are not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from torchsig.sessions.clock import derive_seed

from .ccsds import PSKStreamSource, carrier_offset, receive_psk

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.world.contracts import Trajectory
    from torchsig.world.epoch import SimEpoch

__all__ = [
    "ORBCOMM_BIT_RATE_HZ",
    "ORBCOMM_CHANNELS_HZ",
    "OrbcommCapture",
    "OrbcommEphemeris",
    "orbcomm_channel_packet",
    "orbcomm_check",
    "orbcomm_ephemerides",
    "orbcomm_frames",
    "orbcomm_message_packets",
    "orbcomm_seal",
    "orbcomm_source",
    "orbcomm_sync_packet",
    "receive_orbcomm",
]

ORBCOMM_BIT_RATE_HZ = 4800.0
ORBCOMM_CHANNELS_HZ = (137.2e6, 137.225e6, 137.25e6, 137.2875e6, 137.3125e6, 137.44e6, 137.46e6, 137.6625e6, 137.6875e6, 137.7125e6, 137.7375e6, 137.8e6)
_ROLLOFF = 0.4
_FRAME_BYTES, _PACKET = 600, 12
_SYNC = bytes.fromhex("65A8F9")
_MESSAGE, _CHANNELS, _FILL, _EPHEMERIS = 0x1A, 0x1C, 0x1E, 0x1F
_MESSAGE_BYTES, _MAX_PARTS = 8, 15
_R_MAX_M, _V_MAX_MPS, _FULL_SCALE = 8_378_155.0, 7700.0, 1 << 20  # range of the 20-bit offset-binary coordinates


def _sums(data: bytes) -> tuple[int, int]:
    a = b = 0
    for x in data:
        a = (a + x) & 255
        b = (b + a) & 255
    return a, b


def orbcomm_seal(body: bytes) -> bytes:
    """Append the two Fletcher check octets that make both modulo-256 sums zero."""
    a, b = _sums(body)
    return body + bytes([-(a + b) & 255, b])


def orbcomm_check(packet: bytes) -> bool:
    """Whether a whole packet, check octets included, has zero Fletcher sums."""
    return _sums(packet) == (0, 0)


def _channel_code(frequency_hz: float) -> int:
    code = round((frequency_hz - 137e6) / 2500.0)
    if not 0x50 <= code <= 0x140 or abs(137e6 + 2500.0 * code - frequency_hz) > 1.0:  # noqa: PLR2004
        raise ValueError("channel must be a multiple of 2.5 kHz in 137.2..137.8 MHz")
    return code


def orbcomm_sync_packet(satellite_id: int, channel_hz: float, minor_frame: int) -> bytes:
    """Synchronisation packet: header, satellite, downlink channel (low octet of ``(f - 137 MHz) / 2.5 kHz``), frame counter."""
    return orbcomm_seal(_SYNC + bytes([satellite_id, 0, _channel_code(channel_hz) & 255, minor_frame % 256, 0, 0, 0]))


def orbcomm_message_packets(payload: bytes) -> list[bytes]:
    """Split up to 120 octets into numbered message packets of 8 octets; the last one is filled with zeros."""
    parts = [payload[i : i + _MESSAGE_BYTES].ljust(_MESSAGE_BYTES, b"\0") for i in range(0, len(payload), _MESSAGE_BYTES)]
    if not 1 <= len(parts) <= _MAX_PARTS:
        raise ValueError("payload must hold 1..120 octets")
    return [orbcomm_seal(bytes([_MESSAGE, len(parts) << 4 | i]) + part) for i, part in enumerate(parts)]


def orbcomm_channel_packet(channels_hz: Sequence[float]) -> bytes:
    """Downlink information packet listing up to five channels in use by the constellation, 12 bits each."""
    if not 1 <= len(channels_hz) <= 5:  # noqa: PLR2004
        raise ValueError("one to five channels are required")
    word = sum(_channel_code(f) << (48 - 12 * i) for i, f in enumerate(channels_hz))
    return orbcomm_seal(bytes([_CHANNELS, 1 << 4]) + word.to_bytes(8, "little"))


@dataclass(frozen=True)
class OrbcommEphemeris:
    """Content of the 24-octet ephemeris packet: Earth-fixed state at a GPS time of week (whole seconds).

    Position is resolved to 16 m and velocity to 15 mm/s; each axis must stay below 8378 km and 7700 m/s.
    """

    satellite_id: int
    gps_week: int
    tow_s: int
    position_ecef_m: tuple[float, float, float]
    velocity_ecef_mps: tuple[float, float, float]

    def to_bytes(self) -> bytes:
        """Encode the packet."""
        state = np.concatenate([np.divide(self.position_ecef_m, _R_MAX_M), np.divide(self.velocity_ecef_mps, _V_MAX_MPS)])
        raw = np.rint((state + 1.0) * _FULL_SCALE / 2)
        if not (0 <= self.satellite_id <= 255 and 0 <= self.gps_week < 65_536 and 0 <= self.tow_s < 604_800 and np.all((raw >= 0) & (raw < _FULL_SCALE))):  # noqa: PLR2004
            raise ValueError("satellite_id, GPS time or state vector out of range")
        word = sum(int(v) << 20 * i for i, v in enumerate(raw)) | self.tow_s << 120 | self.gps_week << 144
        return orbcomm_seal(bytes([_EPHEMERIS, self.satellite_id]) + word.to_bytes(20, "little"))

    @classmethod
    def from_bytes(cls, packet: bytes) -> OrbcommEphemeris:
        """Decode a packet; raises ``ValueError`` when it is not a valid ephemeris packet."""
        if len(packet) != 2 * _PACKET or packet[0] != _EPHEMERIS or not orbcomm_check(packet):
            raise ValueError("not an Orbcomm ephemeris packet")
        word = int.from_bytes(packet[2:22], "little")
        state = [2.0 * (word >> 20 * i & _FULL_SCALE - 1) / _FULL_SCALE - 1.0 for i in range(6)]
        x, y, z, vx, vy, vz = state
        return cls(packet[1], word >> 144, word >> 120 & 0xFFFFFF, (x * _R_MAX_M, y * _R_MAX_M, z * _R_MAX_M), (vx * _V_MAX_MPS, vy * _V_MAX_MPS, vz * _V_MAX_MPS))


def orbcomm_ephemerides(satellite_id: int, trajectory: Trajectory, epoch: SimEpoch, count: int, *, first_s: int = 0) -> list[OrbcommEphemeris]:
    """Ephemeris of the flown orbit for ``count`` successive seconds from scene time ``first_s``."""
    t = first_s + np.arange(count)
    pos, vel = trajectory.state_ecef(t.astype(np.float64))
    gps = epoch.gps_seconds + t
    return [OrbcommEphemeris(satellite_id, int(g // 604_800), int(g % 604_800), tuple(p.tolist()), tuple(v.tolist())) for g, p, v in zip(gps, pos, vel, strict=True)]


def orbcomm_frames(ephemerides: Sequence[OrbcommEphemeris], *, channel_hz: float, packets: Sequence[bytes] = (), first_minor_frame: int = 0, seed: int = 0) -> np.ndarray:
    """One 600-octet minor frame per ephemeris, ``(n, 600)`` uint8: synchronisation, ephemeris, then ``packets`` in order.

    Unused slots hold fill packets with random octets.
    """
    pending = list(packets)
    if any(len(p) != _PACKET or not orbcomm_check(p) for p in pending):
        raise ValueError("packets must be sealed 12-octet packets")
    if not ephemerides or len(pending) > (_FRAME_BYTES // _PACKET - 3) * len(ephemerides):
        raise ValueError("at least one frame and enough frames for all packets are required")
    rng = np.random.default_rng(derive_seed(seed, "orbcomm", "fill"))
    out = []
    for i, eph in enumerate(ephemerides):
        frame = orbcomm_sync_packet(eph.satellite_id, channel_hz, first_minor_frame + i) + eph.to_bytes()
        while len(frame) < _FRAME_BYTES:
            frame += pending.pop(0) if pending else orbcomm_seal(bytes([_FILL]) + rng.bytes(9))
        out.append(np.frombuffer(frame, dtype=np.uint8))
    return np.stack(out)


def orbcomm_source(frames: np.ndarray, *, sample_rate_hz: float) -> PSKStreamSource:
    """``WaveformSource`` repeating ``frames`` for ever with continuous phase; octet 0 starts at TX clock 0."""
    data = np.asarray(frames, dtype=np.uint8)
    steps = 2 * np.unpackbits(data.ravel(), bitorder="little").astype(np.int64) - 1
    if steps.sum() % 4:  # the block advances the carrier by half a turn, so two of them close the phase
        steps = np.tile(steps, 2)
    return PSKStreamSource(1j ** (np.cumsum(steps) % 4), ORBCOMM_BIT_RATE_HZ, sample_rate_hz, _ROLLOFF)


@dataclass(frozen=True)
class OrbcommCapture:
    """Packets with correct check octets in order of arrival, and the number of 12-octet slots that failed."""

    packets: list[bytes]
    failed: int

    @property
    def ephemerides(self) -> list[OrbcommEphemeris]:
        """Decoded ephemeris packets."""
        return [OrbcommEphemeris.from_bytes(p) for p in self.packets if p[0] == _EPHEMERIS and len(p) == 2 * _PACKET]

    @property
    def sync(self) -> list[tuple[int, float, int]]:
        """``(satellite_id, channel_hz, minor_frame)`` of every synchronisation packet."""
        return [(p[3], 137e6 + 2500.0 * (p[5] + (256 if p[5] <= 0x40 else 0)), p[6]) for p in self.packets if p.startswith(_SYNC)]  # noqa: PLR2004

    @property
    def channels_hz(self) -> list[float]:
        """Channels announced by downlink information packets."""
        words = [int.from_bytes(p[2:10], "little") for p in self.packets if p[0] == _CHANNELS]
        return [137e6 + 2500.0 * code for w in words for i in range(5) if (code := w >> (48 - 12 * i) & 0xFFF)]

    @property
    def messages(self) -> list[bytes]:
        """Payloads of the messages of which every part arrived in order, zero fill included."""
        out: list[bytes] = []
        parts: list[bytes] = []
        for p in self.packets:
            if p[0] != _MESSAGE:
                continue
            total, number = p[1] >> 4, p[1] & 15
            parts = [*parts, p[2:10]] if number == len(parts) else [p[2:10]] if number == 0 else []
            if parts and len(parts) == total:
                out.append(b"".join(parts))
                parts = []
        return out


def receive_orbcomm(iq: np.ndarray, sample_rate_hz: float, *, max_cfo_hz: float = 4000.0) -> OrbcommCapture:
    """Matched filter, timing and carrier recovery, differential detection, packet alignment and check of every packet.

    Alignment is the bit offset (of 96) at which most 12-octet slots pass their check, so no synchronisation packet is needed.
    """
    x = np.asarray(iq, dtype=np.complex128)
    half = 0.5 * ORBCOMM_BIT_RATE_HZ  # symbols alternate between the I and Q axes, so the squared signal has lines at +/- half the rate
    cfo = carrier_offset(x, sample_rate_hz, band_hz=half * (1.0 + _ROLLOFF), max_cfo_hz=max_cfo_hz, power=2, lines_hz=(half, -half))
    x = x * np.exp(-2j * np.pi * cfo / sample_rate_hz * np.arange(x.size))
    s = receive_psk(x, sample_rate_hz, ORBCOMM_BIT_RATE_HZ, bits_per_symbol=2, rolloff=_ROLLOFF)
    bits = ((s[1:] * np.conj(s[:-1])).imag > 0.0).astype(np.uint8)

    def slots(offset: int) -> np.ndarray:
        n = (bits.size - offset) // (8 * _PACKET)
        return np.packbits(bits[offset : offset + 8 * _PACKET * n], bitorder="little").reshape(n, _PACKET)

    def passed(rows: np.ndarray) -> int:
        first = np.cumsum(rows.astype(np.int64), axis=1)
        return int(np.sum((first[:, -1] % 256 == 0) & (first.sum(axis=1) % 256 == 0)))

    rows = slots(max(range(8 * _PACKET), key=lambda k: passed(slots(k))))
    packets, failed, i = [], 0, 0
    while i < len(rows):
        pair = rows[i : i + 2].tobytes()
        if pair[0] == _EPHEMERIS and len(pair) == 2 * _PACKET and orbcomm_check(pair):
            packets.append(pair)
            i += 2
            continue
        if orbcomm_check(pair[:_PACKET]):
            packets.append(pair[:_PACKET])
        else:
            failed += 1
        i += 1
    return OrbcommCapture(packets, failed)
