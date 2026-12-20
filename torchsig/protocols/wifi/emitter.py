"""IEEE 802.11a/g StatefulEmitter wrapper, management beacons, and StackTrace JSON adapters."""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from torchsig.protocols.base import FrameEvent, StackTrace
from torchsig.protocols.wifi.phy_11a import encode_wifi_11a_ppdu
from torchsig.sessions.clock import derive_seed
from torchsig.sessions.resampler import apply_sfo_ppm
from torchsig.sessions.schemas import EventRecord

if TYPE_CHECKING:
    from torchsig.sessions.clock import SessionClock

__all__ = [
    "Wifi11aEmitterConfig",
    "Wifi11aSessionEmitter",
    "build_mac_beacon_frame",
    "stack_trace_from_json",
    "stack_trace_to_json",
]

WifiBandMode = Literal["80211a", "80211g"]


def build_mac_beacon_frame(
    bssid: bytes,
    ssid: str,
    seq_num: int = 0,
    *,
    timestamp_us: int = 0,
    beacon_interval_tu: int = 100,
) -> bytes:
    """Construct an IEEE 802.11 Management Beacon MPDU with valid IEEE CRC-32 FCS."""
    if len(bssid) != 6:  # noqa: PLR2004
        raise ValueError("bssid must be 6 bytes")
    ssid_bytes = ssid.encode("utf-8")[:32]
    # Frame Control: Type=Management(0), Subtype=Beacon(8) -> 0x0080
    mac_hdr = (
        struct.pack("<HH", 0x0080, 0)
        + b"\xff\xff\xff\xff\xff\xff"  # Broadcast DA
        + bssid
        + bssid
        + struct.pack("<H", (int(seq_num) & 0x0FFF) << 4)
    )
    fixed = struct.pack("<QHH", int(timestamp_us), int(beacon_interval_tu), 0x0001)
    ssid_ie = struct.pack("<BB", 0, len(ssid_bytes)) + ssid_bytes
    rates_ie = b"\x01\x04\x8c\x12\x98\x24"  # Supported basic rates 6/9/12/18 Mb/s
    body = mac_hdr + fixed + ssid_ie + rates_ie
    fcs = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", fcs)


def stack_trace_to_json(trace: StackTrace, path: str | Path) -> None:
    """Serialize a :class:`StackTrace` to JSON (preserving frame bytes as hex strings)."""
    payload = {
        "trace_id": trace.trace_id,
        "sample_rate_hz": trace.sample_rate_hz,
        "payload_sha256": trace.payload_sha256,
        "events": [
            {
                **{k: v for k, v in asdict(ev).items() if k != "frame_bytes"},
                "frame_bytes_hex": ev.frame_bytes.hex(),
            }
            for ev in trace.events
        ],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def stack_trace_from_json(path: str | Path) -> StackTrace:
    """Load a :class:`StackTrace` from JSON exported by Python scheduler, ``mac80211_hwsim``, or ``ns-3``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    events = tuple(
        FrameEvent(
            event_id=str(item["event_id"]),
            sender_id=str(item["sender_id"]),
            recipient_id=str(item["recipient_id"]),
            frame_type=str(item["frame_type"]),
            start_sample_20m=int(item["start_sample_20m"]),
            duration_samples_20m=int(item["duration_samples_20m"]),
            seq_num=int(item["seq_num"]),
            retry_of=item.get("retry_of"),
            dropped=bool(item["dropped"]),
            frame_bytes=bytes.fromhex(item["frame_bytes_hex"]),
            rate_mbps=float(item.get("rate_mbps", 6.0)),
        )
        for item in data["events"]
    )
    return StackTrace(
        trace_id=str(data["trace_id"]),
        sample_rate_hz=float(data["sample_rate_hz"]),
        events=events,
        payload_sha256=str(data["payload_sha256"]),
    )


@dataclass(frozen=True)
class Wifi11aEmitterConfig:
    """Configuration for streaming a scheduled IEEE 802.11a (5 GHz) or 802.11g (2.4 GHz) trace."""

    emitter_id: str
    band_mode: WifiBandMode = "80211a"
    center_freq_hz: float = 5_180_000_000.0
    native_sample_rate_hz: float = 20_000_000.0
    include_beacon: bool = True
    ssid: str = "TORCHSIG_AP"
    bssid: bytes = b"\x02\x00\x00\x00\x00\xff"
    scrambler_seed: int | None = None
    carrier_offset_hz: float = 0.0
    sfo_ppm: float = 0.0
    dropped_gain: float = 0.001

    def __post_init__(self) -> None:
        """Validate band mode and 20 MS/s native rate."""
        if self.band_mode not in {"80211a", "80211g"}:
            raise ValueError(f"Unsupported band_mode {self.band_mode!r}")
        rate_tol_hz = 1e-3
        if abs(float(self.native_sample_rate_hz) - 20_000_000.0) > rate_tol_hz:
            raise ValueError("IEEE 802.11a/g OFDM PHY native_sample_rate_hz must be 20e6 Hz")
        scrambler_max_seed = 127
        if self.scrambler_seed is not None and not 1 <= int(self.scrambler_seed) <= scrambler_max_seed:
            raise ValueError("scrambler_seed must be in 1..127 when set")


def _resolve_scrambler_seed(cfg_seed: int | None, emitter_id: str, frame_index: int) -> int:
    if cfg_seed is not None:
        return int(cfg_seed)
    return 1 + (derive_seed(0x80211A, emitter_id, int(frame_index)) % 127)


class Wifi11aSessionEmitter:
    """Stateful session emitter rendering an arbitrary :class:`StackTrace` at 20 MS/s."""

    def __init__(self, config: Wifi11aEmitterConfig, trace: StackTrace) -> None:
        self.config = config
        self.emitter_id = config.emitter_id
        self.native_sample_rate_hz = float(config.native_sample_rate_hz)
        self.center_freq_hz = float(config.center_freq_hz)
        self.trace = trace

        scheduled: list[tuple[int, int, np.ndarray, FrameEvent]] = []
        sfo_ppm = float(config.sfo_ppm)

        def _apply_rf_impairments(burst: np.ndarray, start_idx: int) -> np.ndarray:
            arr = np.asarray(burst, dtype=np.complex128)
            if abs(sfo_ppm) > 0.0:
                arr = apply_sfo_ppm(arr, sfo_ppm)
            cfo_hz = float(config.carrier_offset_hz)
            if abs(cfo_hz) > 0.0 and arr.size > 0:
                t_vec = (float(start_idx) + np.arange(arr.size, dtype=np.float64)) / self.native_sample_rate_hz
                arr = arr * np.exp(2j * np.pi * cfo_hz * t_vec)
            return arr.astype(np.complex64)

        frame_counter = 0
        if config.include_beacon:
            beacon_mpdu = build_mac_beacon_frame(config.bssid, config.ssid, seq_num=0)
            beacon_seed = _resolve_scrambler_seed(config.scrambler_seed, self.emitter_id, frame_counter)
            frame_counter += 1
            beacon_ppdu = _apply_rf_impairments(
                encode_wifi_11a_ppdu(beacon_mpdu, rate_mbps=6.0, scrambler_seed=beacon_seed),
                40,
            )
            beacon_ev = FrameEvent(
                event_id="beacon_0",
                sender_id=self.emitter_id,
                recipient_id="broadcast",
                frame_type="beacon",
                start_sample_20m=40,
                duration_samples_20m=int(beacon_ppdu.size),
                seq_num=0,
                retry_of=None,
                dropped=False,
                frame_bytes=beacon_mpdu,
                rate_mbps=6.0,
            )
            scheduled.append((40, 40 + int(beacon_ppdu.size), beacon_ppdu, beacon_ev))

        # Shift trace events past beacon cleanly if beacon occupies [40, 40+dur)
        shift_samples = scheduled[-1][1] + 200 if (scheduled and trace.events and trace.events[0].start_sample_20m < scheduled[-1][1] + 100) else 0
        for ev in trace.events:
            ev_seed = _resolve_scrambler_seed(config.scrambler_seed, self.emitter_id, frame_counter)
            frame_counter += 1
            s0 = ev.start_sample_20m + shift_samples
            ppdu = _apply_rf_impairments(
                encode_wifi_11a_ppdu(ev.frame_bytes, rate_mbps=ev.rate_mbps, scrambler_seed=ev_seed),
                s0,
            )
            if ev.dropped:
                ppdu = (ppdu * float(config.dropped_gain)).astype(np.complex64)
            shifted_ev = FrameEvent(
                event_id=ev.event_id,
                sender_id=ev.sender_id,
                recipient_id=ev.recipient_id,
                frame_type=ev.frame_type,
                start_sample_20m=s0,
                duration_samples_20m=int(ppdu.size),
                seq_num=ev.seq_num,
                retry_of=ev.retry_of,
                dropped=ev.dropped,
                frame_bytes=ev.frame_bytes,
                rate_mbps=ev.rate_mbps,
            )
            scheduled.append((s0, s0 + int(ppdu.size), ppdu, shifted_ev))

        self._bursts = tuple(scheduled)

    def total_required_samples(self, tail_pad: int = 400) -> int:
        """Return minimum 20 MS/s duration containing all scheduled bursts plus tail padding."""
        if not self._bursts:
            return tail_pad
        return max(stop for _, stop, _, _ in self._bursts) + tail_pad

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Return immutable seed marker (pre-rendered deterministic bursts are sample-indexed)."""
        return {"seed": int(seed)}

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render ``[start_sample, start_sample + num_samples)`` across chunk boundaries."""
        out = np.zeros(num_samples, dtype=np.complex64)
        end_sample = start_sample + num_samples
        events: list[EventRecord] = []

        for s0, s1, ppdu, ev in self._bursts:
            if s1 <= start_sample or s0 >= end_sample:
                continue
            ov0 = max(s0, start_sample)
            ov1 = min(s1, end_sample)
            out[ov0 - start_sample : ov1 - start_sample] += ppdu[ov0 - s0 : ov1 - s0]

            t_span = clock.sample_interval_to_ticks(s0, s1 - s0, self.native_sample_rate_hz)
            events.append(
                EventRecord(
                    event_id=f"{self.emitter_id}:{ev.event_id}",
                    emitter_id=self.emitter_id,
                    kind=f"wifi_{self.config.band_mode}_{ev.frame_type}",
                    start_tick=t_span.start,
                    stop_tick=t_span.stop,
                    payload_sha256=self.trace.payload_sha256 if ev.frame_type.startswith("data") else None,
                    partial_left=s0 < start_sample,
                    partial_right=s1 > end_sample,
                    metadata={
                        "frame_type": ev.frame_type,
                        "seq_num": ev.seq_num,
                        "rate_mbps": ev.rate_mbps,
                        "dropped": ev.dropped,
                    },
                )
            )

        return out, state, events
