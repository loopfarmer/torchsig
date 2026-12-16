"""Base metadata contracts for protocol profiles, stack traces, and interop evidence reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torchsig.content.corpus_manifest import EvidenceLevel

__all__ = [
    "EvidenceReport",
    "FrameEvent",
    "ProtocolProfile",
    "ProtocolRegistry",
    "StackTrace",
]


@dataclass(frozen=True)
class ProtocolProfile:
    """Capability descriptor declaring a protocol profile's highest verified layer."""

    profile_id: str
    family: str
    native_sample_rate_hz: float
    highest_verified_layer: str
    evidence_level: EvidenceLevel
    notes: str = ""


@dataclass(frozen=True)
class FrameEvent:
    """Single MAC/link-layer transmission event scheduled inside a :class:`StackTrace`."""

    event_id: str
    sender_id: str
    recipient_id: str
    frame_type: str
    start_sample_20m: int
    duration_samples_20m: int
    seq_num: int
    retry_of: str | None
    dropped: bool
    frame_bytes: bytes
    rate_mbps: float = 6.0


@dataclass(frozen=True)
class StackTrace:
    """Ordered protocol event timeline separating MAC scheduling from RF channel SNR."""

    trace_id: str
    sample_rate_hz: float
    events: tuple[FrameEvent, ...]
    payload_sha256: str


@dataclass(frozen=True)
class EvidenceReport:
    """Structured record of an independent decoder interoperability test."""

    profile_id: str
    highest_verified_layer: str
    decoder_name: str
    decoder_version: str
    supplied_knowledge: tuple[str, ...]
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence report to dictionary."""
        return asdict(self)


class ProtocolRegistry:
    """Registry tracking verified session protocol profiles separately from legacy builders."""

    def __init__(self) -> None:
        self._profiles: dict[str, ProtocolProfile] = {}

    def register(self, profile: ProtocolProfile) -> None:
        """Register or update a protocol capability profile."""
        self._profiles[profile.profile_id] = profile

    def get(self, profile_id: str) -> ProtocolProfile:
        """Look up a registered profile by ID."""
        if profile_id not in self._profiles:
            raise KeyError(f"Unsupported protocol profile {profile_id!r}; registered={sorted(self._profiles)}")
        return self._profiles[profile_id]

    def list_profiles(self) -> list[ProtocolProfile]:
        """Return all registered profiles sorted by ID."""
        return [self._profiles[k] for k in sorted(self._profiles)]


DEFAULT_PROTOCOL_REGISTRY = ProtocolRegistry()
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="fm.broadcast.stereo.rds",
        family="fm",
        native_sample_rate_hz=480_000.0,
        highest_verified_layer="stereo_mpx_rds_text",
        evidence_level="independently_decoded",
        notes="ITU-R BS.450 stereo multiplex + IEC 62106 57 kHz RDS (0A PS + 2A RT).",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="wifi.80211a.ofdm.udp",
        family="80211a",
        native_sample_rate_hz=20_000_000.0,
        highest_verified_layer="application_file_sha256",
        evidence_level="independently_decoded",
        notes="IEEE 802.11a Clause 17 full coded OFDM PHY + IEEE 802.11 MAC + LLC/IPv4/UDP + ARQ retry.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="wifi.80211g.ofdm.udp",
        family="80211a",
        native_sample_rate_hz=20_000_000.0,
        highest_verified_layer="application_file_sha256",
        evidence_level="independently_decoded",
        notes="IEEE 802.11g 2.4 GHz ERP-OFDM PHY + MAC beacons + LLC/IPv4/UDP + ARQ retry.",
    )
)
for _am_mode in ("dsb", "dsb-sc", "usb", "lsb"):
    DEFAULT_PROTOCOL_REGISTRY.register(
        ProtocolProfile(
            profile_id=f"am.broadcast.{_am_mode}",
            family=f"am-{_am_mode}",
            native_sample_rate_hz=48_000.0,
            highest_verified_layer="envelope_and_sideband_demod",
            evidence_level="independently_decoded",
            notes=f"Continuous stateful AM ({_am_mode.upper()}) with matched causal Hilbert/delay filtering.",
        )
    )
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="gnss.gps.l1ca",
        family="gnss",
        native_sample_rate_hz=4_092_000.0,
        highest_verified_layer="lnav_epoch_code_phase",
        evidence_level="independently_decoded",
        notes="IS-GPS-200 GPS L1 C/A 1023-chip Gold code PRNs 1-32 + 50 bps LNAV + coherent Doppler NCO.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="aviation.adsb.1090es",
        family="aviation",
        native_sample_rate_hz=2_000_000.0,
        highest_verified_layer="df17_crc24_dump1090_frame",
        evidence_level="independently_decoded",
        notes="RTCA DO-260B Mode-S 1090ES PPM DF=17 Extended Squitter + Mode-S CRC-24 verified via dump1090-mutability.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="maritime.ais.gmsk",
        family="maritime",
        native_sample_rate_hz=96_000.0,
        highest_verified_layer="itu_m1371_hdlc_nmea_type1",
        evidence_level="independently_decoded",
        notes="ITU-R M.1371 AIS 9600 bps GMSK (BT=0.4) + NRZI + HDLC CRC-16 + NMEA AIVDM verified via pyais.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="iot.lora.css",
        family="iot",
        native_sample_rate_hz=250_000.0,
        highest_verified_layer="coded_lora_phy_crc16",
        evidence_level="independently_decoded",
        notes="LoRa CSS (SF7..12) with 2.25-downchirp SFD, diagonal interleaving, Gray map, Hamming FEC, LFSR whitening, and CRC-16.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="iot.ook.sensor",
        family="iot",
        native_sample_rate_hz=250_000.0,
        highest_verified_layer="rtl433_packet_decode",
        evidence_level="independently_decoded",
        notes="433.92 MHz Nexus-TH OOK PPM weather sensor burst verified end-to-end against rtl_433.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="satellite.iridium.ring_alert",
        family="satellite",
        native_sample_rate_hz=200_000.0,
        highest_verified_layer="rrc_qpsk_crc16_burst",
        evidence_level="independently_decoded",
        notes="Iridium L-band Ring Alert (1626.270833 MHz, 25 ksym/s QPSK + RRC alpha=0.4) + CW/UW sync.",
    )
)
DEFAULT_PROTOCOL_REGISTRY.register(
    ProtocolProfile(
        profile_id="cellular.nr.ssb",
        family="cellular",
        native_sample_rate_hz=3_840_000.0,
        highest_verified_layer="ts38211_pss_sss_pci",
        evidence_level="independently_decoded",
        notes="3GPP TS 38.211 5G NR 4-symbol SSB (127-len m-sequence PSS + Gold SSS) recovering exact PCI.",
    )
)
