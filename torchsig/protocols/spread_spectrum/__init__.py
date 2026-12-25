"""Direct-sequence and frequency-hopping spread spectrum: codes, transmitters, receivers and detection theory."""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_MODULES: dict[str, tuple[str, ...]] = {
    "codes": (
        "BARKER_CODES",
        "PREFERRED_PAIRS",
        "PRIMITIVE_POLYNOMIALS",
        "aperiodic_correlation",
        "barker",
        "bipolar",
        "golay_pair",
        "gold_code",
        "gold_family",
        "gps_l1c_code",
        "kasami_large_set",
        "kasami_small_set",
        "keyed_long_code",
        "m_sequence",
        "ovsf",
        "periodic_correlation",
        "preferred_decimations",
        "walsh_hadamard",
        "weil_code",
        "zadoff_chu",
    ),
    "dsss": (
        "PSK_SCHEMES",
        "CdmaUser",
        "DsssWaveform",
        "TelemetryBurstConfig",
        "TelemetryHeader",
        "asynchronous_cdma",
        "bits_to_bytes",
        "bytes_to_bits",
        "crc16_ccitt",
        "low_probability_waveform",
        "modulate_telemetry_burst",
        "multicode_chips",
        "processing_gain_db",
        "psk_bits",
        "psk_symbols",
        "spread",
        "sum_waveforms",
    ),
    "dsss_receiver": (
        "Acquisition",
        "DespreadTrack",
        "LineDetection",
        "TelemetryPacket",
        "acquire",
        "cdma_effective_ebn0_db",
        "chip_matched_filter",
        "cyclic_correlation_detector",
        "delay_multiply_detector",
        "delay_multiply_pd",
        "demodulate_telemetry_burst",
        "despread",
        "power_law_detector",
        "psk_ber",
        "sample_at",
        "successive_interference_cancellation",
        "track",
    ),
    "fhss": (
        "HOP_DTYPE",
        "HOP_MODULATIONS",
        "ChannelPlan",
        "HopModulation",
        "HopNetwork",
        "HopWaveform",
        "Synthesizer",
        "assemble_hops",
        "build_hopper",
        "build_network",
        "check_fcc_15_247",
        "etsi_868_plan",
        "fcc_915_plan",
        "follower_interferer",
        "ism_2400_plan",
        "uniform_plan",
    ),
    "fhss_receiver": (
        "DELAY_DTYPE",
        "DETECTION_DTYPE",
        "EmitterEstimate",
        "SyntheticDelay",
        "demodulate_hop",
        "demodulate_hops",
        "detect_hops",
        "estimate_channel_raster",
        "estimate_hop_period",
        "extract_hop",
        "hop_delays",
        "hop_transient_hz",
        "sort_hops",
        "synthetic_bandwidth_delay",
    ),
    "hop_sequences": (
        "adaptive_remap",
        "block_hop_sequence",
        "coset_net",
        "costas_sidelobe",
        "hamming_correlation",
        "keyed_hop_sequence",
        "lempel_greenberger_bound",
        "lempel_greenberger_sequence",
        "lfsr_hop_sequence",
        "reed_solomon_sequence",
        "welch_costas_sequence",
    ),
    "ieee80211b": (
        "CHIP_RATE_80211B_HZ",
        "Packet80211b",
        "append_fcs32",
        "cck_codewords",
        "check_fcs32",
        "demodulate_80211b",
        "encode_80211b",
        "modulate_80211b",
        "plcp_crc16",
        "scramble_80211b",
    ),
    "ieee802154": (
        "CHIP_WORDS_802154",
        "Packet802154",
        "crc16_802154",
        "demodulate_802154",
        "modulate_802154",
    ),
    "lr_fhss": (
        "LR_FHSS_BIT_RATE_HZ",
        "LrFhssConfig",
        "LrFhssFrame",
        "decode_lr_fhss",
        "encode_lr_fhss",
        "lr_fhss_hop_grid",
        "lr_fhss_waveform",
    ),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load a public symbol on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List loaded and lazily available names."""
    return lazy_dir(globals(), _EXPORTS)
