"""Multi-SV lower-RNSS GNSS constellation & N310/X410 dual-channel CVTT + PNT simulator.

Covers the full lower GNSS band (`1164–1300 MHz`):
  - GPS / QZSS: `L5`, `L5S`, `L2 / L2C` (CM+CL), `L6` (Kasami)
  - Galileo: `E5a`, `E5b`, `E5 AltBOC(15, 10)`, `E6` (E6B/C)
  - BeiDou: `B2a`, `B2b`, `B2I`, `B2 ACE-BOC(15, 10)`, `B3 / B3I`
  - GLONASS: `G3` (L3OC CDMA), `G2` (L2OF FDMA `k in [-7..+6]` + L2OC CDMA)

Provides:
  - ``N310_SAMPLE_RATE_PROFILES`` and ``N310_LOWER_GNSS_CAPTURE_MODES`` for Ettus USRP N310
    (`dual_dwell` on 1 port, `core_100mhz` continuous, and `wideband_153p6` dual-LO / X410).
  - Exact continuous-phase multi-band composite capture with dispersive `1/f^2` ionosphere,
    per-band receiver IFB, band-limited barrage jamming, DME/radar pulse injection, multipath,
    spoofing, Allan-deviation oscillator random walk, and dynamic RX velocity Doppler.

The signals in ``PUBLISHED_CODE_SIGNALS`` carry the codes real satellites send
(:mod:`torchsig.protocols.gnss.ranging_codes`). The others (L5S, B2b, B3I, G3, L2OC, E6, L6) use stand-in codes of the
right length and rate: they put the right power in the right band, but no receiver should be tested on tracking them.
There is no navigation data on any signal; ``torchsig.protocols.gnss`` has sources that carry it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, SceneManifest
from torchsig.geo.channels.geometric_rt import GeometricRTChannelProvider
from torchsig.protocols.gnss import ranging_codes

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "GALILEO_E5B_SEC_I",
    "GNSS_BAND_CARRIERS_HZ",
    "GPS_L5_NH10",
    "GPS_L5_NH20",
    "LOWER_GNSS_SIGNAL_SPECS",
    "N310_LOWER_GNSS_CAPTURE_MODES",
    "N310_SAMPLE_RATE_PROFILES",
    "N321_LOWER_GNSS_CAPTURE_MODES",
    "N321_SAMPLE_RATE_PROFILES",
    "PUBLISHED_CODE_SIGNALS",
    "GNSSChannelBCapture",
    "GNSSSnapshotEpoch",
    "LowerGNSSDwellSlice",
    "LowerGNSSMultiBandCapture",
    "SVEphemerisState",
    "build_gnss_sky_constellation",
    "build_lower_gnss_full_constellation",
    "generate_gnss_b2_aceboc_waveform",
    "generate_gnss_b3i_waveform",
    "generate_gnss_e5_altboc_waveform",
    "generate_gnss_e5b_waveform",
    "generate_gnss_e6_waveform",
    "generate_gnss_g2_waveform",
    "generate_gnss_g3_waveform",
    "generate_gnss_l2c_waveform",
    "generate_gnss_l5_waveform",
    "generate_gnss_l6_waveform",
    "resolve_gnss_signal_carrier_hz",
    "simulate_gnss_channel_b_capture",
    "simulate_lower_gnss_multiband_capture",
]

GNSSConstellation = Literal["GPS", "GAL", "BDS", "GLO", "QZS"]
GNSSBand = str

_SIGNAL_ALIASES: dict[str, str] = {
    "l2": "l2c",
    "b3": "b3i",
    "l5": "l5_e5a",
    "e5a": "l5_e5a",
    "g2_fdma": "g2",
    "g2_oc": "g2_cdma",
}

LOWER_GNSS_SIGNAL_SPECS: dict[str, dict[str, Any]] = {
    "l5_e5a": {"carrier_hz": 1_176_450_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "GPS", "modulation": "QPSK(10)", "null_bw_hz": 20.46e6},
    "l5s": {"carrier_hz": 1_176_450_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "QZS", "modulation": "QPSK(10)", "null_bw_hz": 20.46e6},
    "b2a": {"carrier_hz": 1_176_450_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "BDS", "modulation": "QPSK(10)", "null_bw_hz": 20.46e6},
    "e5_altboc": {"carrier_hz": 1_191_795_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "GAL", "modulation": "AltBOC(15,10)", "null_bw_hz": 51.15e6},
    "b2_aceboc": {"carrier_hz": 1_191_795_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "BDS", "modulation": "ACE-BOC(15,10)", "null_bw_hz": 51.15e6},
    "g3": {"carrier_hz": 1_202_025_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "GLO", "modulation": "QPSK(10)", "null_bw_hz": 20.46e6},
    "e5b": {"carrier_hz": 1_207_140_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "GAL", "modulation": "QPSK(10)", "null_bw_hz": 20.46e6},
    "b2b": {"carrier_hz": 1_207_140_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "BDS", "modulation": "QPSK(10)", "null_bw_hz": 20.46e6},
    "b2i": {"carrier_hz": 1_207_140_000.0, "chip_rate_hz": 2.046e6, "code_len": 2046, "code_period_s": 0.001, "constellation": "BDS", "modulation": "BPSK(2)", "null_bw_hz": 4.092e6},
    "l2c": {"carrier_hz": 1_227_600_000.0, "chip_rate_hz": 1.023e6, "code_len": 20460, "code_period_s": 0.020, "constellation": "GPS", "modulation": "BPSK(1)-CM/CL", "null_bw_hz": 2.046e6},
    "g2": {"carrier_hz": 1_246_000_000.0, "chip_rate_hz": 0.511e6, "code_len": 511, "code_period_s": 0.001, "constellation": "GLO", "modulation": "FDMA-BPSK(0.511)", "null_bw_hz": 1.022e6},
    "g2_cdma": {"carrier_hz": 1_248_060_000.0, "chip_rate_hz": 1.023e6, "code_len": 1023, "code_period_s": 0.001, "constellation": "GLO", "modulation": "BPSK(1)", "null_bw_hz": 2.046e6},
    "b3i": {"carrier_hz": 1_268_520_000.0, "chip_rate_hz": 10.23e6, "code_len": 10230, "code_period_s": 0.001, "constellation": "BDS", "modulation": "BPSK(10)", "null_bw_hz": 20.46e6},
    "e6": {"carrier_hz": 1_278_750_000.0, "chip_rate_hz": 5.115e6, "code_len": 5115, "code_period_s": 0.001, "constellation": "GAL", "modulation": "QPSK(5)", "null_bw_hz": 10.23e6},
    "l6": {"carrier_hz": 1_278_750_000.0, "chip_rate_hz": 5.115e6, "code_len": 10230, "code_period_s": 0.002, "constellation": "QZS", "modulation": "QPSK(5)-Kasami", "null_bw_hz": 10.23e6},
}

# Signals whose every component has its published code here. "b2_aceboc" is not one: its B2a half is real, B2b is not.
PUBLISHED_CODE_SIGNALS: frozenset[str] = frozenset({"l5_e5a", "b2a", "e5b", "e5_altboc", "b2i", "l2c", "g2"})

GNSS_BAND_CARRIERS_HZ: dict[str, float] = {
    "l5_e5a": 1_176_450_000.0,
    "e5b": 1_207_140_000.0,
    "e5_altboc": 1_191_795_000.0,
    "l5s": 1_176_450_000.0,
    "b2a": 1_176_450_000.0,
    "b2_aceboc": 1_191_795_000.0,
    "g3": 1_202_025_000.0,
    "b2b": 1_207_140_000.0,
    "b2i": 1_207_140_000.0,
    "l2c": 1_227_600_000.0,
    "g2": 1_246_000_000.0,
    "g2_cdma": 1_248_060_000.0,
    "b3i": 1_268_520_000.0,
    "e6": 1_278_750_000.0,
    "l6": 1_278_750_000.0,
    # Composite capture center frequencies
    "lower_gnss_dwell_a": 1_192_000_000.0,
    "lower_gnss_dwell_b": 1_256_000_000.0,
    "lower_gnss_core_100mhz": 1_212_000_000.0,
    "lower_gnss_wideband": 1_225_000_000.0,
    "lower_gnss_n321_200mhz": 1_232_000_000.0,
    "lower_gnss_n321_gnss_adsb": 1_188_000_000.0,
}

# Hardware capture modes covering the lower RNSS span (1164–1300 MHz)
N310_LOWER_GNSS_CAPTURE_MODES: dict[str, dict[str, Any]] = {
    "dual_dwell_1ch": {
        "hardware": "1x USRP N310 spare DB1 port (AD9371 timed LO hop)",
        "dwell_a_fc_hz": 1_192_000_000.0,
        "dwell_b_fc_hz": 1_256_000_000.0,
        "sample_rate_hz": 61_440_000.0,
        "signals_dwell_a": ("l5_e5a", "l5s", "e5_altboc", "b2_aceboc", "g3", "b2i"),
        "signals_dwell_b": ("l2c", "g2", "g2_cdma", "b3i", "e6", "l6"),
        "coverage_count": "All civil lower-GNSS signals",
    },
    "core_100mhz_1ch": {
        "hardware": "1x USRP N310 spare DB1 port (no LO hop, 100 MHz AD9371 IBW)",
        "fc_hz": 1_212_000_000.0,
        "sample_rate_hz": 122_880_000.0,
        "signals": ("l5_e5a", "l5s", "e5_altboc", "b2_aceboc", "g3", "b2i", "l2c", "g2", "g2_cdma"),
        "coverage_count": "9/12 signals (drops B3I, E6, L6 above 1262 MHz)",
    },
    "wideband_dual_lo_or_x410": {
        "hardware": "Dedicated N310 dual-LO (DB0+DB1) or USRP X410/X440 (200+ MHz IBW)",
        "fc_hz": 1_225_000_000.0,
        "sample_rate_hz": 153_600_000.0,
        "signals": ("l5_e5a", "l5s", "e5_altboc", "b2_aceboc", "g3", "b2i", "l2c", "g2", "g2_cdma", "b3i", "e6", "l6"),
        "coverage_count": "All lower-GNSS signals, simultaneous and continuous",
    },
}

# Exact Ettus USRP N321 (2x Rhodium 200 MHz IBW + 1:4 star LO dist + XC7Z100 + 2 GiB PL DDR3) profiles
N321_SAMPLE_RATE_PROFILES: dict[str, dict[str, Any]] = {
    "n321_200p0_gnss_200p0": {
        "mcr_hz": 200_000_000.0,
        "surv_fs_hz": 200_000_000.0,
        "gnss_fs_hz": 200_000_000.0,
        "gnss_fc_lo_hz": 1_232_000_000.0,
        "altboc_decim": "3 (200.0 -> 66.67 MS/s exact odd Kaiser FIR)",
        "pll_family": "200 MHz telecom/instrument clock",
        "supports_full_lower_rnss_single_ch": True,
        "analog_ibw_hz": 200_000_000.0,
    },
    "n321_245p76_gnss_245p76": {
        "mcr_hz": 245_760_000.0,
        "surv_fs_hz": 245_760_000.0,
        "gnss_fs_hz": 245_760_000.0,
        "gnss_fc_lo_hz": 1_232_000_000.0,
        "altboc_decim": "4 (245.76 -> 61.44 MS/s exact integer HB)",
        "pll_family": "LTE/5G NR 245.76 MHz clock",
        "supports_full_lower_rnss_single_ch": True,
        "analog_ibw_hz": 200_000_000.0,
    },
    "n321_250p0_gnss_250p0": {
        "mcr_hz": 250_000_000.0,
        "surv_fs_hz": 250_000_000.0,
        "gnss_fs_hz": 250_000_000.0,
        "gnss_fc_lo_hz": 1_232_000_000.0,
        "altboc_decim": "4 (250.0 -> 62.5 MS/s exact integer HB)",
        "pll_family": "Ethernet-friendly 250 MHz clock",
        "supports_full_lower_rnss_single_ch": True,
        "analog_ibw_hz": 200_000_000.0,
    },
    "n321_245p76_gnss_plus_adsb1090": {
        "mcr_hz": 245_760_000.0,
        "surv_fs_hz": 245_760_000.0,
        "gnss_fs_hz": 245_760_000.0,
        "gnss_fc_lo_hz": 1_188_000_000.0,
        "altboc_decim": "4 (245.76 -> 61.44 MS/s exact integer HB)",
        "pll_family": "LTE/5G NR 245.76 MHz clock",
        "supports_full_lower_rnss_single_ch": True,
        "bonus_adsb_1090_in_band": True,
        "analog_ibw_hz": 200_000_000.0,
    },
}

_ALL_12_LOWER_GNSS_SIGNALS: tuple[str, ...] = (
    "l5_e5a", "l5s", "e5_altboc", "b2_aceboc", "g3", "b2i",
    "l2c", "g2", "g2_cdma", "b3i", "e6", "l6",
)

N321_LOWER_GNSS_CAPTURE_MODES: dict[str, dict[str, Any]] = {
    "n321_200mhz_single_ch_full": {
        "hardware": "1x USRP N321 (RX0: 200 MHz surv, RX1: full 136 MHz lower-RNSS @ 1232 MHz, zero LO hop)",
        "fc_hz": 1_232_000_000.0,
        "sample_rate_hz": 245_760_000.0,
        "signals": _ALL_12_LOWER_GNSS_SIGNALS,
        "guard_band_mhz_each_side": 32.0,
        "coverage_count": "All lower-GNSS signals, simultaneous and continuous",
    },
    "n321_245p76_gnss_plus_adsb": {
        "hardware": "1x USRP N321 (RX1 @ 1188 MHz captures 1090ES ADS-B + all 12 lower-RNSS signals simultaneously)",
        "fc_hz": 1_188_000_000.0,
        "sample_rate_hz": 245_760_000.0,
        "signals": _ALL_12_LOWER_GNSS_SIGNALS,
        "bonus_anchor": "adsb_1090es",
        "coverage_count": "All lower-GNSS + 1090 MHz ADS-B anchor on 1 port",
    },
    "n321_plus_n320_star_array": {
        "hardware": "1x N321 master (1:4 internal star LO OUT0..OUT3) + up to 3x N320 slaves (8-ch coherent 200 MHz array)",
        "fc_hz": 1_232_000_000.0,
        "sample_rate_hz": 245_760_000.0,
        "signals": _ALL_12_LOWER_GNSS_SIGNALS,
        "coverage_count": "Up to 8x 200 MHz phase-coherent channels + continuous all-band GNSS timing master",
    },
}


_DEFAULT_SIGNALS: dict[str, tuple[str, ...]] = {
    "GPS": ("l5_e5a", "l2c"),
    "GAL": ("e5_altboc", "e6"),
    "BDS": ("b2_aceboc", "b3i"),
    "GLO": ("g3", "g2", "g2_cdma"),
    "QZS": ("l5s", "l6"),
}


def _default_signals(constellation: str, prn_id: int) -> tuple[str, ...]:
    """Lower-band signals of a satellite that lists none; BeiDou-2 (PRN 18 and below) sends B2I in place of B2a and B2b."""
    if constellation == "BDS" and int(prn_id) <= 18:  # noqa: PLR2004 - BeiDou-2
        return ("b2i", "b3i")
    return _DEFAULT_SIGNALS.get(constellation, ())


def _normalize_signal_band(signal_band: str) -> str:
    b = str(signal_band).lower().strip()
    return _SIGNAL_ALIASES.get(b, b)


def resolve_gnss_signal_carrier_hz(signal_band: str, fdma_channel_k: int = 0) -> float:
    """Return exact RF carrier frequency (Hz), applying GLONASS G2 FDMA channel offset."""
    b = _normalize_signal_band(signal_band)
    if b == "g2":
        return 1_246_000_000.0 + float(int(fdma_channel_k)) * 437_500.0
    if b in LOWER_GNSS_SIGNAL_SPECS:
        return float(LOWER_GNSS_SIGNAL_SPECS[b]["carrier_hz"])
    if b in GNSS_BAND_CARRIERS_HZ:
        return float(GNSS_BAND_CARRIERS_HZ[b])
    raise ValueError(f"Unknown GNSS signal band {signal_band!r}")

# IS-GPS-705 Neuman-Hoffman secondary codes (+1/-1 mapped from 0/1)
GPS_L5_NH10: tuple[int, ...] = (1, 1, 1, 1, -1, -1, 1, -1, 1, -1)
GPS_L5_NH20: tuple[int, ...] = (
    1, 1, 1, 1, 1, -1, 1, 1, -1, -1,
    1, -1, 1, -1, 1, 1, -1, -1, -1, 1,
)

# Galileo E5b-I secondary code CS4 ("1110", logic 1 is -1)
GALILEO_E5B_SEC_I: tuple[int, ...] = (-1, -1, -1, 1)
# BeiDou B2a data secondary code "00010"
BEIDOU_B2A_DATA_SEC: tuple[int, ...] = (1, 1, 1, -1, 1)


def _build_stand_in_secondary_100() -> tuple[int, ...]:
    state = 0x5A3D9
    out: list[int] = []
    for _ in range(100):
        out.append(1 if (state & 1) else -1)
        fb = ((state >> 0) ^ (state >> 2) ^ (state >> 5) ^ (state >> 9)) & 1
        state = (state >> 1) | (fb << 18)
    return tuple(out)


_STAND_IN_SEC_100: tuple[int, ...] = _build_stand_in_secondary_100()

# Exact Ettus USRP N310 (2x AD9371 + XC7Z100) master clock & Channel-B GNSS rate profiles
N310_SAMPLE_RATE_PROFILES: dict[str, dict[str, Any]] = {
    "n310_122p88_gnss_61p44": {
        "mcr_hz": 122_880_000.0,
        "surv_fs_hz": 122_880_000.0,
        "gnss_fs_hz": 61_440_000.0,
        "gnss_decimation": "2 (exact integer CIC/HB)",
        "pll_family": "LTE/5G NR telecom clock",
        "supports_e5_altboc_full_bw": True,
    },
    "n310_125p0_gnss_62p5": {
        "mcr_hz": 125_000_000.0,
        "surv_fs_hz": 125_000_000.0,
        "gnss_fs_hz": 62_500_000.0,
        "gnss_decimation": "2 (exact integer CIC/HB)",
        "pll_family": "Ethernet-friendly 125 MHz clock",
        "supports_e5_altboc_full_bw": True,
    },
    "n310_125p0_gnss_61p44": {
        "mcr_hz": 125_000_000.0,
        "surv_fs_hz": 125_000_000.0,
        "gnss_fs_hz": 61_440_000.0,
        "gnss_decimation": "384/781.25 (rational polyphase)",
        "pll_family": "Ethernet-friendly 125 MHz clock",
        "supports_e5_altboc_full_bw": True,
    },
    "n310_153p6_gnss_61p44": {
        "mcr_hz": 153_600_000.0,
        "surv_fs_hz": 153_600_000.0,
        "gnss_fs_hz": 61_440_000.0,
        "gnss_decimation": "5/2 (exact 2:5 polyphase)",
        "pll_family": "5G NR 153.6 MHz clock",
        "supports_e5_altboc_full_bw": True,
    },
    "n310_153p6_gnss_76p8": {
        "mcr_hz": 153_600_000.0,
        "surv_fs_hz": 153_600_000.0,
        "gnss_fs_hz": 76_800_000.0,
        "gnss_decimation": "2 (exact integer CIC/HB)",
        "pll_family": "5G NR 153.6 MHz clock",
        "supports_e5_altboc_full_bw": True,
    },
}


@dataclass(frozen=True)
class SVEphemerisState:
    """Broadcast-equivalent GNSS satellite state at reference epoch ``t0``."""

    sv_id: str
    constellation: GNSSConstellation
    prn_id: int
    pos_enu_m: tuple[float, float, float]
    vel_enu_mps: tuple[float, float, float]
    elevation_deg: float
    azimuth_deg: float
    sv_clock_bias_s: float
    sv_clock_drift_sps: float
    cn0_dbhz: float = 44.0
    fdma_channel_k: int = 0
    signals: tuple[str, ...] = ()


@dataclass(frozen=True)
class LowerGNSSDwellSlice:
    """One RF LO dwell capture across all sites (used directly or as Dwell A/B)."""

    dwell_id: str
    fc_lo_hz: float
    sample_rate_hz: float
    epoch_time_s: float
    active_signals: tuple[str, ...]
    site_iq: dict[str, np.ndarray]
    local_sample_offsets: dict[str, int]
    per_site_rf_phase_rad: dict[str, float]
    jammer_band_hz: tuple[float, float] | None = None
    dme_pulses_injected: bool = False


@dataclass(frozen=True)
class LBandInterfererSpec:
    """Physical specification for a multi-site above-noise-floor L-band emitter on RX1."""

    emitter_id: str
    kind: Literal[
        "radar_lfm_chirp",
        "radar_pulsed",
        "dme_tacan_x",
        "dme_tacan_y",
        "jammer_cw",
        "jammer_swept",
        "jammer_barrage",
        "gnss_spoofer",
    ]
    pos_enu_m: tuple[float, float, float]
    vel_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fc_hz: float = 1_260_000_000.0
    bw_hz: float = 4_000_000.0
    ref_snr_db_at_1km: float = 24.0
    pulse_width_s: float = 16e-6
    pri_s: float = 400e-6
    t_emit_s: float = 0.00025
    sweep_rate_hz_per_s: float = 0.0
    path_loss_exp: float = 2.0
    spoof_prn_id: int = 1
    spoof_signal_band: str = "l5_e5a"


@dataclass(frozen=True)
class LowerGNSSMultiBandCapture:
    """Multi-epoch, multi-band lower-GNSS capture bundle for CVTT & 3D PNT evaluation."""

    capture_mode: str
    sv_ephemeris: tuple[SVEphemerisState, ...]
    epochs: tuple[tuple[LowerGNSSDwellSlice, ...], ...]
    true_boot_clock_offsets_s: dict[str, float]
    true_freq_offsets_ppm: dict[str, float]
    true_drift_rate_ppb_per_s: dict[str, float]
    true_inter_channel_delay_s: dict[str, float]
    per_band_ifb_ns_per_site: dict[str, dict[str, float]]
    per_epoch_true_clock_offsets_s: dict[str, list[float]] = field(default_factory=dict)
    per_epoch_true_freq_offsets_ppm: dict[str, list[float]] = field(default_factory=dict)
    per_epoch_true_rx_pos_enu_m: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    per_epoch_true_rx_vel_enu_mps: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    iono_z_l5_m: float = 3.2
    lband_emitter_truth: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class GNSSSnapshotEpoch:
    """One epoch of spare Channel-B GNSS IQ across all sites."""

    epoch_time_s: float
    site_iq: dict[str, np.ndarray]
    # True integer-sample hardware counter offset per site (models unsynchronized free-running ADC boot)
    local_sample_offsets: dict[str, int]
    per_site_visible_svs: dict[str, tuple[str, ...]]
    per_site_multipath_svs: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class GNSSChannelBCapture:
    """Multi-epoch Channel-B GNSS capture bundle with ground truth for CVTT verification."""

    gnss_band: str
    carrier_hz: float
    sample_rate_hz: float
    chip_rate_hz: float
    sv_ephemeris: tuple[SVEphemerisState, ...]
    epochs: tuple[GNSSSnapshotEpoch, ...]
    true_boot_clock_offsets_s: dict[str, float]
    true_freq_offsets_ppm: dict[str, float]
    true_drift_rate_ppb_per_s: dict[str, float]
    true_inter_channel_delay_s: dict[str, float]
    per_epoch_true_clock_offsets_s: dict[str, list[float]] = field(default_factory=dict)
    per_epoch_true_freq_offsets_ppm: dict[str, list[float]] = field(default_factory=dict)


_EARTH_RADIUS_M = 6_371_000.0
_EARTH_ROTATION_RADPS = 7.292115e-5

_PRN_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _lfsr_bits(length: int, taps: tuple[int, ...], seed_state: int) -> np.ndarray:
    n_reg = max(taps)
    mask = (1 << n_reg) - 1
    state = max(1, int(seed_state) & mask)
    out = np.empty(length, dtype=np.int8)
    for i in range(length):
        out[i] = state & 1
        fb = 0
        for tp in taps:
            fb ^= (state >> (tp - 1)) & 1
        state = ((state >> 1) | (fb << (n_reg - 1))) & mask
    return out


_PUBLISHED_CODES: dict[str, Callable[[int], np.ndarray]] = {
    "l5_i": lambda prn: ranging_codes.gps_l5_code(prn, "I"),
    "l5_q": lambda prn: ranging_codes.gps_l5_code(prn, "Q"),
    "l2c_cm": lambda prn: ranging_codes.gps_l2c_code(prn, "CM"),
    "l2c_cl": lambda prn: ranging_codes.gps_l2c_code(prn, "CL"),
    "e5a_i": lambda prn: ranging_codes.galileo_e5_code(prn, "aI"),
    "e5a_q": lambda prn: ranging_codes.galileo_e5_code(prn, "aQ"),
    "e5b_i": lambda prn: ranging_codes.galileo_e5_code(prn, "bI"),
    "e5b_q": lambda prn: ranging_codes.galileo_e5_code(prn, "bQ"),
    "b2a_i": lambda prn: ranging_codes.beidou_b2a_code(prn, "D"),
    "b2a_q": lambda prn: ranging_codes.beidou_b2a_code(prn, "P"),
    "b2i": ranging_codes.beidou_b1i_code,
    "g2": lambda _: ranging_codes.glonass_st_code(),
}


def _get_primary_prn(tag: str, prn_id: int) -> np.ndarray:
    """+/-1 primary code of one signal component: the published one, or a stand-in where this package has none.

    The stand-ins (``l5s_*``, ``b2b_*``, ``b3i``, ``g3_*``, ``g2_cdma``, ``e6_*``, ``l6_*``) have the right length and rate
    only. Some correlate more than the real codes do (up to 0.6 for ``e6_b``/``e6_c``).
    """
    key = (tag, int(prn_id))
    cached = _PRN_CACHE.get(key)
    if cached is not None:
        return cached
    pid = int(prn_id)
    if tag in _PUBLISHED_CODES:
        arr = _PUBLISHED_CODES[tag](pid).astype(np.float64)
        _PRN_CACHE[key] = arr
        return arr
    if tag == "l5s_i":
        xa = _lfsr_bits(10230, (13, 12, 10, 9), 0x172B)
        xb = _lfsr_bits(10230, (13, 12, 8, 7, 6, 4, 3, 1), 0x12A7 ^ (pid * 0x15D))
    elif tag == "l5s_q":
        xa = _lfsr_bits(10230, (13, 12, 10, 9), 0x14E5)
        xb = _lfsr_bits(10230, (13, 12, 8, 7, 6, 4, 3, 1), 0x0C3B ^ (pid * 0x179))
    elif tag == "b2b_i":
        xa = _lfsr_bits(10230, (14, 12, 7, 1), 0x2F31)
        xb = _lfsr_bits(10230, (14, 11, 9, 5, 2, 1), 0x1E65 ^ (pid * 0x14F))
    elif tag == "b2b_q":
        xa = _lfsr_bits(10230, (14, 12, 7, 1), 0x25C7)
        xb = _lfsr_bits(10230, (14, 11, 9, 5, 2, 1), 0x1729 ^ (pid * 0x1A9))
    elif tag == "b3i":
        xa = _lfsr_bits(10230, (13, 4, 3, 1), 0x1A6B)
        xb = _lfsr_bits(10230, (13, 11, 8, 7, 5, 2, 1), 0x0D97 ^ (pid * 0x163))
    elif tag == "g3_i":
        xa = _lfsr_bits(10230, (14, 13, 10, 6, 1), 0x35B9)
        xb = _lfsr_bits(10230, (14, 9, 7, 4, 1), 0x28E3 ^ (pid * 0x17F))
    elif tag == "g3_q":
        xa = _lfsr_bits(10230, (14, 13, 10, 6, 1), 0x2745)
        xb = _lfsr_bits(10230, (14, 9, 7, 4, 1), 0x1C7B ^ (pid * 0x19B))
    elif tag == "g2_cdma":
        xa = _lfsr_bits(1023, (10, 7, 3, 1), 0x3AB)
        xb = _lfsr_bits(1023, (10, 8, 5, 2, 1), 0x255 ^ (pid * 0x3D))
    elif tag == "e6_b":
        xa = _lfsr_bits(5115, (13, 11, 8, 3, 1), 0x14F3)
        xb = _lfsr_bits(5115, (13, 10, 6, 4, 1), 0x0BD7 ^ (pid * 0x11F))
    elif tag == "e6_c":
        xa = _lfsr_bits(5115, (13, 11, 8, 3, 1), 0x1C29)
        xb = _lfsr_bits(5115, (13, 10, 6, 4, 1), 0x136D ^ (pid * 0x143))
    elif tag == "l6_d":
        xa = _lfsr_bits(10230, (13, 10, 7, 4, 1), 0x1D57)
        xb = _lfsr_bits(10230, (13, 12, 5, 3, 1), 0x0F13 ^ (pid * 0x19D))
    elif tag == "l6_e":
        xa = _lfsr_bits(10230, (13, 10, 7, 4, 1), 0x16B1)
        xb = _lfsr_bits(10230, (13, 12, 5, 3, 1), 0x0A8F ^ (pid * 0x1C1))
    else:
        raise ValueError(f"Unknown PRN tag {tag!r}")
    arr = (1.0 - 2.0 * (xa ^ xb)).astype(np.float64)
    _PRN_CACHE[key] = arr
    return arr


def _overlay(secondary: Sequence[int] | np.ndarray, period_index: np.ndarray) -> np.ndarray:
    """Secondary-code chip of each primary-code period."""
    sec = np.asarray(secondary, dtype=np.float64)
    return sec[period_index % sec.size]


def _default_chip_rate(fs_hz: float, band: str) -> float:
    b = _normalize_signal_band(band)
    fs = float(fs_hz)
    if b in ("e5_altboc", "b2_aceboc"):
        return 10.23e6 if fs >= 58.0e6 else 0.16 * fs
    if b in ("l5_e5a", "e5b"):
        return 10.23e6 if fs >= 22.0e6 else 0.40 * fs
    if b in LOWER_GNSS_SIGNAL_SPECS:
        return float(LOWER_GNSS_SIGNAL_SPECS[b]["chip_rate_hz"])
    return 10.23e6 if fs >= 22.0e6 else 0.40 * fs


def _eval_gnss_l5_at_times(
    t_code_s: np.ndarray,
    *,
    prn_id: int,
    chip_rate_hz: float = 10.23e6,
    include_secondary_code: bool = True,
) -> np.ndarray:
    code_len = 10230
    prn_i = _get_primary_prn("l5_i", prn_id)
    prn_q = _get_primary_prn("l5_q", prn_id)
    total_chips = np.floor(t_code_s * float(chip_rate_hz)).astype(np.int64)
    c_idx = total_chips % code_len
    sig_i = prn_i[c_idx]
    sig_q = prn_q[c_idx]
    if include_secondary_code:
        ms_idx = np.floor_divide(total_chips, code_len)
        sig_i = sig_i * _overlay(GPS_L5_NH10, ms_idx)
        sig_q = sig_q * _overlay(GPS_L5_NH20, ms_idx)
    return (sig_i - 1j * sig_q) / math.sqrt(2.0)  # Q5 lags I5 by 90 deg (IS-GPS-705)


def _eval_gnss_e5b_at_times(
    t_code_s: np.ndarray,
    *,
    prn_id: int,
    chip_rate_hz: float = 10.23e6,
    include_secondary_code: bool = True,
) -> np.ndarray:
    code_len = 10230
    prn_i = _get_primary_prn("e5b_i", prn_id)
    prn_q = _get_primary_prn("e5b_q", prn_id)
    total_chips = np.floor(t_code_s * float(chip_rate_hz)).astype(np.int64)
    c_idx = total_chips % code_len
    sig_i = prn_i[c_idx]
    sig_q = prn_q[c_idx]
    if include_secondary_code:
        ms_idx = np.floor_divide(total_chips, code_len)
        sig_i = sig_i * _overlay(GALILEO_E5B_SEC_I, ms_idx)
        sig_q = sig_q * _overlay(ranging_codes.galileo_e5_secondary(prn_id, "bQ"), ms_idx)
    return (sig_i + 1j * sig_q) / math.sqrt(2.0)


def _altboc_constant_envelope(sa_i: np.ndarray, sa_q: np.ndarray, sb_i: np.ndarray, sb_q: np.ndarray, subcarrier_cycles: np.ndarray) -> np.ndarray:
    """Constant-envelope AltBOC of four equal-power +/-1 chip streams (Galileo OS SIS ICD, E5 signal, equation 3).

    ``a`` is the lower sideband and ``b`` the upper one. The four-level sub-carriers and the product terms make the
    magnitude exactly 1 at every instant, so no sample needs limiting.
    """
    r2 = math.sqrt(2.0)
    single = 0.5 * np.array([r2 + 1, 1, -1, -r2 - 1, -r2 - 1, -1, 1, r2 + 1])
    product = 0.5 * np.array([1 - r2, 1, -1, r2 - 1, r2 - 1, -1, 1, 1 - r2])
    k = np.floor(8.0 * subcarrier_cycles).astype(np.int64) % 8
    q = (k - 2) % 8  # a quarter of a sub-carrier period earlier
    ea, eb = sa_i + 1j * sa_q, sb_i + 1j * sb_q
    pa = sb_i * sb_q * (sa_q + 1j * sa_i)
    pb = sa_i * sa_q * (sb_q + 1j * sb_i)
    out = ea * (single[k] - 1j * single[q]) + eb * (single[k] + 1j * single[q])
    out += pa * (product[k] - 1j * product[q]) + pb * (product[k] + 1j * product[q])
    return out / (2.0 * r2)


def _eval_gnss_e5_altboc_at_times(
    t_code_s: np.ndarray,
    *,
    prn_id: int,
    chip_rate_hz: float = 10.23e6,
    include_secondary_code: bool = True,
) -> np.ndarray:
    code_len = 10230
    rc = float(chip_rate_hz)
    f_sub = 1.5 * rc  # Exact AltBOC(15, 10): 15.345 / 10.23 = 1.5
    e5a_i = _get_primary_prn("e5a_i", prn_id)
    e5a_q = _get_primary_prn("e5a_q", prn_id)
    e5b_i = _get_primary_prn("e5b_i", prn_id)
    e5b_q = _get_primary_prn("e5b_q", prn_id)

    total_chips = np.floor(t_code_s * rc).astype(np.int64)
    c_idx = total_chips % code_len
    sa_i = e5a_i[c_idx]
    sa_q = e5a_q[c_idx]
    sb_i = e5b_i[c_idx]
    sb_q = e5b_q[c_idx]
    if include_secondary_code:
        ms_idx = np.floor_divide(total_chips, code_len)
        sa_i = sa_i * _overlay(ranging_codes.galileo_e5_secondary(prn_id, "aI"), ms_idx)
        sa_q = sa_q * _overlay(ranging_codes.galileo_e5_secondary(prn_id, "aQ"), ms_idx)
        sb_i = sb_i * _overlay(GALILEO_E5B_SEC_I, ms_idx)
        sb_q = sb_q * _overlay(ranging_codes.galileo_e5_secondary(prn_id, "bQ"), ms_idx)

    return _altboc_constant_envelope(sa_i, sa_q, sb_i, sb_q, f_sub * t_code_s)


def _eval_gnss_qpsk_1ms_at_times(
    t_code_s: np.ndarray,
    *,
    tag_i: str,
    tag_q: str,
    prn_id: int,
    chip_rate_hz: float,
    code_len: int,
    sec_i: Sequence[int] | np.ndarray | None = None,
    sec_q: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    pi_c = _get_primary_prn(tag_i, prn_id)
    pq_c = _get_primary_prn(tag_q, prn_id)
    total_chips = np.floor(t_code_s * float(chip_rate_hz)).astype(np.int64)
    c_idx = total_chips % int(code_len)
    sig_i = pi_c[c_idx]
    sig_q = pq_c[c_idx]
    if sec_i is not None or sec_q is not None:
        ep_idx = np.floor_divide(total_chips, int(code_len))
        if sec_i is not None:
            sig_i = sig_i * _overlay(sec_i, ep_idx)
        if sec_q is not None:
            sig_q = sig_q * _overlay(sec_q, ep_idx)
    return (sig_i + 1j * sig_q) / math.sqrt(2.0)


def _eval_gnss_bpsk_at_times(
    t_code_s: np.ndarray,
    *,
    tag: str,
    prn_id: int,
    chip_rate_hz: float,
    code_len: int,
    sec: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    p_c = _get_primary_prn(tag, prn_id)
    total_chips = np.floor(t_code_s * float(chip_rate_hz)).astype(np.int64)
    sig = p_c[total_chips % int(code_len)]
    if sec is not None:
        sig = sig * _overlay(sec, np.floor_divide(total_chips, int(code_len)))
    return sig.astype(np.complex128)


def _eval_gnss_b2_aceboc_at_times(
    t_code_s: np.ndarray,
    *,
    prn_id: int,
    chip_rate_hz: float = 10.23e6,
    include_secondary_code: bool = True,
) -> np.ndarray:
    """B2 with equal-power B2a (published codes) and B2b (stand-in codes)."""
    code_len = 10230
    rc = float(chip_rate_hz)
    f_sub = 1.5 * rc
    b2a_i = _get_primary_prn("b2a_i", prn_id)
    b2a_q = _get_primary_prn("b2a_q", prn_id)
    b2b_i = _get_primary_prn("b2b_i", prn_id)
    b2b_q = _get_primary_prn("b2b_q", prn_id)
    total_chips = np.floor(t_code_s * rc).astype(np.int64)
    c_idx = total_chips % code_len
    sa_i, sa_q = b2a_i[c_idx], b2a_q[c_idx]
    sb_i, sb_q = b2b_i[c_idx], b2b_q[c_idx]
    if include_secondary_code:
        ms_idx = np.floor_divide(total_chips, code_len)
        sa_i = sa_i * _overlay(BEIDOU_B2A_DATA_SEC, ms_idx)
        sa_q = sa_q * _overlay(ranging_codes.beidou_b2a_pilot_secondary(prn_id), ms_idx)
        sb_q = sb_q * _overlay(_STAND_IN_SEC_100, ms_idx)
    # ACE-BOC with four equal-power components is the same waveform as AltBOC
    return _altboc_constant_envelope(sa_i, sa_q, sb_i, sb_q, f_sub * t_code_s)


def _eval_gnss_l2c_at_times(
    t_code_s: np.ndarray,
    *,
    prn_id: int,
    chip_rate_hz: float = 1.023e6,
) -> np.ndarray:
    """Evaluate GPS L2C 1.023 Mcps multiplexed CM (even slots, 20 ms) + CL (odd slots, 1.5 s)."""
    cm = _get_primary_prn("l2c_cm", prn_id)
    cl = _get_primary_prn("l2c_cl", prn_id)
    mux_idx = np.floor(t_code_s * float(chip_rate_hz)).astype(np.int64)
    half_idx = np.floor_divide(mux_idx, 2)
    is_cl = (mux_idx & 1) == 1
    sig = np.where(is_cl, cl[half_idx % cl.size], cm[half_idx % cm.size])
    return sig.astype(np.complex128)


def _eval_gnss_signal_at_times(
    signal_band: str,
    t_code_s: np.ndarray,
    *,
    prn_id: int,
    chip_rate_hz: float | None = None,
    include_secondary_code: bool = True,
) -> np.ndarray:
    b = _normalize_signal_band(signal_band)
    spec = LOWER_GNSS_SIGNAL_SPECS.get(b)
    rc = float(spec["chip_rate_hz"]) if (chip_rate_hz is None and spec is not None) else float(chip_rate_hz or 10.23e6)
    if b == "l5_e5a":
        return _eval_gnss_l5_at_times(t_code_s, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
    if b == "e5b":
        return _eval_gnss_e5b_at_times(t_code_s, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
    if b == "e5_altboc":
        return _eval_gnss_e5_altboc_at_times(t_code_s, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
    if b == "b2_aceboc":
        return _eval_gnss_b2_aceboc_at_times(t_code_s, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
    if b == "l5s":
        return _eval_gnss_qpsk_1ms_at_times(
            t_code_s, tag_i="l5s_i", tag_q="l5s_q", prn_id=prn_id, chip_rate_hz=rc, code_len=10230,
            sec_i=GPS_L5_NH10 if include_secondary_code else None,
            sec_q=GPS_L5_NH20 if include_secondary_code else None,
        )
    if b == "b2a":
        return _eval_gnss_qpsk_1ms_at_times(
            t_code_s, tag_i="b2a_i", tag_q="b2a_q", prn_id=prn_id, chip_rate_hz=rc, code_len=10230,
            sec_i=BEIDOU_B2A_DATA_SEC if include_secondary_code else None,
            sec_q=ranging_codes.beidou_b2a_pilot_secondary(prn_id) if include_secondary_code else None,
        )
    if b == "b2b":
        return _eval_gnss_qpsk_1ms_at_times(
            t_code_s, tag_i="b2b_i", tag_q="b2b_q", prn_id=prn_id, chip_rate_hz=rc, code_len=10230,
            sec_q=_STAND_IN_SEC_100 if include_secondary_code else None,
        )
    if b == "b2i":
        # The D1 message of MEO/IGSO satellites carries NH20; GEO satellites (PRN 1-5, 59-63) send D2 without it
        nh20 = GPS_L5_NH20 if include_secondary_code and 6 <= int(prn_id) <= 58 else None  # noqa: PLR2004
        return _eval_gnss_bpsk_at_times(t_code_s, tag="b2i", prn_id=prn_id, chip_rate_hz=rc, code_len=2046, sec=nh20)
    if b == "b3i":
        return _eval_gnss_bpsk_at_times(t_code_s, tag="b3i", prn_id=prn_id, chip_rate_hz=rc, code_len=10230)
    if b == "g3":
        return _eval_gnss_qpsk_1ms_at_times(
            t_code_s, tag_i="g3_i", tag_q="g3_q", prn_id=prn_id, chip_rate_hz=rc, code_len=10230,
            sec_i=GPS_L5_NH10 if include_secondary_code else None,
        )
    if b == "g2":
        return _eval_gnss_bpsk_at_times(t_code_s, tag="g2", prn_id=1, chip_rate_hz=rc, code_len=511)
    if b == "g2_cdma":
        return _eval_gnss_bpsk_at_times(t_code_s, tag="g2_cdma", prn_id=prn_id, chip_rate_hz=rc, code_len=1023)
    if b == "l2c":
        return _eval_gnss_l2c_at_times(t_code_s, prn_id=prn_id, chip_rate_hz=rc)
    if b == "e6":
        return _eval_gnss_qpsk_1ms_at_times(
            t_code_s, tag_i="e6_b", tag_q="e6_c", prn_id=prn_id, chip_rate_hz=rc, code_len=5115,
            sec_q=_STAND_IN_SEC_100 if include_secondary_code else None,
        )
    if b == "l6":
        return _eval_gnss_qpsk_1ms_at_times(
            t_code_s, tag_i="l6_d", tag_q="l6_e", prn_id=prn_id, chip_rate_hz=rc, code_len=10230,
        )
    raise ValueError(f"Unsupported lower-GNSS signal band {signal_band!r}")


def generate_gnss_l5_waveform(
    n_samples: int,
    fs_hz: float,
    *,
    prn_id: int = 1,
    start_epoch_ms: int = 0,
    chip_rate_hz: float | None = None,
    include_secondary_code: bool = True,
) -> tuple[np.ndarray, float]:
    """Generate GPS L5 I5-jQ5 waveform (Q5 lags I5 by 90 degrees) with optional NH10/NH20 secondary codes."""
    rc = _default_chip_rate(fs_hz, "l5_e5a") if chip_rate_hz is None else float(chip_rate_hz)
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_l5_at_times(t, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code), rc


def generate_gnss_e5b_waveform(
    n_samples: int,
    fs_hz: float,
    *,
    prn_id: int = 1,
    start_epoch_ms: int = 0,
    chip_rate_hz: float | None = None,
    include_secondary_code: bool = True,
) -> tuple[np.ndarray, float]:
    """Generate Galileo E5b-I+jE5b-Q waveform with optional 4/100-bit secondary codes."""
    rc = _default_chip_rate(fs_hz, "e5b") if chip_rate_hz is None else float(chip_rate_hz)
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_e5b_at_times(t, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code), rc


def generate_gnss_e5_altboc_waveform(
    n_samples: int,
    fs_hz: float,
    *,
    prn_id: int = 1,
    start_epoch_ms: int = 0,
    chip_rate_hz: float | None = None,
    include_secondary_code: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Generate constant-envelope Galileo E5 AltBOC(15, 10) waveform with secondary codes."""
    rc = _default_chip_rate(fs_hz, "e5_altboc") if chip_rate_hz is None else float(chip_rate_hz)
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    sig = _eval_gnss_e5_altboc_at_times(t, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
    return sig, rc, 1.5 * rc


def generate_gnss_b2_aceboc_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, start_epoch_ms: int = 0,
    chip_rate_hz: float | None = None, include_secondary_code: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Generate BeiDou-3 B2 ACE-BOC(15, 10) constant-envelope composite waveform."""
    rc = _default_chip_rate(fs_hz, "b2_aceboc") if chip_rate_hz is None else float(chip_rate_hz)
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    sig = _eval_gnss_b2_aceboc_at_times(t, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
    return sig, rc, 1.5 * rc


def generate_gnss_b3i_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, start_epoch_ms: int = 0, chip_rate_hz: float = 10.23e6,
) -> tuple[np.ndarray, float]:
    """Generate BeiDou B3I 10.23 Mcps BPSK(10) waveform (`1268.52 MHz`)."""
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_signal_at_times("b3i", t, prn_id=prn_id, chip_rate_hz=chip_rate_hz), float(chip_rate_hz)


def generate_gnss_e6_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, start_epoch_ms: int = 0,
    chip_rate_hz: float = 5.115e6, include_secondary_code: bool = True,
) -> tuple[np.ndarray, float]:
    """Generate Galileo E6B/C 5.115 Mcps QPSK(5) waveform (`1278.75 MHz`)."""
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_signal_at_times("e6", t, prn_id=prn_id, chip_rate_hz=chip_rate_hz, include_secondary_code=include_secondary_code), float(chip_rate_hz)


def generate_gnss_g3_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, start_epoch_ms: int = 0,
    chip_rate_hz: float = 10.23e6, include_secondary_code: bool = True,
) -> tuple[np.ndarray, float]:
    """Generate GLONASS G3 (L3OC) 10.23 Mcps QPSK(10) CDMA waveform (`1202.025 MHz`)."""
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_signal_at_times("g3", t, prn_id=prn_id, chip_rate_hz=chip_rate_hz, include_secondary_code=include_secondary_code), float(chip_rate_hz)


def generate_gnss_g2_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, fdma_channel_k: int = 0,
    start_epoch_ms: int = 0, cdma: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Generate GLONASS G2 L2OF FDMA (`0.511 Mcps`) or L2OC CDMA (`1.023 Mcps`) waveform."""
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    band = "g2_cdma" if cdma else "g2"
    rc = 1.023e6 if cdma else 0.511e6
    fc = resolve_gnss_signal_carrier_hz(band, fdma_channel_k=fdma_channel_k)
    return _eval_gnss_signal_at_times(band, t, prn_id=prn_id, chip_rate_hz=rc), rc, fc


def generate_gnss_l2c_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, start_epoch_ms: int = 0, chip_rate_hz: float = 1.023e6,
) -> tuple[np.ndarray, float]:
    """Generate GPS L2C 1.023 Mcps CM+CL multiplexed waveform (`1227.60 MHz`, `20 ms` CM period)."""
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_l2c_at_times(t, prn_id=prn_id, chip_rate_hz=chip_rate_hz), float(chip_rate_hz)


def generate_gnss_l6_waveform(
    n_samples: int, fs_hz: float, *, prn_id: int = 1, start_epoch_ms: int = 0, chip_rate_hz: float = 5.115e6,
) -> tuple[np.ndarray, float]:
    """Generate QZSS L6D/E 5.115 Mcps `2 ms` Kasami-style waveform (`1278.75 MHz`)."""
    t = (np.arange(n_samples, dtype=np.float64) / float(fs_hz)) + float(start_epoch_ms) * 1e-3
    return _eval_gnss_signal_at_times("l6", t, prn_id=prn_id, chip_rate_hz=chip_rate_hz), float(chip_rate_hz)


def _circular_orbit_velocity_enu(
    pos_enu_m: tuple[float, float, float], speed_mps: float, inclination_deg: float, origin_lat_deg: float, *, ascending: bool,
) -> tuple[float, float, float]:
    """Earth-fixed velocity (ENU axes of the origin) of a satellite on a circular orbit of the given inclination.

    ``speed_mps`` is the inertial speed. The velocity is perpendicular to the line from the Earth's centre, its heading
    follows from the inclination and the satellite's own latitude, and the Earth's rotation is subtracted. A satellite
    placed further from the equator than its inclination allows flies due east.
    """
    lat = math.radians(float(origin_lat_deg))
    pole = np.array([0.0, math.cos(lat), math.sin(lat)])
    r = np.asarray(pos_enu_m, dtype=np.float64) + np.array([0.0, 0.0, _EARTH_RADIUS_M])
    r_hat = r / float(np.linalg.norm(r))
    east = np.cross(pole, r_hat)
    cos_sv_lat = float(np.linalg.norm(east))
    if math.isclose(cos_sv_lat, 0.0, abs_tol=1e-9):  # exactly over a pole every heading is the same
        east, cos_sv_lat = np.array([1.0, 0.0, 0.0]), 1.0
    east = east / float(np.linalg.norm(east))
    north = np.cross(r_hat, east)
    sin_heading = min(1.0, math.cos(math.radians(float(inclination_deg))) / cos_sv_lat)
    cos_heading = math.sqrt(1.0 - sin_heading**2) * (1.0 if ascending else -1.0)
    v = float(speed_mps) * (sin_heading * east + cos_heading * north) - np.cross(_EARTH_ROTATION_RADPS * pole, r)
    return (float(v[0]), float(v[1]), float(v[2]))


def build_gnss_sky_constellation(
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    num_gps_l5: int = 6,
    num_galileo_e5: int = 6,
    num_beidou: int = 0,
    num_glonass: int = 0,
    num_qzss: int = 0,
    min_elev_deg: float = 12.0,
    include_low_el_stress_sv: bool = True,
    seed: int = 42,
) -> tuple[SVEphemerisState, ...]:
    """Build a MEO/IGSO sky in local ENU coordinates with non-zero SV clock biases.

    Satellites are spread over the sky at the right orbit radius and move on circular orbits of the right speed and
    inclination seen from the latitude in ``origin_lla``. They are not real almanac positions; use
    ``torchsig.world`` orbits for those.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    rng_leg = np.random.default_rng([int(seed) & 0xFFFFFFFF, 1])  # ascending or descending, apart from the other draws
    svs: list[SVEphemerisState] = []
    glo_fdma_slots = (-6, -4, -2, 0, 2, 4, 5, -5, -3, -1, 1, 3, 6, -7)

    def _add_group(
        prefix: str, const: GNSSConstellation, count: int, orbit_r_m: float, speed_mps: float, incl_deg: float,
        prn_base: int, sigs: tuple[str, ...] = (), is_glo: bool = False,
    ) -> None:
        for i in range(int(count)):
            az_deg = (360.0 * i / max(1, count) + float(rng.uniform(-14.0, 14.0))) % 360.0
            if include_low_el_stress_sv and i == count - 1:
                el_deg = max(8.0, float(min_elev_deg) + 2.0)
            else:
                el_deg = float(np.linspace(max(18.0, min_elev_deg + 8.0), 76.0, max(1, count - 1))[i % max(1, count - 1)])
                el_deg = float(np.clip(el_deg + rng.uniform(-4.0, 4.0), min_elev_deg, 84.0))
            az = math.radians(az_deg)
            el = math.radians(el_deg)
            r_earth = _EARTH_RADIUS_M
            rho = -r_earth * math.sin(el) + math.sqrt((r_earth * math.sin(el)) ** 2 + orbit_r_m**2 - r_earth**2)
            u_e = math.sin(az) * math.cos(el)
            u_n = math.cos(az) * math.cos(el)
            u_u = math.sin(el)
            pos = (rho * u_e, rho * u_n, rho * u_u)
            vel = _circular_orbit_velocity_enu(pos, speed_mps, incl_deg, float(origin_lla[0]), ascending=bool(rng_leg.integers(2)))
            sv_clk_b = float(rng.uniform(-50e-6, 50e-6))
            sv_clk_d = float(rng.uniform(-5e-11, 5e-11))
            cn0 = float(37.0 + 11.0 * math.sin(el) + rng.uniform(-1.0, 1.0))
            fk = glo_fdma_slots[i % len(glo_fdma_slots)] if is_glo else 0
            svs.append(
                SVEphemerisState(
                    sv_id=f"{prefix}{prn_base + i:02d}",
                    constellation=const,
                    prn_id=prn_base + i,
                    pos_enu_m=pos,
                    vel_enu_mps=vel,
                    elevation_deg=round(el_deg, 2),
                    azimuth_deg=round(az_deg, 2),
                    sv_clock_bias_s=sv_clk_b,
                    sv_clock_drift_sps=sv_clk_d,
                    cn0_dbhz=round(cn0, 2),
                    fdma_channel_k=int(fk),
                    signals=sigs,
                )
            )

    if num_gps_l5 > 0:
        _add_group("G", "GPS", num_gps_l5, 26_560_000.0, 3_874.0, 55.0, 1, ("l5_e5a", "l2c"))
    if num_galileo_e5 > 0:
        _add_group("E", "GAL", num_galileo_e5, 29_600_000.0, 3_670.0, 56.0, 1, ("e5_altboc", "e6"))
    if num_beidou > 0:  # BeiDou-3 (PRN 19 up), which sends B2b at 1207.14 MHz where BeiDou-2 sends B2I
        _add_group("C", "BDS", num_beidou, 27_906_000.0, 3_780.0, 55.0, 19, ("b2_aceboc", "b3i"))
    if num_glonass > 0:
        _add_group("R", "GLO", num_glonass, 25_508_000.0, 3_950.0, 64.8, 1, ("g3", "g2", "g2_cdma"), is_glo=True)
    if num_qzss > 0:
        _add_group("J", "QZS", num_qzss, 42_164_000.0, 3_075.0, 41.0, 1, ("l5s", "l6"))
    return tuple(svs)


def build_lower_gnss_full_constellation(
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    num_gps: int = 6,
    num_galileo: int = 6,
    num_beidou: int = 6,
    num_glonass: int = 5,
    num_qzss: int = 3,
    min_elev_deg: float = 14.0,
    seed: int = 42,
) -> tuple[SVEphemerisState, ...]:
    """Build a 26-SV 5-constellation sky covering `1164–1300 MHz`.

    Its BeiDou satellites are BeiDou-3 (PRN 19 and up), so none of them sends B2I.
    """
    return build_gnss_sky_constellation(
        origin_lla=origin_lla,
        num_gps_l5=num_gps,
        num_galileo_e5=num_galileo,
        num_beidou=num_beidou,
        num_glonass=num_glonass,
        num_qzss=num_qzss,
        min_elev_deg=min_elev_deg,
        include_low_el_stress_sv=False,
        seed=seed,
    )


def _tropo_iono_delay_s(
    rx_pos_enu_m: np.ndarray,
    el_deg: float,
    epoch_s: float,
    *,
    carrier_hz: float = 1_176_450_000.0,
    iono_z_l5_m: float = 3.2,
) -> float:
    """Spatially correlated troposphere (Saastamoinen/Niell) + dispersive `1/f^2` ionosphere."""
    el_r = math.radians(max(5.0, float(el_deg)))
    sin_el = math.sin(el_r)
    h_km = max(0.0, float(rx_pos_enu_m[2]) / 1000.0)
    zwd_zhd_m = 2.30 * math.exp(-h_km / 7.5)
    tropo_m = zwd_zhd_m / (sin_el + 0.00143 / (math.tan(el_r) + 0.0445))
    grad_m = 1.2e-6 * float(rx_pos_enu_m[0]) + 0.8e-6 * float(rx_pos_enu_m[1]) + 0.0002 * math.sin(0.01 * epoch_s)
    # Exact 1/f^2 dispersive ionospheric delay scaled from L5 (1176.45 MHz) zenith delay
    iono_z_m = float(iono_z_l5_m) * ((1_176_450_000.0 / max(1e6, float(carrier_hz))) ** 2)
    iono_obliq = 1.0 / math.sqrt(max(0.05, 1.0 - (0.945 * math.cos(el_r)) ** 2))
    return (tropo_m + iono_z_m * iono_obliq + grad_m) / C_LIGHT_MPS


def _random_walk_fm_step(rng: np.random.Generator, allan_dev_1s: float, dt_s: float) -> tuple[float, float]:
    """Changes over ``dt_s`` of the fractional frequency and, beyond the old frequency times ``dt_s``, of the clock error [s].

    Exact joint draw for random-walk FM with the given Allan deviation at 1 s: variances ``q^2 dt`` and ``q^2 dt^3 / 3``,
    covariance ``q^2 dt^2 / 2``, so the Allan deviation does not depend on the epoch spacing.
    """
    from torchsig.receivers.chain import RWFM_STEP_PER_ADEV  # noqa: PLC0415 - loads torch, which this module does without

    end, bridge = RWFM_STEP_PER_ADEV * allan_dev_1s * math.sqrt(dt_s) * rng.standard_normal(2)
    return float(end), float((0.5 * end + bridge / math.sqrt(12.0)) * dt_s)


def simulate_gnss_channel_b_capture(
    rx_poses: Sequence[EndpointPose],
    sv_ephemeris: Sequence[SVEphemerisState],
    *,
    gnss_band: GNSSBand = "e5_altboc",
    sample_rate_hz: float = 61_440_000.0,
    epoch_times_s: Sequence[float] = (0.0,),
    snapshot_duration_s: float = 0.001,
    scene: SceneManifest | None = None,
    boot_clock_offsets_s: Sequence[float] | None = None,
    freq_offsets_ppm: Sequence[float] | None = None,
    drift_rate_ppb_per_s: Sequence[float] | None = None,
    inter_channel_delay_s: Sequence[float] | None = None,
    chip_rate_hz: float | None = None,
    include_secondary_code: bool = True,
    inject_multipath_sv_id: str | None = None,
    inject_multipath_sv_ids: Sequence[str] | None = None,
    inject_multipath_excess_m: float = 18.0,
    inject_multipath_rel_db: float = -3.0,
    inject_spoof_sv_id: str | None = None,
    inject_spoof_bias_m: float = 45.0,
    max_visible_svs: int | None = None,
    allan_dev_1s_per_site: Sequence[float] | None = None,
    adc_bits_per_site: Sequence[int] | None = None,
    inter_channel_drift_ps_per_s: Sequence[float] | None = None,
    phase_noise_rad_rms_per_site: Sequence[float] | None = None,
    seed: int = 101,
) -> GNSSChannelBCapture:
    """Simulate multi-site spare Channel-B GNSS IQ driven by free-running shared oscillators.

    Uses exact continuous code-phase & carrier-phase evaluation (zero truncation/FIR wrap artifacts)
    so 61.44+ MS/s snapshots across 12 SVs execute rapidly on CPU.
    """
    band = str(gnss_band).lower().strip()
    if band not in GNSS_BAND_CARRIERS_HZ:
        raise ValueError(f"Unsupported gnss_band {gnss_band!r}; expected one of {tuple(GNSS_BAND_CARRIERS_HZ)}")
    fc = GNSS_BAND_CARRIERS_HZ[band]
    fs = float(sample_rate_hz)
    rc = _default_chip_rate(fs, band) if chip_rate_hz is None else float(chip_rate_hz)
    n_rx = len(rx_poses)
    n_samp = max(256, int(round(float(snapshot_duration_s) * fs)))

    b_offs = [0.0] * n_rx if boot_clock_offsets_s is None else [float(v) for v in boot_clock_offsets_s]
    f_ppms = [0.0] * n_rx if freq_offsets_ppm is None else [float(v) for v in freq_offsets_ppm]
    d_ppbs = [0.0] * n_rx if drift_rate_ppb_per_s is None else [float(v) for v in drift_rate_ppb_per_s]
    ic_dly = [0.0] * n_rx if inter_channel_delay_s is None else [float(v) for v in inter_channel_delay_s]
    adevs = [0.0] * n_rx if allan_dev_1s_per_site is None else [float(v) for v in allan_dev_1s_per_site]
    adc_bits = [0] * n_rx if adc_bits_per_site is None else [int(v) for v in adc_bits_per_site]
    ic_drifts = [0.0] * n_rx if inter_channel_drift_ps_per_s is None else [float(v) for v in inter_channel_drift_ps_per_s]
    pn_rads = [0.0] * n_rx if phase_noise_rad_rms_per_site is None else [float(v) for v in phase_noise_rad_rms_per_site]
    if not (len(b_offs) == len(f_ppms) == len(d_ppbs) == len(ic_dly) == len(adevs) == len(adc_bits) == len(ic_drifts) == len(pn_rads) == n_rx):
        raise ValueError("Clock spec sequence lengths must match len(rx_poses)")

    mp_sv_set: set[str] = set()
    if inject_multipath_sv_id is not None:
        mp_sv_set.add(str(inject_multipath_sv_id))
    if inject_multipath_sv_ids is not None:
        mp_sv_set.update(str(s) for s in inject_multipath_sv_ids)

    # Filter SVs appropriate for the selected GNSS band
    if band == "l5_e5a":
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "GPS"] or list(sv_ephemeris)
    elif band in ("e5b", "e5_altboc", "e6"):
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "GAL"] or list(sv_ephemeris)
    elif band in ("b2a", "b2b", "b2i", "b2_aceboc", "b3i"):
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "BDS"] or list(sv_ephemeris)
        if band == "b2i":  # BeiDou-3 satellites do not send it
            active_svs = [sv for sv in active_svs if band in (sv.signals or _default_signals("BDS", sv.prn_id))]
    elif band in ("g3", "g2", "g2_cdma"):
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "GLO"] or list(sv_ephemeris)
    elif band in ("l5s", "l6"):
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "QZS"] or list(sv_ephemeris)
    elif band == "l2c":
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "GPS"] or list(sv_ephemeris)
    else:
        active_svs = [sv for sv in sv_ephemeris if sv.constellation == "GAL"] or list(sv_ephemeris)

    # Optional 3D scene occlusion test for low-elevation urban/rooftop blockage
    rt_provider = GeometricRTChannelProvider(max_depth=0, include_los=True, include_diffraction=False) if scene is not None else None
    blocked_map: dict[tuple[str, str], bool] = {}
    if rt_provider is not None and scene is not None:
        # Project SV direction to a local 150 m sky dome ray to test building occlusion fast
        tx_dome = []
        for sv in active_svs:
            p_sv = np.asarray(sv.pos_enu_m, dtype=np.float64)
            u_sv = p_sv / max(1e-9, float(np.linalg.norm(p_sv)))
            tx_dome.append(EndpointPose(sv.sv_id, (float(u_sv[0] * 180.0), float(u_sv[1] * 180.0), float(u_sv[2] * 180.0 + 35.0))))
        tbl = rt_provider.solve(scene, tx_dome, rx_poses, carrier_hz=fc)
        for rx in rx_poses:
            for sv in active_svs:
                ds, _ = tbl.link_taps(rx.entity_id, sv.sv_id)
                blocked_map[(rx.entity_id, sv.sv_id)] = ds.size == 0

    if band in ("l5_e5a", "e5b", "e5_altboc"):
        eval_fn = (
            _eval_gnss_l5_at_times
            if band == "l5_e5a"
            else (_eval_gnss_e5b_at_times if band == "e5b" else _eval_gnss_e5_altboc_at_times)
        )
    else:
        def eval_fn(t_code_s: np.ndarray, *, prn_id: int, chip_rate_hz: float = rc, include_secondary_code: bool = True) -> np.ndarray:
            return _eval_gnss_signal_at_times(band, t_code_s, prn_id=prn_id, chip_rate_hz=chip_rate_hz, include_secondary_code=include_secondary_code)

    n_ax = np.arange(n_samp, dtype=np.float64)
    rng_root = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    epochs_out: list[GNSSSnapshotEpoch] = []

    # Integrated Allan-deviation random walk state per site
    rw_eps_state = [0.0] * n_rx
    rw_b_state = [0.0] * n_rx
    prev_t_ep = float(epoch_times_s[0]) if epoch_times_s else 0.0
    per_ep_clk: dict[str, list[float]] = {rx.entity_id: [] for rx in rx_poses}
    per_ep_freq: dict[str, list[float]] = {rx.entity_id: [] for rx in rx_poses}

    # Precompute elevation-ordered SV drop-out subset for remote sites if max_visible_svs set
    remote_allowed_svs: set[str] | None = None
    if max_visible_svs is not None and int(max_visible_svs) >= 0:
        svs_by_el = sorted(active_svs, key=lambda s: float(s.elevation_deg), reverse=True)
        remote_allowed_svs = {s.sv_id for s in svs_by_el[: int(max_visible_svs)]}

    for e_i, t_ep in enumerate(epoch_times_s):
        t_ep_f = float(t_ep)
        dt_ep = max(0.0, t_ep_f - prev_t_ep) if e_i > 0 else 0.0
        prev_t_ep = t_ep_f
        site_iq: dict[str, np.ndarray] = {}
        local_offsets: dict[str, int] = {}
        vis_map: dict[str, tuple[str, ...]] = {}
        mp_map: dict[str, tuple[str, ...]] = {}

        for r_i, rx in enumerate(rx_poses):
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64)
            # Optional Allan-deviation random-walk frequency noise integration
            if dt_ep > 0.0 and adevs[r_i] > 0.0:
                d_eps_rw, d_b_rw = _random_walk_fm_step(rng_root, adevs[r_i], dt_ep)
                rw_b_state[r_i] += rw_eps_state[r_i] * dt_ep + d_b_rw
                rw_eps_state[r_i] += d_eps_rw
            # Instantaneous fractional clock offset eps(t) = ppm*1e-6 + drift_ppb*1e-9 * t + rw_eps
            eps_r = f_ppms[r_i] * 1e-6 + d_ppbs[r_i] * 1e-9 * t_ep_f + rw_eps_state[r_i]
            # Total clock offset at t_ep: boot + integral of freq error + factory Ch A/B skew + thermal drift + rw_b
            b_tot_s = (
                b_offs[r_i]
                + ic_dly[r_i]
                + ic_drifts[r_i] * 1e-12 * t_ep_f
                + (f_ppms[r_i] * 1e-6 * t_ep_f)
                + 0.5 * d_ppbs[r_i] * 1e-9 * (t_ep_f**2)
                + rw_b_state[r_i]
            )
            per_ep_clk[rx.entity_id].append(float(b_tot_s))
            per_ep_freq[rx.entity_id].append(float(eps_r * 1e6))
            # Represent integer-sample boot offset in hardware counter metadata (avoids multi-ms zero preroll!)
            n_boot_int = int(round(b_tot_s * fs))
            b_frac_s = b_tot_s - float(n_boot_int) / fs
            local_offsets[rx.entity_id] = n_boot_int

            # Local sample times mapped to true system time: t_true(n) = t_ep - b_frac + n / (fs * (1 + eps))
            # (with n_boot_int stored separately in local_offsets so total stamped time matches b_tot_s exactly)
            t_local = n_ax / (fs * (1.0 + eps_r))
            t_true = t_ep_f - b_frac_s + t_local

            # White complex thermal noise floor at power = 1.0 (so SV amplitude = sqrt(10^(C/N0/10) / fs))
            r_rng = np.random.default_rng(int(rng_root.integers(0, 2**31 - 1)) + r_i * 131 + e_i * 977)
            iq = (r_rng.standard_normal(n_samp) + 1j * r_rng.standard_normal(n_samp)) / math.sqrt(2.0)
            vis_list: list[str] = []
            mp_list: list[str] = []

            for sv in active_svs:
                if blocked_map.get((rx.entity_id, sv.sv_id), False):
                    continue
                if r_i >= 1 and remote_allowed_svs is not None and sv.sv_id not in remote_allowed_svs:
                    continue
                p_sv = np.asarray(sv.pos_enu_m, dtype=np.float64) + np.asarray(sv.vel_enu_mps, dtype=np.float64) * t_ep_f
                v_sv = np.asarray(sv.vel_enu_mps, dtype=np.float64)
                diff = p_sv - p_rx
                rng_m = float(np.linalg.norm(diff))
                u_sv = diff / max(1e-9, rng_m)
                # Atmospheric + geometric + SV clock delay
                tau_atm = _tropo_iono_delay_s(p_rx, sv.elevation_deg, t_ep_f)
                tau_geom = rng_m / C_LIGHT_MPS
                tau_sv_clk = sv.sv_clock_bias_s + sv.sv_clock_drift_sps * t_ep_f
                # Optional hard spoofed delay bias on one SV at remote site r_i == 1
                tau_spoof = (float(inject_spoof_bias_m) / C_LIGHT_MPS) if (inject_spoof_sv_id is not None and sv.sv_id == inject_spoof_sv_id and r_i == 1) else 0.0
                # Signal emitted at t_tx = t_true - tau_geom - tau_atm arrives with SV clock t_tx + tau_sv_clk
                tau_eff = tau_geom + tau_atm - tau_sv_clk + tau_spoof
                # Exact Doppler at RX: f_d = -(fc/c) * d(range)/dt = -(fc/c) * u_sv . v_sv, with u_sv pointing
                # RX -> SV, so a receding SV (u_sv . v_sv > 0) gives a NEGATIVE Doppler
                fd_true = -(fc / C_LIGHT_MPS) * float(np.dot(u_sv, v_sv))
                # Measured baseband Doppler includes RX LO offset -eps_r * fc and SV clock drift +fc * sv_clk_drift
                fd_meas = fd_true - eps_r * fc + fc * sv.sv_clock_drift_sps
                # Exact code transmit time: Doppler stretch centered on snapshot epoch t_ep_f
                t_code = (t_true - tau_eff) + t_local * (fd_true / fc)
                amp = math.sqrt(10.0 ** (float(sv.cn0_dbhz) / 10.0) / fs)
                # Exact carrier phase anchored at t_ep_f so carrier-smoothed Hatch filter works cleanly!
                ph0 = -2.0 * math.pi * fc * (tau_eff + b_frac_s)
                carr = np.exp(1j * (ph0 + 2.0 * math.pi * fd_meas * t_local))
                wav = eval_fn(t_code, prn_id=sv.prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
                iq += amp * wav * carr
                vis_list.append(sv.sv_id)

                # Optional building-reflection multipath stress on one or more specific SVs at r_i == 1
                if r_i == 1 and sv.sv_id in mp_sv_set:
                    tau_mp = float(inject_multipath_excess_m) / C_LIGHT_MPS
                    amp_mp = amp * (10.0 ** (float(inject_multipath_rel_db) / 20.0))
                    wav_mp = eval_fn(t_code - tau_mp, prn_id=sv.prn_id, chip_rate_hz=rc, include_secondary_code=include_secondary_code)
                    ph_mp = ph0 - 2.0 * math.pi * fc * tau_mp
                    iq += amp_mp * wav_mp * np.exp(1j * (ph_mp + 2.0 * math.pi * fd_meas * t_local))
                    mp_list.append(sv.sv_id)
                elif r_i == 1 and inject_spoof_sv_id is not None and sv.sv_id == inject_spoof_sv_id:
                    mp_list.append(sv.sv_id)

            if pn_rads[r_i] > 0.0:
                iq = iq * np.exp(1j * pn_rads[r_i] * r_rng.standard_normal(n_samp))

            # Optional signed integer ADC quantization + clipping scaled to 4.5 * rms
            if adc_bits[r_i] >= 2:
                levels = float((1 << (adc_bits[r_i] - 1)) - 1)
                rms_i = max(float(np.sqrt(np.mean(np.abs(iq) ** 2))), 1e-12)
                fs_amp = 4.5 * rms_i
                scale = levels / fs_amp
                q_re = np.clip(np.round(iq.real * scale), -levels - 1.0, levels) / scale
                q_im = np.clip(np.round(iq.imag * scale), -levels - 1.0, levels) / scale
                iq = q_re + 1j * q_im

            site_iq[rx.entity_id] = iq.astype(np.complex64)
            vis_map[rx.entity_id] = tuple(vis_list)
            mp_map[rx.entity_id] = tuple(mp_list)

        epochs_out.append(
            GNSSSnapshotEpoch(
                epoch_time_s=t_ep_f,
                site_iq=site_iq,
                local_sample_offsets=local_offsets,
                per_site_visible_svs=vis_map,
                per_site_multipath_svs=mp_map,
            )
        )

    return GNSSChannelBCapture(
        gnss_band=band,
        carrier_hz=fc,
        sample_rate_hz=fs,
        chip_rate_hz=rc,
        sv_ephemeris=tuple(active_svs),
        epochs=tuple(epochs_out),
        true_boot_clock_offsets_s={rx.entity_id: b_offs[i] for i, rx in enumerate(rx_poses)},
        true_freq_offsets_ppm={rx.entity_id: f_ppms[i] for i, rx in enumerate(rx_poses)},
        true_drift_rate_ppb_per_s={rx.entity_id: d_ppbs[i] for i, rx in enumerate(rx_poses)},
        true_inter_channel_delay_s={rx.entity_id: ic_dly[i] for i, rx in enumerate(rx_poses)},
        per_epoch_true_clock_offsets_s=per_ep_clk,
        per_epoch_true_freq_offsets_ppm=per_ep_freq,
    )


def _inject_dme_pulse_pairs(
    iq: np.ndarray,
    fs_hz: float,
    fc_lo_hz: float,
    rng: np.random.Generator,
    peak_snr_db: float = 28.0,
) -> None:
    """Inject realistic Gaussian DME/TACAN pulse pairs (`3.5 us` FWHM, `12 us` X-mode spacing)."""
    n = iq.size
    t_ax = np.arange(n, dtype=np.float64) / fs_hz
    amp = 10.0 ** (float(peak_snr_db) / 20.0)
    sigma_s = 1.5e-6  # ~3.5 us FWHM Gaussian pulse
    for f_dme in (1_176_450_000.0, 1_205_000_000.0):
        f_bb = f_dme - fc_lo_hz
        if abs(f_bb) > 0.48 * fs_hz:
            continue
        t_dur = float(n) / fs_hz
        n_pairs = max(1, int(round(t_dur * 2500.0)))
        for _ in range(n_pairs):
            t0 = float(rng.uniform(0.0, max(1e-6, t_dur - 15e-6)))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            env = np.exp(-0.5 * ((t_ax - t0) / sigma_s) ** 2) + np.exp(-0.5 * ((t_ax - (t0 + 12e-6)) / sigma_s) ** 2)
            mask = env > 1e-4
            if np.any(mask):
                iq[mask] += amp * env[mask] * np.exp(1j * (ph + 2.0 * math.pi * f_bb * t_ax[mask]))


def _inject_band_jammer(
    iq: np.ndarray,
    fs_hz: float,
    fc_lo_hz: float,
    jammer_band_hz: tuple[float, float],
    rng: np.random.Generator,
    j_over_n0_db: float = 35.0,
) -> None:
    """Inject band-limited complex AWGN barrage jammer at exact RF span ``(f_lo, f_hi)``."""
    f_lo_j, f_hi_j = float(jammer_band_hz[0]), float(jammer_band_hz[1])
    if f_hi_j <= f_lo_j:
        return
    n = iq.size
    freqs_rf = fc_lo_hz + np.fft.fftfreq(n, d=1.0 / fs_hz)
    mask = (freqs_rf >= f_lo_j) & (freqs_rf <= f_hi_j)
    if not np.any(mask):
        return
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    fw = np.fft.fft(w)
    fw[~mask] = 0.0
    # Thermal noise floor PSD is 1/fs_hz; scale in-band jammer PSD by 10^(j_over_n0_db/10)
    scale = 10.0 ** (float(j_over_n0_db) / 20.0)
    iq += scale * np.fft.ifft(fw)


def _build_shared_barrage_waveform(
    fs_hz: float,
    t_dur_s: float,
    bw_hz: float,
    pad_s: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one unit-variance band-limited complex AWGN waveform shared across all sites."""
    t_grid = np.arange(-pad_s, t_dur_s + pad_s + 1.0 / fs_hz, 1.0 / fs_hz, dtype=np.float64)
    n = t_grid.size
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
    fw = np.fft.fft(w)
    freqs = np.fft.fftfreq(n, d=1.0 / fs_hz)
    mask = np.abs(freqs) <= 0.5 * max(float(bw_hz), 100_000.0)
    if np.any(mask):
        fw[~mask] = 0.0
    sig = np.fft.ifft(fw)
    rms = max(float(np.sqrt(np.mean(np.abs(sig) ** 2))), 1e-12)
    return t_grid, (sig / rms).astype(np.complex128)


def _eval_lband_emitter_envelope(
    spec: LBandInterfererSpec,
    t_em_rel: np.ndarray,
    *,
    barrage_grid: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate complex baseband envelope of an L-band emitter at emitter-relative times."""
    kind = str(spec.kind).lower().strip()
    n = t_em_rel.size
    if kind == "jammer_cw":
        return np.ones(n, dtype=np.complex128)

    if kind == "jammer_barrage":
        if barrage_grid is None:
            return np.zeros(n, dtype=np.complex128)
        tg, j_bb = barrage_grid
        re = np.interp(t_em_rel, tg, j_bb.real, left=0.0, right=0.0)
        im = np.interp(t_em_rel, tg, j_bb.imag, left=0.0, right=0.0)
        return re + 1j * im

    if kind == "jammer_swept":
        bw = max(float(spec.bw_hz), 500_000.0)
        sr = float(spec.sweep_rate_hz_per_s) if abs(spec.sweep_rate_hz_per_s) > 1e6 else 1.0e10
        t_sw = max(bw / abs(sr), 10e-6)
        sgn = 1.0 if sr >= 0.0 else -1.0
        u = np.mod(t_em_rel - float(spec.t_emit_s), t_sw) - 0.5 * t_sw
        ph = math.pi * (sgn * bw / t_sw) * (u * u)
        return np.exp(1j * ph)

    if kind == "gnss_spoofer":
        sig_b = _normalize_signal_band(spec.spoof_signal_band)
        rc_b = float(LOWER_GNSS_SIGNAL_SPECS[sig_b]["chip_rate_hz"])
        return _eval_gnss_signal_at_times(
            sig_b,
            t_em_rel,
            prn_id=int(spec.spoof_prn_id),
            chip_rate_hz=rc_b,
            include_secondary_code=True,
        ).astype(np.complex128)

    # Pulsed emitters: radar_lfm_chirp, radar_pulsed, dme_tacan_x, dme_tacan_y
    pri = max(float(spec.pri_s), 30e-6)
    t_off = float(spec.t_emit_s)
    t_min = float(np.min(t_em_rel))
    t_max = float(np.max(t_em_rel))
    k_lo = int(math.floor((t_min - t_off - 40e-6) / pri))
    k_hi = int(math.ceil((t_max - t_off + 40e-6) / pri))
    out = np.zeros(n, dtype=np.complex128)

    if kind in ("dme_tacan_x", "dme_tacan_y"):
        spacing_s = 12e-6 if kind == "dme_tacan_x" else 30e-6
        sigma_s = 1.5e-6
        for k in range(k_lo, k_hi + 1):
            t0 = t_off + float(k) * pri
            dt1 = t_em_rel - t0
            dt2 = t_em_rel - (t0 + spacing_s)
            m1 = np.abs(dt1) <= 5.0 * sigma_s
            m2 = np.abs(dt2) <= 5.0 * sigma_s
            if np.any(m1):
                out[m1] += np.exp(-0.5 * (dt1[m1] / sigma_s) ** 2)
            if np.any(m2):
                out[m2] += np.exp(-0.5 * (dt2[m2] / sigma_s) ** 2)
        return out

    pw = max(float(spec.pulse_width_s), 1.0e-6)
    mu = float(spec.sweep_rate_hz_per_s) if abs(spec.sweep_rate_hz_per_s) > 1e3 else (float(spec.bw_hz) / pw)
    edge_frac = 0.08
    edge_s = max(edge_frac * pw, 0.2e-6)
    for k in range(k_lo, k_hi + 1):
        t0 = t_off + float(k) * pri
        dt = t_em_rel - t0
        m = (dt >= 0.0) & (dt <= pw)
        if not np.any(m):
            continue
        dm = dt[m]
        env = np.ones(dm.size, dtype=np.float64)
        rise = dm < edge_s
        fall = dm > (pw - edge_s)
        if np.any(rise):
            env[rise] = 0.5 * (1.0 - np.cos(math.pi * dm[rise] / edge_s))
        if np.any(fall):
            env[fall] = 0.5 * (1.0 - np.cos(math.pi * (pw - dm[fall]) / edge_s))
        if kind == "radar_lfm_chirp":
            dc = dm - 0.5 * pw
            out[m] += env * np.exp(1j * math.pi * mu * (dc * dc))
        else:
            out[m] += env
    return out


def _inject_multisite_lband_emitters(
    site_iq_map: dict[str, np.ndarray],
    rx_poses: Sequence[EndpointPose],
    rx_vels: Sequence[tuple[float, float, float]],
    b_frac_by_site: dict[str, float],
    eps_by_site: dict[str, float],
    rf_phase_by_site: dict[str, float],
    *,
    fs_hz: float,
    fc_lo_hz: float,
    t_dwell: float,
    t_local_nom: np.ndarray,
    lband_emitters: Sequence[LBandInterfererSpec],
    rng: np.random.Generator,
    epoch_idx: int,
    dwell_id: str,
) -> list[dict[str, Any]]:
    """Propagate and inject coherent multi-site above-noise-floor L-band emitters."""
    truth_rows: list[dict[str, Any]] = []
    if not lband_emitters:
        return truth_rows

    t_dur_s = float(t_local_nom.size) / fs_hz
    # Precompute max geometric propagation padding across all sites & emitters
    max_rng_m = 5000.0
    for em in lband_emitters:
        p_em = np.asarray(em.pos_enu_m, dtype=np.float64) + np.asarray(em.vel_enu_mps, dtype=np.float64) * t_dwell
        for r_i, rx in enumerate(rx_poses):
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64) + np.asarray(rx_vels[r_i], dtype=np.float64) * t_dwell
            max_rng_m = max(max_rng_m, float(np.linalg.norm(p_em - p_rx)))
    pad_s = max(0.0005, max_rng_m / C_LIGHT_MPS + 0.0002)

    for em in lband_emitters:
        f_em = float(em.fc_hz)
        if abs(f_em - fc_lo_hz) > 0.49 * fs_hz:
            continue
        barrage_grid: tuple[np.ndarray, np.ndarray] | None = None
        if str(em.kind).lower().strip() == "jammer_barrage":
            barrage_grid = _build_shared_barrage_waveform(fs_hz, t_dur_s, em.bw_hz, pad_s, rng)

        p_em = np.asarray(em.pos_enu_m, dtype=np.float64) + np.asarray(em.vel_enu_mps, dtype=np.float64) * t_dwell
        v_em = np.asarray(em.vel_enu_mps, dtype=np.float64)
        per_site_truth: dict[str, dict[str, float]] = {}

        for r_i, rx in enumerate(rx_poses):
            sid = rx.entity_id
            v_rx = np.asarray(rx_vels[r_i], dtype=np.float64)
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64) + v_rx * t_dwell
            diff = p_em - p_rx
            rng_m = max(10.0, float(np.linalg.norm(diff)))
            u_em = diff / rng_m
            tau_geom = rng_m / C_LIGHT_MPS

            # Inverse-square path loss calibrated against thermal noise variance = 1.0
            amp = (10.0 ** (float(em.ref_snr_db_at_1km) / 20.0)) * ((1000.0 / rng_m) ** (0.5 * float(em.path_loss_exp)))
            # Approaching emitter yields positive Doppler shift (matches terrestrial kinematics)
            fd_true = -(f_em / C_LIGHT_MPS) * float(np.dot(u_em, v_em - v_rx))
            eps_r = eps_by_site[sid]
            b_frac_s = b_frac_by_site[sid]
            rf_ph_rad = rf_phase_by_site[sid]

            fd_bb = (f_em - fc_lo_hz) + fd_true - eps_r * f_em
            t_local = t_local_nom / (1.0 + eps_r)
            t_em_rel = -b_frac_s + t_local - tau_geom
            wav = _eval_lband_emitter_envelope(em, t_em_rel, barrage_grid=barrage_grid)
            ph0 = -2.0 * math.pi * f_em * (tau_geom + b_frac_s) + rf_ph_rad
            carr = np.exp(1j * (ph0 + 2.0 * math.pi * fd_bb * t_local_nom))
            site_iq_map[sid] = site_iq_map[sid] + (amp * wav * carr)

            per_site_truth[sid] = {
                "range_m": float(rng_m),
                "true_toa_s": float(tau_geom),
                "true_fdoa_hz": float(fd_true),
                "true_snr_db": float(20.0 * math.log10(max(amp, 1e-12))),
            }

        truth_rows.append(
            {
                "epoch_idx": int(epoch_idx),
                "dwell_id": str(dwell_id),
                "emitter_id": str(em.emitter_id),
                "kind": str(em.kind),
                "fc_hz": float(em.fc_hz),
                "bw_hz": float(em.bw_hz),
                "pos_enu_m": [float(p_em[0]), float(p_em[1]), float(p_em[2])],
                "vel_enu_mps": [float(v_em[0]), float(v_em[1]), float(v_em[2])],
                "pulse_width_s": float(em.pulse_width_s),
                "pri_s": float(em.pri_s),
                "t_emit_s": float(em.t_emit_s),
                "per_site": per_site_truth,
            }
        )
    return truth_rows


def simulate_lower_gnss_multiband_capture(
    rx_poses: Sequence[EndpointPose],
    sv_ephemeris: Sequence[SVEphemerisState],
    *,
    capture_mode: Literal[
        "wideband_153p6",
        "core_100mhz",
        "dual_dwell",
        "n321_200mhz_200",
        "n321_200mhz_245p76",
        "n321_200mhz_250",
        "n321_gnss_adsb_245p76",
    ] = "wideband_153p6",
    active_signals: Sequence[str] | None = None,
    sample_rate_hz: float | None = None,
    epoch_times_s: Sequence[float] = (0.0,),
    snapshot_duration_s: float = 0.004,
    boot_clock_offsets_s: Sequence[float] | None = None,
    freq_offsets_ppm: Sequence[float] | None = None,
    drift_rate_ppb_per_s: Sequence[float] | None = None,
    inter_channel_delay_s: Sequence[float] | None = None,
    rx_velocities_enu_mps: Sequence[tuple[float, float, float]] | None = None,
    iono_z_l5_m: float = 3.2,
    per_band_ifb_ns_per_site: Sequence[dict[str, float]] | None = None,
    jammer_band_hz: tuple[float, float] | None = None,
    jammer_j_over_n0_db: float = 35.0,
    inject_dme_pulses: bool = False,
    dme_peak_snr_db: float = 28.0,
    lband_emitters: Sequence[LBandInterfererSpec] = (),
    inject_multipath_sv_ids: Sequence[str] | None = None,
    inject_multipath_excess_m: float = 18.0,
    inject_multipath_rel_db: float = -3.0,
    inject_spoof_sv_id: str | None = None,
    inject_spoof_bias_m: float = 45.0,
    allan_dev_1s_per_site: Sequence[float] | None = None,
    adc_bits_per_site: Sequence[int] | None = None,
    dwell_hop_gap_s: float = 0.005,
    include_secondary_code: bool = True,
    seed: int = 2026,
) -> LowerGNSSMultiBandCapture:
    """Simulate composite lower-RNSS multi-band IQ across all 5 constellations & 12+ signals.

    Uses exact hardware mixing phase equations so a digital DDC shifting by ``-(f_sig - f_lo)``
    recovers exact baseband Doppler ``fd_true - eps_r * f_sig + f_sig * sv_clk_drift`` with
    zero cross-band code/phase error across ``wideband_153p6``, ``core_100mhz``, and ``dual_dwell``.
    """
    mode = str(capture_mode).lower().strip()
    valid_modes = (
        "wideband_153p6", "core_100mhz", "dual_dwell",
        "n321_200mhz_200", "n321_200mhz_245p76", "n321_200mhz_250", "n321_gnss_adsb_245p76",
    )
    if mode not in valid_modes:
        raise ValueError(f"Unsupported capture_mode {capture_mode!r}; expected one of {valid_modes}")

    if mode == "wideband_153p6":
        fs_def = 153_600_000.0
        dwell_plan = [("wb", 1_225_000_000.0, N310_LOWER_GNSS_CAPTURE_MODES["wideband_dual_lo_or_x410"]["signals"], 0.0)]
    elif mode == "core_100mhz":
        fs_def = 122_880_000.0
        dwell_plan = [("core", 1_212_000_000.0, N310_LOWER_GNSS_CAPTURE_MODES["core_100mhz_1ch"]["signals"], 0.0)]
    elif mode == "n321_200mhz_200":
        fs_def = 200_000_000.0
        dwell_plan = [("n321_200", 1_232_000_000.0, _ALL_12_LOWER_GNSS_SIGNALS, 0.0)]
    elif mode == "n321_200mhz_245p76":
        fs_def = 245_760_000.0
        dwell_plan = [("n321_245p76", 1_232_000_000.0, _ALL_12_LOWER_GNSS_SIGNALS, 0.0)]
    elif mode == "n321_200mhz_250":
        fs_def = 250_000_000.0
        dwell_plan = [("n321_250", 1_232_000_000.0, _ALL_12_LOWER_GNSS_SIGNALS, 0.0)]
    elif mode == "n321_gnss_adsb_245p76":
        fs_def = 245_760_000.0
        dwell_plan = [("n321_gnss_adsb", 1_188_000_000.0, _ALL_12_LOWER_GNSS_SIGNALS, 0.0)]
    else:
        fs_def = 61_440_000.0
        dm = N310_LOWER_GNSS_CAPTURE_MODES["dual_dwell_1ch"]
        dwell_plan = [
            ("dwell_a", float(dm["dwell_a_fc_hz"]), dm["signals_dwell_a"], 0.0),
            ("dwell_b", float(dm["dwell_b_fc_hz"]), dm["signals_dwell_b"], float(dwell_hop_gap_s)),
        ]

    fs = float(fs_def if sample_rate_hz is None else sample_rate_hz)
    n_rx = len(rx_poses)
    n_samp = max(256, int(round(float(snapshot_duration_s) * fs)))

    b_offs = [0.0] * n_rx if boot_clock_offsets_s is None else [float(v) for v in boot_clock_offsets_s]
    f_ppms = [0.0] * n_rx if freq_offsets_ppm is None else [float(v) for v in freq_offsets_ppm]
    d_ppbs = [0.0] * n_rx if drift_rate_ppb_per_s is None else [float(v) for v in drift_rate_ppb_per_s]
    ic_dly = [0.0] * n_rx if inter_channel_delay_s is None else [float(v) for v in inter_channel_delay_s]
    adevs = [0.0] * n_rx if allan_dev_1s_per_site is None else [float(v) for v in allan_dev_1s_per_site]
    adc_bits = [0] * n_rx if adc_bits_per_site is None else [int(v) for v in adc_bits_per_site]
    rx_vels = [(0.0, 0.0, 0.0)] * n_rx if rx_velocities_enu_mps is None else [tuple(float(x) for x in v) for v in rx_velocities_enu_mps]
    ifb_list: list[dict[str, float]] = [{} for _ in range(n_rx)] if per_band_ifb_ns_per_site is None else [dict(d) for d in per_band_ifb_ns_per_site]

    allowed_filter = {_normalize_signal_band(s) for s in active_signals} if active_signals is not None else None
    mp_sv_set = {str(s) for s in (inject_multipath_sv_ids or ())}


    rng_root = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    n_ax = np.arange(n_samp, dtype=np.float64)
    t_local_nom = n_ax / fs

    rw_eps_state = [0.0] * n_rx
    rw_b_state = [0.0] * n_rx
    prev_t_ep = float(epoch_times_s[0]) if epoch_times_s else 0.0
    per_ep_clk: dict[str, list[float]] = {rx.entity_id: [] for rx in rx_poses}
    per_ep_freq: dict[str, list[float]] = {rx.entity_id: [] for rx in rx_poses}
    per_ep_pos: dict[str, list[tuple[float, float, float]]] = {rx.entity_id: [] for rx in rx_poses}
    per_ep_vel: dict[str, list[tuple[float, float, float]]] = {rx.entity_id: [] for rx in rx_poses}
    epochs_out: list[tuple[LowerGNSSDwellSlice, ...]] = []
    lband_truth_all: list[dict[str, Any]] = []

    for e_i, t_ep in enumerate(epoch_times_s):
        t_ep_base = float(t_ep)
        dt_ep = max(0.0, t_ep_base - prev_t_ep) if e_i > 0 else 0.0
        prev_t_ep = t_ep_base
        # Advance Allan-dev random walk once per epoch base
        for r_i, rx in enumerate(rx_poses):
            if dt_ep > 0.0 and adevs[r_i] > 0.0:
                d_eps_rw, d_b_rw = _random_walk_fm_step(rng_root, adevs[r_i], dt_ep)
                rw_b_state[r_i] += rw_eps_state[r_i] * dt_ep + d_b_rw
                rw_eps_state[r_i] += d_eps_rw
            eps_b = f_ppms[r_i] * 1e-6 + d_ppbs[r_i] * 1e-9 * t_ep_base + rw_eps_state[r_i]
            b_b = b_offs[r_i] + ic_dly[r_i] + (f_ppms[r_i] * 1e-6 * t_ep_base) + 0.5 * d_ppbs[r_i] * 1e-9 * (t_ep_base**2) + rw_b_state[r_i]
            per_ep_clk[rx.entity_id].append(float(b_b))
            per_ep_freq[rx.entity_id].append(float(eps_b * 1e6))
            p0 = np.asarray(rx.position_enu_m, dtype=np.float64)
            v0 = np.asarray(rx_vels[r_i], dtype=np.float64)
            pt = p0 + v0 * t_ep_base
            per_ep_pos[rx.entity_id].append((float(pt[0]), float(pt[1]), float(pt[2])))
            per_ep_vel[rx.entity_id].append((float(v0[0]), float(v0[1]), float(v0[2])))

        dwell_slices: list[LowerGNSSDwellSlice] = []
        for d_i, (dwell_id, fc_lo_hz, d_sigs_def, dt_hop_s) in enumerate(dwell_plan):
            t_dwell = t_ep_base + float(dt_hop_s)
            d_sigs = tuple(
                _normalize_signal_band(s)
                for s in d_sigs_def
                if allowed_filter is None or _normalize_signal_band(s) in allowed_filter
            )
            site_iq: dict[str, np.ndarray] = {}
            local_offsets: dict[str, int] = {}
            rf_phases: dict[str, float] = {}
            site_iq_f64: dict[str, np.ndarray] = {}
            b_frac_by_site: dict[str, float] = {}
            eps_by_site: dict[str, float] = {}

            for r_i, rx in enumerate(rx_poses):
                v_rx = np.asarray(rx_vels[r_i], dtype=np.float64)
                p_rx = np.asarray(rx.position_enu_m, dtype=np.float64) + v_rx * t_dwell
                eps_r = f_ppms[r_i] * 1e-6 + d_ppbs[r_i] * 1e-9 * t_dwell + rw_eps_state[r_i]
                b_tot_s = (
                    b_offs[r_i]
                    + ic_dly[r_i]
                    + (f_ppms[r_i] * 1e-6 * t_dwell)
                    + 0.5 * d_ppbs[r_i] * 1e-9 * (t_dwell**2)
                    + rw_b_state[r_i]
                )
                n_boot_int = int(round(b_tot_s * fs))
                b_frac_s = b_tot_s - float(n_boot_int) / fs
                local_offsets[rx.entity_id] = n_boot_int
                b_frac_by_site[rx.entity_id] = float(b_frac_s)
                eps_by_site[rx.entity_id] = float(eps_r)

                # Random AD9371 RF LO phase reset on LO hop (unbroken sample counter!)
                rf_ph_rad = float(rng_root.uniform(-math.pi, math.pi)) if d_i > 0 else 0.0
                rf_phases[rx.entity_id] = rf_ph_rad

                t_local = t_local_nom / (1.0 + eps_r)
                t_true = t_dwell - b_frac_s + t_local

                r_rng = np.random.default_rng(int(rng_root.integers(0, 2**31 - 1)) + r_i * 173 + e_i * 991 + d_i * 41)
                iq = (r_rng.standard_normal(n_samp) + 1j * r_rng.standard_normal(n_samp)) / math.sqrt(2.0)
                ifb_map = ifb_list[r_i]

                for sv in sv_ephemeris:
                    sv_sigs = tuple(_normalize_signal_band(s) for s in (sv.signals or _default_signals(sv.constellation, sv.prn_id)))
                    p_sv = np.asarray(sv.pos_enu_m, dtype=np.float64) + np.asarray(sv.vel_enu_mps, dtype=np.float64) * t_dwell
                    v_sv = np.asarray(sv.vel_enu_mps, dtype=np.float64)
                    diff = p_sv - p_rx
                    rng_m = float(np.linalg.norm(diff))
                    u_sv = diff / max(1e-9, rng_m)
                    tau_geom = rng_m / C_LIGHT_MPS
                    tau_sv_clk = sv.sv_clock_bias_s + sv.sv_clock_drift_sps * t_dwell
                    tau_spoof = (float(inject_spoof_bias_m) / C_LIGHT_MPS) if (inject_spoof_sv_id is not None and sv.sv_id == inject_spoof_sv_id and r_i == 0) else 0.0
                    # Scale per-signal amplitude cleanly so composite stays realistic
                    for sig_b in d_sigs:
                        if sig_b not in sv_sigs:
                            continue
                        f_sig = resolve_gnss_signal_carrier_hz(sig_b, fdma_channel_k=sv.fdma_channel_k)
                        # Skip if signal main lobe falls outside Nyquist capture band
                        if abs(f_sig - fc_lo_hz) > 0.46 * fs:
                            continue
                        rc_b = float(LOWER_GNSS_SIGNAL_SPECS[sig_b]["chip_rate_hz"])
                        tau_atm = _tropo_iono_delay_s(p_rx, sv.elevation_deg, t_dwell, carrier_hz=f_sig, iono_z_l5_m=iono_z_l5_m)
                        tau_ifb = float(ifb_map.get(sig_b, 0.0)) * 1e-9
                        tau_eff = tau_geom + tau_atm - tau_sv_clk + tau_ifb + tau_spoof
                        fd_true = -(f_sig / C_LIGHT_MPS) * float(np.dot(u_sv, v_sv - v_rx))
                        fd_bb = (f_sig - fc_lo_hz) + fd_true - eps_r * f_sig + f_sig * sv.sv_clock_drift_sps
                        t_code = (t_true - tau_eff) + t_local * (fd_true / f_sig)
                        amp = math.sqrt(10.0 ** (float(sv.cn0_dbhz) / 10.0) / fs)
                        ph0 = -2.0 * math.pi * f_sig * (tau_eff + b_frac_s) + rf_ph_rad
                        carr = np.exp(1j * (ph0 + 2.0 * math.pi * fd_bb * t_local_nom))
                        wav = _eval_gnss_signal_at_times(
                            sig_b, t_code, prn_id=sv.prn_id, chip_rate_hz=rc_b, include_secondary_code=include_secondary_code
                        )
                        iq += amp * wav * carr

                        if r_i == 1 and sv.sv_id in mp_sv_set:
                            tau_mp = float(inject_multipath_excess_m) / C_LIGHT_MPS
                            amp_mp = amp * (10.0 ** (float(inject_multipath_rel_db) / 20.0))
                            wav_mp = _eval_gnss_signal_at_times(
                                sig_b, t_code - tau_mp, prn_id=sv.prn_id, chip_rate_hz=rc_b, include_secondary_code=include_secondary_code
                            )
                            iq += amp_mp * wav_mp * np.exp(1j * (ph0 - 2.0 * math.pi * f_sig * tau_mp + 2.0 * math.pi * fd_bb * t_local_nom))

                if jammer_band_hz is not None:
                    _inject_band_jammer(iq, fs, fc_lo_hz, jammer_band_hz, r_rng, j_over_n0_db=jammer_j_over_n0_db)
                if inject_dme_pulses:
                    _inject_dme_pulse_pairs(iq, fs, fc_lo_hz, r_rng, peak_snr_db=dme_peak_snr_db)

                site_iq_f64[rx.entity_id] = iq

            # Multi-site coherent above-noise-floor L-band emitter propagation (radar, DME, jammer, spoofer)
            if lband_emitters:
                lband_truth_all.extend(
                    _inject_multisite_lband_emitters(
                        site_iq_f64,
                        rx_poses,
                        rx_vels,
                        b_frac_by_site,
                        eps_by_site,
                        rf_phases,
                        fs_hz=fs,
                        fc_lo_hz=float(fc_lo_hz),
                        t_dwell=t_dwell,
                        t_local_nom=t_local_nom,
                        lband_emitters=lband_emitters,
                        rng=rng_root,
                        epoch_idx=e_i,
                        dwell_id=dwell_id,
                    )
                )

            for r_i, rx in enumerate(rx_poses):
                iq = site_iq_f64[rx.entity_id]
                if adc_bits[r_i] >= 2:
                    levels = float((1 << (adc_bits[r_i] - 1)) - 1)
                    rms_i = max(float(np.sqrt(np.mean(np.abs(iq) ** 2))), 1e-12)
                    scale = levels / (4.5 * rms_i)
                    iq = (
                        np.clip(np.round(iq.real * scale), -levels - 1.0, levels)
                        + 1j * np.clip(np.round(iq.imag * scale), -levels - 1.0, levels)
                    ) / scale

                site_iq[rx.entity_id] = iq.astype(np.complex64)

            dwell_slices.append(
                LowerGNSSDwellSlice(
                    dwell_id=dwell_id,
                    fc_lo_hz=float(fc_lo_hz),
                    sample_rate_hz=fs,
                    epoch_time_s=t_dwell,
                    active_signals=d_sigs,
                    site_iq=site_iq,
                    local_sample_offsets=local_offsets,
                    per_site_rf_phase_rad=rf_phases,
                    jammer_band_hz=jammer_band_hz,
                    dme_pulses_injected=bool(inject_dme_pulses),
                )
            )
        epochs_out.append(tuple(dwell_slices))

    return LowerGNSSMultiBandCapture(
        capture_mode=mode,
        sv_ephemeris=tuple(sv_ephemeris),
        epochs=tuple(epochs_out),
        true_boot_clock_offsets_s={rx.entity_id: b_offs[i] for i, rx in enumerate(rx_poses)},
        true_freq_offsets_ppm={rx.entity_id: f_ppms[i] for i, rx in enumerate(rx_poses)},
        true_drift_rate_ppb_per_s={rx.entity_id: d_ppbs[i] for i, rx in enumerate(rx_poses)},
        true_inter_channel_delay_s={rx.entity_id: ic_dly[i] for i, rx in enumerate(rx_poses)},
        per_band_ifb_ns_per_site={rx.entity_id: ifb_list[i] for i, rx in enumerate(rx_poses)},
        per_epoch_true_clock_offsets_s=per_ep_clk,
        per_epoch_true_freq_offsets_ppm=per_ep_freq,
        per_epoch_true_rx_pos_enu_m=per_ep_pos,
        per_epoch_true_rx_vel_enu_mps=per_ep_vel,
        iono_z_l5_m=float(iono_z_l5_m),
        lband_emitter_truth=tuple(lband_truth_all),
    )


@dataclass(frozen=True)
class DualAntennaMastSpec:
    """Physical specification for a shared-LO dual wideband antenna mast."""

    site_id: str
    pos_enu_m: tuple[float, float, float]
    baseline_enu_m: tuple[float, float, float]
    cable_delay_diff_s: float = 0.0
    analog_phase_diff_rad: float = 0.0
    lna_phase_slope_rad_per_ghz: float = 0.0
    lna_phase_quad_rad_per_ghz2: float = 0.0
    lna_phase_ripple_rad: float = 0.0
    lna_phase_ripple_period_mhz: float = 45.0
    ch1_gain_mismatch_db: float = 0.0
    tower_multipath_rel_db: float = -99.0
    tower_multipath_delay_m: float = 1.8
    tower_multipath_az_deg: float = 135.0


def _eval_lna_phase_dispersion_rad(ms: DualAntennaMastSpec, f_hz: float) -> float:
    """Evaluate differential LNA/front-end phase dispersion (linear + quadratic + ripple)."""
    df_hz = float(f_hz) - 1_188_000_000.0
    df_ghz = df_hz / 1e9
    ph = float(ms.lna_phase_slope_rad_per_ghz) * df_ghz
    ph += float(ms.lna_phase_quad_rad_per_ghz2) * (df_ghz * df_ghz)
    rip = float(ms.lna_phase_ripple_rad)
    per_mhz = float(ms.lna_phase_ripple_period_mhz)
    if abs(rip) > 1e-12 and per_mhz > 1e-6:
        ph += rip * math.sin(2.0 * math.pi * df_hz / (per_mhz * 1e6))
    return ph


def _interp_complex_oversampled(wav: np.ndarray, t_wav: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Linear complex interpolation on pre-oversampled baseband grid (zero wrap artifacts)."""
    re = np.interp(t_query, t_wav, wav.real, left=0.0, right=0.0)
    im = np.interp(t_query, t_wav, wav.imag, left=0.0, right=0.0)
    return re + 1j * im


def _oversample_2x_fft(wav: np.ndarray) -> np.ndarray:
    """2x bandlimited zero-padded FFT upsampling for crisp fractional-delay envelope evaluation."""
    n = wav.size
    if n < 8:
        return np.asarray(wav, dtype=np.complex128)
    spec = np.fft.fft(np.asarray(wav, dtype=np.complex128))
    out = np.zeros(2 * n, dtype=np.complex128)
    nh = n // 2
    out[:nh] = spec[:nh]
    if n % 2 == 1:
        out[nh] = spec[nh]
        out[2 * n - nh :] = spec[nh + 1 :]
    else:
        out[nh] = 0.5 * spec[nh]
        out[2 * n - nh] = 0.5 * spec[nh]
        out[2 * n - nh + 1 :] = spec[nh + 1 :]
    return np.fft.ifft(out) * 2.0


@dataclass(frozen=True)
class ADSBAircraftSpec:
    """Near-horizon `1090ES` ADS-B calibration anchor aircraft."""

    icao: int
    pos_enu_m: tuple[float, float, float]
    vel_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    t_emit_s: float = 0.00025
    ref_snr_db_at_50km: float = 20.0


@dataclass(frozen=True)
class DualAntennaCalCapture:
    """Shared-LO dual-channel `CAL/SYNC` capture (`1188 MHz`: lower-RNSS + `1090ES` ADS-B)."""

    fc_lo_hz: float
    sample_rate_hz: float
    epoch_time_s: float
    active_signals: tuple[str, ...]
    sv_ephemeris: tuple[SVEphemerisState, ...]
    adsb_aircraft: tuple[ADSBAircraftSpec, ...]
    site_iq_ch0: dict[str, np.ndarray]
    site_iq_ch1: dict[str, np.ndarray]
    local_sample_offsets: dict[str, int]
    true_clock_offsets_s: dict[str, float]
    true_freq_offsets_ppm: dict[str, float]
    mast_specs: tuple[DualAntennaMastSpec, ...]


@dataclass(frozen=True)
class DualAntennaSearchCapture:
    """Shared-LO dual-channel `SEARCH/AOA` capture after TDM LO retune & clock holdover."""

    fc_search_hz: float
    sample_rate_hz: float
    epoch_time_s: float
    holdover_dt_s: float
    site_iq_ch0: dict[str, np.ndarray]
    site_iq_ch1: dict[str, np.ndarray]
    local_sample_offsets: dict[str, int]
    true_clock_offsets_s: dict[str, float]
    true_freq_offsets_ppm: dict[str, float]
    emitter_truth: tuple[dict[str, Any], ...]
    mast_specs: tuple[DualAntennaMastSpec, ...]


def simulate_dual_antenna_cal_capture(
    mast_specs: Sequence[DualAntennaMastSpec],
    sv_ephemeris: Sequence[SVEphemerisState],
    adsb_aircraft: Sequence[ADSBAircraftSpec] = (),
    *,
    fc_lo_hz: float = 1_188_000_000.0,
    sample_rate_hz: float = 245_760_000.0,
    active_signals: Sequence[str] = ("l5_e5a", "e5_altboc", "b2_aceboc", "l2c", "g2", "b3i", "e6"),
    snapshot_duration_s: float = 0.002,
    epoch_time_s: float = 0.0,
    boot_clock_offsets_s: Sequence[float] | None = None,
    freq_offsets_ppm: Sequence[float] | None = None,
    drift_rate_ppb_per_s: Sequence[float] | None = None,
    iono_z_l5_m: float = 3.2,
    include_secondary_code: bool = True,
    cal_jammer_band_hz: tuple[float, float] | None = None,
    cal_jammer_j_over_n0_db: float = 30.0,
    cal_jammer_az_deg: float | None = None,
    cal_jammer_elev_deg: float = 3.0,
    spoof_sv_id: str | None = None,
    spoof_bias_m: float = 0.0,
    spoof_site_id: str | None = None,
    spoof_all_svs_az_deg: float | None = None,
    spoof_all_svs_elev_deg: float = 4.0,
    spoof_all_svs_bias_m: float = 0.0,
    spoof_all_svs_power_adv_db: float = 4.0,
    origin_lla: tuple[float, float, float] | None = None,
    seed: int = 2029,
) -> DualAntennaCalCapture:
    """Simulate phase-coherent dual-antenna `CAL/SYNC` captures with unknown orientation & coax mismatch."""
    from torchsig.geo.multisite_scenario import generate_adsb_1090es_packet
    from torchsig.geo.utils.coordinate_system import ecef_to_lla, enu_to_ecef, lla_to_ecef

    n_rx = len(mast_specs)
    fs = float(sample_rate_hz)
    f_lo = float(fc_lo_hz)
    n_samp = max(512, int(round(float(snapshot_duration_s) * fs)))
    b_offs = [0.0] * n_rx if boot_clock_offsets_s is None else [float(v) for v in boot_clock_offsets_s]
    f_ppms = [0.0] * n_rx if freq_offsets_ppm is None else [float(v) for v in freq_offsets_ppm]
    d_ppbs = [0.0] * n_rx if drift_rate_ppb_per_s is None else [float(v) for v in drift_rate_ppb_per_s]
    d_sigs = tuple(_normalize_signal_band(s) for s in active_signals)

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    t_local_nom = np.arange(n_samp, dtype=np.float64) / fs
    t_ep = float(epoch_time_s)

    # Pre-generate baseband 1090ES ADS-B packets at oversampled 20 MS/s for crisp exact-time interpolation
    adsb_pkts: list[tuple[ADSBAircraftSpec, np.ndarray, np.ndarray]] = []
    fs_adsb_grid = 20_000_000.0
    for idx_a, ac in enumerate(adsb_aircraft):
        lat_a: float | None = None
        lon_a: float | None = None
        alt_a: float | None = None
        if origin_lla is not None:
            o_lat, o_lon, o_alt = float(origin_lla[0]), float(origin_lla[1]), float(origin_lla[2])
            x0, y0, z0 = lla_to_ecef(o_lat, o_lon, o_alt)
            dx, dy, dz = enu_to_ecef(o_lat, o_lon, float(ac.pos_enu_m[0]), float(ac.pos_enu_m[1]), float(ac.pos_enu_m[2]))
            lat_a, lon_a, alt_a = ecef_to_lla(x0 + dx, y0 + dy, z0 + dz)
        pkt_a, _ = generate_adsb_1090es_packet(
            fs_adsb_grid,
            icao=ac.icao,
            payload_seed=500 + idx_a,
            lat_deg=lat_a,
            lon_deg=lon_a,
            alt_m=alt_a,
            cpr_odd=(idx_a % 2),
        )
        t_grid_a = np.arange(pkt_a.size, dtype=np.float64) / fs_adsb_grid
        adsb_pkts.append((ac, t_grid_a, pkt_a.real.astype(np.float64)))

    site_ch0: dict[str, np.ndarray] = {}
    site_ch1: dict[str, np.ndarray] = {}
    local_offsets: dict[str, int] = {}
    true_clk: dict[str, float] = {}
    true_ppm: dict[str, float] = {}

    for r_i, ms in enumerate(mast_specs):
        sid = ms.site_id
        eps_r = f_ppms[r_i] * 1e-6 + d_ppbs[r_i] * 1e-9 * t_ep
        b_tot_s = b_offs[r_i] + (f_ppms[r_i] * 1e-6 * t_ep) + 0.5 * d_ppbs[r_i] * 1e-9 * (t_ep**2)
        n_boot = int(round(b_tot_s * fs))
        b_frac = b_tot_s - float(n_boot) / fs
        local_offsets[sid] = n_boot
        true_clk[sid] = float(b_tot_s)
        true_ppm[sid] = float(eps_r * 1e6)

        # Common-mode Rhodium LO phase cancels identically between ch0 and ch1
        rf_ph_common = float(rng.uniform(-math.pi, math.pi))
        p0 = np.asarray(ms.pos_enu_m, dtype=np.float64)
        b_vec = np.asarray(ms.baseline_enu_m, dtype=np.float64)
        p1 = p0 + b_vec
        dtau_c = float(ms.cable_delay_diff_s)
        dphi_0 = float(ms.analog_phase_diff_rad)
        g1_lin = 10.0 ** (float(ms.ch1_gain_mismatch_db) / 20.0)
        has_twr_mp = float(ms.tower_multipath_rel_db) > -60.0
        mp_amp_rel = (10.0 ** (float(ms.tower_multipath_rel_db) / 20.0)) if has_twr_mp else 0.0
        mp_delay_s = float(ms.tower_multipath_delay_m) / C_LIGHT_MPS
        az_mp_rad = math.radians(float(ms.tower_multipath_az_deg))
        u_mp_raw = np.array([math.sin(az_mp_rad), math.cos(az_mp_rad), 0.1], dtype=np.float64)
        u_mp = u_mp_raw / max(float(np.linalg.norm(u_mp_raw)), 1e-9)
        dtau_mp_b = -float(np.dot(u_mp, b_vec)) / C_LIGHT_MPS
        spoof_this_site = (spoof_sv_id is not None and abs(float(spoof_bias_m)) > 0.0) and (
            (spoof_site_id is None and r_i == 0) or (spoof_site_id is not None and sid == spoof_site_id)
        )
        spoof_all_this_site = (spoof_all_svs_az_deg is not None) and (
            (spoof_site_id is None and r_i == 0) or (spoof_site_id is not None and sid == spoof_site_id)
        )
        u_spoof = None
        if spoof_all_this_site:
            az_s = math.radians(float(spoof_all_svs_az_deg))
            el_s = math.radians(float(spoof_all_svs_elev_deg))
            u_spoof = np.array([math.cos(el_s) * math.sin(az_s), math.cos(el_s) * math.cos(az_s), math.sin(el_s)], dtype=np.float64)

        t_local = t_local_nom / (1.0 + eps_r)
        t_true = t_ep - b_frac + t_local

        iq0 = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)
        iq1 = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)

        for sv in sv_ephemeris:
            sv_sigs = tuple(_normalize_signal_band(s) for s in (sv.signals or _default_signals(sv.constellation, sv.prn_id)))
            p_sv = np.asarray(sv.pos_enu_m, dtype=np.float64) + np.asarray(sv.vel_enu_mps, dtype=np.float64) * t_ep
            v_sv = np.asarray(sv.vel_enu_mps, dtype=np.float64)
            diff0 = p_sv - p0
            diff1 = p_sv - p1
            rng0 = float(np.linalg.norm(diff0))
            rng1 = float(np.linalg.norm(diff1))
            u0 = diff0 / max(1e-9, rng0)
            tau_sv_clk = sv.sv_clock_bias_s + sv.sv_clock_drift_sps * t_ep
            tau_spoof = (float(spoof_bias_m) / C_LIGHT_MPS) if (spoof_this_site and sv.sv_id == spoof_sv_id) else 0.0

            for sig_b in d_sigs:
                if sig_b not in sv_sigs:
                    continue
                f_sig = resolve_gnss_signal_carrier_hz(sig_b, fdma_channel_k=sv.fdma_channel_k)
                if abs(f_sig - f_lo) > 0.46 * fs:
                    continue
                rc_b = float(LOWER_GNSS_SIGNAL_SPECS[sig_b]["chip_rate_hz"])
                tau_atm = _tropo_iono_delay_s(p0, sv.elevation_deg, t_ep, carrier_hz=f_sig, iono_z_l5_m=iono_z_l5_m)
                tau0 = rng0 / C_LIGHT_MPS + tau_atm - tau_sv_clk + tau_spoof
                tau1 = rng1 / C_LIGHT_MPS + tau_atm - tau_sv_clk + tau_spoof + dtau_c
                if spoof_all_this_site and u_spoof is not None:
                    # Full-constellation coherent terrestrial spoofer: ALL PRNs arrive from u_spoof
                    tau_b = float(spoof_all_svs_bias_m) / C_LIGHT_MPS
                    tau0 = rng0 / C_LIGHT_MPS + tau_atm - tau_sv_clk + tau_b
                    dtau_sp_geom = -float(np.dot(u_spoof, b_vec)) / C_LIGHT_MPS
                    tau1 = tau0 + dtau_sp_geom + dtau_c
                fd_true = -(f_sig / C_LIGHT_MPS) * float(np.dot(u0, v_sv))
                fd_bb = (f_sig - f_lo) + fd_true - eps_r * f_sig + f_sig * sv.sv_clock_drift_sps
                amp = math.sqrt(10.0 ** ((float(sv.cn0_dbhz) + (float(spoof_all_svs_power_adv_db) if spoof_all_this_site else 0.0)) / 10.0) / fs)
                lna_disp = _eval_lna_phase_dispersion_rad(ms, f_sig)

                t_code0 = (t_true - tau0) + t_local * (fd_true / f_sig)
                t_code1 = (t_true - tau1) + t_local * (fd_true / f_sig)
                ph0 = -2.0 * math.pi * f_sig * (tau0 + b_frac) + rf_ph_common
                ph1 = -2.0 * math.pi * f_sig * (tau1 + b_frac) + dphi_0 + lna_disp + rf_ph_common
                carr_bb = np.exp(1j * (2.0 * math.pi * fd_bb * t_local_nom))
                iq0 += amp * _eval_gnss_signal_at_times(
                    sig_b, t_code0, prn_id=sv.prn_id, chip_rate_hz=rc_b, include_secondary_code=include_secondary_code
                ) * np.exp(1j * ph0) * carr_bb
                iq1 += (amp * g1_lin) * _eval_gnss_signal_at_times(
                    sig_b, t_code1, prn_id=sv.prn_id, chip_rate_hz=rc_b, include_secondary_code=include_secondary_code
                ) * np.exp(1j * ph1) * carr_bb

                if has_twr_mp:
                    tau0_mp = tau0 + mp_delay_s
                    tau1_mp = tau0 + mp_delay_s + dtau_mp_b + dtau_c
                    ph0_mp = -2.0 * math.pi * f_sig * (tau0_mp + b_frac) + rf_ph_common
                    ph1_mp = -2.0 * math.pi * f_sig * (tau1_mp + b_frac) + dphi_0 + lna_disp + rf_ph_common
                    iq0 += (amp * mp_amp_rel) * _eval_gnss_signal_at_times(
                        sig_b, t_code0 - mp_delay_s, prn_id=sv.prn_id, chip_rate_hz=rc_b, include_secondary_code=include_secondary_code
                    ) * np.exp(1j * ph0_mp) * carr_bb
                    iq1 += (amp * g1_lin * mp_amp_rel) * _eval_gnss_signal_at_times(
                        sig_b, t_code0 - (mp_delay_s + dtau_mp_b + dtau_c), prn_id=sv.prn_id, chip_rate_hz=rc_b, include_secondary_code=include_secondary_code
                    ) * np.exp(1j * ph1_mp) * carr_bb

        # Inject 1090ES ADS-B near-horizon packets onto both phase-locked antennas
        f_adsb = 1_090_000_000.0
        if abs(f_adsb - f_lo) <= 0.46 * fs:
            lna_disp_a = _eval_lna_phase_dispersion_rad(ms, f_adsb)
            for ac, t_grid_a, pkt_env in adsb_pkts:
                p_ac = np.asarray(ac.pos_enu_m, dtype=np.float64) + np.asarray(ac.vel_enu_mps, dtype=np.float64) * t_ep
                v_ac = np.asarray(ac.vel_enu_mps, dtype=np.float64)
                d0 = p_ac - p0
                d1 = p_ac - p1
                r0 = max(100.0, float(np.linalg.norm(d0)))
                r1 = max(100.0, float(np.linalg.norm(d1)))
                u0 = d0 / r0
                tau0 = r0 / C_LIGHT_MPS
                tau1 = r1 / C_LIGHT_MPS + dtau_c
                fd_t = -(f_adsb / C_LIGHT_MPS) * float(np.dot(u0, v_ac))
                fd_bb = (f_adsb - f_lo) + fd_t - eps_r * f_adsb
                amp_a = (10.0 ** (float(ac.ref_snr_db_at_50km) / 20.0)) * (50_000.0 / r0)

                t_em0 = -b_frac + t_local - tau0 - float(ac.t_emit_s)
                t_em1 = -b_frac + t_local - tau1 - float(ac.t_emit_s)
                w0 = np.interp(t_em0, t_grid_a, pkt_env, left=0.0, right=0.0)
                w1 = np.interp(t_em1, t_grid_a, pkt_env, left=0.0, right=0.0)
                ph0 = -2.0 * math.pi * f_adsb * (tau0 + b_frac) + rf_ph_common
                ph1 = -2.0 * math.pi * f_adsb * (tau1 + b_frac) + dphi_0 + lna_disp_a + rf_ph_common
                carr_a = np.exp(1j * (2.0 * math.pi * fd_bb * t_local_nom))
                iq0 += amp_a * w0 * np.exp(1j * ph0) * carr_a
                iq1 += (amp_a * g1_lin) * w1 * np.exp(1j * ph1) * carr_a

                if has_twr_mp:
                    tau0_mp = tau0 + mp_delay_s
                    tau1_mp = tau0 + mp_delay_s + dtau_mp_b + dtau_c
                    w0_mp = np.interp(t_em0 - mp_delay_s, t_grid_a, pkt_env, left=0.0, right=0.0)
                    w1_mp = np.interp(t_em0 - (mp_delay_s + dtau_mp_b + dtau_c), t_grid_a, pkt_env, left=0.0, right=0.0)
                    ph0_mp = -2.0 * math.pi * f_adsb * (tau0_mp + b_frac) + rf_ph_common
                    ph1_mp = -2.0 * math.pi * f_adsb * (tau1_mp + b_frac) + dphi_0 + lna_disp_a + rf_ph_common
                    iq0 += (amp_a * mp_amp_rel) * w0_mp * np.exp(1j * ph0_mp) * carr_a
                    iq1 += (amp_a * g1_lin * mp_amp_rel) * w1_mp * np.exp(1j * ph1_mp) * carr_a

        if cal_jammer_band_hz is not None:
            if cal_jammer_az_deg is None:
                _inject_band_jammer(iq0, fs, f_lo, cal_jammer_band_hz, rng, j_over_n0_db=cal_jammer_j_over_n0_db)
                _inject_band_jammer(iq1, fs, f_lo, cal_jammer_band_hz, rng, j_over_n0_db=cal_jammer_j_over_n0_db)
            else:
                # Spatially coherent directional L-band jammer across both phase-locked antennas
                az_j = math.radians(float(cal_jammer_az_deg))
                el_j = math.radians(float(cal_jammer_elev_deg))
                u_jam = np.array([math.cos(el_j) * math.sin(az_j), math.cos(el_j) * math.cos(az_j), math.sin(el_j)], dtype=np.float64)
                f_lo_j, f_hi_j = float(cal_jammer_band_hz[0]), float(cal_jammer_band_hz[1])
                f_jam_c = 0.5 * (f_lo_j + f_hi_j)
                j_buf = np.zeros_like(iq0)
                _inject_band_jammer(j_buf, fs, f_lo, cal_jammer_band_hz, rng, j_over_n0_db=cal_jammer_j_over_n0_db)
                dtau_jam = -float(np.dot(u_jam, b_vec)) / C_LIGHT_MPS + dtau_c
                lna_j = _eval_lna_phase_dispersion_rad(ms, f_jam_c)
                freqs_j = np.fft.fftfreq(iq0.size, d=1.0 / fs)
                j_spec = np.fft.fft(j_buf.astype(np.complex128))
                j_ch1 = np.fft.ifft(j_spec * np.exp(-1j * 2.0 * math.pi * freqs_j * dtau_jam))
                ph_j1 = -2.0 * math.pi * f_jam_c * dtau_jam + dphi_0 + lna_j
                iq0 += j_buf
                iq1 += (g1_lin * np.exp(1j * ph_j1) * j_ch1).astype(iq1.dtype)

        site_ch0[sid] = iq0.astype(np.complex64)
        site_ch1[sid] = iq1.astype(np.complex64)

    return DualAntennaCalCapture(
        fc_lo_hz=f_lo,
        sample_rate_hz=fs,
        epoch_time_s=t_ep,
        active_signals=d_sigs,
        sv_ephemeris=tuple(sv_ephemeris),
        adsb_aircraft=tuple(adsb_aircraft),
        site_iq_ch0=site_ch0,
        site_iq_ch1=site_ch1,
        local_sample_offsets=local_offsets,
        true_clock_offsets_s=true_clk,
        true_freq_offsets_ppm=true_ppm,
        mast_specs=tuple(mast_specs),
    )


def simulate_dual_antenna_search_capture(
    mast_specs: Sequence[DualAntennaMastSpec],
    emitters: Sequence[Any],
    *,
    fc_search_hz: float = 915_000_000.0,
    sample_rate_hz: float = 10_000_000.0,
    snapshot_duration_s: float = 0.001,
    epoch_time_s: float = 0.25,
    holdover_dt_s: float = 0.25,
    boot_clock_offsets_s: Sequence[float] | None = None,
    freq_offsets_ppm: Sequence[float] | None = None,
    drift_rate_ppb_per_s: Sequence[float] | None = None,
    allan_dev_1s_per_site: Sequence[float] | None = None,
    visible_sites_by_emitter: dict[str, Sequence[str]] | None = None,
    scene: SceneManifest | None = None,
    rt_backend: str = "geometric",
    max_rt_depth: int = 1,
    noise_figure_db: float = 5.0,
    noise_power_mode: str = "unit",
    seed: int = 3031,
) -> DualAntennaSearchCapture:
    """Simulate shared-LO dual-antenna `SEARCH/AOA` dwell after TDM LO retune & clock holdover.

    Supports both lightweight `LBandInterfererSpec` emitters AND full `TargetEmitterSpec`
    waveforms (all 69+ TorchSIG classes, drone C2, LoRa, OFDM, QPSK, etc.) with optional
    `geometric_rt` multipath propagation via `scene`.
    """
    from torchsig.geo.channels.geometric_rt import resolve_rt_provider
    from torchsig.geo.multisite_scenario import TargetEmitterSpec, _generate_waveform
    from torchsig.receivers.power import dbm_to_watts, thermal_noise_power_watts

    _ = noise_power_mode  # reserved for future absolute-Watt mode; unit-variance noise preserves SNR scaling
    n_rx = len(mast_specs)
    fs = float(sample_rate_hz)
    f_lo = float(fc_search_hz)
    n_samp = max(256, int(round(float(snapshot_duration_s) * fs)))
    t_ep = float(epoch_time_s)
    dt_h = max(0.0, float(holdover_dt_s))
    b_offs = [0.0] * n_rx if boot_clock_offsets_s is None else [float(v) for v in boot_clock_offsets_s]
    f_ppms = [0.0] * n_rx if freq_offsets_ppm is None else [float(v) for v in freq_offsets_ppm]
    d_ppbs = [0.0] * n_rx if drift_rate_ppb_per_s is None else [float(v) for v in drift_rate_ppb_per_s]
    adevs = [0.0] * n_rx if allan_dev_1s_per_site is None else [float(v) for v in allan_dev_1s_per_site]

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    t_local_nom = np.arange(n_samp, dtype=np.float64) / fs
    noise_w = max(1e-30, float(thermal_noise_power_watts(fs, noise_figure_db=float(noise_figure_db))))
    rt_provider = resolve_rt_provider(rt_backend, max_depth=int(max_rt_depth)) if scene is not None else None

    site_ch0: dict[str, np.ndarray] = {}
    site_ch1: dict[str, np.ndarray] = {}
    local_offsets: dict[str, int] = {}
    true_clk: dict[str, float] = {}
    true_ppm: dict[str, float] = {}
    b_frac_map: dict[str, float] = {}
    eps_map: dict[str, float] = {}
    rf_ph_map: dict[str, float] = {}

    for r_i, ms in enumerate(mast_specs):
        sid = ms.site_id
        d_eps_rw, rw_b = _random_walk_fm_step(rng, adevs[r_i], dt_h) if (dt_h > 0.0 and adevs[r_i] > 0.0) else (0.0, 0.0)
        eps_r = f_ppms[r_i] * 1e-6 + d_ppbs[r_i] * 1e-9 * t_ep + d_eps_rw
        b_tot_s = b_offs[r_i] + (f_ppms[r_i] * 1e-6 * t_ep) + 0.5 * d_ppbs[r_i] * 1e-9 * (t_ep**2) + rw_b
        n_boot = int(round(b_tot_s * fs))
        b_frac = b_tot_s - float(n_boot) / fs
        local_offsets[sid] = n_boot
        true_clk[sid] = float(b_tot_s)
        true_ppm[sid] = float(eps_r * 1e6)
        b_frac_map[sid] = float(b_frac)
        eps_map[sid] = float(eps_r)
        # Random shared-LO phase reset on retune cancels identically between ch0 and ch1!
        rf_ph_map[sid] = float(rng.uniform(-math.pi, math.pi))
        site_ch0[sid] = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)
        site_ch1[sid] = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)

    truth_rows: list[dict[str, Any]] = []
    t_dur_s = float(n_samp) / fs

    for e_i, em in enumerate(emitters):
        if isinstance(em, TargetEmitterSpec):
            f_em = float(em.center_freq_hz if em.center_freq_hz is not None else f_lo)
            if abs(f_em - f_lo) > 0.49 * fs:
                continue
            p_em = np.asarray(em.position_enu_m, dtype=np.float64) + np.asarray(em.velocity_enu_mps, dtype=np.float64) * t_ep
            v_em = np.asarray(em.velocity_enu_mps, dtype=np.float64)
            allowed = (
                set(visible_sites_by_emitter[em.emitter_id])
                if (visible_sites_by_emitter is not None and em.emitter_id in visible_sites_by_emitter)
                else {m.site_id for m in mast_specs}
            )
            allowed_masts = [m for m in mast_specs if m.site_id in allowed]
            if not allowed_masts:
                continue
            max_geom_delay_s = max(
                float(np.linalg.norm(p_em - np.asarray(m.pos_enu_m, dtype=np.float64))) / C_LIGHT_MPS
                for m in allowed_masts
            )
            preroll_s = max_geom_delay_s + 0.0005
            preroll_n = int(math.ceil(preroll_s * fs)) + 64
            n_gen = preroll_n + n_samp + 64
            e_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)) + e_i * 997)
            wav_unit, _bits, em_meta = _generate_waveform(em, n_gen, fs, e_rng)
            t_wav_1x = (np.arange(n_gen, dtype=np.float64) - float(preroll_n)) / fs
            if em.burst_windows_s is not None:
                bmask = np.zeros(n_gen, dtype=np.float64)
                for b0, b1 in em.burst_windows_s:
                    bmask[(t_wav_1x >= float(b0)) & (t_wav_1x < float(b1))] = 1.0
                wav_unit = wav_unit * bmask
            # Normalize active waveform RMS to 1.0 so physical power scaling is exact
            rms_w = max(float(np.sqrt(np.mean(np.abs(wav_unit) ** 2))), 1e-12)
            wav_unit = wav_unit / rms_w
            if em.tx_hw_impairments:
                from torchsig.geo.multisite_scenario import apply_tx_hw_impairments

                bw_frac = min(1.0, max(0.05, float(em.bandwidth_hz) / max(fs, 1.0)))
                wav_unit = apply_tx_hw_impairments(wav_unit, em.tx_hw_impairments, e_rng, bw_frac=bw_frac)
            wav_2x = _oversample_2x_fft(wav_unit)
            t_wav_2x = (np.arange(wav_2x.size, dtype=np.float64) - 2.0 * float(preroll_n)) / (2.0 * fs)
            tx_power_w = max(1e-24, float(dbm_to_watts(float(em.tx_power_dbm))))
            ref_snr_override = em.waveform_params.get("ref_snr_db_at_1km")

            details_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
            if rt_provider is not None and scene is not None:
                tx_pose = EndpointPose(
                    entity_id=em.emitter_id,
                    position_enu_m=(float(p_em[0]), float(p_em[1]), float(p_em[2])),
                    velocity_enu_mps=(float(v_em[0]), float(v_em[1]), float(v_em[2])),
                    polarization=em.polarization,
                )
                rx_poses = [
                    EndpointPose(
                        entity_id=m.site_id,
                        position_enu_m=(float(m.pos_enu_m[0]), float(m.pos_enu_m[1]), float(m.pos_enu_m[2])),
                    )
                    for m in allowed_masts
                ]
                _, details_map = rt_provider.solve_with_details(scene, [tx_pose], rx_poses, carrier_hz=f_em, epoch_s=t_ep)

            per_site_t: dict[str, dict[str, Any]] = {}
            for ms in allowed_masts:
                sid = ms.site_id
                p0 = np.asarray(ms.pos_enu_m, dtype=np.float64)
                b_vec = np.asarray(ms.baseline_enu_m, dtype=np.float64)
                p1 = p0 + b_vec
                eps_r = eps_map[sid]
                b_frac = b_frac_map[sid]
                rf_ph = rf_ph_map[sid]
                t_local = t_local_nom / (1.0 + eps_r)
                lna_disp = _eval_lna_phase_dispersion_rad(ms, f_em)
                g1_lin = 10.0 ** (float(ms.ch1_gain_mismatch_db) / 20.0)
                dtau_c = float(ms.cable_delay_diff_s)
                dphi_0 = float(ms.analog_phase_diff_rad)

                raw_paths = details_map.get((sid, em.emitter_id), []) if (rt_provider is not None and scene is not None) else []
                if raw_paths:
                    paths_use: list[dict[str, Any]] = list(raw_paths)
                    first_p = min(paths_use, key=lambda r: float(r["delay_s"]))
                    strong_p = max(paths_use, key=lambda r: abs(r["coeff"]))
                    los_found = any(int(r.get("interaction", -1)) == 0 for r in paths_use)
                    max_amp_p = max(abs(r["coeff"]) for r in paths_use)
                    echo_recs: list[dict[str, Any]] = []
                    tot_sig_pow = 0.0
                    for rec in paths_use:
                        az_r = math.radians(float(rec["aoa_az_deg"]))
                        el_r = math.radians(float(rec["aoa_el_deg"]))
                        u_m = np.array(
                            [math.sin(az_r) * math.cos(el_r), math.cos(az_r) * math.cos(el_r), math.sin(el_r)],
                            dtype=np.float64,
                        )
                        delay_m = float(rec["delay_s"])
                        coeff_m = complex(rec["coeff"])
                        amp_m = abs(coeff_m) * math.sqrt(tx_power_w / noise_w)
                        if amp_m < 1e-6:
                            continue
                        fd_m = -(f_em / C_LIGHT_MPS) * float(np.dot(u_m, v_em))
                        tau0_m = delay_m
                        tau1_m = delay_m - float(np.dot(u_m, b_vec)) / C_LIGHT_MPS + dtau_c
                        fd_bb_m = (f_em - f_lo) + fd_m - eps_r * f_em
                        w0_m = _interp_complex_oversampled(wav_2x, t_wav_2x, -b_frac + t_local - tau0_m)
                        w1_m = _interp_complex_oversampled(wav_2x, t_wav_2x, -b_frac + t_local - tau1_m)
                        ph_c = float(np.angle(coeff_m))
                        ph0_m = ph_c - 2.0 * math.pi * f_em * (tau0_m + b_frac) + rf_ph
                        ph1_m = ph_c - 2.0 * math.pi * f_em * (tau1_m + b_frac) + dphi_0 + lna_disp + rf_ph
                        carr_m = np.exp(1j * (2.0 * math.pi * fd_bb_m * t_local_nom))
                        site_ch0[sid] = site_ch0[sid] + amp_m * w0_m * np.exp(1j * ph0_m) * carr_m
                        site_ch1[sid] = site_ch1[sid] + (amp_m * g1_lin) * w1_m * np.exp(1j * ph1_m) * carr_m
                        tot_sig_pow += amp_m * amp_m
                        echo_recs.append({
                            "delay_s": delay_m,
                            "doppler_hz": float(fd_m),
                            "rel_db": round(20.0 * math.log10(max(abs(coeff_m) / max(max_amp_p, 1e-18), 1e-9)), 2),
                            "interaction": int(rec.get("interaction", -1)),
                            "aoa_az_deg": round(float(rec["aoa_az_deg"]), 2),
                            "aoa_el_deg": round(float(rec["aoa_el_deg"]), 2),
                        })
                    az_s = math.radians(float(strong_p["aoa_az_deg"]))
                    el_s = math.radians(float(strong_p["aoa_el_deg"]))
                    u_s = np.array([math.sin(az_s) * math.cos(el_s), math.cos(az_s) * math.cos(el_s), math.sin(el_s)], dtype=np.float64)
                    true_geom_phi = (2.0 * math.pi * f_em / C_LIGHT_MPS) * float(np.dot(u_s, b_vec))
                    true_toa_s = float(first_p["delay_s"])
                    true_fd = -(f_em / C_LIGHT_MPS) * float(np.dot(u_s, v_em))
                    true_snr_db = 10.0 * math.log10(max(tot_sig_pow, 1e-12))
                    rx_pwr_dbm = 10.0 * math.log10(max(tot_sig_pow * noise_w, 1e-30) * 1000.0)
                    per_site_t[sid] = {
                        "true_toa_s": true_toa_s,
                        "true_fdoa_doppler_hz": float(true_fd),
                        "true_geom_phase_rad": float(true_geom_phi),
                        "true_snr_db": round(float(true_snr_db), 2),
                        "true_rx_power_dbm": round(float(rx_pwr_dbm), 2),
                        "n_paths": len(echo_recs),
                        "is_los": bool(los_found),
                        "echoes": echo_recs,
                    }
                else:
                    # Free-space LOS propagation (when scene is None or RT returned empty)
                    d0 = p_em - p0
                    d1 = p_em - p1
                    r0 = max(10.0, float(np.linalg.norm(d0)))
                    r1 = max(10.0, float(np.linalg.norm(d1)))
                    u0 = d0 / r0
                    tau0 = r0 / C_LIGHT_MPS
                    tau1 = r1 / C_LIGHT_MPS + dtau_c
                    if ref_snr_override is not None:
                        amp = (10.0 ** (float(ref_snr_override) / 20.0)) * (1000.0 / r0)
                        rx_pwr_dbm = 10.0 * math.log10(max((amp * amp) * noise_w, 1e-30) * 1000.0)
                    else:
                        fspl = (C_LIGHT_MPS / max(4.0 * math.pi * r0 * f_em, 1e-6)) ** 2
                        p_rx_w = tx_power_w * fspl
                        amp = math.sqrt(max(p_rx_w / noise_w, 1e-18))
                        rx_pwr_dbm = 10.0 * math.log10(max(p_rx_w, 1e-30) * 1000.0)
                    fd_t = -(f_em / C_LIGHT_MPS) * float(np.dot(u0, v_em))
                    fd_bb = (f_em - f_lo) + fd_t - eps_r * f_em
                    w0 = _interp_complex_oversampled(wav_2x, t_wav_2x, -b_frac + t_local - tau0)
                    w1 = _interp_complex_oversampled(wav_2x, t_wav_2x, -b_frac + t_local - tau1)
                    ph0 = -2.0 * math.pi * f_em * (tau0 + b_frac) + rf_ph
                    ph1 = -2.0 * math.pi * f_em * (tau1 + b_frac) + dphi_0 + lna_disp + rf_ph
                    carr = np.exp(1j * (2.0 * math.pi * fd_bb * t_local_nom))
                    site_ch0[sid] = site_ch0[sid] + amp * w0 * np.exp(1j * ph0) * carr
                    site_ch1[sid] = site_ch1[sid] + (amp * g1_lin) * w1 * np.exp(1j * ph1) * carr
                    true_geom_phi = (2.0 * math.pi * f_em / C_LIGHT_MPS) * float(np.dot(u0, b_vec))
                    per_site_t[sid] = {
                        "true_toa_s": float(tau0),
                        "true_fdoa_doppler_hz": float(fd_t),
                        "true_geom_phase_rad": float(true_geom_phi),
                        "true_snr_db": round(float(20.0 * math.log10(max(amp, 1e-12))), 2),
                        "true_rx_power_dbm": round(float(rx_pwr_dbm), 2),
                        "n_paths": 1,
                        "is_los": True,
                        "echoes": [],
                    }

            truth_rows.append({
                "emitter_id": em.emitter_id,
                "kind": str(em.waveform_kind),
                "fc_hz": f_em,
                "bw_hz": float(em.bandwidth_hz),
                "pos_enu_m": [float(v) for v in p_em],
                "vel_enu_mps": [float(v) for v in v_em],
                "visible_sites": sorted(allowed),
                "waveform_meta": dict(em_meta),
                "per_site": per_site_t,
            })
            continue

        # Backward-compatible LBandInterfererSpec branch
        f_em = float(em.fc_hz)
        if abs(f_em - f_lo) > 0.49 * fs:
            continue
        p_em = np.asarray(em.pos_enu_m, dtype=np.float64) + np.asarray(em.vel_enu_mps, dtype=np.float64) * t_ep
        v_em = np.asarray(em.vel_enu_mps, dtype=np.float64)
        allowed = (
            set(visible_sites_by_emitter[em.emitter_id])
            if (visible_sites_by_emitter is not None and em.emitter_id in visible_sites_by_emitter)
            else {m.site_id for m in mast_specs}
        )
        barrage_grid = (
            _build_shared_barrage_waveform(fs, t_dur_s, em.bw_hz, 0.0005, rng)
            if str(em.kind).lower().strip() == "jammer_barrage"
            else None
        )
        per_site_t = {}
        for ms in mast_specs:
            sid = ms.site_id
            if sid not in allowed:
                continue
            p0 = np.asarray(ms.pos_enu_m, dtype=np.float64)
            b_vec = np.asarray(ms.baseline_enu_m, dtype=np.float64)
            p1 = p0 + b_vec
            d0 = p_em - p0
            d1 = p_em - p1
            r0 = max(10.0, float(np.linalg.norm(d0)))
            r1 = max(10.0, float(np.linalg.norm(d1)))
            u0 = d0 / r0
            tau0 = r0 / C_LIGHT_MPS
            tau1 = r1 / C_LIGHT_MPS + float(ms.cable_delay_diff_s)
            amp = (10.0 ** (float(em.ref_snr_db_at_1km) / 20.0)) * ((1000.0 / r0) ** (0.5 * float(em.path_loss_exp)))
            fd_t = -(f_em / C_LIGHT_MPS) * float(np.dot(u0, v_em))
            eps_r = eps_map[sid]
            b_frac = b_frac_map[sid]
            rf_ph = rf_ph_map[sid]
            fd_bb = (f_em - f_lo) + fd_t - eps_r * f_em
            t_local = t_local_nom / (1.0 + eps_r)
            lna_disp = _eval_lna_phase_dispersion_rad(ms, f_em)
            g1_lin = 10.0 ** (float(ms.ch1_gain_mismatch_db) / 20.0)

            w0 = _eval_lband_emitter_envelope(em, -b_frac + t_local - tau0, barrage_grid=barrage_grid)
            w1 = _eval_lband_emitter_envelope(em, -b_frac + t_local - tau1, barrage_grid=barrage_grid)
            ph0 = -2.0 * math.pi * f_em * (tau0 + b_frac) + rf_ph
            ph1 = -2.0 * math.pi * f_em * (tau1 + b_frac) + float(ms.analog_phase_diff_rad) + lna_disp + rf_ph
            site_ch0[sid] = site_ch0[sid] + amp * w0 * np.exp(1j * (ph0 + 2.0 * math.pi * fd_bb * t_local_nom))
            site_ch1[sid] = site_ch1[sid] + (amp * g1_lin) * w1 * np.exp(1j * (ph1 + 2.0 * math.pi * fd_bb * t_local_nom))
            true_geom_phi = (2.0 * math.pi * f_em / C_LIGHT_MPS) * float(np.dot(u0, b_vec))
            per_site_t[sid] = {
                "true_toa_s": float(tau0),
                "true_fdoa_doppler_hz": float(fd_t),
                "true_geom_phase_rad": float(true_geom_phi),
                "true_snr_db": float(20.0 * math.log10(max(amp, 1e-12))),
                "n_paths": 1,
                "is_los": True,
                "echoes": [],
            }
        truth_rows.append({
            "emitter_id": em.emitter_id,
            "kind": em.kind,
            "fc_hz": f_em,
            "bw_hz": float(em.bw_hz),
            "pos_enu_m": [float(v) for v in p_em],
            "vel_enu_mps": [float(v) for v in v_em],
            "visible_sites": sorted(allowed),
            "per_site": per_site_t,
        })

    return DualAntennaSearchCapture(
        fc_search_hz=f_lo,
        sample_rate_hz=fs,
        epoch_time_s=t_ep,
        holdover_dt_s=dt_h,
        site_iq_ch0={k: v.astype(np.complex64) for k, v in site_ch0.items()},
        site_iq_ch1={k: v.astype(np.complex64) for k, v in site_ch1.items()},
        local_sample_offsets=local_offsets,
        true_clock_offsets_s=true_clk,
        true_freq_offsets_ppm=true_ppm,
        emitter_truth=tuple(truth_rows),
        mast_specs=tuple(mast_specs),
    )
