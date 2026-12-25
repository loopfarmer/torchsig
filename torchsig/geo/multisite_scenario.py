"""Multi-site raytraced TDOA/FDOA scenario generator with exact ground-truth ledger."""

# ruff: noqa: PLR2004 - waveform defaults and numerical guards are explained where they are used
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import signal as sp_signal

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, PathTable, SceneManifest
from torchsig.geo.channels.geometric_rt import INTERACTION_LOS, resolve_rt_provider
from torchsig.geo.channels.renderer import ChannelRenderer
from torchsig.geo.utils.coordinate_system import ecef_to_lla, enu_to_ecef, lla_to_ecef
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import dbm_to_watts, thermal_noise_power_watts

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "DualChannelCVTTResult",
    "LocalOscillatorSpec",
    "MultiSiteGroundTruth",
    "MultiSiteScenarioConfig",
    "MultiSiteScenarioResult",
    "SiteClockSpec",
    "TargetEmitterSpec",
    "generate_adsb_1090es_packet",
    "generate_gnss_e5_altboc_template",
    "generate_gnss_l5_template",
    "modes_crc24",
    "render_channel_sounding_dataset",
    "render_dual_channel_cvtt_scenario",
    "render_multisite_tdoa_scenario",
]

# Rendered beyond the capture to feed the latencies of the channel (31 samples) and clock (at most 63) filters
_PIPELINE_MARGIN_SAMPLES = 128

WaveformKind = Literal[
    "ofdm",
    "chirp_css",
    "lfm_chirp",
    "dsss",
    "sc_bpsk",
    "sc_qpsk",
    "sc_16qam",
    "nb_beacon",
    "fsk_beacon",
    "jammer_cw",
    "jammer_wideband",
    "jammer_ofdm",
    "drone_ocusync_ofdm",
    "drone_elrs_lora_css",
    "drone_fhss_gfsk",
    "drone_fpv_analog_fm",
    "adsb_1090es",
    "gnss_l5",
    "gnss_e5_altboc",
    "torchsig_class",
    "captured_iq",
]


@dataclass(frozen=True)
class SiteClockSpec:
    """Per-site clock sync, LO offset/drift, and front-end hardware parameters.

    ``adc_clip_bits > 0`` overrides ``adc_bits``. ``inter_channel_drift_ps_per_s`` only has meaning between
    two channels, so a non-zero value is rejected here: use :func:`render_dual_channel_cvtt_scenario`.
    """

    clock_offset_s: float = 0.0
    clock_drift_ppb: float = 0.0
    cfo_hz: float = 0.0
    cfo_drift_hz_per_s: float = 0.0
    couple_clock_to_lo: bool = True
    noise_figure_db: float = 5.0
    lna_gain_db: float = 20.0
    lna_p1db_dbm: float = -15.0
    adc_full_scale_dbm: float = 0.0
    adc_bits: int = 12
    agc_enabled: bool = True
    allan_dev_1s: float = 0.0  # Allan deviation at 1 s of random-walk FM
    phase_noise_rad_rms: float = 0.0
    inter_channel_drift_ps_per_s: float = 0.0
    adc_clip_bits: int = 0
    limiter_config: Any = None
    oob_bursts: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        """Reject settings that this single-channel spec cannot honour."""
        if self.inter_channel_drift_ps_per_s != 0.0:
            raise ValueError("SiteClockSpec has one channel; set inter_channel_drift_ps_per_s on LocalOscillatorSpec instead")


@dataclass(frozen=True)
class TargetEmitterSpec:
    """Declarative target or interferer emitter for multi-site TDOA/FDOA scenarios."""

    emitter_id: str
    waveform_kind: WaveformKind
    position_enu_m: tuple[float, float, float]
    velocity_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_freq_hz: float | None = None
    bandwidth_hz: float = 500_000.0
    tx_power_dbm: float = 20.0
    burst_windows_s: tuple[tuple[float, float], ...] | None = None
    is_target: bool = True
    polarization: str = "H"
    waveform_params: dict[str, Any] = field(default_factory=dict)
    tx_hw_impairments: dict[str, float] | None = None


@dataclass(frozen=True)
class MultiSiteScenarioConfig:
    """Top-level configuration for a deterministic multi-site raytraced scenario."""

    scene: SceneManifest
    rx_poses: tuple[EndpointPose, ...]
    emitters: tuple[TargetEmitterSpec, ...]
    carrier_hz: float = 915e6
    sample_rate_hz: float = 2_000_000.0
    duration_s: float = 0.02
    t0_utc_ns: int = 1_760_000_000_000_000_000
    site_clocks: tuple[SiteClockSpec, ...] | None = None
    rt_backend: str = "geometric"
    max_rt_depth: int = 1
    include_diffraction: bool = True
    include_transmission: bool = False
    earth_curvature_k: float | None = None
    num_moving_keyframes: int = 7
    seed: int = 0


@dataclass(frozen=True)
class MultiSiteGroundTruth:
    """Exact geometric, propagation, SINR, clock, and TDOA/FDOA ground truth."""

    origin_lla: tuple[float, float, float]
    rx_ids: tuple[str, ...]
    rx_positions_enu_m: np.ndarray  # (N_rx, 3)
    rx_positions_lla: tuple[tuple[float, float, float], ...]
    rx_velocities_enu_mps: np.ndarray  # (N_rx, 3)
    target_id: str
    target_pos_enu_m: np.ndarray  # (3,) at t=0
    target_vel_enu_mps: np.ndarray  # (3,)
    target_center_freq_hz: float
    target_bandwidth_hz: float
    target_tx_bits: np.ndarray | None
    burst_windows_s: tuple[tuple[float, float], ...]
    path_table_t0: PathTable
    is_los: tuple[bool, ...]
    true_los_delay_s: np.ndarray  # (N_rx,)
    strongest_path_delay_s: np.ndarray  # (N_rx,)
    nlos_excess_delay_s: np.ndarray  # (N_rx,)
    rms_delay_spread_s: np.ndarray  # (N_rx,)
    per_site_snr_db: np.ndarray  # (N_rx,)
    per_site_sinr_db: np.ndarray  # (N_rx,)
    per_site_interference_power_w: np.ndarray  # (N_rx,)
    per_site_clipped_fraction: np.ndarray  # (N_rx,)
    true_clock_offsets_s: np.ndarray  # (N_rx,)
    true_clock_drift_ppb: np.ndarray  # (N_rx,)
    true_cfo_hz: np.ndarray  # (N_rx,)
    true_tdoa_los_matrix_s: np.ndarray  # (N_rx, N_rx) [i, j] = tau_i - tau_j
    true_tdoa_clock_impaired_matrix_s: np.ndarray  # (N_rx, N_rx)
    true_fdoa_matrix_hz: np.ndarray  # (N_rx, N_rx) [i, j] = f_i - f_j
    gdop_2d: float
    target_metadata: dict[str, Any] = field(default_factory=dict)
    per_site_rx_power_dbm: np.ndarray | None = None
    per_site_path_loss_db: np.ndarray | None = None
    per_site_agc_gain_db: np.ndarray | None = None
    per_site_lna_gain_db: np.ndarray | None = None
    per_site_adc_full_scale_dbm: np.ndarray | None = None
    per_site_true_echoes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass(frozen=True)
class LocalOscillatorSpec:
    """Shared free-running local oscillator & ADC front-end spec for dual-channel CVTT nodes."""

    boot_clock_offset_s: float = 0.0
    freq_offset_ppm: float = 0.0
    drift_rate_ppb_per_s: float = 0.0
    inter_channel_delay_s: float = 0.0
    noise_figure_db: float = 5.0
    lna_gain_db: float = 20.0
    lna_p1db_dbm: float = -15.0
    adc_full_scale_dbm: float = 0.0
    adc_bits: int = 12
    agc_enabled: bool = True
    allan_dev_1s: float = 0.0  # Allan deviation at 1 s of random-walk FM
    phase_noise_rad_rms: float = 0.0
    inter_channel_drift_ps_per_s: float = 0.0
    adc_clip_bits: int = 0
    limiter_config: Any = None
    oob_bursts: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        """Reject bit depths that neither channel's quantizer supports."""
        if self.adc_clip_bits != 0 and self.adc_clip_bits < 2:
            raise ValueError("adc_clip_bits must be 0 (off) or >= 2")


@dataclass(frozen=True)
class DualChannelCVTTResult:
    """Paired Channel-A (surveillance) + Channel-B (GNSS L5/E5 AltBOC) free-running capture bundle."""

    surv_result: MultiSiteScenarioResult
    gnss_capture: Any  # GNSSChannelBCapture
    lo_specs: dict[str, LocalOscillatorSpec]
    ch_a_local_sample_offsets: dict[str, int]
    ch_a_true_clock_offsets_s: dict[str, float]
    ch_a_true_lo_offset_hz: dict[str, float]
    ch_b_true_lo_offset_hz: dict[str, float]


@dataclass(frozen=True)
class MultiSiteScenarioResult:
    """Rendered multi-site synchronized IQ capture bundle with ground truth."""

    site_iq: dict[str, np.ndarray]  # rx_id -> complex64 (N,)
    sample_rate_hz: float
    center_freq_hz: float
    t0_utc_ns: int
    duration_s: float
    ground_truth: MultiSiteGroundTruth
    path_tables: tuple[PathTable, ...]
    clean_target_stems: dict[str, np.ndarray] = field(default_factory=dict)


def _rrc_taps(sps: float, beta: float = 0.35, span_syms: int = 8) -> np.ndarray:
    n_taps = max(5, round(span_syms * sps) | 1)
    t = (np.arange(n_taps, dtype=np.float64) - 0.5 * (n_taps - 1)) / float(sps)
    h = np.zeros_like(t)
    for i, tv in enumerate(t):
        if abs(tv) < 1e-12:
            h[i] = 1.0 - beta + 4.0 * beta / math.pi
        elif beta > 0.0 and abs(abs(4.0 * beta * tv) - 1.0) < 1e-9:
            h[i] = (beta / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
            )
        else:
            num = math.sin(math.pi * tv * (1.0 - beta)) + 4.0 * beta * tv * math.cos(math.pi * tv * (1.0 + beta))
            den = math.pi * tv * (1.0 - (4.0 * beta * tv) ** 2)
            h[i] = num / den
    norm = float(np.sqrt(np.sum(h * h)))
    return h / max(norm, 1e-12)


def modes_crc24(bits88: np.ndarray) -> np.ndarray:
    """Compute exact ICAO Annex 10 Mode-S 24-bit CRC parity (generator 0xFFF409)."""
    poly = 0xFFF409
    reg = 0
    for b in bits88:
        reg = ((reg << 1) | int(b)) & 0x1FFFFFF
        if reg & 0x1000000:
            reg ^= poly | 0x1000000
    for _ in range(24):
        reg <<= 1
        if reg & 0x1000000:
            reg ^= poly | 0x1000000
    return np.array([(reg >> (23 - k)) & 1 for k in range(24)], dtype=np.uint8)


_TX_HW_KEYS = frozenset({
    "filt_skew", "pa_sat_gain", "ampm_rad", "iq_gain_imb", "iq_quad_rad", "dc_re", "dc_im", "pn_std_rad", "ramp_rise", "ramp_fall",
})


def _check_tx_hw_keys(hw: dict[str, float]) -> None:
    """Reject misspelt or unsupported impairment names instead of silently ignoring them."""
    unknown = sorted(set(hw) - _TX_HW_KEYS)
    if unknown:
        raise ValueError(f"Unknown tx_hw_impairments {unknown}; supported: {sorted(_TX_HW_KEYS)}")


def _apply_tx_hw_per_burst(
    wav: np.ndarray,
    hw: dict[str, float],
    rng: np.random.Generator,
    windows: Sequence[tuple[int, int]],
    *,
    bw_frac: float,
) -> np.ndarray:
    """Impair each on-air sample window ``[a, b)`` at constant power; ramps apply only to real burst edges.

    A window touching the array boundary is a transmission already (or still) in progress, so it gets no ramp there.
    """
    out = np.zeros(wav.size, dtype=np.complex128)
    for a, b in windows:
        seg = np.asarray(wav[a:b], dtype=np.complex128)
        rms = float(np.sqrt(np.mean(np.abs(seg) ** 2))) if seg.size else 0.0
        if rms <= 0.0:
            continue
        hw_seg = dict(hw)
        if a <= 0:
            hw_seg["ramp_rise"] = 0
        if b >= wav.size:
            hw_seg["ramp_fall"] = 0
        out[a:b] = apply_tx_hw_impairments(seg, hw_seg, rng, bw_frac=bw_frac) * rms
    return out


def apply_tx_hw_impairments(
    iq: np.ndarray,
    hw: dict[str, float],
    rng: np.random.Generator,
    *,
    bw_frac: float = 1.0,
) -> np.ndarray:
    """Apply fixed per-transmitter RF-DNA hardware impairments while preserving unit RMS."""
    _check_tx_hw_keys(hw or {})
    z = np.asarray(iq, dtype=np.complex128).ravel()
    n = z.size
    if n == 0 or not hw:
        return z
    rms0 = max(float(np.sqrt(np.mean(np.abs(z) ** 2))), 1e-12)
    z = z / rms0

    # 1. Mild spectral asymmetry filter (scaled to signal occupied band fraction)
    filt_skew = float(hw.get("filt_skew", 0.0))
    if abs(filt_skew) > 1e-9:
        f = np.fft.fftfreq(n)
        f_norm = f / max(0.5 * float(bw_frac), 0.05)
        z = np.fft.ifft(np.fft.fft(z) * np.exp(filt_skew * np.tanh(f_norm * 2.5)))
        z /= max(float(np.sqrt(np.mean(np.abs(z) ** 2))), 1e-12)

    # 2. PA soft AM-AM compression + AM-PM phase warp
    pa_sat = float(hw.get("pa_sat_gain", 0.0))
    ampm = float(hw.get("ampm_rad", 0.0))
    if abs(pa_sat) > 1e-9 or abs(ampm) > 1e-9:
        mag = np.abs(z)
        sat_mag = mag / (1.0 + max(0.0, pa_sat) * (mag ** 2) * 0.28)
        ph_warp = ampm * (mag ** 2) / (1.0 + mag ** 2)
        z = sat_mag * np.exp(1j * (np.angle(z) + ph_warp))

    # 3. I/Q gain imbalance, quadrature skew, DC leakage
    g_imb = float(hw.get("iq_gain_imb", 0.0))
    q_rad = float(hw.get("iq_quad_rad", 0.0))
    dc_re = float(hw.get("dc_re", 0.0))
    dc_im = float(hw.get("dc_im", 0.0))
    if any(abs(v) > 1e-12 for v in (g_imb, q_rad, dc_re, dc_im)):
        iv = z.real * (1.0 + g_imb)
        qv = z.imag * (1.0 - g_imb)
        qv_s = qv * math.cos(q_rad) + iv * math.sin(q_rad)
        z = (iv + dc_re) + 1j * (qv_s + dc_im)

    # 4. Oscillator phase noise random walk
    pn_std = float(hw.get("pn_std_rad", 0.0))
    if pn_std > 0.0:
        pn = np.cumsum(rng.standard_normal(n) * pn_std)
        z = z * np.exp(1j * pn)

    # 5. Envelope turn-on / turn-off ramp asymmetry
    r_up = int(hw.get("ramp_rise", 0))
    r_dn = int(hw.get("ramp_fall", 0))
    if r_up > 1 or r_dn > 1:
        env = np.ones(n, dtype=np.float64)
        ru = min(max(r_up, 0), n // 5)
        rd = min(max(r_dn, 0), n // 5)
        if ru > 1:
            env[:ru] = np.linspace(0.08, 1.0, ru) ** 1.6
        if rd > 1:
            env[-rd:] = np.linspace(1.0, 0.08, rd) ** 1.6
        z = z * env

    rms_out = max(float(np.sqrt(np.mean(np.abs(z) ** 2))), 1e-12)
    return z / rms_out


def _adsb_cpr_nl(lat_deg: float) -> int:
    """Exact RTCA DO-260B / ICAO Annex 10 CPR longitude zone count NL(lat)."""
    alat = abs(float(lat_deg))
    if alat == 0.0:
        return 59
    if alat > 87.0:
        return 1
    if alat == 87.0:
        return 2
    nz = 15.0
    a = 1.0 - math.cos(math.pi / (2.0 * nz))
    b = math.cos(math.radians(alat)) ** 2
    ratio = 1.0 - a / max(b, 1e-12)
    if ratio <= -1.0:
        return 1
    if ratio >= 1.0:
        return 59
    return max(1, math.floor(2.0 * math.pi / math.acos(ratio)))


def encode_adsb_cpr_me_bits(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    *,
    cpr_odd: int = 0,
    tc: int = 11,
) -> list[int]:
    """Encode 56-bit DF17 airborne position ME field (RTCA DO-260B, Q=1 25-ft alt, 17-bit CPR)."""
    odd = int(cpr_odd) & 1
    alt_ft = float(alt_m) / 0.3048
    n_alt = max(0, min(2047, round((alt_ft + 1000.0) / 25.0)))
    alt_hi = (n_alt >> 4) & 0x7F
    alt_lo = n_alt & 0x0F
    alt_12 = [(alt_hi >> (6 - k)) & 1 for k in range(7)] + [1] + [(alt_lo >> (3 - k)) & 1 for k in range(4)]

    dlat = 360.0 / (60.0 - float(odd))
    yz = math.floor(131072.0 * (((float(lat_deg) % dlat) + dlat) % dlat) / dlat + 0.5) & 0x1FFFF

    # The receiver takes the zone count at the latitude it decodes, so the encoder must do the same
    nl = _adsb_cpr_nl(dlat * (math.floor(float(lat_deg) / dlat) + math.floor(131072.0 * ((float(lat_deg) % dlat) / dlat) + 0.5) / 131072.0))
    ni = max(nl - odd, 1)
    dlon = 360.0 / float(ni)
    xz = math.floor(131072.0 * (((float(lon_deg) % dlon) + dlon) % dlon) / dlon + 0.5) & 0x1FFFF

    tc_b = [(int(tc) >> (4 - k)) & 1 for k in range(5)]
    ss_b = [0, 0]
    saf_b = [0]
    t_b = [0]
    f_b = [odd]
    lat_b = [(yz >> (16 - k)) & 1 for k in range(17)]
    lon_b = [(xz >> (16 - k)) & 1 for k in range(17)]
    return tc_b + ss_b + saf_b + alt_12 + t_b + f_b + lat_b + lon_b


def generate_adsb_1090es_packet(
    fs_hz: float,
    *,
    icao: int = 0xAB1234,
    df: int = 17,
    tc: int = 11,
    ca: int = 5,
    payload_seed: int = 0,
    lat_deg: float | None = None,
    lon_deg: float | None = None,
    alt_m: float | None = None,
    cpr_odd: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an exact 120 us Mode-S Extended Squitter PPM baseband packet + 112 tx_bits."""
    df_b = [(int(df) >> (4 - k)) & 1 for k in range(5)]
    ca_b = [(int(ca) >> (2 - k)) & 1 for k in range(3)]
    ic_b = [(int(icao) >> (23 - k)) & 1 for k in range(24)]
    if lat_deg is not None and lon_deg is not None:
        me_b = encode_adsb_cpr_me_bits(
            float(lat_deg),
            float(lon_deg),
            float(0.0 if alt_m is None else alt_m),
            cpr_odd=int(cpr_odd),
            tc=int(tc),
        )
    else:
        rng = np.random.default_rng(int(payload_seed) & 0xFFFFFFFF)
        tc_b = [(int(tc) >> (4 - k)) & 1 for k in range(5)]
        rest = rng.integers(0, 2, size=51, dtype=np.uint8).tolist()
        me_b = tc_b + rest
    bits88 = np.array(df_b + ca_b + ic_b + me_b, dtype=np.uint8)
    bits112 = np.concatenate([bits88, modes_crc24(bits88)])

    n_pkt = max(240, round(120e-6 * float(fs_hz)))
    pkt = np.zeros(n_pkt, dtype=np.complex128)
    half_n = max(1, round(0.5e-6 * float(fs_hz)))
    for us in (0.0, 1.0, 3.5, 4.5):
        s0 = round(us * 1e-6 * float(fs_hz))
        pkt[s0 : min(n_pkt, s0 + half_n)] = 1.0 + 0.0j
    for k, bit in enumerate(bits112):
        s0 = round((8.0 + float(k)) * 1e-6 * float(fs_hz))
        if int(bit) == 1:
            pkt[s0 : min(n_pkt, s0 + half_n)] = 1.0 + 0.0j
        else:
            s1 = round((8.5 + float(k)) * 1e-6 * float(fs_hz))
            pkt[s1 : min(n_pkt, s1 + half_n)] = 1.0 + 0.0j
    return pkt, bits112


def generate_gnss_l5_template(
    n_samples: int,
    fs_hz: float,
    *,
    prn_id: int = 1,
    chip_rate_hz: float | None = None,
) -> tuple[np.ndarray, float]:
    """Generate GPS L5 I5+jQ5 BPSK(10) primary codes (default 10.23 Mcps if Nyquist allows), without secondary codes.

    The codes come from :func:`torchsig.geo.gnss_constellation.generate_gnss_l5_waveform`: Gold-type sequences with the
    correlation properties of L5, not the code phases that IS-GPS-705 assigns to each satellite.
    """
    from torchsig.geo.gnss_constellation import generate_gnss_l5_waveform  # noqa: PLC0415 - that module imports this one

    fs = float(fs_hz)
    rc = float(chip_rate_hz) if chip_rate_hz is not None else (10.23e6 if fs >= 22.0e6 else 0.42 * fs)
    return generate_gnss_l5_waveform(n_samples, fs, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=False)


def generate_gnss_e5_altboc_template(
    n_samples: int,
    fs_hz: float,
    *,
    prn_id: int = 1,
    chip_rate_hz: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Generate constant-envelope Galileo E5 AltBOC(15, 10) dual-sideband template.

    True E5 parameters: ``f_chip = 10.23 Mcps``, ``f_sub = 15.345 MHz`` (exact 1.5x ratio),
    automatically used whenever ``fs_hz >= 61.44 MS/s`` (scaled proportionally if lower).
    The primary codes and the constant-envelope subcarrier come from
    :func:`torchsig.geo.gnss_constellation.generate_gnss_e5_altboc_waveform`, without secondary codes.
    """
    from torchsig.geo.gnss_constellation import generate_gnss_e5_altboc_waveform  # noqa: PLC0415 - that module imports this one

    fs = float(fs_hz)
    rc = float(chip_rate_hz) if chip_rate_hz is not None else (10.23e6 if fs >= 60.0e6 else 0.20 * fs)
    return generate_gnss_e5_altboc_waveform(n_samples, fs, prn_id=prn_id, chip_rate_hz=rc, include_secondary_code=False)


def _generate_waveform(
    spec: TargetEmitterSpec,
    n_samples: int,
    fs_hz: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Generate unit-RMS baseband waveform (before tx_power scaling) + optional bits + metadata."""
    kind = str(spec.waveform_kind).lower().strip()
    p = spec.waveform_params
    bw = max(1e3, min(0.9 * fs_hz, float(spec.bandwidth_hz)))
    tx_bits: np.ndarray | None = None
    extra_meta: dict[str, Any] = {"waveform_kind": kind}

    if kind in ("ofdm", "jammer_ofdm"):
        nfft = int(p.get("nfft", 256))
        cp_len = int(p.get("cp_len", nfft // 4))
        sym_len = nfft + cp_len
        n_active = max(8, min(nfft - 4, round(nfft * bw / fs_hz)))
        half_a = n_active // 2
        order = int(p.get("mod_order", 4))
        n_syms = max(1, math.ceil(n_samples / sym_len))
        out = np.zeros(n_syms * sym_len, dtype=np.complex128)
        for s_i in range(n_syms):
            grid = np.zeros(nfft, dtype=np.complex128)
            if order == 16:
                re = rng.choice([-3.0, -1.0, 1.0, 3.0], size=2 * half_a)
                im = rng.choice([-3.0, -1.0, 1.0, 3.0], size=2 * half_a)
                syms = (re + 1j * im) / math.sqrt(10.0)
            else:
                re = rng.choice([-1.0, 1.0], size=2 * half_a)
                im = rng.choice([-1.0, 1.0], size=2 * half_a)
                syms = (re + 1j * im) / math.sqrt(2.0)
            grid[1 : 1 + half_a] = syms[:half_a]
            grid[nfft - half_a :] = syms[half_a:]
            td = np.fft.ifft(grid) * math.sqrt(float(nfft))
            sym = np.concatenate([td[-cp_len:], td]) if cp_len > 0 else td
            out[s_i * sym_len : (s_i + 1) * sym_len] = sym
        wav = out[:n_samples]

    elif kind in ("chirp_css", "lfm_chirp"):
        t_sym = float(p.get("symbol_duration_s", max(256.0 / fs_hz, 0.0005)))
        sym_n = max(32, round(t_sym * fs_hz))
        n_syms = max(1, math.ceil(n_samples / sym_n))
        slope_sign = -1.0 if bool(p.get("downchirp", False)) else 1.0
        t_loc = np.arange(sym_n, dtype=np.float64) / fs_hz
        if kind == "lfm_chirp":
            duty = float(p.get("duty", 0.7))
            pulse_n = max(16, round(duty * sym_n))
            tp = np.arange(pulse_n, dtype=np.float64) / fs_hz
            mu_p = slope_sign * bw / max(pulse_n / fs_hz, 1e-9)
            pulse = np.exp(1j * 2.0 * math.pi * (-0.5 * slope_sign * bw * tp + 0.5 * mu_p * tp * tp))
            win = np.hanning(pulse_n)
            pulse *= np.maximum(win, 0.15)
            out = np.zeros(n_syms * sym_n, dtype=np.complex128)
            for s_i in range(n_syms):
                out[s_i * sym_n : s_i * sym_n + pulse_n] = pulse
            wav = out[:n_samples]
        else:
            m_ary = max(4, int(p.get("m_ary", 64)))
            out = np.zeros(n_syms * sym_n, dtype=np.complex128)
            for s_i in range(n_syms):
                code = int(rng.integers(0, m_ary))
                f_shift = (code / float(m_ary)) * bw
                inst_f = (-0.5 * bw + ((f_shift + bw * t_loc / (sym_n / fs_hz)) % bw)) * slope_sign
                ph = 2.0 * math.pi * np.cumsum(inst_f) / fs_hz
                out[s_i * sym_n : (s_i + 1) * sym_n] = np.exp(1j * ph)
            wav = out[:n_samples]

    elif kind == "dsss":
        sps_chip = max(2, int(p.get("sps_chip", max(2, round(fs_hz / max(bw, 1e3))))))
        code_len = int(p.get("code_length", 63))
        pn = rng.choice([-1.0, 1.0], size=code_len)
        n_syms = max(1, math.ceil(n_samples / (code_len * sps_chip)) + 2)
        bits = rng.integers(0, 2, size=n_syms, dtype=np.uint8)
        tx_bits = bits
        syms = 2.0 * bits.astype(np.float64) - 1.0
        chips = np.repeat(syms, code_len) * np.tile(pn, n_syms)
        up = np.zeros(chips.size * sps_chip, dtype=np.complex128)
        up[::sps_chip] = chips
        ker = _rrc_taps(float(sps_chip), float(p.get("rrc_beta", 0.35)), span_syms=6)
        wav = np.convolve(up, ker, mode="same")[:n_samples]

    elif kind in ("sc_bpsk", "sc_qpsk", "sc_16qam"):
        sps = max(2, int(p.get("sps", max(2, round(fs_hz / max(bw, 1e3))))))
        n_syms = max(8, math.ceil(n_samples / sps) + 4)
        if kind == "sc_bpsk":
            bits = rng.integers(0, 2, size=n_syms, dtype=np.uint8)
            syms = (2.0 * bits.astype(np.float64) - 1.0).astype(np.complex128)
        elif kind == "sc_qpsk":
            bits = rng.integers(0, 2, size=2 * n_syms, dtype=np.uint8)
            b0 = 2.0 * bits[0::2].astype(np.float64) - 1.0
            b1 = 2.0 * bits[1::2].astype(np.float64) - 1.0
            syms = (b0 + 1j * b1) / math.sqrt(2.0)
        else:
            bits = rng.integers(0, 2, size=4 * n_syms, dtype=np.uint8)
            b_m = bits.reshape(n_syms, 4)
            re_l = (2 * b_m[:, 0] - 1) * (3 - 2 * b_m[:, 1])
            im_l = (2 * b_m[:, 2] - 1) * (3 - 2 * b_m[:, 3])
            syms = (re_l + 1j * im_l).astype(np.complex128) / math.sqrt(10.0)
        tx_bits = bits
        up = np.zeros(n_syms * sps, dtype=np.complex128)
        up[::sps] = syms
        ker = _rrc_taps(float(sps), float(p.get("rrc_beta", 0.35)), span_syms=8)
        wav = np.convolve(up, ker, mode="same")[:n_samples]

    elif kind in ("nb_beacon", "fsk_beacon"):
        t = np.arange(n_samples, dtype=np.float64) / fs_hz
        if kind == "nb_beacon":
            dev_hz = float(p.get("tone_offset_hz", 0.0))
            wav = np.exp(1j * 2.0 * math.pi * dev_hz * t)
        else:
            baud = float(p.get("baud_hz", max(100.0, 0.25 * bw)))
            sps_f = max(4, round(fs_hz / baud))
            n_s = max(1, math.ceil(n_samples / sps_f))
            syms = rng.choice([-1.0, 1.0], size=n_s)
            freq_v = np.repeat(syms, sps_f)[:n_samples] * (0.35 * bw)
            wav = np.exp(1j * 2.0 * math.pi * np.cumsum(freq_v) / fs_hz)

    elif kind == "jammer_cw":
        f_off = float(p.get("tone_offset_hz", 0.0))
        t = np.arange(n_samples, dtype=np.float64) / fs_hz
        wav = np.exp(1j * 2.0 * math.pi * f_off * t)

    elif kind == "jammer_wideband":
        raw = rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
        spec_w = np.fft.fft(raw)
        freqs = np.fft.fftfreq(n_samples, d=1.0 / fs_hz)
        mask = np.abs(freqs) <= 0.5 * bw
        wav = np.fft.ifft(spec_w * mask)

    elif kind == "drone_ocusync_ofdm":
        # Hybrid wideband OFDM video downlink + periodic Zadoff-Chu C2 sync bursts
        nfft = int(p.get("nfft", 256))
        cp_len = int(p.get("cp_len", nfft // 4))
        sym_len = nfft + cp_len
        n_active = max(12, min(nfft - 4, round(nfft * bw / fs_hz)))
        half_a = n_active // 2
        n_syms = max(1, math.ceil(n_samples / sym_len))
        out = np.zeros(n_syms * sym_len, dtype=np.complex128)
        # ZC-25 root sync symbol every 8 OFDM symbols
        zc_n = np.arange(nfft, dtype=np.float64)
        zc_td = np.exp(-1j * math.pi * 25.0 * zc_n * (zc_n + 1.0) / float(nfft))
        for s_i in range(n_syms):
            if s_i % 8 == 0:
                td = zc_td
            else:
                grid = np.zeros(nfft, dtype=np.complex128)
                syms = (rng.choice([-1.0, 1.0], 2 * half_a) + 1j * rng.choice([-1.0, 1.0], 2 * half_a)) / math.sqrt(2.0)
                grid[1 : 1 + half_a] = syms[:half_a]
                grid[nfft - half_a :] = syms[half_a:]
                td = np.fft.ifft(grid) * math.sqrt(float(nfft))
            out[s_i * sym_len : (s_i + 1) * sym_len] = np.concatenate([td[-cp_len:], td])
        wav = out[:n_samples]
        extra_meta.update({"nfft": nfft, "cp_len": cp_len, "sync_kind": "zadoff_chu_25"})

    elif kind == "drone_elrs_lora_css":
        # Realistic LoRa/ELRS packet: upchirp preamble + 2 sync + 2.25 downchirp SFD + M-ary CSS data
        sf = int(p.get("sf", 8))
        m_ary = 1 << sf
        bw_l = min(bw, 0.45 * fs_hz)
        t_sym = float(p.get("symbol_duration_s", max(float(m_ary) / max(bw_l, 1e3), 256.0 / fs_hz)))
        sym_n = max(64, round(t_sym * fs_hz))
        t_l = np.arange(sym_n, dtype=np.float64) / fs_hz
        up = np.exp(1j * 2.0 * math.pi * (-0.5 * bw_l * t_l + 0.5 * (bw_l / max(sym_n / fs_hz, 1e-9)) * t_l * t_l))
        dn = np.conj(up)
        n_pre = int(p.get("n_preamble", 4))
        sfd_len = round(2.25 * sym_n)
        sfd_rep = np.tile(dn, 3)[:sfd_len]
        chunks = [up] * n_pre + [sfd_rep]
        cur = sum(c.size for c in chunks)
        while cur < n_samples:
            code = int(rng.integers(0, m_ary))
            f_sh = (code / float(m_ary)) * bw_l
            inst_f = -0.5 * bw_l + ((f_sh + bw_l * t_l / max(sym_n / fs_hz, 1e-9)) % bw_l)
            chunks.append(np.exp(1j * 2.0 * math.pi * np.cumsum(inst_f) / fs_hz))
            cur += sym_n
        wav = np.concatenate(chunks)[:n_samples]
        extra_meta.update({"sf": sf, "bw_hz": bw_l, "symbol_duration_s": sym_n / fs_hz, "sfd_sample_start": n_pre * sym_n})

    elif kind == "drone_fhss_gfsk":
        # MAVLink / FrSky / Spektrum class FHSS GFSK across K distinct frequency channels
        n_hops = max(3, int(p.get("n_hops", 6)))
        hop_span_hz = min(0.75 * fs_hz, float(p.get("hop_span_hz", 0.55 * fs_hz)))
        hop_bw_hz = min(0.22 * fs_hz, max(80_000.0, float(p.get("hop_bw_hz", bw))))
        hop_n = max(128, n_samples // n_hops)
        # Choose well-separated hop frequencies in [-0.5*span, +0.5*span]
        freqs_cand = np.linspace(-0.45 * hop_span_hz, 0.45 * hop_span_hz, max(n_hops, 8))
        rng.shuffle(freqs_cand)
        hop_freqs = freqs_cand[:n_hops]
        out = np.zeros(n_samples, dtype=np.complex128)
        schedule: list[dict[str, float]] = []
        sps_h = max(4, round(fs_hz / max(hop_bw_hz * 0.6, 1e3)))
        g_t = np.linspace(-2.0, 2.0, max(5, 2 * sps_h + 1))
        g_ker = np.exp(-0.5 * (g_t * 1.8) ** 2)
        g_ker /= max(1e-12, float(np.sum(g_ker)))
        for h_i in range(n_hops):
            s0 = h_i * hop_n
            s1 = min(n_samples, s0 + int(0.80 * hop_n))  # 80% dwell + 20% retune guard
            if s1 <= s0:
                break
            dur_n = s1 - s0
            n_sym_h = max(1, math.ceil(dur_n / sps_h))
            raw_b = np.repeat(rng.choice([-1.0, 1.0], size=n_sym_h), sps_h)[:dur_n]
            shaped = np.convolve(raw_b, g_ker, mode="same")
            f_dev = 0.25 * hop_bw_hz
            ph_m = 2.0 * math.pi * np.cumsum(shaped * f_dev + float(hop_freqs[h_i])) / fs_hz
            win = np.ones(dur_n, dtype=np.float64)
            tp = min(16, dur_n // 8)
            if tp >= 2:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, tp + 1) / (tp + 1)))
                win[:tp] = ramp
                win[-tp:] = ramp[::-1]
            out[s0:s1] = np.exp(1j * ph_m) * win
            schedule.append({"hop_idx": float(h_i), "s0": float(s0), "s1": float(s1), "f_off_hz": float(hop_freqs[h_i]), "bw_hz": float(hop_bw_hz)})
        wav = out
        extra_meta["hop_schedule"] = schedule

    elif kind == "drone_fpv_analog_fm":
        # Wideband analog FM video/telemetry with 15.734 kHz horizontal sync pulse modulation
        t = np.arange(n_samples, dtype=np.float64) / fs_hz
        line_phase = (t * 15_734.0) % 1.0
        sync = np.where(line_phase < 0.08, -1.0, 0.2 + 0.5 * np.sin(2.0 * math.pi * 4_500.0 * t))
        video_n = rng.standard_normal(n_samples)
        ker = np.hanning(max(5, round(fs_hz / max(0.35 * bw, 1e3))))
        ker /= max(1e-12, float(np.sum(ker)))
        video = np.convolve(video_n, ker, mode="same")
        base_m = sync + 0.6 * video / max(1e-9, float(np.std(video)))
        wav = np.exp(1j * 2.0 * math.pi * np.cumsum(base_m * (0.32 * bw)) / fs_hz)
        extra_meta["sync_rate_hz"] = 15_734.0

    elif kind == "adsb_1090es":
        icao = int(p.get("icao", 0xAB1234))
        tc = int(p.get("tc", 11))
        offset_s = float(p.get("packet_offset_s", 0.0005))
        pkt, bits112 = generate_adsb_1090es_packet(fs_hz, icao=icao, tc=tc, payload_seed=int(p.get("payload_seed", 42)))
        tx_bits = bits112
        out = np.zeros(n_samples, dtype=np.complex128)
        s0 = max(0, min(max(0, n_samples - pkt.size), round(offset_s * fs_hz)))
        take = min(pkt.size, n_samples - s0)
        out[s0 : s0 + take] = pkt[:take]
        wav = out
        extra_meta.update({"icao": icao, "icao_hex": f"{icao:06X}", "tc": tc, "packet_sample_start": s0, "packet_sample_count": take})

    elif kind == "gnss_l5":
        prn_id = int(p.get("prn_id", 1))
        rc_in = p.get("chip_rate_hz")
        wav, rc = generate_gnss_l5_template(n_samples, fs_hz, prn_id=prn_id, chip_rate_hz=None if rc_in is None else float(rc_in))
        extra_meta.update({"prn_id": prn_id, "chip_rate_hz": rc, "modulation": "BPSK(10)"})

    elif kind == "gnss_e5_altboc":
        prn_id = int(p.get("prn_id", 1))
        rc_in = p.get("chip_rate_hz")
        wav, rc, f_sub = generate_gnss_e5_altboc_template(n_samples, fs_hz, prn_id=prn_id, chip_rate_hz=None if rc_in is None else float(rc_in))
        extra_meta.update({"prn_id": prn_id, "chip_rate_hz": rc, "subcarrier_hz": f_sub, "modulation": "AltBOC(15,10)"})

    elif kind == "torchsig_class":
        cls_name = str(p["class_name"])
        from torchsig.datasets.datasets import TorchSigIterableDataset  # noqa: PLC0415 - loads torch, needed by this kind only
        from torchsig.utils.defaults import TorchSigDefaults  # noqa: PLC0415 - as above

        gen_fs = float(p.get("gen_sample_rate_hz", max(fs_hz, 4_000_000.0 if cls_name in ("lora", "80211a", "adsb-long", "adsb-short", "btle", "zigbee") else fs_hz)))
        gen_n = max(4096, round(n_samples * gen_fs / fs_hz))
        meta = dict(TorchSigDefaults().default_dataset_metadata)
        meta["num_iq_samples_dataset"] = gen_n
        meta["sample_rate"] = gen_fs
        meta["bandwidth_min"] = max(20_000.0, 0.08 * gen_fs)
        meta["bandwidth_max"] = min(0.35 * gen_fs, max(100_000.0, 0.30 * gen_fs))
        meta["signal_center_freq_min"] = -0.15 * gen_fs
        meta["signal_center_freq_max"] = +0.15 * gen_fs
        meta["frequency_min"] = -0.45 * gen_fs
        meta["frequency_max"] = +0.45 * gen_fs
        meta["signal_duration_in_samples_min"] = int(0.85 * gen_n)
        meta["signal_duration_in_samples_max"] = int(0.99 * gen_n)
        meta["snr_db_min"] = 45.0
        meta["snr_db_max"] = 45.0
        meta["num_signals_min"] = 1
        meta["num_signals_max"] = 1
        ds = TorchSigIterableDataset(metadata=meta, signal_generators=[cls_name], seed=int(p.get("seed", rng.integers(0, 100_000))))
        sample = next(iter(ds))
        raw_iq = np.asarray(sample.data, dtype=np.complex128).ravel()
        wav = sp_signal.resample(raw_iq, n_samples) if abs(gen_fs - fs_hz) > 1.0 else np.pad(raw_iq[:n_samples], (0, max(0, n_samples - raw_iq.size)))
        extra_meta.update({"class_name": cls_name, "gen_fs_hz": gen_fs})

    elif kind == "captured_iq":
        if "iq" in p and p["iq"] is not None:
            raw_iq = np.asarray(p["iq"], dtype=np.complex128).ravel()
            src_fs = float(p.get("source_fs_hz", fs_hz))
        else:
            raise ValueError("captured_iq requires waveform_params['iq'] ndarray")
        if abs(src_fs - fs_hz) > 1.0 and raw_iq.size >= 32:
            n_tgt = max(64, round(raw_iq.size * fs_hz / src_fs))
            raw_iq = sp_signal.resample(raw_iq, n_tgt)
        if raw_iq.size < n_samples:
            reps = math.ceil(n_samples / max(1, raw_iq.size))
            wav = np.tile(raw_iq, reps)[:n_samples]
        else:
            wav = raw_iq[:n_samples]
        extra_meta["source_label"] = str(p.get("source_label", "captured_iq"))
    else:
        raise ValueError(f"Unsupported waveform_kind {spec.waveform_kind!r}")

    rms = max(1e-12, float(np.sqrt(np.mean(np.abs(wav) ** 2))))
    return (wav / rms).astype(np.complex128), tx_bits, extra_meta


def _compute_gdop_2d(rx_pos: np.ndarray, ref_idx: int, target_pos: np.ndarray) -> float:
    if rx_pos.shape[0] < 3:
        return 999.0
    p_ref = rx_pos[ref_idx, :2]
    d_ref = target_pos[:2] - p_ref
    r_ref = max(1e-6, float(np.linalg.norm(d_ref)))
    u_ref = d_ref / r_ref
    rows = []
    for i in range(rx_pos.shape[0]):
        if i == ref_idx:
            continue
        d_i = target_pos[:2] - rx_pos[i, :2]
        r_i = max(1e-6, float(np.linalg.norm(d_i)))
        rows.append(d_i / r_i - u_ref)
    j = np.vstack(rows)
    try:
        q = np.linalg.inv(j.T @ j + 1e-12 * np.eye(2))
        return float(np.sqrt(max(0.0, float(np.trace(q)))))
    except np.linalg.LinAlgError:
        return 999.0


def _link_delay_metrics(
    table: PathTable,
    rx_id: str,
    tx_id: str,
    p_rx: np.ndarray,
    p_tx: np.ndarray,
) -> tuple[bool, float, float, float, float]:
    """Return ``(is_los, true_los_delay_s, strongest_delay_s, nlos_excess_s, rms_delay_spread_s)``."""
    d_los = float(np.linalg.norm(p_rx - p_tx))
    tau_los = d_los / C_LIGHT_MPS
    r_i = table.rx_ids.index(rx_id)
    t_i = table.tx_ids.index(tx_id)
    mask = table.valid[r_i, 0, t_i, 0]
    delays = table.delay_s[r_i, 0, t_i, 0, mask]
    coeffs = table.coeff[r_i, 0, t_i, 0, mask]
    if delays.size == 0:
        return False, tau_los, tau_los, 0.0, 0.0
    is_los = False
    if table.interactions is not None:
        inter = table.interactions[0, r_i, 0, t_i, 0, mask]
        is_los = bool(np.any(inter == INTERACTION_LOS))
    else:
        is_los = bool(np.min(np.abs(delays - tau_los)) < 1e-10)
    pwrs = np.abs(coeffs) ** 2
    p_sum = max(1e-30, float(np.sum(pwrs)))
    tau_strong = float(delays[int(np.argmax(pwrs))])
    excess = max(0.0, tau_strong - tau_los)
    mean_tau = float(np.sum(pwrs * delays) / p_sum)
    rms_ds = math.sqrt(max(0.0, float(np.sum(pwrs * ((delays - mean_tau) ** 2)) / p_sum)))
    return is_los, tau_los, tau_strong, excess, rms_ds


def render_multisite_tdoa_scenario(cfg: MultiSiteScenarioConfig) -> MultiSiteScenarioResult:
    """Render a deterministic synchronized multi-site raytraced TDOA/FDOA scenario."""
    n_rx = len(cfg.rx_poses)
    if n_rx < 1:
        raise ValueError("MultiSiteScenarioConfig requires at least 1 receiver")
    if not cfg.emitters:
        raise ValueError("MultiSiteScenarioConfig requires at least 1 emitter")

    fs = float(cfg.sample_rate_hz)
    fc = float(cfg.carrier_hz)
    n_out = max(128, round(float(cfg.duration_s) * fs))
    clocks = cfg.site_clocks if cfg.site_clocks is not None else tuple(SiteClockSpec() for _ in range(n_rx))
    if len(clocks) != n_rx:
        raise ValueError("site_clocks length must match rx_poses length")

    targets = [e for e in cfg.emitters if e.is_target]
    target = targets[0] if targets else cfg.emitters[0]
    target_fc = float(target.center_freq_hz if target.center_freq_hz is not None else fc)
    for em in cfg.emitters:
        if em.center_freq_hz is not None and abs(float(em.center_freq_hz) - fc) > 0.5 * fs:
            raise ValueError(f"emitter {em.emitter_id!r} is centred outside the captured band of {fs} Hz around {fc} Hz and would alias into it")

    if any(int(r.num_elements) > 1 for r in cfg.rx_poses):
        raise ValueError("render_multisite_tdoa_scenario renders one element per site; rx num_elements > 1 is not supported")
    provider = resolve_rt_provider(
        cfg.rt_backend,
        max_depth=cfg.max_rt_depth,
        include_diffraction=cfg.include_diffraction,
        include_transmission=cfg.include_transmission,
        earth_curvature_k=cfg.earth_curvature_k,
    )

    velocities = [e.velocity_enu_mps for e in (*cfg.emitters, *cfg.rx_poses)]
    velocities += [sc.get("vel_enu_mps", (0.0, 0.0, 0.0)) for sc in cfg.scene.metadata.get("diffuse_scatterers", ())]
    any_moving = any(np.linalg.norm(v) > 1e-6 for v in velocities)

    def _poses_at(t_s: float) -> tuple[list[EndpointPose], list[EndpointPose]]:
        tx_p = []
        for e in cfg.emitters:
            p0 = np.asarray(e.position_enu_m, dtype=np.float64)
            vv = np.asarray(e.velocity_enu_mps, dtype=np.float64)
            pos = p0 + vv * t_s
            tx_p.append(EndpointPose(e.emitter_id, (float(pos[0]), float(pos[1]), float(pos[2])), e.velocity_enu_mps, polarization=e.polarization))
        rx_p = []
        for r in cfg.rx_poses:
            p0 = np.asarray(r.position_enu_m, dtype=np.float64)
            vv = np.asarray(r.velocity_enu_mps, dtype=np.float64)
            pos = p0 + vv * t_s
            rx_p.append(EndpointPose(r.entity_id, (float(pos[0]), float(pos[1]), float(pos[2])), r.velocity_enu_mps, antenna_pattern=r.antenna_pattern, polarization=r.polarization))
        return tx_p, rx_p

    # Solve raytraced PathTable(s)
    # Use a common shared clock pedestal >= max(|clock_offset_s|) so negative clock biases remain strictly causal
    max_abs_clk = max((abs(float(c.clock_offset_s)) + abs(float(c.clock_drift_ppb)) * 1e-9 * float(cfg.duration_s) for c in clocks), default=0.0)
    clk_floor_samp = math.ceil((max_abs_clk + 2.0e-6) * fs) if max_abs_clk > 0.0 else 0
    clock_floor_s = clk_floor_samp / fs

    # Exact t = 0 table for the ground truth (with path details when supported)
    tx_0, rx_0 = _poses_at(0.0)
    path_details_t0: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if hasattr(provider, "solve_with_details"):
        table_t0, path_details_t0 = provider.solve_with_details(cfg.scene, tx_0, rx_0, carrier_hz=fc, epoch_s=0.0)
    else:
        table_t0 = provider.solve(cfg.scene, tx_0, rx_0, carrier_hz=fc, epoch_s=0.0)

    # The preroll covers the longest path, so that every echo is already present when the capture starts
    max_geom_d = 0.0
    for rx in cfg.rx_poses:
        pr = np.asarray(rx.position_enu_m, dtype=np.float64)
        for em in cfg.emitters:
            pe = np.asarray(em.position_enu_m, dtype=np.float64)
            max_geom_d = max(max_geom_d, float(np.linalg.norm(pr - pe)))
    longest_path_s = float(np.max(table_t0.delay_s, initial=0.0, where=table_t0.valid))
    max_delay_est_s = max(max_geom_d / C_LIGHT_MPS * 1.35, longest_path_s) + clock_floor_s + 64.0 / fs
    preroll_n = math.ceil(max_delay_est_s * fs) + 192
    total_n = preroll_n + n_out + clk_floor_samp + _PIPELINE_MARGIN_SAMPLES

    # Anchor keyframes covering the whole rendered span relative to t0_utc_ns
    t_start_rel = -preroll_n / fs
    if any_moving:
        n_kf = max(3, int(cfg.num_moving_keyframes))
        kf_times_s = np.linspace(t_start_rel, t_start_rel + total_n / fs, n_kf)
        kf_tables = []
        for tk in kf_times_s:
            tx_p, rx_p = _poses_at(float(tk))
            kf_tables.append(provider.solve(cfg.scene, tx_p, rx_p, carrier_hz=fc, epoch_s=float(tk)))
        path_tables = tuple(kf_tables)
        sample_times_rel = np.arange(total_n, dtype=np.float64) / fs + t_start_rel
    else:
        kf_times_s = None
        kf_tables = None
        path_tables = (table_t0,)
        sample_times_rel = None

    # Generate baseband waveforms over total_n for each emitter
    rng_root = np.random.default_rng(int(cfg.seed) & 0xFFFFFFFF)
    tx_wavs: dict[str, np.ndarray] = {}
    tx_freqs: dict[str, float] = {}
    target_bits: np.ndarray | None = None
    target_meta: dict[str, Any] = {}
    target_bursts: tuple[tuple[float, float], ...] = ((0.0, float(cfg.duration_s)),)

    for e_i, em in enumerate(cfg.emitters):
        e_rng = np.random.default_rng(int(rng_root.integers(0, 2**31 - 1)) + e_i * 997)
        em_eff = em
        if em.waveform_kind == "adsb_1090es":
            p_adj = dict(em.waveform_params)
            off_rel = float(p_adj.get("packet_offset_s", 0.0005))
            p_adj["packet_offset_s"] = (preroll_n / fs) + off_rel
            em_eff = TargetEmitterSpec(
                emitter_id=em.emitter_id,
                waveform_kind=em.waveform_kind,
                position_enu_m=em.position_enu_m,
                velocity_enu_mps=em.velocity_enu_mps,
                center_freq_hz=em.center_freq_hz,
                bandwidth_hz=em.bandwidth_hz,
                tx_power_dbm=em.tx_power_dbm,
                burst_windows_s=em.burst_windows_s,
                is_target=em.is_target,
                polarization=em.polarization,
                waveform_params=p_adj,
            )
        wav_unit, bits, em_meta = _generate_waveform(em_eff, total_n, fs, e_rng)
        # Apply burst mask in output coordinates [0, duration_s)
        if em.burst_windows_s is not None:
            t_rel = np.arange(total_n, dtype=np.float64) / fs + t_start_rel
            mask = np.zeros(total_n, dtype=np.float64)
            for b0, b1 in em.burst_windows_s:
                mask[(t_rel >= float(b0)) & (t_rel < float(b1))] = 1.0
            wav_unit *= mask
            if em.emitter_id == target.emitter_id:
                target_bursts = tuple((float(b0), float(b1)) for b0, b1 in em.burst_windows_s)
        if em.tx_hw_impairments:
            if em.burst_windows_s is not None:
                edges = np.flatnonzero(np.diff(np.concatenate(([0.0], mask, [0.0]))))
                on_air = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]
            else:
                nz = np.flatnonzero(np.abs(wav_unit) > 0.0)
                on_air = [(int(nz[0]), int(nz[-1]) + 1)] if nz.size else []
            bw_frac = min(1.0, max(0.05, float(em.bandwidth_hz) / fs))
            wav_unit = _apply_tx_hw_per_burst(wav_unit, em.tx_hw_impairments, e_rng, on_air, bw_frac=bw_frac)
        amp_w = math.sqrt(max(1e-24, dbm_to_watts(float(em.tx_power_dbm))))
        tx_wavs[em.emitter_id] = (wav_unit * amp_w).astype(np.complex64)
        tx_freqs[em.emitter_id] = float(em.center_freq_hz if em.center_freq_hz is not None else fc)
        if em.emitter_id == target.emitter_id:
            target_bits = bits
            # Adjust any sample-indexed metadata (e.g., ADS-B start / FHSS hops) to output trimmed window coords
            target_meta = dict(em_meta)
            target_meta["preroll_samples"] = int(preroll_n)

    # Propagate through raytraced channel + per-site ReceiverChain
    site_iq: dict[str, np.ndarray] = {}
    clean_target_stems: dict[str, np.ndarray] = {}
    snr_db = np.zeros(n_rx, dtype=np.float64)
    sinr_db = np.zeros(n_rx, dtype=np.float64)
    intf_w = np.zeros(n_rx, dtype=np.float64)
    clipped_frac = np.zeros(n_rx, dtype=np.float64)
    eff_cfo = np.zeros(n_rx, dtype=np.float64)
    rx_power_dbm = np.zeros(n_rx, dtype=np.float64)
    path_loss_db = np.zeros(n_rx, dtype=np.float64)
    agc_gain_db_arr = np.zeros(n_rx, dtype=np.float64)
    lna_gain_db_arr = np.zeros(n_rx, dtype=np.float64)
    adc_fs_dbm_arr = np.zeros(n_rx, dtype=np.float64)
    true_echoes_map: dict[str, list[dict[str, Any]]] = {}

    for r_i, (rx, clk) in enumerate(zip(cfg.rx_poses, clocks, strict=True)):
        components: dict[str, np.ndarray] = {}
        for em in cfg.emitters:
            ch_rend = ChannelRenderer(fs, num_taps=63, kaiser_beta=8.0)
            if any_moving and kf_times_s is not None and kf_tables is not None and sample_times_rel is not None:
                prop = ch_rend.apply_moving(
                    tx_wavs[em.emitter_id],
                    kf_times_s,
                    kf_tables,
                    sample_times_rel,
                    tx_id=em.emitter_id,
                    rx_id=rx.entity_id,
                    freq_offset_hz=tx_freqs[em.emitter_id] - fc,
                )
            else:
                prop = ch_rend.apply(tx_wavs[em.emitter_id], table_t0, tx_id=em.emitter_id, rx_id=rx.entity_id, freq_offset_hz=tx_freqs[em.emitter_id] - fc)
            components[em.emitter_id] = prop

        r_cfg = ReceiverConfig(
            receiver_id=rx.entity_id,
            center_freq_hz=fc,
            sample_rate_hz=fs,
            noise_figure_db=clk.noise_figure_db,
            lna_gain_db=clk.lna_gain_db,
            lna_p1db_dbm=clk.lna_p1db_dbm,
            cfo_hz=clk.cfo_hz,
            cfo_drift_hz_per_s=clk.cfo_drift_hz_per_s,
            clock_offset_s=clk.clock_offset_s,
            clock_drift_ppb=clk.clock_drift_ppb,
            couple_clock_to_lo=clk.couple_clock_to_lo,
            allan_dev_1s=clk.allan_dev_1s,
            phase_noise_deg=math.degrees(float(clk.phase_noise_rad_rms)),
            clock_common_floor_s=clock_floor_s,
            agc_enabled=clk.agc_enabled,
            adc_full_scale_dbm=clk.adc_full_scale_dbm,
            adc_bits=int(clk.adc_clip_bits) if clk.adc_clip_bits > 0 else clk.adc_bits,
            limiter_config=clk.limiter_config,
            oob_bursts=tuple(clk.oob_bursts),
            seed=(int(cfg.seed) * 1009 + r_i * 73) & 0x7FFFFFFF,
        )
        chain = ReceiverChain(r_cfg)
        # Only the preroll, the filter latencies and the common clock floor are trimmed, so a signal's arrival time in the
        # output equals its physical delay plus the site's clock offset
        trim_start = preroll_n + ch_rend.pipeline_latency_samples + clk_floor_samp + chain.clock_latency_samples
        # The receiver was already running before the capture: settle the AGC on the exported window, not on
        # the artificial silence at the start of the preroll
        rx_out = chain.process_components(
            components, component_freqs_hz=tx_freqs, start_sample=-trim_start, agc_prime_window=(trim_start, trim_start + n_out)
        )
        iq_trim = rx_out.iq[trim_start : trim_start + n_out].astype(np.complex64, copy=True)
        site_iq[rx.entity_id] = iq_trim
        clipped_frac[r_i] = float(rx_out.clipped_fraction)

        # Measure true SNR & SINR over the capture (using active target burst samples). The components have not been through
        # the clock stage, so its latency is not trimmed: a stem is aligned with the site's IQ but for the clock offset
        stem_window = slice(preroll_n + ch_rend.pipeline_latency_samples, preroll_n + ch_rend.pipeline_latency_samples + n_out)
        tgt_stem = components[target.emitter_id][stem_window].astype(np.complex128)
        clean_target_stems[rx.entity_id] = tgt_stem.astype(np.complex64)
        noise_w = max(1e-30, thermal_noise_power_watts(fs, noise_figure_db=clk.noise_figure_db))
        active_mask = np.abs(tgt_stem) ** 2 > 0.05 * max(1e-30, float(np.max(np.abs(tgt_stem) ** 2)))
        if not np.any(active_mask):
            active_mask = np.ones(n_out, dtype=bool)
        p_sig = float(np.mean(np.abs(tgt_stem[active_mask]) ** 2))
        p_int = 0.0
        for em in cfg.emitters:
            if em.emitter_id == target.emitter_id:
                continue
            st_i = components[em.emitter_id][stem_window].astype(np.complex128)
            p_int += float(np.mean(np.abs(st_i[active_mask]) ** 2))
        intf_w[r_i] = p_int
        snr_db[r_i] = 10.0 * math.log10(max(1e-18, p_sig / noise_w))
        sinr_db[r_i] = 10.0 * math.log10(max(1e-18, p_sig / (noise_w + p_int)))
        rx_power_dbm[r_i] = 10.0 * math.log10(max(1e-30, p_sig) * 1000.0)
        path_loss_db[r_i] = float(target.tx_power_dbm) - rx_power_dbm[r_i]
        agc_gain_db_arr[r_i] = float(rx_out.agc_gain_db_mean)
        lna_gain_db_arr[r_i] = float(clk.lna_gain_db)
        adc_fs_dbm_arr[r_i] = float(clk.adc_full_scale_dbm)
        raw_d = path_details_t0.get((rx.entity_id, target.emitter_id), [])
        echo_recs: list[dict[str, Any]] = []
        for rec in raw_d:
            # Path shortening rate from both ends of the ray, plus the motion of a scatterer
            closing = float(np.dot(rec["departure_enu"], target.velocity_enu_mps) + np.dot(rec["arrival_enu"], rx.velocity_enu_mps))
            fd_e = target_fc * (closing / C_LIGHT_MPS - float(rec["scatterer_delay_rate"]))
            echo_recs.append({
                "delay_s": float(rec["delay_s"]),
                "doppler_hz": float(fd_e),
                "amp": float(abs(rec["coeff"])),
                "phase_rad": float(np.angle(rec["coeff"])),
                "interaction": int(rec["interaction"]),
                "plane_ids": tuple(rec["plane_ids"]),
                "aoa_az_deg": float(rec["aoa_az_deg"]),
                "aoa_el_deg": float(rec["aoa_el_deg"]),
            })
        true_echoes_map[rx.entity_id] = echo_recs
        c_lo = float(clk.cfo_hz)
        if clk.couple_clock_to_lo and abs(float(clk.clock_drift_ppb)) > 0.0:
            c_lo -= fc * float(clk.clock_drift_ppb) * 1e-9
        eff_cfo[r_i] = c_lo

    # Exact ground truth matrices
    rx_pos = np.asarray([r.position_enu_m for r in cfg.rx_poses], dtype=np.float64)
    rx_vel = np.asarray([r.velocity_enu_mps for r in cfg.rx_poses], dtype=np.float64)
    p_tgt = np.asarray(target.position_enu_m, dtype=np.float64)
    v_tgt = np.asarray(target.velocity_enu_mps, dtype=np.float64)

    origin_lat, origin_lon, origin_alt = cfg.scene.origin_lla
    ox, oy, oz = lla_to_ecef(origin_lat, origin_lon, origin_alt)
    rx_lla = tuple(
        ecef_to_lla(
            ox + dx,
            oy + dy,
            oz + dz,
        )
        for p in rx_pos
        for dx, dy, dz in (enu_to_ecef(origin_lat, origin_lon, float(p[0]), float(p[1]), float(p[2])),)
    )

    is_los_l: list[bool] = []
    los_delays = np.zeros(n_rx, dtype=np.float64)
    strong_delays = np.zeros(n_rx, dtype=np.float64)
    nlos_excess = np.zeros(n_rx, dtype=np.float64)
    rms_ds = np.zeros(n_rx, dtype=np.float64)
    true_f_rx = np.zeros(n_rx, dtype=np.float64)
    clk_offs = np.asarray([float(c.clock_offset_s) for c in clocks], dtype=np.float64)
    clk_drifts = np.asarray([float(c.clock_drift_ppb) for c in clocks], dtype=np.float64)

    for r_i, rx in enumerate(cfg.rx_poses):
        is_l, t_l, t_s, exc, ds = _link_delay_metrics(table_t0, rx.entity_id, target.emitter_id, rx_pos[r_i], p_tgt)
        is_los_l.append(is_l)
        los_delays[r_i] = t_l
        strong_delays[r_i] = t_s
        nlos_excess[r_i] = exc
        rms_ds[r_i] = ds
        # Exact Doppler shift at receiver i: f_i = -(fc/c) * d/dt ||x_tx(t) - x_rx(t)||
        # = -(fc/c) * u_i . (v_tx - v_rx), where u_i = (x_tx - x_rx) / ||x_tx - x_rx||
        diff = p_tgt - rx_pos[r_i]
        rng_m = max(1e-6, float(np.linalg.norm(diff)))
        u_i = diff / rng_m
        true_f_rx[r_i] = -(target_fc / C_LIGHT_MPS) * float(np.dot(u_i, v_tgt - rx_vel[r_i])) + eff_cfo[r_i]

    tdoa_los = los_delays[:, None] - los_delays[None, :]
    t_clk = los_delays + clk_offs
    tdoa_clk = t_clk[:, None] - t_clk[None, :]
    fdoa_mat = true_f_rx[:, None] - true_f_rx[None, :]
    gdop_2d = _compute_gdop_2d(rx_pos, 0, p_tgt) if n_rx >= 3 else float("inf")

    gt = MultiSiteGroundTruth(
        origin_lla=cfg.scene.origin_lla,
        rx_ids=tuple(r.entity_id for r in cfg.rx_poses),
        rx_positions_enu_m=rx_pos,
        rx_positions_lla=rx_lla,
        rx_velocities_enu_mps=rx_vel,
        target_id=target.emitter_id,
        target_pos_enu_m=p_tgt,
        target_vel_enu_mps=v_tgt,
        target_center_freq_hz=target_fc,
        target_bandwidth_hz=float(target.bandwidth_hz),
        target_tx_bits=target_bits,
        burst_windows_s=target_bursts,
        path_table_t0=table_t0,
        is_los=tuple(is_los_l),
        true_los_delay_s=los_delays,
        strongest_path_delay_s=strong_delays,
        nlos_excess_delay_s=nlos_excess,
        rms_delay_spread_s=rms_ds,
        per_site_snr_db=snr_db,
        per_site_sinr_db=sinr_db,
        per_site_interference_power_w=intf_w,
        per_site_clipped_fraction=clipped_frac,
        true_clock_offsets_s=clk_offs,
        true_clock_drift_ppb=clk_drifts,
        true_cfo_hz=eff_cfo,
        true_tdoa_los_matrix_s=tdoa_los,
        true_tdoa_clock_impaired_matrix_s=tdoa_clk,
        true_fdoa_matrix_hz=fdoa_mat,
        gdop_2d=gdop_2d,
        target_metadata=target_meta,
        per_site_rx_power_dbm=rx_power_dbm,
        per_site_path_loss_db=path_loss_db,
        per_site_agc_gain_db=agc_gain_db_arr,
        per_site_lna_gain_db=lna_gain_db_arr,
        per_site_adc_full_scale_dbm=adc_fs_dbm_arr,
        per_site_true_echoes=true_echoes_map,
    )

    return MultiSiteScenarioResult(
        site_iq=site_iq,
        sample_rate_hz=fs,
        center_freq_hz=fc,
        t0_utc_ns=int(cfg.t0_utc_ns),
        duration_s=float(cfg.duration_s),
        ground_truth=gt,
        path_tables=path_tables,
        clean_target_stems=clean_target_stems,
    )


def render_dual_channel_cvtt_scenario(
    scene: SceneManifest,
    rx_poses: Sequence[EndpointPose],
    emitters: Sequence[TargetEmitterSpec],
    lo_specs: Sequence[LocalOscillatorSpec],
    *,
    carrier_hz: float = 915e6,
    surv_fs_hz: float = 20_000_000.0,
    surv_duration_s: float = 0.004,
    gnss_band: str = "e5_altboc",
    gnss_fs_hz: float = 61_440_000.0,
    gnss_epoch_times_s: Sequence[float] = (0.0,),
    gnss_snapshot_duration_s: float = 0.001,
    max_rt_depth: int = 1,
    include_diffraction: bool = True,
    include_transmission: bool = False,
    earth_curvature_k: float | None = None,
    inject_multipath_sv_id: str | None = None,
    t0_utc_ns: int = 1_760_000_000_000_000_000,
    seed: int = 42,
) -> DualChannelCVTTResult:
    """Render paired Channel-A (surveillance) & Channel-B (GNSS L5/E5 AltBOC) driven by shared free-running LOs.

    Large free-running boot clock offsets (e.g. ``+/-25 ms``) are partitioned cleanly into integer-sample
    hardware counter offsets (``local_sample_offsets``) plus fractional remainder + continuous SRO inside
    DSP so multi-ms buffers never allocate empty zero preroll.
    """
    from torchsig.geo.gnss_constellation import (  # noqa: PLC0415 - that module imports this one
        GNSS_BAND_CARRIERS_HZ,
        build_gnss_sky_constellation,
        simulate_gnss_channel_b_capture,
    )

    n_rx = len(rx_poses)
    if len(lo_specs) != n_rx:
        raise ValueError("lo_specs length must match rx_poses length")

    ch_a_clocks: list[SiteClockSpec] = []
    ch_a_offsets_int: dict[str, int] = {}
    ch_a_true_clk: dict[str, float] = {}
    ch_a_true_lo: dict[str, float] = {}
    ch_b_true_lo: dict[str, float] = {}
    gnss_fc = GNSS_BAND_CARRIERS_HZ[str(gnss_band).lower().strip()]

    for rx, lo in zip(rx_poses, lo_specs, strict=True):
        # Partition boot offset into integer Ch-A samples + fractional sub-sample remainder
        n_boot_a = round(float(lo.boot_clock_offset_s) * float(surv_fs_hz))
        rem_a_s = float(lo.boot_clock_offset_s) - float(n_boot_a) / float(surv_fs_hz)
        ch_a_offsets_int[rx.entity_id] = n_boot_a
        ch_a_true_clk[rx.entity_id] = float(lo.boot_clock_offset_s)
        # Shared oscillator scaling: f_LO_A / f_LO_B == carrier_hz / gnss_fc! Values are the resulting
        # BASEBAND shifts, so a fast oscillator (+ppm) is negative on both channels.
        ch_a_true_lo[rx.entity_id] = -float(lo.freq_offset_ppm) * 1e-6 * float(carrier_hz)
        ch_b_true_lo[rx.entity_id] = -float(lo.freq_offset_ppm) * 1e-6 * float(gnss_fc)
        ch_a_clocks.append(
            SiteClockSpec(
                clock_offset_s=rem_a_s,
                clock_drift_ppb=float(lo.freq_offset_ppm) * 1000.0,
                cfo_hz=0.0,
                cfo_drift_hz_per_s=-float(lo.drift_rate_ppb_per_s) * 1e-9 * float(carrier_hz),
                couple_clock_to_lo=True,
                noise_figure_db=lo.noise_figure_db,
                lna_gain_db=lo.lna_gain_db,
                lna_p1db_dbm=lo.lna_p1db_dbm,
                adc_full_scale_dbm=lo.adc_full_scale_dbm,
                adc_bits=lo.adc_bits,
                adc_clip_bits=lo.adc_clip_bits,
                agc_enabled=lo.agc_enabled,
                allan_dev_1s=lo.allan_dev_1s,
                phase_noise_rad_rms=lo.phase_noise_rad_rms,
                limiter_config=lo.limiter_config,
                oob_bursts=tuple(lo.oob_bursts),
            )
        )

    surv_cfg = MultiSiteScenarioConfig(
        scene=scene,
        rx_poses=tuple(rx_poses),
        emitters=tuple(emitters),
        carrier_hz=float(carrier_hz),
        sample_rate_hz=float(surv_fs_hz),
        duration_s=float(surv_duration_s),
        t0_utc_ns=int(t0_utc_ns),
        site_clocks=tuple(ch_a_clocks),
        max_rt_depth=int(max_rt_depth),
        include_diffraction=include_diffraction,
        include_transmission=include_transmission,
        earth_curvature_k=earth_curvature_k,
        seed=int(seed),
    )
    surv_res = render_multisite_tdoa_scenario(surv_cfg)

    sv_eph = build_gnss_sky_constellation(scene.origin_lla, seed=int(seed) + 17)
    gnss_cap = simulate_gnss_channel_b_capture(
        rx_poses,
        sv_eph,
        gnss_band=gnss_band,  # type: ignore[arg-type]
        sample_rate_hz=float(gnss_fs_hz),
        epoch_times_s=gnss_epoch_times_s,
        snapshot_duration_s=float(gnss_snapshot_duration_s),
        scene=scene,
        boot_clock_offsets_s=[lo.boot_clock_offset_s for lo in lo_specs],
        freq_offsets_ppm=[lo.freq_offset_ppm for lo in lo_specs],
        drift_rate_ppb_per_s=[lo.drift_rate_ppb_per_s for lo in lo_specs],
        inter_channel_delay_s=[lo.inter_channel_delay_s for lo in lo_specs],
        inject_multipath_sv_id=inject_multipath_sv_id,
        allan_dev_1s_per_site=[lo.allan_dev_1s for lo in lo_specs],
        adc_bits_per_site=[lo.adc_clip_bits for lo in lo_specs],
        inter_channel_drift_ps_per_s=[lo.inter_channel_drift_ps_per_s for lo in lo_specs],
        phase_noise_rad_rms_per_site=[lo.phase_noise_rad_rms for lo in lo_specs],
        seed=int(seed) + 31,
    )

    return DualChannelCVTTResult(
        surv_result=surv_res,
        gnss_capture=gnss_cap,
        lo_specs={rx.entity_id: lo for rx, lo in zip(rx_poses, lo_specs, strict=True)},
        ch_a_local_sample_offsets=ch_a_offsets_int,
        ch_a_true_clock_offsets_s=ch_a_true_clk,
        ch_a_true_lo_offset_hz=ch_a_true_lo,
        ch_b_true_lo_offset_hz=ch_b_true_lo,
    )


def render_channel_sounding_dataset(
    scene: SceneManifest,
    rx_poses: Sequence[EndpointPose],
    tx_positions_enu_m: Sequence[tuple[float, float, float]],
    *,
    waveform_kind: WaveformKind = "ofdm",
    carrier_hz: float = 2.4e9,
    sample_rate_hz: float = 20_000_000.0,
    duration_s: float = 0.0005,
    bandwidth_hz: float = 16_000_000.0,
    tx_power_dbm: float = 20.0,
    max_rt_depth: int = 2,
    include_transmission: bool = True,
    include_diffraction: bool = True,
    seed: int = 0,
) -> list[MultiSiteScenarioResult]:
    """Render a sounding dataset sweeping TX across ``tx_positions_enu_m`` with full echo GT."""
    out: list[MultiSiteScenarioResult] = []
    for idx, p_tx in enumerate(tx_positions_enu_m):
        cfg = MultiSiteScenarioConfig(
            scene=scene,
            rx_poses=tuple(rx_poses),
            emitters=(
                TargetEmitterSpec(
                    emitter_id=f"sounder_{idx}",
                    waveform_kind=waveform_kind,
                    position_enu_m=tuple(float(v) for v in p_tx),
                    bandwidth_hz=float(bandwidth_hz),
                    tx_power_dbm=float(tx_power_dbm),
                ),
            ),
            carrier_hz=float(carrier_hz),
            sample_rate_hz=float(sample_rate_hz),
            duration_s=float(duration_s),
            max_rt_depth=int(max_rt_depth),
            include_transmission=include_transmission,
            include_diffraction=include_diffraction,
            seed=int(seed) + idx * 13,
        )
        out.append(render_multisite_tdoa_scenario(cfg))
    return out
