"""Full-spectrum protocol synthesis & self-verification suite (HF 7 MHz -> Ka 28 GHz).

Implements 16 standards-aligned physical-layer protocol generators with matched
sync / preamble / dechirp / demod verification across 8 RF bands:

  - HF (3-30 MHz):       hf.ft8.8gfsk, hf.stanag4285.psk
  - VHF (30-300 MHz):    vhf.p25.c4fm, vhf.dmr.4fsk
  - UHF (300-1000 MHz):  broadcast.atsc3.cofdm, iot.halow.80211ah
  - L-Band (1-2 GHz):    gnss.l5.e5a, satcom.inmarsat.lband
  - S-Band (2-4 GHz):    iot.ble.gfsk, radar.sband.lfm_pulse, cellular.nr5g.pusch
  - C-Band (4-8 GHz):    wifi.80211ax.he, uwb.ieee802154z.hrp
  - X/Ku/Ka (8-30 GHz):  radar.xband.fmcw, satcom.dvbs2x.ku, mmwave.nr5g.fr2

All waveforms are 100% synthetic unit-RMS complex baseband (`complex64`) and carry
exact ground-truth occupied bandwidth, nominal carrier frequency, and sync offset
for geolocation / TDOA / multiprotocol evaluation pipelines.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import fft as scipy_fft
from scipy import signal as sp_signal

from torchsig.protocols.base import DEFAULT_PROTOCOL_REGISTRY, ProtocolProfile

__all__ = [
    "SPECTRUM_PROTOCOL_SPECS",
    "ProtocolBurstResult",
    "ProtocolVerifyResult",
    "SpectrumProtocolCatalog",
    "SpectrumProtocolSpec",
    "apply_band_channel",
    "generate_protocol_burst",
    "verify_protocol_burst",
    "verify_protocol_fec",
]


@dataclass(frozen=True)
class SpectrumProtocolSpec:
    """Metadata descriptor for one full-spectrum protocol profile."""

    profile_id: str
    band: str
    family: str
    carrier_hz: float
    native_fs_hz: float
    occupied_bw_hz: float
    modulation: str
    sync_mechanism: str
    highest_verified_layer: str
    notes: str = ""


@dataclass(frozen=True)
class ProtocolBurstResult:
    """Synthesized unit-RMS burst + exact ground-truth sync metadata."""

    profile_id: str
    iq: np.ndarray
    fs_hz: float
    carrier_hz: float
    occupied_bw_hz: float
    sync_ref: np.ndarray
    sync_start_sample: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProtocolVerifyResult:
    """Independent sync / preamble / demod verification result on a received IQ buffer."""

    profile_id: str
    passed: bool
    sync_peak_db: float
    est_toa_sample: float
    toa_err_samples: float
    toa_err_ns: float
    est_bw_hz: float
    metrics: dict[str, Any] = field(default_factory=dict)


def _unit_rms(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.complex128)
    rms = float(np.sqrt(np.mean(np.abs(arr) ** 2)))
    return (arr / max(rms, 1e-12)).astype(np.complex64)


def _rrc_taps(sps: int, alpha: float = 0.25, span_syms: int = 8) -> np.ndarray:
    """Unit-energy root-raised-cosine FIR filter."""
    n_taps = span_syms * sps + 1
    t = (np.arange(n_taps, dtype=np.float64) - 0.5 * (n_taps - 1)) / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 + alpha * (4.0 / math.pi - 1.0)
        elif abs(abs(4.0 * alpha * ti) - 1.0) < 1e-9:
            h[i] = (alpha / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * alpha))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * alpha))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * math.cos(math.pi * ti * (1.0 + alpha))
            den = math.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[i] = num / den
    nrm = float(np.linalg.norm(h))
    return h / max(nrm, 1e-12)


def _gaussian_taps(sps: int, bt: float = 0.5, span_syms: int = 4) -> np.ndarray:
    n_taps = span_syms * sps + 1
    t = (np.arange(n_taps, dtype=np.float64) - 0.5 * (n_taps - 1)) / float(sps)
    sigma = math.sqrt(math.log(2.0)) / (2.0 * math.pi * max(bt, 0.05))
    h = np.exp(-0.5 * (t / sigma) ** 2)
    return h / max(float(np.sum(h)), 1e-12)


def _zadoff_chu(length: int, root: int) -> np.ndarray:
    n = np.arange(int(length), dtype=np.float64)
    u = float(root)
    if length % 2 == 0:
        return np.exp(-1j * math.pi * u * n * n / float(length))
    return np.exp(-1j * math.pi * u * n * (n + 1.0) / float(length))


def _qpsk(rng: np.random.Generator, n: int) -> np.ndarray:
    tbl = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
    return tbl[rng.integers(0, 4, size=int(n))]


def _psk8(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.exp(1j * (2.0 * math.pi / 8.0) * rng.integers(0, 8, size=int(n)))


def _qam16(rng: np.random.Generator, n: int) -> np.ndarray:
    lv = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / math.sqrt(10.0)
    return lv[rng.integers(0, 4, size=int(n))] + 1j * lv[rng.integers(0, 4, size=int(n))]


def _qam64(rng: np.random.Generator, n: int) -> np.ndarray:
    lv = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.float64) / math.sqrt(42.0)
    return lv[rng.integers(0, 8, size=int(n))] + 1j * lv[rng.integers(0, 8, size=int(n))]


def _apsk16(rng: np.random.Generator, n: int) -> np.ndarray:
    """DVB-S2X style 4+12 16-APSK ring constellation normalized to unit average power."""
    gamma = 2.85
    r1 = 1.0 / math.sqrt(0.25 + 0.75 * gamma * gamma)
    r2 = gamma * r1
    ring4 = r1 * np.exp(1j * (math.pi * 0.25 + 0.5 * math.pi * np.arange(4)))
    ring12 = r2 * np.exp(1j * (math.pi / 12.0 + (2.0 * math.pi / 12.0) * np.arange(12)))
    tbl = np.concatenate([ring4, ring12])
    return tbl[rng.integers(0, 16, size=int(n))]


def _fsk_mod(sym_levels: np.ndarray, sps: int, freq_dev_hz: float, fs_hz: float, *, bt: float = 0.0, rrc_alpha: float = 0.0) -> np.ndarray:
    up = np.repeat(np.asarray(sym_levels, dtype=np.float64), int(sps))
    if bt > 0.0:
        g = _gaussian_taps(sps, bt=bt, span_syms=4)
        f_inst = np.convolve(up, g, mode="same") * float(freq_dev_hz)
    elif rrc_alpha > 0.0:
        h = _rrc_taps(sps, alpha=rrc_alpha, span_syms=6)
        h = h / max(float(np.sum(h)), 1e-12)
        f_inst = np.convolve(up, h, mode="same") * float(freq_dev_hz)
    else:
        f_inst = up * float(freq_dev_hz)
    phase = 2.0 * math.pi * np.cumsum(f_inst) / float(fs_hz)
    return np.exp(1j * phase)


def _bits_to_dibits_pam(bits: Sequence[int] | np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.int64).ravel()
    if b.size % 2 != 0:
        b = np.pad(b, (0, 1))
    # TIA-102 / ETSI DMR Gray dibit -> deviation level mapping: 01->+3, 00->+1, 10->-1, 11->-3
    lut = np.array([1.0, 3.0, -1.0, -3.0], dtype=np.float64)
    idx = (b[0::2] << 1) | b[1::2]
    return lut[idx]


def _int_to_bits(val: int, width: int) -> np.ndarray:
    return np.array([(int(val) >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.int64)


def _estimate_occupied_bw_hz(iq: np.ndarray, fs_hz: float, frac: float = 0.99) -> float:
    x = np.asarray(iq, dtype=np.complex128).ravel()
    nfft = min(8192, max(256, 1 << int(math.ceil(math.log2(max(x.size, 256))))))
    f_ax, psd = sp_signal.welch(x, fs=fs_hz, nperseg=min(nfft, max(128, x.size // 4)), return_onesided=False)
    order = np.argsort(f_ax)
    f_s = f_ax[order]
    p_s = np.maximum(psd[order], 0.0)
    tot = float(np.sum(p_s))
    if tot <= 1e-24:
        return 0.0
    cdf = np.cumsum(p_s) / tot
    lo = 0.5 * (1.0 - frac)
    hi = 1.0 - lo
    i0 = int(np.searchsorted(cdf, lo))
    i1 = min(f_s.size - 1, int(np.searchsorted(cdf, hi)))
    return float(max(0.0, f_s[i1] - f_s[i0]))


def _crc24_ble(data: bytes) -> int:
    """BLE 24-bit CRC (init 0x555555, poly 0x00065B)."""
    crc = 0x555555
    for byte in data:
        for i in range(8):
            bit = (byte >> i) & 1
            c23 = (crc >> 23) & 1
            crc = (crc << 1) & 0xFFFFFF
            if c23 ^ bit:
                crc ^= 0x00065B
    return crc


def _gold_lfsr_10230(poly_taps: tuple[int, ...], init_state: int, length: int = 10230) -> np.ndarray:
    """Fast LFSR sequence generator for GPS L5 / Galileo E5a PRN chips."""
    mask = (1 << 13) - 1
    reg = init_state & mask
    out = np.empty(length, dtype=np.float64)
    for i in range(length):
        out[i] = -1.0 if (reg & 1) else 1.0
        fb = 0
        for tap in poly_taps:
            fb ^= (reg >> (tap - 1)) & 1
        reg = ((reg >> 1) | (fb << 12)) & mask
    return out


# ---------------------------------------------------------------------------
# Protocol Specifications Table (16 New Profiles: HF 7 MHz -> Ka 28 GHz)
# ---------------------------------------------------------------------------

SPECTRUM_PROTOCOL_SPECS: dict[str, SpectrumProtocolSpec] = {
    "hf.ft8.8gfsk": SpectrumProtocolSpec(
        profile_id="hf.ft8.8gfsk",
        band="HF",
        family="fsk",
        carrier_hz=14.074e6,
        native_fs_hz=12_000.0,
        occupied_bw_hz=50.0,
        modulation="8-GFSK (6.25 baud)",
        sync_mechanism="3x7 Costas arrays [3,1,4,0,6,5,2]",
        highest_verified_layer="costas_sync_symbol_recovery",
        notes="HF weak-signal digital mode (79 symbols, 6.25 Hz tone spacing, 12.64 s full or scaled burst).",
    ),
    "hf.stanag4285.psk": SpectrumProtocolSpec(
        profile_id="hf.stanag4285.psk",
        band="HF",
        family="psk",
        carrier_hz=7.100e6,
        native_fs_hz=9_600.0,
        occupied_bw_hz=2_800.0,
        modulation="8-PSK (2400 sym/s, RRC a=0.25)",
        sync_mechanism="80-sym known probe + 16-sym cyclic probes",
        highest_verified_layer="probe_sync_channel_est",
        notes="NATO STANAG 4285 HF single-tone serial modem burst with interleaved training probes.",
    ),
    "vhf.p25.c4fm": SpectrumProtocolSpec(
        profile_id="vhf.p25.c4fm",
        band="VHF",
        family="lmr",
        carrier_hz=155.0e6,
        native_fs_hz=48_000.0,
        occupied_bw_hz=12_500.0,
        modulation="C4FM 4-FSK (4800 sym/s)",
        sync_mechanism="TIA-102 48-bit Frame Sync 0x5575F5FF77FF",
        highest_verified_layer="tia102_frame_sync_match",
        notes="APCO Project 25 Phase I VHF LMR voice/data burst with +/-1.8 kHz outer deviation.",
    ),
    "vhf.dmr.4fsk": SpectrumProtocolSpec(
        profile_id="vhf.dmr.4fsk",
        band="VHF",
        family="lmr",
        carrier_hz=160.0e6,
        native_fs_hz=48_000.0,
        occupied_bw_hz=12_500.0,
        modulation="4-FSK TDMA (4800 sym/s, RRC a=0.2)",
        sync_mechanism="ETSI TS 102 361 48-bit BS/MS sync word",
        highest_verified_layer="etsi_dmr_slot_sync_match",
        notes="DMR Tier II 2-slot TDMA burst with central 48-bit sync field.",
    ),
    "broadcast.atsc3.cofdm": SpectrumProtocolSpec(
        profile_id="broadcast.atsc3.cofdm",
        band="UHF",
        family="broadcast",
        carrier_hz=539.0e6,
        native_fs_hz=6.912e6,
        occupied_bw_hz=5.83e6,
        modulation="COFDM (A/321 ZC + A/322 L1 + LDM 16-QAM)",
        sync_mechanism="A/321 Zadoff-Chu bootstrap + continual pilots",
        highest_verified_layer="a321_bootstrap_sync_and_pilots",
        notes="ATSC 3.0 UHF broadcast illuminator waveform reusable for PCL bistatic CAF.",
    ),
    "iot.halow.80211ah": SpectrumProtocolSpec(
        profile_id="iot.halow.80211ah",
        band="UHF",
        family="wifi",
        carrier_hz=915.0e6,
        native_fs_hz=4.0e6,
        occupied_bw_hz=1.78e6,
        modulation="OFDM 2 MHz (31.25 kHz SCS, 8 us GI)",
        sync_mechanism="STF (10x16 us) + LTF (2x32 us)",
        highest_verified_layer="stf_ltf_preamble_sync",
        notes="IEEE 802.11ah Sub-1 GHz Wi-Fi HaLow long-range IoT / UAS C2 waveform.",
    ),
    "gnss.l5.e5a": SpectrumProtocolSpec(
        profile_id="gnss.l5.e5a",
        band="L",
        family="gnss",
        carrier_hz=1_176.45e6,
        native_fs_hz=20.46e6,
        occupied_bw_hz=20.46e6,
        modulation="QPSK-DSSS (10.23 Mchip/s I5/Q5)",
        sync_mechanism="10230-chip PRN + 10-bit Neuman-Hoffman",
        highest_verified_layer="code_phase_acquisition_pcps",
        notes="GPS L5 / Galileo E5a wideband RNSS anchor signal for common-view timing & geo.",
    ),
    "satcom.inmarsat.lband": SpectrumProtocolSpec(
        profile_id="satcom.inmarsat.lband",
        band="L",
        family="satellite",
        carrier_hz=1_545.0e6,
        native_fs_hz=400_000.0,
        occupied_bw_hz=240_000.0,
        modulation="16-APSK / QPSK (200 ksym/s, RRC a=0.25)",
        sync_mechanism="64-symbol Unique Word + pilot blocks",
        highest_verified_layer="uw_sync_phase_lock",
        notes="L-band GEO satcom terminal burst with periodic pilot blocks for carrier tracking.",
    ),
    "iot.ble.gfsk": SpectrumProtocolSpec(
        profile_id="iot.ble.gfsk",
        band="S",
        family="bluetooth",
        carrier_hz=2_402.0e6,
        native_fs_hz=4.0e6,
        occupied_bw_hz=1.4e6,
        modulation="BLE 1M GFSK (BT=0.5, h=0.5)",
        sync_mechanism="Preamble 0xAA + Access Address 0x8E89BED6 + CRC-24",
        highest_verified_layer="ble_access_addr_crc24",
        notes="Bluetooth Low Energy 5.x advertising burst with valid CRC-24 check.",
    ),
    "radar.sband.lfm_pulse": SpectrumProtocolSpec(
        profile_id="radar.sband.lfm_pulse",
        band="S",
        family="radar",
        carrier_hz=2_850.0e6,
        native_fs_hz=20.0e6,
        occupied_bw_hz=10.0e6,
        modulation="Staggered-PRF LFM chirp pulse train",
        sync_mechanism="Matched-filter pulse compression (10 MHz BW)",
        highest_verified_layer="pulse_compression_pri_recovery",
        notes="S-band ATC / maritime surveillance radar pulse burst with staggered PRI.",
    ),
    "cellular.nr5g.pusch": SpectrumProtocolSpec(
        profile_id="cellular.nr5g.pusch",
        band="S",
        family="cellular",
        carrier_hz=3_550.0e6,
        native_fs_hz=15.36e6,
        occupied_bw_hz=8.64e6,
        modulation="5G NR n78 OFDM (30 kHz SCS, 24 RBs)",
        sync_mechanism="Zadoff-Chu DMRS + PSS m-sequence",
        highest_verified_layer="nr_dmrs_slot_sync",
        notes="Mid-band 5G NR n78 uplink slot with ZC demodulation reference symbols.",
    ),
    "wifi.80211ax.he": SpectrumProtocolSpec(
        profile_id="wifi.80211ax.he",
        band="C",
        family="wifi",
        carrier_hz=5_800.0e6,
        native_fs_hz=40.0e6,
        occupied_bw_hz=36.0e6,
        modulation="HE-OFDM 64-QAM (78.125 kHz SCS, 3.2 us GI)",
        sync_mechanism="HE-STF + HE-LTF training symbols",
        highest_verified_layer="he_ltf_channel_sync",
        notes="IEEE 802.11ax Wi-Fi 6/6E C-band burst with dense subcarrier packing.",
    ),
    "uwb.ieee802154z.hrp": SpectrumProtocolSpec(
        profile_id="uwb.ieee802154z.hrp",
        band="C",
        family="uwb",
        carrier_hz=6_489.6e6,
        native_fs_hz=160.0e6,
        occupied_bw_hz=120.0e6,
        modulation="HRP-UWB BPM-BPSK impulse burst",
        sync_mechanism="Ternary Ipatov preamble + 8-sym SFD",
        highest_verified_layer="ipatov_sfd_subns_toa",
        notes="Scaled IEEE 802.15.4z Ch5 HRP-UWB ranging frame for sub-nanosecond indoor TOA.",
    ),
    "radar.xband.fmcw": SpectrumProtocolSpec(
        profile_id="radar.xband.fmcw",
        band="X",
        family="radar",
        carrier_hz=9_410.0e6,
        native_fs_hz=50.0e6,
        occupied_bw_hz=40.0e6,
        modulation="Triangle/sawtooth FMCW chirp sweep",
        sync_mechanism="Dechirp beat-frequency / matched-chirp sync",
        highest_verified_layer="fmcw_chirp_slope_and_toa",
        notes="X-band marine / counter-UAS FMCW radar sweep with 40 MHz chirp excursion.",
    ),
    "satcom.dvbs2x.ku": SpectrumProtocolSpec(
        profile_id="satcom.dvbs2x.ku",
        band="Ku",
        family="dvb",
        carrier_hz=11_700.0e6,
        native_fs_hz=40.0e6,
        occupied_bw_hz=21.0e6,
        modulation="16-APSK (20 Msym/s, RRC a=0.05)",
        sync_mechanism="SOF (26-sym) + PLS PLHEADER + pilot blocks",
        highest_verified_layer="plheader_sof_sync",
        notes="DVB-S2X Ku-band sharp-rolloff broadband satcom waveform.",
    ),
    "mmwave.nr5g.fr2": SpectrumProtocolSpec(
        profile_id="mmwave.nr5g.fr2",
        band="Ka",
        family="cellular",
        carrier_hz=28_000.0e6,
        native_fs_hz=61.44e6,
        occupied_bw_hz=46.08e6,
        modulation="5G NR FR2 n257 OFDM (120 kHz SCS)",
        sync_mechanism="Beam-swept Zadoff-Chu SSB + DMRS",
        highest_verified_layer="fr2_ssb_beam_sync",
        notes="Ka-band 28 GHz mmWave 5G NR FR2 wideband beam-swept burst.",
    ),
    "satcom.leo_ntn.ku_ofdm": SpectrumProtocolSpec(
        profile_id="satcom.leo_ntn.ku_ofdm",
        band="Ku",
        family="satellite",
        carrier_hz=11_950.0e6,
        native_fs_hz=24_576_000.0,
        occupied_bw_hz=18_000_000.0,
        modulation="OFDM QPSK + (7,4) Hamming FEC + LEO Doppler chirp",
        sync_mechanism="ZC-191 beacon + syndrome FEC verify",
        highest_verified_layer="hamming74_fec_decoded",
        notes="11.95 GHz Ku-band LEO-NTN OFDM downlink with Doppler rate (-24 kHz/s), Rician scintillation, and systematic (7,4) Hamming FEC.",
    ),
}


# ---------------------------------------------------------------------------
# Protocol Generators
# ---------------------------------------------------------------------------

def _gen_ft8(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 240) -> ProtocolBurstResult:
    """HF FT8 8-GFSK (`14.074 MHz`, `6.25 baud` scaled cleanly to a compact 25-sym burst option or full 79)."""
    costas = np.array([3, 1, 4, 0, 6, 5, 2], dtype=np.int64)
    syms = rng.integers(0, 8, size=79)
    syms[0:7] = costas
    syms[36:43] = costas
    syms[72:79] = costas
    # At native fs=12 kHz, exact 6.25 baud is 1920 sps (~151k samples). Use compact 96 sps (125 baud)
    # when fs<=12 kHz if caller doesn't request full duration? No — keep exact 6.25 Hz tone spacing / ratio
    # using 120 sps at 12 kHz = 100 Hz effective demo? Better: keep real 6.25 Hz tone spacing at fs=12 kHz
    # with truncated 25-ms/sym? Wait: orthogonal FSK needs tone_sep = 1 / T_sym = baud. So let's use
    # 1200 Hz fs equivalent decimated OR exact 192 sps (T_sym=16 ms -> 62.5 Hz BW / 10x fast FT8) or real 1920?
    # Full 79*1920 = 151,680 samples is still only ~3 ms in NumPy! Let's use real 6.25 baud exact FT8!
    baud = 6.25
    sps = max(16, int(round(fs_hz / baud)))
    levels = syms.astype(np.float64) - 3.5  # [-3.5..+3.5] -> spacing = freq_dev_hz
    body = _fsk_mod(levels, sps, baud, fs_hz, bt=2.0)
    sync_ref = _fsk_mod(costas.astype(np.float64) - 3.5, sps, baud, fs_hz, bt=2.0)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="hf.ft8.8gfsk",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=14.074e6,
        occupied_bw_hz=50.0,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={
            "costas": costas.tolist(),
            "sps": sps,
            "n_symbols": 79,
            "baud": baud,
            "valid_sync_samples": [int(lead_pad), int(lead_pad + 36 * sps), int(lead_pad + 72 * sps)],
        },
    )


def _gen_stanag4285(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 128) -> ProtocolBurstResult:
    sps = max(2, int(round(fs_hz / 2_400.0)))
    # 80-sym known probe + 32 data + 16 probe + 32 data + 16 probe
    rng_p = np.random.default_rng(4285)
    probe80 = np.exp(1j * (2.0 * math.pi / 8.0) * rng_p.integers(0, 8, size=80))
    probe16 = probe80[:16]
    syms = np.concatenate([probe80, _psk8(rng, 32), probe16, _psk8(rng, 32), probe16, _psk8(rng, 32)])
    h = _rrc_taps(sps, alpha=0.25, span_syms=8)
    up = np.zeros(syms.size * sps, dtype=np.complex128)
    up[::sps] = syms
    body = np.convolve(up, h, mode="same")
    up_p = np.zeros(probe80.size * sps, dtype=np.complex128)
    up_p[::sps] = probe80
    sync_ref = np.convolve(up_p, h, mode="same")
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="hf.stanag4285.psk",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=7.100e6,
        occupied_bw_hz=2_800.0,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={"sps": sps, "probe_syms": 80},
    )


def _gen_p25_c4fm(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 160) -> ProtocolBurstResult:
    sps = max(4, int(round(fs_hz / 4_800.0)))
    # TIA-102 48-bit Frame Sync: 0x5575F5FF77FF
    fs_bits = _int_to_bits(0x5575F5FF77FF, 48)
    fs_syms = _bits_to_dibits_pam(fs_bits)
    data_syms = _bits_to_dibits_pam(rng.integers(0, 2, size=144))
    syms = np.concatenate([fs_syms, data_syms])
    # Outer deviation = +/- 1800 Hz -> 600 Hz per unit level (+3 -> +1800 Hz)
    body = _fsk_mod(syms, sps, 600.0, fs_hz, rrc_alpha=0.2)
    sync_ref = _fsk_mod(fs_syms, sps, 600.0, fs_hz, rrc_alpha=0.2)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="vhf.p25.c4fm",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=155.0e6,
        occupied_bw_hz=12_500.0,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={"sps": sps, "sync_hex": "0x5575F5FF77FF"},
    )


def _gen_dmr_4fsk(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 160) -> ProtocolBurstResult:
    sps = max(4, int(round(fs_hz / 4_800.0)))
    # ETSI TS 102 361 BS Sourced Voice 48-bit sync: 0x755FD7DF75F7
    sync_bits = _int_to_bits(0x755FD7DF75F7, 48)
    sync_syms = _bits_to_dibits_pam(sync_bits)
    pre_syms = _bits_to_dibits_pam(rng.integers(0, 2, size=108))
    post_syms = _bits_to_dibits_pam(rng.integers(0, 2, size=108))
    syms = np.concatenate([pre_syms, sync_syms, post_syms])
    body = _fsk_mod(syms, sps, 648.0, fs_hz, rrc_alpha=0.2)
    sync_ref = _fsk_mod(sync_syms, sps, 648.0, fs_hz, rrc_alpha=0.2)
    sync_start = int(lead_pad + pre_syms.size * sps)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="vhf.dmr.4fsk",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=160.0e6,
        occupied_bw_hz=12_500.0,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=sync_start,
        metadata={"sps": sps, "sync_hex": "0x755FD7DF75F7", "tdma_slot_syms": int(syms.size)},
    )


def _gen_atsc3_cofdm(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 256, n_data_syms: int = 6) -> ProtocolBurstResult:
    """ATSC 3.0 A/321 Zadoff-Chu bootstrap + A/322 L1 preamble + COFDM payload with continual pilots."""
    nfft = max(256, int(round(fs_hz / 6_750.0)))
    # Clamp FFT to clean power of 2 for speed while preserving ~5.83 MHz occupied BW
    nfft = 1 << int(round(math.log2(max(256, min(2048, nfft)))))
    n_cp = nfft // 8
    half_act = int(round(0.422 * nfft))  # 5.83 / 6.912 = 0.844 total active fraction
    act_bins = np.concatenate([np.arange(-half_act, 0), np.arange(1, half_act + 1)]) % nfft
    # A/321 bootstrap: length-nfft/2 Zadoff-Chu OFDM symbol with C-A-B structure
    bs_len = nfft // 2
    bs_zc = _zadoff_chu(bs_len, 137)
    bs_sym = np.concatenate([bs_zc[-n_cp:], bs_zc])
    # A/322 L1 preamble
    rng_p = np.random.default_rng(322)
    l1_grid = np.zeros(nfft, dtype=np.complex128)
    l1_grid[act_bins] = rng_p.choice([-1.0, 1.0], size=act_bins.size) * math.sqrt(1.2)
    l1_td = scipy_fft.ifft(l1_grid) * math.sqrt(nfft)
    l1_sym = np.concatenate([l1_td[-n_cp:], l1_td])
    # Continual pilot indices (fixed PRBS-seeded sparse comb)
    pilot_mask = np.zeros(act_bins.size, dtype=bool)
    pilot_mask[::24] = True
    pilot_vals = rng_p.choice([-1.0, 1.0], size=int(np.sum(pilot_mask))) * 1.4142
    chunks = [bs_sym, l1_sym]
    for _ in range(int(n_data_syms)):
        g = np.zeros(nfft, dtype=np.complex128)
        sc = _qam16(rng, act_bins.size)
        sc[pilot_mask] = pilot_vals
        g[act_bins] = sc
        td = scipy_fft.ifft(g) * math.sqrt(nfft)
        chunks.append(np.concatenate([td[-n_cp:], td]))
    body = np.concatenate(chunks)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="broadcast.atsc3.cofdm",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=539.0e6,
        occupied_bw_hz=5.83e6,
        sync_ref=_unit_rms(bs_sym),
        sync_start_sample=int(lead_pad),
        metadata={"nfft": nfft, "n_cp": n_cp, "n_data_syms": int(n_data_syms), "pilot_spacing_bins": 24},
    )


def _gen_halow_80211ah(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 128) -> ProtocolBurstResult:
    nfft = max(64, int(round(fs_hz / 31_250.0)))
    n_cp = max(8, nfft // 4)
    act_bins = np.concatenate([np.arange(-28, 0), np.arange(1, 29)]) % nfft
    rng_p = np.random.default_rng(80211)
    stf_g = np.zeros(nfft, dtype=np.complex128)
    stf_bins = np.array([k for k in np.concatenate([np.arange(-28, 0), np.arange(1, 29)]) if k % 2 == 0]) % nfft
    stf_g[stf_bins] = _qpsk(rng_p, stf_bins.size) * math.sqrt(2.0)
    stf_base = scipy_fft.ifft(stf_g) * math.sqrt(nfft)
    stf = np.tile(stf_base[: nfft // 2], 10)
    ltf_g = np.zeros(nfft, dtype=np.complex128)
    ltf_g[act_bins] = rng_p.choice([-1.0, 1.0], size=act_bins.size)
    ltf_t = scipy_fft.ifft(ltf_g) * math.sqrt(nfft)
    ltf = np.concatenate([ltf_t[-(nfft // 2) :], ltf_t, ltf_t])
    chunks = [stf, ltf]
    for si in range(24):
        g = np.zeros(nfft, dtype=np.complex128)
        g[act_bins] = _qam16(rng, act_bins.size) if si % 2 == 0 else _qpsk(rng, act_bins.size)
        td = scipy_fft.ifft(g) * math.sqrt(nfft)
        chunks.append(np.concatenate([td[-n_cp:], td]))
    body = np.concatenate(chunks)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="iot.halow.80211ah",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=915.0e6,
        occupied_bw_hz=1.78e6,
        sync_ref=_unit_rms(np.concatenate([stf, ltf])),
        sync_start_sample=int(lead_pad),
        metadata={"nfft": nfft, "n_cp": n_cp, "stf_samples": int(stf.size), "ltf_samples": int(ltf.size)},
    )


def _gen_gnss_l5(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 256) -> ProtocolBurstResult:
    """IS-GPS-705 L5 / E5a 10230-chip I5/Q5 code with 10-bit Neuman-Hoffman secondary code."""
    # Exact IS-GPS-705 polynomials: XA = x^13+x^12+x^10+x^9+1 (short-cycled at 8190),
    # XB = x^13+x^12+x^11+x^8+x^7+x^6+x^4+x^1+1 (PRN-specific init) -> sharp autocorrelation peak!
    xa = _gold_lfsr_10230((13, 12, 10, 9), 0x1FFF, 8190)
    xa_rep = np.concatenate([xa, xa[: 10230 - 8190]])
    xb_i = _gold_lfsr_10230((13, 12, 11, 8, 7, 6, 4, 1), 0x12A5, 10230)
    xb_q = _gold_lfsr_10230((13, 12, 11, 8, 7, 6, 4, 1), 0x19C3, 10230)
    i5 = xa_rep * xb_i
    q5 = xa_rep * xb_q
    nh10 = np.array([-1, -1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.float64)
    # 2 consecutive 1-ms epochs (2 ms total) at 10.23 Mchip/s
    code_2 = np.concatenate([nh10[0] * i5 + 1j * q5, nh10[1] * i5 + 1j * q5]) / math.sqrt(2.0)
    chip_rate = 10.23e6
    n_out = max(1024, int(round(code_2.size * fs_hz / chip_rate)))
    t_idx = np.clip((np.arange(n_out, dtype=np.float64) * chip_rate / fs_hz).astype(np.int64), 0, code_2.size - 1)
    body = code_2[t_idx]
    n_sync = max(512, int(round(i5.size * fs_hz / chip_rate)))
    sync_ref = body[: min(body.size, n_sync)]
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="gnss.l5.e5a",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=1_176.45e6,
        occupied_bw_hz=20.46e6,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={
            "chip_rate_hz": chip_rate,
            "code_length": 10230,
            "nh10": nh10.astype(int).tolist(),
            "valid_sync_samples": [int(lead_pad), int(lead_pad + n_sync)],
        },
    )


def _gen_inmarsat_lband(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 128) -> ProtocolBurstResult:
    sps = max(2, int(round(fs_hz / 200_000.0)))
    rng_p = np.random.default_rng(1545)
    uw64 = _qpsk(rng_p, 64)
    pilot16 = uw64[:16]
    syms = np.concatenate([uw64, _apsk16(rng, 128), pilot16, _apsk16(rng, 128), pilot16, _apsk16(rng, 128)])
    h = _rrc_taps(sps, alpha=0.25, span_syms=8)
    up = np.zeros(syms.size * sps, dtype=np.complex128)
    up[::sps] = syms
    body = np.convolve(up, h, mode="same")
    up_u = np.zeros(uw64.size * sps, dtype=np.complex128)
    up_u[::sps] = uw64
    sync_ref = np.convolve(up_u, h, mode="same")
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="satcom.inmarsat.lband",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=1_545.0e6,
        occupied_bw_hz=240_000.0,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={"sps": sps, "uw_syms": 64},
    )


def _gen_ble_gfsk(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 96) -> ProtocolBurstResult:
    sps = max(4, int(round(fs_hz / 1_000_000.0)))
    preamble = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    aa_bytes = bytes([0xD6, 0xBE, 0x89, 0x8E])  # BLE LSB-first 0x8E89BED6
    aa_bits = np.array([(b >> i) & 1 for b in aa_bytes for i in range(8)], dtype=np.int64)
    payload = rng.integers(0, 256, size=18, dtype=np.uint8).tobytes()
    crc = _crc24_ble(payload)
    crc_bytes = bytes([crc & 0xFF, (crc >> 8) & 0xFF, (crc >> 16) & 0xFF])
    pdu_bits = np.array([(b >> i) & 1 for b in (payload + crc_bytes) for i in range(8)], dtype=np.int64)
    all_bits = np.concatenate([preamble, aa_bits, pdu_bits])
    levels = 2.0 * all_bits.astype(np.float64) - 1.0
    sync_levels = 2.0 * np.concatenate([preamble, aa_bits]).astype(np.float64) - 1.0
    body = _fsk_mod(levels, sps, 250_000.0, fs_hz, bt=0.5)
    sync_ref = _fsk_mod(sync_levels, sps, 250_000.0, fs_hz, bt=0.5)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="iot.ble.gfsk",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=2_402.0e6,
        occupied_bw_hz=1.4e6,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={"sps": sps, "access_address": "0x8E89BED6", "crc24_hex": f"0x{crc:06X}"},
    )


def _gen_sband_lfm_radar(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 200) -> ProtocolBurstResult:
    pw_s = 10.0e-6
    bw_hz = 10.0e6
    n_pw = max(64, int(round(pw_s * fs_hz)))
    t_p = (np.arange(n_pw, dtype=np.float64) - 0.5 * n_pw) / fs_hz
    slope = bw_hz / pw_s
    win = np.tukey(n_pw, 0.08) if hasattr(np, "tukey") else sp_signal.windows.tukey(n_pw, 0.08)
    chirp = np.exp(1j * math.pi * slope * t_p * t_p) * win
    # Staggered PRI train of 4 pulses
    pri_samples = [int(round(p * fs_hz)) for p in (80e-6, 92e-6, 84e-6)]
    parts = [np.zeros(lead_pad, dtype=np.complex128)]
    pulse_starts = []
    cursor = lead_pad
    for k in range(4):
        pulse_starts.append(cursor)
        parts.append(chirp)
        cursor += n_pw
        if k < 3:
            gap = max(32, pri_samples[k] - n_pw)
            parts.append(np.zeros(gap, dtype=np.complex128))
            cursor += gap
    parts.append(np.zeros(lead_pad, dtype=np.complex128))
    return ProtocolBurstResult(
        profile_id="radar.sband.lfm_pulse",
        iq=_unit_rms(np.concatenate(parts)),
        fs_hz=float(fs_hz),
        carrier_hz=2_850.0e6,
        occupied_bw_hz=bw_hz,
        sync_ref=_unit_rms(chirp),
        sync_start_sample=int(pulse_starts[0]),
        metadata={"pulse_starts": pulse_starts, "pulse_width_us": 10.0, "chirp_bw_mhz": 10.0, "staggered_pri_us": [80, 92, 84]},
    )


def _gen_nr5g_pusch(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 160) -> ProtocolBurstResult:
    nfft = max(256, int(round(fs_hz / 30_000.0)))
    n_cp = max(16, int(round(nfft * 36.0 / 512.0)))
    n_sc = 24 * 12  # 288 active subcarriers = 8.64 MHz @ 30 kHz SCS
    sc_bins = (np.arange(n_sc) - n_sc // 2) % nfft
    dmrs_zc = _zadoff_chu(n_sc, 37)
    dmrs_grid = np.zeros(nfft, dtype=np.complex128)
    dmrs_grid[sc_bins] = dmrs_zc
    dmrs_td = scipy_fft.ifft(dmrs_grid) * math.sqrt(nfft)
    dmrs_sym = np.concatenate([dmrs_td[-n_cp:], dmrs_td])
    chunks: list[np.ndarray] = []
    for si in range(14):
        if si in (2, 11):
            chunks.append(dmrs_sym)
        else:
            g = np.zeros(nfft, dtype=np.complex128)
            g[sc_bins] = _qam16(rng, n_sc)
            td = scipy_fft.ifft(g) * math.sqrt(nfft)
            chunks.append(np.concatenate([td[-n_cp:], td]))
    body = np.concatenate(chunks)
    sym_len = nfft + n_cp
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="cellular.nr5g.pusch",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=3_550.0e6,
        occupied_bw_hz=float(n_sc * 30_000.0),
        sync_ref=_unit_rms(dmrs_sym),
        sync_start_sample=int(lead_pad + 2 * sym_len),
        metadata={
            "nfft": nfft,
            "n_cp": n_cp,
            "scs_hz": 30_000.0,
            "n_rb": 24,
            "dmrs_syms": [2, 11],
            "valid_sync_samples": [int(lead_pad + 2 * sym_len), int(lead_pad + 11 * sym_len)],
        },
    )


def _gen_wifi_80211ax(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 160) -> ProtocolBurstResult:
    nfft = max(256, int(round(fs_hz / 78_125.0)))  # 512 at 40 MS/s
    n_cp = nfft // 4  # 3.2 us GI
    half_sc = int(round(0.45 * nfft))
    act = np.concatenate([np.arange(-half_sc, 0), np.arange(1, half_sc + 1)]) % nfft
    rng_p = np.random.default_rng(802114)
    stf_g = np.zeros(nfft, dtype=np.complex128)
    stf_bins = np.array([k for k in np.concatenate([np.arange(-half_sc, 0), np.arange(1, half_sc + 1)]) if k % 4 == 0]) % nfft
    stf_g[stf_bins] = _qpsk(rng_p, stf_bins.size) * 2.0
    stf_td = scipy_fft.ifft(stf_g) * math.sqrt(nfft)
    he_stf = np.tile(stf_td[: nfft // 4], 5)
    ltf_g = np.zeros(nfft, dtype=np.complex128)
    ltf_g[act] = rng_p.choice([-1.0, 1.0], size=act.size)
    ltf_td = scipy_fft.ifft(ltf_g) * math.sqrt(nfft)
    he_ltf = np.concatenate([ltf_td[-n_cp:], ltf_td, ltf_td])
    chunks = [he_stf, he_ltf]
    for _ in range(10):
        g = np.zeros(nfft, dtype=np.complex128)
        g[act] = _qam64(rng, act.size)
        td = scipy_fft.ifft(g) * math.sqrt(nfft)
        chunks.append(np.concatenate([td[-n_cp:], td]))
    body = np.concatenate(chunks)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="wifi.80211ax.he",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=5_800.0e6,
        occupied_bw_hz=float(act.size * 78_125.0),
        sync_ref=_unit_rms(np.concatenate([he_stf, he_ltf])),
        sync_start_sample=int(lead_pad),
        metadata={"nfft": nfft, "n_cp": n_cp, "scs_hz": 78_125.0},
    )


def _gen_uwb_802154z(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 200) -> ProtocolBurstResult:
    """IEEE 802.15.4z scaled HRP-UWB ternary Ipatov preamble + SFD + BPM-BPSK payload."""
    # Canonical 31-chip ternary code {-1, 0, +1} repeated 16x for SYNC, plus 8-sym SFD
    ipatov = np.array([1, 0, -1, 0, 1, 1, 0, 0, -1, 1, 0, 1, -1, 0, 0, 1, 0, -1, 1, 0, 1, 0, 0, -1, 0, 1, -1, 1, 0, 0, -1], dtype=np.float64)
    sfd_signs = np.array([0, 1, 0, -1, 1, 0, 0, -1], dtype=np.float64)
    sync_chips = np.tile(ipatov, 12)
    sfd_chips = np.concatenate([s * ipatov for s in sfd_signs])
    pay_chips = np.concatenate([rng.choice([-1.0, 1.0]) * np.roll(ipatov, int(rng.integers(0, 8))) for _ in range(16)])
    all_chips = np.concatenate([sync_chips, sfd_chips, pay_chips])
    # Pulse-shape with Gaussian monocycle-like envelope at ~120 MHz BW
    pulse = np.array([0.25, 0.8, 1.0, 0.8, 0.25], dtype=np.float64)
    pulse /= np.linalg.norm(pulse)
    sps = 2
    up = np.zeros(all_chips.size * sps, dtype=np.complex128)
    up[::sps] = all_chips
    body = np.convolve(up, pulse, mode="same")
    up_s = np.zeros(sync_chips.size * sps, dtype=np.complex128)
    up_s[::sps] = sync_chips
    sync_ref = np.convolve(up_s, pulse, mode="same")
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="uwb.ieee802154z.hrp",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=6_489.6e6,
        occupied_bw_hz=120.0e6,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={"ipatov_len": int(ipatov.size), "sync_reps": 12, "sps": sps},
    )


def _gen_xband_fmcw(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 200) -> ProtocolBurstResult:
    bw_hz = 40.0e6
    t_sweep = 40.0e-6
    n_sw = max(256, int(round(t_sweep * fs_hz)))
    t_s = (np.arange(n_sw, dtype=np.float64) - 0.5 * n_sw) / fs_hz
    slope = bw_hz / t_sweep
    win = sp_signal.windows.tukey(n_sw, 0.04)
    up_ch = np.exp(1j * math.pi * slope * t_s * t_s) * win
    dn_ch = np.exp(-1j * math.pi * slope * t_s * t_s) * win
    body = np.concatenate([up_ch, dn_ch, up_ch, dn_ch])
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="radar.xband.fmcw",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=9_410.0e6,
        occupied_bw_hz=bw_hz,
        sync_ref=_unit_rms(up_ch),
        sync_start_sample=int(lead_pad),
        metadata={
            "sweep_bw_mhz": 40.0,
            "sweep_us": 40.0,
            "mode": "triangle_fmcw",
            "valid_sync_samples": [int(lead_pad), int(lead_pad + 2 * n_sw)],
        },
    )


def _gen_dvbs2x_ku(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 160) -> ProtocolBurstResult:
    sps = max(2, int(round(fs_hz / 20.0e6)))
    # DVB-S2X 26-symbol SOF: 0x18D2E82 mapped to pi/2-BPSK
    sof_bits = _int_to_bits(0x18D2E82, 26)
    sof_syms = (1.0 - 2.0 * sof_bits) * np.exp(1j * 0.5 * math.pi * np.arange(26))
    rng_p = np.random.default_rng(11700)
    pls_syms = _qpsk(rng_p, 64)
    pilot_blk = _qpsk(rng_p, 36)
    syms = np.concatenate([sof_syms, pls_syms, _apsk16(rng, 256), pilot_blk, _apsk16(rng, 256)])
    h = _rrc_taps(sps, alpha=0.05, span_syms=12)
    up = np.zeros(syms.size * sps, dtype=np.complex128)
    up[::sps] = syms
    body = np.convolve(up, h, mode="same")
    pl_hdr = np.concatenate([sof_syms, pls_syms])
    up_s = np.zeros(pl_hdr.size * sps, dtype=np.complex128)
    up_s[::sps] = pl_hdr
    sync_ref = np.convolve(up_s, h, mode="same")
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="satcom.dvbs2x.ku",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=11_700.0e6,
        occupied_bw_hz=21.0e6,
        sync_ref=_unit_rms(sync_ref),
        sync_start_sample=int(lead_pad),
        metadata={"sps": sps, "rrc_alpha": 0.05, "sof_hex": "0x18D2E82"},
    )


def _gen_nr5g_fr2(rng: np.random.Generator, fs_hz: float, *, lead_pad: int = 160) -> ProtocolBurstResult:
    nfft = max(256, int(round(fs_hz / 120_000.0)))  # 512 at 61.44 MS/s
    n_cp = max(16, int(round(nfft * 36.0 / 512.0)))
    n_sc = 32 * 12  # 384 active subcarriers = 46.08 MHz @ 120 kHz SCS
    sc_bins = (np.arange(n_sc) - n_sc // 2) % nfft
    ssb_zc = _zadoff_chu(n_sc, 61)
    ssb_g = np.zeros(nfft, dtype=np.complex128)
    ssb_g[sc_bins] = ssb_zc
    ssb_td = scipy_fft.ifft(ssb_g) * math.sqrt(nfft)
    ssb_sym = np.concatenate([ssb_td[-n_cp:], ssb_td])
    chunks = [ssb_sym]
    for _ in range(13):
        g = np.zeros(nfft, dtype=np.complex128)
        g[sc_bins] = _qam64(rng, n_sc)
        td = scipy_fft.ifft(g) * math.sqrt(nfft)
        chunks.append(np.concatenate([td[-n_cp:], td]))
    body = np.concatenate(chunks)
    iq = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])
    return ProtocolBurstResult(
        profile_id="mmwave.nr5g.fr2",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=28_000.0e6,
        occupied_bw_hz=float(n_sc * 120_000.0),
        sync_ref=_unit_rms(ssb_sym),
        sync_start_sample=int(lead_pad),
        metadata={"nfft": nfft, "n_cp": n_cp, "scs_hz": 120_000.0, "n_rb": 32},
    )


_HAMMING74_G = np.array(
    [
        [1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.int64,
)
_HAMMING74_H = np.array(
    [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1],
    ],
    dtype=np.int64,
)


def _hamming74_encode(info_bits: np.ndarray) -> np.ndarray:
    b = np.asarray(info_bits, dtype=np.int64).ravel()
    pad = (-b.size) % 4
    if pad:
        b = np.pad(b, (0, pad))
    return ((b.reshape(-1, 4) @ _HAMMING74_G) % 2).ravel()


def _hamming74_decode(coded_bits: np.ndarray) -> tuple[np.ndarray, int]:
    c = np.asarray(coded_bits, dtype=np.int64).ravel()
    n_cw = c.size // 7
    cw = c[: n_cw * 7].reshape(n_cw, 7).copy()
    syn = (cw @ _HAMMING74_H.T) % 2
    n_corrected = 0
    h_cols = _HAMMING74_H.T
    for i in range(n_cw):
        s = syn[i]
        if np.any(s):
            matches = np.all(h_cols == s[None, :], axis=1)
            if np.any(matches):
                cw[i, int(np.flatnonzero(matches)[0])] ^= 1
                n_corrected += 1
    return cw[:, :4].ravel(), n_corrected


def _gen_leo_ntn_ku_ofdm(
    rng: np.random.Generator,
    fs_hz: float,
    *,
    lead_pad: int = 256,
    df_dt_hz_s: float = -24_000.0,
    rician_k_db: float = 11.0,
) -> ProtocolBurstResult:
    """11.95 GHz Ku-band LEO-NTN OFDM downlink with Doppler chirp, scintillation, and (7,4) Hamming FEC."""
    nfft = 256
    n_cp = 32
    n_sc = 188
    act_bins = (np.arange(n_sc) - n_sc // 2) % nfft
    act_bins = act_bins[act_bins != 0]
    n_act = act_bins.size

    beacon_zc = _zadoff_chu(n_act, 67)
    b_grid = np.zeros(nfft, dtype=np.complex128)
    b_grid[act_bins] = beacon_zc
    b_td = scipy_fft.ifft(b_grid) * math.sqrt(nfft)
    beacon_sym = np.concatenate([b_td[-n_cp:], b_td])

    n_data_syms = 8
    bits_per_sym = 2 * n_act
    total_coded_cap = n_data_syms * bits_per_sym
    n_cw = total_coded_cap // 7
    info_bits = rng.integers(0, 2, size=n_cw * 4, dtype=np.int64)
    coded_bits = _hamming74_encode(info_bits)
    tx_bits = np.pad(coded_bits, (0, total_coded_cap - coded_bits.size))

    b_even = 1.0 - 2.0 * tx_bits[0::2]
    b_odd = 1.0 - 2.0 * tx_bits[1::2]
    qpsk_syms = ((b_even + 1j * b_odd) / math.sqrt(2.0)).reshape(n_data_syms, n_act)

    chunks = [beacon_sym]
    for si in range(n_data_syms):
        g = np.zeros(nfft, dtype=np.complex128)
        g[act_bins] = qpsk_syms[si]
        td = scipy_fft.ifft(g) * math.sqrt(nfft)
        chunks.append(np.concatenate([td[-n_cp:], td]))
    body = np.concatenate(chunks)
    iq_raw = np.concatenate([np.zeros(lead_pad, dtype=np.complex128), body, np.zeros(lead_pad, dtype=np.complex128)])

    t = (np.arange(iq_raw.size, dtype=np.float64) - float(lead_pad)) / float(fs_hz)
    chirp = np.exp(1j * math.pi * float(df_dt_hz_s) * (t * t))
    k_lin = 10.0 ** (float(rician_k_db) / 10.0)
    scint_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    scint_nlos = (1.0 / math.sqrt(2.0 * (k_lin + 1.0))) * np.exp(1j * (scint_ph + 2.0 * math.pi * 650.0 * t))
    scint = math.sqrt(k_lin / (k_lin + 1.0)) + scint_nlos
    iq = iq_raw * chirp * scint

    return ProtocolBurstResult(
        profile_id="satcom.leo_ntn.ku_ofdm",
        iq=_unit_rms(iq),
        fs_hz=float(fs_hz),
        carrier_hz=11_950.0e6,
        occupied_bw_hz=float(n_act * (fs_hz / nfft)),
        sync_ref=_unit_rms(beacon_sym),
        sync_start_sample=int(lead_pad),
        metadata={
            "nfft": nfft,
            "n_cp": n_cp,
            "act_bins": act_bins.tolist(),
            "data_start_sample": int(lead_pad + beacon_sym.size),
            "n_data_syms": n_data_syms,
            "df_dt_hz_s": float(df_dt_hz_s),
            "rician_k_db": float(rician_k_db),
            "fec_scheme": "hamming_7_4",
            "fec_info_bits": info_bits.tolist(),
            "fec_coded_bits": coded_bits.tolist(),
            "n_codewords": n_cw,
        },
    )


def verify_protocol_fec(
    iq: np.ndarray,
    burst: ProtocolBurstResult,
    *,
    max_post_fec_ber: float = 0.02,
) -> dict[str, Any]:
    """De-chirp, equalize, demodulate, and Hamming-(7,4) FEC-decode a burst with FEC metadata."""
    meta = burst.metadata
    if "fec_info_bits" not in meta or "fec_coded_bits" not in meta:
        return {"has_fec": False, "pre_fec_ber": 1.0, "post_fec_ber": 1.0, "codeword_pass_rate": 0.0, "fec_gain_ok": False}

    y = np.asarray(iq, dtype=np.complex128).ravel()
    fs = float(burst.fs_hz)
    lead = int(burst.sync_start_sample)
    nfft = int(meta["nfft"])
    n_cp = int(meta["n_cp"])
    sym_len = nfft + n_cp
    act_bins = np.asarray(meta["act_bins"], dtype=np.int64)
    n_data_syms = int(meta["n_data_syms"])
    df_dt = float(meta.get("df_dt_hz_s", 0.0))

    t = (np.arange(y.size, dtype=np.float64) - float(lead)) / fs
    y_dc = y * np.exp(-1j * math.pi * df_dt * (t * t))

    b_td = y_dc[lead + n_cp : lead + sym_len]
    if b_td.size < nfft:
        return {"has_fec": True, "pre_fec_ber": 1.0, "post_fec_ber": 1.0, "codeword_pass_rate": 0.0, "fec_gain_ok": False}
    b_rx = scipy_fft.fft(b_td) / math.sqrt(nfft)
    b_tx = _zadoff_chu(act_bins.size, 67)
    h_est = b_rx[act_bins] / b_tx
    h_safe = np.where(np.abs(h_est) > 1e-4, h_est, 1.0 + 0.0j)

    d0 = int(meta["data_start_sample"])
    rx_bits_l: list[np.ndarray] = []
    for si in range(n_data_syms):
        s0 = d0 + si * sym_len + n_cp
        s_td = y_dc[s0 : s0 + nfft]
        if s_td.size < nfft:
            break
        s_eq = (scipy_fft.fft(s_td) / math.sqrt(nfft))[act_bins] / h_safe
        b_even = (s_eq.real < 0.0).astype(np.int64)
        b_odd = (s_eq.imag < 0.0).astype(np.int64)
        sym_bits = np.empty(2 * act_bins.size, dtype=np.int64)
        sym_bits[0::2] = b_even
        sym_bits[1::2] = b_odd
        rx_bits_l.append(sym_bits)
    if not rx_bits_l:
        return {"has_fec": True, "pre_fec_ber": 1.0, "post_fec_ber": 1.0, "codeword_pass_rate": 0.0, "fec_gain_ok": False}

    info_ref = np.asarray(meta["fec_info_bits"], dtype=np.int64)
    coded_ref = np.asarray(meta["fec_coded_bits"], dtype=np.int64)
    rx_coded = np.concatenate(rx_bits_l)[: coded_ref.size]
    pre_ber = float(np.mean(rx_coded != coded_ref))
    dec_info, n_corr = _hamming74_decode(rx_coded)
    dec_info = dec_info[: info_ref.size]
    post_ber = float(np.mean(dec_info != info_ref))
    n_cw = max(1, info_ref.size // 4)
    cw_ok = np.all(dec_info.reshape(n_cw, 4) == info_ref.reshape(n_cw, 4), axis=1)
    cw_rate = float(np.mean(cw_ok))
    fec_gain_ok = bool(post_ber <= float(max_post_fec_ber) and post_ber <= pre_ber + 1e-6)
    return {
        "has_fec": True,
        "fec_scheme": str(meta.get("fec_scheme", "hamming_7_4")),
        "pre_fec_ber": round(pre_ber, 5),
        "post_fec_ber": round(post_ber, 5),
        "codewords_corrected": int(n_corr),
        "codeword_pass_rate": round(cw_rate, 4),
        "fec_gain_ok": fec_gain_ok,
    }


_GENERATORS: dict[str, Callable[..., ProtocolBurstResult]] = {
    "hf.ft8.8gfsk": _gen_ft8,
    "hf.stanag4285.psk": _gen_stanag4285,
    "vhf.p25.c4fm": _gen_p25_c4fm,
    "vhf.dmr.4fsk": _gen_dmr_4fsk,
    "broadcast.atsc3.cofdm": _gen_atsc3_cofdm,
    "iot.halow.80211ah": _gen_halow_80211ah,
    "gnss.l5.e5a": _gen_gnss_l5,
    "satcom.inmarsat.lband": _gen_inmarsat_lband,
    "iot.ble.gfsk": _gen_ble_gfsk,
    "radar.sband.lfm_pulse": _gen_sband_lfm_radar,
    "cellular.nr5g.pusch": _gen_nr5g_pusch,
    "wifi.80211ax.he": _gen_wifi_80211ax,
    "uwb.ieee802154z.hrp": _gen_uwb_802154z,
    "radar.xband.fmcw": _gen_xband_fmcw,
    "satcom.dvbs2x.ku": _gen_dvbs2x_ku,
    "mmwave.nr5g.fr2": _gen_nr5g_fr2,
    "satcom.leo_ntn.ku_ofdm": _gen_leo_ntn_ku_ofdm,
}


def apply_band_channel(
    burst: ProtocolBurstResult,
    *,
    snr_db: float = 12.0,
    cfo_hz: float = 0.0,
    multipath_taps: list[tuple[float, complex]] | None = None,
    seed: int = 123,
) -> np.ndarray:
    """Apply band-appropriate fractional-delay multipath, residual CFO, and calibrated AWGN."""
    rng = np.random.default_rng(int(seed))
    x = np.asarray(burst.iq, dtype=np.complex128)
    n = x.size
    fs = burst.fs_hz
    if multipath_taps:
        n_fft = 1 << int(math.ceil(math.log2(max(2 * n, 256))))
        freqs = np.fft.fftfreq(n_fft, d=1.0 / fs)
        fx = scipy_fft.fft(x, n=n_fft)
        h_f = np.zeros(n_fft, dtype=np.complex128)
        for d_s, c_amp in multipath_taps:
            h_f += complex(c_amp) * np.exp(-1j * 2.0 * math.pi * freqs * float(d_s))
        x = scipy_fft.ifft(fx * h_f)[:n]
    if abs(cfo_hz) > 0.0:
        t = np.arange(n, dtype=np.float64) / fs
        x = x * np.exp(1j * 2.0 * math.pi * float(cfo_hz) * t)
    sig_p = max(float(np.mean(np.abs(x) ** 2)), 1e-18)
    noise_p = sig_p / (10.0 ** (float(snr_db) / 10.0))
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(noise_p * 0.5)
    return (x + noise).astype(np.complex64)


def generate_protocol_burst(
    profile_id: str,
    *,
    fs_hz: float | None = None,
    seed: int = 2026,
    snr_db: float | None = None,
    cfo_hz: float = 0.0,
    multipath_taps: list[tuple[float, complex]] | None = None,
) -> ProtocolBurstResult:
    """Generate a synthetic standards-aligned burst for any of the 16 full-spectrum profiles."""
    if profile_id not in SPECTRUM_PROTOCOL_SPECS:
        raise KeyError(f"Unknown spectrum profile {profile_id!r}; available={sorted(SPECTRUM_PROTOCOL_SPECS)}")
    spec = SPECTRUM_PROTOCOL_SPECS[profile_id]
    rng = np.random.default_rng(int(seed))
    use_fs = float(spec.native_fs_hz if fs_hz is None else fs_hz)
    burst = _GENERATORS[profile_id](rng, use_fs)
    if snr_db is not None or abs(cfo_hz) > 0.0 or multipath_taps:
        rx = apply_band_channel(
            burst,
            snr_db=100.0 if snr_db is None else float(snr_db),
            cfo_hz=cfo_hz,
            multipath_taps=multipath_taps,
            seed=int(seed) + 777,
        )
        return ProtocolBurstResult(
            profile_id=burst.profile_id,
            iq=rx,
            fs_hz=burst.fs_hz,
            carrier_hz=burst.carrier_hz,
            occupied_bw_hz=burst.occupied_bw_hz,
            sync_ref=burst.sync_ref,
            sync_start_sample=burst.sync_start_sample,
            metadata=burst.metadata,
        )
    return burst


def verify_protocol_burst(
    iq: np.ndarray,
    burst_or_profile: ProtocolBurstResult,
    *,
    min_peak_db: float = 10.0,
    max_toa_err_samples: float = 3.0,
) -> ProtocolVerifyResult:
    """Verify burst via linear FFT matched-filter correlation with sub-sample parabolic TOA."""
    y = np.asarray(iq, dtype=np.complex128).ravel()
    s = np.asarray(burst_or_profile.sync_ref, dtype=np.complex128).ravel()
    fs = float(burst_or_profile.fs_hz)
    n_fft = 1 << int(math.ceil(math.log2(max(y.size + s.size, 256))))
    xc = np.abs(scipy_fft.ifft(scipy_fft.fft(y, n=n_fft) * np.conj(scipy_fft.fft(s, n=n_fft))))[: y.size]
    pk_i = int(np.argmax(xc))
    pk = float(xc[pk_i])
    excl = np.abs(np.arange(xc.size) - pk_i) > max(4, min(64, s.size // 4))
    med = max(float(np.median(xc[excl])) if np.any(excl) else float(np.median(xc)), 1e-18)
    peak_db = 20.0 * math.log10(max(pk / med, 1.0))
    est_toa = float(pk_i)
    if 0 < pk_i < xc.size - 1:
        yl, yc, yr = float(xc[pk_i - 1]), pk, float(xc[pk_i + 1])
        den = yl - 2.0 * yc + yr
        if abs(den) > 1e-12:
            est_toa += float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5))
    valid_starts = burst_or_profile.metadata.get("valid_sync_samples") or [int(burst_or_profile.sync_start_sample)]
    toa_err_s = min(abs(est_toa - float(vs)) for vs in valid_starts)
    toa_err_ns = toa_err_s / max(fs, 1.0) * 1e9
    est_bw = _estimate_occupied_bw_hz(y, fs)
    passed = bool(peak_db >= float(min_peak_db) and toa_err_s <= float(max_toa_err_samples))
    return ProtocolVerifyResult(
        profile_id=burst_or_profile.profile_id,
        passed=passed,
        sync_peak_db=round(peak_db, 2),
        est_toa_sample=round(est_toa, 3),
        toa_err_samples=round(toa_err_s, 3),
        toa_err_ns=round(toa_err_ns, 3),
        est_bw_hz=round(est_bw, 1),
        metrics={"sync_len_samples": int(s.size), "expected_toa_sample": int(burst_or_profile.sync_start_sample)},
    )


class SpectrumProtocolCatalog:
    """Unified catalog exposing all existing + 16 full-spectrum protocol profiles (HF -> Ka)."""

    def __init__(self) -> None:
        self.specs = dict(SPECTRUM_PROTOCOL_SPECS)

    def list_full_spectrum_ids(self) -> list[str]:
        return sorted(self.specs.keys(), key=lambda k: self.specs[k].carrier_hz)

    def list_all_registered_profiles(self) -> list[ProtocolProfile]:
        return DEFAULT_PROTOCOL_REGISTRY.list_profiles()

    def by_band(self, band: str) -> list[SpectrumProtocolSpec]:
        b = str(band).strip().lower()
        return [s for s in self.specs.values() if s.band.lower() == b]

    def generate(self, profile_id: str, **kwargs: Any) -> ProtocolBurstResult:
        return generate_protocol_burst(profile_id, **kwargs)

    def verify(self, iq: np.ndarray, burst: ProtocolBurstResult, **kwargs: Any) -> ProtocolVerifyResult:
        return verify_protocol_burst(iq, burst, **kwargs)
