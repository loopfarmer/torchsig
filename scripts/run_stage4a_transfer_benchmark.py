#!/usr/bin/env python3
"""Stage 4a Early Real-IQ Transfer Gate Benchmark (AM/USB/LSB + Chicago MW AM).

Compares four strictly matched synthetic training arms (equal sample counts and
matching model/training schedule across three seeds):
  - Arm A: Legacy ``torchsig.signals.builders.am.am_modulator`` + AWGN + CFO.
  - Arm B: Stateful continuous ``AMBroadcastEmitter`` + synthetic noise/tone audio,
           materialized via ``SessionRenderer`` -> ``SessionMaterializer`` -> ``SessionWindowDataset``.
  - Arm C: Same session pipeline as Arm B, replacing noise/tones with
           ``FormantSpeechProgramSource`` (vocal-tract formants, syllables, pauses).
  - Arm F0: Full session engine stack (Arm C + ``AnalyticalChannelProvider`` multipath
           propagation via ``ChannelRenderer`` + ``ReceiverChain`` with thermal noise,
           LNA soft compression, CFO, phase noise, IQ imbalance, causal AGC, and 12-bit ADC).

Evaluates blind (zero training on real captures) against:
  1. ``panoradio_hf_subset.npz`` (real HF AM/USB/LSB over SNR 5..25 dB):
     reports sign-invariant AM-vs-SSB Macro-F1, Raw 3-way Macro-F1,
     conjugate-aligned 3-way Macro-F1 (documented empirical Panoradio IQ sign convention),
     and paired bootstrap 95% CIs across sequential arm deltas.
  2. ``chicago_am_slice.sigmf`` (real RTL-SDR V3 Q-branch MW AM stations):
     reports AM Broadcast Recall across strong channelized MW stations (670..1650 kHz).
  3. 5-fold cross-validated Classifier Two-Sample Test (C2ST) AUROC measuring
     domain discriminability between each synthetic arm and real Panoradio / Chicago IQ.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import signal as sp_signal
from torch import nn
from torch.utils.data import DataLoader

from torchsig.content.sources import AudioSourceProtocol, FormantSpeechProgramSource
from torchsig.datasets.sessions import (
    SessionMaterializationItem,
    SessionMaterializer,
    SessionWindowDataset,
)
from torchsig.geo.channels.analytical import AnalyticalChannelProvider, PlanarReflector
from torchsig.geo.channels.base import EndpointPose, PathTable, SceneManifest
from torchsig.geo.channels.renderer import ChannelRenderer
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import PowerPlane, thermal_noise_power_watts
from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig
from torchsig.signals.builders.am import am_modulator

CLASSES: tuple[str, ...] = ("am", "usb", "lsb")
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
SAMPLE_RATE_HZ = 6000.0
WINDOW_SAMPLES = 2048
SEEDS: tuple[int, ...] = (101, 202, 303)
import os
DEFAULT_PANORADIO = Path(os.environ.get("TORCHSIG_OPEN_IQ_ROOT", "data/open_iq_bench")) / "panoradio_hf_subset.npz"
DEFAULT_CHICAGO_DATA = Path(os.environ.get("TORCHSIG_OPEN_IQ_ROOT", "data/open_iq_bench")) / "chicago_am_slice.sigmf-data"


# ---------------------------------------------------------------------------
# Auxiliary deterministic sources, link appliers, and AWGN+CFO baseline RX
# ---------------------------------------------------------------------------


class _NoiseToneAudioSource(AudioSourceProtocol):
    """Sample-indexed bandlimited noise + tonal audio source for Arm B ablation."""

    def __init__(self, *, sample_rate_hz: int = 12_000, duration_s: float = 5.0, seed: int = 0) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.channels = 1
        self.total_frames = round(duration_s * self.sample_rate_hz)
        self.seed = int(seed)

    def read_frames(self, start_frame: int, num_frames: int) -> np.ndarray:
        """Synthesize continuous deterministic colored noise + tones per block."""
        rng = np.random.default_rng((self.seed * 1_000_003 + 7919) & 0xFFFFFFFF)
        # Render stationary random-phase multitone spectrum keyed deterministically by seed
        # so arbitrary start_frame calls align cleanly with absolute sample phase.
        n_tones = 48
        freqs = rng.uniform(250.0, 2650.0, size=n_tones)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_tones)
        amps = rng.rayleigh(scale=1.0 / math.sqrt(n_tones), size=n_tones)
        idx = np.arange(start_frame, start_frame + num_frames, dtype=np.float64)
        t = idx / float(self.sample_rate_hz)
        sig = np.sum(amps[:, None] * np.sin(2.0 * np.pi * freqs[:, None] * t[None, :] + phases[:, None]), axis=0)
        sig = 0.55 * sig / max(1e-6, float(np.sqrt(np.mean(amps * amps * 0.5)) * 2.5))
        return sig.astype(np.float32)[:, None]


class _ChannelLinkApplier:
    """Stateful PathTable link applier scaling TX IQ into calibrated antenna Volts."""

    def __init__(
        self,
        path_table: PathTable,
        tx_id: str,
        rx_id: str,
        sample_rate_hz: float,
        scale_gain: float,
    ) -> None:
        self.path_table = path_table
        self.tx_id = tx_id
        self.rx_id = rx_id
        self.scale_gain = float(scale_gain)
        self.renderer = ChannelRenderer(sample_rate_hz, num_taps=63)

    def process(self, iq: np.ndarray, *, start_sample: int = 0) -> np.ndarray:
        """Apply calibrated path scale and fractional-delay multipath echoes."""
        _ = start_sample
        prop = self.renderer.apply(iq, self.path_table, tx_id=self.tx_id, rx_id=self.rx_id)
        return (prop.astype(np.complex128) * self.scale_gain).astype(np.complex64)

    def snapshot(self) -> dict[str, Any]:
        return self.renderer.snapshot()

    def restore(self, state: dict[str, Any]) -> None:
        self.renderer.restore(state)


@dataclass
class _SimpleRxOutput:
    iq: np.ndarray
    power_plane: str = PowerPlane.POST_AGC_BASEBAND.value
    clipped_fraction: float = 0.0


class _AwgnCfoRxProcessor:
    """Simple stateful CFO + AWGN processor for Arms B and C (no multipath/RF hardware)."""

    def __init__(self, sample_rate_hz: float, cfo_hz: float, snr_db: float, seed: int) -> None:
        self.sample_rate_hz = float(sample_rate_hz)
        self.cfo_hz = float(cfo_hz)
        self.snr_db = float(snr_db)
        self.seed = int(seed)
        self._acc = PhaseAccumulator(0.0)

    def process(self, antenna_mix_iq: np.ndarray, *, block_index: int = 0) -> _SimpleRxOutput:
        iq = np.asarray(antenna_mix_iq, dtype=np.complex128)
        n = iq.size
        if abs(self.cfo_hz) > 0.0 and n > 0:
            iq = iq * self._acc.advance_complex(n, self.cfo_hz, self.sample_rate_hz, dtype=np.complex128)
        sig_p = max(1e-12, float(np.mean(iq.real * iq.real + iq.imag * iq.imag)))
        noise_p = sig_p / (10.0 ** (self.snr_db / 10.0))
        sigma = math.sqrt(0.5 * noise_p)
        rng = np.random.default_rng(derive_seed(self.seed, "awgn_rx", "rx0", block_index))
        noise = rng.normal(0.0, sigma, size=n) + 1j * rng.normal(0.0, sigma, size=n)
        return _SimpleRxOutput(iq=(iq + noise).astype(np.complex64))

    def snapshot(self) -> dict[str, Any]:
        return {"acc": self._acc.snapshot()}

    def restore(self, state: dict[str, Any]) -> None:
        self._acc.restore(state["acc"])


# ---------------------------------------------------------------------------
# Dataset Synthesis (Arms A, B, C, F0) & Real IQ Loading
# ---------------------------------------------------------------------------


def _normalize_iq_windows(iq: np.ndarray) -> np.ndarray:
    """Normalize complex IQ windows strictly to unit RMS without stripping carrier DC."""
    arr = np.asarray(iq, dtype=np.complex64)
    rms = np.sqrt(np.mean(np.abs(arr) ** 2, axis=-1, keepdims=True) + 1e-12)
    return (arr / rms).astype(np.complex64)


def _synthesize_arm_a(
    n_train_per_class: int,
    n_val_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Arm A: Legacy ``am_modulator`` + random CFO + AWGN."""
    rng = np.random.default_rng(derive_seed(seed, "synth", "arm_a"))
    t = np.arange(WINDOW_SAMPLES, dtype=np.float64) / SAMPLE_RATE_HZ

    def _gen_split(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for cls_name in CLASSES:
            cls_idx = CLASS_TO_IDX[cls_name]
            am_mode = "dsb" if cls_name == "am" else cls_name
            for _ in range(n_per_class):
                bw = float(rng.uniform(1600.0, 2700.0))
                sig = am_modulator(am_mode, bw, SAMPLE_RATE_HZ, WINDOW_SAMPLES, rng=rng).astype(np.complex128)
                sig = sig[:WINDOW_SAMPLES]
                cfo = float(rng.uniform(-220.0, 220.0))
                phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
                sig = sig * np.exp(1j * (2.0 * np.pi * cfo * t + phi0))
                sig_p = max(1e-12, float(np.mean(sig.real * sig.real + sig.imag * sig.imag)))
                snr_db = float(rng.uniform(5.0, 25.0))
                noise_p = sig_p / (10.0 ** (snr_db / 10.0))
                sigma = math.sqrt(0.5 * noise_p)
                noise = rng.normal(0.0, sigma, size=WINDOW_SAMPLES) + 1j * rng.normal(0.0, sigma, size=WINDOW_SAMPLES)
                xs.append((sig + noise).astype(np.complex64))
                ys.append(cls_idx)
        return _normalize_iq_windows(np.stack(xs, axis=0)), np.asarray(ys, dtype=np.int64)

    x_tr, y_tr = _gen_split(n_train_per_class)
    x_va, y_va = _gen_split(n_val_per_class)
    return x_tr, y_tr, x_va, y_va


def _load_windows_from_materialized(split_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    ds = SessionWindowDataset.from_materialized(split_dir, truth_level="summary")
    try:
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        iq_chunks: list[np.ndarray] = []
        y_chunks: list[np.ndarray] = []
        for batch in loader:
            iq_b = batch["iq"]
            if torch.is_complex(iq_b):
                iq_chunks.append(iq_b.numpy())
            else:
                arr = iq_b.numpy()
                iq_chunks.append((arr[..., 0] + 1j * arr[..., 1]).astype(np.complex64))
            y_chunks.append(batch["class_index"].numpy().astype(np.int64))
        return _normalize_iq_windows(np.concatenate(iq_chunks, axis=0)), np.concatenate(y_chunks, axis=0)
    finally:
        ds.close()


def _synthesize_session_arm(
    arm_name: str,
    n_train_per_class: int,
    n_val_per_class: int,
    seed: int,
    work_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build and materialize Arms B, C, or F0 using ``SessionRenderer`` + ``SessionMaterializer``."""
    rng = np.random.default_rng(derive_seed(seed, "synth", arm_name))
    windows_per_session = 10
    if n_train_per_class % windows_per_session != 0 or n_val_per_class % windows_per_session != 0:
        raise ValueError("n_train_per_class and n_val_per_class must be multiples of windows_per_session")

    n_sess_tr = n_train_per_class // windows_per_session
    n_sess_va = n_val_per_class // windows_per_session
    total_samples = windows_per_session * WINDOW_SAMPLES
    duration_s = float(total_samples) / SAMPLE_RATE_HZ + 0.5
    thermal_w = thermal_noise_power_watts(SAMPLE_RATE_HZ, temp_k=290.0, noise_figure_db=5.0)
    items: list[SessionMaterializationItem] = []
    ledger_audit_ok = True

    for split_name, n_sess in (("train", n_sess_tr), ("validation", n_sess_va)):
        for cls_name in CLASSES:
            cls_idx = CLASS_TO_IDX[cls_name]
            am_mode = "dsb" if cls_name == "am" else cls_name
            for s_idx in range(n_sess):
                sid = f"{arm_name}_{split_name}_{cls_name}_s{s_idx:03d}"
                em_id = "tx0"
                rx_id = "rx0"
                mod_idx = float(rng.uniform(0.35, 0.85))
                audio_lo = float(rng.uniform(180.0, 380.0))
                audio_hi = float(rng.uniform(2200.0, 2650.0))
                am_cfg = AMBroadcastConfig(
                    emitter_id=em_id,
                    mode=am_mode,  # type: ignore[arg-type]
                    center_freq_hz=7_100_000.0,
                    native_sample_rate_hz=SAMPLE_RATE_HZ,
                    audio_low_hz=audio_lo,
                    audio_high_hz=audio_hi,
                    modulation_index=mod_idx,
                )
                if arm_name == "B_am_emitter_noise":
                    audio_src: AudioSourceProtocol = _NoiseToneAudioSource(
                        sample_rate_hz=12_000,
                        duration_s=duration_s,
                        seed=derive_seed(seed, sid, "noise"),
                    )
                else:
                    audio_src = FormantSpeechProgramSource(
                        sample_rate_hz=12_000,
                        duration_s=duration_s,
                        speaker_seed=derive_seed(seed, sid, "spk"),
                        f0_hz=float(rng.uniform(95.0, 235.0)),
                        syllable_s=float(rng.uniform(0.12, 0.24)),
                        pause_probability=float(rng.uniform(0.16, 0.34)),
                        amplitude=float(rng.uniform(0.65, 0.95)),
                    )

                emitter = AMBroadcastEmitter(am_cfg, audio_src)
                snr_db = float(rng.uniform(5.0, 25.0))
                cfo_hz = float(rng.uniform(-220.0, 220.0))
                ledger = EffectLedger()
                ledger.claim(EffectKind.TX_PROFILE, owner=em_id, stage="transmitter")
                link_appliers: dict[tuple[str, str], Any] = {}
                rx_processors: dict[str, Any] = {}

                if arm_name == "F0_full_session":
                    # Analytical 2-path HF skywave multipath (ionospheric bounce) + pilot RMS SNR calibration
                    reflector_z = float(rng.uniform(90_000.0, 220_000.0))
                    refl_mag = float(rng.uniform(0.55, 0.95))
                    refl_phase = float(rng.uniform(-np.pi, np.pi))
                    provider = AnalyticalChannelProvider(
                        reflectors=(
                            PlanarReflector(
                                axis=2,
                                coordinate_m=reflector_z,
                                reflection_coeff=complex(refl_mag * math.cos(refl_phase), refl_mag * math.sin(refl_phase)),
                            ),
                        ),
                    )
                    provider.register_effects(ledger)
                    pt = provider.solve(
                        SceneManifest(scene_id=f"scene_{sid}"),
                        [EndpointPose(em_id, (0.0, 0.0, 0.0))],
                        [EndpointPose(rx_id, (float(rng.uniform(150_000.0, 260_000.0)), 0.0, 0.0))],
                        carrier_hz=7_100_000.0,
                    )
                    pilot_iq, _, _ = emitter.render_block(
                        0,
                        min(total_samples, 8192),
                        emitter.initial_state(derive_seed(seed, sid, "pilot")),
                        SessionClock(),
                    )
                    tx_rms_sq = max(1e-8, float(np.mean(np.abs(pilot_iq) ** 2)))
                    _delays, gains = pt.link_taps(rx_id, em_id)
                    path_power = max(1e-18, float(np.sum(np.abs(gains) ** 2)))
                    target_rx_w = thermal_w * (10.0 ** (snr_db / 10.0))
                    scale_gain = math.sqrt(target_rx_w / (tx_rms_sq * path_power))
                    link_appliers[(em_id, rx_id)] = _ChannelLinkApplier(pt, em_id, rx_id, SAMPLE_RATE_HZ, scale_gain)

                    rx_cfg = ReceiverConfig(
                        receiver_id=rx_id,
                        center_freq_hz=7_100_000.0,
                        sample_rate_hz=SAMPLE_RATE_HZ,
                        noise_figure_db=5.0,
                        lna_gain_db=20.0,
                        lna_p1db_dbm=-105.0,
                        lna_phi_max_rad=0.06,
                        cfo_hz=cfo_hz,
                        phase_noise_deg=float(rng.uniform(0.25, 1.4)),
                        iq_amp_imbalance_db=float(rng.uniform(-0.7, 0.7)),
                        iq_phase_imbalance_rad=float(rng.uniform(-0.05, 0.05)),
                        agc_enabled=True,
                        agc_target_dbfs=-18.0,
                        agc_alpha=0.025,
                        agc_max_gain_db=95.0,
                        adc_full_scale_dbm=-20.0,
                        adc_bits=12,
                        seed=derive_seed(seed, sid, "rx"),
                    )
                    rx_chain = ReceiverChain(rx_cfg)
                    rx_chain.register_effects(ledger)
                    rx_processors[rx_id] = rx_chain
                else:
                    ledger.claim(EffectKind.RX_NOISE, owner=rx_id, stage="receiver")
                    ledger.claim(EffectKind.RX_CFO, owner=rx_id, stage="receiver")
                    rx_processors[rx_id] = _AwgnCfoRxProcessor(
                        SAMPLE_RATE_HZ,
                        cfo_hz=cfo_hz,
                        snr_db=snr_db,
                        seed=derive_seed(seed, sid, "awgn"),
                    )

                min_ledger_claims = 2
                ledger_audit_ok = ledger_audit_ok and len(ledger.to_dict()) >= min_ledger_claims
                sess_cfg = SessionConfig(
                    session_id=sid,
                    seed=derive_seed(seed, "session", sid),
                    duration_s=duration_s,
                    emitters=(EmitterSpec(em_id, f"am.broadcast.{am_mode}", 7_100_000.0, SAMPLE_RATE_HZ),),
                    receivers=(ReceiverSpec(rx_id, 7_100_000.0, SAMPLE_RATE_HZ),),
                    checkpoint_interval_samples=total_samples,
                )
                renderer = SessionRenderer(
                    sess_cfg,
                    {em_id: emitter},
                    ledger=ledger,
                    link_appliers=link_appliers,
                    receiver_processors=rx_processors,
                )
                items.append(
                    SessionMaterializationItem(
                        renderer=renderer,
                        rx_id=rx_id,
                        total_samples=total_samples,
                        split=split_name,  # type: ignore[arg-type]
                        class_name=cls_name,
                        class_index=cls_idx,
                    )
                )

    mat_root = work_dir / arm_name / f"seed_{seed}"
    materializer = SessionMaterializer(
        window_samples=WINDOW_SAMPLES,
        stride_samples=WINDOW_SAMPLES,
        truth_level="summary",
        batch_size=64,
        collection_id=f"stage4a_{arm_name}",
    )
    mat_info = materializer.materialize(mat_root, items)
    x_tr, y_tr = _load_windows_from_materialized(mat_root / "train")
    x_va, y_va = _load_windows_from_materialized(mat_root / "validation")
    return x_tr, y_tr, x_va, y_va, {"materialized": mat_info["counts"], "ledger_audit_ok": ledger_audit_ok}


def load_panoradio_hf(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real Panoradio HF ``am``, ``usb``, and ``lsb`` subsets (unit-RMS)."""
    data = np.load(npz_path)
    modes = np.asarray(data["modes"], dtype=str)
    mask = np.isin(modes, list(CLASSES))
    iq = _normalize_iq_windows(data["iq"][mask])
    y = np.asarray([CLASS_TO_IDX[str(m)] for m in modes[mask]], dtype=np.int64)
    snrs = np.asarray(data["snrs"][mask], dtype=np.float32)
    return iq, y, snrs


def load_chicago_am_windows(data_path: Path, *, max_stations: int = 16) -> tuple[np.ndarray, list[int]]:
    """Channelize top MW AM stations (540..1700 kHz) from ``chicago_am_slice.sigmf-data`` to 6 kHz IQ."""
    raw = np.fromfile(data_path, dtype=np.uint8).reshape(-1, 2).astype(np.float32)
    iq = (raw[:, 0] - 127.5) + 1j * (raw[:, 1] - 127.5)
    fs = 1_920_000.0
    fc_rx = 1_020_000.0
    decim = 320  # 1,920,000 / 320 = 6,000 Hz
    t = np.arange(iq.size, dtype=np.float64) / fs
    sos = sp_signal.butter(6, 2800.0, btype="low", fs=fs, output="sos")

    candidates: list[tuple[float, int, np.ndarray]] = []
    dc_guard_khz = 20
    for f_khz in range(540, 1710, 10):
        if abs(f_khz - 1020) < dc_guard_khz:  # skip tuner DC +/- 20 kHz
            continue
        f_off = float(f_khz) * 1000.0 - fc_rx
        shifted = iq * np.exp(-2j * np.pi * f_off * t)
        dec = sp_signal.sosfiltfilt(sos, shifted)[::decim]
        win = dec[128 : 128 + WINDOW_SAMPLES]
        if win.size < WINDOW_SAMPLES:
            continue
        spec = np.abs(np.fft.fftshift(np.fft.fft(win * np.hanning(WINDOW_SAMPLES)))) ** 2
        carrier_peak = float(np.max(spec[1024 - 12 : 1024 + 13]))
        median_floor = float(np.median(spec) + 1e-12)
        candidates.append((carrier_peak / median_floor, f_khz, win.astype(np.complex64)))

    candidates.sort(key=lambda r: r[0], reverse=True)
    selected = candidates[:max_stations]
    wins = _normalize_iq_windows(np.stack([item[2] for item in selected], axis=0))
    freqs_khz = [item[1] for item in selected]
    return wins, freqs_khz


# ---------------------------------------------------------------------------
# Pure-PyTorch Dual-Branch Spectral + Temporal IQ Classifier & Metrics
# ---------------------------------------------------------------------------


def _compute_log_psd_128(iq: np.ndarray) -> np.ndarray:
    """Compute per-window normalized 128-bin centered log1p PSD descriptors."""
    win = np.hanning(WINDOW_SAMPLES).astype(np.float32)[None, :]
    spec = np.fft.fftshift(np.fft.fft(iq * win, axis=1), axes=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    # Pool 2048 -> 128 bins (16 bins each = 46.875 Hz/bin)
    pooled = power.reshape(iq.shape[0], 128, 16).mean(axis=2)
    log_p = np.log1p(pooled)
    mean = np.mean(log_p, axis=1, keepdims=True)
    std = np.std(log_p, axis=1, keepdims=True) + 1e-5
    return ((log_p - mean) / std).astype(np.float32)


def _prepare_tensors(iq: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    iq_norm = _normalize_iq_windows(iq)
    x_iq = np.stack([iq_norm.real, iq_norm.imag], axis=1).astype(np.float32)
    x_psd = _compute_log_psd_128(iq_norm)
    return torch.from_numpy(x_iq), torch.from_numpy(x_psd)


class _DualBranchIQNet(nn.Module):
    """Lightweight temporal strided 1D-CNN + centered log-PSD MLP classifier."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=9, stride=4, padding=4),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv1d(24, 48, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        self.spectral = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_iq: torch.Tensor, x_psd: torch.Tensor) -> torch.Tensor:
        h_t = self.temporal(x_iq)
        h_pool = torch.cat([h_t.mean(dim=-1), h_t.amax(dim=-1)], dim=1)
        h_s = self.spectral(x_psd)
        return self.head(torch.cat([h_pool, h_s], dim=1))


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


def _am_vs_ssb_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt_bin = (y_true != 0).astype(np.int64)
    yp_bin = (y_pred != 0).astype(np.int64)
    return _macro_f1(yt_bin, yp_bin, 2)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _train_and_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    eval_sets: dict[str, np.ndarray],
    *,
    seed: int,
    epochs: int = 30,
) -> tuple[float, dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    device = _select_device()
    tr_iq, tr_psd = _prepare_tensors(x_tr)
    va_iq, va_psd = _prepare_tensors(x_va)
    tr_iq, tr_psd = tr_iq.to(device), tr_psd.to(device)
    va_iq, va_psd = va_iq.to(device), va_psd.to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    model = _DualBranchIQNet(num_classes=len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    n_train = tr_iq.shape[0]
    batch_size = 64
    gen = torch.Generator(device="cpu").manual_seed(seed)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {}

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = crit(model(tr_iq[idx], tr_psd[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(crit(model(va_iq, va_psd), y_va_t).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_pred = model(va_iq, va_psd).argmax(dim=1).cpu().numpy()
        val_f1 = _macro_f1(y_va, va_pred, len(CLASSES))
        preds: dict[str, np.ndarray] = {}
        for name, x_ev in eval_sets.items():
            e_iq, e_psd = _prepare_tensors(x_ev)
            preds[name] = model(e_iq.to(device), e_psd.to(device)).argmax(dim=1).cpu().numpy()
    return val_f1, preds


# ---------------------------------------------------------------------------
# Pure-PyTorch C2ST AUROC & Paired Bootstrap Cis
# ---------------------------------------------------------------------------


def _c2st_features(iq: np.ndarray) -> np.ndarray:
    """Compute fixed physical + spectral IQ feature vector for C2ST domain separability."""
    x = _normalize_iq_windows(iq)
    psd32 = _compute_log_psd_128(x).reshape(x.shape[0], 32, 4).mean(axis=2)
    amp = np.abs(x)
    papr = (np.max(amp, axis=1) ** 2) / (np.mean(amp * amp, axis=1) + 1e-12)
    kurt = np.mean((amp - amp.mean(axis=1, keepdims=True)) ** 4, axis=1) / (np.var(amp, axis=1) ** 2 + 1e-12)
    spec = np.abs(np.fft.fftshift(np.fft.fft(x * np.hanning(WINDOW_SAMPLES)[None, :], axis=1), axes=1)) ** 2
    p_pos = np.sum(spec[:, 1025:], axis=1) / (np.sum(spec, axis=1) + 1e-12)
    p_neg = np.sum(spec[:, :1024], axis=1) / (np.sum(spec, axis=1) + 1e-12)
    dc_conc = np.max(spec, axis=1) / (np.mean(spec, axis=1) + 1e-12)
    spec_flat = np.exp(np.mean(np.log(spec + 1e-12), axis=1)) / (np.mean(spec, axis=1) + 1e-12)
    scalars = np.column_stack(
        [
            np.log1p(papr),
            np.log1p(np.clip(kurt, 0.0, 100.0)),
            np.abs(p_pos - p_neg),
            np.log1p(dc_conc),
            spec_flat,
        ]
    ).astype(np.float32)
    return np.hstack([psd32, scalars]).astype(np.float32)


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney AUROC in pure NumPy."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / float(pos.size * neg.size))


def _compute_c2st_auroc(x_synth: np.ndarray, x_real: np.ndarray, *, seed: int = 42, k_folds: int = 5) -> float:
    """5-fold CV PyTorch MLP C2ST AUROC distinguishing synthetic vs real IQ."""
    rng = np.random.default_rng(seed)
    n_pair = min(len(x_synth), len(x_real), 240)
    s_idx = rng.choice(len(x_synth), size=n_pair, replace=False)
    r_idx = rng.choice(len(x_real), size=n_pair, replace=False)
    f_all = np.vstack([_c2st_features(x_synth[s_idx]), _c2st_features(x_real[r_idx])])
    y_all = np.concatenate([np.zeros(n_pair, dtype=np.float32), np.ones(n_pair, dtype=np.float32)])
    perm = rng.permutation(len(y_all))
    f_all = f_all[perm]
    y_all = y_all[perm]

    fold_sizes = np.full(k_folds, len(y_all) // k_folds, dtype=int)
    fold_sizes[: len(y_all) % k_folds] += 1
    oof_scores = np.zeros(len(y_all), dtype=np.float64)
    pos = 0
    for fs in fold_sizes:
        val_mask = np.zeros(len(y_all), dtype=bool)
        val_mask[pos : pos + fs] = True
        pos += fs
        tr_x, tr_y = f_all[~val_mask], y_all[~val_mask]
        va_x = f_all[val_mask]
        mu = tr_x.mean(axis=0, keepdims=True)
        sd = tr_x.std(axis=0, keepdims=True) + 1e-5
        tr_x_n = torch.from_numpy((tr_x - mu) / sd)
        va_x_n = torch.from_numpy((va_x - mu) / sd)
        tr_y_t = torch.from_numpy(tr_y[:, None])

        torch.manual_seed(seed)
        clf = nn.Sequential(nn.Linear(f_all.shape[1], 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
        opt = torch.optim.AdamW(clf.parameters(), lr=5e-3, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(80):
            opt.zero_grad()
            loss = loss_fn(clf(tr_x_n), tr_y_t)
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            oof_scores[val_mask] = torch.sigmoid(clf(va_x_n)).squeeze(1).numpy()

    return _roc_auc(y_all, oof_scores)


def _paired_bootstrap_delta(
    y_true: np.ndarray,
    preds_hi: list[np.ndarray],
    preds_lo: list[np.ndarray],
    metric_fn: Any,
    *,
    n_boot: int = 2000,
    seed: int = 999,
) -> dict[str, float]:
    """Compute mean seed-averaged delta and paired cluster bootstrap 95% CI."""
    n = len(y_true)
    per_seed_deltas = [float(metric_fn(y_true, hi) - metric_fn(y_true, lo)) for hi, lo in zip(preds_hi, preds_lo, strict=True)]
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        d_s = [float(metric_fn(yt_b, hi[idx]) - metric_fn(yt_b, lo[idx])) for hi, lo in zip(preds_hi, preds_lo, strict=True)]
        boot_vals[b] = float(np.mean(d_s))
    return {
        "delta_mean": float(np.mean(per_seed_deltas)),
        "ci95_low": float(np.percentile(boot_vals, 2.5)),
        "ci95_high": float(np.percentile(boot_vals, 97.5)),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 4a Early Real-IQ Transfer Gate Benchmark",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Seeds:** `{report['seeds']}`",
        f"- **Matched Training Budget:** `{report['train_per_class']} train + {report['val_per_class']} val windows/class` (`fs = {report['sample_rate_hz']} Hz`, `N = {report['window_samples']}`)",
        "",
        "## Primary Blind Transfer Metrics (Mean ± Std over 3 Seeds)",
        "",
        "| Arm | Val F1 | Panoradio AM-vs-SSB F1 | Panoradio 3-Way (Raw) F1 | Panoradio 3-Way (Conj-Aligned) F1 | Chicago MW AM Recall | C2ST AUROC (Panoradio) ↓ | C2ST AUROC (Chicago AM) ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, res in report["arms"].items():
        lines.append(
            f"| `{arm}` | {res['val_f1_mean']:.3f} ± {res['val_f1_std']:.3f} "
            f"| {res['pano_am_ssb_f1_mean']:.3f} ± {res['pano_am_ssb_f1_std']:.3f} "
            f"| {res['pano_raw_3way_f1_mean']:.3f} ± {res['pano_raw_3way_f1_std']:.3f} "
            f"| {res['pano_conj_3way_f1_mean']:.3f} ± {res['pano_conj_3way_f1_std']:.3f} "
            f"| {res['chicago_am_recall_mean']:.3f} ± {res['chicago_am_recall_std']:.3f} "
            f"| {res['c2st_auroc_panoradio']:.3f} "
            f"| {res['c2st_auroc_chicago_am']:.3f} |"
        )
    lines.extend(
        [
            "",
            "> **Panoradio IQ Sign Convention Note:** Empirical inspection of `panoradio_hf_subset.npz` shows `usb` concentrating 85.3% of energy in negative baseband frequencies and `lsb` 87.0% in positive frequencies (inverted spectral sign vs complex analytic `usb > 0 / lsb < 0`). Synthetic labels were NEVER tuned to Panoradio; both Raw and Conjugate-aligned (`np.conj`) 3-way scores plus sign-invariant AM-vs-SSB Macro-F1 are reported.",
            "",
            "## Paired Bootstrap 95% CIs on Sequential Arm Upgrades",
            "",
            "| Comparison | Δ AM-vs-SSB F1 [95% CI] | Δ 3-Way Conj F1 [95% CI] |",
            "| --- | ---: | ---: |",
        ]
    )
    for cmp_name, cmp_data in report["paired_deltas"].items():
        am_ci = cmp_data["am_vs_ssb_f1"]
        c_ci = cmp_data["conj_3way_f1"]
        lines.append(
            f"| `{cmp_name}` | {am_ci['delta_mean']:+.3f} [{am_ci['ci95_low']:+.3f}, {am_ci['ci95_high']:+.3f}] "
            f"| {c_ci['delta_mean']:+.3f} [{c_ci['ci95_low']:+.3f}, {c_ci['ci95_high']:+.3f}] |"
        )
    lines.extend(["", "## Panoradio Per-SNR Breakdown (Conjugate-Aligned 3-Way Macro-F1)", ""])
    lines.append("| Arm | 5 dB | 10 dB | 15 dB | 20 dB | 25 dB |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for arm, res in report["arms"].items():
        snr_m = res["pano_conj_3way_by_snr"]
        lines.append(f"| `{arm}` | {snr_m['5']:.3f} | {snr_m['10']:.3f} | {snr_m['15']:.3f} | {snr_m['20']:.3f} | {snr_m['25']:.3f} |")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    panoradio_path: Path,
    chicago_path: Path,
    out_json: Path,
    out_md: Path,
    n_train_per_class: int = 240,
    n_val_per_class: int = 60,
    epochs: int = 36,
) -> dict[str, Any]:
    """Execute full Stage 4a ablation across all four arms and write JSON + Markdown reports."""
    t0 = time.perf_counter()
    x_pano_raw, y_pano, snr_pano = load_panoradio_hf(panoradio_path)
    x_pano_conj = np.conj(x_pano_raw).astype(np.complex64)
    x_chi_am, chi_freqs = load_chicago_am_windows(chicago_path, max_stations=16)

    eval_sets = {
        "pano_raw": x_pano_raw,
        "pano_conj": x_pano_conj,
        "chicago_am": x_chi_am,
    }

    arm_names = (
        "A_legacy_am_modulator",
        "B_am_emitter_noise",
        "C_am_emitter_speech",
        "F0_full_session",
    )
    arms_out: dict[str, Any] = {}
    arm_preds: dict[str, dict[str, list[np.ndarray]]] = {}

    with tempfile.TemporaryDirectory(prefix="torchsig_stage4a_") as tmp:
        tmp_root = Path(tmp)
        for arm in arm_names:
            val_f1s: list[float] = []
            am_ssb_f1s: list[float] = []
            raw_f1s: list[float] = []
            conj_f1s: list[float] = []
            chi_recalls: list[float] = []
            c2st_pano_list: list[float] = []
            c2st_chi_list: list[float] = []
            preds_raw_all: list[np.ndarray] = []
            preds_conj_all: list[np.ndarray] = []
            ledger_checks: list[bool] = []

            for seed in SEEDS:
                if arm == "A_legacy_am_modulator":
                    x_tr, y_tr, x_va, y_va = _synthesize_arm_a(n_train_per_class, n_val_per_class, seed)
                    meta_arm: dict[str, Any] = {"ledger_audit_ok": True}
                else:
                    x_tr, y_tr, x_va, y_va, meta_arm = _synthesize_session_arm(
                        arm, n_train_per_class, n_val_per_class, seed, tmp_root
                    )
                ledger_checks.append(bool(meta_arm.get("ledger_audit_ok", True)))

                val_f1, preds = _train_and_predict(x_tr, y_tr, x_va, y_va, eval_sets, seed=seed, epochs=epochs)
                val_f1s.append(val_f1)
                am_ssb_f1s.append(_am_vs_ssb_f1(y_pano, preds["pano_raw"]))
                raw_f1s.append(_macro_f1(y_pano, preds["pano_raw"], len(CLASSES)))
                conj_f1s.append(_macro_f1(y_pano, preds["pano_conj"], len(CLASSES)))
                chi_recalls.append(float(np.mean(preds["chicago_am"] == 0)))
                preds_raw_all.append(preds["pano_raw"])
                preds_conj_all.append(preds["pano_conj"])

                c2st_pano_list.append(_compute_c2st_auroc(x_tr, x_pano_conj, seed=seed))
                x_tr_am = x_tr[y_tr == 0]
                c2st_chi_list.append(_compute_c2st_auroc(x_tr_am, x_chi_am, seed=seed))

            print(
                f"[stage4a] {arm}: val_f1={np.mean(val_f1s):.3f}, pano_am_ssb={np.mean(am_ssb_f1s):.3f}, "
                f"pano_conj3={np.mean(conj_f1s):.3f}, chi_am={np.mean(chi_recalls):.3f}",
                flush=True,
            )

            # Per-SNR breakdown using conjugate-aligned predictions averaged across seeds
            snr_breakdown: dict[str, float] = {}
            for snr_v in sorted({round(float(s)) for s in snr_pano}):
                m = snr_pano.astype(int) == snr_v
                snr_breakdown[str(snr_v)] = float(np.mean([_macro_f1(y_pano[m], p[m], len(CLASSES)) for p in preds_conj_all]))

            arm_preds[arm] = {"pano_raw": preds_raw_all, "pano_conj": preds_conj_all}
            arms_out[arm] = {
                "val_f1_mean": float(np.mean(val_f1s)),
                "val_f1_std": float(np.std(val_f1s)),
                "pano_am_ssb_f1_mean": float(np.mean(am_ssb_f1s)),
                "pano_am_ssb_f1_std": float(np.std(am_ssb_f1s)),
                "pano_raw_3way_f1_mean": float(np.mean(raw_f1s)),
                "pano_raw_3way_f1_std": float(np.std(raw_f1s)),
                "pano_conj_3way_f1_mean": float(np.mean(conj_f1s)),
                "pano_conj_3way_f1_std": float(np.std(conj_f1s)),
                "chicago_am_recall_mean": float(np.mean(chi_recalls)),
                "chicago_am_recall_std": float(np.std(chi_recalls)),
                "c2st_auroc_panoradio": float(np.mean(c2st_pano_list)),
                "c2st_auroc_chicago_am": float(np.mean(c2st_chi_list)),
                "pano_conj_3way_by_snr": snr_breakdown,
                "ledger_audit_ok": all(ledger_checks),
            }

    pairs = [
        ("B_vs_A", "B_am_emitter_noise", "A_legacy_am_modulator"),
        ("C_vs_B", "C_am_emitter_speech", "B_am_emitter_noise"),
        ("F0_vs_C", "F0_full_session", "C_am_emitter_speech"),
        ("F0_vs_A", "F0_full_session", "A_legacy_am_modulator"),
    ]
    paired_deltas: dict[str, Any] = {}
    for label, hi_arm, lo_arm in pairs:
        paired_deltas[label] = {
            "am_vs_ssb_f1": _paired_bootstrap_delta(
                y_pano,
                arm_preds[hi_arm]["pano_raw"],
                arm_preds[lo_arm]["pano_raw"],
                _am_vs_ssb_f1,
            ),
            "conj_3way_f1": _paired_bootstrap_delta(
                y_pano,
                arm_preds[hi_arm]["pano_conj"],
                arm_preds[lo_arm]["pano_conj"],
                lambda yt, yp: _macro_f1(yt, yp, len(CLASSES)),
            ),
        }

    report: dict[str, Any] = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seeds": list(SEEDS),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_samples": WINDOW_SAMPLES,
        "train_per_class": n_train_per_class,
        "val_per_class": n_val_per_class,
        "real_benchmarks": {
            "panoradio_hf_n": len(y_pano),
            "chicago_mw_am_n": len(x_chi_am),
            "chicago_mw_stations_khz": chi_freqs,
        },
        "arms": arms_out,
        "paired_deltas": paired_deltas,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for Stage 4a transfer benchmark."""
    parser = argparse.ArgumentParser(description="Run TorchSIG Stage 4a Early Real-IQ Transfer Benchmark")
    parser.add_argument("--panoradio", type=Path, default=DEFAULT_PANORADIO)
    parser.add_argument("--chicago-data", type=Path, default=DEFAULT_CHICAGO_DATA)
    parser.add_argument("--out-json", type=Path, default=Path("reports/stage4a_transfer_benchmark.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/stage4a_transfer_benchmark.md"))
    parser.add_argument("--train-per-class", type=int, default=240)
    parser.add_argument("--val-per-class", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=36)
    args = parser.parse_args()

    report = run_benchmark(
        panoradio_path=args.panoradio,
        chicago_path=args.chicago_data,
        out_json=args.out_json,
        out_md=args.out_md,
        n_train_per_class=args.train_per_class,
        n_val_per_class=args.val_per_class,
        epochs=args.epochs,
    )
    print(f"Stage 4a complete in {report['elapsed_s']}s -> {args.out_json} & {args.out_md}")
    for arm, res in report["arms"].items():
        print(
            f"  {arm:24s} | val={res['val_f1_mean']:.3f} "
            f"| pano_am_ssb={res['pano_am_ssb_f1_mean']:.3f} "
            f"| pano_conj3={res['pano_conj_3way_f1_mean']:.3f} "
            f"| chi_am={res['chicago_am_recall_mean']:.3f} "
            f"| c2st_pano={res['c2st_auroc_panoradio']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
