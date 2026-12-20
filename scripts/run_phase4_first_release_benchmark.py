#!/usr/bin/env python3
"""PR 11 — Phase 4 First-Release Benchmark: Genuine Sionna RT vs Statistical Fading.

Compares 5 propagation regimes using the same compiled ``ContentEpisode`` (real
local speech audio for FM+RDS and attachment bytes for IEEE 802.11a/g Wi-Fi) across
two spatial receivers (``rx0`` and ``rx1``) in BOTH physically scaled and
SNR-matched controls:

  1. ``free_space`` (Sionna RT unobstructed / Analytical Friis fallback)
  2. ``statistical_fading`` (TDL multipath matched to street-canyon delay spread)
  3. ``terrain_ridge`` (Sionna RT 900/98.5/2437 MHz ridge with knife-edge diffraction)
  4. ``terrain_plus_structures`` (Sionna RT street canyon with ITU concrete/brick)
  5. ``indoor_and_randomized`` (Sionna RT indoor doorway/wall transmission for Wi-Fi;
     randomized-seed street canyon prisms for FM)

Two-phase execution allows live Sionna RT 2.2.1 solving in ``$TORCHSIG_SIONNA_PYTHON``
followed by full TorchSIG 3.0 session benchmark & cost audit in ``~/torchsig/.venv``:
  1) ``PYTHONPATH=. "$TORCHSIG_SIONNA_PYTHON" scripts/run_phase4_first_release_benchmark.py --solve-sionna-only --sionna-cache /tmp/phase4_rt_cache``
  2) ``.venv/bin/python scripts/run_phase4_first_release_benchmark.py --sionna-cache /tmp/phase4_rt_cache``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from torchsig.content.episodes import EpisodeAudioCache, SeededTemplateEpisodeGenerator  # noqa: E402
from torchsig.datasets.sessions import SessionMaterializationItem, SessionMaterializer  # noqa: E402
from torchsig.geo.channels.analytical import AnalyticalChannelProvider, PlanarReflector  # noqa: E402
from torchsig.geo.channels.base import EndpointPose, PathTable, SceneManifest  # noqa: E402
from torchsig.geo.channels.renderer import ChannelRenderer  # noqa: E402
from torchsig.geo.channels.scenes import (  # noqa: E402
    build_indoor_scene,
    build_ridge_scene,
    build_street_scene,
)
from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider  # noqa: E402
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter  # noqa: E402
from torchsig.protocols.wifi.emitter import Wifi11aEmitterConfig, Wifi11aSessionEmitter  # noqa: E402
from torchsig.protocols.wifi.phy_11a import parse_udp_payload, schedule_udp_file_transfer  # noqa: E402
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig  # noqa: E402
from torchsig.receivers.power import dbm_to_watts, thermal_noise_power_watts, watts_to_dbm  # noqa: E402
from torchsig.sessions.clock import SessionClock, derive_seed  # noqa: E402
from torchsig.sessions.engine import SessionRenderer  # noqa: E402
from torchsig.sessions.ledger import EffectKind, EffectLedger  # noqa: E402
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig  # noqa: E402

FM_CARRIER_HZ = 98_500_000.0
FM_FS_HZ = 480_000.0
FM_DURATION_S = 1.6
FM_PEAK_DEV_HZ = 75_000.0
FM_AUDIO_LEVEL = 0.45
FM_TX_EIRP_DBM = 28.0

WIFI_CARRIER_HZ = 2_437_000_000.0
WIFI_FS_HZ = 20_000_000.0
WIFI_TX_EIRP_DBM = 20.0

TARGET_SNR_DB = 22.0
REGIMES: tuple[str, ...] = (
    "free_space",
    "statistical_fading",
    "terrain_ridge",
    "terrain_plus_structures",
    "indoor_and_randomized",
)
SIONNA_GEOM_REGIMES: tuple[str, ...] = (
    "free_space",
    "terrain_ridge",
    "terrain_plus_structures",
    "indoor_and_randomized",
)


# ---------------------------------------------------------------------------
# PathTable serialization & Sionna RT pre-solve step
# ---------------------------------------------------------------------------


def _save_path_table(path: Path, pt: PathTable, *, extra_meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        delay_s=pt.delay_s,
        coeff=pt.coeff,
        valid=pt.valid,
        interactions=pt.interactions if pt.interactions is not None else np.zeros((1,), dtype=np.int32),
    )
    meta = {
        "tx_ids": list(pt.tx_ids),
        "rx_ids": list(pt.rx_ids),
        "carrier_hz": pt.carrier_hz,
        "epoch_s": pt.epoch_s,
        "backend": pt.backend,
        "backend_versions": pt.backend_versions,
        "includes_carrier_phase": pt.includes_carrier_phase,
        "cache_digest": pt.cache_digest,
        "extra": extra_meta or {},
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _load_path_table(path: Path) -> PathTable:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as zf:
        inter = np.asarray(zf["interactions"], dtype=np.int32)
        return PathTable(
            tx_ids=tuple(meta["tx_ids"]),
            rx_ids=tuple(meta["rx_ids"]),
            carrier_hz=float(meta["carrier_hz"]),
            epoch_s=float(meta["epoch_s"]),
            delay_s=np.asarray(zf["delay_s"], dtype=np.float64),
            coeff=np.asarray(zf["coeff"], dtype=np.complex128),
            valid=np.asarray(zf["valid"], dtype=bool),
            interactions=inter if inter.ndim >= 4 else None,  # noqa: PLR2004
            backend=str(meta["backend"]),
            backend_versions={str(k): str(v) for k, v in meta.get("backend_versions", {}).items()},
            includes_carrier_phase=bool(meta.get("includes_carrier_phase", True)),
            cache_digest=str(meta.get("cache_digest", "")),
        )


def _solve_sionna_regime(
    regime: str,
    carrier_hz: float,
    rt_root: Path,
) -> tuple[PathTable, bool]:
    """Solve one `(regime, carrier_hz)` case with Sionna RT 2.2.1 and measure second-call cache hit."""
    band_tag = "fm" if carrier_hz < 1e9 else "wifi"  # noqa: PLR2004
    sub_cache = rt_root / "sionna_raw" / f"{regime}_{band_tag}"
    if regime == "free_space":
        scene = SceneManifest("phase4_free_space")
        tx = [EndpointPose("tx0", (0.0, 0.0, 2.0))]
        rx = [EndpointPose("rx0", (18.0, 0.0, 1.5)), EndpointPose("rx1", (45.0, 2.0, 1.5))]
        prov = SionnaRTChannelProvider(max_depth=0, samples_per_src=2048, specular_reflection=False, cache_dir=sub_cache)
    elif regime == "terrain_ridge":
        scene = build_ridge_scene(carrier_hz, ridge_x_m=50.0, ridge_height_m=12.0, ridge_half_width_m=10.0)
        tx = [EndpointPose("tx0", (0.0, 0.0, 2.0))]
        rx = [EndpointPose("rx0", (20.0, 0.0, 2.0)), EndpointPose("rx1", (100.0, 0.0, 2.0))]
        prov = SionnaRTChannelProvider(
            max_depth=2,
            samples_per_src=16384,
            specular_reflection=True,
            diffraction=True,
            edge_diffraction=True,
            cache_dir=sub_cache,
        )
    elif regime == "terrain_plus_structures":
        scene = build_street_scene(carrier_hz, street_length_m=80.0, street_width_m=16.0, include_buildings=True)
        tx = [EndpointPose("tx0", (10.0, -1.5, 4.0))]
        rx = [EndpointPose("rx0", (32.0, 1.5, 1.6)), EndpointPose("rx1", (64.0, 2.5, 1.6))]
        prov = SionnaRTChannelProvider(
            max_depth=2,
            samples_per_src=16384,
            specular_reflection=True,
            diffraction=True,
            cache_dir=sub_cache,
        )
    elif regime == "indoor_and_randomized":
        if band_tag == "wifi":
            scene = build_indoor_scene(carrier_hz, doorway_width_m=1.2, partition_material="plasterboard")
            tx = [EndpointPose("tx0", (2.0, -1.0, 1.5))]
            # rx0 has partial doorway visibility, rx1 sits behind plasterboard partition wall
            rx = [EndpointPose("rx0", (8.5, -0.3, 1.4)), EndpointPose("rx1", (10.2, 2.4, 1.4))]
            prov = SionnaRTChannelProvider(
                max_depth=2,
                samples_per_src=16384,
                refraction=True,
                specular_reflection=True,
                cache_dir=sub_cache,
            )
        else:
            scene = build_street_scene(carrier_hz, street_length_m=80.0, street_width_m=18.0, include_buildings=True, randomize_seed=77)
            tx = [EndpointPose("tx0", (8.0, 0.0, 4.0))]
            rx = [EndpointPose("rx0", (30.0, 2.0, 1.6)), EndpointPose("rx1", (62.0, -3.0, 1.6))]
            prov = SionnaRTChannelProvider(
                max_depth=2,
                samples_per_src=16384,
                specular_reflection=True,
                cache_dir=sub_cache,
            )
    else:
        raise ValueError(f"Unsupported Sionna geometry regime {regime!r}")

    pt_cold = prov.solve(scene, tx, rx, carrier_hz=carrier_hz)
    pt_warm = prov.solve(scene, tx, rx, carrier_hz=carrier_hz)
    hit = pt_cold.cache_digest == pt_warm.cache_digest and np.array_equal(pt_cold.delay_s, pt_warm.delay_s)
    return pt_warm, hit


def solve_and_cache_sionna_tables(sionna_cache: Path) -> dict[str, Any]:
    """Run Sionna RT solves for all geometry regimes across FM and Wi-Fi bands."""
    sionna_cache.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"solved_utc": datetime.now(tz=UTC).isoformat(), "entries": {}}
    for regime in SIONNA_GEOM_REGIMES:
        for band_tag, carrier_hz in (("fm", FM_CARRIER_HZ), ("wifi", WIFI_CARRIER_HZ)):
            t0 = time.perf_counter()
            pt, cache_hit = _solve_sionna_regime(regime, carrier_hz, sionna_cache)
            elapsed = time.perf_counter() - t0
            out_npz = sionna_cache / f"{regime}_{band_tag}.npz"
            _save_path_table(out_npz, pt, extra_meta={"solve_s": elapsed, "cache_hit": cache_hit})
            summary["entries"][f"{regime}_{band_tag}"] = {
                "file": out_npz.name,
                "solve_s": round(elapsed, 3),
                "cache_hit": cache_hit,
                "backend": pt.backend,
            }
            print(f"[sionna-solve] {regime}_{band_tag}: {elapsed:.2f}s cache_hit={cache_hit}", flush=True)
    (sionna_cache / "solve_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Channel metrics, LinkAppliers, and Independent Decoders
# ---------------------------------------------------------------------------


def _delay_spread_and_power(delays_s: np.ndarray, coeffs: np.ndarray) -> tuple[float, float]:
    """Return ``(total_power_gain_lin, rms_delay_spread_ns)`` from path taps."""
    if delays_s.size == 0:
        return 0.0, 0.0
    p = np.abs(coeffs) ** 2
    p_tot = float(np.sum(p))
    if p_tot <= 0.0:
        return 0.0, 0.0
    w = p / p_tot
    mean_tau = float(np.sum(w * delays_s))
    rms_s = math.sqrt(max(0.0, float(np.sum(w * ((delays_s - mean_tau) ** 2)))))
    return p_tot, rms_s * 1e9


def _build_statistical_fading_table(
    reference_pt: PathTable,
    *,
    carrier_hz: float,
    seed: int,
) -> PathTable:
    """Create a 5-tap Rayleigh TDL PathTable whose total gain & delay spread match ``reference_pt``."""
    rng = np.random.default_rng(seed)
    n_rx = len(reference_pt.rx_ids)
    n_tx = len(reference_pt.tx_ids)
    n_paths = 5
    delays = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=np.float64)
    coeffs = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=np.complex128)
    valid = np.ones((n_rx, 1, n_tx, 1, n_paths), dtype=bool)
    for r_i, rx_id in enumerate(reference_pt.rx_ids):
        for t_i, tx_id in enumerate(reference_pt.tx_ids):
            d_ref, a_ref = reference_pt.link_taps(rx_id, tx_id)
            p_tot, ds_ns = _delay_spread_and_power(d_ref, a_ref)
            base_tau = float(np.min(d_ref)) if d_ref.size else 50e-9
            spread_s = max(25e-9, ds_ns * 1e-9)
            taus = base_tau + np.linspace(0.0, 2.2 * spread_s, n_paths)
            decay = np.exp(-np.arange(n_paths, dtype=np.float64) * 0.7)
            ray = rng.normal(0.0, 1.0, size=n_paths) + 1j * rng.normal(0.0, 1.0, size=n_paths)
            raw_c = np.sqrt(decay) * ray
            raw_c *= math.sqrt(max(1e-18, p_tot) / max(1e-18, float(np.sum(np.abs(raw_c) ** 2))))
            delays[r_i, 0, t_i, 0, :] = taus
            coeffs[r_i, 0, t_i, 0, :] = raw_c
    return PathTable(
        tx_ids=reference_pt.tx_ids,
        rx_ids=reference_pt.rx_ids,
        carrier_hz=carrier_hz,
        epoch_s=0.0,
        delay_s=delays,
        coeff=coeffs,
        valid=valid,
        backend="statistical_matched_tdl",
    )


def _analytical_fallback_table(regime: str, carrier_hz: float) -> PathTable:
    """Deterministic fallback if running without pre-solved Sionna RT cache."""
    if regime == "free_space":
        prov = AnalyticalChannelProvider()
        tx = [EndpointPose("tx0", (0.0, 0.0, 2.0))]
        rx = [EndpointPose("rx0", (18.0, 0.0, 1.5)), EndpointPose("rx1", (45.0, 2.0, 1.5))]
    else:
        prov = AnalyticalChannelProvider(
            reflectors=(
                PlanarReflector(axis=1, coordinate_m=8.0, reflection_coeff=-0.6 + 0.0j),
                PlanarReflector(axis=2, coordinate_m=0.0, reflection_coeff=-0.5 + 0.0j),
            )
        )
        tx = [EndpointPose("tx0", (8.0, 0.0, 3.0))]
        rx = [EndpointPose("rx0", (32.0, 1.5, 1.6)), EndpointPose("rx1", (64.0, 2.5, 1.6))]
    return prov.solve(SceneManifest(f"fallback_{regime}"), tx, rx, carrier_hz=carrier_hz)


class _CalibratedLinkApplier:
    """Stateful ChannelRenderer scaled to match physical EIRP -> antenna Volts (or SNR control)."""

    def __init__(self, path_table: PathTable, tx_id: str, rx_id: str, fs_hz: float, tx_scale: float) -> None:
        self.path_table = path_table
        self.tx_id = tx_id
        self.rx_id = rx_id
        self.tx_scale = float(tx_scale)
        self.renderer = ChannelRenderer(fs_hz, num_taps=63)

    def process(self, iq: np.ndarray, *, start_sample: int = 0) -> np.ndarray:
        _ = start_sample
        prop = self.renderer.apply(iq, self.path_table, tx_id=self.tx_id, rx_id=self.rx_id)
        return (prop.astype(np.complex128) * self.tx_scale).astype(np.complex64)

    def snapshot(self) -> dict[str, Any]:
        return self.renderer.snapshot()

    def restore(self, state: dict[str, Any]) -> None:
        self.renderer.restore(state)


# ---------------------------------------------------------------------------
# Phase 4 Execution & Report Generation
# ---------------------------------------------------------------------------


def _eval_fm_regime(
    pt: PathTable,
    audio_src: Any,
    *,
    control_mode: str,
    seed: int,
) -> dict[str, Any]:
    from tests.interop.test_fm_stereo_rds_qualification import _decode_fm_mpx_and_rds  # noqa: PLC0415

    em_cfg = FMRDSConfig(
        emitter_id="fm0",
        center_freq_hz=FM_CARRIER_HZ,
        native_sample_rate_hz=FM_FS_HZ,
        peak_deviation_hz=FM_PEAK_DEV_HZ,
        audio_level=FM_AUDIO_LEVEL,
        pi_code=0x2026,
        ps_name="TORCHSIG",
        radio_text="PHASE4 REAL SPEECH REPLAY",
    )
    emitter = FMRDSStereoEmitter(em_cfg, audio_src)
    total_samples = round(FM_DURATION_S * FM_FS_HZ)
    tx_eirp_w = dbm_to_watts(FM_TX_EIRP_DBM)
    noise_w = thermal_noise_power_watts(FM_FS_HZ, noise_figure_db=5.0)

    link_appliers: dict[tuple[str, str], Any] = {}
    rx_procs: dict[str, Any] = {}
    ledger = EffectLedger()
    ledger.claim(EffectKind.TX_PROFILE, owner="fm0", stage="transmitter")
    ledger.claim_many(
        (EffectKind.PATH_LOSS, EffectKind.PROPAGATION_DELAY, EffectKind.CARRIER_PHASE, EffectKind.MULTIPATH, EffectKind.ANTENNA_PATTERN),
        owner=pt.backend,
        stage="channel",
    )

    rx_metrics: dict[str, Any] = {}
    t_delays: dict[str, float] = {}
    for idx_rx, rx_id in enumerate(("rx0", "rx1")):
        d_taps, a_taps = pt.link_taps(rx_id, "fm0" if "fm0" in pt.tx_ids else pt.tx_ids[0])
        tx_alias = "tx0" if "tx0" in pt.tx_ids else pt.tx_ids[0]
        p_gain, ds_ns = _delay_spread_and_power(d_taps, a_taps)
        t_delays[rx_id] = float(np.min(d_taps)) if d_taps.size else 0.0

        # Physical RX antenna power = TX EIRP * sum(|a|^2); SNR-matched forces target_rx_w
        if control_mode == "physical":
            tx_scale = math.sqrt(tx_eirp_w)
            rx_power_w = tx_eirp_w * p_gain
        else:
            target_rx_w = noise_w * (10.0 ** (TARGET_SNR_DB / 10.0))
            tx_scale = math.sqrt(target_rx_w / max(1e-18, p_gain))
            rx_power_w = target_rx_w

        # Re-bind link_applier to pt's exact tx_id ("tx0") under SessionEmitter id "fm0"
        pt_link = PathTable(
            tx_ids=("fm0",),
            rx_ids=pt.rx_ids,
            carrier_hz=pt.carrier_hz,
            epoch_s=pt.epoch_s,
            delay_s=pt.delay_s[:, :, pt.tx_ids.index(tx_alias) : pt.tx_ids.index(tx_alias) + 1, :, :],
            coeff=pt.coeff[:, :, pt.tx_ids.index(tx_alias) : pt.tx_ids.index(tx_alias) + 1, :, :],
            valid=pt.valid[:, :, pt.tx_ids.index(tx_alias) : pt.tx_ids.index(tx_alias) + 1, :, :],
            backend=pt.backend,
        )
        link_appliers[("fm0", rx_id)] = _CalibratedLinkApplier(pt_link, "fm0", rx_id, FM_FS_HZ, tx_scale)
        rx_cfg = ReceiverConfig(
            receiver_id=rx_id,
            center_freq_hz=FM_CARRIER_HZ,
            sample_rate_hz=FM_FS_HZ,
            noise_figure_db=5.0,
            lna_gain_db=20.0,
            lna_p1db_dbm=-25.0,
            agc_enabled=True,
            agc_target_dbfs=-18.0,
            agc_max_gain_db=85.0,
            adc_full_scale_dbm=-20.0,
            adc_bits=12,
            seed=derive_seed(seed, "fm_rx", rx_id),
        )
        rx_chain = ReceiverChain(rx_cfg)
        if idx_rx == 0:
            rx_chain.register_effects(ledger)
        rx_procs[rx_id] = rx_chain
        rx_metrics[rx_id] = {
            "num_paths": len(d_taps),
            "rx_power_dbm": round(watts_to_dbm(rx_power_w), 2),
            "snr_db": round(10.0 * math.log10(max(1e-18, rx_power_w) / noise_w), 2),
            "delay_spread_ns": round(ds_ns, 2),
        }

    cfg = SessionConfig(
        session_id=f"fm_{control_mode}",
        seed=seed,
        duration_s=FM_DURATION_S,
        emitters=(EmitterSpec("fm0", "fm.broadcast.stereo.rds", FM_CARRIER_HZ, FM_FS_HZ, tx_power_dbm=FM_TX_EIRP_DBM),),
        receivers=(ReceiverSpec("rx0", FM_CARRIER_HZ, FM_FS_HZ), ReceiverSpec("rx1", FM_CARRIER_HZ, FM_FS_HZ)),
        checkpoint_interval_samples=total_samples // 4,
    )
    renderer = SessionRenderer(cfg, {"fm0": emitter}, ledger=ledger, link_appliers=link_appliers, receiver_processors=rx_procs)

    t0 = time.perf_counter()
    for rx_id in ("rx0", "rx1"):
        blk = renderer.render_chunks(rx_id, total_samples, total_samples, include_stems=False)[0]
        decoded = _decode_fm_mpx_and_rds(blk.post_rx_iq, FM_FS_HZ, FM_PEAK_DEV_HZ, FM_AUDIO_LEVEL)
        left_a = np.asarray(decoded["left"], dtype=np.float64)
        right_a = np.asarray(decoded["right"], dtype=np.float64)
        # Skip initial 0.1s transient, measure recovered audio RMS
        skip = round(0.1 * FM_FS_HZ)
        audio_rms = float(math.sqrt(0.5 * (float(np.mean(left_a[skip:] ** 2)) + float(np.mean(right_a[skip:] ** 2)))))
        pilot_tol_hz = 30.0
        expected_pi = 0x2026
        pilot_ok = abs(float(decoded["pilot_freq_hz"]) - 19_000.0) < pilot_tol_hz
        ps_ok = str(decoded["ps_name"]).strip() == "TORCHSIG"
        pi_ok = decoded["pi_code"] == expected_pi
        rx_metrics[rx_id].update(
            {
                "pilot_ok": pilot_ok,
                "rds_groups_ok": int(decoded["groups_ok"]),  # type: ignore[arg-type]
                "rds_pi_ok": pi_ok,
                "rds_ps_ok": ps_ok,
                "audio_rms": round(audio_rms, 4),
            }
        )
    wall_s = time.perf_counter() - t0
    rx_metrics["diff_delay_ns"] = round((t_delays["rx1"] - t_delays["rx0"]) * 1e9, 3)
    rx_metrics["wall_s"] = round(wall_s, 3)
    rx_metrics["rf_s_per_wall_s"] = round((2.0 * FM_DURATION_S) / max(1e-6, wall_s), 3)
    return rx_metrics


def _eval_wifi_regime(
    pt: PathTable,
    payload_bytes: bytes,
    payload_sha: str,
    *,
    control_mode: str,
    seed: int,
) -> dict[str, Any]:
    from tests.interop.test_wifi_11a_qualification import _decode_wifi_11a_ppdu  # noqa: PLC0415

    trace = schedule_udp_file_transfer(
        payload_bytes,
        chunk_size=128,
        rate_mbps=18.0,
        drop_chunk_indices=(),
        duplicate_chunk_indices=(),
    )
    wifi_cfg = Wifi11aEmitterConfig(
        emitter_id="wifi0",
        band_mode="80211g",
        center_freq_hz=WIFI_CARRIER_HZ,
        include_beacon=True,
        ssid="TORCHSIG_P4",
    )
    wifi_em = Wifi11aSessionEmitter(wifi_cfg, trace)
    total_samples = wifi_em.total_required_samples(tail_pad=600)
    dur_s = float(total_samples) / WIFI_FS_HZ
    tx_eirp_w = dbm_to_watts(WIFI_TX_EIRP_DBM)
    noise_w = thermal_noise_power_watts(WIFI_FS_HZ, noise_figure_db=5.0)
    # Pilot RMS of active burst body to normalize link input
    pilot_iq, _, _ = wifi_em.render_block(0, total_samples, wifi_em.initial_state(seed), SessionClock())
    amp_thresh = 0.01
    active_p = pilot_iq[np.abs(pilot_iq) > amp_thresh]
    burst_rms_sq = max(1e-6, float(np.mean(np.abs(active_p) ** 2))) if active_p.size else 1.0

    link_appliers: dict[tuple[str, str], Any] = {}
    rx_procs: dict[str, Any] = {}
    ledger = EffectLedger()
    ledger.claim(EffectKind.TX_PROFILE, owner="wifi0", stage="transmitter")
    ledger.claim_many(
        (EffectKind.PATH_LOSS, EffectKind.PROPAGATION_DELAY, EffectKind.CARRIER_PHASE, EffectKind.MULTIPATH, EffectKind.ANTENNA_PATTERN),
        owner=pt.backend,
        stage="channel",
    )

    tx_alias = "tx0" if "tx0" in pt.tx_ids else pt.tx_ids[0]
    pt_link = PathTable(
        tx_ids=("wifi0",),
        rx_ids=pt.rx_ids,
        carrier_hz=pt.carrier_hz,
        epoch_s=pt.epoch_s,
        delay_s=pt.delay_s[:, :, pt.tx_ids.index(tx_alias) : pt.tx_ids.index(tx_alias) + 1, :, :],
        coeff=pt.coeff[:, :, pt.tx_ids.index(tx_alias) : pt.tx_ids.index(tx_alias) + 1, :, :],
        valid=pt.valid[:, :, pt.tx_ids.index(tx_alias) : pt.tx_ids.index(tx_alias) + 1, :, :],
        backend=pt.backend,
    )

    rx_metrics: dict[str, Any] = {}
    t_delays: dict[str, float] = {}
    for idx_rx, rx_id in enumerate(("rx0", "rx1")):
        d_taps, a_taps = pt.link_taps(rx_id, tx_alias)
        p_gain, ds_ns = _delay_spread_and_power(d_taps, a_taps)
        t_delays[rx_id] = float(np.min(d_taps)) if d_taps.size else 0.0

        if control_mode == "physical":
            tx_scale = math.sqrt(tx_eirp_w / burst_rms_sq)
            rx_power_w = tx_eirp_w * p_gain
        else:
            target_rx_w = noise_w * (10.0 ** (TARGET_SNR_DB / 10.0))
            tx_scale = math.sqrt(target_rx_w / max(1e-18, burst_rms_sq * p_gain))
            rx_power_w = target_rx_w

        link_appliers[("wifi0", rx_id)] = _CalibratedLinkApplier(pt_link, "wifi0", rx_id, WIFI_FS_HZ, tx_scale)
        rx_cfg = ReceiverConfig(
            receiver_id=rx_id,
            center_freq_hz=WIFI_CARRIER_HZ,
            sample_rate_hz=WIFI_FS_HZ,
            noise_figure_db=5.0,
            lna_gain_db=25.0,
            lna_p1db_dbm=-15.0,
            agc_enabled=False,
            adc_full_scale_dbm=-10.0,
            adc_bits=12,
            seed=derive_seed(seed, "wifi_rx", rx_id),
        )
        rx_chain = ReceiverChain(rx_cfg)
        if idx_rx == 0:
            rx_chain.register_effects(ledger)
        rx_procs[rx_id] = rx_chain
        rx_metrics[rx_id] = {
            "num_paths": len(d_taps),
            "rx_power_dbm": round(watts_to_dbm(rx_power_w), 2),
            "snr_db": round(10.0 * math.log10(max(1e-18, rx_power_w) / noise_w), 2),
            "delay_spread_ns": round(ds_ns, 2),
        }

    cfg = SessionConfig(
        session_id=f"wifi_{control_mode}",
        seed=seed,
        duration_s=dur_s,
        emitters=(EmitterSpec("wifi0", "wifi.80211g.ofdm.udp", WIFI_CARRIER_HZ, WIFI_FS_HZ, tx_power_dbm=WIFI_TX_EIRP_DBM),),
        receivers=(ReceiverSpec("rx0", WIFI_CARRIER_HZ, WIFI_FS_HZ), ReceiverSpec("rx1", WIFI_CARRIER_HZ, WIFI_FS_HZ)),
        checkpoint_interval_samples=max(4096, total_samples // 4),
    )
    renderer = SessionRenderer(cfg, {"wifi0": wifi_em}, ledger=ledger, link_appliers=link_appliers, receiver_processors=rx_procs)

    t0 = time.perf_counter()
    for rx_id in ("rx0", "rx1"):
        blk = renderer.render_chunks(rx_id, total_samples, total_samples, include_stems=False)[0]
        iq_rx = blk.post_rx_iq
        total_pkts = len(blk.events)
        fcs_ok_cnt = 0
        beacon_ok = False
        chunks: dict[int, bytes] = {}
        n_expected = 0
        for ev in blk.events:
            s0 = max(0, round(ev.start_tick * WIFI_FS_HZ / 1_000_000_000) - 8)
            s1 = min(iq_rx.size, round(ev.stop_tick * WIFI_FS_HZ / 1_000_000_000) + 260)
            parsed = _decode_wifi_11a_ppdu(iq_rx[s0:s1])
            if parsed is not None and parsed["fcs_ok"]:
                fcs_ok_cnt += 1
                if parsed["kind"] == "beacon" and parsed["ssid"] == "TORCHSIG_P4":
                    beacon_ok = True
                elif parsed["kind"] == "data":
                    udp = parse_udp_payload(bytes(parsed["payload"]))  # type: ignore[arg-type]
                    if udp is not None:
                        _, c_idx, n_expected, c_bytes = udp
                        chunks[c_idx] = c_bytes
        sha_match = False
        if n_expected > 0 and all(i in chunks for i in range(n_expected)):
            rec = b"".join(chunks[i] for i in range(n_expected))
            sha_match = hashlib.sha256(rec).hexdigest() == payload_sha
        per = 1.0 - (float(fcs_ok_cnt) / max(1, total_pkts))
        rx_metrics[rx_id].update(
            {
                "beacon_ok": beacon_ok,
                "fcs_ok_packets": fcs_ok_cnt,
                "total_packets": total_pkts,
                "per": round(per, 4),
                "sha256_recovered": sha_match,
            }
        )
    wall_s = time.perf_counter() - t0
    rx_metrics["diff_delay_ns"] = round((t_delays["rx1"] - t_delays["rx0"]) * 1e9, 3)
    rx_metrics["wall_s"] = round(wall_s, 3)
    rx_metrics["rf_s_per_wall_s"] = round((2.0 * dur_s) / max(1e-6, wall_s), 3)
    return rx_metrics


def _measure_cost_controls(audio_src: Any, tmp_dir: Path) -> dict[str, Any]:
    """Measure materialization bytes/session, random-seek latency, and peak traced memory."""
    tracemalloc.start()
    cfg = SessionConfig(
        session_id="cost_probe_fm",
        seed=909,
        duration_s=0.5,
        emitters=(EmitterSpec("fm0", "fm.broadcast.stereo.rds", FM_CARRIER_HZ, FM_FS_HZ),),
        receivers=(ReceiverSpec("rx0", FM_CARRIER_HZ, FM_FS_HZ),),
        checkpoint_interval_samples=60_000,
    )
    emitter = FMRDSStereoEmitter(FMRDSConfig(emitter_id="fm0", center_freq_hz=FM_CARRIER_HZ, native_sample_rate_hz=FM_FS_HZ), audio_src)
    renderer = SessionRenderer(cfg, {"fm0": emitter})
    total_s = 240_000
    ckpts = renderer.build_checkpoints("rx0", total_s)

    seek_offsets = [12_345, 98_765, 177_123, 210_000]
    seek_times_ms: list[float] = []
    for s0 in seek_offsets:
        ts = time.perf_counter()
        _ = renderer.render_window("rx0", s0, 4096, checkpoints=ckpts, include_stems=False)
        seek_times_ms.append((time.perf_counter() - ts) * 1000.0)

    mat_root = tmp_dir / "mat_cost"
    mat = SessionMaterializer(window_samples=4096, stride_samples=4096, truth_level="events", batch_size=32)
    mat.materialize(mat_root, [SessionMaterializationItem(renderer, "rx0", total_s, split="train", class_name="fm", class_index=0)])
    total_bytes = sum(p.stat().st_size for p in mat_root.rglob("*") if p.is_file())
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "median_seek_latency_ms": round(float(np.median(seek_times_ms)), 3),
        "bytes_per_0p5s_session": total_bytes,
        "peak_traced_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 First-Release Geometry & Content Replay Benchmark (PR 11)",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Episode:** `{report['episode']['scenario']}` (`digest={report['episode']['digest'][:16]}...`, audio backend=`{report['episode']['audio_backend']}`)",
        f"- **Propagation Backend:** `{report['backend_mode']}` | Cache hit rate: `{report['sionna_cache_hit_rate']:.1%}`",
        (
            f"- **Cost Controls:** seek latency `{report['cost_controls']['median_seek_latency_ms']} ms`, "
            f"`{report['cost_controls']['bytes_per_0p5s_session']} B / 0.5s session`, peak traced Python `{report['cost_controls']['peak_traced_mb']} MB`"
        ),
        "",
        "## FM + RDS Two-Receiver Recovery (Real Speech Episode)",
        "",
        "| Regime | Control | rx0 Power / DS | rx1 Power / DS | Δτ (ns) | rx0 RDS PS/Pilot | rx1 RDS PS/Pilot | RF s / Wall s |",
        "| --- | --- | --- | --- | ---: | --- | --- | ---: |",
    ]
    for regime in REGIMES:
        for ctrl in ("physical", "snr_matched"):
            d = report["results"][regime][ctrl]["fm"]
            r0, r1 = d["rx0"], d["rx1"]
            lines.append(
                f"| `{regime}` | `{ctrl}` "
                f"| {r0['rx_power_dbm']:.1f} dBm / {r0['delay_spread_ns']:.1f} ns "
                f"| {r1['rx_power_dbm']:.1f} dBm / {r1['delay_spread_ns']:.1f} ns "
                f"| {d['diff_delay_ns']:.2f} "
                f"| {'OK' if r0['rds_ps_ok'] else 'MISS'} / {'OK' if r0['pilot_ok'] else 'MISS'} "
                f"| {'OK' if r1['rds_ps_ok'] else 'MISS'} / {'OK' if r1['pilot_ok'] else 'MISS'} "
                f"| {d['rf_s_per_wall_s']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## IEEE 802.11g Wi-Fi Two-Receiver Recovery (Attachment SHA-256)",
            "",
            "| Regime | Control | rx0 Power / DS | rx1 Power / DS | Δτ (ns) | rx0 PER / SHA | rx1 PER / SHA | RF s / Wall s |",
            "| --- | --- | --- | --- | ---: | --- | --- | ---: |",
        ]
    )
    for regime in REGIMES:
        for ctrl in ("physical", "snr_matched"):
            d = report["results"][regime][ctrl]["wifi"]
            r0, r1 = d["rx0"], d["rx1"]
            lines.append(
                f"| `{regime}` | `{ctrl}` "
                f"| {r0['rx_power_dbm']:.1f} dBm / {r0['delay_spread_ns']:.1f} ns "
                f"| {r1['rx_power_dbm']:.1f} dBm / {r1['delay_spread_ns']:.1f} ns "
                f"| {d['diff_delay_ns']:.2f} "
                f"| {r0['per']:.3f} / {'PASS' if r0['sha256_recovered'] else 'FAIL'} "
                f"| {r1['per']:.3f} / {'PASS' if r1['sha256_recovered'] else 'FAIL'} "
                f"| {d['rf_s_per_wall_s']:.2f} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(*, sionna_cache: Path | None, out_json: Path, out_md: Path) -> dict[str, Any]:
    """Run all 5 propagation regimes in both physical and SNR-matched controls."""
    ep = SeededTemplateEpisodeGenerator().generate("community_garden", seed=42)
    with tempfile.TemporaryDirectory(prefix="torchsig_phase4_bench_") as tmp:
        tmp_dir = Path(tmp)
        cache = EpisodeAudioCache(tmp_dir / "ep_audio")
        art = cache.get_or_render(ep, allow_generation=True, backend="auto", sample_rate_hz=48_000, channels=2)
        audio_src = cache.to_audio_source(art, end_policy="loop")
        payload_src = cache.to_payload_source(ep)

        path_tables: dict[str, dict[str, PathTable]] = {"fm": {}, "wifi": {}}
        hits: list[bool] = []
        used_sionna = False
        for regime in SIONNA_GEOM_REGIMES:
            for band_tag, carrier_hz in (("fm", FM_CARRIER_HZ), ("wifi", WIFI_CARRIER_HZ)):
                npz_p = (sionna_cache / f"{regime}_{band_tag}.npz") if sionna_cache is not None else None
                if npz_p is not None and npz_p.is_file():
                    path_tables[band_tag][regime] = _load_path_table(npz_p)
                    meta = json.loads(npz_p.with_suffix(".json").read_text(encoding="utf-8"))
                    hits.append(bool(meta.get("extra", {}).get("cache_hit", True)))
                    used_sionna = True
                else:
                    path_tables[band_tag][regime] = _analytical_fallback_table(regime, carrier_hz)

        path_tables["fm"]["statistical_fading"] = _build_statistical_fading_table(
            path_tables["fm"]["terrain_plus_structures"], carrier_hz=FM_CARRIER_HZ, seed=101
        )
        path_tables["wifi"]["statistical_fading"] = _build_statistical_fading_table(
            path_tables["wifi"]["terrain_plus_structures"], carrier_hz=WIFI_CARRIER_HZ, seed=202
        )

        results: dict[str, Any] = {}
        for regime in REGIMES:
            results[regime] = {}
            for ctrl in ("physical", "snr_matched"):
                fm_res = _eval_fm_regime(path_tables["fm"][regime], audio_src, control_mode=ctrl, seed=400)
                wifi_res = _eval_wifi_regime(
                    path_tables["wifi"][regime], payload_src.data, payload_src.sha256, control_mode=ctrl, seed=500
                )
                results[regime][ctrl] = {"fm": fm_res, "wifi": wifi_res}
            print(
                f"[phase4] {regime:24s} | FM phys(rx0,rx1)=({results[regime]['physical']['fm']['rx0']['rds_ps_ok']},"
                f"{results[regime]['physical']['fm']['rx1']['rds_ps_ok']}) "
                f"| WiFi phys SHA=({results[regime]['physical']['wifi']['rx0']['sha256_recovered']},"
                f"{results[regime]['physical']['wifi']['rx1']['sha256_recovered']})",
                flush=True,
            )

        cost = _measure_cost_controls(audio_src, tmp_dir)

    report = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "backend_mode": "sionna_rt_2.2.1" if used_sionna else "analytical_fallback",
        "sionna_cache_hit_rate": float(np.mean(hits)) if hits else 0.0,
        "episode": {
            "scenario": ep.scenario,
            "digest": ep.digest,
            "audio_backend": art.backend,
            "attachment_sha256": payload_src.sha256,
        },
        "cost_controls": cost,
        "results": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for Phase 4 pre-solve or full benchmark execution."""
    parser = argparse.ArgumentParser(description="PR 11 Phase 4 First-Release Geometry & Replay Benchmark")
    parser.add_argument("--solve-sionna-only", action="store_true", help="Pre-solve Sionna RT PathTables and exit")
    parser.add_argument("--sionna-cache", type=Path, default=None, help="Directory holding pre-solved Sionna PathTables")
    parser.add_argument("--out-json", type=Path, default=Path("reports/phase4_first_release_benchmark.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/phase4_first_release_benchmark.md"))
    args = parser.parse_args()

    if args.solve_sionna_only:
        cache_dir = args.sionna_cache or (Path(tempfile.gettempdir()) / "torchsig_phase4_sionna_cache")
        solve_and_cache_sionna_tables(cache_dir)
        return 0

    run_benchmark(sionna_cache=args.sionna_cache, out_json=args.out_json, out_md=args.out_md)
    print(f"Phase 4 benchmark complete -> {args.out_json} & {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
