#!/usr/bin/env python3
"""Read-only DeciderFlow x TorchSIG 3.0.0.dev0 Downstream Interop Benchmark.

Executes inside ``~/deciderflow/.venv/bin/python`` WITHOUT modifying any file inside
``~/deciderflow``. Evaluates production ``DeciderFlowRFv4Engine`` (``v4_clean_p1_best``)
against IQ rendered through TorchSIG 3.0's new continuous stateful emitters, real local
speech cache (PR 07), and shared ``ReceiverChain`` (PR 05 / PR 08 / PR 09 / PR 12).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_TORCHSIG_ROOT = Path(__file__).resolve().parents[1]
import os
_DECIDERFLOW_SRC = Path(os.environ.get("DECIDERFLOW_ROOT", "../deciderflow")) / "src"
if str(_TORCHSIG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TORCHSIG_ROOT))
if str(_DECIDERFLOW_SRC) not in sys.path:
    sys.path.insert(0, str(_DECIDERFLOW_SRC))

from deciderflow.rf.v4 import CaptureFrame, DeciderFlowRFv4Engine  # type: ignore[import-not-found]  # noqa: E402

from torchsig.content.episodes import EpisodeAudioCache, SeededTemplateEpisodeGenerator  # noqa: E402
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter  # noqa: E402
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter  # noqa: E402
from torchsig.protocols.gnss.gps_l1ca import GPS_L1_CARRIER_HZ, GPSL1CAConfig, GPSL1CAEmitter  # noqa: E402
from torchsig.protocols.wifi.emitter import Wifi11aEmitterConfig, Wifi11aSessionEmitter  # noqa: E402
from torchsig.protocols.wifi.phy_11a import schedule_udp_file_transfer  # noqa: E402
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig  # noqa: E402
from torchsig.receivers.power import dbm_to_watts, thermal_noise_power_watts  # noqa: E402
from torchsig.sessions.clock import derive_seed  # noqa: E402
from torchsig.sessions.engine import SessionRenderer  # noqa: E402
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig  # noqa: E402

DEFAULT_BUNDLE = Path(os.environ.get("DECIDERFLOW_ROOT", "../deciderflow")) / "results/production_rf_pipeline/v4_clean_p1_best"


def _unit_rms(iq: np.ndarray) -> np.ndarray:
    arr = np.asarray(iq, dtype=np.complex64)
    rms = float(np.sqrt(np.mean(np.abs(arr) ** 2) + 1e-12))
    return (arr / rms).astype(np.complex64)


def _render_through_rx(
    emitter: Any,
    profile_id: str,
    fc_hz: float,
    fs_hz: float,
    total_samples: int,
    *,
    snr_db: float = 22.0,
    seed: int = 101,
    agc_enabled: bool = True,
) -> np.ndarray:
    sess_cfg = SessionConfig(
        session_id=f"df_eval_{emitter.emitter_id}",
        seed=seed,
        duration_s=total_samples / fs_hz,
        emitters=(EmitterSpec(emitter.emitter_id, profile_id, fc_hz, fs_hz),),
        receivers=(ReceiverSpec("rx0", fc_hz, fs_hz),),
        checkpoint_interval_samples=total_samples,
    )
    clean_blk = SessionRenderer(sess_cfg, {emitter.emitter_id: emitter}).render_chunks("rx0", total_samples, total_samples)[0]
    tx_iq = clean_blk.post_rx_iq.astype(np.complex128)
    p_tx = max(1e-12, float(np.mean(np.abs(tx_iq) ** 2)))
    noise_w = thermal_noise_power_watts(fs_hz, noise_figure_db=5.0)
    target_w = noise_w * (10.0 ** (snr_db / 10.0))
    ant_iq = tx_iq * math.sqrt(target_w / p_tx)
    rx = ReceiverChain(
        ReceiverConfig(
            receiver_id="rx0",
            center_freq_hz=fc_hz,
            sample_rate_hz=fs_hz,
            noise_figure_db=5.0,
            lna_gain_db=20.0,
            lna_p1db_dbm=-20.0,
            agc_enabled=agc_enabled,
            agc_target_dbfs=-18.0,
            agc_max_gain_db=95.0,
            adc_full_scale_dbm=-15.0,
            adc_bits=12,
            seed=derive_seed(seed, "df_rx", emitter.emitter_id),
        )
    )
    out = rx.process(ant_iq)
    return _unit_rms(out.iq)


def _summarize_engine_output(name: str, fs_hz: float, num_samples: int, out: dict[str, Any], wall_s: float) -> dict[str, Any]:
    obs = list(out.get("observations", []))
    trks = list(out.get("tracks", []))
    items = obs or trks
    label_counts = Counter(str(item.get("predicted_label", "unknown")) for item in items)
    modalities = Counter(str(item.get("modality", "unknown")) for item in items)
    confs = [float(item["confidence"]) for item in items if "confidence" in item]
    ood_scores = [float(item["ood_score"]) for item in items if "ood_score" in item]
    ood_flags = [bool(item.get("is_ood", False)) for item in items]
    dur_s = float(num_samples) / float(fs_hz)
    return {
        "case": name,
        "sample_rate_hz": fs_hz,
        "num_samples": num_samples,
        "signal_duration_s": round(dur_s, 5),
        "wall_ms": round(wall_s * 1000.0, 2),
        "rtf": round(wall_s / max(1e-9, dur_s), 3),
        "native_backend": out.get("native_backend"),
        "n_slices": int(out.get("n_slices", 0)),
        "n_observations": int(out.get("n_observations", len(obs))),
        "n_active_tracks": int(out.get("n_active_tracks", len(trks))),
        "top_predicted_labels": dict(label_counts.most_common(5)),
        "modalities": dict(modalities),
        "mean_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        "mean_ood_score": round(float(np.mean(ood_scores)), 4) if ood_scores else None,
        "ood_fraction": round(float(np.mean(ood_flags)), 4) if ood_flags else 0.0,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# DeciderFlow v4 x TorchSIG 3.0.0.dev0 Interoperability Report",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Engine Bundle (read-only):** `{report['bundle_dir']}`",
        f"- **Audio Episode:** `{report['episode_scenario']}` (`backend={report['audio_backend']}`)",
        "",
        "| Case | fs (Hz) | Obs / Tracks | Top Predicted Labels | Mean Conf | OOD Frac | Engine Wall (ms) |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in report["cases"]:
        lbls = ", ".join(f"{k}:{v}" for k, v in row["top_predicted_labels"].items()) or "none"
        lines.append(
            f"| `{row['case']}` | {row['sample_rate_hz']:,.0f} "
            f"| {row['n_observations']} / {row['n_active_tracks']} "
            f"| {lbls} | {row['mean_confidence']:.3f} | {row['ood_fraction']:.2f} | {row['wall_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Run read-only DeciderFlow x TorchSIG 3.0 interoperability evaluation."""
    parser = argparse.ArgumentParser(description="Read-only DeciderFlow x TorchSIG 3.0 interop evaluation")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out-json", type=Path, default=Path("reports/deciderflow_torchsig3_interop.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/deciderflow_torchsig3_interop.md"))
    parser.add_argument("--strict-clean-git", action="store_true")
    args = parser.parse_args()

    def _repo_git_state(rdir: Path) -> dict[str, Any]:
        if not (rdir / ".git").exists():
            return {"sha": "unknown", "dirty": None}
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(rdir), text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(rdir), text=True).strip())
        return {"sha": sha, "dirty": dirty}

    ts_git = _repo_git_state(_TORCHSIG_ROOT)
    df_git = _repo_git_state(_DECIDERFLOW_SRC.parent)
    if bool(args.strict_clean_git):
        if ts_git.get("dirty") is not False or df_git.get("dirty") is not False:
            raise RuntimeError(
                f"--strict-clean-git failed: torchsig_dirty={ts_git.get('dirty')}, deciderflow_dirty={df_git.get('dirty')}"
            )

    eng = DeciderFlowRFv4Engine.load(args.bundle, device="auto")
    ep = SeededTemplateEpisodeGenerator().generate("community_garden", seed=42)

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="torchsig_df_interop_") as tmp:
        cache = EpisodeAudioCache(Path(tmp) / "ep_audio")
        art = cache.get_or_render(ep, allow_generation=True, backend="auto", sample_rate_hz=48_000, channels=2)
        audio_src = cache.to_audio_source(art, end_policy="loop")
        payload_src = cache.to_payload_source(ep)

        cases: list[tuple[str, float, float, np.ndarray]] = []

        # 1-3. Continuous AM DSB, USB, LSB @ 64 kHz with real macOS speech
        for mode in ("dsb", "usb", "lsb"):
            am_em = AMBroadcastEmitter(
                AMBroadcastConfig(f"am_{mode}", mode=mode, center_freq_hz=7_100_000.0, native_sample_rate_hz=64_000.0),
                audio_src,
            )
            iq_am = _render_through_rx(am_em, f"am.broadcast.{mode}", 7_100_000.0, 64_000.0, 65_536, snr_db=22.0, seed=11)
            cases.append((f"am_{mode}_speech_64k", 7_100_000.0, 64_000.0, iq_am))

        # 4. FM Stereo + RDS @ 480 kHz with real macOS speech
        fm_em = FMRDSStereoEmitter(FMRDSConfig("fm0", center_freq_hz=98_500_000.0, native_sample_rate_hz=480_000.0), audio_src)
        iq_fm = _render_through_rx(fm_em, "fm.broadcast.stereo.rds", 98_500_000.0, 480_000.0, 65_536, snr_db=24.0, seed=22)
        cases.append(("fm_rds_stereo_480k", 98_500_000.0, 480_000.0, iq_fm))

        # 5. Wi-Fi 802.11g OFDM carrying episode CSV payload @ 20 MHz
        trace = schedule_udp_file_transfer(payload_src.data, chunk_size=128, rate_mbps=18.0)
        wifi_em = Wifi11aSessionEmitter(Wifi11aEmitterConfig("wifi0", band_mode="80211g", center_freq_hz=2_437_000_000.0), trace)
        n_wifi = max(32_768, wifi_em.total_required_samples(tail_pad=600))
        iq_wifi = _render_through_rx(
            wifi_em, "wifi.80211g.ofdm.udp", 2_437_000_000.0, 20_000_000.0, n_wifi, snr_db=24.0, seed=33, agc_enabled=False
        )
        cases.append(("wifi_11g_udp_20m", 2_437_000_000.0, 20_000_000.0, iq_wifi))

        # 6-7. GPS L1 C/A clean (-125 dBm) & blocker power ladder (-80..-15 dBm @ +500 kHz, single shift)
        fs_gps = 4_092_000.0
        n_gps = 32_768
        gps_em = GPSL1CAEmitter(GPSL1CAConfig("gps_prn1", prn=1, native_sample_rate_hz=fs_gps, doppler_hz=1200.0))
        cfg_g = SessionConfig(
            "gps_df",
            44,
            n_gps / fs_gps,
            (EmitterSpec("gps_prn1", "gnss.gps.l1ca", GPS_L1_CARRIER_HZ, fs_gps),),
            (ReceiverSpec("rx0", GPS_L1_CARRIER_HZ, fs_gps),),
            checkpoint_interval_samples=n_gps,
        )
        gps_base = SessionRenderer(cfg_g, {"gps_prn1": gps_em}).render_chunks("rx0", n_gps, n_gps)[0].post_rx_iq.astype(np.complex128)
        weak_gps = gps_base * math.sqrt(dbm_to_watts(-125.0))
        rx_gps_cfg = ReceiverConfig("rx0", GPS_L1_CARRIER_HZ, fs_gps, noise_figure_db=3.0, lna_gain_db=20.0, lna_p1db_dbm=-25.0, seed=44)
        iq_gps_clean = _unit_rms(ReceiverChain(rx_gps_cfg).process_components({"gps_prn1": weak_gps}).iq)
        cases.append(("gps_l1ca_clean_4p092m", GPS_L1_CARRIER_HZ, fs_gps, iq_gps_clean))

        ones_blk = np.ones(n_gps, dtype=np.complex128)
        for blk_dbm in (-80, -70, -60, -50, -40, -30, -25, -20, -15):
            blocker = math.sqrt(dbm_to_watts(float(blk_dbm))) * ones_blk
            iq_gps_blk = _unit_rms(
                ReceiverChain(rx_gps_cfg).process_components(
                    {"gps_prn1": weak_gps, "blocker": blocker},
                    component_freqs_hz={"gps_prn1": GPS_L1_CARRIER_HZ, "blocker": GPS_L1_CARRIER_HZ + 500_000.0},
                ).iq
            )
            default_blocker_dbm = -15
            tag = "gps_l1ca_with_blocker" if blk_dbm == default_blocker_dbm else f"gps_l1ca_blocker_{blk_dbm}dbm"
            cases.append((tag, GPS_L1_CARRIER_HZ, fs_gps, iq_gps_blk))

        for name, fc_hz, fs_hz, iq_c64 in cases:
            eng.reset_stream_state()
            frame = CaptureFrame(iq=iq_c64, sample_rate_hz=fs_hz, center_freq_hz=fc_hz, timestamp_s=0.0, capture_id=name)
            t0 = time.perf_counter()
            out = eng.ingest_frame(frame, collect_stage_timings=True)
            wall_s = time.perf_counter() - t0
            row = _summarize_engine_output(name, fs_hz, iq_c64.size, out, wall_s)
            rows.append(row)
            print(
                f"[df-interop] {name:24s} | obs={row['n_observations']:2d} "
                f"| labels={row['top_predicted_labels']} | conf={row['mean_confidence']:.3f} | ood={row['ood_fraction']:.2f}",
                flush=True,
            )

    report = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "bundle_dir": str(args.bundle),
        "provenance": {
            "strict_clean_git": bool(args.strict_clean_git),
            "torchsig_sha": ts_git["sha"],
            "torchsig_git_dirty": ts_git["dirty"],
            "deciderflow_sha": df_git["sha"],
            "deciderflow_git_dirty": df_git["dirty"],
        },
        "episode_scenario": ep.scenario,
        "audio_backend": art.backend,
        "cases": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_markdown(report), encoding="utf-8")
    print(f"DeciderFlow interop report complete -> {args.out_json} & {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
