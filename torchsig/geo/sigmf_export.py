"""Multi-site dual-channel SigMF 1.0 capture suite exporter and loader."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.geo.gnss_constellation import DualAntennaCalCapture, DualAntennaSearchCapture

__all__ = [
    "export_dual_antenna_tdm_scenario_sigmf",
    "load_sigmf_with_meta",
    "write_sigmf_pair",
]


def _safe_stem(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(name))


def write_sigmf_pair(
    out_dir: str | Path,
    stem: str,
    iq: np.ndarray,
    sample_rate_hz: float,
    center_freq_hz: float,
    *,
    datatype: str = "ci16_le",
    extra_global: dict[str, Any] | None = None,
    extra_capture: dict[str, Any] | None = None,
    annotations: Sequence[dict[str, Any]] = (),
) -> tuple[Path, Path]:
    """Write a SigMF 1.0 (`.sigmf-data`, `.sigmf-meta`) pair preserving exact amplitude scale."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base = _safe_stem(stem)
    data_path = out_path / f"{base}.sigmf-data"
    meta_path = out_path / f"{base}.sigmf-meta"

    z = np.asarray(iq, dtype=np.complex64).ravel()
    dt = str(datatype).lower().strip()
    sc16_scale = 1.0
    if dt == "ci16_le":
        if z.size:
            pk = max(float(np.max(np.abs(z.real))), float(np.max(np.abs(z.imag))), 1e-12)
            # Leave slight headroom to avoid int16 saturation
            sc16_scale = 32767.0 / (pk * 1.02)
            inter = np.empty(z.size * 2, dtype=np.int16)
            inter[0::2] = np.clip(np.round(z.real * sc16_scale), -32768.0, 32767.0).astype("<i2")
            inter[1::2] = np.clip(np.round(z.imag * sc16_scale), -32768.0, 32767.0).astype("<i2")
            data_path.write_bytes(inter.astype("<i2", copy=False).tobytes())
        else:
            data_path.write_bytes(b"")
    elif dt == "cf32_le":
        inter_f = np.empty(z.size * 2, dtype="<f4")
        inter_f[0::2] = z.real
        inter_f[1::2] = z.imag
        data_path.write_bytes(inter_f.tobytes())
    else:
        raise ValueError(f"Unsupported SigMF datatype {datatype!r}; expected 'ci16_le' or 'cf32_le'")

    global_obj: dict[str, Any] = {
        "core:datatype": dt,
        "core:sample_rate": float(sample_rate_hz),
        "core:version": "1.0.0",
        "core:num_channels": 1,
        "deciderflow:sc16_scale": float(sc16_scale),
        "deciderflow:num_samples": int(z.size),
    }
    if extra_global:
        global_obj.update(extra_global)

    cap_obj: dict[str, Any] = {
        "core:sample_start": 0,
        "core:frequency": float(center_freq_hz),
    }
    if extra_capture:
        cap_obj.update(extra_capture)

    meta = {
        "global": global_obj,
        "captures": [cap_obj],
        "annotations": [dict(a) for a in annotations],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return data_path, meta_path


def load_sigmf_with_meta(meta_or_data_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a SigMF 1.0 pair written by `write_sigmf_pair` restoring exact complex64 scale."""
    p = Path(meta_or_data_path)
    if p.suffix == ".sigmf-meta":
        meta_path = p
        data_path = p.with_suffix(".sigmf-data")
    elif p.suffix == ".sigmf-data":
        data_path = p
        meta_path = p.with_suffix(".sigmf-meta")
    else:
        meta_path = p.with_suffix(".sigmf-meta")
        data_path = p.with_suffix(".sigmf-data")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    glob = meta.get("global", {})
    dt = str(glob.get("core:datatype", "cf32_le")).lower().strip()
    raw = data_path.read_bytes()
    if not raw:
        return np.zeros(0, dtype=np.complex64), meta

    if dt == "ci16_le":
        scale = max(float(glob.get("deciderflow:sc16_scale", 32768.0)), 1e-12)
        inter = np.frombuffer(raw, dtype="<i2").astype(np.float64) / scale
        iq = (inter[0::2] + 1j * inter[1::2]).astype(np.complex64)
    elif dt == "cf32_le":
        inter = np.frombuffer(raw, dtype="<f4")
        iq = (inter[0::2] + 1j * inter[1::2]).astype(np.complex64)
    else:
        raise ValueError(f"Unsupported SigMF datatype {dt!r}")
    return iq, meta


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return 0.0 if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (tuple, list)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return obj


def export_dual_antenna_tdm_scenario_sigmf(
    out_dir: str | Path,
    scenario_name: str,
    cal_captures: Sequence[DualAntennaCalCapture],
    search_captures: Sequence[DualAntennaSearchCapture],
    *,
    datatype: str = "ci16_le",
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Export multi-cycle dual-antenna `CAL/SYNC` + `SEARCH/AOA` captures and `scenario_manifest.json`."""
    scen_dir = Path(out_dir) / _safe_stem(scenario_name)
    scen_dir.mkdir(parents=True, exist_ok=True)
    files_index: dict[str, dict[str, dict[str, dict[str, str]]]] = {
        "cal_sync": {},
        "search_aoa": {},
    }
    cycles_meta: list[dict[str, Any]] = []

    n_cyc = max(len(cal_captures), len(search_captures))
    ref_masts = (
        cal_captures[0].mast_specs
        if cal_captures
        else (search_captures[0].mast_specs if search_captures else ())
    )
    sv_list = cal_captures[0].sv_ephemeris if cal_captures else ()
    adsb_list = cal_captures[0].adsb_aircraft if cal_captures else ()

    for cyc in range(n_cyc):
        cyc_rec: dict[str, Any] = {"cycle_idx": cyc}
        if cyc < len(cal_captures):
            cap = cal_captures[cyc]
            ck = str(cyc)
            files_index["cal_sync"][ck] = {}
            for sid in sorted(cap.site_iq_ch0.keys()):
                paths_pair: dict[str, str] = {}
                for ch_i, arr in ((0, cap.site_iq_ch0[sid]), (1, cap.site_iq_ch1[sid])):
                    stem = f"c{cyc:02d}_cal_{sid}_ch{ch_i}"
                    _dp, mp = write_sigmf_pair(
                        scen_dir,
                        stem,
                        arr,
                        cap.sample_rate_hz,
                        cap.fc_lo_hz,
                        datatype=datatype,
                        extra_global={
                            "deciderflow:scenario": str(scenario_name),
                            "deciderflow:mode": "cal_sync",
                            "deciderflow:cycle_idx": int(cyc),
                            "deciderflow:site_id": str(sid),
                            "deciderflow:channel_idx": int(ch_i),
                            "deciderflow:local_sample_offset": int(cap.local_sample_offsets[sid]),
                            "deciderflow:epoch_time_s": float(cap.epoch_time_s),
                        },
                    )
                    paths_pair[f"ch{ch_i}_meta"] = mp.name
                files_index["cal_sync"][ck][sid] = paths_pair
            cyc_rec["cal_sync"] = {
                "fc_lo_hz": float(cap.fc_lo_hz),
                "sample_rate_hz": float(cap.sample_rate_hz),
                "epoch_time_s": float(cap.epoch_time_s),
                "active_signals": list(cap.active_signals),
                "local_sample_offsets": {k: int(v) for k, v in cap.local_sample_offsets.items()},
                "true_clock_offsets_s": {k: float(v) for k, v in cap.true_clock_offsets_s.items()},
                "true_freq_offsets_ppm": {k: float(v) for k, v in cap.true_freq_offsets_ppm.items()},
            }

        if cyc < len(search_captures):
            scap = search_captures[cyc]
            ck = str(cyc)
            files_index["search_aoa"][ck] = {}
            for sid in sorted(scap.site_iq_ch0.keys()):
                paths_pair = {}
                for ch_i, arr in ((0, scap.site_iq_ch0[sid]), (1, scap.site_iq_ch1[sid])):
                    stem = f"c{cyc:02d}_search_{sid}_ch{ch_i}"
                    _dp, mp = write_sigmf_pair(
                        scen_dir,
                        stem,
                        arr,
                        scap.sample_rate_hz,
                        scap.fc_search_hz,
                        datatype=datatype,
                        extra_global={
                            "deciderflow:scenario": str(scenario_name),
                            "deciderflow:mode": "search_aoa",
                            "deciderflow:cycle_idx": int(cyc),
                            "deciderflow:site_id": str(sid),
                            "deciderflow:channel_idx": int(ch_i),
                            "deciderflow:local_sample_offset": int(scap.local_sample_offsets[sid]),
                            "deciderflow:epoch_time_s": float(scap.epoch_time_s),
                        },
                    )
                    paths_pair[f"ch{ch_i}_meta"] = mp.name
                files_index["search_aoa"][ck][sid] = paths_pair
            cyc_rec["search_aoa"] = {
                "fc_search_hz": float(scap.fc_search_hz),
                "sample_rate_hz": float(scap.sample_rate_hz),
                "epoch_time_s": float(scap.epoch_time_s),
                "holdover_dt_s": float(scap.holdover_dt_s),
                "local_sample_offsets": {k: int(v) for k, v in scap.local_sample_offsets.items()},
                "true_clock_offsets_s": {k: float(v) for k, v in scap.true_clock_offsets_s.items()},
                "true_freq_offsets_ppm": {k: float(v) for k, v in scap.true_freq_offsets_ppm.items()},
                "emitter_truth": _json_safe(list(scap.emitter_truth)),
            }

        cycles_meta.append(cyc_rec)

    manifest = {
        "schema_version": "1.0",
        "scenario_name": str(scenario_name),
        "datatype": str(datatype),
        "n_cycles": int(n_cyc),
        "mast_specs": [_json_safe(asdict(m)) for m in ref_masts],
        "sv_ephemeris": [_json_safe(asdict(sv)) for sv in sv_list],
        "adsb_aircraft": [_json_safe(asdict(ac)) for ac in adsb_list],
        "cycles": cycles_meta,
        "files": files_index,
        "extra_metadata": _json_safe(extra_metadata or {}),
    }
    manifest_path = scen_dir / "scenario_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
