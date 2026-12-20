"""Snapshot Phase 0 baseline metrics, versions, git ancestry, and external tool availability."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import platform
import subprocess
import sys
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

import torchsig
from tests.interop.docker_runner import get_interop_tool_status
from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.geo.datasets import Receiver, TorchSigGeoDataset, Transmitter
from torchsig.geo.transforms import PathDelay, PathLoss
from torchsig.geo.types import GeoPoint
from torchsig.utils.defaults import TorchSigDefaults

SEED = 20261214
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "reports" / "phase0_baseline_snapshot.json"
BENCH_GENERATORS = ("bpsk", "qpsk", "am-dsb", "fm", "ofdm-64", "80211a")
CORE_PACKAGES = ("torch", "numpy", "scipy", "h5py", "numba", "soundfile", "pyyaml", "sigmf")
RT_PACKAGES = ("sionna-rt", "mitsuba", "drjit", "trimesh")


def _git_output(*args: str) -> str:
    git_bin = "git"
    proc = subprocess.run([git_bin, "-C", str(REPO_ROOT), *args], check=False, capture_output=True, text=True)  # noqa: S603
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _safe_version(pkg: str) -> str | None:
    try:
        return importlib_metadata.version(pkg)
    except importlib_metadata.PackageNotFoundError:
        return None


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"torchsig": torchsig.__version__}
    for pkg in CORE_PACKAGES:
        out[pkg] = _safe_version(pkg)
    return out


def _probe_pcl_rt_env() -> dict[str, Any]:
    import os
    pcl_py = Path(os.environ.get("TORCHSIG_SIONNA_PYTHON", "python3"))
    if not pcl_py.is_file():
        return {"available": False, "python": str(pcl_py), "versions": {}}
    code = (
        "import importlib.metadata as m, json; "
        f"pkgs = {list(RT_PACKAGES)!r}; "
        "print(json.dumps({p: m.version(p) for p in pkgs}))"
    )
    proc = subprocess.run([str(pcl_py), "-c", code], check=False, capture_output=True, text=True)  # noqa: S603
    if proc.returncode != 0:
        return {"available": False, "python": str(pcl_py), "stderr": proc.stderr.strip()}
    return {"available": True, "python": str(pcl_py), "versions": json.loads(proc.stdout)}


def _benchmark_legacy_generator(gen_name: str, num_samples: int = 8) -> dict[str, Any]:
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    ds = TorchSigIterableDataset(metadata=meta, signal_generators=[gen_name], seed=SEED)
    it = iter(ds)
    sr = float(meta["sample_rate"])
    sample_len = int(meta["num_iq_samples_dataset"])

    hasher = hashlib.sha256()
    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(num_samples):
        sig = next(it)
        arr = sig.data if hasattr(sig, "data") else np.asarray(sig[0])
        hasher.update(np.ascontiguousarray(arr, dtype=np.complex64).tobytes())
    elapsed_s = max(1e-9, time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_samples = num_samples * sample_len
    iq_seconds = total_samples / sr
    return {
        "signal_generator": gen_name,
        "num_samples": num_samples,
        "sample_rate_hz": sr,
        "samples_per_item": sample_len,
        "iq_sha256": hasher.hexdigest(),
        "wall_seconds": round(elapsed_s, 6),
        "iq_seconds": iq_seconds,
        "iq_seconds_per_wall_second": round(iq_seconds / elapsed_s, 3),
        "samples_per_second": round(total_samples / elapsed_s, 1),
        "peak_python_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
    }


def _benchmark_legacy_geo() -> dict[str, Any]:
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    tx_ds = TorchSigIterableDataset(metadata=meta, signal_generators=["bpsk"], seed=SEED)
    tx = Transmitter(tx_ds, GeoPoint(lat=35.0, lon=-140.0, alt=30.0), identifier="tx0")
    rx0 = Receiver(GeoPoint(lat=35.0, lon=-140.0001, alt=1.5), sample_rate=float(meta["sample_rate"]), identifier="rx0")
    rx1 = Receiver(GeoPoint(lat=35.0, lon=-140.0003, alt=1.5), sample_rate=float(meta["sample_rate"]), identifier="rx1")
    geo_ds = TorchSigGeoDataset(
        transmitters=[tx],
        receivers=[rx0, rx1],
        channel_transforms=[PathLoss(model="free_space"), PathDelay()],
        seed=SEED,
    )
    it = iter(geo_ds)
    hasher = hashlib.sha256()
    t0 = time.perf_counter()
    count = 4
    total_samples = 0
    for _ in range(count):
        sig = next(it)
        arr = np.ascontiguousarray(sig.data, dtype=np.complex64)
        total_samples += arr.size
        hasher.update(arr.tobytes())
    elapsed_s = max(1e-9, time.perf_counter() - t0)
    sr = float(meta["sample_rate"])
    return {
        "num_items": count,
        "total_samples": total_samples,
        "sample_rate_hz": sr,
        "iq_sha256": hasher.hexdigest(),
        "wall_seconds": round(elapsed_s, 6),
        "iq_seconds_per_wall_second": round((total_samples / sr) / elapsed_s, 3),
    }


def main() -> int:
    """Run Phase 0 baseline capture and write JSON report."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_lines = _git_output("log", "--oneline", "-n", "12").splitlines()
    payload = {
        "schema_version": "phase0_baseline_snapshot_v1",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "platform": {
            "system": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "git": {
            "branch": _git_output("rev-parse", "--abbrev-ref", "HEAD"),
            "head_sha": _git_output("rev-parse", "HEAD"),
            "integration_base_sha": _git_output("rev-parse", "integration/all-6-prs"),
            "recent_commits": log_lines,
        },
        "packages": _package_versions(),
        "external_rt_env": _probe_pcl_rt_env(),
        "interop_tools": get_interop_tool_status(),
        "legacy_benchmarks": {name: _benchmark_legacy_generator(name) for name in BENCH_GENERATORS},
        "legacy_geo_benchmark": _benchmark_legacy_geo(),
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} (torchsig_version={payload['packages']['torchsig']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
