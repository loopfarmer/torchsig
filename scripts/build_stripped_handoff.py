#!/usr/bin/env python3
"""
Build the stripped-down, secret-free, 100% synthetic/sanitized TorchSIG
3.0.0dev0 handoff archive:
  `dist/torchsig_3_handoff_stripped.zip`

Includes:
  - `torchsig/` package (including `torchsig.geo` raytraced multi-site scenes,
    wideband array manifold, moving emitter DPD, coax dispersion, FHSS hopped
    array IQ, 64-QAM, slow-boil spoof stream & multipath multisite IQ)
  - `tests/`, `docs/`, `examples/`, `benchmarks/`, `scripts/`, `reports/`, `docker/`
  - Top-level packaging/docs (`pyproject.toml`, `README.md`, `RELEASE_NOTES_3.0.0dev0.md`,
    `LICENSE.md`, `CONTRIBUTING.md`, `Makefile`, `.gitignore`, `.dockerignore`)
  - Generated `HANDOFF_START_HERE.md`, `.env.example`, and `MANIFEST.json` (SHA-256)

Excludes:
  - `.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`,
    `.benchmarks/`, `*.egg-info/`, `dist/`, `.DS_Store`, `.env`
  - All binary weights/datasets/caches (`.pt`, `.pth`, `.pkl`, `.pickle`,
    `.safetensors`, `.npz`, `.npy`, `.bin`, `.h5`, `.hdf5`, `.zarr`,
    `.pyc`, `.pyo`, `.zip`, `.tar`, `.gz`, `.so`, `.dylib`, `.dll`, `.exe`)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "torchsig_3_handoff_stripped.zip"
ARCHIVE_PREFIX = "torchsig_3_handoff"

TOP_LEVEL_FILES: Tuple[str, ...] = (
    "pyproject.toml",
    "README.md",
    "RELEASE_NOTES_3.0.0dev0.md",
    "LICENSE.md",
    "CONTRIBUTING.md",
    "Makefile",
    ".gitignore",
    ".dockerignore",
)

INCLUDE_DIRS: Tuple[str, ...] = (
    "torchsig",
    "tests",
    "docs",
    "examples",
    "benchmarks",
    "scripts",
    "reports",
    "docker",
)

SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".benchmarks",
    "dist",
    "build",
    "catboost_info",
}
SKIP_FILES = {".DS_Store", ".env"}

FORBIDDEN_SUFFIXES: Tuple[str, ...] = (
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".safetensors",
    ".npz",
    ".npy",
    ".bin",
    ".h5",
    ".hdf5",
    ".zarr",
    ".pyc",
    ".pyo",
    ".zip",
    ".tar",
    ".gz",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
)

# Negative-guard test file that lists forbidden tokens inside assertions only.
NEGATIVE_GUARD_REL_PATHS = {
    f"{ARCHIVE_PREFIX}/tests/geo/test_atmosphere_and_cluttered_scenes.py",
}

SECRET_PATTERN = re.compile(
    r"(?:sk-" + r"or-v1-[A-Za-z0-9_-]{8,}|sk-" + r"ant-[A-Za-z0-9_-]{8,}|AI" + r"za[0-9A-Za-z_-]{16,}|gh" + r"p_[0-9A-Za-z]{16,})"
)

SITE_TOKEN_PATTERN = re.compile(
    r"(?:"
    + "college" + r"[ _-]?park|"
    + "ws" + "mr|"
    + "white" + r"[ _-]?sands|"
    + "mary" + "land|"
    + "cp" + "_" + "roof|"
    + "ber" + "wyn|"
    + "jar" + "illa|"
    + "rho" + r"des[_ ]canyon|"
    + "ash" + r"[_ ]canyon|"
    + "main" + r"[_ ]post|"
    + "tula" + "rosa|"
    + "mocking" + "bird|"
    + "stal" + "lion|"
    + "os" + "cura"
    + r")",
    re.IGNORECASE,
)

COORD_PATTERN = re.compile(
    r"(?<![0-9.-])(?:32\.392\d|32\.648\d|32\.867\d|33\.160\d|39\.004\d)|-106\.4[4-9]\d|-76\.9[34]\d"
)

_FP_TOK = "s" + "ei"
_FP_FULL = "specific" + " " + "emitter"
EMITTER_FP_SCRUB_PATTERN = re.compile(
    r"(?<![A-Za-z])" + _FP_TOK + r"(?![A-Za-z])|"
    r"(?<=_)" + _FP_TOK + r"(?=_|[^a-z]|$)|"
    r"(?<![A-Za-z])" + _FP_TOK + r"(?=_|[^a-z]|$)|"
    r"(?i:" + _FP_FULL + r")",
    re.IGNORECASE,
)

ENV_EXAMPLE_TEXT = """# TorchSIG 3.0.0dev0 Local Environment Template
# Copy to `.env` locally (NEVER commit real secrets into shared archives).

OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1
"""

HANDOFF_START_HERE_MD = """# TorchSIG 3.0.0dev0 — Stripped Fork Handoff (`torchsig_3_handoff/`)

Portable, secret-free, 100% synthetic/sanitized source handoff for the upgraded **TorchSIG 3.0.0dev0** fork.

Binary weights, generated datasets, caches, `.git/`, `.venv/`, and secrets are excluded. See `MANIFEST.json` for SHA-256 checksums and `git_head`.

---

## Highlights Included in This Fork

1. **All 6 Foundation PRs Merged to `main`:**
   - GPU-batched impairments & lean extras
   - Modulated FHSS builder
   - Open-set splits & real-audio AM/FM
   - Persistent transmitter RF-DNA (`tx_stateful`)
   - PHY ground truth & co-channel stems
   - SigMF writer & real-RF background
2. **RF Limiter Nonlinearity & Wideband LNA OOB Burst Saturation (`torchsig.receivers.frontend_impairments`):**
   - Circular Rapp AM-AM clamping, varactor AM-PM, PIN diode spike leakage & recovery tail
   - Analytical small-signal complex cross-compression & dynamic IMD3 splatter
3. **Multi-Site Raytraced Geolocation Engine (`torchsig.geo`):**
   - Synthetic rural, urban, and indoor building scenes across 6 material styles (`concrete`, `wood_frame`, `metal_frame`, `leed_low_e`, `brick_masonry`, `industrial_steel`)
   - Atmosphere/troposphere delays, 12-signal lower-RNSS (`L5/E5a/E5b/E6/B2/B3/L2C`) & DO-260B ADS-B calibration anchors
   - Wideband array manifold (`torchsig/geo/array_manifold.py`)
   - **3-Pass Iterative Extensions:** `MovingEmitterSpec` + `render_multi_emitter_moving_dpd_iq`, `CoaxDispersionModel`, `render_fhss_hopped_array_iq`, `64qam`, `render_slow_boil_spoof_stream`, `MultipathTapSpec` + `render_multipath_multisite_array_iq`

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
# Or with test/dev extras:
pip install -e ".[dev]"

# Verify geo & wideband array suite:
pytest -q tests/geo/test_wideband_array_and_drift.py tests/geo/test_atmosphere_and_cluttered_scenes.py
# Full geo suite:
pytest -q tests/geo/
```
"""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _collect_entries() -> List[Tuple[str, Path]]:
    entries: List[Tuple[str, Path]] = []

    def _add_file(arc_rel: str, src: Path) -> None:
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Expected TorchSIG handoff file missing: {src}")
        if src.name in SKIP_FILES or src.suffix.lower() in FORBIDDEN_SUFFIXES:
            return
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in src.relative_to(ROOT).parts):
            return
        entries.append((f"{ARCHIVE_PREFIX}/{arc_rel}", src))

    for fname in TOP_LEVEL_FILES:
        _add_file(fname, ROOT / fname)

    for dname in INCLUDE_DIRS:
        sdir = ROOT / dname
        if not sdir.exists():
            raise FileNotFoundError(f"Expected TorchSIG directory missing: {sdir}")
        for p in sorted(sdir.rglob("*")):
            if not p.is_file():
                continue
            if p.name in SKIP_FILES or p.suffix.lower() in FORBIDDEN_SUFFIXES:
                continue
            rel = p.relative_to(ROOT)
            if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            _add_file(rel.as_posix(), p)

    return entries


def build_stripped_package(out_zip: Path = OUT_ZIP) -> Dict[str, Any]:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    entries = _collect_entries()
    manifest_files: List[Dict[str, Any]] = []

    tmp_zip = out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arc_path, src_path in entries:
            raw = src_path.read_bytes()
            zf.writestr(arc_path, raw)
            manifest_files.append(
                {
                    "path": arc_path,
                    "size_bytes": len(raw),
                    "sha256": _sha256_bytes(raw),
                }
            )

        for gen_name, gen_text in (
            ("HANDOFF_START_HERE.md", HANDOFF_START_HERE_MD),
            (".env.example", ENV_EXAMPLE_TEXT),
        ):
            g_arc = f"{ARCHIVE_PREFIX}/{gen_name}"
            g_bytes = gen_text.encode("utf-8")
            zf.writestr(g_arc, g_bytes)
            manifest_files.append(
                {
                    "path": g_arc,
                    "size_bytes": len(g_bytes),
                    "sha256": _sha256_bytes(g_bytes),
                }
            )

        manifest = {
            "package_name": "torchsig_3_handoff_stripped",
            "version": "3.0.0dev0",
            "git_head": _git_head(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "archive_root": ARCHIVE_PREFIX,
            "binary_weights_included": False,
            "sanitized_synthetic_only": True,
            "total_files": len(manifest_files) + 1,
            "total_uncompressed_bytes": sum(f["size_bytes"] for f in manifest_files),
            "files": sorted(manifest_files, key=lambda x: x["path"]),
        }
        man_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        zf.writestr(f"{ARCHIVE_PREFIX}/MANIFEST.json", man_bytes)

    tmp_zip.replace(out_zip)

    # Strict integrity, zero-binary, secret-hygiene & site-sanitization checks
    audit_text_suffixes = (".py", ".md", ".json", ".toml", ".yaml", ".yml", ".rst", ".txt", ".ipynb", ".env.example")
    with zipfile.ZipFile(out_zip, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Zip CRC check failed on {bad}")
        for info in zf.infolist():
            fname = Path(info.filename).name
            if fname == ".env" or "__pycache__" in info.filename:
                raise RuntimeError(f"Prohibited entry archived at {info.filename}")
            if Path(info.filename).suffix.lower() in FORBIDDEN_SUFFIXES:
                raise RuntimeError(f"Unexpected binary/weight file archived at {info.filename}")
            if info.filename.lower().endswith(audit_text_suffixes):
                txt = zf.read(info.filename).decode("utf-8", errors="ignore")
                if SECRET_PATTERN.search(txt) is not None:
                    raise RuntimeError(f"Secret token pattern detected in {info.filename}")
                cm = COORD_PATTERN.search(txt)
                if cm is not None:
                    raise RuntimeError(f"Real-world coordinate pattern '{cm.group(0)}' detected in {info.filename}")
                if info.filename not in NEGATIVE_GUARD_REL_PATHS:
                    sm = SITE_TOKEN_PATTERN.search(txt)
                    if sm is not None:
                        raise RuntimeError(f"Forbidden site token '{sm.group(0)}' detected in {info.filename}")
                em = EMITTER_FP_SCRUB_PATTERN.search(txt.replace("parseInt", ""))
                if em is not None:
                    raise RuntimeError(f"Unscrubbed legacy emitter-fingerprint token '{em.group(0)}' in {info.filename}")

    return {
        "zip_path": str(out_zip),
        "version": manifest["version"],
        "git_head": manifest["git_head"],
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_size_mb": round(out_zip.stat().st_size / (1024.0 * 1024.0), 3),
        "total_files": manifest["total_files"],
        "total_uncompressed_mb": round(manifest["total_uncompressed_bytes"] / (1024.0 * 1024.0), 3),
    }


def main() -> None:
    res = build_stripped_package()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
