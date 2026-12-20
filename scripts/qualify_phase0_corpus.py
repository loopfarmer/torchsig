"""Qualify locally frozen open IQ captures into a split-audited corpus manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torchsig.content.corpus_manifest import (
    CalibrationMeta,
    CaptureProvenance,
    CorpusAssetEntry,
    CorpusManifest,
    compute_file_sha256,
)
from torchsig.content.split_audit import assert_no_split_leakage

REPO_ROOT = Path(__file__).resolve().parents[1]
import os
OPEN_IQ_DIR = Path(os.environ.get("TORCHSIG_OPEN_IQ_ROOT", "data/open_iq_bench"))
OUTPUT_MANIFEST = REPO_ROOT / "reports" / "phase0_corpus_manifest.yaml"


def _parse_sigmf_meta(meta_path: Path) -> dict[str, Any]:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def build_manifest() -> CorpusManifest:
    """Inspect local open_iq_bench assets by reference and freeze them in blind test split."""
    if not OPEN_IQ_DIR.is_dir():
        raise FileNotFoundError(f"Expected local open_iq_bench dir at {OPEN_IQ_DIR}")

    assets: list[CorpusAssetEntry] = []

    panoradio_path = OPEN_IQ_DIR / "panoradio_hf_subset.npz"
    if panoradio_path.is_file():
        assets.append(
            CorpusAssetEntry(
                asset_id="panoradio_hf_subset",
                path=str(panoradio_path),
                sha256=compute_file_sha256(panoradio_path),
                split="test",
                parent_capture_id="panoradio_hf_capture_01",
                receiver_id="rx_panoradio_sdr",
                site_id="hf_web_rx",
                day_id="frozen_20261209",
                provenance=CaptureProvenance(
                    source_name="Panoradio HF Open IQ Subset",
                    source_url="https://panoradio-sdr.de/radio-signal-classification-dataset/",
                    license="research_reference",
                    redistributable=False,
                ),
                calibration=CalibrationMeta(
                    power_plane="normalized_digital",
                    sample_format="complex128",
                    sample_rate_hz=6000.0,
                    center_freq_hz=None,
                    gain_state="normalized",
                ),
                evidence_level="measured",
                notes="360 x 2048 HF captures across 8 modes (am, usb, lsb, morse, psk31, rtty45_170, olivia16_500, navtex).",
            )
        )

    chicago_data = OPEN_IQ_DIR / "chicago_am_slice.sigmf-data"
    chicago_meta_p = OPEN_IQ_DIR / "chicago_am_slice.sigmf-meta"
    if chicago_data.is_file() and chicago_meta_p.is_file():
        meta = _parse_sigmf_meta(chicago_meta_p)
        g = meta.get("global", {})
        caps = meta.get("captures") or [{}]
        assets.append(
            CorpusAssetEntry(
                asset_id="chicago_am_broadcast_slice",
                path=str(chicago_data),
                sha256=compute_file_sha256(chicago_data),
                split="test",
                parent_capture_id="chicago_mw_capture_01",
                receiver_id="rx_chicago_rtlsdr_or_sdrplay",
                site_id="chicago_il",
                day_id="frozen_20261209",
                provenance=CaptureProvenance(
                    source_name="Chicago MW AM SigMF Slice",
                    license="research_reference",
                    redistributable=False,
                ),
                calibration=CalibrationMeta(
                    power_plane="adc_relative",
                    sample_format=str(g.get("core:datatype", "ci16_le")),
                    sample_rate_hz=float(g["core:sample_rate"]) if g.get("core:sample_rate") else None,
                    center_freq_hz=float(caps[0]["core:frequency"]) if caps[0].get("core:frequency") is not None else None,
                    gain_state="captured_hw_gain",
                ),
                evidence_level="measured",
                notes="Continuous real-world AM broadcast band slice in SigMF format.",
            )
        )

    intelsat_data = OPEN_IQ_DIR / "intelsat37e.sigmf-data"
    intelsat_meta_p = OPEN_IQ_DIR / "intelsat37e.sigmf-meta"
    if intelsat_data.is_file() and intelsat_meta_p.is_file():
        meta = _parse_sigmf_meta(intelsat_meta_p)
        g = meta.get("global", {})
        caps = meta.get("captures") or [{}]
        assets.append(
            CorpusAssetEntry(
                asset_id="intelsat37e_geo_cband",
                path=str(intelsat_data),
                sha256=compute_file_sha256(intelsat_data),
                split="test",
                parent_capture_id="intelsat37e_zenodo_13371136",
                receiver_id="rx_geo_dish_station",
                site_id="geo_cband_rx",
                day_id="frozen_20261209",
                provenance=CaptureProvenance(
                    source_name="Intelsat 37e GEO C-band SigMF",
                    source_url="https://zenodo.org/records/13371136",
                    license="CC-BY-4.0",
                    redistributable=True,
                ),
                calibration=CalibrationMeta(
                    power_plane="adc_relative",
                    sample_format=str(g.get("core:datatype", "unknown")),
                    sample_rate_hz=float(g["core:sample_rate"]) if g.get("core:sample_rate") else None,
                    center_freq_hz=float(caps[0]["core:frequency"]) if caps[0].get("core:frequency") is not None else None,
                    gain_state="captured_lnb_sdr",
                ),
                evidence_level="measured",
                notes="GEO satellite C-band transponder recording (in RF-source-catalog.json).",
            )
        )

    rml_path = OPEN_IQ_DIR / "radioml2018_samples.parquet"
    if rml_path.is_file():
        assets.append(
            CorpusAssetEntry(
                asset_id="radioml2018_ota_subset",
                path=str(rml_path),
                sha256=compute_file_sha256(rml_path),
                split="test",
                parent_capture_id="deepsig_radioml2018_01a",
                receiver_id="rx_usrp_b210_ota",
                site_id="ota_testbed",
                day_id="frozen_20261209",
                provenance=CaptureProvenance(
                    source_name="RadioML 2018.01A Sample Subset",
                    source_url="https://www.deepsig.ai/datasets",
                    license="CC-BY-NC-SA-4.0",
                    redistributable=False,
                ),
                calibration=CalibrationMeta(
                    power_plane="normalized_digital",
                    sample_format="float32_iq_parquet",
                    sample_rate_hz=None,
                    center_freq_hz=900e6,
                    gain_state="normalized",
                ),
                evidence_level="measured",
                notes="24-class real OTA modulation recognition holdout subset.",
            )
        )

    pending = (
        {
            "candidate_id": "librispeech_dev_clean",
            "purpose": "Speaker-disjoint natural speech fixture for broadcast AM/FM and digital voice",
            "url": "https://www.openslr.org/12",
            "status": "pending_download_and_speaker_split",
        },
        {
            "candidate_id": "wisig_ucla",
            "purpose": "Multi-day, multi-receiver measured Wi-Fi benchmark",
            "url": "https://cores.ee.ucla.edu/downloads/datasets/wisig/",
            "status": "pending_download_raw_packet_qualification",
        },
        {
            "candidate_id": "gnss_sdr_first_fix",
            "purpose": "Measured GPS L1 C/A raw IF capture + first-fix baseline",
            "url": "https://gnss-sdr.org/my-first-fix/",
            "status": "pending_phase5_gnss_onboarding",
        },
    )

    manifest = CorpusManifest(
        collection_id="torchsig_phase0_frozen_real_iq_v1",
        assets=tuple(assets),
        pending_qualification=pending,
    )
    assert_no_split_leakage(manifest)
    return manifest


def main() -> int:
    """Qualify local frozen captures, audit splits, and write YAML manifest."""
    manifest = build_manifest()
    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.save(OUTPUT_MANIFEST)
    print(f"Qualified {len(manifest.assets)} frozen real-IQ assets -> {OUTPUT_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
