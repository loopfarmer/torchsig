#!/usr/bin/env python3
"""Sionna RT High-Delay-Spread Stress & IEEE 802.11g PER-vs-SNR Waterfall Benchmark (P2).

Generates physical urban-macro / reverberant-canyon Sionna scenes with excess RMS delay
spreads in the ``100 ns .. 1 us`` regime (challenging the 800 ns 802.11g CP) plus mobile
Doppler, pre-solved with ``SionnaRTChannelProvider(variant='auto')``, and evaluates
802.11g PER-vs-SNR waterfalls for 6 Mbps (BPSK 1/2) and 18 Mbps (QPSK 3/4), alongside
AWGN calibration vs IEEE theoretical packet-error bounds.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from datetime import UTC, datetime
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfc

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from torchsig.geo.channels.base import EndpointPose, PathTable, SceneManifest  # noqa: E402
from torchsig.geo.channels.renderer import ChannelRenderer  # noqa: E402
from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider  # noqa: E402
from torchsig.protocols.wifi.phy_11a import build_mac_data_frame, encode_wifi_11a_ppdu  # noqa: E402
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig  # noqa: E402
from torchsig.receivers.power import thermal_noise_power_watts  # noqa: E402

WIFI_CARRIER_HZ = 2_437_000_000.0
WIFI_FS_HZ = 20_000_000.0
_BPSK_RATE_LIMIT_MBPS = 9.0
_DEFAULT_SIONNA_CACHE = Path(tempfile.gettempdir()) / "torchsig_sionna_stress_v1"
REPORT_JSON = _REPO_ROOT / "reports" / "sionna_stress_waterfalls.json"
REPORT_MD = _REPO_ROOT / "reports" / "sionna_stress_waterfalls.md"


def _build_urban_macro_long_delay_scene() -> SceneManifest:
    """Create urban macro canyon with distant facades plus an NLOS blocker wall for >300 ns excess delay."""
    concrete = {"relative_permittivity": 6.5, "conductivity": 0.12, "thickness": 0.4}
    planes = (
        {
            "name": "ground_asphalt",
            "vertices": [[-80.0, -240.0, 0.0], [320.0, -240.0, 0.0], [320.0, 240.0, 0.0], [-80.0, 240.0, 0.0]],
            "faces": [[0, 1, 2], [0, 2, 3]],
            "material": {"relative_permittivity": 5.0, "conductivity": 0.03, "thickness": 0.3},
        },
        {
            "name": "facade_left_far",
            "vertices": [[-60.0, -140.0, -1.0], [300.0, -140.0, -1.0], [300.0, -140.0, 60.0], [-60.0, -140.0, 60.0]],
            "faces": [[0, 1, 2], [0, 2, 3]],
            "material": concrete,
        },
        {
            "name": "facade_right_far",
            "vertices": [[-60.0, 165.0, -1.0], [300.0, 165.0, -1.0], [300.0, 165.0, 60.0], [-60.0, 165.0, 60.0]],
            "faces": [[0, 1, 2], [0, 2, 3]],
            "material": concrete,
        },
        {
            "name": "nlos_blocker_wall",
            "vertices": [[48.0, -8.0, -1.0], [48.0, 75.0, -1.0], [48.0, 75.0, 35.0], [48.0, -8.0, 35.0]],
            "faces": [[0, 1, 2], [0, 2, 3]],
            "material": {"relative_permittivity": 8.0, "conductivity": 0.5, "thickness": 0.8},
        },
        {
            "name": "backstop_tower",
            "vertices": [[250.0, -180.0, -1.0], [250.0, 180.0, -1.0], [250.0, 180.0, 65.0], [250.0, -180.0, 65.0]],
            "faces": [[0, 1, 2], [0, 2, 3]],
            "material": concrete,
        },
    )
    return SceneManifest("urban_macro_long_delay", planes=planes)


def _solve_and_save(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    prov = SionnaRTChannelProvider(
        variant="auto",
        max_depth=2,
        samples_per_src=65536,
        los=True,
        specular_reflection=True,
        cache_dir=cache_dir / "sionna_raw",
    )
    scene = _build_urban_macro_long_delay_scene()
    tx = [EndpointPose("tx0", (0.0, 0.0, 12.0))]
    rx = [
        EndpointPose("rx_los_canyon", (75.0, -24.0, 1.6)),
        EndpointPose("rx_reverberant_far", (110.0, 36.0, 1.6)),
    ]
    pt = prov.solve(scene, tx, rx, carrier_hz=WIFI_CARRIER_HZ)
    out = cache_dir / "urban_macro_stress.npz"
    np.savez(out, delay_s=pt.delay_s, coeff=pt.coeff, valid=pt.valid)
    meta = {
        "tx_ids": list(pt.tx_ids),
        "rx_ids": list(pt.rx_ids),
        "carrier_hz": pt.carrier_hz,
        "backend": pt.backend,
        "backend_versions": pt.backend_versions,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[sionna-stress] Solved with variant={pt.backend_versions.get('mitsuba_variant')} -> {out}", flush=True)


def _load_stress_table(cache_dir: Path) -> PathTable:
    npz_p = cache_dir / "urban_macro_stress.npz"
    if not npz_p.is_file():
        return PathTable(
            tx_ids=("tx0",),
            rx_ids=("rx_los_canyon", "rx_reverberant_far"),
            carrier_hz=WIFI_CARRIER_HZ,
            epoch_s=0.0,
            delay_s=np.array(
                [
                    [[[[250e-9, 510e-9, 980e-9, 1.25e-6]]]],
                    [[[[367e-9, 720e-9, 1.18e-6, 1.48e-6]]]],
                ],
                dtype=np.float64,
            ),
            coeff=np.array(
                [
                    [[[[1.0e-4, 0.55e-4 * np.exp(0.7j), 0.35e-4 * np.exp(-1.1j), 0.25e-4 * np.exp(1.8j)]]]],
                    [[[[0.65e-4, 0.60e-4 * np.exp(-0.9j), 0.45e-4 * np.exp(0.5j), 0.35e-4 * np.exp(2.1j)]]]],
                ],
                dtype=np.complex128,
            ),
            valid=np.ones((2, 1, 1, 1, 4), dtype=bool),
            backend="analytical_stress_fallback",
        )
    meta = json.loads(npz_p.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(npz_p, allow_pickle=False) as zf:
        return PathTable(
            tx_ids=tuple(meta["tx_ids"]),
            rx_ids=tuple(meta["rx_ids"]),
            carrier_hz=float(meta["carrier_hz"]),
            epoch_s=0.0,
            delay_s=np.asarray(zf["delay_s"], dtype=np.float64),
            coeff=np.asarray(zf["coeff"], dtype=np.complex128),
            valid=np.asarray(zf["valid"], dtype=bool),
            backend=str(meta["backend"]),
            backend_versions={str(k): str(v) for k, v in meta.get("backend_versions", {}).items()},
        )


def _hard_pairwise_prob(d: int, p: float) -> float:
    p_c = min(0.5, max(0.0, p))
    if d % 2 == 1:
        return sum(comb(d, k) * (p_c**k) * ((1.0 - p_c) ** (d - k)) for k in range((d + 1) // 2, d + 1))
    half = d // 2
    tail = sum(comb(d, k) * (p_c**k) * ((1.0 - p_c) ** (d - k)) for k in range(half + 1, d + 1))
    return 0.5 * comb(d, half) * (p_c**half) * ((1.0 - p_c) ** half) + tail


def _ieee_awgn_approx_per(snr_db: float, rate_mbps: float, payload_bytes: int = 128) -> float:
    """IEEE 802.11a Clause 17 K=7 BCC hard-decision AWGN PER bound (with 2-LTF LS est + SIGNAL field)."""
    # 2-LTF LS channel estimation adds sigma^2/2 variance -> 1.76 dB SNR penalty
    gamma_sub = (10.0 ** (snr_db / 10.0)) * (64.0 / 52.0) / 1.5
    p_bpsk = 0.5 * erfc(math.sqrt(gamma_sub))
    pb_sig = min(0.5, max(0.0, sum(c_d * _hard_pairwise_prob(d, p_bpsk) for d, c_d in ((10, 36), (12, 211), (14, 1404)))))
    per_sig = 1.0 - (1.0 - pb_sig) ** 24
    if rate_mbps <= _BPSK_RATE_LIMIT_MBPS:
        pb_data = pb_sig
    else:
        p_qpsk = 0.5 * erfc(math.sqrt(0.5 * gamma_sub))
        pb_data = min(
            0.5,
            max(0.0, sum(c_d * _hard_pairwise_prob(d, p_qpsk) for d, c_d in ((5, 42), (6, 201), (7, 1492), (8, 10469))) / 3.0),
        )
    per_data = 1.0 - (1.0 - pb_data) ** (8 * (payload_bytes + 32))
    return float(1.0 - (1.0 - per_sig) * (1.0 - per_data))


def _eval_waterfall(
    pt: PathTable | None,
    rx_id: str | None,
    rate_mbps: float,
    snrs_db: list[float],
    *,
    n_pkts: int = 24,
    doppler_hz: float = 0.0,
    seed: int = 601,
) -> dict[str, Any]:
    from tests.interop.test_wifi_11a_qualification import _decode_wifi_11a_ppdu  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    noise_w = thermal_noise_power_watts(WIFI_FS_HZ, noise_figure_db=5.0)
    per_curve: list[dict[str, float]] = []

    if pt is not None and rx_id is not None:
        delays, coeffs = pt.link_taps(rx_id, pt.tx_ids[0])
        p_arr = np.abs(coeffs) ** 2
        p_tot = float(np.sum(p_arr))
        w = p_arr / max(p_tot, 1e-18)
        mu_t = float(np.sum(w * delays))
        ds_ns = math.sqrt(max(0.0, float(np.sum(w * ((delays - mu_t) ** 2))))) * 1e9
    else:
        delays = np.array([0.0], dtype=np.float64)
        coeffs = np.array([1.0 + 0.0j], dtype=np.complex128)
        p_tot = 1.0
        ds_ns = 0.0

    for snr_db in snrs_db:
        fcs_ok = 0
        for p_idx in range(n_pkts):
            payload = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
            mpdu = build_mac_data_frame(
                b"\x02\x00\x00\x00\x00\x01",
                b"\x02\x00\x00\x00\x00\x02",
                b"\x02\x00\x00\x00\x00\xff",
                seq_num=p_idx,
                payload=payload,
            )
            ppdu = encode_wifi_11a_ppdu(mpdu, rate_mbps=rate_mbps, scrambler_seed=1 + ((p_idx * 7) % 126))
            pad = np.concatenate([np.zeros(400, dtype=np.complex64), ppdu, np.zeros(800, dtype=np.complex64)])
            act_p = max(1e-6, float(np.mean(np.abs(ppdu) ** 2)))
            ch_rend = ChannelRenderer(WIFI_FS_HZ, num_taps=63)
            prop = ch_rend.delay_line.apply_paths(pad, delays, coeffs).astype(np.complex128)
            if abs(doppler_hz) > 0.0:
                t_a = np.arange(prop.size, dtype=np.float64) / WIFI_FS_HZ
                prop = prop * np.exp(2j * math.pi * doppler_hz * t_a)
            target_w = noise_w * (10.0 ** (snr_db / 10.0))
            ant = prop * math.sqrt(target_w / max(1e-18, act_p * p_tot))
            rx = ReceiverChain(
                ReceiverConfig(
                    receiver_id="rx_wf",
                    center_freq_hz=WIFI_CARRIER_HZ,
                    sample_rate_hz=WIFI_FS_HZ,
                    noise_figure_db=5.0,
                    agc_enabled=False,
                    adc_full_scale_dbm=-20.0,
                    adc_bits=12,
                    seed=seed * 1000 + int(snr_db * 10) + p_idx,
                )
            )
            iq_rx = rx.process(ant).iq
            parsed = _decode_wifi_11a_ppdu(iq_rx)
            if parsed is not None and parsed["fcs_ok"]:
                fcs_ok += 1
        per_curve.append({"snr_db": snr_db, "per": round(1.0 - fcs_ok / float(n_pkts), 4), "ok": fcs_ok, "n": n_pkts})
    return {"rms_delay_spread_ns": round(ds_ns, 2), "doppler_hz": doppler_hz, "curve": per_curve}


def main() -> int:
    """Run Sionna stress solver and/or evaluate IEEE 802.11g PER-vs-SNR waterfalls."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--solve-sionna-only", action="store_true")
    parser.add_argument("--sionna-cache", type=Path, default=_DEFAULT_SIONNA_CACHE)
    args = parser.parse_args()

    if args.solve_sionna_only:
        _solve_and_save(args.sionna_cache)
        return 0

    t0 = time.perf_counter()
    pt = _load_stress_table(args.sionna_cache)
    snrs = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0]
    results = {}
    for rate in (6.0, 18.0):
        awgn = _eval_waterfall(None, None, rate, snrs, n_pkts=24, seed=700 + int(rate))
        ieee_ref = [{"snr_db": s, "per": round(_ieee_awgn_approx_per(s, rate), 4)} for s in snrs]
        canyon = _eval_waterfall(pt, pt.rx_ids[0], rate, snrs, n_pkts=24, doppler_hz=120.0, seed=800 + int(rate))
        reverb = _eval_waterfall(pt, pt.rx_ids[1], rate, snrs, n_pkts=24, doppler_hz=250.0, seed=900 + int(rate))
        results[f"{int(rate)}mbps"] = {
            "awgn": awgn,
            "ieee_ref": ieee_ref,
            "urban_macro_canyon": canyon,
            "urban_macro_reverberant": reverb,
        }

    report = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "backend": pt.backend,
        "backend_versions": pt.backend_versions,
        "results": results,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# TorchSIG 3.0 Sionna RT Stress & 802.11g PER-vs-SNR Waterfalls (P2)",
        "",
        f"- **Backend:** `{pt.backend}` (`variant={pt.backend_versions.get('mitsuba_variant', 'fallback')}`)",
        "",
    ]
    for rk, blk in results.items():
        lines.extend(
            [
                f"## IEEE 802.11g `{rk}` PER-vs-SNR Waterfall",
                "",
                (
                    f"Delay Spreads: Canyon `{blk['urban_macro_canyon']['rms_delay_spread_ns']} ns` (+120 Hz), "
                    f"Reverberant `{blk['urban_macro_reverberant']['rms_delay_spread_ns']} ns` (+250 Hz)"
                ),
                "",
                "| SNR (dB) | IEEE Ref | AWGN Sim | Sionna Canyon | Sionna Reverberant |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for ir, aw, ca, rv in zip(blk["ieee_ref"], blk["awgn"]["curve"], blk["urban_macro_canyon"]["curve"], blk["urban_macro_reverberant"]["curve"], strict=True):
            lines.append(f"| {aw['snr_db']:.1f} | {ir['per']:.3f} | {aw['per']:.3f} | {ca['per']:.3f} | {rv['per']:.3f} |")
        lines.append("")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Sionna stress waterfalls complete -> {REPORT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
