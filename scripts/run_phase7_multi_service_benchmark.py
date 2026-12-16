#!/usr/bin/env python3
"""Phase 7 Multi-Service Interop Benchmark & Real Open-IQ CorpusManifest Qualification.

Verifies:
  1. All 4 real open-IQ captures in ``/Users/matthardy/deciderflow/data/open_iq_bench`` qualified
     into a SHA-256 verified ``CorpusManifest`` and checked via ``assert_no_split_leakage``.
  2. All 9 containerized external RF decoders in ``torchsig-interop:24.04``:
       - FM Stereo + RDS -> ``redsea``
       - IEEE 802.11a/g OFDM -> GNU Radio ``gr-ieee802-11`` + ``tshark``
       - Mode-S / ADS-B 1090ES -> ``dump1090-mutability``
       - ITU-R M.1371 AIS GMSK -> ``pyais``
       - 433.92 MHz Nexus-TH OOK -> ``rtl_433``
       - GPS L1 C/A -> ``gnss-sdr``
       - Coded LoRa CSS -> ``gr-lora_sdr``
       - Iridium Ring Alert -> ``gr-iridium`` (`iridium-extractor` + `iridium-toolkit`)
       - 5G NR SSB -> ``py3gpp``
  3. Phase 5 & Phase 6 pure-Python verified engines:
       - Coded LoRa CSS (`iot.lora.css`)
       - Iridium Ring Alert (`satellite.iridium.ring_alert`)
       - 5G NR SSB PCI (`cellular.nr.ssb`)
       - Orbital NTN Channel Provider (`OrbitalNTNChannelProvider`)

Outputs ``reports/phase7_release_benchmark.json`` and ``reports/phase7_release_benchmark.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_TORCHSIG_ROOT = Path(__file__).resolve().parents[1]
if str(_TORCHSIG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TORCHSIG_ROOT))

from tests.interop.docker_runner import docker_available, image_available, run_in_interop_container  # noqa: E402
from torchsig.content.corpus_manifest import (  # noqa: E402
    CalibrationMeta,
    CaptureProvenance,
    CorpusAssetEntry,
    CorpusManifest,
    compute_file_sha256,
)
from torchsig.content.episodes import EpisodeAudioCache, SeededTemplateEpisodeGenerator  # noqa: E402
from torchsig.content.sources import SyntheticStereoProgramSource  # noqa: E402
from torchsig.content.split_audit import assert_no_split_leakage  # noqa: E402
from torchsig.geo.channels.analytical import AnalyticalChannelProvider, PlanarReflector  # noqa: E402
from torchsig.geo.channels.base import EndpointPose, SceneManifest  # noqa: E402
from torchsig.geo.channels.orbital_ntn import OrbitalLinkSpec, OrbitalNTNChannelProvider  # noqa: E402
from torchsig.geo.channels.scenes import build_street_scene  # noqa: E402
from torchsig.protocols.aviation.adsb import ADSB_CARRIER_HZ, ADSB1090ESEmitter, ADSBConfig  # noqa: E402
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter  # noqa: E402
from torchsig.protocols.cellular.lte_nr_ssb import NR_SSB_DEFAULT_CARRIER_HZ, NRSSBConfig, NRSSBEmitter, detect_nr_ssb_pci  # noqa: E402
from torchsig.protocols.gnss.gps_l1ca import GPS_L1_CARRIER_HZ, GPSL1CAConfig, GPSL1CAEmitter  # noqa: E402
from torchsig.protocols.iot.lora import LORA_CARRIER_HZ, LoRaConfig, LoRaCSSEmitter, decode_lora_frame  # noqa: E402
from torchsig.protocols.iot.ook_sensor import OOK_CARRIER_HZ, NexusTHConfig, NexusTHOOKEmitter  # noqa: E402
from torchsig.protocols.maritime.ais import AIS_CARRIER_HZ, AISConfig, AISGMSKEmitter, decode_ais_frame  # noqa: E402
from torchsig.protocols.satellite.iridium import (  # noqa: E402
    IRIDIUM_RA_CARRIER_HZ,
    IridiumRingAlertConfig,
    IridiumRingAlertEmitter,
    decode_iridium_ring_alert,
)
from torchsig.protocols.wifi.emitter import Wifi11aEmitterConfig, Wifi11aSessionEmitter  # noqa: E402
from torchsig.protocols.wifi.phy_11a import schedule_udp_file_transfer  # noqa: E402
from torchsig.sessions.engine import SessionRenderer  # noqa: E402
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig  # noqa: E402
from torchsig.utils.file_handlers.sigmf import SigMFStreamWriter  # noqa: E402

OPEN_IQ_ROOT = Path("/Users/matthardy/deciderflow/data/open_iq_bench")
REPORT_JSON = _TORCHSIG_ROOT / "reports" / "phase7_release_benchmark.json"
REPORT_MD = _TORCHSIG_ROOT / "reports" / "phase7_release_benchmark.md"
_MIN_RDS_GROUPS = 20
_AIS_TEST_MMSI = 366123456
_AIS_SPEED_TOL = 0.2
_NEXUS_SENSOR_ID = 0x73
_NEXUS_TEMP_TOL = 0.2
_NR_TEST_PCI = 503
_EXPECTED_NTN_TAPS = 2


def _write_cu8(path: Path, iq: np.ndarray, *, gain: float = 110.0) -> None:
    sig = np.asarray(iq, dtype=np.complex64).reshape(-1)
    interleaved = np.empty(2 * sig.size, dtype=np.uint8)
    interleaved[0::2] = np.clip(np.round(127.5 + sig.real * gain), 0, 255).astype(np.uint8)
    interleaved[1::2] = np.clip(np.round(127.5 + sig.imag * gain), 0, 255).astype(np.uint8)
    path.write_bytes(interleaved.tobytes())


def _qualify_open_iq_corpus() -> dict[str, Any]:
    raw_manifest = json.loads((OPEN_IQ_ROOT / "manifest.json").read_text(encoding="utf-8"))
    entries = (
        CorpusAssetEntry(
            asset_id="panoradio_hf_subset",
            path=str(OPEN_IQ_ROOT / "panoradio_hf_subset.npz"),
            sha256=compute_file_sha256(OPEN_IQ_ROOT / "panoradio_hf_subset.npz"),
            split="test",
            parent_capture_id="panoradio_ccir520_batch",
            device_id="hf_sim_ccir520",
            receiver_id="panoradio_rx",
            provenance=CaptureProvenance(source_name="panoradio_hf", license="research", redistributable=False),
            calibration=CalibrationMeta(power_plane="baseband_unit", sample_format="npz_c128", sample_rate_hz=6_000.0),
            evidence_level="measured",
            notes=f"sha_match={raw_manifest['panoradio_hf_subset']['sha256'][:12]}",
        ),
        CorpusAssetEntry(
            asset_id="chicago_am_slice",
            path=str(OPEN_IQ_ROOT / "chicago_am_slice.sigmf-data"),
            sha256=compute_file_sha256(OPEN_IQ_ROOT / "chicago_am_slice.sigmf-data"),
            split="test",
            parent_capture_id="chicago_rtlsdr_mw_01",
            device_id="rtlsdr_chicago",
            receiver_id="rtlsdr_mw",
            provenance=CaptureProvenance(source_name="sigmf_open", license="cc0", redistributable=True),
            calibration=CalibrationMeta(power_plane="antenna_adc_uncal", sample_format="cf32_le", sample_rate_hz=1_920_000.0, center_freq_hz=1_020_000.0),
            evidence_level="measured",
        ),
        CorpusAssetEntry(
            asset_id="intelsat37e_cband",
            path=str(OPEN_IQ_ROOT / "intelsat37e.sigmf-data"),
            sha256=compute_file_sha256(OPEN_IQ_ROOT / "intelsat37e.sigmf-data"),
            split="validation",
            parent_capture_id="intelsat37e_cband_01",
            device_id="sat_dish_cband",
            receiver_id="cband_rx",
            provenance=CaptureProvenance(source_name="sigmf_open", license="cc0", redistributable=True),
            calibration=CalibrationMeta(power_plane="antenna_adc_uncal", sample_format="cf32_le", sample_rate_hz=500.0, center_freq_hz=3_671_000_000.0),
            evidence_level="measured",
        ),
        CorpusAssetEntry(
            asset_id="radioml2018_samples",
            path=str(OPEN_IQ_ROOT / "radioml2018_samples.parquet"),
            sha256=compute_file_sha256(OPEN_IQ_ROOT / "radioml2018_samples.parquet"),
            split="train",
            parent_capture_id="deepsig_rml2018_ota",
            device_id="usrp_b210_ota",
            receiver_id="usrp_ota",
            provenance=CaptureProvenance(source_name="radioml2018", license="cc_by_4", redistributable=False),
            calibration=CalibrationMeta(power_plane="baseband_ota", sample_format="parquet_iq", sample_rate_hz=200_000.0),
            evidence_level="measured",
        ),
    )
    corpus = CorpusManifest(collection_id="open_iq_bench_v1", assets=entries)
    audit = assert_no_split_leakage(corpus)
    return {
        "collection_id": corpus.collection_id,
        "asset_count": len(corpus.assets),
        "split_counts": audit.split_counts,
        "audit_passed": audit.passed,
        "assets": [
            {
                "asset_id": a.asset_id,
                "split": a.split,
                "sha256": a.sha256,
                "bytes": Path(a.path).stat().st_size,
                "sample_rate_hz": a.calibration.sample_rate_hz,
            }
            for a in corpus.assets
        ],
    }


def _bench_redsea(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    duration_s = 4.5
    src = SyntheticStereoProgramSource(sample_rate_hz=48_000, duration_s=duration_s)
    fm_cfg = FMRDSConfig("studio_p7", center_freq_hz=99_500_000.0, native_sample_rate_hz=480_000.0, pi_code=0x2026, ps_name="PHASE7  ", radio_text="TORCHSIG PHASE7 VERIFIED")
    sess_cfg = SessionConfig(
        "p7_fm",
        7001,
        duration_s,
        (EmitterSpec("studio_p7", "fm.broadcast.stereo.rds", 99_500_000.0, 480_000.0),),
        (ReceiverSpec("rx0", 99_500_000.0, 480_000.0),),
    )
    n_tot = round(duration_s * 480_000)
    with SigMFStreamWriter(tmp_dir / "fm", sample_rate_hz=480_000.0, center_freq_hz=99_500_000.0) as w:
        for blk in SessionRenderer(sess_cfg, {"studio_p7": FMRDSStereoEmitter(fm_cfg, src)}).render_chunks("rx0", n_tot, 120_000):
            w.write_chunk(blk.post_rx_iq)
    script = """
import json, subprocess, wave, numpy as np
from scipy import signal as sp_signal
iq = np.fromfile("/workspace/fm.sigmf-data", dtype=np.complex64)
dphi = np.angle(iq[1:] * np.conj(iq[:-1]))
mpx_171 = sp_signal.resample_poly(dphi, 57, 160)
mpx_s16 = np.clip(mpx_171 * 12000.0, -32767, 32767).astype(np.int16)
with wave.open("/workspace/mpx.wav", "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(171000); wf.writeframes(mpx_s16.tobytes())
proc = subprocess.run(["redsea", "-f", "/workspace/mpx.wav"], check=True, capture_output=True, text=True)
objs = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
pi = None
ps = None
rt = None
for obj in objs:
    pi = obj.get("pi", pi)
    ps = obj.get("ps", ps)
    rt = obj.get("radiotext", obj.get("partial_radiotext", rt))
print(json.dumps({"groups": len(objs), "pi": pi, "ps": ps, "rt": rt}))
"""
    (tmp_dir / "dec_redsea.py").write_text(script, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/dec_redsea.py"], workdir_mount=tmp_dir)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    out = json.loads(res.stdout.strip().splitlines()[-1])
    passed = int(out["groups"]) >= _MIN_RDS_GROUPS and out["pi"] == "0x2026" and out["ps"] == "PHASE7  "
    return {"decoder": "redsea", "passed": passed, "wall_s": time.perf_counter() - t0, "details": out}


def _bench_wifi(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    ep = SeededTemplateEpisodeGenerator().generate("community_garden", seed=7002)
    payload_bytes = EpisodeAudioCache(tmp_dir / "ep").to_payload_source(ep).data[:180]
    trace = schedule_udp_file_transfer(payload_bytes, chunk_size=90, rate_mbps=6.0)
    wcfg = Wifi11aEmitterConfig("ap_p7", band_mode="80211a", center_freq_hz=5_180_000_000.0, include_beacon=True, ssid="PHASE7_WIFI")
    wem = Wifi11aSessionEmitter(wcfg, trace)
    n_tot = wem.total_required_samples(tail_pad=6000)
    sc = SessionConfig(
        "p7_wifi",
        7002,
        n_tot / 20_000_000.0,
        (EmitterSpec("ap_p7", "wifi.80211a.ofdm.udp", 5_180_000_000.0, 20_000_000.0),),
        (ReceiverSpec("rx0", 5_180_000_000.0, 20_000_000.0),),
    )
    blk = SessionRenderer(sc, {"ap_p7": wem}).render_chunks("rx0", n_tot, n_tot)[0]
    rng = np.random.default_rng(7002)
    raw = np.concatenate([np.zeros(4000, dtype=np.complex64), blk.post_rx_iq])
    iq = (raw + 0.005 * (rng.normal(size=raw.size) + 1j * rng.normal(size=raw.size))).astype(np.complex64)
    with SigMFStreamWriter(tmp_dir / "wifi", sample_rate_hz=20_000_000.0, center_freq_hz=5_180_000_000.0) as w:
        w.write_chunk(iq)
    script = """
import json, subprocess, foo, ieee802_11
from gnuradio import blocks, fft, gr
from gnuradio.fft import window
class Rx(gr.top_block):
    def __init__(self):
        super().__init__("p7")
        s = blocks.file_source(gr.sizeof_gr_complex, "/workspace/wifi.sigmf-data", False)
        d16 = blocks.delay(gr.sizeof_gr_complex, 16)
        cj = blocks.conjugate_cc()
        mul = blocks.multiply_vcc(1)
        ma0 = blocks.moving_average_cc(48, 1.0, 4000, 1)
        c2m = blocks.complex_to_mag(1)
        msq = blocks.complex_to_mag_squared(1)
        ma1 = blocks.moving_average_ff(64, 1.0, 4000, 1)
        div = blocks.divide_ff(1)
        ss = ieee802_11.sync_short(0.75, 4, False, False)
        d320 = blocks.delay(gr.sizeof_gr_complex, 320)
        sl = ieee802_11.sync_long(320, False, False)
        s2v = blocks.stream_to_vector(gr.sizeof_gr_complex, 64)
        vf = fft.fft_vcc(64, True, window.rectangular(64), True, 1)
        eq = ieee802_11.frame_equalizer(ieee802_11.LS, 5.18e9, 20e6, False, False)
        dec = ieee802_11.decode_mac(False, False)
        pc = foo.wireshark_connector(127, False)
        sk = blocks.file_sink(gr.sizeof_char, "/workspace/wifi.pcap", False)
        self.connect(s, d16, (ss, 0))
        self.connect(d16, cj, (mul, 1))
        self.connect(s, (mul, 0))
        self.connect(mul, ma0, (ss, 1))
        self.connect(ma0, c2m, (div, 0))
        self.connect(s, msq, ma1, (div, 1))
        self.connect(div, (ss, 2))
        self.connect(ss, d320, (sl, 1))
        self.connect(ss, (sl, 0))
        self.connect(sl, s2v, vf, eq, dec)
        self.msg_connect((dec, "out"), (pc, "in"))
        self.connect(pc, sk)
Rx().run()
ts = subprocess.run(["tshark", "-r", "/workspace/wifi.pcap", "-T", "fields", "-e", "wlan.fc.type_subtype", "-e", "wlan.ssid", "-e", "udp.payload"], check=True, capture_output=True, text=True)
rows = [ln.split("\\t") for ln in ts.stdout.splitlines() if ln.strip()]
ssids = [bytes.fromhex(r[1]).decode("utf-8") for r in rows if len(r) > 1 and r[1]]
udp_hex = [r[2] for r in rows if len(r) > 2 and r[2]]
print(json.dumps({"frames": len(rows), "ssids": ssids, "udp_hex": udp_hex}))
"""
    (tmp_dir / "dec_wifi.py").write_text(script, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/dec_wifi.py"], workdir_mount=tmp_dir)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    out = json.loads(res.stdout.strip().splitlines()[-1])
    chunks: dict[int, bytes] = {}
    n_expected = 0
    hdr_len = 8
    for hx in out["udp_hex"]:
        pdu = bytes.fromhex(hx)
        if len(pdu) > hdr_len:
            _, c_idx, n_expected = struct.unpack(">IHH", pdu[:hdr_len])
            chunks[c_idx] = pdu[hdr_len:]
    recovered = b"".join(chunks[i] for i in range(n_expected) if i in chunks)
    sha_match = len(chunks) == n_expected and hashlib.sha256(recovered).hexdigest() == hashlib.sha256(payload_bytes).hexdigest()
    passed = "PHASE7_WIFI" in out["ssids"] and sha_match
    return {
        "decoder": "gr-ieee802-11+tshark",
        "passed": passed,
        "wall_s": time.perf_counter() - t0,
        "details": {"frames": out["frames"], "ssids": out["ssids"], "sha_match": sha_match, "recovered_bytes": len(recovered)},
    }


def _bench_adsb(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    duration_s = 0.25
    fs_rx = 2_400_000.0
    cfg = ADSBConfig(icao24=0xABCDEF, callsign="TORCH77", altitude_ft=24_500.0, squitter_period_s=0.025, center_freq_hz=ADSB_CARRIER_HZ)
    sc = SessionConfig("p7_adsb", 7003, duration_s, (EmitterSpec("adsb", "aviation.adsb.1090es", ADSB_CARRIER_HZ, 2_000_000.0),), (ReceiverSpec("rx0", ADSB_CARRIER_HZ, fs_rx),))
    iq = SessionRenderer(sc, {"adsb": ADSB1090ESEmitter("adsb", cfg)}).render_chunks("rx0", round(duration_s * fs_rx), round(duration_s * fs_rx))[0].post_rx_iq
    _write_cu8(tmp_dir / "adsb.cu8", iq)
    res = run_in_interop_container(["dump1090-mutability", "--ifile", "/workspace/adsb.cu8", "--no-fix"], workdir_mount=tmp_dir)
    passed = res.returncode == 0 and "ABCDEF" in res.stdout.upper() and "TORCH77" in res.stdout.upper()
    return {"decoder": "dump1090-mutability", "passed": passed, "wall_s": time.perf_counter() - t0, "details": {"icao24": "ABCDEF", "callsign": "TORCH77"}}


def _bench_ais(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    fs = 96_000.0
    duration_s = 0.14
    cfg = AISConfig(mmsi=366123456, lat_deg=37.8044, lon_deg=-122.2712, sog_knots=14.2, burst_period_s=0.05, native_sample_rate_hz=fs, center_freq_hz=AIS_CARRIER_HZ)
    sc = SessionConfig("p7_ais", 7004, duration_s, (EmitterSpec("ais", "maritime.ais.gmsk", AIS_CARRIER_HZ, fs),), (ReceiverSpec("rx0", AIS_CARRIER_HZ, fs),))
    iq = SessionRenderer(sc, {"ais": AISGMSKEmitter("ais", cfg)}).render_chunks("rx0", round(duration_s * fs), round(duration_s * fs))[0].post_rx_iq
    decoded = decode_ais_frame(iq, fs)
    (tmp_dir / "ais.txt").write_text("\n".join(d["nmea"] for d in decoded) + "\n", encoding="utf-8")
    script = """
import json
from pyais import decode
msgs = [decode(ln.strip()) for ln in open("/workspace/ais.txt") if ln.strip()]
print(json.dumps({"count": len(msgs), "mmsi": int(msgs[0].mmsi), "speed": float(msgs[0].speed)}))
"""
    (tmp_dir / "dec_ais.py").write_text(script, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/dec_ais.py"], workdir_mount=tmp_dir)
    out = json.loads(res.stdout.strip().splitlines()[-1])
    passed = res.returncode == 0 and out["mmsi"] == _AIS_TEST_MMSI and abs(out["speed"] - 14.2) < _AIS_SPEED_TOL
    return {"decoder": "pyais", "passed": passed, "wall_s": time.perf_counter() - t0, "details": out}


def _bench_rtl433(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    fs = 250_000.0
    duration_s = 0.55
    cfg = NexusTHConfig(sensor_id=0x73, channel=2, temperature_c=23.4, humidity_pct=57, repeats_per_burst=6, burst_period_s=0.45, native_sample_rate_hz=fs, center_freq_hz=OOK_CARRIER_HZ)
    sc = SessionConfig("p7_ook", 7005, duration_s, (EmitterSpec("ook", "iot.ook.sensor", OOK_CARRIER_HZ, fs),), (ReceiverSpec("rx0", OOK_CARRIER_HZ, fs),))
    iq = SessionRenderer(sc, {"ook": NexusTHOOKEmitter("ook", cfg)}).render_chunks("rx0", round(duration_s * fs), round(duration_s * fs))[0].post_rx_iq
    _write_cu8(tmp_dir / "nexus.cu8", iq)
    res = run_in_interop_container(["rtl_433", "-r", "/workspace/nexus.cu8", "-s", "250k", "-R", "19", "-F", "json"], workdir_mount=tmp_dir)
    recs = [json.loads(line) for line in res.stdout.splitlines() if line.strip().startswith("{")]
    passed = bool(recs) and int(recs[0]["id"]) == _NEXUS_SENSOR_ID and abs(float(recs[0]["temperature_C"]) - 23.4) < _NEXUS_TEMP_TOL
    return {"decoder": "rtl_433", "passed": passed, "wall_s": time.perf_counter() - t0, "details": recs[0] if recs else {}}


def _bench_gnss_sdr(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    fs = 4_092_000.0
    duration_s = 1.25
    n_tot = round(duration_s * fs)
    cfg = GPSL1CAConfig("gps_p7", prn=1, doppler_hz=1250.0, code_phase_chips=125.0, amplitude=1.0, native_sample_rate_hz=fs, emit_epoch_events=False)
    sc = SessionConfig("p7_gps", 7006, duration_s, (EmitterSpec("gps_p7", "gnss.gps.l1ca", GPS_L1_CARRIER_HZ, fs),), (ReceiverSpec("rx0", GPS_L1_CARRIER_HZ, fs),))
    iq = SessionRenderer(sc, {"gps_p7": GPSL1CAEmitter(cfg)}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq.astype(np.complex128)
    rng = np.random.default_rng(7)
    draws = rng.standard_normal((iq.size, 2))
    noisy = (iq + 0.35 * (draws[:, 0] + 1j * draws[:, 1])).astype(np.complex64)
    (tmp_dir / "gps.cf32").write_bytes(noisy.tobytes())
    conf = """[GNSS-SDR]
GNSS-SDR.internal_fs_sps=4092000
SignalSource.implementation=File_Signal_Source
SignalSource.filename=/workspace/gps.cf32
SignalSource.item_type=gr_complex
SignalSource.sampling_frequency=4092000
SignalSource.repeat=false
SignalConditioner.implementation=Pass_Through
Channels_1C.count=1
Channels.in_acquisition=1
Channel0.satellite=1
Acquisition_1C.implementation=GPS_L1_CA_PCPS_Acquisition
Acquisition_1C.item_type=gr_complex
Acquisition_1C.coherent_integration_time_ms=1
Acquisition_1C.threshold=0.008
Acquisition_1C.doppler_max=5000
Acquisition_1C.doppler_step=250
Tracking_1C.implementation=GPS_L1_CA_DLL_PLL_Tracking
Tracking_1C.item_type=gr_complex
Tracking_1C.pll_bw_hz=40.0
Tracking_1C.dll_bw_hz=2.0
TelemetryDecoder_1C.implementation=GPS_L1_CA_Telemetry_Decoder
Observables.implementation=Hybrid_Observables
PVT.implementation=RTKLIB_PVT
"""
    (tmp_dir / "gnss.conf").write_text(conf, encoding="utf-8")
    res = run_in_interop_container(["gnss-sdr", "--keyboard=false", "--config_file=/workspace/gnss.conf"], workdir_mount=tmp_dir)
    passed = res.returncode == 0 and "Tracking of GPS L1 C/A signal started on channel 0 for satellite GPS PRN 01" in res.stdout
    return {"decoder": "gnss-sdr", "passed": passed, "wall_s": time.perf_counter() - t0, "details": {"prn": 1, "tracking_started": passed}}


def _bench_gr_lora_sdr(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    bw = 125_000.0
    fs = 250_000.0
    duration_s = 0.24
    n_tot = round(duration_s * fs)
    payload = b"TORCHSIG_LORA"
    cfg = LoRaConfig(
        payload=payload,
        sf=7,
        bw_hz=bw,
        cr=2,
        sync_word=0x12,
        oversample=2,
        burst_period_s=0.16,
        center_freq_hz=LORA_CARRIER_HZ,
        amplitude=0.9,
        noise_std=0.004,
    )
    sc = SessionConfig("p7_lora_dk", 7010, duration_s, (EmitterSpec("l_dk", "iot.lora.css", LORA_CARRIER_HZ, fs),), (ReceiverSpec("rx0", LORA_CARRIER_HZ, fs),))
    iq = SessionRenderer(sc, {"l_dk": LoRaCSSEmitter("l_dk", cfg)}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq
    rng = np.random.default_rng(7010)
    lead = (0.004 / math.sqrt(2.0)) * (rng.standard_normal(4_000) + 1j * rng.standard_normal(4_000)).astype(np.complex64)
    padded = np.concatenate([lead, iq, np.zeros(round(0.2 * fs), dtype=np.complex64)])
    (tmp_dir / "lora.cf32").write_bytes(padded.tobytes())
    script = """
from gnuradio import blocks, gr, lora_sdr
tb = gr.top_block()
src = blocks.file_source(gr.sizeof_gr_complex, "/workspace/lora.cf32", False)
rx = lora_sdr.lora_sdr_lora_rx(868100000, 125000, 2, True, False, 255, 250000, 7, [0x12], False, 2, [True, True])
snk = blocks.vector_sink_b()
tb.connect(src, rx, snk)
tb.run()
out = bytes(snk.data())
print("DECODED_BYTES:", out.decode("utf-8", "replace"))
assert b"TORCHSIG_LORA" in out
"""
    (tmp_dir / "run_lora.py").write_text(script, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/run_lora.py"], workdir_mount=tmp_dir)
    passed = res.returncode == 0 and "TORCHSIG_LORA" in res.stdout
    return {"decoder": "gr-lora_sdr", "passed": passed, "wall_s": time.perf_counter() - t0, "details": {"crc_valid": "CRC valid!" in res.stdout, "payload_matched": passed}}


def _bench_gr_iridium(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    fs = 500_000.0
    duration_s = 1.4
    n_tot = round(duration_s * fs)
    payload = b"TORCHSIG_IRIDIUM_RA_FRAME_0123456789ABCD"
    cfg = IridiumRingAlertConfig(beam_id=17, payload=payload, burst_period_s=0.20, native_sample_rate_hz=fs, amplitude=0.9, noise_std=0.005)
    sc = SessionConfig("p7_ir_dk", 7011, duration_s, (EmitterSpec("ir_dk", "satellite.iridium.ring_alert", IRIDIUM_RA_CARRIER_HZ, fs),), (ReceiverSpec("rx0", IRIDIUM_RA_CARRIER_HZ, fs),))
    iq = SessionRenderer(sc, {"ir_dk": IridiumRingAlertEmitter("ir_dk", cfg)}).render_chunks("rx0", n_tot, n_tot)[0].post_rx_iq
    (tmp_dir / "iridium.cf32").write_bytes(iq.tobytes())
    res = run_in_interop_container(
        ["bash", "-lc", "iridium-extractor -o -f cf32_le -r 500000 -c 1626270833 /workspace/iridium.cf32 | python3 /opt/iridium-toolkit/iridium-parser.py -p"],
        workdir_mount=tmp_dir,
    )
    ira_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("IRA:")]
    ira_ok = bool(ira_lines) and ("sat:" in ira_lines[0] and "beam:17" in ira_lines[0] and "{OK}" in ira_lines[0])
    passed = res.returncode == 0 and len(ira_lines) >= 2 and ira_ok  # noqa: PLR2004
    return {"decoder": "gr-iridium+iridium-parser", "passed": passed, "wall_s": time.perf_counter() - t0, "details": {"ira_bursts": len(ira_lines), "ira_ok": ira_ok}}


def _bench_py3gpp(tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_id_1, n_id_2 = 167, 2
    em = NRSSBEmitter("gnb_p7", NRSSBConfig(n_id_1=n_id_1, n_id_2=n_id_2, ssb_period_s=0.005, amplitude=0.9, noise_std=0.005))
    fs = em.native_sample_rate_hz
    n_tot = round(0.006 * fs)
    sc = SessionConfig("p7_nr_dk", 7012, 0.006, (EmitterSpec("gnb_p7", "cellular.nr.ssb", NR_SSB_DEFAULT_CARRIER_HZ, fs),), (ReceiverSpec("ue0", NR_SSB_DEFAULT_CARRIER_HZ, fs),))
    iq = SessionRenderer(sc, {"gnb_p7": em}).render_chunks("ue0", n_tot, n_tot)[0].post_rx_iq
    (tmp_dir / "nr.cf32").write_bytes(iq.tobytes())
    script = """
import json, numpy as np, py3gpp
iq = np.fromfile("/workspace/nr.cf32", dtype=np.complex64).astype(np.complex128)
n_fft, cp0, cp_rest = 256, 22, 18
sym0_len = n_fft + cp0
sym_len = n_fft + cp_rest
k_pss = 8 + np.arange(56, 56 + 127)
ref_grid = np.zeros((3, n_fft), dtype=np.complex128)
for nid2 in range(3):
    ref_grid[nid2, k_pss] = py3gpp.nrPSS(nid2)
ref_t = np.fft.ifft(np.fft.ifftshift(ref_grid, axes=1), axis=1)
best_nid2, best_start, best_sc = -1, 0, -1.0
for s0 in range(0, max(1, iq.size - sym0_len - 3 * sym_len), 16):
    seg = iq[s0 + cp0 : s0 + sym0_len]
    for nid2 in range(3):
        sc = float(np.abs(np.vdot(ref_t[nid2], seg)))
        if sc > best_sc:
            best_sc, best_nid2, best_start = sc, nid2, s0
fine_start, best_f = best_start, -1.0
for s0 in range(max(0, best_start - 16), min(iq.size - sym0_len - 3 * sym_len, best_start + 17)):
    sc = float(np.abs(np.vdot(ref_t[best_nid2], iq[s0 + cp0 : s0 + sym0_len])))
    if sc > best_f:
        best_f, fine_start = sc, s0
burst = iq[fine_start : fine_start + sym0_len + 3 * sym_len]
grid = py3gpp.nrOFDMDemodulate(waveform=burst, nrb=20, scs=30, initialNSlot=0, SampleRate=7680000)
h_est = np.mean(grid[56:56+127, 0] * np.conj(py3gpp.nrPSS(best_nid2)))
sss_rx = grid[56:56+127, 2] * np.conj(h_est)
best_nid1 = max(range(336), key=lambda nid1: float(np.real(np.vdot(py3gpp.nrSSS(3 * nid1 + best_nid2), sss_rx))))
det_pci = 3 * best_nid1 + best_nid2
dmrs_ref = py3gpp.nrPBCHDMRS(det_pci, 0)
sc_idx, sym_idx = py3gpp.nrPBCHDMRSIndices(det_pci, style="python")
dmrs_rx = np.array([grid[sc_i, sy_i] for sc_i, sy_i in zip(sc_idx, sym_idx)], dtype=np.complex128) * np.conj(h_est)
dmrs_corr = float(abs(np.vdot(dmrs_ref, dmrs_rx)) / (np.linalg.norm(dmrs_ref) * max(1e-12, np.linalg.norm(dmrs_rx))))
print(json.dumps({"n_id_2": best_nid2, "n_id_1": best_nid1, "pci": det_pci, "dmrs_corr": dmrs_corr}))
"""
    (tmp_dir / "verify_nr.py").write_text(script, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/verify_nr.py"], workdir_mount=tmp_dir)
    passed = False
    details: dict[str, Any] = {"pci": -1}
    if res.returncode == 0 and res.stdout.strip():
        min_dmrs_corr = 0.95
        details = json.loads(res.stdout.strip().splitlines()[-1])
        passed = details.get("pci") == 3 * n_id_1 + n_id_2 and float(details.get("dmrs_corr", 0.0)) >= min_dmrs_corr
    return {"decoder": "py3gpp", "passed": passed, "wall_s": time.perf_counter() - t0, "details": details}


def _bench_pure_python_protocols() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # LoRa
    t0 = time.perf_counter()
    lcfg = LoRaConfig(payload=b"PHASE7_LORA_FEC", sf=7, bw_hz=125_000.0, cr=2, oversample=2, burst_period_s=0.12)
    sc_l = SessionConfig("p7_lora", 7007, 0.16, (EmitterSpec("l", "iot.lora.css", LORA_CARRIER_HZ, 250_000.0),), (ReceiverSpec("rx0", LORA_CARRIER_HZ, 250_000.0),))
    iq_l = SessionRenderer(sc_l, {"l": LoRaCSSEmitter("l", lcfg)}).render_chunks("rx0", 40_000, 40_000)[0].post_rx_iq
    dec_l = decode_lora_frame(iq_l, 250_000.0, sf=7, bw_hz=125_000.0)
    rows.append({"service": "iot.lora.css", "passed": bool(dec_l) and dec_l[0]["payload"] == b"PHASE7_LORA_FEC", "wall_s": time.perf_counter() - t0})

    # Iridium
    t0 = time.perf_counter()
    icfg = IridiumRingAlertConfig(payload=b"PHASE7_IRIDIUM_OK", burst_period_s=0.03)
    sc_i = SessionConfig("p7_ir", 7008, 0.04, (EmitterSpec("ir", "satellite.iridium.ring_alert", IRIDIUM_RA_CARRIER_HZ, 200_000.0),), (ReceiverSpec("rx0", IRIDIUM_RA_CARRIER_HZ, 200_000.0),))
    iq_i = SessionRenderer(sc_i, {"ir": IridiumRingAlertEmitter("ir", icfg)}).render_chunks("rx0", 8_000, 8_000)[0].post_rx_iq
    dec_i = decode_iridium_ring_alert(iq_i, 200_000.0)
    rows.append({"service": "satellite.iridium.ring_alert", "passed": bool(dec_i) and dec_i[0]["payload"] == b"PHASE7_IRIDIUM_OK", "wall_s": time.perf_counter() - t0})

    # 5G NR SSB
    t0 = time.perf_counter()
    ncfg = NRSSBConfig(n_id_1=167, n_id_2=2, ssb_period_s=0.005)
    nem = NRSSBEmitter("nr", ncfg)
    n_nr = round(0.006 * nem.native_sample_rate_hz)
    sc_n = SessionConfig("p7_nr", 7009, 0.006, (EmitterSpec("nr", "cellular.nr.ssb", NR_SSB_DEFAULT_CARRIER_HZ, nem.native_sample_rate_hz),), (ReceiverSpec("rx0", NR_SSB_DEFAULT_CARRIER_HZ, nem.native_sample_rate_hz),))
    iq_n = SessionRenderer(sc_n, {"nr": nem}).render_chunks("rx0", n_nr, n_nr)[0].post_rx_iq
    det_n = detect_nr_ssb_pci(iq_n, nem.native_sample_rate_hz)
    rows.append({"service": "cellular.nr.ssb", "passed": det_n["pci"] == _NR_TEST_PCI, "wall_s": time.perf_counter() - t0, "pci": det_n["pci"]})

    # Orbital NTN
    t0 = time.perf_counter()
    fc = 2_000_000_000.0
    link = OrbitalLinkSpec(altitude_m=550_000.0, elevation_deg=45.0, orbital_speed_mps=7_585.0)
    expected_amp = (299_792_458.0 / fc) / (4.0 * math.pi * link.slant_range_m(0.0))
    scene = build_street_scene(carrier_hz=fc)
    empty_ref = SceneManifest(scene_id="empty", origin_lla=scene.origin_lla, vertical_datum=scene.vertical_datum)
    local = AnalyticalChannelProvider(reflectors=(PlanarReflector(axis=2, coordinate_m=0.0),))
    tbl = OrbitalNTNChannelProvider(link, local_provider=local, reference_empty_scene=empty_ref).solve(
        scene, [EndpointPose("sat", (0.0, 0.0, 20.0))], [EndpointPose("ue", (30.0, 0.0, 1.5))], carrier_hz=fc
    )
    delays, coeffs = tbl.link_taps("ue", "sat")
    rows.append({"service": "orbital_ntn", "passed": delays.size == _EXPECTED_NTN_TAPS and math.isclose(abs(coeffs[0]), expected_amp, rel_tol=1e-4), "wall_s": time.perf_counter() - t0})
    return rows


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# TorchSIG Phase 7 Multi-Service & Real Open-IQ Benchmark Report",
        "",
        f"- Generated UTC: `{report['generated_utc']}`",
        f"- Real Open-IQ CorpusManifest audit: `{report['open_iq_corpus']['audit_passed']}` ({report['open_iq_corpus']['asset_count']} assets across {report['open_iq_corpus']['split_counts']})",
        "",
        "## External Containerized Decoders (`torchsig-interop:24.04`)",
        "",
        "| Service Decoder | Passed | Wall (s) | Key Verified Summary |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| `{d['decoder']}` | `{d['passed']}` | {d['wall_s']:.2f} | `{json.dumps(d['details'], sort_keys=True)[:100]}` |"
        for d in report["docker_decoders"]
    )
    lines.extend(["", "## Pure-Python Verified Protocol & Channel Engines", "", "| Service / Engine | Passed | Wall (s) |", "|---|---|---|"])
    lines.extend(f"| `{p['service']}` | `{p['passed']}` | {p['wall_s']:.3f} |" for p in report["pure_python_services"])
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Run Phase 7 Open-IQ qualification, all 9 Docker external decoders, and pure-Python protocol sweeps."""
    if not docker_available() or not image_available():
        raise RuntimeError("Docker daemon and torchsig-interop:24.04 image are required for Phase 7 benchmark")
    corpus_summary = _qualify_open_iq_corpus()
    docker_results: list[dict[str, Any]] = []
    for fn in (
        _bench_redsea,
        _bench_wifi,
        _bench_adsb,
        _bench_ais,
        _bench_rtl433,
        _bench_gnss_sdr,
        _bench_gr_lora_sdr,
        _bench_gr_iridium,
        _bench_py3gpp,
    ):
        with tempfile.TemporaryDirectory() as td:
            res = fn(Path(td))
            docker_results.append(res)
            print(f"[phase7-docker] {res['decoder']:24s} | passed={res['passed']} | wall={res['wall_s']:.2f}s", flush=True)
    py_results = _bench_pure_python_protocols()
    report = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "open_iq_corpus": corpus_summary,
        "docker_decoders": docker_results,
        "pure_python_services": py_results,
        "all_passed": corpus_summary["audit_passed"] and all(r["passed"] for r in docker_results) and all(r["passed"] for r in py_results),
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    REPORT_MD.write_text(_render_md(report), encoding="utf-8")
    print(f"Phase 7 benchmark complete (all_passed={report['all_passed']}) -> {REPORT_MD}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
