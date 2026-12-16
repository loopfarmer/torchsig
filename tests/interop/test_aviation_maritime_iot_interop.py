"""Interop tests for aviation ADS-B 1090ES, maritime AIS GMSK, coded LoRa CSS, and Nexus-TH OOK."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.interop.docker_runner import docker_available, image_available, run_in_interop_container
from torchsig.protocols.aviation.adsb import ADSB_CARRIER_HZ, ADSB1090ESEmitter, ADSBConfig, decode_adsb_frame
from torchsig.protocols.base import DEFAULT_PROTOCOL_REGISTRY
from torchsig.protocols.iot.lora import LORA_CARRIER_HZ, LoRaConfig, LoRaCSSEmitter, decode_lora_frame
from torchsig.protocols.iot.ook_sensor import OOK_CARRIER_HZ, NexusTHConfig, NexusTHOOKEmitter, decode_nexus_th_frame
from torchsig.protocols.maritime.ais import AIS_CARRIER_HZ, AISConfig, AISGMSKEmitter, decode_ais_frame
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig

if TYPE_CHECKING:
    from pathlib import Path


def _write_cu8(path: Path, iq: np.ndarray, *, gain: float = 110.0) -> None:
    sig = np.asarray(iq, dtype=np.complex64).reshape(-1)
    interleaved = np.empty(2 * sig.size, dtype=np.uint8)
    interleaved[0::2] = np.clip(np.round(127.5 + sig.real * gain), 0, 255).astype(np.uint8)
    interleaved[1::2] = np.clip(np.round(127.5 + sig.imag * gain), 0, 255).astype(np.uint8)
    path.write_bytes(interleaved.tobytes())


def test_adsb_1090es_streaming_parity_and_pure_python_decode() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("aviation.adsb.1090es")
    assert prof.family == "aviation"
    fs = 2_000_000.0
    duration_s = 0.08
    total_samples = round(duration_s * fs)
    cfg = ADSBConfig(
        icao24=0xABCDEF,
        callsign="TORCH77",
        altitude_ft=24_500.0,
        squitter_period_s=0.02,
        native_sample_rate_hz=fs,
        center_freq_hz=ADSB_CARRIER_HZ,
        carrier_offset_hz=2_500.0,
    )
    sess_cfg = SessionConfig(
        session_id="adsb_parity",
        seed=601,
        duration_s=duration_s,
        emitters=(EmitterSpec("adsb_0", "aviation.adsb.1090es", ADSB_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", ADSB_CARRIER_HZ, fs),),
    )
    renderer = SessionRenderer(sess_cfg, {"adsb_0": ADSB1090ESEmitter("adsb_0", cfg)})
    one_shot = renderer.render_chunks("rx_0", total_samples, total_samples)[0]
    chunked = np.concatenate([blk.post_rx_iq for blk in renderer.render_chunks("rx_0", total_samples, 11_317)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5

    decoded = decode_adsb_frame(one_shot.post_rx_iq, fs)
    min_frames = 3
    assert len(decoded) >= min_frames
    assert all(frame["df"] == 17 and frame["icao24"] == "ABCDEF" and frame["crc_ok"] for frame in decoded)
    ident_frames = [frame for frame in decoded if frame.get("callsign")]
    assert ident_frames
    assert ident_frames[0]["callsign"] == "TORCH77"


def test_ais_gmsk_streaming_parity_and_pure_python_decode() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("maritime.ais.gmsk")
    assert prof.family == "maritime"
    fs = 96_000.0
    duration_s = 0.14
    total_samples = round(duration_s * fs)
    cfg = AISConfig(
        mmsi=366123456,
        lat_deg=37.8044,
        lon_deg=-122.2712,
        sog_knots=14.2,
        cog_deg=210.5,
        burst_period_s=0.05,
        native_sample_rate_hz=fs,
        center_freq_hz=AIS_CARRIER_HZ,
        carrier_offset_hz=150.0,
    )
    sess_cfg = SessionConfig(
        session_id="ais_parity",
        seed=602,
        duration_s=duration_s,
        emitters=(EmitterSpec("ais_0", "maritime.ais.gmsk", AIS_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", AIS_CARRIER_HZ, fs),),
    )
    renderer = SessionRenderer(sess_cfg, {"ais_0": AISGMSKEmitter("ais_0", cfg)})
    one_shot = renderer.render_chunks("rx_0", total_samples, total_samples)[0]
    chunked = np.concatenate([blk.post_rx_iq for blk in renderer.render_chunks("rx_0", total_samples, 3_331)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5

    decoded = decode_ais_frame(one_shot.post_rx_iq, fs)
    assert len(decoded) >= 2
    assert decoded[0]["mmsi"] == 366123456
    assert abs(decoded[0]["lat_deg"] - 37.8044) < 1e-3
    assert abs(decoded[0]["lon_deg"] - (-122.2712)) < 1e-3
    assert abs(decoded[0]["sog_knots"] - 14.2) < 0.2


def test_lora_coded_css_streaming_parity_and_fec_decode() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("iot.lora.css")
    assert prof.family == "iot"
    bw = 125_000.0
    oversample = 2
    fs = bw * oversample
    duration_s = 0.16
    total_samples = round(duration_s * fs)
    payload = b"TORCHSIG_SF7_CR2_OK"
    cfg = LoRaConfig(
        payload=payload,
        sf=7,
        bw_hz=bw,
        cr=2,
        sync_word=0x12,
        oversample=oversample,
        burst_period_s=0.12,
        center_freq_hz=LORA_CARRIER_HZ,
        carrier_offset_hz=0.0,
    )
    sess_cfg = SessionConfig(
        session_id="lora_parity",
        seed=603,
        duration_s=duration_s,
        emitters=(EmitterSpec("lora_0", "iot.lora.css", LORA_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", LORA_CARRIER_HZ, fs),),
    )
    renderer = SessionRenderer(sess_cfg, {"lora_0": LoRaCSSEmitter("lora_0", cfg)})
    one_shot = renderer.render_chunks("rx_0", total_samples, total_samples)[0]
    chunked = np.concatenate([blk.post_rx_iq for blk in renderer.render_chunks("rx_0", total_samples, 5_003)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5

    decoded = decode_lora_frame(one_shot.post_rx_iq, fs, sf=7, bw_hz=bw)
    assert len(decoded) >= 1
    assert decoded[0]["crc_ok"]
    assert decoded[0]["payload"] == payload
    assert decoded[0]["cr"] == 2


def test_nexus_th_ook_streaming_parity_and_pure_python_decode() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("iot.ook.sensor")
    assert prof.family == "iot"
    fs = 250_000.0
    duration_s = 0.55
    total_samples = round(duration_s * fs)
    cfg = NexusTHConfig(
        sensor_id=0x73,
        channel=2,
        battery_ok=True,
        temperature_c=23.4,
        humidity_pct=57,
        repeats_per_burst=6,
        burst_period_s=0.45,
        native_sample_rate_hz=fs,
        center_freq_hz=OOK_CARRIER_HZ,
    )
    sess_cfg = SessionConfig(
        session_id="ook_parity",
        seed=604,
        duration_s=duration_s,
        emitters=(EmitterSpec("ook_0", "iot.ook.sensor", OOK_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", OOK_CARRIER_HZ, fs),),
    )
    renderer = SessionRenderer(sess_cfg, {"ook_0": NexusTHOOKEmitter("ook_0", cfg)})
    one_shot = renderer.render_chunks("rx_0", total_samples, total_samples)[0]
    chunked = np.concatenate([blk.post_rx_iq for blk in renderer.render_chunks("rx_0", total_samples, 9_973)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5

    decoded = decode_nexus_th_frame(one_shot.post_rx_iq, fs)
    min_rows = 4
    assert len(decoded) >= min_rows
    assert decoded[0]["sensor_id"] == 0x73
    assert decoded[0]["channel"] == 2
    assert abs(decoded[0]["temperature_c"] - 23.4) < 0.05
    assert decoded[0]["humidity_pct"] == 57


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_adsb_docker_dump1090_decode(tmp_path: Path) -> None:
    """Verify ADSB1090ESEmitter IQ resampled to 2.4 MS/s is decoded by dump1090-mutability."""
    fs_tx = 2_000_000.0
    fs_rx = 2_400_000.0
    duration_s = 0.25
    total_rx_samples = round(duration_s * fs_rx)
    cfg = ADSBConfig(
        icao24=0xABCDEF,
        callsign="TORCH77",
        altitude_ft=24_500.0,
        lat_deg=37.6213,
        lon_deg=-122.3790,
        squitter_period_s=0.025,
        native_sample_rate_hz=fs_tx,
        center_freq_hz=ADSB_CARRIER_HZ,
    )
    sess_cfg = SessionConfig(
        session_id="adsb_docker",
        seed=1601,
        duration_s=duration_s,
        emitters=(EmitterSpec("adsb_dk", "aviation.adsb.1090es", ADSB_CARRIER_HZ, fs_tx),),
        receivers=(ReceiverSpec("rx_0", ADSB_CARRIER_HZ, fs_rx),),
    )
    iq = (
        SessionRenderer(sess_cfg, {"adsb_dk": ADSB1090ESEmitter("adsb_dk", cfg)})
        .render_chunks("rx_0", total_rx_samples, total_rx_samples)[0]
        .post_rx_iq
    )
    _write_cu8(tmp_path / "adsb.cu8", iq)

    res = run_in_interop_container(
        ["dump1090-mutability", "--ifile", "/workspace/adsb.cu8", "--no-fix"],
        workdir_mount=tmp_path,
    )
    assert res.returncode == 0, f"dump1090 failed: stdout={res.stdout}\nstderr={res.stderr}"
    combined = f"{res.stdout}\n{res.stderr}".upper()
    assert "ABCDEF" in combined
    assert "TORCH77" in combined


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_ais_docker_pyais_decode(tmp_path: Path) -> None:
    """Verify AISGMSKEmitter IQ demodulated purely from IQ parses in external pyais inside Docker."""
    fs = 96_000.0
    duration_s = 0.14
    total_samples = round(duration_s * fs)
    cfg = AISConfig(
        mmsi=366123456,
        lat_deg=37.8044,
        lon_deg=-122.2712,
        sog_knots=14.2,
        cog_deg=210.5,
        burst_period_s=0.05,
        native_sample_rate_hz=fs,
        center_freq_hz=AIS_CARRIER_HZ,
    )
    sess_cfg = SessionConfig(
        session_id="ais_docker",
        seed=1602,
        duration_s=duration_s,
        emitters=(EmitterSpec("ais_dk", "maritime.ais.gmsk", AIS_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", AIS_CARRIER_HZ, fs),),
    )
    iq = SessionRenderer(sess_cfg, {"ais_dk": AISGMSKEmitter("ais_dk", cfg)}).render_chunks("rx_0", total_samples, total_samples)[0].post_rx_iq
    decoded = decode_ais_frame(iq, fs)
    assert decoded
    nmea_lines = [entry["nmea"] for entry in decoded]
    (tmp_path / "ais_nmea.txt").write_text("\n".join(nmea_lines) + "\n", encoding="utf-8")

    in_container = """
import json
from pyais import decode
lines = [ln.strip() for ln in open("/workspace/ais_nmea.txt", encoding="utf-8").read().splitlines() if ln.strip()]
msgs = [decode(ln) for ln in lines]
m0 = msgs[0]
print(json.dumps({
    "count": len(msgs),
    "msg_type": int(m0.msg_type),
    "mmsi": int(m0.mmsi),
    "lat": float(m0.lat),
    "lon": float(m0.lon),
    "speed": float(m0.speed),
}))
"""
    (tmp_path / "check_pyais.py").write_text(in_container, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/check_pyais.py"], workdir_mount=tmp_path)
    assert res.returncode == 0, f"pyais check failed: stdout={res.stdout}\nstderr={res.stderr}"
    parsed = json.loads(res.stdout.strip().splitlines()[-1])
    assert parsed["count"] >= 2
    assert parsed["msg_type"] == 1
    assert parsed["mmsi"] == 366123456
    assert abs(parsed["lat"] - 37.8044) < 1e-3
    assert abs(parsed["lon"] - (-122.2712)) < 1e-3
    assert abs(parsed["speed"] - 14.2) < 0.2


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_nexus_th_docker_rtl433_decode(tmp_path: Path) -> None:
    """Verify NexusTHOOKEmitter cu8 IQ is decoded externally by rtl_433 inside Docker."""
    fs = 250_000.0
    duration_s = 0.55
    total_samples = round(duration_s * fs)
    cfg = NexusTHConfig(
        sensor_id=0x73,
        channel=2,
        battery_ok=True,
        temperature_c=23.4,
        humidity_pct=57,
        repeats_per_burst=6,
        burst_period_s=0.45,
        native_sample_rate_hz=fs,
        center_freq_hz=OOK_CARRIER_HZ,
    )
    sess_cfg = SessionConfig(
        session_id="ook_docker",
        seed=1604,
        duration_s=duration_s,
        emitters=(EmitterSpec("ook_dk", "iot.ook.sensor", OOK_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", OOK_CARRIER_HZ, fs),),
    )
    iq = SessionRenderer(sess_cfg, {"ook_dk": NexusTHOOKEmitter("ook_dk", cfg)}).render_chunks("rx_0", total_samples, total_samples)[0].post_rx_iq
    _write_cu8(tmp_path / "nexus.cu8", iq)

    res = run_in_interop_container(
        ["rtl_433", "-r", "/workspace/nexus.cu8", "-s", "250k", "-R", "19", "-F", "json"],
        workdir_mount=tmp_path,
    )
    assert res.returncode == 0, f"rtl_433 failed: stdout={res.stdout}\nstderr={res.stderr}"
    records = [json.loads(line) for line in res.stdout.splitlines() if line.strip().startswith("{")]
    assert records, f"No JSON packets decoded by rtl_433: stdout={res.stdout}\nstderr={res.stderr}"
    rec = records[0]
    assert "Nexus" in str(rec.get("model", ""))
    assert int(rec["id"]) == 0x73
    assert int(rec["channel"]) == 2
    assert abs(float(rec["temperature_C"]) - 23.4) < 0.2
    assert int(rec["humidity"]) == 57


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
@pytest.mark.parametrize(("sf", "sfo_ppm"), [(7, 10.0), (7, -10.0), (11, 0.0), (11, 2.0), (12, 0.0)])
def test_lora_docker_gr_lora_sdr_decode(tmp_path: Path, sf: int, sfo_ppm: float) -> None:
    """Verify LoRaCSSEmitter IQ (SF7 +-10 ppm SFO, SF11 LDRO, SF12 LDRO) decodes via gr-lora_sdr."""
    bw = 125_000.0
    oversample = 2
    fs = bw * oversample
    duration_s = {7: 0.16, 11: 1.5, 12: 2.6}[sf]
    total_samples = round(duration_s * fs)
    payload = f"TORCHSIG_LORA_SF{sf}".encode("ascii")
    # Couple shared crystal CFO to SFO (+-10 ppm @ 868.1 MHz) matching gr-lora_sdr's crystal-locked frame_sync
    carrier_offset_hz = sfo_ppm * 1e-6 * 868_100_000.0
    cfg = LoRaConfig(
        payload=payload,
        sf=sf,
        bw_hz=bw,
        cr=2,
        sync_word=0x12,
        oversample=oversample,
        burst_period_s=duration_s + 1.0,
        center_freq_hz=LORA_CARRIER_HZ,
        carrier_offset_hz=carrier_offset_hz,
        sfo_ppm=sfo_ppm,
        amplitude=0.9,
        noise_std=0.002,
    )
    sess_cfg = SessionConfig(
        session_id=f"lora_docker_sf{sf}",
        seed=1603 + sf,
        duration_s=duration_s,
        emitters=(EmitterSpec("lora_dk", "iot.lora.css", LORA_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", LORA_CARRIER_HZ, fs),),
    )
    iq = SessionRenderer(sess_cfg, {"lora_dk": LoRaCSSEmitter("lora_dk", cfg)}).render_chunks("rx_0", total_samples, total_samples)[0].post_rx_iq
    lead_noise = (0.002 / float(np.sqrt(2.0))) * (
        np.random.default_rng(1).standard_normal(4_000) + 1j * np.random.default_rng(2).standard_normal(4_000)
    ).astype(np.complex64)
    padded = np.concatenate([lead_noise, iq, np.zeros(round(0.4 * fs), dtype=np.complex64)])
    (tmp_path / "lora.cf32").write_bytes(padded.tobytes())

    in_container = f"""
from gnuradio import blocks, gr, lora_sdr

tb = gr.top_block()
src = blocks.file_source(gr.sizeof_gr_complex, "/workspace/lora.cf32", False)
src.set_min_output_buffer(131072)
rx = lora_sdr.lora_sdr_lora_rx(868100000, 125000, 2, True, False, 255, 250000, {sf}, [0x12], False, 2, [True, True])
snk = blocks.vector_sink_b()
tb.connect(src, rx, snk)
tb.run()
decoded_bytes = bytes(snk.data())
print("DECODED_BYTES:", decoded_bytes.decode("utf-8", "replace"))
assert {payload!r} in decoded_bytes, f"Missing payload in {{decoded_bytes!r}}"
"""
    (tmp_path / "run_lora_rx.py").write_text(in_container, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/run_lora_rx.py"], workdir_mount=tmp_path)
    assert res.returncode == 0, f"gr-lora_sdr failed: stdout={res.stdout}\nstderr={res.stderr}"
    assert payload.decode("ascii") in res.stdout
    assert "CRC valid!" in res.stdout or "rx msg:" in res.stdout
