"""Tests for PR 12 IS-GPS-200 GPS L1 C/A emitter, acquisition, and weak/strong L-band coexistence."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.interop.docker_runner import docker_available, image_available, run_in_interop_container
from torchsig.protocols.base import DEFAULT_PROTOCOL_REGISTRY
from torchsig.protocols.gnss.gps_l1ca import (
    GPS_L1_CARRIER_HZ,
    GPSConstellationEmitter,
    GPSL1CAConfig,
    GPSL1CAEmitter,
    LNAVEphemeris,
    acquire_gps_l1ca,
    build_gps_scenario_constellation,
    build_lnav_subframe_1,
    build_lnav_subframes,
    compute_sv_ecef_and_clock,
    encode_lnav_word_30,
    generate_ca_bits,
    generate_ca_code,
    llh_to_ecef_m,
)

if TYPE_CHECKING:
    from pathlib import Path
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import dbm_to_watts
from torchsig.sessions.clock import SessionClock
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig


def _first_10_octal(prn: int) -> int:
    bits = generate_ca_bits(prn)[:10]
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def test_is_gps_200_ca_gold_code_vectors_and_autocorrelation() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("gnss.gps.l1ca")
    assert prof.family == "gnss"
    assert _first_10_octal(1) == 0o1440
    assert _first_10_octal(2) == 0o1620
    assert _first_10_octal(5) == 0o1133
    assert _first_10_octal(19) == 0o1633

    c1 = generate_ca_code(1)
    c2 = generate_ca_code(2)
    assert c1.size == 1023
    # Periodic normalized autocorrelation & cross-correlation margin > 20 dB
    ac = np.abs(np.fft.ifft(np.abs(np.fft.fft(c1)) ** 2))
    xc = np.abs(np.fft.ifft(np.fft.fft(c1) * np.conj(np.fft.fft(c2))))
    peak = float(ac[0])
    sidelobe = float(max(np.max(ac[1:]), np.max(xc)))
    assert 20.0 * math.log10(peak / sidelobe) > 20.0


def test_gps_l1ca_streaming_parity_acquisition_and_blocker_desensitization() -> None:
    fs = 4_092_000.0
    total_samples = 24_552  # 6 ms (6 full C/A code epochs)
    true_code_phase = 317.4
    true_doppler = 1750.0
    cfg = GPSL1CAConfig(
        emitter_id="gps_sv1",
        prn=1,
        center_freq_hz=GPS_L1_CARRIER_HZ,
        native_sample_rate_hz=fs,
        doppler_hz=true_doppler,
        code_phase_chips=true_code_phase,
        amplitude=1.0,
    )
    emitter = GPSL1CAEmitter(cfg)
    sess_cfg = SessionConfig(
        session_id="gps_parity",
        seed=2026,
        duration_s=total_samples / fs,
        emitters=(EmitterSpec("gps_sv1", "gnss.gps.l1ca", GPS_L1_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx0", GPS_L1_CARRIER_HZ, fs),),
        checkpoint_interval_samples=8192,
    )
    renderer = SessionRenderer(sess_cfg, {"gps_sv1": emitter})
    one_shot = renderer.render_chunks("rx0", total_samples, total_samples)[0]
    chunked = np.concatenate([b.post_rx_iq for b in renderer.render_chunks("rx0", total_samples, 2503)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5
    assert len(one_shot.events) == 7
    assert all(ev.kind == "gps_l1ca_epoch" for ev in one_shot.events)

    # Acquire from noisy clean L1 C/A signal (-125 dBm -> ~48 dB-Hz C/N0 over 4.092 MHz thermal noise)
    weak_sig_w = dbm_to_watts(-125.0)
    weak_gps = one_shot.post_rx_iq.astype(np.complex128) * math.sqrt(weak_sig_w)

    rx_clean_cfg = ReceiverConfig(
        receiver_id="rx_l1",
        center_freq_hz=GPS_L1_CARRIER_HZ,
        sample_rate_hz=fs,
        noise_figure_db=3.0,
        lna_gain_db=20.0,
        lna_p1db_dbm=-25.0,
        agc_enabled=True,
        agc_target_dbfs=-18.0,
        agc_alpha=0.05,
        agc_max_gain_db=95.0,
        adc_full_scale_dbm=0.0,
        adc_bits=12,
        seed=123,
    )
    ledger_clean = EffectLedger()
    ledger_clean.claim(EffectKind.TX_PROFILE, owner="gps_sv1", stage="transmitter")
    rx_clean = ReceiverChain(rx_clean_cfg)
    rx_clean.register_effects(ledger_clean)
    out_clean = rx_clean.process_components({"gps_sv1": weak_gps}, component_freqs_hz={"gps_sv1": GPS_L1_CARRIER_HZ})

    acq_clean = acquire_gps_l1ca(out_clean.iq, fs, prn=1, coherent_ms=5)
    phase_err = abs(((acq_clean["code_phase_chips"] - true_code_phase + 511.5) % 1023.0) - 511.5)
    assert phase_err <= 0.5
    assert abs(acq_clean["doppler_hz"] - true_doppler) <= 250.0
    assert acq_clean["peak_to_median_db"] >= 14.0

    # Inject a strong +500 kHz adjacent-channel blocker (-15 dBm, 110 dB stronger than GNSS; shifted once by ReceiverChain)
    blocker = math.sqrt(dbm_to_watts(-15.0)) * np.ones(total_samples, dtype=np.complex128)
    rx_jammed = ReceiverChain(rx_clean_cfg)
    out_jammed = rx_jammed.process_components(
        {"gps_sv1": weak_gps, "blocker": blocker},
        component_freqs_hz={"gps_sv1": GPS_L1_CARRIER_HZ, "blocker": GPS_L1_CARRIER_HZ + 500_000.0},
    )
    # Shared LNA saturation + AGC backoff measurably desensitize weak GPS correlation peak
    assert out_jammed.agc_gain_db_mean < out_clean.agc_gain_db_mean - 30.0
    acq_jammed = acquire_gps_l1ca(out_jammed.iq, fs, prn=1, coherent_ms=5)
    assert acq_jammed["peak_to_median_db"] < acq_clean["peak_to_median_db"] - 4.0


def test_gps_lnav_parity_and_constellation_multi_prn_acquisition() -> None:
    """Verify IS-GPS-200 LNAV Hamming parity word encoding and multi-PRN constellation combining."""
    sf1 = build_lnav_subframe_1(tow_count=12345, prn=1)
    assert sf1.size == 300
    # TLM preamble 0x8B with D30*=0 must appear literally in bits 0..7
    assert sf1[:8].tolist() == [1, 0, 0, 0, 1, 0, 1, 1]
    # HOW (word 2) & word 10 zero bits 29..30 cleanly
    assert int(sf1[58]) == 0
    assert int(sf1[59]) == 0
    assert int(sf1[298]) == 0
    assert int(sf1[299]) == 0
    w_check = encode_lnav_word_30(0x8B0000, d29_prev=0, d30_prev=0)
    assert w_check.size == 30

    fs = 4_092_000.0
    total_samples = 24_552  # 6 ms
    sat1 = GPSL1CAConfig("sv1", prn=1, doppler_hz=1250.0, code_phase_chips=120.0, amplitude=1.0, native_sample_rate_hz=fs)
    sat5 = GPSL1CAConfig("sv5", prn=5, doppler_hz=-1750.0, code_phase_chips=450.0, amplitude=0.9, native_sample_rate_hz=fs)
    constellation = GPSConstellationEmitter("gps_const", (sat1, sat5))
    sess_cfg = SessionConfig(
        session_id="gps_constellation",
        seed=502,
        duration_s=total_samples / fs,
        emitters=(EmitterSpec("gps_const", "gnss.gps.l1ca", GPS_L1_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", GPS_L1_CARRIER_HZ, fs),),
    )
    iq = SessionRenderer(sess_cfg, {"gps_const": constellation}).render_chunks("rx_0", total_samples, total_samples)[0].post_rx_iq
    acq1 = acquire_gps_l1ca(iq, fs, prn=1, coherent_ms=5)
    acq5 = acquire_gps_l1ca(iq, fs, prn=5, coherent_ms=5)
    assert abs(acq1["doppler_hz"] - 1250.0) <= 250.0
    assert abs(acq5["doppler_hz"] - (-1750.0)) <= 250.0
    assert acq1["peak_to_median_db"] >= 14.0
    assert acq5["peak_to_median_db"] >= 14.0


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_gps_l1ca_docker_gnss_sdr_acquisition_and_tracking(tmp_path: Path) -> None:
    """Verify GPSL1CAEmitter IQ is acquired and tracked externally by gnss-sdr 0.0.19 inside Docker."""
    fs = 4_092_000.0
    duration_s = 1.25
    total_samples = round(duration_s * fs)
    cfg = GPSL1CAConfig(
        emitter_id="gps_dk",
        prn=1,
        doppler_hz=1250.0,
        code_phase_chips=125.0,
        amplitude=1.0,
        native_sample_rate_hz=fs,
        center_freq_hz=GPS_L1_CARRIER_HZ,
        emit_epoch_events=False,
    )
    sess_cfg = SessionConfig(
        session_id="gps_docker",
        seed=1501,
        duration_s=duration_s,
        emitters=(EmitterSpec("gps_dk", "gnss.gps.l1ca", GPS_L1_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", GPS_L1_CARRIER_HZ, fs),),
    )
    renderer = SessionRenderer(sess_cfg, {"gps_dk": GPSL1CAEmitter(cfg)})
    iq = renderer.render_chunks("rx_0", total_samples, total_samples)[0].post_rx_iq.astype(np.complex128)
    rng = np.random.default_rng(7)
    draws = rng.standard_normal((iq.size, 2))
    noisy = (iq + 0.35 * (draws[:, 0] + 1j * draws[:, 1])).astype(np.complex64)
    (tmp_path / "gps.cf32").write_bytes(noisy.tobytes())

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
    (tmp_path / "gnss.conf").write_text(conf, encoding="utf-8")
    res = run_in_interop_container(
        ["gnss-sdr", "--keyboard=false", "--config_file=/workspace/gnss.conf"],
        workdir_mount=tmp_path,
        timeout_s=120.0,
    )
    assert res.returncode == 0, f"gnss-sdr failed: stdout={res.stdout}\nstderr={res.stderr}"
    assert "Tracking of GPS L1 C/A signal started on channel 0 for satellite GPS PRN 01" in res.stdout


def test_gps_lnav_5subframe_and_keplerian_constellation() -> None:
    """Verify full 5-subframe IS-GPS-200 LNAV encoding and 6-SV Keplerian sky geometry."""
    eph = LNAVEphemeris(prn=1, week_number=2345, toc_s=74080.0, toe_s=74080.0).quantized()
    master = build_lnav_subframes(eph, tow_6s_start=12345)
    assert master.size == 1500
    for sf_idx in range(5):
        sf = master[sf_idx * 300 : (sf_idx + 1) * 300]
        assert sf[:8].tolist() == [1, 0, 0, 0, 1, 0, 1, 1]
        assert int(sf[58]) == 0
        assert int(sf[59]) == 0
        assert int(sf[298]) == 0
        assert int(sf[299]) == 0
        sf_id = (int(sf[49]) << 2) | (int(sf[50]) << 1) | int(sf[51])
        assert sf_id == sf_idx + 1

    const, rx_ecef = build_gps_scenario_constellation(sample_rate_hz=2_048_000.0)
    assert len(const._sats) == 6
    iq, _, _ = const.render_block(0, 12_288, const.initial_state(1), SessionClock(2_048_000))
    for prn in (1, 3, 6, 11, 17, 24):
        acq = acquire_gps_l1ca(iq, 2_048_000.0, prn=prn, coherent_ms=5)
        assert acq["peak_to_median_db"] >= 20.0
    # Verify observer ENU dot product positive (all SVs above horizon)
    rx_v = np.asarray(rx_ecef, dtype=np.float64)
    for s in const._sats:
        assert s._ephem is not None
        r_sv, _ = compute_sv_ecef_and_clock(s._ephem, 74070.0)
        assert float(np.dot(r_sv - rx_v, rx_v)) > 0.0


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_gps_l1ca_docker_gnss_sdr_pvt_position_fix(tmp_path: Path) -> None:
    """Verify multi-SV Keplerian + 5-subframe LNAV stream yields <= 10 m RTKLIB PVT fix in gnss-sdr."""
    import json
    import re

    fs = 2_048_000.0
    duration_s = 40.0
    rx_llh = (0.0, 0.0, 30.0)
    prns = (1, 3, 6, 11, 17, 24)
    # Start 17.0 s before SF1 boundary (74070.0 s) so all 6 channels lock bit-sync before SF1->SF2->SF3
    const, rx_ecef = build_gps_scenario_constellation(
        rx_llh_deg=rx_llh,
        t0_gps_s=74053.0,
        prns=prns,
        sample_rate_hz=fs,
        amplitude=1.0,
    )
    st = const.initial_state(2026)
    clock = SessionClock(round(fs))
    rng = np.random.default_rng(777)
    chunk_s = 1.0
    chunk_n = round(chunk_s * fs)
    n_chunks = round(duration_s / chunk_s)
    dat_path = tmp_path / "gps_pvt.cf32"
    with dat_path.open("wb") as fh:
        for c_i in range(n_chunks):
            iq_blk, st, _ = const.render_block(c_i * chunk_n, chunk_n, st, clock)
            draws = rng.standard_normal((chunk_n, 2))
            noisy = (iq_blk.astype(np.complex128) + 0.35 * (draws[:, 0] + 1j * draws[:, 1])).astype(np.complex64)
            fh.write(noisy.tobytes())

    ch_cfg = "\n".join(f"Channel{i}.satellite={prn}" for i, prn in enumerate(prns))
    conf = f"""[GNSS-SDR]
GNSS-SDR.internal_fs_sps=2048000
SignalSource.implementation=File_Signal_Source
SignalSource.filename=/workspace/gps_pvt.cf32
SignalSource.item_type=gr_complex
SignalSource.sampling_frequency=2048000
SignalSource.repeat=false
SignalConditioner.implementation=Pass_Through
Channels_1C.count={len(prns)}
Channels.in_acquisition=1
{ch_cfg}
Acquisition_1C.implementation=GPS_L1_CA_PCPS_Acquisition
Acquisition_1C.item_type=gr_complex
Acquisition_1C.coherent_integration_time_ms=1
Acquisition_1C.threshold=0.015
Acquisition_1C.doppler_max=5000
Acquisition_1C.doppler_step=125
Tracking_1C.implementation=GPS_L1_CA_DLL_PLL_Tracking
Tracking_1C.item_type=gr_complex
Tracking_1C.pll_bw_hz=30.0
Tracking_1C.dll_bw_hz=1.0
TelemetryDecoder_1C.implementation=GPS_L1_CA_Telemetry_Decoder
Observables.implementation=Hybrid_Observables
PVT.implementation=RTKLIB_PVT
PVT.positioning_mode=Single
PVT.iono_model=OFF
PVT.trop_model=OFF
PVT.output_rate_ms=500
PVT.display_rate_ms=500
PVT.flag_nmea_tty_port=false
PVT.flag_rtcm_server=false
PVT.flag_rtcm_tty_port=false
PVT.nmea_dump_filename=nmea.txt
PVT.geojson_output_enabled=true
PVT.geojson_output_path=/workspace
PVT.geojson_rate_ms=500
"""
    (tmp_path / "gnss_pvt.conf").write_text(conf, encoding="utf-8")
    res = run_in_interop_container(
        ["gnss-sdr", "--keyboard=false", "--config_file=/workspace/gnss_pvt.conf"],
        workdir_mount=tmp_path,
        timeout_s=180.0,
    )
    assert res.returncode == 0, f"gnss-sdr PVT failed: stdout={res.stdout}\nstderr={res.stderr}"
    pos_err_m = None
    geo_files = sorted(tmp_path.glob("*.geojson"))
    if geo_files:
        gj = json.loads(geo_files[-1].read_text(encoding="utf-8"))
        coords = gj.get("geometry", {}).get("coordinates", []) if "geometry" in gj else [f["geometry"]["coordinates"] for f in gj.get("features", [])]
        if coords:
            rx_v = np.asarray(rx_ecef, dtype=np.float64)
            errs = [float(np.linalg.norm(np.asarray(llh_to_ecef_m(float(c[1]), float(c[0]), float(c[2])), dtype=np.float64) - rx_v)) for c in coords]
            pos_err_m = float(np.median(errs))
    if pos_err_m is None and (tmp_path / "nmea.txt").is_file():
        gga_lines = [ln.strip() for ln in (tmp_path / "nmea.txt").read_text(encoding="utf-8").splitlines() if "GGA," in ln]
        if gga_lines:
            parts = gga_lines[-1].split(",")
            if len(parts) >= 10 and parts[2] and parts[4]:
                lat_raw, ns, lon_raw, ew = float(parts[2]), parts[3], float(parts[4]), parts[5]
                lat_d = (int(lat_raw // 100) + (lat_raw % 100.0) / 60.0) * (1.0 if ns == "N" else -1.0)
                lon_d = (int(lon_raw // 100) + (lon_raw % 100.0) / 60.0) * (1.0 if ew == "E" else -1.0)
                alt_d = float(parts[9] or 0.0)
                est_ecef = np.asarray(llh_to_ecef_m(lat_d, lon_d, alt_d), dtype=np.float64)
                pos_err_m = float(np.linalg.norm(est_ecef - np.asarray(rx_ecef, dtype=np.float64)))
    if pos_err_m is None:
        m = re.findall(r"Position at .*?lat\s*=\s*([+-]?\d+(?:\.\d+)?).*?lon\s*=\s*([+-]?\d+(?:\.\d+)?).*?height\s*=\s*([+-]?\d+(?:\.\d+)?)", res.stdout)
        if m:
            lat_f, lon_f, alt_f = map(float, m[-1])
            est_ecef = np.asarray(llh_to_ecef_m(lat_f, lon_f, alt_f), dtype=np.float64)
            pos_err_m = float(np.linalg.norm(est_ecef - np.asarray(rx_ecef, dtype=np.float64)))
    assert pos_err_m is not None, f"gnss-sdr produced no PVT fix; files={[p.name for p in tmp_path.iterdir()]}; stdout={res.stdout[-2000:]}"
    assert pos_err_m <= 10.0, f"PVT error {pos_err_m:.2f} m exceeds 10 m gate"
