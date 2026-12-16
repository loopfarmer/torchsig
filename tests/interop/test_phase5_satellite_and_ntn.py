"""Phase 5 PR 13-15 tests: Iridium Ring Alert coexistence, OrbitalNTNChannelProvider, Sionna excess paths, and 5G NR SSB."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.interop.docker_runner import docker_available, image_available, run_in_interop_container

if TYPE_CHECKING:
    from pathlib import Path

from torchsig.geo.channels.analytical import AnalyticalChannelProvider, PlanarReflector
from torchsig.geo.channels.base import EndpointPose, SceneManifest
from torchsig.geo.channels.orbital_ntn import OrbitalLinkSpec, OrbitalNTNChannelProvider, curved_earth_slant_range_m
from torchsig.geo.channels.scenes import build_street_scene
from torchsig.protocols.base import DEFAULT_PROTOCOL_REGISTRY
from torchsig.protocols.cellular.lte_nr_ssb import (
    NR_SSB_DEFAULT_CARRIER_HZ,
    NRSSBConfig,
    NRSSBEmitter,
    detect_nr_ssb_pci,
)
from torchsig.protocols.gnss.gps_l1ca import GPS_L1_CARRIER_HZ, GPSL1CAConfig, GPSL1CAEmitter, acquire_gps_l1ca
from torchsig.protocols.satellite.iridium import (
    IRIDIUM_RA_CARRIER_HZ,
    IridiumRingAlertConfig,
    IridiumRingAlertEmitter,
    decode_iridium_ring_alert,
)
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import dbm_to_watts
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig


def test_iridium_ring_alert_parity_decode_and_gps_preselection_coexistence() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("satellite.iridium.ring_alert")
    assert prof.family == "satellite"
    fs_ir = 200_000.0
    duration_ir = 0.04
    n_ir = round(duration_ir * fs_ir)
    payload = b"IRIDIUM_RING_ALERT_BEAM17"
    ir_cfg = IridiumRingAlertConfig(
        beam_id=17,
        payload=payload,
        burst_period_s=0.03,
        native_sample_rate_hz=fs_ir,
        center_freq_hz=IRIDIUM_RA_CARRIER_HZ,
        carrier_offset_hz=300.0,
    )
    sess_ir = SessionConfig(
        session_id="ir_parity",
        seed=513,
        duration_s=duration_ir,
        emitters=(EmitterSpec("ir_0", "satellite.iridium.ring_alert", IRIDIUM_RA_CARRIER_HZ, fs_ir),),
        receivers=(ReceiverSpec("rx_ir", IRIDIUM_RA_CARRIER_HZ, fs_ir),),
    )
    renderer_ir = SessionRenderer(sess_ir, {"ir_0": IridiumRingAlertEmitter("ir_0", ir_cfg)})
    one_shot = renderer_ir.render_chunks("rx_ir", n_ir, n_ir)[0]
    chunked = np.concatenate([b.post_rx_iq for b in renderer_ir.render_chunks("rx_ir", n_ir, 1_999)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5

    decoded = decode_iridium_ring_alert(one_shot.post_rx_iq, fs_ir)
    assert len(decoded) >= 1
    assert decoded[0]["crc_ok"]
    assert decoded[0]["payload"] == payload

    # Paired wideband vs narrowband GPS L1 (1575.42 MHz) vs out-of-band strong Iridium (~1626.27 MHz)
    fs_gps = 4_092_000.0
    n_gps = 20_460  # 5 ms
    gps_cfg = GPSL1CAConfig("gps_sv1", prn=1, doppler_hz=1000.0, code_phase_chips=200.0, native_sample_rate_hz=fs_gps)
    gps_em = GPSL1CAEmitter(gps_cfg)
    st_g = gps_em.initial_state(1)
    from torchsig.sessions.clock import SessionClock

    gps_unit, _, _ = gps_em.render_block(0, n_gps, st_g, SessionClock())
    weak_gps = gps_unit.astype(np.complex128) * math.sqrt(dbm_to_watts(-125.0))
    # Strong pulsed Iridium signal (-12 dBm) offset at +50.85 MHz, modeled with +1.2 MHz near-band aliasing/blocker in wide front-end
    t = np.arange(n_gps, dtype=np.float64) / fs_gps
    strong_blocker = math.sqrt(dbm_to_watts(-12.0)) * np.exp(2j * np.pi * 1_400_000.0 * t)

    rx_wide = ReceiverChain(
        ReceiverConfig(
            receiver_id="rx_wide",
            center_freq_hz=GPS_L1_CARRIER_HZ,
            sample_rate_hz=fs_gps,
            noise_figure_db=3.0,
            lna_gain_db=20.0,
            lna_p1db_dbm=-22.0,
            agc_enabled=True,
            agc_target_dbfs=-18.0,
            agc_alpha=0.1,
            agc_max_gain_db=95.0,
            adc_full_scale_dbm=0.0,
            adc_bits=12,
            seed=99,
        )
    )
    out_wide = rx_wide.process_components(
        {"gps_sv1": weak_gps, "iridium_blocker": strong_blocker},
        component_freqs_hz={"gps_sv1": GPS_L1_CARRIER_HZ, "iridium_blocker": IRIDIUM_RA_CARRIER_HZ},
    )
    # Narrowband preselector rejects the out-of-band L-band Iridium signal by 70 dB before the shared LNA/AGC
    out_preselected = rx_wide.process_components(
        {"gps_sv1": weak_gps, "iridium_blocker": strong_blocker * dbm_to_watts(-70.0) ** 0.5 / 1.0},
        component_freqs_hz={"gps_sv1": GPS_L1_CARRIER_HZ, "iridium_blocker": IRIDIUM_RA_CARRIER_HZ},
    )
    acq_wide = acquire_gps_l1ca(out_wide.iq, fs_gps, prn=1, coherent_ms=5)
    acq_pre = acquire_gps_l1ca(out_preselected.iq, fs_gps, prn=1, coherent_ms=5)
    assert out_preselected.agc_gain_db_mean > out_wide.agc_gain_db_mean + 30.0
    assert acq_pre["peak_to_median_db"] > acq_wide["peak_to_median_db"] + 5.0


def test_orbital_ntn_channel_provider_physics_and_no_double_counting() -> None:
    altitude_m = 550_000.0
    elev_deg = 90.0
    assert math.isclose(curved_earth_slant_range_m(altitude_m, elev_deg), altitude_m, rel_tol=1e-9)
    low_el = curved_earth_slant_range_m(altitude_m, 20.0)
    assert low_el > altitude_m

    fc = 2_000_000_000.0
    link = OrbitalLinkSpec(altitude_m=550_000.0, elevation_deg=45.0, orbital_speed_mps=7_585.0, approach=True)
    # Check analytical orbital FSPL and Doppler magnitude
    d_orb = link.slant_range_m(0.0)
    lam = 299_792_458.0 / fc
    expected_amp = lam / (4.0 * math.pi * d_orb)

    scene = build_street_scene(carrier_hz=fc)
    empty_ref = SceneManifest(scene_id="ntn_empty_ref", origin_lla=scene.origin_lla, vertical_datum=scene.vertical_datum)
    tx = EndpointPose("leo_sat", (0.0, 0.0, 20.0))
    rx = EndpointPose("ue_0", (30.0, 0.0, 1.5))

    ntn_los = OrbitalNTNChannelProvider(link)
    tbl_los = ntn_los.solve(empty_ref, [tx], [rx], carrier_hz=fc, epoch_s=0.0)
    delays_los, coeffs_los = tbl_los.link_taps("ue_0", "leo_sat")
    assert delays_los.size == 1
    assert math.isclose(abs(coeffs_los[0]), expected_amp, rel_tol=1e-4)

    # Compose with local AnalyticalChannelProvider containing a ground reflection
    local = AnalyticalChannelProvider(reflectors=(PlanarReflector(axis=2, coordinate_m=0.0, reflection_coeff=-0.6 + 0.0j),))
    ntn_composed = OrbitalNTNChannelProvider(link, local_provider=local, reference_empty_scene=empty_ref)
    tbl_comp = ntn_composed.solve(scene, [tx], [rx], carrier_hz=fc, epoch_s=0.0)
    delays_c, coeffs_c = tbl_comp.link_taps("ue_0", "leo_sat")
    assert delays_c.size == 2
    # Crucial: primary orbital ray must carry single orbital FSPL (never squared with local FSPL!)
    assert math.isclose(abs(coeffs_c[0]), expected_amp, rel_tol=1e-4)
    assert abs(coeffs_c[1]) < abs(coeffs_c[0])
    assert delays_c[1] > delays_c[0]
    assert abs(link.doppler_hz(fc)) > 20_000.0


def test_orbital_ntn_sionna_rt_live_excess_paths(tmp_path) -> None:
    pytest.importorskip("sionna.rt")
    from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider

    fc = 2_000_000_000.0
    link = OrbitalLinkSpec(altitude_m=550_000.0, elevation_deg=45.0, orbital_speed_mps=7_585.0, approach=True)
    d_orb = link.slant_range_m(0.0)
    expected_amp = (299_792_458.0 / fc) / (4.0 * math.pi * d_orb)

    scene = build_street_scene(carrier_hz=fc)
    empty_ref = SceneManifest(scene_id="ntn_sionna_empty", origin_lla=scene.origin_lla, vertical_datum=scene.vertical_datum)
    tx = EndpointPose("leo_sat", (5.0, 0.0, 25.0))
    rx = EndpointPose("ue_0", (25.0, 0.0, 1.5))

    rt = SionnaRTChannelProvider(cache_dir=tmp_path / "rt_cache", max_depth=2, samples_per_src=100_000)
    ntn_rt = OrbitalNTNChannelProvider(link, local_provider=rt, reference_empty_scene=empty_ref)
    tbl = ntn_rt.solve(scene, [tx], [rx], carrier_hz=fc, epoch_s=0.0)
    delays, coeffs = tbl.link_taps("ue_0", "leo_sat")
    assert "sionna" in tbl.backend
    assert delays.size >= 1
    assert np.min(delays) >= (d_orb / 299_792_458.0) - 1e-6
    assert 0.25 * expected_amp <= float(np.max(np.abs(coeffs))) <= 2.5 * expected_amp


@pytest.mark.parametrize(("n_id_1", "n_id_2"), [(0, 0), (48, 1), (167, 2), (335, 2)])
def test_nr_ssb_streaming_parity_and_pci_detection(n_id_1: int, n_id_2: int) -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("cellular.nr.ssb")
    assert prof.family == "cellular"
    expected_pci = 3 * n_id_1 + n_id_2
    cfg = NRSSBConfig(
        n_id_1=n_id_1,
        n_id_2=n_id_2,
        ssb_period_s=0.005,
        center_freq_hz=NR_SSB_DEFAULT_CARRIER_HZ,
        amplitude=0.85,
        noise_std=0.01,
    )
    emitter = NRSSBEmitter("gnb_0", cfg)
    fs = emitter.native_sample_rate_hz
    duration_s = 0.006
    total_samples = round(duration_s * fs)
    sess_cfg = SessionConfig(
        session_id=f"nr_ssb_{expected_pci}",
        seed=515,
        duration_s=duration_s,
        emitters=(EmitterSpec("gnb_0", "cellular.nr.ssb", NR_SSB_DEFAULT_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("ue_0", NR_SSB_DEFAULT_CARRIER_HZ, fs),),
    )
    renderer = SessionRenderer(sess_cfg, {"gnb_0": emitter})
    one_shot = renderer.render_chunks("ue_0", total_samples, total_samples)[0]
    chunked = np.concatenate([b.post_rx_iq for b in renderer.render_chunks("ue_0", total_samples, 3_571)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5

    det = detect_nr_ssb_pci(one_shot.post_rx_iq, fs)
    assert det["n_id_2"] == n_id_2
    assert det["n_id_1"] == n_id_1
    assert det["pci"] == expected_pci
    assert det["sss_peak_to_median_db"] >= 12.0


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_iridium_docker_gr_iridium_extract(tmp_path: Path) -> None:
    """Verify IridiumRingAlertEmitter IQ is detected and DQPSK-extracted by gr-iridium inside Docker."""
    fs = 500_000.0
    duration_s = 1.4
    total_samples = round(duration_s * fs)
    payload = b"TORCHSIG_IRIDIUM_RA_FRAME_0123456789ABCD"
    cfg = IridiumRingAlertConfig(
        beam_id=17,
        payload=payload,
        burst_period_s=0.20,
        native_sample_rate_hz=fs,
        center_freq_hz=IRIDIUM_RA_CARRIER_HZ,
        carrier_offset_hz=0.0,
        amplitude=0.9,
        noise_std=0.005,
    )
    sess_cfg = SessionConfig(
        session_id="iridium_docker",
        seed=1514,
        duration_s=duration_s,
        emitters=(EmitterSpec("ir_dk", "satellite.iridium.ring_alert", IRIDIUM_RA_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx_0", IRIDIUM_RA_CARRIER_HZ, fs),),
    )
    iq = SessionRenderer(sess_cfg, {"ir_dk": IridiumRingAlertEmitter("ir_dk", cfg)}).render_chunks("rx_0", total_samples, total_samples)[0].post_rx_iq
    (tmp_path / "iridium.cf32").write_bytes(iq.tobytes())

    res = run_in_interop_container(
        ["iridium-extractor", "-o", "-f", "cf32_le", "-r", "500000", "-c", "1626270833", "/workspace/iridium.cf32"],
        workdir_mount=tmp_path,
    )
    assert res.returncode == 0, f"iridium-extractor failed: stdout={res.stdout}\nstderr={res.stderr}"
    raw_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("RAW:")]
    min_bursts = 2
    assert len(raw_lines) >= min_bursts, f"Too few RAW lines extracted: {res.stdout}\n{res.stderr}"
    bitstream = raw_lines[0].split()[-1]
    assert bitstream.startswith("001100000011000011110011")

    # Invert gr-iridium DQPSK bitstream (`imap=[0,1,3,2]` as in iridium-toolkit bitsparser.de_dqpsk)
    imap = (0, 1, 3, 2)
    syms = [imap[int(bitstream[idx]) * 2 + int(bitstream[idx + 1])] for idx in range(0, len(bitstream) - 1, 2)]
    for idx in range(1, len(syms)):
        syms[idx] = (syms[idx - 1] + syms[idx]) % 4
    assert syms[:12] == [0, 2, 2, 2, 2, 0, 0, 0, 2, 0, 0, 2]
    data_syms = syms[12:]
    raw_bytes = bytes(
        (data_syms[4 * i] << 6) | (data_syms[4 * i + 1] << 4) | (data_syms[4 * i + 2] << 2) | data_syms[4 * i + 3]
        for i in range(len(data_syms) // 4)
    )
    pay_len = raw_bytes[0]
    assert raw_bytes[1 : 1 + pay_len] == payload


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_nr_ssb_docker_py3gpp_verify(tmp_path: Path) -> None:
    """Verify NRSSBEmitter IQ matches 3GPP TS 38.211 PSS/SSS generated independently by py3gpp inside Docker."""
    n_id_1 = 167
    n_id_2 = 2
    cfg = NRSSBConfig(
        n_id_1=n_id_1,
        n_id_2=n_id_2,
        ssb_period_s=0.005,
        center_freq_hz=NR_SSB_DEFAULT_CARRIER_HZ,
        amplitude=0.9,
        noise_std=0.005,
    )
    emitter = NRSSBEmitter("gnb_dk", cfg)
    fs = emitter.native_sample_rate_hz
    total_samples = round(0.006 * fs)
    sess_cfg = SessionConfig(
        session_id="nr_docker",
        seed=1515,
        duration_s=0.006,
        emitters=(EmitterSpec("gnb_dk", "cellular.nr.ssb", NR_SSB_DEFAULT_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("ue_0", NR_SSB_DEFAULT_CARRIER_HZ, fs),),
    )
    iq = SessionRenderer(sess_cfg, {"gnb_dk": emitter}).render_chunks("ue_0", total_samples, total_samples)[0].post_rx_iq
    (tmp_path / "nr_ssb.cf32").write_bytes(iq.tobytes())

    verify_py = """
import json
import numpy as np
import py3gpp

iq = np.fromfile("/workspace/nr_ssb.cf32", dtype=np.complex64).astype(np.complex128)
n_fft = 256
cp_other = 18
sym_len = n_fft + cp_other
n_sym = 4
ssb_len = n_sym * sym_len
active = 240
first_sc = (n_fft - active) // 2
k_pss = first_sc + np.arange(56, 56 + 127)
k_sss = first_sc + np.arange(56, 56 + 127)

# Locate best PSS (n_id_2 in 0..2) across frame
ref_grid = np.zeros((3, n_fft), dtype=np.complex128)
for nid2 in range(3):
    ref_grid[nid2, k_pss] = py3gpp.nrPSS(nid2)
ref_t = np.fft.ifft(np.fft.ifftshift(ref_grid, axes=1), axis=1)
ref_sym = np.concatenate([ref_t[:, -cp_other:], ref_t], axis=1)

best_nid2 = -1
best_start = 0
best_score = -1.0
for s0 in range(0, max(1, iq.size - ssb_len), 16):
    seg = iq[s0 + cp_other : s0 + sym_len]
    for nid2 in range(3):
        score = float(np.abs(np.vdot(ref_t[nid2], seg)))
        if score > best_score:
            best_score = score
            best_nid2 = nid2
            best_start = s0

# Fine alignment around best_start
fine_start = best_start
best_fine = -1.0
for s0 in range(max(0, best_start - 16), min(iq.size - ssb_len, best_start + 17)):
    seg = iq[s0 + cp_other : s0 + sym_len]
    score = float(np.abs(np.vdot(ref_t[best_nid2], seg)))
    if score > best_fine:
        best_fine = score
        fine_start = s0

sym0 = np.fft.fftshift(np.fft.fft(iq[fine_start + cp_other : fine_start + sym_len]))
h_est = np.mean(sym0[k_pss] * np.conj(py3gpp.nrPSS(best_nid2)))
sym2_t = iq[fine_start + 2 * sym_len + cp_other : fine_start + 3 * sym_len]
sym2 = np.fft.fftshift(np.fft.fft(sym2_t)) * np.conj(h_est)
sss_rx = sym2[k_sss]

best_nid1 = -1
best_sss = -1.0
for nid1 in range(336):
    cand = py3gpp.nrSSS(3 * nid1 + best_nid2)
    sc = float(np.real(np.vdot(cand, sss_rx)))
    if sc > best_sss:
        best_sss = sc
        best_nid1 = nid1

print(json.dumps({"n_id_2": best_nid2, "n_id_1": best_nid1, "pci": 3 * best_nid1 + best_nid2}))
"""
    (tmp_path / "verify_nr.py").write_text(verify_py, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/verify_nr.py"], workdir_mount=tmp_path)
    assert res.returncode == 0, f"py3gpp verify failed: {res.stdout}\n{res.stderr}"
    parsed = json.loads(res.stdout.strip().splitlines()[-1])
    assert parsed["n_id_2"] == n_id_2
    assert parsed["n_id_1"] == n_id_1
    assert parsed["pci"] == 3 * n_id_1 + n_id_2
