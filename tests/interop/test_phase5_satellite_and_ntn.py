"""Phase 5 PR 13-15 tests: Iridium Ring Alert coexistence, OrbitalNTNChannelProvider, Sionna excess paths, and 5G NR SSB."""

from __future__ import annotations

import math

import numpy as np
import pytest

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
