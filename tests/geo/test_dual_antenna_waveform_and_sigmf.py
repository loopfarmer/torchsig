"""Tests for upgraded dual-antenna TargetEmitterSpec waveforms, RT multipath, impairments, and SigMF export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from torchsig.geo.channels.scenes import build_synthetic_urban_scene
from torchsig.geo.gnss_constellation import (
    ADSBAircraftSpec,
    DualAntennaMastSpec,
    _eval_lna_phase_dispersion_rad,
    build_lower_gnss_full_constellation,
    simulate_dual_antenna_cal_capture,
    simulate_dual_antenna_search_capture,
)
from torchsig.geo.multisite_scenario import TargetEmitterSpec
from torchsig.geo.sigmf_export import (
    export_dual_antenna_tdm_scenario_sigmf,
    load_sigmf_with_meta,
    write_sigmf_pair,
)


def _two_masts() -> tuple[DualAntennaMastSpec, ...]:
    return (
        DualAntennaMastSpec(
            "M0",
            (0.0, 0.0, 10.0),
            (0.50, 0.12, 0.0),
            cable_delay_diff_s=14.2e-9,
            analog_phase_diff_rad=0.9,
            lna_phase_slope_rad_per_ghz=0.35,
            lna_phase_quad_rad_per_ghz2=2.0,
            lna_phase_ripple_rad=0.06,
            ch1_gain_mismatch_db=1.2,
        ),
        DualAntennaMastSpec(
            "M1",
            (4000.0, 1200.0, 10.0),
            (-0.32, 0.45, 0.02),
            cable_delay_diff_s=-19.5e-9,
            analog_phase_diff_rad=-1.4,
            lna_phase_slope_rad_per_ghz=-0.25,
        ),
    )


def test_lna_nonlinear_dispersion_helper() -> None:
    ms = DualAntennaMastSpec(
        "M",
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        lna_phase_slope_rad_per_ghz=0.4,
        lna_phase_quad_rad_per_ghz2=2.5,
        lna_phase_ripple_rad=0.08,
        lna_phase_ripple_period_mhz=45.0,
    )
    assert abs(_eval_lna_phase_dispersion_rad(ms, 1_188_000_000.0)) < 1e-12
    val_915 = _eval_lna_phase_dispersion_rad(ms, 915_000_000.0)
    df_ghz = (915e6 - 1188e6) / 1e9
    expected = 0.4 * df_ghz + 2.5 * df_ghz**2 + 0.08 * math.sin(2.0 * math.pi * (915e6 - 1188e6) / 45e6)
    assert math.isclose(val_915, expected, abs_tol=1e-9)


def test_dual_antenna_search_target_emitter_waveforms_and_phase() -> None:
    masts = _two_masts()
    emitters = (
        TargetEmitterSpec(
            "dr_ofdm",
            "drone_ocusync_ofdm",
            (1800.0, 2600.0, 120.0),
            velocity_enu_mps=(20.0, -10.0, 0.0),
            center_freq_hz=915e6,
            bandwidth_hz=2_000_000.0,
            waveform_params={"ref_snr_db_at_1km": 48.0},
        ),
    )
    cap = simulate_dual_antenna_search_capture(
        masts,
        emitters,
        fc_search_hz=915e6,
        sample_rate_hz=8_000_000.0,
        snapshot_duration_s=0.0005,
        epoch_time_s=0.0,
        holdover_dt_s=0.0,
        seed=71,
    )
    assert len(cap.emitter_truth) == 1
    tr = cap.emitter_truth[0]
    assert tr["kind"] == "drone_ocusync_ofdm"
    for ms in masts:
        sid = ms.site_id
        ps = tr["per_site"][sid]
        assert ps["is_los"] is True
        assert abs(ps["true_fdoa_doppler_hz"]) > 1.0
        # Verify cross-channel phase matches analog + dispersion - 2*pi*f*dt + geom_phase
        z0 = cap.site_iq_ch0[sid].astype(np.complex128)
        z1 = cap.site_iq_ch1[sid].astype(np.complex128)
        # Align envelope by cable_delay_diff_s
        freqs = np.fft.fftfreq(z1.size, d=1.0 / cap.sample_rate_hz)
        z1_al = np.fft.ifft(np.fft.fft(z1) * np.exp(1j * 2.0 * math.pi * freqs * ms.cable_delay_diff_s))
        cx = complex(np.sum(z1_al * np.conj(z0)))
        meas_ph = math.atan2(cx.imag, cx.real)
        exp_ph = (
            ms.analog_phase_diff_rad
            + _eval_lna_phase_dispersion_rad(ms, 915e6)
            - 2.0 * math.pi * 915e6 * ms.cable_delay_diff_s
            + ps["true_geom_phase_rad"]
        )
        err = abs((meas_ph - exp_ph + math.pi) % (2.0 * math.pi) - math.pi)
        assert err < 0.12, f"{sid} phase error {err:.3f} rad too large"
        # Verify gain mismatch on M0
        if ms.ch1_gain_mismatch_db > 0.5:
            ratio_db = 20.0 * math.log10(float(np.std(z1)) / max(float(np.std(z0)), 1e-12))
            assert abs(ratio_db - ms.ch1_gain_mismatch_db) < 0.5


def test_dual_antenna_search_lora_and_urban_multipath() -> None:
    cp_layout = build_synthetic_urban_scene(carrier_hz=915e6, district_type="mixed_campus", layout_mode="4_roof_urban", seed=2026)
    cp_masts = tuple(
        DualAntennaMastSpec(rx.entity_id, tuple(float(v) for v in rx.position_enu_m), (0.45, 0.0, 0.0))
        for rx in cp_layout.rx_poses
    )
    em_lora = (
        TargetEmitterSpec(
            "cp_lora",
            "drone_elrs_lora_css",
            tuple(float(v) for v in cp_layout.suggested_target_enu_m),
            center_freq_hz=915e6,
            bandwidth_hz=500_000.0,
            tx_power_dbm=25.0,
            waveform_params={"sf": 7},
        ),
    )
    cap = simulate_dual_antenna_search_capture(
        cp_masts,
        em_lora,
        fc_search_hz=915e6,
        sample_rate_hz=8_000_000.0,
        snapshot_duration_s=0.0005,
        scene=cp_layout.scene,
        seed=88,
    )
    tr = cap.emitter_truth[0]
    assert max(v["n_paths"] for v in tr["per_site"].values()) >= 1
    assert any(np.isfinite(v["true_rx_power_dbm"]) for v in tr["per_site"].values())


def test_cal_capture_tower_multipath_jammer_and_spoof() -> None:
    svs = build_lower_gnss_full_constellation(origin_lla=(35.0, -140.0, 1250.0), seed=42)
    masts = (
        DualAntennaMastSpec(
            "M0",
            (0.0, 0.0, 1260.0),
            (0.52, -0.10, 0.01),
            cable_delay_diff_s=15e-9,
            tower_multipath_rel_db=-14.0,
            lna_phase_quad_rad_per_ghz2=2.5,
        ),
    )
    adsb = (ADSBAircraftSpec(icao=0xAB1122, pos_enu_m=(45_000.0, 10_000.0, 3_800.0), t_emit_s=0.00015, ref_snr_db_at_50km=24.0),)
    spoof_sv = next(s.sv_id for s in svs if s.constellation == "GPS")
    clean = simulate_dual_antenna_cal_capture(masts, svs, adsb_aircraft=adsb, snapshot_duration_s=0.001, seed=91)
    imp = simulate_dual_antenna_cal_capture(
        masts,
        svs,
        adsb_aircraft=adsb,
        snapshot_duration_s=0.001,
        cal_jammer_band_hz=(1_166_000_000.0, 1_186_000_000.0),
        cal_jammer_j_over_n0_db=28.0,
        spoof_sv_id=spoof_sv,
        spoof_bias_m=120.0,
        seed=91,
    )
    # Jammed capture must have noticeably higher RMS than clean capture
    assert float(np.std(imp.site_iq_ch0["M0"])) > 1.2 * float(np.std(clean.site_iq_ch0["M0"]))


def test_sigmf_export_and_roundtrip_fidelity(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    iq = (0.3 * np.exp(1j * np.linspace(0, 40.0, 2048)) + 0.01 * (rng.standard_normal(2048) + 1j * rng.standard_normal(2048))).astype(np.complex64)
    _dp, mp = write_sigmf_pair(tmp_path, "test_pair", iq, 10e6, 915e6, datatype="ci16_le", extra_global={"deciderflow:site_id": "rural_site_1"})
    iq_back, meta = load_sigmf_with_meta(mp)
    err_p = float(np.mean(np.abs(iq - iq_back) ** 2))
    sig_p = float(np.mean(np.abs(iq) ** 2))
    sqnr_db = 10.0 * math.log10(sig_p / max(err_p, 1e-18))
    assert sqnr_db > 70.0
    assert meta["global"]["deciderflow:site_id"] == "rural_site_1"

    svs = build_lower_gnss_full_constellation(origin_lla=(35.0, -140.0, 1250.0), seed=42)
    masts = _two_masts()
    cal = simulate_dual_antenna_cal_capture(masts, svs, snapshot_duration_s=0.0005, seed=10)
    srch = simulate_dual_antenna_search_capture(
        masts,
        (TargetEmitterSpec("t0", "sc_qpsk", (2000.0, 2000.0, 20.0), center_freq_hz=915e6, bandwidth_hz=1e6, waveform_params={"ref_snr_db_at_1km": 40.0}),),
        sample_rate_hz=4e6,
        snapshot_duration_s=0.0004,
        seed=11,
    )
    manifest_p = export_dual_antenna_tdm_scenario_sigmf(tmp_path / "suite", "mini_demo", [cal], [srch], datatype="ci16_le")
    assert manifest_p.is_file()
    assert (manifest_p.parent / "c00_search_M0_ch0.sigmf-data").is_file()
