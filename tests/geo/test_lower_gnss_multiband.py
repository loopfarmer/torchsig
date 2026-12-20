"""Tests for expanded lower-RNSS multi-band GNSS simulator (B2/B3/E5/E6/G3/G2/L5/L5S/L2C/L6)."""

from __future__ import annotations

import math

import numpy as np

from torchsig.geo.channels.base import EndpointPose
from torchsig.geo.gnss_constellation import (
    GNSS_BAND_CARRIERS_HZ,
    LOWER_GNSS_SIGNAL_SPECS,
    N310_LOWER_GNSS_CAPTURE_MODES,
    _tropo_iono_delay_s,
    build_lower_gnss_full_constellation,
    generate_gnss_b2_aceboc_waveform,
    generate_gnss_b3i_waveform,
    generate_gnss_e6_waveform,
    generate_gnss_g2_waveform,
    generate_gnss_g3_waveform,
    generate_gnss_l2c_waveform,
    generate_gnss_l6_waveform,
    resolve_gnss_signal_carrier_hz,
    simulate_lower_gnss_multiband_capture,
)


def test_lower_gnss_signal_specs_and_waveforms() -> None:
    expected = {
        "l5_e5a", "l5s", "b2a", "e5_altboc", "b2_aceboc", "g3",
        "e5b", "b2b", "b2i", "l2c", "g2", "g2_cdma", "b3i", "e6", "l6",
    }
    assert expected.issubset(LOWER_GNSS_SIGNAL_SPECS.keys())
    assert expected.issubset(GNSS_BAND_CARRIERS_HZ.keys())
    assert set(N310_LOWER_GNSS_CAPTURE_MODES.keys()) == {"dual_dwell_1ch", "core_100mhz_1ch", "wideband_dual_lo_or_x410"}

    # GLONASS G2 FDMA channel spacing
    assert resolve_gnss_signal_carrier_hz("g2", fdma_channel_k=0) == 1_246_000_000.0
    assert resolve_gnss_signal_carrier_hz("g2", fdma_channel_k=-4) == 1_246_000_000.0 - 4 * 437_500.0
    assert resolve_gnss_signal_carrier_hz("b3") == 1_268_520_000.0
    assert resolve_gnss_signal_carrier_hz("l2") == 1_227_600_000.0

    # All new waveform generators produce finite, unit-ish constant-envelope complex signals
    w_ace, rc_ace, fs_ace = generate_gnss_b2_aceboc_waveform(4096, 61.44e6, prn_id=19)
    assert w_ace.shape == (4096,) and rc_ace == 10.23e6 and abs(fs_ace - 15.345e6) < 1.0
    assert np.allclose(np.abs(w_ace), 1.0, atol=1e-5)

    for w, _rc in (
        generate_gnss_b3i_waveform(4096, 30.72e6, prn_id=19),
        generate_gnss_e6_waveform(4096, 20.48e6, prn_id=1),
        generate_gnss_g3_waveform(4096, 30.72e6, prn_id=1),
        generate_gnss_l2c_waveform(4096, 4.092e6, prn_id=1),
        generate_gnss_l6_waveform(4096, 20.48e6, prn_id=1),
    ):
        assert w.shape == (4096,) and np.all(np.isfinite(w))
        assert 0.85 <= float(np.sqrt(np.mean(np.abs(w) ** 2))) <= 1.15

    w_g2, rc_g2, fc_g2 = generate_gnss_g2_waveform(2048, 2.048e6, fdma_channel_k=3, cdma=False)
    assert w_g2.shape == (2048,) and rc_g2 == 0.511e6 and fc_g2 == 1_246_000_000.0 + 3 * 437_500.0


def test_five_constellation_sky_and_dispersive_iono() -> None:
    svs = build_lower_gnss_full_constellation(seed=7)
    assert len(svs) == 26
    consts = {s.constellation for s in svs}
    assert consts == {"GPS", "GAL", "BDS", "GLO", "QZS"}
    glo_k = [s.fdma_channel_k for s in svs if s.constellation == "GLO"]
    assert len(set(glo_k)) == len(glo_k)

    rx = np.array([0.0, 0.0, 35.0], dtype=np.float64)
    d_l5 = _tropo_iono_delay_s(rx, 35.0, 0.0, carrier_hz=1_176_450_000.0, iono_z_l5_m=12.0)
    d_e6 = _tropo_iono_delay_s(rx, 35.0, 0.0, carrier_hz=1_278_750_000.0, iono_z_l5_m=12.0)
    d_0 = _tropo_iono_delay_s(rx, 35.0, 0.0, carrier_hz=1_176_450_000.0, iono_z_l5_m=0.0)
    ratio = (d_l5 - d_0) / (d_e6 - d_0)
    expected_ratio = (1_278_750_000.0 / 1_176_450_000.0) ** 2
    assert math.isclose(ratio, expected_ratio, rel_tol=1e-4)


def test_multiband_capture_modes_jammer_and_dme() -> None:
    svs = build_lower_gnss_full_constellation(seed=11)
    rxs = (EndpointPose("rx0", (0.0, 0.0, 50.0)), EndpointPose("rx1", (1200.0, 350.0, 62.0)))

    # Dual-dwell (1x N310 port) produces 2 sequential dwells covering all 12 signals
    cap_dd = simulate_lower_gnss_multiband_capture(
        rxs, svs, capture_mode="dual_dwell", snapshot_duration_s=0.001, seed=3,
    )
    assert len(cap_dd.epochs) == 1 and len(cap_dd.epochs[0]) == 2
    da, db = cap_dd.epochs[0]
    assert set(da.active_signals) | set(db.active_signals) == {
        "l5_e5a", "l5s", "e5_altboc", "b2_aceboc", "g3", "b2i", "l2c", "g2", "g2_cdma", "b3i", "e6", "l6"
    }
    assert db.epoch_time_s > da.epoch_time_s

    # Core 100 MHz single-channel mode (no LO hop): barrage jammer PSD test
    cap_j = simulate_lower_gnss_multiband_capture(
        rxs[:1], svs, capture_mode="core_100mhz", snapshot_duration_s=0.001,
        jammer_band_hz=(1_164_000_000.0, 1_215_000_000.0), jammer_j_over_n0_db=30.0,
        inject_dme_pulses=False, seed=5,
    )
    sl = cap_j.epochs[0][0]
    iq = sl.site_iq["rx0"].astype(np.complex128)
    psd = np.abs(np.fft.fft(iq)) ** 2
    frf = sl.fc_lo_hz + np.fft.fftfreq(iq.size, d=1.0 / sl.sample_rate_hz)
    p_jam = float(np.median(psd[(frf >= 1_172e6) & (frf <= 1_208e6)]))
    p_clr = float(np.median(psd[(frf >= 1_225e6) & (frf <= 1_255e6)]))
    assert p_jam > 100.0 * p_clr

    # DME/TACAN pulse pairs spike sharply above thermal floor
    cap_d = simulate_lower_gnss_multiband_capture(
        rxs[:1], svs, capture_mode="core_100mhz", snapshot_duration_s=0.001,
        inject_dme_pulses=True, dme_peak_snr_db=26.0, seed=6,
    )
    iq_d = cap_d.epochs[0][0].site_iq["rx0"].astype(np.complex128)
    assert float(np.max(np.abs(iq_d))) > 10.0 * float(np.median(np.abs(iq_d)))


def test_n321_200mhz_profiles_and_capture_modes() -> None:
    from torchsig.geo.gnss_constellation import (
        N321_LOWER_GNSS_CAPTURE_MODES,
        N321_SAMPLE_RATE_PROFILES,
    )

    assert set(N321_LOWER_GNSS_CAPTURE_MODES.keys()) == {
        "n321_200mhz_single_ch_full",
        "n321_245p76_gnss_plus_adsb",
        "n321_plus_n320_star_array",
    }
    assert len(N321_SAMPLE_RATE_PROFILES) == 4
    svs = build_lower_gnss_full_constellation(seed=42)
    rxs = (EndpointPose("rx0", (0.0, 0.0, 50.0)),)
    for mode, fs_exp, fc_exp in (
        ("n321_200mhz_200", 200_000_000.0, 1_232_000_000.0),
        ("n321_200mhz_245p76", 245_760_000.0, 1_232_000_000.0),
        ("n321_200mhz_250", 250_000_000.0, 1_232_000_000.0),
        ("n321_gnss_adsb_245p76", 245_760_000.0, 1_188_000_000.0),
    ):
        cap = simulate_lower_gnss_multiband_capture(
            rxs, svs, capture_mode=mode, snapshot_duration_s=0.0005, seed=9,
        )
        assert len(cap.epochs) == 1 and len(cap.epochs[0]) == 1
        sl = cap.epochs[0][0]
        assert sl.sample_rate_hz == fs_exp and sl.fc_lo_hz == fc_exp
        assert len(sl.active_signals) == 12
        for sig_b in sl.active_signals:
            f_sig = resolve_gnss_signal_carrier_hz(sig_b)
            assert abs(f_sig - fc_exp) <= 0.42 * fs_exp, f"{mode} {sig_b} out of ±0.42*fs"


def test_multisite_lband_interferer_propagation() -> None:
    from torchsig.geo.gnss_constellation import C_LIGHT_MPS, LBandInterfererSpec

    svs = build_lower_gnss_full_constellation(seed=42)
    rxs = (
        EndpointPose("rx0", (0.0, 0.0, 50.0)),
        EndpointPose("rx1", (1200.0, 0.0, 50.0)),
    )
    emitters = (
        LBandInterfererSpec(
            emitter_id="radar_lfm",
            kind="radar_lfm_chirp",
            pos_enu_m=(300.0, 0.0, 50.0),
            fc_hz=1_262_000_000.0,
            bw_hz=4_000_000.0,
            ref_snr_db_at_1km=26.0,
            pulse_width_s=16e-6,
            pri_s=400e-6,
            t_emit_s=0.0002,
        ),
        LBandInterfererSpec(
            emitter_id="dme_x",
            kind="dme_tacan_x",
            pos_enu_m=(400.0, 100.0, 50.0),
            fc_hz=1_192_000_000.0,
            bw_hz=1_200_000.0,
            ref_snr_db_at_1km=25.0,
            pri_s=400e-6,
            t_emit_s=0.00018,
        ),
        LBandInterfererSpec(
            emitter_id="barrage_l5",
            kind="jammer_barrage",
            pos_enu_m=(300.0, 0.0, 50.0),
            fc_hz=1_177_000_000.0,
            bw_hz=16_000_000.0,
            ref_snr_db_at_1km=26.0,
        ),
    )
    cap = simulate_lower_gnss_multiband_capture(
        rxs, svs, capture_mode="n321_200mhz_245p76", snapshot_duration_s=0.001,
        lband_emitters=emitters, seed=19,
    )
    assert len(cap.lband_emitter_truth) == 3
    by_id = {t["emitter_id"]: t for t in cap.lband_emitter_truth}
    # Verify exact geometric TDOA & inverse-square SNR law (rx0=300 m vs rx1=900 m => +9.54 dB closer)
    r_tr = by_id["radar_lfm"]["per_site"]
    expected_dt = (900.0 - 300.0) / C_LIGHT_MPS
    assert math.isclose(r_tr["rx1"]["true_toa_s"] - r_tr["rx0"]["true_toa_s"], expected_dt, rel_tol=1e-6)
    assert math.isclose(r_tr["rx0"]["true_snr_db"] - r_tr["rx1"]["true_snr_db"], 20.0 * math.log10(3.0), abs_tol=1e-3)

    # Verify coherent cross-site barrage jammer correlation peak matches true geometric delay
    sl = cap.epochs[0][0]
    fs = sl.sample_rate_hz
    f_lo = sl.fc_lo_hz
    t_ax = np.arange(sl.site_iq["rx0"].size, dtype=np.float64) / fs
    j0 = sl.site_iq["rx0"].astype(np.complex128) * np.exp(-1j * 2.0 * math.pi * (1_177e6 - f_lo) * t_ax)
    j1 = sl.site_iq["rx1"].astype(np.complex128) * np.exp(-1j * 2.0 * math.pi * (1_177e6 - f_lo) * t_ax)
    # Decimate lightly by FFT cross-correlation over full band after crude bandpass around DC
    fj0 = np.fft.fft(j0)
    fj1 = np.fft.fft(j1)
    fr = np.fft.fftfreq(j0.size, d=1.0 / fs)
    bm = np.abs(fr) <= 9.0e6
    fj0[~bm] = 0.0
    fj1[~bm] = 0.0
    cc = np.abs(np.fft.ifft(fj1 * np.conj(fj0)))
    pk = int(np.argmax(cc))
    lag_s = (pk - j0.size if pk >= j0.size // 2 else pk) / fs
    assert abs(lag_s - expected_dt) <= 2.5e-8  # within ~7.5 m at raw integer sample!


def test_dual_antenna_shared_lo_cal_and_search_physics() -> None:
    from torchsig.geo.gnss_constellation import (
        ADSBAircraftSpec,
        C_LIGHT_MPS,
        DualAntennaMastSpec,
        LBandInterfererSpec,
        simulate_dual_antenna_cal_capture,
        simulate_dual_antenna_search_capture,
    )

    svs = build_lower_gnss_full_constellation(seed=42)
    masts = (
        DualAntennaMastSpec(
            "m0", (0.0, 0.0, 1250.0), (0.60, 0.0, 0.0),
            cable_delay_diff_s=12.5e-9, analog_phase_diff_rad=0.75,
        ),
    )
    ac = (ADSBAircraftSpec(icao=0xABCDEF, pos_enu_m=(35_000.0, 5_000.0, 3_500.0), t_emit_s=0.0002),)
    cal = simulate_dual_antenna_cal_capture(masts, svs, adsb_aircraft=ac, snapshot_duration_s=0.001, seed=21)
    assert cal.site_iq_ch0["m0"].shape == cal.site_iq_ch1["m0"].shape
    assert np.all(np.isfinite(cal.site_iq_ch0["m0"])) and np.all(np.isfinite(cal.site_iq_ch1["m0"]))

    # Verify exact shared-LO geometric phase formula on an Eastward CW emitter (u . b = +0.60 m)
    em = (LBandInterfererSpec("cw_e", "jammer_cw", (40_000.0, 0.0, 1250.0), fc_hz=915e6, bw_hz=20e3, ref_snr_db_at_1km=45.0),)
    srch = simulate_dual_antenna_search_capture(masts, em, fc_search_hz=915e6, sample_rate_hz=10e6, snapshot_duration_s=0.0005, seed=22)
    x0 = srch.site_iq_ch0["m0"].astype(np.complex128)
    x1 = srch.site_iq_ch1["m0"].astype(np.complex128)
    # Remove cable delay from x1 envelope (here CW so exact phase shift is -2*pi*fc*dtau_c)
    dphi_meas = float(np.angle(np.sum(x1 * np.conj(x0))))
    dphi_exp = 0.75 - 2.0 * math.pi * 915e6 * 12.5e-9 + (2.0 * math.pi * 915e6 / C_LIGHT_MPS) * 0.60
    err = ((dphi_meas - dphi_exp + math.pi) % (2.0 * math.pi)) - math.pi
    assert abs(err) < 0.05
