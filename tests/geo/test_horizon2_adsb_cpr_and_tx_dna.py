"""Tests for Horizon 2 TorchSIG upgrades: DO-260B CPR ADS-B & per-TX RF-DNA impairments."""

from __future__ import annotations

import math

import numpy as np

from torchsig.geo.gnss_constellation import (
    ADSBAircraftSpec,
    DualAntennaMastSpec,
    build_lower_gnss_full_constellation,
    simulate_dual_antenna_cal_capture,
    simulate_dual_antenna_search_capture,
)
from torchsig.geo.multisite_scenario import (
    TargetEmitterSpec,
    apply_tx_hw_impairments,
    encode_adsb_cpr_me_bits,
    generate_adsb_1090es_packet,
    modes_crc24,
)


def test_adsb_cpr_me_encoding_and_crc24() -> None:
    me = encode_adsb_cpr_me_bits(35.125, -139.875, 4200.0, cpr_odd=0, tc=11)
    assert len(me) == 56
    # TC == 11 (0b01011)
    assert int("".join(str(b) for b in me[:5]), 2) == 11
    # Q-bit == 1 at alt field bit 7 (me[15])
    assert me[15] == 1
    # F (cpr_odd) == 0 at me[21]
    assert me[21] == 0

    pkt, bits112 = generate_adsb_1090es_packet(
        20_000_000.0, icao=0xA10001, df=17, tc=11, lat_deg=35.125, lon_deg=-139.875, alt_m=4200.0, cpr_odd=1,
    )
    assert pkt.size == 2400
    assert bits112.size == 112
    assert bits112[32 + 21] == 1
    assert np.array_equal(modes_crc24(bits112[:88]), bits112[88:])


def test_cal_capture_with_origin_lla_cpr_backward_compat() -> None:
    origin = (35.0, -140.0, 1250.0)
    svs = build_lower_gnss_full_constellation(origin_lla=origin, seed=42)
    mast = DualAntennaMastSpec("M0", (0.0, 0.0, 10.0), (0.5, 0.0, 0.0), -10e-9, 0.5)
    adsb = (ADSBAircraftSpec(0xA10001, (20_000.0, 15_000.0, 4_200.0), t_emit_s=0.0002, ref_snr_db_at_50km=26.0),)
    cap_rand = simulate_dual_antenna_cal_capture((mast,), svs, adsb_aircraft=adsb, snapshot_duration_s=0.001, seed=7)
    cap_cpr = simulate_dual_antenna_cal_capture(
        (mast,), svs, adsb_aircraft=adsb, snapshot_duration_s=0.001, origin_lla=origin, seed=7,
    )
    assert cap_rand.site_iq_ch0["M0"].shape == cap_cpr.site_iq_ch0["M0"].shape
    assert not np.allclose(cap_rand.site_iq_ch0["M0"], cap_cpr.site_iq_ch0["M0"])


def test_tx_hw_impairments_deterministic_and_unit_rms() -> None:
    rng1 = np.random.default_rng(99)
    rng2 = np.random.default_rng(99)
    t = np.arange(1024, dtype=np.float64) / 2e6
    z0 = np.exp(1j * 2.0 * math.pi * 50e3 * t)
    hw = {"iq_gain_imb": 0.04, "iq_quad_rad": 0.07, "pa_sat_gain": 1.4, "ampm_rad": 0.3, "pn_std_rad": 0.01, "ramp_rise": 32, "ramp_fall": 80, "filt_skew": 0.25}
    z1 = apply_tx_hw_impairments(z0, hw, rng1)
    z2 = apply_tx_hw_impairments(z0, hw, rng2)
    assert np.allclose(z1, z2)
    assert abs(float(np.sqrt(np.mean(np.abs(z1) ** 2))) - 1.0) < 1e-6
    assert not np.allclose(z0, z1)

    mast = DualAntennaMastSpec("M0", (0.0, 0.0, 10.0), (0.5, 0.0, 0.0), -10e-9, 0.5)
    em_clean = TargetEmitterSpec("tx_c", "sc_qpsk", (2000.0, 2000.0, 10.0), center_freq_hz=915e6, bandwidth_hz=1e6)
    em_hw = TargetEmitterSpec(
        "tx_h", "sc_qpsk", (2000.0, 2000.0, 10.0), center_freq_hz=915e6, bandwidth_hz=1e6,
        tx_hw_impairments=hw,
    )
    c1 = simulate_dual_antenna_search_capture((mast,), (em_clean,), fc_search_hz=915e6, sample_rate_hz=4e6, snapshot_duration_s=0.0005, seed=11)
    c2 = simulate_dual_antenna_search_capture((mast,), (em_hw,), fc_search_hz=915e6, sample_rate_hz=4e6, snapshot_duration_s=0.0005, seed=11)
    assert c1.site_iq_ch0["M0"].shape == c2.site_iq_ch0["M0"].shape
    assert not np.allclose(c1.site_iq_ch0["M0"], c2.site_iq_ch0["M0"])
