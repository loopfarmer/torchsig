"""Tests for TorchSIG LEO-NTN Hamming-(7,4) FEC profile and vectorized urban RT."""

from __future__ import annotations

import numpy as np

from torchsig.geo.channels.base import EndpointPose
from torchsig.geo.channels.geometric_rt import GeometricRTChannelProvider
from torchsig.geo.channels.scenes import build_cluttered_urban_scene
from torchsig.protocols.spectrum_suite import (
    SPECTRUM_PROTOCOL_SPECS,
    apply_band_channel,
    generate_protocol_burst,
    verify_protocol_burst,
    verify_protocol_fec,
)


def test_leo_ntn_ku_ofdm_sync_and_fec_recovery() -> None:
    assert "satcom.leo_ntn.ku_ofdm" in SPECTRUM_PROTOCOL_SPECS
    burst = generate_protocol_burst("satcom.leo_ntn.ku_ofdm", seed=2026)
    sync_res = verify_protocol_burst(burst.iq, burst, min_peak_db=11.0, max_toa_err_samples=2.0)
    assert sync_res.passed

    rx_noisy = apply_band_channel(burst, snr_db=6.0, seed=77)
    fec_res = verify_protocol_fec(rx_noisy, burst, max_post_fec_ber=0.02)
    assert fec_res["has_fec"] is True
    assert fec_res["fec_gain_ok"] is True
    assert fec_res["post_fec_ber"] < fec_res["pre_fec_ber"]
    assert fec_res["codeword_pass_rate"] >= 0.95


def test_vectorized_60_building_urban_rt() -> None:
    lay = build_cluttered_urban_scene(2.4e9, num_buildings=60, include_foliage=True, include_moving_vehicles=True, seed=99)
    rt = GeometricRTChannelProvider(max_depth=1, include_transmission=True, max_paths_per_link=20)
    tx = [EndpointPose("tx", tuple(lay.suggested_target_enu_m))]
    rx = list(lay.rx_poses)
    pt, det = rt.solve_with_details(lay.scene, tx, rx, carrier_hz=2.4e9)
    assert pt.delay_s.shape[0] == len(rx)
    assert sum(len(v) for v in det.values()) >= len(rx)
