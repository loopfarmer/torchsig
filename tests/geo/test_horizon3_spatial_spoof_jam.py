"""Horizon 3 TorchSIG tests: full-constellation spatial spoofer & coherent directional jammer."""

from __future__ import annotations

import math

import numpy as np

from torchsig.geo.gnss_constellation import (
    DualAntennaMastSpec,
    build_lower_gnss_full_constellation,
    simulate_dual_antenna_cal_capture,
)


def test_coherent_directional_jammer_rank1_spatial_cov() -> None:
    """A directional jammer injected at a single azimuth creates a dominant rank-1 2x2 covariance."""
    svs = build_lower_gnss_full_constellation(origin_lla=(35.0, -140.0, 1250.0), seed=42)
    mast = DualAntennaMastSpec("M0", (0.0, 0.0, 10.0), (0.8128, 0.0, 0.0), -12e-9, 0.7)
    cap = simulate_dual_antenna_cal_capture(
        (mast,),
        svs,
        snapshot_duration_s=0.0005,
        cal_jammer_band_hz=(1_171_000_000.0, 1_182_000_000.0),
        cal_jammer_j_over_n0_db=28.0,
        cal_jammer_az_deg=135.0,
        cal_jammer_elev_deg=3.0,
        seed=404,
    )
    x = np.vstack([cap.site_iq_ch0["M0"].astype(np.complex128), cap.site_iq_ch1["M0"].astype(np.complex128)])
    cov = (x @ x.conj().T) / float(x.shape[1])
    ev = np.sort(np.real(np.linalg.eigvalsh(cov)))
    # Dominant eigenvalue should carry > 10x more power than the noise/orthogonal subspace
    assert ev[1] > 10.0 * ev[0]
    assert np.isfinite(ev).all()


def test_full_constellation_spatial_spoofer_capture() -> None:
    """Full-constellation ground spoofer produces clean finite dual-channel capture at 32-in spacing."""
    svs = build_lower_gnss_full_constellation(origin_lla=(35.0, -140.0, 1250.0), seed=42)
    mast = DualAntennaMastSpec("M0", (0.0, 0.0, 10.0), (0.8128 * math.sin(0.5), 0.8128 * math.cos(0.5), 0.01), 15e-9, -0.9)
    cap = simulate_dual_antenna_cal_capture(
        (mast,),
        svs,
        snapshot_duration_s=0.0005,
        spoof_all_svs_az_deg=210.0,
        spoof_all_svs_elev_deg=4.0,
        spoof_all_svs_bias_m=45.0,
        seed=505,
    )
    assert cap.site_iq_ch0["M0"].shape == cap.site_iq_ch1["M0"].shape
    assert np.all(np.isfinite(cap.site_iq_ch0["M0"]))
    assert np.all(np.isfinite(cap.site_iq_ch1["M0"]))
