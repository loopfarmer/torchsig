"""The region simulator sends the codes real satellites send, checked against the message-carrying sources.

Both take their primary codes from ``ranging_codes``, so this checks timing, phases, secondary codes and multiplexing. The primary
codes themselves are checked against published chips in ``tests/protocols/test_gnss_sources_codes.py``.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from torchsig.geo import gnss_constellation as sim
from torchsig.geo.channels.base import EndpointPose
from torchsig.protocols.gnss import ranging_codes
from torchsig.protocols.gnss.l1_constellation import gnss_signal_source

# (simulator band, reference source, PRN, samples/s)
CASES = [
    ("l5_e5a", "GPS_L5", 7, 40.92e6),
    ("e5b", "GAL_E5B", 11, 40.92e6),
    ("b2a", "BDS_B2A", 27, 40.92e6),
    ("l2c", "GPS_L2C", 20, 4.092e6),
]


@pytest.mark.parametrize(("band", "signal", "prn", "fs"), CASES)
def test_waveform_matches_the_reference_source(band: str, signal: str, prn: int, fs: float) -> None:
    """Each ms is either the reference (data symbol +1) or has only the data component inverted, for 100 ms."""
    n_ms, k = 100, int(fs / 1000)
    t0 = 14 if signal.startswith("BDS") else 0  # BeiDou time is GPS time minus 14 s
    ref = gnss_signal_source(signal, prn, sample_rate_hz=fs, gps_seconds=t0, seed=5).read(0, n_ms * k)
    wav = sim._eval_gnss_signal_at_times(band, (np.arange(n_ms * k) + 1e-3) / fs, prn_id=prn)
    rho = [np.vdot(r, w) / (np.linalg.norm(r) * np.linalg.norm(w)) for r, w in zip(ref.reshape(n_ms, k), wav.reshape(n_ms, k), strict=True)]
    same = np.real(rho) > 0.9
    assert same.any()
    # Pilot +, data -: two equal halves cancel, so anything between would be a wrong chip, secondary code or phase.
    np.testing.assert_allclose(np.asarray(rho)[~same], 0.0, atol=0.06)


def test_e5_altboc_matches_the_reference_source() -> None:
    """All four E5 components: with both data symbols at +1 the two waveforms are the same."""
    fs, n_ms = 81.84e6, 60
    k = int(fs / 1000)
    best = 0.0
    for seed in range(3):
        ref = gnss_signal_source("GAL_E5", 19, sample_rate_hz=fs, gps_seconds=0, seed=seed).read(0, n_ms * k)
        wav = sim._eval_gnss_signal_at_times("e5_altboc", (np.arange(n_ms * k) + 1e-3) / fs, prn_id=19)
        best = max(best, *(np.vdot(r, w).real / (np.linalg.norm(r) * np.linalg.norm(w)) for r, w in zip(ref.reshape(n_ms, k), wav.reshape(n_ms, k), strict=True)))
    assert best > 0.88


def test_published_and_stand_in_signals_are_told_apart() -> None:
    assert set(sim.LOWER_GNSS_SIGNAL_SPECS) > sim.PUBLISHED_CODE_SIGNALS
    assert not sim.PUBLISHED_CODE_SIGNALS & {"l5s", "b2b", "b2_aceboc", "b3i", "g3", "g2_cdma", "e6", "l6"}
    assert np.array_equal(sim._get_primary_prn("b2i", 8), ranging_codes.beidou_b1i_code(8))
    assert np.array_equal(sim._get_primary_prn("g2", 1), ranging_codes.glonass_st_code())
    with pytest.raises(ValueError, match="PRN 1..32"):
        sim.generate_gnss_l5_waveform(64, 40.92e6, prn_id=33)


def test_b2i_overlay_depends_on_the_orbit() -> None:
    """NH20 is on the D1 message of MEO/IGSO satellites only."""
    t = (np.arange(20) + 0.25) * 1e-3
    chip0 = {prn: sim._eval_gnss_signal_at_times("b2i", t, prn_id=prn).real for prn in (3, 11)}
    bare = {prn: sim._eval_gnss_signal_at_times("b2i", t, prn_id=prn, include_secondary_code=False).real for prn in (3, 11)}
    np.testing.assert_array_equal(chip0[3], bare[3])
    np.testing.assert_array_equal(chip0[11] * bare[11], sim.GPS_L5_NH20)


def test_beidou_3_satellites_do_not_send_b2i() -> None:
    svs = [sv for sv in sim.build_lower_gnss_full_constellation(seed=1) if sv.constellation == "BDS"]
    assert svs
    assert all(sv.prn_id >= 19 and "b2i" not in sv.signals for sv in svs)


def test_ranging_codes_do_not_load_the_scene_packages() -> None:
    code = "import sys, torchsig.protocols.gnss.ranging_codes; sys.exit(any(m.startswith('torchsig.world') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_b2i_is_sent_by_beidou_2_only_in_both_capture_functions() -> None:
    """A BeiDou-2 satellite without a signal list sends B2I; BeiDou-3 satellites never do."""
    bds3 = [replace(sv, cn0_dbhz=90.0) for sv in sim.build_lower_gnss_full_constellation(seed=42) if sv.constellation == "BDS"]
    bds2 = [replace(bds3[0], sv_id="C11", prn_id=11, signals=())]
    rx = (EndpointPose("rx0", (0.0, 0.0, 50.0)),)
    for svs, sent in ((bds3, False), (bds2, True)):
        multi = sim.simulate_lower_gnss_multiband_capture(rx, svs, capture_mode="core_100mhz", active_signals=("b2i",), snapshot_duration_s=1e-3)
        single = sim.simulate_gnss_channel_b_capture(rx, svs, gnss_band="b2i", sample_rate_hz=8.184e6, epoch_times_s=(0.0,), snapshot_duration_s=1e-3)
        for iq in (multi.epochs[0][0].site_iq["rx0"], single.epochs[0].site_iq["rx0"]):
            assert (np.mean(np.abs(iq) ** 2) > 2.0) == sent
