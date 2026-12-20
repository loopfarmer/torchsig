"""Tests for TorchSIG 16-protocol HF -> Ka full-spectrum suite."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.base import DEFAULT_PROTOCOL_REGISTRY
from torchsig.protocols.spectrum_suite import (
    SPECTRUM_PROTOCOL_SPECS,
    SpectrumProtocolCatalog,
    apply_band_channel,
    generate_protocol_burst,
    verify_protocol_burst,
)


def test_catalog_registers_all_16_new_profiles() -> None:
    cat = SpectrumProtocolCatalog()
    ids = cat.list_full_spectrum_ids()
    assert len(ids) == 17
    assert ids[0] == "hf.stanag4285.psk"
    assert ids[-1] == "mmwave.nr5g.fr2"
    registered_ids = {p.profile_id for p in DEFAULT_PROTOCOL_REGISTRY.list_profiles()}
    assert set(ids).issubset(registered_ids)
    assert len(registered_ids) >= 31


@pytest.mark.parametrize("profile_id", sorted(SPECTRUM_PROTOCOL_SPECS.keys()))
def test_protocol_generate_impair_and_verify(profile_id: str) -> None:
    burst = generate_protocol_burst(profile_id, seed=2026)
    assert burst.iq.dtype == np.complex64
    assert burst.iq.size >= 512
    rms = float(np.sqrt(np.mean(np.abs(burst.iq) ** 2)))
    assert 0.8 <= rms <= 1.2

    # Clean verification
    res_clean = verify_protocol_burst(burst.iq, burst, min_peak_db=11.0, max_toa_err_samples=2.0)
    assert res_clean.passed, f"{profile_id} clean failed: {res_clean}"

    # Band-impaired verification (2-ray multipath + modest SNR)
    tap_delay_s = 2.5 / burst.fs_hz
    rx_imp = apply_band_channel(
        burst,
        snr_db=10.0,
        cfo_hz=0.0,
        multipath_taps=[(0.0, 1.0 + 0.0j), (tap_delay_s, 0.35 * np.exp(-1j * 0.8))],
        seed=99,
    )
    res_imp = verify_protocol_burst(rx_imp, burst, min_peak_db=9.0, max_toa_err_samples=3.0)
    assert res_imp.passed, f"{profile_id} impaired failed: {res_imp}"
    assert res_imp.est_bw_hz > 0.0
