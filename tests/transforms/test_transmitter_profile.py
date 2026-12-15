"""Tests for persistent TransmitterProfile emitter fingerprint hardware profiles."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.geo.datasets import Receiver, TorchSigGeoDataset, Transmitter
from torchsig.geo.types import GeoPoint
from torchsig.signals.signal_types import Signal
from torchsig.transforms.transmitter_profile import (
    TransmitterProfile,
    TransmitterProfilePool,
    TransmitterProfileTransform,
)
from torchsig.utils.defaults import TorchSigDefaults


def test_transmitter_profile_sampling_and_validation() -> None:
    p1 = TransmitterProfile.sample("radio-01", rng=np.random.default_rng(7), severity="moderate")
    p2 = TransmitterProfile.sample("radio-01", rng=np.random.default_rng(7), severity="moderate")
    p_other = TransmitterProfile.sample("radio-02", rng=np.random.default_rng(8), severity="strong")

    assert p1 == p2
    assert p1.tx_id == "radio-01"
    assert p1.to_metadata_dict()["tx_id"] == "radio-01"
    assert p_other != p1

    with pytest.raises(ValueError, match="non-empty"):
        TransmitterProfile(tx_id="")
    with pytest.raises(ValueError, match="ramp_asymmetry"):
        TransmitterProfile(tx_id="bad", ramp_asymmetry=0.9)
    with pytest.raises(ValueError, match="pa_psat_backoff"):
        TransmitterProfile(tx_id="bad", pa_psat_backoff=0.0)


def test_transmitter_profile_transform_determinism_and_divergence() -> None:
    t = np.arange(512, dtype=np.float32)
    base_iq = np.exp(1j * 0.25 * t).astype(np.complex64)

    prof_a = TransmitterProfile(
        tx_id="tx-alpha",
        pa_psat_backoff=2.0,
        pa_phi_max=0.35,
        iq_amplitude_imbalance_db=2.0,
        iq_phase_imbalance_rad=0.15,
        iq_dc_offset_db=-22.0,
        phase_noise_degrees=0.8,
        lo_drift_ppm=1.2,
        ramp_asymmetry=0.3,
        imd3_coeff=0.08,
    )
    prof_b = TransmitterProfile(
        tx_id="tx-beta",
        pa_psat_backoff=8.0,
        pa_phi_max=0.05,
        iq_amplitude_imbalance_db=-2.0,
        iq_phase_imbalance_rad=-0.15,
        iq_dc_offset_db=-45.0,
        phase_noise_degrees=0.2,
        lo_drift_ppm=0.2,
        ramp_asymmetry=-0.3,
        imd3_coeff=0.0,
    )

    t_a1 = TransmitterProfileTransform(prof_a, tx_index=0)
    t_a2 = TransmitterProfileTransform(prof_a, tx_index=0)
    t_b = TransmitterProfileTransform(prof_b, tx_index=1)
    t_a1.seed(42)
    t_a2.seed(42)
    t_b.seed(42)

    out_a1 = t_a1(Signal(data=base_iq.copy(), noise_power_db=-30.0))
    out_a2 = t_a2(Signal(data=base_iq.copy(), noise_power_db=-30.0))
    out_b = t_b(Signal(data=base_iq.copy(), noise_power_db=-30.0))

    np.testing.assert_array_equal(out_a1.data, out_a2.data)
    assert out_a1["tx_id"] == "tx-alpha"
    assert out_a1["tx_index"] == 0
    assert out_a1["tx_profile"]["tx_id"] == "tx-alpha"
    assert float(np.mean(np.abs(out_a1.data - out_b.data))) > 1e-2


def test_transmitter_profile_pool_in_dataset_modes() -> None:
    pool = TransmitterProfilePool.from_count(3, severity="moderate", seed=11, assignment="round_robin")
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    meta.update(
        {
            "num_iq_samples_dataset": 256,
            "fft_size": 16,
            "fft_stride": 16,
            "num_signals_min": 1,
            "num_signals_max": 1,
            "signal_duration_in_samples_min": 128,
            "signal_duration_in_samples_max": 128,
            "bandwidth_min": 500_000,
            "bandwidth_max": 1_000_000,
        }
    )
    ds = TorchSigIterableDataset(
        metadata=meta,
        signal_generators=["bpsk", "qpsk"],
        component_transforms=[pool],
        target_labels=["tx_id", "tx_index", "class_name"],
        seed=5,
    )
    it = iter(ds)
    observed = [next(it)[1] for _ in range(4)]
    assert [row[0] for row in observed] == ["tx-000", "tx-001", "tx-002", "tx-000"]
    assert [row[1] for row in observed] == [0, 1, 2, 0]

    # Pinning a transmitter locks tx_id across subsequent draws and retunes
    pool.set_active_tx("tx-002")
    pinned = [next(it)[1] for _ in range(3)]
    assert all(row[0] == "tx-002" and row[1] == 2 for row in pinned)


def test_geo_transmitter_preserves_profile_across_frames_and_receivers() -> None:
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    meta.update(
        {
            "num_iq_samples_dataset": 256,
            "fft_size": 16,
            "fft_stride": 16,
            "sample_rate": 10_000_000.0,
            "signal_center_freq_min": 1_000.0,
            "signal_duration_in_samples_min": 128,
            "signal_duration_in_samples_max": 256,
        }
    )
    src_ds = TorchSigIterableDataset(metadata=meta, signal_generators=["bpsk"])
    profile = TransmitterProfile.sample("geo-tx-a", rng=np.random.default_rng(77), severity="moderate")

    tx = Transmitter(src_ds, GeoPoint(37.7749, -122.4194, 10.0), identifier="geo-tx-a", profile=profile)
    rx0 = Receiver(GeoPoint(37.7759, -122.4194, 10.0), sample_rate=10_000_000.0, identifier="rx_0")
    rx1 = Receiver(GeoPoint(37.7749, -122.4184, 10.0), sample_rate=10_000_000.0, identifier="rx_1")

    geo_ds = TorchSigGeoDataset(transmitters=[tx], receivers=[rx0, rx1], seed=123)
    it = iter(geo_ds)
    samples = [next(it) for _ in range(4)]  # frames 0 and 1 across 2 receivers

    for sig in samples:
        assert len(sig.component_signals) == 1
        tx_sig = sig.component_signals[0]
        assert tx_sig["tx_id"] == "geo-tx-a"
        assert tx_sig["tx_profile"] == profile.to_metadata_dict()
        leaves = tx_sig.component_signals or [tx_sig]
        assert all(leaf["tx_id"] == "geo-tx-a" for leaf in leaves)


def test_round_robin_reseed_replays_transmitter_and_iq():
    pool = TransmitterProfilePool.from_count(3, seed=11, assignment="round_robin")
    pool.seed(17)
    first = pool(Signal(data=np.ones(128, np.complex64)))
    pool.seed(17)
    replay = pool(Signal(data=np.ones(128, np.complex64)))
    assert first["tx_id"] == replay["tx_id"]
    np.testing.assert_array_equal(first.data, replay.data)
