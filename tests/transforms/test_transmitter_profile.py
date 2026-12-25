"""Tests for persistent TransmitterProfile emitter fingerprint hardware profiles."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from scipy.signal import welch

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.geo.datasets import Receiver, TorchSigGeoDataset, Transmitter
from torchsig.geo.types import GeoPoint
from torchsig.receivers.tx_stateful import StatefulTransmitterProfile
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


def _stream(profile, iq, sizes, seed=3, fs=5e6):
    tx = StatefulTransmitterProfile(profile, sample_rate_hz=fs, seed=seed)
    edges = np.cumsum([0, *sizes])
    return np.concatenate([tx.apply(iq[a:b]) for a, b in pairwise(edges)])


def test_stateful_profile_does_not_depend_on_block_length() -> None:
    profile = TransmitterProfile.sample("tx-s", np.random.default_rng(1), severity="strong")
    iq = (0.03 * np.exp(0.7j * np.arange(20_000))).astype(np.complex64)
    whole = _stream(profile, iq, [20_000])
    split = _stream(profile, iq, [7, 4993, 1, 8000, 6999])
    np.testing.assert_allclose(split, whole, atol=1e-6 * 0.03 * 50)


def test_stateful_profile_keeps_compression_and_leakage_fixed_as_level_changes() -> None:
    """A quieter block must be amplified more linearly, with the leakage unchanged in watts."""
    base = {"phase_noise_degrees": 0.0, "lo_drift_ppm": 0.0, "ramp_fraction": 0.0}
    tone = np.exp(2j * np.pi * np.arange(4000) / 40).astype(np.complex64)
    pa = StatefulTransmitterProfile(TransmitterProfile("tx-p", pa_psat_backoff=1.5, pa_phi_max=0.0, iq_dc_offset_db=-200.0, **base), sample_rate_hz=1e6)
    loud, quiet = pa.apply(0.02 * tone), pa.apply(0.002 * tone)
    assert np.mean(np.abs(loud) ** 2) / 0.02**2 == pytest.approx(1.5 * np.tanh(1 / 1.5), rel=1e-4)
    assert np.mean(np.abs(quiet) ** 2) / 0.002**2 == pytest.approx(1.0, abs=1e-3)
    leaky = StatefulTransmitterProfile(TransmitterProfile("tx-l", pa_psat_backoff=1e4, pa_phi_max=0.0, iq_dc_offset_db=-30.0, **base), sample_rate_hz=1e6)
    for level in (0.02, 0.002):
        assert 20 * np.log10(abs(np.mean(leaky.apply(level * tone))) / 0.02) == pytest.approx(-30.0, abs=0.05)


def test_stateful_phase_noise_is_loop_shaped_with_configured_rms() -> None:
    fs = 5e6
    profile = TransmitterProfile("tx-n", pa_psat_backoff=1e4, pa_phi_max=0.0, iq_dc_offset_db=-200.0, phase_noise_degrees=2.0, lo_drift_ppm=0.0, ramp_fraction=0.0)
    phase = np.degrees(np.angle(_stream(profile, np.ones(400_000, np.complex64), [150_000, 250_000], fs=fs)))
    assert np.std(phase) == pytest.approx(2.0, rel=0.05)
    f, p = welch(phase, fs, nperseg=4096)
    level = lambda lo, hi: 10 * np.log10(np.mean(p[(f > lo) & (f < hi)]))
    assert level(5e3, 15e3) - level(95e3, 105e3) == pytest.approx(3.0, abs=0.8)
    assert level(195e3, 205e3) - level(390e3, 410e3) == pytest.approx(10 * np.log10(17 / 5), abs=0.8)


def test_stateful_snapshot_replays() -> None:
    tx = StatefulTransmitterProfile(TransmitterProfile.sample("tx-r", np.random.default_rng(2)), sample_rate_hz=1e6)
    iq = np.ones(3000, np.complex64)
    tx.apply(iq)
    state = tx.snapshot()
    first = tx.apply(iq)
    tx.restore(state)
    np.testing.assert_array_equal(tx.apply(iq), first)


def test_stateful_profile_rejects_non_finite_input() -> None:
    """A NaN in the first block must not come back as silence."""
    tx = StatefulTransmitterProfile(TransmitterProfile("tx-f"), sample_rate_hz=1e6)
    with pytest.raises(ValueError, match="finite"):
        tx.apply(np.array([1.0, np.nan], np.complex64))


def test_stateful_drift_walk_is_bounded_and_ramps_touch_only_flagged_edges() -> None:
    """Drift is a random walk of 5 % steps per millisecond, clipped at ``lo_drift_ppm`` of the carrier."""
    base = {"pa_psat_backoff": 1e6, "pa_phi_max": 0.0, "iq_dc_offset_db": -200.0, "phase_noise_degrees": 0.0}
    tx = StatefulTransmitterProfile(TransmitterProfile("tx-d", lo_drift_ppm=5.0, ramp_fraction=0.0, **base), sample_rate_hz=1e6, carrier_freq_hz=2.4e9)
    y = tx.apply(np.ones(1_000_000, np.complex64)).astype(complex).reshape(1000, 1000)
    f = np.angle(np.sum(y[:, 1:] * np.conj(y[:, :-1]), axis=1)) * 1e6 / (2 * np.pi)
    assert np.max(np.abs(f)) == pytest.approx(12_000.0, abs=1.0)  # this walk of 1000 steps reaches the limit
    free = (np.abs(f[1:]) < 9e3) & (np.abs(f[:-1]) < 9e3)
    assert np.std(np.diff(f)[free]) == pytest.approx(600.0, rel=0.1)
    ramped = StatefulTransmitterProfile(TransmitterProfile("tx-e", lo_drift_ppm=0.0, ramp_fraction=0.05, ramp_asymmetry=0.2, **base), sample_rate_hz=1e6)
    one = np.ones(1000, np.complex64)
    start, middle, end = (np.abs(ramped.apply(one, **flag)) for flag in ({"is_burst_start": True}, {}, {"is_burst_end": True}))
    assert np.flatnonzero(start < 0.9999).tolist() == list(range(60))
    np.testing.assert_allclose(middle, 1.0, atol=1e-4)
    assert np.flatnonzero(end < 0.9999).tolist() == list(range(960, 1000))


def test_pa_acts_on_the_iq_modulator_image() -> None:
    """The modulator precedes the PA: with a compressing PA the image is altered by cross modulation, so order matters."""
    profile = TransmitterProfile(
        "tx-o", pa_psat_backoff=1.2, pa_phi_max=0.0, iq_amplitude_imbalance_db=1.0, iq_dc_offset_db=-200.0, phase_noise_degrees=0.0, lo_drift_ppm=0.0, ramp_fraction=0.0, auto_scale=False
    )
    k = np.arange(4000)
    out = profile.apply_to_iq(np.exp(2j * np.pi * k / 40), rng=np.random.default_rng(0), noise_power_db=0.0)
    i, q = 10 ** (1 / 40) * np.cos(2 * np.pi * k / 40), 10 ** (-1 / 40) * np.sin(2 * np.pi * k / 40)
    mod = i + 1j * q
    psat = 1.2 * np.mean(np.abs(mod) ** 2)
    power = np.abs(mod) ** 2
    np.testing.assert_allclose(out, mod * np.sqrt(psat * np.tanh(power / psat) / power), atol=1e-5)
