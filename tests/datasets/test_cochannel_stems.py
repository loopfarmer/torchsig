"""Tests for co-channel component stem alignment, overlap regimes, SIR, and HDF5 materialization."""

from __future__ import annotations

import numpy as np
import pytest
from torch.utils.data import DataLoader

from torchsig.datasets import (
    OVERLAP_REGIMES,
    CoChannelStemDataset,
    StructuredHDF5Dataset,
    TorchSigIterableDataset,
    classify_overlap_regime,
    extract_cochannel_stems,
    materialize_structured_dataset,
)
from torchsig.signals.signal_types import Signal
from torchsig.utils.data_loading import WorkerSeedingDataLoader
from torchsig.utils.defaults import TorchSigDefaults


def _make_component(
    amp: float,
    start: int,
    dur: int,
    fc: float,
    bw: float,
    class_name: str,
    class_index: int,
) -> Signal:
    t = np.arange(dur, dtype=np.float32)
    iq = (amp * np.exp(1j * 0.1 * t)).astype(np.complex64)
    return Signal(
        data=iq,
        start_in_samples=start,
        duration_in_samples=dur,
        center_freq=fc,
        bandwidth=bw,
        class_name=class_name,
        class_index=class_index,
        snr_db=10.0,
    )


def test_classify_overlap_regime_all_four_regimes() -> None:
    base = _make_component(1.0, 0, 100, 0.0, 1000.0, "qpsk", 0)
    disjoint_time = _make_component(1.0, 100, 100, 0.0, 1000.0, "bpsk", 1)
    disjoint_freq = _make_component(1.0, 0, 100, 2000.0, 500.0, "bpsk", 1)
    spectral_offset = _make_component(1.0, 0, 100, 400.0, 1000.0, "bpsk", 1)
    partial_time = _make_component(1.0, 60, 100, 0.0, 1000.0, "bpsk", 1)
    full_overlap = _make_component(1.0, 5, 95, 100.0, 1000.0, "bpsk", 1)

    assert classify_overlap_regime(base, disjoint_time) == "none"
    assert classify_overlap_regime(base, disjoint_freq) == "none"
    assert classify_overlap_regime(base, spectral_offset) == "spectral_offset"
    assert classify_overlap_regime(base, partial_time) == "partial_time"
    assert classify_overlap_regime(base, full_overlap) == "full_overlap"


def test_extract_cochannel_stems_conservation_sorting_and_sir() -> None:
    weak = _make_component(1.0, 10, 80, 0.0, 1000.0, "bpsk", 0)
    strong = _make_component(2.0, 10, 80, 0.0, 1000.0, "qpsk", 1)
    noise = (0.05 * (np.ones(128, dtype=np.complex64) + 1j)).astype(np.complex64)
    mixture = noise.copy()
    mixture[10:90] += weak.data
    mixture[10:90] += strong.data
    sample = Signal(data=mixture, component_signals=[weak, strong])

    out = extract_cochannel_stems(sample, max_components=3, sort_by_power=True)
    assert out["mixture"].shape == (128,)
    assert out["stems"].shape == (3, 128)
    assert out["stem_mask"].tolist() == [True, True, False]
    assert int(out["num_components"]) == 2
    assert out["class_indices"].tolist() == [1, 0, -1]
    assert int(out["overlap_regime"]) == OVERLAP_REGIMES["full_overlap"]

    # Energy conservation: stems sum + noise_stem == mixture
    reconstructed = out["stems"].sum(axis=0) + out["noise_stem"]
    np.testing.assert_allclose(reconstructed, out["mixture"], atol=1e-5, rtol=1e-5)

    # Strong stem has amplitude 2x weak -> power 4x -> SIR[0, 1] ~= +6.0206 dB, SIR[1, 0] ~= -6.0206 dB
    expected_sir_db = 10.0 * np.log10(4.0)
    assert out["pairwise_sir_db"][0, 1] == pytest.approx(expected_sir_db, abs=1e-3)
    assert out["pairwise_sir_db"][1, 0] == pytest.approx(-expected_sir_db, abs=1e-3)
    assert np.isnan(out["pairwise_sir_db"][0, 0])
    assert out["stem_sir_db"][0] == pytest.approx(expected_sir_db, abs=1e-3)


def test_cochannel_stem_dataset_structured_hdf5_round_trip(tmp_path) -> None:
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    meta.update(
        {
            "num_iq_samples_dataset": 512,
            "fft_size": 64,
            "fft_stride": 64,
            "sample_rate": 2_000_000,
            "frequency_min": -1_000_000,
            "frequency_max": 999_999,
            "signal_center_freq_min": -200_000,
            "signal_center_freq_max": 200_000,
            "bandwidth_min": 400_000,
            "bandwidth_max": 600_000,
            "num_signals_min": 2,
            "num_signals_max": 2,
            "cochannel_overlap_probability": 1.0,
            "signal_duration_in_samples_min": 384,
            "signal_duration_in_samples_max": 512,
        }
    )
    source = TorchSigIterableDataset(metadata=meta, signal_generators=["bpsk", "qpsk"], target_labels=None, seed=99)
    stem_ds = CoChannelStemDataset(source, max_components=2, length=8, require_overlap=True)

    materialized = materialize_structured_dataset(
        stem_ds,
        tmp_path,
        expected_length=8,
        batch_size=4,
        progress=False,
        validation="full",
    )
    try:
        assert isinstance(materialized, StructuredHDF5Dataset)
        assert len(materialized) == 8
        batch = materialized.__getitems__([0, 3, 7])
        assert len(batch) == 3
        for item in batch:
            assert item["mixture"].shape == (512,)
            assert item["stems"].shape == (2, 512)
            assert int(item["overlap_regime"]) > 0
            reconstructed = item["stems"].sum(axis=0) + item["noise_stem"]
            np.testing.assert_allclose(reconstructed, item["mixture"], atol=1e-5, rtol=1e-5)
    finally:
        materialized.close()


def test_annotation_only_component_is_rejected():
    annotation = Signal(data=np.empty(0, np.complex64), duration_in_samples=16)
    sample = Signal(data=np.ones(16, np.complex64), component_signals=[annotation])
    with pytest.raises(ValueError, match="Annotation-only"):
        extract_cochannel_stems(sample, max_components=1)


def _first_sample(batch):
    return int(batch[0]["mixture"][0].real)


@pytest.mark.parametrize("loader", [DataLoader, WorkerSeedingDataLoader])
def test_workers_share_one_odd_length_epoch(loader):
    source = [Signal(data=np.full(16, i, np.complex64)) for i in range(10)]
    dataset = CoChannelStemDataset(source, length=5)
    assert list(loader(dataset, batch_size=1, num_workers=2, collate_fn=_first_sample)) == list(range(5))
