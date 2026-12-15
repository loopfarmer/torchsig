import json
from pathlib import Path

import numpy as np
import pytest

from torchsig.datasets.datasets import StaticTorchSigDataset, TorchSigIterableDataset
from torchsig.signals.signal_types import Signal
from torchsig.utils.data_loading import WorkerSeedingDataLoader
from torchsig.utils.defaults import TorchSigDefaults
from torchsig.utils.file_handlers import (
    SigMFBackgroundGenerator,
    SigMFReader,
    SigMFWriter,
    file_handler_registry,
)
from torchsig.utils.writer import DatasetCreator


def _write_sigmf_pair(
    root: Path,
    stem: str,
    data: np.ndarray,
    datatype: str = "cf32_le",
) -> None:
    data.astype(np.complex64).tofile(root / f"{stem}.sigmf-data")

    meta = {
        "global": {
            "core:datatype": datatype,
            "core:sample_rate": 1_000_000,
            "core:version": "1.0.0",
        },
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }

    with (root / f"{stem}.sigmf-meta").open("w") as f:
        json.dump(meta, f)


def _write_metadata_csv(root: Path, n_rows: int) -> None:
    labels = ["BPSK", "QPSK", "Noise"]

    with (root / "metadata.csv").open("w") as f:
        for idx in range(n_rows):
            label = labels[idx % len(labels)]
            modcod = idx  # must be an integer
            f.write(f"{idx},{label},{modcod},1000000\n")


def test_sigmf_reader_reads_single_file(tmp_path):
    num_iq_samples = 4
    elements_per_file = 2

    data = np.array(
        [
            1 + 1j,
            2 + 2j,
            3 + 3j,
            4 + 4j,
            5 + 5j,
            6 + 6j,
            7 + 7j,
            8 + 8j,
        ],
        dtype=np.complex64,
    )

    _write_sigmf_pair(tmp_path, "recording_000", data)
    _write_metadata_csv(tmp_path, 2)

    reader = SigMFReader(tmp_path)
    reader.num_iq_samples = num_iq_samples
    reader.elements_per_file = elements_per_file

    signal = reader.read(1)

    assert signal.data.dtype == np.complex64
    np.testing.assert_array_equal(signal.data, data[4:8])
    assert signal.component_signals == []


def test_sigmf_reader_infers_layout_from_csv_and_file(tmp_path):
    data = np.arange(12, dtype=np.float32).astype(np.complex64)

    _write_sigmf_pair(tmp_path, "recording_000", data)
    _write_metadata_csv(tmp_path, 3)

    reader = SigMFReader(tmp_path)

    assert reader.elements_per_file == 3
    assert reader.num_iq_samples == 4
    assert len(reader) == 3


def test_sigmf_reader_reads_across_multiple_files(tmp_path):
    data_0 = np.array([1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j], dtype=np.complex64)
    data_1 = np.array([5 + 5j, 6 + 6j, 7 + 7j, 8 + 8j], dtype=np.complex64)

    _write_sigmf_pair(tmp_path, "recording_000", data_0)
    _write_sigmf_pair(tmp_path, "recording_001", data_1)
    _write_metadata_csv(tmp_path, 4)

    reader = SigMFReader(tmp_path)
    reader.num_iq_samples = 2
    reader.elements_per_file = 2

    np.testing.assert_array_equal(reader.read(0).data, data_0[:2])
    np.testing.assert_array_equal(reader.read(1).data, data_0[2:])
    np.testing.assert_array_equal(reader.read(2).data, data_1[:2])
    np.testing.assert_array_equal(reader.read(3).data, data_1[2:])


def test_sigmf_reader_raises_when_no_data_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No .sigmf-data files found"):
        SigMFReader(tmp_path)


def test_sigmf_reader_raises_when_meta_file_missing(tmp_path):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)
    data.tofile(tmp_path / "recording_000.sigmf-data")
    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(FileNotFoundError, match="Missing SigMF metadata file"):
        SigMFReader(tmp_path)


def test_sigmf_reader_raises_for_invalid_index(tmp_path):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)

    _write_sigmf_pair(tmp_path, "recording_000", data)
    _write_metadata_csv(tmp_path, 1)

    reader = SigMFReader(tmp_path)

    with pytest.raises(IndexError):
        reader.read(-1)

    with pytest.raises(IndexError):
        reader.read(1)


def test_sigmf_reader_raises_for_unsupported_datatype(tmp_path):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)
    data.tofile(tmp_path / "recording_000.sigmf-data")

    meta = {
        "global": {
            "core:datatype": "unsupported_dtype",
        }
    }

    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)

    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(ValueError, match="Unsupported SigMF datatype"):
        SigMFReader(tmp_path)


def test_sigmf_reader_converts_ci16_to_complex64(tmp_path):
    raw = np.array(
        [(1, 2), (3, 4), (5, 6), (7, 8)],
        dtype=np.dtype([("i", "<i2"), ("q", "<i2")]),
    )

    raw.tofile(tmp_path / "recording_000.sigmf-data")

    meta = {
        "global": {
            "core:datatype": "ci16_le",
            "core:sample_rate": 1_000_000,
        }
    }

    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)

    _write_metadata_csv(tmp_path, 2)

    reader = SigMFReader(tmp_path)

    assert reader.num_iq_samples == 2
    assert reader.elements_per_file == 2

    signal = reader.read(1)

    expected = np.array([5 + 6j, 7 + 8j], dtype=np.complex64)
    assert signal.data.dtype == np.complex64
    np.testing.assert_array_equal(signal.data, expected)


def test_sigmf_reader_standalone_parses_standard_annotations_without_csv(tmp_path):
    iq = (np.arange(16, dtype=np.float32) + 1j * np.arange(16, dtype=np.float32)).astype(np.complex64)
    iq.tofile(tmp_path / "capture_a.sigmf-data")
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 2_000_000.0,
            "core:version": "1.0.0",
        },
        "captures": [{"core:sample_start": 0, "core:frequency": 915_000_000.0}],
        "annotations": [
            {
                "core:sample_start": 2,
                "core:sample_count": 6,
                "core:freq_lower_edge": 915_100_000.0,
                "core:freq_upper_edge": 915_300_000.0,
                "core:label": "qpsk",
                "torchsig:snr_db": 14.5,
            },
            {
                "core:sample_start": 8,
                "core:sample_count": 5,
                "core:freq_lower_edge": 914_600_000.0,
                "core:freq_upper_edge": 914_800_000.0,
                "core:label": "bpsk",
            },
        ],
    }
    (tmp_path / "capture_a.sigmf-meta").write_text(json.dumps(meta), encoding="utf-8")

    with SigMFReader(tmp_path) as reader:
        assert len(reader) == 1
        assert reader.class_list == ["qpsk", "bpsk"]
        sig = reader.read(0)

    np.testing.assert_array_equal(sig.data, iq)
    assert sig.sample_rate == 2_000_000.0
    assert sig.center_freq == 915_000_000.0
    assert len(sig.component_signals) == 2

    c0, c1 = sig.component_signals
    assert c0.class_name == "qpsk"
    assert c0.start_in_samples == 2
    assert c0.duration_in_samples == 6
    assert c0.center_freq == pytest.approx(200_000.0)
    assert c0.bandwidth == pytest.approx(200_000.0)
    assert c0.snr_db == pytest.approx(14.5)

    assert c1.class_name == "bpsk"
    assert c1.center_freq == pytest.approx(-300_000.0)
    assert c1.bandwidth == pytest.approx(200_000.0)


@pytest.mark.parametrize("datatype", ["cf32_le", "cf32_be", "ci16_le", "ci8"])
def test_sigmf_writer_reader_round_trip(tmp_path, datatype):
    comp0 = Signal(
        data=np.zeros(0, dtype=np.complex64),
        class_name="ofdm-64",
        start_in_samples=4,
        duration_in_samples=20,
        center_freq=-250_000.0,
        bandwidth=120_000.0,
        sample_rate=2_000_000.0,
        snr_db=11.0,
    )
    comp1 = Signal(
        data=np.zeros(0, dtype=np.complex64),
        class_name="16qam",
        start_in_samples=16,
        duration_in_samples=24,
        center_freq=300_000.0,
        bandwidth=200_000.0,
        sample_rate=2_000_000.0,
        snr_db=7.5,
    )
    rng = np.random.default_rng(123)
    iq0 = (0.25 * (rng.standard_normal(64) + 1j * rng.standard_normal(64))).astype(np.complex64)
    iq1 = (0.25 * (rng.standard_normal(64) + 1j * rng.standard_normal(64))).astype(np.complex64)
    sig0 = Signal(data=iq0, component_signals=[comp0, comp1], sample_rate=2_000_000.0, center_freq=915_000_000.0)
    sig1 = Signal(data=iq1, class_name="bpsk", sample_rate=2_000_000.0, bandwidth=400_000.0)

    spec = file_handler_registry.resolve("sigmf")
    assert spec.writer is SigMFWriter

    with SigMFWriter(tmp_path, datatype=datatype, sample_rate=2_000_000.0, author="torchsig-test") as writer:
        writer.write(0, [sig0])
        writer.write(1, [sig1])
        assert len(writer) == 2

    reader = SigMFReader(tmp_path)
    assert len(reader) == 2

    rec0 = reader.read(0)
    rec1 = reader.read(1)
    assert len(rec0.component_signals) == 2
    assert rec0.component_signals[0].class_name == "ofdm-64"
    assert rec0.component_signals[0].start_in_samples == 4
    assert rec0.component_signals[0].center_freq == pytest.approx(-250_000.0)
    assert rec0.component_signals[1].class_name == "16qam"
    assert rec1.class_name == "bpsk"

    if datatype.startswith("cf32"):
        np.testing.assert_array_equal(rec0.data, iq0)
        np.testing.assert_array_equal(rec1.data, iq1)
    else:
        assert rec0.data.dtype == np.complex64
        assert rec0.data.shape == iq0.shape


def test_sigmf_writer_rejects_duplicate_or_empty_batches(tmp_path):
    sig = Signal(data=np.ones(16, dtype=np.complex64))
    with SigMFWriter(tmp_path) as writer:
        writer.write(0, [sig])
        with pytest.raises(ValueError, match="Duplicate"):
            writer.write(0, [sig])
        with pytest.raises(ValueError, match="empty"):
            writer.write(1, [])


def test_sigmf_background_generator_and_dataset_integration(tmp_path):
    rng = np.random.default_rng(7)
    real_bg = (0.4 + 0.3 * (rng.standard_normal(512) + 1j * rng.standard_normal(512))).astype(np.complex64)
    real_bg.tofile(tmp_path / "bg.sigmf-data")
    (tmp_path / "bg.sigmf-meta").write_text(
        json.dumps(
            {
                "global": {"core:datatype": "cf32_le", "core:sample_rate": 2_000_000.0, "core:version": "1.0.0"},
                "captures": [{"core:sample_start": 0}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    bg_gen = SigMFBackgroundGenerator(tmp_path, remove_dc=True, normalize_power=True, target_power=1.0)
    buf = np.zeros(256, dtype=np.complex64)
    s1 = bg_gen(buf, rng=np.random.default_rng(99))
    s2 = bg_gen(buf, rng=np.random.default_rng(99))

    np.testing.assert_array_equal(s1, s2)
    assert s1.dtype == np.complex64
    assert abs(np.mean(s1)) < 1e-5
    assert np.mean(np.abs(s1) ** 2) == pytest.approx(1.0, rel=1e-4)

    # Also test wrap-around when target window is longer than recording
    long_slice = bg_gen(np.zeros(1024, dtype=np.complex64), rng=np.random.default_rng(11))
    assert long_slice.shape == (1024,)
    assert np.all(np.isfinite(long_slice))

    meta = dict(TorchSigDefaults().default_dataset_metadata)
    meta.update(
        {
            "num_iq_samples_dataset": 256,
            "fft_size": 16,
            "fft_stride": 16,
            "num_signals_min": 1,
            "num_signals_max": 1,
            "signal_duration_in_samples_min": 32,
            "signal_duration_in_samples_max": 128,
        }
    )
    ds = TorchSigIterableDataset(
        metadata=meta,
        signal_generators=["bpsk"],
        seed=5,
        background_generator=bg_gen,
    )
    sample = next(iter(ds))
    assert sample.data.shape == (256,)
    assert np.all(np.isfinite(sample.data))


def test_sigmf_writer_dataset_creator_static_dataset_round_trip(tmp_path):
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    meta.update(
        {
            "num_iq_samples_dataset": 256,
            "fft_size": 16,
            "fft_stride": 16,
            "num_signals_min": 1,
            "num_signals_max": 1,
            "signal_duration_in_samples_min": 64,
            "signal_duration_in_samples_max": 128,
            "bandwidth_min": 500_000,
            "bandwidth_max": 1_500_000,
        }
    )
    ds = TorchSigIterableDataset(metadata=meta, signal_generators=["bpsk", "qpsk"], target_labels=None, seed=17)
    dl = WorkerSeedingDataLoader(ds, seed=17, batch_size=2)
    DatasetCreator(
        dataloader=dl,
        dataset_length=5,
        root=tmp_path,
        overwrite=True,
        multithreading=False,
        file_handler=SigMFWriter,
    ).create()

    static_ds = StaticTorchSigDataset(root=str(tmp_path), file_handler_class=SigMFReader)
    assert len(static_ds) == 5
    for idx in range(5):
        sig = static_ds[idx]
        assert sig.data.dtype == np.complex64
        assert sig.data.shape == (256,)
        assert len(sig.component_signals) == 1
        assert sig.component_signals[0].class_name in {"bpsk", "qpsk"}


def test_sigmf_preserves_sparse_class_indices(tmp_path):
    signals = [Signal(data=np.ones(128, np.complex64), class_name=name, class_index=idx) for name, idx in [("qpsk", 7), ("bpsk", 3)]]
    with SigMFWriter(tmp_path, sample_rate=2e6) as writer:
        writer.write(0, signals)
    reader = SigMFReader(tmp_path)
    assert [reader.read(i).component_signals[0].class_index for i in range(2)] == [7, 3]


def test_sigmf_rejects_mixed_rates_before_writing(tmp_path):
    signals = [Signal(data=np.ones(128, np.complex64), sample_rate=rate) for rate in (2e6, 1e6)]
    with SigMFWriter(tmp_path) as writer:
        with pytest.raises(ValueError, match="single sample rate"):
            writer.write(0, signals)
        assert not list(tmp_path.glob("*.sigmf-*"))
