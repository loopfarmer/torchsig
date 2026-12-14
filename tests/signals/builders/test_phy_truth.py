"""Tests for opt-in PHY ground truth across signal builders."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.signals.builders.adsb import AdsBSignalGenerator, adsb_modulator
from torchsig.signals.builders.constellation import ConstellationSignalGenerator, constellation_modulator
from torchsig.signals.builders.constellation_maps import all_symbol_maps
from torchsig.signals.builders.fsk import FSKSignalGenerator, fsk_modulator
from torchsig.signals.builders.lora import LoraSignalGenerator, lora_modulator
from torchsig.signals.builders.ofdm import OFDMSignalGenerator, ofdm_modulator
from torchsig.signals.phy_truth import symbol_indices_to_bits
from torchsig.utils.defaults import TorchSigDefaults


def test_symbol_indices_to_bits_msb_first() -> None:
    bits = symbol_indices_to_bits(np.array([0, 1, 2, 3]), 4)
    np.testing.assert_array_equal(bits, np.array([0, 0, 0, 1, 1, 0, 1, 1], dtype=np.uint8))

    empty = symbol_indices_to_bits(np.array([], dtype=np.int64), 4)
    assert empty.shape == (0,)
    assert empty.dtype == np.uint8

    with pytest.raises(ValueError, match=">= 2"):
        symbol_indices_to_bits(np.array([0]), 1)


def test_constellation_phy_truth_identical_iq_and_fields() -> None:
    iq_plain = constellation_modulator("qpsk", "srrc", bandwidth=200_000.0, sample_rate=1_000_000.0, num_samples=512, alpha_rolloff=0.35, rng=np.random.default_rng(11))
    iq_truth, truth = constellation_modulator("qpsk", "srrc", bandwidth=200_000.0, sample_rate=1_000_000.0, num_samples=512, alpha_rolloff=0.35, rng=np.random.default_rng(11), return_phy_truth=True)

    np.testing.assert_array_equal(iq_plain, iq_truth)
    assert truth["phy_modulation_order"] == len(all_symbol_maps["qpsk"])
    assert truth["phy_bits_per_symbol"] == 2
    assert truth["phy_bits"].dtype == np.uint8
    assert truth["phy_bits"].size == truth["phy_symbol_indices"].size * 2
    assert truth["phy_samples_per_symbol"] == pytest.approx(5.0)
    assert truth["phy_symbol_rate_hz"] == pytest.approx(200_000.0)


@pytest.mark.parametrize(("constellation_size", "fsk_type", "expected_bps"), [(2, "gfsk", 1), (4, "fsk", 2), (2, "msk", 1)])
def test_fsk_phy_truth_identical_iq_and_fields(constellation_size: int, fsk_type: str, expected_bps: int) -> None:
    iq_plain = fsk_modulator(constellation_size, fsk_type, bandwidth=250_000.0, sample_rate=1_000_000.0, num_samples=512, rng=np.random.default_rng(19))
    iq_truth, truth = fsk_modulator(constellation_size, fsk_type, bandwidth=250_000.0, sample_rate=1_000_000.0, num_samples=512, rng=np.random.default_rng(19), return_phy_truth=True)

    np.testing.assert_array_equal(iq_plain, iq_truth)
    assert truth["phy_modulation_order"] == constellation_size
    assert truth["phy_bits_per_symbol"] == expected_bps
    assert truth["phy_bits"].size == truth["phy_symbol_indices"].size * expected_bps
    assert truth["phy_symbol_rate_hz"] > 0.0
    assert truth["phy_samples_per_symbol"] > 0.0


def test_ofdm_phy_truth_identical_iq_and_fields() -> None:
    iq_plain = ofdm_modulator(64, bandwidth=400_000.0, sample_rate=2_000_000.0, num_samples=1024, cyclic_prefix_len=8, rng=np.random.default_rng(23))
    iq_truth, truth = ofdm_modulator(64, bandwidth=400_000.0, sample_rate=2_000_000.0, num_samples=1024, cyclic_prefix_len=8, rng=np.random.default_rng(23), return_phy_truth=True)

    np.testing.assert_array_equal(iq_plain, iq_truth)
    assert truth["phy_num_subcarriers"] == 64
    assert truth["phy_cp_length"] == 8
    assert truth["phy_fft_size"] == 256
    assert truth["phy_symbol_indices"].shape == (64, truth["phy_num_ofdm_symbols"])
    assert truth["phy_symbols"].shape == (64, truth["phy_num_ofdm_symbols"])
    assert truth["phy_subcarrier_spacing_hz"] == pytest.approx(400_000.0 / 64.0)
    assert truth["phy_symbol_rate_hz"] == pytest.approx(400_000.0 / 72.0)


def test_adsb_phy_truth_identical_iq_and_fields() -> None:
    iq_plain = adsb_modulator("long", bandwidth=200_000.0, sample_rate=2_000_000.0, num_samples=1024, rng=np.random.default_rng(31))
    iq_truth, truth = adsb_modulator("long", bandwidth=200_000.0, sample_rate=2_000_000.0, num_samples=1024, rng=np.random.default_rng(31), return_phy_truth=True)

    np.testing.assert_array_equal(iq_plain, iq_truth)
    assert truth["phy_frame_type"] == "long"
    assert truth["phy_bits"].dtype == np.uint8
    assert truth["phy_chips"].dtype == np.uint8
    assert truth["phy_preamble_chips"].size == 16
    assert truth["phy_chip_rate_hz"] == pytest.approx(200_000.0)
    assert truth["phy_symbol_rate_hz"] == pytest.approx(100_000.0)


def test_lora_phy_truth_identical_iq_and_fields() -> None:
    iq_plain = lora_modulator(7, bandwidth=125_000.0, sample_rate=1_000_000.0, num_samples=4096, rng=np.random.default_rng(37))
    iq_truth, truth = lora_modulator(7, bandwidth=125_000.0, sample_rate=1_000_000.0, num_samples=4096, rng=np.random.default_rng(37), return_phy_truth=True)

    np.testing.assert_array_equal(iq_plain, iq_truth)
    assert truth["phy_spreading_factor"] == 7
    assert truth["phy_modulation_order"] == 128
    assert truth["phy_bits_per_symbol"] == 7
    assert truth["phy_bits"].size == truth["phy_symbol_indices"].size * 7
    assert truth["phy_sync_word_symbols"].size == 2
    assert truth["phy_symbol_rate_hz"] == pytest.approx(125_000.0 / 128.0)


def test_generators_opt_in_and_dataset_cfo_propagation() -> None:
    base_meta = {
        "sample_rate": 2_000_000.0,
        "bandwidth_min": 200_000.0,
        "bandwidth_max": 400_000.0,
        "signal_duration_in_samples_min": 512,
        "signal_duration_in_samples_max": 512,
    }
    generators_plain = [
        ConstellationSignalGenerator(metadata={**base_meta, "constellation_name": "qpsk"}, seed=1),
        FSKSignalGenerator(metadata={**base_meta, "fsk_type": "gfsk", "constellation_size": 2}, seed=1),
        OFDMSignalGenerator(metadata={**base_meta, "num_subcarriers": 64}, seed=1),
        AdsBSignalGenerator(metadata={**base_meta}, seed=1),
        LoraSignalGenerator(metadata={**base_meta, "sf": 7}, seed=1),
    ]
    for gen in generators_plain:
        sig = gen()
        assert not any(k.startswith("phy_") for k in sig.metadata)

    generators_truth = [
        ConstellationSignalGenerator(metadata={**base_meta, "constellation_name": "qpsk", "include_phy_truth": True}, seed=1),
        FSKSignalGenerator(metadata={**base_meta, "fsk_type": "gfsk", "constellation_size": 2, "include_phy_truth": True}, seed=1),
        OFDMSignalGenerator(metadata={**base_meta, "num_subcarriers": 64, "include_phy_truth": True}, seed=1),
        AdsBSignalGenerator(metadata={**base_meta, "include_phy_truth": True}, seed=1),
        LoraSignalGenerator(metadata={**base_meta, "sf": 7, "include_phy_truth": True}, seed=1),
    ]
    for gen in generators_truth:
        sig = gen()
        assert "phy_bits" in sig.metadata
        assert "phy_symbol_rate_hz" in sig.metadata
        assert sig.metadata["phy_cfo_hz"] == 0.0

    ds_meta = dict(TorchSigDefaults().default_dataset_metadata)
    ds_meta.update(
        {
            "num_iq_samples_dataset": 1024,
            "fft_size": 64,
            "fft_stride": 64,
            "num_signals_min": 1,
            "num_signals_max": 1,
            "signal_duration_in_samples_min": 512,
            "signal_duration_in_samples_max": 512,
            "bandwidth_min": 200_000,
            "bandwidth_max": 400_000,
            "sample_rate": 2_000_000,
            "frequency_min": -1_000_000,
            "frequency_max": 999_999,
            "signal_center_freq_min": -400_000,
            "signal_center_freq_max": 400_000,
            "include_phy_truth": True,
        }
    )
    ds = TorchSigIterableDataset(metadata=ds_meta, signal_generators=["qpsk", "2gfsk", "ofdm-64", "adsb", "lora"], seed=42)
    for _ in range(5):
        sample = next(iter(ds))
        comp = sample.component_signals[0]
        assert "phy_bits" in comp.metadata
        assert comp.metadata["phy_cfo_hz"] == pytest.approx(float(comp.center_freq))
