"""Tests for the experimental frequency-hopping signal prototype."""

import numpy as np
import pytest

from torchsig.signals.builders import __all__ as builder_exports
from torchsig.signals.builders.fhss import (
    SUPPORTED_HOP_MODULATIONS,
    FHSSHopMetadata,
    FrequencyHoppingSignalGenerator,
    MultiEmitterFHSSGenerator,
    frequency_hopping_modulator,
)
from torchsig.signals.signal_lists import CLASS_FAMILY_DICT, SIGNALS_SHARED_LIST, TorchSigSignalLists
from torchsig.utils.dsp import TorchSigComplexDataType
from torchsig.utils.signal_building import signal_generator_lookup_table


@pytest.mark.parametrize(
    ("num_samples", "sample_rate", "bandwidth", "message"),
    [
        (0, 100.0, 20.0, "num_samples must be positive"),
        (-1, 100.0, 20.0, "num_samples must be positive"),
        (16, 0.0, 20.0, "sample_rate must be positive"),
        (16, -1.0, 20.0, "sample_rate must be positive"),
        (16, 100.0, 0.0, "bandwidth must be positive"),
        (16, 100.0, -1.0, "bandwidth must be positive"),
        (16, 100.0, 101.0, "bandwidth must not exceed sample_rate"),
    ],
)
def test_frequency_hopping_modulator_rejects_invalid_inputs(
    num_samples,
    sample_rate,
    bandwidth,
    message,
):
    with pytest.raises(ValueError, match=message):
        frequency_hopping_modulator(num_samples, sample_rate, bandwidth)


def test_frequency_hopping_modulator_shape_dtype_and_magnitude():
    data = frequency_hopping_modulator(
        257,
        1_000.0,
        400.0,
        np.random.default_rng(4),
    )

    assert data.shape == (257,)
    assert data.dtype == np.dtype(TorchSigComplexDataType)
    np.testing.assert_allclose(np.abs(data), 1.0, rtol=1e-6, atol=1e-6)


def test_frequency_hopping_modulator_is_seeded_phase_continuous_and_hops():
    first = frequency_hopping_modulator(512, 1_000.0, 400.0, np.random.default_rng(9))
    second = frequency_hopping_modulator(512, 1_000.0, 400.0, np.random.default_rng(9))

    np.testing.assert_array_equal(first, second)

    expected_rng = np.random.default_rng(9)
    num_hops = int(expected_rng.integers(2, 17))
    hop_frequencies = expected_rng.uniform(-200.0, 200.0, size=num_hops)
    hop_index = np.minimum(np.arange(512) * num_hops // 512, num_hops - 1)
    phase_steps = np.diff(np.unwrap(np.angle(first)))
    expected_phase_steps = 2 * np.pi * hop_frequencies[hop_index][:-1] / 1_000.0

    np.testing.assert_allclose(phase_steps, expected_phase_steps, rtol=1e-5, atol=1e-5)
    assert np.unique(np.round(phase_steps, decimals=5)).size > 1


def test_frequency_hopping_signal_generator_uses_standard_metadata():
    generator = FrequencyHoppingSignalGenerator(
        metadata={
            "sample_rate": 1_000.0,
            "bandwidth_min": 200.0,
            "bandwidth_max": 400.0,
            "signal_duration_in_samples_min": 128,
            "signal_duration_in_samples_max": 256,
        },
        seed=3,
    )

    generator.validate_metadata_fields()
    signal = generator()

    assert signal.class_name == "fhss"
    assert 128 <= len(signal.data) <= 256
    assert signal.data.dtype == np.dtype(TorchSigComplexDataType)
    assert 0.0 <= signal.bandwidth <= 400.0
    assert abs(signal.center_freq) <= 200.0


def test_experimental_fhss_is_not_registered_or_listed():
    signal_lists = TorchSigSignalLists()

    assert "fhss" not in builder_exports
    assert "fhss" not in CLASS_FAMILY_DICT
    assert "fhss" not in SIGNALS_SHARED_LIST
    assert "fhss" not in signal_lists.all_signals
    assert "fhss" not in signal_generator_lookup_table
    assert all(spec[0] is not FrequencyHoppingSignalGenerator for spec in signal_generator_lookup_table["all"][1])


@pytest.mark.parametrize("hop_modulation", SUPPORTED_HOP_MODULATIONS)
def test_frequency_hopping_modulator_all_hop_modulations(hop_modulation: str) -> None:
    iq1, hops1 = frequency_hopping_modulator(
        600,
        1_000_000.0,
        600_000.0,
        np.random.default_rng(101),
        hop_modulation=hop_modulation,
        hop_bandwidth=80_000.0,
        pri_in_samples=200,
        dwell_in_samples=160,
        num_channels=8,
        ramp_samples=8,
        return_hop_metadata=True,
    )
    iq2, _ = frequency_hopping_modulator(
        600,
        1_000_000.0,
        600_000.0,
        np.random.default_rng(101),
        hop_modulation=hop_modulation,
        hop_bandwidth=80_000.0,
        pri_in_samples=200,
        dwell_in_samples=160,
        num_channels=8,
        ramp_samples=8,
        return_hop_metadata=True,
    )

    np.testing.assert_array_equal(iq1, iq2)
    assert iq1.shape == (600,)
    assert iq1.dtype == np.dtype(TorchSigComplexDataType)
    assert np.all(np.isfinite(iq1))
    assert np.mean(np.abs(iq1) ** 2) > 0.1
    assert len(hops1) == 3
    assert all(isinstance(h, FHSSHopMetadata) for h in hops1)
    assert all(h.hop_modulation == hop_modulation for h in hops1)


def test_frequency_hopping_modulator_pri_periodicity_and_guard_silence() -> None:
    iq, hops = frequency_hopping_modulator(
        800,
        2_000_000.0,
        1_200_000.0,
        np.random.default_rng(7),
        hop_modulation="gfsk",
        hop_bandwidth=150_000.0,
        pri_in_samples=200,
        dwell_in_samples=120,
        frequency_plan=[-400_000.0, 0.0, 400_000.0],
        return_hop_metadata=True,
    )

    assert [h.start_in_samples for h in hops] == [0, 200, 400, 600]
    assert [h.duration_in_samples for h in hops] == [120, 120, 120, 120]
    # Guard windows [120:200], [320:400], [520:600], [720:800] must be exact zero
    for k in range(4):
        dwell_slice = iq[k * 200 : k * 200 + 120]
        guard_slice = iq[k * 200 + 120 : (k + 1) * 200]
        assert np.mean(np.abs(dwell_slice) ** 2) > 0.5
        np.testing.assert_array_equal(guard_slice, np.zeros(80, dtype=TorchSigComplexDataType))


def test_frequency_hopping_modulator_partial_in_band_visibility() -> None:
    iq, hops = frequency_hopping_modulator(
        2000,
        1_000_000.0,
        800_000.0,
        np.random.default_rng(13),
        hop_modulation="qpsk",
        hop_bandwidth=100_000.0,
        pri_in_samples=100,
        dwell_in_samples=80,
        frequency_plan=[-700_000.0, 0.0, 700_000.0],
        allow_out_of_band_hops=True,
        return_hop_metadata=True,
    )

    in_band_hops = [h for h in hops if h.in_band]
    oob_hops = [h for h in hops if not h.in_band]
    assert in_band_hops
    assert oob_hops
    for h in oob_hops:
        np.testing.assert_array_equal(
            iq[h.start_in_samples : h.start_in_samples + h.duration_in_samples],
            np.zeros(h.duration_in_samples, dtype=TorchSigComplexDataType),
        )
    for h in in_band_hops:
        assert np.mean(np.abs(iq[h.start_in_samples : h.start_in_samples + h.duration_in_samples]) ** 2) > 0.1


def test_frequency_hopping_signal_generator_modulated_and_components() -> None:
    gen = FrequencyHoppingSignalGenerator(
        metadata={
            "sample_rate": 2_000_000.0,
            "bandwidth_min": 800_000.0,
            "bandwidth_max": 1_000_000.0,
            "signal_duration_in_samples_min": 800,
            "signal_duration_in_samples_max": 800,
            "hop_modulation": "2fsk",
            "hop_bandwidth": 120_000.0,
            "pri_in_samples": 200,
            "dwell_in_samples": 150,
            "num_channels": 6,
            "emit_hop_components": True,
        },
        seed=5,
    )
    sig = gen()
    assert sig.data.shape == (800,)
    assert len(sig.component_signals) == 4
    assert all(comp.hop_modulation == "2fsk" for comp in sig.component_signals)
    assert all(isinstance(h, FHSSHopMetadata) for h in sig.hop_metadata)


def test_multi_emitter_fhss_generator_and_occlusion_flags() -> None:
    gen = MultiEmitterFHSSGenerator(
        metadata={
            "sample_rate": 2_000_000.0,
            "signal_duration_in_samples_min": 1000,
            "signal_duration_in_samples_max": 1000,
            "emitters": [
                {
                    "emitter_id": 0,
                    "hop_modulation": "gfsk",
                    "hop_bandwidth": 100_000.0,
                    "pri_in_samples": 250,
                    "dwell_in_samples": 180,
                    "frequency_plan": [-500_000.0, 500_000.0],
                },
                {
                    "emitter_id": 1,
                    "hop_modulation": "qpsk",
                    "hop_bandwidth": 120_000.0,
                    "pri_in_samples": 200,
                    "dwell_in_samples": 140,
                    "frequency_plan": [0.0],
                },
            ],
            "interferer_count": 1,
            "interferers": [
                {
                    "start_in_samples": 0,
                    "duration_in_samples": 1000,
                    "center_freq_hz": 0.0,
                    "bandwidth_hz": 200_000.0,
                    "amplitude": 1.5,
                }
            ],
            "emit_hop_components": True,
        },
        seed=21,
    )
    gen.validate_metadata_fields()
    sig = gen()

    assert sig.data.shape == (1000,)
    assert sig.data.dtype == np.dtype(TorchSigComplexDataType)
    assert len(sig.interferer_boxes) == 1
    emitter_ids = {h.emitter_id for h in sig.hop_metadata}
    assert emitter_ids == {0, 1}
    emitter0_hops = [h for h in sig.hop_metadata if h.emitter_id == 0]
    emitter1_hops = [h for h in sig.hop_metadata if h.emitter_id == 1]
    assert all(not h.occluded for h in emitter0_hops)
    assert all(h.occluded for h in emitter1_hops)
    assert len(sig.component_signals) == len([h for h in sig.hop_metadata if h.in_band])


@pytest.mark.parametrize("plan", [[600_000], [0, -600_000], [float("nan")]])
def test_explicit_plan_requires_in_band_channels(plan):
    with pytest.raises(ValueError, match="frequency_plan"):
        frequency_hopping_modulator(512, 1e6, 5e5, frequency_plan=plan)


def test_plan_checks_full_modulated_bandwidth():
    with pytest.raises(ValueError, match="allow_out_of_band_hops"):
        frequency_hopping_modulator(512, 1e6, 5e5, hop_modulation="qpsk", hop_bandwidth=1e5, frequency_plan=[480_000])
