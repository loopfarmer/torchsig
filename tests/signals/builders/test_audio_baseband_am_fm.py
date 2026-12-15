"""Tests for optional real-audio baseband sources in AM and FM builders."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.signals.builders.am import AMSignalGenerator, am_modulator
from torchsig.signals.builders.audio_baseband import AudioBasebandSource, resolve_baseband_message
from torchsig.signals.builders.fm import FMSignalGenerator, fm_modulator
from torchsig.utils.defaults import TorchSigDefaults


@pytest.mark.parametrize("am_mode", ["dsb", "dsb-sc", "lsb", "usb"])
def test_am_modulator_legacy_equivalence_when_baseband_source_none(am_mode: str) -> None:
    legacy = am_modulator(am_mode, 250_000.0, 2_000_000.0, 512, np.random.default_rng(13))
    explicit = am_modulator(am_mode, 250_000.0, 2_000_000.0, 512, np.random.default_rng(13), baseband_source=None)
    np.testing.assert_array_equal(legacy, explicit)


def test_fm_modulator_legacy_equivalence_when_baseband_source_none() -> None:
    legacy = fm_modulator(250_000.0, 2_000_000.0, 512, np.random.default_rng(17))
    explicit = fm_modulator(250_000.0, 2_000_000.0, 512, np.random.default_rng(17), baseband_source=None)
    np.testing.assert_array_equal(legacy, explicit)


def test_audio_baseband_source_mono_stereo_wrap_and_resampling(tmp_path) -> None:
    t = np.arange(1600, dtype=np.float32) / 16_000.0
    ch0 = 0.25 + 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    ch1 = 0.25 + 0.4 * np.cos(2.0 * np.pi * 880.0 * t)
    stereo = np.column_stack([ch0, ch1]).astype(np.float32)
    wav_path = tmp_path / "speech_clip.wav"
    sf.write(wav_path, stereo, 16_000, subtype="FLOAT")

    src = AudioBasebandSource(tmp_path, remove_dc=True, normalize_rms=True, resample_to_sample_rate=False)
    m1 = src(512, 1_000_000.0, rng=np.random.default_rng(5))
    m2 = src(512, 1_000_000.0, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(m1, m2)
    assert m1.shape == (512,)
    assert m1.dtype == np.float32
    assert abs(float(np.mean(m1))) < 1e-4
    assert float(np.sqrt(np.mean(m1**2))) == pytest.approx(1.0, rel=1e-4)

    # Short clip wrap-around (requested > 1600 frames)
    wrapped = src(2400, 1_000_000.0, rng=np.random.default_rng(9))
    assert wrapped.shape == (2400,)
    assert np.all(np.isfinite(wrapped))

    # Resampling option
    resamp_src = AudioBasebandSource(wav_path, resample_to_sample_rate=True)
    resamp_vec = resamp_src(400, 32_000.0, rng=np.random.default_rng(1))
    assert resamp_vec.shape == (400,)
    assert np.all(np.isfinite(resamp_vec))


def test_am_and_fm_generators_accept_audio_baseband_source(tmp_path) -> None:
    t = np.arange(2048, dtype=np.float32) / 16_000.0
    mono = (0.5 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
    sf.write(tmp_path / "tone.wav", mono, 16_000, subtype="FLOAT")

    src = AudioBasebandSource(tmp_path)
    am_gen = AMSignalGenerator(
        metadata={
            "am_mode": "dsb",
            "sample_rate": 2_000_000.0,
            "bandwidth_min": 200_000.0,
            "bandwidth_max": 400_000.0,
            "signal_duration_in_samples_min": 512,
            "signal_duration_in_samples_max": 512,
            "baseband_source": src,
        },
        seed=2,
    )
    fm_gen = FMSignalGenerator(
        metadata={
            "sample_rate": 2_000_000.0,
            "bandwidth_min": 200_000.0,
            "bandwidth_max": 400_000.0,
            "signal_duration_in_samples_min": 512,
            "signal_duration_in_samples_max": 512,
            "baseband_source": mono,
        },
        seed=3,
    )

    am_sig = am_gen()
    fm_sig = fm_gen()
    assert am_sig.data.shape == (512,)
    assert fm_sig.data.shape == (512,)
    assert np.all(np.isfinite(am_sig.data))
    assert np.all(np.isfinite(fm_sig.data))

    ds_meta = dict(TorchSigDefaults().default_dataset_metadata)
    ds_meta.update(
        {
            "num_iq_samples_dataset": 1024,
            "fft_size": 32,
            "fft_stride": 32,
            "num_signals_min": 1,
            "num_signals_max": 1,
            "signal_duration_in_samples_min": 512,
            "signal_duration_in_samples_max": 512,
            "bandwidth_min": 200_000,
            "bandwidth_max": 400_000,
            "baseband_source": src,
        }
    )
    ds = TorchSigIterableDataset(metadata=ds_meta, signal_generators=["fm", "am-dsb"], seed=11)
    sample = next(iter(ds))
    assert sample.data.shape == (1024,)
    assert len(sample.component_signals) == 1


def test_resolve_baseband_message_validates_bad_callable_length() -> None:
    def bad_source(num_samples: int, sample_rate: float, *, rng: np.random.Generator) -> np.ndarray:
        return np.ones(num_samples + 1, dtype=np.float32)

    with pytest.raises(ValueError, match="expected 64"):
        resolve_baseband_message(bad_source, 64, 1_000_000.0, np.random.default_rng(0))
