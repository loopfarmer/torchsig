"""Tests for batched PyTorch/GPU impairment ops and lean core extras."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import tomllib
import torch

from torchsig.transforms import functional as cpu_F
from torchsig.transforms.gpu_functional import (
    as_complex_iq,
    as_real_iq,
    torch_awgn,
    torch_carrier_frequency_drift,
    torch_carrier_phase_noise,
    torch_fading,
    torch_iq_imbalance,
    torch_nonlinear_amplifier,
)
from torchsig.transforms.gpu_transforms import BatchedTorchImpairments


def test_as_complex_and_real_iq_round_trips() -> None:
    c1 = torch.complex(torch.randn(32), torch.randn(32))
    z, was_1d, was_real = as_complex_iq(c1)
    assert z.shape == (1, 32)
    assert (was_1d, was_real) == (True, False)
    torch.testing.assert_close(as_real_iq(z, was_1d=was_1d, was_real_channels=was_real), c1)

    r2 = torch.randn(4, 2, 64)
    z2, was_1d2, was_real2 = as_complex_iq(r2)
    assert z2.shape == (4, 64)
    assert (was_1d2, was_real2) == (False, True)
    torch.testing.assert_close(as_real_iq(z2, was_1d=was_1d2, was_real_channels=was_real2), r2)


def test_torch_nonlinear_amplifier_parity_with_numpy() -> None:
    rng = np.random.default_rng(7)
    x_np = (0.4 * (rng.standard_normal(512) + 1j * rng.standard_normal(512))).astype(np.complex64)
    ref = cpu_F.nonlinear_amplifier(x_np.copy(), gain=1.3, psat_backoff=2.5, phi_max=0.25, phi_slope=0.05, auto_scale=True)
    got = torch_nonlinear_amplifier(
        torch.from_numpy(x_np),
        gain=1.3,
        psat_backoff=2.5,
        phi_max=0.25,
        phi_slope=0.05,
        auto_scale=True,
    ).numpy()
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_torch_iq_imbalance_parity_with_numpy() -> None:
    rng = np.random.default_rng(11)
    x_np = (0.5 * (rng.standard_normal(512) + 1j * rng.standard_normal(512))).astype(np.complex64)
    ref = cpu_F.iq_imbalance(x_np.copy(), 1.8, 0.12, -25.0, 0.7, noise_power_db=-30.0)
    got = torch_iq_imbalance(
        torch.from_numpy(x_np),
        amplitude_imbalance_db=1.8,
        phase_imbalance_rad=0.12,
        dc_offset_db=-25.0,
        dc_offset_phase_rad=0.7,
        noise_power_db=-30.0,
    ).numpy()
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Also test blind FFT floor estimation branch on batched tensor with vector parameters
    xb = torch.from_numpy(np.stack([x_np, 0.8 * x_np]))
    yb = torch_iq_imbalance(
        xb,
        amplitude_imbalance_db=torch.tensor([1.0, -1.5]),
        phase_imbalance_rad=torch.tensor([0.1, -0.1]),
        dc_offset_db=-35.0,
        dc_offset_phase_rad=0.3,
    )
    assert yb.shape == xb.shape
    assert torch.isfinite(yb).all()


def test_batched_stochastic_impairments_reproducibility_and_real_layout() -> None:
    x_c = torch.complex(torch.randn(4, 256), torch.randn(4, 256))
    x_r = torch.stack((x_c.real, x_c.imag), dim=1)

    g1 = torch.Generator().manual_seed(99)
    g2 = torch.Generator().manual_seed(99)
    y_c1 = torch_fading(x_c, coherence_bandwidth=0.1, generator=g1)
    y_c2 = torch_fading(x_c, coherence_bandwidth=0.1, generator=g2)
    torch.testing.assert_close(y_c1, y_c2)
    torch.testing.assert_close(torch.linalg.vector_norm(y_c1, dim=-1), torch.linalg.vector_norm(x_c, dim=-1), atol=1e-3, rtol=1e-3)

    y_r = torch_fading(x_r, coherence_bandwidth=0.1, generator=torch.Generator().manual_seed(99))
    assert y_r.shape == x_r.shape
    assert y_r.dtype == torch.float32

    pn = torch_carrier_phase_noise(x_c, phase_noise_degrees=torch.tensor([0.5, 1.0, 1.5, 2.0]), generator=torch.Generator().manual_seed(1))
    fd = torch_carrier_frequency_drift(x_c, drift_ppm=2.0, generator=torch.Generator().manual_seed(2))
    aw = torch_awgn(x_c, snr_db=torch.tensor([5.0, 10.0, 15.0, 20.0]), generator=torch.Generator().manual_seed(3))
    assert pn.shape == fd.shape == aw.shape == x_c.shape

    mod = BatchedTorchImpairments(p_fading=1.0, p_nonlinear_amp=1.0, p_iq_imbalance=1.0, p_phase_noise=1.0, p_freq_drift=1.0, snr_db_bounds=(5.0, 15.0))
    out1 = mod(x_r, generator=torch.Generator().manual_seed(55))
    out2 = mod(x_r, generator=torch.Generator().manual_seed(55))
    torch.testing.assert_close(out1, out2)
    assert out1.shape == x_r.shape
    assert torch.isfinite(out1).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device not available")
def test_batched_torch_impairments_runs_on_mps() -> None:
    x_mps = torch.randn(4, 256, dtype=torch.float32, device="mps")
    x_mps_iq = torch.stack((x_mps, torch.randn(4, 256, dtype=torch.float32, device="mps")), dim=1)
    mod = BatchedTorchImpairments(p_fading=1.0, p_nonlinear_amp=1.0, p_iq_imbalance=1.0, p_phase_noise=1.0, p_freq_drift=1.0)
    out = mod(x_mps_iq, generator=torch.Generator(device="cpu").manual_seed(12))
    assert out.device.type == "mps"
    assert out.shape == x_mps_iq.shape
    assert torch.isfinite(out).all()


def test_spectrogram_image_numpy_fallback_matches_cv2(monkeypatch) -> None:
    rng = np.random.default_rng(42)
    iq = (rng.standard_normal(512) + 1j * rng.standard_normal(512)).astype(np.complex64)
    img_cv2 = cpu_F.spectrogram_image(iq, fft_size=64, fft_stride=32, black_hot=True)
    monkeypatch.setitem(sys.modules, "cv2", None)
    img_np = cpu_F.spectrogram_image(iq, fft_size=64, fft_stride=32, black_hot=True)
    assert img_np.shape == img_cv2.shape
    assert img_np.dtype == np.uint8
    np.testing.assert_allclose(img_np.astype(np.int16), img_cv2.astype(np.int16), atol=1)


def test_pyproject_slimmed_core_deps_and_extras() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    core_deps = set(pyproject["project"]["dependencies"])
    for heavy in ("lightning", "matplotlib", "opencv-python-headless", "torchaudio"):
        assert heavy not in core_deps
    extras = pyproject["project"]["optional-dependencies"]
    for key in ("train", "viz", "image", "sigmf", "all", "dev"):
        assert key in extras


def test_augmentation_masks_stay_on_device(monkeypatch):
    def reject_scalar_read(_tensor):
        pytest.fail("Python branching on a tensor synchronizes accelerator execution")

    x = torch.randn(4, 128, dtype=torch.complex64)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__bool__", reject_scalar_read)
        result = BatchedTorchImpairments()(x)
    assert result.shape == x.shape
