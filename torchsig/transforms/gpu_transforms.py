"""Batched PyTorch Module wrapper for GPU-native RF channel and hardware impairments."""

from __future__ import annotations

import torch
from torch import nn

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

__all__ = ["BatchedTorchImpairments"]


def _uniform(
    bounds: tuple[float, float],
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo == hi:
        return torch.full((batch_size,), lo, device=device, dtype=dtype)
    if generator is None or generator.device == device:
        u = torch.rand((batch_size,), device=device, dtype=dtype, generator=generator)
    else:
        u = torch.rand((batch_size,), device=generator.device, dtype=dtype, generator=generator).to(device=device)
    return lo + (hi - lo) * u


def _bernoulli_mask(
    prob: float,
    batch_size: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if prob <= 0.0:
        return torch.zeros(batch_size, device=device, dtype=torch.bool)
    if prob >= 1.0:
        return torch.ones(batch_size, device=device, dtype=torch.bool)
    u = _uniform((0.0, 1.0), batch_size, device=device, dtype=torch.float32, generator=generator)
    return u < prob


class BatchedTorchImpairments(nn.Module):
    """Batched ``nn.Module`` applying randomized RF impairments directly on GPU/MPS/CPU batches."""

    def __init__(
        self,
        *,
        p_fading: float = 0.25,
        coherence_bandwidth: float = 0.1,
        p_nonlinear_amp: float = 0.5,
        psat_backoff_bounds: tuple[float, float] = (2.0, 8.0),
        phi_max_bounds: tuple[float, float] = (0.02, 0.25),
        p_iq_imbalance: float = 0.5,
        amp_imbalance_bounds_db: tuple[float, float] = (-2.0, 2.0),
        phase_imbalance_bounds_rad: tuple[float, float] = (-0.15, 0.15),
        dc_offset_bounds_db: tuple[float, float] = (-50.0, -25.0),
        p_phase_noise: float = 0.5,
        phase_noise_deg_bounds: tuple[float, float] = (0.1, 1.5),
        p_freq_drift: float = 0.5,
        drift_ppm_bounds: tuple[float, float] = (0.1, 2.0),
        snr_db_bounds: tuple[float, float] | None = (0.0, 30.0),
    ) -> None:
        super().__init__()
        self.p_fading = float(p_fading)
        self.coherence_bandwidth = float(coherence_bandwidth)
        self.p_nonlinear_amp = float(p_nonlinear_amp)
        self.psat_backoff_bounds = psat_backoff_bounds
        self.phi_max_bounds = phi_max_bounds
        self.p_iq_imbalance = float(p_iq_imbalance)
        self.amp_imbalance_bounds_db = amp_imbalance_bounds_db
        self.phase_imbalance_bounds_rad = phase_imbalance_bounds_rad
        self.dc_offset_bounds_db = dc_offset_bounds_db
        self.p_phase_noise = float(p_phase_noise)
        self.phase_noise_deg_bounds = phase_noise_deg_bounds
        self.p_freq_drift = float(p_freq_drift)
        self.drift_ppm_bounds = drift_ppm_bounds
        self.snr_db_bounds = snr_db_bounds

    def forward(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply enabled impairments to ``x`` while preserving shape, dtype, and device."""
        z, was_1d, was_real = as_complex_iq(x)
        batch_size = z.shape[0]
        device = z.device
        real_dtype = z.real.dtype

        if self.p_fading > 0.0:
            mask_fad = _bernoulli_mask(self.p_fading, batch_size, device=device, generator=generator)
            faded = torch_fading(z, coherence_bandwidth=self.coherence_bandwidth, generator=generator)
            z = torch.where(mask_fad.unsqueeze(1), faded, z)

        if self.p_nonlinear_amp > 0.0:
            mask_pa = _bernoulli_mask(self.p_nonlinear_amp, batch_size, device=device, generator=generator)
            backoff = _uniform(self.psat_backoff_bounds, batch_size, device=device, dtype=real_dtype, generator=generator)
            phi_max = _uniform(self.phi_max_bounds, batch_size, device=device, dtype=real_dtype, generator=generator)
            amped = torch_nonlinear_amplifier(z, psat_backoff=backoff, phi_max=phi_max, auto_scale=True)
            z = torch.where(mask_pa.unsqueeze(1), amped, z)

        if self.p_iq_imbalance > 0.0:
            mask_iq = _bernoulli_mask(self.p_iq_imbalance, batch_size, device=device, generator=generator)
            amp_imb = _uniform(self.amp_imbalance_bounds_db, batch_size, device=device, dtype=real_dtype, generator=generator)
            ph_imb = _uniform(self.phase_imbalance_bounds_rad, batch_size, device=device, dtype=real_dtype, generator=generator)
            dc_db = _uniform(self.dc_offset_bounds_db, batch_size, device=device, dtype=real_dtype, generator=generator)
            dc_ph = _uniform((-3.14159265, 3.14159265), batch_size, device=device, dtype=real_dtype, generator=generator)
            iqd = torch_iq_imbalance(z, amplitude_imbalance_db=amp_imb, phase_imbalance_rad=ph_imb, dc_offset_db=dc_db, dc_offset_phase_rad=dc_ph)
            z = torch.where(mask_iq.unsqueeze(1), iqd, z)

        if self.p_phase_noise > 0.0:
            mask_pn = _bernoulli_mask(self.p_phase_noise, batch_size, device=device, generator=generator)
            deg = _uniform(self.phase_noise_deg_bounds, batch_size, device=device, dtype=real_dtype, generator=generator)
            pn = torch_carrier_phase_noise(z, phase_noise_degrees=deg, generator=generator)
            z = torch.where(mask_pn.unsqueeze(1), pn, z)

        if self.p_freq_drift > 0.0:
            mask_fd = _bernoulli_mask(self.p_freq_drift, batch_size, device=device, generator=generator)
            ppm = _uniform(self.drift_ppm_bounds, batch_size, device=device, dtype=real_dtype, generator=generator)
            fd = torch_carrier_frequency_drift(z, drift_ppm=ppm, generator=generator)
            z = torch.where(mask_fd.unsqueeze(1), fd, z)

        if self.snr_db_bounds is not None:
            snr = _uniform(self.snr_db_bounds, batch_size, device=device, dtype=real_dtype, generator=generator)
            z = torch_awgn(z, snr_db=snr, generator=generator)

        return as_real_iq(z, was_1d=was_1d, was_real_channels=was_real)
