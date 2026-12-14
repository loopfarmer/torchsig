"""Batched PyTorch / GPU implementations of core RF hardware and channel impairments."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 - conventional PyTorch functional alias

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "as_complex_iq",
    "as_real_iq",
    "torch_awgn",
    "torch_carrier_frequency_drift",
    "torch_carrier_phase_noise",
    "torch_fading",
    "torch_iq_imbalance",
    "torch_nonlinear_amplifier",
]

_TWO_DIM = 2
_THREE_DIM = 3
_IQ_CHANNELS = 2
_BLACKMAN_A0 = 0.35875
_BLACKMAN_A1 = 0.48829
_BLACKMAN_A2 = 0.14128
_BLACKMAN_A3 = 0.01168


def as_complex_iq(x: torch.Tensor) -> tuple[torch.Tensor, bool, bool]:
    """Normalize ``(N,)``, ``(B, N)``, ``(2, N)``, or ``(B, 2, N)`` tensors to ``(B, N)`` complex."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")
    if torch.is_complex(x):
        if x.ndim == 1:
            return x.unsqueeze(0), True, False
        if x.ndim == _TWO_DIM:
            return x, False, False
        raise ValueError(f"Complex IQ tensor must have shape (N,) or (B, N), got {tuple(x.shape)}")

    if x.ndim == _TWO_DIM and x.shape[0] == _IQ_CHANNELS:
        return torch.complex(x[0], x[1]).unsqueeze(0), True, True
    if x.ndim == _THREE_DIM and x.shape[1] == _IQ_CHANNELS:
        return torch.complex(x[:, 0], x[:, 1]), False, True
    raise ValueError(f"Real IQ tensor must have shape (2, N) or (B, 2, N), got {tuple(x.shape)}")


def as_real_iq(x: torch.Tensor, *, was_1d: bool, was_real_channels: bool) -> torch.Tensor:
    """Restore the original tensor rank and real/complex IQ layout."""
    out = torch.stack((x.real, x.imag), dim=1) if was_real_channels else x
    return out.squeeze(0) if was_1d else out


def _as_batch_param(
    val: float | torch.Tensor | Sequence[float],
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype)
        if t.ndim == 0:
            return t.expand(batch_size, 1)
        if t.shape == (batch_size,):
            return t.unsqueeze(1)
        if t.shape == (batch_size, 1):
            return t
        raise ValueError(f"Expected scalar or shape ({batch_size},) parameter, got {tuple(t.shape)}")
    if isinstance(val, (list, tuple, np.ndarray)):
        return _as_batch_param(torch.as_tensor(val), batch_size, device=device, dtype=dtype)
    return torch.full((batch_size, 1), float(val), device=device, dtype=dtype)


def _randn_like_device(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if generator is None or generator.device == device:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return torch.randn(shape, device=generator.device, dtype=dtype, generator=generator).to(device=device)


def _blackmanharris_window(length: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if length <= 1:
        return torch.ones(max(1, length), device=device, dtype=dtype)
    n = torch.arange(length, device=device, dtype=dtype)
    denom = float(length - 1)
    arg = 2.0 * math.pi * n / denom
    return _BLACKMAN_A0 - _BLACKMAN_A1 * torch.cos(arg) + _BLACKMAN_A2 * torch.cos(2.0 * arg) - _BLACKMAN_A3 * torch.cos(3.0 * arg)


def _power_renorm_factor(input_power: torch.Tensor, output_power: torch.Tensor, rel_floor: float = 1e-9) -> torch.Tensor:
    tiny = torch.finfo(input_power.dtype).tiny
    valid = (output_power > tiny) & (output_power >= rel_floor * input_power)
    safe_out = torch.where(valid, output_power, torch.ones_like(output_power))
    return torch.where(valid, input_power / safe_out, torch.ones_like(output_power))


def torch_nonlinear_amplifier(
    x: torch.Tensor,
    *,
    gain: float | torch.Tensor = 1.0,
    psat_backoff: float | torch.Tensor = 10.0,
    phi_max: float | torch.Tensor = 0.1,
    phi_slope: float | torch.Tensor = 0.01,
    auto_scale: bool = True,
) -> torch.Tensor:
    """Apply batched memoryless AM/AM + AM/PM tanh PA distortion on CPU, CUDA, or MPS."""
    z, was_1d, was_real = as_complex_iq(x)
    batch_size, n = z.shape
    if n == 0:
        return x.clone()

    real_dtype = z.real.dtype
    gain_t = _as_batch_param(gain, batch_size, device=z.device, dtype=real_dtype)
    backoff_t = _as_batch_param(psat_backoff, batch_size, device=z.device, dtype=real_dtype)
    phi_max_t = _as_batch_param(phi_max, batch_size, device=z.device, dtype=real_dtype)
    phi_slope_t = torch.abs(_as_batch_param(phi_slope, batch_size, device=z.device, dtype=real_dtype))

    mag = torch.abs(z)
    phase = torch.angle(z)
    in_power = mag * mag
    mean_power = torch.mean(in_power, dim=-1, keepdim=True)
    active = mean_power > 0

    safe_mean = torch.where(active, mean_power, torch.ones_like(mean_power))
    psat = safe_mean * backoff_t
    scale_factor = psat / gain_t
    out_power = psat * torch.tanh(in_power / scale_factor)
    out_mag = torch.sqrt(torch.clamp(out_power, min=0.0))

    use_pm = (phi_max_t != 0.0) & (phi_slope_t != 0.0)
    safe_slope = torch.where(use_pm, phi_slope_t, torch.ones_like(phi_slope_t))
    phi_shift = torch.where(
        use_pm,
        0.5 * phi_max_t * (torch.tanh((in_power - scale_factor) / safe_slope) + 1.0),
        torch.zeros_like(in_power),
    )

    amp = out_mag * torch.exp(1j * (phase + phi_shift))
    amp = torch.where(active.expand_as(amp), amp, z)

    if auto_scale:
        win = _blackmanharris_window(n, device=z.device, dtype=real_dtype).unsqueeze(0)
        in_peak = torch.amax(torch.abs(torch.fft.fft(z * win, dim=-1)), dim=-1, keepdim=True)
        out_peak = torch.amax(torch.abs(torch.fft.fft(amp * win, dim=-1)), dim=-1, keepdim=True)
        amp = amp * _power_renorm_factor(in_peak, out_peak)

    return as_real_iq(amp.to(dtype=z.dtype), was_1d=was_1d, was_real_channels=was_real)


def torch_iq_imbalance(
    x: torch.Tensor,
    *,
    amplitude_imbalance_db: float | torch.Tensor = 0.0,
    phase_imbalance_rad: float | torch.Tensor = 0.0,
    dc_offset_db: float | torch.Tensor = -60.0,
    dc_offset_phase_rad: float | torch.Tensor = 0.0,
    noise_power_db: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply batched I/Q gain imbalance, quadrature skew, and additive DC offset."""
    z, was_1d, was_real = as_complex_iq(x)
    batch_size, n = z.shape
    if n == 0:
        return x.clone()

    real_dtype = z.real.dtype
    amp_db_t = _as_batch_param(amplitude_imbalance_db, batch_size, device=z.device, dtype=real_dtype)
    phase_imb_t = _as_batch_param(phase_imbalance_rad, batch_size, device=z.device, dtype=real_dtype)
    dc_db_t = _as_batch_param(dc_offset_db, batch_size, device=z.device, dtype=real_dtype)
    dc_phase_t = _as_batch_param(dc_offset_phase_rad, batch_size, device=z.device, dtype=real_dtype)

    i_gain = torch.pow(10.0, amp_db_t / 40.0)
    q_gain = torch.pow(10.0, -amp_db_t / 40.0)
    skewed = torch.complex(i_gain * z.real, q_gain * z.imag)

    half_phi = 0.5 * phase_imb_t
    y = skewed.real.to(dtype=z.dtype) * torch.exp(-1j * half_phi) + skewed.imag.to(dtype=z.dtype) * torch.exp(1j * (0.5 * math.pi + half_phi))

    if noise_power_db is not None:
        np_db_t = _as_batch_param(noise_power_db, batch_size, device=z.device, dtype=real_dtype)
        noise_floor_db = np_db_t + 10.0 * math.log10(float(n))
    else:
        fft_mag = torch.abs(torch.fft.fft(y, dim=-1))
        avg_len = max(1, n // 8)
        if avg_len % 2 == 0:
            avg_len += 1
        if n > avg_len:
            kernel = torch.full((1, 1, avg_len), 1.0 / float(avg_len), device=z.device, dtype=real_dtype)
            smoothed = F.conv1d(fft_mag.unsqueeze(1), kernel, padding=0).squeeze(1)
            floor_lin = torch.quantile(smoothed, 0.25, dim=-1, keepdim=True)
        else:
            floor_lin = torch.quantile(fft_mag, 0.25, dim=-1, keepdim=True)
        tiny = torch.finfo(real_dtype).tiny
        noise_floor_db = 20.0 * torch.log10(torch.clamp(floor_lin, min=tiny))

    dc_tone_max_db = 20.0 * math.log10(float(n))
    gain_change_db = (noise_floor_db - dc_tone_max_db) + dc_db_t
    dc_gain = torch.pow(10.0, gain_change_db / 20.0)
    dc_vec = dc_gain.to(dtype=z.dtype) * torch.exp(1j * dc_phase_t)
    y = y + dc_vec

    return as_real_iq(y.to(dtype=z.dtype), was_1d=was_1d, was_real_channels=was_real)


def torch_carrier_phase_noise(
    x: torch.Tensor,
    *,
    phase_noise_degrees: float | torch.Tensor = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply batched zero-mean Gaussian LO phase jitter."""
    z, was_1d, was_real = as_complex_iq(x)
    batch_size, n = z.shape
    if n == 0:
        return x.clone()

    real_dtype = z.real.dtype
    std_deg = _as_batch_param(phase_noise_degrees, batch_size, device=z.device, dtype=real_dtype)
    eps = _randn_like_device((batch_size, n), device=z.device, dtype=real_dtype, generator=generator)
    phi = eps * std_deg * (math.pi / 180.0)
    y = z * torch.exp(1j * phi)
    return as_real_iq(y.to(dtype=z.dtype), was_1d=was_1d, was_real_channels=was_real)


def torch_carrier_frequency_drift(
    x: torch.Tensor,
    *,
    drift_ppm: float | torch.Tensor = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply batched Brownian carrier frequency drift."""
    z, was_1d, was_real = as_complex_iq(x)
    batch_size, n = z.shape
    if n == 0:
        return x.clone()

    real_dtype = z.real.dtype
    std_ppm = _as_batch_param(drift_ppm, batch_size, device=z.device, dtype=real_dtype) * 1e-6
    delta_f = _randn_like_device((batch_size, n), device=z.device, dtype=real_dtype, generator=generator) * std_ppm
    phase = 2.0 * math.pi * torch.cumsum(delta_f, dim=-1)
    y = z * torch.exp(1j * phase)
    return as_real_iq(y.to(dtype=z.dtype), was_1d=was_1d, was_real_channels=was_real)


def _complex_causal_conv1d_batched(z: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """Convolve ``z: (B, N)`` with per-item complex FIR ``taps: (B, K)`` using real ``F.conv1d``."""
    batch_size, n = z.shape
    k = taps.shape[1]
    pad = k - 1
    xr = F.pad(z.real, (pad, 0)).unsqueeze(0)
    xi = F.pad(z.imag, (pad, 0)).unsqueeze(0)
    hr = torch.flip(taps.real, dims=(-1,)).unsqueeze(1)
    hi = torch.flip(taps.imag, dims=(-1,)).unsqueeze(1)
    yr = F.conv1d(xr, hr, groups=batch_size) - F.conv1d(xi, hi, groups=batch_size)
    yi = F.conv1d(xr, hi, groups=batch_size) + F.conv1d(xi, hr, groups=batch_size)
    out = torch.complex(yr.squeeze(0), yi.squeeze(0))
    return out[:, :n]


def torch_fading(
    x: torch.Tensor,
    *,
    coherence_bandwidth: float = 0.1,
    power_delay_profile: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply batched Rayleigh multipath fading compatible with CPU, CUDA, and MPS."""
    if coherence_bandwidth <= 0.0:
        raise ValueError("coherence_bandwidth must be positive")

    z, was_1d, was_real = as_complex_iq(x)
    batch_size, n = z.shape
    if n == 0:
        return x.clone()

    real_dtype = z.real.dtype
    pdp = torch.tensor([1.0, 0.5, 0.25], device=z.device, dtype=real_dtype) if power_delay_profile is None else torch.as_tensor(power_delay_profile, device=z.device, dtype=real_dtype).reshape(-1)
    if pdp.numel() == 0:
        raise ValueError("power_delay_profile must not be empty")

    num_taps = max(1, math.ceil(1.0 / float(coherence_bandwidth)))
    taps_r = _randn_like_device((batch_size, num_taps), device=z.device, dtype=real_dtype, generator=generator)
    taps_i = _randn_like_device((batch_size, num_taps), device=z.device, dtype=real_dtype, generator=generator)

    if pdp.numel() == 1:
        weights = pdp.expand(num_taps)
    else:
        pos = torch.linspace(0.0, float(pdp.numel() - 1), num_taps, device=z.device, dtype=real_dtype)
        lo = torch.floor(pos).long()
        hi = torch.clamp(lo + 1, max=pdp.numel() - 1)
        frac = pos - lo.to(dtype=real_dtype)
        weights = pdp[lo] * (1.0 - frac) + pdp[hi] * frac
    amp_weights = torch.sqrt(torch.clamp(weights, min=0.0)).unsqueeze(0)
    taps = torch.complex(taps_r * amp_weights, taps_i * amp_weights)

    in_power = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    y = _complex_causal_conv1d_batched(z, taps)
    out_power = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    y = y * _power_renorm_factor(in_power, out_power)
    return as_real_iq(y.to(dtype=z.dtype), was_1d=was_1d, was_real_channels=was_real)


def torch_awgn(
    x: torch.Tensor,
    *,
    snr_db: float | torch.Tensor | None = None,
    noise_power_db: float | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add batched complex AWGN targeting either ``snr_db`` or absolute ``noise_power_db``."""
    if (snr_db is None) == (noise_power_db is None):
        raise ValueError("Specify exactly one of snr_db or noise_power_db")

    z, was_1d, was_real = as_complex_iq(x)
    batch_size, n = z.shape
    if n == 0:
        return x.clone()

    real_dtype = z.real.dtype
    if snr_db is not None:
        snr_t = _as_batch_param(snr_db, batch_size, device=z.device, dtype=real_dtype)
        sig_power = torch.mean(z.real * z.real + z.imag * z.imag, dim=-1, keepdim=True)
        noise_power = torch.clamp(sig_power, min=1e-12) * torch.pow(10.0, -snr_t / 10.0)
    else:
        np_t = _as_batch_param(noise_power_db, batch_size, device=z.device, dtype=real_dtype)
        noise_power = torch.pow(10.0, np_t / 10.0)

    noise_std = torch.sqrt(0.5 * noise_power)
    nr = _randn_like_device((batch_size, n), device=z.device, dtype=real_dtype, generator=generator)
    ni = _randn_like_device((batch_size, n), device=z.device, dtype=real_dtype, generator=generator)
    y = z + torch.complex(noise_std * nr, noise_std * ni)
    return as_real_iq(y.to(dtype=z.dtype), was_1d=was_1d, was_real_channels=was_real)
