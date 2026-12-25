"""Interference that stresses HRP UWB receivers: distance-reduction bursts on the STS and Wi-Fi 6E in channel 5.

The early-pulse model exists to test receiver robustness in simulation. It draws random polarities (no key knowledge), as
analysed by Singh et al., "Security analysis of IEEE 802.15.4z/HRP UWB time-of-flight distance measurement", ACM WiSec 2021,
and is meant to show that a receiver checking STS quality rejects the resulting early peak.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly, upfirdn

from torchsig.protocols.uwb.phy import HrpConfig, frame_layout, pulse_taps, sts_pulse_chips

__all__ = ["early_pulse_interference", "wifi6e_center_hz", "wifi6e_interference"]

_HE_SPACING_HZ = 78125.0
_HE_EDGE = {20: (122, 2), 40: (244, 3), 80: (500, 3), 160: (1012, 12)}  # largest used and smallest used subcarrier index


def early_pulse_interference(
    config: HrpConfig, psdu_len: int, advance_s: float, relative_db: float, seed: int, *, osr: int = 2, pulse_fraction: float = 0.25
) -> np.ndarray:
    """Random-polarity pulses over the STS that arrive ``advance_s`` before the genuine ones.

    Aligned with :func:`~torchsig.protocols.uwb.phy.modulate` output of the same format and length and in units of its
    STS pulse amplitude: add it to a frame built by ``upfirdn(pulse_taps(osr), chips, up=osr)``, or scale it like that
    frame. ``relative_db`` is the pulse amplitude ratio; a random ``pulse_fraction`` of the pulse positions is used.
    """
    if not config.sts_config:
        raise ValueError("the packet format has no STS")
    if not 0 < pulse_fraction <= 1:
        raise ValueError("pulse_fraction must be in (0, 1]")
    layout = frame_layout(config, psdu_len)
    rng = np.random.default_rng(seed)
    where = sts_pulse_chips(config, layout).ravel()
    chips = np.zeros(max(stop for _, stop in layout.values()))
    chips[where] = 10 ** (relative_db / 20) * rng.choice([-1.0, 1.0], where.size) * (rng.random(where.size) < pulse_fraction)
    out = upfirdn(pulse_taps(osr), chips, up=osr)
    shift = np.exp(2j * np.pi * np.fft.fftfreq(out.size, 1.0 / osr) * advance_s * 499.2e6)
    return np.fft.ifft(np.fft.fft(out) * shift)


def wifi6e_center_hz(channel: int) -> float:
    """Centre frequency of 6 GHz Wi-Fi channel number ``channel`` (IEEE 802.11ax 27.3.23.2: 5950 + 5 n MHz)."""
    if not 1 <= channel <= 233:  # noqa: PLR2004
        raise ValueError("6 GHz channel numbers are 1-233")
    return 5950e6 + 5e6 * channel


def wifi6e_interference(
    num_samples: int, sample_rate_hz: float, offset_hz: float, seed: int, *, bandwidth_mhz: int = 160, duty: float = 1.0, burst_s: float = 1e-3
) -> np.ndarray:
    """802.11ax-numerology OFDM (QPSK on 78.125 kHz subcarriers, 0.8 us guard) at ``offset_hz`` from the receiver centre.

    Bursts of ``burst_s`` repeat at duty cycle ``duty`` with a random start phase; power is one while a burst is on. A spectral and
    temporal stand-in only: it has no 802.11 preamble, pilots or coding.
    """
    if bandwidth_mhz not in _HE_EDGE:
        raise ValueError(f"bandwidth_mhz must be one of {sorted(_HE_EDGE)}")
    if not 0 < duty <= 1:
        raise ValueError("duty must be in (0, 1]")
    if abs(offset_hz) + bandwidth_mhz * 5e5 > sample_rate_hz / 2:
        raise ValueError("the Wi-Fi channel lies partly outside the sampled band")
    rng = np.random.default_rng(seed)
    high, low = _HE_EDGE[bandwidth_mhz]
    used = np.concatenate([np.arange(-high, -low + 1), np.arange(low, high + 1)])
    nfft = round(2 * bandwidth_mhz * 1e6 / _HE_SPACING_HZ)  # twice the channel width, leaving room for the resampler
    guard = nfft // 16
    native = nfft * _HE_SPACING_HZ
    symbols = int(np.ceil(num_samples / sample_rate_hz * native / (nfft + guard))) + 1
    grid = np.zeros((symbols, nfft), dtype=np.complex128)
    grid[:, used] = (rng.choice([-1.0, 1.0], (symbols, used.size)) + 1j * rng.choice([-1.0, 1.0], (symbols, used.size))) / np.sqrt(2 * used.size)
    body = np.fft.ifft(grid, axis=1) * nfft
    wave = np.concatenate([body[:, -guard:], body], axis=1).ravel()
    ratio = Fraction(sample_rate_hz / native).limit_denominator(1000)
    wave = resample_poly(wave, ratio.numerator, ratio.denominator)[:num_samples]
    t = np.arange(num_samples) / sample_rate_hz
    period = burst_s / duty
    on = (t + rng.random() * period) % period < burst_s
    return wave * on * np.exp(2j * np.pi * offset_hz * t)
