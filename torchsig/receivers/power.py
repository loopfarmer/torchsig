"""Power reference planes, physical RF unit conversions, and link-budget helpers."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np

__all__ = [
    "C_LIGHT_MPS",
    "K_BOLTZMANN",
    "PowerPlane",
    "dbm_to_watts",
    "eirp_fspl_rx_power_watts",
    "iq_dbfs",
    "iq_power_dbm",
    "pfd_to_rx_power_watts",
    "scale_iq_to_power_watts",
    "thermal_noise_power_watts",
    "watts_to_dbm",
]

K_BOLTZMANN = 1.380649e-23
C_LIGHT_MPS = 299792458.0


class PowerPlane(str, Enum):
    """Explicit physical plane represented by complex baseband samples."""

    CONDUCTED_TX = "conducted_tx"
    ANTENNA_PORT = "antenna_port"
    POST_AGC_BASEBAND = "post_agc_baseband"
    ADC_DBFS = "adc_dbfs"


def dbm_to_watts(power_dbm: float) -> float:
    """Convert dBm to Watts."""
    return 10.0 ** ((float(power_dbm) - 30.0) / 10.0)


def watts_to_dbm(power_w: float, *, floor_dbm: float = -300.0) -> float:
    """Convert Watts to dBm cleanly with a numerical floor."""
    val = float(power_w)
    if val <= 0.0:
        return floor_dbm
    return max(floor_dbm, 10.0 * math.log10(val) + 30.0)


def pfd_to_rx_power_watts(pfd_w_m2: float, rx_gain_lin: float, freq_hz: float) -> float:
    """Available matched power at antenna port from incident power flux density S [W/m^2]."""
    if pfd_w_m2 < 0.0 or rx_gain_lin < 0.0 or freq_hz <= 0.0:
        raise ValueError("pfd_w_m2, rx_gain_lin must be non-negative and freq_hz positive")
    lam = C_LIGHT_MPS / float(freq_hz)
    effective_area = float(rx_gain_lin) * (lam * lam) / (4.0 * math.pi)
    return float(pfd_w_m2) * effective_area


def eirp_fspl_rx_power_watts(eirp_w: float, rx_gain_lin: float, distance_m: float, freq_hz: float) -> float:
    """Matched antenna-port power from EIRP [W] under free-space spreading over ``distance_m``."""
    if eirp_w < 0.0 or rx_gain_lin < 0.0 or distance_m <= 0.0 or freq_hz <= 0.0:
        raise ValueError("eirp_w/rx_gain_lin must be non-negative and distance_m/freq_hz positive")
    lam = C_LIGHT_MPS / float(freq_hz)
    path_gain = (lam / (4.0 * math.pi * float(distance_m))) ** 2
    return float(eirp_w) * float(rx_gain_lin) * path_gain


def thermal_noise_power_watts(
    bandwidth_hz: float,
    *,
    temp_k: float = 290.0,
    noise_figure_db: float = 5.0,
) -> float:
    """Return complex noise power k * T * B * F in Watts."""
    if bandwidth_hz <= 0.0 or temp_k < 0.0:
        raise ValueError("bandwidth_hz must be positive and temp_k non-negative")
    nf_lin = 10.0 ** (float(noise_figure_db) / 10.0)
    return K_BOLTZMANN * float(temp_k) * float(bandwidth_hz) * nf_lin


def scale_iq_to_power_watts(iq: np.ndarray, target_power_w: float) -> np.ndarray:
    """Scale complex IQ so mean(|x|^2) == ``target_power_w`` (where complex amplitude^2 is Watts)."""
    arr = np.asarray(iq, dtype=np.complex128)
    if target_power_w < 0.0:
        raise ValueError("target_power_w must be non-negative")
    if arr.size == 0 or target_power_w == 0.0:
        return np.zeros_like(arr, dtype=np.complex64)
    mean_p = float(np.mean(arr.real * arr.real + arr.imag * arr.imag))
    if mean_p <= 0.0:
        return arr.astype(np.complex64)
    scale = math.sqrt(float(target_power_w) / mean_p)
    return (arr * scale).astype(np.complex64)


def iq_power_dbm(iq: np.ndarray) -> float:
    """Mean power in dBm assuming ``|x|^2`` is Watts."""
    arr = np.asarray(iq)
    if arr.size == 0:
        return -300.0
    p_w = float(np.mean(arr.real.astype(np.float64) ** 2 + arr.imag.astype(np.float64) ** 2))
    return watts_to_dbm(p_w)


def iq_dbfs(iq: np.ndarray, *, full_scale_amplitude: float = 1.0) -> float:
    """Return full-scale power level dBFS relative to complex full-scale peak ``full_scale_amplitude``."""
    arr = np.asarray(iq)
    if arr.size == 0 or full_scale_amplitude <= 0.0:
        return -300.0
    p_fs = float(full_scale_amplitude) ** 2
    p = float(np.mean(arr.real.astype(np.float64) ** 2 + arr.imag.astype(np.float64) ** 2))
    if p <= 0.0:
        return -300.0
    return 10.0 * math.log10(p / p_fs)
