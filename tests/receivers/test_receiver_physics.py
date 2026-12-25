"""Receiver chain against rated quantities: P1dB, IP3, IP2, phase-noise mask, thermal noise, converter codes, delays."""

# ruff: noqa: INP001 - the directory has no __init__.py, like its other test

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal as sp_signal

from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.frontend_impairments import (
    OOBBurstSpec,
    RFLimiterConfig,
    apply_wideband_lna_with_oob,
)
from torchsig.receivers.power import dbm_to_watts

FS = 2e6
# Nothing but the stage under test: linear amplifier, no AGC, a converter far from its limits and next to no noise
CLEAN = {"agc_enabled": False, "lna_p1db_dbm": 60.0, "lna_phi_max_rad": 0.0, "adc_full_scale_dbm": 20.0, "adc_bits": 24, "noise_temp_k": 1e-6}


def _receive(x: np.ndarray, **options: object) -> np.ndarray:
    return ReceiverChain(ReceiverConfig("r", 1e9, FS, **{**CLEAN, **options})).process(x).iq


def _db(power: float) -> float:
    return 10.0 * math.log10(power)


def _lna(x: np.ndarray, **options: float) -> np.ndarray:
    return apply_wideband_lna_with_oob(x, 1e6, lna_gain_db=20.0, lna_phi_max_rad=0.0, **options)[0]


def _tones(level_dbm: float, bins: tuple[int, ...], n: int = 4096) -> np.ndarray:
    return math.sqrt(dbm_to_watts(level_dbm)) * np.exp(2j * np.pi * np.outer(bins, np.arange(n)) / n).sum(axis=0)


def test_gain_is_down_one_db_at_the_rated_input_level() -> None:
    for level, expected in ((-15.0, 19.0), (-45.0, 20.0)):
        out = _db(np.mean(np.abs(_lna(_tones(level, (400,)), lna_p1db_dbm=-15.0)) ** 2)) + 30.0
        assert out - level == pytest.approx(expected, abs=0.01)


def test_input_ip3_of_the_tanh_law() -> None:
    """``tanh(x) = x - x^3/3``: envelope tones of amplitude ``A`` give a product ``A^3/3``, equal to ``A`` at ``sqrt(3)``; P1dB is at 0.612465."""
    spec = np.abs(np.fft.fft(_lna(_tones(-45.0, (8, 20)), lna_p1db_dbm=-15.0)) / 4096) ** 2
    ip3 = -45.0 + 0.5 * _db(spec[8] / spec[32])
    assert ip3 == pytest.approx(-15.0 + 20.0 * math.log10(math.sqrt(3.0) / 0.612465), abs=0.05)


def test_second_order_products_meet_the_rated_ip2() -> None:
    """Equal tones at ``P``: the difference-frequency product is ``IIP2 - P`` below each tone."""
    x = _tones(-45.0, (8, 20))
    spec = np.abs(np.fft.fft(_lna(x, lna_p1db_dbm=60.0, lna_iip2_dbm=10.0)) / 4096) ** 2
    assert _db(spec[8] / (spec[12] + spec[-12])) == pytest.approx(55.0, abs=0.1)


@pytest.mark.parametrize("mask", [(-85.0, -105.0, -120.0), (-60.0, -90.0, -120.0), (-80.0, -85.0, -110.0)])
def test_phase_noise_psd_meets_the_mask(mask: tuple[float, float, float]) -> None:
    """``S_phi`` over positive and negative offsets equals ``L(f)`` [dBc/Hz] at 1, 10 and 100 kHz."""
    y = _receive(np.full(1 << 19, 1e-2, dtype=complex), phase_noise_psd_dbc_hz=mask)
    f, psd = sp_signal.welch(np.unwrap(np.angle(y)), FS, nperseg=1 << 14, return_onesided=False)
    for offset, level in zip((1e3, 1e4, 1e5), mask, strict=True):
        near = (f > 0.9 * offset) & (f < 1.1 * offset)
        assert _db(np.mean(psd[near] * (f[near] / offset) ** 2)) == pytest.approx(level, abs=1.8)


def test_phase_noise_mask_that_no_oscillator_model_fits_is_rejected() -> None:
    with pytest.raises(ValueError, match="phase"):
        _receive(np.ones(64, dtype=complex), phase_noise_psd_dbc_hz=(-120.0, -80.0, -120.0))


def test_shared_oscillator_gives_equal_phase_noise() -> None:
    def phase(receiver_id: str, **options: object) -> np.ndarray:
        cfg = ReceiverConfig(receiver_id, 1e9, FS, phase_noise_psd_dbc_hz=(-85.0, -105.0, -120.0), **{**CLEAN, **options})
        return np.diff(np.unwrap(np.angle(ReceiverChain(cfg).process(np.full(20_000, 1e-2, dtype=complex)).iq)))

    assert np.corrcoef(phase("a", lo_seed=5), phase("b", lo_seed=5))[0, 1] > 0.999
    assert abs(np.corrcoef(phase("a"), phase("b"))[0, 1]) < 0.05


def test_noise_floor_is_ktbfg() -> None:
    y = _receive(np.zeros(1 << 18, dtype=complex), noise_temp_k=290.0, noise_figure_db=5.0, lna_gain_db=20.0, adc_full_scale_dbm=-60.0)
    assert _db(np.mean(np.abs(y) ** 2)) - 60.0 == pytest.approx(_db(1.380649e-23 * 290.0 * FS * 1e3) + 25.0, abs=0.05)


@pytest.mark.parametrize("bits", [2, 8, 12])
def test_converter_codes_and_quantisation_noise(bits: int) -> None:
    """``2^bits`` two's-complement codes from -1 to 1 - LSB, and 6.02 bits + 1.76 dB for a full-scale sine."""
    z = 0.999 * np.exp(2j * np.pi * 0.138196601 * np.arange(100_000))
    options = {"adc_full_scale_dbm": 0.0, "adc_bits": bits, "noise_temp_k": 1e-9}
    step = 2.0 ** (1 - bits)
    codes = np.unique(_receive(1.1 * z * math.sqrt(dbm_to_watts(-20.0)), **options).real)
    assert (codes[0], codes[-1]) == (-1.0, 1.0 - step)
    if bits <= 8:
        assert codes.size == 2**bits
    if bits > 2:
        error = _receive(z * math.sqrt(dbm_to_watts(-20.0)), **options) - z
        assert -_db(np.mean(np.abs(error) ** 2)) == pytest.approx(6.02 * bits + 1.76, abs=0.8)


@pytest.mark.parametrize("profile", ["saw_usrp_b205", "butter_if"])
def test_if_filter_has_unit_gain_at_the_carrier(profile: str) -> None:
    y = _receive(np.full(4000, 1e-2, dtype=complex), if_filter_profile=profile, if_ripple_db=0.0)
    ref = _receive(np.full(4000, 1e-2, dtype=complex))
    assert _db(np.mean(np.abs(y[2000:]) ** 2) / np.mean(np.abs(ref[2000:]) ** 2)) == pytest.approx(0.0, abs=0.05)


def test_declared_group_delay_is_the_measured_one() -> None:
    """A fast clock delays by its offset and the interpolator latency; a drift of 40 ppm must also stretch the tone."""
    n, tone = 1 << 14, 0.3e6
    x = 1e-2 * np.exp(2j * np.pi * tone * np.arange(n) / FS)
    for options in ({}, {"clock_offset_s": 1.7e-6}, {"clock_offset_s": 1.7e-6, "clock_drift_ppb": 40_000.0}):
        cfg = ReceiverConfig("r", 1e9, FS, couple_clock_to_lo=False, **{**CLEAN, **options})
        chain = ReceiverChain(cfg)
        y = chain.process(x).iq
        t = np.arange(n) / FS
        drift = options.get("clock_drift_ppb", 0.0) * 1e-9
        delay = chain.group_delay_s + options.get("clock_offset_s", 0.0) + drift * t
        err = np.angle(y[200:] * np.exp(-2j * np.pi * tone * (t - delay))[200:])
        assert np.max(np.abs(err)) < 2e-3


def test_block_size_does_not_change_the_output() -> None:
    """Limiter diode charge, out-of-band bursts, phase noise, clock drift and filters all carry over between calls."""
    cfg = ReceiverConfig(
        "r", 1e9, FS, clock_offset_s=1e-6, clock_drift_ppb=500.0, phase_noise_psd_dbc_hz=(-85.0, -105.0, -120.0), if_filter_profile="saw_usrp_b205",
        limiter_config=RFLimiterConfig(enabled=True, threshold_dbm=-40.0), oob_bursts=(OOBBurstSpec("b", 2e-4, 4e-4, -10.0, modulation="burst_noise"),), adc_bits=16,
    )
    rng = np.random.default_rng(2)
    x = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) * 2e-3
    whole = ReceiverChain(cfg).process(x).iq
    chain = ReceiverChain(cfg)
    parts = np.concatenate([chain.process(x[i : i + 333], start_sample=i).iq for i in range(0, x.size, 333)])
    np.testing.assert_allclose(parts, whole, atol=1e-4)
    assert np.mean(np.abs(whole)) > 0.01


def test_dither_does_not_depend_on_the_block_size_behind_a_decimator() -> None:
    cfg = ReceiverConfig("r", 1e9, FS, frontend_rate_hz=1.5 * FS, adc_bits=8, adc_dither_lsb=1.0)
    x = 1e-3 * np.exp(2j * np.pi * 0.01 * np.arange(6000))
    whole = ReceiverChain(cfg).process(x).iq
    chain = ReceiverChain(cfg)
    parts = np.concatenate([chain.process(x[i : i + 335], start_sample=i).iq for i in range(0, x.size, 335)])
    np.testing.assert_array_equal(parts, whole)
