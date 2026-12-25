"""Bluetooth LE direction finding with the constant tone extension, and phase-based ranging over many channels.

Direction finding follows Core Specification 5.4 Vol 6 Part A 5 and Part B 2.5: a CTE has a 4 us guard period, an 8 us
reference period sampled once per microsecond on the first antenna, then alternating switch and sample slots of 1 or 2 us
that step through the antenna pattern (its first element is the reference antenna).

Phase-based ranging uses the two-way tone-phase principle of Bluetooth Channel Sounding (Core Specification 6.0): each side
measures the other's tone on every channel with the oscillator it transmits with, so unknown oscillator phases cancel in the
product. Only the measurement principle is modelled, not the Channel Sounding packets, schedule or security.
"""

from __future__ import annotations

import numpy as np

__all__ = ["CS_CHANNELS_HZ", "cte_angle", "cte_phasors", "phase_range", "switch_antennas"]

_SPEED_OF_LIGHT = 299792458.0
_GUARD_US, _REFERENCE_US = 4, 8
_EXCLUDED_CS_CHANNELS = (0, 1, 23, 24, 25, 77, 78)  # near the primary advertising channels and band edges
CS_CHANNELS_HZ = np.array([2402e6 + 1e6 * k for k in range(79) if k not in _EXCLUDED_CS_CHANNELS])


def _slots(cte_us: int, slot_us: int) -> int:
    if slot_us not in (1, 2):
        raise ValueError("slot_us must be 1 or 2")
    if cte_us % 8 or not 16 <= cte_us <= 160:  # noqa: PLR2004
        raise ValueError("cte_us must be 16-160 in steps of 8")
    return (cte_us - _GUARD_US - _REFERENCE_US) // (2 * slot_us)


def switch_antennas(signals: np.ndarray, sample_rate_hz: float, cte_start_sample: float, cte_us: int, pattern: list[int], *, slot_us: int = 2) -> np.ndarray:
    """One-receiver view of an antenna array: ``signals`` ``(antennas, N)`` through an RF switch driven by ``pattern``.

    For angle of departure use it with ``signals[a]`` as the waveform received from transmit antenna ``a``. Switching is
    instantaneous at the middle of each switch slot.
    """
    x = np.atleast_2d(signals)
    t_us = (np.arange(x.shape[1]) - cte_start_sample) / sample_rate_hz * 1e6 - (_GUARD_US + _REFERENCE_US)
    slots = _slots(cte_us, slot_us)
    index = np.floor((t_us - 0.5 * slot_us) / (2 * slot_us)).astype(np.int64)  # sample slot in force, -1 before the first
    order = np.array(pattern)[(np.arange(slots) + 1) % len(pattern)]
    antenna = np.where((index >= 0) & (index < slots), order[np.clip(index, 0, slots - 1)], pattern[0])
    return x[antenna, np.arange(x.shape[1])]


def cte_phasors(iq: np.ndarray, sample_rate_hz: float, cte_start_sample: float, cte_us: int, *, slot_us: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Carrier-corrected phasors ``(reference samples, sample slots)`` of a CTE in switched ``iq``.

    The tone frequency (modulation deviation plus carrier error) is estimated on the reference period and removed, with
    phase zero at the middle of the reference period.
    """
    slots = _slots(cte_us, slot_us)
    t_ref = _GUARD_US + 0.5 + np.arange(_REFERENCE_US)
    t_slot = _GUARD_US + _REFERENCE_US + 2 * slot_us * np.arange(slots) + 1.5 * slot_us
    width = max(1, int(0.5e-6 * sample_rate_hz))
    offsets = (np.arange(width) - (width - 1) / 2) / sample_rate_hz * 1e6

    def read(t_us: np.ndarray) -> np.ndarray:
        at = np.round(cte_start_sample + (t_us[..., None] + offsets) * 1e-6 * sample_rate_hz).astype(np.int64)
        return iq[at]

    # The LE 2M tone sits at 500 kHz plus the carrier error, so a coarse estimate over 0.25 us (unambiguous to 2 MHz) precedes
    # the one over the 1 us sample spacing.
    lag = max(1, int(0.25e-6 * sample_rate_hz))
    first, last = (round(cte_start_sample + t * 1e-6 * sample_rate_hz) for t in (_GUARD_US, _GUARD_US + _REFERENCE_US))
    period = iq[first:last]
    step = float(np.angle(np.sum(period[lag:] * np.conj(period[:-lag])))) / (lag / sample_rate_hz * 1e6)  # rad per microsecond
    middle = _GUARD_US + _REFERENCE_US / 2

    def correct(t_us: np.ndarray, rate: float) -> np.ndarray:
        return (read(t_us) * np.exp(-1j * rate * (t_us[..., None] + offsets - middle))).mean(axis=-1)

    ref = correct(t_ref, step)
    step += float(np.angle(np.sum(ref[1:] * np.conj(ref[:-1]))))
    ref = correct(t_ref, step)
    step += float(np.polyfit(t_ref, np.unwrap(np.angle(ref)), 1)[0])
    return correct(t_ref, step), correct(t_slot, step)


def cte_angle(
    iq: np.ndarray, sample_rate_hz: float, cte_start_sample: float, cte_us: int, pattern: list[int], spacing_m: float, center_hz: float, *, slot_us: int = 2
) -> float:
    """Angle from broadside (rad) of a uniform linear array, from switched CTE samples.

    Element ``k`` sits at ``k * spacing_m``; positive angles are towards higher elements. The residual tone frequency is
    fitted jointly on repeated visits to the same element, then the angle maximises the coherent sum over the pattern.
    Assumes one dominant path; unambiguous for spacing up to half a wavelength.
    """
    ref, slots = cte_phasors(iq, sample_rate_hz, cte_start_sample, cte_us, slot_us=slot_us)
    elements = np.concatenate([[pattern[0]], np.array(pattern)[(np.arange(slots.size) + 1) % len(pattern)]])
    t_us = np.concatenate([[0.0], _REFERENCE_US / 2 + 2 * slot_us * np.arange(slots.size) + 1.5 * slot_us])
    z = np.concatenate([[ref.mean()], slots])
    z = z / np.abs(z)
    k = 2 * np.pi * center_hz * spacing_m / _SPEED_OF_LIGHT
    sines, rates = np.linspace(-1, 1, 721), 2 * np.pi * np.linspace(-0.01, 0.01, 81)  # residual within 10 kHz
    for _ in range(4):
        score = np.abs(np.exp(-1j * k * np.outer(sines, elements)) @ (z[:, None] * np.exp(-1j * np.outer(t_us, rates))))
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        ds, dr = sines[1] - sines[0], rates[1] - rates[0]
        sines = np.clip(np.linspace(sines[i] - ds, sines[i] + ds, 41), -1, 1)
        rates = np.linspace(rates[j] - dr, rates[j] + dr, 41)
    return float(np.arcsin(sines[len(sines) // 2]))


def phase_range(freq_hz: np.ndarray, two_way: np.ndarray, *, max_range_m: float | None = None) -> float:
    """Distance (m) from two-way tone products ``H(f)^2 = exp(-4j pi f d / c)`` measured on the channels ``freq_hz``.

    ``two_way`` is the product of the phasors measured by initiator and reflector. Finds the delay maximising the
    coherent sum over the (possibly gapped) channel set; unambiguous over ``c / (2 * spacing)``, 150 m for 1 MHz spacing.
    With multipath it returns the strongest path, not the first.
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    z = np.asarray(two_way, dtype=np.complex128)
    if f.size < 2 or f.shape != z.shape:  # noqa: PLR2004
        raise ValueError("need at least two channels with one phasor each")
    limit = _SPEED_OF_LIGHT / (2 * np.min(np.diff(np.sort(f)))) if max_range_m is None else max_range_m
    f0 = f.mean()
    step = _SPEED_OF_LIGHT / (2 * np.ptp(f)) / 8
    grid = np.arange(0.0, limit, step)
    for _ in range(4):
        score = np.abs(np.exp(4j * np.pi * np.outer(grid, f - f0) / _SPEED_OF_LIGHT) @ z)
        best = float(grid[int(np.argmax(score))])
        step /= 10
        grid = best + step * np.arange(-10, 11)
    return best
