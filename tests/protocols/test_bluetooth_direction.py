
"""CTE angle finding and phase-based ranging checked against plane-wave and path-delay geometry."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.bluetooth.direction import CS_CHANNELS_HZ, cte_angle, cte_phasors, phase_range, switch_antennas
from torchsig.protocols.bluetooth.le_link import channel_center_hz, data_pdu
from torchsig.protocols.bluetooth.le_phy import LePacket, modulate_le, receive_le

C = 299792458.0
FS = 16e6
CHANNEL = 17
FC = channel_center_hz(CHANNEL)
SPACING = 0.05  # metres, below half a wavelength at 2.48 GHz


def _array_capture(angle: float, cte_us: int, cfo: float, pattern: list[int], slot_us: int, seed: int, noise: float, phy: str = "1M"):
    """Received packet with CTE at four elements (exact plane-wave phases) behind one switched receiver."""
    packet = LePacket(data_pdu(1, b"\x01\x02", cte_info=cte_us // 8 | (slot_us == 2) << 6), CHANNEL, access_address=0x71764129, phy=phy, cte_us=cte_us)
    iq = np.pad(modulate_le(packet, FS), (300, 100))
    n = np.arange(iq.size)
    rng = np.random.default_rng(seed)
    iq = iq * np.exp(2j * np.pi * cfo * n / FS)
    array = np.stack([iq * np.exp(2j * np.pi * FC * k * SPACING * np.sin(angle) / C) for k in range(4)])
    truth_start = 300 + (iq.size - 400) - cte_us * 1e-6 * FS
    switched = switch_antennas(array, FS, truth_start, cte_us, pattern, slot_us=slot_us)
    switched = switched + noise * (rng.normal(size=n.size) + 1j * rng.normal(size=n.size))
    rx = receive_le(switched, FS, CHANNEL, access_address=0x71764129, phy=phy)
    assert rx.crc_ok
    assert rx.cte_start_sample == pytest.approx(truth_start, abs=3)
    return switched, rx.cte_start_sample


@pytest.mark.parametrize("slot_us", [1, 2])
@pytest.mark.parametrize("angle_deg", [-60, -20, 0, 35, 55])
def test_cte_angle_recovers_direction(angle_deg, slot_us):
    pattern = [0, 1, 2, 3]
    x, start = _array_capture(np.deg2rad(angle_deg), 160, 40e3, pattern, slot_us, angle_deg % 7, 0.03)
    estimate = cte_angle(x, FS, start, 160, pattern, SPACING, FC, slot_us=slot_us)
    assert np.rad2deg(estimate) == pytest.approx(angle_deg, abs=1.5)


@pytest.mark.parametrize("cfo", [-60e3, 60e3])
def test_le_2m_tone_beyond_500_khz_is_not_aliased(cfo):
    """The 2M tone is 500 kHz plus the carrier error; reference and first-antenna slots must stay in phase."""
    pattern = [0, 1, 2, 3]
    x, start = _array_capture(np.deg2rad(35), 160, cfo, pattern, 2, 1, 0.03, "2M")
    ref, slots = cte_phasors(x, FS, start, 160, slot_us=2)
    assert np.abs(ref).mean() == pytest.approx(1.0, abs=0.03)
    assert abs(np.angle(slots[3] * np.conj(ref.mean()))) < 0.3  # the fourth slot is back on the reference antenna
    assert np.rad2deg(cte_angle(x, FS, start, 160, pattern, SPACING, FC)) == pytest.approx(35, abs=1.0)


@pytest.mark.parametrize(("slot_us", "first_slot"), [(1, 13), (2, 14)])
def test_antenna_switch_timing(slot_us, first_slot):
    """Vol 6 Part B 2.5.1: 4 us guard and 8 us reference on the first antenna, then switch slot, sample slot, ..."""
    x = switch_antennas(np.arange(3)[:, None] * np.ones((3, 1700)), 10e6, 50, 160, [2, 0, 1], slot_us=slot_us).real
    at = lambda t_us: x[50 + round(10 * t_us)]
    assert np.all(x[: 50 + 120] == 2)
    middles = first_slot + slot_us / 2 + 2 * slot_us * np.arange(6)
    assert [at(t) for t in middles] == [0, 1, 2, 0, 1, 2]
    assert [at(t - 0.45 * slot_us) for t in middles] == [at(t + 0.45 * slot_us) for t in middles]


def test_cte_slot_counts():
    """(CTE - 12 us) / slot pair duration samples: 74 with 1 us slots and 37 with 2 us slots in a 160 us CTE."""
    x, start = _array_capture(0.0, 160, 0.0, [0, 1], 1, 0, 0.001)
    ref, slots = cte_phasors(x, FS, start, 160, slot_us=1)
    assert (ref.size, slots.size) == (8, 74)
    np.testing.assert_allclose(np.abs(ref), 1.0, atol=0.02)
    assert np.std(np.angle(slots * np.conj(ref.mean()))) < 0.1
    assert cte_phasors(x, FS, start, 160, slot_us=2)[1].size == 37


def test_phase_range_cancels_oscillator_phases():
    """Random oscillator phases per hop cancel in the two-way product; noise error follows the bandwidth bound."""
    rng = np.random.default_rng(2)
    f = CS_CHANNELS_HZ
    assert f.size == 72
    errors = []
    for distance in np.linspace(0.5, 120.0, 25):
        one_way = np.exp(-2j * np.pi * f * distance / C)
        lo = rng.uniform(0, 2 * np.pi, (2, f.size))  # initiator and reflector oscillator phases
        noise = 0.05 * (rng.normal(size=(2, f.size)) + 1j * rng.normal(size=(2, f.size)))
        at_reflector = one_way * np.exp(1j * (lo[0] - lo[1])) + noise[0]
        at_initiator = one_way * np.exp(1j * (lo[1] - lo[0])) + noise[1]
        errors.append(phase_range(f, at_reflector * at_initiator) - distance)
    # Phase variance 2 * 0.05**2 per channel over the RMS bandwidth.
    bound = C / (4 * np.pi) * np.sqrt(2 * 0.05**2 / (f.size * np.var(f)))
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(bound, rel=0.45)
    assert np.abs(errors).max() < 0.05


def test_phase_range_aliases_at_half_wavelength_of_step():
    d = 10.0 + C / (2 * 1e6)
    assert phase_range(CS_CHANNELS_HZ, np.exp(-4j * np.pi * CS_CHANNELS_HZ * d / C)) == pytest.approx(10.0, abs=0.01)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="slot_us"):
        cte_phasors(np.zeros(10), FS, 0, 160, slot_us=3)
    with pytest.raises(ValueError, match="cte_us"):
        switch_antennas(np.zeros((2, 10)), FS, 0, 12, [0, 1])
    with pytest.raises(ValueError, match="two channels"):
        phase_range(np.array([1e9]), np.array([1.0]))
