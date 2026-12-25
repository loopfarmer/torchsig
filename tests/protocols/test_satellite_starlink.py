"""Starlink Ku-band downlink against the values printed in Humphreys et al. (2023) and against orbital geometry."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.satellite import starlink_dl as sl
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory, WaveformSource
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import lla_to_ecef
from torchsig.world.orbits.constellations import starlink, visible_satellites
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path


def test_primary_sequence_is_the_published_m_sequence() -> None:
    """LFSR 1 + D^3 + D^7 from state (0, 0, 1, 1, 0, 1, 0), and the first eight printed phase steps."""
    pss = sl.starlink_pss()
    assert pss.shape == (1056,)
    state, bits = [0, 0, 1, 1, 0, 1, 0], []  # a_-1 ... a_-7
    for _ in range(127):
        bits.append(state[2] ^ state[6])
        state = [bits[-1], *state[:-1]]
    assert int("".join(map(str, [*bits, 0])), 2) == sl._Q_PSS
    steps = np.array([0, 1, 2, 1, 0, 1, 0, 1])
    printed = np.exp(1j * np.pi * (0.25 + 0.5 * steps))
    assert np.allclose(pss[160:168], printed)
    assert np.allclose(pss[160:288], -pss[32:160])  # first repetition inverted
    assert np.allclose(pss[:32], pss[128:160])
    for k in range(2, 8):
        assert np.allclose(pss[32 + 128 * k : 160 + 128 * k], pss[160:288])


def test_secondary_sequence_and_vacant_cells() -> None:
    sss = sl.starlink_sss()
    assert np.allclose(sss[2:10], 1j ** np.array([3, 0, 0, 0, 0, 2, 1, 1]))  # printed s_2 ... s_9
    assert np.flatnonzero(sss == 0).tolist() == [0, 1, 1022, 1023]
    cells = sl.starlink_frame_cells(3)
    assert cells is not None
    assert not cells[:, [0, 1, 1022, 1023]].any()
    assert np.allclose(cells[1], sss)
    assert np.allclose(np.abs(sl.starlink_edge_pilots()), 1.0)
    assert np.allclose(cells[2:, sl.STARLINK_EDGE_PILOTS], sl.starlink_edge_pilots())


def test_numerology_and_channel_plan() -> None:
    """Table II: 4.4 us symbols, 302 per frame, 68/15 us guard, 750 frames/s, 250 MHz spacing, 10 MHz guard bands."""
    src = sl.StarlinkSource(seed=1)
    assert isinstance(src, WaveformSource)
    frame = src.read(0, sl.STARLINK_FRAME_SAMPLES)
    assert sl.STARLINK_FRAME_SAMPLES * sl.STARLINK_FRAME_RATE_HZ == 240e6
    assert np.flatnonzero(np.abs(frame) > 0)[-1] + 1 == round(302 * 4.4e-6 * 240e6)
    assert round(68 / 15 * 240) == sl.STARLINK_FRAME_SAMPLES - 302 * 1056
    assert np.mean(np.abs(frame[: 302 * 1056]) ** 2) == pytest.approx(1.0, abs=0.01)
    centres = [sl.starlink_channel_hz(c) for c in range(1, 9)]
    assert np.allclose(centres, 10.7e9 + 117_187.5 + 0.25e9 * (np.arange(1, 9) - 0.5))
    spectrum = np.mean(np.abs(np.fft.fft(frame[: 302 * 1056 // 4096 * 4096].reshape(-1, 4096) * np.hanning(4096))) ** 2, axis=0)
    assert spectrum[[4094, 4095, 0, 1, 2]].max() < 0.1 * np.median(spectrum)  # mid-channel gutter: subcarriers 1022, 1023, 0, 1


def test_random_access_and_occupancy() -> None:
    src = sl.StarlinkSource(occupancy=0.5, seed=4)
    a = sl.STARLINK_FRAME_SAMPLES - 700
    whole = src.read(a, 3000)
    assert np.array_equal(np.concatenate([src.read(a, 900), src.read(a + 900, 2100)]), whole)
    present = [sl.starlink_frame_cells(m, occupancy=0.5, seed=4) is not None for m in range(60)]
    assert 15 < sum(present) < 45
    for m in range(3):
        assert bool(src.read(m * sl.STARLINK_FRAME_SAMPLES, 1000).any()) == present[m]


def test_cells_are_recovered_by_an_independent_ofdm_demodulator() -> None:
    m = 2
    x = sl.StarlinkSource(seed=5).read(m * sl.STARLINK_FRAME_SAMPLES, 302 * 1056).reshape(302, 1056)
    k = np.arange(1024)
    dft = np.exp(-2j * np.pi * np.outer(np.arange(1024), k) / 1024) / 32.0
    cells = sl.starlink_frame_cells(m, seed=5)
    assert cells is not None
    assert np.max(np.abs(x[1:, 32:] @ dft - cells[1:])) < 1e-3


def test_tone_comb_has_nine_lines_of_unit_total_power() -> None:
    src = sl.StarlinkToneSource(seed=2)
    iq = src.read(-500, 1_000_000)
    spectrum = np.abs(np.fft.fft(iq) / iq.size) ** 2
    lines = np.sort(np.fft.fftfreq(iq.size, 1e-6)[spectrum > 1e-3])
    assert np.allclose(lines, 44e3 * np.arange(-4, 5))
    assert spectrum[spectrum > 1e-3].sum() == pytest.approx(1.0, abs=1e-4)
    assert np.array_equal(src.read(100, 50), iq[600:650])


def test_tracking_measures_the_orbit() -> None:
    """Arrival times and Doppler of a rendered pass equal the light time and range rate of the satellite."""
    epoch = SimEpoch.from_gps_week(2400, 100_000)
    rx = StaticTrajectory(tuple(lla_to_ecef(np.array([35.0, -100.0, 300.0]))))
    seen = visible_satellites(starlink(epoch), rx, 0.0, 35.0)
    sat = seen.satellites[int(np.argmax(np.abs(seen.look.range_rate_mps[:, 0])))]
    t = np.linspace(-1e-3, 8e-3, 10)
    link = light_time(sat.trajectory, rx, t)
    fc, fs = sl.starlink_channel_hz(5), 60e6
    y = render_path(sl.StarlinkSource(seed=6), PathTrack("los", "sl", t, link.delay_s, np.ones(t.size, complex)), tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=60_000, num_samples=300_000)[0]
    rng = np.random.default_rng(7)
    y = y + 0.3 * (rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size))
    track = sl.track_starlink(y, fs)
    toa = track.toa_s + 1e-3
    assert len(toa) >= 3
    truth = light_time(sat.trajectory, rx, toa)
    sent = (toa - truth.delay_s) * sl.STARLINK_FRAME_RATE_HZ
    assert np.abs(sent - np.rint(sent)).max() / sl.STARLINK_FRAME_RATE_HZ * C_LIGHT_MPS < 0.15  # metres
    assert abs(track.doppler_hz) > 50e3
    assert track.doppler_hz == pytest.approx(-fc * truth.delay_rate.mean(), abs=3000.0)  # three sigma: 950 Hz from one 8.8 us burst at this SNR


def test_edge_pilots_raise_the_known_share_of_the_frame() -> None:
    """Noiseless quality is the square root of the known power share: 2 symbols plus 16 of 1020 cells in 300 symbols."""
    x = sl.StarlinkSource(qam16_fraction=0.0, seed=8).read(-1000, 2 * sl.STARLINK_FRAME_SAMPLES)
    sync, pilots = sl.track_starlink(x, 240e6), sl.track_starlink(x, 240e6, edge_pilots=True)
    assert sync.quality[0] == pytest.approx(1.0, abs=1e-3)
    share = (1056 + 1020 * 1056 / 1024 + 300 * 16 * 1056 / 1024) / (1056 + 301 * 1020 * 1056 / 1024)
    assert pilots.quality[0] == pytest.approx(np.sqrt(share), abs=5e-3)


def test_invalid_input_is_rejected() -> None:
    for call in (
        lambda: sl.starlink_channel_hz(9),
        lambda: sl.StarlinkSource(occupancy=1.5),
        lambda: sl.StarlinkSource(sample_rate_hz=200e6),
        lambda: sl.StarlinkToneSource(spacing_hz=200e3),
        lambda: sl.starlink_replica(480e6),
        lambda: sl.track_starlink(np.ones(100), 60e6),
    ):
        with pytest.raises(ValueError):
            call()
