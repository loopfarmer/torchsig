"""Iridium simplex schedule in orbit, ring-alert reception in noise, and the consistency of the downlink table."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from torchsig.protocols import satellite
from torchsig.protocols.satellite import iridium_schedule as ir
from torchsig.world.contracts import PathTrack, StaticTrajectory, WaveformSource
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import lla_to_ecef
from torchsig.world.orbits import constellations
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path

EPOCH = SimEpoch.from_gps_week(2400, 100_000)
FS = 500e3


@pytest.fixture(scope="module")
def fleet() -> list[ir.IridiumSimplexSource]:
    return ir.iridium_fleet([s.trajectory for s in constellations.iridium(EPOCH)], messaging_load=0.5, seed=3)


def test_channel_plan_and_beam_cycle(fleet: list[ir.IridiumSimplexSource]) -> None:
    assert len(fleet) == 66
    assert ir.iridium_simplex_channel_hz(7) == pytest.approx(1626.270833e6, abs=1.0)
    assert np.diff([ir.iridium_simplex_channel_hz(c) for c in range(1, 13)]) == pytest.approx(1e6 / 24)
    alerts = [fleet[7].bursts(k)[0] for k in range(96)]
    assert sorted(a.beam_id for a in alerts[:48]) == list(range(1, 49))
    assert [a.beam_id for a in alerts[:48]] == [a.beam_id for a in alerts[48:]]
    assert alerts[48].start_s - alerts[0].start_s == pytest.approx(4.32)
    assert max(b.symbols.size for k in range(100) for b in fleet[7].bursts(k)) / 25e3 <= 0.02032


def test_waveform_contract_and_burst_timing(fleet: list[ir.IridiumSimplexSource]) -> None:
    src = fleet[7]
    assert isinstance(src, WaveformSource)
    iq = src.read(-1000, 60_000)
    assert np.array_equal(np.concatenate([src.read(-1000, 777), src.read(-223, 5000)]), iq[:5777])
    quiet = ir.IridiumSimplexSource(8, src.trajectory, FS, seed=3)
    x = quiet.read(0, 45_000)
    burst = quiet.bursts(0)[0]
    n = burst.symbols.size * 20
    assert np.mean(np.abs(x[:n]) ** 2) == pytest.approx(1.0, abs=0.05)
    assert not x[n + 300 : -300].any()  # the next pulse train starts 12 symbols early
    tone = x[200:1200]
    assert np.angle(np.vdot(tone[:-1], tone[1:])) * FS / (2 * math.pi) == pytest.approx(1626.270833e6 - 1626.25e6, abs=1.0)
    weights = tuple(0.5 if b == burst.beam_id else 1.0 for b in range(1, 49))
    assert np.allclose(ir.IridiumSimplexSource(8, src.trajectory, FS, weights, seed=3).read(0, n), 0.5 * x[:n], atol=1e-6)


def test_channel_offsets_at_a_fractional_rate_late_in_the_scene(fleet: list[ir.IridiumSimplexSource]) -> None:
    """Unmodulated preambles 5.5 hours in, where sample index times rate numerator no longer fits in 64 bits."""
    fs = 9_999_999.999
    src = ir.IridiumSimplexSource(8, fleet[7].trajectory, fs, messaging_load=1.0, seed=3)
    bursts = src.bursts(220_000)
    assert len(bursts) > 1
    n = np.arange(20_000)
    iq = src.read(math.ceil(bursts[0].start_s * fs) + 5000, n.size)
    offsets = np.array([ir.iridium_simplex_channel_hz(b.channel) for b in bursts]) - ir.IRIDIUM_SIMPLEX_CENTER_HZ
    level, residual, *_ = np.linalg.lstsq(np.exp(2j * np.pi / fs * np.outer(n, offsets)), iq, rcond=None)
    assert np.allclose(np.abs(level), 1.0, atol=0.02)
    assert residual[0] < 1e-3 * n.size


def test_two_satellites_in_view_are_decoded_with_the_right_geometry(fleet: list[ir.IridiumSimplexSource]) -> None:
    """Arrival time, Doppler and the broadcast position of every alert agree with light time and trajectory."""
    rx = StaticTrajectory(tuple(lla_to_ecef(np.array([60.0, -100.0, 300.0]))))
    seen = constellations.visible_satellites(constellations.iridium(EPOCH), rx, 0.0, 5.0)
    assert len(seen.index) >= 2
    t = np.linspace(-0.01, 0.41, 12)
    y = np.zeros(200_000, dtype=complex)
    links = {}
    for i in seen.index[:2]:
        links[int(i) + 1] = fleet[i].trajectory
        track = PathTrack("los", str(i), t, light_time(fleet[i].trajectory, rx, t).delay_s, np.ones(t.size, complex))
        y += render_path(fleet[i], track, tx_carrier_hz=ir.IRIDIUM_SIMPLEX_CENTER_HZ, rx_center_hz=1626.25e6, rx_rate_hz=FS, start_index=0, num_samples=y.size)[0]
    rng = np.random.default_rng(0)
    y += 0.4 * (rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size))
    alerts = ir.receive_iridium_ring_alerts(y, FS)
    assert {a.satellite_id for a in alerts} == set(links)
    assert len(alerts) >= 7
    for a in alerts:
        link = light_time(links[a.satellite_id], rx, np.array([a.start_s]))
        sent_s = a.start_s - link.delay_s[0]
        frame = round(sent_s / ir.IRIDIUM_FRAME_S)
        truth = fleet[a.satellite_id - 1].bursts(frame)[0]
        assert abs(sent_s - truth.start_s) < 5e-6
        assert a.offset_hz == pytest.approx(-1626.270833e6 * link.delay_rate[0], abs=30.0)
        assert (a.beam_id, a.payload) == (truth.beam_id, truth.payload)
        flown, _ = links[a.satellite_id].state_ecef(np.array([sent_s]))
        assert np.abs(np.array(a.position_ecef_m) - flown[0]).max() <= 2010.0


@pytest.mark.parametrize("noise", [0.3, 0.8])
def test_alerts_survive_noise(fleet: list[ir.IridiumSimplexSource], noise: float) -> None:
    iq = fleet[7].read(-1000, 250_000)
    rng = np.random.default_rng(1)
    n = np.arange(iq.size)
    for cfo in (31e3, -20e3):
        x = iq * np.exp(2j * np.pi * cfo / FS * n) + noise * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
        got = ir.receive_iridium_ring_alerts(x, FS)
        assert [a.payload for a in got] == [fleet[7].bursts(k)[0].payload for k in range(6)]
        assert all(abs(a.offset_hz - cfo) < 60.0 for a in got)


def test_invalid_input_is_rejected(fleet: list[ir.IridiumSimplexSource]) -> None:
    orbit = fleet[0].trajectory
    for call in (
        lambda: ir.iridium_simplex_channel_hz(13),
        lambda: ir.IridiumSimplexSource(200, orbit),
        lambda: ir.IridiumSimplexSource(1, orbit, 50e3),
        lambda: ir.IridiumSimplexSource(1, orbit, beam_weights=(1.0,)),
        lambda: ir.IridiumSimplexSource(1, StaticTrajectory((9e6, 0.0, 0.0))).bursts(0),
    ):
        with pytest.raises(ValueError):
            call()


# --- downlink table ----------------------------------------------------------------------------------------------------------
def test_catalog_entries_are_usable_and_consistent() -> None:
    table = satellite.SATELLITE_DOWNLINKS
    assert {"NOAA_APT", "METEOR_LRPT", "METOP_AHRPT", "GOES_HRIT", "ORBCOMM", "IRIDIUM_RING_ALERT", "STARLINK_KU", "GPS_L1CA"} <= set(table)
    for name, d in table.items():
        assert len(getattr(constellations, d.orbit)(EPOCH)) > 0, name
        assert (d.module is None) == (d.implementation == "none"), name
        if d.module is not None:
            importlib.import_module(f"torchsig.protocols.{d.module}")
        assert all(137e6 <= f <= 12.7e9 for f in d.carriers_hz), name
        assert d.symbol_rate_hz > 0, name
        assert (d.eirp_dbw is None and d.received_dbw is None) == (d.power_source == ""), name


def test_catalog_powers_are_mutually_plausible() -> None:
    """Orbcomm's edge-of-coverage EIRP keeps the flux limit stated in the same document; GOES HRIT closes with a 1 m dish."""
    orb = satellite.SATELLITE_DOWNLINKS["ORBCOMM"]
    assert orb.eirp_dbw is not None
    earth, orbit, elevation = 6371e3, 7196e3, math.radians(5.0)
    slant = math.sqrt(orbit**2 - (earth * math.cos(elevation)) ** 2) - earth * math.sin(elevation)
    assert slant == pytest.approx(2837e3, rel=5e-3)  # range printed in the link budget
    flux = orb.eirp_dbw - 10 * math.log10(4 * math.pi * slant**2) - 10 * math.log10(orb.symbol_rate_hz / 4e3)
    assert -131.0 < flux < -125.0
    goes = satellite.SATELLITE_DOWNLINKS["GOES_HRIT"]
    assert goes.eirp_dbw is not None
    received = goes.eirp_dbw - 20 * math.log10(4 * math.pi * 38e6 * goes.carriers_hz[0] / 299_792_458.0)
    ebn0 = received + 20.0 - (-228.6 + 10 * math.log10(200.0)) - 10 * math.log10(goes.symbol_rate_hz / 2)
    assert ebn0 > 3.0  # 20 dBi and 200 K


def test_lazy_exports_resolve() -> None:
    for name in satellite.__all__:
        assert getattr(satellite, name) is not None
    with pytest.raises(AttributeError):
        _ = satellite.nonexistent
