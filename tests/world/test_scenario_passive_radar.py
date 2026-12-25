"""Passive radar on broadcast illuminators: IQ to detections, positions and bearings, checked against scene geometry."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest

from torchsig.world.antennas import ArrayGeometry, Isotropic, ParabolicDish, SwingAttitude
from torchsig.world.contracts import ArrayWaveform
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import ecef_to_enu, lla_to_ecef
from torchsig.world.occlusion import Target, make_target
from torchsig.world.occlusion.targets import ScatteringCentre
from torchsig.world.passive_radar import Detection, bistatic_truth
from torchsig.world.renderer import knot_spline
from torchsig.world.scenarios import SERVICES, Illuminator, PassiveRadarSite, StaticClutter
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import WaypointTrajectory, static_lla

EPOCH = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
C = 299_792_458.0
AIRLINER = WaypointTrajectory.at_speed([(35.08, -100.10, 5000.0), (35.20, -99.9, 5000.0)], 180.0)


def errors(site: PassiveRadarSite, scene, name: str, detections) -> tuple[np.ndarray, np.ndarray]:
    """Delay (in units of 1 / bandwidth) and Doppler error of each detection against geometry at the start of the record."""
    tx = scene.transmitters[name]
    d, f = bistatic_truth(tx.trajectory, AIRLINER, site.receiver_position, np.array([0.0, 0.5 * scene.stop_s]), tx.carrier_hz)
    bw = SERVICES[next(i.service for i in site.illuminators if i.name == name)].bandwidth_hz
    return np.array([(x.delay_s - d[0]) * bw for x in detections]), np.array([x.doppler_hz - f[1] for x in detections])


@pytest.mark.parametrize(("service", "duration_s"), [("fm", 0.4), ("hd_radio", 0.3), ("drm_plus", 0.4), ("dab", 0.2), ("dvbt", 0.06), ("isdbt", 0.06), ("atsc1", 0.05), ("atsc3", 0.08)])
def test_airliner_is_the_strongest_echo_on_every_broadcast_band(service, duration_s):
    site = PassiveRadarSite(EPOCH, [Illuminator("T", service, (-30e3, 8e3))], [make_target("airliner", AIRLINER)], clutter_count=5)
    scene = site.scene(duration_s=duration_s)
    found = site.process(scene, "T")
    assert found
    best = max(found, key=lambda d: d.snr_db)
    delay, doppler = errors(site, scene, "T", [best])
    assert abs(delay[0]) < 0.25
    assert abs(doppler[0]) < 0.15 / duration_s


def test_synchronisation_bursts_give_range_and_ambiguous_doppler():
    """A 5G cell sending only its 20 ms bursts: Doppler folds into +/-25 Hz."""
    near = WaypointTrajectory.at_speed([(35.010, -100.012, 420.0), (35.016, -100.0, 420.0)], 9.0)
    site = PassiveRadarSite(EPOCH, [Illuminator("N", "nr_ssb", (-1500.0, 800.0), height_m=30.0)], [make_target("light_aircraft", near)], clutter_count=3, clutter_radius_m=1500.0)
    scene = site.scene(duration_s=0.3)
    tx = scene.transmitters["N"]
    d, f = bistatic_truth(tx.trajectory, near, site.receiver_position, np.array([0.0, 0.15]), tx.carrier_hz)
    found = site.process(scene, "N", max_range_m=8_000.0)
    assert abs(f[1]) > 25.0
    folded = (f[1] + 25.0) % 50.0 - 25.0
    assert min(abs(x.delay_s - d[0]) * C + 30.0 * abs(x.doppler_hz - folded) for x in found) < 60.0
    assert site.measurement("N", found[0]).doppler_sigma_hz > 1e4


@pytest.fixture(scope="module")
def network():
    pos = [(-30e3, 8e3), (20e3, -25e3), (5e3, 32e3), (-12e3, -30e3)]
    kinds = ["dab", "fm", "dab", "drm_plus"]
    ills = [Illuminator(f"T{i}", k, p, carrier_hz=SERVICES[k].carrier_hz + 4e6 * i) for i, (k, p) in enumerate(zip(kinds, pos, strict=True))]
    other = WaypointTrajectory.at_speed([(34.93, -99.88, 3000.0), (34.80, -99.95, 3000.0)], 120.0)
    ring = np.radians([0.0, 90.0, 180.0, 270.0])
    array = ArrayGeometry(np.stack([0.5 * np.cos(ring), 0.5 * np.sin(ring), 0.0 * ring], axis=1))
    site = PassiveRadarSite(EPOCH, ills, [make_target("airliner", AIRLINER), make_target("airliner", other)], clutter_count=4, array=array)
    scene = site.scene(duration_s=0.3)
    return site, scene, {n: site.process(scene, n) for n in scene.transmitters}, (AIRLINER, other)


def test_two_aircraft_are_located_from_mixed_bands(network):
    site, scene, detections, truth = network
    assert {scene.transmitters[n].carrier_hz for n in detections}.__len__() == 4
    fixes = site.locate(detections, strongest=3)
    for target in truth:
        p, v = (a[0] for a in target.state_ecef(np.zeros(1)))
        nearest = min(fixes, key=lambda f: np.linalg.norm(f.position_ecef_m - p))
        assert np.linalg.norm(nearest.position_ecef_m - p) < 250.0
        assert np.linalg.norm(nearest.velocity_mps - v) < 5.0


def test_bearings_survive_a_reference_antenna_that_hears_the_target(network):
    """Without projecting out the transmitter's array response the bearing is wrong by up to 180 degrees."""
    site, scene, detections, targets = network
    for target in targets:
        east, north, up = ecef_to_enu(target.state_ecef(np.zeros(1))[0], site.origin_lla)[0]
        elevation = np.degrees(np.arctan2(up, np.hypot(east, north)))
        d, f = bistatic_truth(scene.transmitters["T0"].trajectory, target, site.receiver_position, np.zeros(1), scene.transmitters["T0"].carrier_hz)
        echo = min(detections["T0"], key=lambda x: abs(x.delay_s - d[0]) * 1e6 + abs(x.doppler_hz - f[0]))
        got, quality = site.bearing(scene, "T0", echo, elevation_deg=elevation)
        assert (got - np.degrees(np.arctan2(east, north)) + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1.5)
        assert quality > 0.99


def test_no_target_no_consistent_fix(network):
    site = PassiveRadarSite(EPOCH, network[0].illuminators, clutter_count=4)
    scene = site.scene(duration_s=0.2)
    assert site.locate({n: site.process(scene, n) for n in scene.transmitters}, max_chi2=16.0) == []


def test_station_names_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        PassiveRadarSite(EPOCH, [Illuminator("A", "fm", (1e4, 0.0))] * 2)


def corner_reflector(path: list[tuple[float, float, float]], speed_mps: float, rcs_m2: float) -> Target:
    return replace(make_target("quadrotor", WaypointTrajectory.at_speed(path, speed_mps)), centres=(ScatteringCentre((0.0, 0.0, 0.0), rcs_m2),))


def test_declared_burst_period_is_that_of_the_waveform():
    """The Doppler ambiguity and the search limits follow from it, so a wrong value hides every other target."""
    service = SERVICES["nr_ssb"]
    source = service.make(3)
    power = np.abs(source.read(0, round(0.1 * source.sample_rate_hz))) ** 2 > 0.05
    starts = np.flatnonzero(np.diff(power.astype(int), prepend=0) > 0) / source.sample_rate_hz
    starts = starts[np.diff(starts, prepend=-1.0) > 1e-3]
    np.testing.assert_allclose(np.diff(starts), service.burst_period_s, atol=1e-6)
    assert len(starts) == 5


@pytest.mark.parametrize(
    ("path", "speed_mps", "rcs_m2"),
    [([(35.22, -100.0, 6000.0), (35.22, -99.8, 6000.0)], 86.0, 3e6), ([(35.03, -100.03, 900.0), (35.0, -100.0, 900.0)], 150.6, 1e3)],
    ids=["echo later than a burst is long", "fast target"],
)
def test_burst_radar_hears_late_echoes_and_admits_unresolved_range_walk(path, speed_mps, rcs_m2):
    target = corner_reflector(path, speed_mps, rcs_m2)
    site = PassiveRadarSite(EPOCH, [Illuminator("N", "nr_ssb", (-1500.0, 800.0), height_m=30.0)], [target], clutter_count=0)
    scene = site.scene(duration_s=0.3)
    best = max(site.process(scene, "N"), key=lambda d: d.snr_db)
    delay, doppler = bistatic_truth(scene.transmitters["N"].trajectory, target.trajectory, site.receiver_position, np.array([0.0, 0.15]), 3.55e9)
    assert best.delay_s * C == pytest.approx(delay[1] * C, abs=10.0)  # middle of the record
    assert (best.doppler_hz - doppler[1] + 25.0) % 50.0 - 25.0 == pytest.approx(0.0, abs=1.0)
    assert abs(best.delay_s - delay[0]) < 4.0 * site.measurement("N", best).delay_sigma_s  # a fix refers to the first sample


def test_stations_of_both_polarisations_are_heard_at_their_radiated_power():
    """Direct path against Friis with ERP + 2.15 dB: 10 dBi matched reference panels, 45 degree surveillance elements 3 dB down."""
    stations = [Illuminator("V", "fm", (-30e3, 8e3)), Illuminator("H", "dvbt", (20e3, -25e3))]
    truth = PassiveRadarSite(EPOCH, stations, clutter_count=0).scene(duration_s=0.02).truth(np.array([0.01]))
    for ill in stations:
        service = SERVICES[ill.service]
        distance = np.hypot(np.hypot(*ill.enu_m), ill.height_m - 8.0)
        expected = 10 * np.log10(service.erp_w * 1e3) + 2.15 - 20 * np.log10(4 * np.pi * distance * service.carrier_hz / C)
        assert truth.links[ill.name, f"ref/{ill.name}"].rssi_dbm[0] == pytest.approx(expected + 10.0, abs=0.2)
        assert truth.links[ill.name, "surv"].rssi_dbm[0] == pytest.approx(expected - 3.01, abs=0.2)


def test_wideband_array_shows_a_fast_target_and_nothing_else():
    """Elements that the direct path reaches first leave a residue whose pilot ambiguities pass for targets if it is not cancelled."""
    target = corner_reflector([(35.05, -99.8, 7000.0), (35.15, -100.0, 7000.0)], 230.0, 30.0)
    ring = np.radians([0.0, 90.0, 180.0, 270.0])
    array = ArrayGeometry(0.19 * np.stack([np.cos(ring), np.sin(ring), 0.0 * ring], axis=1))
    site = PassiveRadarSite(EPOCH, [Illuminator("T", "dvbt", (-30e3, 8e3))], [target], array=array, seed=5)
    scene = site.scene(duration_s=0.06)
    delay, doppler = bistatic_truth(scene.transmitters["T"].trajectory, target.trajectory, site.receiver_position, np.array([0.0, 0.03]), 546e6)
    assert doppler[1] > 500.0  # beyond any limit that would do for the FM band
    (echo,) = site.process(scene, "T")
    assert echo.delay_s * C == pytest.approx(delay[0] * C, abs=10.0)
    assert echo.doppler_hz == pytest.approx(doppler[1], abs=2.0)


def test_association_allows_for_a_velocity_that_burst_stations_do_not_measure():
    """Two of the three strongest stations are burst illuminators: the first fix has no velocity, so it must not veto Doppler."""
    kinds = ["nr_ssb", "nr_ssb", "dab", "dab", "dab"]
    places = [(4e3, 27e3), (25e3, 9e3), (17e3, -20e3), (-15e3, -25e3), (-26e3, 10e3)]
    site = PassiveRadarSite(EPOCH, [Illuminator(f"T{i}", k, p, carrier_hz=SERVICES[k].carrier_hz + 3e6 * i) for i, (k, p) in enumerate(zip(kinds, places, strict=True))], clutter_count=0)
    other = WaypointTrajectory.at_speed([(34.93, -99.88, 3000.0), (34.80, -99.95, 3000.0)], 120.0)
    detections = {}
    for i, ill in enumerate(site.illuminators):
        echoes = []
        for k, target in enumerate((AIRLINER, other)):
            delay, doppler = bistatic_truth(site.scene(duration_s=0.01, include=[ill.name]).transmitters[ill.name].trajectory, target, site.receiver_position, np.zeros(1), SERVICES[ill.service].carrier_hz + 3e6 * i)
            seen = doppler[0] if ill.service == "dab" else (doppler[0] + 25.0) % 50.0 - 25.0
            echoes.append(Detection(delay[0], seen, 40.0 - 3.0 * i - k, 2e-9, 0.05, np.ones(1)))
        detections[ill.name] = echoes
    fixes = site.locate(detections)
    assert len(fixes) == 2
    for target in (AIRLINER, other):
        p, v = (a[0] for a in target.state_ecef(np.zeros(1)))
        fix = min(fixes, key=lambda f: np.linalg.norm(f.position_ecef_m - p))
        assert np.linalg.norm(fix.position_ecef_m - p) < 5.0
        assert np.linalg.norm(fix.velocity_mps - v) < 1.0


def clutter_track(tx: Transmitter, rx: Receiver, spot: np.ndarray, duration_s: float):
    scene = WorldScene(EPOCH, [tx], [rx], duration_s=duration_s, scatter_models=[StaticClutter(spot[None], 1.0)])
    return next(t for t in scene.tracks("t", "r") if t.kind == "clutter")


def test_clutter_seen_from_a_low_fast_aircraft_keeps_its_carrier_phase():
    """250 m/s, 300 m above a scatterer at 10 GHz: the path length between knots is that of plain geometry."""
    f = 10e9
    spot = lla_to_ecef(np.array([35.0, -100.0, 300.0]))
    flight = WaypointTrajectory.at_speed([(35.0, -100.004, 600.0), (35.0, -99.98, 600.0)], 250.0, corner_s=1.0)
    mast = static_lla(35.05, -100.0, 400.0)
    trk = clutter_track(Transmitter("t", mast, ArrayWaveform(np.ones(1), 1e4, period=1), f, 1.0, Isotropic("H")), Receiver("r", flight, (Channel(f, 1e4),)), spot, 3.0)
    t = np.linspace(0.0, 3.0, 5001)
    x = flight.state_ecef(t)[0]
    r2 = np.linalg.norm(x - spot, axis=1)
    r1 = np.linalg.norm(np.array(mast.position_ecef_m) - spot)
    sagnac = 7.2921151467e-5 * (spot[0] * x[:, 1] - spot[1] * x[:, 0]) / C**2  # of the second leg; that of the first is constant
    phase = 2 * np.pi * f * (knot_spline(trk.t_s, trk.delay_s)(t) - (r1 + r2) / C - sagnac)
    assert np.ptp(phase) < 0.012  # 5 mrad either way, and rounding of the positions
    level = np.abs(knot_spline(trk.t_s, trk.gain)(t)) * r2
    assert np.ptp(level) < 3e-3 * level.mean()


def test_clutter_flashes_when_a_turning_beam_passes():
    """6 m dish at 1 GHz, half a turn per second: between two flashes the clutter is at the side-lobe level, in them at the full gain."""
    f = 1e9
    spot, site = lla_to_ecef(np.array([35.05, -100.02, 300.0])), static_lla(35.0, -100.0, 320.0)
    wave = ArrayWaveform(np.ones(1), 1e4, period=1)
    dish = Transmitter("t", site, wave, f, 1.0, ParabolicDish(6.0, polarization="V"), attitude=SwingAttitude(yaw_deg=37.0, spin_rate_hz=0.5))
    ears = Receiver("r", static_lla(35.02, -100.1, 320.0), (Channel(f, 1e4),), Isotropic("V"))
    t = np.linspace(0.0, 4.0, 40_001)
    turning, plain = (np.abs(knot_spline(k.t_s, k.gain)(t)) for k in (clutter_track(x, ears, spot, 4.0) for x in (dish, replace(dish, antenna=Isotropic("V")))))
    gain_db = 20 * np.log10(turning.max() / plain.max())
    assert gain_db == pytest.approx(10 * np.log10(0.65 * (np.pi * 6.0 * f / C) ** 2), abs=0.1)
    assert np.count_nonzero(np.diff((turning > 0.7 * turning.max()).astype(int)) == 1) == 2
