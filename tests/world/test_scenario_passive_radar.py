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
from torchsig.world.passive_radar import BistaticFix, Detection, bistatic_truth
from torchsig.world.renderer import knot_spline
from torchsig.world.scenarios import SERVICES, Illuminator, PassiveRadarSite, StaticClutter
from torchsig.world.scenarios import passive_radar as scenario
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


def ideal_echoes(site: PassiveRadarSite, targets: list[Target | WaypointTrajectory], *, notch_hz: float = 10.0) -> dict[str, list[Detection]]:
    """Error-free detections of every target outside the notch, for a site that has searched all its stations."""
    out = {}
    for ill in site.illuminators:
        tx = site._tx[ill.name]
        seen = [bistatic_truth(tx.trajectory, t, site.receiver_position, np.zeros(1), tx.carrier_hz) for t in targets]
        out[ill.name] = [Detection(d[0], f[0], 40.0 - k, 2e-9, 0.05, np.ones(1)) for k, (d, f) in enumerate(seen) if abs(f[0]) >= notch_hz]
        site._notch_hz[ill.name] = notch_hz
    return out


def four_stations() -> PassiveRadarSite:
    places = [(-30e3, 8e3), (20e3, -25e3), (5e3, 32e3), (-12e3, -30e3)]
    return PassiveRadarSite(EPOCH, [Illuminator(f"T{i}", "dvbt", p, carrier_hz=546e6 + 8e6 * i) for i, p in enumerate(places)], clutter_count=0)


def hidden_from(site: PassiveRadarSite, name: str) -> WaypointTrajectory:
    """An aircraft flying along the ellipse of constant path length of one station."""
    here, ways = (35.10, -100.12), np.radians(np.arange(0.0, 360.0, 0.5))
    paths = [WaypointTrajectory.at_speed([(*here, 5000.0), (here[0] + 0.05 * np.cos(a), here[1] + 0.06 * np.sin(a), 5000.0)], 150.0) for a in ways]
    tx = site._tx[name]
    return min(paths, key=lambda p: abs(bistatic_truth(tx.trajectory, p, site.receiver_position, np.zeros(1), tx.carrier_hz)[1][0]))


@pytest.mark.parametrize("name", ["T0", "T2"])
def test_a_target_hidden_in_the_notch_of_one_station_is_located(name):
    site = four_stations()
    hidden, other = hidden_from(site, name), WaypointTrajectory.at_speed([(34.93, -99.88, 3000.0), (34.80, -99.95, 3000.0)], 120.0)
    for targets in ([hidden], [hidden, other]):
        detections = ideal_echoes(site, targets)
        assert [len(d) for n, d in detections.items() if n == name] == [len(targets) - 1]
        fixes = site.locate(detections)
        assert len(fixes) == len(targets)
        for target in targets:
            p, v = (a[0] for a in target.state_ecef(np.zeros(1)))
            fix = min(fixes, key=lambda f: np.linalg.norm(f.position_ecef_m - p))
            assert np.linalg.norm(fix.position_ecef_m - p) < 60.0
            assert np.linalg.norm(fix.velocity_mps - v) < 10.0


def test_three_stations_alone_give_no_fix_unless_asked_for():
    """They determine the state without redundancy: any three echoes would do."""
    site = four_stations()
    detections = ideal_echoes(site, [AIRLINER])
    assert len(site.locate(detections)) == 1
    del detections["T3"]
    assert site.locate(detections) == []
    assert len(site.locate(detections, min_stations=3)) == 1
    detections["T3"] = []  # searched without result, although the target would be heard there
    assert site.locate(detections) == []


def random_flights(seed: int, count: int) -> list[WaypointTrajectory]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(count):
        r, at, to = rng.uniform(6e3, 25e3), *rng.uniform(0.0, 2.0 * np.pi, 2)
        la, lo, h = 35.0 + r * np.cos(at) / 111e3, -100.0 + r * np.sin(at) / 91e3, rng.uniform(1500.0, 9000.0)
        out.append(WaypointTrajectory.at_speed([(la, lo, h), (la + 0.1 * np.cos(to), lo + 0.12 * np.sin(to), h)], rng.uniform(80.0, 240.0)))
    return out


def fm_stations() -> PassiveRadarSite:
    return replace(four_stations(), illuminators=[replace(ill, service="fm", carrier_hz=98.1e6 + 0.8e6 * i) for i, ill in enumerate(four_stations().illuminators)])


def misses_m(fixes: list[BistaticFix], targets: list[WaypointTrajectory]) -> list[float]:
    places = [t.state_ecef(np.zeros(1))[0][0] for t in targets]
    return [min(float(np.linalg.norm(f.position_ecef_m - p)) for p in places) for f in fixes]


def test_a_missed_echo_gives_no_fix_from_echoes_of_different_targets(monkeypatch):
    """Without the check for unexplained echoes this scene has a wrong fix that agrees perfectly with its echoes."""
    site, targets = fm_stations(), random_flights(5028, 3)
    detections = ideal_echoes(site, targets, notch_hz=8.0)
    detections["T3"] = detections["T3"][1:]
    assert max(misses_m(site.locate(detections), targets), default=0.0) < 1500.0
    monkeypatch.setattr(scenario, "_without_leftovers", lambda fixes, *_: [fix for fix, _ in fixes])
    assert max(misses_m(site.locate(detections), targets)) > 1500.0


def measured(site: PassiveRadarSite, detections: dict[str, list[Detection]], seed: int) -> dict[str, list[Detection]]:
    """Echoes with the errors that the site assumes for them."""
    rng = np.random.default_rng(seed)
    return {n: [replace(d, delay_s=d.delay_s + site.measurement(n, d).delay_sigma_s * rng.standard_normal(), doppler_hz=d.doppler_hz + 0.1 * rng.standard_normal()) for d in echoes] for n, echoes in detections.items()}


def test_four_echoes_with_a_burst_station_among_them_are_not_mixed_up(monkeypatch):
    """Without a Doppler from the fourth station, a mixture of two targets' echoes fits better than the right ones if it may climb."""
    net = fm_stations()
    site = replace(net, illuminators=[*net.illuminators[:3], replace(net.illuminators[3], service="nr_ssb", carrier_hz=3.55e9)])
    targets = random_flights(40, 3)
    detections = measured(site, ideal_echoes(site, targets, notch_hz=8.0), 40)
    assert [len(d) for d in detections.values()] == [3] * 4
    fixes = site.locate(detections)
    assert len(fixes) == 3
    assert max(misses_m(fixes, targets)) < 1000.0
    monkeypatch.setattr(scenario, "_SPEED_MPS", (200.0, 200.0))
    assert max(misses_m(site.locate(detections), targets)) > 1000.0


def test_the_mirror_image_below_the_ground_of_a_high_site_is_no_fix(monkeypatch):
    site = replace(four_stations(), origin_lla=(35.0, -100.0, 1600.0))
    places = {seed: np.random.default_rng(seed) for seed in (30, 41, 82)}
    for seed, rng in places.items():
        r, at, to = rng.uniform(6e3, 25e3), *rng.uniform(0.0, 2.0 * np.pi, 2)
        la, lo, h = 35.0 + r * np.cos(at) / 111e3, -100.0 + r * np.sin(at) / 91e3, 1600.0 + rng.uniform(400.0, 1400.0)
        target = WaypointTrajectory.at_speed([(la, lo, h), (la + 0.1 * np.cos(to), lo + 0.12 * np.sin(to), h)], 70.0)
        detections = measured(site, ideal_echoes(site, [target]), seed)
        (fix,) = site.locate(detections)
        assert misses_m([fix], [target])[0] < 300.0
        assert not fix.alternatives
        with monkeypatch.context() as patch:
            patch.setattr(scenario, "_BELOW_GROUND_M", 1700.0)
            (mirror,) = site.locate(detections)
        assert mirror.lla[2] < 1000.0


def test_the_height_error_of_a_low_target_is_covered_by_its_covariance(monkeypatch):
    """Free to climb at any rate, the fit is 200 m off here and claims a few metres."""
    site, low = four_stations(), {}
    for seed in (3, 8, 14, 30, 96):
        rng = np.random.default_rng(seed)
        r, at, to = rng.uniform(6e3, 25e3), *rng.uniform(0.0, 2.0 * np.pi, 2)
        la, lo, h = 35.0 + r * np.cos(at) / 111e3, -100.0 + r * np.sin(at) / 91e3, 300.0 + rng.uniform(150.0, 400.0)
        target = WaypointTrajectory.at_speed([(la, lo, h), (la + 0.1 * np.cos(to), lo + 0.12 * np.sin(to), h)], 70.0)
        low[seed] = target, measured(site, ideal_echoes(site, [target]), seed)

    def worst() -> float:
        out = []
        for target, detections in low.values():
            (fix,) = site.locate(detections)
            miss = fix.position_ecef_m - target.state_ecef(np.zeros(1))[0][0]
            out.append(miss @ np.linalg.solve(fix.covariance[:3, :3], miss))
        return max(out)

    assert worst() < 16.3  # exceeded by one fix in a thousand
    monkeypatch.setattr(scenario, "_SPEED_MPS", (200.0, 200.0))
    assert worst() > 1000.0


def test_a_steeply_climbing_target_is_located():
    site = four_stations()
    target = WaypointTrajectory.at_speed([(35.08, -100.10, 3000.0), (35.12, -100.02, 6500.0)], 200.0)
    velocity = target.state_ecef(np.zeros(1))[1][0]
    (fix,) = site.locate(measured(site, ideal_echoes(site, [target]), 1))
    assert misses_m([fix], [target])[0] < 60.0
    assert np.linalg.norm(fix.velocity_mps - velocity) < 10.0


def split_echoes(detections: dict[str, list[Detection]], names: list[str], seed: int) -> dict[str, list[Detection]]:
    """A second, weaker echo 16 to 35 m of path from each one of the given stations, as from the other end of an airliner."""
    rng = np.random.default_rng(seed)
    return {
        n: [e for d in echoes for e in (d, replace(d, delay_s=d.delay_s + rng.choice([-1, 1]) * rng.uniform(5.3e-8, 1.18e-7), doppler_hz=d.doppler_hz + rng.uniform(-0.7, 0.7), snr_db=d.snr_db - 3.0))]
        if n in names
        else echoes
        for n, echoes in detections.items()
    }


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_an_airliner_with_two_echoes_at_every_station_gets_one_fix(seed):
    site, targets = four_stations(), random_flights(seed, 1)
    detections = split_echoes(measured(site, ideal_echoes(site, targets, notch_hz=8.0), seed), ["T0", "T1", "T2", "T3"], seed)
    (fix,) = site.locate(detections)
    assert misses_m([fix], targets)[0] < 200.0


@pytest.mark.parametrize("name", ["T0", "T2"])
def test_a_second_echo_of_a_target_does_not_count_as_unexplained(name):
    site = four_stations()
    target = hidden_from(site, name)
    detections = ideal_echoes(site, [target], notch_hz=8.0)
    (fix,) = site.locate(split_echoes(detections, ["T1"], 1))
    assert misses_m([fix], [target])[0] < 200.0


def test_a_target_beyond_the_strongest_echoes_is_found_once_the_others_are_taken():
    """Heard by four of five stations only, it is the third strongest everywhere and the search starts with two."""
    places = [(-30e3, 8e3), (20e3, -25e3), (5e3, 32e3), (-12e3, -30e3), (33e3, 9e3)]
    site = PassiveRadarSite(EPOCH, [Illuminator(f"T{i}", "dvbt", p, carrier_hz=546e6 + 8e6 * i) for i, p in enumerate(places)], clutter_count=0)
    targets = random_flights(4, 3)
    detections = {n: [replace(d, snr_db=40.0 - 5.0 * i) for i, d in enumerate(echoes)] for n, echoes in ideal_echoes(site, targets).items()}
    for missed in detections:
        heard = {n: echoes[:2] if n == missed else echoes for n, echoes in detections.items()}
        fixes = site.locate(heard, strongest=2)
        assert len(fixes) == 3
        assert max(misses_m(fixes, targets)) < 60.0


def test_a_target_heard_by_all_of_many_stations_costs_few_fits(monkeypatch):
    places = [(-30e3, 8e3), (20e3, -25e3), (5e3, 32e3), (-12e3, -30e3), (33e3, 9e3), (25e3, 20e3)]
    site = PassiveRadarSite(EPOCH, [Illuminator(f"T{i}", "dvbt", p, carrier_hz=546e6 + 8e6 * i) for i, p in enumerate(places)], clutter_count=0)
    targets, calls, fit = random_flights(4, 2), [], scenario._fit
    monkeypatch.setattr(scenario, "_fit", lambda *a: calls.append(1) or fit(*a))
    fixes = site.locate(ideal_echoes(site, targets))
    assert max(misses_m(fixes, targets)) < 60.0
    assert len(fixes) == 2
    assert len(calls) < 30  # all 20 triples of stations would take over 100


def test_disputed_pairings_are_dropped_and_undisputed_ones_kept():
    def candidate(chi2: float, *echoes: int) -> tuple[BistaticFix, tuple[tuple[str, int], ...]]:
        return BistaticFix(np.zeros(3), np.zeros(3), np.eye(6), chi2, ()), tuple((f"T{i}", k) for i, k in enumerate(echoes))

    clear, one, two = candidate(1.0, 2, 2, 2), candidate(2.0, 0, 0, 0), candidate(2.0, 1, 1, 1)
    mixed = [candidate(1.0, 0, 1, 0), candidate(4.0, 1, 0, 1)]
    assert scenario._undisputed([clear, one, two]) == [clear, one, two]
    assert scenario._undisputed([clear, one, two, *mixed]) == [clear]
    worse = [candidate(9.0, 0, 1, 0), candidate(9.0, 1, 0, 1)]
    assert scenario._undisputed([clear, one, two, *worse]) == [clear, one, two]  # the mixtures explain the echoes clearly worse
    assert scenario._undisputed([]) == []


def test_an_ambiguous_fix_from_three_echoes_is_not_confirmed_by_silence(monkeypatch):
    site = four_stations()
    detections = ideal_echoes(site, [hidden_from(site, "T0")])
    assert len(site.locate(detections)) == 1
    unique = scenario._fit
    monkeypatch.setattr(scenario, "_fit", lambda *a: None if (fix := unique(*a)) is None else replace(fix, alternatives=(np.zeros(3),)))
    assert site.locate(detections) == []


def test_silence_does_not_confirm_echoes_of_a_burst_station():
    """Its Doppler is ambiguous, so three delays, two Dopplers and one notch do not exceed the six unknowns."""
    net = four_stations()
    site = replace(net, illuminators=[*net.illuminators[:3], replace(net.illuminators[3], service="nr_ssb", carrier_hz=3.55e9)])
    for seed in range(3):
        detections = ideal_echoes(site, random_flights(seed, 1))
        detections["T0"] = []
        assert site.locate(detections) == []


def test_fixes_of_a_larger_network_are_ordered_by_the_stations_that_heard_them():
    places = [(-30e3, 8e3), (20e3, -25e3), (5e3, 32e3), (-12e3, -30e3), (33e3, 9e3)]
    site = PassiveRadarSite(EPOCH, [Illuminator(f"T{i}", "dvbt", p, carrier_hz=546e6 + 8e6 * i) for i, p in enumerate(places)], clutter_count=0)
    targets = random_flights(4, 2)
    detections = ideal_echoes(site, targets)
    assert [len(d) for d in detections.values()] == [2] * 5
    detections["T4"] = detections["T4"][1:]  # the first target is heard by four stations, the second by five
    fixes = site.locate(detections)
    assert len(fixes) == 2
    first, second = (np.linalg.norm(f.position_ecef_m - targets[i].state_ecef(np.zeros(1))[0][0]) for f, i in zip(fixes, (1, 0), strict=True))
    assert max(first, second) < 60.0
    assert len(site.locate(detections, min_stations=5)) == 1


def test_a_station_whose_notch_hides_the_target_counts_as_one_that_confirms_it():
    net = four_stations()
    site = replace(net, illuminators=[*net.illuminators, Illuminator("T4", "dvbt", (33e3, 9e3), carrier_hz=578e6)])
    detections = ideal_echoes(site, [hidden_from(site, "T4")])
    assert [len(d) for d in detections.values()] == [1, 1, 1, 1, 0]
    assert len(site.locate(detections, min_stations=5)) == 1
    assert site.locate(detections, min_stations=5, notch_hz={}) == []


def test_locate_takes_the_notch_of_another_record():
    """A shorter record has a wider notch than the one that was processed last."""
    site = four_stations()
    detections = ideal_echoes(site, [hidden_from(site, "T2")], notch_hz=40.0)
    site._notch_hz.clear()
    assert site.locate(detections) == []
    assert len(site.locate(detections, notch_hz=dict.fromkeys(detections, 40.0))) == 1


def test_a_neighbour_disturbs_neither_detection_nor_bearing_of_an_array():
    """Its leakage comes from one direction, so the elements' powers do not average out."""
    ills = [Illuminator("A", "fm", (-30e3, 8e3), carrier_hz=98.1e6), Illuminator("B", "fm", (7e3, -6e3), carrier_hz=98.3e6)]
    target = corner_reflector([(35.08, -100.10, 5000.0), (35.20, -99.9, 5000.0)], 180.0, 100.0)
    site = PassiveRadarSite(EPOCH, ills, [target], array=ArrayGeometry.uca(6, 1.2), clutter_count=2)
    scene = site.scene(duration_s=0.3)
    (echo,) = site.process(scene, "A")
    here = target.trajectory.state_ecef(np.array([0.15]))[0]
    east, north, up = ecef_to_enu(here, site.origin_lla)[0]
    bearing, quality = site.bearing(scene, "A", echo, elevation_deg=float(np.degrees(np.arctan2(up, np.hypot(east, north)))))
    assert abs((bearing - np.degrees(np.arctan2(east, north)) + 180.0) % 360.0 - 180.0) < 6.0  # 1.8 rms over 21 seeds, but above 10 if the neighbour is not filtered out here
    assert quality > 0.9


@pytest.mark.parametrize("array", [None, ArrayGeometry.uca(4, 0.19)], ids=["antenna", "array"])
def test_a_neighbour_on_the_next_channel_gives_no_echoes_and_masks_none(array):
    ills = [Illuminator("A", "dvbt", (-30e3, 8e3), carrier_hz=546e6), Illuminator("B", "dvbt", (20e3, -25e3), carrier_hz=554e6)]
    target = corner_reflector([(35.08, -100.10, 5000.0), (35.20, -99.9, 5000.0)], 180.0, 10.0)
    site = PassiveRadarSite(EPOCH, ills, [target], array=array, clutter_count=2)
    scene = site.scene(duration_s=0.05)
    for ill in ills:
        (echo,) = site.process(scene, ill.name)
        delay, doppler = errors(site, scene, ill.name, [echo])
        assert abs(delay[0]) < 0.25
        assert abs(doppler[0]) < 5.0  # a quarter of a resolution cell: the neighbour's own sidelobes reach into this channel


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
