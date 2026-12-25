"""Regional spectrum: catalogues, beyond-horizon levels and 1090 MHz traffic."""

from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pytest

from torchsig.protocols.aviation.adsb import decode_adsb_frame
from torchsig.world.antennas import Isotropic
from torchsig.world.atmosphere.profile import itu_regional, standard_atmosphere, surface_duct
from torchsig.world.atmosphere.troposcatter import Troposcatter, troposcatter_loss_db
from torchsig.world.catalogs import Station, Stations, load_stations, synthetic_stations
from torchsig.world.contracts import BurstWaveform
from torchsig.world.epoch import SimEpoch
from torchsig.world.scenarios import RegionalSpectrum
from torchsig.world.scenarios.regional_spectrum import mode_s_waveform
from torchsig.world.scene import Channel, Receiver, WorldScene
from torchsig.world.trajectories import static_lla

EPOCH = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
ORIGIN = (35.0, -100.0, 300.0)
RECORDS = [
    ("A", "FM", 98.1e6, 35.1, -100.2, 500.0, 5e4, "C"),
    ("B", "ATSC1", 545e6, 35.3, -99.9, 600.0, None, "H"),
    ("C", "DAB", 222.064e6, 34.9, -100.1, 450.0, 1e4, None),
    ("D", "FM", 90.1e6, 45.0, -100.0, 500.0, 1e4, "V"),
    ("E", "TV_OTHER", 61.25e6, 35.0, -100.1, 500.0, 1e4, "H"),
    ("F", "FM", 101.1e6, 35.2, -100.0, None, 1e4, "V"),
]


@pytest.fixture(params=["csv", "sqlite"])
def catalogue(request, tmp_path):
    path = tmp_path / f"stations.{request.param}"
    if request.param == "csv":
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "standard", "center_freq_hz", "lat", "lon", "antenna_height_m", "erp_w", "polarization"])
            w.writerows([["" if v is None else v for v in r] for r in RECORDS])
        return path
    db = sqlite3.connect(path)
    db.execute("create table sites (site_id, lat, lon, ground_elev_m)")
    db.execute("create table emitters (emitter_id, site_id, standard, status, role, center_freq_hz, erp_max_w, polarization, ant_agl_m, ant_amsl_m)")
    for i, std, f, lat, lon, h, erp, pol in RECORDS:
        db.execute("insert into sites values (?,?,?,?)", (i, lat, lon, None if h is None else h - 100.0))
        db.execute("insert into emitters values (?,?,?,'LICENSED','MAIN',?,?,?,100.0,null)", (i, i, std, f, erp, pol))
    db.commit()
    db.close()
    return path


def test_catalogue_reports_what_it_leaves_out(catalogue):
    got = load_stations(catalogue, near=ORIGIN[:2], radius_m=100e3)
    assert [s.id for s in got] == ["A"]
    assert got.stations[0].height_m == 500.0
    assert got.skipped == {"no ERP": 1, "no polarization": 1, "standard TV_OTHER": 1, "no antenna height": 1}
    filled = load_stations(catalogue, near=ORIGIN[:2], radius_m=100e3, default_erp_w=1e3, default_polarization="V")
    assert {s.id: s.erp_w for s in filled} == {"A": 5e4, "B": 1e3, "C": 1e4}


ODD = [  # one change each to a good record: what it does without and with defaults
    ({}, "kept"),
    ({"erp": float("nan")}, "no ERP"),
    ({"erp": 0.0}, "ERP not positive"),
    ({"erp": -5.0}, "ERP not positive"),
    ({"erp": "5e4"}, "kept"),
    ({"lat": float("nan")}, "no position or frequency"),
    ({"lat": None}, "no position or frequency"),
    ({"f": None}, "no position or frequency"),
    ({"f": "98100000"}, "kept"),
    ({"h": float("nan")}, "no antenna height"),
    ({"h": "  "}, "no antenna height"),
    ({"pol": " "}, "no polarization"),
]


@pytest.mark.parametrize("kind", ["csv", "sqlite"])
@pytest.mark.parametrize(("change", "outcome"), ODD)
def test_odd_catalogue_values_are_counted_not_used(kind, change, outcome, tmp_path):
    r = {"std": "FM", "f": 98.1e6, "lat": 35.1, "lon": -100.2, "h": 500.0, "erp": 5e4, "pol": "C"} | change
    path = tmp_path / f"s.{kind}"
    if kind == "csv":
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["id", "standard", "center_freq_hz", "lat", "lon", "antenna_height_m", "erp_w", "polarization"], ["A", *r.values()]])
    else:
        db = sqlite3.connect(path)
        db.execute("create table sites (site_id, lat, lon, ground_elev_m)")
        db.execute("create table emitters (emitter_id, site_id, standard, status, role, center_freq_hz, erp_max_w, polarization, ant_agl_m, ant_amsl_m)")
        db.execute("insert into sites values ('A',?,?,null)", (r["lat"], r["lon"]))
        db.execute("insert into emitters values ('A','A',?,'LICENSED','MAIN',?,?,?,null,?)", (r["std"], r["f"], r["erp"], r["pol"], r["h"]))
        db.commit()
        db.close()
    got = load_stations(path, near=ORIGIN[:2], radius_m=100e3)
    assert got.skipped == ({} if outcome == "kept" else {outcome: 1})
    if outcome == "kept":
        assert got.stations == (Station("A", "FM", 98.1e6, 35.1, -100.2, 500.0, 5e4, "C"),)
    filled = load_stations(path, near=ORIGIN[:2], radius_m=100e3, default_erp_w=1.0, default_polarization="H")
    assert len(filled) == (outcome in ("kept", "no ERP", "no polarization"))  # a stated zero is not a missing value


def test_unreadable_number_names_the_record(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("id,standard,center_freq_hz,lat,lon,antenna_height_m,erp_w,polarization\nK1,FM,98.1e6,35.1,-100.2,500,50 kW,C\nK2,FM,98.1e6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'K1'.*'50 kW'"):
        load_stations(path, near=ORIGIN[:2], radius_m=100e3)
    path.write_text("id,standard,center_freq_hz,lat,lon,antenna_height_m,erp_w,polarization\nK2,FM,98.1e6\n", encoding="utf-8")  # cut short
    assert load_stations(path, near=ORIGIN[:2], radius_m=100e3).skipped == {"no position or frequency": 1}


def test_synthetic_region_is_reproducible_and_keeps_channel_spacing():
    a, b = synthetic_stations(ORIGIN, seed=3), synthetic_stations(ORIGIN, seed=3)
    assert a == b
    for m in range(5):
        fm = np.sort([s.carrier_hz for s in a if s.id.startswith(f"M{m}/fm")])
        assert np.diff(fm).min() >= 800e3 - 1.0


def test_troposcatter_follows_its_scaling_laws():
    base = troposcatter_loss_db(1e9, 200e3, 20e-3)
    assert troposcatter_loss_db(2e9, 200e3, 20e-3) - base == pytest.approx(30 * np.log10(2), abs=1e-9)
    # hand calculation for 1 GHz, 200 km, 20 mrad: H = 1 km, h = 0.4247 km
    assert base == pytest.approx(29.73 + 90.0 + 23.0103 + 39.0309 + 20 * np.log10(5.27) + 4.34 * 0.27 * 0.42473 + 0.07, abs=1e-2)


def lone_station(distance_m: float, mast_m: float = 120.0) -> Stations:
    lat = ORIGIN[0] + np.degrees(distance_m / 6.36e6)
    return Stations((Station("T", "ATSC1", 560e6, lat, ORIGIN[1], ORIGIN[2] + mast_m, 1e6, "H"),))


def test_distant_station_scatters_in_normally_and_booms_in_under_a_duct():
    receivers = {"R": (35.0, -100.0, 330.0)}
    level = {}
    for name, profile in {"normal": standard_atmosphere(300.0), "duct": surface_duct(itu_regional("mid_latitude_summer", 300.0))}.items():
        level[name] = RegionalSpectrum(EPOCH, lone_station(200e3), receivers, profile=profile, aircraft=0).levels("R")[0].level_dbm
    free_space = 10 * np.log10(1.64e9) - 20 * np.log10(4 * np.pi * 200e3 * 560e6 / 299_792_458.0) - 3.0  # +45 degree antenna
    assert -75.0 < level["normal"] - free_space < -35.0
    assert -15.0 < level["duct"] - free_space < 15.0


def test_troposcatter_median_power_and_fading_in_a_scene():
    """Average power over many draws: median of the larger P.617 or P.2001 loss, plus the 1.59 dB from median to mean of Rayleigh fading."""
    region = RegionalSpectrum(EPOCH, lone_station(250e3), {"R": (35.0, -100.0, 330.0)}, aircraft=0)
    scene = region.scene(["R"], 560e6, 8e6, duration_s=0.001)
    tx, rx = scene.transmitters["T"], scene.receivers["R"]
    t = np.linspace(0.0, 30.0, 61)
    power, spread = [], []
    for seed in range(400):
        paths = Troposcatter(300.0, seed=seed)(scene, tx, rx, t if seed == 399 else t[:4], 560e6)
        gains = np.array([p.gain[0] for p in paths])
        power.append(np.sum(np.abs(gains) ** 2))
        spread.append(max(p.delay_s[0] for p in paths) - min(p.delay_s[0] for p in paths))
    a, b = (n.trajectory.state_ecef(t[:1])[0] for n in (tx, rx))
    angle, ground = Troposcatter(300.0).scatter_angle_rad(a, b)
    near = 29.73 + 30 * np.log10(560.0) + 20 * np.log10(ground[0] / 1e3) + 573.0 * angle[0] + 20.0  # P.2001-3 (E.13)
    expected = -max(near, troposcatter_loss_db(560e6, ground[0], angle[0])) - 3.01 - 10 * np.log10(np.log(2.0))
    # standard error 0.09 dB: leaving out the 1.6 dB, or the P.2001 limit (1.1 dB), fails
    assert 10 * np.log10(np.mean(power)) == pytest.approx(expected, abs=0.35)
    assert 0.05e-6 < np.median(spread) < 3e-6
    field = sum(p.gain * np.exp(-2j * np.pi * 560e6 * (p.delay_s - p.delay_s[0])) for p in paths)
    assert np.std(20 * np.log10(np.abs(field))) > 2.0


def test_aircraft_messages_decode_and_give_the_true_tdoa():
    receivers = {"R0": (35.0, -100.0, 330.0), "R1": (35.25, -99.8, 340.0)}
    region = RegionalSpectrum(EPOCH, Stations(()), receivers, aircraft=30, radius_m=120e3, seed=2)
    scene = region.aviation_scene(["R0", "R1"], duration_s=0.25)
    caps = {n: scene.capture(n) for n in receivers}
    frames = {n: {bytes(np.packbits(f["bits"])): f for f in decode_adsb_frame(c.iq[0], c.rate_hz)} for n, c in caps.items()}
    sent = {bytes(np.packbits(m.bits)): m for m in region.squitters(0.0, 0.25)}
    assert len(sent) > 10
    assert set(frames["R0"]) <= set(sent)  # nothing invented
    common = [k for k in sent if k in frames["R0"] and k in frames["R1"]]
    assert len(common) >= 0.6 * len(sent)
    for k in common:
        m = sent[k]
        p = region.traffic[m.aircraft].state_ecef(np.array([m.time_s]))[0][0]
        d = [np.linalg.norm(scene.receivers[n].trajectory.position_ecef_m - p) / 299_792_458.0 for n in ("R0", "R1")]
        measured = (frames["R0"][k]["sample_start"] - frames["R1"][k]["sample_start"]) / 8e6
        assert measured == pytest.approx(d[0] - d[1], abs=0.4e-6)


def test_messages_are_on_the_air_at_their_stated_time_and_rate():
    region = RegionalSpectrum(EPOCH, Stations(()), {"R": (35.0, -100.0, 330.0)}, aircraft=4, radius_m=60e3, seed=5)
    long = region.squitters(0.0, 30.0)
    for kind, low, high in (("position", 0.4, 0.6), ("identity", 4.8, 5.2)):  # RTCA DO-260 section 2.2.3.3
        gaps = np.concatenate([np.diff([m.time_s for m in long if m.aircraft == a and m.kind == kind]) for a in region.traffic])
        assert gaps.min() >= low - 1e-6
        assert gaps.max() <= high + 1e-6
        assert np.ptp(gaps) > 0.2 * (high - low)
    m = long[0]
    scene = region.aviation_scene(["R"], duration_s=1e-3, start_s=m.time_s, rate_hz=64e6)
    clock = scene.receivers["R"].clock
    p = region.traffic[m.aircraft].state_ecef(np.array([m.time_s]))[0][0]
    d = np.linalg.norm(scene.receivers["R"].trajectory.position_ecef_m - p) / 299_792_458.0
    cap = scene.capture("R", stems=True)
    env = np.abs(cap.stems[m.aircraft][0])
    level = np.median(env[env > 0.5 * env.max()])
    rise = (cap.start_index + np.argmax(env > 0.5 * level)) / 64e6 - clock.error_s(m.time_s)
    assert rise == pytest.approx(m.time_s + d, abs=30e-9)  # the troposphere adds a few nanoseconds
    chips = mode_s_waveform(m.bits, 0.3)
    assert np.abs(chips).max() == pytest.approx(1.0)
    np.testing.assert_allclose(np.abs(chips[:9]), [0.5, 1, 1, 1, 0.5, 0, 0, 0, 0.5], atol=1e-6)  # 0.5 us pulses 1 us apart


def test_station_power_follows_the_dipole_field_strength():
    """Free-space field of a half-wave dipole fed with P watts is 7.014 sqrt(P) / d V/m (ITU-R P.525 with 1.64 gain)."""
    here = static_lla(35.0, -100.0, 5000.0)
    for plane, planes in (("H", 1), ("V", 1), ("C", 2)):  # ERP of a circular station is stated per plane
        s = Station("S", "FM", 98e6, 35.3, -100.0, 5000.0, 5e4, plane)
        rx = Receiver("R", here, (Channel(98e6, 1e6),), Isotropic("+45"))
        link = WorldScene(EPOCH, [s.transmitter(waveform=BurstWaveform((), 1e6))], [rx], duration_s=1e-3).truth().links["S", "R"]
        d = link.delay_s[0] * 299_792_458.0
        flux = planes * (7.014 * np.sqrt(5e4) / d) ** 2 / 376.73
        aperture = (299_792_458.0 / 98e6) ** 2 / (4 * np.pi)
        assert link.rssi_dbm[0] == pytest.approx(10 * np.log10(flux * aperture / 2) + 30, abs=0.02)


def test_station_whose_channel_only_overlaps_the_band_is_included():
    stations = Stations(tuple(Station(n, "ATSC1", f, 35.1, -100.0, 500.0, 1e4, "H") for n, f in (("inside", 558e6), ("edge", 564e6), ("outside", 570e6))))
    region = RegionalSpectrum(EPOCH, stations, {"R": (35.0, -100.0, 330.0)}, aircraft=0)
    assert set(region.scene(["R"], 558e6, 8e6, duration_s=1e-3).transmitters) == {"inside", "edge"}  # 564 MHz occupies 561.3 to 566.7
    assert len(region.scene(["R"], 558e6, 8e6, duration_s=1e-3, max_stations=1).transmitters) == 1


def test_scatter_and_duct_powers_add():
    """The paths have unrelated phases, so the level is the sum of the powers each mechanism gives alone."""
    region = RegionalSpectrum(EPOCH, lone_station(110e3), {"R": (35.0, -100.0, 330.0)}, aircraft=0)
    level = region.levels("R")[0].level_dbm
    scene = region.scene(["R"], 560e6, 8e6, duration_s=1e-3)
    alone = [WorldScene(EPOCH, list(scene.transmitters.values()), list(scene.receivers.values()), duration_s=1e-3, surface_height_m=300.0, effects=e, scatter_models=m).truth().links["T", "R"].rssi_dbm[0] for e, m in ((scene.effects, ()), ((), scene.scatter_models))]
    assert abs(alone[0] - alone[1]) < 25.0  # both matter here
    assert level == pytest.approx(10 * np.log10(sum(10 ** (0.1 * a) for a in alone)), abs=0.05)


def test_strongest_stations_fill_the_band():
    region = RegionalSpectrum(EPOCH, synthetic_stations(ORIGIN, seed=1, radius_m=80e3), {"R": (35.0, -100.0, 330.0)}, aircraft=0)
    scene = region.scene(["R"], 98e6, 4e6, duration_s=0.02, max_stations=3)
    assert len(scene.transmitters) == 3
    cap = scene.capture("R")
    truth = scene.truth(np.array([0.01]))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(cap.iq[0]))) ** 2 / cap.iq.shape[1] ** 2
    f = np.fft.fftshift(np.fft.fftfreq(cap.iq.shape[1], 1 / cap.rate_hz)) + 98e6
    best = max(scene.transmitters.values(), key=lambda t: truth.links[t.id, "R"].coherent_rssi_dbm[0])
    got = 10 * np.log10(1e3 * spectrum[np.abs(f - best.carrier_hz) < 150e3].sum())
    assert got == pytest.approx(truth.links[best.id, "R"].coherent_rssi_dbm[0], abs=1.0)
