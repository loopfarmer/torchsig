"""Nominal constellations, batched visibility, passes, Sun, eclipses and footprints."""

import time
from datetime import datetime, timezone

import numpy as np
import pytest

from torchsig.world import frames
from torchsig.world.contracts import StaticTrajectory, Trajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.orbits import constellations as con
from torchsig.world.orbits import visibility as vis
from torchsig.world.orbits.broadcast_ephemeris import BroadcastTrajectory, from_lnav, to_lnav

EPOCH = SimEpoch.from_utc(datetime(2026, 3, 20, 14, 46, tzinfo=timezone.utc))  # March equinox of 2026
SIDEREAL_DAY = 86_164.0905
SITE = StaticTrajectory(tuple(frames.lla_to_ecef(np.array([35.0, -100.0, 300.0]))))


def inertial(sat_or_set, t, epoch=EPOCH):
    """Inertial position and velocity from ECEF states, ``(S, K, 3)``."""
    p, v = sat_or_set.states_ecef(np.atleast_1d(t))
    a = epoch.gmst_rad(np.atleast_1d(t))
    c, s = np.cos(a), np.sin(a)
    rot = np.moveaxis(np.array([[c, -s, 0 * c], [s, c, 0 * c], [0 * c, 0 * c, 1 + 0 * c]]), -1, 0)
    vi = v + 7.2921151467e-5 * np.stack([-p[..., 1], p[..., 0], 0 * p[..., 0]], axis=-1)
    return np.einsum("kij,skj->ski", rot, p), np.einsum("kij,skj->ski", rot, vi)


def node_and_latitude_argument(c, t, epoch=EPOCH):
    p, v = inertial(c, t, epoch)
    h = np.cross(p, v)[:, 0]
    node = np.degrees(np.arctan2(h[:, 0], -h[:, 1])) % 360
    n = np.column_stack([np.cos(np.radians(node)), np.sin(np.radians(node)), 0 * node])
    u = np.degrees(np.arctan2(np.sum(np.cross(n, p[:, 0]) * frames.unit(h), axis=1), np.sum(n * p[:, 0], axis=1))) % 360
    return node, u


def crossing_longitudes(sat, t0=0.0, span=SIDEREAL_DAY):
    """Longitudes of the ascending equator crossings."""
    t = np.linspace(t0, t0 + span, 3000)
    p = sat.trajectory.state_ecef(t)[0]
    i = np.flatnonzero((p[:-1, 2] < 0) & (p[1:, 2] >= 0))
    f = (p[i, 2] / (p[i, 2] - p[i + 1, 2]))[:, None]
    x = p[i] * (1 - f) + p[i + 1] * f
    return np.degrees(np.arctan2(x[:, 1], x[:, 0]))


def wrapped(x, period=360.0):
    return (np.asarray(x) + period / 2) % period - period / 2


def test_gps_ground_tracks_match_the_published_crossings():
    """SPS Performance Standard 2020, Tables 3.2-1/3.2-2: geographic longitude of the ascending node, modulo 180 degrees."""
    glan = {"A1": 127.85, "A3": 179.63, "B3": 28.78, "C1": 169.73, "D1": 61.40, "D4": 77.47, "E2": 25.09, "F3": 166.39, "F4": 1.46, "B1F": 101.25, "D2A": 122.78, "F2F": 114.02}
    c = con.gps(EPOCH)
    assert len(c) == 27
    assert len(con.gps(EPOCH, expanded=())) == 24
    for slot, lon in glan.items():
        got = crossing_longitudes(c[f"GPS-{slot}"], t0=5 * 86400.0)
        np.testing.assert_allclose(wrapped(got - lon, 180.0), 0.0, atol=0.02)
    with pytest.raises(ValueError, match="expandable"):
        con.gps(EPOCH, expanded=("A3",))


def test_repeat_orbits_reproduce_published_semi_major_axes():
    """The size follows from the ground-track repeat alone; compare with SPS PS, EUSPA, GLONASS and BeiDou documents."""
    published_km = {"gps": 26559.8, "galileo": 29599.8, "glonass": 25508.0, "beidou": 27906.0}
    for name, a_km in published_km.items():
        assert getattr(con, name)(EPOCH)[0].trajectory.ephemeris.sqrt_a_m05 ** 2 / 1e3 == pytest.approx(a_km, abs=1.0)
    rates = con.galileo(EPOCH)[0].trajectory.ephemeris
    n = np.sqrt(3.986004418e14) / rates.sqrt_a_m05**3 + rates.delta_n_rad_s
    assert np.degrees(n) * 86400 == pytest.approx(613.72253566, rel=1e-5)  # EUSPA table, d(mean anomaly)/dt
    assert np.degrees(rates.omega_dot_rad_s) * 86400 == pytest.approx(-0.02764398, abs=3e-3)


def test_galileo_reference_slots():
    """EUSPA reference constellation at 2016-11-21 00:00 UTC: (RAAN, argument of latitude) of slots in each plane."""
    epoch = SimEpoch(con._GAL_EPOCH_S)
    c = con.galileo(epoch)
    node, u = node_and_latitude_argument(c, 0.0, epoch)
    names = [s.name for s in c]
    for slot, raan, arg in (("A01", 317.632, 180.153), ("A08", 317.632, 135.153), ("B05", 77.632, 15.153), ("C01", 197.632, 210.153), ("C08", 197.632, 165.153)):
        k = names.index(f"GAL-{slot}")
        assert wrapped(node[k] - raan) == pytest.approx(0.0, abs=2e-3)
        assert wrapped(u[k] - arg) == pytest.approx(0.0, abs=2e-3)


def test_geosynchronous_ground_tracks():
    for name in ("BDS-I1", "BDS-I2", "BDS-I3"):
        np.testing.assert_allclose(crossing_longitudes(con.beidou(EPOCH)[name]), 118.0, atol=0.05)
    for name, lon in (("NAVIC-1B", 55.0), ("NAVIC-1I", 55.0), ("NAVIC-1D", 111.75), ("NAVIC-1E", 111.75)):  # 1I replaced 1A at 55 E
        np.testing.assert_allclose(crossing_longitudes(con.navic(EPOCH)[name]), lon, atol=0.05)
    t = np.arange(0, 86400, 60.0)
    for sat in con.qzss(EPOCH):
        lla = frames.ecef_to_lla(sat.trajectory.state_ecef(t)[0])
        top = lla[np.argmax(lla[:, 2])]
        if sat.name == "QZS-3":
            np.testing.assert_allclose(lla[:, 1], 127.0, atol=0.05)
        else:
            np.testing.assert_allclose(top[:2], [43.0, 135.0], atol=0.4)  # apogee at the northern extreme
            assert np.mean(lla[:, 0] > 0) > 0.54  # dwells in the north
    for c, slots in ((con.sbas(EPOCH), [v[1] for v in con.SBAS_SLOTS.values()]), (con.weather_geo(EPOCH), list(con.GEO_WEATHER_SLOTS.values()))):
        lla = frames.ecef_to_lla(c.states_ecef(np.linspace(0, 3 * 86400, 30))[0])
        assert np.abs(wrapped(lla[..., 1] - np.array(slots)[:, None])).max() < 0.05
        assert np.abs(lla[..., 0]).max() < 0.1
    assert [s.ident for s in con.sbas(EPOCH)] == list(con.SBAS_SLOTS)


def test_nominal_orbits_survive_navigation_message_quantisation():
    """At an epoch off every message's time grid, the LNAV-quantised orbit still is the orbit flown (field LSBs: decimetres)."""
    epoch = SimEpoch(EPOCH.gps_seconds + 4567)
    t = np.array([-600.0, 0.0, 900.0])
    for sat in con.gps(epoch):
        sent = from_lnav(to_lnav(sat.trajectory.ephemeris).quantized())
        np.testing.assert_allclose(BroadcastTrajectory(sent, epoch).state_ecef(t)[0], sat.trajectory.state_ecef(t)[0], atol=1.0)
    for make, scale_s, offset_s in ((con.galileo, 60, 0), (con.beidou, 8, -14), (con.navic, 16, 0), (con.qzss, 300, 0)):
        assert all((s.trajectory.ephemeris.toe_gps_s + offset_s) % scale_s == 0 for s in make(epoch))
    # The scene epoch itself defines the geometry, whatever the reference epoch of the message.
    lla = frames.ecef_to_lla(con.beidou(epoch)["BDS-G3"].trajectory.state_ecef(np.zeros(1))[0])
    np.testing.assert_allclose(lla[0, :2], [0.0, 110.5], atol=1e-6)


def test_iridium_seam_geometry():
    """Co-rotating planes 31.6 degrees apart, 22 degrees across the seam, where neighbours fly in opposite directions."""
    c = con.iridium(EPOCH)
    node, u = node_and_latitude_argument(c, 0.0)
    node, u = wrapped(node.reshape(6, 11) - node[0]), u.reshape(6, 11)
    np.testing.assert_allclose(wrapped(np.diff(node.mean(axis=1))), 31.6, atol=0.05)
    assert wrapped(node[0].mean() + 180.0 - node[5].mean()) == pytest.approx(22.0, abs=0.1)
    np.testing.assert_allclose(wrapped(np.diff(u, axis=1) - 360 / 11), 0.0, atol=0.1)
    np.testing.assert_allclose(wrapped(u[1] - u[0]), 180 / 11, atol=0.1)
    p, v = inertial(c, 0.0)
    ends = [frames.unit(np.cross(p[k, 0], v[k, 0])) for k in (0, 11, 55)]
    assert ends[0] @ ends[1] > 0.8 > -0.8 > ends[0] @ ends[2]


@pytest.mark.parametrize(
    ("make", "count", "altitude_km", "inclination"),
    [(con.starlink, 1584, 550, 53.0), (con.oneweb, 588, 1200, 87.9), (con.orbcomm, 24, 815, 45.0), (con.iss, 1, 420, 51.64), (con.iridium, 66, 780, 86.4)],
)
def test_leo_shells(make, count, altitude_km, inclination):
    c = make(EPOCH)
    assert (len(c), len({s.name for s in c})) == (count, count)
    p, v = inertial(c, np.linspace(0, 6000, 7))
    np.testing.assert_allclose(np.linalg.norm(p, axis=-1) / 1e3 - 6378.135, altitude_km, atol=15)
    h = frames.unit(np.cross(p, v))
    np.testing.assert_allclose(np.degrees(np.arccos(h[..., 2])), inclination, atol=0.06)


def test_walker_phasing_and_validation():
    node, u = node_and_latitude_argument(con.walker(EPOCH, 24, 3, 2, inclination_deg=60.0, altitude_km=1000.0), 0.0)
    assert wrapped(node[8] - node[0]) == pytest.approx(120.0, abs=0.02)
    assert wrapped(u[8] - u[0]) == pytest.approx(30.0, abs=0.1)
    for bad in ((25, 3, 1), (24, 3, 3)):
        with pytest.raises(ValueError, match="multiple"):
            con.walker(EPOCH, *bad, inclination_deg=60.0, altitude_km=1000.0)


def test_sun_synchronous_orbits_hold_local_time():
    # Published inclinations: Landsat 8 at 705 km 98.2 deg, MetOp at 817 km 98.7 deg.
    assert con.sun_synchronous_inclination_deg(705.0) == pytest.approx(98.2, abs=0.05)
    assert con.sun_synchronous_inclination_deg(817.0) == pytest.approx(98.7, abs=0.05)
    # Mean local time of the node is UTC plus its longitude. The apparent Sun would be 16 min off in early November.
    for epoch in (EPOCH, SimEpoch.from_utc(datetime(2026, 11, 3, 5, 20, tzinfo=timezone.utc))):
        c = con.polar_weather(epoch)
        hours = []
        for days in (0.0, 91.3, 182.6):
            t = days * 86400.0
            node, _ = node_and_latitude_argument(c, t, epoch)
            utc = epoch.to_utc(t)
            hours.append((utc.hour + utc.minute / 60 + utc.second / 3600 + (node - np.degrees(epoch.gmst_rad(t))) / 15.0) % 24)
        np.testing.assert_allclose(hours[0], [21.5, 13.42, 13.42, 9.0, 15.0], atol=0.01)
        np.testing.assert_allclose(np.array(hours) - hours[0], 0.0, atol=0.15)


def test_molniya_dwells_over_the_north_on_a_repeating_track():
    c = con.molniya(EPOCH)
    t = np.linspace(0, 86400, 1441)
    lla = frames.ecef_to_lla(c.states_ecef(t)[0])
    assert np.all(lla[..., 2].max(axis=1) > 38e6)
    assert np.all(np.mean(lla[..., 0] > 45, axis=1) > 0.6)
    apogees = [lla[k, np.argmax(lla[k, :, 2]), 1] for k in range(4)]
    np.testing.assert_allclose(wrapped(np.array(apogees) - apogees[0], 180.0), 0.0, atol=1.0)


def test_visibility_matches_direct_geometry_and_is_fast():
    c = con.starlink(EPOCH, range(5)) + con.gps(EPOCH) + con.weather_geo(EPOCH)
    assert len(c) == 4408 + 27 + 8
    assert all(isinstance(s.trajectory, Trajectory) for s in c)
    t = np.array([0.0, 60.0, 1234.5])
    v = con.visible_satellites(c, SITE, t, 20.0)
    start = time.perf_counter()
    con.visible_satellites(c, SITE, t, 20.0)
    assert time.perf_counter() - start < 2.0
    p, _ = c.states_ecef(t)
    enu = frames.ecef_to_enu(p, (35.0, -100.0, 300.0))
    el = np.degrees(np.arcsin(enu[..., 2] / np.linalg.norm(enu, axis=-1)))
    np.testing.assert_array_equal(v.index, np.flatnonzero((el >= 20).any(axis=1)))
    np.testing.assert_array_equal(v.visible, el[v.index] >= 20)
    np.testing.assert_allclose(v.look.elevation_deg, el[v.index], atol=1e-6)
    one = v.satellites[0].trajectory
    r = [np.linalg.norm(one.state_ecef(np.array([x]))[0] - np.array(SITE.position_ecef_m)) for x in (59.5, 60.5)]
    assert v.look.range_rate_mps[0, 1] == pytest.approx(r[1] - r[0], abs=0.4)


def test_gps_is_usable_everywhere():
    rng = np.random.default_rng(1)
    c = con.gps(EPOCH)
    for lat, lon in zip(np.degrees(np.arcsin(rng.uniform(-1, 1, 12))), rng.uniform(-180, 180, 12), strict=True):
        rx = StaticTrajectory(tuple(frames.lla_to_ecef(np.array([lat, lon, 0.0]))))
        v = con.visible_satellites(c, rx, np.arange(0, 86400, 1800.0), 5.0)
        assert v.visible.sum(axis=0).min() >= 5


def test_negative_mask_is_blocked_by_the_earth():
    rx = con.iss(EPOCH)[0].trajectory
    c = con.gps(EPOCH)
    t = np.array([0.0, 900.0])
    v = con.visible_satellites(c, rx, t, -90.0)
    p, r = c.states_ecef(t)[0], rx.state_ecef(t)[0]
    s = np.linspace(0, 1, 4001)[:, None]
    for i in range(len(c)):
        for k in range(2):
            clear = frames.ecef_to_lla(r[k] + s * (p[i, k] - r[k]))[:, 2].min() > 0
            row = np.flatnonzero(v.index == i)
            assert clear == bool(row.size and v.visible[row[0], k])
    assert v.look.elevation_deg[v.visible].min() < -5  # a 420 km receiver sees about 20 degrees below its horizontal


def test_passes_against_dense_sampling():
    sat = con.iss(EPOCH)[0].trajectory
    t = np.arange(0.0, 86400.0, 2.0)
    look = vis.look_angles(*sat.state_ecef(t), *SITE.state_ecef(t))
    up = look.elevation_deg > 10.0
    starts, stops = t[1:][up[1:] & ~up[:-1]], t[1:][~up[1:] & up[:-1]]
    passes = vis.predict_passes(sat, SITE, 0.0, 86400.0, min_elevation_deg=10.0, step_s=60.0)
    assert len(passes) == len(starts) >= 2
    for q, a, b in zip(passes, starts, stops, strict=True):
        assert a - 2 <= q.aos_s <= a
        assert b - 2 <= q.los_s <= b
        inside = (t >= a) & (t <= b)
        assert q.max_elevation_deg == pytest.approx(look.elevation_deg[inside].max(), abs=0.01)
        assert abs(q.tca_s - t[inside][np.argmin(look.range_m[inside])]) <= 2
        assert abs(vis.look_angles(*sat.state_ecef(np.array([q.tca_s])), *SITE.state_ecef(np.zeros(1))).range_rate_mps[0]) < 1.0
        assert q.complete
    # A mask just under a peak leaves a pass far shorter than the search step.
    short = vis.predict_passes(sat, SITE, 0.0, 86400.0, min_elevation_deg=max(q.max_elevation_deg for q in passes) - 0.02, step_s=60.0)
    assert len(short) == 1
    assert short[0].los_s - short[0].aos_s < 20
    # The same short pass is found when its peak falls between a search limit and the first grid point beside it.
    peak = short[0].tca_s
    for start, stop in ((peak - 15, peak + 300), (peak - 300, peak + 15)):
        found = vis.predict_passes(sat, SITE, start, stop, min_elevation_deg=short[0].max_elevation_deg - 0.005, step_s=60.0)
        assert [q.max_elevation_deg for q in found] == pytest.approx([short[0].max_elevation_deg], abs=1e-3)
    q = passes[0]
    cut = vis.predict_passes(sat, SITE, q.tca_s, q.los_s + 60, min_elevation_deg=10.0)[0]
    assert (cut.aos_s, cut.complete) == (q.tca_s, False)
    geo = con.geostationary(EPOCH, {"X": -100.0})[0].trajectory
    assert [(g.aos_s, g.los_s, g.complete) for g in vis.predict_passes(geo, SITE, 0.0, 7200.0)] == [(0.0, 7200.0, False)]


def test_sun_position():
    # Vallado, Fundamentals of Astrodynamics, example 5-1: 2006-04-02 00:00 UTC (GPS-UTC was 14 s, SimEpoch assumes 18 s).
    ep = SimEpoch(int((datetime(2006, 4, 2, tzinfo=timezone.utc) - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds()) + 18)
    ref = np.array([146_186_212.0, 28_788_976.0, 12_481_064.0]) * 1e3
    got = vis.sun_ecef(ep, 0.0)[0]
    expected = frames.inertial_to_ecef(ref, np.zeros(3), ep.gmst_rad(0.0))[0]
    assert np.degrees(np.arccos(frames.unit(got) @ frames.unit(expected))) < 0.01
    assert np.linalg.norm(got) == pytest.approx(np.linalg.norm(ref), rel=1e-4)
    assert abs(np.degrees(np.arcsin(frames.unit(vis.sun_ecef(EPOCH, 0.0)[0])[2]))) < 0.01  # equinox


def test_equinox_eclipse_durations():
    """Cylinder-shadow geometry: 2 asin(R/a) of the orbit in shadow, 69 min for GEO; the penumbra lasts about 2 min."""
    t = np.arange(-43200.0, 43200.0, 10.0)
    sun = vis.sun_ecef(EPOCH, t)
    lit = vis.sunlit_fraction(con.geostationary(EPOCH, {"X": 0.0})[0].trajectory.state_ecef(t)[0], sun)
    expected_min = 2 * np.arcsin(6378.137 / 42164.0) / (2 * np.pi) * SIDEREAL_DAY / 60
    assert np.sum(lit < 0.5) * 10 / 60 == pytest.approx(expected_min, abs=0.5)
    assert np.sum((lit > 0) & (lit < 1)) * 10 / 60 == pytest.approx(2 * 2 * 695700 / 149.6e6 / (2 * np.pi) * SIDEREAL_DAY / 60, rel=0.15)
    noon = np.argmax(np.sum(frames.unit(sun) * [1, 0, 0], axis=1))
    assert lit[noon] == 1.0
    assert lit.min() == 0.0
    # Annular eclipse beyond the 1.38 million km umbra: the uncovered part is the ratio of the disc areas.
    d = 2.5e9
    s = np.array([[vis.AU_M, 0.0, 0.0]])
    ratio = (np.arcsin(6378137.0 / d) / np.arcsin(vis.SUN_RADIUS_M / (vis.AU_M + d))) ** 2
    assert vis.sunlit_fraction(np.array([[-d, 0.0, 0.0]]), s)[0] == pytest.approx(1 - ratio, rel=1e-9)


def test_solar_outage_season():
    """At 35 N a GEO satellite appears near declination -5.6 degrees, where the Sun stands in early March, not in June."""
    geo = con.geostationary(EPOCH, {"X": -100.0})[0].trajectory
    rx = np.array(SITE.position_ecef_m)

    def least(day):
        t = day * 86400.0 + np.arange(0, 86400, 30.0)
        return vis.sun_separation_deg(geo.state_ecef(t)[0], rx, vis.sun_ecef(EPOCH, t)).min()

    seps = {d: least(d) for d in (-14, 0, 90)}
    assert seps[-14] < 0.4
    assert seps[0] == pytest.approx(5.5, abs=0.4)
    assert seps[90] > 25


def test_footprint_and_ranges():
    sat = frames.lla_to_ecef(np.array([0.0, -100.0, 35_786_000.0]))
    ring = vis.beam_footprint(sat, -sat, 3.0)
    np.testing.assert_allclose(ring[:, 2], 0.0, atol=1e-3)
    ray = frames.unit(frames.lla_to_ecef(ring) - sat)
    np.testing.assert_allclose(np.degrees(np.arccos(ray @ -frames.unit(sat))), 3.0, atol=1e-9)
    # Law of sines on a sphere: central angle = asin((r/R) sin(theta)) - theta.
    central = np.degrees(np.arcsin(42_164.137 / 6378.137 * np.sin(np.radians(3.0)))) - 3.0
    np.testing.assert_allclose(ring[np.abs(ring[:, 0]) < 1.5, 1], np.where(ring[np.abs(ring[:, 0]) < 1.5, 1] > -100, -100 + central, -100 - central), atol=0.1)
    assert np.isnan(vis.beam_footprint(sat, -sat, 9.0)).all()  # the Earth's limb is 8.7 degrees off nadir
    assert np.isnan(vis.earth_intersection(sat, sat)).all()
    assert vis.slant_range_m(550e3, 25.0) == pytest.approx(1123e3, abs=1e3)  # widely quoted Starlink maximum slant range
    assert vis.slant_range_m(550e3, 90.0) == pytest.approx(550e3)
    with pytest.raises(ValueError, match="half_angle"):
        vis.beam_footprint(sat, -sat, 0.0)
