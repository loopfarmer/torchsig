"""SGP4/SDP4 against the published verification vectors; TLE and OMM input."""

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from torchsig.world.contracts import Trajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.orbits.gnsstime import gps_minus_utc_s, resolve_week, utc_to_gps
from torchsig.world.orbits.tle import Sgp4Batch, Sgp4Trajectory, parse_omm, parse_tle, parse_tle_file

EPOCH = SimEpoch.from_utc(datetime(2026, 3, 1, tzinfo=timezone.utc))

# SGP4-VER.TLE and tcppver.out distributed with Vallado et al., "Revisiting Spacetrack Report #3" (AIAA 2006-6753):
# minutes since epoch, TEME position (km) and, where listed, velocity (km/s).
VECTORS = {
    "near earth": (
        "1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
        "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
        [(120.0, -3935.69800083, 409.10980837, 5471.33577327, -3.374784183, -6.635211043, -1.942056221), (2880.0, 1159.27802897, 5056.60175495, 4353.49418579, -5.968060341, -2.314790406, 4.230722669)],
    ),
    "simplified drag, perigee below 220 km": (
        "1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
        "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
        [(1440.0, -4527.90871828, -723.29199041, -4527.44608319, 5.121674217, -3.909895427, -4.500218556)],
    ),
    "perigee below 98 km": (
        "1 28872U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534",
        "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708",
        [(50.0, 5548.43325922, -2480.16469245, -1979.24314527, -2.763269534, 0.199691915, -7.482796996)],
    ),
    "Molniya 12 h resonance": (
        "1 08195U 75081A   06176.33215444  .00000099  00000-0  11873-3 0   813",
        "2 08195  64.1586 279.0717 6877146 264.7651  20.2257  2.00491383225656",
        [(120.0, 15223.91713658, -17852.95881713, 25280.39558224, 1.079041732, 0.875187372, 2.485682813), (2880.0, 3417.20931586, -16038.79510665, 1894.74934058, 2.585515864, -2.596818146, 4.456882556)],
    ),
    "12 h resonance, e < 0.65": (
        "1 26975U 78066F   06174.85818871  .00000620  00000-0  10000-3 0  6809",
        "2 26975  68.4714 236.1303 5602877 123.7484 302.5767  2.05657553 67521",
        [(2880.0, 43.69305308, -8145.90299207, 11634.57079913, 3.780661682, 5.105315423, 0.714401345)],
    ),
    "12 h resonance, e > 0.715": (
        "1 21897U 92011A   06176.02341244 -.00001273  00000-0 -13525-3 0  3044",
        "2 21897  62.1749 198.0096 7421690 253.0462  20.1561  2.01269994104880",
        [(2880.0, -17246.31075678, -7890.72601508, 4315.39410307, -1.910968458, -2.740945672, 3.844722726)],
    ),
    "GPS": (
        "1 28129U 03058A   06175.57071136 -.00000104  00000-0  10000-3 0   459",
        "2 28129  54.7298 324.8098 0048506 266.2640  93.1663  2.00562768 18443",
        [(1440.0, 22002.20074562, -14879.72595593, 774.32827099, 1.191573619, 1.894561165, 3.159953047)],
    ),
    "GEO": (
        "1 28626U 05008A   06176.46683397 -.00000205  00000-0  10000-3 0  2190",
        "2 28626   0.0019 286.9433 0000335  13.7918  55.6504  1.00270176  4891",
        [(1440.0, 42119.96263499, -1925.77567263, -0.19827433, 0.140521206, 3.071541613, 0.000179561)],
    ),
    "synchronous, inclined 11 deg": (
        "1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
        "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
        [(2880.0, 37802.25393045, 19433.57330019, -1198.66634226, -1.359930580, 2.677830903, 0.602507466)],
    ),
    "GEO backwards in time": (
        "1 25954U 99060A   04039.68057285 -.00000108  00000-0  00000-0 0  6847",
        "2 25954   0.0004 243.8136 0001765  15.5294  22.7134  1.00271289 15615",
        [(-1440.0, 8118.18519221, -41368.40537378, 4.11046687, 3.017696741, 0.591994297, 0.000933016)],
    ),
    "deep space, low inclination, drag": (
        "1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
        "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
        [(720.0, 7140.41945884, 20539.25485336, 2501.21469368, -2.293173684, 2.333507912, 0.282716311)],
    ),
}
GPS_LINES = VECTORS["GPS"][:2]


@pytest.mark.parametrize("case", VECTORS)
def test_verification_vectors(case):
    line1, line2, rows = VECTORS[case]
    elements = parse_tle(line1, line2)
    batch = Sgp4Batch([elements], EPOCH)
    whole, frac = utc_to_gps(elements.epoch_utc)
    minutes = np.array([r[0] for r in rows])
    pos, vel, err = batch.state_teme(whole - EPOCH.gps_seconds + frac + 60.0 * minutes)
    assert not err.any()
    ref = np.array(rows)[:, 1:] * 1e3
    np.testing.assert_allclose(pos[0], ref[:, :3], atol=5e-3)  # vectors are printed to 1e-5 m; the epoch is kept to 1 us
    np.testing.assert_allclose(vel[0], ref[:, 3:], atol=1e-5)


def fresh_iss(**change):
    e = parse_tle("1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927", "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537")
    return e.__class__(**{**e.__dict__, "epoch_utc": EPOCH.to_utc(), **change})


def test_trajectory_velocity_is_the_derivative_of_position():
    traj = Sgp4Trajectory(fresh_iss(), EPOCH)
    assert isinstance(traj, Trajectory)
    t = np.linspace(0.0, 6000.0, 61)
    h = 0.01
    slope = (traj.state_ecef(t + h)[0] - traj.state_ecef(t - h)[0]) / (2 * h)
    pos, vel = traj.state_ecef(t)
    np.testing.assert_allclose(vel, slope, atol=2e-3)
    sgp4_vel = Sgp4Batch([fresh_iss()], EPOCH).states_ecef(t)[1][0]
    assert 0.01 < np.abs(vel - sgp4_vel).max() < 0.5  # SGP4's own velocity is not that derivative
    # Inertial speed from vis-viva with the osculating radius: |v|^2 = GM (2/r - 1/a), a from the period.
    w = 7.2921151467e-5
    vi = vel + w * np.column_stack([-pos[:, 1], pos[:, 0], np.zeros(61)])
    a = (3.986004418e14 / (15.72125391 * 2 * np.pi / 86400) ** 2) ** (1 / 3)
    np.testing.assert_allclose(np.linalg.norm(vi, axis=1), np.sqrt(3.986004418e14 * (2 / np.linalg.norm(pos, axis=1) - 1 / a)), rtol=2e-3)


def test_batch_equals_single_calls_in_any_order():
    elements = [parse_tle(*VECTORS[k][:2]) for k in ("Molniya 12 h resonance", "GEO", "GPS")]
    elements = [e.__class__(**{**e.__dict__, "epoch_utc": EPOCH.to_utc()}) for e in elements]
    t = np.array([5e5, -3e5, 0.0, 86400.0])
    pos, _ = Sgp4Batch(elements, EPOCH).states_ecef(t)
    for i, e in enumerate(elements):
        one = Sgp4Trajectory(e, EPOCH)
        np.testing.assert_array_equal(np.concatenate([one.state_ecef(np.array([x]))[0] for x in t[::-1]])[::-1], pos[i])


def test_decay_and_infinite_time_raise():
    decaying = Sgp4Trajectory(fresh_iss(bstar=0.01), EPOCH)
    with pytest.raises(ValueError, match="SGP4 failed"):
        decaying.state_ecef(np.array([40 * 86400.0]))
    with pytest.raises(ValueError, match="finite"):
        decaying.state_ecef(np.array([np.inf]))


def with_checksum(line):
    return line[:-1] + str(sum(int(c) if c.isdigit() else c == "-" for c in line[:-1]) % 10)


def test_tle_fields_alpha5_and_strictness():
    l1, l2 = GPS_LINES
    e = parse_tle(l1, l2, "0 GPS BIIR-10")
    assert (e.name, e.norad_id, e.intl_designator, e.bstar) == ("GPS BIIR-10", 28129, "03058A", 1e-4)
    assert e.epoch_utc == datetime(2006, 6, 24, 13, 41, 49, 461504, tzinfo=timezone.utc)
    # Space-Track alpha-5 examples: E8493 = 148493, Z9999 = 339999; I and O are skipped.
    for code, number in (("E8493", 148493), ("J2931", 182931), ("Z9999", 339999)):
        assert parse_tle(with_checksum(l1.replace("28129", code)), with_checksum(l2.replace("28129", code))).norad_id == number
    bad = [
        (l1[:-1] + "0", l2), (l1[:-1], l2), (l2, l1), (l1, with_checksum(l2.replace("28129", "28128"))),
        (with_checksum(l1.replace("28129", "I8129")), with_checksum(l2.replace("28129", "I8129"))), (with_checksum(l1[:62] + "4" + l1[63:]), l2),
    ]  # fmt: skip
    for a, b in bad:
        with pytest.raises(ValueError, match=r"checksum|column|objects|alpha-5|type"):
            parse_tle(a, b)
    many = parse_tle_file(f"FIRST\n{l1}\n{l2}\n\n{l1}\n{l2}\n")
    assert [m.name for m in many] == ["FIRST", ""]
    with pytest.raises(ValueError, match="incomplete"):
        parse_tle_file(f"{l1}\n{l2}\n{l1}\n")
    for damaged in (f"A\n{l1[:-1]}\n{l2}\nB\n{l1}\n{l2}\n", f"{l1[:-1]}\n{l2}\n{l1}\n{l2}\n"):
        with pytest.raises(ValueError, match="expected TLE line 1"):  # not silently skipped
            parse_tle_file(damaged)
    # Columns 27-33 are an implied-decimal field: a blank leading column is a zero, not a shift.
    assert parse_tle(l1, with_checksum(l2.replace("0048506", "  48506"))).eccentricity == 0.0048506


def test_omm_json_csv_and_kvn_equal_the_tle():
    tle = parse_tle(*GPS_LINES, "SAT")
    rec = {
        "OBJECT_NAME": "SAT", "OBJECT_ID": "03058A", "EPOCH": "2006-06-24T13:41:49.461504", "MEAN_MOTION": 2.00562768, "ECCENTRICITY": 0.0048506,
        "INCLINATION": 54.7298, "RA_OF_ASC_NODE": 324.8098, "ARG_OF_PERICENTER": 266.2640, "MEAN_ANOMALY": 93.1663, "EPHEMERIS_TYPE": 0,
        "NORAD_CAT_ID": 28129, "BSTAR": 0.0001,
    }  # fmt: skip
    csv = ",".join(rec) + "\n" + ",".join(str(v) for v in rec.values()) + "\n"
    kvn = "CCSDS_OMM_VERS = 2.0\nCOMMENT GENERATED\nTIME_SYSTEM = UTC\nREF_FRAME = TEME\nMEAN_ELEMENT_THEORY = SGP4\n" + "\n".join(f"{k} = {v}{' [deg]' if k == 'INCLINATION' else ''}" for k, v in rec.items())
    assert parse_omm(json.dumps([rec, rec])) == [tle, tle]
    assert parse_omm(json.dumps(rec)) == parse_omm(csv) == parse_omm(kvn) == [tle]
    assert parse_omm(kvn + "\n" + kvn) == [tle, tle]
    assert parse_omm(kvn.replace("= SAT", "= SAT-1 [DTC]"))[0].name == "SAT-1 [DTC]"
    shifted = parse_omm(json.dumps({**rec, "EPOCH": "2006-06-24T15:41:49.461504+02:00"}))[0]
    assert shifted.epoch_utc == tle.epoch_utc
    with pytest.raises(ValueError, match="TIME_SYSTEM"):
        parse_omm(kvn.replace("= UTC", "= TAI"))
    with pytest.raises(ValueError, match="BSTAR"):
        parse_omm(json.dumps({k: v for k, v in rec.items() if k != "BSTAR"}))


def test_leap_seconds_and_week_rollover():
    # IERS: GPS-UTC was 13 s in 2003, 14 s from 2006, 15 s from 2009, 17 s in 2016 and 18 s from 2017.
    for year, offset in ((2003, 13), (2006, 14), (2010, 15), (2016, 17), (2017, 18), (2026, 18)):
        assert gps_minus_utc_s(datetime(year, 1, 1, tzinfo=timezone.utc)) == offset
    now = 2450 * 604800.0  # December 2026
    assert resolve_week(2450 % 1024, "LNAV", now) == 2450
    assert resolve_week(2450 - 1024, "GAL", now) == 2450
    assert resolve_week(2450 - 1356, "BDS", now) == 2450
    assert resolve_week(1023, "LNAV", 3072 * 604800.0) == 3071  # just before the November 2038 roll-over
    with pytest.raises(ValueError, match="week field"):
        resolve_week(1024, "LNAV", now)
