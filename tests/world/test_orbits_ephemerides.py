"""GNSS and SBAS ephemerides and their file readers, checked against published messages and IGS precise orbits."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from torchsig.protocols.gnss.gps_l1ca import compute_sv_ecef_and_clock
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, PathTrack, StaticTrajectory, Trajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import ecef_to_lla
from torchsig.world.orbits.broadcast_ephemeris import BroadcastTrajectory, GlonassEphemeris, KeplerEphemeris, SatelliteClock, from_lnav, select_ephemeris, to_lnav
from torchsig.world.orbits.files import parse_rinex_nav, parse_sp3, parse_yuma
from torchsig.world.orbits.gnsstime import calendar_to_gps
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path

HEADER = """\
     4.01           NAVIGATION DATA      M                   RINEX VERSION / TYPE
    18                                                      LEAP SECONDS
                                                            END OF HEADER
"""
# Example records printed in the IGS/RTCM RINEX 4.01 specification, Tables A12-A29.
RECORDS = """\
> EPH G04 LNAV
G04 2019 03 14 04 00 00 1.330170780420e-04 7.275957614183e-12 0.000000000000e+00
     9.800000000000e+01-1.718750000000e+00 4.639836124941e-09 2.148941747752e+00
    -1.881271600723e-07 3.355251392350e-04 8.245930075645e-06 5.153800453186e+03
     3.600000000000e+05-1.676380634308e-08 5.171400020311e-01 1.490116119385e-08
     9.601921900531e-01 2.187187500000e+02-1.736906885738e+00-8.044977962767e-09
    -2.932264997750e-10 1.000000000000e+00 2.044000000000e+03 0.000000000000e+00
     4.000000000000e+00 6.300000000000e+01-8.847564458847e-09 8.660000000000e+02
     3.553500000000e+05 4.000000000000e+00
> EPH G04 CNAV
G04 2019 03 14 03 30 00 1.330042141490e-04 7.226219622680e-12 0.000000000000e+00
     2.001762390137e-03 6.914062500000e-01 4.625906973308e-09 1.887277537485e+00
     1.024454832077e-08 3.348654136062e-04 8.376315236092e-06 5.153800325291e+03
     2.412000000000e+05-4.656612873077e-09 5.171544951605e-01 2.328306436539e-08
     9.601927657114e-01 2.174140625000e+02-1.737767543851e+00-8.034028170143e-09
    -2.950122884460e-10-1.312310522376e-14-2.000000000000e+00 2.000000000000e+00
     0.000000000000e+00 7.000000000000e+00-8.789356797934e-09 5.000000000000e+00
    -5.820766091347e-10-6.606569513679e-09-1.178705133498e-08-1.178705133498e-08
     3.558540000000e+05 2.044000000000e+03
> EPH G04 CNV2
G04 2019 03 14 03 30 00 1.330042141490e-04 7.226219622680e-12 0.000000000000e+00
     2.001762390137e-03 6.914062500000e-01 4.625906973308e-09 1.887277537485e+00
     1.024454832077e-08 3.348654136062e-04 8.376315236092e-06 5.153800325291e+03
     2.412000000000e+05-4.656612873077e-09 5.171544951605e-01 2.328306436539e-08
     9.601927657114e-01 2.174140625000e+02-1.737767543851e+00-8.034028170143e-09
    -2.950122884460e-10-1.312310522376e-14-2.000000000000e+00 2.000000000000e+00
     0.000000000000e+00 1.000000000000e+00-8.789356797934e-09 5.000000000000e+00

    -3.492459654808e-10-7.858034223318e-10
     3.550860000000e+05 2.044000000000e+03
> EPH E12 INAV
E12 2020 09 15 00 40 00 5.605182959698e-03-1.881517164293e-11 0.000000000000e+00
     3.600000000000e+01 1.090625000000e+02 2.811188525857e-09-2.481435854929e+00
     5.209818482399e-06 1.468013506383e-04 1.532956957817e-06 5.440609727859e+03
     1.752000000000e+05-1.676380634308e-08 8.103706855689e-01 7.450580596924e-09
     9.891660140720e-01 3.219375000000e+02 5.171049929386e-01-5.815956543649e-09
     2.982267080537e-10 5.170000000000e+02 2.123000000000e+03
     3.120000000000e+00 0.000000000000e+00-1.303851604462e-08-1.280568540096e-08
     1.764340000000e+05
> EPH E11 FNAV
E11 2020 09 15 23 30 00 5.537368822843e-03 2.744400262600e-10 0.000000000000e+00
     4.500000000000e+01 1.730312500000e+02 2.871548182937e-09-1.103934352668e-01
     8.083879947662e-06 2.968260087073e-04 3.607943654060e-06 5.440606000900e+03
     2.574000000000e+05-5.774199962616e-08 8.098963343817e-01-1.005828380585e-07
     9.891873024559e-01 2.774062500000e+02 1.248848716430e+00-5.818456647788e-09
     5.564517498775e-10 2.580000000000e+02 2.123000000000e+03
     3.120000000000e+00 0.000000000000e+00-1.583248376846e-08 0.000000000000e+00
     2.581000000000e+05
> EPH R01 FDMA
R01 2020 09 15 23 45 00 6.761029362679e-05 0.000000000000e+00 2.587200000000e+05
    -1.390448925781e+04 2.552483558655e+00-4.656612873077e-09 0.000000000000e+00
    -3.950272460938e+03-1.328901290894e+00 1.862645149231e-09 1.000000000000e+00
     2.101021875000e+04 1.440399169922e+00-1.862645149231e-09 0.000000000000e+00
     1.470000000000e+02 8.381903171539e-09 2.000000000000e+00 0.000000000000e+00
> EPH R04 FDMA
R04 2020 09 15 22 45 00 5.470402538776e-05 9.094947017729e-13 2.541000000000e+05
     1.043976806641e+04-2.930776596069e+00 3.725290298462e-09 0.000000000000e+00
     8.152179687500e+03 5.874986648560e-01 0.000000000000e+00 6.000000000000e+00
    -2.177643408203e+04-1.184345245361e+00 9.313225746155e-10 0.000000000000e+00
     2.430000000000e+02-2.793967723846e-09 4.000000000000e+00 3.000000000000e+00
> EPH J01 LNAV
J01 2021 01 23 02 00 00-3.374307416379e-04-1.364242052659e-12 0.000000000000e+00
     1.330000000000e+02 9.578125000000e+01 1.388272112820e-09-2.070362217868e+00
     2.535060048103e-06 7.562357175630e-02 5.446374416351e-06 6.493648595810e+03
     5.256000000000e+05-1.164153218269e-06 4.173927833877e-01-3.390014171600e-06
     7.304595403547e-01-1.565625000000e+01-1.559470529133e+00-9.082521180606e-10
     1.361128125021e-09 2.000000000000e+00 2.141000000000e+03 1.000000000000e+00
     2.800000000000e+00 0.000000000000e+00-5.587935447693e-09 9.010000000000e+02
     5.220060000000e+05 0.000000000000e+00
> EPH J01 CNAV
J01 2021 01 23 02 00 00-3.374309453648e-04-1.364242052659e-12 0.000000000000e+00
    -2.224636077881e-02 9.925390625000e+01 2.809759894921e-09-2.070460582285e+00
     2.630054950714e-06 7.561515661655e-02 6.853602826595e-06 6.493646338351e+03
     5.256000000000e+05 2.942979335785e-07 4.174090012975e-01 2.151355147362e-07
     7.304471282263e-01-5.480078125000e+01-1.559404111189e+00-2.726307082255e-09
     5.480585431239e-10 5.534811322777e-14-3.000000000000e+00 0.000000000000e+00
    -8.000000000000e+00 0.000000000000e+00-5.675246939063e-09 0.000000000000e+00
     0.000000000000e+00 3.667082637548e-09 2.561137080193e-09 1.949956640601e-09
     5.220060000000e+05 2.141000000000e+03
> STO G   LNAV
    2021 01 23 02 00 00 GPUT
     5.220060000000e+05 0.000000000000e+00 0.000000000000e+00
> EPH C05 D2
C05 2021 07 05 22 00 00-5.836377386004e-05 1.694644424788e-11 0.000000000000e+00
     0.000000000000e+00-5.881250000000e+01 1.949724070976e-09-1.593114605012e+00
    -1.817941665649e-06 7.691901409999e-04 1.800991594791e-05 6.493525815964e+03
     1.656000000000e+05 2.072192728519e-07 2.624951167227e+00-1.122243702412e-07
     1.151558582809e-01-5.497031250000e+02-4.954214719500e-01-8.100337411567e-10
     6.564559154524e-10                    8.090000000000e+02
     2.000000000000e+00 0.000000000000e+00 0.000000000000e+00-9.500000000000e-09
     1.656000000000e+05 0.000000000000e+00
> EPH C20 D1
C20 2021 07 05 02 00 00-8.545715827495e-04 1.170086250113e-11 0.000000000000e+00
     1.000000000000e+00-2.265625000000e+00 4.092313318419e-09-1.556359938124e-01
    -6.286427378654e-08 8.448450826108e-04 6.472226232290e-06 5.282618293762e+03
     9.360000000000e+04 2.328306436539e-09-2.772255179876e+00-1.164153218269e-08
     9.665781566257e-01 2.337656250000e+02-6.218441883865e-01-6.809926517917e-09
     4.171602335410e-10                    8.090000000000e+02
     2.000000000000e+00 0.000000000000e+00 2.300000000000e-08 2.300000000000e-08
     9.360000000000e+04 1.000000000000e+00
> EPH C20 CNV1
C20 2021 07 05 22 00 00-8.537324611098e-04 1.167599350538e-11 0.000000000000e+00
    -3.525733947754e-03 1.960937500000e+00 3.931056601429e-09-2.980266083268e+00
     7.729977369308e-08 8.434175979346e-04 7.596798241138e-06 5.282624978926e+03
     1.656000000000e+05-4.190951585770e-08-2.772741033988e+00-2.514570951462e-08
     9.666057809078e-01 2.101328125000e+02-6.122205141961e-01-6.644205329250e-09
     4.784127849557e-10 2.655139894109e-14 3.000000000000e+00 1.656000000000e+05
     0.000000000000e+00-4.000000000000e+00-1.000000000000e+00-1.000000000000e+00
    -3.492459654808e-10                    2.328306436539e-08-2.968590706587e-09
    -1.000000000000e+00 0.000000000000e+00 0.000000000000e+00 1.800000000000e+01
     1.656000000000e+05                                       1.800000000000e+01
> EPH C20 CNV2
C20 2021 07 05 23 00 00-8.536910172552e-04 1.159872198286e-11 0.000000000000e+00
    -4.044532775879e-03 1.300781250000e+00 3.943199964392e-09-2.492861436039e+00
     0.000000000000e+00 8.432919275947e-04 7.565133273602e-06 5.282623812254e+03
     1.692000000000e+05-4.656612873077e-08-2.772764954893e+00-3.632158041000e-08
     9.666074588748e-01 2.102968750000e+02-6.120578881764e-01-6.652598536003e-09
     4.810914679621e-10 2.790294798407e-14 3.000000000000e+00 1.692000000000e+05
     0.000000000000e+00-5.000000000000e+00-1.000000000000e+00-1.000000000000e+00
                       -2.502929419279e-09 2.328306436539e-08-2.968590706587e-09
     1.500000000000e+01 0.000000000000e+00 0.000000000000e+00 1.900000000000e+01
     1.692000000000e+05                                       1.900000000000e+01
> EPH C20 CNV3
C20 2021 07 05 00 00 00-8.546562166885e-04 1.154543127768e-11 0.000000000000e+00
    -2.965450286865e-03-6.914062500000e-01 4.088206004475e-09-1.129589146916e+00
    -6.891787052155e-08 8.444703416899e-04 6.626360118389e-06 5.282619899994e+03
     8.640000000000e+04 3.725290298462e-08-2.772205880999e+00 0.000000000000e+00
     9.665752168918e-01 2.300390625000e+02-6.230324874839e-01-6.829570193298e-09
     3.953736117551e-10 2.727077181880e-14 3.000000000000e+00 8.640000000000e+04
     0.000000000000e+00-5.000000000000e+00 0.000000000000e+00-1.000000000000e+00
     1.500000000000e+01 0.000000000000e+00 0.000000000000e+00-1.746229827404e-09
     8.640000000000e+04
> EPH S28 SBAS
S28 2020 09 15 23 56 48 5.075708031654e-08-2.091837814078e-11 2.589840000000e+05
     5.159782400000e+03 7.125000000000e-04-2.500000000000e-08 0.000000000000e+00
     4.185231736000e+04-2.462500000000e-04-3.750000000000e-08 4.096000000000e+03
    -8.261200000000e+00-1.328000000000e-03 6.250000000000e-08 1.200000000000e+01
> EPH I02 LNAV
I02 2020 09 15 02 05 36 6.225099787116e-04 1.773514668457e-11 0.000000000000e+00
     1.690000000000e+02-5.793750000000e+02 4.834487090078e-09-4.281979621524e-01
    -1.904368400574e-05 2.015684265643e-03-3.430992364883e-06 6.493289550781e+03
     1.803360000000e+05 2.495944499969e-07-1.337499015334e+00 7.450580596924e-08
     5.022043764738e-01 1.946250000000e+02-2.970970345572e+00-4.461614415577e-09
    -9.578970431139e-10                    2.123000000000e+03
     2.000000000000e+00 0.000000000000e+00-1.862645149231e-09
     1.804920000000e+05
> EPH I02 LNAV
I02 2020 09 15 02 20 48 6.225225515664e-04 1.500666257925e-11 0.000000000000e+00
     1.700000000000e+02-5.798125000000e+02 4.847344768509e-09-3.616804200470e-01
    -1.905485987663e-05 2.015971462242e-03-3.460794687271e-06 6.493290285110e+03
     1.812480000000e+05 2.346932888031e-07-1.337503058840e+00 8.568167686462e-08
     5.022034285029e-01 1.955625000000e+02-2.970975986584e+00-4.478757986819e-09
    -9.593256740507e-10                    2.123000000000e+03
     2.000000000000e+00 0.000000000000e+00-1.862645149231e-09
     1.814040000000e+05
"""
NAV = parse_rinex_nav(HEADER + RECORDS)
# RTKLIB test data brdc1820.10n: GPS PRN 2, 2010-07-01 02:00 GPST (rewritten in the RINEX 3 layout).
G02_RINEX3 = """\
     3.05           N: GNSS NAV DATA    G: GPS              RINEX VERSION / TYPE
                                                            END OF HEADER
G02 2010 07 01 02 00 00 0.269131734967D-03 0.318323145621D-11 0.000000000000D+00
     0.101000000000D+03 0.347812500000D+02 0.519093035223D-08 0.270784133884D+01
     0.178255140781D-05 0.960644008592D-02 0.656396150589D-05 0.515359962273D+04
     0.352800000000D+06-0.217929482460D-06-0.127464812818D+01 0.577419996262D-07
     0.939349870367D+00 0.243968750000D+03 0.309751168711D+01-0.824820034495D-08
     0.120362150802D-09 0.100000000000D+01 0.159000000000D+04 0.000000000000D+00
     0.200000000000D+01 0.000000000000D+00-0.172294676304D-07 0.101000000000D+03
     0.345600000000D+06 0.000000000000D+00 0.000000000000D+00 0.000000000000D+00
"""
# The same satellite in the IGS final orbit igs15904.sp3 (km, microseconds), 2010-07-01 00:00 to 05:00 GPST every 15 min.
G02_SP3 = np.fromstring("""
-14889.160729  -5131.952946 -21416.801336    269.108429  -14399.063465  -7514.993025 -21086.733714    269.111382
-14035.020495  -9857.891985 -20396.129667    269.114152  -13794.267656 -12114.834599 -19358.037288    269.117128
-13666.506657 -14242.199755 -17991.254551    269.119827  -13634.430900 -16200.017329 -16319.945630    269.122895
-13674.518237 -17953.279706 -14373.184941    269.125722  -13758.056855 -19473.063684 -12184.438890    269.128473
-13852.363356 -20737.426203  -9790.994987    269.131908  -13922.146614 -21732.045792  -7233.347427    269.134451
-13930.967108 -22450.590655  -4554.547689    269.137452  -13842.739191 -22894.803573  -1799.528093    269.140141
-13623.223112 -23074.303118    985.594179    269.143059  -13241.454420 -23006.109768   3754.225540    269.145759
-12671.060720 -22713.914334   6460.010039    269.148642  -11891.419409 -22227.114303   9057.542158    269.151146
-10888.614980 -21579.651286  11503.071434    269.153939   -9656.160687 -20808.689406  13755.191615    269.156839
 -8195.456574 -19953.180154  15775.506659    269.159681   -6515.964215 -19052.363668  17529.265276    269.162474
 -4635.087538 -18144.259522  18985.955091    269.165327
""", sep=" ").reshape(-1, 4)
DAY0 = SimEpoch(calendar_to_gps(2010, 7, 1)[0])


def pick(system, prn, message=None):
    return next(e for e in NAV.ephemerides if (e.system, e.prn) == (system, prn) and message in (None, getattr(e, "message", None)))


def sp3_text(table, step_s, system="GPS", version="d", bad=()):
    rows = [f"#{version}P2010  7  1  0  0  0.00000000 {len(table):7d} ORBIT IGS05 HLM  IGS", f"## 1590 345600.00000000 {step_s:14.8f} 55378 0.0000000000000", f"%c G  cc {system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"]
    for k, (x, y, z, c) in enumerate(table):
        minute = int(k * step_s) // 60
        rows += [f"*  2010  7  1 {minute // 60:2d} {minute % 60:2d}  0.00000000", f"PG02{x:14.6f}{y:14.6f}{z:14.6f}{999999.999999 if k in bad else c:14.6f}  7  6  8 110"]
    return "\n".join([*rows, "EOF", ""])


def position(eph, gps_s):
    return eph.state(np.atleast_1d(gps_s - eph.toe_gps_s))[0]


# ---------------------------------------------------------------------------------------------- Keplerian messages


def test_gps_broadcast_orbit_and_clock_match_igs_final_products():
    eph = parse_rinex_nav(G02_RINEX3).ephemerides[0]
    assert (eph.toe_gps_s, eph.message) == (1590 * 604800 + 352800, "LNAV")
    t = 900.0 * np.arange(21)
    near = np.abs(t - 7200) <= 7200
    err = BroadcastTrajectory(eph, DAY0).state_ecef(t[near])[0] - 1e3 * G02_SP3[near, :3]
    assert np.sqrt(np.mean(np.sum(err**2, axis=1))) < 1.8  # broadcast ephemeris + 1 m class antenna offset
    # The relativistic term has 22 ns amplitude here; IGS clocks exclude it and Sp3Clock restores it.
    precise = parse_sp3(sp3_text(G02_SP3, 900.0)).clock("G02", DAY0)
    diff = SatelliteClock(eph, DAY0).error_s(t[near]) - precise.error_s(t[near])
    assert np.ptp(diff) < 2e-9
    assert abs(diff.mean()) < 10e-9  # IGS time against GPS time
    np.testing.assert_allclose(SatelliteClock(eph, DAY0).rate(t[near]), precise.rate(t[near]), atol=1e-12)


def test_agrees_with_the_lnav_modulator():
    eph = parse_rinex_nav(G02_RINEX3).ephemerides[0]
    lnav = to_lnav(eph)
    for tow in (352800.0 - 7000.0, 352800.0, 352800.0 + 5432.1):
        ref, clk = compute_sv_ecef_and_clock(lnav, tow)
        dt = tow - 352800.0
        np.testing.assert_allclose(eph.state(np.array([dt]))[0][0], ref, atol=1e-6)
        assert eph.clock(np.array(dt))[0] - eph.group_delay_s["L1CA"] == pytest.approx(clk, abs=1e-17)
    back = from_lnav(lnav)
    assert (back.toe_gps_s, back.toc_gps_s, back.m0_rad, back.af0_s) == (eph.toe_gps_s, eph.toc_gps_s, eph.m0_rad, eph.af0_s)
    with pytest.raises(ValueError, match="LNAV"):
        to_lnav(pick("G", 4, "CNAV"))


@pytest.mark.parametrize(
    ("a", "b", "limit_m"),
    [(("G", 4, "LNAV"), ("G", 4, "CNAV"), 0.5), (("J", 1, "LNAV"), ("J", 1, "CNAV"), 0.1), (("C", 20, "D1"), ("C", 20, "CNV3"), 0.5), (("C", 20, "CNV1"), ("C", 20, "CNV2"), 0.1)],
)
def test_independent_messages_of_one_satellite_agree(a, b, limit_m):
    """LNAV-type and CNAV-type messages have different parameters (A-dot, delta-n-dot) but describe one orbit and clock."""
    a, b = pick(*a), pick(*b)
    for t in np.linspace(max(a.toe_gps_s, b.toe_gps_s) - 3600, min(a.toe_gps_s, b.toe_gps_s) + 3600, 5):
        assert np.linalg.norm(position(a, t) - position(b, t)) < limit_m
        assert abs(a.clock(np.array(t - a.toe_gps_s))[0] - b.clock(np.array(t - b.toe_gps_s))[0]) * C_LIGHT_MPS < 0.6


def test_navic_successive_messages_agree():
    a, b = (e for e in NAV.ephemerides if e.system == "I")
    assert b.toe_gps_s - a.toe_gps_s == 912
    assert np.linalg.norm(position(a, b.toe_gps_s) - position(b, b.toe_gps_s)) < 2.0


def test_beidou_geo_rotation_gives_a_stationary_satellite():
    """C05 is stationed at 58.75 E; without the 5 degree rotation the orbit would be neither equatorial nor fixed."""
    eph = pick("C", 5)
    assert (eph.bds_geo, eph.message) == (True, "D2")
    assert eph.toe_gps_s == calendar_to_gps(2021, 7, 5, 22)[0] + 14
    lla = ecef_to_lla(eph.state(np.array([-3600.0, 0.0, 3600.0]))[0])
    np.testing.assert_allclose(lla[:, 1], 58.75, atol=0.1)
    assert np.abs(lla[:, 0]).max() < 2.0
    np.testing.assert_allclose(lla[:, 2], 35.786e6, atol=40e3)
    assert np.linalg.norm(eph.state(np.array([0.0]))[1]) < 100.0


@pytest.mark.parametrize("k", range(len(NAV.ephemerides)))
def test_velocity_is_the_derivative_of_position(k):
    eph = NAV.ephemerides[k]
    t, h = np.linspace(-800.0, 800.0, 9), 0.5
    if eph.system == "S":
        t = t / 4
    slope = (eph.state(t + h)[0] - eph.state(t - h)[0]) / (2 * h)
    np.testing.assert_allclose(eph.state(t)[1], slope, atol=2e-5)
    clock_slope = (eph.clock(t + 60.0)[0] - eph.clock(t - 60.0)[0]) / 120.0
    np.testing.assert_allclose(eph.clock(t)[1], clock_slope, atol=1e-15)


def test_relativistic_constants():
    """F = -2 sqrt(GM) / c^2 as printed in IS-GPS-200 (GPS) and the Galileo OS SIS ICD."""
    for system, f in (("G", -4.442807633e-10), ("E", -4.442807309e-10)):
        eph = KeplerEphemeris(system, 1, 0, 0, 5153.65, 0.01, 0.96, 0.0, 0.0, np.pi / 2 + 0.01 * 0.0)
        e_anom = np.pi / 2
        for _ in range(50):
            e_anom = np.pi / 2 + 0.01 * np.sin(e_anom)
        assert eph.clock(np.array(0.0))[0] == pytest.approx(f * 0.01 * 5153.65 * np.sin(e_anom), rel=1e-9)


def test_reader_covers_every_message_and_its_group_delays():
    kinds = {(e.system, getattr(e, "message", None)) for e in NAV.ephemerides}
    assert kinds == {("G", "LNAV"), ("G", "CNAV"), ("G", "CNV2"), ("E", "INAV"), ("E", "FNAV"), ("R", None), ("J", "LNAV"), ("J", "CNAV"), ("C", "D2"), ("C", "D1"), ("C", "CNV1"), ("C", "CNV2"), ("C", "CNV3"), ("S", None), ("I", "LNAV")}
    assert NAV.skipped == {"STO": 1}
    g = pick("G", 4, "CNAV").group_delay_s
    assert g["L5Q"] == pytest.approx(-8.789356797934e-09 + 1.178705133498e-08)  # TGD - ISC, IS-GPS-200 30.3.3.3.1.1
    # The CNV2 example has a blank orbit line: L1 C/A, L2C and L5 corrections unknown, L1C ones known.
    assert pick("G", 4, "CNV2").group_delay_s == {"L1CD": pytest.approx(-8.789356797934e-09 + 3.492459654808e-10), "L1CP": pytest.approx(-8.789356797934e-09 + 7.858034223318e-10)}
    assert pick("E", 12).group_delay_s["E1"] == -1.280568540096e-08  # I/NAV uses BGD(E1,E5b), F/NAV BGD(E1,E5a)
    assert pick("E", 11).group_delay_s["E1"] == -1.583248376846e-08
    assert pick("C", 5).group_delay_s == {"B3I": 0.0, "B1I": 0.0, "B2I": -9.5e-9}
    assert pick("R", 1).group_delay_s["G2"] == 8.381903171539e-09
    assert (pick("R", 4).frequency_channel, pick("C", 20, "CNV2").iod, pick("G", 4, "LNAV").health) == (6, 19, 63)
    for eph, radius_km in ((pick("E", 12), 29600), (pick("R", 1), 25508), (pick("S", 128), 42165)):
        assert np.linalg.norm(eph.state(np.array([0.0]))[0]) == pytest.approx(radius_km * 1e3, rel=1e-3)


def test_rinex3_layout_infers_the_message_and_rejects_damage():
    body = "\n".join(line for line in RECORDS.splitlines() if not line.startswith(">"))
    old = [b for b in RECORDS.split("> ")[1:] if b.startswith("EPH") and b.split()[2] in ("LNAV", "INAV", "FNAV", "D1", "D2", "FDMA", "SBAS")]
    assert len(old) == 11
    for block in old:
        assert parse_rinex_nav(HEADER.replace("4.01", "3.05") + block.split("\n", 1)[1]).ephemerides[0] in NAV.ephemerides
    for text, reason in ((HEADER.replace("4.01", "2.11") + body, "not supported"), (HEADER.replace("NAVIGATION", "OBSERVATION"), "navigation"), (HEADER.splitlines()[0], "END OF HEADER")):
        with pytest.raises(ValueError, match=reason):
            parse_rinex_nav(text)
    with pytest.raises(ValueError, match="lacks"):
        parse_rinex_nav(G02_RINEX3.replace("0.515359962273D+04", " " * 18))
    with pytest.raises(ValueError, match="truncated"):
        parse_rinex_nav("\n".join(G02_RINEX3.splitlines()[:6]))


def test_reference_epoch_across_week_rollover():
    """A toe late on Saturday used on Sunday: the split lies inside the pass, and the BDT week starts 14 s later."""
    eph = KeplerEphemeris("G", 1, 2451 * 604800 - 3600, 2451 * 604800 - 3600, 5153.65, 0.01, 0.96, 1.0, 0.5, 0.2, omega_dot_rad_s=-8e-9)
    sunday = SimEpoch.from_gps_week(2451, 0)
    p, v = BroadcastTrajectory(eph, sunday).state_ecef(np.array([-1.0, 0.0, 1.0]))
    np.testing.assert_allclose(p[2] - p[0], 2 * v[1], atol=1e-3)
    ref, _ = compute_sv_ecef_and_clock(to_lnav(eph), 0.0)
    np.testing.assert_allclose(p[1], ref, atol=1e-6)
    with pytest.raises(ValueError, match="reference epoch"):
        BroadcastTrajectory(eph, sunday).state_ecef(np.array([3601.0]))


def test_satellite_clock_interface():
    eph = parse_rinex_nav(G02_RINEX3).ephemerides[0]
    clock, plain = SatelliteClock(eph, DAY0, signal="L1CA"), SatelliteClock(eph, DAY0)
    assert plain.error_s(7200.0) - clock.error_s(7200.0) == pytest.approx(-0.172294676304e-07)
    for name in ("error_s", "rate"):
        assert np.shape(getattr(clock, name)(7200.0)) == np.shape(getattr(ClockModel(), name)(7200.0))
        assert getattr(clock, name)(np.array([7200.0, 7300.0])).shape == (2,)
    assert isinstance(BroadcastTrajectory(eph, DAY0), Trajectory)
    with pytest.raises(ValueError, match="group delay"):
        SatelliteClock(eph, DAY0, signal="E1")
    assert select_ephemeris(NAV.ephemerides, "I", 2, 1284171600.0).toe_gps_s == 1284171648
    with pytest.raises(ValueError, match="no ephemeris"):
        select_ephemeris(NAV.ephemerides, "G", 9, 0.0)


def test_satellite_clock_and_light_time_in_rendered_iq():
    """A tone sent by GPS PRN 2: carrier frequency and envelope delay in the IQ against range and clock differences."""
    eph = parse_rinex_nav(G02_RINEX3).ephemerides[0]
    sat = BroadcastTrajectory(eph, DAY0)
    rx = StaticTrajectory(tuple(sat.state_ecef(np.array([7000.0]))[0][0] * 6_371_000.0 / np.linalg.norm(sat.state_ecef(np.array([7000.0]))[0][0])))
    f0, rate, start = 1575.42e6, 50_000.0, 7200.0
    t = start + np.linspace(-0.02, 0.22, 25)
    track = PathTrack("los", "G02", t, light_time(sat, rx, t).delay_s, np.ones(t.size))
    pulse = np.exp(-0.5 * ((np.arange(4001) - 2000) / 300.0) ** 2)
    sources = {"tone": ArrayWaveform(np.ones(8), rate, period=8), "pulse": ArrayWaveform(pulse, rate, start_index=int(start * rate))}
    precise = parse_sp3(sp3_text(G02_SP3, 900.0)).clock("G02", DAY0)

    def travel(when):  # inertial brute force: positions rotated by hand, no light_time
        tau = 0.07
        for _ in range(8):
            a = 7.2921151467e-5 * tau
            x, y, z = sat.state_ecef(np.array([when - tau]))[0][0]
            tau = np.linalg.norm(np.array([x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a), z]) - rx.position_ecef_m) / C_LIGHT_MPS
        return tau

    for clock in (SatelliteClock(eph, DAY0), precise):
        iq = {k: render_path(s, track, tx_carrier_hz=f0, rx_center_hz=f0, rx_rate_hz=rate, start_index=int(start * rate), num_samples=10_000, tx_clock=clock)[0] for k, s in sources.items()}
        n = np.array([0, 9999])
        phase = np.unwrap(np.angle(iq["tone"]))[n] / (2 * np.pi)
        reading = [w - travel(w) + float(clock.error_s(w - travel(w))) - w for w in start + n / rate]
        assert phase[1] - phase[0] == pytest.approx(f0 * (reading[1] - reading[0]), abs=0.01)  # cycles over 0.2 s
        w = np.abs(iq["pulse"]) ** 2
        centre = np.sum(w * np.arange(w.size)) / np.sum(w) / rate - 2000 / rate
        assert centre == pytest.approx(-reading[0], abs=1e-7)


# ---------------------------------------------------------------------------------------------- GLONASS

# RTKLIB test data brdc0910.09g: slot 7 on 2009-04-01 at 00:15, 00:45 and 01:15 UTC (km, km/s, km/s^2), GPS-UTC = 15 s.
R07 = np.array([
    [-0.158585351562e4, 0.253605791016e5, 0.234644091797e4, 0.126294136047e0, -0.321713447571e0, 0.352914524078e1, 0.931322574615e-9, 0.931322574615e-9, -0.186264514923e-8],
    [-0.145723583984e4, 0.240012436523e5, 0.852624316406e4, -0.215377807617e-1, -0.117465019226e1, 0.329271888733e1, 0.931322574616e-9, 0.0, -0.279396772385e-8],
    [-0.178766845703e4, 0.212143032227e5, 0.140469975586e5, -0.375180244446e0, -0.189086723328e1, 0.280156898498e1, 0.0, -0.931322574616e-9, -0.279396772385e-8],
]) * 1e3  # fmt: skip


def glonass_record(k):
    r = R07[k]
    return GlonassEphemeris(7, 900 + 1800 * k, tuple(r[:3]), tuple(r[3:6]), tuple(r[6:]), max_age_s=1800.0)


def test_glonass_integration_meets_the_next_broadcast_state():
    for k in (0, 1):
        a, b = glonass_record(k), glonass_record(k + 1)
        pa, va = a.state(np.array([900.0]))
        pb, vb = b.state(np.array([-900.0]))
        assert np.linalg.norm(pa - pb) < 3.0
        assert np.linalg.norm(va - vb) < 5e-3


def test_glonass_against_inertial_integration():
    """Same physics integrated in a non-rotating frame by another method, with J2 from the potential's gradient."""
    eph = glonass_record(0)
    gm, ae, j2, w = 3.986004418e14, 6378136.0, 1.08262575e-3, 7.292115e-5

    def potential(r):
        n = np.linalg.norm(r)
        return gm / n * (1 - j2 * (ae / n) ** 2 * (1.5 * (r[2] / n) ** 2 - 0.5))

    def rot(t):
        c, s = np.cos(w * t), np.sin(w * t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def rhs(t, y):
        h = 200.0
        grad = [(8 * (potential(y[:3] + h * e) - potential(y[:3] - h * e)) - potential(y[:3] + 2 * h * e) + potential(y[:3] - 2 * h * e)) / (12 * h) for e in np.eye(3)]
        return np.concatenate([y[3:], np.array(grad) + rot(t) @ np.array(eph.acceleration_mps2)])

    p0, v0 = np.array(eph.position_m), np.array(eph.velocity_mps)
    y0 = np.concatenate([p0, v0 + np.cross([0, 0, w], p0)])
    for t in (-873.2, 900.0):
        y = solve_ivp(rhs, (0, t), y0, rtol=1e-11, atol=1e-6, method="DOP853").y[:, -1]
        p, v = eph.state(np.array([t]))
        np.testing.assert_allclose(p[0], rot(t).T @ y[:3], atol=2e-2)
        np.testing.assert_allclose(v[0], rot(t).T @ (y[3:] - np.cross([0, 0, w], y[:3])), atol=5e-5)


# ---------------------------------------------------------------------------------------------- SP3 and YUMA


def test_sp3_interpolation_recovers_withheld_epochs():
    """Keep every other IGS epoch and predict the ones between."""
    traj = parse_sp3(sp3_text(G02_SP3[::2], 1800.0)).trajectory("G02", DAY0)
    hidden = np.arange(5, 16, 2)
    np.testing.assert_allclose(traj.state_ecef(900.0 * hidden)[0], 1e3 * G02_SP3[hidden, :3], atol=0.02)
    np.testing.assert_allclose(traj.state_ecef(1800.0 * np.arange(11))[0], 1e3 * G02_SP3[::2, :3], atol=1e-5)
    h = 1.0
    t = np.array([4000.0, 9000.0])
    np.testing.assert_allclose(traj.state_ecef(t)[1], (traj.state_ecef(t + h)[0] - traj.state_ecef(t - h)[0]) / 2, atol=1e-4)


def test_sp3_velocity_against_the_broadcast_model():
    eph = parse_rinex_nav(G02_RINEX3).ephemerides[0]
    t = np.arange(3600.0, 12000.0, 777.0)
    v = parse_sp3(sp3_text(G02_SP3, 900.0, version="c")).trajectory("G02", DAY0).state_ecef(t)[1]
    np.testing.assert_allclose(v, BroadcastTrajectory(eph, DAY0).state_ecef(t)[1], atol=2e-3)


def test_sp3_time_systems_gaps_and_errors():
    start = {s: parse_sp3(sp3_text(G02_SP3, 900.0, s)).start_gps_s[0] - DAY0.gps_seconds for s in ("GPS", "GAL", "BDT", "UTC", "TAI")}
    assert start == {"GPS": 0, "GAL": 0, "BDT": 14, "UTC": 15, "TAI": -19}
    text = sp3_text(G02_SP3, 900.0, bad=(20,))
    sp3 = parse_sp3(text)
    with pytest.raises(ValueError, match="no clock"):
        sp3.clock("G02", DAY0).error_s(17500.0)
    assert np.isfinite(sp3.clock("G02", DAY0).error_s(100.0))
    with pytest.raises(ValueError, match="outside"):
        sp3.trajectory("G02", DAY0).state_ecef(np.array([-1.0]))
    with pytest.raises(ValueError, match="G03"):
        sp3.trajectory("G03", DAY0)
    gap = G02_SP3.copy()
    gap[3, :3] = 0.0
    with pytest.raises(ValueError, match="missing positions"):
        parse_sp3(sp3_text(gap, 900.0)).trajectory("G02", DAY0).state_ecef(np.array([2000.0]))
    for damaged, reason in ((text.replace("#d", "#a"), "SP3-c"), (text.replace(" 1 30  0.0", " 1 31  0.0"), "uniformly"), (text.replace("GPS ccc", "XYZ ccc"), "time system")):
        with pytest.raises(ValueError, match=reason):
            parse_sp3(damaged)


YUMA = """\
******** Week 402 almanac for PRN-01 ********
ID:                         01
Health:                     000
Eccentricity:               0.2445697784E-002
Time of Applicability(s):  405504.0000
Orbital Inclination(rad):   0.9555525854
Rate of Right Ascen(r/s):  -0.8080336578E-008
SQRT(A)  (m 1/2):           5153.675293
Right Ascen at Week(rad):  -0.2130997422E+001
Argument of Perigee(rad):   0.159593549
Mean Anom(rad):            -0.1478971698E+001
Af0(s):                     0.1010894775E-003
Af1(s/s):                  -0.7275957614E-011
week:                        402
"""


def test_yuma_almanac():
    """USCG NAVCEN almanac block; week 402 is 2450 modulo 1024 (December 2026)."""
    near = 2450 * 604800.0
    a, b = parse_yuma(YUMA + "\n" + YUMA.replace("ID:                         01", "ID:                         02"), near)
    assert (a.prn, b.prn, a.toe_gps_s) == (1, 2, 2450 * 604800 + 405504)
    assert (a.i0_rad, a.omega0_rad, a.sqrt_a_m05, a.af0_s) == (0.9555525854, -2.130997422, 5153.675293, 1.010894775e-4)
    p = a.state(np.array([0.0]))[0][0]
    ref, _ = compute_sv_ecef_and_clock(to_lnav(a), 405504.0)
    np.testing.assert_allclose(p, ref, atol=1e-6)
    with pytest.raises(ValueError, match="lacks"):
        parse_yuma(YUMA.replace("Mean Anom", "Mean Xnom"), near)
