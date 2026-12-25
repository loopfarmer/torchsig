"""Light-time solution against an independent inertial-frame root finder and closed-form Sagnac terms."""

import numpy as np
import pytest
from scipy.optimize import brentq

from torchsig.world.contracts import StaticTrajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import OMEGA_EARTH_RAD_S, lla_to_ecef
from torchsig.world.orbits.constellations import geostationary, gps, starlink
from torchsig.world.orbits.lighttime import light_time

C = 299_792_458.0
EPOCH = SimEpoch.from_gps_week(2450, 172_800)
SITE = StaticTrajectory(tuple(lla_to_ecef(np.array([35.0, -100.0, 300.0]))))


class Mover:
    """Aircraft-like receiver: constant ECEF velocity."""

    p0 = lla_to_ecef(np.array([35.2, -100.5, 10_000.0]))
    v = np.array([180.0, -90.0, 60.0])

    def state_ecef(self, t_s):
        t = np.atleast_1d(t_s)
        return self.p0 + self.v * t[:, None], np.tile(self.v, (t.size, 1))


def to_inertial(p, t):
    """ECEF point at time ``t`` in the inertial frame aligned with ECEF at t = 0."""
    a = OMEGA_EARTH_RAD_S * t
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ p


CASES = {"gps": lambda: gps(EPOCH)[3].trajectory, "leo": lambda: starlink(EPOCH)[700].trajectory, "geo": lambda: geostationary(EPOCH, {"X": -100.0})[0].trajectory}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("rx", [SITE, Mover()], ids=["fixed", "moving"])
def test_against_inertial_brute_force(name, rx):
    tx = CASES[name]()
    t_rx = np.array([-20.0, 0.0, 333.3])
    lt = light_time(tx, rx, t_rx)
    for k, t in enumerate(t_rx):
        r_rx = to_inertial(rx.state_ecef(np.array([t]))[0][0], t)

        def miss(tau, t=t, r_rx=r_rx):
            return np.linalg.norm(to_inertial(tx.state_ecef(np.array([t - tau]))[0][0], t - tau) - r_rx) - C * tau

        tau = brentq(miss, 1e-4, 0.3, xtol=1e-16, rtol=1e-15)
        assert abs(tau - lt.delay_s[k]) * C < 1e-4  # 0.1 mm
        r_tx = to_inertial(tx.state_ecef(np.array([t - tau]))[0][0], t - tau)
        np.testing.assert_allclose(to_inertial(lt.tx_ecef_rx_frame[k], t), r_tx, atol=1e-3)
        u = (r_tx - r_rx) / np.linalg.norm(r_tx - r_rx)
        np.testing.assert_allclose(to_inertial(lt.aoa_ecef[k], t), u, atol=1e-10)
        np.testing.assert_allclose(to_inertial(lt.aod_ecef[k], t - tau), -u, atol=1e-10)  # emission-instant axes


@pytest.mark.parametrize("name", CASES)
def test_delay_rate_is_the_numerical_derivative(name):
    tx, rx = CASES[name](), Mover()
    t = np.linspace(0.0, 600.0, 13)
    h = 0.5
    d = {k: light_time(tx, rx, t + k * h).delay_s for k in (-2, -1, 1, 2)}
    slope = (d[-2] - d[2] + 8.0 * (d[1] - d[-1])) / (12.0 * h)
    np.testing.assert_allclose(light_time(tx, rx, t).delay_rate * C, slope * C, atol=2e-5)  # m/s


def test_sagnac_term_of_gps():
    """Ashby (Living Rev. Relativity 2003): the Sagnac correction is 2 omega A_E / c^2 and stays below 133 ns for GPS."""
    worst = 0.0
    for sat in gps(EPOCH):
        for lat, lon in ((0.0, 0.0), (0.0, 90.0), (0.0, 180.0), (0.0, 270.0)):
            r = lla_to_ecef(np.array([lat, lon, 0.0]))
            lt = light_time(sat.trajectory, StaticTrajectory(tuple(r)), np.array([0.0]))
            s = sat.trajectory.state_ecef(-lt.delay_s)[0][0]
            if (s - r) @ r < 0.0:
                continue
            sagnac = lt.delay_s[0] - np.linalg.norm(s - r) / C
            assert sagnac == pytest.approx(OMEGA_EARTH_RAD_S * (s[0] * r[1] - s[1] * r[0]) / C**2, abs=2e-12)
            worst = max(worst, abs(sagnac))
    assert 100e-9 < worst < 137e-9


def test_fixed_pair_is_constant_but_not_reciprocal():
    """Two ground-fixed points: zero rate; east- and westward delays differ by twice the Sagnac term."""
    a, b = (StaticTrajectory(tuple(lla_to_ecef(np.array([0.0, lon, 20_000.0])))) for lon in (0.0, 4.0))
    ab, ba = light_time(a, b, 0.0), light_time(b, a, 0.0)
    assert abs(ab.delay_rate[0]) < 1e-18
    pa, pb = np.array(a.position_ecef_m), np.array(b.position_ecef_m)
    assert ab.delay_s[0] - ba.delay_s[0] == pytest.approx(2 * OMEGA_EARTH_RAD_S * (pa[0] * pb[1] - pa[1] * pb[0]) / C**2, rel=1e-4)


def test_invalid_input():
    class Broken:
        def state_ecef(self, t_s):
            return np.full((np.size(t_s), 3), np.nan), np.zeros((np.size(t_s), 3))

    with pytest.raises(ValueError, match="non-finite"):
        light_time(Broken(), SITE, 0.0)
    with pytest.raises(ValueError, match="iterations"):
        light_time(SITE, SITE, 0.0, iterations=0)
