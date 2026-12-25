"""Troposcatter geometry against traced rays and plane trigonometry, level against P.617/P.2001, and its place in a scene."""

from datetime import datetime, timezone

import numpy as np
import pytest

from torchsig.world import antennas, atmosphere, frames
from torchsig.world.atmosphere import effects, profile, rays
from torchsig.world.atmosphere.troposcatter import Troposcatter, troposcatter_loss_db
from torchsig.world.contracts import ArrayWaveform
from torchsig.world.epoch import SimEpoch
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import static_lla

C, R = 299_792_458.0, 6_371_000.0
RADIUS_K = 4.0 / 3.0 * R
EPOCH = SimEpoch.from_utc(datetime(2026, 6, 21, 20, 0, tzinfo=timezone.utc))
STANDARD = profile.standard_atmosphere()
T = np.linspace(0.0, 1.0, 5)
F = 600e6


class Unity:
    """Stands in for a scene whose antennas are isotropic and co-polarised."""

    @staticmethod
    def with_antennas(_tx, _rx, track, *, mirror):
        assert not mirror
        return track


class Inbound:
    """Level flight along the equator towards longitude zero, from 300 km out at 250 m/s."""

    def state_ecef(self, t_s):
        t = np.atleast_1d(np.asarray(t_s, dtype=float))
        lon, r = (300e3 - 250.0 * t) / R, frames.WGS84_A_M + 3000.0
        up, east = np.column_stack([np.cos(lon), np.sin(lon), 0.0 * t]), np.column_stack([-np.sin(lon), np.cos(lon), 0.0 * t])
        return r * up, -250.0 * r / R * east


def nodes(h_tx, h_rx, distance_m):
    h = antennas.Isotropic("H")
    # the model measures the central angle on a 6371 km sphere, so place the end by that angle
    tx = Transmitter("t", static_lla(0.0, 0.0, h_tx), ArrayWaveform(np.ones(64), 1e5, period=64), F, 1.0, antenna=h)
    return tx, Receiver("r", static_lla(0.0, np.degrees(distance_m / R), h_rx), (Channel(F, 1e5),), antenna=h)


def scatter(h_tx, h_rx, distance_m, *, f=F, t=T, **kw):
    tx, rx = nodes(h_tx, h_rx, distance_m)
    return Troposcatter(**kw)(Unity, tx, rx, t, f), light_time(tx.trajectory, rx.trajectory, t)


def elevation(direction, position):
    return np.arcsin(np.sum(direction * frames.unit(position), axis=-1))


def free_space_db(f, d):
    return 20.0 * np.log10(4.0 * np.pi * d * f / C)


def test_loss_formula_by_hand():
    # 3 GHz, 400 km, 40 mrad: H = 4 km, h = 1.69893 km; equatorial M = 39.6, gamma = 0.33; 2 x 40 dBi couple 0.07 exp(4.4) = 5.702 dB
    by_hand = 39.6 + 104.3136 + 26.0206 + 48.0618 + 16.0143 + 2.4332 + 5.7016
    assert troposcatter_loss_db(3e9, 400e3, 40e-3, climate="equatorial", gains_dbi=80.0) == pytest.approx(by_hand, abs=2e-3)
    with pytest.raises(ValueError, match="climate"):
        troposcatter_loss_db(3e9, 400e3, 40e-3, climate="lunar")


@pytest.mark.parametrize(("h_tx", "h_rx", "distance_m"), [(20.0, 20.0, 300e3), (5000.0, 20.0, 450e3), (20.0, 5000.0, 450e3)])
def test_lowest_scatterer_against_traced_horizon_rays(h_tx, h_rx, distance_m):
    """Trace the grazing ray of each end through the standard atmosphere to where they cross."""
    x = np.arange(1e3, distance_m, 1e3)

    def grazing(height):
        down = np.linspace(-1.3, -0.7, 4001) * np.sqrt(2.0 * height / RADIUS_K)
        ends = rays.ray_fan(STANDARD, height, down, x[[-1]])[0][:, 0]
        launch = down[np.flatnonzero(np.isfinite(ends))[0]]
        z, path = rays.ray_fan(STANDARD, height, np.array([launch]), x)
        return launch, z[0], path[0]

    (e_tx, z_tx, s_tx), (e_rx, z_rx, s_rx) = grazing(h_tx), grazing(h_rx)
    gap = z_tx - z_rx[::-1]
    (i,) = np.flatnonzero((gap[:-1] < 0.0) & (gap[1:] >= 0.0))
    cross = np.interp(0.0, gap[i : i + 2], x[i : i + 2])
    traced = np.interp(cross, x, s_tx) + np.interp(distance_m - cross, x, s_rx)

    paths, lt = scatter(h_tx, h_rx, distance_m, paths=400, drift_mps=0.0)
    first = min(paths, key=lambda p: p.delay_s[0])
    straight = rays.trace_direct(profile.AtmosphereProfile.from_refractivity([0.0, 1e5], [0.0, 0.0]), h_tx, h_rx, distance_m / R)
    extra = traced - (straight.optical_path_m[0] - straight.excess_path_m[0])
    assert (first.delay_s[0] - lt.delay_s[0]) * C == pytest.approx(extra, abs=6.0)  # of 90 to 190 m
    assert elevation(first.aod_ecef[0], lt.tx_ecef_rx_frame[0]) == pytest.approx(e_tx, abs=1.5e-3)
    assert elevation(first.aoa_ecef[0], lt.rx_ecef[0]) == pytest.approx(e_rx, abs=1.5e-3)


def test_delays_and_doppler_follow_from_the_directions():
    """Law of sines for the triangle terminal-scatterer-terminal over the enlarged Earth, and bistatic Doppler of a vertical drift."""
    d, h_tx, h_rx = 350e3, 1500.0, 50.0
    paths, lt = scatter(h_tx, h_rx, d, paths=300, drift_mps=4.0, seed=3)
    tilt, sag = (h_rx - h_tx) / d, 0.5 * d / RADIUS_K
    a = np.array([elevation(p.aod_ecef[0], lt.tx_ecef_rx_frame[0]) for p in paths]) - tilt + sag
    b = np.array([elevation(p.aoa_ecef[0], lt.rx_ecef[0]) for p in paths]) + tilt + sag
    detour = d * (np.sin(a) + np.sin(b) - np.sin(a + b)) / np.sin(a + b)
    delay = np.array([p.delay_s[0] for p in paths]) * C
    np.testing.assert_allclose(delay - delay.min(), detour - detour.min(), atol=0.02 * np.ptp(detour))
    power = np.array([np.abs(p.gain[0]) ** 2 for p in paths])
    mean = np.sum(power * delay) / power.sum()
    assert 0.05e-6 < np.sqrt(np.sum(power * (delay - mean) ** 2) / power.sum()) / C < 0.5e-6  # tenths of a microsecond over a few hundred km
    rate = np.array([(p.delay_s[-1] - p.delay_s[0]) / (T[-1] - T[0]) for p in paths]) * C
    speed = rate / (a + b)
    assert np.std(speed) == pytest.approx(4.0, rel=0.12)  # 4 % standard error
    assert abs(np.corrcoef(speed, a + b)[0, 1]) < 0.2
    assert all(p.phase_delay_s is None for p in paths)


def test_directions_point_at_each_other_in_azimuth():
    paths, lt = scatter(20.0, 20.0, 300e3)
    for p in paths:
        np.testing.assert_allclose(np.linalg.norm(p.aoa_ecef, axis=1), 1.0, atol=1e-12)
        assert np.all(np.sum(p.aod_ecef * -p.aoa_ecef, axis=1) > 0.99)
        assert np.all(np.sum(p.aod_ecef * lt.aod_ecef, axis=1) > 0.99)


def rayleigh_power(h_tx, h_rx, d, f=F, draws=1500, **kw):
    fields = []
    for seed in range(draws):
        paths, _ = scatter(h_tx, h_rx, d, f=f, t=T[:2], seed=seed, **kw)
        fields.append(sum(p.gain[0] * np.exp(-2j * np.pi * np.mod(f * p.delay_s[0], 1.0)) for p in paths))
    return np.abs(np.array(fields)) ** 2


def test_loss_is_the_median_of_rayleigh_fading():
    # 40 mrad at 340 km: both the P.617 form and the P.2001 limit, evaluated by hand
    d = 0.040 * RADIUS_K
    power = rayleigh_power(0.0, 0.0, d)
    p617 = float(troposcatter_loss_db(F, d, 0.040))
    limit = 29.73 + 30.0 * np.log10(600.0) + 20.0 * np.log10(d / 1e3) + 0.573 * 40.0 + 20.0
    assert limit - p617 == pytest.approx(2.0, abs=1.0)
    assert -10.0 * np.log10(np.median(power)) == pytest.approx(limit, abs=0.4)  # 0.16 dB standard error
    assert np.mean(power) / np.median(power) == pytest.approx(1.0 / np.log(2.0), rel=0.12)
    assert np.mean(power**2) / np.mean(power) ** 2 == pytest.approx(2.0, rel=0.15)


@pytest.mark.parametrize(("h_tx", "h_rx", "f"), [(30.0, 30.0, 100e6), (300.0, 10.0, 600e6), (10e3, 10.0, 1.09e9), (25e3, 10.0, 4e9)])
def test_level_is_far_below_free_space_at_the_horizon_and_falls_beyond(h_tx, h_rx, f):
    """P.617 alone would come up 5 to 20 dB below free space at a grazing angle, above the diffracted field."""
    horizon = np.sqrt(2.0 * RADIUS_K * h_tx) + np.sqrt(2.0 * RADIUS_K * h_rx)
    assert scatter(h_tx, h_rx, 0.99 * horizon, f=f)[0] == []
    level = []
    for beyond in (100.0, 5e3, 50e3, 200e3):
        d = horizon + beyond
        paths, _ = scatter(h_tx, h_rx, d, f=f)
        level.append(10.0 * np.log10(sum(np.abs(p.gain[0]) ** 2 for p in paths)) + free_space_db(f, d))
    assert -60.0 < level[0] < -35.0
    assert np.all(np.diff(level) < 0.0)


def test_satellites_get_no_scatter_path():
    """A 550 km orbit is hidden from 2640 km on; rays bent by a constant 4/3 factor would reach it to 3060 km and place strong scatter there."""
    for d in (2700e3, 3110e3, 4000e3, 15000e3):
        assert scatter(550e3, 10.0, d, f=1.5e9)[0] == []


def test_aircraft_flying_over_the_horizon_gains_the_path_on_the_way():
    tx = Transmitter("t", Inbound(), ArrayWaveform(np.ones(64), 1e5, period=64), F, 1.0)
    rx = Receiver("r", static_lla(0.0, 0.0, 10.0), (Channel(F, 1e5),))
    t = np.linspace(0.0, 400.0, 401)
    horizon = np.sqrt(2.0 * RADIUS_K * 3000.0) + np.sqrt(2.0 * RADIUS_K * 10.0)
    paths = Troposcatter()(Unity, tx, rx, t, F)
    assert len(paths) == 12
    setting = (300e3 - horizon) / 250.0
    lt = light_time(tx.trajectory, rx.trajectory, t)
    for p in paths:
        assert p.t_s[0] == 0.0
        assert p.t_s[-1] == pytest.approx(setting, abs=1.5)
        k = p.t_s.size
        extra = (p.delay_s - lt.delay_s[:k]) * C
        assert 0.0 < extra[-1] < 150.0
        assert np.max(np.abs(np.diff(extra, 2))) < 1e-2


def test_scene_adds_scatter_to_the_diffracted_field():
    """Just beyond the horizon diffraction dominates, far out scatter does; the two add in power on average."""
    fx = [effects.TroposphereEffect(STANDARD), effects.DuctingEffect(STANDARD)]
    share = []
    for d in (75e3, 130e3, 220e3):
        tx, rx = nodes(100.0, 30.0, d)
        scene = WorldScene(EPOCH, [tx], [rx], duration_s=1e-3, effects=fx, scatter_models=[Troposcatter(seed=2)])
        tracks = scene.tracks("t", "r")
        assert [p.kind for p in tracks] == ["los"] + ["troposcatter"] * 12
        phasor = [p.gain[0] * np.exp(-2j * np.pi * np.mod(F * p.carrier_delay_s[0], 1.0)) for p in tracks]
        level = np.mean(np.abs(scene.capture("r", stems=True).stems["t"]) ** 2)
        assert level == pytest.approx(np.abs(sum(phasor)) ** 2, rel=0.03)
        total, alone = [], []
        for seed in range(300):
            other = [p.gain[0] * np.exp(-2j * np.pi * np.mod(F * p.delay_s[0], 1.0)) for p in Troposcatter(seed=seed)(scene, tx, rx, tracks[0].t_s[:2], F)]
            total.append(np.abs(phasor[0] + sum(other)) ** 2)
            alone.append(np.sum(np.abs(other) ** 2))
        assert np.mean(total) == pytest.approx(np.abs(phasor[0]) ** 2 + np.mean(alone), rel=0.15)
        share.append(np.mean(alone) / np.abs(phasor[0]) ** 2)
    assert share[0] < 0.1
    assert share[-1] > 100.0


def test_reproducible_per_link_and_exported():
    one, two, other = (scatter(20.0, 20.0, 300e3, seed=s)[0] for s in (1, 1, 2))
    np.testing.assert_array_equal([p.gain for p in one], [p.gain for p in two])
    assert not np.allclose([p.gain for p in one], [p.gain for p in other], atol=0.0)
    assert atmosphere.Troposcatter is Troposcatter
    assert atmosphere.troposcatter_loss_db is troposcatter_loss_db
    for bad in ({"paths": 0}, {"climate": "lunar"}, {"k_factor": 0.0}):
        with pytest.raises(ValueError, match="need"):
            Troposcatter(**bad)
