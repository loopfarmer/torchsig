"""Scene engine: link physics, blockage, knots, ownership of effects and block-independent rendering."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from torchsig.receivers.chain import ReceiverConfig
from torchsig.world import antennas as ant
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, PathTrack, StaticTrajectory
from torchsig.world.frames import WGS84_A_M, WGS84_B_M, ecef_to_lla, lla_to_ecef, unit
from torchsig.world.occlusion import TargetScatter, make_target
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.scene import Channel, GroundReflection, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import WaypointTrajectory, balloon_payload, static_lla

from .test_scene_measurements import EPOCH, FS, CircularOrbit, noise_waveform

SITE = (35.0, -100.0, 300.0)
V = ant.Isotropic("V")


def cw(fs=FS):
    return ArrayWaveform(np.ones(64), fs, period=64)


def ground_link(range_m, h_tx, h_rx, f=300e6, pol="V", ground=None, **kw):
    """Two masts ``range_m`` apart along a meridian over the bare ellipsoid."""
    lat2 = np.degrees(range_m / 6_356_000.0)
    a = ant.Isotropic(pol)
    return WorldScene(
        EPOCH,
        [Transmitter("t", static_lla(35.0 + lat2, -100.0, h_tx), cw(), f, 1.0, antenna=a)],
        [Receiver("r", static_lla(35.0, -100.0, h_rx), (Channel(f, FS),), antenna=a)],
        duration_s=1e-3,
        ground=ground,
        **kw,
    )


# ---------------------------------------------------------------------------------------------------------------- physics


def test_two_ray_fourth_power_law_and_interference():
    """Beyond the breakpoint 4 h1 h2 / lambda the received power tends to P h1^2 h2^2 / d^4, whatever the frequency."""
    h1, h2, d = 12.0, 8.0, 6000.0
    link = ground_link(d, h1, h2, pol="H", ground=GroundReflection()).truth().links["t", "r"]
    # effective heights over the local tangent plane at the mirror point
    d1 = d * h1 / (h1 + h2)
    e1, e2 = h1 - d1**2 / (2 * 6.37e6), h2 - (d - d1) ** 2 / (2 * 6.37e6)
    assert link.coherent_rssi_dbm[0] == pytest.approx(10 * np.log10((e1 * e2) ** 2 / d**4) + 30, abs=0.7)
    # close in, over a nearly perfect conductor, horizontal polarisation gives 2 sin(k h1 h2 / d)
    h1, h2, d = 20.0, 5.0, 700.0
    link = ground_link(d, h1, h2, pol="H", ground=GroundReflection(conductivity_s_m=1e9)).truth().links["t", "r"]
    k = 2 * np.pi * 300e6 / C_LIGHT_MPS
    delta = np.hypot(d, h1 + h2) - np.hypot(d, h1 - h2)
    direct = next(p for p in link.paths if p.kind == "los").power_w[0]
    assert 10 ** ((link.coherent_rssi_dbm[0] - 30) / 10) == pytest.approx(direct * (2 * np.sin(k * delta / 2)) ** 2, rel=0.03)


def test_two_ray_iq_matches_coherent_truth():
    scene = ground_link(900.0, 20.0, 5.0, ground=GroundReflection())
    iq = scene.capture("r", stems=True).stems["t"][0]
    link = scene.truth().links["t", "r"]
    assert 10 * np.log10(np.mean(np.abs(iq) ** 2)) + 30 == pytest.approx(link.coherent_rssi_dbm[0], abs=1e-3)
    assert abs(link.coherent_rssi_dbm[0] - link.rssi_dbm[0]) > 0.1


def test_brewster_angle_removes_vertical_reflection():
    eps = 9.0
    psi = np.arctan(1 / np.sqrt(eps))
    h = 50.0
    sc = {pol: ground_link(2 * h / np.tan(psi), h, h, f=3e9, pol=pol, ground=GroundReflection(eps, 0.0)) for pol in ("V", "H")}
    ratio = {pol: next(p for p in s.truth().links["t", "r"].paths if p.kind == "ground").power_w[0] / next(p for p in s.truth().links["t", "r"].paths if p.kind == "los").power_w[0] for pol, s in sc.items()}
    assert ratio["V"] < 1e-5
    gamma_h = (np.sin(psi) - np.sqrt(eps - np.cos(psi) ** 2)) / (np.sin(psi) + np.sqrt(eps - np.cos(psi) ** 2))
    assert ratio["H"] == pytest.approx((gamma_h * np.cos(psi)) ** 2, rel=2e-3)


def test_reflected_circular_wave_reverses_hand():
    """A steep reflection turns RHCP into LHCP, which is why GNSS antennas reject it."""
    tx = Transmitter("sv", static_lla(35.0, -100.02, 20_000.0), cw(), 1.5e9, 1.0)
    scene = {hand: WorldScene(EPOCH, [tx], [Receiver("r", static_lla(35.0, -100.0, 10.0), (Channel(1.5e9, FS),), antenna=ant.Isotropic(hand))], duration_s=1e-3, ground=GroundReflection()) for hand in ("RHCP", "LHCP")}
    p = {hand: next(q for q in s.truth().links["sv", "r"].paths if q.kind == "ground").power_w[0] for hand, s in scene.items()}
    assert p["LHCP"] > 100 * p["RHCP"]


@pytest.mark.parametrize(("dlat", "dlon", "h_tx", "h_rx"), [(0.4, 0.5, 9000.0, 900.0), (0.0, 1.5, 10_000.0, 2000.0), (3.0, 4.0, 550e3, 30.0)])
def test_specular_point_is_the_shortest_reflected_path(dlat, dlon, h_tx, h_rx):
    """Fermat: minimise the path over the real ellipsoid with a general-purpose optimiser."""
    tx, rx = static_lla(35 + dlat, -100 + dlon, h_tx), static_lla(35, -100, h_rx)
    scene = WorldScene(EPOCH, [Transmitter("t", tx, cw(), 1e9, 1.0)], [Receiver("r", rx, (Channel(1e9, FS),))], duration_s=1e-3, ground=GroundReflection())
    ground = next(p for p in scene.tracks("t", "r") if p.kind == "ground")
    p, r = np.array(tx.position_ecef_m), np.array(rx.position_ecef_m)
    foot = ecef_to_lla(p)[:2]

    def length(x):
        s = lla_to_ecef(np.array([35 + x[0] * (foot[0] - 35) + 0.01 * x[1], -100 + x[0] * (foot[1] + 100) - 0.01 * x[1], 0.0]))
        return np.linalg.norm(p - s) + np.linalg.norm(r - s)

    best = min(minimize(length, (x0, 0.0), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-7, "maxiter": 4000}).fun for x0 in (0.01, 0.2))
    direct = np.linalg.norm(p - r)
    los = next(q for q in scene.tracks("t", "r") if q.kind == "los")
    excess = (ground.delay_s[0] - los.delay_s[0]) * C_LIGHT_MPS
    # Sagnac shifts both paths almost equally (metres to a LEO), so compare the difference
    assert excess == pytest.approx(best - direct, abs=2e-3 + 2e-5 * (best - direct))


def test_earth_blocks_the_satellite_below_the_horizon():
    """Rise time against the tangent-line condition solved analytically on the ellipsoid."""
    sat, site = CircularOrbit(17.0, -122.0, 550e3), static_lla(35.0, -100.0, 0.0)
    t = np.arange(0, 400, 0.05)
    p = sat.state_ecef(t)[0]
    r = np.array(site.position_ecef_m)
    normal = r / np.array([WGS84_A_M, WGS84_A_M, WGS84_B_M]) ** 2
    rise = t[np.flatnonzero((p - r) @ normal > 0)[0]]
    assert 20 < rise < 380
    scene = WorldScene(EPOCH, [Transmitter("sat", sat, cw(1e4), 137e6, 10.0)], [Receiver("r", site, (Channel(137e6, 1e4),))], duration_s=10.0, start_s=rise - 5.0)
    (los,) = scene.tracks("sat", "r")
    assert los.t_s[0] == pytest.approx(rise, abs=0.3)
    stem = scene.capture("r", stems=True).stems["sat"][0]
    on = np.flatnonzero(np.abs(stem) > 0.5 * np.abs(stem).max())
    assert scene.start_s + on[0] / 1e4 == pytest.approx(los.t_s[0], abs=0.01)
    assert np.isnan(scene.truth().links["sat", "r"].delay_s[0])
    assert np.isfinite(scene.truth().links["sat", "r"].delay_s[-1])
    assert scene.truth().links["sat", "r"].rssi_dbm[0] == -np.inf


def test_radio_horizon_rule_and_blockage_override():
    """d[km] = 4.12 (sqrt(h1) + sqrt(h2)) for a 4/3 Earth."""
    d = 4.12e3 * (np.sqrt(100.0) + np.sqrt(25.0))
    assert ground_link(0.99 * d, 100.0, 25.0).tracks("t", "r")
    beyond = ground_link(1.01 * d, 100.0, 25.0)
    assert not beyond.tracks("t", "r")
    assert [s.reason for s in beyond.skipped] == ["earth_blocked"]
    assert not ground_link(0.99 * d, 100.0, 25.0, k_factor=1.0).tracks("t", "r")

    class Duct:
        name, handles_earth_blockage = "duct", True

        def apply(self, track, **_):
            assert track.info["earth_blocked"].all()
            return replace(track, gain=track.gain * 0.5)

    assert not ground_link(3e6, 100.0, 25.0, effects=[Duct()]).tracks("t", "r")  # a ray 180 km down is beyond any duct
    (trk,) = ground_link(1.01 * d, 100.0, 25.0, effects=[Duct()]).tracks("t", "r")
    assert abs(trk.gain[0]) == pytest.approx(0.5 * C_LIGHT_MPS / 300e6 / (4 * np.pi * trk.delay_s[0] * C_LIGHT_MPS), rel=1e-6)


# ------------------------------------------------------------------------------------------------------------------ knots


@pytest.mark.parametrize("case", ["leo_ku", "spinning_payload", "jet_turn"])
def test_interpolated_carrier_phase_stays_within_tolerance(case):
    f, duration, trajectory, antenna = {
        "leo_ku": (14.5e9, 20.0, CircularOrbit(36.0, -98.0, 550e3), ant.Isotropic()),
        "spinning_payload": (1.68e9, 8.0, balloon_payload(static_lla(35.2, -99.8, 15_000.0), spin_rate_hz=1.0), ant.Mounted(ant.Dipole(), roll_deg=90.0)),
        "jet_turn": (10e9, 60.0, WaypointTrajectory([(35.1, -100.2, 9000), (35.1, -100.0, 9000), (35.3, -99.9, 9000)], [-10, 30, 90]), ant.Isotropic()),
    }[case]
    scene = WorldScene(EPOCH, [Transmitter("t", trajectory, cw(), f, 1.0, antenna=antenna)], [Receiver("r", static_lla(*SITE), (Channel(f, FS),))], duration_s=duration)
    (trk,) = scene.tracks("t", "r")
    t = np.random.default_rng(9).uniform(0, duration, 3000)
    err = CubicSpline(trk.t_s, trk.delay_s)(t) - light_time(trajectory, static_lla(*SITE), t).delay_s
    assert np.abs(err).max() * 2 * np.pi * f < 0.01
    gain = CubicSpline(trk.t_s, trk.gain)(t)
    tx, rx = scene.transmitters["t"], scene.receivers["r"]
    assert np.abs(gain - scene._direct(tx, rx, t).gain).max() < 2e-3 * np.abs(trk.gain).max()
    if case == "spinning_payload":
        assert trk.t_s.size > 8 * 8  # must resolve the spin, not alias it


def test_position_jump_is_refused():
    class Jumping:
        def state_ecef(self, t_s):
            t = np.atleast_1d(t_s)
            p = np.tile(lla_to_ecef(np.array([35.1, -100.0, 3000.0])), (t.size, 1))
            p[t > 0.51] += 5.0
            return p, np.zeros_like(p)

    scene = WorldScene(EPOCH, [Transmitter("t", Jumping(), cw(), 10e9, 1.0)], [Receiver("r", static_lla(*SITE), (Channel(10e9, FS),))], duration_s=1.0)
    with pytest.raises(ValueError, match="abruptly"):
        scene.tracks("t", "r")


# -------------------------------------------------------------------------------------------------------------- rendering


def busy_scene(**kw):
    jet = WaypointTrajectory.at_speed([(35.1, -100.2, 9000), (35.2, -99.8, 9000)], 230.0)
    tx = [
        Transmitter("jet", jet, noise_waveform(), 1.0902e9, 5.0, clock=ClockModel.from_preset("tcxo", seed=1)),
        Transmitter("mast", static_lla(35.05, -100.0, 350.0), noise_waveform(seed=3), 1.0896e9, 1e-4, antenna=ant.Dipole()),
        Transmitter("far", static_lla(36.0, -100.0, 310.0), cw(), 1.09e9, 1.0),
        Transmitter("other_band", static_lla(35.05, -100.0, 350.0), cw(), 1.2e9, 1.0),
        Transmitter("whisper", static_lla(35.05, -100.0, 350.0), cw(), 1.09e9, 1e-20),
    ]
    rx = [Receiver("r", static_lla(*SITE), (Channel(1.09e9, FS),), array=ant.ArrayGeometry.ula(2, 0.13), clock=ClockModel.from_preset("ocxo", seed=2), **kw)]
    return WorldScene(EPOCH, tx, rx, duration_s=0.075, start_s=0.02, seed=11, ground=GroundReflection(), surface_height_m=290.0)


def test_blocks_are_identical_for_any_size():
    whole = busy_scene().capture("r")
    assert whole.iq.shape == (2, 150_000)
    assert whole.start_index == 40_000
    for size in (150_000, 7_777, 65_536):
        blocks = list(busy_scene().iter_blocks("r", block_size=size))
        assert max(b.iq.shape[1] for b in blocks) <= size
        assert [b.start_index for b in blocks] == [40_000 + i * size for i in range(len(blocks))]
        np.testing.assert_array_equal(np.concatenate([b.iq for b in blocks], axis=1), whole.iq)


def test_stems_sum_to_the_mixture_and_seed_controls_noise():
    scene = busy_scene()
    cap = scene.capture("r", stems=True)
    assert set(cap.stems) == {"jet", "mast"}
    residue = cap.iq - sum(cap.stems.values())
    assert np.mean(np.abs(residue) ** 2) == pytest.approx(cap.noise_power_w, rel=0.02)
    assert abs(np.vdot(residue[0], residue[1])) / np.linalg.norm(residue[0]) ** 2 < 0.01  # elements have independent noise
    other = WorldScene(EPOCH, list(scene.transmitters.values()), list(scene.receivers.values()), duration_s=0.075, start_s=0.02, seed=12, ground=GroundReflection(), surface_height_m=290.0)
    assert not np.array_equal(other.capture("r").iq, cap.iq)


def test_skipped_links_are_recorded():
    scene = busy_scene()
    assert {(s.tx_id, s.reason) for s in scene.skipped if s.path_id is None or s.path_id.endswith(":los")} == {("far", "earth_blocked"), ("other_band", "out_of_band"), ("whisper", "negligible_power")}
    table = scene.link_budget_table()
    assert len(table.splitlines()) == 2 + 5
    for word in ("earth_blocked", "out_of_band", "negligible_power", "jet"):
        assert word in table


def test_link_budget_table_adds_up():
    f, d = 2.4e9, 10_000.0
    tx = Transmitter("t", static_lla(35.0, -100.0, 300.0 + d), cw(), f, 2.0, antenna=ant.PatchElement(12.0), attitude=ant.FixedAttitude(pitch_deg=-90.0))
    rx = Receiver("r", static_lla(*SITE), (Channel(f, FS),), antenna=ant.PatchElement(5.0), attitude=ant.FixedAttitude(pitch_deg=90.0, roll_deg=0.0))
    row = WorldScene(EPOCH, [tx], [rx], duration_s=1e-3).link_budget_table().splitlines()[2].split()
    fspl = 32.44778 + 20 * np.log10(d / 1e3) + 20 * np.log10(f / 1e6)  # the usual engineering form
    assert float(row[13]) == pytest.approx(33.01 + 12.0 + 5.0 - fspl, abs=0.06)
    assert float(row[4]) == pytest.approx(10.0)
    assert row[-1] == "ok"


def test_noisy_clock_is_coherent_from_the_first_sample():
    """A fast transmitter seen over a long path: its offset must be there before one light time has passed."""
    clock = ClockModel(ffo=1e-7, white_fm_adev_1s=1e-13, seed=4)
    geo = Transmitter("geo", static_lla(0.0, -100.0, 35_786_000.0), cw(1e5), 1.5e9, 1e6, clock=clock)
    scene = WorldScene(EPOCH, [geo], [Receiver("r", static_lla(*SITE), (Channel(1.5e9, 1e5),))], duration_s=0.02)
    y = scene.capture("r", stems=True).stems["geo"][0]
    f = np.polyfit(np.arange(y.size) / 1e5, np.unwrap(np.angle(y)), 1)[0] / (2 * np.pi)
    assert f == pytest.approx(150.0, abs=0.5)
    assert scene.truth().links["geo", "r"].apparent_doppler_hz[0] == pytest.approx(150.0, abs=0.5)


@pytest.mark.parametrize("sign", [1, -1])
def test_truth_matches_iq_for_a_receiver_clock_a_second_off(sign):
    """Sample ``n`` is taken at true time ``(n / rate - offset) / (1 + ffo)``: its phase and level are those of the truth there."""
    jet = WaypointTrajectory.at_speed([(35.1, -100.2, 9000), (35.2, -99.8, 9000)], 230.0)
    offset, ffo, f, rate = sign * 1.0, sign * 20e-6, 1.09e9, 1e5
    rx = Receiver("r", static_lla(*SITE), (Channel(f, rate),), antenna=V, clock=ClockModel(offset_s=offset, ffo=ffo))
    scene = WorldScene(EPOCH, [Transmitter("t", jet, cw(1e6), f, 5.0, V)], [rx], duration_s=1.2, start_s=2.0)
    y = scene.capture("r", stems=True).stems["t"][0]
    n = np.arange(0, y.size, 997)
    t = ((n + 200_000) / rate - offset) / (1.0 + ffo)
    inside = (t >= 2.0) & (t <= 3.2)
    n, t = n[inside], t[inside]
    assert n.size > 10
    link = scene.truth(t).links["t", "r"]
    turned = y[n] * np.exp(2j * np.pi * np.mod(f * (link.delay_s + offset + ffo * t), 1.0))
    assert np.abs(np.angle(turned)).max() < 1e-3
    np.testing.assert_allclose(10 * np.log10(np.abs(y[n]) ** 2) + 30, link.rssi_dbm, atol=1e-3)
    step = np.angle(y[n[1:] - 1] * np.conj(y[n[1:] - 2])) * rate / (2 * np.pi)
    np.testing.assert_allclose(step, link.apparent_doppler_hz[1:], atol=1.0)


@pytest.mark.parametrize("ffo", [20e-6, -20e-6])
@pytest.mark.parametrize("sign", [1, -1])
def test_truth_covers_everything_a_receiver_with_a_wrong_clock_records(sign, ffo):
    """10 ms recorded one second away from the nominal time: every sample has its truth, the other receiver has none there."""
    jet = WaypointTrajectory.at_speed([(35.1, -100.2, 9000), (35.2, -99.8, 9000)], 230.0)
    f, offset = 1.09e9, sign * 1.0
    late = Receiver("late", static_lla(*SITE), (Channel(f, FS),), antenna=V, clock=ClockModel(offset_s=offset, ffo=ffo))
    good = Receiver("good", static_lla(35.001, -100.0, 300.0), (Channel(f, FS),), antenna=V)
    scene = WorldScene(EPOCH, [Transmitter("t", jet, cw(FS), f, 5.0, V)], [late, good], duration_s=0.01, start_s=2.0)
    cap = scene.capture("late", stems=True)
    n = np.append(np.arange(0, cap.iq.shape[1], 997), cap.iq.shape[1] - 1)
    t = ((n + cap.start_index) / FS - offset) / (1.0 + ffo)  # the sample is taken when the clock reads n / rate
    truth = scene.truth(t)
    link, other = truth.links["t", "late"], truth.links["t", "good"]
    turned = cap.stems["t"][0][n] * np.exp(2j * np.pi * np.mod(f * (link.delay_s + offset + ffo * t), 1.0))
    assert np.abs(np.angle(turned)).max() < 5e-3
    np.testing.assert_allclose(20 * np.log10(np.abs(turned)) + 30, link.rssi_dbm, atol=1e-3)
    for hidden in (other.rssi_dbm, other.coherent_rssi_dbm, other.snr_db[0], other.delay_s, truth.pairs["t", "late", "good"].tdoa_s):
        assert np.isnan(hidden).all()
    assert np.isfinite(scene.truth().links["t", "good"].rssi_dbm).all()
    for wrong in (min(t.min(), 2.0) - 1e-3, max(t.max(), 2.01) + 1e-3):
        with pytest.raises(ValueError, match="truth times"):
            scene.truth(np.array([wrong]))


def test_echo_that_ends_within_a_recording_with_a_wrong_clock():
    """A path that exists from 1.002 to 1.007 s fills the samples whose clock readings map into that stretch."""
    offset, ffo = 1.0, -50e-6

    def echo(scene, tx, rx, t, carrier_hz):
        k = np.tile([1.0, 0.0, 0.0], (8, 1))
        return [PathTrack("scatter", "e", np.linspace(1.002, 1.007, 8), np.full(8, 1e-5), np.ones(8, complex), aoa_ecef=k, aod_ecef=k)]

    here = static_lla(*SITE)  # one platform: no direct path
    rx = Receiver("r", here, (Channel(1e9, FS),), antenna=V, clock=ClockModel(offset_s=offset, ffo=ffo))
    y = WorldScene(EPOCH, [Transmitter("t", here, cw(FS), 1e9, 1.0, V)], [rx], duration_s=0.01, start_s=2.0, scatter_models=[echo]).capture("r", stems=True)
    t = ((np.arange(y.iq.shape[1]) + y.start_index) / FS - offset) / (1.0 + ffo)
    heard = np.flatnonzero(np.abs(y.stems["t"][0]) > 0.5)
    want = np.flatnonzero((t >= 1.002) & (t <= 1.007))
    assert np.abs(heard[[0, -1]] - want[[0, -1]]).max() <= 1


@pytest.mark.parametrize("ffo", [100e-6, -100e-6])
def test_closely_spaced_knots_with_a_wrong_clock(ffo):
    """The clock error drifts by 100 us over its offset of 1 s, i.e. by 50 knots of a fast fluttering echo."""
    k = np.arange(0.999, 1.012, 2e-6)

    def echo(scene, tx, rx, t, carrier_hz):
        x = np.tile([1.0, 0.0, 0.0], (k.size, 1))
        return [PathTrack("scatter", "e", k, np.full(k.size, 1e-5), 1.0 + 0.3j * np.cos(2 * np.pi * 5e3 * k), aoa_ecef=x, aod_ecef=x)]

    here = static_lla(*SITE)
    rx = Receiver("r", here, (Channel(1e9, FS),), antenna=V, clock=ClockModel(offset_s=1.0, ffo=ffo))
    y = WorldScene(EPOCH, [Transmitter("t", here, cw(FS), 1e9, 1.0, V)], [rx], duration_s=0.01, start_s=2.0, scatter_models=[echo]).capture("r", stems=True)
    t = ((np.arange(y.iq.shape[1]) + y.start_index) / FS - 1.0) / (1.0 + ffo)
    np.testing.assert_allclose(np.abs(y.stems["t"][0]), np.abs(1.0 + 0.3j * np.cos(2 * np.pi * 5e3 * t)), atol=1e-4)


def test_narrow_channel_tuned_to_the_doppler_shift_hears_the_satellite():
    """The channel does not overlap the nominal emission at all, only the shifted one."""
    f, rate = 20e9, 100e3
    tx = Transmitter("sat", CircularOrbit(32.0, -100.0, 550e3), cw(rate), f, 10.0, V)
    site = static_lla(*SITE)
    shift = WorldScene(EPOCH, [tx], [Receiver("r", site, (Channel(f, rate),), antenna=V)], duration_s=0.02).truth().links["sat", "r"].apparent_doppler_hz[5]
    assert abs(shift) > 1.5 * rate
    scene = WorldScene(EPOCH, [tx], [Receiver("r", site, (Channel(f + shift, rate), Channel(f, rate)), antenna=V)], duration_s=0.02)
    link = scene.truth().links["sat", "r"]
    assert 10 * np.log10(np.mean(np.abs(scene.capture("r", stems=True).stems["sat"]) ** 2)) + 30 == pytest.approx(link.rssi_dbm[5], abs=0.02)
    assert link.band_fraction == {0: pytest.approx(1.0, abs=0.01)}
    assert not scene.capture("r", 1, stems=True).stems["sat"].any()


def test_static_positions_may_be_arrays():
    a, b = (StaticTrajectory(np.array(static_lla(*p).position_ecef_m)) for p in (SITE, (35.05, -100.0, 350.0)))
    make = lambda p, q: WorldScene(EPOCH, [Transmitter("t", p, cw(), 1e9, 1.0)], [Receiver("r", q, (Channel(1e9, FS),))], duration_s=1e-3, surface_height_m=290.0)
    assert len(make(a, b).tracks("t", "r")) == 1
    assert {s.reason for s in make(a, StaticTrajectory(np.array(a.position_ecef_m))).skipped} == {"co_located"}


def test_any_clock_with_error_and_rate_works():
    class BroadcastClock:
        def error_s(self, t_s):
            return 1e-4 + 2e-9 * np.asarray(t_s)

        def rate(self, t_s):
            return np.full(np.shape(t_s), 2e-9)

    tx = Transmitter("t", static_lla(35.05, -100.0, 350.0), cw(), 1.5e9, 1.0, clock=BroadcastClock())
    link = WorldScene(EPOCH, [tx], [Receiver("r", static_lla(*SITE), (Channel(1.5e9, FS),))], duration_s=0.01).truth().links["t", "r"]
    np.testing.assert_allclose(link.apparent_doppler_hz, 3.0, rtol=1e-6)
    np.testing.assert_allclose(link.delay_s - link.apparent_delay_s, 1e-4, atol=1e-10)


def test_hardware_model_equals_processing_the_whole_waveform():
    """Memory polynomial applied blockwise on random access equals one pass over the waveform, and sees true sample indices."""

    def distort(iq, start):
        y = iq + 0.1 * np.concatenate([[0], iq[:-1]])
        return y * np.exp(2j * np.pi * np.mod(1e-3 * np.arange(start, start + iq.size), 1.0)) / np.sqrt(1 + 0.2 * np.abs(y) ** 2)

    wave = noise_waveform()
    base = Transmitter("t", static_lla(35.05, -100.0, 350.0), wave, 1e9, 1.0)
    rx = Receiver("r", static_lla(*SITE), (Channel(1e9, FS),))
    n = np.arange(-200, 220_000)
    done = distort(wave.read(-200, n.size), -200)
    a = WorldScene(EPOCH, [replace(base, hardware=distort)], [rx], duration_s=0.1).capture("r", stems=True).stems["t"]
    b = WorldScene(EPOCH, [replace(base, waveform=ArrayWaveform(done, FS, start_index=-200))], [rx], duration_s=0.1).capture("r", stems=True).stems["t"]
    np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())


# ------------------------------------------------------------------------------------------------- effects and scatterers


@dataclass(frozen=True)
class Slab:
    """Extra delay and loss, on knots it refines itself."""

    name: str = "slab"
    knot_rate_hz: float = 2000.0

    def apply(self, track, *, carrier_hz, tx_ecef, rx_ecef, epoch):
        assert tx_ecef.shape == rx_ecef.shape == (track.t_s.size, 3)
        t = np.linspace(track.t_s[0], track.t_s[-1], 2 * track.t_s.size - 1)
        at = lambda y: np.interp(t, track.t_s, y)
        return PathTrack(track.kind, track.path_id, t, at(track.delay_s) + 1e-6, at(track.gain) * 0.1, aoa_ecef=np.stack([at(c) for c in track.aoa_ecef.T], -1), aod_ecef=track.aod_ecef[[0] * t.size])


def test_effects_chain_and_reach_truth_and_iq():
    tx = Transmitter("t", static_lla(35.05, -100.0, 350.0), noise_waveform(), 1e9, 1.0)
    rx = [Receiver("r", static_lla(*SITE), (Channel(1e9, FS),))]
    clean = WorldScene(EPOCH, [tx], rx, duration_s=0.02).truth().links["t", "r"]
    scene = WorldScene(EPOCH, [tx], rx, duration_s=0.02, effects=[Slab(), Slab()])
    hazy = scene.truth().links["t", "r"]
    assert scene.tracks("t", "r")[0].t_s.size > 4 * 0.02 * 2000
    np.testing.assert_allclose(hazy.delay_s - clean.delay_s, 2e-6, atol=1e-15)
    np.testing.assert_allclose(hazy.rssi_dbm - clean.rssi_dbm, -40.0, atol=1e-6)
    y = scene.capture("r", stems=True).stems["t"][0]
    assert 10 * np.log10(np.mean(np.abs(y) ** 2)) + 30 == pytest.approx(hazy.rssi_dbm[0], abs=0.1)


def test_scatter_model_paths_get_antennas_arrays_and_partial_coverage():
    mirror = lla_to_ecef(np.array([35.02, -100.03, 2000.0]))

    def reflector(scene, tx, rx, t, carrier_hz):
        half = t[t > 0.5 * (t[0] + t[-1])]
        p, r = tx.trajectory.state_ecef(half)[0], rx.trajectory.state_ecef(half)[0]
        d1, d2 = np.linalg.norm(p - mirror, axis=-1), np.linalg.norm(r - mirror, axis=-1)
        iso = PathTrack("scatter", "mirror", half, (d1 + d2) / C_LIGHT_MPS, 1e-5 * np.ones(half.size, complex), aoa_ecef=unit(mirror - r), aod_ecef=unit(mirror - p))
        return [scene.with_antennas(tx, rx, iso)]

    tx = Transmitter("t", static_lla(36.5, -100.0, 350.0), cw(), 1e9, 1.0, antenna=V)  # direct path is beyond the horizon
    geo = ant.ArrayGeometry.ula(3, 0.15)
    scene = WorldScene(EPOCH, [tx], [Receiver("r", static_lla(*SITE), (Channel(1e9, FS),), antenna=V, array=geo)], duration_s=0.01, scatter_models=[reflector])
    (trk,) = scene.tracks("t", "r")
    assert trk.element_delay_s.shape == (trk.t_s.size, 3)
    stem = scene.capture("r", stems=True).stems["t"]
    assert not stem[:, : int(0.45 * stem.shape[1])].any()
    assert np.mean(np.abs(stem[:, -100:]) ** 2) == pytest.approx(np.mean(np.abs(trk.gain) ** 2), rel=1e-3)
    assert [p.kind for p in scene.truth().links["t", "r"].paths] == ["scatter"]


def test_backscatter_reverses_circular_polarisation():
    k = unit(np.array([[1.0, 2.0, -0.5]] * 4))
    t = np.linspace(0, 1e-3, 4)
    trk = PathTrack("scatter", "x", t, 1e-4 + 0 * t, np.ones(4, complex), aoa_ecef=k, aod_ecef=k)
    fwd = replace(trk, aoa_ecef=-k)
    gain = {}
    for hand in ("RHCP", "LHCP"):
        tx = Transmitter("t", static_lla(*SITE), cw(), 1e9, 1.0)
        rx = Receiver("r", static_lla(35.0, -99.9, 300.0), (Channel(1e9, FS),), antenna=ant.Isotropic(hand))
        scene = WorldScene(EPOCH, [tx], [rx], duration_s=1e-3)
        gain[hand] = np.abs([scene.with_antennas(tx, rx, trk).gain[0], scene.with_antennas(tx, rx, fwd, mirror=False).gain[0]])
    np.testing.assert_allclose(gain["RHCP"], [0, 1], atol=1e-9)
    np.testing.assert_allclose(gain["LHCP"], [1, 0], atol=1e-9)


# ------------------------------------------------------------------------------------------------------ analogue front end


FRONT = ReceiverConfig(receiver_id="template", center_freq_hz=1.0, sample_rate_hz=1.0, lna_gain_db=20.0, lna_p1db_dbm=0.0, agc_target_dbfs=-15.0)


def test_front_end_is_block_independent_and_owns_the_noise():
    whole = busy_scene(frontend=FRONT).capture("r")
    fixed_gain = replace(FRONT, agc_enabled=False, lna_gain_db=50.0, lna_p1db_dbm=20.0, adc_full_scale_dbm=0.0)
    parts = np.concatenate([b.iq for b in busy_scene(frontend=FRONT).iter_blocks("r", block_size=9_999)], axis=1)
    np.testing.assert_array_equal(parts, whole.iq)
    assert np.abs(whole.iq).max() <= np.sqrt(2)
    linear = busy_scene().capture("r", stems=True)
    clean = sum(linear.stems.values())[0]
    settled = slice(50_000, None)
    a, b = busy_scene(frontend=fixed_gain).capture("r").iq[0][settled], clean[settled]
    rho = abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)
    snr = np.mean(np.abs(b) ** 2) / linear.noise_power_w
    assert rho**2 / (1 - rho**2) == pytest.approx(snr, rel=0.15)  # noise added once, at the system temperature


def test_front_end_decimation_reports_its_delay():
    rx = lambda fe: Receiver("r", static_lla(*SITE), (Channel(1e9, FS),), frontend=fe)
    tx = Transmitter("t", static_lla(35.05, -100.0, 350.0), noise_waveform(bw=0.6), 1e9, 1e-3)
    ideal = WorldScene(EPOCH, [tx], [rx(None)], duration_s=0.03).capture("r", stems=True).stems["t"][0]
    cap = WorldScene(EPOCH, [tx], [rx(replace(FRONT, frontend_rate_hz=4 * FS))], duration_s=0.03).capture("r")
    assert cap.iq.shape == (1, 60_000)
    x, y = ideal[20_000:52_768], cap.iq[0][20_000:52_768]
    cross = np.fft.fft(y) * np.conj(np.fft.fft(x))
    f = np.fft.fftfreq(x.size, 1 / FS)
    g = np.array([cross[(f >= lo) & (f < lo + 5e4)].sum() for lo in np.arange(-5e5, 5e5, 5e4)])
    slope = np.polyfit(np.arange(-5e5, 5e5, 5e4), np.unwrap(np.angle(g)), 1)[0]
    assert -slope / (2 * np.pi) == pytest.approx(cap.frontend_delay_s, abs=5e-9)
    assert cap.frontend_delay_s > 1e-6


def test_device_that_sends_and_receives_hears_only_echoes():
    """Monostatic radar: no leakage path, and an echo arrives after twice the range."""
    here = static_lla(35.0, -100.0, 300.0)
    target = static_lla(35.05, -100.0, 3300.0)
    tx = Transmitter("radar", here, ArrayWaveform(np.ones(64, dtype=np.complex64), 1e6), 1e9, 1e3, V)
    rx = Receiver("radar", here, (Channel(1e9, 1e6),), V)
    quiet = WorldScene(EPOCH, [tx], [rx], duration_s=2e-3, surface_height_m=299.0)
    assert {s.reason for s in quiet.skipped} == {"co_located"}
    assert "co_located" in quiet.link_budget_table()
    assert np.isnan(quiet.truth(np.array([1e-3])).links["radar", "radar"].delay_s).all()
    scene = WorldScene(EPOCH, [tx], [rx], duration_s=2e-3, surface_height_m=299.0, scatter_models=[TargetScatter((make_target("balloon", target),))])
    (path, *_) = scene.truth(np.array([1e-3])).links["radar", "radar"].paths
    payload = static_lla(35.05, -100.0, 3280.0)  # the balloon's reflector hangs 20 m below the envelope
    r = np.linalg.norm(np.array(payload.position_ecef_m) - np.array(here.position_ecef_m))
    assert path.delay_s[0] == pytest.approx(2.0 * r / C_LIGHT_MPS, abs=1e-9)
    assert np.isfinite(path.power_w).all()


def test_knots_of_a_turning_radar_resolve_its_beam():
    """A 3.5 degree beam turning at 180 degrees per second passes a fixed reflector in 20 ms."""
    here, mirror = static_lla(*SITE), lla_to_ecef(np.array([35.05, -100.0, 300.0]))
    dish, turn = ant.ParabolicDish(6.0, polarization="V"), ant.SwingAttitude(yaw_deg=90.0, spin_rate_hz=0.5)

    def reflector(scene, tx, rx, t, carrier_hz):
        r = tx.trajectory.state_ecef(t)[0]
        k, d = unit(mirror - r), np.linalg.norm(mirror - r, axis=-1)
        return [scene.with_antennas(tx, rx, PathTrack("scatter", "m", t, 2 * d / C_LIGHT_MPS, np.ones(t.size, complex), aoa_ecef=k, aod_ecef=k))]

    tx = Transmitter("radar", here, cw(), 1e9, 1.0, dish, attitude=turn)
    rx = Receiver("radar", here, (Channel(1e9, FS),), dish, attitude=turn)
    (trk,) = WorldScene(EPOCH, [tx], [rx], duration_s=4.0, surface_height_m=299.0, scatter_models=[reflector]).tracks("radar", "radar")
    peak = 0.65 * (np.pi * 6.0 * 1e9 / C_LIGHT_MPS) ** 2  # aperture gain, once on the way out and once on the way back
    power = np.abs(CubicSpline(trk.t_s, trk.gain)(np.linspace(0.0, 4.0, 40_001))) ** 2
    assert 10 * np.log10(power.max() / peak**2) == pytest.approx(0.0, abs=0.1)
    assert np.count_nonzero(np.diff((power > 0.5 * power.max()).astype(int)) == 1) == 2  # one flash a turn


def test_turning_array_is_resolved_for_a_scatter_model_with_few_knots():
    """Element delays of an echo from a fixed direction, against the rotation written out: one turn in 0.25 s, two knots."""
    site = static_lla(*SITE)
    east = np.array([-np.sin(np.radians(SITE[1])), np.cos(np.radians(SITE[1])), 0.0])

    def echo(scene, tx, rx, t, carrier_hz):
        ends = t[[0, -1]]
        return [PathTrack("scatter", "e", ends, np.full(2, 1e-5), np.ones(2, complex), aoa_ecef=np.tile(east, (2, 1)))]

    rx = Receiver("r", site, (Channel(1e9, FS),), antenna=V, array=ant.ArrayGeometry.ula(2, 1.0), attitude=ant.SwingAttitude(spin_rate_hz=4.0))
    scene = WorldScene(EPOCH, [Transmitter("t", static_lla(35.05, -100.0, 300.0), cw(), 1e9, 1.0, V)], [rx], duration_s=1.0, scatter_models=[echo])
    trk = next(k for k in scene.tracks("t", "r") if k.kind == "scatter")
    t = np.linspace(0.0, 1.0, 5003)
    seen = np.diff(CubicSpline(trk.t_s, trk.element_delay_s)(t), axis=1)[:, 0]
    axis = np.diff(rx.array.positions_m, axis=0)[0]
    heading = np.radians(360.0 * 4.0 * t)  # body x north at t = 0, turning clockwise; body y is to the left
    towards = axis[0] * np.sin(heading) - axis[1] * np.cos(heading)  # eastward part of the baseline
    assert np.abs(seen + towards / C_LIGHT_MPS).max() * 2 * np.pi * 1e9 < 0.02


def test_reflection_straight_on_reverses_circular_polarisation():
    """Reflected at vanishing grazing angle, for any side of the ray: the limit of the hand reversal, not a break in it."""
    here = static_lla(*SITE)
    t, k = np.array([0.0, 1.0]), np.tile([1.0, 0.0, 0.0], (2, 1))
    trk = PathTrack("scatter", "s", t, np.zeros(2), np.ones(2, complex), aoa_ecef=-k, aod_ecef=k)
    gain = {}
    for hand in ("RHCP", "LHCP"):
        tx, rx = Transmitter("t", here, cw(), 1e9, 1.0, ant.Isotropic("RHCP")), Receiver("r", here, (Channel(1e9, FS),), ant.Isotropic(hand))
        gain[hand] = abs(WorldScene(EPOCH, [tx], [rx], duration_s=1.0).with_antennas(tx, rx, trk).gain[0])
    assert gain["LHCP"] == pytest.approx(1.0)
    assert gain["RHCP"] < 1e-9


def test_scatter_track_finds_a_beam_without_side_lobes():
    """A pencil beam on a flat floor turns three times between two knots; nothing outside it hints at its passing."""
    width = np.radians(1.5)

    class Pencil:
        def field(self, directions, freq_hz):
            off = np.arctan2(directions[:, 1], directions[:, 0])
            return (0.01 + np.exp(-0.5 * (off / width) ** 2))[:, None] * np.array([0.0, 0.0, 1.0 + 0j])

    here = static_lla(*SITE)
    east = np.array([-np.sin(np.radians(SITE[1])), np.cos(np.radians(SITE[1])), 0.0])
    up = unit(here.state_ecef(np.zeros(1))[0])[0]
    k_out = unit(east + 0.1 * up)
    trk = PathTrack("scatter", "s", np.array([0.0, 1.0]), np.zeros(2), np.ones(2, complex), aoa_ecef=np.tile(k_out, (2, 1)), aod_ecef=np.tile(east, (2, 1)))
    tx = Transmitter("t", here, cw(), 1e9, 1.0, Pencil(), attitude=ant.SwingAttitude(yaw_deg=17.0, spin_rate_hz=3.0))
    rx = Receiver("r", here, (Channel(1e9, FS),), V)
    got = WorldScene(EPOCH, [tx], [rx], duration_s=1.0).with_antennas(tx, rx, trk, mirror=False, add_knots=True)
    level = np.abs(CubicSpline(got.t_s, got.gain)(np.linspace(0.0, 1.0, 20_001)))
    assert level.max() / np.median(level) == pytest.approx(101.0, rel=0.01)
    assert np.count_nonzero(np.diff((level > 0.5 * level.max()).astype(int)) == 1) == 3


@pytest.mark.parametrize("phi", [0.0, 0.5, np.pi / 2])
def test_echo_of_a_scatterer_crossing_the_line_keeps_its_polarisation(phi):
    """Bend across the ray at angle ``phi`` to a linear field: a mirror returns -cos(2 phi), also at the instant without a bend."""

    class AlongX:
        def field(self, directions, freq_hz):
            return np.tile([1.0 + 0j, 0.0, 0.0], (len(directions), 1))

    class Axes:
        def rotation(self, t_s, pos, vel):
            return np.tile(np.eye(3), (np.size(t_s), 1, 1))

    here, t = static_lla(*SITE), np.linspace(0.0, 1.0, 33)
    bend = 1e-3 * (t[:, None] - t[16]) * np.array([np.cos(phi), np.sin(phi), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    trk = PathTrack("scatter", "s", t, np.zeros(33), np.ones(33, complex), aoa_ecef=-unit(down + bend), aod_ecef=unit(down - bend))
    tx, rx = Transmitter("t", here, cw(), 1e9, 1.0, AlongX(), attitude=Axes()), Receiver("r", here, (Channel(1e9, FS),), AlongX(), attitude=Axes())
    got = WorldScene(EPOCH, [tx], [rx], duration_s=1.0).with_antennas(tx, rx, trk, add_knots=True)
    assert np.any(got.t_s == t[16])
    np.testing.assert_allclose(got.gain, -np.cos(2 * phi), atol=1e-5)
    assert got.t_s.size == 33


def test_moving_link_between_crossed_polarisations_is_not_refused():
    """What is left of the gain is rounding noise, which no number of knots interpolates."""
    jet = WaypointTrajectory.at_speed([(35.0, -100.004, 600.0), (35.0, -99.98, 600.0)], 250.0, corner_s=1.0)
    tx, rx = Transmitter("t", static_lla(35.05, -100.0, 400.0), cw(), 1e9, 1.0), Receiver("r", jet, (Channel(1e9, FS),), ant.Isotropic("LHCP"))
    (trk,) = WorldScene(EPOCH, [tx], [rx], duration_s=3.0).tracks("t", "r")
    free_space = 1.0 / (4 * np.pi * 1e9 * trk.delay_s)
    assert np.all(np.abs(trk.gain) < 1e-9 * free_space)
    assert trk.t_s.size < 1000


def test_invalid_scenes_raise():
    rx = Receiver("r", static_lla(*SITE), (Channel(1e9, FS),))
    tx = Transmitter("t", static_lla(35.05, -100.0, 350.0), cw(), 1e9, 1.0)
    bad = [
        lambda: Receiver("r", static_lla(*SITE), (Channel(1e9, FS),), frontend=replace(FRONT, cfo_hz=100.0)),
        lambda: Receiver("r", static_lla(*SITE), (Channel(1e9, FS),), frontend=replace(FRONT, frontend_rate_hz=1.5 * FS)),
        lambda: Receiver("r", static_lla(*SITE), ()),
        lambda: Transmitter("t", static_lla(*SITE), cw(), 1e9, 0.0),
        lambda: WorldScene(EPOCH, [tx, tx], [rx], duration_s=1.0),
        lambda: WorldScene(EPOCH, [tx], [rx], duration_s=0.0),
        lambda: WorldScene(EPOCH, [replace(tx, clock=ClockModel.from_preset("xo", seed=1, horizon_s=1.0))], [rx], duration_s=2.0),
        lambda: WorldScene(EPOCH, [replace(tx, trajectory=static_lla(SITE[0], SITE[1], SITE[2] + 0.05))], [rx], duration_s=1.0).tracks("t", "r"),
        lambda: WorldScene(EPOCH, [tx], [rx], duration_s=1.0).truth(np.array([2.0])),
    ]
    for make in bad:
        with pytest.raises(ValueError):
            make()
