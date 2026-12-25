"""Moving occluders on a link, rendered IQ, dispersion and link budgets against closed-form diffraction."""

import numpy as np
import pytest

from torchsig.world.antennas import FixedAttitude
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory
from torchsig.world.frames import enu_to_ecef
from torchsig.world.occlusion import silhouettes as sil
from torchsig.world.occlusion.forward_scatter import OcclusionEffect, forward_scatter_budget
from torchsig.world.occlusion.fresnel import fresnel_area_m2
from torchsig.world.occlusion.sampling import adaptive_knots
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path, render_paths

ORIGIN = (35.0, -100.0, 300.0)
L1, KU = 1575.42e6, 11.7e9
LOOK = np.array([0.0, 0.5, np.sqrt(0.75)])  # 60 degrees elevation, due north


class Straight:
    """Constant ENU velocity through ``p0`` at ``t = 0``."""

    def __init__(self, p0, v):
        self.p0, self.v = np.asarray(p0, float), np.asarray(v, float)

    def state_ecef(self, t_s):
        t = np.atleast_1d(t_s)
        return enu_to_ecef(self.p0 + np.outer(t, self.v), ORIGIN), enu_to_ecef(np.tile(self.v, (t.size, 1)), ORIGIN, vector=True)


class Tone:
    sample_rate_hz = 1e6

    def __init__(self, f_hz=0.0):
        self.f_hz = f_hz

    def read(self, start, count):
        return np.exp(2j * np.pi * np.mod(np.arange(start, start + count) * (self.f_hz / self.sample_rate_hz), 1.0))


RX = StaticTrajectory(tuple(enu_to_ecef(np.zeros(3), ORIGIN)))


def link(range_m, carrier, t, velocity=(0.0, 0.0, 0.0)):
    tx = Straight(LOOK * range_m, velocity)
    lt = light_time(tx, RX, t)
    gain = C_LIGHT_MPS / carrier / (4 * np.pi * lt.delay_s * C_LIGHT_MPS)
    return PathTrack("los", "los", t, lt.delay_s, gain.astype(complex)), {"carrier_hz": carrier, "tx_ecef": tx.state_ecef(t - lt.delay_s)[0], "rx_ecef": lt.rx_ecef}


def test_sphere_crossing_gnss_line_of_sight():
    """Fade, Arago phase, delay, truth and Doppler sign for a 40 m sphere 500 m away (Fresnel number 4.2)."""
    t = np.linspace(-1.0, 1.0, 9)
    track, kw = link(2.2e7, L1, t)
    out = OcclusionEffect(sil.sphere(20.0), Straight(LOOK * 500.0, (60.0, 0.0, 0.0)), FixedAttitude()).apply(track, **kw)
    truth = out.info["occlusion"][0]
    zone = float(fresnel_area_m2(C_LIGHT_MPS / L1, 2.2e7 - 500, 500.0))
    number = 400.0 / zone
    assert truth["fresnel_number"] == pytest.approx(number, rel=1e-3)
    assert truth["crossing_time_s"] == pytest.approx(0.0, abs=5e-5)  # Earth rotation during the flight moves the ray 1 mm
    assert truth["miss_distance_m"] < 1e-3
    assert truth["line_of_sight_blocked"]
    assert truth["peak_fade_db"] > 15.0
    ratio = lambda x: np.interp(x, out.t_s, (out.gain / np.interp(out.t_s, t, track.gain.real)).real) + 1j * np.interp(x, out.t_s, (out.gain / np.interp(out.t_s, t, track.gain.real)).imag)
    k = np.argmin(np.abs(out.t_s - truth["crossing_time_s"]))
    assert abs(out.gain[k] / track.gain[4] - np.exp(-1j * np.pi * number)) < 0.03
    # the original knots are kept and the delay spline is the same function
    assert np.all(np.isin(t, out.t_s))
    assert np.max(np.abs(out.delay_s[np.isin(out.t_s, t)] - track.delay_s)) < 1e-17
    # edges approaching the line of sight close the scattered path: positive Doppler before, negative after
    s = 1.0 - ratio(np.linspace(-0.95, 0.95, 4001))
    f = np.gradient(np.unwrap(np.angle(s)), 1.9 / 4000) / (2 * np.pi)
    assert np.median(f[:1000]) > 5.0
    assert np.median(f[-1000:]) == pytest.approx(-np.median(f[:1000]), rel=0.1)


def test_square_plate_fringes_against_exact_solution_everywhere():
    """Whole time history of a 6 m plate drifting past a LEO Ku link compared with the separable Fresnel solution."""
    from scipy.special import fresnel

    t = np.linspace(-0.5, 0.5, 5)
    track, kw = link(7e5, KU, t)
    # a plate perpendicular to the line of sight: body x along it, elevation 60 degrees
    plate = sil.polygon_outline(np.array([[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]]))
    out = OcclusionEffect(plate, Straight(LOOK * 9e3, (40.0, 0.0, 0.0)), FixedAttitude(pitch_deg=60.0)).apply(track, **kw)
    x = np.linspace(-0.49, 0.49, 3001)
    from scipy.interpolate import CubicSpline

    got = CubicSpline(out.t_s, out.gain)(x) / CubicSpline(t, track.gain)(x)
    zone = float(fresnel_area_m2(C_LIGHT_MPS / KU, 7e5 - 9e3, 9e3))

    def cum(u):
        s, c = fresnel(np.sqrt(2 / zone) * u)
        return (c - 1j * s) / np.sqrt(2)

    shift = 40.0 * (x - 9e3 / C_LIGHT_MPS)
    exact = 1.0 - 1j * (cum(shift + 3) - cum(shift - 3)) * (cum(3.0) - cum(-3.0))
    assert np.max(np.abs(got - exact)) < 3e-3
    assert out.t_s.size < 2000
    truth = out.info["occlusion"][0]
    assert truth["peak_gain_db"] == pytest.approx(20 * np.log10(np.abs(exact).max()), abs=0.03)
    assert truth["peak_fade_db"] == pytest.approx(-20 * np.log10(np.abs(exact).min()), abs=0.03)


def test_shadow_bandwidth_is_the_rms_spectrum_width():
    """Two-sided RMS width about the mean, from the exact plate shadow on a track that sees only the receding half."""
    from scipy.special import fresnel

    t = np.linspace(0.02, 0.3, 9)
    track, kw = link(7e5, KU, t)
    plate = sil.polygon_outline(np.array([[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]]))
    out = OcclusionEffect(plate, Straight(LOOK * 9e3, (40.0, 0.0, 0.0)), FixedAttitude(pitch_deg=60.0), tolerance=1e-4).apply(track, **kw)
    zone = float(fresnel_area_m2(C_LIGHT_MPS / KU, 7e5 - 9e3, 9e3))

    def cum(u):
        s, c = fresnel(np.sqrt(2 / zone) * u)
        return (c - 1j * s) / np.sqrt(2)

    n = 2**17
    x = np.linspace(0.02, 0.3, n)
    s = 40.0 * (x - 9e3 / C_LIGHT_MPS)
    field = cum(s + 3) - cum(s - 3)
    ds = np.gradient(field, x) / (2j * np.pi)
    energy = np.sum(np.abs(field) ** 2)
    mean = np.sum(np.conj(field) * ds).real / energy
    want = 2 * np.sqrt(np.sum(np.abs(ds) ** 2) / energy - mean**2)
    assert abs(mean) > 0.5 * want  # leaving the mean out would show
    assert out.info["occlusion"][0]["shadow_bandwidth_hz"] == pytest.approx(want, rel=0.02)


def test_fast_body_far_from_the_receiver_crosses_on_time():
    """A satellite 900 km up crossing a GNSS ray at 7 km/s, against light paths solved in the inertial frame.

    It moves 21 m and the Earth turns 1.4 m under the ray while the wave travels from the satellite to the ground.
    """
    from scipy.optimize import minimize_scalar

    omega = np.array([0.0, 0.0, 7.2921151467e-5])

    def inertial(ecef, t):
        a = omega[2] * t
        return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ ecef

    sat, body = Straight(LOOK * 2.2e7, (2500.0, -1000.0, 0.0)), Straight(LOOK * 9e5 + np.array([30.0, 0.0, 0.0]), (7000.0, 1000.0, 0.0))
    at = lambda path, t: inertial(path.state_ecef(np.array([t]))[0][0], t)

    def solve(path, point, t):
        lag = 0.0
        for _ in range(8):
            lag = np.linalg.norm(at(path, t - lag) - point) / C_LIGHT_MPS
        return at(path, t - lag)

    def miss(t):
        rx = at(RX, t)
        tx, hit = solve(sat, rx, t), solve(body, rx, t)
        axis = (rx - tx) / np.linalg.norm(rx - tx)
        return np.linalg.norm(np.cross(hit - rx, axis))

    best = minimize_scalar(miss, bounds=(-0.02, 0.02), method="bounded", options={"xatol": 1e-10})
    track, kw = link(2.2e7, L1, np.linspace(-0.02, 0.02, 9), velocity=(2500.0, -1000.0, 0.0))
    truth = OcclusionEffect(sil.box(8.0, 8.0, 8.0), body, FixedAttitude()).apply(track, **kw).info["occlusion"][0]
    assert truth["crossing_time_s"] == pytest.approx(best.x, abs=1e-5)
    assert truth["miss_distance_m"] == pytest.approx(best.fun, abs=0.05)


def test_rotor_is_seen_as_it_was_when_the_wave_passed():
    """A blade 300 km up has turned 2.3 degrees more by the time its shadow is received."""
    spinning = sil.Rotor((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2, 60.0, 0.0, 6.0, 6.5, 0.01)
    t, r2 = 0.4, 3e5
    stopped = sil.Rotor((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2, 60.0, 0.0, 6.0, 0.0, 0.01, phase_rad=2 * np.pi * 6.5 * (t - r2 / C_LIGHT_MPS))
    tx, rx = enu_to_ecef(np.array([[0.0, 0.0, 2.2e7]]), ORIGIN), enu_to_ecef(np.zeros((1, 3)), ORIGIN)
    seen = []
    for rotor in (spinning, stopped):
        effect = OcclusionEffect(sil.Body("rotor", (rotor,)), Straight((90.0, 40.0, r2), (0.0, 0.0, 0.0)), FixedAttitude())
        seen.append(effect.shadow(np.array([t]), effect.geometry(np.array([t]), tx, rx), np.array([KU]), 1e-2)[0, 0])
    assert abs(seen[0]) > 1e-3
    assert abs(seen[0] - seen[1]) < 1e-5 * abs(seen[1])


def test_rendered_iq_carries_the_diffraction_once():
    t = np.linspace(-0.01, 0.3, 9)
    track, kw = link(2.2e7, L1, t)
    out = OcclusionEffect(sil.sphere(3.0), Straight(LOOK * 200.0 - np.array([12.0, 0, 0]), (80.0, 0.0, 0.0)), FixedAttitude()).apply(track, **kw)
    common = {"tx_carrier_hz": L1, "rx_center_hz": L1, "rx_rate_hz": 1e4, "start_index": 0, "num_samples": 2900}
    ratio = render_path(Tone(), out, **common)[0] / render_path(Tone(), track, **common)[0]
    k = 1500  # body origin on the line of sight
    zone = float(fresnel_area_m2(C_LIGHT_MPS / L1, 2.2e7, 200.0))
    assert abs(ratio[k] - np.exp(-1j * np.pi * 9.0 / zone)) < 0.02
    assert np.ptp(np.abs(ratio)) > 0.3


def test_body_outside_the_link_changes_nothing():
    t = np.linspace(0.0, 1.0, 5)
    track, kw = link(2.2e7, L1, t)
    for where in (-LOOK * 100.0, LOOK * 3e7):
        out = OcclusionEffect(sil.sphere(5.0), Straight(where, (10.0, 0, 0)), FixedAttitude()).apply(track, **kw)
        assert not out.info["occlusion"][0]["between"]
        np.testing.assert_allclose(np.abs(out.gain), np.abs(track.gain).mean(), rtol=1e-4)
    ground = PathTrack("ground", "g", t, track.delay_s, track.gain)
    assert OcclusionEffect(sil.sphere(5.0), Straight(LOOK, (10.0, 0, 0))).apply(ground, **kw) is ground


def test_two_occluders_and_rotor_modulation():
    t = np.linspace(0.0, 0.4, 5)
    track, kw = link(2.2e7, L1, t)
    hover = Straight(LOOK * 300.0 + np.array([1.5, 0.0, 0.0]), (0.0, 0.0, 0.0))
    heli = OcclusionEffect(sil.helicopter(), hover, FixedAttitude())
    out = heli.apply(track, **kw)
    # steady hover: |U| repeats at the blade-passage rate, 3 * 6.5 = 19.5 Hz
    x = np.linspace(0.0, 0.4, 4000, endpoint=False)
    level = np.interp(x, out.t_s, np.abs(out.gain / track.gain.mean()))
    main = sil.Body("no_tail_rotor", sil.helicopter().parts[:-1])
    clean = OcclusionEffect(main, hover, FixedAttitude()).apply(track, **kw)
    clean_level = np.interp(x, clean.t_s, np.abs(clean.gain / track.gain.mean()))
    shift = round(4000 / 0.4 / 19.5)
    assert np.ptp(clean_level) > 0.01
    assert np.max(np.abs(clean_level[shift:] - clean_level[:-shift])) < 3e-3
    assert np.max(np.abs(level - clean_level)) < 0.1
    both = OcclusionEffect(sil.sphere(1.0), hover, FixedAttitude()).apply(out, **{**kw, "tx_ecef": np.repeat(kw["tx_ecef"][:1], out.t_s.size, 0), "rx_ecef": np.repeat(kw["rx_ecef"][:1], out.t_s.size, 0)})
    assert [d["body"] for d in both.info["occlusion"]] == ["helicopter", "sphere"]


@pytest.mark.parametrize(("r1", "r2", "pitch", "yaw", "below"), [(7e5, 200.0, 60.0, 0.0, 0.0), (7e5, 40.0, 0.0, 20.0, 0.0), (7e5, 40.0, -15.0, 0.0, 3.0), (40.0, 60.0, -15.0, 0.0, 3.0)])
def test_tilted_plate_against_exact_path_kirchhoff_sum(r1, r2, pitch, yaw, below):
    """Two metres of depth along a 40 m leg, off-centre reference point: sum of ``exp(-jk(a+b))/(ab)`` over the plate itself."""
    from dataclasses import replace

    lam = C_LIGHT_MPS / KU
    y, z = (np.arange(-0.5, 0.5, 1 / n) + 0.5 / n for n in (800, 1200))
    corners = np.array([[-1.0, -1.5], [1.0, -1.5], [1.0, 1.5], [-1.0, 1.5]]) + np.array([0.0, below])
    body = replace(sil.polygon_outline(corners), reference_m=(0.0, 0.0, below))
    attitude, place = FixedAttitude(pitch_deg=pitch, yaw_deg=yaw + 90.0), LOOK * r2 + np.array([0.5, 0.2, 0.0])
    effect = OcclusionEffect(body, Straight(place, (0, 0, 0)), attitude)
    tx, rx = enu_to_ecef(LOOK * (r1 + r2), ORIGIN), enu_to_ecef(np.zeros(3), ORIGIN)
    geom = effect.geometry(np.zeros(1), tx[None], rx[None])
    got = effect.shadow(np.zeros(1), geom, np.array([KU]), 1e-4)[0, 0]
    origin = enu_to_ecef(place, ORIGIN)
    rot = attitude.rotation(np.zeros(1), origin[None], np.zeros((1, 3)))[0]
    yy, zz = np.meshgrid(2.0 * y, 3.0 * z + below)
    points = origin + np.stack([0.0 * yy.ravel(), yy.ravel(), zz.ravel()], -1) @ rot.T
    a, b = points - tx, rx - points
    ra, rb, direct = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1), np.linalg.norm(rx - tx)
    obliquity = 0.5 * np.abs((a / ra[:, None] + b / rb[:, None]) @ rot[:, 0])
    want = 1j / lam * direct * np.sum(np.exp(-2j * np.pi / lam * (ra + rb - direct)) * obliquity / (ra * rb)) * 6.0 / yy.size
    assert abs(want) > 0.08
    assert abs(got - want) < 5e-4


def test_building_edge_is_a_knife_edge():
    """A wide roof 20 m above the ray: P.526 knife-edge loss with v = h*sqrt(2/F)."""
    t = np.linspace(0.0, 1.0, 4)
    track, kw = link(2.2e7, L1, t)
    base = LOOK * 100.0
    roof = sil.building(2000.0, 0.5, base[2] + 20.0 / np.cos(np.radians(60.0)))
    out = OcclusionEffect(roof, Straight((0.0, base[1], 0.0), (0, 0, 0)), FixedAttitude(yaw_deg=90.0)).apply(track, **kw)
    edge = np.array([0.0, base[1], base[2] + 40.0]) @ LOOK  # distance of the roof line, not of the building's foot
    v = 20.0 * np.sqrt(2.0 / float(fresnel_area_m2(C_LIGHT_MPS / L1, 2.2e7, edge)))
    loss = 20 * np.log10(np.abs(track.gain[0] / out.gain[0]))
    assert loss == pytest.approx(6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1), abs=0.4)
    assert out.info["occlusion"][0]["line_of_sight_blocked"]


def test_wideband_taps_reproduce_dispersion_in_rendered_iq():
    """A plate edge 25 m off a Ku link delays its fringe by 0.3 ns: 240 MHz tones must see the exact field at their own frequency."""
    t = np.linspace(-0.01, 0.06, 6)
    track, kw = link(7e5, KU, t)
    body, path = sil.airliner(), Straight(LOOK * 3e3 + np.array([25.0, 0, 0]), (240.0, 0.0, 0.0))
    effect = OcclusionEffect(body, path, tolerance=5e-3)
    taps = effect.wideband_tracks(track, bandwidth_hz=240e6, **kw)
    assert len(taps) <= 40
    common = {"tx_carrier_hz": KU, "rx_center_hz": KU, "rx_rate_hz": 1e6, "start_index": 0, "num_samples": 4000}
    for offset in (-110e6, 0.0, 75e6):
        shifted = {**common, "tx_carrier_hz": KU + offset, "rx_center_hz": KU + offset}
        # move the carrier instead of the tone: tap delays then act on phase through an equivalent carrier delay
        moved = [PathTrack("los", p.path_id, p.t_s, p.delay_s, p.gain * np.exp(-2j * np.pi * offset * (p.delay_s - taps_zero(taps).delay_s)), phase_delay_s=p.phase_delay_s) for p in taps]
        clear = render_path(Tone(), track, **shifted)[0]
        got = render_paths(Tone(), moved, **shifted)[0] / clear
        direct = effect.apply(track, **{**kw, "carrier_hz": KU + offset})
        want = render_path(Tone(), direct, **shifted)[0] / clear
        assert np.max(np.abs(got - want)) < 0.02
    truth = effect.apply(track, **kw).info["occlusion"][0]
    assert 1e7 < truth["narrowband_limit_hz"] < 1e10


def taps_zero(taps):
    return next(p for p in taps if p.path_id.endswith("tap+0"))


def test_tap_delays_act_on_a_modulated_tone():
    """End to end: an offset baseband tone through the taps equals the field at the shifted radio frequency."""
    t = np.linspace(-0.001, 0.004, 5)
    track, kw = link(7e5, KU, t)
    effect = OcclusionEffect(sil.airliner(), Straight(LOOK * 300.0 + np.array([22.0, 0, 0]), (240.0, 0.0, 0.0)), tolerance=5e-3)
    taps = effect.wideband_tracks(track, bandwidth_hz=240e6, **kw)

    class Wide(Tone):
        sample_rate_hz = 240e6

    f0 = 96e6
    common = {"tx_carrier_hz": KU, "rx_center_hz": KU, "rx_rate_hz": 240e6, "start_index": 480_000, "num_samples": 64}
    got = render_paths(Wide(f0), taps, **common)[0] / render_path(Wide(f0), track, **common)[0]
    at = effect.apply(track, **{**kw, "carrier_hz": KU + f0})
    want = np.interp(480_000 / 240e6, at.t_s, at.gain.real) + 1j * np.interp(480_000 / 240e6, at.t_s, at.gain.imag)
    assert np.max(np.abs(got - want / track.gain.mean())) < 0.02


def test_tight_tolerance_converges():
    """Curved outlines must not depend on the batch of times: steps in S(t) once drove the knots to the 0.1 us floor."""
    from scipy.interpolate import CubicSpline

    t = np.linspace(-0.2, 0.2, 9)
    track, kw = link(7e5, KU, t)
    effect = OcclusionEffect(sil.airliner(), Straight(LOOK * 3e3, (100.0, 0, 0)), FixedAttitude(), tolerance=1e-4)
    out = effect.apply(track, **kw)
    assert out.t_s.size < 3000
    assert np.diff(out.t_s).min() > 1e-5
    # the field itself, on a much finer outline and at instants of its own
    x = np.linspace(-0.19, 0.19, 400)
    geom = effect.geometry(x, CubicSpline(t, light_time(Straight(LOOK * 7e5, (0, 0, 0)), RX, t).tx_ecef_rx_frame)(x), np.repeat(kw["rx_ecef"][:1], 400, 0))
    fine = effect.shadow(x, geom, np.array([KU]), 1e-4)[:, 0]
    assert np.max(np.abs(CubicSpline(out.t_s, out.gain)(x) / CubicSpline(t, track.gain)(x) - (1.0 - fine))) < 3e-4


def test_narrowband_limit_means_what_it_says():
    """At the edge of the reported bandwidth the field has moved by at most 0.1 of the line of sight, and nearly that much."""
    t = np.linspace(-0.1, 0.1, 5)
    track, kw = link(7e5, KU, t)
    effect = OcclusionEffect(sil.box(1.0, 6.0, 6.0), Straight(LOOK * 500.0, (200.0, 0, 0)), FixedAttitude())
    centre = effect.apply(track, **kw)
    edge = effect.apply(track, **{**kw, "carrier_hz": KU + 0.5 * centre.info["occlusion"][0]["narrowband_limit_hz"]})
    x = np.linspace(-0.099, 0.099, 8001)
    at = lambda p: np.interp(x, p.t_s, p.gain.real) + 1j * np.interp(x, p.t_s, p.gain.imag)
    assert np.max(np.abs(at(edge) - at(centre))) / abs(track.gain[0]) == pytest.approx(0.1, abs=0.02)


def test_body_without_a_position_is_refused():
    class Lost:
        def state_ecef(self, t_s):
            return np.full((np.size(t_s), 3), np.nan), np.zeros((np.size(t_s), 3))

    track, kw = link(2.2e7, L1, np.linspace(0.0, 1.0, 5))
    with pytest.raises(ValueError, match="not finite"):
        OcclusionEffect(sil.sphere(5.0), Lost(), FixedAttitude()).apply(track, **kw)


def test_flags_strict_mode_and_validation():
    t = np.linspace(-0.5, 0.5, 5)
    track, kw = link(2.2e7, L1, t)
    small = OcclusionEffect(sil.quadrotor(), Straight(LOOK * 50.0, (5.0, 0, 0)))
    assert small.apply(track, **kw).info["occlusion"][0]["flags"] == ("electrically_small",)
    with pytest.raises(ValueError, match="electrically_small"):
        OcclusionEffect(sil.quadrotor(), Straight(LOOK * 50.0, (5.0, 0, 0)), strict=True).apply(track, **kw)
    with pytest.raises(ValueError, match="tolerance"):
        OcclusionEffect(sil.sphere(1.0), RX, tolerance=0.0)
    with pytest.raises(ValueError, match="more than 50 knots"):
        adaptive_knots(lambda x: np.sin(500 * x)[:, None], np.linspace(0, 1, 10), 1e-3, max_knots=50)


def test_adaptive_knots_resolve_a_chirp():
    f = lambda x: np.exp(1j * 300 * x**2)[:, None]
    t, y = adaptive_knots(f, np.linspace(-1, 1, 5), 1e-3)
    from scipy.interpolate import CubicSpline

    x = np.linspace(-1, 1, 20_001)
    assert np.max(np.abs(CubicSpline(t, y)(x) - f(x))) < 5e-3


@pytest.mark.parametrize(("preset", "carrier"), [("gps_l1_ca", L1), ("gps_l5", 1176.45e6), ("ku_leo_240mhz", KU)])
def test_link_budget_agrees_with_the_diffraction_model(preset, carrier):
    span, r2 = 7e5 if carrier == KU else 2.2e7, 11e3
    b = forward_scatter_budget(preset, area_m2=9.0, width_m=3.0, r1_m=span - r2, r2_m=r2, speed_mps=240.0)
    t = 0.55 * b.crossing_time_s * np.linspace(-1.0, 1.0, 9)
    track, kw = link(span, carrier, t)
    plate = sil.polygon_outline(1.5 * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]))
    out = OcclusionEffect(plate, Straight(LOOK * r2, (240.0, 0, 0)), FixedAttitude(pitch_deg=60.0)).apply(track, **kw)
    s = 1.0 - out.gain / np.interp(out.t_s, t, track.gain.real)
    assert b.scatter_to_direct_db == pytest.approx(20 * np.log10(np.abs(s).max()), abs=0.1)
    assert b.forward_rcs_dbsm == pytest.approx(10 * np.log10(out.info["occlusion"][0]["forward_rcs_m2"]), abs=0.05)
    lobe = np.abs(np.interp(b.crossing_time_s / 2, out.t_s, s.real) + 1j * np.interp(b.crossing_time_s / 2, out.t_s, s.imag))
    assert lobe < 0.08 * np.abs(s).max()


def test_link_budget_worked_example():
    """10 m^2, 5 m wide, 20 km from the receiver and 20 km from the source at L1: F = 0.19029 * 1e4 = 1902.9 m^2."""
    b = forward_scatter_budget("gps_l1_ca", area_m2=10.0, width_m=5.0, r1_m=2e4, r2_m=2e4, speed_mps=100.0)
    assert b.scatter_to_direct_db == pytest.approx(-45.59, abs=0.01)
    assert b.crossing_time_s == pytest.approx(7.612, abs=1e-3)
    assert b.snr_db == pytest.approx(b.direct_cn0_dbhz - 45.59 + 8.815, abs=0.01)
    assert b.lobe_width_rad * 1e4 == pytest.approx(b.shadow_width_m)  # the same null seen from the body and across the baseline
    assert b.far_field
    near = forward_scatter_budget("gps_l1_ca", area_m2=1e4, width_m=100.0, r1_m=2e7, r2_m=1e3, speed_mps=100.0)
    assert near.scatter_to_direct_db == 0.0  # a full shadow removes the direct wave, no more
    assert not near.far_field


def test_published_received_power_levels():
    """45 dB-Hz class GPS C/N0 at 0 dBi, and 1-8 dB pre-correlation Ku SNR for a 15.1 dBi, 1 dB noise figure receiver (arXiv 2602.02627)."""
    l1 = forward_scatter_budget("gps_l1_ca", area_m2=1.0, width_m=1.0, r1_m=2e7, r2_m=1e4, speed_mps=100.0)
    assert 42.0 < l1.direct_cn0_dbhz < 46.0
    ku = forward_scatter_budget("ku_leo_240mhz", area_m2=1.0, width_m=1.0, r1_m=5e5, r2_m=1e4, speed_mps=100.0)
    horn = ku.direct_cn0_dbhz - 10 * np.log10(240e6) - (33.0 - 15.1) + 10 * np.log10(150.0 / 75.0)
    assert 1.0 < horn < 8.0
    with pytest.raises(KeyError):
        forward_scatter_budget("nope", area_m2=1, width_m=1, r1_m=1, r2_m=1, speed_mps=1)


def test_effect_inside_a_world_scene():
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    tx = Transmitter("sv", Straight(LOOK * 2.2e7, (0, 0, 0)), Tone(), L1, 500.0)
    rx = Receiver("rx", RX, (Channel(L1, 1e4),), clock=ClockModel())
    body = OcclusionEffect(sil.sphere(3.0), Straight(LOOK * 200.0 - np.array([8.0, 0, 0]), (80.0, 0.0, 0.0)), FixedAttitude())
    kw = {"epoch": SimEpoch(1_450_000_000), "transmitters": [tx], "receivers": [rx], "duration_s": 0.2}
    free, shadowed = (WorldScene(**kw, effects=e).tracks("sv", "rx")[0] for e in ((), (body,)))
    assert shadowed.info["occlusion"][0]["crossing_time_s"] == pytest.approx(0.1, abs=1e-4)
    k = np.argmin(np.abs(shadowed.t_s - 0.1))
    assert abs(shadowed.gain[k]) == pytest.approx(np.abs(free.gain).mean(), rel=0.03)  # Arago spot
    assert np.abs(shadowed.gain).min() < 0.75 * np.abs(free.gain).mean()


def test_wide_canopy_transmits_its_foliage_loss():
    """Behind a canopy filling many Fresnel zones the mean field is the direct one times the foliage amplitude transmission."""
    t = np.linspace(-1.0, 1.0, 5)
    track, kw = link(7e5, KU, t)
    crown = sil.Body("grove", (), sil.Ellipsoid((30.0, 30.0, 6.0)))
    out = OcclusionEffect(crown, Straight(LOOK * 60.0, (6.0, 0, 0)), FixedAttitude()).apply(track, **kw)
    chord = 4 / 3 * np.pi * 30 * 30 * 6 / out.info["occlusion"][0]["silhouette_area_m2"]
    assert chord < 14.0
    mean = np.trapezoid(out.gain, out.t_s) / 2.0  # movement averages out the ripple from the rim
    assert 20 * np.log10(np.abs(track.gain[2] / mean)) == pytest.approx(0.45 * 11.7**0.284 * chord, abs=0.15)


def test_package_exports_resolve():
    from torchsig.world import occlusion

    assert all(getattr(occlusion, name) is not None for name in occlusion.__all__)
