"""Sea and ground reflection against measured permittivity, exact limits and energy conservation."""

import numpy as np
import pytest
from scipy.optimize import minimize

from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, StaticTrajectory
from torchsig.world.frames import enu_to_ecef, lla_to_ecef
from torchsig.world.occlusion.rough_surface import (
    NoSpecularPointError,
    RoughSurface,
    circular_reflection,
    coherent_roughness_factor,
    delay_doppler_map,
    diffuse_tracks,
    divergence_factor,
    fresnel_reflection,
    ground_permittivity,
    scattering_cells,
    sea_permittivity,
    sea_slope_variance,
    specular_point,
    specular_track,
)
from torchsig.world.scene import GroundReflection

ORIGIN = (35.0, -100.0, 0.0)
L1 = 1575.42e6
LAM = C_LIGHT_MPS / L1


def enu(*p):
    return enu_to_ecef(np.array(p, float), ORIGIN)


class Straight:
    def __init__(self, p0, v):
        self.p0, self.v = np.asarray(p0, float), np.asarray(v, float)

    def state_ecef(self, t_s):
        t = np.atleast_1d(t_s)
        return enu_to_ecef(self.p0 + np.outer(t, self.v), ORIGIN), enu_to_ecef(np.tile(self.v, (t.size, 1)), ORIGIN, vector=True)


# rows: temperature, A0, A1, C0, C1 (Klein & Swift 1977 table I) and measured distilled-water e', e'' (table III), 1.43 GHz
HO = [(5, 1.0040, 5.67e-3, 0.1368, 0.02765, 84.54, 10.742), (10, 1.0015, 5.56e-3, 0.1178, 0.03282, 82.96, 8.888), (20, 1.0017, 5.50e-3, 0.0864, 0.04391, 79.56, 6.285)]


@pytest.mark.parametrize("row", HO, ids=lambda r: f"{r[0]}C")
def test_sea_permittivity_against_laboratory_measurements(row):
    t, a0, a1, c0, c1, real, imag = row
    fresh = sea_permittivity(1.43e9, t, 0.0)
    assert fresh.real == pytest.approx(real, rel=0.01)
    assert -fresh.imag == pytest.approx(imag, rel=0.03)
    chlorinity = (35.0 - 0.03) / 1.805
    sea = 1.0 + (real - 1.0) / (a0 + a1 * chlorinity)
    got = sea_permittivity(1.43e9, t, 35.0)
    assert got.real == pytest.approx(sea, rel=0.01)
    assert -got.imag == pytest.approx((sea - 1.0) * (c0 + c1 * chlorinity), rel=0.03)
    with pytest.raises(ValueError, match="covers"):
        sea_permittivity(30e9)


def test_fresnel_limits_and_brewster_angle():
    eps = 9.0
    rv, rh = fresnel_reflection(eps, np.pi / 2)
    assert rh == pytest.approx(-0.5)  # normal incidence (1-n)/(1+n)
    assert rv == pytest.approx(0.5)
    rv, rh = fresnel_reflection(eps, 1e-9)
    assert rv == pytest.approx(-1.0, abs=1e-6)
    assert rh == pytest.approx(-1.0, abs=1e-6)
    brewster = np.arctan(1.0 / np.sqrt(eps))  # grazing angle; tan(incidence) = n
    assert abs(fresnel_reflection(eps, brewster)[0]) < 1e-12
    # lossless energy balance through an independently written transmission coefficient (Snell)
    g = np.linspace(0.05, 1.5, 20)
    ci, ct = np.sin(g), np.sqrt(1 - np.cos(g) ** 2 / eps)
    ts, tp = 2 * ci / (ci + 3 * ct), 2 * ci / (3 * ci + ct)
    rv, rh = fresnel_reflection(eps, g)
    np.testing.assert_allclose(np.abs(rh) ** 2 + 3 * ct / ci * ts**2, 1.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(rv) ** 2 + 3 * ct / ci * tp**2, 1.0, atol=1e-12)


def test_circular_polarisation_flips_above_brewster():
    eps = sea_permittivity(L1)
    g = np.radians(np.linspace(0.5, 90.0, 400))
    co, cross = np.abs(circular_reflection(eps, g))
    pseudo = g[np.argmin(np.abs(fresnel_reflection(eps, g)[0]))]
    assert 4.0 < np.degrees(pseudo) < 9.0  # sea water at L band
    assert np.all(cross[g > 1.05 * pseudo] > co[g > 1.05 * pseudo])
    assert np.all(cross[g < 0.95 * pseudo] < co[g < 0.95 * pseudo])
    assert co[-1] < 1e-12
    rv, rh = fresnel_reflection(eps, g)
    np.testing.assert_allclose(co**2 + cross**2, 0.5 * (np.abs(rv) ** 2 + np.abs(rh) ** 2), rtol=1e-12)
    assert ground_permittivity("wet_ground", 1e9) == pytest.approx(30 - 60j * C_LIGHT_MPS / 1e9 * 0.15, rel=1e-3)  # e' - j 60 lambda sigma


@pytest.mark.parametrize(("tx", "rx"), [((0, 2e5, 5e5), (0, 0, 3000)), ((3e6, 1e7, 1.8e7), (0, 0, 5e5)), ((30e3, 0, 300), (0, 0, 400)), ((0, 60e3, 2000), (0, 0, 20))])
def test_specular_point_is_the_shortest_reflected_path(tx, rx):
    a, b = enu(*tx), enu(*rx)
    geo = specular_point(a, b)
    from torchsig.world.frames import ecef_to_lla

    lla = ecef_to_lla(geo.point_ecef[0])
    assert abs(lla[2]) < 1e-6
    length = lambda d: sum(np.linalg.norm(e - lla_to_ecef(np.array([lla[0] + d[0] * 1e-2, lla[1] + d[1] * 1e-2, 0.0]))) for e in (a, b))
    best = minimize(lambda d: length(d) - length((0.0, 0.0)), [0.3, 0.3], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000})
    assert np.max(np.abs(best.x)) * 1e-2 * 111e3 < 0.05  # metres
    coplanar = np.dot(np.cross(a - geo.point_ecef[0], b - geo.point_ecef[0]), geo.normal[0]) / (geo.r1_m[0] * geo.r2_m[0])
    assert abs(coplanar) < 1e-9


def test_specular_point_validation():
    with pytest.raises(NoSpecularPointError):
        specular_point(enu(0, 1e7, -3e6), enu(0, 0, 10.0))
    with pytest.raises(ValueError, match="above"):
        specular_point(enu(0, 1e3, 100), enu(0, 0, -5))


def test_plane_earth_two_ray_excess_delay():
    """2 h1 h2 / d for a low, short link."""
    tx, rx = StaticTrajectory(tuple(enu(2000, 0, 30))), StaticTrajectory(tuple(enu(0, 0, 10)))
    trk = specular_track(tx, rx, np.array([0.0, 1.0]), surface=RoughSurface(1e9, 1e-4, 1e-4, 0.0), carrier_hz=L1, polarisation="horizontal")
    assert trk.info["excess_delay_s"][0] * C_LIGHT_MPS == pytest.approx(2 * 30 * 10 / 2000, rel=0.02)
    assert trk.gain[0] / (LAM / (4 * np.pi * trk.delay_s[0] * C_LIGHT_MPS)) == pytest.approx(-1.0, abs=0.01)


def test_raised_surface_and_rough_loss_of_the_mirror_ray():
    """Two-ray geometry above a plateau at 500 m, and the coherent field lost to 5 cm of height (Rayleigh parameter by hand)."""
    ends = [StaticTrajectory(tuple(enu(e, 0, h))) for e, h in ((2000, 530), (0, 510))]
    smooth, rough = (specular_track(*ends, np.array([0.0, 1.0]), surface=RoughSurface(1e9, 1e-4, 1e-4, h, height_m=500.0), carrier_hz=5e9) for h in (0.0, 0.05))
    assert smooth.info["excess_delay_s"][0] * C_LIGHT_MPS == pytest.approx(2 * 30 * 10 / 2000, rel=0.02)
    phase = 2 * np.pi * 5e9 / C_LIGHT_MPS * 2 * 0.05 * (40 / 2000)  # rms path spread 2 h sin(g)
    assert abs(rough.gain[0] / smooth.gain[0]) == pytest.approx(np.exp(-(phase**2) / 2), rel=1e-3)


def test_mirror_delay_equals_the_light_time_through_the_mirror_point():
    """An east-west satellite link, where the turning Earth adds up to 30 m."""
    from torchsig.world.occlusion.targets import two_leg
    from torchsig.world.orbits.lighttime import light_time

    sat, rx = Straight((1.5e7, 0, 1.6e7), (1000.0, 0, 0)), Straight((0, 0, 3000.0), (0, 0, 0))
    t = np.array([0.0, 0.5])
    trk = specular_track(sat, rx, t, surface=RoughSurface(1e9, 1e-4, 1e-4, 0.0), carrier_hz=L1)
    seen = light_time(sat, rx, t)
    spot = specular_point(seen.tx_ecef_rx_frame, seen.rx_ecef).point_ecef[0]
    assert trk.delay_s[0] == pytest.approx(two_leg(sat, StaticTrajectory(tuple(spot)), rx, t).delay_s[0], abs=1e-11)


def test_slope_variance_published_values():
    """Cox-Munk total 0.003 + 0.00512 U; Katzberg L-band total 0.45 (0.00508 (6 ln 10 - 4) + 0.003) = 0.02380 at 10 m/s."""
    assert sum(sea_slope_variance(10.0, band="optical")) == pytest.approx(0.003 + 5.08e-3 * 10.0)
    assert sum(sea_slope_variance(10.0)) == pytest.approx(0.45 * (5.08e-3 * 9.8155 + 0.003), rel=1e-4)
    up, cross = sea_slope_variance(10.0)  # Katzberg et al.: 0.45 * 0.00316 f and 0.45 * (0.003 + 0.00192 f), f = 9.8155
    assert up == pytest.approx(0.013958, abs=1e-6)
    assert cross == pytest.approx(0.009831, abs=1e-6)
    assert 4 * RoughSurface.sea(10.0, L1).height_rms_m == pytest.approx(2.14, abs=0.01)  # Pierson-Moskowitz Hs = 0.21 U^2/g
    for edge in (3.49, 46.0):
        assert sum(sea_slope_variance(edge)) == pytest.approx(sum(sea_slope_variance(edge + 1e-3)), rel=5e-3)


@pytest.mark.parametrize(("grazing_deg", "roughness"), [(90.0, 1.0), (60.0, 1.0), (35.0, 1.0), (90.0, 80.0)])
def test_scattered_power_is_conserved(grazing_deg, roughness):
    """Integral of sigma0 over the upper hemisphere / 4 pi = |R|^2 sin(grazing) for small slopes, and for any at vertical incidence."""
    surface = RoughSurface(1e12, 4e-4 * roughness, 8e-4 * roughness, 1.0, wind_from_deg=25.0)
    g = np.radians(grazing_deg)
    z = np.array([[0.0, 0.0, 1.0]])
    inc = np.array([[np.cos(g), 0.0, -np.sin(g)]])
    n = 1200
    sx, sy = np.meshgrid(*(((np.arange(n) + 0.5) / n * 2 - 1),) * 2)
    ok = sx**2 + sy**2 < 0.9999
    sz = np.sqrt(1 - sx[ok] ** 2 - sy[ok] ** 2)
    # normal along +z would sit at the pole where east is undefined: use a frame with the surface normal along +x
    turn = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # columns: images of x, y, z are y, z, x
    sca = np.column_stack([sx[ok], sy[ok], sz])
    many = np.ones((sz.size, 1))
    sigma = surface.nrcs(many * (inc @ turn.T), sca @ turn.T, many * (z @ turn.T), np.ones(sz.size))
    total = np.sum(sigma / sz) * (2 / n) ** 2 / (4 * np.pi)
    assert total == pytest.approx(np.sin(g), rel=0.02)


@pytest.mark.parametrize(("tx", "rx"), [((0, 2e5, 5e5), (0, 0, 3000)), ((3e6, 1e7, 1.8e7), (0, 0, 5e5))])
def test_smooth_limit_is_a_mirror_on_the_ellipsoid(tx, rx):
    """As slopes vanish the integrated diffuse power equals a mirror reflection including curved-Earth divergence."""
    a, b = enu(*tx), enu(*rx)
    geo = specular_point(a, b)
    _, power, _ = scattering_cells(a, b, surface=RoughSurface(1e12, 1e-5, 1e-5, 1e3), wavelength_m=LAM)
    spread = float(divergence_factor(geo.grazing_rad, geo.r1_m, geo.r2_m)[0])
    mirror = (LAM / (4 * np.pi * (geo.r1_m[0] + geo.r2_m[0]))) ** 2 * spread**2
    assert power.sum() == pytest.approx(mirror, rel=2e-3)
    if rx[2] > 1e5:
        assert spread < 0.87  # the curvature term is really being tested


def test_coherent_and_diffuse_parts_share_the_power():
    """What Ament's coherent factor takes from the mirror ray, exp(-(2 k h sin g)^2) in power, is what the facets lose."""
    a, b = enu(0, 2e5, 5e5), enu(0, 0, 3000)
    g = float(specular_point(a, b).grazing_rad[0])
    height = 0.6 / (4 * np.pi / LAM * np.sin(g))
    part, whole = (scattering_cells(a, b, surface=RoughSurface(1e12, 1e-5, 1e-5, h), wavelength_m=LAM)[1].sum() for h in (height, 1e3))
    assert part / whole == pytest.approx(1 - np.exp(-0.36), rel=5e-3)


def test_cell_areas_tile_the_curved_surface():
    """Cells within 20 degrees of the mirror point add up to the spherical cap, 3 % more than their flat projection."""
    a = b = enu(0, 0, 2e7)
    points, _, area = scattering_cells(a, b, surface=RoughSurface(1e12, 0.1, 0.1, 1e3), wavelength_m=LAM, rings=4000, spokes=8)
    centre = specular_point(a, b).normal[0]
    inside = points @ centre / np.linalg.norm(points, axis=-1) > np.cos(np.radians(20.0))
    assert area[inside].sum() == pytest.approx(2 * np.pi * 6.37e6**2 * (1 - np.cos(np.radians(20.0))), rel=5e-3)


def test_facet_gain_follows_the_geometry_and_phases_are_random():
    """A facet's echo two seconds later against sigma0 / (r1 r2)^2 at the new places of both ends."""
    surface, t = RoughSurface(1e12, 0.01, 0.02, 1e3, wind_from_deg=30.0), np.array([0.0, 2.0, 4.0])
    rx = Straight((0, 0, 1500.0), (150.0, 50.0, 0.0))
    tracks = diffuse_tracks(TX_PATH, rx, t, surface=surface, carrier_hz=L1, seed=1, facets=300)
    from torchsig.world.frames import ecef_to_enu, unit

    spots = np.array([p.info["facet_ecef"] for p in tracks])
    up = np.array([enu_to_ecef(np.array([0, 0, 1.0]), tuple(lla), vector=True) for lla in facet_lla(spots)])
    level = []
    for when in (0.0, 4.0):
        a, b = (p.state_ecef(np.array([when]))[0][0] for p in (TX_PATH, rx))
        r1, r2 = np.linalg.norm(spots - a, axis=-1), np.linalg.norm(spots - b, axis=-1)
        level.append(surface.nrcs(unit(spots - a), unit(b - spots), up, np.ones(300)) / (r1 * r2) ** 2)
    ratio = np.array([abs(p.gain[-1] / p.gain[0]) ** 2 for p in tracks])
    assert np.ptp(ratio) > 1.0
    np.testing.assert_allclose(ratio, level[1] / level[0], rtol=5e-3)
    phases = np.array([p.gain[0] / abs(p.gain[0]) for p in tracks])
    assert abs(phases.mean()) < 0.2  # 300 uniform phases: 0.06 rms
    assert np.all(np.abs(ecef_to_enu(spots, ORIGIN)[:, 2]) < 50.0)


def test_facets_close_to_a_low_aircraft_keep_their_carrier_phase():
    """At 100 m and 100 m/s the path to a facet bends too fast for the 0.5 s knots that suit the direct ray."""
    from torchsig.world.occlusion.targets import two_leg
    from torchsig.world.renderer import knot_spline

    rx = Straight((0, 0, 100.0), (100.0, 0.0, 0.0))
    tracks = diffuse_tracks(TX_PATH, rx, np.linspace(0.0, 4.0, 9), surface=RoughSurface.sea(8.0, L1), carrier_hz=L1, seed=1, facets=24)
    x = np.linspace(0.0, 4.0, 3001)
    for trk in tracks:
        leg = two_leg(TX_PATH, StaticTrajectory(tuple(trk.info["facet_ecef"])), rx, x)
        assert 2 * np.pi * L1 * np.max(np.abs(knot_spline(trk.t_s, trk.delay_s)(x) - leg.delay_s)) < 0.02


def facet_lla(points):
    from torchsig.world.frames import ecef_to_lla

    return ecef_to_lla(points)


def test_coherent_factor_rayleigh_criterion():
    """Phase spread 2 k h sin(g) = pi/2 rms at the Rayleigh limit h = lambda / (8 sin g): amplitude exp(-pi^2/8)."""
    assert coherent_roughness_factor(LAM / 8, np.pi / 2, LAM) == pytest.approx(np.exp(-np.pi**2 / 8))


TX_PATH, RX_PATH = Straight((0, 1.2e7, 1.8e7), (2000.0, 1000.0, -1500.0)), Straight((0, 0, 5000.0), (150.0, 50.0, 0.0))


def test_diffuse_tracks_carry_the_modelled_power_and_doppler_spread():
    surface = RoughSurface.sea(8.0, L1, wind_from_deg=40.0)
    t = np.linspace(0.0, 0.05, 5)
    tracks = diffuse_tracks(TX_PATH, RX_PATH, t, surface=surface, carrier_hz=L1, seed=3, facets=400)
    lt = [x.state_ecef(np.zeros(1))[0][0] for x in (TX_PATH, RX_PATH)]
    points, power, _ = scattering_cells(*lt, surface=surface, wavelength_m=LAM)
    drawn = np.array([np.abs(x.gain).mean() ** 2 for x in tracks])
    assert drawn.sum() == pytest.approx(power.sum(), rel=0.02)
    excess = np.array([x.delay_s[0] for x in tracks]) - specular_track(TX_PATH, RX_PATH, t, surface=surface, carrier_hz=L1).delay_s[0]
    assert excess.min() > -1e-10  # the specular ray is the shortest
    r = np.linalg.norm(points - lt[0], axis=-1) + np.linalg.norm(points - lt[1], axis=-1)
    geo = specular_point(*lt)
    mean = np.sum(power * (r - geo.r1_m - geo.r2_m)) / power.sum() / C_LIGHT_MPS
    assert excess.mean() == pytest.approx(mean, rel=0.1)
    again = diffuse_tracks(TX_PATH, RX_PATH, t, surface=surface, carrier_hz=L1, seed=3, facets=400)
    np.testing.assert_array_equal(again[7].gain, tracks[7].gain)


def test_delay_doppler_map_horseshoe():
    """All diffuse power arrives late; the map peaks just after the specular bin and rougher seas trail longer."""
    tx, rx = ([x[0] for x in p.state_ecef(np.zeros(1))] for p in (TX_PATH, RX_PATH))
    chip = 1 / 1.023e6
    delays, dopplers = np.linspace(-3, 12, 61) * chip, np.linspace(-600.0, 600.0, 41)
    maps = {w: delay_doppler_map(tx, rx, delays, dopplers, surface=RoughSurface.sea(w, L1), carrier_hz=L1, chip_s=chip, coherent_time_s=1e-3) for w in (4.0, 20.0)}
    for m in maps.values():
        profile = m.sum(axis=1)
        assert np.all(profile[delays < -1.01 * chip] == 0.0)
        assert -0.5 * chip < delays[np.argmax(profile)] < 1.5 * chip
        assert abs(dopplers[np.argmax(m.max(axis=0))]) < 100.0
    late = {w: m[delays > 4 * chip].sum() / m.max() for w, m in maps.items()}
    assert late[20.0] > 2.0 * late[4.0]
    # total power: triangle^2 integrates to 2/3 chip, sinc^2 to 1/T
    surface = RoughSurface.sea(4.0, L1)
    fine_d, fine_f = np.arange(-1.5, 40.0, 0.1) * chip, np.arange(-6000.0, 6000.0, 200.0)
    m = delay_doppler_map(tx, rx, fine_d, fine_f, surface=surface, carrier_hz=L1, chip_s=chip, coherent_time_s=1e-3)
    _, power, _ = scattering_cells(tx[0], rx[0], surface=surface, wavelength_m=LAM)
    assert m.sum() * 0.1 * 200.0 / (2 / 3 / 1e-3) == pytest.approx(power.sum(), rel=0.03)


def test_surface_scatter_in_a_world_scene():
    """RHCP satellite over a smooth sea: the reflection arrives in a left-hand antenna, 20 dB below in a right-hand one."""
    from torchsig.world.antennas import CrossedDipole, FixedAttitude
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.occlusion.rough_surface import SurfaceScatter
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    class Tone:
        sample_rate_hz = 1e4

        def read(self, start, count):
            return np.ones(count, complex)

    model = SurfaceScatter(RoughSurface.sea(5.0, L1, height_rms_m=0.0), facets=16)
    sat = Straight((0, 1e3, 2e7), (0, 0, 0))
    level = {}
    for sense in ("RHCP", "LHCP"):
        rx = Receiver("rx", Straight((0, 0, 2000.0), (50.0, 0, 0)), (Channel(L1, 1e4),), antenna=CrossedDipole(sense), attitude=FixedAttitude(pitch_deg=-90.0))
        tx = Transmitter("sv", sat, Tone(), L1, 500.0, antenna=CrossedDipole("RHCP"), attitude=FixedAttitude(pitch_deg=-90.0))
        paths = WorldScene(SimEpoch(1_450_000_000), [tx], [rx], duration_s=0.02, scatter_models=(model,)).tracks("sv", "rx")
        level[sense] = np.abs(next(p for p in paths if p.kind == "ground").gain).max()
    assert level["LHCP"] > 10.0 * level["RHCP"]


@pytest.mark.parametrize("elevation", [3.0, 10.0, 40.0, 85.0])
def test_surface_scatter_couples_like_the_two_ray_ground_of_the_scene(elevation):
    """Level and phase for every antenna pair against the scene engine's own, separately written ground reflection."""
    from torchsig.world.antennas import Isotropic
    from torchsig.world.occlusion.rough_surface import SurfaceScatter

    eps, e = sea_permittivity(L1), np.radians(elevation)
    ground = GroundReflection(eps.real, -eps.imag / (60.0 * LAM))
    for sent, received in (("V", "V"), ("H", "H"), ("RHCP", "LHCP"), ("RHCP", "RHCP")):
        got, want = (reflected(e, Isotropic(sent), Isotropic(received), **kw)["ground"] for kw in ({"scatter_models": (SurfaceScatter(RoughSurface(eps, 1e-3, 1e-3, 0.0)),)}, {"ground": ground}))
        assert got == pytest.approx(want, rel=2e-3)


def reflected(elevation_rad, tx_antenna, rx_antenna, **scene):
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

    sat = Straight(2e7 * np.array([0.0, np.cos(elevation_rad), np.sin(elevation_rad)]), (0, 0, 0))
    tx = Transmitter("sv", sat, ArrayWaveform(np.ones(1), 1e4, period=1), L1, 500.0, antenna=tx_antenna)
    rx = Receiver("rx", Straight((0, 0, 2000.0), (0, 0, 0)), (Channel(L1, 1e4),), antenna=rx_antenna)
    paths = WorldScene(SimEpoch(1_450_000_000), [tx], [rx], duration_s=0.02, **scene).tracks("sv", "rx")
    return {p.kind: complex(p.gain[0]) for p in paths}


def test_surface_scatter_options_and_missing_mirror_point():
    from types import SimpleNamespace

    from torchsig.world.antennas import Isotropic
    from torchsig.world.occlusion.rough_surface import SurfaceScatter

    surface = RoughSurface.sea(5.0, L1)
    assert "ground" not in reflected(0.5, Isotropic(), Isotropic("LHCP"), scatter_models=(SurfaceScatter(surface, facets=4, coherent=False),))
    set_satellite = SimpleNamespace(id="sv", trajectory=Straight((0, 1e7, -3e6), (0, 0, 0)))
    ground = SimpleNamespace(id="rx", trajectory=Straight((0, 0, 10.0), (0, 0, 0)))
    assert SurfaceScatter(surface)(None, set_satellite, ground, np.array([0.0, 0.1]), L1) == []


def test_conducting_surface_obeys_image_theory():
    """Over a perfect conductor the image of a vertical source has the same sign and that of a horizontal one the opposite."""
    from torchsig.world.antennas import Isotropic
    from torchsig.world.occlusion.rough_surface import SurfaceScatter

    model = SurfaceScatter(RoughSurface(1e12, 1e-3, 1e-3, 0.0))
    for name, sign in (("V", 1.0), ("H", -1.0)):
        gain = reflected(np.radians(5.0), Isotropic(name), Isotropic(name), scatter_models=(model,))
        assert gain["ground"] / gain["los"] == pytest.approx(sign, abs=0.05)  # 4 % curved-Earth divergence


def test_delay_doppler_map_against_numerically_differentiated_paths():
    """Map rebuilt from the path lengths of all cells, with Doppler from finite differences of the moving geometry."""
    states = [[x[0] for x in p.state_ecef(np.zeros(1))] for p in (TX_PATH, RX_PATH)]
    surface, chip, coherent = RoughSurface.sea(8.0, L1), 1 / 10.23e6, 20e-3
    delays, dopplers = np.array([2.0, 20.0]) * chip, np.arange(-300.0, 301.0, 10.0)
    got = delay_doppler_map(*states, delays, dopplers, surface=surface, carrier_hz=L1, chip_s=chip, coherent_time_s=coherent)
    points, power, _ = scattering_cells(states[0][0], states[1][0], surface=surface, wavelength_m=LAM)
    mirror = specular_point(states[0][0], states[1][0]).point_ecef

    def excess(t):
        a, b = (p.state_ecef(np.array([t]))[0][0] for p in (TX_PATH, RX_PATH))
        path = lambda q: np.linalg.norm(q - a, axis=-1) + np.linalg.norm(q - b, axis=-1)
        return path(points) - path(mirror)

    doppler = -(excess(1e-2) - excess(-1e-2)) / 2e-2 / LAM
    want = [[np.sum(power * np.clip(1 - np.abs(d - excess(0.0) / C_LIGHT_MPS) / chip, 0, None) ** 2 * np.sinc((f - doppler) * coherent) ** 2) for f in dopplers] for d in delays]
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3 * np.max(want))
    assert np.max(np.abs(got[1] - got[1, ::-1])) > 0.05 * got[1].max()  # lopsided, so a reversed Doppler axis would show


def test_wind_sets_the_wider_scattering_direction():
    """With wind from the east the slopes, and so the scattering, are widest in the east-west plane."""
    surface = RoughSurface(1e12, 0.03, 0.005, 1.0, wind_from_deg=90.0)
    east, north, up = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])  # at latitude 0, longitude 0
    tilt = np.radians(20.0)
    away = lambda side: (np.cos(tilt) * up + np.sin(tilt) * side)[None]
    to_east, to_north = (surface.nrcs(-up[None], away(side), up[None], np.ones(1))[0] for side in (east, north))
    slope = np.tan(tilt / 2)  # facet that mirrors straight down into the tilted direction
    assert to_east / to_north == pytest.approx(np.exp(-0.5 * slope**2 * (1 / 0.03 - 1 / 0.005)), rel=1e-9)
