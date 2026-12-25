"""Atmosphere profiles, ducts and ray tracing against published tables, closed forms and independent integration."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigvalsh_tridiagonal

from torchsig.world import frames
from torchsig.world.atmosphere import profile as pf
from torchsig.world.atmosphere import rays

R = pf.MEAN_EARTH_RADIUS_M


def at(prof, name, h):
    return np.interp(h, prof.height_m, getattr(prof, name))


def test_standard_atmosphere_against_us_standard_1976_tables():
    std = pf.standard_atmosphere()
    # US Standard Atmosphere 1976, Table I, geometric altitude: temperature [K], pressure [hPa]
    for h, t, p in ((5e3, 255.676, 540.48), (11e3, 216.774, 226.999), (20e3, 216.650, 55.293), (50e3, 270.650, 0.79779), (80e3, 198.639, 0.010524)):
        assert at(std, "temperature_k", h) == pytest.approx(t, abs=0.02)
        assert np.exp(np.interp(h, std.height_m, np.log(std.pressure_hpa))) == pytest.approx(p, rel=1e-3)
    assert std.vapour_density_g_m3[0] == pytest.approx(7.5)
    assert pf.standard_atmosphere(vapour_density_g_m3=0.0).precipitable_water_mm() == 0.0


def test_regional_pressure_against_afgl_reference_atmospheres():
    # AFGL-TR-86-0110 (Anderson et al. 1986) pressures [hPa] at 0-8 km: an independent model of the same climates
    afgl = {
        "low_latitude": [1013.0, 904.0, 805.0, 715.0, 633.0, 559.0, 492.0, 432.0, 378.0],
        "mid_latitude_winter": [1018.0, 897.3, 789.7, 693.8, 608.1, 531.3, 462.7, 401.6, 347.3],
    }
    for region, pressure in afgl.items():
        np.testing.assert_allclose(at(pf.itu_regional(region), "pressure_hpa", np.arange(9) * 1e3), pressure, rtol=8e-3)
    raised = pf.itu_regional("low_latitude", 1500.0)
    assert raised.height_m[0] == 1500.0
    assert raised.pressure_hpa[0] == pytest.approx(at(pf.itu_regional("low_latitude"), "pressure_hpa", 1500.0), rel=1e-4)


def test_refractivity_constants_and_saturation():
    dry, wet = pf.refractivity(1013.25, 288.15, 9.973)
    # Rueger (2002) "best average" constants, an independent evaluation of refractivity
    reference = 77.6890 * (1013.25 - 9.973) / 288.15 + 71.2952 * 9.973 / 288.15 + 375463.0 * 9.973 / 288.15**2
    assert dry + wet == pytest.approx(reference, abs=0.4)
    # Goff-Gratch / WMO saturation pressures of pure water vapour; P.453 adds up to 0.5 % enhancement in air
    for t, es in ((273.16, 6.117), (293.15, 23.39), (313.15, 73.85)):
        assert pf.saturation_vapour_pressure(t) == pytest.approx(es, rel=6e-3)
    assert pf.saturation_vapour_pressure(253.15) == pytest.approx(1.032, rel=6e-3)  # over ice


def test_humidity_ranks_columns_and_all_profiles_are_physical():
    makers = (pf.standard_atmosphere, lambda: pf.itu_regional("low_latitude"), pf.desert_profile, pf.nocturnal_inversion, pf.surface_duct, pf.elevated_duct, pf.evaporation_duct, pf.subrefractive_layer)
    profs = [m() for m in makers]
    for p in profs:
        low = p.height_m < 9000.0
        assert p.relative_humidity[low].max() < 1.03
        # hydrostatic: surface pressure equals the weight of the column (independent of the integrator's exponent form)
        rho = (100.0 * (p.pressure_hpa - 0.378 * p.vapour_hpa)) / (287.053 * p.temperature_k)
        g = 9.80665 * (6356766.0 / (6356766.0 + p.height_m)) ** 2
        assert np.trapezoid(rho * g, p.height_m) / 100.0 == pytest.approx(p.pressure_hpa[0], rel=2e-3)
    tropical, desert = profs[1], profs[2]
    assert tropical.precipitable_water_mm() > 2.5 * desert.precipitable_water_mm()
    assert tropical.n_units[0] - desert.n_units[0] > 80.0


def test_duct_finder_and_constructor_agree():
    (d,) = pf.find_ducts(pf.surface_duct(trap_base_m=120.0, thickness_m=60.0, m_deficit=35.0))
    assert (d.kind, d.trap_base_m, d.top_m) == ("surface", 120.0, 180.0)
    assert d.m_deficit == pytest.approx(35.0, abs=1e-6)
    (d,) = pf.find_ducts(pf.elevated_duct(trap_base_m=1000.0, thickness_m=100.0, m_deficit=20.0))
    assert d.kind == "elevated"
    assert 500.0 < d.base_m < 1000.0
    prof = pf.elevated_duct(trap_base_m=1000.0, thickness_m=100.0, m_deficit=20.0)
    assert at(prof, "m_units", d.base_m) == pytest.approx(at(prof, "m_units", d.top_m), abs=1e-6)
    for height in (6.0, 15.0, 30.0):
        (d,) = pf.find_ducts(pf.evaporation_duct(duct_height_m=height))
        assert d.top_m == pytest.approx(height, abs=1e-6)
    assert pf.evaporation_duct().relative_humidity[0] == pytest.approx(0.98, abs=1e-3)  # salt water, Raoult's law
    assert pf.find_ducts(pf.standard_atmosphere()) == []
    sub = pf.subrefractive_layer(thickness_m=200.0, n_gradient_per_km=60.0)
    assert at(sub, "n_units", 200.0) - sub.n_units[0] == pytest.approx(12.0, abs=1e-3)


def test_minimum_trapped_frequency_against_eigenvalues():
    """At the WKB cut-off the first mode of ``phi'' + k^2 2e-6 (M - M_top) phi = E phi`` over a conductor sits at the lid."""
    d_top, deficit = 200.0, 40.0
    h = np.array([0.0, d_top, 2000.0, 1e5])
    m = np.array([400.0, 400.0 - deficit, 400.0 - deficit + 0.5 * (2000.0 - d_top), 0.0])
    n = np.maximum(m - 1e6 * h / R, 0.0)
    (duct,) = pf.find_ducts(pf.AtmosphereProfile.from_refractivity(h, n))
    z = np.linspace(0.0, 500.0, 6001)[1:-1]
    k = 2.0 * np.pi * duct.min_frequency_hz / 299792458.0
    potential = k * k * 2e-6 * (np.interp(z, h, m) - m[1])
    # a steep M rise above the lid would leak; mirror it into a barrier so the lid acts as the smooth turning point assumed by WKB
    potential = np.where(z > d_top, -k * k * 2e-6 * deficit / d_top * (z - d_top), potential)
    dz = z[1] - z[0]
    top = eigvalsh_tridiagonal(potential - 2.0 / dz**2, np.full(z.size - 1, 1.0 / dz**2), select="i", select_range=(z.size - 1, z.size - 1))[0]
    assert abs(top) < 0.03 * potential.max()


def test_minimum_trapped_frequency_of_an_elevated_duct():
    """A V-shaped well: its lowest mode is an Airy function with zero slope at the kink, exactly 13 % below the WKB cut-off frequency."""
    h = np.array([0.0, 1000.0, 1100.0, 1200.0, 1e5])
    m = np.array([300.0, 460.0, 480.0, 460.0, 0.0])  # symmetric, 20 units deep, 200 m wide
    m[0] = 480.0 - 0.2 * 1100.0
    (duct,) = pf.find_ducts(pf.AtmosphereProfile.from_refractivity(h, np.maximum(m - 1e6 * h / R, 0.0)))
    assert (duct.kind, duct.base_m, duct.top_m) == ("elevated", pytest.approx(1000.0), 1200.0)
    # phi'' + k^2 2e-6 (20 - 0.2 |z|) phi = 0 with Ai'(-1.018793) = 0:  (k^2 4e-7)^(1/3) * 100 m = 1.018793
    exact = np.sqrt((1.018793 / 100.0) ** 3 / 4e-7) * 299792458.0 / (2.0 * np.pi)
    assert exact / duct.min_frequency_hz == pytest.approx(4.0 / 3.0 * 1.018793**1.5 / (0.5 * np.pi), rel=1e-3)


def test_sounding_reproduces_the_column_it_was_taken_from():
    truth = pf.itu_regional("low_latitude", 500.0)
    z = np.arange(500.0, 15_001.0, 100.0)
    got = pf.AtmosphereProfile.from_sounding(z, at(truth, "temperature_k", z), at(truth, "relative_humidity", z), truth.pressure_hpa[0])
    for name, atol in (("n_units", 0.1), ("pressure_hpa", 0.05), ("vapour_hpa", 0.02)):
        np.testing.assert_allclose(at(got, name, z), at(truth, name, z), atol=atol)
    # above the balloon burst: continuous, and the weight of the added air equals the pressure at the top of the ascent
    assert np.max(np.abs(np.diff(got.temperature_k))) < 2.0
    rho = 100.0 * (got.pressure_hpa - 0.378 * got.vapour_hpa) / (287.053 * got.temperature_k) * 9.80665 * (6356766.0 / (6356766.0 + got.height_m)) ** 2
    above = got.height_m >= 15_000.0
    assert np.trapezoid(rho[above], got.height_m[above]) / 100.0 == pytest.approx(at(got, "pressure_hpa", 15e3), rel=2e-3)
    with pytest.raises(ValueError, match="fraction"):
        pf.AtmosphereProfile.from_sounding(z, at(truth, "temperature_k", z), np.full(z.size, 55.0), 950.0)


def test_invalid_profiles_raise():
    with pytest.raises(ValueError, match="moisture"):
        pf.surface_duct(pf.standard_atmosphere(), m_deficit=80.0)
    with pytest.raises(ValueError, match="elevated_duct"):
        pf.surface_duct(trap_base_m=1500.0, m_deficit=10.0)
    with pytest.raises(ValueError, match="strictly"):
        pf.AtmosphereProfile([0, 0], [1000, 900], [280, 270], [1, 1])
    with pytest.raises(ValueError, match="unknown region"):
        pf.itu_regional("nowhere")
    with pytest.raises(ValueError, match="saturation"):
        pf.standard_atmosphere(vapour_density_g_m3=30.0)


def test_range_dependent_profile_interpolates():
    a, b = pf.standard_atmosphere(), pf.itu_regional("low_latitude")
    both = pf.RangeDependentProfile((0.0, 50e3, 100e3), (a, a, b))
    h = np.array([10.0, 500.0])
    np.testing.assert_allclose(both.refractivity_at(75e3, h), 0.5 * (a.refractivity_at(h) + b.refractivity_at(h)))
    np.testing.assert_allclose(both.refractivity_at(5e5, h), b.refractivity_at(h))


# ---------------------------------------------------------------------------------------------------------------- rays


def test_vacuum_rays_are_straight_lines():
    vacuum = pf.AtmosphereProfile.from_refractivity([0.0, 1e5], [0.0, 0.0])
    d = rays.trace_direct(vacuum, [10.0, 25e3, 2.02e7, 8e5], [1000.0, 30e3, 100.0, 2.02e7], [0.01, 0.02, 0.5, 1.5])
    np.testing.assert_allclose(d.excess_path_m, 0.0, atol=1e-6)
    np.testing.assert_allclose(d.bending_rad, 0.0, atol=1e-12)
    np.testing.assert_allclose(d.arrival_elevation_rad, d.geometric_arrival_rad, atol=1e-12)
    np.testing.assert_allclose(d.defocus_gain, 1.0, rtol=1e-6)
    assert not d.beyond_horizon.any()


@pytest.mark.parametrize(("elevation", "length", "start"), [(0.001, 100e3, 1500.0), (0.05, 150e3, 10.0), (-0.01, 200e3, 1500.0)])
def test_ray_against_numerical_eikonal_integration(elevation, length, start):
    """Hamiltonian ray equations in Cartesian coordinates, integrated by a general ODE solver."""
    prof = pf.itu_regional("low_latitude")

    def rhs(_s, w):
        x, y, px, py, _ = w
        r = np.hypot(x, y)
        i = np.clip(np.searchsorted(prof.height_m, r - R) - 1, 0, prof.height_m.size - 2)
        slope = 1e-6 * (prof.n_units[i + 1] - prof.n_units[i]) / (prof.height_m[i + 1] - prof.height_m[i])
        n = 1.0 + 1e-6 * prof.n_units[i] + slope * (r - R - prof.height_m[i])
        return [px / n, py / n, slope * x / r, slope * y / r, n]

    n0 = 1.0 + 1e-6 * prof.refractivity_at(start)
    x, y, px, py, optical = solve_ivp(rhs, (0.0, length), [0.0, R + start, n0 * np.cos(elevation), n0 * np.sin(elevation), 0.0], rtol=1e-10, atol=1e-6, max_step=500.0).y[:, -1]
    theta, height = np.arctan2(x, y), np.hypot(x, y) - R
    d = rays.trace_direct(prof, start, height, theta)
    assert d.departure_elevation_rad[0] == pytest.approx(elevation, abs=5e-7)
    assert d.optical_path_m[0] == pytest.approx(optical, abs=5e-3)
    arrival = np.arctan2(-(px * x + py * y), px * y - py * x)
    assert d.arrival_elevation_rad[0] == pytest.approx(arrival, abs=5e-7)
    (same,) = [r for r in rays.trace_multipath(prof, start, height, theta * R) if abs(r.departure_elevation_rad - elevation) < 1e-5]
    assert same.excess_path_m == pytest.approx(d.excess_path_m[0], abs=1e-3)
    assert same.defocus_gain == pytest.approx(d.defocus_gain[0], rel=5e-3)


def test_linear_gradient_reduces_to_effective_earth_radius():
    """With dN/dh = -39/km a ray is a straight line over an Earth of k = 4/3 radius (small angles)."""
    h = np.linspace(0.0, 8000.0, 801)
    prof = pf.AtmosphereProfile.from_refractivity(h, 312.0 - 39.0e-3 * h)
    k = rays.k_factor(-39.0)
    assert k == pytest.approx(4.0 / 3.0, rel=5e-3)
    theta, h1, h2 = 60e3 / R, 100.0, 1500.0
    d = rays.trace_direct(prof, h1, h2, theta)
    equivalent = rays.trace_direct(pf.AtmosphereProfile.from_refractivity([0.0, 1e5], [0.0, 0.0]), h1, h2, theta / k, radius_m=k * R)
    assert d.departure_elevation_rad[0] == pytest.approx(equivalent.departure_elevation_rad[0], abs=1.5e-5)
    assert d.bending_rad[0] == pytest.approx(theta * (1.0 - 1.0 / k), rel=2e-3)


def test_limb_bending_against_abel_integral():
    scale = 7000.0
    h = np.concatenate([np.arange(0.0, 2e4, 10.0), np.arange(2e4, 1.2e5, 100.0)])
    prof = pf.AtmosphereProfile.from_refractivity(h, 300.0 * np.exp(-h / scale))

    def abel(a):
        def index(r):
            return 1.0 + 300e-6 * np.exp(-(r - R) / scale)

        r0 = a
        for _ in range(60):
            r0 = a / index(r0)
        return quad(lambda t: 4.0 * a * t * (index(r0 + t * t) - 1.0) / scale / index(r0 + t * t) / np.sqrt(((r0 + t * t) * index(r0 + t * t)) ** 2 - a * a), 1e-6, 400.0, limit=400)[0]

    impact = R + np.array([5e3, 1e4, 2e4, 3e4])
    np.testing.assert_allclose(rays.bending_angle(prof, impact), [abel(a) for a in impact], rtol=2e-3)


def test_radio_occultation_excess_phase_and_perigee():
    """GPS to low orbit: bending of order 0.02 rad and about a kilometre of excess path near the surface; none above 60 km."""
    prof = pf.itu_regional("mid_latitude_summer")
    h_gps, h_leo = 2.02e7, 8e5
    straight = lambda tangent: np.arccos((R + tangent) / (R + h_gps)) + np.arccos((R + tangent) / (R + h_leo))
    d = rays.trace_direct(prof, h_gps, h_leo, straight(np.array([-40e3, 0.0, 60e3])))
    assert 0.008 < d.bending_rad[0] < 0.03
    assert 300.0 < d.excess_path_m[0] < 2500.0
    assert 0.0 < d.min_height_m[0] < 15e3  # the refracted ray clears an Earth that blocks the straight line
    assert d.defocus_gain[0] < 0.3
    assert d.excess_path_m[2] < 0.5
    # Fermat: d(optical path)/d(central angle) is the ray's impact parameter n * r * cos(elevation)
    th = straight(0.0)
    lo, hi = (rays.trace_direct(prof, h_gps, h_leo, th + e).optical_path_m[0] for e in (-1e-5, 1e-5))
    assert (hi - lo) / 2e-5 == pytest.approx((R + h_leo) * np.cos(d.arrival_elevation_rad[1]), rel=1e-6)


def test_ducted_rays_multiply_and_escape():
    prof = pf.surface_duct(trap_base_m=100.0, thickness_m=50.0, m_deficit=40.0)
    ducted = rays.trace_multipath(prof, 20.0, 60.0, 120e3, max_bounces=20)
    assert len(ducted) >= 3
    assert max(r.turning_points for r in ducted) >= 2
    assert rays.trace_multipath(pf.standard_atmosphere(), 20.0, 60.0, 120e3, max_bounces=20) == []
    assert rays.trace_direct(pf.standard_atmosphere(), 20.0, 60.0, 120e3 / R).beyond_horizon[0]
    # Trapping condition: a ray launched at the duct floor stays inside while its elevation is below sqrt(2e-6 * dM)
    limit = np.sqrt(2e-6 * (np.interp(20.0, prof.height_m, prof.m_units) - np.interp(150.0, prof.height_m, prof.m_units)))
    heights, _ = rays.ray_fan(prof, 20.0, np.array([0.97, 1.03]) * limit, np.arange(1e3, 100e3, 1e3), max_bounces=50)
    assert np.nanmax(heights[0]) < 151.0
    assert heights[1, -1] > 300.0


def test_direct_ray_inside_an_evaporation_duct_arches_over():
    prof = pf.evaporation_duct(duct_height_m=20.0)
    d = rays.trace_direct(prof, 5.0, 8.0, 5e3 / R)
    (m, *_) = rays.trace_multipath(prof, 5.0, 8.0, 5e3)
    assert not d.beyond_horizon[0]
    assert d.departure_elevation_rad[0] > d.geometric_departure_rad[0]
    assert m.excess_path_m == pytest.approx(d.excess_path_m[0], abs=1e-4)


def test_links_inside_a_trapping_layer():
    """Between 1200 and 1350 m M falls by 1/6 unit per metre, so rays curve down faster than the Earth: a link at constant height
    leaves upwards at half its length times that gradient. Distances no ray reaches must still give a sane, continuous delay.
    """
    prof = pf.elevated_duct(trap_base_m=1200.0, thickness_m=150.0, m_deficit=25.0)
    for height in (1250.0, 1255.0, 1300.0):  # on and off a profile level
        d = rays.trace_direct(prof, height, height, np.array([5e3, 20e3, 40e3]) / R)
        np.testing.assert_allclose(d.departure_elevation_rad, np.array([2.5e3, 10e3, 20e3]) * 1e-6 / 6.0, rtol=1e-3)
        np.testing.assert_allclose(d.arrival_elevation_rad, d.departure_elevation_rad, atol=1e-8)
        assert not d.beyond_horizon.any()
    ground = np.linspace(5e3, 60e3, 2000)
    for h1, h2 in ((1250.0, 1300.0), (1300.0, 1250.0), (1349.0, 1351.0), (1200.0, 1350.0), (1100.0, 1340.0), (1220.0, 1210.0)):
        d = rays.trace_direct(prof, h1, h2, ground / R)
        mean_n = d.excess_path_m / ground * 1e6
        assert np.all((mean_n > 230.0) & (mean_n < 300.0))  # N is 281 at 1200 m and 236 at 1350 m
        assert np.max(np.abs(np.diff(d.excess_path_m))) < 0.1
    seen = rays.trace_direct(prof, 1250.0, 1300.0, 30e3 / R)
    assert min(abs(seen.departure_elevation_rad[0] - r.departure_elevation_rad) for r in rays.trace_multipath(prof, 1250.0, 1300.0, 30e3)) < 1e-7


def test_defocusing_vanishes_towards_the_vertical():
    """A satellite passing within metres of the zenith keeps the free-space level (the correction there is below 1e-3)."""
    theta = np.concatenate([[0.0], np.geomspace(1e-10, 1e-3, 60)])
    np.testing.assert_allclose(rays.trace_direct(pf.standard_atmosphere(), 2.02e7, 100.0, theta).defocus_gain, 1.0, atol=2e-3)


def test_sources_in_deep_space():
    """The Moon, L2 and the Sun see the same air as a satellite at the same elevation."""
    prof, el = pf.itu_regional("mid_latitude_summer"), np.radians([1.0, 30.0, 90.0])
    delay = []
    for height in (4e7, 3.8e8, 1.5e9, 1.5e11):
        theta = np.maximum(np.arccos(R / (R + height) * np.cos(el)) - el, 0.0)
        d = rays.trace_direct(prof, height, 0.0, theta)
        assert not d.beyond_horizon.any()
        delay.append(d.excess_path_m)
    np.testing.assert_allclose(delay[1:], np.tile(delay[-2], (3, 1)), rtol=2e-3)
    np.testing.assert_allclose(delay[0], delay[-1], rtol=3e-3)
    with pytest.raises(ValueError, match="below"):
        rays.trace_direct(prof, 1e14, 0.0, 0.5)


def test_delay_is_continuous_through_the_horizon():
    prof = pf.standard_atmosphere()
    theta = np.linspace(40e3, 90e3, 400) / R
    d = rays.trace_direct(prof, 100.0, 50.0, theta)
    assert d.beyond_horizon.any()
    assert not d.beyond_horizon.all()
    assert np.max(np.abs(np.diff(d.excess_path_m, 2))) < 1e-3
    np.testing.assert_allclose(d.excess_path_m, 3.05e-4 * theta * R, rtol=0.06)  # N ~ 310 near the surface


def test_osculating_geometry_preserves_ellipsoidal_elevation_and_heights():
    origin = (35.0, -100.0, 300.0)
    rx = frames.lla_to_ecef(np.array(origin))
    az, el = np.radians([10.0, 130.0, 250.0]), np.radians([5.0, 30.0, 80.0])
    sat = frames.enu_to_ecef(2.3e7 * frames.unit_from_az_el(az, el), origin)
    g = rays.osculating_geometry(sat, np.tile(rx, (3, 1)))
    vacuum = pf.AtmosphereProfile.from_refractivity([0.0, 1e5], [0.0, 0.0])
    d = rays.trace_direct(vacuum, g.height_tx_m, g.height_rx_m, g.central_angle_rad, radius_m=g.radius_m)
    np.testing.assert_allclose(d.arrival_elevation_rad, el, atol=1e-9)
    np.testing.assert_allclose(g.height_rx_m, 300.0, atol=1e-6)
    far = frames.lla_to_ecef(np.array([[37.0, -98.5, 800.0]]))
    assert rays.osculating_geometry(far, rx[None]).height_tx_m[0] == pytest.approx(800.0, abs=20.0)
    with pytest.raises(ValueError, match="coincide"):
        rays.osculating_geometry(rx, rx)
