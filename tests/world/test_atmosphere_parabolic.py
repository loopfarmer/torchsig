"""Parabolic equation against image theory, residue series, P.526, ray tracing, knife-edge theory and duct modes."""

import numpy as np
import pytest
from scipy.special import ai_zeros, airy, fresnel, hankel1e

from torchsig.world.atmosphere import parabolic as pe
from torchsig.world.atmosphere import profile as pf
from torchsig.world.atmosphere import rays

C = 299_792_458.0
VACUUM = pf.AtmosphereProfile.from_refractivity([0.0, 1e5], [0.0, 0.0])
FLAT = 1e9  # Earth radius [m] at which curvature is negligible over the test paths


def two_ray(ground, f, hs, x, z):
    """Direct plus reflected ray over a flat surface with the exact Fresnel coefficient (time factor exp(+jwt))."""
    d1, d2, th = np.hypot(x, z - hs), np.hypot(x, z + hs), np.arctan2(z + hs, x)
    if np.isinf(ground.conductivity_s_m):
        refl = -1.0 if ground.polarization == "horizontal" else 1.0
    else:
        eps = ground.relative_permittivity - 1j * ground.conductivity_s_m / (2.0 * np.pi * f * 8.8541878e-12)
        q = np.sqrt(eps - np.cos(th) ** 2)
        a = np.sin(th) if ground.polarization == "horizontal" else eps * np.sin(th)
        refl = (a - q) / (a + q)
    return 1.0 + refl * d1 / d2 * np.exp(-2j * np.pi * f / C * (d2 - d1))


@pytest.mark.parametrize(
    "ground",
    [pe.GroundSurface(), pe.GroundSurface(polarization="vertical"), pe.ground_permittivity("sea", "vertical"), pe.ground_permittivity("medium_ground", "vertical"), pe.ground_permittivity("dry_ground")],
)
def test_flat_earth_two_ray_interference(ground):
    """Complex field, including phase, over conducting and lossy ground."""
    f, hs, x = 1e9, 50.0, np.array([10e3, 20e3])
    r = pe.propagation_factor(VACUUM, f, hs, x, max_height_m=300.0, ground=ground, earth_radius_m=FLAT)
    z = np.linspace(1.0, 299.0, 200)
    for range_m in x:
        assert np.max(np.abs(r.at(range_m, z) - two_ray(ground, f, hs, range_m, z))) < 0.02


@pytest.mark.parametrize("kind", ["sea", "wet_ground", "medium_ground", "dry_ground"])
def test_two_ray_interference_through_the_brewster_angle(kind):
    """Vertical polarisation at steep angles. The surface wave of nearly lossless ground travels at the Brewster angle, here
    14.5 degrees for medium ground, and must not contaminate the field when the angular filter ends near it.
    """
    ground, f, z = pe.ground_permittivity(kind, "vertical"), 3e8, np.linspace(1.0, 299.0, 100)
    for limit_deg in (10.0, 13.0, 14.6, 20.0):
        r = pe.propagation_factor(VACUUM, f, 200.0, [4e3], max_height_m=300.0, ground=ground, earth_radius_m=1e8, max_angle_rad=np.radians(limit_deg))
        assert np.max(np.abs(r.at(4e3, z) - two_ray(ground, f, 200.0, 4e3, z))) < 0.025


def residue_loss_db(f, d, h1, h2, radius, terms=60):
    """Van der Pol-Bremmer residue series for a conducting sphere without atmosphere, horizontal polarisation."""
    k = 2.0 * np.pi * f / C
    scale = (radius / (2.0 * k * k)) ** (1.0 / 3.0)
    q = np.exp(2j * np.pi / 3.0)
    zeros, _, _, slope = ai_zeros(terms)
    lam = zeros / q
    beta = np.sqrt(k * k + lam / scale**2 + 0j)
    beta = np.where(beta.imag < 0.0, -beta, beta)
    g1, g2 = airy(q * (lam - h1 / scale))[0], airy(q * (lam - h2 / scale))[0]
    psi = np.sum(k / beta * g1 * g2 * q / (scale * slope**2) * np.exp(1j * (beta - k) * d[:, None]), axis=1)
    return -20.0 * np.log10(np.abs(psi) / np.abs(0.5 * k * hankel1e(0, k * d)))


def p526_loss_db(f, d, h1, h2, radius):
    """ITU-R P.526-15 section 3.1.1.2 (first residue term, beta = 1)."""
    lam = C / f
    x = (np.pi / (lam * radius**2)) ** (1.0 / 3.0) * d

    def gain(h):
        y = 2.0 * (np.pi**2 / (lam**2 * radius)) ** (1.0 / 3.0) * h
        return 17.6 * np.sqrt(y - 1.1) - 5.0 * np.log10(y - 1.1) - 8.0 if y > 2.0 else 20.0 * np.log10(y + 0.1 * y**3)

    return -(11.0 + 10.0 * np.log10(x) - 17.6 * x + gain(h1) + gain(h2))


@pytest.mark.parametrize(("f", "h1", "h2", "d"), [(300e6, 50.0, 100.0, [80e3, 120e3, 200e3]), (3e9, 30.0, 30.0, [60e3, 80e3]), (100e6, 100.0, 300.0, [150e3, 250e3])])
def test_diffraction_beyond_the_horizon(f, h1, h2, d):
    radius, d = 8495e3, np.array(d)  # 4/3 Earth
    r = pe.propagation_factor(VACUUM, f, h1, d, max_height_m=2.0 * max(h1, h2), earth_radius_m=radius)
    loss = -20.0 * np.log10(np.abs(r.at(d, h2)))
    np.testing.assert_allclose(loss, residue_loss_db(f, d, h1, h2, radius), atol=0.25)  # over a 90 dB range
    np.testing.assert_allclose(loss, p526_loss_db(f, d, h1, h2, radius), atol=1.0)


def test_standard_atmosphere_equals_four_thirds_earth():
    h = np.linspace(0.0, 1e5, 2001)
    linear = pf.AtmosphereProfile.from_refractivity(h, np.maximum(320.0 - 39.25e-3 * h, 0.0))
    d = np.array([60e3, 90e3])
    a = pe.propagation_factor(linear, 600e6, 40.0, d, max_height_m=200.0)
    b = pe.propagation_factor(VACUUM, 600e6, 40.0, d, max_height_m=200.0, earth_radius_m=rays.k_factor(-39.25) * pf.MEAN_EARTH_RADIUS_M)
    np.testing.assert_allclose(20 * np.log10(np.abs(a.at(d, 80.0))), 20 * np.log10(np.abs(b.at(d, 80.0))), atol=0.15)


def test_phase_and_amplitude_against_exact_rays_in_a_real_atmosphere():
    """Coherent sum of traced direct and reflected rays (delay, defocusing) reproduces the PE's complex field at 20 km."""
    prof, f, x = pf.standard_atmosphere(), 1e9, 20e3
    r = pe.propagation_factor(prof, f, 300.0, np.array([x]), max_height_m=800.0, max_angle_rad=np.radians(5.0))
    for z in (400.0, 500.0):
        paths = rays.trace_multipath(prof, 300.0, z, x, max_bounces=1, max_elevation_rad=np.radians(6.0))
        assert [p.surface_reflections for p in paths] == [0, 1]
        total = sum((-1) ** p.surface_reflections * np.sqrt(p.defocus_gain) * np.exp(-2j * np.pi * f / C * p.excess_path_m) for p in paths)
        assert abs(r.at(x, z) - total) < 0.04


@pytest.mark.parametrize("polarization", ["horizontal", "vertical"])
def test_reciprocity_with_one_end_high(polarization):
    """Seen from an aircraft, lobes near the ground are 0.6 m apart, close to the grid's Nyquist limit; the level must equal
    that of the reversed link and of two traced rays.
    """
    prof, f, x, sign = pf.itu_regional("mid_latitude_summer"), 3e9, 12.03e3, -1.0 if polarization == "horizontal" else 1.0
    kw = {"max_angle_rad": np.radians(7.0), "ground": pe.GroundSurface(polarization=polarization)}
    paths = rays.trace_multipath(prof, 50.0, 1000.0, x, max_bounces=1, max_elevation_rad=np.radians(8.0))
    traced = sum(sign**p.surface_reflections * np.sqrt(p.defocus_gain) * np.exp(-2j * np.pi * f / C * p.excess_path_m) for p in paths)
    up = pe.propagation_factor(prof, f, 50.0, [x], max_height_m=1020.0, **kw).at(x, 1000.0)
    down = pe.propagation_factor(prof, f, 1000.0, [x], max_height_m=100.0, **kw).at(x, 50.0)
    assert abs(up - traced) < 0.03
    assert abs(down - traced) < 0.03
    assert abs(down) == pytest.approx(abs(up), abs=2e-3)
    part = pe.propagation_factor(prof, f, 50.0, [x], max_height_m=1020.0, min_height_m=1000.0, **kw)
    assert part.height_m[0] == pytest.approx(1000.0, abs=1.0)  # only the requested heights are kept
    assert part.at(x, 1000.0) == pytest.approx(up, abs=1e-9)


def test_knife_edge_on_terrain():
    """Thin wall half-way over a conducting plane: four Fresnel-integral rays (source and receiver images)."""
    f, hs, d = 600e6, 150.0, 20e3
    k = 2.0 * np.pi * f / C

    def reference(hr, edge):
        total = 0.0
        for a in (1, -1):
            for b in (1, -1):
                v = (edge - 0.5 * (a * hs + b * hr)) * np.sqrt(4.0 / (C / f * d))
                s, c = fresnel(v)
                total += a * b * (0.5 + 0.5j) * ((0.5 - c) - 1j * (0.5 - s)) * np.exp(-1j * k * ((a * hs - b * hr) ** 2 - (hs - hr) ** 2) / (4.0 * d))
        return total

    for edge in (100.0, 200.0):
        x = np.array([0.0, d - 6.0, d - 5.0, d + 5.0, d + 6.0, 2.0 * d])
        r = pe.propagation_factor(VACUUM, f, hs, np.array([2.0 * d]), max_height_m=400.0, terrain_m=(x, np.array([0, 0, edge, edge, 0, 0])), earth_radius_m=FLAT, max_angle_rad=np.radians(4.0), step_m=10.0)
        for hr in (100.0, 200.0):
            assert abs(r.at(2.0 * d, hr) - reference(hr, edge)) < 0.03


def test_field_in_a_surface_duct_is_the_sum_of_its_trapped_modes():
    prof = pf.surface_duct(m_deficit=30.0, trap_base_m=100.0, thickness_m=50.0)
    (duct,) = pf.find_ducts(prof)
    f, d, z = 1e9, np.array([100e3, 150e3]), np.arange(20.0, 110.0, 5.0)
    modes = pe.duct_modes(prof, duct, f)
    assert len(modes) >= 5
    r = pe.propagation_factor(prof, f, 40.0, d, max_height_m=200.0)
    k = 2.0 * np.pi * f / C
    for x in d:
        psi = sum(np.interp(40.0, m.height_m, m.shape) * np.interp(z, m.height_m, m.shape) * np.exp(1j * k * (m.phase_index - 1.0) * x) / m.phase_index for m in modes)
        modal = np.abs(psi) / np.abs(0.5 * k * hankel1e(0, k * x)) * 0.5 * k * np.abs(hankel1e(0, k * x)) / np.sqrt(k / (2.0 * np.pi * x))
        assert np.sqrt(np.mean((np.abs(r.at(np.full(z.size, x), z)) - modal) ** 2)) < 0.12 * np.sqrt(np.mean(modal**2))
    # the duct beats free space at a range where the standard atmosphere is in deep shadow
    shadow = pe.propagation_factor(pf.itu_regional("mid_latitude_summer"), f, 40.0, d, max_height_m=200.0)
    assert 20.0 * np.log10(np.abs(r.at(150e3, 60.0) / shadow.at(150e3, 60.0))) > 50.0


def test_mode_group_delay_is_the_derivative_of_the_phase():
    prof = pf.surface_duct()
    (duct,) = pf.find_ducts(prof)
    f, df = 1e9, 1e5
    lo, mid, hi = (pe.duct_modes(prof, duct, v) for v in (f - df, f, f + df))
    for a, m, b in zip(lo, mid, hi):
        assert ((f + df) * b.phase_index - (f - df) * a.phase_index) / (2.0 * df) == pytest.approx(m.group_index, abs=1e-9)
        assert m.delay_s(100e3) * C == pytest.approx(m.group_index * 100e3, abs=1e-6)
        assert np.sum(m.shape**2) * (m.height_m[1] - m.height_m[0]) == pytest.approx(1.0)
    ray_like = [r.optical_path_m for r in rays.trace_multipath(prof, 50.0, 50.0, 100e3, max_bounces=20)]
    spread = max(m.group_index for m in mid) * 100e3 - min(m.group_index for m in mid) * 100e3
    assert 0.3 * np.ptp(ray_like) < spread < 5.0 * np.ptp(ray_like)


def test_lid_is_reflectionless_and_result_is_grid_independent():
    prof, f, d = pf.standard_atmosphere(), 500e6, np.array([50e3, 80e3])
    base = pe.propagation_factor(prof, f, 30.0, d, max_height_m=150.0)
    for change in ({"max_height_m": 2500.0}, {"max_angle_rad": np.radians(5.0)}, {"step_m": 70.0}):
        other = pe.propagation_factor(prof, f, 30.0, d, **{"max_height_m": 150.0, **change})
        np.testing.assert_allclose(20 * np.log10(np.abs(other.at(d, 50.0))), 20 * np.log10(np.abs(base.at(d, 50.0))), atol=0.15)


def test_absorbing_lid_stays_out_of_the_duct():
    """The answer near the surface must not depend on the requested height range, even if that is below the duct's top."""
    prof, f, x = pf.surface_duct(), 10e9, 120e3  # duct top 200 m
    low, high = (pe.propagation_factor(prof, f, 30.0, [x], max_height_m=h).at(x, 60.0) for h in (100.0, 600.0))
    back = pe.propagation_factor(prof, f, 60.0, [x], max_height_m=100.0).at(x, 30.0)
    assert abs(low) > 4.0
    assert low == pytest.approx(high, abs=0.02)
    assert back == pytest.approx(low, abs=0.02)


def test_range_dependent_duct_stops_guiding_where_it_ends():
    std, duct = pf.itu_regional("mid_latitude_summer"), pf.surface_duct()
    d = np.array([150e3])
    full = pe.propagation_factor(duct, 1e9, 50.0, d, max_height_m=150.0)
    half = pe.propagation_factor(pf.RangeDependentProfile((0.0, 60e3, 70e3), (duct, duct, std)), 1e9, 50.0, d, max_height_m=150.0)
    same = pe.propagation_factor(pf.RangeDependentProfile((0.0, 60e3), (duct, duct)), 1e9, 50.0, d, max_height_m=150.0)
    np.testing.assert_allclose(np.abs(same.factor), np.abs(full.factor), atol=1e-9)
    assert np.mean(np.abs(half.at(150e3, np.arange(30.0, 100.0))) ** 2) < 1e-2 * np.mean(np.abs(full.at(150e3, np.arange(30.0, 100.0))) ** 2)


def test_bad_inputs_raise():
    with pytest.raises(ValueError, match="local ground"):
        pe.propagation_factor(VACUUM, 1e9, 0.0, [1e4])
    with pytest.raises(ValueError, match="terrain"):
        pe.propagation_factor(VACUUM, 1e9, 10.0, [1e4], terrain_m=(np.array([0.0, 5e3]), np.zeros(2)))
    with pytest.raises(ValueError, match="polarization"):
        pe.GroundSurface(polarization="circular")
    r = pe.propagation_factor(VACUUM, 1e9, 10.0, [1e4, 2e4], max_height_m=100.0)
    with pytest.raises(ValueError, match="outside"):
        r.at(3e4, 10.0)
