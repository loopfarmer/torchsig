"""Diffraction integral and silhouettes against exact solutions, brute-force quadrature and rasterised unions."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.spatial import ConvexHull
from scipy.special import fresnel, j0

from torchsig.world.occlusion import silhouettes as sil
from torchsig.world.occlusion.fresnel import fresnel_area_m2, kirchhoff_flags, polygon_segments, segment_area, shadow_field, silhouette_transform


def rectangle(x0, x1, y0, y1):
    return polygon_segments(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))[None]


def disk(radius, n, centre=(0.0, 0.0)):
    a = 2 * np.pi * np.arange(n) / n
    r = radius * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n))
    return polygon_segments(np.array(centre) + r * np.stack([np.cos(a), np.sin(a)], -1))[None]


def cumulative(x):
    """integral_0^x exp(-j*pi*u^2) du from tabulated Fresnel integrals."""
    s, c = fresnel(np.sqrt(2) * x)
    return (c - 1j * s) / np.sqrt(2)


def test_rectangle_matches_product_of_fresnel_integrals():
    """Exact separable solution from far field (1e-3 Fresnel radii) to deep shadow (1e3), inside and outside."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        size = 10.0 ** rng.uniform(-3, 3)
        cx, cy = rng.normal(0, size, 2) * rng.choice([0.0, 1e-6, 1.0, 3.0])
        wx, wy = np.abs(rng.normal(0, size, 2)) + 1e-3 * size
        exact = 1j * (cumulative(cx + wx) - cumulative(cx - wx)) * (cumulative(cy + wy) - cumulative(cy - wy))
        got = shadow_field(rectangle(cx - wx, cx + wx, cy - wy, cy + wy), 1.0)[0]
        assert abs(got - exact) < 1e-10 * max(1.0, size**2 * 1e-4) + 1e-9 * abs(exact)


@pytest.mark.parametrize("fresnel_number", [0.01, 0.5, 1.0, 7.3, 60.0])
def test_disk_on_axis_and_arago_spot(fresnel_number):
    """Exact paraxial result behind a disk is exp(-j*pi*N): unit amplitude at the centre of the shadow."""
    u = 1.0 - shadow_field(disk(np.sqrt(fresnel_number), 4000), 1.0)[0]
    assert abs(u) == pytest.approx(1.0, abs=2e-3)
    assert abs(u - np.exp(-1j * np.pi * fresnel_number)) < 2e-3


@pytest.mark.parametrize(("n_f", "rho"), [(3.0, 0.4), (3.0, 1.7), (3.0, 2.6), (0.05, 1.5)])
def test_disk_off_axis_matches_hankel_integral(n_f, rho):
    def ring(r, part):
        return part(np.exp(-1j * np.pi * r * r)) * j0(2 * np.pi * rho * r) * r

    re, im = (quad(ring, 0, np.sqrt(n_f), args=(part,), limit=400, epsabs=1e-12)[0] for part in (np.real, np.imag))
    exact = 2j * np.pi * np.exp(-1j * np.pi * rho**2) * (re + 1j * im)
    assert abs(shadow_field(disk(np.sqrt(n_f), 3000, (rho, 0.0)), 1.0)[0] - exact) < 1e-4


def test_knife_edge_matches_itu_p526():
    """P.526 J(v): 6.0 dB at grazing and the published fit 6.9 + 20 log(sqrt((v-0.1)^2+1) + v - 0.1) within 0.3 dB."""
    v = np.linspace(-0.7, 5.0, 40)
    big = 3e4
    edge = v / np.sqrt(2.0)  # v = h * sqrt(2/F); screen covers everything below h
    seg = np.concatenate([rectangle(-big, big, -2 * big, h) for h in edge])
    loss = -20 * np.log10(np.abs(1.0 - shadow_field(seg, 1.0)))
    np.testing.assert_allclose(loss, 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1), atol=0.3)
    grazing = 1.0 - shadow_field(rectangle(-big, big, -2 * big, 0.0), 1.0)[0]
    assert abs(grazing - 0.5) < 1e-4


def test_far_field_is_forward_scatter_rcs_with_lobe_width_lambda_over_d():
    lam, d, r1, r2 = 0.19, 6.0, 2.2e7, 2.0e5
    zone = float(fresnel_area_m2(lam, r1, r2))
    s = shadow_field(rectangle(-d / 2, d / 2, -d / 2, d / 2), zone)[0]
    # scattered / direct power from the bistatic radar equation with sigma = 4 pi A^2 / lambda^2
    ratio = 4 * np.pi * d**4 / lam**2 * (r1 + r2) ** 2 / (4 * np.pi * r1**2 * r2**2)
    assert abs(s) ** 2 == pytest.approx(ratio, rel=1e-4)
    assert np.angle(s) == pytest.approx(np.pi / 2, abs=2e-3)  # quadrature: a small far body rotates the phase, not the amplitude
    null = lam / d * r1 * r2 / (r1 + r2)  # receiver-side angle lambda/D
    at = lambda x: abs(shadow_field(rectangle(x - d / 2, x + d / 2, -d / 2, d / 2), zone)[0])
    assert at(null) < 1e-3 * abs(s)
    assert at(null / 2) == pytest.approx(2 / np.pi * abs(s), rel=1e-3)


def test_additivity_orientation_and_reciprocity():
    a, b = rectangle(0, 1, 0, 1), rectangle(1, 3, 0, 1)
    np.testing.assert_allclose(shadow_field(a, 0.7) + shadow_field(b, 0.7), shadow_field(rectangle(0, 3, 0, 1), 0.7), atol=1e-13)
    np.testing.assert_allclose(shadow_field(a[:, ::-1][..., [2, 3, 0, 1]], 0.7), -shadow_field(a, 0.7), atol=1e-14)
    assert fresnel_area_m2(0.2, 10.0, 90.0) == fresnel_area_m2(0.2, 90.0, 10.0) == pytest.approx(1.8)


def test_silhouette_transform_matches_brute_force():
    v = np.array([[0.0, 0.0], [3.0, 0.2], [2.5, 2.0], [1.0, 0.9], [-0.5, 1.5]])
    g = (np.arange(1500) + 0.5) / 1500
    x, y = np.meshgrid(-0.5 + 3.5 * g, 2.0 * g)
    inside = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(v, np.roll(v, -1, 0)):
        crossing = (y0 > y) != (y1 > y)
        inside ^= crossing & (x < x0 + (y - y0) * (x1 - x0) / np.where(y1 == y0, 1.0, y1 - y0))
    q = np.array([[0.0, 0.0], [1e-7, 0.0], [1.3, -0.4], [6.0, 5.0]])
    brute = [np.sum(np.exp(-1j * (qx * x[inside] + qy * y[inside]))) * 3.5 * 2.0 / 1500**2 for qx, qy in q]
    np.testing.assert_allclose(silhouette_transform(np.repeat(polygon_segments(v)[None], 4, 0), q), brute, atol=4e-3)


def test_validity_flags_and_input_checks():
    assert kirchhoff_flags(20.0, 0.0, 19.0, 0.19, 2e7, 1e4) == ()
    assert kirchhoff_flags(0.2, 0.0, 0.2, 0.19, 2e7, 1e4) == ("electrically_small",)
    assert "wide_angle" in kirchhoff_flags(20.0, 0.0, 19.0, 0.19, 2e7, 10.0)
    # neglected phase of a boundary point, from the exact path length: flagged when it passes half a radian
    for edge in (5.0, 9.0, 12.0, 20.0):
        error = 2 * 2 * np.pi / 0.0256 * abs(np.hypot(100.0, edge) - 100.0 - edge**2 / 200.0)
        assert kirchhoff_flags(3.0, edge - 1.0, edge, 0.0256, 100.0, 100.0) == (("quartic_phase",) if error > 0.5 else ())
    with pytest.raises(ValueError, match="positive"):
        fresnel_area_m2(0.2, 0.0, 5.0)
    with pytest.raises(ValueError, match="shape"):
        shadow_field(np.zeros((1, 3, 2)), 1.0)


# ---------------------------------------------------------------------------------------------------------- silhouettes
BODIES = [sil.sphere(1.0), sil.airliner(), sil.light_aircraft(), sil.quadrotor(), sil.bird(), sil.balloon(conducting_envelope=True), sil.helicopter(), sil.wind_turbine(), sil.building(20, 30, 5)]
CONCAVE = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [2.0, 1.0], [0.0, 3.0]])


@pytest.mark.parametrize("body", [*BODIES, sil.polygon_outline(CONCAVE)], ids=lambda b: b.name)
def test_union_outline_matches_raster(body):
    """Area and diffracted field of the analytic union against a pixel-by-pixel union built with scipy hulls."""
    screen = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3, 3)))[0][:, :2]
    t = np.array([0.0, 0.013, 0.4])
    seg = body.silhouette(t, screen, 1e-4 * body.extent_m)
    np.testing.assert_allclose(np.sum(seg[..., 2:] - seg[..., :2], axis=1), 0.0, atol=1e-9 * body.extent_m)
    n, r = 600, body.extent_m
    g = (np.arange(n) + 0.5) / n * 2 * r - r
    x, y = np.meshgrid(g, g)
    for i in range(3):
        covered = np.zeros(x.shape, bool)
        for part in body.parts:
            for o in part.outlines(t[i : i + 1], screen[i : i + 1], 1e-4 * r):
                eq = ConvexHull(o[0], qhull_options="QJ").equations
                covered |= np.all(eq[:, 0, None, None] * x + eq[:, 1, None, None] * y + eq[:, 2, None, None] <= 0, axis=0)
        cell = (2 * r / n) ** 2
        assert segment_area(seg[i]) == pytest.approx(covered.sum() * cell, abs=0.004 * r * r)
        zone, at = (r / 3) ** 2, np.array([0.1, 0.05]) * r
        shifted = np.where(np.all(seg[i, :, :2] == seg[i, :, 2:], -1, keepdims=True), 0.0, seg[i] - np.tile(at, 2))
        brute = 1j / zone * cell * np.sum(np.exp(-1j * np.pi * ((x[covered] - at[0]) ** 2 + (y[covered] - at[1]) ** 2) / zone))
        assert abs(shadow_field(shifted[None], zone)[0] - brute) < 0.03


def test_projected_areas_have_closed_forms():
    rng = np.random.default_rng(5)
    q = np.linalg.qr(rng.normal(size=(20, 3, 3)))[0]
    screen, view = q[:, :2], np.cross(q[:, 0], q[:, 1])
    abc = np.array([3.0, 1.0, 0.5])
    exact = np.pi * np.sqrt(np.sum((view * np.prod(abc) / abc) ** 2, -1))
    np.testing.assert_allclose(segment_area(sil.ellipsoid(*abc).silhouette(np.zeros(20), screen)), exact, rtol=1e-9)
    # box: |n_x| b c + ...; cylinder: 2 r L sin + pi r^2 |cos|
    np.testing.assert_allclose(segment_area(sil.box(2, 3, 4).silhouette(np.zeros(20), screen)), np.abs(view) @ [12.0, 8.0, 6.0], rtol=1e-9)
    cyl = 2 * 0.5 * 4 * np.sqrt(1 - view[:, 2] ** 2) + np.pi * 0.25 * np.abs(view[:, 2])
    np.testing.assert_allclose(segment_area(sil.cylinder(0.5, 4.0).silhouette(np.zeros(20), screen, 1e-6)), cyl, rtol=1e-4)


def test_lattice_transparency_and_duplicate_parts():
    front = np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    mast = sil.lattice_tower()
    solid = 0.5 * (4.0 + 1.2) * 40.0
    assert 0.05 < segment_area(mast.silhouette(np.zeros(1), front))[0] / solid < 0.4
    plate = sil.polygon_outline(CONCAVE)
    doubled = sil.Body("twice", plate.parts * 2)
    assert segment_area(doubled.silhouette(np.zeros(1), front))[0] == pytest.approx(8.0, rel=1e-12)
    battlement = np.array([[0, 0], [5, 0], [5, 2], [4, 2], [4, 1], [3, 1], [3, 2], [0, 2]], float)
    assert segment_area(sil.polygon_outline(battlement).silhouette(np.zeros(1), front))[0] == pytest.approx(9.0, rel=1e-12)
    with pytest.raises(ValueError, match="self-intersecting"):
        sil.polygon_outline(np.array([[0, 0], [1, 1], [1, 0], [0, 1.2]]))


def test_foliage_loss_and_canopy_opacity():
    """Weissberger: 1.33 * 1^0.284 * 100^0.588 = 19.94 dB; both branches meet near 14 m."""
    assert sil.foliage_loss_db(1e9, 100.0) == pytest.approx(19.945, abs=0.01)
    assert sil.foliage_loss_db(5e9, 14.0) == pytest.approx(float(sil.foliage_loss_db(5e9, 14.001)), rel=0.01)
    with pytest.raises(ValueError, match="0.23"):
        sil.foliage_loss_db(1e8, 10.0)
    side = np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]])
    (depth, everything), (_, trunk) = sil.tree().layers(np.zeros(1), side, 1e-3, lambda p: p[..., :2])
    assert depth[0] == pytest.approx(2 / 3 * 7.0, rel=1e-3)  # mean chord across the 7 m axis of an ellipsoid is 2/3 of it
    assert segment_area(trunk)[0] < 0.1 * segment_area(everything)[0]


@pytest.mark.parametrize("rate", [40.0, -40.0])
def test_rotor_sense_and_pitch(rate):
    """Right-hand rule about the axis, and the edge that moves first through the air is the raised one for either sense."""
    rotor = sil.Rotor((0.1, 0.2, 0.3), (0.0, 0.0, 1.0), 2, 1.0, 0.1, 0.2, rate, 0.01, pitch_deg=20.0)
    t = np.array([0.0123, 0.0123 + 1e-7])
    root, tip = rotor.lines(t)[0, 0]
    motion = rotor.lines(t)[0, 1, 1] - tip
    assert np.sign(np.cross(tip - root, motion)[2]) == np.sign(rate)
    corners = rotor.outlines(t, np.repeat(np.eye(3)[None], 2, 0), 1e-3)[0][0]
    offset = corners - np.array([0.1, 0.2, 0.0])
    leading = offset @ motion > 0
    assert leading.sum() == 2
    np.testing.assert_allclose(corners[leading, 2] - 0.3, 0.1 * np.sin(np.radians(20.0)), atol=1e-12)
    np.testing.assert_allclose(corners[~leading, 2] - 0.3, -0.1 * np.sin(np.radians(20.0)), atol=1e-12)


def test_blade_flash_level_against_physical_optics():
    """Broadside RCS of a cylinder with ka = 200 from the surface-current integral over its lit half."""
    rotor = sil.helicopter().movers[0]
    a, length, lam = rotor.edge_radius_m, rotor.radius_m - rotor.root_radius_m, 2 * np.pi * rotor.edge_radius_m / 200.0
    phi = np.linspace(-np.pi / 2, np.pi / 2, 200_001)
    current = np.trapezoid(a * np.cos(phi) * np.exp(4j * np.pi / lam * a * np.cos(phi)), phi) * length
    assert rotor.peak_rcs_m2(lam) == pytest.approx(4 * np.pi / lam**2 * abs(current) ** 2, rel=0.03)


def test_rotor_and_wing_kinematics():
    rotor = sil.helicopter().movers[0]
    t = np.linspace(0, 1 / rotor.rate_hz, 2001)
    tip = rotor.lines(t)[0, :, 1]
    speed = np.linalg.norm(np.diff(tip, axis=0), axis=-1) / np.diff(t)
    np.testing.assert_allclose(speed, rotor.max_speed_mps, rtol=1e-5)
    np.testing.assert_allclose(tip[0], tip[-1], atol=1e-9)
    wing = sil.bird().movers[0]
    t = np.linspace(0, 1, 4001)
    tip = wing.lines(t)[0, :, 1]
    assert np.max(np.linalg.norm(np.diff(tip, axis=0), axis=-1) / np.diff(t)) == pytest.approx(wing.max_speed_mps, rel=1e-3)
