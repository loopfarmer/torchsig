"""Antenna patterns, polarisation and attitude against closed-form electromagnetics and published values."""

import numpy as np
import pytest

from torchsig.world import antennas as ant
from torchsig.world.contracts import C_LIGHT_MPS, StaticTrajectory
from torchsig.world.frames import lla_to_ecef, unit

F = 3e9


def sphere(n=400, seed=0):
    return unit(np.random.default_rng(seed).normal(size=(n, 3)))


def port_coupling(tx, rx, r_tx, r_rx, k):
    """|e_rx(-k) . e_tx(k)|^2 for antennas with body->world rotations and propagation direction k."""
    k = np.atleast_2d(k)
    e_tx = tx.field(k @ r_tx, F) @ r_tx.T
    e_rx = rx.field(-k @ r_rx, F) @ r_rx.T
    return np.abs(np.sum(e_tx * e_rx, axis=-1)) ** 2


def rotation_about(axis, angle):
    """Rodrigues formula, independent of the yaw/pitch/roll code."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


ALL = [
    ant.Isotropic("V"),
    ant.Isotropic("LHCP"),
    ant.Dipole(),
    ant.Dipole(1.25),
    ant.CrossedDipole(),
    ant.PatchElement(xpd_db=15.0),
    ant.QuadrifilarHelix(),
    ant.ParabolicDish(1.2),
    ant.ParabolicDish(1.2, pattern="s465"),
    ant.AxialHelix(),
    ant.Yagi(),
    ant.sector_panel(polarization="+45"),
    ant.PhasedArray(ant.PatchElement(), ant.ArrayGeometry.upa(4, 4, 0.05), 20.0, 10.0),
    ant.Mounted(ant.PatchElement(), 30.0, -20.0, 45.0),
]


@pytest.mark.parametrize("a", ALL, ids=lambda a: type(a).__name__)
def test_fields_are_transverse_and_finite(a):
    d = np.vstack([sphere(), np.eye(3), -np.eye(3)])
    e = a.field(d, F)
    assert e.shape == d.shape
    assert np.all(np.isfinite(e))
    np.testing.assert_allclose(np.sum(e * d, axis=-1), 0.0, atol=1e-9 * np.abs(e).max())


@pytest.mark.parametrize(
    ("a", "tol"),
    [(ant.Dipole(), 1e-9), (ant.Dipole(1.25), 1e-9), (ant.CrossedDipole(), 1e-9), (ant.QuadrifilarHelix(), 1e-9), (ant.AxialHelix(), 1e-6), (ant.Yagi(), 2e-3), (ant.ParabolicDish(2.0, 1.0), 0.02)],
    ids=lambda v: type(v).__name__,
)
def test_lossless_antennas_conserve_energy(a, tol):
    """Radiated power over the sphere equals the input power (for the Yagi: impedance matrix versus far field)."""
    assert ant.mean_gain(a, F) == pytest.approx(1.0, abs=tol)


def test_published_gains():
    x, y = np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]])
    assert ant.gain_dbi(ant.Dipole().field(x, F))[0] == pytest.approx(2.15, abs=0.005)  # Balanis: D0 = 1.643
    assert ant.gain_dbi(ant.Dipole(0.01).field(x, F))[0] == pytest.approx(10 * np.log10(1.5), abs=0.001)  # Hertzian
    assert ant.gain_dbi(ant.Dipole(1.0).field(x, F))[0] == pytest.approx(3.82, abs=0.01)  # full-wave: 2.41
    assert ant.gain_dbi(ant.PatchElement().field(x, F))[0] == pytest.approx(8.0)
    edge = np.array([[np.cos(np.radians(32.5)), np.sin(np.radians(32.5)), 0]])
    assert ant.gain_dbi(ant.PatchElement().field(edge, F))[0] == pytest.approx(5.0, abs=1e-6)
    assert ant.gain_dbi(ant.QuadrifilarHelix(xpd_db=200.0).field(x, F))[0] == pytest.approx(4.771, abs=1e-3)  # cardioid: 3
    # Kraus: HPBW = 52 / (C sqrt(N S)) deg for a 10-turn, 13-degree helix
    s = np.tan(np.radians(13.0))
    th = np.radians(0.5 * 52.0 / np.sqrt(10 * s))
    drop = ant.gain_dbi(ant.AxialHelix().field(np.array([[1.0, 0, 0], [np.cos(th), 0, np.sin(th)]]), F))
    assert drop[0] - drop[1] == pytest.approx(3.0, abs=0.7)
    assert ant.gain_dbi(ant.Dipole().field(y, F))[0] == pytest.approx(2.15, abs=0.005)


def test_yagi_against_textbook_impedance_and_nbs_measurements():
    # Half-wave dipole: 73.1 + j42.5 ohm for a thin wire; mutual impedance at 0.5 wavelength spacing -12.5 - j29.9 (Balanis Fig. 8.21)
    z = ant.Yagi((0.5, 0.5), (0.0, 0.5), 1e-5).impedance_ohm
    assert z[0, 0] == pytest.approx(73.13 + 42.54j, abs=0.3)
    assert z[0, 1] == pytest.approx(-12.5 - 29.9j, abs=0.3)
    # NBS TN 688 Table 1, 0.8-wavelength design: 9.2 dB over a dipole measured; sinusoidal currents read up to 1 dB low
    g = ant.gain_dbi(ant.Yagi().field(np.array([[1.0, 0, 0], [-1.0, 0, 0]]), F))
    assert 8.1 < g[0] - 2.15 < 9.4
    assert g[0] - g[1] > 10.0


def test_dish_airy_nulls_sidelobe_and_s465_envelope():
    a = ant.ParabolicDish(3.0, 0.7)
    lam = C_LIGHT_MPS / 10e9
    at = lambda deg, dish=a: ant.gain_dbi(dish.field(np.stack([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0 * np.asarray(deg)], axis=-1), 10e9))
    peak = 10 * np.log10(0.7 * (np.pi * 3.0 / lam) ** 2)
    assert at(np.array([0.0]))[0] == pytest.approx(peak, abs=0.01)
    null = np.degrees(np.arcsin(1.2197 * lam / 3.0))
    assert at(np.array([null]))[0] < peak - 50
    ring = at(np.linspace(null, 1.9 * null, 400))
    assert ring.max() - peak == pytest.approx(-17.57, abs=0.05)
    env = ant.ParabolicDish(3.0, 0.7, pattern="s465", xpd_db=200)
    # ITU-R S.465-6: 32 - 25 log10(10) = 7 dBi, 32 - 25 log10(40) = -8.05 dBi, -10 dBi beyond 48 deg
    np.testing.assert_allclose(at(np.array([10.0, 40.0, 60.0, 180.0]), env), [7.0, -8.0515, -10.0, -10.0], atol=1e-3)
    assert at(np.array([0.0]), env)[0] == pytest.approx(peak, abs=0.01)


@pytest.mark.parametrize("seed", range(5))
def test_polarisation_mismatch_any_geometry(seed):
    """Random propagation direction and attitudes: results may not depend on frame choices."""
    rng = np.random.default_rng(seed)
    k = unit(rng.normal(size=3))
    r1, r2 = (rotation_about(rng.normal(size=3), rng.uniform(0, 2 * np.pi)) for _ in range(2))
    iso = ant.Isotropic
    assert port_coupling(iso("RHCP"), iso("RHCP"), r1, r2, k)[0] == pytest.approx(1.0)
    assert port_coupling(iso("LHCP"), iso("LHCP"), r1, r2, k)[0] == pytest.approx(1.0)
    assert port_coupling(iso("RHCP"), iso("LHCP"), r1, r2, k)[0] < 1e-25
    for lin in ("H", "V", "+45"):
        assert port_coupling(iso("RHCP"), iso(lin), r1, r2, k)[0] == pytest.approx(0.5)
    # linear to linear: Malus's law with the angle between the two real field vectors
    ev = iso("V").field((k @ r1)[None], F).real @ r1.T
    eh = iso("V").field((-k @ r2)[None], F).real @ r2.T
    cos2 = np.sum(ev * eh) ** 2
    assert port_coupling(iso("V"), iso("V"), r1, r2, k)[0] == pytest.approx(cos2)
    assert port_coupling(iso("V"), iso("H"), r1, r2, k)[0] == pytest.approx(1.0 - cos2)


def test_circular_sense_is_ieee():
    """Looking along propagation, the RHCP field vector turns clockwise in time (IEEE Std 145)."""
    k = np.array([[1.0, 0, 0]])
    e = ant.CrossedDipole().field(k, F)[0]
    now, later = e.real, (e * np.exp(0.1j)).real
    assert np.dot(np.cross(now, later), k[0]) > 0
    # a spiral antenna seen from behind is of the other hand
    j = ant.jones_from_field(-k, ant.CrossedDipole().field(-k, F))[0]
    assert abs(np.vdot(ant.polarization_jones("LHCP"), j)) == pytest.approx(np.linalg.norm(j))


def test_facing_antennas_and_body_rotation():
    toward, back = np.eye(3), np.diag([-1.0, -1.0, 1.0])  # receiver yawed by 180 degrees
    k = np.array([1.0, 0, 0])
    p = lambda pol, **kw: ant.PatchElement(peak_gain_dbi=0.0, polarization=pol, **kw)
    assert port_coupling(p("V"), p("V"), toward, back, k)[0] == pytest.approx(1.0)
    assert port_coupling(p("V"), p("H"), toward, back, k)[0] < 1e-25
    assert port_coupling(p("+45"), p("+45"), toward, back, k)[0] < 1e-25  # identical slants facing each other are crossed
    assert port_coupling(p("+45"), p("-45"), toward, back, k)[0] == pytest.approx(1.0)
    assert port_coupling(p("V", xpd_db=20.0), p("H"), toward, back, k)[0] == pytest.approx(0.01 / 1.01)
    for roll in (0.0, 30.0, 60.0, 90.0):  # rolling one end about the line of sight
        rolled = ant.Mounted(p("V"), roll_deg=roll)
        assert port_coupling(rolled, p("V"), toward, back, k)[0] == pytest.approx(np.cos(np.radians(roll)) ** 2, abs=1e-12)
        assert port_coupling(ant.Mounted(p("RHCP"), roll_deg=roll), p("RHCP"), toward, back, k)[0] == pytest.approx(1.0)


def test_reciprocity_of_exchanged_ends():
    a, b = ant.QuadrifilarHelix(), ant.Mounted(ant.Yagi(), 10.0, 5.0, 40.0)
    ra, rb = rotation_about([1, 2, 3], 0.7), rotation_about([-1, 0.5, 2], 2.0)
    k = unit(np.array([0.3, -0.8, 0.2]))
    np.testing.assert_allclose(port_coupling(a, b, ra, rb, k), port_coupling(b, a, rb, ra, -k), rtol=1e-12)


def test_spinning_circular_antenna_winds_phase():
    """Phase wind-up (Wu et al. 1993): one turn about the line of sight shifts an RHCP link by one cycle, without fading."""
    ang = np.linspace(0, 2 * np.pi, 50)
    k = np.array([[1.0, 0, 0]])
    e_tx = ant.Isotropic("RHCP").field(k, F)[0]
    patch = ant.PatchElement(0.0, polarization="RHCP")
    v = np.array([(patch.field(-k @ r, F) @ r.T)[0] @ e_tx for r in (rotation_about([1, 0, 0], a) @ np.diag([-1.0, -1.0, 1.0]) for a in ang)])
    np.testing.assert_allclose(np.abs(v), np.abs(v[0]), rtol=1e-12)
    assert abs(np.unwrap(np.angle(v))[-1] - np.angle(v[0])) == pytest.approx(2 * np.pi, abs=1e-9)


def test_circular_isotropic_phase_is_smooth_through_every_principal_axis():
    """A pass through zenith, nadir or along the nose must not make the carrier phase swing round."""
    rhcp, a = ant.Isotropic("RHCP"), np.linspace(-0.1, 0.1, 401)
    for axis in np.vstack([np.eye(3), -np.eye(3)]):
        side = np.roll(axis, 1)
        for miss in (0.0, 1e-4):
            d = unit(np.cos(a)[:, None] * axis + np.sin(a)[:, None] * side + miss * np.cross(axis, side))
            e = rhcp.field(d, F)
            assert np.abs(np.angle(np.sum(e[1:] * np.conj(e[:-1]), axis=-1))).max() < 2e-3


def test_phased_array_factor_steering_and_squint():
    n, d = 16, 0.5 * C_LIGHT_MPS / F
    arr = ant.PhasedArray(ant.Isotropic("V"), ant.ArrayGeometry.ula(n, d), steer_az_deg=30.0, design_freq_hz=F)
    az = np.radians(np.linspace(-80, 80, 3201))
    look = np.stack([np.cos(az), -np.sin(az), 0 * az], axis=-1)
    g = np.sum(np.abs(arr.field(look, F)) ** 2, axis=-1)
    x = 0.5 * np.pi * (np.sin(az) - 0.5)  # Dirichlet kernel of an ideal half-wave ULA
    ref = np.divide(np.sin(n * x), np.sin(x), out=np.full_like(x, n), where=np.abs(np.sin(x)) > 1e-9) ** 2 / n
    np.testing.assert_allclose(g, ref, atol=1e-6)
    peak = np.degrees(az[np.argmax(np.sum(np.abs(arr.field(look, 1.1 * F)) ** 2, axis=-1))])
    assert peak == pytest.approx(np.degrees(np.arcsin(0.5 / 1.1)), abs=0.1)
    up = ant.PhasedArray(ant.Isotropic("V"), ant.ArrayGeometry.upa(8, 8, d), 0.0, 25.0)
    c = np.cos(np.radians(25.0)), np.sin(np.radians(25.0))
    assert np.sum(np.abs(up.field(np.array([[c[0], 0, c[1]]]), F)) ** 2) == pytest.approx(64.0)


def test_element_delays_match_distance_differences():
    geo = ant.ArrayGeometry(np.random.default_rng(3).normal(0, 2.0, (7, 3)))
    u = sphere(20, 5)
    for r in (15.0, 3e3):
        exact = (np.linalg.norm(u[:, None] * r - geo.positions_m, axis=-1) - r) / C_LIGHT_MPS
        np.testing.assert_allclose(geo.element_delays(u, r), exact, atol=1e-20 + 4e-16 * r / C_LIGHT_MPS * 10)
    np.testing.assert_allclose(geo.element_delays(u), geo.element_delays(u, 1e12), atol=1e-19)
    lead = ant.ArrayGeometry.ula(2, 1.0).element_delays(np.array([[0.0, 1.0, 0.0]]))[0]  # from the left: element 1 is hit first
    np.testing.assert_allclose(lead, np.array([0.5, -0.5]) / C_LIGHT_MPS)
    ring = ant.ArrayGeometry.uca(4, 1.0).positions_m
    np.testing.assert_allclose(ring, [[1, 0, 0], [0, -1, 0], [-1, 0, 0], [0, 1, 0]], atol=1e-15)


def test_tabulated_reproduces_analytic_pattern():
    az, el = np.arange(-180.0, 180.0, 2.0), np.arange(-90.0, 90.1, 2.0)
    aa, ee = np.meshgrid(np.radians(az), np.radians(el))
    d = np.stack([np.cos(ee) * np.cos(aa), -np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1)
    d[[0, -1]] = np.where(np.abs(d[[0, -1]]) < 1e-9, 0, d[[0, -1]])
    src = ant.Mounted(ant.PatchElement(), 25.0, 10.0)
    table = ant.TabulatedAntenna(az, el, ant.jones_from_field(d.reshape(-1, 3), src.field(d.reshape(-1, 3), F)).reshape(*aa.shape, 2))
    q = sphere(500, 9)
    aim = np.array([np.cos(np.radians(10)) * np.cos(np.radians(25)), -np.cos(np.radians(10)) * np.sin(np.radians(25)), np.sin(np.radians(10))])
    q = q[(np.abs(q[:, 2]) < 0.95) & (q @ aim > -0.98)]  # the source polarisation is singular straight behind it
    np.testing.assert_allclose(table.field(q, F), src.field(q, F), atol=0.03 * 2.5)
    omni = ant.TabulatedAntenna.from_gain(az, el, np.full(aa.shape, 3.0), "H")
    np.testing.assert_allclose(ant.gain_dbi(omni.field(q, F)), 3.0, atol=1e-9)
    with pytest.raises(ValueError, match="full circle"):
        ant.TabulatedAntenna.from_gain(np.arange(0, 90, 5.0), el, np.zeros((el.size, 18)))


def test_body_rotation_matches_elementary_rotations():
    np.testing.assert_allclose(ant.body_rotation(0.0), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]), atol=1e-15)
    y, p, r = 37.0, -12.0, 55.0
    level = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    yawed = rotation_about([0, 0, 1], -np.radians(y)) @ level
    pitched = rotation_about(yawed[:, 1], -np.radians(p)) @ yawed
    np.testing.assert_allclose(ant.body_rotation(y, p, r), rotation_about(pitched[:, 0], np.radians(r)) @ pitched, atol=1e-14)
    az, el = ant.body_az_el(np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]))  # right wing is body azimuth 90 deg
    np.testing.assert_allclose([az[0], el[1]], [np.pi / 2, np.pi / 2])


def test_attitudes_point_where_expected():
    site = lla_to_ecef(np.array([35.0, -100.0, 300.0]))[None]
    target = lla_to_ecef(np.array([10.0, -80.0, 2e7]))
    t = np.array([0.0])
    zenith = ant.FixedAttitude(pitch_deg=90.0).rotation(t, site, 0 * site)[0, :, 0]
    lat, lon = np.radians(35.0), np.radians(-100.0)
    np.testing.assert_allclose(zenith, [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], atol=1e-9)
    track = ant.TrackingAttitude(StaticTrajectory(tuple(target))).rotation(t, site, 0 * site)[0]
    np.testing.assert_allclose(track[:, 0], unit(target - site[0]), atol=1e-12)
    np.testing.assert_allclose(track.T @ track, np.eye(3), atol=1e-12)
    vel = np.array([[10.0, -40.0, 25.0]])
    np.testing.assert_allclose(ant.VelocityAttitude().rotation(t, site, vel)[0, :, 0], unit(vel)[0], atol=1e-12)
    spin = ant.SwingAttitude(yaw_deg=90.0, spin_rate_hz=0.25).rotation(np.array([0.0, 1.0]), np.tile(site, (2, 1)), np.zeros((2, 3)))
    np.testing.assert_allclose(spin[1, :, 0], -spin[0, :, 1], atol=1e-9)  # a quarter turn clockwise: nose where the right side was


def test_invalid_inputs_raise():
    for bad in (lambda: ant.Isotropic("circular").field(np.eye(3), F), lambda: ant.ParabolicDish(-1.0), lambda: ant.ParabolicDish(0.01).field(np.eye(3), 1e9), lambda: ant.Dipole(3.0), lambda: ant.ArrayGeometry(np.zeros(3))):
        with pytest.raises(ValueError):
            bad()
