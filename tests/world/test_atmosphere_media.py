"""Troposphere, ionosphere and absorption against published values, closed forms and independent numerics."""

from datetime import datetime, timezone

import numpy as np
import pytest
from scipy.special import j0

from torchsig.world import frames
from torchsig.world.atmosphere import absorption as ab
from torchsig.world.atmosphere import ionosphere as io
from torchsig.world.atmosphere import profile as pf
from torchsig.world.atmosphere import rays
from torchsig.world.atmosphere import troposphere as tr
from torchsig.world.epoch import SimEpoch

C = 299_792_458.0
ORIGIN = (35.0, -100.0, 300.0)
LOG_X = np.linspace(-30.0, 7.0, 400_001)
EPOCH = SimEpoch.from_utc(datetime(2026, 6, 21, 20, 30, tzinfo=timezone.utc))


def sky_points(el_deg, az_deg=130.0, dist=2.3e7):
    el = np.radians(np.atleast_1d(np.asarray(el_deg, dtype=float)))
    rx = np.tile(frames.lla_to_ecef(np.array(ORIGIN)), (el.size, 1))
    return frames.enu_to_ecef(dist * frames.unit_from_az_el(np.full(el.size, np.radians(az_deg)), el), ORIGIN), rx


# --------------------------------------------------------------------------------------------------------- troposphere


def test_zenith_delays_against_saastamoinen():
    for prof in (pf.standard_atmosphere(), pf.itu_regional("low_latitude"), pf.itu_regional("mid_latitude_winter"), pf.desert_profile()):
        hydro, wet = tr.zenith_delays(prof)
        dry_ref, wet_ref = tr.saastamoinen(prof.pressure_hpa[0], prof.temperature_k[0], prof.vapour_hpa[0], 45.0, 0.0)
        assert hydro == pytest.approx(dry_ref, abs=0.006)
        assert wet == pytest.approx(wet_ref, rel=0.35)  # Saastamoinen assumes a mean humidity lapse rate
    # humidity: a dry-air column gives no wet delay, a tropical one tens of centimetres
    assert abs(tr.zenith_delays(pf.standard_atmosphere(vapour_density_g_m3=0.0))[1]) < 1e-6
    assert 0.20 < tr.zenith_delays(pf.itu_regional("low_latitude"))[1] < 0.40


def test_zenith_wet_delay_follows_precipitable_water():
    """Bevis et al. (1992): PWV = kappa * ZWD with kappa close to 0.15."""
    for prof in (pf.standard_atmosphere(), pf.itu_regional("low_latitude"), pf.itu_regional("high_latitude_summer")):
        assert prof.precipitable_water_mm() / (1e3 * tr.zenith_delays(prof)[1]) == pytest.approx(0.155, abs=0.012)


def test_balloon_sees_only_the_residual_atmosphere():
    prof = pf.standard_atmosphere()
    ground, _ = tr.zenith_delays(prof)
    hydro, wet = tr.zenith_delays(prof, 25e3)
    # hydrostatic balance: the residual delay is the pressure ratio
    assert hydro / ground == pytest.approx(np.interp(25e3, prof.height_m, prof.pressure_hpa) / prof.pressure_hpa[0], rel=0.01)
    assert wet < 1e-4
    traced = rays.trace_direct(prof, 2.02e7, np.array([25e3, 0.0]), 0.0).excess_path_m
    np.testing.assert_allclose(traced, [hydro + wet, sum(tr.zenith_delays(prof))], rtol=1e-3)
    assert tr.zenith_delays(prof, 2e5) == (0.0, 0.0)


def test_niell_mapping_against_ray_tracing():
    """Niell fitted radiosonde ray traces; ours through the mid-latitude columns must agree to a few parts in a thousand."""
    el = np.radians([5.0, 7.0, 10.0, 15.0, 30.0, 60.0, 90.0])
    r = pf.MEAN_EARTH_RADIUS_M
    for region, day in (("mid_latitude_summer", 211.0), ("mid_latitude_winter", 28.0)):
        prof = pf.itu_regional(region)
        theta = np.arccos(r / (r + 2.02e7) * np.cos(el)) - el
        mapped = tr.niell_delay(prof, el, 45.0, 0.0, day)
        np.testing.assert_allclose(rays.trace_direct(prof, 2.02e7, 0.0, theta).excess_path_m, mapped, rtol=6e-3)
    m_h, m_w = tr.niell_mapping(np.radians(5.0), 45.0, 0.0, 28.0)
    assert (m_h, m_w) == (pytest.approx(10.15, abs=0.05), pytest.approx(10.75, abs=0.05))
    with pytest.raises(ValueError, match="balloon"):
        tr.niell_mapping(1.0, 45.0, 25e3, 1.0)
    with pytest.raises(ValueError, match="3 to 90"):
        tr.niell_mapping(np.radians(2.0), 45.0, 0.0, 1.0)


def test_niell_season_and_height_terms_against_ray_tracing():
    """Hydrostatic mapping at 5 degrees: larger in winter (thinner air) than in summer, and larger from a mountain."""
    r, el = pf.MEAN_EARTH_RADIUS_M, np.radians(5.0)

    def traced(region, height):
        wet = pf.itu_regional(region)
        dry = pf.AtmosphereProfile(wet.height_m, wet.pressure_hpa, wet.temperature_k, 0.0 * wet.vapour_hpa)
        theta = np.arccos((r + height) / (r + 2.02e7) * np.cos(el)) - el
        return rays.trace_direct(dry, 2.02e7, height, theta).excess_path_m[0] / tr.zenith_delays(dry, height)[0]

    summer, winter, high = traced("mid_latitude_summer", 0.0), traced("mid_latitude_winter", 0.0), traced("mid_latitude_winter", 3000.0)
    niell = [tr.niell_mapping(el, lat, h, day)[0] for lat, h, day in ((45.0, 0.0, 211.0), (45.0, 0.0, 28.0), (45.0, 3000.0, 28.0), (-45.0, 0.0, 28.0))]
    assert winter - summer > 0.03
    assert niell[1] - niell[0] == pytest.approx(winter - summer, rel=0.6)  # Niell's climatology against two model columns
    assert niell[2] - niell[1] == pytest.approx(high - winter, rel=0.4)
    assert niell[3] == pytest.approx(niell[0], abs=1e-4)  # January is summer in the south


def test_turbulence_structure_function_is_tatarskii():
    """Monte-Carlo spatial structure function against 2.914 Cn2dh rho^(5/3), itself checked by integrating the spectrum."""
    strength = 1e-12
    psd_integral = 8.0 * np.pi**2 * 0.033 * np.trapezoid(np.exp(-5.0 / 3.0 * LOG_X) * np.where(LOG_X < -6.0, 0.25 * np.exp(2.0 * LOG_X), 1.0 - j0(np.exp(LOG_X))), LOG_X)
    assert tr.tropospheric_screen(strength).strength / strength == pytest.approx(psd_integral, rel=0.01)
    assert psd_integral == pytest.approx(2.914, rel=0.01)
    lags = np.array([0.0, 10.0, 30.0, 100.0])
    east = frames.enu_to_ecef(np.column_stack([lags, 0 * lags, 0 * lags]), ORIGIN)
    north = frames.enu_to_ecef(np.column_stack([0 * lags, lags, 0 * lags]), ORIGIN)
    d = np.zeros((2, 3))
    n = 600
    for seed in range(n):
        s = tr.tropospheric_screen(strength, seed=seed, outer_scale_m=20e3)
        for i, line in enumerate((east, north)):
            v = s.sample(line, np.zeros(4))[0]
            d[i] += (v[1:] - v[0]) ** 2 / n
    # finite outer scale L0 = 2 pi / kappa0: D falls short by 1.485 (rho / L0)^(1/3) (Lutomirski and Yura 1971)
    expected = 2.914 * strength * lags[1:] ** (5.0 / 3.0) * (1.0 - 1.485 * (lags[1:] / 20e3) ** (1.0 / 3.0))
    np.testing.assert_allclose(d / expected, 1.0, atol=0.17)  # 6 % standard error


def test_frozen_flow_moves_the_pattern_with_the_wind():
    s = tr.tropospheric_screen(1e-12, wind_enu_mps=(0.0, 20.0, 0.0), seed=4)
    points = frames.enu_to_ecef(np.array([[0.0, 0.0, 0.0], [0.0, 100.0, 0.0]]), ORIGIN)
    t = np.arange(0.0, 60.0, 0.5)
    here, there = (s.sample(np.tile(p, (t.size, 1)), t)[0] for p in points)
    np.testing.assert_allclose(there[10:], here[:-10], atol=1e-3 * np.std(here))  # 100 m north sees it 5 s later
    np.testing.assert_array_equal(s.sample(points, t[:2])[0], tr.tropospheric_screen(1e-12, wind_enu_mps=(0.0, 20.0, 0.0), seed=4).sample(points, t[:2])[0])


def test_screen_refuses_times_at_which_its_drift_would_distort_it():
    points = frames.enu_to_ecef(np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]]), ORIGIN)
    late, day = 12_000.0, 86_400.0  # 100 m/s for a day is 1.4 Earth radii: unchecked, 200 m structure grows by 70 %
    spread = np.array([[np.ptp(io.ionospheric_screen(0.3, 1.5e9, seed=n).sample(points, np.full(2, t))[0]) for t in (0.0, late)] for n in range(400)])
    early, end = np.sqrt(np.mean(spread**2, axis=0))
    assert end == pytest.approx(early, rel=0.15)  # 5 % standard error
    with pytest.raises(ValueError, match="epoch closer"):
        io.ionospheric_screen(0.3, 1.5e9).sample(points, np.full(2, day))


def test_weak_scintillation_against_rytov_and_a_diffraction_calculation():
    """Log-amplitude variance: Tatarskii's 0.563 k^(7/6) Cn2dh z^(5/6), the sampled field, and Fresnel propagation of the same screen."""
    f, z, cn2 = 10e9, 2000.0, 2e-10
    k = 2.0 * np.pi * f / C
    s = tr.tropospheric_screen(cn2, seed=1, outer_scale_m=5000.0)
    var = float(s.log_amplitude_variance(f, z))
    assert var == pytest.approx(0.563 * k ** (7.0 / 6.0) * cn2 * z ** (5.0 / 6.0), rel=2e-3)
    points = frames.enu_to_ecef(np.random.default_rng(0).uniform(-4e5, 4e5, (3000, 3)) * [1.0, 1.0, 0.0], ORIGIN)
    los = frames.unit(points)
    chi = np.concatenate([tr.tropospheric_screen(cn2, seed=n, outer_scale_m=5000.0).sample(points, np.zeros(3000), line_of_sight=los, fresnel_distance_m=z, carrier_hz=f)[1] for n in range(6)])
    assert np.var(chi) == pytest.approx(var, rel=0.12)
    # one plane wave: exact Fresnel propagation of exp(-j phi) gives log-amplitude phi0 sin(kappa^2 z / 2k) cos(kappa x) to first order
    kappa, phi0 = np.sqrt(k / z), 1e-3
    x = np.arange(4096) * (2.0 * np.pi / kappa) / 256
    spectrum = np.fft.fft(np.exp(-1j * phi0 * np.cos(kappa * x)))
    q = 2.0 * np.pi * np.fft.fftfreq(x.size, x[1])
    field = np.fft.ifft(spectrum * np.exp(1j * q**2 * z / (2.0 * k)))
    np.testing.assert_allclose(np.log(np.abs(field)), phi0 * np.sin(kappa**2 * z / (2.0 * k)) * np.cos(kappa * x), atol=2e-6)


def test_one_screen_wave_against_fresnel_propagation():
    """Both outputs of a screen with a single wave, delay and log-amplitude, equal numerical diffraction of that phase screen."""
    f, wavelength, origin = 1.5e9, 300.0, frames.lla_to_ecef(np.array(ORIGIN))
    k = 2.0 * np.pi * f / C
    s = tr.FrozenScreen(1e-13, wavelength * 1.02, (0.0, 0.0, 0.0), 3, inner_scale_m=wavelength, modes=1)
    kvec = s._waves[0][0]
    kappa = np.linalg.norm(kvec)
    across, z = kvec / kappa, 0.7 * k / kappa**2 * 2.0
    x = np.arange(256) * 2.0 * np.pi / kappa / 256
    points, los = origin + x[:, None] * across, np.tile(frames.unit(np.cross(across, [0.0, 0.0, 1.0])), (256, 1))
    at_screen, _ = s.sample(points, np.zeros(256))
    q = 2.0 * np.pi * np.fft.fftfreq(256, x[1])
    field = np.fft.ifft(np.fft.fft(np.exp(-1j * k * at_screen)) * np.exp(1j * q**2 * z / (2.0 * k)))
    delay, chi = s.sample(points, np.zeros(256), line_of_sight=los, fresnel_distance_m=z, carrier_hz=f)
    assert k * np.ptp(at_screen) < 0.05  # weak
    np.testing.assert_allclose(-np.angle(field), k * delay, atol=0.02 * k * np.ptp(at_screen))
    np.testing.assert_allclose(np.log(np.abs(field)), chi, atol=0.02 * k * np.ptp(at_screen))


def test_p618_scintillation_limits():
    # Point antenna at zenith: averaging factor 1.96 (the x -> 0 limit of eq. for g(x)), sigma_ref = 3.6e-3 + 1e-4 Nwet
    assert tr.p618_scintillation_sigma_db(10e9, np.pi / 2, 50.0) == pytest.approx((3.6e-3 + 5e-3) * 10 ** (7 / 12) * np.sqrt(3.86 * np.sin(11 * np.pi / 12)), rel=1e-9)
    sigma = tr.p618_scintillation_sigma_db(20e9, np.radians([5.0, 30.0]), 50.0, 3.0)
    assert sigma[0] > 3.0 * sigma[1]
    with pytest.raises(ValueError, match="4 to 55"):
        tr.p618_scintillation_sigma_db(1e9, 1.0, 50.0)


# ---------------------------------------------------------------------------------------------------------- ionosphere


def test_klobuchar_published_example():
    """Coefficients and geometry of the example distributed with common Klobuchar implementations: 23.784 m at L1."""
    alpha, beta = [0.3820e-7, 0.1490e-7, -0.1790e-6, 0.0], [0.1430e6, 0.0, -0.3280e6, 0.1130e6]
    d = io.klobuchar_delay(alpha, beta, 40.0, 260.0, np.radians(210.0), np.radians(20.0), 593100.0)
    assert d * C == pytest.approx(23.784, abs=5e-4)
    night = io.klobuchar_delay([0.0] * 4, beta, 40.0, 260.0, 0.0, np.pi / 2, 0.0)
    assert night == pytest.approx(5e-9, rel=1e-2)  # 5 ns floor at zenith


def test_group_delay_and_phase_advance():
    group, phase = io.group_and_phase_delay(io.TECU, 1575.42e6)
    assert group * C == pytest.approx(0.1624, abs=2e-4)  # 16.24 cm per TECU at L1
    assert phase == -group
    # the pair must follow from one dispersive phase: group delay = -d(phi)/d(omega) with phi = -2 pi f * phase_delay
    f, df = 1.2e9, 1e5
    phi = [-2.0 * np.pi * (f + s * df) * io.group_and_phase_delay(50 * io.TECU, f + s * df)[1] for s in (-1, 1)]
    assert -(phi[1] - phi[0]) / (4.0 * np.pi * df) == pytest.approx(io.group_and_phase_delay(50 * io.TECU, f)[0], rel=1e-6)


def test_dispersion_phase_is_the_remainder_of_the_exact_response():
    f0, tec = 1191.795e6, 80 * io.TECU  # Galileo E5 centre
    nu = np.linspace(-25.6e6, 25.6e6, 11)
    exact = 2.0 * np.pi * 40.308193 * tec / C / (f0 + nu)
    group, phase = io.group_and_phase_delay(tec, f0)
    linear = -2.0 * np.pi * (f0 * phase + nu * group)
    np.testing.assert_allclose(io.dispersion_phase(nu, f0, tec), exact - linear, atol=1e-3 * np.max(np.abs(exact - linear)) + 1e-6)
    # E5a and E5b (15.345 MHz either side) arrive at different times by the derivative of the residual phase
    split = np.diff(io.group_and_phase_delay(tec, np.array(f0 - 15.345e6))[0] - io.group_and_phase_delay(tec, np.array([f0 + 15.345e6]))[0] * np.ones(1), prepend=0.0)
    slope = np.gradient(io.dispersion_phase(np.array([-15.346e6, -15.345e6, -15.344e6]), f0, tec), 1e3)[1] - np.gradient(io.dispersion_phase(np.array([15.344e6, 15.345e6, 15.346e6]), f0, tec), 1e3)[1]
    assert -slope / (2.0 * np.pi) == pytest.approx(split[0], rel=1e-4)


def test_chapman_tec_closed_form_and_numeric_path():
    model = io.ChapmanIonosphere()
    h = np.linspace(60e3, 5000e3, 200_001)
    sky, rx = sky_points(90.0, dist=2.02e7)
    t = np.zeros(1)
    vertical = model.vertical_tec(rx, t, EPOCH)
    peak = model.peak_density(rx, t, EPOCH)
    assert np.trapezoid(io.chapman_layer(h, peak[0], 330e3, 45e3, 110e3), h) == pytest.approx(vertical[0], rel=1e-6)
    np.testing.assert_allclose(model.path_integrals(sky, rx, t, EPOCH)[0], vertical, rtol=2e-3)  # horizontal gradients over a vertical ray vanish
    slant_sky, slant_rx = sky_points([20.0, 40.0, 70.0])
    slant = model.path_integrals(slant_sky, slant_rx, np.zeros(3), EPOCH)[0]
    s = np.linspace(0.0, 1.0, 100_001)
    p = slant_rx[1] + s[:, None] * (slant_sky[1] - slant_rx[1])
    density = io.chapman_layer(frames.ecef_to_lla(p)[:, 2], model.peak_density(p, np.zeros(1), EPOCH), 330e3, 45e3, 110e3)
    assert np.trapezoid(density, s) * 2.3e7 == pytest.approx(slant[1], rel=1e-4)
    pierce = model.vertical_tec(io.pierce_point(slant_sky, slant_rx), np.zeros(3), EPOCH)
    np.testing.assert_allclose(slant / pierce, io.thin_shell_mapping(np.radians([20.0, 40.0, 70.0]), shell_height_m=400e3), rtol=0.08)


def test_tec_geometry_and_diurnal_cycle():
    model = io.ChapmanIonosphere()
    sky, ground = sky_points(60.0)
    balloon = ground + 25e3 * frames.unit(ground)
    t = np.zeros(1)
    full, up = (model.path_integrals(sky, r, t, EPOCH)[0][0] for r in (ground, balloon))
    assert up == pytest.approx(full, rel=0.01)  # all of the ionosphere is above a balloon
    assert model.path_integrals(ground, balloon, t, EPOCH)[0][0] < 1e-6 * full
    hours = np.arange(0.0, 24.0, 0.25) * 3600.0
    cycle = model.vertical_tec(np.tile(ground, (hours.size, 1)), hours, EPOCH)
    assert cycle.max() / cycle.min() == pytest.approx(8.0, rel=0.03)
    local = (20.5 - 100.0 / 15.0 + hours[np.argmax(cycle)] / 3600.0) % 24.0
    assert local == pytest.approx(14.0, abs=0.3)
    with pytest.raises(ValueError, match="amplitude"):
        io.TravellingDisturbance(1.5, 2e5, 900.0, 0.0, ORIGIN)


def test_equatorial_crests_appear_by_day():
    """The documented shape: two maxima near 60 TECU about 15 degrees from the dipole equator at 14 h, one at the equator by night."""
    model, lat = io.ChapmanIonosphere(), np.arange(-60.0, 60.5, 0.5)
    points = frames.lla_to_ecef(np.column_stack([lat, np.full(lat.size, -100.0), 0.0 * lat]))
    b = io.geomagnetic_field(points)
    dip = lat[np.argmin(np.abs(np.sum(b * frames.unit(points), axis=1)))]  # where the field is horizontal
    afternoon, night = (0.17 * 3600.0, 12.17 * 3600.0)  # 20:30 UTC is 13:50 local at 100 W
    day, dark = (model.vertical_tec(points, np.full(lat.size, t), EPOCH) / io.TECU for t in (afternoon, night))
    north = lat > dip
    assert lat[north][np.argmax(day[north])] - dip == pytest.approx(14.5, abs=2.0)
    assert dip - lat[~north][np.argmax(day[~north])] == pytest.approx(14.5, abs=2.0)
    assert day.max() == pytest.approx(60.0, abs=5.0)
    assert lat[np.argmax(dark)] == pytest.approx(dip, abs=1.0)
    assert dark.max() < 8.0


def test_travelling_disturbance_has_the_right_velocity():
    wave = io.TravellingDisturbance(0.05, 200e3, 1200.0, 45.0, ORIGIN)
    points = frames.enu_to_ecef(np.array([[0.0, 0.0, 0.0], [50e3 * np.sin(np.pi / 4), 50e3 * np.cos(np.pi / 4), 0.0]]), ORIGIN)
    # 50 km along the azimuth is a quarter wavelength, so it lags by a quarter period
    assert wave.factor(points[1:], 300.0 + 123.0)[0] == pytest.approx(wave.factor(points[:1], 123.0)[0], abs=1e-4)


def test_magnetic_terms_agree_with_each_other_and_the_dipole():
    pole = io.geomagnetic_field(frames.lla_to_ecef(np.array([90.0, 0.0, 0.0])))
    equator = io.geomagnetic_field(frames.lla_to_ecef(np.array([0.0, 20.0, 0.0])))
    assert pole[2] < -5e-5  # points down at the north pole
    assert equator[2] == pytest.approx(3e-5, rel=0.05)
    # Faraday rotation is half the phase difference of the two circular modes, whose second-order phases are opposite
    f, integral = 1.2e9, 3e-5 * 50 * io.TECU
    _, right = io.second_order_path(integral, f)
    assert np.pi * f / C * (-2.0 * right) == pytest.approx(io.faraday_rotation(integral, f), rel=1e-4)
    # group path = P + f dP/df of the phase path P
    group, phase = io.second_order_path(integral, f)
    slope = (io.second_order_path(integral, f + 1e4)[1] - io.second_order_path(integral, f - 1e4)[1]) / 2e4
    assert group == pytest.approx(phase + f * slope, rel=1e-6)
    # ITU-R P.531: about 108 degrees at 1 GHz for 1e18 el/m^2 at 0.48 gauss
    assert np.degrees(io.faraday_rotation(1e18 * 0.8e-4, 1e9)) == pytest.approx(108.0, rel=0.02)


def test_statistical_scintillation_moments_and_spectrum():
    t = np.arange(0.0, 1500.0, 0.05)
    for s4 in (0.2, 0.6, 1.0):
        z = io.statistical_scintillation(t, s4, 0.5, seed=2)
        intensity = np.abs(z) ** 2
        assert np.mean(intensity) == pytest.approx(1.0, abs=0.05)
        assert io.s4_index(z) == pytest.approx(s4, rel=0.06)
        # Nakagami-m: E[I^3] = (1 + s4^2)(1 + 2 s4^2)
        assert np.mean(intensity**3) == pytest.approx((1 + s4**2) * (1 + 2 * s4**2), rel=0.2)
    z = io.statistical_scintillation(t, 0.9, 0.5, seed=2)
    x = z - z.mean()
    rho = np.real(np.vdot(x[:-10], x[10:])) / np.real(np.vdot(x, x))
    assert rho == pytest.approx(np.exp(-1.0), abs=0.06)  # definition of the decorrelation time
    np.testing.assert_allclose(io.statistical_scintillation(t[500:510], 0.9, 0.5, seed=2), z[500:510], rtol=1e-12)
    for tiny in (3e-3, 1e-5, 1e-9):  # e.g. an L-band index scaled to EHF
        z = io.statistical_scintillation(t[:8000], tiny, 0.5, seed=2)
        assert io.s4_index(z) == pytest.approx(tiny, rel=0.15)
        assert np.mean(np.abs(z) ** 2) == pytest.approx(1.0, abs=tiny)
    with pytest.raises(ValueError, match="s4"):
        io.statistical_scintillation(t, 1.2, 0.5, seed=0)


def test_ionospheric_screen_gives_the_requested_s4():
    f = 1575.42e6
    z = 350e3
    values = []
    points = frames.enu_to_ecef(np.random.default_rng(1).uniform(-1e6, 1e6, (2000, 3)) * [1, 1, 0], (0.0, 0.0, z))
    for seed in range(6):
        s = io.ionospheric_screen(0.25, f, seed=seed)
        _, chi = s.sample(points, np.zeros(2000), line_of_sight=frames.unit(points), fresnel_distance_m=z, carrier_hz=f)
        values.append(np.var(chi))
    assert 2.0 * np.sqrt(np.mean(values)) == pytest.approx(0.25, rel=0.08)
    with pytest.raises(ValueError, match="weak"):
        io.ionospheric_screen(0.6, f)


def test_phase_index_ignores_slow_trends():
    t = np.arange(0.0, 200.0, 0.02)
    fast = 0.3 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 2.0 * t)
    assert io.phase_index(fast + 5.0 * np.sin(2.0 * np.pi * 0.01 * t) + 3.0 * t, 0.02) == pytest.approx(0.3, rel=0.02)


def test_plasma_frequency_and_flat_earth_parabolic_layer():
    """Appleton-Beynon closed forms for a parabolic layer over a flat Earth, and Breit-Tuve's theorem."""
    assert io.plasma_frequency(1e12) == pytest.approx(8.98e6, rel=1e-3)
    fc, base, half = 10e6, 200e3, 100e3
    h = np.linspace(base, base + half, 1001)
    density = (fc**2 / (2.0 * 40.308193)) * (1.0 - ((base + half - h) / half) ** 2)
    flat = 1e13
    for el in (0.3, 0.6):
        x, f = 1.2, 12e6
        term = half * x * np.log((1.0 + x * np.sin(el)) / (1.0 - x * np.sin(el)))
        ground = 2.0 * base / np.tan(el) + np.cos(el) * term
        modes = io.skywave_modes(f, ground, h, density, hops=(1,), radius_m=flat)
        mode = min(modes, key=lambda m: abs(m.elevation_rad - el))
        assert mode.elevation_rad == pytest.approx(el, abs=2e-4)
        assert mode.group_delay_s * C == pytest.approx(2.0 * base / np.sin(el) + term, rel=5e-4)
        assert mode.group_delay_s * C * np.cos(el) == pytest.approx(ground, rel=5e-4)  # Breit-Tuve
        assert mode.virtual_height_m == pytest.approx(0.5 * ground * np.tan(el), rel=1e-3)
        assert mode.phase_delay_s < mode.group_delay_s


def test_skywave_modes_and_muf():
    model = io.ChapmanIonosphere()
    h = np.arange(90e3, 331e3, 500.0)
    density = io.chapman_layer(h, 1.2e12, model.peak_height_m, model.bottom_scale_m, model.top_scale_m)
    modes = io.skywave_modes(12e6, 1500e3, h, density)
    assert {(m.hops, m.ray) for m in modes} == {(1, "low"), (2, "low"), (2, "high")}
    assert modes[0].group_delay_s > 1500e3 / C
    muf = io.maximum_usable_frequency(3000e3, h, density)
    assert 2.4 < muf / io.plasma_frequency(1.2e12) < 3.4  # the MUF(3000)F2 factor is about 3
    assert io.skywave_modes(1.02 * muf, 3000e3, h, density, hops=(1,)) == []
    assert {m.ray for m in io.skywave_modes(0.98 * muf, 3000e3, h, density, hops=(1,), min_elevation_rad=0.001)} == {"low", "high"}


# ---------------------------------------------------------------------------------------------------------- absorption


def test_gas_attenuation_against_itu_validation_values():
    """ITU-R Study Group 3 validation examples for P.676-12: dry pressure 1013.25 hPa, 288.15 K, 7.5 g/m^3."""
    vapour = 7.5 * 288.15 / 216.7
    table = {
        1: (0.005388658, 5.09e-5),
        12: (0.008698264, 0.009535388),
        22: (0.013130223, 0.174207033),
        60: (14.6234748, 0.154841841),
        119: (1.306379041, 0.61799348),
        183: (0.012733909, 27.66500831),
        325: (0.030098959, 37.86211053),
    }
    for f, reference in table.items():
        np.testing.assert_allclose(ab.gas_specific_attenuation(f * 1e9, 1013.25 + vapour, 288.15, vapour), reference, rtol=1e-3 if f == 1 else 1e-6)
    with pytest.raises(ValueError, match="1000 GHz"):
        ab.gas_specific_attenuation(1.1e12, 1013.0, 288.0, 10.0)


def test_rain_against_p838_table_and_itu_validation():
    # P.838-3 Table 5: k_H, alpha_H, k_V, alpha_V
    for f, row in {1: (0.0000259, 0.9691, 0.0000308, 0.8592), 10: (0.01217, 1.2571, 0.01129, 1.2156), 30: (0.2403, 0.9485, 0.2291, 0.9129), 100: (1.3671, 0.6815, 1.3680, 0.6765)}.items():
        got = (*ab.rain_coefficients(f * 1e9, 0.0, 0.0), *ab.rain_coefficients(f * 1e9, 0.0, np.pi / 2))
        np.testing.assert_allclose(got, row, rtol=2e-3)
    assert ab.rain_specific_attenuation(14.25e9, 26.48052, np.radians(31.07699124), 0.0) == pytest.approx(1.58130839, rel=1e-6)
    assert ab.rain_specific_attenuation(29e9, 99.13558978, np.radians(85.80459566), np.pi / 2) == pytest.approx(16.3183686, rel=1e-6)
    assert ab.rain_specific_attenuation(200e6, 100.0) == 0.0


def test_cloud_coefficient_against_rayleigh_absorption():
    """The P.840 fit must equal 0.819 f * 3 Im[(eps-1)/(eps+2)] / 3 with an independent single-Debye water permittivity (cm band)."""
    f, t = 10e9, 293.15
    eps = 5.2 + (80.2 - 5.2) / (1.0 - 1j * f / 17.0e9)  # Debye water at 20 C: static 80.2, relaxation 17 GHz
    rayleigh = 6.0 * np.pi * f / C * np.imag((eps - 1.0) / (eps + 2.0)) * 1e-6 * 4.342945e3  # dB/km per g/m^3
    assert ab.cloud_mass_coefficient(f, t) == pytest.approx(rayleigh, rel=0.05)


def test_path_attenuation_against_integration_along_the_ray():
    """Bouguer's ray integrated on a fine height grid, for a batch whose links have different Earth radii."""
    prof, f, h0 = pf.itu_regional("mid_latitude_summer"), 22e9, 305.0
    radius = np.array([6.35e6, 6.35e6, 6.39e6])
    traced = rays.trace_direct(prof, 2e7, h0, [0.8, 1.2, 0.8], radius_m=radius, layer_paths=True)
    h = np.linspace(h0, 1e5, 400_001)
    n = 1.0 + 1e-6 * prof.refractivity_at(h)
    gamma = np.interp(h, prof.height_m, ab.profile_gas_attenuation(prof, f))
    for r, el, loss in zip(radius, traced.arrival_elevation_rad, ab.path_gas_attenuation(prof, f, traced), strict=True):
        cosine = n[0] * (r + h0) * np.cos(el) / (n * (r + h))
        assert loss == pytest.approx(np.trapezoid(gamma * n / np.sqrt(1.0 - cosine**2), h) * 1e-3, rel=1e-4)


def test_slant_attenuation_and_noise():
    prof = pf.standard_atmosphere()
    # Kirchhoff: an optically thick band radiates at the air temperature near the antenna
    noise, loss = ab.sky_noise_temperature(prof, 60e9, np.pi / 2)
    assert noise[0] == pytest.approx(286.5, abs=2.0)
    assert 120.0 < loss[0] < 190.0
    # transparent band: noise is close to T_mean (1 - 1/L) plus attenuated cosmic background
    noise, loss = ab.sky_noise_temperature(prof, 10e9, np.pi / 2)
    x = 10 ** (-loss[0] / 10)
    assert noise[0] == pytest.approx(262.0 * (1.0 - x) + 2.725 * x, abs=0.3)
    # rain in front: 3.0103 dB replaces half of the sky by the absorber's own temperature
    rainy, total = ab.sky_noise_temperature(prof, 10e9, np.pi / 2, extra_loss_db=10.0 * np.log10(2.0))
    assert rainy[0] == pytest.approx(0.5 * (noise[0] + 275.0), rel=1e-6)
    assert total[0] - loss[0] == pytest.approx(3.0103, abs=1e-4)
    # zenith attenuation is the vertical integral; 30 degrees is close to twice that
    gamma = ab.profile_gas_attenuation(prof, 10e9)
    assert loss[0] == pytest.approx(np.trapezoid(gamma, prof.height_m) * 1e-3, rel=5e-3)
    assert ab.sky_noise_temperature(prof, 10e9, np.pi / 6)[1][0] / loss[0] == pytest.approx(2.0, rel=5e-3)
    assert ab.sky_noise_temperature(prof, 10e9, np.pi / 2, height_m=25e3)[1][0] < 1e-3 * loss[0] * 30
    assert ab.melting_height(prof) == pytest.approx(2310.0 + 360.0, abs=20.0)
    ray = rays.trace_direct(prof, 0.0, 1e4, 0.001, layer_paths=True)
    assert ab.path_length_below(ray, 1e4) == pytest.approx(ray.optical_path_m, rel=1e-6)
    with pytest.raises(ValueError, match="layer_paths"):
        ab.path_length_below(rays.trace_direct(prof, 0.0, 1e4, 0.001), 1e4)
