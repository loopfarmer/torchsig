"""Ionospheric delay, dispersion, Faraday rotation, scintillation and HF sky wave.

A plasma delays the modulation and ADVANCES the carrier by the same amount: ``+/- 40.3 * TEC / f^2`` metres. The two are
therefore returned separately and belong in ``delay_s`` and ``phase_delay_s`` of a path track. Electron density is in
m^-3, TEC in electrons/m^2 (1 TECU = 1e16), magnetic field in tesla.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.fft import dct, idct
from scipy.special import gammainccinv, gammaincinv
from scipy.stats import ncx2

from torchsig.sessions.clock import derive_seed
from torchsig.world import frames
from torchsig.world.atmosphere.profile import MEAN_EARTH_RADIUS_M
from torchsig.world.atmosphere.rays import _climb, chord_inside
from torchsig.world.atmosphere.troposphere import FrozenScreen
from torchsig.world.contracts import C_LIGHT_MPS

if TYPE_CHECKING:
    from torchsig.world.epoch import SimEpoch

__all__ = [
    "TECU",
    "ChapmanIonosphere",
    "SkywaveMode",
    "TravellingDisturbance",
    "chapman_layer",
    "dispersion_phase",
    "faraday_rotation",
    "geomagnetic_field",
    "group_and_phase_delay",
    "ionospheric_screen",
    "klobuchar_delay",
    "maximum_usable_frequency",
    "phase_index",
    "pierce_point",
    "plasma_frequency",
    "s4_index",
    "second_order_path",
    "skywave_modes",
    "statistical_scintillation",
    "thin_shell_mapping",
]

TECU = 1e16
_K = 40.308193  # e^2 / (8 pi^2 eps0 m_e) [m^3 s^-2]; ITU-R P.531 and IS-GPS-200 round it to 40.3
_FARADAY = 2.3648e4  # e^3 / (8 pi^2 eps0 m_e^2 c) [SI]
_FL1_HZ = 1_575.42e6
_DIPOLE_T = np.array([-1450.9, 4652.5, -29404.8]) * 1e-9  # IGRF-13 epoch 2020 (g11, h11, g10)
_DIPOLE_RADIUS_M = 6_371_200.0
_SHELL_M = 350_000.0
_CORNELL_BETA = 1.2396464  # makes the autocorrelation of the shaped process equal exp(-1) at tau0
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_PANELS = 32


def group_and_phase_delay(tec_el_m2: np.ndarray | float, frequency_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """First-order ionospheric ``(group, phase)`` delay [s]; the phase term is negative (an advance)."""
    if frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be positive")
    d = _K * np.asarray(tec_el_m2, dtype=np.float64) / (C_LIGHT_MPS * frequency_hz**2)
    return d, -d


def dispersion_phase(offset_hz: np.ndarray, carrier_hz: float, tec_el_m2: float) -> np.ndarray:
    """Phase [rad] across a wide band that remains after removing carrier-phase and group delay at ``carrier_hz``.

    Multiply the signal spectrum at baseband offset ``offset_hz`` by ``exp(1j * phase)``. This is exact for the
    first-order plasma index: ``2*pi*K*TEC/c * nu^2 / (f0^2 * (f0 + nu))``. Relevant for E5 AltBOC, wide VHF/UHF
    satellite links and any band that is not small compared with its carrier.
    """
    nu = np.asarray(offset_hz, dtype=np.float64)
    if np.any(carrier_hz + nu <= 0.0):
        raise ValueError("the band must stay above 0 Hz")
    return 2.0 * np.pi * _K * tec_el_m2 / C_LIGHT_MPS * nu**2 / (carrier_hz**2 * (carrier_hz + nu))


def second_order_path(tec_field_t: np.ndarray | float, frequency_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Second-order (1/f^3, magneto-ionic) ``(group, phase)`` path [m] of a right-hand circular wave.

    ``tec_field_t`` is the integral of ``Ne * B_parallel`` along the ray [T/m^2], positive when the field points along
    propagation. From the quasi-longitudinal Appleton-Hartree index ``n = 1 - X/2 - X*Y/2`` (right-hand wave, IEEE sense):
    group ``= 2*s`` and phase ``= -s`` with ``s = 40.3 * 2.8e10 * integral / f^3``; negate both for left-hand waves.
    """
    s = _K * 2.7992490e10 * np.asarray(tec_field_t, dtype=np.float64) / frequency_hz**3
    return 2.0 * s, -s


def faraday_rotation(tec_field_t: np.ndarray | float, frequency_hz: float) -> np.ndarray:
    """Rotation [rad] of linear polarisation, right-handed about the field: ``2.365e4 / f^2 * integral Ne B_par ds``."""
    return _FARADAY * np.asarray(tec_field_t, dtype=np.float64) / frequency_hz**2


def geomagnetic_field(ecef_m: np.ndarray) -> np.ndarray:
    """Tilted-dipole magnetic field [T, ECEF] from the degree-1 IGRF-13 (2020) coefficients; within about 20 % of the field."""
    p = np.asarray(ecef_m, dtype=np.float64)
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    u = p / r
    return (_DIPOLE_RADIUS_M / r) ** 3 * (3.0 * (u @ _DIPOLE_T)[..., None] * u - _DIPOLE_T)


def plasma_frequency(density_m3: np.ndarray | float) -> np.ndarray:
    """Plasma frequency [Hz]; equals the ordinary-wave critical frequency at the layer peak."""
    return np.sqrt(2.0 * _K * np.asarray(density_m3, dtype=np.float64))


def chapman_layer(height_m: np.ndarray, peak_density_m3: np.ndarray | float, peak_height_m: float, bottom_scale_m: float, top_scale_m: float) -> np.ndarray:
    """Alpha-Chapman electron density with separate scale heights below and above the peak."""
    dh = np.asarray(height_m, dtype=np.float64) - peak_height_m
    z = np.where(dh < 0.0, dh / bottom_scale_m, dh / top_scale_m)
    return peak_density_m3 * np.exp(0.5 * (1.0 - z - np.exp(np.minimum(-z, 50.0))))


@dataclass(frozen=True)
class TravellingDisturbance:
    """Plane travelling ionospheric disturbance: fractional density wave moving along a great circle.

    Medium scale: 100-300 km, 10-60 min, 100-250 m/s, about 1 % amplitude. The wave front is vertical (real ones tilt).
    """

    amplitude: float
    wavelength_m: float
    period_s: float
    azimuth_deg: float
    origin_lla: tuple[float, float, float]

    def __post_init__(self) -> None:
        """Validate the wave."""
        if not 0.0 <= self.amplitude < 1.0 or self.wavelength_m <= 0.0 or self.period_s <= 0.0:
            raise ValueError("need 0 <= amplitude < 1 and positive wavelength and period")

    def factor(self, ecef_m: np.ndarray, t_s: np.ndarray) -> np.ndarray:
        """Density multiplier at points and times (great-circle distance measured along the propagation azimuth)."""
        rot = frames.enu_rotation(self.origin_lla[0], self.origin_lla[1])
        ahead = frames.unit_from_az_el(math.radians(self.azimuth_deg), 0.0) @ rot
        u = frames.unit(ecef_m)
        along = MEAN_EARTH_RADIUS_M * np.arctan2(u @ ahead, u @ rot[2])
        return 1.0 + self.amplitude * np.sin(2.0 * np.pi * (along / self.wavelength_m - np.asarray(t_s) / self.period_s))


@dataclass(frozen=True)
class ChapmanIonosphere:
    """Three-dimensional F2-layer model: Chapman height profile, daytime bulge, equatorial crests and optional disturbances.

    The horizontal shape is constructed to look like the quiet ionosphere (afternoon maximum at 14 h local time, crests
    15 degrees either side of the dipole equator, decline towards the poles); it is not a fit such as IRI or NeQuick.
    The default gives roughly 60 TECU at the afternoon crests, 25 TECU at mid-latitude noon and 3-7 TECU at night.
    """

    day_peak_m3: float = 1.2e12
    night_peak_m3: float = 1.5e11
    peak_height_m: float = 330e3
    bottom_scale_m: float = 45e3
    top_scale_m: float = 110e3
    day_length_h: float = 14.0
    crest_gain: float = 0.4
    disturbances: tuple[TravellingDisturbance, ...] = ()

    def __post_init__(self) -> None:
        """Validate densities and scales."""
        if min(self.day_peak_m3, self.peak_height_m, self.bottom_scale_m, self.top_scale_m, self.day_length_h) <= 0.0 or not 0.0 <= self.night_peak_m3 <= self.day_peak_m3 or self.crest_gain < 0.0:
            raise ValueError("densities, heights and scales must be positive with night density not above day density")

    def peak_density(self, ecef_m: np.ndarray, t_s: np.ndarray, epoch: SimEpoch) -> np.ndarray:
        """Peak density [m^-3] above the points."""
        u = frames.unit(ecef_m)
        hours = 24.0 * np.mod(epoch.julian_date_utc(t_s)[1], 1.0) + np.degrees(np.arctan2(u[..., 1], u[..., 0])) / 15.0
        lag = np.mod(hours - 14.0 + 12.0, 24.0) - 12.0
        bulge = np.cos(0.5 * np.pi * np.clip(2.0 * lag / self.day_length_h, -1.0, 1.0))
        dip_lat = np.degrees(np.arcsin(np.clip(u @ (-_DIPOLE_T / np.linalg.norm(_DIPOLE_T)), -1.0, 1.0)))
        shape = np.exp(-((dip_lat / 60.0) ** 2)) * (1.0 + self.crest_gain * bulge * np.exp(-(((np.abs(dip_lat) - 15.0) / 8.0) ** 2)))
        peak = (self.night_peak_m3 + (self.day_peak_m3 - self.night_peak_m3) * bulge) * shape
        for wave in self.disturbances:
            peak = peak * wave.factor(ecef_m, t_s)
        return peak

    def vertical_tec(self, ecef_m: np.ndarray, t_s: np.ndarray, epoch: SimEpoch) -> np.ndarray:
        """Vertical TEC [el/m^2] above the points (closed form of the Chapman integral)."""
        below, above = math.erfc(math.sqrt(0.5)), math.erf(math.sqrt(0.5))
        return self.peak_density(ecef_m, t_s, epoch) * math.sqrt(2.0 * math.pi * math.e) * (below * self.bottom_scale_m + above * self.top_scale_m)

    def path_integrals(self, tx_ecef: np.ndarray, rx_ecef: np.ndarray, t_s: np.ndarray, epoch: SimEpoch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrals along straight paths: TEC [el/m^2], ``Ne * B_parallel`` [T/m^2] and peak density met [m^-3].

        Any geometry works: ground-satellite, balloon-satellite, satellite-satellite limb paths (zero for terrestrial links).
        """
        a, b = np.atleast_2d(np.asarray(tx_ecef, dtype=np.float64)), np.atleast_2d(np.asarray(rx_ecef, dtype=np.float64))
        d = b - a
        length = np.linalg.norm(d, axis=-1)
        e = d / length[:, None]
        s0, s1 = chord_inside(a, b, frames.WGS84_A_M + self.peak_height_m + 30.0 * self.top_scale_m)
        grid = (np.arange(_PANELS)[:, None] + 0.5 * (_NODES + 1.0)).ravel() / _PANELS
        s = s0[:, None] + (s1 - s0)[:, None] * grid
        p = a[:, None, :] + s[..., None] * e[:, None, :]
        t = np.broadcast_to(np.asarray(t_s, dtype=np.float64).reshape(-1, 1), s.shape)
        density = chapman_layer(frames.ecef_to_lla(p)[..., 2], self.peak_density(p, t, epoch), self.peak_height_m, self.bottom_scale_m, self.top_scale_m)
        w = np.tile(0.5 * _WEIGHTS, _PANELS) / _PANELS * (s1 - s0)[:, None]
        field_par = np.einsum("kni,ki->kn", geomagnetic_field(p), e)
        return np.sum(w * density, axis=1), np.sum(w * density * field_par, axis=1), density.max(axis=1)


def thin_shell_mapping(elevation_rad: np.ndarray | float, *, receiver_height_m: float = 0.0, shell_height_m: float = _SHELL_M) -> np.ndarray:
    """Slant factor ``1/cos(zenith angle at the shell)`` of a single-layer ionosphere."""
    if receiver_height_m >= shell_height_m:
        raise ValueError("the receiver must be below the shell")
    s = (MEAN_EARTH_RADIUS_M + receiver_height_m) / (MEAN_EARTH_RADIUS_M + shell_height_m) * np.cos(elevation_rad)
    return 1.0 / np.sqrt(1.0 - s * s)


def pierce_point(tx_ecef: np.ndarray, rx_ecef: np.ndarray, *, shell_height_m: float = _SHELL_M) -> np.ndarray:
    """ECEF points ``(K, 3)`` where links cross the shell, nearest the lower endpoint (NaN if they do not).

    The shell is a sphere raised by ``shell_height_m`` above the lower endpoint's sea-level radius.
    """
    a, b = np.atleast_2d(np.asarray(tx_ecef, dtype=np.float64)), np.atleast_2d(np.asarray(rx_ecef, dtype=np.float64))
    swap = np.linalg.norm(a, axis=-1) < np.linalg.norm(b, axis=-1)
    low, high = np.where(swap[:, None], a, b), np.where(swap[:, None], b, a)
    r_shell = np.linalg.norm(low, axis=-1) - frames.ecef_to_lla(low)[:, 2] + shell_height_m
    d = high - low
    length = np.linalg.norm(d, axis=-1)
    e = d / length[:, None]
    along = np.sum(low * e, axis=-1)
    disc = along**2 - np.sum(low * low, axis=-1) + r_shell**2
    s = -along + np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    s = np.where((s >= 0.0) & (s <= length), s, np.nan)
    return low + s[:, None] * e


def klobuchar_delay(alpha: np.ndarray, beta: np.ndarray, latitude_deg: float, longitude_deg: float, azimuth_rad: np.ndarray | float, elevation_rad: np.ndarray | float, gps_tow_s: np.ndarray | float, *, frequency_hz: float = _FL1_HZ) -> np.ndarray:
    """Broadcast ionospheric group delay [s] of IS-GPS-200 section 20.3.3.5.2.5 (Klobuchar 1987), scaled from L1 to ``frequency_hz``."""
    a, b = np.asarray(alpha, dtype=np.float64), np.asarray(beta, dtype=np.float64)
    if a.shape != (4,) or b.shape != (4,):
        raise ValueError("alpha and beta each hold four coefficients")
    el, az = np.asarray(elevation_rad, dtype=np.float64) / np.pi, np.asarray(azimuth_rad, dtype=np.float64)
    if np.any(el < 0.0):
        raise ValueError("elevation must be non-negative")
    psi = 0.0137 / (el + 0.11) - 0.022
    lat = np.clip(latitude_deg / 180.0 + psi * np.cos(az), -0.416, 0.416)
    lon = longitude_deg / 180.0 + psi * np.sin(az) / np.cos(lat * np.pi)
    powers = (lat + 0.064 * np.cos((lon - 1.617) * np.pi))[..., None] ** np.arange(4)
    local = np.mod(43_200.0 * lon + gps_tow_s, 86_400.0)
    amp, period = np.maximum(powers @ a, 0.0), np.maximum(powers @ b, 72_000.0)
    x = 2.0 * np.pi * (local - 50_400.0) / period
    pulse = np.where(np.abs(x) < 1.57, amp * (1.0 - x**2 / 2.0 + x**4 / 24.0), 0.0)  # noqa: PLR2004
    return (1.0 + 16.0 * (0.53 - el) ** 3) * (5e-9 + pulse) * (_FL1_HZ / frequency_hz) ** 2


def s4_index(field: np.ndarray) -> float:
    """Amplitude scintillation index: standard deviation of intensity over its mean."""
    i = np.abs(field) ** 2
    return float(np.std(i) / np.mean(i))


def phase_index(phase_rad: np.ndarray, sample_step_s: float, *, cutoff_hz: float = 0.1) -> float:
    """Phase scintillation index sigma_phi [rad]: RMS after a 6th-order high-pass at ``cutoff_hz`` (the usual detrending)."""
    x = np.asarray(phase_rad, dtype=np.float64)
    n = np.arange(x.size)
    x = x - np.polyval(np.polyfit(n, x, 1), n)
    f = n / (2.0 * x.size * sample_step_s)  # cosine transform: the even extension avoids a jump at the ends
    response = np.divide(1.0, np.sqrt(1.0 + (cutoff_hz / np.maximum(f, 1e-12)) ** 12), where=f > 0.0, out=np.zeros(f.size))
    return float(np.std(idct(dct(x) * response)))


def ionospheric_screen(s4: float, carrier_hz: float, *, fresnel_distance_m: float = _SHELL_M, drift_enu_mps: tuple[float, float, float] = (100.0, 0.0, 0.0), spectral_index: float = 11.0 / 3.0, outer_scale_m: float = 10e3, seed: int = 0) -> FrozenScreen:
    """Drifting irregularity screen whose weak-scatter S4 at ``carrier_hz`` is ``s4`` (at most 0.4).

    ``spectral_index`` is that of the three-dimensional density spectrum (3.5-3.9 is typical), so S4 grows as
    ``f**-(spectral_index + 2)/4`` ~ f^-1.4 to f^-1.5 towards lower carriers. The screen returns GROUP path; the carrier
    path has the opposite sign, so negate the log-amplitude of :meth:`FrozenScreen.sample` too (excess plasma is a diverging
    lens). Receivers a few hundred metres apart see the same fades displaced by the drift.
    """
    if not 0.0 <= s4 <= 0.4:  # noqa: PLR2004
        raise ValueError("the correlated screen is a weak-scattering model (s4 <= 0.4); use statistical_scintillation above that")
    unit = FrozenScreen(1.0, outer_scale_m, drift_enu_mps, seed, nu=0.5 * spectral_index - 1.0, inner_scale_m=20.0)
    strength = s4**2 / (4.0 * float(unit.log_amplitude_variance(carrier_hz, fresnel_distance_m)))
    return FrozenScreen(strength, outer_scale_m, drift_enu_mps, seed, nu=unit.nu, inner_scale_m=20.0)


def statistical_scintillation(t_s: np.ndarray, s4: float, tau0_s: float, seed: int, *, modes: int = 1024) -> np.ndarray:
    """Complex fading ``(K,)`` of unit mean power with given S4 and decorrelation time, up to saturation (S4 = 1).

    The Cornell model (Humphreys et al., IEEE J. Sel. Topics Signal Process. 3(4), 2009): a constant plus complex noise with
    a second-order Butterworth spectrum, whose autocorrelation ``exp(-b t) (cos b t + sin b t)`` falls to 1/e at
    ``tau0_s``. This reproduces the canonical fades: deep amplitude dips together with near half-cycle phase jumps.
    The Ricean amplitude is then mapped onto the Nakagami-m distribution (m = 1/S4^2) at equal probability. Below S4 = 0.01
    the two distributions agree to 1e-4 and the mapping is left out.
    """
    if not 0.0 < s4 <= 1.0 or tau0_s <= 0.0:
        raise ValueError("need 0 < s4 <= 1 and tau0_s > 0")
    root = math.sqrt(1.0 - s4 * s4)
    k = root * (1.0 + root) / s4**2  # Ricean factor with the same S4, root / (1 - root)
    b = _CORNELL_BETA / tau0_s
    rng = np.random.default_rng(derive_seed(seed, "atmosphere", "scintillation"))
    lo, hi = math.log(1e-3 * b), math.log(200.0 * b)
    width = (hi - lo) / modes
    w = np.exp(lo + width * (np.arange(modes) + rng.random(modes)))
    amp = np.sqrt(8.0 * b**3 / (w**4 + 4.0 * b**4) * w * width / (2.0 * np.pi) / 2.0)
    c = amp * (rng.standard_normal((4, modes)).T @ np.array([[1.0, 0.0], [1j, 0.0], [0.0, 1.0], [0.0, 1j]])).T
    t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
    noise = np.empty(t.size, dtype=np.complex128)
    for a in range(0, t.size, 4096):
        rot = np.exp(1j * np.outer(t[a : a + 4096], w))
        noise[a : a + 4096] = rot @ c[0] + rot.conj() @ c[1]
    z = math.sqrt(k / (k + 1.0)) + noise / math.sqrt(k + 1.0)
    if s4 < 0.01:  # noqa: PLR2004 - the non-central chi-square series does not converge for a huge Ricean factor
        return z
    power, m = np.abs(z) ** 2, 1.0 / s4**2
    x, nc = 2.0 * (k + 1.0) * power, 2.0 * k
    below = ncx2.cdf(x, 2, nc)
    mapped = np.where(below < 0.5, gammaincinv(m, below), gammainccinv(m, ncx2.sf(x, 2, nc))) / m  # noqa: PLR2004
    return z * np.sqrt(mapped / np.maximum(power, 1e-300))


@dataclass(frozen=True)
class SkywaveMode:
    """One HF sky-wave path between two ground points."""

    hops: int
    ray: str  # "low" or "high" (Pedersen)
    elevation_rad: float
    group_delay_s: float
    phase_delay_s: float
    virtual_height_m: float  # height of the equivalent mirror
    apex_height_m: float


def _hop(u: np.ndarray, y: np.ndarray, q: np.ndarray, inv_n2: np.ndarray, elevation: float) -> tuple[float, float, float, float]:
    """``(half central angle, half group path / R, half phase path / R, apex u)`` or NaN when the ray escapes."""
    ya = math.log(math.cos(elevation))
    hit = np.flatnonzero(y[1:] <= ya)
    if not hit.size:
        return math.nan, math.nan, math.nan, math.nan
    j = int(hit[0])
    apex = u[j] + (ya - y[j]) / q[j]
    lengths = np.zeros(q.size)
    theta, phase = _climb(u, y, q, 0.0, apex, ya, 1, lengths)
    return theta, float(lengths @ inv_n2), phase, apex


def _hf_layers(frequency_hz: float, height_m: np.ndarray, density_m3: np.ndarray, radius_m: float) -> tuple[np.ndarray, ...]:
    h, ne = np.asarray(height_m, dtype=np.float64), np.asarray(density_m3, dtype=np.float64)
    if h.ndim != 1 or h.shape != ne.shape or np.any(np.diff(h) <= 0.0) or h[0] <= 0.0 or np.any(ne < 0.0):
        raise ValueError("height_m must increase from above the ground and match a non-negative density_m3")
    n2 = np.concatenate([[1.0], 1.0 - 2.0 * _K * ne / frequency_hz**2])
    keep = n2 > 1e-6  # noqa: PLR2004 - the ray turns before n reaches zero
    stop = int(np.argmin(keep)) if not keep.all() else keep.size
    h, n2 = np.concatenate([[0.0], h])[:stop], n2[:stop]
    u = np.log1p(h / radius_m)
    y = u + 0.5 * np.log(n2)
    return u, y, np.diff(y) / np.diff(u), 0.5 * (1.0 / n2[1:] + 1.0 / n2[:-1])


def skywave_modes(frequency_hz: float, ground_distance_m: float, height_m: np.ndarray, density_m3: np.ndarray, *, hops: tuple[int, ...] = (1, 2), min_elevation_rad: float = math.radians(2.0), radius_m: float = MEAN_EARTH_RADIUS_M) -> list[SkywaveMode]:
    """HF modes over a ground distance through one vertical density profile (use at least 500 m resolution near the peak).

    Rays are traced through the spherically stratified plasma, so virtual height, group delay and phase delay are all
    consistent. The geomagnetic field (O/X splitting), collisions (D-layer absorption) and horizontal gradients are
    ignored. An empty list means the frequency is above the MUF or below the range of the elevation limit.
    """
    layers = _hf_layers(frequency_hz, height_m, density_m3, radius_m)
    elevations = np.linspace(min_elevation_rad, 0.5 * np.pi - 1e-4, 1500)
    reach = np.array([_hop(*layers, e)[0] for e in elevations])
    modes = []
    for n in hops:
        half = 0.5 * ground_distance_m / (radius_m * n)
        miss = reach - half
        for i in np.flatnonzero(miss[1:] * miss[:-1] < 0.0):
            lo, hi, f_lo = elevations[i], elevations[i + 1], miss[i]
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                f = _hop(*layers, mid)[0] - half
                lo, hi, f_lo = (mid, hi, f) if f * f_lo > 0.0 else (lo, mid, f_lo)
            theta, group, phase, apex = _hop(*layers, lo)
            if abs(theta - half) > 1e-6:  # noqa: PLR2004 - jump between layers
                continue
            mirror = math.sqrt(max((group * radius_m) ** 2 - (radius_m * math.sin(half)) ** 2, 0.0)) - radius_m * (1.0 - math.cos(half))
            scale = 2.0 * n * radius_m / C_LIGHT_MPS
            modes.append(SkywaveMode(n, "low" if f_lo > 0.0 else "high", float(lo), group * scale, phase * scale, mirror, radius_m * math.expm1(apex)))
    return sorted(modes, key=lambda m: m.group_delay_s)


def maximum_usable_frequency(ground_distance_m: float, height_m: np.ndarray, density_m3: np.ndarray, *, hops: int = 1, radius_m: float = MEAN_EARTH_RADIUS_M) -> float:
    """Highest frequency [Hz] returned to ``ground_distance_m`` in ``hops`` hops (basic MUF, no magnetic field)."""
    half = 0.5 * ground_distance_m / (radius_m * hops)
    elevations = np.linspace(math.radians(0.1), 0.5 * np.pi - 1e-4, 1500)

    def reaches(f: float) -> bool:
        layers = _hf_layers(f, height_m, density_m3, radius_m)
        return bool(np.nanmin([_hop(*layers, e)[0] for e in elevations] + [np.inf]) <= half)

    lo = float(plasma_frequency(np.max(density_m3))) * 0.999
    hi = 6.0 * lo
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if reaches(mid) else (lo, mid)
    return lo
