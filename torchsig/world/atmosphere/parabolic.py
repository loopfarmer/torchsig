"""Wide-angle split-step Fourier parabolic equation (PE) for propagation over a curved, uneven Earth.

The PE is the reference model wherever rays fail: near and beyond the horizon, in ducts, and behind terrain. It marches
the field outwards in range with ``exp(i dx (sqrt(k^2 - p^2) - k))`` for diffraction (exact for a uniform medium at any
angle) and ``exp(i k dx (m - 1))`` for refraction, on the conformally flattened Earth ``z = a ln(1 + h/a)``,
``m = n (1 + h/a)`` (Levy, *Parabolic Equation Methods for Electromagnetic Wave Propagation*, IEE 2000).

Lower boundary: perfect conductor in horizontal polarisation (sine transform) or vertical polarisation (cosine
transform), or a lossy surface with the Leontovich impedance condition through the discrete mixed Fourier transform
(Dockery and Kuttler, IEEE Trans. Antennas Propag. 44(12), 1996). Terrain is a staircase: each step is
propagated above its own flat surface, and heights are rounded to the vertical grid (a few wavelengths).

Limits: one-way (no backscatter), two-dimensional (no sideways diffraction), and valid for rays within
``max_angle_rad`` of horizontal. Splitting refraction from diffraction leaves a phase error of about
``k * x * dm * angle^2 / 2``, with ``dm`` the mean of ``m`` along the ray less its mean over the computed heights: about
0.02 rad between direct and reflected ray at 3 GHz, 12 km and 5 degrees, negligible near the horizon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy.fft import dct, dst, next_fast_len
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.linalg import eigh_tridiagonal
from scipy.special import hankel1e

from torchsig.world.atmosphere.profile import MEAN_EARTH_RADIUS_M, RangeDependentProfile
from torchsig.world.contracts import C_LIGHT_MPS

if TYPE_CHECKING:
    from torchsig.world.atmosphere.profile import AtmosphereProfile, Duct

__all__ = ["DuctMode", "GroundSurface", "PropagationFactor", "duct_modes", "ground_permittivity", "propagation_factor"]

_LID = 2.5  # domain height over the height of interest; the rest is the absorbing layer
_EPS0 = 8.8541878128e-12
_REFINE = 4  # output levels per computed level: the march needs two per vertical wavelength, a cubic spline about eight
_GROUND = {"sea": (70.0, 5.0), "wet_ground": (30.0, 1e-2), "medium_ground": (15.0, 1e-3), "dry_ground": (3.0, 1e-4)}


@dataclass(frozen=True)
class GroundSurface:
    """Surface under the path. ``conductivity_s_m = inf`` is a perfect conductor."""

    relative_permittivity: float = 1.0
    conductivity_s_m: float = math.inf
    polarization: str = "horizontal"

    def __post_init__(self) -> None:
        """Validate."""
        if self.polarization not in {"horizontal", "vertical"}:
            raise ValueError("polarization is 'horizontal' or 'vertical'")
        if self.relative_permittivity < 1.0 or self.conductivity_s_m < 0.0:
            raise ValueError("need relative_permittivity >= 1 and conductivity_s_m >= 0")

    def alpha(self, frequency_hz: float) -> complex | None:
        """Leontovich coefficient in ``du/dz + alpha u = 0`` (time factor ``exp(-i w t)``); ``None`` for a perfect conductor."""
        if math.isinf(self.conductivity_s_m):
            return None
        w = 2.0 * math.pi * frequency_hz
        eps = complex(self.relative_permittivity, self.conductivity_s_m / (w * _EPS0))
        root = 1j * w / C_LIGHT_MPS * np.sqrt(eps - 1.0)
        return complex(root if self.polarization == "horizontal" else root / eps)


def ground_permittivity(kind: str, polarization: str = "horizontal") -> GroundSurface:
    """Typical VHF/UHF surface constants (sea, wet, medium and dry ground) in the spirit of ITU-R P.527.

    They are single round values; above about 1 GHz use :class:`GroundSurface` with the P.527 value for the frequency.
    """
    if kind not in _GROUND:
        raise ValueError(f"unknown ground {kind!r}; choose from {sorted(_GROUND)}")
    return GroundSurface(*_GROUND[kind], polarization)


@dataclass(frozen=True)
class PropagationFactor:
    """Complex field relative to free space on a (range, height) grid.

    ``factor[i, j]`` is the field at ``range_m[i]`` (arc along the surface) and ``height_m[j]`` (above mean sea level)
    divided by ``exp(-j 2 pi L / lambda) * (free-space amplitude at L)``, ``L`` being the straight-line distance. The sign
    convention is that of :mod:`torchsig.world.contracts` (delay is a NEGATIVE phase), so multiply a free-space path
    gain by it. Its phase includes the bulk tropospheric delay.
    """

    range_m: np.ndarray
    height_m: np.ndarray
    factor: np.ndarray
    frequency_hz: float
    source_height_m: float
    source_index: float = 1.0  # refractive index at the source, used to unwind the phase before interpolating

    def at(self, range_m: np.ndarray | float, height_m: np.ndarray | float) -> np.ndarray:
        """Interpolated factor at points inside the grid (spline of the complex field; raises outside)."""
        x, z = np.broadcast_arrays(np.asarray(range_m, dtype=np.float64), np.asarray(height_m, dtype=np.float64))
        tol = 1e-6 * self.range_m[-1]
        if np.any(x < self.range_m[0] - tol) or np.any(x > self.range_m[-1] + tol) or np.any(z < self.height_m[0] - 1e-6) or np.any(z > self.height_m[-1] + 1e-6):
            raise ValueError("point lies outside the computed propagation-factor grid")
        if self.range_m.size == 1:
            return CubicSpline(self.height_m, self.factor[0])(z)
        k = 2.0 * np.pi * self.frequency_hz / C_LIGHT_MPS * (self.source_index - 1.0)
        slow = self.factor * np.exp(1j * k * self.range_m)[:, None]
        re, im = (RectBivariateSpline(self.range_m, self.height_m, part, kx=min(3, self.range_m.size - 1), ky=3).ev(x.ravel(), z.ravel()) for part in (slow.real, slow.imag))
        return (re + 1j * im).reshape(x.shape) * np.exp(-1j * k * x)

    def loss_db(self) -> np.ndarray:
        """Extra loss relative to free space [dB] on the grid (negative where the field is stronger)."""
        return -20.0 * np.log10(np.maximum(np.abs(self.factor), 1e-15))


@njit(cache=True, nogil=True)
def _unmix(w: np.ndarray, r: complex, dz: float) -> np.ndarray:
    """Particular solution of ``u[m+1] + (1/r - r) u[m] - u[m-1] = 2 dz w[m]`` by one upward and one downward sweep."""
    n = w.size
    y, v = np.zeros(n, dtype=np.complex128), np.zeros(n, dtype=np.complex128)
    for m in range(1, n - 1):
        y[m] = r * y[m - 1] + 2.0 * dz * w[m]
    for m in range(n - 2, -1, -1):
        v[m] = r * (y[m] - v[m + 1])
    return v


class _Stepper:
    """Applies functions of the vertical operator ``-d^2/dz^2`` (with its boundary condition) to fields on a fixed grid."""

    def __init__(self, k: float, dz: float, n: int, ground: GroundSurface, frequency_hz: float) -> None:
        self.k, self.dz, self.n = k, dz, n
        self.alpha = ground.alpha(frequency_hz)
        self.neumann = self.alpha is None and ground.polarization == "vertical"
        self.p = np.pi * np.arange(n + 1) / (n * dz)
        if self.alpha is not None:
            s = self.alpha * dz
            r = np.sqrt(1.0 + s * s) - s
            self.r = complex(r if abs(r) < 1.0 else -1.0 / r)
            m = np.arange(n + 1)
            self.low, self.high = self.r**m, (-self.r) ** (n - m)  # the two solutions of the discrete boundary condition
            ends = np.ones(n + 1)
            ends[[0, -1]] = 0.5
            self.w_low, self.w_high = self.low * ends, self.high * ends
            self.gram = np.array([[self.w_low @ self.low, self.w_low @ self.high], [self.w_high @ self.low, self.w_high @ self.high]])
            self.p_ends = -1j * np.log(np.array([self.r, -self.r])) / dz

    def march(self, p: np.ndarray, dx: float) -> np.ndarray:
        """Spectral factor of one range step with the ``exp(i k dx)`` carrier removed."""
        root = np.sqrt(np.asarray(self.k**2 - p * p, dtype=np.complex128))
        return np.exp(1j * dx * (np.where(root.imag < 0.0, -root, root) - self.k))

    def apply(self, u: np.ndarray, spectrum: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Multiply the vertical spectrum of ``u[0..n]``; ``ends`` are the factors of the two boundary (surface-wave) terms."""
        if self.neumann:
            return dct(dct(u, type=1) * spectrum, type=1) / (2.0 * self.n)
        if self.alpha is None:
            out = np.zeros_like(u)
            out[1:-1] = dst(dst(u[1:-1], type=1) * spectrum[1:-1], type=1) / (2.0 * self.n)
            return out
        w = (u[2:] - u[:-2]) / (2.0 * self.dz) + self.alpha * u[1:-1]
        w = np.pad(dst(dst(w, type=1) * spectrum[1:-1], type=1) / (2.0 * self.n), 1)
        v = _unmix(w, self.r, self.dz)
        surface = np.array([self.w_low @ u, self.w_high @ u]) * ends
        b = np.linalg.solve(self.gram, surface - np.array([self.w_low @ v, self.w_high @ v]))
        return v + b[0] * self.low + b[1] * self.high

    def refined(self, u: np.ndarray) -> np.ndarray:
        """Band-limited interpolation to ``_REFINE`` times as many levels (perfect conductor only)."""
        many = _REFINE * self.n
        if self.neumann:
            return dct(np.pad(dct(u, type=1), (0, many - self.n)), type=1) / (2.0 * self.n)
        return np.pad(dst(np.pad(dst(u[1:-1], type=1), (0, many - self.n)), type=1) / (2.0 * self.n), 1)


def _taper(sin_angle: np.ndarray, sin_max: float) -> np.ndarray:
    """One up to the wanted angle, falling smoothly to zero just inside the grid's Nyquist angle.

    The surface wave has a complex wavenumber, and its factor must be the analytic continuation of the factors of the sine
    modes. Over a nearly lossless dielectric it propagates at the Brewster angle and has to cancel against them there.
    """
    x = (np.where(np.real(sin_angle) < 0.0, -sin_angle, sin_angle) / sin_max - 1.0) / 0.45
    falling = (np.real(x) > 0.0) & (np.real(x) < 1.0)
    return np.where(falling, np.cos(0.5 * np.pi * np.where(falling, x, 0.0)) ** 2, np.real(x) <= 0.0)


def _highest_turning_point(profile: AtmosphereProfile, height_m: float, earth_radius_m: float) -> float:
    """Greatest height from which a trapping layer returns rays to the heights below ``height_m`` (zero slope where M is equal)."""
    m = profile.n_units + 1e6 * profile.height_m / earth_radius_m
    below = profile.height_m <= height_m
    back = np.flatnonzero(m <= max(m[below].max(), np.interp(height_m, profile.height_m, m)))
    return float(profile.height_m[back[-1]])


def propagation_factor(
    profile: AtmosphereProfile | RangeDependentProfile,
    frequency_hz: float,
    source_height_m: float,
    ranges_m: np.ndarray,
    *,
    max_height_m: float = 1000.0,
    min_height_m: float = -math.inf,
    ground: GroundSurface | None = None,
    terrain_m: tuple[np.ndarray, np.ndarray] | None = None,
    max_angle_rad: float = math.radians(3.0),
    step_m: float = 200.0,
    earth_radius_m: float = MEAN_EARTH_RADIUS_M,
) -> PropagationFactor:
    """Propagation factor of an omnidirectional source over ranges of about 1-300 km.

    The result can be interpolated in height. To interpolate it in range, space ``ranges_m`` by at most an eighth of the
    range over which ``2 * h1 * h2 / range`` (reflected minus direct path) changes by a wavelength.

    ``source_height_m`` and ``max_height_m`` are above mean sea level, like the profile, whose first level is the
    surface; levels below ``min_height_m`` are left out of the result to save memory. ``terrain_m`` is ``(range_m, height_m)`` of the ground, never below that surface. ``ground`` defaults to a
    perfect conductor in horizontal polarisation, a good model of sea or land at grazing angles above ~300 MHz.

    Energy leaving at more than ``max_angle_rad`` is discarded, so results hold beyond roughly
    ``height / tan(max_angle_rad)`` from the source. The cost grows as frequency * angle * height * range.
    """
    ground = ground or GroundSurface()
    medium = profile if isinstance(profile, RangeDependentProfile) else RangeDependentProfile((0.0,), (profile,))
    base, sky = float(medium.profiles[0].height_m[0]), min(float(p.height_m[-1]) for p in medium.profiles)
    ranges = np.atleast_1d(np.asarray(ranges_m, dtype=np.float64))
    if ranges[0] <= 0.0 or np.any(np.diff(ranges) <= 0.0) or step_m <= 0.0:
        raise ValueError("ranges_m must be positive and increase strictly, and step_m must be positive")
    if not 0.0 < max_angle_rad <= math.radians(30.0):
        raise ValueError("max_angle_rad must be in (0, 30] degrees")
    terrain_x, terrain_h = (np.array([0.0, ranges[-1]]), np.full(2, base)) if terrain_m is None else (np.asarray(v, dtype=np.float64) for v in terrain_m)
    if np.any(np.diff(terrain_x) <= 0.0) or terrain_x[0] > 0.0 or terrain_x[-1] < ranges[-1] or np.any(terrain_h < base):
        raise ValueError("terrain must cover the whole path with increasing range and stay at or above the profile surface")

    def flat(h: np.ndarray | float) -> np.ndarray:
        return earth_radius_m * np.log1p(np.asarray(h) / earth_radius_m)

    k = 2.0 * np.pi * frequency_hz / C_LIGHT_MPS
    datum = flat(np.interp(0.0, terrain_x, terrain_h))
    source = float(flat(source_height_m) - datum)
    scale = (earth_radius_m / (2.0 * k * k)) ** (1.0 / 3.0)  # diffraction height scale
    used = max(max_height_m, source_height_m)
    turn = max(_highest_turning_point(p, used, earth_radius_m) for p in medium.profiles)
    top = max(float(flat(max(used, turn + 5.0 * scale)) - flat(terrain_h.min())), 20.0 * scale)  # keeps the lid out of ducts and deep shadow
    # Rays steepen by the Earth's curvature on their way to the lid, so the grid must resolve more than the launch angle.
    sin_grid = math.sin(min(math.hypot(max_angle_rad, math.sqrt(2.0 * _LID * top / earth_radius_m)), 0.6))
    # The mixed transform takes d/dz by central differences, so an impedance surface needs several points per wavelength.
    dz = np.pi / ((1.5 if ground.alpha(frequency_hz) is None else 6.0) * k * sin_grid)
    if source < 0.1 * dz:
        raise ValueError(f"the source must be at least {0.1 * dz:.2g} m above the local ground")
    node = math.ceil(source / dz)
    dz = source / node  # puts the source exactly on a grid level
    n = next_fast_len(max(math.ceil(_LID * top / dz), 256))
    if earth_radius_m * math.expm1((float(flat(terrain_h.max())) + n * dz) / earth_radius_m) > sky:
        raise ValueError("the computation domain reaches above the profile; lower max_height_m or extend the profile")
    index = 1.0 + 1e-6 * float(medium.refractivity_at(0.0, np.array(source_height_m)))
    # Splitting errors scale with m - m_ref, so the reference is the mean m of the heights in use.
    inside = np.linspace(base, used, 101)
    reference = 1.0 + float(np.mean(inside / earth_radius_m + 1e-6 * medium.refractivity_at(0.0, inside)))
    stepper = _Stepper(k * reference, dz, n, ground, frequency_hz)
    window = _taper(stepper.p / k, sin_grid)

    def shift_at(x: float) -> int:
        return round((float(flat(np.interp(x, terrain_x, terrain_h))) - float(datum)) / dz)

    # A line source filtered to the wanted angles; without boundaries its field is exactly (k/2) H0(k r) at those angles.
    def launch(p: np.ndarray) -> np.ndarray:
        cos_squared = 1.0 - (p / k) ** 2
        return _taper(p / k, math.sin(max_angle_rad)) / np.sqrt(np.where(np.real(cos_squared) > 1e-3, cos_squared, 1e-3))  # noqa: PLR2004

    u = np.zeros(n + 1, dtype=np.complex128)
    u[node] = 1.0 / dz
    u = stepper.apply(u, launch(stepper.p), np.zeros(2) if stepper.alpha is None else launch(stepper.p_ends))

    free = 1.0 / _LID
    depth = np.clip((np.arange(n + 1) / n - free) / (1.0 - free), 0.0, 1.0)
    absorb = 24.0 * math.tan(max_angle_rad) / ((1.0 - free) * n * dz) * depth**3  # 100 dB round trip at the steepest angle
    lowest = min(shift_at(x) for x in np.concatenate([terrain_x[(terrain_x >= 0.0) & (terrain_x <= ranges[-1])], [0.0, ranges[-1]]]))
    fine = _REFINE if stepper.alpha is None else 1  # the impedance grid is already fine
    highest = math.ceil((float(flat(max_height_m)) - float(datum)) / dz)
    if max_height_m > min_height_m > -math.inf:
        lowest = max(lowest, math.floor((float(flat(min_height_m)) - float(datum)) / dz) - 2)
    levels = datum + dz / fine * np.arange(fine * lowest, fine * highest + 1)
    height = earth_radius_m * np.expm1(levels / earth_radius_m)
    rows, shift, state = np.zeros((ranges.size, levels.size), dtype=np.complex128), 0, None
    for row, (begin, end) in enumerate(zip(np.concatenate([[0.0], ranges[:-1]]), ranges, strict=True)):
        count = math.ceil((end - begin) / step_m - 1e-9)
        dx = (end - begin) / count
        for j in range(count):
            x = begin + (j + 0.5) * dx
            if shift_at(x) != shift:
                moved = np.zeros_like(u)
                up = shift_at(x) - shift
                if abs(up) <= n:
                    moved[max(-up, 0) : n + 1 - max(up, 0)] = u[max(up, 0) : n + 1 - max(-up, 0)]
                u, shift, state = moved, shift + up, None
            if state != dx or len(medium.profiles) > 1:
                z = datum + dz * (np.arange(n + 1) + shift)
                n_units = medium.refractivity_at(x, np.clip(earth_radius_m * np.expm1(z / earth_radius_m), base, sky))
                excess = np.expm1(z / earth_radius_m) + 1e-6 * n_units * np.exp(z / earth_radius_m)  # m - 1
                half = np.exp((0.5j * k * excess - 0.5 * absorb) * dx)
                spectrum = stepper.march(stepper.p, dx) * window
                ends = np.zeros(2) if stepper.alpha is None else stepper.march(stepper.p_ends, dx) * _taper(stepper.p_ends / k, sin_grid)
                state = dx
            u = half * stepper.apply(half * u, spectrum, ends)
        r1, r2 = earth_radius_m + source_height_m, earth_radius_m + height
        dist = np.sqrt((r2 - r1) ** 2 + 4.0 * r1 * r2 * math.sin(0.5 * end / earth_radius_m) ** 2)
        a = fine * (shift - lowest)
        bottom, end_level = max(a, 0), min(fine * n + 1 + a, levels.size)
        rows[row, bottom:end_level] = (u if fine == 1 else stepper.refined(u))[bottom - a : end_level - a]
        rows[row] *= np.exp(1j * k * (end - dist)) / (0.5 * k * hankel1e(0, k * dist))
    return PropagationFactor(ranges, height, rows.conj(), float(frequency_hz), float(source_height_m), index)


@dataclass(frozen=True)
class DuctMode:
    """One trapped mode of a duct (range-independent, horizontal polarisation over a conducting surface)."""

    number: int
    phase_index: float  # beta / k along the surface arc
    group_index: float  # c / group velocity along the surface arc
    height_m: np.ndarray
    shape: np.ndarray  # unit-energy height function [m^-1/2]

    def delay_s(self, ground_range_m: float) -> float:
        """Group delay of the mode over a ground range."""
        return self.group_index * ground_range_m / C_LIGHT_MPS


def duct_modes(profile: AtmosphereProfile, duct: Duct, frequency_hz: float, *, points: int = 4000) -> list[DuctMode]:
    """Trapped modes of one duct from :func:`~torchsig.world.atmosphere.profile.find_ducts`, fastest-decaying last.

    Finite-difference solution of ``phi'' + k^2 m^2 phi = beta^2 phi`` with ``m`` held at its value at the duct top outside
    the duct, so leakage through the lid is ignored: a mode may be listed down to about two thirds of the duct's
    ``min_frequency_hz``, where it is really lossy. The spread of ``delay_s`` over the modes is the duct's multipath spread.
    """
    k = 2.0 * np.pi * frequency_hz / C_LIGHT_MPS
    margin = 3.0 * duct.thickness_m
    z = np.linspace(duct.base_m - (margin if duct.kind == "elevated" else 0.0), duct.top_m + margin, points)
    m = 1e-6 * np.interp(np.clip(z, duct.base_m, duct.top_m), profile.height_m, profile.m_units)
    dz = z[1] - z[0]
    if 0.5 * dz * k * math.sqrt(2.0 * (m.max() - m.min())) > 0.5:  # noqa: PLR2004 - several points per vertical wavelength
        raise ValueError("too few points for this frequency; increase points")
    square = 2.0 * m + m * m  # m^2 - 1
    inner = slice(1, -1)
    lowest = k * k * (2.0 * m[-1] + m[-1] ** 2)
    values, vectors = eigh_tridiagonal(k * k * square[inner] - 2.0 / dz**2, np.full(points - 3, 1.0 / dz**2), select="v", select_range=(lowest, k * k * square.max()))
    modes = []
    for i, j in enumerate(range(values.size)[::-1]):
        beta = k * math.sqrt(1.0 + values[j] / k**2)
        phi = np.pad(vectors[:, j], 1) / math.sqrt(dz)
        modes.append(DuctMode(i + 1, beta / k, k * float(np.sum((1.0 + square) * phi**2) * dz) / beta, z, phi))
    return modes
