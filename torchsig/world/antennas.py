"""Antenna patterns with full vector polarisation, array geometries and attitudes.

Conventions
-----------
* Body and antenna frames are x forward, y left, z up. **Directional antennas have their boresight on +x**; dipoles, and
  Yagi elements, lie along z. Yaw is a heading (clockwise from north), pitch is nose up, roll is right side down, so
  ``FixedAttitude(pitch_deg=90)`` looks at the zenith and ``FixedAttitude(pitch_deg=-90)`` at the nadir.
* ``antenna.field(d, f)`` is the complex far-field vector ``e(d)`` radiated towards unit vectors ``d`` (time convention
  ``exp(+j*w*t)``), scaled so that ``|e|^2`` is the realised gain. It is transverse to ``d``. By reciprocity the port-to-port
  amplitude of a link is ``lambda / (4 pi r) * e_rx(-k) . e_tx(k)`` with a plain, unconjugated dot product
  (Balanis, Antenna Theory, section 2.15). Polarisation mismatch in any geometry is therefore just a 3-D dot product.
* Jones pairs ``(h, v)`` refer to ``H = z x d`` and ``V = d x H``, for which ``H x V = d``. IEEE right-hand circular is
  ``(1, -j) / sqrt(2)``. Two identical slant antennas facing each other are cross-polarised, as in reality.

All antennas are lossless and matched unless an efficiency is given.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import j1

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import az_el_from_enu, ecef_to_lla, enu_rotation, unit

if TYPE_CHECKING:
    from torchsig.world.contracts import Trajectory

__all__ = [
    "Antenna",
    "ArrayGeometry",
    "Attitude",
    "AxialHelix",
    "CrossedDipole",
    "Dipole",
    "FixedAttitude",
    "Isotropic",
    "Mounted",
    "ParabolicDish",
    "PatchElement",
    "PhasedArray",
    "QuadrifilarHelix",
    "SwingAttitude",
    "TabulatedAntenna",
    "TrackingAttitude",
    "VelocityAttitude",
    "Yagi",
    "body_az_el",
    "body_rotation",
    "field_from_jones",
    "gain_dbi",
    "jones_from_field",
    "mean_gain",
    "polarization_jones",
    "sector_panel",
    "transverse_basis",
]

_XYZ = 3
_X, _Y, _Z = np.eye(_XYZ)
_ISO_AXIS = np.sqrt(np.array([1.0, 2.0, 3.0]) / 6.0)  # opposite the phase singularity of circular isotropic antennas
_ENU_TO_FLU = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # north/east/up read as forward/right/up
_R2 = math.sqrt(0.5)
_POLARIZATIONS: dict[str, tuple[complex, complex]] = {
    "H": (1.0, 0.0),
    "V": (0.0, 1.0),
    "+45": (_R2, _R2),
    "-45": (-_R2, _R2),
    "RHCP": (_R2, -1j * _R2),
    "LHCP": (_R2, 1j * _R2),
}


def polarization_jones(name: str) -> np.ndarray:
    """Unit Jones pair ``(h, v)`` of ``"H"``, ``"V"``, ``"+45"``, ``"-45"``, ``"RHCP"`` or ``"LHCP"``."""
    if name not in _POLARIZATIONS:
        raise ValueError(f"unknown polarization {name!r}; choose from {sorted(_POLARIZATIONS)}")
    return np.array(_POLARIZATIONS[name], dtype=np.complex128)


def transverse_basis(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors ``(H, V)`` transverse to ``directions`` ``(N, 3)`` (``H = y`` where the direction is +/-z)."""
    d = np.asarray(directions, dtype=np.float64)
    h = np.stack([-d[..., 1], d[..., 0], np.zeros_like(d[..., 0])], axis=-1)
    n = np.linalg.norm(h, axis=-1, keepdims=True)
    h = np.where(n > 1e-12, h / np.maximum(n, 1e-12), _Y)  # noqa: PLR2004
    return h, np.cross(d, h)


def field_from_jones(directions: np.ndarray, jones: np.ndarray) -> np.ndarray:
    """3-D field from Jones pairs ``(..., 2)`` given in :func:`transverse_basis`."""
    h, v = transverse_basis(directions)
    j = np.asarray(jones)
    return j[..., :1] * h + j[..., 1:] * v


def jones_from_field(directions: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Jones pairs ``(..., 2)`` of 3-D fields in :func:`transverse_basis`."""
    h, v = transverse_basis(directions)
    return np.stack([np.sum(field * h, axis=-1), np.sum(field * v, axis=-1)], axis=-1)


def gain_dbi(field: np.ndarray) -> np.ndarray:
    """Total (both polarisations) gain in dBi of field vectors ``(..., 3)``."""
    return 10.0 * np.log10(np.maximum(np.sum(np.abs(field) ** 2, axis=-1), 1e-30))


def _transport(axis: np.ndarray, d: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Carry ``vec`` (transverse to ``axis``) to directions ``d`` by the shortest rotation: Ludwig's third definition."""
    s = 1.0 + d @ axis
    k = np.divide(d @ vec, s, out=np.zeros(d.shape[0], dtype=np.complex128), where=s > 1e-12)  # noqa: PLR2004
    return vec - k[:, None] * (axis + d)


def _boresight_field(d: np.ndarray, polarization: str, co: np.ndarray, cross: np.ndarray | float = 0.0) -> np.ndarray:
    """Field of a +x boresight antenna from real co- and cross-polar amplitudes in the Ludwig-3 basis."""
    h, v = polarization_jones(polarization)
    out = _transport(_X, d, h * _Y + v * _Z) * np.asarray(co)[:, None]
    if np.any(cross):
        out = out + _transport(_X, d, -np.conj(v) * _Y + np.conj(h) * _Z) * np.broadcast_to(cross, d.shape[:1])[:, None]
    return out


def _off_axis_rad(d: np.ndarray) -> np.ndarray:
    return np.arctan2(np.hypot(d[:, 1], d[:, 2]), d[:, 0])


def mean_gain(antenna: Antenna, freq_hz: float, n_theta: int = 181) -> float:
    """Sphere-averaged gain by quadrature: 1 for a lossless antenna (energy conservation)."""
    c, w = np.polynomial.legendre.leggauss(n_theta)
    phi = np.arange(2 * n_theta) * (np.pi / n_theta)
    cc, pp = np.meshgrid(c, phi, indexing="ij")
    s = np.sqrt(1.0 - cc**2)
    # polar axis on x, the boresight, where narrow beams need the dense Gauss-Legendre nodes
    d = np.stack([cc, s * np.cos(pp), s * np.sin(pp)], axis=-1).reshape(-1, _XYZ)
    g = np.sum(np.abs(antenna.field(d, freq_hz)) ** 2, axis=-1).reshape(cc.shape)
    return float(0.5 * w @ g.mean(axis=1))


class Antenna(Protocol):
    """Radiation pattern in the antenna frame."""

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:
        """Complex field ``(N, 3)`` radiated towards unit vectors ``directions`` ``(N, 3)``; ``|field|^2`` is gain."""
        ...


@dataclass(frozen=True)
class Isotropic:
    """0 dBi in every direction with a fixed polarisation: a book-keeping device, not a realisable antenna.

    RHCP against RHCP has no polarisation loss in any geometry, which makes the default a "pattern-free" link. A circular
    field cannot have a smooth phase over the whole sphere; the singular direction is put off every principal axis, 45 deg
    below the body horizon at azimuth 125 deg, so that overhead passes and level or vertical links are free of phase winding.
    Linear polarisations are undefined at +/-z, so do not use them for a source that passes exactly overhead.
    """

    polarization: str = "RHCP"

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        jones = polarization_jones(self.polarization)
        return _transport(_ISO_AXIS, d, field_from_jones(_ISO_AXIS, jones)) if self.polarization.endswith("CP") else field_from_jones(d, jones)


def _dipole_vector(axis: np.ndarray, d: np.ndarray, half_len_rad: float) -> np.ndarray:
    """``F(theta) * theta_hat`` pointing towards ``axis`` for a centre-fed dipole with sinusoidal current (Balanis 4-62)."""
    c = d @ axis
    s2 = 1.0 - c * c
    f = np.divide(np.cos(half_len_rad * c) - math.cos(half_len_rad), s2, out=np.zeros_like(c), where=s2 > 1e-12)  # noqa: PLR2004
    return f[:, None] * (axis - c[:, None] * d)


def _dipole_mean_square(half_len_rad: float) -> float:
    c, w = np.polynomial.legendre.leggauss(128)
    return float(0.5 * w @ ((np.cos(half_len_rad * c) - math.cos(half_len_rad)) ** 2 / (1.0 - c * c)))


@dataclass(frozen=True)
class Dipole:
    """Thin centre-fed dipole along z, ``length_wavelengths`` long at every frequency (0.5 gives 2.15 dBi)."""

    length_wavelengths: float = 0.5

    def __post_init__(self) -> None:
        """Validate length."""
        if not 0.0 < self.length_wavelengths <= 1.5:  # noqa: PLR2004
            raise ValueError("length_wavelengths must be in (0, 1.5]")

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        x = math.pi * self.length_wavelengths
        return _dipole_vector(_Z, np.asarray(directions, dtype=np.float64), x) / math.sqrt(_dipole_mean_square(x)) + 0j


@dataclass(frozen=True)
class CrossedDipole:
    """Turnstile: half-wave dipoles along y and z in phase quadrature (2.15 dBic on +/-x).

    It radiates ``handedness`` along +x, the OPPOSITE hand along -x and linear polarisation in the y-z plane. No reflector.
    """

    handedness: Literal["RHCP", "LHCP"] = "RHCP"

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        h, v = polarization_jones(self.handedness)
        x = 0.5 * math.pi
        return (h * _dipole_vector(_Y, d, x) + v * _dipole_vector(_Z, d, x)) / math.sqrt(_dipole_mean_square(x))


@dataclass(frozen=True)
class PatchElement:
    """3GPP TR 38.901 Table 7.3-1 element: parabolic cuts of ``beamwidth_*_deg`` with side-lobe floors, 8 dBi peak.

    The table fixes the gain by convention, so the pattern does not integrate exactly to unity. Polarisation follows
    Ludwig-3, which equals the table's constant-polarisation model 2 in both principal planes and stays regular when the
    element looks up. ``xpd_db`` adds an in-phase orthogonal leakage; ``None`` means none.
    """

    peak_gain_dbi: float = 8.0
    beamwidth_az_deg: float = 65.0
    beamwidth_el_deg: float = 65.0
    front_to_back_db: float = 30.0
    side_lobe_el_db: float = 30.0
    downtilt_deg: float = 0.0
    polarization: str = "V"
    xpd_db: float | None = None

    def __post_init__(self) -> None:
        """Validate beamwidths."""
        if min(self.beamwidth_az_deg, self.beamwidth_el_deg) <= 0.0:
            raise ValueError("beamwidths must be positive")

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        el = np.degrees(np.arcsin(np.clip(d[:, 2], -1.0, 1.0))) + self.downtilt_deg
        a_el = np.minimum(12.0 * (el / self.beamwidth_el_deg) ** 2, self.side_lobe_el_db)
        a_az = np.minimum(12.0 * (az / self.beamwidth_az_deg) ** 2, self.front_to_back_db)
        amp = 10.0 ** ((self.peak_gain_dbi - np.minimum(a_el + a_az, self.front_to_back_db)) / 20.0)
        eps = 0.0 if self.xpd_db is None else 10.0 ** (-self.xpd_db / 20.0)
        amp = amp / math.sqrt(1.0 + eps * eps)
        return _boresight_field(d, self.polarization, amp, eps * amp)


def sector_panel(*, peak_gain_dbi: float = 14.0, beamwidth_az_deg: float = 70.0, beamwidth_el_deg: float = 15.0, downtilt_deg: float = 6.0, polarization: str = "V") -> PatchElement:
    """Cellular/broadcast sector panel: the 3GPP parabolic form with 20 dB floors (typical, not a specific product)."""
    return PatchElement(peak_gain_dbi, beamwidth_az_deg, beamwidth_el_deg, 20.0, 20.0, downtilt_deg, polarization)


@dataclass(frozen=True)
class QuadrifilarHelix:
    """Resonant quadrifilar helix: cardioid ``((1 + cos)/2)^exponent`` hemispherical beam on +x.

    ``exponent = 1`` is the ideal half-turn half-wave volute (Kilgus, IEEE Trans. AP-17, 1969, pp. 349-351), 4.77 dBic
    without cross-polar loss. Real antennas leak the opposite hand; here that is a direction-independent field ``xpd_db``
    below the boresight peak, so the axial ratio degrades towards the horizon and the back lobe is cross-handed. That
    leakage shape is a simplification.
    """

    handedness: Literal["RHCP", "LHCP"] = "RHCP"
    xpd_db: float = 20.0
    exponent: float = 1.0

    def __post_init__(self) -> None:
        """Validate the beam exponent."""
        if self.exponent <= 0.0:
            raise ValueError("exponent must be positive")

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        eps2 = 10.0 ** (-self.xpd_db / 10.0)
        peak = 1.0 / math.sqrt(1.0 / (2.0 * self.exponent + 1.0) + eps2)  # unit mean gain over the sphere
        co = peak * np.clip(0.5 * (1.0 + d[:, 0]), 0.0, 1.0) ** self.exponent
        return _boresight_field(d, self.handedness, co, peak * math.sqrt(eps2))


@dataclass(frozen=True)
class ParabolicDish:
    """Circular reflector on +x with peak gain ``efficiency * (pi D / lambda)^2``.

    ``pattern="airy"``: uniformly lit aperture, ``2 J1(u)/u`` with an obliquity factor, i.e. true nulls and -17.6 dB first
    side lobe. ``pattern="s465"``: main lobe ``Gmax - 2.5e-3 (D phi / lambda)^2`` dB (Radio Regulations Appendix 8 form)
    down to the ITU-R S.465-6 side-lobe envelope ``32 - 25 log10(phi)`` dBi, -10 dBi beyond 48 deg. The envelope is an
    upper bound for interference studies, has no phase information, and is specified for 2-31 GHz.
    """

    diameter_m: float
    efficiency: float = 0.65
    polarization: str = "RHCP"
    pattern: Literal["airy", "s465"] = "airy"
    xpd_db: float = 30.0

    def __post_init__(self) -> None:
        """Validate aperture."""
        if self.diameter_m <= 0.0 or not 0.0 < self.efficiency <= 1.0:
            raise ValueError("diameter_m must be positive and efficiency in (0, 1]")
        if self.pattern not in ("airy", "s465"):
            raise ValueError("pattern must be 'airy' or 's465'")

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        d_wl = self.diameter_m * freq_hz / C_LIGHT_MPS
        if d_wl < 1.0:
            raise ValueError("dish smaller than one wavelength; use another antenna model")
        peak = math.sqrt(self.efficiency) * math.pi * d_wl
        if self.pattern == "airy":
            u = math.pi * d_wl * np.hypot(d[:, 1], d[:, 2])
            amp = peak * np.where(u > 1e-6, 2.0 * j1(u) / np.maximum(u, 1e-6), 1.0) * 0.5 * (1.0 + d[:, 0])  # noqa: PLR2004
        else:
            phi = np.degrees(_off_axis_rad(d))
            phi_min = max(1.0, 100.0 / d_wl) if d_wl >= 50.0 else max(2.0, 114.0 * d_wl**-1.09)  # noqa: PLR2004
            env = np.where(phi < 48.0, 32.0 - 25.0 * np.log10(np.maximum(phi, phi_min)), -10.0)  # noqa: PLR2004
            g_db = np.maximum(20.0 * math.log10(peak) - 2.5e-3 * (d_wl * phi) ** 2, env)
            amp = 10.0 ** (g_db / 20.0)
        eps = 10.0 ** (-self.xpd_db / 20.0)
        amp = amp / math.sqrt(1.0 + eps * eps)
        return _boresight_field(d, self.polarization, amp, eps * amp)


@dataclass(frozen=True)
class AxialHelix:
    """Axial-mode helix on +x (Kraus): Hansen-Woodyard end-fire array of ``turns`` cosine elements.

    Peak directivity is integrated from the pattern, which is more conservative than Kraus's ``15 N C^2 S``. On-axis axial
    ratio is ``(2N + 1) / 2N``. Dimensions are in wavelengths and scale with frequency (0.75 < C < 1.33 in reality).
    """

    turns: int = 10
    handedness: Literal["RHCP", "LHCP"] = "RHCP"
    circumference_wavelengths: float = 1.0
    pitch_deg: float = 13.0

    def __post_init__(self) -> None:
        """Validate the axial-mode range."""
        if self.turns < 3 or not 0.75 <= self.circumference_wavelengths <= 1.33:  # noqa: PLR2004
            raise ValueError("axial mode needs at least 3 turns and a circumference of 0.75 to 1.33 wavelengths")

    def _shape(self, c: np.ndarray) -> np.ndarray:
        n = self.turns
        spacing = self.circumference_wavelengths * math.tan(math.radians(self.pitch_deg))
        half_psi = math.pi * (spacing * (1.0 - c) + 0.5 / n)
        return math.sin(0.5 * math.pi / n) * np.sin(n * half_psi) / np.sin(half_psi) * c

    @cached_property
    def _peak(self) -> float:
        c, w = np.polynomial.legendre.leggauss(512)
        return 1.0 / math.sqrt(0.5 * float(w @ self._shape(c) ** 2))

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        eps = 1.0 / (4.0 * self.turns + 1.0)  # (AR - 1) / (AR + 1)
        amp = self._peak * self._shape(d[:, 0]) / math.sqrt(1.0 + eps * eps)
        return _boresight_field(d, self.handedness, amp, eps * amp)


@dataclass(frozen=True)
class Yagi:
    """Yagi-Uda array firing along +x with elements along z, solved by the induced-EMF method.

    Element currents are sinusoidal (Balanis, Antenna Theory, chapters 8 and 10); parasitic currents follow from the mutual
    impedances. The sinusoidal approximation reads up to 1 dB below measurement for long arrays. ``lengths``/``positions`` are
    in wavelengths, reflector first, then the driven element. The default is the 0.8-wavelength five-element design of NBS
    Technical Note 688, Table 1 (measured 9.2 dBd). No boom, no loss.
    """

    lengths: tuple[float, ...] = (0.482, 0.47, 0.428, 0.424, 0.428)
    positions: tuple[float, ...] = (-0.2, 0.0, 0.2, 0.4, 0.6)
    element_diameter: float = 0.0085

    def __post_init__(self) -> None:
        """Validate the element table."""
        if len(self.lengths) != len(self.positions) or len(self.lengths) < 2:  # noqa: PLR2004
            raise ValueError("lengths and positions need the same number (>= 2) of elements")
        if np.any(np.diff(self.positions) <= self.element_diameter):
            raise ValueError("positions must increase by more than the element diameter")

    @cached_property
    def impedance_ohm(self) -> np.ndarray:
        """Mutual-impedance matrix referred to the current maxima."""
        h = 0.5 * np.asarray(self.lengths)
        x = np.asarray(self.positions)
        k = 2.0 * math.pi
        node, weight = np.polynomial.legendre.leggauss(400)
        z = 0.5 * h[:, None] * (node + 1.0)  # upper half of the observing element; the integrand is even in z
        cur = np.sin(k * (h[:, None] - z)) * (0.5 * h[:, None] * weight) * 2.0
        rho = np.abs(x[:, None] - x[None, :]) + np.eye(len(h)) * 0.5 * self.element_diameter
        zz, hh, rr = z[:, None, :], h[None, :, None], rho[:, :, None]

        def green(dz: np.ndarray) -> np.ndarray:
            r = np.hypot(rr, dz)
            return np.exp(-1j * k * r) / r

        kernel = green(zz - hh) + green(zz + hh) - 2.0 * np.cos(k * hh) * green(zz)
        m = 30j * np.sum(cur[:, None, :] * kernel, axis=-1)
        return 0.5 * (m + m.T)

    @cached_property
    def currents(self) -> np.ndarray:
        """Element current maxima for a unit driven current."""
        z = self.impedance_ohm
        parasitic = np.arange(len(self.lengths)) != 1
        out = np.ones(len(self.lengths), dtype=np.complex128)
        out[parasitic] = np.linalg.solve(z[np.ix_(parasitic, parasitic)], -z[parasitic, 1])
        return out

    def _pattern(self, d: np.ndarray) -> np.ndarray:
        return sum(i * np.exp(2j * np.pi * x * d[:, 0])[:, None] * _dipole_vector(_Z, d, math.pi * length) for i, x, length in zip(self.currents, self.positions, self.lengths, strict=True))

    @cached_property
    def _scale(self) -> float:
        # |E| r = 60 |I F|, so gain = 4 pi r^2 |E|^2 / (240 pi P) with P = Re(I^H Z I) / 2 for peak currents
        p = 0.5 * float(np.real(np.conj(self.currents) @ self.impedance_ohm @ self.currents))
        return math.sqrt(60.0 / p)

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        return self._scale * self._pattern(np.asarray(directions, dtype=np.float64))


@dataclass(frozen=True)
class TabulatedAntenna:
    """Measured or simulated pattern on a regular grid, bilinear in the complex Jones pair.

    ``azimuth_deg`` (clockwise from boresight seen from above, ascending, spanning less than or exactly 360 deg) and
    ``elevation_deg`` (ascending) index ``jones`` ``(n_el, n_az, 2)`` in :func:`transverse_basis`. Directions outside the
    elevation grid, or in an azimuth gap wider than twice the largest grid step, raise.
    """

    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    jones: np.ndarray

    def __post_init__(self) -> None:
        """Validate the grid and close it in azimuth."""
        az, el, j = np.asarray(self.azimuth_deg, float), np.asarray(self.elevation_deg, float), np.asarray(self.jones, np.complex128)
        if j.shape != (el.size, az.size, 2):
            raise ValueError(f"jones must have shape ({el.size}, {az.size}, 2)")
        if az.size < 2 or np.any(np.diff(az) <= 0.0) or np.any(np.diff(el) <= 0.0) or az[-1] - az[0] > 360.0:  # noqa: PLR2004
            raise ValueError("grids must be strictly ascending and span at most 360 deg of azimuth")
        gap = 360.0 - (az[-1] - az[0])
        if gap > 2.0 * np.diff(az).max():
            raise ValueError("azimuth grid must cover the full circle")
        if gap > 0.0:
            az, j = np.append(az, az[0] + 360.0), np.concatenate([j, j[:, :1]], axis=1)
        object.__setattr__(self, "_interp", RegularGridInterpolator((el, az), j))
        object.__setattr__(self, "_az0", float(az[0]))

    @classmethod
    def from_gain(cls, azimuth_deg: np.ndarray, elevation_deg: np.ndarray, gain_dbi_table: np.ndarray, polarization: str = "V") -> TabulatedAntenna:
        """Build from a gain table ``(n_el, n_az)`` in dBi with one constant polarisation and no phase."""
        amp = 10.0 ** (np.asarray(gain_dbi_table, dtype=np.float64) / 20.0)
        return cls(azimuth_deg, elevation_deg, amp[..., None] * polarization_jones(polarization))

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:  # noqa: ARG002
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        az, el = body_az_el(d)
        az_deg = self._az0 + np.mod(np.degrees(az) - self._az0, 360.0)
        return field_from_jones(d, self._interp(np.stack([np.degrees(el), az_deg], axis=-1)))


@dataclass(frozen=True)
class ArrayGeometry:
    """Element phase centres ``(M, 3)`` in the body frame (metres), relative to the platform reference point."""

    positions_m: np.ndarray

    def __post_init__(self) -> None:
        """Validate shape."""
        p = np.asarray(self.positions_m, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != _XYZ:  # noqa: PLR2004
            raise ValueError("positions_m must have shape (M, 3)")
        object.__setattr__(self, "positions_m", p)

    @classmethod
    def ula(cls, n: int, spacing_m: float) -> ArrayGeometry:
        """Uniform line along the body y axis, centred; broadside is +x and element 0 is rightmost."""
        y = (np.arange(n) - 0.5 * (n - 1)) * spacing_m
        return cls(np.stack([np.zeros(n), y, np.zeros(n)], axis=-1))

    @classmethod
    def uca(cls, n: int, radius_m: float) -> ArrayGeometry:
        """Horizontal circle; element 0 forward, then clockwise seen from above."""
        a = 2.0 * np.pi * np.arange(n) / n
        return cls(np.stack([radius_m * np.cos(a), -radius_m * np.sin(a), np.zeros(n)], axis=-1))

    @classmethod
    def upa(cls, n_horizontal: int, n_vertical: int, spacing_m: float) -> ArrayGeometry:
        """Uniform panel in the y-z plane facing +x, vertical index fastest."""
        y, z = np.meshgrid(np.arange(n_horizontal) - 0.5 * (n_horizontal - 1), np.arange(n_vertical) - 0.5 * (n_vertical - 1), indexing="ij")
        return cls(np.stack([np.zeros(y.size), y.ravel() * spacing_m, z.ravel() * spacing_m], axis=-1))

    def element_delays(self, towards_source: np.ndarray, range_m: np.ndarray | float = np.inf) -> np.ndarray:
        """Arrival delay ``(K, M)`` of each element relative to the reference point, wavefront curvature included.

        ``towards_source`` ``(K, 3)`` are body-frame unit vectors. Exact for a point source at ``range_m``.
        """
        u = np.asarray(towards_source, dtype=np.float64)
        q = np.broadcast_to(1.0 / np.asarray(range_m, dtype=np.float64), u.shape[:1])[:, None]
        p = self.positions_m
        rel = np.linalg.norm(u[:, None, :] - q[..., None] * p, axis=-1)
        return (q * np.sum(p * p, axis=-1) - 2.0 * u @ p.T) / ((rel + 1.0) * C_LIGHT_MPS)


@dataclass(frozen=True)
class PhasedArray:
    """Beam formed by identical, uncoupled elements with phase shifters, steered in the body frame.

    Phases are set at ``design_freq_hz``; other frequencies squint like real phase-shifter arrays. ``None`` re-phases at every
    frequency (true time delay). ``taper`` holds real amplitude weights. Gain is element gain times ``|sum w|^2 / sum w^2``,
    which overstates the directivity when elements are closer than about half a wavelength.
    """

    element: Antenna
    geometry: ArrayGeometry
    steer_az_deg: float = 0.0
    steer_el_deg: float = 0.0
    design_freq_hz: float | None = None
    taper: np.ndarray | None = None

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:
        """See :class:`Antenna`."""
        d = np.asarray(directions, dtype=np.float64)
        p = self.geometry.positions_m
        w = np.ones(p.shape[0]) if self.taper is None else np.asarray(self.taper, dtype=np.float64)
        steer = _ENU_TO_FLU @ body_rotation(self.steer_az_deg, self.steer_el_deg)[:, 0]
        k = 2.0 * np.pi * freq_hz / C_LIGHT_MPS
        k0 = 2.0 * np.pi * (freq_hz if self.design_freq_hz is None else self.design_freq_hz) / C_LIGHT_MPS
        af = np.exp(1j * (k * d @ p.T - k0 * p @ steer)) @ w / np.linalg.norm(w)
        return self.element.field(d, freq_hz) * af[:, None]


@dataclass(frozen=True)
class Mounted:
    """Antenna bolted to a platform with a fixed yaw (clockwise from forward), pitch (up) and roll relative to the body."""

    antenna: Antenna
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0

    def field(self, directions: np.ndarray, freq_hz: float) -> np.ndarray:
        """See :class:`Antenna`; directions and result are in the body frame."""
        m = _ENU_TO_FLU @ body_rotation(self.yaw_deg, self.pitch_deg, self.roll_deg)
        return self.antenna.field(np.asarray(directions, dtype=np.float64) @ m, freq_hz) @ m.T


def body_az_el(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Body azimuth (clockwise from forward, ``[0, 2*pi)``) and elevation of body-frame vectors."""
    return az_el_from_enu(np.asarray(directions, dtype=np.float64) @ _ENU_TO_FLU)


def body_rotation(yaw_deg: np.ndarray | float, pitch_deg: np.ndarray | float = 0.0, roll_deg: np.ndarray | float = 0.0) -> np.ndarray:
    """Body-to-ENU rotation ``(..., 3, 3)`` whose columns are the forward, left and up axes."""
    h, p, r = np.broadcast_arrays(*(np.radians(np.asarray(a, dtype=np.float64)) for a in (yaw_deg, pitch_deg, roll_deg)))
    sh, ch, sp, cp = np.sin(h), np.cos(h), np.sin(p), np.cos(p)
    sr, cr = np.sin(r)[..., None], np.cos(r)[..., None]
    fwd = np.stack([sh * cp, ch * cp, sp], axis=-1)
    left0 = np.stack([-ch, sh, np.zeros_like(h)], axis=-1)
    up0 = np.stack([-sh * sp, -ch * sp, cp], axis=-1)
    return np.stack([fwd, left0 * cr + up0 * sr, up0 * cr - left0 * sr], axis=-1)


class Attitude(Protocol):
    """Orientation of a platform."""

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:
        """Body-to-ECEF rotation matrices ``(N, 3, 3)`` for the platform state at ``t_s``."""
        ...


def _enu_to_ecef_rotation(pos_ecef: np.ndarray) -> np.ndarray:
    lla = ecef_to_lla(pos_ecef)
    return np.swapaxes(enu_rotation(lla[..., 0], lla[..., 1]), -1, -2)


@dataclass(frozen=True)
class FixedAttitude:
    """Constant yaw (heading), pitch and roll in the local level frame of wherever the platform is."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """See :class:`Attitude`."""
        return _enu_to_ecef_rotation(pos_ecef) @ body_rotation(self.yaw_deg, self.pitch_deg, self.roll_deg)


@dataclass(frozen=True)
class VelocityAttitude:
    """Nose along the Earth-fixed velocity, wings level (yaw 0 when stationary)."""

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """See :class:`Attitude`."""
        r = _enu_to_ecef_rotation(pos_ecef)
        az, el = az_el_from_enu(np.einsum("nji,nj->ni", r, vel_ecef))
        return r @ body_rotation(np.degrees(az), np.degrees(el))


@dataclass(frozen=True)
class SwingAttitude:
    """Sinusoidal pitch and roll about level, then a steady spin about the body's own vertical axis.

    Describes a ship in a seaway, a payload swinging under a balloon and a free-spinning payload. ``spin_rate_hz > 0`` turns
    clockwise seen from above. Phases are at ``t_s = 0``.
    """

    yaw_deg: float = 0.0
    spin_rate_hz: float = 0.0
    pitch_amplitude_deg: float = 0.0
    pitch_period_s: float = 1.0
    pitch_phase_rad: float = 0.0
    roll_amplitude_deg: float = 0.0
    roll_period_s: float = 1.0
    roll_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        """Validate periods."""
        if min(self.pitch_period_s, self.roll_period_s) <= 0.0:
            raise ValueError("periods must be positive")

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """See :class:`Attitude`."""
        t = np.asarray(t_s, dtype=np.float64)
        pitch = self.pitch_amplitude_deg * np.sin(2.0 * np.pi * t / self.pitch_period_s + self.pitch_phase_rad)
        roll = self.roll_amplitude_deg * np.sin(2.0 * np.pi * t / self.roll_period_s + self.roll_phase_rad)
        spin = _ENU_TO_FLU @ body_rotation(360.0 * np.mod(self.spin_rate_hz * t, 1.0))
        return _enu_to_ecef_rotation(pos_ecef) @ body_rotation(self.yaw_deg, pitch, roll) @ spin


@dataclass(frozen=True)
class TrackingAttitude:
    """Boresight (+x) follows the straight line to another trajectory; the body z axis stays nearest local up.

    Pointing uses the target's position at the same instant (no light-time lead), like an ideal program-track mount.
    """

    target: Trajectory

    def rotation(self, t_s: np.ndarray, pos_ecef: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """See :class:`Attitude`."""
        r = _enu_to_ecef_rotation(pos_ecef)
        fwd = unit(self.target.state_ecef(t_s)[0] - pos_ecef)
        az, el = az_el_from_enu(np.einsum("nji,nj->ni", r, fwd))
        return r @ body_rotation(np.degrees(az), np.degrees(el))
