"""Paraxial Fresnel diffraction of a point source by an opaque flat silhouette, as an exact boundary integral.

With ``F = lambda * r1 * r2 / (r1 + r2)`` and the origin of the screen where the line of sight pierces it, Babinet's
principle gives the received field relative to free space as ``U/U0 = 1 - S`` with (``exp(+j*w*t)`` time dependence, the
convention of :mod:`torchsig.world.renderer`; the ``exp(-j*w*t)`` textbook form is the complex conjugate)::

    S = (j/F) * integral over the silhouette of exp(-j*pi*rho^2/F) dA
      = (1/2pi) * closed boundary integral of (1 - exp(-j*pi*rho^2/F)) dphi        (Stokes; exact, no far-field limit)

The second form is a sum over straight edges. Each edge is evaluated by Gauss-Legendre quadrature while its phase span is
small and by a steepest-descent (Gauss-Laguerre) end-point expansion otherwise, so the cost does not grow with the Fresnel
number. The same expression covers deep shadow, the Arago spot, knife-edge fringes and Fraunhofer forward scatter, where
``S -> j*A/F`` and the radar cross-section is ``4*pi*A^2/lambda^2``.

Limits: scalar, paraxial, opaque (Kirchhoff) screen perpendicular to the line of sight; no edge currents or polarisation.
Reference: Born & Wolf, Principles of Optics, sections 8.3.2 (Babinet), 8.7 (Fresnel) and 8.9 (boundary diffraction wave).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

__all__ = ["fresnel_area_m2", "kirchhoff_flags", "polygon_segments", "segment_area", "shadow_field", "silhouette_transform"]

_SPLIT = 14.0  # phase span [rad] up to which plain quadrature is used
_GL_X, _GL_W = np.polynomial.legendre.leggauss(28)
_LAG_X, _LAG_W = np.polynomial.laguerre.laggauss(20)
_MIN_WAVELENGTHS = 3.0
_MAX_ANGLE_RAD = 0.35
_MAX_QUARTIC_PHASE_RAD = 0.5


@njit(cache=True, nogil=True)
def _erfc_rot(h: float, gx: np.ndarray, gw: np.ndarray, lx: np.ndarray, lw: np.ndarray) -> complex:
    """``erfc(sqrt(j) * h)`` for ``h >= 0``."""
    z2 = 1j * h * h
    z = complex(math.sqrt(0.5), math.sqrt(0.5)) * h
    acc = 0.0 + 0.0j
    if h * h <= _SPLIT:
        for k in range(gx.size):
            u = 0.5 * (gx[k] + 1.0)
            acc += 0.5 * gw[k] * np.exp(-z2 * u * u)
        return 1.0 - 2.0 / math.sqrt(math.pi) * z * acc
    for k in range(lx.size):
        acc += lw[k] / np.sqrt(1.0 + lx[k] / z2)
    return np.exp(-z2) / (math.sqrt(math.pi) * z) * acc


@njit(cache=True, nogil=True)
def _edge_primitive(h: float, s: float, erfc_h: complex, gx: np.ndarray, gw: np.ndarray, lx: np.ndarray, lw: np.ndarray) -> complex:
    """``integral_0^s h (1 - exp(-j(h^2+x^2))) / (h^2+x^2) dx`` for ``h, s >= 0`` in units of ``sqrt(F/pi)``."""
    acc = 0.0 + 0.0j
    if s * s <= _SPLIT:
        for k in range(gx.size):
            x = 0.5 * s * (gx[k] + 1.0)
            z = h * h + x * x
            if z > 0.0:
                acc += gw[k] * complex(2.0 * math.sin(0.5 * z) ** 2, math.sin(z)) / z
            else:
                acc += gw[k] * 1j
        return 0.5 * s * h * acc
    for k in range(lx.size):
        acc += lw[k] / ((h * h + s * s - 1j * lx[k]) * 2j * np.sqrt(s * s - 1j * lx[k]))
    return math.atan2(s, h) - 0.5 * math.pi * erfc_h + h * np.exp(-1j * (h * h + s * s)) * acc


@njit(cache=True, nogil=True)
def _shadow_core(seg: np.ndarray, scale: np.ndarray, gx: np.ndarray, gw: np.ndarray, lx: np.ndarray, lw: np.ndarray, out: np.ndarray) -> None:
    for n in range(seg.shape[0]):
        c = scale[n]
        total = 0.0 + 0.0j
        for e in range(seg.shape[1]):
            x0, y0, x1, y1 = seg[n, e, 0] * c, seg[n, e, 1] * c, seg[n, e, 2] * c, seg[n, e, 3] * c
            length = math.hypot(x1 - x0, y1 - y0)
            if length == 0.0:
                continue
            tx, ty = (x1 - x0) / length, (y1 - y0) / length
            h = x0 * ty - y0 * tx
            s0, s1 = x0 * tx + y0 * ty, x1 * tx + y1 * ty
            ah = abs(h)
            erfc_h = 0.0 + 0.0j
            if max(s0 * s0, s1 * s1) > _SPLIT:
                erfc_h = _erfc_rot(ah, gx, gw, lx, lw)
            part = math.copysign(1.0, s1) * _edge_primitive(ah, abs(s1), erfc_h, gx, gw, lx, lw)
            part -= math.copysign(1.0, s0) * _edge_primitive(ah, abs(s0), erfc_h, gx, gw, lx, lw)
            total += math.copysign(1.0, h) * part
        out[n] = total / (2.0 * math.pi)


def fresnel_area_m2(wavelength_m: np.ndarray | float, r1_m: np.ndarray | float, r2_m: np.ndarray | float) -> np.ndarray:
    """``F = lambda*r1*r2/(r1+r2)``, the squared radius of the first Fresnel zone."""
    r1, r2 = np.asarray(r1_m, dtype=np.float64), np.asarray(r2_m, dtype=np.float64)
    if np.any(r1 <= 0.0) or np.any(r2 <= 0.0) or np.any(np.asarray(wavelength_m) <= 0.0):
        raise ValueError("wavelength and both distances from the screen must be positive")
    return np.asarray(wavelength_m) * r1 * r2 / (r1 + r2)


def polygon_segments(vertices: np.ndarray) -> np.ndarray:
    """Closed polygon ``(..., V, 2)`` to directed edges ``(..., V, 4)`` as ``(x0, y0, x1, y1)``."""
    v = np.asarray(vertices, dtype=np.float64)
    return np.concatenate([v, np.roll(v, -1, axis=-2)], axis=-1)


def segment_area(segments: np.ndarray) -> np.ndarray:
    """Signed area enclosed by directed edges (counter-clockwise positive)."""
    s = np.asarray(segments, dtype=np.float64)
    return 0.5 * np.sum(s[..., 0] * s[..., 3] - s[..., 1] * s[..., 2], axis=-1)


def shadow_field(segments: np.ndarray, fresnel_area: np.ndarray | float) -> np.ndarray:
    """Shadow contribution ``S`` (``U/U0 = 1 - S``) of silhouettes ``(N, E, 4)`` for Fresnel areas ``(N,)``.

    ``segments`` are directed boundary edges (silhouette on the left) in metres about the line-of-sight piercing point;
    zero-length edges are padding. The edges of one silhouette must close: an open boundary has no defined area.
    """
    seg = np.ascontiguousarray(np.atleast_3d(np.asarray(segments, dtype=np.float64)))
    area = np.broadcast_to(np.asarray(fresnel_area, dtype=np.float64), seg.shape[:1])
    if seg.ndim != 3 or seg.shape[2] != 4:  # noqa: PLR2004
        raise ValueError("segments must have shape (N, E, 4)")
    if not np.all(area > 0.0) or not np.all(np.isfinite(seg)):
        raise ValueError("fresnel_area must be positive and segments finite")
    out = np.empty(seg.shape[0], dtype=np.complex128)
    _shadow_core(seg, np.sqrt(np.pi / area), _GL_X, _GL_W, _LAG_X, _LAG_W, out)
    return out


def silhouette_transform(segments: np.ndarray, q_rad_m: np.ndarray) -> np.ndarray:
    """Fourier transform ``integral exp(-j q.x) dA`` of silhouettes ``(N, E, 4)`` at ``q`` ``(N, 2)`` (Fraunhofer pattern)."""
    seg, q = np.asarray(segments, dtype=np.float64), np.asarray(q_rad_m, dtype=np.float64)
    d, mid = seg[..., 2:] - seg[..., :2], 0.5 * (seg[..., 2:] + seg[..., :2])
    q2 = np.sum(q * q, axis=-1)
    flux = q[:, None, 0] * d[..., 1] - q[:, None, 1] * d[..., 0]
    wave = np.exp(-1j * np.einsum("nk,nek->ne", q, mid)) * np.sinc(np.einsum("nk,nek->ne", q, d) / (2.0 * np.pi))
    extent = np.max(np.abs(seg), axis=(1, 2))
    small = q2 * extent**2 < 1e-10  # noqa: PLR2004 - |q|*size below 1e-5: the pattern equals the area
    return np.where(small, segment_area(seg), 1j * np.sum(flux * (wave - 1.0), axis=-1) / np.where(small, 1.0, q2))


def kirchhoff_flags(size_m: float, inner_m: float, outer_m: float, wavelength_m: float, r1_m: float, r2_m: float) -> tuple[str, ...]:
    """Name every assumption of :func:`shadow_field` that a geometry violates (empty when all hold).

    ``size_m`` is the square root of the silhouette area; ``inner_m``/``outer_m`` bound the distance of its boundary from
    the line of sight. ``"electrically_small"``: narrower than 3 wavelengths, where edge currents dominate. ``"wide_angle"``
    and ``"quartic_phase"``: the obliquity (> 0.35 rad) or the neglected ``k*rho^4/8*(1/r1^3+1/r2^3)`` (> 0.5 rad) matters at
    the part of the boundary that dominates, taken as within three Fresnel radii of its nearest point.
    """
    rho = min(outer_m, inner_m + 3.0 * math.sqrt(float(fresnel_area_m2(wavelength_m, r1_m, r2_m))))
    quartic = math.pi / wavelength_m * rho**4 / 4.0 * (1.0 / r1_m**3 + 1.0 / r2_m**3)
    checks = (
        ("electrically_small", size_m < _MIN_WAVELENGTHS * wavelength_m),
        ("wide_angle", rho > _MAX_ANGLE_RAD * min(r1_m, r2_m)),
        ("quartic_phase", quartic > _MAX_QUARTIC_PHASE_RAD),
    )
    return tuple(name for name, bad in checks if bad)
