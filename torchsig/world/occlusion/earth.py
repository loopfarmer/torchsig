"""Earth blockage of a link: horizon and limb diffraction round the smooth ellipsoid.

Method of Recommendation ITU-R P.526: the first residue-series term beyond the horizon (section 3.1.1.2) and the
clearance interpolation of section 3.2 for line-of-sight paths. Heights and distances are first reduced to the sphere that
osculates the ellipsoid where the ray comes closest, and platform heights are replaced by the height with the same horizon
distance in P.526's parabolic Earth, which makes the same formulas usable for satellites.

Valid for horizontal polarisation, and for vertical polarisation above about 20 MHz over land and 300 MHz over sea (ground
constants ignored). The delay stays that of the straight ray; the diffracted path is longer by about
``theta^2/2 * d1*d2/(d1+d2)`` for a ray bent by ``theta`` (up to a few metres where an L-band loss reaches 60 dB). Terrain, refraction beyond ``k_factor`` and the ground-reflected ray are not included.

Provenance: the residue-term constants and the section 3.2 formulas were not re-read in the current edition. The tests hold
the loss beyond the horizon to within 0.8 dB of an independent evaluation of the full residue series; just inside the
horizon the interpolation is a P.526 engineering approximation and differs from that series by up to about 3 dB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.frames import WGS84_A_M, WGS84_E2, ecef_to_lla, enu_rotation, segment_min_radius, unit
from torchsig.world.occlusion.sampling import adaptive_knots, resample_track
from torchsig.world.orbits.lighttime import rotate_earth
from torchsig.world.renderer import knot_spline

if TYPE_CHECKING:
    from torchsig.world.contracts import PathTrack

__all__ = ["EarthOcclusion", "smooth_earth_loss_db"]

_TERRESTRIAL_M = 15_000.0  # same rule as WorldScene: k_factor applies when both ends are lower than this
_MIN_HEIGHT_M = 1.0
_MAX_LOSS_DB = 400.0
_BURIED = 0.9  # a straight ray dipping below this fraction of the Earth radius counts as fully blocked


def _osculating(tx: np.ndarray, rx: np.ndarray, surface_height_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Height of both ends, central angle, radius of the osculating sphere and least ray height over the segment."""
    d = rx - tx
    length, axis = np.linalg.norm(d, axis=-1), unit(d)
    s = np.clip(-np.sum(tx * axis, axis=-1), 0.0, length)
    for _ in range(6):  # Newton on the geodetic height along the ray: slope = n.axis, curvature = 1/R
        p = tx + s[:, None] * axis
        lla = ecef_to_lla(p)
        normal = enu_rotation(lla[:, 0], lla[:, 1])[:, 2]
        s = np.clip(s - np.sum(normal * axis, axis=-1) * (WGS84_A_M + lla[:, 2]), 0.0, length)
    p = tx + s[:, None] * axis
    lla = ecef_to_lla(p)
    frame = enu_rotation(lla[:, 0], lla[:, 1])
    normal = frame[:, 2]
    horizontal = np.einsum("nij,nj->ni", frame, axis)
    azimuth = np.arctan2(horizontal[:, 0], horizontal[:, 1])
    w = np.sqrt(1.0 - WGS84_E2 * np.sin(np.radians(lla[:, 0])) ** 2)
    prime, meridian = WGS84_A_M / w, WGS84_A_M * (1.0 - WGS84_E2) / w**3
    radius = 1.0 / (np.cos(azimuth) ** 2 / meridian + np.sin(azimuth) ** 2 / prime) + surface_height_m
    centre = p - (lla[:, 2] - surface_height_m + radius)[:, None] * normal
    a, b = tx - centre, rx - centre
    ra, rb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    angle = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(a / ra[:, None] - b / rb[:, None], axis=-1), 0.0, 1.0))
    return ra - radius, rb - radius, angle, radius, lla[:, 2] - surface_height_m


def _beyond_horizon_db(d: np.ndarray, h1: np.ndarray, h2: np.ndarray, radius: np.ndarray, wavelength_m: float) -> np.ndarray:
    """P.526 section 3.1.1.2 with beta = 1: attenuation relative to free space (may be negative inside the horizon)."""
    x = (math.pi / (wavelength_m * radius**2)) ** (1.0 / 3.0) * d
    out = -np.where(x >= 1.6, 11.0 + 10.0 * np.log10(x) - 17.6 * x, -20.0 * np.log10(x) - 5.6488 * x**1.425)  # noqa: PLR2004 - P.526
    for h in (h1, h2):
        y = 2.0 * (math.pi**2 / (wavelength_m**2 * radius)) ** (1.0 / 3.0) * h
        tall = np.maximum(y, 2.0) - 1.1
        out -= np.where(y > 2.0, 17.6 * np.sqrt(tall) - 5.0 * np.log10(tall) - 8.0, 20.0 * np.log10(y + 0.1 * y**3))  # noqa: PLR2004 - P.526
    return out


def smooth_earth_loss_db(tx_ecef: np.ndarray, rx_ecef: np.ndarray, wavelength_m: float, *, k_factor: float = 4.0 / 3.0, surface_height_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``(loss relative to free space [dB], least straight-ray height above the surface [m])`` for ``(K, 3)`` end points.

    ``k_factor`` scales the Earth radius for links with both ends below 15 km; higher links use the true radius and the
    straight ray. The returned height is negative when the straight ray cuts the Earth. End points lower than 1 m are
    treated as 1 m high, since P.526 needs non-zero antenna heights.

    The loss is capped at 400 dB, which means "blocked". Links whose straight ray runs more than a tenth of the Earth radius
    deep, such as to a satellite on the far side, always get exactly 400 dB (the diffraction formula itself passes that value
    there for wavelengths up to 100 m); their negative height is geocentric, within 22 km of the geodetic one.
    """
    if wavelength_m <= 0.0 or k_factor <= 0.0:
        raise ValueError("wavelength_m and k_factor must be positive")
    tx, rx = np.atleast_2d(np.asarray(tx_ecef, dtype=np.float64)), np.atleast_2d(np.asarray(rx_ecef, dtype=np.float64))
    tx, rx = np.broadcast_arrays(tx, rx)
    if not (np.all(np.isfinite(tx)) and np.all(np.isfinite(rx))):
        raise ValueError("end points must be finite")
    above = [ecef_to_lla(p)[:, 2] - surface_height_m for p in (tx, rx)]
    if min(float(h.min()) for h in above) < -100.0:  # noqa: PLR2004
        raise ValueError("an end point lies more than 100 m below the surface")
    least = segment_min_radius(tx, rx)
    buried = least < _BURIED * WGS84_A_M
    loss, clearance = np.full(least.shape, _MAX_LOSS_DB), least - WGS84_A_M - surface_height_m
    if not buried.all():
        loss[~buried], clearance[~buried] = _diffraction_db(tx[~buried], rx[~buried], wavelength_m, k_factor, surface_height_m)
    return loss, clearance


def _diffraction_db(tx: np.ndarray, rx: np.ndarray, wavelength_m: float, k_factor: float, surface_height_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Loss and clearance of links that do not run deep through the Earth."""
    h1, h2, angle, radius, clearance = _osculating(tx, rx, surface_height_m)
    h1, h2 = np.maximum(h1, _MIN_HEIGHT_M), np.maximum(h2, _MIN_HEIGHT_M)
    k = np.where(np.maximum(h1, h2) < _TERRESTRIAL_M, k_factor, 1.0)
    tangent = [np.sqrt(h * (2.0 * radius + h)) for h in (h1, h2)]  # exact horizon distances on the true sphere
    beyond = radius * (angle - sum(np.arctan2(t, radius) for t in tangent))
    # parabolic Earth of radius k*R with the same horizon distances (exact for k = 1; heights unchanged for low antennas)
    e1, e2 = (np.where(k == 1.0, t**2 / (2.0 * radius), h) for t, h in zip(tangent, (h1, h2), strict=True))
    ae = k * radius
    horizon = np.sqrt(2.0 * ae) * (np.sqrt(e1) + np.sqrt(e2))
    d = np.where(k == 1.0, horizon + beyond, radius * angle)
    loss = np.zeros(d.shape)
    dark = d >= horizon
    if dark.any():
        loss[dark] = _beyond_horizon_db(d[dark], e1[dark], e2[dark], ae[dark], wavelength_m)
    lit = ~dark & (d > 0.0)
    if lit.any():
        a, b, dl, r = e1[lit], e2[lit], d[lit], ae[lit]
        m, c = dl**2 / (4.0 * r * (a + b)), (a - b) / (a + b)
        root = np.clip(1.5 * c * np.sqrt(3.0 * m / (m + 1.0) ** 3), -1.0, 1.0)
        shift = 2.0 * np.sqrt((m + 1.0) / (3.0 * m)) * np.cos(math.pi / 3.0 + np.arccos(root) / 3.0)
        d1 = np.clip(0.5 * dl * (1.0 + shift), 1e-9 * dl, (1.0 - 1e-9) * dl)
        d2 = dl - d1
        height = ((a - d1**2 / (2.0 * r)) * d2 + (b - d2**2 / (2.0 * r)) * d1) / dl
        needed = 0.552 * np.sqrt(d1 * d2 * wavelength_m / dl)
        marginal = _beyond_horizon_db(dl, a, b, 0.5 * (dl / (np.sqrt(a) + np.sqrt(b))) ** 2, wavelength_m)
        loss[lit] = np.clip(1.0 - height / needed, 0.0, 1.0) * np.maximum(marginal, 0.0)
    return np.clip(loss, 0.0, _MAX_LOSS_DB), clearance


@dataclass(frozen=True)
class EarthOcclusion:
    """``PropagationEffect`` that fades ``"los"`` tracks through the horizon instead of cutting them off.

    ``handles_earth_blockage`` tells ``WorldScene`` to keep blocked paths and leave their level to this effect.
    """

    k_factor: float = 4.0 / 3.0
    surface_height_m: float = 0.0
    name: str = "earth"
    handles_earth_blockage: bool = True

    def leg_amplitude(self, a_ecef: np.ndarray, b_ecef: np.ndarray, wavelength_m: float) -> np.ndarray:
        """Amplitude factor of a path between two points relative to free space."""
        return 10.0 ** (-smooth_earth_loss_db(a_ecef, b_ecef, wavelength_m, k_factor=self.k_factor, surface_height_m=self.surface_height_m)[0] / 20.0)

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: Any = None) -> PathTrack:  # noqa: ARG002 - protocol signature
        """Scale the gain by the diffraction loss, adding knots until it interpolates to 1e-3 of its strongest value.

        ``info["earth"]`` holds ``peak_loss_db`` and ``min_clearance_m`` (straight ray, negative when blocked).
        """
        if track.kind != "los":
            return track
        wavelength = C_LIGHT_MPS / carrier_hz
        tx = knot_spline(track.t_s, rotate_earth(tx_ecef, np.asarray(track.delay_s)))
        rx = knot_spline(track.t_s, np.asarray(rx_ecef, dtype=np.float64))
        start = np.unique(np.concatenate([track.t_s, np.linspace(track.t_s[0], track.t_s[-1], 33)]))

        def amplitude(t: np.ndarray) -> np.ndarray:
            return self.leg_amplitude(tx(t), rx(t), wavelength)[:, None]

        knots, factor = adaptive_knots(amplitude, start, 1e-3 * float(amplitude(start).max()))
        _, clearance = smooth_earth_loss_db(tx(knots), rx(knots), wavelength, k_factor=self.k_factor, surface_height_m=self.surface_height_m)
        fine = resample_track(track, knots)
        truth = {"peak_loss_db": float(-20.0 * np.log10(factor.min())), "min_clearance_m": float(clearance.min())}
        return replace(fine, gain=fine.gain * (factor[:, 0] if fine.gain.ndim == 1 else factor), info={**track.info, "earth": truth})

