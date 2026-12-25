"""A moving body crossing a line of sight: shadow, diffraction fringes and forward scatter as one propagation effect.

:class:`OcclusionEffect` multiplies the line-of-sight gain by ``U/U0 = 1 - S`` (:mod:`~torchsig.world.occlusion.fresnel`),
where ``S`` is computed from the body's actual silhouette at each instant. Far from the crossing the same term is the
Fraunhofer forward-scatter lobe, so nothing is switched on or off. Do not also add the ``"forward"`` track of
:func:`torchsig.world.occlusion.targets.target_tracks` for the same body and link: it is the same field.

Frequency dependence: a boundary point at distance ``rho`` from the line of sight delays its contribution by
``rho^2*(r1+r2)/(2*c*r1*r2)``. :meth:`OcclusionEffect.apply` evaluates the carrier only and reports the bandwidth over which
that is accurate; :meth:`OcclusionEffect.wideband_tracks` represents the full dispersion as a short tapped delay line.

Every outline vertex uses the Fresnel area at its own depth along the link (its offset is scaled by the square root of the
ratio to the reference area), so tall or deep structures diffract at the distance of the edge that matters.

Limits: orthographic projection; edges running a long way along the link are treated as straight between their ends; array elements share one shadow (aperture much
smaller than the Fresnel zone); vacuum straight-ray geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import minimize_scalar

from torchsig.world.antennas import Attitude, VelocityAttitude
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, Trajectory
from torchsig.world.frames import unit
from torchsig.world.occlusion.fresnel import fresnel_area_m2, kirchhoff_flags, segment_area, shadow_field
from torchsig.world.occlusion.sampling import adaptive_knots, resample_track
from torchsig.world.occlusion.silhouettes import Body, foliage_loss_db
from torchsig.world.orbits.lighttime import rotate_earth
from torchsig.world.renderer import knot_spline

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["LINK_BUDGET_PRESETS", "ForwardScatterBudget", "OcclusionEffect", "ScreenGeometry", "attitude_of", "forward_scatter_budget"]

_BOLTZMANN_DBW = -228.5991  # dBW/(K Hz)
_PHASE_ERROR_RAD = 0.05  # phase error from replacing a curved outline by a polygon, at a tolerance of 1e-3
_CHUNK = 20_000
_MIN_DEPTH = 0.01  # outline points nearer an end than this fraction of the reference distance are moved there


def attitude_of(trajectory: Trajectory, attitude: Attitude | None) -> Attitude:
    """Explicit attitude, else the trajectory's own ``rotation``, else nose along the velocity."""
    if attitude is not None:
        return attitude
    return trajectory if hasattr(trajectory, "rotation") else VelocityAttitude()  # type: ignore[return-value]


@dataclass(frozen=True)
class ScreenGeometry:
    """Body reference point relative to the line of sight at ``K`` receive times."""

    r1_m: np.ndarray  # transmitter to screen, along the line of sight; the body blocks nothing unless r1, r2 > 0
    r2_m: np.ndarray  # screen to receiver
    offset_m: np.ndarray  # (K, 2) body reference point from the piercing point in screen axes
    frame_body: np.ndarray  # (K, 3, 3) rows: two screen axes and the propagation direction, in body coordinates


@dataclass(frozen=True)
class OcclusionEffect:
    """Diffraction by one body moving through one link (implements ``PropagationEffect``).

    Acts on ``"los"`` tracks and passes every other kind through unchanged. ``attitude`` defaults to the trajectory's own
    ``rotation`` if it has one, else nose along the velocity.

    ``tolerance`` is the absolute error allowed on ``U/U0``: between time knots, across ``bandwidth_hz`` in
    :meth:`wideband_tracks`, and from the polygons that stand in for curved outlines. ``strict`` raises instead of flagging when Kirchhoff or paraxial assumptions fail.
    """

    body: Body
    trajectory: Trajectory
    attitude: Attitude | None = None
    tolerance: float = 1e-3
    strict: bool = False
    max_knots: int = 400_000
    name: str = "occlusion"

    def __post_init__(self) -> None:
        """Validate tolerance."""
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError("tolerance must lie in (0, 1)")

    @property
    def _reach_m(self) -> float:
        """Radius about the reference point that contains the body."""
        return self.body.extent_m + float(np.linalg.norm(self.body.reference_m))

    # -- geometry ------------------------------------------------------------------------------------------------------
    def geometry(self, t_s: np.ndarray, tx_rx_frame: np.ndarray, rx_ecef: np.ndarray) -> ScreenGeometry:
        """Screen geometry with the transmitter in ECEF axes of the reception instant (see ``LightTime``)."""
        t = np.asarray(t_s, dtype=np.float64)
        axis = rx_ecef - tx_rx_frame
        length = np.linalg.norm(axis, axis=-1)
        axis = axis / length[:, None]
        attitude, reference = attitude_of(self.trajectory, self.attitude), np.asarray(self.body.reference_m, dtype=np.float64)
        lag = np.zeros_like(t)
        for _ in range(3):  # the wave met the body r2/c before reception
            pos, vel = self.trajectory.state_ecef(t - lag)
            rot = attitude.rotation(t - lag, pos, vel)
            rel = rotate_earth(pos + rot @ reference, lag) - rx_ecef
            r2 = -np.sum(rel * axis, axis=-1)
            if not np.all(np.isfinite(r2)):
                raise ValueError(f"the trajectory or attitude of {self.body.name!r} is not finite at some of the times needed")
            lag = np.clip(r2, 0.0, length) / C_LIGHT_MPS
        u = unit(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis[0]))]))
        frame = np.stack([u, np.cross(axis, u), axis], axis=1)
        return ScreenGeometry(length - r2, r2, np.einsum("nij,nj->ni", frame[:, :2], rel), frame @ rot)

    def _warp(self, geom: ScreenGeometry, k: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        """Map body-frame screen coordinates to offsets from the line of sight, scaled to the reference Fresnel area."""
        r1, r2 = geom.r1_m[k, None], geom.r2_m[k, None]
        shift = np.einsum("nij,j->ni", geom.frame_body[k], np.asarray(self.body.reference_m, dtype=np.float64))[:, None, :]
        offset = geom.offset_m[k][:, None, :]

        def warp(points: np.ndarray) -> np.ndarray:
            p = points - shift
            near, far = np.maximum(r2 - p[..., 2], _MIN_DEPTH * r2), np.maximum(r1 + p[..., 2], _MIN_DEPTH * r1)
            return (p[..., :2] + offset) * np.sqrt(r1 * r2 / (r1 + r2) * (1.0 / near + 1.0 / far))[..., None]

        return warp

    def sagitta_m(self, geom: ScreenGeometry, freqs_hz: np.ndarray) -> float:
        """Outline error allowed over a whole track, set by the times when the body is near the line of sight.

        One value must serve every evaluation of a track: outlines that change with the batch of times would put steps into
        ``S(t)`` that no knot spacing can follow.
        """
        k = (geom.r1_m > 0.0) & (geom.r2_m > 0.0)
        if not k.any():
            return self.body.extent_m
        zone = fresnel_area_m2(C_LIGHT_MPS / float(np.max(freqs_hz)), geom.r1_m[k], geom.r2_m[k])
        offset = np.linalg.norm(geom.offset_m[k], axis=-1)
        gap = (offset - self._reach_m) / np.sqrt(zone)
        near = gap <= max(float(gap.min()), 3.0)
        return _PHASE_ERROR_RAD * self.tolerance / 1e-3 * float(np.min(zone[near] / (offset[near] + self._reach_m))) / (2.0 * math.pi)

    def shadow(self, t_s: np.ndarray, geom: ScreenGeometry, freqs_hz: np.ndarray, sagitta_m: float) -> np.ndarray:
        """``S`` ``(K, F)`` at each time and frequency with curved outlines followed to ``sagitta_m``."""
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64))
        out = np.zeros((np.size(t_s), freqs.size), dtype=np.complex128)
        between = np.flatnonzero((geom.r1_m > 0.0) & (geom.r2_m > 0.0))
        for lo in range(0, between.size, _CHUNK):
            k = between[lo : lo + _CHUNK]
            area = fresnel_area_m2(C_LIGHT_MPS / freqs[:, None], geom.r1_m[k], geom.r2_m[k])
            layers = self.body.layers(np.asarray(t_s)[k] - geom.r2_m[k] / C_LIGHT_MPS, geom.frame_body[k], sagitta_m, self._warp(geom, k))
            for i, (depth, seg) in enumerate(layers):
                for j, f in enumerate(freqs):
                    through = 0.0 if depth is None else 10.0 ** (-foliage_loss_db(f, depth) / 20.0)
                    out[k, j] += (1.0 - through if i == 0 else through) * shadow_field(seg, area[j])
        return out

    def _link(self, track: PathTrack, tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> Callable[[np.ndarray], ScreenGeometry]:
        tx = knot_spline(track.t_s, rotate_earth(tx_ecef, np.asarray(track.delay_s)))
        rx = knot_spline(track.t_s, np.asarray(rx_ecef, dtype=np.float64))
        return lambda t: self.geometry(t, tx(t), rx(t))

    def _start_knots(self, track: PathTrack, link: Callable[[np.ndarray], ScreenGeometry], wavelength_m: float) -> np.ndarray:
        """Track knots plus a grid that resolves the crossing, so refinement cannot miss a short shadow."""
        t0, t1 = float(track.t_s[0]), float(track.t_s[-1])
        grid = np.unique(np.concatenate([track.t_s, np.linspace(t0, t1, 257)]))
        for _ in range(40):
            g = link(grid)
            step = np.diff(grid)
            speed = np.linalg.norm(np.diff(g.offset_m, axis=0), axis=-1) / step + self.body.max_speed_mps
            r1, r2 = np.maximum(g.r1_m, wavelength_m), np.maximum(g.r2_m, wavelength_m)
            zone = np.sqrt(fresnel_area_m2(wavelength_m, r1, r2))
            miss = np.linalg.norm(g.offset_m, axis=-1)
            near = np.minimum(miss[1:], miss[:-1]) - speed * step < 2.0 * (self._reach_m + zone[1:])
            near &= (np.maximum(g.r1_m[1:], g.r1_m[:-1]) > 0.0) & (np.maximum(g.r2_m[1:], g.r2_m[:-1]) > 0.0)
            coarse = near & (speed * step > 0.5 * np.minimum(zone[1:], zone[:-1]))
            if not coarse.any():
                return grid
            grid = np.sort(np.concatenate([grid, grid[:-1][coarse] + 0.5 * step[coarse]]))
            if grid.size > self.max_knots:
                break
        raise ValueError(f"crossing of {self.body.name!r} needs more than {self.max_knots} knots; shorten the track")

    def _refined(self, track: PathTrack, freqs_hz: np.ndarray, tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> tuple[PathTrack, np.ndarray, ScreenGeometry, float]:
        link = self._link(track, tx_ecef, rx_ecef)
        start = self._start_knots(track, link, C_LIGHT_MPS / float(np.max(freqs_hz)))
        sagitta = self.sagitta_m(link(start), freqs_hz)
        knots, s = adaptive_knots(lambda t: self.shadow(t, link(t), freqs_hz, sagitta), start, self.tolerance, max_knots=self.max_knots)
        return resample_track(track, knots), s, link(knots), sagitta

    # -- truth ---------------------------------------------------------------------------------------------------------
    def _truth(self, t: np.ndarray, s: np.ndarray, g: ScreenGeometry, link: Callable[[np.ndarray], ScreenGeometry], carrier_hz: float, sagitta_m: float) -> dict[str, Any]:
        wavelength = C_LIGHT_MPS / carrier_hz
        between = (g.r1_m > 0.0) & (g.r2_m > 0.0)
        out: dict[str, Any] = {"body": self.body.name, "between": bool(between.any()), "flags": ()}
        if not between.any():
            return out
        miss = np.where(between, np.linalg.norm(g.offset_m, axis=-1), np.inf)
        k = int(np.argmin(miss))
        bracket = (float(t[max(k - 1, 0)]), float(t[min(k + 1, t.size - 1)]))
        best = minimize_scalar(lambda x: float(np.linalg.norm(link(np.array([x])).offset_m)), bounds=bracket, method="bounded", options={"xatol": 1e-9})
        t_cross = float(best.x) if best.fun < miss[k] else float(t[k])
        at = link(np.array([t_cross]))
        r1, r2 = float(at.r1_m[0]), float(at.r2_m[0])
        zone = float(fresnel_area_m2(wavelength, r1, r2))
        when, coarse = np.array([t_cross - r2 / C_LIGHT_MPS]), 0.01 * self.body.extent_m
        area = float(segment_area(self.body.silhouette(when, at.frame_body[:, :2], coarse))[0])
        moved = self.body.layers(when, at.frame_body, coarse, self._warp(at, np.array([0])))[0][1][0]
        moved = moved[np.any(moved[:, :2] != moved[:, 2:], axis=-1)]
        d = moved[:, 2:] - moved[:, :2]
        w = np.clip(-np.sum(moved[:, :2] * d, axis=-1) / np.sum(d * d, axis=-1), 0.0, 1.0)
        inner = float(np.linalg.norm(moved[:, :2] + w[:, None] * d, axis=-1).min())
        outer = float(np.linalg.norm(moved[:, :2], axis=-1).max())
        turns = np.arctan2(moved[:, 0] * moved[:, 3] - moved[:, 1] * moved[:, 2], np.sum(moved[:, :2] * moved[:, 2:], axis=-1))
        magnitude = np.abs(1.0 - s)
        energy = np.trapezoid(np.abs(s) ** 2, t)
        spline = knot_spline(t, s)
        ds = spline(t, 1)
        mean = np.trapezoid(np.imag(np.conj(s) * ds), t) / energy if energy > 0.0 else 0.0
        spread = math.sqrt(max(np.trapezoid(np.abs(ds) ** 2, t) / energy - mean**2, 0.0)) / (2.0 * math.pi) if energy > 0.0 else 0.0
        df = 1e-4 * carrier_hz
        slope = float(np.max(np.abs(self.shadow(t, g, np.array([carrier_hz + df]), sagitta_m)[:, 0] - s))) / df  # |dS/df|
        out.update(
            crossing_time_s=t_cross,
            miss_distance_m=float(np.linalg.norm(at.offset_m[0])),
            line_of_sight_blocked=bool(abs(np.sum(turns)) > math.pi),
            r1_m=r1,
            r2_m=r2,
            silhouette_area_m2=area,
            fresnel_number=area / (math.pi * zone),
            forward_rcs_m2=4.0 * math.pi * area**2 / wavelength**2,
            peak_fade_db=float(-20.0 * np.log10(max(magnitude.min(), 1e-15))),
            peak_gain_db=float(20.0 * np.log10(magnitude.max())),
            shadow_bandwidth_hz=2.0 * spread,
            narrowband_limit_hz=0.2 / slope if slope > 0.0 else math.inf,
            flags=kirchhoff_flags(math.sqrt(area), inner, outer, wavelength, r1, r2),
        )
        if self.strict and out["flags"]:
            raise ValueError(f"{self.body.name!r}: diffraction model invalid here: {', '.join(out['flags'])}")
        return out

    # -- public --------------------------------------------------------------------------------------------------------
    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: Any = None) -> PathTrack:  # noqa: ARG002 - protocol signature
        """Return ``track`` with diffraction at ``carrier_hz`` on refined knots.

        ``info["occlusion"]`` gains one dict of truth: ``crossing_time_s`` (closest approach of the body's reference point
        to the line of sight, receive time), ``miss_distance_m``, ``line_of_sight_blocked``, ``r1_m``, ``r2_m``, ``silhouette_area_m2``,
        ``fresnel_number`` (``A/(pi*F)``), ``forward_rcs_m2``, ``peak_fade_db``, ``peak_gain_db``, ``shadow_bandwidth_hz``
        (two-sided RMS bandwidth of ``S(t)`` over the track; sidelobes make it grow with the time span), ``narrowband_limit_hz`` (bandwidth ``B`` at whose edge ignoring dispersion costs
        0.1 of the line-of-sight amplitude, ``0.2/|dS/df|``) and ``flags`` (see ``kirchhoff_flags``).
        """
        if track.kind != "los":
            return track
        freqs = np.array([float(carrier_hz)])
        fine, s, geom, sagitta = self._refined(track, freqs, tx_ecef, rx_ecef)
        truth = self._truth(fine.t_s, s[:, 0], geom, self._link(track, tx_ecef, rx_ecef), carrier_hz, sagitta)
        return self._finish(fine, track, 1.0 - s[:, 0], truth)

    @staticmethod
    def _finish(fine: PathTrack, track: PathTrack, factor: np.ndarray, truth: dict[str, Any]) -> PathTrack:
        gain = fine.gain * (factor if fine.gain.ndim == 1 else factor[:, None])
        return replace(fine, gain=gain, info={**track.info, "occlusion": [*track.info.get("occlusion", []), truth]})

    def wideband_tracks(self, track: PathTrack, *, carrier_hz: float, bandwidth_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> list[PathTrack]:
        """Tapped-delay-line tracks whose sum has the response ``1 - S(f)`` across ``carrier_hz +/- bandwidth_hz/2``.

        Taps are ``0.8/bandwidth_hz`` apart in group delay and share the carrier delay of ``track``; tap gains are least-squares
        fits at each instant. The number of taps grows until the worst fit error is within ``tolerance``.
        """
        if not 0.0 < bandwidth_hz < 2.0 * carrier_hz:
            raise ValueError("bandwidth_hz must be positive and below twice the carrier")
        if track.kind != "los":
            return [track]
        spacing = 0.8 / bandwidth_hz
        link = self._link(track, tx_ecef, rx_ecef)
        fine, edges, geom, sagitta = self._refined(track, np.array([carrier_hz - 0.5 * bandwidth_hz, carrier_hz + 0.5 * bandwidth_hz]), tx_ecef, rx_ecef)
        strong = np.max(np.abs(edges), axis=1) > 0.5 * self.tolerance
        near = np.maximum(np.minimum(geom.r1_m, geom.r2_m), 1e-3)
        reach = np.linalg.norm(geom.offset_m, axis=-1) + self._reach_m
        excess = float(np.max(np.where(strong, reach**2 / (C_LIGHT_MPS * near), 0.0)))
        longest = math.ceil(excess / spacing)
        offsets = 0.5 * bandwidth_hz * np.cos(np.pi * (np.arange(2 * (longest + 14)) + 0.5) / (2 * (longest + 14)))
        s = self.shadow(fine.t_s, geom, carrier_hz + offsets, sagitta)
        for margin in range(13):
            taps = np.arange(-margin, longest + margin + 1)
            basis = np.exp(-2j * np.pi * np.outer(offsets, taps * spacing))
            weights = s @ np.linalg.pinv(basis, rcond=1e-9).T
            if np.max(np.abs(weights @ basis.T - s)) <= self.tolerance:
                break
        else:
            raise ValueError("tapped delay line did not reach the requested tolerance; raise tolerance or reduce bandwidth_hz")
        centre = self.shadow(fine.t_s, geom, np.array([carrier_hz]), sagitta)[:, 0]
        base = self._finish(fine, track, np.ones(fine.t_s.size), self._truth(fine.t_s, centre, geom, link, carrier_hz, sagitta))
        out = []
        for i, n in enumerate(taps):
            factor = (n == 0) - weights[:, i]
            out.append(
                replace(
                    base,
                    path_id=f"{track.path_id}/tap{n:+d}",
                    delay_s=fine.delay_s + n * spacing,
                    phase_delay_s=fine.carrier_delay_s,
                    gain=fine.gain * (factor if fine.gain.ndim == 1 else factor[:, None]),
                )
            )
        return out


# ----------------------------------------------------------------------------------------------------------------------
# Link budget
# ----------------------------------------------------------------------------------------------------------------------
# carrier [Hz], direct power at a 0 dBi ground antenna [dBW], receive antenna gain [dBi], system noise temperature [K], bandwidth [Hz]
LINK_BUDGET_PRESETS: dict[str, tuple[float, float, float, float, float]] = {
    "gps_l1_ca": (1575.42e6, -158.5, 0.0, 400.0, 2.046e6),  # commonly quoted IS-GPS-200 minimum; not checked against the document
    "gps_l5": (1176.45e6, -154.9, 0.0, 400.0, 20.46e6),  # I5 + Q5, Block IIF, 2 x -157.9 dBW, IS-GPS-705 table 3-III
    # -141.5 dBW/m^2/4 kHz (middle of the published -145..-138) x 240 MHz x lambda^2/4pi at 11.7 GHz; 33 dBi, 0.5 m class dish
    "ku_leo_240mhz": (11.7e9, -141.5 + 47.78 - 42.82, 33.0, 150.0, 240e6),
}


@dataclass(frozen=True)
class ForwardScatterBudget:
    """Direct and forward-scattered power for one body on the baseline."""

    direct_cn0_dbhz: float
    scatter_cn0_dbhz: float  # with the body exactly on the baseline
    scatter_to_direct_db: float
    forward_rcs_dbsm: float
    lobe_width_rad: float  # null-to-null across the body's width, 2*lambda/width
    shadow_width_m: float  # distance the body moves while the receiver stays inside that lobe
    crossing_time_s: float
    snr_db: float  # scatter_cn0 integrated coherently over crossing_time_s
    fresnel_number: float
    far_field: bool


def forward_scatter_budget(preset: str, *, area_m2: float, width_m: float, r1_m: float, r2_m: float, speed_mps: float) -> ForwardScatterBudget:
    """Forward-scatter link budget: ``|S| = A/F`` in the far field, i.e. the bistatic radar equation with ``4*pi*A^2/lambda^2``.

    ``width_m`` is the silhouette extent along the direction of motion and ``speed_mps`` the body's speed across the line of
    sight. When ``far_field`` is false (Fresnel number above 0.25) the amplitude is capped at 1, the scale of a full shadow;
    use :class:`OcclusionEffect` for the actual field.
    """
    if preset not in LINK_BUDGET_PRESETS:
        raise KeyError(f"unknown preset {preset!r}; choose from {sorted(LINK_BUDGET_PRESETS)}")
    if min(area_m2, width_m, r1_m, r2_m, speed_mps) <= 0.0:
        raise ValueError("areas, widths, ranges and speed must be positive")
    carrier, power, rx_gain, temperature, _ = LINK_BUDGET_PRESETS[preset]
    wavelength = C_LIGHT_MPS / carrier
    zone = float(fresnel_area_m2(wavelength, r1_m, r2_m))
    direct = power + rx_gain - 10.0 * math.log10(temperature) - _BOLTZMANN_DBW
    ratio = 20.0 * math.log10(min(area_m2 / zone, 1.0))
    shadow = 2.0 * zone / width_m
    duration = shadow / speed_mps
    number = area_m2 / (math.pi * zone)
    return ForwardScatterBudget(
        direct_cn0_dbhz=direct,
        scatter_cn0_dbhz=direct + ratio,
        scatter_to_direct_db=ratio,
        forward_rcs_dbsm=10.0 * math.log10(4.0 * math.pi * area_m2**2 / wavelength**2),
        lobe_width_rad=2.0 * wavelength / width_m,
        shadow_width_m=shadow,
        crossing_time_s=duration,
        snr_db=direct + ratio + 10.0 * math.log10(duration),
        fresnel_number=number,
        far_field=number < 0.25,  # noqa: PLR2004
    )
