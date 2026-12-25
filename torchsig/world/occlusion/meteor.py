"""Forward scatter from underdense meteor trails (over-the-horizon VHF paths of a fraction of a second to seconds).

A trail is a straight line of free electrons laid down at the meteor's speed. Its field is the coherent Thomson sum
``integral exp(-j*k*path(s)) ds`` around the point where the TX-trail-RX path is shortest: a Fresnel integral that builds up
as the head passes that point, then decays as ambipolar diffusion widens the trail::

    amplitude ~ exp(-|k_s|^2 * (r0^2/4 + D*t)),      |k_s| = (4*pi/lambda) * cos(half the scattering angle)

which gives the classical power time constant ``lambda^2 sec^2(phi) / (32*pi^2*D)`` (McKinley, Meteor Science and
Engineering, 1961, ch. 8-9). Limits: underdense only (below 2.4e14 electrons/m), uniform line density, one diffusion
clock for the whole trail, started when the head passes the specular point or the end of the trail nearest to it (the weak
echo of a trail that misses the specular point by many kilometres is therefore only good to about 7 dB), no head echo, no
wind shear or Faraday rotation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import fresnel

from torchsig.world.contracts import C_LIGHT_MPS, PathTrack
from torchsig.world.frames import ecef_to_lla, unit
from torchsig.world.occlusion.earth import EarthOcclusion
from torchsig.world.occlusion.sampling import adaptive_knots
from torchsig.world.occlusion.targets import bistatic_gain, through_earth, two_leg

if TYPE_CHECKING:
    from torchsig.world.contracts import Trajectory
    from torchsig.world.occlusion.targets import TwoLeg
    from torchsig.world.scene import Receiver, Transmitter, WorldScene

__all__ = ["MeteorScatter", "MeteorTrail", "ambipolar_diffusion_m2_s", "meteor_track"]

_CLASSICAL_RADIUS_M = 2.8179403262e-15
_THOMSON_RCS_M2 = 4.0 * math.pi * _CLASSICAL_RADIUS_M**2
_UNDERDENSE_LIMIT = 2.4e14
_TRAIL_HEIGHTS_M = (70e3, 120e3)


def ambipolar_diffusion_m2_s(height_m: float) -> float:
    """Diffusion coefficient ``log10 D[cm^2/s] = 0.067*h[km] - 1.6`` (Greenhow & Neufeld 1955, quoted from a secondary source)."""
    if not _TRAIL_HEIGHTS_M[0] <= height_m <= _TRAIL_HEIGHTS_M[1]:
        raise ValueError("meteor trails form between 70 and 120 km")
    return 1e-4 * 10.0 ** (0.067 * height_m / 1e3 - 1.6)


@dataclass(frozen=True)
class MeteorTrail:
    """Straight trail starting at ``start_ecef_m`` at ``start_s`` and growing along ``velocity_ecef_mps`` to ``length_m``.

    ``wind_ecef_mps`` moves the whole trail and thereby gives the echo its Doppler. ``diffusion_m2_s=None`` uses
    :func:`ambipolar_diffusion_m2_s` at the height of the start point.
    """

    start_ecef_m: tuple[float, float, float]
    velocity_ecef_mps: tuple[float, float, float]
    start_s: float
    electrons_per_m: float
    length_m: float = 15e3
    initial_radius_m: float = 0.5
    diffusion_m2_s: float | None = None
    wind_ecef_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate the underdense regime."""
        if not 0.0 < self.electrons_per_m <= _UNDERDENSE_LIMIT:
            raise ValueError(f"only underdense trails are modelled: electrons_per_m must be in (0, {_UNDERDENSE_LIMIT:g}]")
        if self.length_m <= 0.0 or self.initial_radius_m < 0.0 or np.linalg.norm(self.velocity_ecef_mps) <= 0.0:
            raise ValueError("length and speed must be positive and initial_radius_m non-negative")

    @property
    def diffusion(self) -> float:
        """Diffusion coefficient in use [m^2/s]."""
        return ambipolar_diffusion_m2_s(float(ecef_to_lla(np.asarray(self.start_ecef_m))[2])) if self.diffusion_m2_s is None else self.diffusion_m2_s


@dataclass(frozen=True)
class _SpecularPoint:
    """Trajectory of the shortest-path point on the drifting trail line."""

    trail: MeteorTrail
    tx: Trajectory
    rx: Trajectory

    def solve(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Point, its distance along the trail, and the second derivative of TX-trail-RX path length there."""
        along = unit(self.trail.velocity_ecef_mps)
        base = np.asarray(self.trail.start_ecef_m) + (t - self.trail.start_s)[:, None] * np.asarray(self.trail.wind_ecef_mps)
        ends = [node.state_ecef(t)[0] for node in (self.tx, self.rx)]
        s = np.zeros(t.size)
        for _ in range(50):  # sum of two convex distances: Newton with the path-length scale as step limit
            slope, curve, scale = np.zeros(t.size), np.zeros(t.size), np.full(t.size, np.inf)
            for end in ends:
                d = base + s[:, None] * along - end
                r = np.linalg.norm(d, axis=-1)
                c = (d @ along) / r
                slope, curve, scale = slope + c, curve + (1.0 - c * c) / r, np.minimum(scale, r)
            step = np.clip(-slope / np.maximum(curve, 1e-12), -scale, scale)
            s = s + step
            if np.max(np.abs(step)) < 1e-6:  # noqa: PLR2004 - one micrometre
                break
        return base + s[:, None] * along, s, curve

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Position (velocity is only needed for a delay rate, which is not used)."""
        p = self.solve(np.atleast_1d(np.asarray(t_s, dtype=np.float64)))[0]
        return p, np.tile(np.asarray(self.trail.wind_ecef_mps, dtype=np.float64), (len(p), 1))


def meteor_track(trail: MeteorTrail, tx: Trajectory, rx: Trajectory, *, t_start_s: float, t_stop_s: float, carrier_hz: float, earth: EarthOcclusion | None = None, name: str = "meteor") -> PathTrack:
    """Trail echo between isotropic antennas over receive times ``[t_start_s, t_stop_s]``.

    The gain omits the dipole factor ``sin(angle between electric field and scattered ray)``, which :class:`MeteorScatter`
    takes from the antennas. ``earth`` applies horizon diffraction to each leg; without it the Earth is transparent. ``info``
    holds ``specular_time_s`` (head passes the shortest-path point, transmitter-to-trail time ignored),
    ``power_decay_time_s`` (1/e), ``diffusion_m2_s`` and ``peak_rcs_m2``.
    """
    if not t_stop_s > t_start_s:
        raise ValueError("t_stop_s must exceed t_start_s")
    wavelength = C_LIGHT_MPS / carrier_hz
    k = 2.0 * math.pi / wavelength
    speed, diffusion = float(np.linalg.norm(trail.velocity_ecef_mps)), trail.diffusion
    point = _SpecularPoint(trail, tx, rx)
    crossing = trail.start_s + float(point.solve(np.array([trail.start_s]))[1][0]) / speed
    # a trail that misses the specular point echoes from its nearer end, which is as old as the head's passage there
    formed = min(max(crossing, trail.start_s), trail.start_s + trail.length_m / speed)

    def rcs_amplitude(t: np.ndarray) -> tuple[np.ndarray, TwoLeg, np.ndarray]:
        leg = two_leg(tx, point, rx, t)
        when = leg.scatter_time_s
        _, s0, curve = point.solve(when)
        head = np.clip(speed * (when - trail.start_s), 0.0, trail.length_m)
        scale = np.sqrt(2.0 * curve / wavelength)
        s1, c1 = fresnel((head - s0) * scale)
        s2, c2 = fresnel(-s0 * scale)
        line = ((c1 - c2) - 1j * (s1 - s2)) / scale
        ks2 = k * k * np.sum((leg.scattered - leg.incident) ** 2, axis=-1)
        loss = np.exp(-ks2 * (0.25 * trail.initial_radius_m**2 + diffusion * np.maximum(when - formed, 0.0)))
        # free electrons re-radiate in antiphase with the incident field
        return -math.sqrt(_THOMSON_RCS_M2) * trail.electrons_per_m * line * loss, leg, ks2

    def gain(t: np.ndarray) -> tuple[np.ndarray, TwoLeg]:
        amp, leg, _ = rcs_amplitude(t)
        return amp * bistatic_gain(1.0, leg.r1_m, leg.r2_m, wavelength), leg

    first = trail.start_s + 1e-6
    knots = np.unique(np.concatenate([np.linspace(t_start_s, t_stop_s, 33), np.clip([first, *(crossing + np.linspace(-0.2, 0.2, 81))], t_start_s, t_stop_s)]))
    amp, leg, ks2 = rcs_amplitude(knots)
    peak = float(np.max(np.abs(gain(knots)[0]))) or 1.0
    line = np.polynomial.Polynomial.fit(knots, leg.delay_s, 1)

    def columns(t: np.ndarray) -> np.ndarray:
        g, at = gain(t)
        return np.stack([2.0 * math.pi * carrier_hz * (at.delay_s - line(t)) + 0j, g / peak], axis=-1)

    t, _ = adaptive_knots(columns, knots, np.array([5e-3, 2e-3]))
    g, leg = gain(t)
    info = {"specular_time_s": crossing, "power_decay_time_s": 1.0 / (2.0 * diffusion * float(np.mean(ks2))), "diffusion_m2_s": diffusion, "peak_rcs_m2": float(np.max(np.abs(amp)) ** 2)}
    track = PathTrack("scatter", name, t, leg.delay_s, g, aoa_ecef=leg.aoa_ecef, aod_ecef=leg.aod_ecef, info=info)
    return track if earth is None else through_earth(track, point, tx, rx, earth, wavelength)


@dataclass(frozen=True)
class MeteorScatter:
    """``scatter_models`` entry of ``torchsig.world.scene.WorldScene`` adding meteor trails to every link.

    ``earth`` hides trails below either end's horizon; ``None`` treats the Earth as transparent.
    """

    trails: tuple[MeteorTrail, ...]
    earth: EarthOcclusion | None = field(default_factory=EarthOcclusion)

    def __call__(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float) -> list[PathTrack]:
        """Trail tracks with the dipole re-radiation pattern of free electrons between the actual antennas."""
        tracks = [meteor_track(m, tx.trajectory, rx.trajectory, t_start_s=float(t_s[0]), t_stop_s=float(t_s[-1]), carrier_hz=carrier_hz, earth=self.earth, name=f"meteor{i}") for i, m in enumerate(self.trails)]
        return [_thomson(scene, tx, rx, trk) for trk in tracks]


def _thomson(scene: WorldScene, tx: Transmitter, rx: Receiver, track: PathTrack) -> PathTrack:
    """Electrons oscillate along the incident field and radiate its part transverse to the scattered ray: ``e_rx . e_tx``."""
    e_tx = scene.antenna_field(tx, track.t_s - track.delay_s, track.aod_ecef, tx.carrier_hz)
    e_rx = scene.antenna_field(rx, track.t_s, track.aoa_ecef, tx.carrier_hz)
    return replace(track, gain=track.gain * np.sum(e_rx * e_tx, axis=-1))
