"""Bistatic scattering from moving targets as extra propagation tracks TX -> scatterer -> RX.

Every scattering point follows its own trajectory (body motion + attitude + rotor or wing motion) and both legs are solved
for light time, so body Doppler, micro-Doppler and glint all come from path length alone. Track gain is the bistatic radar
equation for isotropic antennas, ``sqrt(lambda^2*sigma / ((4*pi)^3 * r1^2 * r2^2))``; multiply by the antenna amplitude
patterns along ``aod_ecef`` and ``aoa_ecef``.

Scattering model
----------------
* Scattering centres with constant RCS or the geometric-optics RCS of an ellipsoid (:class:`EllipsoidRCS`).
* Blades and wings as uniform line scatterers: the track follows the middle of the line and its gain is the coherent sum
  over the line, ``sinc(path difference root to tip / lambda)`` - the blade flash.
* The shadow-forming wave, ``4*pi*|integral exp(j k (s - i).x) dA|^2/lambda^2`` over the silhouette seen from the
  transmitter, with Huygens obliquity ``(1 + cos)/2``. It equals the forward-scatter RCS at 180 degrees bistatic angle and
  fades through its sidelobes as the angle closes, so the total passes smoothly from shadow to reflection.

Limits: no multiple scattering, shadowing of one scatterer by another, polarisation or edge diffraction; RCS values attached
to the built-in targets are nominal round numbers, not measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from torchsig.sessions.clock import derive_seed
from torchsig.world.antennas import FixedAttitude
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, Trajectory
from torchsig.world.frames import unit
from torchsig.world.occlusion import silhouettes
from torchsig.world.occlusion.earth import EarthOcclusion
from torchsig.world.occlusion.forward_scatter import attitude_of
from torchsig.world.occlusion.fresnel import silhouette_transform
from torchsig.world.occlusion.sampling import adaptive_knots, resample_track
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import knot_spline

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchsig.world.antennas import Attitude
    from torchsig.world.occlusion.silhouettes import Body, FlappingWing, Rotor
    from torchsig.world.scene import Receiver, Transmitter, WorldScene

__all__ = [
    "TARGET_KINDS",
    "EllipsoidRCS",
    "ScatteringCentre",
    "Swerling",
    "Target",
    "TargetScatter",
    "TwoLeg",
    "bistatic_gain",
    "make_target",
    "sampled_track",
    "target_tracks",
    "through_earth",
    "two_leg",
]

_PHASE_TOL_RAD = 5e-3
_GAIN_TOL = 1e-3  # of the strongest value on the track
_TONES = 256
_CHUNK = 16_384
_MOMENT_S = 1e-3
_STRAIGHT = 1e-12  # sine of the bend at the target below which rounding hides the direction of the bisector


@dataclass(frozen=True)
class TwoLeg:
    """Vacuum TX -> point -> RX solution at ``K`` receive times."""

    delay_s: np.ndarray
    r1_m: np.ndarray
    r2_m: np.ndarray
    aod_ecef: np.ndarray
    aoa_ecef: np.ndarray
    incident: np.ndarray  # (K, 3) propagation direction arriving at the point, ECEF axes at the scattering instant
    scattered: np.ndarray  # (K, 3) propagation direction leaving the point, same axes
    scatter_time_s: np.ndarray


@dataclass(frozen=True)
class _MovingPoint:
    """Trajectory of a body-frame point ``offset(t) -> (N, 3)``."""

    trajectory: Trajectory
    attitude: Attitude
    offset: Callable[[np.ndarray], np.ndarray]

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Position of the point; the velocity is the body's, good enough for light time but not for ``delay_rate``."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        p, v = self.trajectory.state_ecef(t)
        return p + np.einsum("nij,nj->ni", self.attitude.rotation(t, p, v), self.offset(t)), v


def two_leg(tx: Trajectory, point: Trajectory, rx: Trajectory, t_rx_s: np.ndarray) -> TwoLeg:
    """Solve the RX leg, then the TX leg at the instant the wave met the point."""
    t = np.atleast_1d(np.asarray(t_rx_s, dtype=np.float64))
    down = light_time(point, rx, t)
    hit = t - down.delay_s
    up = light_time(tx, point, hit)
    return TwoLeg(up.delay_s + down.delay_s, up.delay_s * C_LIGHT_MPS, down.delay_s * C_LIGHT_MPS, up.aod_ecef, down.aoa_ecef, -up.aoa_ecef, down.aod_ecef, hit)


def bistatic_gain(rcs_m2: np.ndarray | float, r1_m: np.ndarray, r2_m: np.ndarray, wavelength_m: float) -> np.ndarray:
    """Amplitude ``sqrt(P_rx/P_tx)`` between isotropic antennas (bistatic radar equation, Willis, Bistatic Radar, eq. 4.1)."""
    return wavelength_m * np.sqrt(rcs_m2) / ((4.0 * math.pi) ** 1.5 * r1_m * r2_m)


@dataclass(frozen=True)
class EllipsoidRCS:
    """Geometric-optics RCS of a conducting ellipsoid: ``pi * R1 * R2`` at the specular point, for any bistatic angle.

    ``sigma = pi (a b c)^2 / (a^2 l^2 + b^2 m^2 + c^2 n^2)^2`` with ``(l, m, n)`` the bisector direction in body axes. ``scale``
    multiplies it (reflectivity, or calibration to a known mean). Valid when every radius of curvature exceeds a wavelength.
    A wave that passes straight on has no bisector; see :meth:`normal_across`.
    """

    semi_axes_m: tuple[float, float, float]
    scale: float = 1.0

    def __call__(self, bisector_body: np.ndarray) -> np.ndarray:
        """RCS [m^2] for unit bisector vectors ``(N, 3)``."""
        axes = np.asarray(self.semi_axes_m)
        return self.scale * math.pi * float(np.prod(axes)) ** 2 / np.sum((bisector_body * axes) ** 2, axis=-1) ** 2

    def normal_across(self, incident_body: np.ndarray) -> np.ndarray:
        """Unit bisectors ``(N, 3)`` that give the limit of the RCS as the wave leaves along ``incident_body`` ``(N, 3)``.

        The bisector is then across the ray, in a direction set by the approach. All directions give the same RCS only if the
        body is round about the ray; otherwise there is no limit and this raises ``ValueError``.
        """
        u = unit(np.cross(incident_body, np.eye(3)[np.argmin(np.abs(incident_body), axis=-1)]))
        a, b = u * self.semi_axes_m, np.cross(incident_body, u) * self.semi_axes_m
        # |axes * bisector|^2 swings by the hypotenuse about half the sum of squares; the RCS goes as its inverse square
        if np.any(np.hypot(np.sum(a**2 - b**2, axis=-1), 2.0 * np.sum(a * b, axis=-1)) > 0.5 * _GAIN_TOL * np.sum(a**2 + b**2, axis=-1)):
            raise ValueError("transmitter, target and receiver stay in one line, where the RCS of an ellipsoid that is not round about that line has no defined value; move one of them or use a constant RCS")
        return u


@dataclass(frozen=True)
class ScatteringCentre:
    """Point fixed in body axes with constant (float) or aspect-dependent RCS."""

    offset_m: tuple[float, float, float]
    rcs_m2: float | EllipsoidRCS

    def rcs(self, bisector_body: np.ndarray) -> np.ndarray:
        """RCS [m^2] along unit bisector vectors ``(N, 3)``."""
        return self.rcs_m2(bisector_body) if isinstance(self.rcs_m2, EllipsoidRCS) else np.full(len(bisector_body), float(self.rcs_m2))


@dataclass(frozen=True)
class Swerling:
    """Swerling RCS fluctuation as a stationary random process with unit mean.

    Cases 1 and 2 have an exponential distribution (many equal scatterers), 3 and 4 a chi-square one with four degrees of
    freedom (one dominant scatterer); case 0 does not fluctuate. The odd cases are slow: with ``decorrelation_time_s=None``
    one draw holds for the whole track. The even cases are fast: ``None`` uses the time in which the changing aspect moves the
    two-way path across the body by one wavelength, ``lambda / (D * |d(i - s)/dt|)`` (``lambda/(2*D*omega)`` monostatic).

    The underlying complex field has correlation ``exp(-(pi^2/6)*(dt/T)^2)``, the Gaussian matched to the ``sinc(dt/T)`` of
    scatterers spread evenly over ``D``. Only the RCS fluctuates; the phase stays with the path delay.
    """

    case: int
    decorrelation_time_s: float | None = None

    def __post_init__(self) -> None:
        """Validate the case number."""
        if self.case not in range(5):
            raise ValueError("Swerling case must be 0, 1, 2, 3 or 4")
        if self.decorrelation_time_s is not None and self.decorrelation_time_s <= 0.0:
            raise ValueError("decorrelation_time_s must be positive")

    def power(self, t_s: np.ndarray, decorrelation_time_s: float, seed: int) -> np.ndarray:
        """RCS multiplier at any times; the same seed always gives the same function of time."""
        t = np.asarray(t_s, dtype=np.float64)
        if self.case == 0:
            return np.ones_like(t)
        out = np.zeros_like(t)
        looks = 1 if self.case <= 2 else 2  # noqa: PLR2004 - cases 3 and 4 average two exponentials
        for look in range(looks):
            rng = np.random.default_rng(derive_seed(seed, "swerling", str(self.case), look))
            amp = (rng.standard_normal(_TONES) + 1j * rng.standard_normal(_TONES)) / math.sqrt(2.0 * _TONES)
            omega = rng.standard_normal(_TONES) * math.pi / (math.sqrt(3.0) * decorrelation_time_s)
            for lo in range(0, t.size, _CHUNK):
                part = slice(lo, lo + _CHUNK)
                out[part] += np.abs(np.exp(1j * np.outer(t[part], omega)) @ amp) ** 2 / looks
        return out


@dataclass(frozen=True)
class Target:
    """Moving body with scattering centres; ``body.movers`` (rotors, wings) scatter by themselves."""

    body: Body
    trajectory: Trajectory
    centres: tuple[ScatteringCentre, ...]
    attitude: Attitude | None = None  # default: the trajectory's own rotation, else nose along the velocity
    swerling: Swerling = field(default_factory=lambda: Swerling(0))


def sampled_track(
    path: Callable[[np.ndarray], TwoLeg],
    gain: Callable[[np.ndarray, TwoLeg], np.ndarray],
    knots: np.ndarray,
    carrier_hz: float,
    path_id: str,
    kind: str,
    max_knots: int,
    info: dict[str, object],
) -> PathTrack:
    """Sample one path, adding to ``knots`` until carrier phase (5 mrad) and gain (1e-3 of its peak) survive interpolation."""
    ref = path(knots)
    line = np.polynomial.Polynomial.fit(knots, ref.delay_s, 1)
    peak = float(np.max(np.abs(gain(knots, ref))))
    scale = 2.0 * math.pi * carrier_hz

    def columns(t: np.ndarray) -> np.ndarray:
        leg = path(t)
        return np.stack([scale * (leg.delay_s - line(t)) + 0j, gain(t, leg) / (peak or 1.0)], axis=-1)

    t, _ = adaptive_knots(columns, knots, np.array([_PHASE_TOL_RAD, _GAIN_TOL]), max_knots=max_knots)
    leg = path(t)
    return PathTrack(kind, path_id, t, leg.delay_s, gain(t, leg).astype(np.complex128), aoa_ecef=leg.aoa_ecef, aod_ecef=leg.aod_ecef, info=info)


def _forward_gain(target: Target, wavelength_m: float) -> Callable[[np.ndarray, TwoLeg], np.ndarray]:
    """Fraunhofer field of the shadow-forming wave."""
    k = 2.0 * math.pi / wavelength_m

    def gain(_t: np.ndarray, leg: TwoLeg) -> np.ndarray:
        pos, vel = target.trajectory.state_ecef(leg.scatter_time_s)
        u = unit(np.cross(leg.incident, np.eye(3)[np.argmin(np.abs(leg.incident[0]))]))
        screen = np.stack([u, np.cross(leg.incident, u)], axis=1)
        seg = target.body.silhouette(leg.scatter_time_s, screen @ target.attitude.rotation(leg.scatter_time_s, pos, vel), 1e-3 * target.body.extent_m)
        pattern = silhouette_transform(seg, -k * np.einsum("nij,nj->ni", screen, leg.scattered))
        oblique = 0.5 * (1.0 + np.sum(leg.incident * leg.scattered, axis=-1))
        return -1j * pattern * oblique / (4.0 * math.pi * leg.r1_m * leg.r2_m)

    return gain


def target_tracks(
    target: Target,
    tx: Trajectory,
    rx: Trajectory,
    *,
    t_start_s: float,
    t_stop_s: float,
    carrier_hz: float,
    forward: bool = True,
    earth: EarthOcclusion | None = None,
    seed: int = 0,
    name: str = "target",
    max_knots: int = 400_000,
) -> list[PathTrack]:
    """All scattered paths of one target over receive times ``[t_start_s, t_stop_s]``.

    Returns one ``"scatter"`` track per scattering centre, one ``"micro"`` track per blade or wing and, with ``forward``, one
    ``"forward"`` track. Pass ``forward=False`` when an ``OcclusionEffect`` for the same body acts on the direct path.
    ``earth`` applies horizon diffraction to each leg, which over-the-horizon aircraft scatter needs. Knots
    are refined until carrier phase and gain interpolate to 5 mrad and 1e-3 of the peak. ``info`` holds ``bistatic_deg``,
    ``rcs_m2`` and ``decorrelation_time_s``; blade tracks also ``tip_doppler_hz``, the largest half-range of Doppler between
    root and tip. Blade and forward tracks have ``far_field``: path differences across the blade, or the whole body, linear to
    lambda/16. A forward track without it is the Fraunhofer field used too close, and can exceed the direct signal; use
    ``OcclusionEffect`` there.
    """
    if not t_stop_s > t_start_s:
        raise ValueError("t_stop_s must exceed t_start_s")
    if carrier_hz <= 0.0:
        raise ValueError("carrier_hz must be positive")
    wavelength = C_LIGHT_MPS / carrier_hz
    target = replace(target, attitude=attitude_of(target.trajectory, target.attitude))
    knots = np.linspace(t_start_s, t_stop_s, 33)
    centre = _MovingPoint(target.trajectory, target.attitude, lambda t: np.zeros((t.size, 3)))

    def body_axes(leg: TwoLeg, vec_ecef: np.ndarray) -> np.ndarray:
        pos, vel = target.trajectory.state_ecef(leg.scatter_time_s)
        return np.einsum("nji,nj->ni", target.attitude.rotation(leg.scatter_time_s, pos, vel), vec_ecef)

    def centre_rcs(c: ScatteringCentre, point: Trajectory, t: np.ndarray, leg: TwoLeg) -> np.ndarray:
        bend = leg.scattered - leg.incident
        straight = np.linalg.norm(bend, axis=-1) < _STRAIGHT
        if straight.any():  # a target crossing the line takes the direction of its motion, seen a moment later; one that stays on it has none
            later = two_leg(tx, point, rx, t[straight] + _MOMENT_S)
            bend[straight] = later.scattered - later.incident
            straight = np.linalg.norm(bend, axis=-1) < _STRAIGHT
        normal = unit(body_axes(leg, bend))
        if straight.any() and isinstance(c.rcs_m2, EllipsoidRCS):
            normal[straight] = c.rcs_m2.normal_across(body_axes(leg, leg.incident)[straight])
        return c.rcs(normal)

    ref = two_leg(tx, centre, rx, knots)
    aspect = body_axes(ref, ref.scattered - ref.incident)
    turn = float(np.max(np.linalg.norm(np.gradient(aspect, knots, axis=0), axis=-1)))
    memory = target.swerling.decorrelation_time_s
    if memory is None:
        memory = math.inf if target.swerling.case % 2 or turn == 0.0 else wavelength / (2.0 * target.body.extent_m * turn)
    noise_seed = derive_seed(seed, "target_rcs", name)

    def fading(leg: TwoLeg) -> np.ndarray:
        return np.sqrt(target.swerling.power(leg.scatter_time_s, memory, noise_seed))

    info = {"bistatic_deg": 180.0 - np.degrees(np.arccos(np.clip(np.sum(ref.incident * ref.scattered, axis=-1), -1.0, 1.0)))[[0, -1]], "decorrelation_time_s": memory}
    out = []
    for i, c in enumerate(target.centres):
        point = _MovingPoint(target.trajectory, target.attitude, lambda t, c=c: np.tile(np.asarray(c.offset_m, dtype=np.float64), (t.size, 1)))

        def gain(t: np.ndarray, leg: TwoLeg, c: ScatteringCentre = c, point: _MovingPoint = point) -> np.ndarray:
            return bistatic_gain(centre_rcs(c, point, t, leg), leg.r1_m, leg.r2_m, wavelength) * fading(leg)

        rcs = float(np.mean(centre_rcs(c, centre, knots, ref)))
        out.append(sampled_track(lambda t, p=point: two_leg(tx, p, rx, t), gain, knots, carrier_hz, f"{name}/centre{i}", "scatter", max_knots, {**info, "rcs_m2": rcs}))
    for i, mover in enumerate(target.body.movers):
        out += _mover_tracks(target, mover, tx, rx, knots, carrier_hz, f"{name}/mover{i}", max_knots, info)
    if forward:
        curvature = 0.5 * target.body.extent_m**2 * float(np.max(1.0 / ref.r1_m + 1.0 / ref.r2_m))
        detail = {**info, "far_field": curvature < wavelength / 16.0}
        out.append(sampled_track(lambda t: two_leg(tx, centre, rx, t), _forward_gain(target, wavelength), knots, carrier_hz, f"{name}/forward", "forward", max_knots, detail))
    return out if earth is None else [through_earth(trk, target.trajectory, tx, rx, earth, wavelength) for trk in out]


def through_earth(track: PathTrack, body: Trajectory, tx: Trajectory, rx: Trajectory, earth: EarthOcclusion, wavelength_m: float) -> PathTrack:
    """Apply horizon diffraction to both legs of a path scattered by ``body``, adding knots until the loss interpolates to 1e-3 of its strongest value."""
    delay = knot_spline(track.t_s, track.delay_s)

    def loss(t: np.ndarray) -> np.ndarray:
        mid = body.state_ecef(t)[0]
        return (earth.leg_amplitude(tx.state_ecef(t - delay(t))[0], mid, wavelength_m) * earth.leg_amplitude(rx.state_ecef(t)[0], mid, wavelength_m))[:, None]

    knots, factor = adaptive_knots(loss, track.t_s, _GAIN_TOL * float(loss(track.t_s).max()))
    fine = resample_track(track, knots)
    return replace(fine, gain=fine.gain * factor[:, 0])


def _mover_tracks(target: Target, mover: Rotor | FlappingWing, tx: Trajectory, rx: Trajectory, knots: np.ndarray, carrier_hz: float, path_id: str, max_knots: int, info: dict[str, object]) -> list[PathTrack]:
    """One track per blade: delay of its mid-point, gain from the coherent sum along its length."""
    wavelength = C_LIGHT_MPS / carrier_hz
    rcs = mover.peak_rcs_m2(wavelength)
    rate = abs(getattr(mover, "rate_hz", 0.0)) or getattr(mover, "beat_hz", 0.0)
    dense = np.linspace(knots[0], knots[-1], max(knots.size, math.ceil(24.0 * rate * (knots[-1] - knots[0])) + 1))  # 24 per turn: no aliasing of the motion itself
    out = []
    for b in range(mover.lines(knots[:1]).shape[0]):

        def at(fraction: float, b: int = b) -> _MovingPoint:
            return _MovingPoint(target.trajectory, target.attitude, lambda t: np.einsum("k,nkj->nj", np.array([1.0 - fraction, fraction]), mover.lines(t)[b]))

        root, middle, tip = at(0.0), at(0.5), at(1.0)

        def span(t: np.ndarray, root: _MovingPoint = root, tip: _MovingPoint = tip) -> np.ndarray:
            return (two_leg(tx, tip, rx, t).delay_s - two_leg(tx, root, rx, t).delay_s) * carrier_hz

        def gain(t: np.ndarray, leg: TwoLeg, span: Callable[[np.ndarray], np.ndarray] = span) -> np.ndarray:
            return bistatic_gain(rcs, leg.r1_m, leg.r2_m, wavelength) * np.sinc(span(t))

        length = float(np.linalg.norm(np.diff(mover.lines(knots[:1])[b, 0], axis=0)))
        legs = two_leg(tx, middle, rx, dense)
        sag = length**2 / 8.0 * float(np.max(1.0 / legs.r1_m + 1.0 / legs.r2_m))
        swing = float(np.max(np.abs(np.gradient(span(dense), dense))))
        detail = {**info, "rcs_m2": rcs, "tip_doppler_hz": swing, "far_field": sag < wavelength / 16.0}
        out.append(sampled_track(lambda t, m=middle: two_leg(tx, m, rx, t), gain, dense, carrier_hz, f"{path_id}/blade{b}", "micro", max_knots, detail))
    return out


# kind -> (body factory, scattering centres, whether it flies along its velocity); RCS values are nominal
_AIRLINER = (((17.0, 0.0, 0.0), 2.0), ((4.0, 5.75, -2.3), 10.0), ((4.0, -5.75, -2.3), 10.0), ((0.0, 0.0, 0.0), 20.0), ((-3.0, 17.9, 0.2), 1.0), ((-3.0, -17.9, 0.2), 1.0), ((-16.0, 0.0, 4.0), 10.0))
TARGET_KINDS: dict[str, tuple[Callable[[], Body], tuple[ScatteringCentre, ...], bool]] = {
    "airliner": (silhouettes.airliner, tuple(ScatteringCentre(p, s) for p, s in _AIRLINER), True),
    "light_aircraft": (silhouettes.light_aircraft, (ScatteringCentre((3.0, 0.0, 0.0), 1.0), ScatteringCentre((0.5, 0.0, 0.7), 1.0), ScatteringCentre((-4.0, 0.0, 0.8), 0.5)), True),
    "helicopter": (silhouettes.helicopter, (ScatteringCentre((1.0, 0.0, 0.0), 3.0), ScatteringCentre((0.0, 0.0, 1.9), 1.0), ScatteringCentre((-6.8, 0.0, 0.8), 0.5)), True),
    "quadrotor": (silhouettes.quadrotor, (ScatteringCentre((0.0, 0.0, 0.0), 0.01),), False),
    "bird": (silhouettes.bird, (ScatteringCentre((0.0, 0.0, 0.0), 0.005),), True),
    "balloon": (silhouettes.balloon, (ScatteringCentre((0.0, 0.0, -20.0), 0.01),), False),
    "wind_turbine": (silhouettes.wind_turbine, (ScatteringCentre((0.0, 0.0, 60.0), 100.0), ScatteringCentre((0.0, 0.0, 90.0), 30.0)), False),
}


@dataclass(frozen=True)
class TargetScatter:
    """``scatter_models`` entry of ``torchsig.world.scene.WorldScene`` adding the tracks of some targets to every link.

    With ``forward=False`` give the scene an ``OcclusionEffect`` for each body instead; never use both. ``earth`` hides
    targets below either end's horizon; ``None`` treats the Earth as transparent.
    """

    targets: tuple[Target, ...]
    forward: bool = True
    earth: EarthOcclusion | None = field(default_factory=EarthOcclusion)
    seed: int = 0

    def __call__(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float) -> list[PathTrack]:
        """Tracks between two scene nodes with antenna patterns and polarisation applied."""
        tracks = []
        for i, target in enumerate(self.targets):
            seed = derive_seed(self.seed, "target_scatter", f"{tx.id}|{rx.id}", i)
            tracks += target_tracks(target, tx.trajectory, rx.trajectory, t_start_s=float(t_s[0]), t_stop_s=float(t_s[-1]), carrier_hz=carrier_hz, forward=self.forward, earth=self.earth, seed=seed, name=f"target{i}")
        return [scene.with_antennas(tx, rx, trk, mirror=trk.kind != "forward", add_knots=True) for trk in tracks]


def make_target(kind: str, trajectory: Trajectory, *, attitude: Attitude | None = None, swerling: Swerling | None = None) -> Target:
    """Built-in target with nominal scattering centres (``TARGET_KINDS``); aircraft and birds point along their velocity and the
    rest stay level unless the trajectory or ``attitude`` says otherwise.
    """
    if kind not in TARGET_KINDS:
        raise KeyError(f"unknown target {kind!r}; choose from {sorted(TARGET_KINDS)}")
    factory, centres, flies = TARGET_KINDS[kind]
    return Target(factory(), trajectory, centres, attitude or (None if flies or hasattr(trajectory, "rotation") else FixedAttitude()), swerling or Swerling(0))
