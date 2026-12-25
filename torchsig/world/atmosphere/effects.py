"""Atmospheric ``PropagationEffect`` classes: they turn vacuum path tracks into what the medium really delivers.

Each quantity has one owner, so the effects combine in any order:

=====================  ==============================================================================================
Effect                 Owns
=====================  ==============================================================================================
``TroposphereEffect``  mean neutral delay (group = phase), ray bending of ``aoa``/``aod``, defocusing of high links
``IonosphereEffect``   plasma group delay and carrier advance, TEC and Faraday rotation (reported in ``info``)
``GasRainEffect``      absorption by oxygen, water vapour, rain and cloud
``ScintillationEffect``  fluctuations of delay, phase and amplitude from turbulence and plasma irregularities
``DuctingEffect``      ground reflection, horizon diffraction, ducting and terrain for links near the surface
=====================  ==============================================================================================

The geometry decides what applies. A link sees only the air between its ends: a balloon at 25 km looking up gets the
residual atmosphere above it, a terrestrial link gets no ionosphere. For a path scattered by a target set
``track.info["via_ecef"]`` ``(K, 3)`` to the scatterer's position; both legs are then evaluated. Heights are ellipsoidal
and use the same datum as the profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from scipy.interpolate import CubicSpline

from torchsig.sessions.clock import derive_seed
from torchsig.world import frames
from torchsig.world.atmosphere import absorption, ionosphere
from torchsig.world.atmosphere.parabolic import propagation_factor
from torchsig.world.atmosphere.profile import RangeDependentProfile
from torchsig.world.atmosphere.rays import PathGeometry, chord_inside, osculating_geometry, trace_direct
from torchsig.world.atmosphere.troposphere import tropospheric_screen
from torchsig.world.contracts import C_LIGHT_MPS

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchsig.world.atmosphere.parabolic import GroundSurface
    from torchsig.world.atmosphere.profile import AtmosphereProfile
    from torchsig.world.atmosphere.troposphere import FrozenScreen
    from torchsig.world.contracts import PathTrack
    from torchsig.world.epoch import SimEpoch

__all__ = ["DuctingEffect", "GasRainEffect", "IonosphereEffect", "ScintillationEffect", "TroposphereEffect"]

_L1_HZ = 1_575.42e6
_NEGLIGIBLE_VARIANCE = 1e-6  # of the log-amplitude [Np^2]: 0.1 % fades
_SMOOTH_KNOTS = 257
_STRATOSPHERE_M = 15_000.0
_UNIT_NODES, _UNIT_WEIGHTS = (0.5 * (v + shift) for v, shift in zip(np.polynomial.legendre.leggauss(16), (1.0, 0.0), strict=True))  # quadrature on [0, 1]
_FRINGE_CYCLES = 0.125  # of the direct-minus-reflected phase between samples that a cubic spline joins to 1 %
_FRESNEL_FRACTION = 0.5  # of a Fresnel scale sqrt(wavelength * z) that a link may cross between two scintillation knots
_DUCT_SPREAD = 4e-5  # relative path difference of the trapped modes of a 40 M-unit duct


def _legs(track: PathTrack, tx: np.ndarray, rx: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Straight legs of a path: one for direct paths, two through ``info["via_ecef"]``."""
    via = track.info.get("via_ecef")
    if via is None:
        if track.kind == "scatter":
            raise ValueError(f"path {track.path_id!r}: a scattered path needs info['via_ecef'] so the medium can be evaluated on both legs")
        return [(tx, rx)]
    via = np.asarray(via, dtype=np.float64)
    if via.shape != rx.shape:
        raise ValueError(f"path {track.path_id!r}: info['via_ecef'] must have shape {rx.shape}")
    return [(tx, via), (via, rx)]


def _smooth(t: np.ndarray, evaluate: Callable[[np.ndarray], tuple[np.ndarray, ...]]) -> tuple[np.ndarray, ...]:
    """Evaluate slowly varying quantities at up to 257 of the knots and spline them onto all ``t``.

    Densely knotted tracks (kHz for blade flash or fringes) would otherwise repeat an expensive ray trace needlessly.
    """
    if t.size <= _SMOOTH_KNOTS:
        return evaluate(np.arange(t.size))
    index = np.unique(np.linspace(0, t.size - 1, _SMOOTH_KNOTS).round().astype(int))
    return tuple(CubicSpline(t[index], v, axis=0)(t) for v in evaluate(index))


def _scaled(track: PathTrack, amplitude: np.ndarray) -> np.ndarray:
    """Track gain times a per-knot factor, for single-port and array gains."""
    gain = np.asarray(track.gain)
    return gain * (amplitude if gain.ndim == 1 else amplitude[:, None])


def _tilt_up(direction: np.ndarray | None, up: np.ndarray, angle: np.ndarray) -> np.ndarray | None:
    """Rotate unit vectors towards ``up`` by ``angle``."""
    if direction is None:
        return None
    v = np.asarray(direction, dtype=np.float64)
    side = frames.unit(up - np.sum(up * v, axis=-1, keepdims=True) * v)
    return np.cos(angle)[:, None] * v + np.sin(angle)[:, None] * side


@dataclass(frozen=True)
class TroposphereEffect:
    """Refraction by a layered neutral atmosphere: humidity-dependent delay and bent arrival/departure directions.

    Beyond the horizon the delay follows the grazing ray and then the surface, continuous with the line-of-sight value,
    and no loss is applied (that belongs to :class:`DuctingEffect` or a diffraction effect). Ray-tube defocusing is
    applied when one end is above 15 km; for lower links it is part of :class:`DuctingEffect`. For a ``"ground"`` path the
    direct ray's delay and bending are used, which is accurate at the grazing angles where the two rays matter.
    """

    profile: AtmosphereProfile
    name: ClassVar[str] = "troposphere"

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: SimEpoch | None = None) -> PathTrack:  # noqa: ARG002 - protocol signature
        """Add the neutral delay to group and carrier delay, tilt the directions and scale the gain."""
        legs = _legs(track, tx_ecef, rx_ecef)

        def evaluate(i: np.ndarray) -> tuple[np.ndarray, ...]:
            excess, log_gain, beyond = np.zeros(i.size), np.zeros(i.size), np.zeros(i.size)
            tilts = []
            for a, b in legs:
                g = osculating_geometry(a[i], b[i])
                ray = trace_direct(self.profile, g.height_tx_m, g.height_rx_m, g.central_angle_rad, radius_m=g.radius_m)
                excess += ray.excess_path_m
                log_gain += np.where(np.maximum(g.height_tx_m, g.height_rx_m) > _STRATOSPHERE_M, 0.5 * np.log(np.clip(ray.defocus_gain, 1e-6, 10.0)), 0.0)
                beyond = np.maximum(beyond, ray.beyond_horizon)
                tilts.append((ray.departure_elevation_rad - ray.geometric_departure_rad, ray.arrival_elevation_rad - ray.geometric_arrival_rad))
            return excess, log_gain, beyond, tilts[0][0], tilts[-1][1]

        excess, log_gain, beyond, tilt_tx, tilt_rx = _smooth(np.asarray(track.t_s), evaluate)
        delay = excess / C_LIGHT_MPS
        up_tx, up_rx = _up(tx_ecef), _up(rx_ecef)
        return replace(
            track,
            delay_s=track.delay_s + delay,
            phase_delay_s=None if track.phase_delay_s is None else track.phase_delay_s + delay,
            gain=_scaled(track, np.exp(log_gain)),
            aoa_ecef=_tilt_up(track.aoa_ecef, up_rx, tilt_rx),
            aod_ecef=_tilt_up(track.aod_ecef, up_tx, tilt_tx),
            info={**track.info, "troposphere": {"excess_path_m": excess, "elevation_error_rad": tilt_rx, "beyond_horizon": beyond > 0.5}},  # noqa: PLR2004
        )


def _up(ecef: np.ndarray) -> np.ndarray:
    lla = frames.ecef_to_lla(ecef)
    return frames.enu_rotation(lla[:, 0], lla[:, 1])[:, 2, :]


@dataclass(frozen=True)
class IonosphereEffect:
    """Plasma delay from a three-dimensional density model: ``+40.3 TEC/f^2`` on the group, minus the same on the carrier.

    ``info["ionosphere"]`` reports ``tec_el_m2`` and ``faraday_rad``. The rotation is not applied to the gain because that
    needs the antennas' polarisation, and dispersion across the band is not in a track: pass the TEC to
    :func:`~torchsig.world.atmosphere.ionosphere.dispersion_phase` when the signal is wide. Carriers below about three
    times the plasma frequency raise; use :func:`~torchsig.world.atmosphere.ionosphere.skywave_modes` for HF.
    """

    model: ionosphere.ChapmanIonosphere
    name: ClassVar[str] = "ionosphere"

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: SimEpoch) -> PathTrack:
        """Delay the modulation and advance the carrier."""
        t = np.asarray(track.t_s, dtype=np.float64)
        legs = _legs(track, tx_ecef, rx_ecef)

        def evaluate(i: np.ndarray) -> tuple[np.ndarray, ...]:
            parts = [self.model.path_integrals(a[i], b[i], t[i], epoch) for a, b in legs]
            if carrier_hz < 3.0 * ionosphere.plasma_frequency(max(float(p[2].max()) for p in parts)):
                raise ValueError(f"{carrier_hz / 1e6:.3g} MHz is too close to the plasma frequency for a straight-line ionospheric path")
            return sum(p[0] for p in parts), sum(p[1] for p in parts)

        tec, field = _smooth(t, evaluate)
        group, phase = ionosphere.group_and_phase_delay(tec, carrier_hz)
        info = {**track.info, "ionosphere": {"tec_el_m2": tec, "faraday_rad": ionosphere.faraday_rotation(field, carrier_hz)}}
        return replace(track, delay_s=track.delay_s + group, phase_delay_s=track.carrier_delay_s + phase, info=info)


@dataclass(frozen=True)
class GasRainEffect:
    """Absorption along the refracted path: gases (P.676), rain (P.838) and cloud (P.840), as a real gain factor.

    Rain fills the path from the ground to ``rain_height_m`` (default: melting level of the profile) but at most
    ``rain_cell_m`` of it. ``polarisation_tilt_rad`` is 0 for horizontal, pi/2 for vertical and pi/4 for circular.
    Depolarisation and rain scatter are not modelled. Add
    :func:`~torchsig.world.atmosphere.absorption.sky_noise_temperature` to the receiver noise separately.
    """

    profile: AtmosphereProfile
    rain_rate_mm_h: float = 0.0
    rain_cell_m: float = 5000.0
    rain_height_m: float | None = None
    cloud_water_g_m3: float = 0.0
    cloud_layer_m: tuple[float, float] = (1000.0, 2000.0)
    polarisation_tilt_rad: float = 0.25 * math.pi
    name: ClassVar[str] = "gas_rain"

    def loss_db(self, tx_ecef: np.ndarray, rx_ecef: np.ndarray, carrier_hz: float) -> np.ndarray:
        """Absorption [dB] of straight-leg endpoints ``(K, 3)``."""
        g = osculating_geometry(tx_ecef, rx_ecef)
        rays = trace_direct(self.profile, g.height_tx_m, g.height_rx_m, g.central_angle_rad, radius_m=g.radius_m, layer_paths=True)
        loss = absorption.path_gas_attenuation(self.profile, carrier_hz, rays)
        if self.rain_rate_mm_h > 0.0:
            top = absorption.melting_height(self.profile) if self.rain_height_m is None else self.rain_height_m
            slope = np.where(g.height_tx_m < g.height_rx_m, rays.geometric_departure_rad, rays.geometric_arrival_rad)
            loss = loss + 1e-3 * np.minimum(absorption.path_length_below(rays, top), self.rain_cell_m) * absorption.rain_specific_attenuation(carrier_hz, self.rain_rate_mm_h, slope, self.polarisation_tilt_rad)
        if self.cloud_water_g_m3 > 0.0:
            base, top = self.cloud_layer_m
            loss = loss + 1e-3 * absorption.path_length_below(rays, top, base) * self.cloud_water_g_m3 * absorption.cloud_mass_coefficient(carrier_hz)
        return loss

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: SimEpoch | None = None) -> PathTrack:  # noqa: ARG002 - protocol signature
        """Attenuate the gain."""
        legs = _legs(track, tx_ecef, rx_ecef)
        (loss,) = _smooth(np.asarray(track.t_s), lambda i: (sum(self.loss_db(a[i], b[i], carrier_hz) for a, b in legs),))
        return replace(track, gain=_scaled(track, 10.0 ** (-loss / 20.0)), info={**track.info, "absorption_db": loss})


@dataclass(frozen=True)
class ScintillationEffect:
    """Fluctuations from tropospheric turbulence and ionospheric irregularities, correlated between nearby receivers.

    Turbulence: a Kolmogorov screen of strength ``cn2`` [m^-2/3] times the path length below ``turbulence_top_m``, drifting
    with the wind; it adds delay (group and carrier) and weak amplitude scintillation. 1e-15 is calm and dry, 1e-13
    strong and humid. Aperture averaging is not included.

    Ionosphere: ``s4`` is the index of a zenith satellite link at GPS L1. ``ionosphere_model="screen"`` drifts a weak
    (s4 <= 0.4) irregularity screen, common to all links, past every receiver. ``"statistical"`` draws independent
    Cornell/Nakagami fading per path, up to s4 = 1, with decorrelation time ``tau0_s``; its phase is part of ``gain``.
    Links that do not cross 350 km height are unaffected.

    ``knot_rate_hz`` suits slow geometry. A low orbit's pierce point crosses the irregularities at km/s (a 250 m Fresnel
    zone at 3 km/s fades at about 12 Hz): knots too sparse to follow the fades raise with the rate that is needed.
    """

    seed: int
    cn2: float = 0.0
    turbulence_top_m: float = 2000.0
    wind_enu_mps: tuple[float, float, float] = (10.0, 0.0, 0.0)
    s4: float = 0.0
    ionosphere_model: str = "screen"
    ionosphere_drift_enu_mps: tuple[float, float, float] = (100.0, 0.0, 0.0)
    tau0_s: float = 0.7
    knot_rate_hz: float = 50.0
    name: ClassVar[str] = "scintillation"

    def __post_init__(self) -> None:
        """Validate the strengths."""
        if self.cn2 < 0.0 or not 0.0 <= self.s4 <= 1.0 or self.tau0_s <= 0.0 or self.turbulence_top_m <= 0.0 or self.knot_rate_hz <= 0.0:
            raise ValueError("need cn2 >= 0, 0 <= s4 <= 1 and positive tau0_s, turbulence_top_m and knot_rate_hz")
        if self.ionosphere_model not in {"screen", "statistical"}:
            raise ValueError("ionosphere_model is 'screen' or 'statistical'")

    @staticmethod
    def _check_knots(screen: FrozenScreen, point: np.ndarray, ray: np.ndarray, t: np.ndarray, fresnel_m: np.ndarray, used: np.ndarray) -> None:
        """Raise when consecutive ``used`` knots are too far apart on the screen to sample its fades."""
        dt = np.diff(t)
        step = np.diff(point, axis=0) - screen.drift_ecef_mps(point)[:-1] * dt[:, None]
        step = np.linalg.norm(step - np.sum(step * ray[:-1], axis=1, keepdims=True) * ray[:-1], axis=1)
        need = np.divide(step, _FRESNEL_FRACTION * fresnel_m[:-1], out=np.zeros(dt.size), where=used[:-1] & used[1:])
        if np.any(need > 1.0):
            raise ValueError(f"the link crosses scintillation that needs about {math.ceil(np.max(need / dt))} knots per second; raise knot_rate_hz")

    def _turbulence(self, a: np.ndarray, b: np.ndarray, t: np.ndarray, carrier_hz: float) -> tuple[np.ndarray, np.ndarray]:
        """Delay [m] and log-amplitude of one leg."""
        length = np.linalg.norm(b - a, axis=-1)
        ray = (b - a) / length[:, None]
        low = np.where((np.linalg.norm(a, axis=-1) < np.linalg.norm(b, axis=-1))[:, None], a, b)
        sea_level = np.linalg.norm(low, axis=-1) - frames.ecef_to_lla(low)[:, 2]
        s0, s1 = chord_inside(a, b, sea_level + self.turbulence_top_m)
        middle, inside = 0.5 * (s0 + s1), s1 - s0
        screen = tropospheric_screen(self.cn2, wind_enu_mps=self.wind_enu_mps, seed=derive_seed(self.seed, "atmosphere", "turbulence"))
        # one screen in the middle, seen from the Fresnel distance that gives the Rytov variance of the whole stretch
        s = s0[:, None] + inside[:, None] * _UNIT_NODES
        z = (np.maximum(s * (1.0 - s / length[:, None]), 0.0) ** (5.0 / 6.0) @ _UNIT_WEIGHTS) ** 1.2
        variance = inside * screen.log_amplitude_variance(carrier_hz, z)
        if np.any(variance > 0.3):  # noqa: PLR2004
            raise ValueError(f"log-amplitude variance {variance.max():.2f} is beyond weak-scattering theory; reduce cn2, range or frequency")
        point = a + middle[:, None] * ray
        self._check_knots(screen, point, ray, t, np.sqrt(C_LIGHT_MPS / carrier_hz * z), variance > _NEGLIGIBLE_VARIANCE)
        delay, chi = screen.sample(point, t, line_of_sight=ray, fresnel_distance_m=z, carrier_hz=carrier_hz)
        return delay * np.sqrt(inside), chi * np.sqrt(inside) - variance

    def _irregularities(self, a: np.ndarray, b: np.ndarray, t: np.ndarray, carrier_hz: float) -> tuple[np.ndarray, np.ndarray]:
        """Group path [m] (carrier path has the opposite sign) and log-amplitude of one leg."""
        point = ionosphere.pierce_point(a, b)
        hit = np.isfinite(point[:, 0])
        delay, chi = np.zeros(t.size), np.zeros(t.size)
        if hit.any():
            a, b, point = a[hit], b[hit], point[hit]
            d1, d2 = np.linalg.norm(point - a, axis=-1), np.linalg.norm(b - point, axis=-1)
            ray, z = frames.unit(b - a), d1 * d2 / (d1 + d2)
            slant = 1.0 / np.maximum(np.abs(np.sum(ray * frames.unit(point), axis=-1)), 0.05)
            screen = ionosphere.ionospheric_screen(self.s4, _L1_HZ, drift_enu_mps=self.ionosphere_drift_enu_mps, seed=derive_seed(self.seed, "atmosphere", "ionosphere"))
            scale = np.sqrt(slant) * (_L1_HZ / carrier_hz) ** 2
            variance = scale**2 * screen.log_amplitude_variance(carrier_hz, z)
            if np.any(variance > 0.09):  # noqa: PLR2004 - S4 = 0.6
                raise ValueError(f"S4 reaches {2.0 * math.sqrt(variance.max()):.2f} on this link, beyond weak scattering; use ionosphere_model='statistical'")
            used = (variance > _NEGLIGIBLE_VARIANCE) & np.append(np.diff(np.flatnonzero(hit)) == 1, True)
            self._check_knots(screen, point, ray, t[hit], np.sqrt(C_LIGHT_MPS / carrier_hz * z), used)
            path, amp = screen.sample(point, t[hit], line_of_sight=ray, fresnel_distance_m=z, carrier_hz=carrier_hz)
            # the carrier path is minus the group path, so excess plasma is a diverging lens: it dims where glass would focus
            delay[hit], chi[hit] = scale * path, -scale * amp - variance
        return delay, chi

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: SimEpoch | None = None) -> PathTrack:  # noqa: ARG002 - protocol signature
        """Add fluctuating delay, carrier phase and amplitude."""
        t = np.asarray(track.t_s, dtype=np.float64)
        neutral, plasma, chi, fading = np.zeros(t.size), np.zeros(t.size), np.zeros(t.size), np.ones(t.size, dtype=np.complex128)
        for n, (a, b) in enumerate(_legs(track, tx_ecef, rx_ecef)):
            if self.cn2 > 0.0:
                delay, amp = self._turbulence(a, b, t, carrier_hz)
                neutral, chi = neutral + delay, chi + amp
            if self.s4 > 0.0 and self.ionosphere_model == "screen":
                delay, amp = self._irregularities(a, b, t, carrier_hz)
                plasma, chi = plasma + delay, chi + amp
            elif self.s4 > 0.0:
                hit = np.isfinite(ionosphere.pierce_point(a, b)[:, 0])
                s4 = min(self.s4 * (_L1_HZ / carrier_hz) ** 1.5, 1.0)
                if hit.any():
                    if np.max(np.diff(t)) > 0.25 * self.tau0_s:
                        raise ValueError(f"fading with tau0_s = {self.tau0_s:g} needs at least {4.0 / self.tau0_s:.0f} knots per second; raise knot_rate_hz")
                    fading[hit] *= ionosphere.statistical_scintillation(t[hit], s4, self.tau0_s, derive_seed(self.seed, "atmosphere", track.path_id, n))
        gain = _scaled(track, np.exp(chi) * fading)
        delay_s = track.delay_s + (neutral + plasma) / C_LIGHT_MPS
        phase_s = None if track.phase_delay_s is None and not plasma.any() else track.carrier_delay_s + (neutral - plasma) / C_LIGHT_MPS
        return replace(track, delay_s=delay_s, phase_delay_s=phase_s, gain=gain, info={**track.info, "scintillation": {"log_amplitude": chi + np.log(np.abs(fading)), "neutral_path_m": neutral, "plasma_path_m": plasma}})


@dataclass(frozen=True)
class DuctingEffect:
    """Field strength of near-surface links from the parabolic equation: two-ray lobes, diffraction, ducts and terrain.

    Handles the knots with both ends below ``max_height_m`` and rays within ``max_angle_rad`` of horizontal, and leaves all
    others as they are (there only ``info["earth_blocked"]`` knots are silenced). An aircraft flying over a mast leaves and
    re-enters that region: the lobes then hand over to the scene's separate ground path, if it has one. For the knots it handles the
    ``"los"`` gain is multiplied by the complex propagation factor, which already contains the ground reflection, so
    ``"ground"`` tracks are set to zero. The phase of the mean refracted path is removed from the factor because
    :class:`TroposphereEffect` owns that delay; use both effects together with the same profile.

    One end may move; the other must keep its height (one PE run then covers all knots). A fast terminal crosses the
    interference lobes at several hertz: ``knot_rate_hz`` asks the scene for that many knots per second, and knots too far
    apart to follow the lobes raise with the rate that is needed. ``terrain`` maps arrays
    ``(latitude_deg, longitude_deg)`` to ground heights [m] and requires the moving end to move radially. The factor is
    evaluated at the carrier only: for the delay spread of a duct see
    :func:`~torchsig.world.atmosphere.parabolic.duct_modes`.
    """

    profile: AtmosphereProfile | RangeDependentProfile
    ground: GroundSurface | None = None  # perfect conductor, horizontal polarisation
    terrain: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    max_height_m: float = 3000.0
    max_angle_rad: float = math.radians(10.0)
    knot_rate_hz: float = 20.0
    name: ClassVar[str] = "ducting"
    handles_earth_blockage: ClassVar[bool] = True

    def _heights_and_slope(self, g: PathGeometry) -> tuple[np.ndarray, float, np.ndarray]:
        """Terminal heights ``(2, K)``, the profile's surface height, and the reflected ray's slope (infinite above ``max_height_m``)."""
        first = self.profile.profiles[0] if isinstance(self.profile, RangeDependentProfile) else self.profile
        surface = float(first.height_m[0])
        height = np.stack([g.height_tx_m, g.height_rx_m])
        slope = (height.sum(axis=0) - 2.0 * surface) / np.maximum(g.central_angle_rad * g.radius_m, 1.0)
        return height, surface, np.where(height.max(axis=0) <= self.max_height_m, slope, math.inf)

    def _factor(self, g: PathGeometry, tx_ecef: np.ndarray, rx_ecef: np.ndarray, t_s: np.ndarray, joined: np.ndarray, carrier_hz: float) -> np.ndarray:
        """Complex factor at the knots with the mean-path phase removed; ``joined`` marks neighbours with no gap between them."""
        first = self.profile.profiles[0] if isinstance(self.profile, RangeDependentProfile) else self.profile
        height, surface, steepest = self._heights_and_slope(g)
        radius = float(np.mean(g.radius_m))
        ranges = g.central_angle_rad * radius
        if height.min() < surface:
            raise ValueError("a terminal is below the profile's surface; build the profile with surface_height_m at local ground level")
        angle = max(math.radians(2.0), 1.3 * math.atan(steepest.max()))
        fixed = int(np.ptp(height[1]) < np.ptp(height[0]))
        if np.ptp(height[fixed]) * math.sin(angle) > 0.05 * C_LIGHT_MPS / carrier_hz:
            raise ValueError("both terminals change height; DuctingEffect needs one end at constant height")
        forward = isinstance(self.profile, RangeDependentProfile) and len(self.profile.profiles) > 1
        if forward and fixed != 0:
            raise ValueError("a range-dependent profile starts at the transmitter, which must keep its height")
        # cycles by which the reflected wave (or the slowest duct mode) falls behind the direct one: sets the lobe spacing
        per_metre = carrier_hz / C_LIGHT_MPS
        lag = per_metre * (2.0 * np.prod(height - surface, axis=0) / np.maximum(ranges, 1.0) + _DUCT_SPREAD * ranges)
        slip = np.where(joined, np.abs(np.diff(lag)), 0.0)
        if np.max(slip, initial=0.0) > _FRINGE_CYCLES:
            rate = float(np.max(slip / np.diff(t_s))) / _FRINGE_CYCLES
            raise ValueError(f"the terminal crosses interference lobes that need about {math.ceil(rate)} knots per second; raise knot_rate_hz")
        spacing = min(100.0, _FRINGE_CYCLES / float(np.max(lag / np.maximum(ranges, 1.0))))
        grid = np.unique(np.linspace(ranges.min(), ranges.max(), 1 if np.ptp(ranges) < 1e-3 else max(math.ceil(np.ptp(ranges) / spacing), 4) + 1))  # noqa: PLR2004
        ends = (tx_ecef, rx_ecef) if fixed == 0 else (rx_ecef, tx_ecef)
        far = height[1 - fixed]
        field = propagation_factor(
            self.profile,
            carrier_hz,
            float(np.mean(height[fixed])),
            grid,
            max_height_m=max(float(far.max()) * 1.02, surface + 100.0),
            min_height_m=float(far.min()),
            ground=self.ground,
            terrain_m=None if self.terrain is None else self._terrain_profile(*ends, float(grid[-1])),
            max_angle_rad=angle,
            earth_radius_m=radius,
        )
        rays = trace_direct(first, np.full(ranges.size, np.mean(height[fixed])), far, g.central_angle_rad, radius_m=radius)
        return field.at(np.clip(ranges, grid[0], grid[-1]), far) * np.exp(2j * np.pi * carrier_hz / C_LIGHT_MPS * rays.excess_path_m)

    def _terrain_profile(self, near: np.ndarray, far: np.ndarray, length_m: float) -> tuple[np.ndarray, np.ndarray]:
        i = int(np.argmax(np.linalg.norm(far - near, axis=-1)))
        a, b = frames.unit(near[i]), frames.unit(far[i])
        across = frames.unit(np.cross(a, b))
        if np.max(np.abs(far @ across)) + np.max(np.abs(near @ across)) > 1000.0:  # noqa: PLR2004
            raise ValueError("with terrain, moving terminals must stay within 1 km of one vertical plane")
        x = np.linspace(0.0, length_m, max(math.ceil(length_m / 100.0), 2) + 1)
        w = x[:, None] / length_m
        lla = frames.ecef_to_lla((1.0 - w) * near[i] + w * far[i])
        return x, np.asarray(self.terrain(lla[:, 0], lla[:, 1]), dtype=np.float64)

    def apply(self, track: PathTrack, *, carrier_hz: float, tx_ecef: np.ndarray, rx_ecef: np.ndarray, epoch: SimEpoch | None = None) -> PathTrack:  # noqa: ARG002 - protocol signature
        """Multiply the direct path by the propagation factor and drop the separate ground path."""
        if track.kind not in {"los", "ground"}:
            raise ValueError(f"path {track.path_id!r}: DuctingEffect handles direct and ground-reflected paths, not {track.kind!r}")
        info: dict[str, Any] = dict(track.info)
        g = osculating_geometry(tx_ecef, rx_ecef)
        near = self._heights_and_slope(g)[2] <= math.tan(self.max_angle_rad)
        factor = (~np.broadcast_to(np.asarray(info.get("earth_blocked", False)), near.shape)).astype(np.complex128)
        if not near.any():
            return replace(track, gain=_scaled(track, factor))
        if track.kind == "ground":
            return replace(track, gain=_scaled(track, np.where(near, 0.0, factor)), info={**info, "ducting": "included in the direct path"})
        part = PathGeometry(*(getattr(g, f.name)[near] for f in fields(g)))
        factor[near] = self._factor(part, tx_ecef[near], rx_ecef[near], np.asarray(track.t_s)[near], np.diff(np.flatnonzero(near)) == 1, carrier_hz)
        info["propagation_factor_db"] = 20.0 * np.log10(np.maximum(np.abs(factor), 1e-15))
        return replace(track, gain=_scaled(track, factor), info=info)
