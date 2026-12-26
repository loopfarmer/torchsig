"""Multistatic passive radar on every major broadcast band, from transmitters to target positions.

A :class:`PassiveRadarSite` holds illuminators, a receive array, clutter and moving targets. :meth:`PassiveRadarSite.scene` renders the
IQ: each illuminator is one receiver channel, heard by the surveillance array and by a directional reference antenna on the same
clock. :meth:`PassiveRadarSite.process` cancels the direct path and clutter, forms the range-Doppler map and detects;
:meth:`PassiveRadarSite.locate` associates detections across illuminators and solves for position and velocity.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import uniform_filter1d

from torchsig.protocols.broadcast.atsc1 import Atsc1Source
from torchsig.protocols.broadcast.atsc3 import Atsc3Source
from torchsig.protocols.broadcast.dab import DabSource
from torchsig.protocols.broadcast.drm import DrmConfig, DrmSource
from torchsig.protocols.broadcast.dvbt import DvbtConfig, DvbtSource
from torchsig.protocols.broadcast.hd_radio import FmStereoSource, HdRadioSource
from torchsig.protocols.broadcast.isdbt import IsdbtSource
from torchsig.protocols.cellular.lte_nr_ssb import NRSSBConfig, NRSSBEmitter
from torchsig.sessions.clock import derive_seed
from torchsig.world.antennas import ArrayGeometry, Dipole, FixedAttitude, Isotropic, sector_panel
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, StaticTrajectory
from torchsig.world.frames import ecef_to_enu, ecef_to_lla, enu_to_ecef, lla_to_ecef
from torchsig.world.occlusion import EarthOcclusion, TargetScatter
from torchsig.world.occlusion.targets import bistatic_gain, sampled_track, two_leg
from torchsig.world.passive_radar import BistaticFix, BistaticMeasurement, Detection, bearing_from_snapshot, bistatic_truth, channel_filter, detect_echoes, locate_target
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.sources import EmitterSource

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from torchsig.world.contracts import PropagationEffect, WaveformSource
    from torchsig.world.epoch import SimEpoch
    from torchsig.world.occlusion import Target

__all__ = ["SERVICES", "Illuminator", "PassiveRadarSite", "Service", "StaticClutter"]


@dataclass(frozen=True)
class Service:
    """Broadcast system usable as an illuminator: waveform factory ``(seed) -> source``, bandwidth, typical band and ERP.

    ``channel_hz`` is the spacing of the band's channels, beyond whose edge a neighbour may transmit.
    """

    make: Callable[[int], WaveformSource]
    bandwidth_hz: float
    carrier_hz: float
    erp_w: float
    polarization: str
    channel_hz: float
    burst_period_s: float | None = None  # periodic bursts: Doppler is only known modulo the inverse


_SSB_PERIOD_S = 20e-3  # what a UE assumes in initial cell search (3GPP TS 38.213, section 4.1)
_MAX_RATE_MPS = 500.0  # path rate covered by default: 250 m/s straight at the radar and the station
_GLINT_M = 8.0  # rms spread of the path lengths over an airliner's scattering centres (7.9 m along the fuselage, RCS-weighted, one way)
_EXTENT_M, _EXTENT_HZ = 60.0, 4.0  # largest difference in path and Doppler of the echoes that one airliner can give on a TV band
_MAX_CLUTTER_KNOTS = 400_000  # per scatterer
_SPEED_MPS = (200.0, 30.0)  # standard deviations assumed for a target's horizontal and vertical velocity before any measurement
_BELOW_GROUND_M = 100.0  # fixes further below the site's ground are mirror solutions
_WALK_MPS = 100.0  # path rate assumed for the unresolved range walk of burst illuminators


def _nr(seed: int) -> WaveformSource:
    return EmitterSource(NRSSBEmitter("nr", NRSSBConfig(ssb_period_s=_SSB_PERIOD_S)), seed=seed)


# Occupied bandwidths are those of the configured waveform; ERPs are typical values of full-power stations, not of any real one.
# Only the synchronisation blocks of the 5G cell are transmitted (an unloaded cell), hence the 50 Hz Doppler ambiguity.
SERVICES: dict[str, Service] = {
    "fm": Service(lambda s: FmStereoSource(seed=s), 100e3, 98.1e6, 100e3, "V", 200e3),
    "hd_radio": Service(lambda s: HdRadioSource(seed=s), 400e3, 101.1e6, 50e3, "V", 400e3),
    "drm_plus": Service(lambda s: DrmSource(DrmConfig(mode="E", occupancy=0, msc="16qam", sdc="4qam"), seed=s), 96e3, 95.1e6, 1e3, "V", 100e3),
    "dab": Service(lambda s: DabSource(seed=s), 1.536e6, 222.064e6, 10e3, "V", 1.712e6),
    "dvbt": Service(lambda s: DvbtSource(DvbtConfig(), seed=s), 7.61e6, 546e6, 50e3, "H", 8e6),
    "isdbt": Service(lambda s: IsdbtSource(seed=s), 5.57e6, 527.143e6, 40e3, "H", 6e6),
    "atsc1": Service(lambda s: Atsc1Source(seed=s), 5.38e6, 545e6, 500e3, "H", 6e6),
    "atsc3": Service(lambda s: Atsc3Source(seed=s), 5.83e6, 593e6, 500e3, "H", 6e6),
    "nr_ssb": Service(_nr, 7.2e6, 3.55e9, 5e3, "V", 10e6, _SSB_PERIOD_S),
}


@dataclass(frozen=True)
class Illuminator:
    """One station at an east-north offset (m) from the radar, antenna ``height_m`` above local ground."""

    name: str
    service: str
    enu_m: tuple[float, float]
    height_m: float = 200.0
    carrier_hz: float | None = None
    erp_w: float | None = None


@dataclass(frozen=True)
class StaticClutter:
    """Scene scatter model: fixed ground scatterers seen from every transmitter, without mutual shadowing or motion.

    Radar cross-sections are exponentially distributed about ``mean_rcs_m2`` with a random reflection phase.
    """

    positions_ecef_m: np.ndarray
    mean_rcs_m2: float
    seed: int = 0

    def __call__(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float) -> list[PathTrack]:
        """One track per scatterer, with the knots that moving platforms and turning antennas need."""
        rng = np.random.default_rng(derive_seed(self.seed, "static_clutter", "rcs"))
        field_ = np.sqrt(self.mean_rcs_m2 / 2.0) * (rng.standard_normal(len(self.positions_ecef_m)) + 1j * rng.standard_normal(len(self.positions_ecef_m)))
        knots = np.linspace(t_s[0], t_s[-1], 33)
        lam = C_LIGHT_MPS / carrier_hz
        out = []
        for i, p in enumerate(self.positions_ecef_m):
            point = StaticTrajectory(tuple(p))
            track = sampled_track(
                lambda t, point=point: two_leg(tx.trajectory, point, rx.trajectory, t),
                lambda _t, leg, i=i: field_[i] * bistatic_gain(1.0, leg.r1_m, leg.r2_m, lam),
                knots,
                carrier_hz,
                f"clutter{i}",
                "clutter",
                _MAX_CLUTTER_KNOTS,
                {},
            )
            out.append(scene.with_antennas(tx, rx, track, add_knots=True))
        return out


@dataclass(frozen=True)
class _Straight:
    """Uniform motion through a fix."""

    position_ecef_m: np.ndarray
    velocity_mps: np.ndarray

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.atleast_1d(t_s)[:, None]
        return self.position_ecef_m + t * self.velocity_mps, np.broadcast_to(self.velocity_mps, (len(t), 3))


def _fit(measurements: list[BistaticMeasurement], ground_m: float) -> BistaticFix | None:
    """Fix of one association hypothesis; ``None`` when its ellipsoids do not meet above the ground."""
    try:
        return locate_target(measurements, min_height_m=ground_m - _BELOW_GROUND_M, speed_sigma_mps=_SPEED_MPS)
    except ValueError:
        return None


def _undisputed(candidates: list[tuple[BistaticFix, tuple[tuple[str, int], ...]]], margin: float = 9.0, limit: int = 24) -> list[tuple[BistaticFix, tuple[tuple[str, int], ...]]]:
    """Candidates common to all sets of compatible candidates that explain the most echoes about equally well.

    Targets hidden from different stations leave three echoes each, whose mixtures can pass as well.
    """
    candidates = sorted(candidates, key=lambda c: c[0].chi2)[:limit]
    sets: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    for i, (fix, keys) in enumerate(candidates):
        sets += [((*chosen, i), chi2 + fix.chi2) for chosen, chi2 in sets if not any(set(keys) & set(candidates[j][1]) for j in chosen)]
    most = max(len(chosen) for chosen, _ in sets)
    largest = [(chosen, chi2) for chosen, chi2 in sets if len(chosen) == most]
    best = min(chi2 for _, chi2 in largest)
    common = set.intersection(*(set(chosen) for chosen, chi2 in largest if chi2 <= best + margin))
    return [candidates[i] for i in sorted(common)]


def _without_leftovers(
    fixes: list[tuple[BistaticFix, tuple[tuple[str, int], ...]]], left: dict[str, list[int]], kin: Mapping[tuple[str, int], Collection[tuple[str, int]]], known: Collection[tuple[str, int]]
) -> list[BistaticFix]:
    """Fixes whose stations have no unexplained echo in ``left``; ``kin`` of an echo of these or in ``known`` are explained by its target.

    A mixture of echoes of different targets leaves the others of those targets over, and fits no worse than a right one.
    """
    while True:
        used = {other for key in (*known, *(key for _, keys in fixes for key in keys)) for other in kin[key]}
        kept = [(fix, keys) for fix, keys in fixes if all((n, k) in used for n, _ in keys for k in left[n])]
        if len(kept) == len(fixes):
            return [fix for fix, _ in fixes]
        fixes = kept


@dataclass
class PassiveRadarSite:
    """Radar site, its illuminators and the air picture. The array lies in the local horizontal plane, axes east-north-up."""

    epoch: SimEpoch
    illuminators: Sequence[Illuminator]
    targets: Sequence[Target] = ()
    origin_lla: tuple[float, float, float] = (35.0, -100.0, 300.0)
    mast_m: float = 8.0
    array: ArrayGeometry | None = None
    clutter_count: int = 12
    clutter_rcs_m2: float = 300.0
    clutter_radius_m: float = 8_000.0
    noise_figure_db: float = 5.0
    seed: int = 0
    effects: Sequence[PropagationEffect] = ()
    _tx: dict[str, Transmitter] = field(init=False, repr=False)
    _notch_hz: dict[str, float] = field(init=False, repr=False, default_factory=dict)  # of the stations processed so far

    def __post_init__(self) -> None:
        """Place the stations."""
        if len({i.name for i in self.illuminators}) != len(self.illuminators):
            raise ValueError("illuminator names must be unique")
        self._tx = {}
        for ill in self.illuminators:
            svc = SERVICES[ill.service]
            carrier = ill.carrier_hz or svc.carrier_hz
            power = (ill.erp_w or svc.erp_w) * 1.64  # ERP is relative to a dipole
            source = svc.make(derive_seed(self.seed, "illuminator", ill.name))
            self._tx[ill.name] = Transmitter(ill.name, StaticTrajectory(tuple(self._ground(*ill.enu_m, ill.height_m))), source, carrier, power, Isotropic(svc.polarization))

    def _ground(self, east_m: float, north_m: float, height_m: float) -> np.ndarray:
        """ECEF of a point ``height_m`` above the smooth ground at the site's height."""
        lla = ecef_to_lla(enu_to_ecef(np.array([[east_m, north_m, 0.0]]), self.origin_lla))[0]
        lla[2] = self.origin_lla[2] + height_m
        return lla_to_ecef(lla)

    @property
    def receiver_position(self) -> StaticTrajectory:
        """Phase reference of the surveillance array."""
        return StaticTrajectory(tuple(self._ground(0.0, 0.0, self.mast_m)))

    def scene(self, *, duration_s: float = 0.3, start_s: float = 0.0, include: Sequence[str] | None = None) -> WorldScene:
        """World scene with receiver ``"surv"`` (one channel per illuminator) and one reference receiver ``"ref/<name>"`` each.

        Surveillance elements match the stations' polarisation. If both kinds are present they are slanted by 45 degrees, which
        costs each station 3 dB; upright elements would not hear the horizontal ones at all.
        """
        names = list(include or self._tx)
        clock = ClockModel.from_preset("gpsdo", seed=self.seed, horizon_s=start_s + duration_s + 1.0, disciplined=True)
        channels = {n: Channel(self._tx[n].carrier_hz, self._tx[n].waveform.sample_rate_hz) for n in names}
        here = self.receiver_position
        level = FixedAttitude(yaw_deg=90.0)  # body x east, body y north
        polar = {i.name: SERVICES[i.service].polarization for i in self.illuminators if i.name in names}
        both = len(set(polar.values())) > 1
        element = Isotropic("+45") if both else Dipole() if "V" in polar.values() else Isotropic("H")
        rxs = [Receiver("surv", here, tuple(channels.values()), element, self.array, level, clock, self.noise_figure_db)]
        for n in names:
            bearing = math.degrees(math.atan2(*ecef_to_enu(np.array([self._tx[n].trajectory.position_ecef_m]), self.origin_lla)[0, :2]))
            panel = sector_panel(peak_gain_dbi=10.0, beamwidth_az_deg=50.0, beamwidth_el_deg=40.0, downtilt_deg=0.0, polarization=polar[n])
            rxs.append(Receiver(f"ref/{n}", here, (channels[n],), panel, attitude=FixedAttitude(yaw_deg=bearing), clock=clock, noise_figure_db=self.noise_figure_db))
        rng = np.random.default_rng(derive_seed(self.seed, "clutter", "positions"))
        r, a = self.clutter_radius_m * np.sqrt(rng.uniform(0.02, 1.0, self.clutter_count)), rng.uniform(0.0, 2.0 * np.pi, self.clutter_count)
        ground = np.array([self._ground(*en, 15.0) for en in np.stack([r * np.sin(a), r * np.cos(a)], axis=1)]).reshape(-1, 3)
        models = [StaticClutter(ground, self.clutter_rcs_m2, self.seed)] if self.clutter_count else []
        if self.targets:
            models.append(TargetScatter(tuple(self.targets), earth=EarthOcclusion(), seed=self.seed))
        txs = [self._tx[n] for n in names]
        return WorldScene(self.epoch, txs, rxs, duration_s=duration_s, start_s=start_s, effects=self.effects, scatter_models=models, surface_height_m=self.origin_lla[2], seed=self.seed)

    def process(self, scene: WorldScene, name: str, *, max_range_m: float = 60_000.0, max_doppler_hz: float | None = None, pfa: float = 1e-7) -> list[Detection]:
        """Detections of one illuminator: cancellation, focused range-Doppler map and CFAR outside the clutter notch.

        ``max_doppler_hz`` defaults to that of a path changing by 500 m/s; faster echoes are not seen.
        Burst illuminators are gated to the bursts and give Doppler modulo the burst rate. Without the true Doppler their range
        walk cannot be removed: the delay is that of the middle of the record, not of its first sample, and its standard deviation
        includes the walk over half the record at 100 m/s. Stations whose channels overlap
        interfere with each other here as they do on air.
        """
        svc = self._service(name)
        y, x, fs, center_hz = self._signals(scene, name)
        carrier = None if svc.burst_period_s else center_hz
        max_doppler_hz = max_doppler_hz or _MAX_RATE_MPS / C_LIGHT_MPS * center_hz
        if svc.burst_period_s:
            max_doppler_hz = min(max_doppler_hz, 0.5 / svc.burst_period_s)
        # Clutter reaches as far as a scatterer behind the radar: twice the clutter radius in path difference
        aperture = 0.0 if self.array is None else float(np.max(np.linalg.norm(self.array.positions_m, axis=1)))
        clutter = {
            "max_delay_s": 2.2 * self.clutter_radius_m / C_LIGHT_MPS + 4.0 / svc.bandwidth_hz,
            "max_lead_s": aperture / C_LIGHT_MPS + 8.0 / fs,
            "batch_s": min(0.1, 0.5 * x.size / fs),
        }
        self._notch_hz[name] = max(8.0, 2.0 * fs / x.size)  # half the main lobe of the Hamming window
        cell = max(1, math.ceil(fs / svc.bandwidth_hz))
        found = detect_echoes(
            y,
            x,
            fs,
            clutter=clutter,
            max_delay_s=max_range_m / C_LIGHT_MPS,
            max_doppler_hz=max_doppler_hz,
            carrier_hz=carrier,
            bandwidth_hz=svc.bandwidth_hz,
            pfa=pfa,
            guard=(3 * cell, 6),
            training=(3 * cell + 9, 24),
            min_doppler_hz=self._notch_hz[name],
            doppler_period_hz=1.0 / svc.burst_period_s if svc.burst_period_s else math.inf,
        )
        walk = 0.5 * x.size / fs * _WALK_MPS / C_LIGHT_MPS if svc.burst_period_s else 0.0
        return [replace(d, delay_sigma_s=math.hypot(d.delay_sigma_s, walk)) for d in found]

    def _service(self, name: str) -> Service:
        return SERVICES[next(i.service for i in self.illuminators if i.name == name)]

    def _signals(self, scene: WorldScene, name: str) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Surveillance ``(N, M)`` and reference ``(N,)`` of one illuminator's channel alone, their rate and carrier."""
        surv, ref = scene.capture("surv", list(scene.transmitters).index(name)), scene.capture(f"ref/{name}")
        svc, fs = self._service(name), surv.rate_hz
        y, x = surv.iq.T, ref.iq[0]
        if svc.burst_period_s:  # between bursts the reference is only noise, whose product with itself would mimic echoes
            level = uniform_filter1d(np.abs(x) ** 2, max(3, round(10e-6 * fs)))
            x = x * (level > 0.1 * level.max())
        edge = 0.5 * svc.bandwidth_hz
        stop = max(svc.channel_hz - edge, 1.05 * edge)
        if stop < 0.5 * fs:  # otherwise the receiver's own channel filter is the narrower one
            y, x = channel_filter(y, fs, pass_hz=edge, stop_hz=stop), channel_filter(x, fs, pass_hz=edge, stop_hz=stop)
        return y, x, fs, surv.center_hz

    def bearing(self, scene: WorldScene, name: str, det: Detection, *, elevation_deg: float = 0.0) -> tuple[float, float]:
        """Compass bearing (deg) of an echo from the array, and how well one plane wave explains it (1 is perfect).

        The transmitter's own array response is projected out, because the reference antenna hears the target as well. Give the
        target's elevation (from a fix) if it is near the transmitter's bearing: the default of 0 biases an echo 4 degrees from
        the transmitter and 18 degrees up by 12 degrees, one 30 degrees away by 1 degree.
        """
        y, x, _, center_hz = self._signals(scene, name)
        direct = y.T @ np.conj(x)
        azimuth, quality = bearing_from_snapshot(det.snapshot, self.array.positions_m, center_hz, elevation_deg=elevation_deg, interference=direct)
        return (90.0 - azimuth) % 360.0, quality

    def measurement(self, name: str, det: Detection) -> BistaticMeasurement:
        """A detection as input for :func:`~torchsig.world.passive_radar.locate_target`, with floors for model error."""
        tx = self._tx[name]
        svc = self._service(name)
        floor = math.hypot(0.03 / svc.bandwidth_hz, _GLINT_M / C_LIGHT_MPS)  # interpolation and target extent
        doppler_sigma = 1e5 if svc.burst_period_s else math.hypot(det.doppler_sigma_hz, 0.1)  # an ambiguous Doppler carries no weight
        return BistaticMeasurement(tx.trajectory.position_ecef_m, self.receiver_position.position_ecef_m, tx.carrier_hz, det.delay_s, det.doppler_hz, math.hypot(det.delay_sigma_s, floor), doppler_sigma)

    def _expected_echo(self, name: str, fix: BistaticFix) -> tuple[np.ndarray, np.ndarray]:
        """Delay (s) and Doppler (Hz) at which a fix should appear at another station, and their covariance."""

        def echo(state: np.ndarray) -> np.ndarray:
            tx = self._tx[name]
            return np.concatenate(bistatic_truth(tx.trajectory, _Straight(state[:3], state[3:]), self.receiver_position, np.zeros(1), tx.carrier_hz))

        state = np.concatenate([fix.position_ecef_m, fix.velocity_mps])
        expected = echo(state)
        slope = np.stack([echo(state + step) - expected for step in np.eye(6)], axis=1)  # per metre and per m/s
        return expected, slope @ fix.covariance @ slope.T

    def locate(
        self, detections: dict[str, list[Detection]], *, max_chi2: float = 25.0, strongest: int = 4, min_stations: int = 4, notch_hz: Mapping[str, float] | None = None
    ) -> list[BistaticFix]:
        """Associate echoes across illuminators and return consistent, mutually exclusive fixes, best confirmed first.

        Every combination of the ``strongest`` echoes of three stations gives a candidate state, and the echoes nearest to where it
        should appear at the other stations join the fit if they agree with it. Candidates that explain the most stations are
        accepted first. Three stations determine the state without redundancy, so that wrong combinations fit as well as right
        ones: a fix needs ``min_stations`` of them. A station that hears nothing counts if the target must be hidden in its Doppler
        notch; a miss without that excuse rules out a fix from three stations. The time grows steeply with stations and echoes:
        four targets at six stations take tens of seconds, less with a smaller ``strongest``.

        Four echoes of which one is from a burst station, which measures no Doppler, are little more than three: among three targets
        about 2 % of such fixes mix the echoes of two of them, and 1 % are kilometres wrong. ``min_stations=5`` excludes them.

        Such a fix from three echoes and a notch has little redundancy. It is only returned if no other position, no other pairing
        of the echoes and no unexplained echo of its stations speaks against it, but it can still be wrong if an echo was
        missed. ``min_stations=3`` returns every fix from three stations, right or wrong.

        An airliner is longer than the resolution cell of a TV station and can give several echoes there. Echoes that differ by less
        than 60 m of path and 4 Hz never make a second fix of their own, nor do they count as unexplained.

        Targets are taken to fly no lower than 100 m below the site's ground: one in a valley gets a wrong position above it.

        ``notch_hz`` maps each searched station to the half-width of its notch and defaults to that of the last :meth:`process`
        call for the station; pass it for detections from a scene of another length.
        """
        notch = self._notch_hz if notch_hz is None else notch_hz
        steady = {n for n in detections if not self._service(n).burst_period_s}  # the notch of a burst station repeats: no evidence
        heard = sorted((n for n, dets in detections.items() if dets), key=lambda n: (n not in steady, -max(d.snr_db for d in detections[n])))
        left = {n: sorted(range(len(detections[n])), key=lambda k, n=n: -detections[n][k].snr_db) for n in heard}
        echo = {(n, k): self.measurement(n, detections[n][k]) for n in heard for k in left[n]}
        # A target longer than the resolution cell can give several echoes at a station
        kin = {(n, k): {(n, j) for j in left[n] if self._one_target(detections[n][j], detections[n][k])} for n, k in echo}
        cache: dict[tuple[tuple[str, int], ...], BistaticFix | None] = {}

        def fit(keys: tuple[tuple[str, int], ...]) -> BistaticFix | None:
            if keys not in cache:
                fix = _fit([echo[key] for key in keys], self.origin_lla[2])
                cache[keys] = fix if fix is not None and fix.chi2 <= max_chi2 else None
            return cache[keys]

        def seeds(triple: tuple[str, ...], known: Collection[frozenset] = ()) -> Iterator[tuple[tuple[str, int], ...]]:
            for combo in itertools.product(*(left[n][:strongest] for n in triple)):
                keys = tuple(zip(triple, combo, strict=True))
                if not any(other.issuperset(keys) for other in known) and fit(keys) is not None:
                    yield keys

        def again(keys: tuple[tuple[str, int], ...], other: tuple[tuple[str, int], ...]) -> bool:
            """Whether ``keys`` are only further echoes of the target that gave ``other``."""
            return all(any(key in kin[o] for o in other) for key in keys)

        def take(candidates: list[tuple[tuple[float, ...], BistaticFix, tuple[tuple[str, int], ...]]]) -> list[tuple[int, BistaticFix]]:
            """Accept in order of rank; an echo belongs to one target."""
            taken = []
            for _, fix, keys in sorted(candidates, key=lambda c: c[0]):
                if all(k in left[n] for n, k in keys) and not any(again(keys, other) for other in located):
                    taken.append((len(keys), fix))
                    located.append(keys)
                    for n, k in keys:
                        left[n].remove(k)
            return taken

        located: list[tuple[tuple[str, int], ...]] = []
        confirmed: list[tuple[int, BistaticFix]] = []
        accepted = -1
        while accepted < len(confirmed):  # echoes that are taken make room for others among the strongest
            accepted = len(confirmed)
            candidates, tried = {}, set()  # by the set of their echoes
            for triple in itertools.combinations(heard, 3):
                others = [n for n in heard if n not in triple]
                fresh = {frozenset((*triple, n)) for n in others} - tried
                tried |= fresh
                for keys in seeds(triple, candidates) if fresh else ():
                    for n in others:
                        keys = self._extended(keys, n, left[n], fit, echo)
                    if len(keys) >= 4 and frozenset(keys) not in candidates:  # noqa: PLR2004
                        fix, silent = fit(keys), steady - {n for n, _ in keys}
                        excused = sum(self._may_hide(n, fix, notch) for n in silent)
                        if len(keys) + excused >= min_stations:
                            candidates[frozenset(keys)] = ((len(silent) - excused - len(keys), fix.chi2), fix, keys)
                # What every one of five or more stations confirms well needs no comparison with the remaining triples
                confirmed += take([c for echoes, c in candidates.items() if len(echoes) == len(heard) >= 5 and c[1].chi2 <= 2 * len(heard)])  # noqa: PLR2004
                candidates = {echoes: c for echoes, c in candidates.items() if all(k in left[n] for n, k in echoes)}
            confirmed += take(list(candidates.values()))
        fixes = [fix for _, fix in sorted(confirmed, key=lambda c: (-c[0], c[1].chi2))]
        if min_stations <= 3:  # noqa: PLR2004
            return fixes + [fix for _, fix in take([((fit(keys).chi2,), fit(keys), keys) for triple in itertools.combinations(heard, 3) for keys in seeds(triple)])]
        hidden: list[tuple[BistaticFix, tuple[tuple[str, int], ...]]] = []
        for triple in itertools.combinations(heard, 3):
            silent = steady - set(triple)
            # three delays, the Dopplers and the notches have to exceed the six unknowns
            if len(steady.intersection(triple)) + len(silent) < 4 or 3 + len(silent) < min_stations or not silent.issubset(notch):  # noqa: PLR2004
                continue
            nulls = {n: notch[n] for n in silent}
            hidden += [(fix, keys) for keys in seeds(triple) if (fix := self._confirmed_by_silence([echo[key] for key in keys], nulls, max_chi2)) is not None]
        candidates = []
        for fix, keys in sorted(hidden, key=lambda c: c[0].chi2):
            if not any(again(keys, other) for other in (*located, *(k for _, k in candidates))):
                candidates.append((fix, keys))
        return fixes + _without_leftovers(_undisputed(candidates), left, kin, {key for keys in located for key in keys})

    @staticmethod
    def _one_target(a: Detection, b: Detection) -> bool:
        return abs(a.delay_s - b.delay_s) * C_LIGHT_MPS <= _EXTENT_M and abs(a.doppler_hz - b.doppler_hz) <= _EXTENT_HZ

    def _may_hide(self, name: str, fix: BistaticFix, notch_hz: Mapping[str, float]) -> bool:
        """Whether a target may lie in the notch of a station that was searched and heard nothing."""
        if name not in notch_hz:
            return False
        expected, spread = self._expected_echo(name, fix)
        return abs(expected[1]) <= notch_hz[name] + 3.0 * math.sqrt(spread[1, 1])

    def _extended(self, keys: tuple, name: str, free: list[int], fit: Callable[[tuple], BistaticFix | None], echo: dict[tuple[str, int], BistaticMeasurement]) -> tuple:
        """``keys`` with the echo of station ``name`` nearest to its expected place, if the joint fit accepts it."""
        if not free:
            return keys
        expected, spread = self._expected_echo(name, fit(keys))
        miss = []
        for k in free:
            m = echo[name, k]
            off = np.array([m.delay_s, m.doppler_hz]) - expected
            miss.append(off @ np.linalg.solve(spread + np.diag([m.delay_sigma_s**2, m.doppler_sigma_hz**2]), off))
        longer = (*keys, (name, free[int(np.argmin(miss))]))
        return longer if fit(longer) is not None else keys

    def _confirmed_by_silence(self, echoes: list[BistaticMeasurement], silent: Mapping[str, float], max_chi2: float) -> BistaticFix | None:
        """Fix from three echoes that puts the target into the Doppler notch (Hz) of every ``silent`` station; ``None`` if ambiguous."""
        rx = self.receiver_position.position_ecef_m
        hidden = [BistaticMeasurement(self._tx[n].trajectory.position_ecef_m, rx, self._tx[n].carrier_hz, 0.0, 0.0, 1.0, notch / math.sqrt(3.0)) for n, notch in silent.items()]  # any delay
        fix = _fit(echoes + hidden, self.origin_lla[2])
        if fix is None or fix.chi2 > max_chi2 or fix.alternatives:
            return None
        return fix if all(abs(self._expected_echo(n, fix)[0][1]) <= notch for n, notch in silent.items()) else None
