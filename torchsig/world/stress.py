"""Hard cases: small scenes that each break one assumption receivers like to make, with a benign twin and the truth.

:func:`hard_case` returns a :class:`HardCase`. ``scene`` holds the difficulty and ``control`` is the same situation without
it, so a change in receiver performance has one cause. ``measure`` runs a simple reference receiver on either scene; replace
it with the receiver under test. Options are in physical units and set how hard the case is::

    case = hard_case("pulsed_l5", beacons=12)
    print(case.compare())  # {"control": ..., "stressed": ...}, in the unit named by case.metric

``HARD_CASES`` lists every name. The reference receivers know timing and Doppler from the truth unless stated otherwise: they
show what the channel costs, not what synchronisation costs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.protocols.aviation.adsb import decode_adsb_frame, encode_adsb_airborne_position
from torchsig.protocols.gnss.l1_constellation import GNSS_SIGNALS, acquire_gnss, broadcast_clock_model, gnss_signal_source, track_gnss
from torchsig.protocols.spread_spectrum import dsss, dsss_receiver, fhss, fhss_receiver, hop_sequences
from torchsig.receivers.chain import ReceiverConfig
from torchsig.sessions.clock import derive_seed
from torchsig.world.antennas import Dipole, Isotropic, Mounted, QuadrifilarHelix
from torchsig.world.atmosphere.effects import ScintillationEffect
from torchsig.world.atmosphere.profile import itu_regional, surface_duct
from torchsig.world.catalogs import Station, Stations
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform, BurstWaveform, PropagationEffect, StaticTrajectory, Trajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import ecef_to_lla, enu_to_ecef
from torchsig.world.geolocation import Receivers, estimate_delay_doppler, locate, observe, stack
from torchsig.world.occlusion import OcclusionEffect, make_target
from torchsig.world.occlusion.silhouettes import airliner
from torchsig.world.orbits import constellations
from torchsig.world.orbits.constellations import visible_satellites
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.orbits.visibility import slant_range_m
from torchsig.world.scenarios.beacons import BeaconRoom, Walk
from torchsig.world.scenarios.passive_radar import Illuminator, PassiveRadarSite
from torchsig.world.scenarios.regional_spectrum import RegionalSpectrum, mode_s_waveform
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.sources import PulsePairSource, SweptToneSource
from torchsig.world.trajectories import WaypointTrajectory, static_lla

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["HARD_CASES", "HardCase", "hard_case"]

_EPOCH = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
_ORIGIN = (35.0, -100.0, 300.0)
_CHANNEL_HZ = 150e3


@dataclass(frozen=True)
class HardCase:
    """One difficulty with its benign twin. ``measure(scene)`` gives ``metric``; ``truth`` holds what caused the difference."""

    name: str
    summary: str
    scene: Any
    control: Any
    metric: str
    higher_is_worse: bool
    measure: Callable[[Any], float]
    truth: Mapping[str, Any] = field(default_factory=dict)

    def compare(self) -> dict[str, float]:
        """Run the reference receiver on both scenes."""
        return {"control": self.measure(self.control), "stressed": self.measure(self.scene)}


HARD_CASES: dict[str, Callable[..., HardCase]] = {}


def _case(build: Callable[..., HardCase]) -> Callable[..., HardCase]:
    HARD_CASES[build.__name__.lstrip("_")] = build
    return build


def hard_case(name: str, *, seed: int = 0, **options: Any) -> HardCase:
    """Build a case by name; see the docstring of ``HARD_CASES[name]`` for its options."""
    if name not in HARD_CASES:
        raise KeyError(f"unknown case {name!r}; choose from {sorted(HARD_CASES)}")
    return HARD_CASES[name](seed=seed, **options)


# ---------------------------------------------------------------------------------------------------------------- helpers


def _at(east_m: float, north_m: float, up_m: float) -> StaticTrajectory:
    return StaticTrajectory(tuple(enu_to_ecef(np.array([east_m, north_m, up_m]), _ORIGIN)))


def _noise_waveform(seed: int, label: str, rate_hz: float, seconds: float) -> ArrayWaveform:
    """Unit-power complex noise, a stand-in for any flat modulated carrier; repeats."""
    rng = np.random.default_rng(derive_seed(seed, "stress", label))
    n = round(rate_hz * seconds)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return ArrayWaveform((x / math.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64), rate_hz, period=n)


def _gps_link(signal: str, site: Trajectory, rate_hz: float) -> tuple[Transmitter, Receiver, int]:
    """Highest GPS satellite at specified minimum power and a zenith antenna at ``site``."""
    view = visible_satellites(constellations.gps(_EPOCH), site, 0.0, 20.0)
    sat = view.satellites[int(np.argmax(view.look.elevation_deg[:, 0]))]
    spec = GNSS_SIGNALS[signal]
    eirp = 10 ** (spec.min_power_dbw / 10.0) * (4.0 * math.pi * float(slant_range_m(20_180_000.0, 5.0)) * spec.carrier_hz / C_LIGHT_MPS) ** 2
    eph = sat.trajectory.ephemeris
    source = gnss_signal_source(signal, sat.ident, sample_rate_hz=rate_hz, gps_seconds=_EPOCH.gps_seconds, ephemeris=eph)
    tx = Transmitter("sat", sat.trajectory, source, spec.carrier_hz, eirp, clock=broadcast_clock_model(eph, _EPOCH.gps_seconds))
    rx = Receiver("rx", site, (Channel(spec.carrier_hz, rate_hz),), Mounted(QuadrifilarHelix(), pitch_deg=90.0), noise_figure_db=1.5, antenna_temp_k=100.0)
    return tx, rx, sat.ident


def _acquisition_db(signal: str, prn: int, noncoherent: int) -> Callable[[WorldScene], float]:
    def measure(scene: WorldScene) -> float:
        cap = scene.capture("rx")
        doppler = scene.truth(np.array([0.5 * (scene.start_s + scene.stop_s)])).links["sat", "rx"].apparent_doppler_hz[0]
        found = acquire_gnss(cap.iq[0], cap.rate_hz, signal, prn, doppler_grid_hz=np.array([doppler]), noncoherent=noncoherent)
        return 10.0 * math.log10(found["peak_to_mean"])

    return measure


def _deepest_fade_db(signal: str, prn: int, average_s: float) -> Callable[[WorldScene], float]:
    """Deepest dip of the tracked prompt power below its median, averaged over ``average_s``."""

    def measure(scene: WorldScene) -> float:
        cap = scene.capture("rx")
        link = scene.truth(np.array([scene.start_s])).links["sat", "rx"]
        first = acquire_gnss(cap.iq[0], cap.rate_hz, signal, prn, doppler_grid_hz=link.apparent_doppler_hz, noncoherent=10)
        prompt = track_gnss(cap.iq[0], cap.rate_hz, signal, prn, delay_s=first["delay_s"], doppler_hz=first["doppler_hz"])["prompt"][50:]
        n = round(average_s * 1e3)
        if prompt.size < 10 * n:
            raise ValueError(f"a fade is measured against the median power, which needs a capture of at least {0.05 + 10 * average_s:.2g} s")
        power = np.convolve(np.abs(prompt) ** 2, np.ones(n) / n, mode="valid")
        return float(10.0 * np.log10(np.median(power) / power.min()))

    return measure


# ---------------------------------------------------------------------------------------------------------------- satellite links


@_case
def _pulsed_l5(*, seed: int = 0, beacons: int = 10, power_w: float = 1000.0, duration_s: float = 0.02) -> HardCase:
    """GPS L5 at 20 km altitude, in view of ``beacons`` DME/TACAN ground stations that share the band.

    Each pulse is some 30 dB above the noise, yet the band is quiet most of the time: blanking recovers the signal.
    """
    site = _at(0.0, 0.0, 20_000.0)
    tx, rx, prn = _gps_link("GPS_L5", site, GNSS_SIGNALS["GPS_L5"].min_rate_hz)
    rng = np.random.default_rng(derive_seed(seed, "stress", "beacons"))
    ground = []
    for i in range(beacons):
        r, az = rng.uniform(60e3, 300e3), rng.uniform(0.0, 2.0 * math.pi)
        place = ecef_to_lla(enu_to_ecef(np.array([r * math.sin(az), r * math.cos(az), 0.0]), _ORIGIN))
        channel_hz = 1e6 * rng.integers(1168, 1186)
        where = static_lla(float(place[0]), float(place[1]), 330.0)
        ground.append(Transmitter(f"DME{i}", where, PulsePairSource(8e6, spacing_s=12e-6 if i % 3 else 30e-6, seed=derive_seed(seed, "dme", str(i)) % 2**31), float(channel_hz), power_w, Dipole()))
    return HardCase(
        "pulsed_l5",
        "GPS L5 under DME/TACAN pulses at altitude",
        WorldScene(_EPOCH, [tx, *ground], [rx], duration_s=duration_s, surface_height_m=300.0, seed=seed),
        WorldScene(_EPOCH, [tx], [rx], duration_s=duration_s, surface_height_m=300.0, seed=seed),
        "acquisition peak over mean, dB",
        higher_is_worse=False,
        measure=_acquisition_db("GPS_L5", prn, 10),
        truth={"prn": prn, "carriers_hz": tuple(g.carrier_hz for g in ground)},
    )


@_case
def _swept_l1_interference(*, seed: int = 0, power_w: float = 0.01, distance_m: float = 300.0, width_hz: float = 4e6, period_s: float = 10e-6) -> HardCase:
    """GPS L1 C/A next to a sawtooth-swept carrier. The sweep is a thin line in time-frequency but white after correlation."""
    site = _at(0.0, 0.0, 2.0)
    rate = 5e6
    tx, rx, prn = _gps_link("GPS_L1CA", site, rate)
    jam = Transmitter("sweeper", _at(distance_m, 0.0, 2.0), SweptToneSource(rate, width_hz=width_hz, period_s=period_s), tx.carrier_hz, power_w, Isotropic("V"))
    return HardCase(
        "swept_l1_interference",
        "GPS L1 C/A beside a swept carrier",
        WorldScene(_EPOCH, [tx, jam], [rx], duration_s=0.02, surface_height_m=300.0, seed=seed),
        WorldScene(_EPOCH, [tx], [rx], duration_s=0.02, surface_height_m=300.0, seed=seed),
        "acquisition peak over mean, dB",
        higher_is_worse=False,
        measure=_acquisition_db("GPS_L1CA", prn, 10),
        truth={"prn": prn, "sweep_hz_per_s": width_hz / period_s},
    )


@_case
def _aircraft_shadow(*, seed: int = 0, distance_m: float = 400.0, speed_mps: float = 75.0, duration_s: float = 2.0) -> HardCase:
    """An airliner on approach crosses the line of sight to a GPS satellite ``distance_m`` away.

    Diffraction gives ripples above and below the free level before and after the shadow, and a phase excursion that is not
    motion of the receiver. ``truth`` carries crossing time and depth from the diffraction model.
    """
    site = _at(0.0, 0.0, 2.0)
    tx, rx, prn = _gps_link("GPS_L1CA", site, 2.5e6)
    t_cross = np.array([0.5 * duration_s])
    lt = light_time(tx.trajectory, site, t_cross)
    lla = ecef_to_lla(lt.rx_ecef[0] + distance_m * lt.aoa_ecef[0])
    east = np.degrees(speed_mps * np.array([-20.0, 20.0]) / (6.371e6 * math.cos(math.radians(lla[0]))))
    path = WaypointTrajectory([(lla[0], lla[1] + e, lla[2]) for e in east], [t_cross[0] - 20.0, t_cross[0] + 20.0])
    scene = WorldScene(_EPOCH, [tx], [rx], duration_s=duration_s, effects=[OcclusionEffect(airliner(), path)], surface_height_m=300.0, seed=seed)
    (los,) = scene.tracks("sat", "rx")
    return HardCase(
        "aircraft_shadow",
        "Airliner through the line of sight of a GPS satellite",
        scene,
        WorldScene(_EPOCH, [tx], [rx], duration_s=duration_s, surface_height_m=300.0, seed=seed),
        "deepest 20 ms fade of tracked power, dB",
        higher_is_worse=True,
        measure=_deepest_fade_db("GPS_L1CA", prn, 0.02),
        truth={"prn": prn, **los.info["occlusion"][0]},
    )


@_case
def _equatorial_scintillation(*, seed: int = 0, s4: float = 0.9, tau0_s: float = 0.4, duration_s: float = 4.0) -> HardCase:
    """Post-sunset equatorial ionosphere: deep, sub-second fades with half-cycle phase jumps on GPS L1 C/A."""
    site = _at(0.0, 0.0, 2.0)
    tx, rx, prn = _gps_link("GPS_L1CA", site, 2.5e6)
    effects: tuple[PropagationEffect, ...] = (ScintillationEffect(seed=seed, s4=s4, ionosphere_model="statistical", tau0_s=tau0_s, knot_rate_hz=max(50.0, 5.0 / tau0_s)),)
    return HardCase(
        "equatorial_scintillation",
        "GPS L1 C/A through strong ionospheric scintillation",
        WorldScene(_EPOCH, [tx], [rx], duration_s=duration_s, effects=effects, surface_height_m=300.0, seed=seed),
        WorldScene(_EPOCH, [tx], [rx], duration_s=duration_s, surface_height_m=300.0, seed=seed),
        "deepest 20 ms fade of tracked power, dB",
        higher_is_worse=True,
        measure=_deepest_fade_db("GPS_L1CA", prn, 0.02),
        truth={"prn": prn, "s4": s4, "tau0_s": tau0_s},
    )


@_case
def _low_orbit_chirp(*, seed: int = 0, carrier_hz: float = 11.325e9, integration_s: float = 0.05) -> HardCase:
    """Ku-band beacon from a satellite overhead at 550 km: the Doppler RATE defeats long coherent integration.

    The control is a geostationary satellite. The metric is the power lost by a Fourier transform over ``integration_s``.
    """
    site = _at(0.0, 0.0, 10.0)
    rate = 200e3

    def scene(sky: constellations.Constellation) -> WorldScene:
        view = visible_satellites(sky, site, 0.0, 10.0)
        sat = view.satellites[int(np.argmax(view.look.elevation_deg[:, 0]))]
        t = np.array([0.5 * integration_s, 0.5 * integration_s + 1e-3])
        delay = light_time(sat.trajectory, site, t).delay_s
        shift = -carrier_hz * float(np.diff(delay)[0]) / 1e-3
        eirp = 1e-13 * (4.0 * math.pi * delay[0] * carrier_hz) ** 2  # -100 dBm at the antenna port of either receiver
        tx = Transmitter("sat", sat.trajectory, SweptToneSource(rate), carrier_hz, eirp, Isotropic("RHCP"))
        return WorldScene(_EPOCH, [tx], [Receiver("rx", site, (Channel(carrier_hz + shift, rate),), Isotropic("RHCP"))], duration_s=integration_s, surface_height_m=300.0, seed=seed)

    def measure(s: WorldScene) -> float:
        cap = s.capture("rx")
        spectrum = np.abs(np.fft.fft(cap.iq[0], 4 * cap.iq.shape[1])) ** 2 / cap.iq.shape[1] ** 2
        return float(10.0 * np.log10(10 ** (0.1 * (s.truth().links["sat", "rx"].rssi_dbm.mean() - 30.0)) / spectrum.max()))

    low = scene(constellations.starlink(_EPOCH))
    doppler = low.truth(np.array([0.0, integration_s])).links["sat", "rx"].doppler_hz
    return HardCase(
        "low_orbit_chirp",
        "Coherent integration of a low-orbit beacon without rate compensation",
        low,
        scene(constellations.weather_geo(_EPOCH)),
        "coherent integration loss, dB",
        higher_is_worse=True,
        measure=measure,
        truth={"doppler_rate_hz_s": float(np.diff(doppler)[0]) / integration_s, "loss_free_time_s": 1.0 / math.sqrt(abs(float(np.diff(doppler)[0])) / integration_s)},
    )


# ---------------------------------------------------------------------------------------------------------------- terrestrial links


@_case
def _ducted_cochannel(*, seed: int = 0, wanted_km: float = 60.0, distant_km: float = 250.0) -> HardCase:
    """A humid surface duct lifts a television station ``distant_km`` away onto the channel of a local one.

    The control has the same air without the trapping layer. The metric is infinite if the distant station does not arrive at all.
    """
    air = itu_regional("mid_latitude_summer", _ORIGIN[2])

    def region(profile: Any) -> WorldScene:
        def station(name: str, km: float, erp_w: float) -> Station:
            return Station(name, "ATSC1", 560e6, _ORIGIN[0] + math.degrees(km * 1e3 / 6.36e6), _ORIGIN[1], _ORIGIN[2] + 120.0, erp_w, "H")

        stations = Stations((station("wanted", wanted_km, 50e3), station("distant", distant_km, 1e6)))
        return RegionalSpectrum(_EPOCH, stations, {"rx": (35.0, -100.0, 330.0)}, profile=profile, aircraft=0, seed=seed).scene(["rx"], 560e6, 8e6, duration_s=5e-3)

    def measure(scene: WorldScene) -> float:
        stems = scene.capture("rx", stems=True).stems
        power = {k: float(np.mean(np.abs(v) ** 2)) for k, v in stems.items()}
        return 10.0 * math.log10(power["wanted"] / power["distant"]) if "distant" in power else math.inf

    return HardCase(
        "ducted_cochannel",
        "Distant co-channel station arriving through a surface duct",
        region(surface_duct(air)),
        region(air),
        "wanted over co-channel power, dB",
        higher_is_worse=False,
        measure=measure,
        truth={"distant_km": distant_km},
    )


@_case
def _strong_neighbours(*, seed: int = 0, neighbour_dbm: float = -20.0, wanted_dbm: float = -80.0, spacing_hz: float = 400e3) -> HardCase:
    """Two strong carriers whose third-order product falls on a weak channel. Nothing is on that channel until the LNA bends.

    Control: the same signals into an amplifier with 40 dB more headroom.
    """
    if spacing_hz < 2.0 * _CHANNEL_HZ:
        raise ValueError(f"spacing_hz below {2.0 * _CHANNEL_HZ:.0f} lets the neighbours themselves overlap the weak channel")
    carrier, rate = 100e6, 10.0 * spacing_hz  # wide enough that no third-order product folds back
    centre = carrier + spacing_hz

    def tx(name: str, k: int, level_dbm: float) -> Transmitter:
        where = _at(1000.0, 200.0 * k, 30.0)
        loss_db = 20.0 * math.log10(4.0 * math.pi * math.sqrt(1000.0**2 + (200.0 * k) ** 2 + 20.0**2) * carrier / C_LIGHT_MPS)
        return Transmitter(name, where, _noise_waveform(seed, name, _CHANNEL_HZ, 0.02), carrier + k * spacing_hz, 10 ** ((level_dbm + loss_db - 30.0) / 10.0), Isotropic("V"))

    signals = [tx("wanted", 0, wanted_dbm), tx("near1", 1, neighbour_dbm), tx("near2", 2, neighbour_dbm)]

    def scene(p1db_dbm: float) -> WorldScene:
        front = ReceiverConfig("rx", centre, rate, noise_figure_db=5.0, lna_gain_db=15.0, lna_p1db_dbm=p1db_dbm, lna_phi_max_rad=0.0, adc_bits=16, seed=seed)
        return WorldScene(_EPOCH, signals, [Receiver("rx", _at(0.0, 0.0, 10.0), (Channel(centre, rate),), Isotropic("V"), frontend=front)], duration_s=0.02, surface_height_m=300.0, seed=seed)

    def measure(s: WorldScene) -> float:
        cap = s.capture("rx", stems=True)
        n = cap.iq.shape[1]
        f = np.fft.fftfreq(n, 1.0 / rate)
        band = np.abs(f + spacing_hz) < 0.5 * _CHANNEL_HZ
        window = np.hanning(n)  # keeps the neighbours' spectral skirts out of the weak channel
        y = np.fft.fft(window * cap.iq[0])[band]
        ref = np.fft.fft(window * cap.stems["wanted"][0])[band]
        lags = cap.frontend_delay_s + np.linspace(-2e-6, 2e-6, 81)
        rho = max(abs(np.vdot(ref * np.exp(-2j * np.pi * f[band] * d), y)) for d in lags) ** 2 / (np.vdot(y, y).real * np.vdot(ref, ref).real)
        return float(10.0 * np.log10(rho / (1.0 - rho)))

    p1db = -15.0
    return HardCase(
        "strong_neighbours",
        "Third-order intermodulation landing on a weak channel",
        scene(p1db),
        scene(p1db + 40.0),
        "signal to distortion plus noise on the weak channel, dB",
        higher_is_worse=False,
        measure=measure,
        truth={"product_dbm": 3.0 * neighbour_dbm - 2.0 * (p1db + 9.0), "wanted_dbm": wanted_dbm},
    )


@_case
def _near_far(*, seed: int = 0, near_m: float = 40.0, far_m: float = 1500.0) -> HardCase:
    """Two asynchronous code-division users of equal power with long random codes, one much closer. The control puts both at ``far_m``."""
    chip_rate, rate, symbols, carrier = 1e6, 4e6, 2000, 2.44e9
    factor = 31
    family = np.random.default_rng(derive_seed(seed, "stress", "long_codes")).choice([-1.0, 1.0], (2, 256 * factor))
    users = dsss.asynchronous_cdma(family, chip_rate_hz=chip_rate, sample_rate_hz=rate, num_symbols=symbols, seed=seed + 11, spreading_factor=factor, scheme="dbpsk")
    duration = (symbols + 4) * factor / chip_rate

    def scene(other_m: float) -> WorldScene:
        txs = [Transmitter(name, _at(*xy, 10.0), u.waveform, carrier, 1e-3, Isotropic("V")) for name, u, xy in zip(("far", "near"), users, ((far_m, 0.0), (0.0, other_m)), strict=True)]
        return WorldScene(_EPOCH, txs, [Receiver("rx", _at(0.0, 0.0, 10.0), (Channel(carrier, rate),), Isotropic("V"))], duration_s=duration, surface_height_m=300.0, seed=seed)

    def measure(s: WorldScene) -> float:
        delay = s.truth(np.array([0.0])).links["far", "rx"].delay_s[0] + users[0].waveform.start_s
        soft = dsss_receiver.despread(s.capture("rx").iq[0], rate, users[0].code, chip_rate, delay_s=delay, num_symbols=symbols, spreading_factor=factor)
        return float(np.mean(dsss.psk_bits(soft, "dbpsk")[1:] != users[0].bits[1:]))

    return HardCase(
        "near_far",
        "Code-division user masked by a closer one",
        scene(near_m),
        scene(far_m),
        "bit error rate of the far user",
        higher_is_worse=True,
        measure=measure,
        truth={"power_ratio_db": 20.0 * math.log10(far_m / near_m), "processing_gain_db": dsss.processing_gain_db(chip_rate, chip_rate / factor)},
    )


@_case
def _hop_follower(*, seed: int = 0, reaction_s: float = 4e-3, dwell_s: float = 10e-3, hops: int = 20) -> HardCase:
    """An interferer re-tunes to each hop ``reaction_s`` after hearing it. Faster hopping is the only remedy.

    Errors appear only in the part of the dwell after the reaction time and the difference in path length.
    """
    plan = fhss.uniform_plan(400e6, 405e6, 100e3)
    mod = fhss.HopModulation("2fsk", 20e3)
    per_hop = round(dwell_s * mod.symbol_rate_hz)
    victim = fhss.build_hopper(plan.centers_hz, hop_sequences.keyed_hop_sequence(seed + 1, plan.centers_hz.size, hops), slot_s=dwell_s + 1e-3, symbols_per_hop=per_hop, modulation=mod, guard_s=1e-3, seed=seed)
    chaser = fhss.follower_interferer(victim, reaction_s=reaction_s, bandwidth_hz=60e3, seed=seed + 2)
    rate, centre = 6e6, 402.5e6
    link = [Transmitter("hopper", _at(3000.0, 0.0, 30.0), victim, victim.carrier_hz, 1.0, Isotropic("V"))]
    chase = [Transmitter("follower", _at(0.0, 2000.0, 30.0), chaser, chaser.carrier_hz, 10.0, Isotropic("V"))]
    rx = Receiver("rx", _at(0.0, 0.0, 10.0), (Channel(centre, rate),), Isotropic("V"))
    make = lambda txs: WorldScene(_EPOCH, txs, [rx], duration_s=hops * (dwell_s + 1e-3) + 1e-4, surface_height_m=300.0, seed=seed)  # noqa: E731

    def measure(s: WorldScene) -> float:
        table = victim.table().copy()
        delay = s.truth(np.array([0.0])).links["hopper", "rx"].delay_s[0]
        for name in ("start_s", "stop_s"):
            table[name] += delay
        got = fhss_receiver.demodulate_hops(s.capture("rx").iq[0], rate, centre, table, mod)
        return float(np.mean([np.mean(g != b) for g, b in zip(got, victim.bits, strict=True) if g is not None]))

    return HardCase(
        "hop_follower",
        "Follower interference on a frequency hopper",
        make(link + chase),
        make(link),
        "bit error rate",
        higher_is_worse=True,
        measure=measure,
        truth={"exposed_fraction": 1.0 - reaction_s / dwell_s, "reaction_s": reaction_s},
    )


@_case
def _message_garble(*, seed: int = 0, overlap_s: float = 80e-6) -> HardCase:
    """Two aircraft squitter 1090 MHz messages that overlap at this receiver by ``overlap_s`` although neither is at fault.

    At a receiver elsewhere the same two messages may be separate, which is why networks recover what one site loses.
    """
    where = {"AC1": (20e3, 5e3, 9000.0), "AC2": (-4e3, 21e3, 9500.0)}
    antenna = _at(0.0, 0.0, 15.0)
    flight = {n: np.linalg.norm(np.subtract(_at(*p).position_ecef_m, antenna.position_ecef_m)) / C_LIGHT_MPS for n, p in where.items()}
    rate, length = 8e6, 120e-6
    if not 0.0 <= overlap_s <= length:
        raise ValueError("overlap_s must lie between 0 and the message length of 120 us")

    def scene(gap_s: float) -> WorldScene:
        arrival = {"AC1": 200e-6, "AC2": 200e-6 + length + gap_s}
        txs = []
        for i, (name, p) in enumerate(where.items()):
            bits = encode_adsb_airborne_position(0xA00001 + i, altitude_ft=p[2] / 0.3048, lat_deg=35.0 + 0.1 * i, lon_deg=-100.0, odd=bool(i))
            txs.append(Transmitter(name, _at(*p), BurstWaveform(((round((arrival[name] - flight[name]) * rate), mode_s_waveform(bits, 0.7 * i), 0.0),), rate), 1090e6 + 20e3 * (2 * i - 1), 200.0, Isotropic("V")))
        return WorldScene(_EPOCH, txs, [Receiver("rx", antenna, (Channel(1090e6, rate),), Isotropic("V"))], duration_s=1e-3, surface_height_m=300.0, seed=seed)

    return HardCase(
        "message_garble",
        "Overlapping 1090 MHz messages",
        scene(-overlap_s),
        scene(100e-6),
        "messages decoded out of two",
        higher_is_worse=False,
        measure=lambda s: float(len({bytes(f["bits"]) for f in decode_adsb_frame(s.capture("rx").iq[0], rate)})),
        truth={"overlap_s": overlap_s},
    )


# ---------------------------------------------------------------------------------------------------------------- location and radar


@_case
def _collinear_receivers(*, seed: int = 0, bend_m: float = 3.0) -> HardCase:
    """Four time-difference receivers along a road, ``bend_m`` off a straight line: the mirror position fits almost as well.

    Every correlation is clean, so nothing in the signal warns of it. The metric is the distance between the best fix and the
    farthest one that the data cannot reject, or its 95 % radius if that is larger.
    """
    rate, carrier = 5e6, 450e6
    emitter = Transmitter("emitter", _at(2500.0, 6000.0, 10.0), _noise_waveform(seed, "emitter", rate, 0.02), carrier, 5.0, Isotropic("V"))

    def scene(offsets: tuple[tuple[float, float], ...]) -> WorldScene:
        rxs = [Receiver(f"R{i}", _at(e, n, 20.0), (Channel(carrier, rate),), Isotropic("V")) for i, (e, n) in enumerate(offsets)]
        return WorldScene(_EPOCH, [emitter], rxs, duration_s=0.02, surface_height_m=300.0, seed=seed)

    def measure(s: WorldScene) -> float:
        caps = [s.capture(r) for r in s.receivers]
        where = Receivers.from_trajectories([r.trajectory for r in s.receivers.values()], 0.01)
        reach = np.linalg.norm(where.position_ecef_m - where.position_ecef_m[0], axis=1)[1:] / C_LIGHT_MPS + 1e-6
        clock = 20e-9
        est = [estimate_delay_doppler(c.iq[0], caps[0].iq[0], rate, carrier_hz=carrier, delay_range_s=(-d, d)) for c, d in zip(caps[1:], reach, strict=True)]
        cov = clock**2 * (np.eye(3) + 1.0) + np.diag([e.cov[0, 0] for e in est])
        height = observe(where, "height", _ORIGIN[2] + 10.0, sigma=20.0)
        best = locate(stack(observe(where, "tdoa", [e.delay_s for e in est], cov=cov), height), heights_m=(310.0,))
        spread = 2.45 * math.sqrt(float(np.linalg.eigvalsh(best.position_cov_enu[:2, :2]).max()))
        return max([spread, *(float(np.linalg.norm(a.position_ecef_m - best.position_ecef_m)) for a in best.alternatives if a.p_value > 0.01)])  # noqa: PLR2004

    return HardCase(
        "collinear_receivers",
        "Mirror ambiguity of a time-difference network along a line",
        scene(((-6000.0, 0.0), (-2000.0, bend_m), (2000.0, 0.0), (6000.0, bend_m))),
        scene(((-6000.0, 0.0), (0.0, 9000.0), (6000.0, 1000.0), (0.0, -5000.0))),
        "extent of positions the data cannot reject, m",
        higher_is_worse=True,
        measure=measure,
        truth={"emitter_ecef_m": emitter.trajectory.position_ecef_m},
    )


@_case
def _blocked_beacon(*, seed: int = 0) -> HardCase:
    """Ultra-wideband ranging with a person standing in the direct path to one anchor: the range grows by the detour."""
    anchors = {"A1": (1.0, 1.0, 2.2), "A2": (11.0, 1.2, 2.2), "A3": (10.8, 7.0, 2.2), "A4": (1.2, 6.8, 2.2)}
    tag = Walk(((5.0, 4.0, 1.2),), 1.0, _ORIGIN)
    person = Walk(((5.35, 3.8, 0.0),), 1.0, _ORIGIN)
    room = BeaconRoom(_EPOCH, anchors, tag, seed=seed)
    room = replace(room, parameters=replace(room.parameters, blocks=1))

    return HardCase(
        "blocked_beacon",
        "Body blockage on one ultra-wideband anchor",
        replace(room, people=(person,)),
        room,
        "largest range error, m",
        higher_is_worse=True,
        measure=lambda r: float(max(abs(row["ds_m"] - row["truth_m"]) for row in r.range_blocks())),
        truth={"blocked_anchor": "A2"},
    )


@_case
def _folded_doppler(*, seed: int = 0, speed_mps: float = 9.0) -> HardCase:
    """Passive radar on 5G synchronisation bursts: 50 looks per second fold Doppler into +/-25 Hz.

    A fast target shows a plausible slow, or even opposite, Doppler; near multiples of 50 Hz it hides in the clutter and the
    metric is infinite. The control flies slowly enough to be unambiguous.
    """

    def site(v: float) -> tuple[PassiveRadarSite, WaypointTrajectory]:
        path = WaypointTrajectory.at_speed([(35.010, -100.012, 420.0), (35.016, -100.0, 420.0)], v)
        illuminator = Illuminator("N", "nr_ssb", (-1500.0, 800.0), height_m=30.0)
        return PassiveRadarSite(_EPOCH, [illuminator], [make_target("light_aircraft", path)], clutter_count=3, clutter_radius_m=1500.0, seed=seed), path

    sites: dict[int, tuple[PassiveRadarSite, WaypointTrajectory]] = {}

    def scene(v: float) -> WorldScene:
        s = site(v)
        built = s[0].scene(duration_s=0.3)
        sites[id(built)] = s
        return built

    def true_doppler(s: WorldScene) -> tuple[float, float]:
        radar, path = sites[id(s)]
        home = np.asarray(radar.receiver_position.position_ecef_m)
        tx = s.transmitters["N"]
        t = np.array([0.149, 0.151])
        p = path.state_ecef(t)[0]
        r = np.linalg.norm(p - tx.trajectory.state_ecef(t)[0], axis=1) + np.linalg.norm(p - home, axis=1)
        base = np.linalg.norm(home - tx.trajectory.state_ecef(t)[0][0])
        return float((r.mean() - base) / C_LIGHT_MPS), -float(np.diff(r)[0]) / 0.002 / C_LIGHT_MPS * tx.carrier_hz

    def measure(s: WorldScene) -> float:
        delay, doppler = true_doppler(s)
        found = sites[id(s)][0].process(s, "N", max_range_m=8000.0)
        near = [d for d in found if abs(d.delay_s - delay) * C_LIGHT_MPS < 60.0]  # noqa: PLR2004
        return abs(max(near, key=lambda d: d.snr_db).doppler_hz - doppler) if near else math.inf

    stressed, control = scene(speed_mps), scene(2.0)  # 80 and 18 Hz at the default speed
    return HardCase(
        "folded_doppler",
        "Doppler folding of a burst illuminator",
        stressed,
        control,
        "Doppler error of the strongest echo at the true range, Hz",
        higher_is_worse=True,
        measure=measure,
        truth={"doppler_hz": true_doppler(stressed)[1], "ambiguity_hz": 50.0},
    )
