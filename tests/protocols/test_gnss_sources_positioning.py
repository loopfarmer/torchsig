"""Positioning from IQ: satellites on eccentric orbits with real-sized clock errors, heard by a receiver with a poor clock.

The receiver below uses nothing from the scene but the IQ and the decoded messages. Accuracy is limited by noise, by the
resolution of the message fields (decimetres) and by the vacuum: no atmosphere or multipath is present.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from torchsig.protocols.gnss import l1_constellation as gnss
from torchsig.protocols.gnss import nav_messages as nav
from torchsig.protocols.gnss.gps_l1ca import compute_sv_ecef_and_clock
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import enu_to_ecef
from torchsig.world.orbits import constellations
from torchsig.world.orbits.broadcast_ephemeris import BroadcastTrajectory, KeplerEphemeris, to_lnav
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path

if TYPE_CHECKING:
    from collections.abc import Callable

WEEK = 604_800
ORIGIN = (35.0, -100.0, 300.0)
OMEGA = 7.2921151467e-5


@dataclass(frozen=True)
class Flight:
    """Straight flight over ``ORIGIN``."""

    velocity_enu: tuple[float, float, float]

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.atleast_1d(np.asarray(t_s, dtype=float))
        v = enu_to_ecef(np.array(self.velocity_enu), ORIGIN, vector=True)
        return enu_to_ecef(np.array([0.0, 0.0, 900.0]), ORIGIN) + v * t[:, None], np.tile(v, (t.size, 1))


# --- scene -------------------------------------------------------------------------------------------------------------------
def orbits(sky: constellations.Constellation, epoch: SimEpoch, rx: Flight, seed: int) -> list[KeplerEphemeris]:
    """Nominal orbits above 10 degrees, given the eccentricity, perturbations and clock errors of real satellites."""
    rng = np.random.default_rng(seed)
    out = []
    for sat in sky:
        x = rng.uniform(-1.0, 1.0, 12)
        eph = replace(
            sat.trajectory.ephemeris, ecc=0.01 * (1.0 + x[0]), omega_rad=0.0, i0_rad=sat.trajectory.ephemeris.i0_rad + 0.01 * x[1], idot_rad_s=3e-10 * x[2], cuc_rad=4e-6 * x[3], cus_rad=8e-6 * x[4],
            crc_m=250.0 * x[5], crs_m=80.0 * x[6], cic_rad=1e-7 * x[7], cis_rad=1e-7 * x[8], af0_s=6e-4 * x[9], af1_ss=1e-11 * x[10], iod=17,
            group_delay_s={"L1CA": 1e-8 * x[11], "L5I": 1.5e-8 * x[11]} if sat.trajectory.ephemeris.system == "G" else {"E5A": 1.2e-8 * x[11]},
        )  # fmt: skip
        look = constellations.visible_satellites(constellations.from_ephemerides([eph], epoch), rx, 0.0, 10.0)
        out += [eph] * len(look.satellites)
    return out


def record(links: list[tuple[str, KeplerEphemeris]], epoch: SimEpoch, rx: Flight, rx_clock: ClockModel, rate: float, start: int, count: int, *, cn0_dbhz: float, seed: int) -> np.ndarray:
    """Sum of all satellites (0 to 3 dB below ``cn0_dbhz``) and white noise of unit power, as complex64."""
    rng = np.random.default_rng(seed)
    out = np.empty(count, dtype=np.complex64)
    t = np.arange(start / rate - 0.2, (start + count) / rate + 0.25, 0.1)
    paths = []
    for signal, eph in links:
        amplitude = np.sqrt(10 ** ((cn0_dbhz - rng.uniform(0.0, 3.0)) / 10) / rate) * np.exp(2j * np.pi * rng.random())
        track = PathTrack("los", f"{eph.system}{eph.prn}", t, light_time(BroadcastTrajectory(eph, epoch), rx, t).delay_s, np.full(t.size, amplitude))
        source = gnss.gnss_signal_source(signal, eph.prn, sample_rate_hz=rate, gps_seconds=epoch.gps_seconds, ephemeris=eph)
        name = {"GPS_L1CA": "L1CA", "GPS_L5": "L5I", "GAL_E5A": "E5A"}[signal]
        paths.append((source, track, gnss.broadcast_clock_model(eph, epoch.gps_seconds, signal=name)))

    def render(path: tuple, first: int, n: int) -> np.ndarray:
        source, track, clock = path
        carrier = source.carrier_hz
        return render_path(source, track, tx_carrier_hz=carrier, rx_center_hz=carrier, rx_rate_hz=rate, start_index=first, num_samples=n, tx_clock=clock, rx_clock=rx_clock)[0]

    with ThreadPoolExecutor(2) as pool:
        for a in range(0, count, 1 << 20):  # in pieces, to keep memory low
            n = min(1 << 20, count - a)
            jobs = [pool.submit(render, path, start + a, n) for path in paths]
            noise = rng.standard_normal(2 * n, dtype=np.float32).view(np.complex64) * np.float32(np.sqrt(0.5))
            out[a : a + n] = noise + sum(job.result() for job in jobs)
    return out


# --- receiver ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Measurement:
    """One satellite at receiver clock reading ``T``: satellite clock reading of the arriving signal and pseudorange rate."""

    sv_time_s: float  # GPS seconds, relative to the scene epoch
    range_rate_mps: float
    orbit: Callable[[float], tuple[np.ndarray, float]]  # time since the epoch -> ECEF position, clock error of this signal


def follow(iq: np.ndarray, rate: float, signal: str, prn: int, dll_hz: float) -> dict[str, np.ndarray]:
    found = gnss.acquire_gnss(iq, rate, signal, prn, doppler_grid_hz=np.arange(-5200.0, 5201.0, 400.0), noncoherent=10)
    assert found["peak_to_mean"] > 2.5
    return gnss.track_gnss(iq, rate, signal, prn, delay_s=found["delay_s"], doppler_hz=found["doppler_hz"], dll_bandwidth_hz=dll_hz)


def fold(prompt: np.ndarray, code: np.ndarray) -> tuple[int, np.ndarray]:
    """Find the symbol boundary with the secondary code (all ones for C/A): offset in code periods and soft symbols."""
    best = (-1.0, 0, prompt)
    for offset in range(code.size):
        x = prompt[offset:].real
        symbols = x[: x.size // code.size * code.size].reshape(-1, code.size) @ code
        score = float(np.mean(np.abs(symbols)))
        best = max(best, (score, offset, symbols), key=lambda b: b[0])
    return best[1], best[2]


def measure(out: dict[str, np.ndarray], signal: str, first_sample_s: float, epoch_of_period: Callable[[np.ndarray], np.ndarray], at_s: float, window_s: float) -> tuple[float, float]:
    """Satellite clock reading and pseudorange rate at receiver time ``at_s`` from a quadratic fit over ``window_s``."""
    arrival = first_sample_s + out["delay_s"]
    use = np.flatnonzero(np.abs(arrival - at_s) <= 0.5 * window_s)
    x = arrival[use] - at_s
    flight = np.polynomial.Polynomial.fit(x, arrival[use] - epoch_of_period(use), 2)(0.0)
    doppler = np.polynomial.Polynomial.fit(x, out["doppler_hz"][use], 1)(0.0)
    return at_s - flight, -doppler * C_LIGHT_MPS / gnss.gnss_carrier_hz(signal)


def pseudorange(orbit: Callable, position: np.ndarray, bias_m: float, at_s: float) -> float:
    """Pseudorange a receiver at ``position`` with clock error ``bias_m`` would measure when its clock reads ``at_s``."""
    t_rx = at_s - bias_m / C_LIGHT_MPS
    tau = 0.075
    for _ in range(4):
        p, clock = orbit(t_rx - tau)
        a = OMEGA * tau  # Earth rotation during the flight, IS-GPS-200 section 20.3.3.4.3.4
        turned = np.array([np.cos(a) * p[0] + np.sin(a) * p[1], np.cos(a) * p[1] - np.sin(a) * p[0], p[2]])
        tau = float(np.linalg.norm(turned - position)) / C_LIGHT_MPS
    return C_LIGHT_MPS * (at_s - (t_rx - tau + clock))


def solve(measurements: list[Measurement], at_s: float) -> np.ndarray:
    """Position (m), clock error (m), velocity (m/s) and clock drift (m/s), starting from the centre of the Earth."""

    def residual(z: np.ndarray) -> np.ndarray:
        out = []
        for m in measurements:
            here, late, early = (pseudorange(m.orbit, z[:3] + z[4:7] * h, z[3] + z[7] * h, at_s + h) for h in (0.0, 0.5, -0.5))
            out += [here - C_LIGHT_MPS * (at_s - m.sv_time_s), (late - early - m.range_rate_mps) / 0.05]
        return np.array(out)

    z, step = np.zeros(8), np.array([100.0] * 4 + [1.0] * 4)
    for _ in range(8):  # Gauss-Newton
        r0 = residual(z)
        jacobian = np.stack([(residual(z + dz) - r0) / dz.sum() for dz in np.diag(step)], axis=1)
        z = z - np.linalg.lstsq(jacobian, r0, rcond=None)[0]
    return z


def errors(z: np.ndarray, rx: Flight, rx_clock: ClockModel, at_s: float) -> tuple[float, float, float, float]:
    """Position (m), clock (m), velocity (m/s) and clock drift (m/s) errors against the scene."""
    t = at_s - float(rx_clock.error_s(at_s))
    p, v = rx.state_ecef(np.array([t]))
    return float(np.linalg.norm(z[:3] - p[0])), z[3] - C_LIGHT_MPS * float(rx_clock.error_s(t)), float(np.linalg.norm(z[4:7] - v[0])), z[7] - C_LIGHT_MPS * float(rx_clock.rate(t))


# --- tests -------------------------------------------------------------------------------------------------------------------
def test_cold_start_on_gps_l1ca() -> None:
    """18.6 s of L1 C/A alone: time, orbits and clocks all come from the LNAV bits recovered from the IQ."""
    epoch = SimEpoch(2400 * WEEK + 9029)  # subframe 1 leaves the satellites one second later
    rx, rx_clock = Flight((60.0, -35.0, 2.0)), ClockModel(offset_s=3.7e-4, ffo=2.3e-7, drift_per_s=1e-10)
    rate, start = 2.25e6, 1_350_000
    ephemerides = orbits(constellations.gps(epoch), epoch, rx, 1)
    assert len(ephemerides) >= 6
    iq = record([("GPS_L1CA", e) for e in ephemerides], epoch, rx, rx_clock, rate, start, int(18.6 * rate), cn0_dbhz=47.0, seed=2)

    at_s, measurements = 16.6, []
    for prn in (e.prn for e in ephemerides):
        out = follow(iq, rate, "GPS_L1CA", prn, 1.0)
        settled = 100
        offset, symbols = fold(out["prompt"][settled:], np.ones(20))
        frames = nav.decode_lnav(symbols < 0)
        assert [f.kind for f in frames] == ["LNAV-1", "LNAV-2", "LNAV-3"]
        eph = to_lnav(KeplerEphemeris(**nav.merge_ephemeris(frames, system="G", prn=prn, near_gps_s=epoch.gps_seconds)))
        begin = settled + offset + 20 * frames[0].start  # code period in which subframe 1 begins, at this satellite time:
        sent = 2400 * WEEK + 6 * (frames[0].fields["tow_count"] - 1) - epoch.gps_seconds
        sv_time, rate_mps = measure(out, "GPS_L1CA", start / rate, lambda k, b=begin, s=sent: s + (k - b) * 1e-3, at_s, 5.0)
        measurements.append(Measurement(sv_time, rate_mps, lambda t, e=eph: compute_sv_ecef_and_clock(e, epoch.gps_seconds + t)))
    position, clock, velocity, drift = errors(solve(measurements, at_s), rx, rx_clock, at_s)
    assert position < 3.0
    assert abs(clock) < 3.0
    assert velocity < 0.05
    assert abs(drift) < 0.05
    # Without the broadcast clock terms the same pseudoranges are useless, so the scene really contains them.
    ignorant = [replace(m, orbit=lambda t, f=m.orbit: (f(t)[0], 0.0)) for m in measurements]
    assert errors(solve(ignorant, at_s), rx, rx_clock, at_s)[0] > 10_000.0


def test_hot_start_on_l5_and_e5a() -> None:
    """0.32 s of GPS L5 and Galileo E5a together, with stored messages and rough time (2 ms) and place (80 km)."""
    epoch = SimEpoch(2400 * WEEK + 9000)
    rx, rx_clock = Flight((0.0, 0.0, 0.0)), ClockModel(offset_s=1.3e-3, ffo=-4.1e-7)
    rate, start = 22e6, 2_200_000
    links = [("GPS_L5", e) for e in orbits(constellations.gps(epoch), epoch, rx, 3)] + [("GAL_E5A", e) for e in orbits(constellations.galileo(epoch), epoch, rx, 4)]
    assert min(sum(s == signal for s, _ in links) for signal in ("GPS_L5", "GAL_E5A")) >= 5
    iq = record(links, epoch, rx, rx_clock, rate, start, int(0.32 * rate), cn0_dbhz=50.0, seed=5)

    rough = enu_to_ecef(np.array([60e3, -50e3, 0.0]), ORIGIN)
    secondary = {"GPS_L5": np.array([1 - 2 * int(c) for c in "0000110101"]), "GAL_E5A": np.array([1 - 2 * int(c) for c in f"{0x842E9:020b}"])}
    rng = np.random.default_rng(6)
    at_s, measurements = 0.33, []
    for signal, truth in links:
        # Messages received earlier: CNAV types 10, 11, 30, 33 and F/NAV pages 1 to 4, from noisy symbols.
        if signal == "GPS_L5":
            stored = nav.CNAVMessage(truth, "L5").symbols((epoch.gps_seconds - 90) * 100, 3600)
            frames = nav.decode_cnav(stored + rng.normal(0.0, 0.5, stored.size))
        else:
            stored = nav.FNAVMessage(truth).symbols((epoch.gps_seconds - 90) * 50, 3600)
            frames = nav.decode_fnav(stored + rng.normal(0.0, 0.25, stored.size))
        eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system=truth.system, prn=truth.prn, near_gps_s=epoch.gps_seconds))
        delay = eph.group_delay_s["L5I" if signal == "GPS_L5" else "E5A"]

        def orbit(t: float, e: KeplerEphemeris = eph, d: float = delay) -> tuple[np.ndarray, float]:
            tk = np.array([epoch.gps_seconds - e.toe_gps_s + t])
            return e.state(tk)[0][0], float(e.clock(tk)[0][0]) - d

        out = follow(iq, rate, signal, truth.prn, 4.0)
        settled = 60
        offset, _ = fold(out["prompt"][settled:], secondary[signal])
        begin = settled + offset
        symbol = 1e-3 * secondary[signal].size
        arrival = start / rate + out["delay_s"][begin]
        expected = arrival - pseudorange(orbit, rough, 0.0, arrival) / C_LIGHT_MPS
        sent = symbol * round(expected / symbol)  # symbols start at multiples of their length in satellite time
        assert abs(sent - expected) < 0.25 * symbol
        measurements.append(Measurement(*measure(out, signal, start / rate, lambda k, b=begin, s=sent: s + (k - b) * 1e-3, at_s, 0.15), orbit))
    position, clock, velocity, drift = errors(solve(measurements, at_s), rx, rx_clock, at_s)
    assert position < 0.7
    assert abs(clock) < 0.7
    assert velocity < 0.1
    assert abs(drift) < 0.1
