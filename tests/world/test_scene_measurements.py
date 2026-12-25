"""Truth checked against quantities estimated back from rendered IQ by independent estimators written here."""

import numpy as np
import pytest

from torchsig.world import antennas as ant
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import enu_rotation, inertial_to_ecef, lla_to_ecef, unit
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import ManeuverTrajectory, WaypointTrajectory, static_lla

EPOCH = SimEpoch(1_450_000_000)
FS = 2e6


class CircularOrbit:
    """Two-body circular orbit that is over ``(lat, lon)`` at ``t = 0``, heading north-east."""

    def __init__(self, lat, lon, height_m):
        p = lla_to_ecef(np.array([lat, lon, height_m]))
        self.th0 = EPOCH.gmst_rad(0.0)
        c, s = np.cos(self.th0), np.sin(self.th0)
        self.u = unit(np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]))
        east = unit(np.cross([0, 0, 1.0], self.u))
        self.v = unit(east + np.cross(self.u, east))
        self.r = np.linalg.norm(p)
        self.w = np.sqrt(3.986004418e14 / self.r**3)

    def state_ecef(self, t_s):
        t = np.atleast_1d(np.asarray(t_s, float))[:, None]
        c, s = np.cos(self.w * t), np.sin(self.w * t)
        return inertial_to_ecef(self.r * (c * self.u + s * self.v), self.r * self.w * (c * self.v - s * self.u), EPOCH.gmst_rad(t[:, 0]))


def noise_waveform(n=1 << 16, bw=0.8, seed=0, fs=FS):
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    spec[np.abs(np.fft.fftfreq(n)) > bw / 2] = 0
    x = np.fft.ifft(spec)
    return ArrayWaveform(x / np.sqrt(np.mean(np.abs(x) ** 2)), fs, period=n)


def estimate_tdoa_fdoa(a, b, fs, max_lag_s, max_doppler_hz):
    """Cross-ambiguity search, then block-phase slope for frequency and cross-spectrum phase slope for delay.

    Returns the arrival delay and frequency of ``a`` relative to ``b`` for the wavefronts in the middle half of ``b``.
    """
    n = b.size
    start, size = n // 4, n // 128 * 64
    coarse = 2048
    ref = b[n // 2 - coarse // 2 : n // 2 + coarse // 2]
    f_step = 0.5 * fs / coarse
    freqs = np.arange(-np.ceil(max_doppler_hz / f_step), np.ceil(max_doppler_hz / f_step) + 1) * f_step
    nfft = 1 << int(np.ceil(np.log2(n + coarse)))
    spec_a = np.fft.fft(a, nfft)
    k = np.arange(coarse)
    best = (0.0, 0, 0.0)
    m = int(np.ceil(max_lag_s * fs)) + 2
    for f in freqs:
        corr = np.abs(np.fft.ifft(spec_a * np.conj(np.fft.fft(ref * np.exp(2j * np.pi * f / fs * k), nfft))))
        lags = np.arange(-m, m + 1)
        c = corr[(lags + n // 2 - coarse // 2) % nfft]
        i = np.argmax(c)
        if c[i] > best[0]:
            best = (c[i], int(lags[i]), f)
    _, lag, f0 = best
    x, y = a[start + lag : start + lag + size], b[start : start + size]
    t = (np.arange(size) - (size - 1) / 2) / fs
    tau = 0.0
    freq = np.fft.fftfreq(size, 1 / fs)
    for _ in range(4):
        z = x * np.exp(-2j * np.pi * f0 * t)
        cross = np.fft.fft(z) * np.conj(np.fft.fft(y)) * np.exp(2j * np.pi * freq * tau)
        band = np.abs(freq) < 0.38 * fs
        groups = np.floor((freq[band] / fs + 0.5) * 40).astype(int)
        c = np.array([cross[band][groups == g].sum() for g in np.unique(groups)])
        fc = np.array([freq[band][groups == g].mean() for g in np.unique(groups)])
        w = np.abs(c)
        slope = np.polyfit(fc, np.unwrap(np.angle(c)), 1, w=w)[0]
        tau -= slope / (2 * np.pi)
        aligned = np.fft.ifft(np.fft.fft(y) * np.exp(-2j * np.pi * freq * tau))
        prod = (z * np.conj(aligned)).reshape(64, -1).sum(axis=1)
        f0 += np.polyfit(t.reshape(64, -1).mean(axis=1), np.unwrap(np.angle(prod)), 1, w=np.abs(prod))[0] / (2 * np.pi)
    return lag / fs + tau, f0


def check_pair(scene, *, tdoa_tol, fdoa_tol, max_doppler_hz=2e3):
    """Compare estimated and apparent TDOA/FDOA, and per-receiver RSSI, at the middle of the capture."""
    (rx_a, rx_b), tx = scene.receivers, next(iter(scene.transmitters))
    cap = scene.render()
    a, b = cap[rx_a, 0], cap[rx_b, 0]
    tdoa, fdoa = estimate_tdoa_fdoa(a.iq[0], b.iq[0], a.rate_hz, 1.2e-3, max_doppler_hz)
    reading = (b.start_index + 0.5 * (b.iq.shape[1] - 1)) / b.rate_hz
    truth = scene.truth(np.array([reading - float(scene.receivers[rx_b].clock.error_s(reading))]))
    pair = truth.pairs[tx, rx_a, rx_b]
    assert tdoa == pytest.approx(pair.apparent_tdoa_s[0], abs=tdoa_tol)
    assert fdoa == pytest.approx(pair.apparent_fdoa_hz[0], abs=fdoa_tol)
    for c in (a, b):
        power = np.mean(np.abs(c.iq) ** 2) - c.noise_power_w
        assert 10 * np.log10(power) + 30 == pytest.approx(truth.links[tx, c.receiver_id].rssi_dbm[0], abs=0.1)
    return pair, truth


def test_receivers_300_km_apart_with_clock_errors():
    jet = WaypointTrajectory.at_speed([(35.3, -98.4, 11_000), (36.0, -97.0, 11_000)], 240.0)
    rx = [
        Receiver("west", static_lla(35.0, -100.0, 300.0), (Channel(1.0901e9, FS),), clock=ClockModel(offset_s=3.7e-6, ffo=2e-8)),
        Receiver("east", static_lla(35.0, -96.7, 250.0), (Channel(1.0901e9, FS),), clock=ClockModel(offset_s=-1.1e-6, ffo=-5e-8)),
    ]
    scene = WorldScene(EPOCH, [Transmitter("jet", jet, noise_waveform(), 1.09e9, 2000.0, clock=ClockModel(offset_s=5e-3, ffo=1e-6))], rx, duration_s=0.04, start_s=1.0)
    assert 299e3 < np.linalg.norm(np.subtract(rx[0].trajectory.position_ecef_m, rx[1].trajectory.position_ecef_m)) < 302e3
    pair, truth = check_pair(scene, tdoa_tol=5e-10, fdoa_tol=0.05)
    # geometric value against retarded range plus the textbook Sagnac term Omega (x_t y_r - y_t x_r) / c^2 (about 1 ns here)
    p, v = (q[0] for q in jet.state_ecef(truth.t_s))
    tau = []
    for r in rx:
        q = np.array(r.trajectory.position_ecef_m)
        sent = p - v * np.linalg.norm(p - q) / C_LIGHT_MPS
        tau.append(np.linalg.norm(sent - q) / C_LIGHT_MPS + 7.2921151467e-5 * (p[0] * q[1] - p[1] * q[0]) / C_LIGHT_MPS**2)
    assert pair.tdoa_s[0] == pytest.approx(tau[0] - tau[1], abs=3e-11)
    assert pair.apparent_tdoa_s[0] - pair.tdoa_s[0] == pytest.approx(4.8e-6 + 7e-8 * truth.t_s[0], abs=2e-12)
    assert pair.apparent_fdoa_hz[0] - pair.fdoa_hz[0] == pytest.approx(-1.09e9 * 7e-8, rel=1e-3)


def test_leo_satellite_transmitter():
    """Correlators see the wavefront TDOA; the simultaneous delay difference is off by delay_rate * TDOA."""
    sat = CircularOrbit(38.0, -97.0, 550e3)
    rx = [Receiver("a", static_lla(35.0, -100.0, 300.0), (Channel(11.7e9, FS),)), Receiver("b", static_lla(36.5, -98.0, 300.0), (Channel(11.7e9, FS),))]
    dish = ant.PatchElement(30.0, 5.0, 5.0, polarization="RHCP")
    down = Transmitter("sat", sat, noise_waveform(bw=0.6), 11.7e9, 2e5, antenna=ant.Isotropic("RHCP"))
    rx = [Receiver(r.id, r.trajectory, r.channels, antenna=dish, attitude=ant.TrackingAttitude(sat)) for r in rx]
    pair, truth = check_pair(WorldScene(EPOCH, [down], rx, duration_s=0.02), tdoa_tol=1e-9, fdoa_tol=0.1, max_doppler_hz=2e5)
    simultaneous = truth.links["sat", "a"].delay_s[0] - truth.links["sat", "b"].delay_s[0]
    assert abs(simultaneous - pair.tdoa_s[0]) > 4e-9
    assert abs(pair.fdoa_hz[0]) > 2e4


def test_moving_receiver_pair():
    rx = [
        Receiver("lead", ManeuverTrajectory((35.1, -100.0, 6000.0), 90.0, 200.0, [(20.0, 2.0, 0.0, 0.0)], horizon_s=5.0), (Channel(400.05e6, FS),), antenna=ant.Isotropic("V")),
        Receiver("wing", ManeuverTrajectory((34.9, -100.2, 5000.0), 350.0, 150.0, horizon_s=5.0), (Channel(400.05e6, FS),), antenna=ant.Isotropic("V")),
    ]
    ground = Transmitter("ground", static_lla(35.0, -99.7, 320.0), noise_waveform(), 400e6, 1.0, antenna=ant.Isotropic("V"))
    pair, _ = check_pair(WorldScene(EPOCH, [ground], rx, duration_s=0.04, start_s=3.0), tdoa_tol=5e-10, fdoa_tol=0.05)
    assert abs(pair.fdoa_hz[0]) > 100.0


def test_aoa_from_array_phases_and_two_frames():
    """Element phases of a small circular array give the arrival direction without using the scene's geometry."""
    f = 868e6
    lam = C_LIGHT_MPS / f
    geo = ant.ArrayGeometry(np.array([[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [-0.2, 0.1, 0.25], [0.1, -0.25, 0.2]]) * lam)
    yaw, pitch, roll = 70.0, 8.0, -15.0
    site = (35.0, -100.0, 300.0)
    drone = lla_to_ecef(np.array([35.05, -99.93, 3000.0]))
    rx = Receiver("array", static_lla(*site), (Channel(f, FS),), array=geo, attitude=ant.FixedAttitude(yaw, pitch, roll))
    scene = WorldScene(EPOCH, [Transmitter("uav", static_lla(35.05, -99.93, 3000.0), noise_waveform(), f, 0.1)], [rx], duration_s=0.01)
    iq = scene.capture("array").iq
    phase = np.angle(iq[1:] @ np.conj(iq[0]))
    u_body = np.linalg.lstsq(2 * np.pi / lam * geo.positions_m[1:], phase, rcond=None)[0]
    link = scene.truth(np.array([0.005])).links["uav", "array"]
    assert np.linalg.norm(u_body) == pytest.approx(1.0, abs=2e-3)
    az, el = np.degrees(np.arctan2(-u_body[1], u_body[0])) % 360, np.degrees(np.arcsin(u_body[2]))
    assert link.body_az_deg[0] == pytest.approx(az, abs=0.1)
    assert link.body_el_deg[0] == pytest.approx(el, abs=0.1)
    enu = enu_rotation(site[0], site[1]) @ (drone - lla_to_ecef(np.array(site)))
    assert link.az_deg[0] == pytest.approx(np.degrees(np.arctan2(enu[0], enu[1])) % 360, abs=2e-3)  # Sagnac turns it by Omega tau
    assert link.el_deg[0] == pytest.approx(np.degrees(np.arctan2(enu[2], np.hypot(enu[0], enu[1]))), abs=2e-3)


def test_snr_and_noise_floor_from_iq():
    rx = Receiver("r", static_lla(35.0, -100.0, 300.0), (Channel(1e9, FS),), noise_figure_db=3.0, antenna_temp_k=100.0)
    tx = Transmitter("t", static_lla(35.0, -99.9, 400.0), noise_waveform(), 1e9, 1e-6)
    scene = WorldScene(EPOCH, [tx], [rx], duration_s=0.2, seed=5)
    cap = scene.capture("r", stems=True)
    noise = np.mean(np.abs(cap.iq - cap.stems["t"]) ** 2)
    assert noise == pytest.approx(1.380649e-23 * (100.0 + 290.0 * (10**0.3 - 1)) * FS, rel=0.01)
    d = np.linalg.norm(np.subtract(tx.trajectory.position_ecef_m, rx.trajectory.position_ecef_m))
    friis = 1e-6 * (C_LIGHT_MPS / 1e9 / (4 * np.pi * d)) ** 2
    assert scene.truth().links["t", "r"].snr_db[0][0] == pytest.approx(10 * np.log10(friis / noise), abs=0.05)
    assert np.mean(np.abs(cap.stems["t"]) ** 2) == pytest.approx(friis, rel=0.02)
