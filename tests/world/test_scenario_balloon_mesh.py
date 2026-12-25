"""Balloon mesh: relay plan, telemetry from IQ, GNSS aloft and geolocation of a balloon from ground receivers."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from torchsig.protocols.gnss.l1_constellation import acquire_gnss
from torchsig.protocols.iot.lora import LoRaConfig, decode_lora_frame
from torchsig.protocols.spread_spectrum.dsss_receiver import demodulate_telemetry_burst
from torchsig.world.antennas import Dipole, Mounted, QuadrifilarHelix
from torchsig.world.atmosphere import TroposphereEffect
from torchsig.world.atmosphere.profile import standard_atmosphere
from torchsig.world.contracts import C_LIGHT_MPS
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import ecef_to_lla, enu_rotation
from torchsig.world.occlusion.rough_surface import RoughSurface, SurfaceScatter
from torchsig.world.scenarios import BalloonMesh, BalloonMeshConfig, PositionReport, decode_reports, locate_balloon
from torchsig.world.scene import Transmitter
from torchsig.world.sources import PulsePairSource
from torchsig.world.trajectories import static_lla

EPOCH = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))


@pytest.fixture(scope="module")
def mesh() -> BalloonMesh:
    return BalloonMesh(EPOCH)


@pytest.fixture(scope="module")
def small() -> BalloonMesh:
    cfg = BalloonMeshConfig(num_balloons=5, region_m=(700_000.0, 200_000.0), ground_stations_enu_m=((-330_000.0, 0.0),), max_hops=4, lora=LoRaConfig(sf=8, bw_hz=62_500.0), seed=3)
    return BalloonMesh(EPOCH, cfg)


def test_relay_plan_follows_the_tree(mesh):
    nodes = mesh.nodes
    assert all(n.hop is not None and n.link_margin_db >= 0.0 for n in nodes.values())
    for n in nodes.values():
        assert n.slot % 3 == (n.hop - 1) % 3
        assert n.hop == (1 if n.parent in mesh.stations else nodes[n.parent].hop + 1)
        if n.parent in nodes:
            assert nodes[n.parent].slot != n.slot  # a relay never listens while it transmits
    assert max(n.hop for n in nodes.values()) >= 2


def test_no_slot_is_disturbed_at_any_relay_as_the_scene_renders_it():
    """Seed 1 holds a hidden node: 0.1 degrees below the level of a station, yet above its horizon and 15 dB strong there."""
    mesh = BalloonMesh(EPOCH, BalloonMeshConfig(seed=1))
    nodes = mesh.nodes
    parents = sorted({n.parent for n in nodes.values()})
    truth = mesh.mesh_scene(parents).truth(np.array([0.0]))
    despread = 10 * np.log10(4e6 / (2e6 / 63))
    level = {key: link.snr_db[0][0] + despread for key, link in truth.links.items()}
    late = max(link.delay_s[0] for key, link in truth.links.items() if level[key] > -5.0)
    assert late > 2e-3  # so a guard interval sized for the planned links would not do
    for name, n in nodes.items():
        for other, o in nodes.items():
            if other not in (name, n.parent) and o.slot == n.slot:
                assert level[other, n.parent] < level[name, n.parent] - 14.0


def test_slots_must_hold_a_burst_and_the_longest_line_of_sight():
    """1120 km between two balloons at 24.6 km is 3.7 ms; a burst with one report lasts about 5 ms."""
    cfg = BalloonMeshConfig(num_balloons=2, region_m=(200_000.0, 100_000.0), ground_stations_enu_m=((0.0, 0.0),), float_heights_m=(24_600.0, 24_600.0), slot_s=1.0)
    source = next(iter(BalloonMesh(EPOCH, cfg).mesh_scene(["G0"]).transmitters.values())).waveform
    burst_s = np.flatnonzero(np.abs(source.read(0, 80_000)))[-1] / 4e6
    BalloonMesh(EPOCH, replace(cfg, slot_s=burst_s + 4.0e-3)).mesh_scene(["G0"])
    with pytest.raises(ValueError, match="too short"):
        BalloonMesh(EPOCH, replace(cfg, slot_s=burst_s + 3.4e-3)).mesh_scene(["G0"])


def test_a_listening_balloon_still_transmits_to_the_others(small):
    relay = next(n.parent for n in small.nodes.values() if n.parent in small.balloons)
    scene = small.mesh_scene(["G0", relay])
    start = next(t for name, t, _ in small.mesh_traffic(1) if name == relay)
    cap = scene.capture("G0")
    a = round(start * cap.rate_hz)
    packet = demodulate_telemetry_burst(cap.iq[0][a : a + round(small.config.slot_s * cap.rate_hz)], cap.rate_hz, max_doppler_hz=2000.0, carrier_hz=cap.center_hz)
    assert packet.crc_ok
    assert packet.header.sender == small.nodes[relay].index
    assert any(s.reason == "co_located" and (s.tx_id, s.rx_id) == (relay, relay) for s in scene.skipped)


def test_link_plan_agrees_with_the_scene(small):
    """The planner's scalar link budget against vector antennas and light-time geometry of the scene engine."""
    scene = small.mesh_scene(["G0"])
    truth = scene.truth(np.array([0.0]))
    bit_rate = 2e6 / 63
    seen = 0
    for name in small.balloons:
        planned = small.mesh_snr_db(name, "G0")
        if np.isfinite(planned):
            seen += 1
            assert truth.links[name, "G0"].snr_db[0][0] + 10 * np.log10(4e6 / bit_rate) == pytest.approx(planned, abs=0.6)  # payload swing
    assert seen >= 2


def test_reports_cross_several_hops_to_the_ground_as_iq(small):
    """After enough frames the station decodes positions of balloons that it cannot hear."""
    frames = max(n.hop for n in small.nodes.values())
    assert frames >= 2
    scene = small.mesh_scene(["G0"], num_frames=frames)
    cap = scene.capture("G0")
    fs, got = cap.rate_hz, {}
    for name, start, reports in small.mesh_traffic(frames):
        if small.nodes[name].parent != "G0":
            continue
        a = round(start * fs)
        packet = demodulate_telemetry_burst(cap.iq[0][a : a + round(small.config.slot_s * fs)], fs, max_doppler_hz=2000.0, carrier_hz=cap.center_hz)
        assert packet is not None
        assert packet.crc_ok
        assert packet.header.sender == small.nodes[name].index
        distance = np.linalg.norm(small.position(name, start) - small.position("G0"))
        assert packet.start_s == pytest.approx(distance / C_LIGHT_MPS, abs=0.2e-6)
        decoded = decode_reports(packet.payload)
        assert [r.origin for r in decoded] == [r.origin for r in reports]
        got |= {r.origin: r for r in decoded}
    names = list(small.balloons)
    reachable = {n.index for n in small.nodes.values() if n.hop}
    assert set(got) == reachable
    assert any(small.nodes[names[i]].hop > 1 for i in got)
    for i, r in got.items():
        lla = ecef_to_lla(small.position(names[i]))
        assert abs(r.lat_deg - lla[0]) < 2e-3
        assert abs(r.height_m - lla[2]) < 30.0


def test_report_format_round_trip():
    r = PositionReport(7, 300, -12.3456789, 100.0000001, 23_456.0)
    assert decode_reports(r.pack() * 2)[1] == PositionReport(7, 300 & 0xFF, -12.3456789, 100.0000001, 23_456.0)
    with pytest.raises(ValueError, match="whole number"):
        decode_reports(b"\0" * 13)


def ring(mesh: BalloonMesh, name: str) -> dict[str, object]:
    lat, lon, _ = ecef_to_lla(mesh.position(name))
    return {f"R{i}": static_lla(lat + dy, lon + dx, 320.0) for i, (dx, dy) in enumerate([(-1.5, -0.9), (1.7, -0.6), (0.9, 1.4), (-1.1, 1.1), (0.2, -1.6), (0.1, 0.15)])}


def test_balloon_is_located_from_ground_iq_and_its_packet_decodes(small):
    """Six receivers 300 km apart; the air is ray traced in the scene and an exponential model corrects for it in the solver."""
    name = "B02"
    sites = ring(small, name)
    scene = small.downlink_scene([name, "B01"], sites, duration_s=0.6, channel_of=name, effects=(TroposphereEffect(standard_atmosphere(300.0)),))
    caps = {r: scene.capture(r) for r in sites}
    fix = locate_balloon(scene, caps, name)
    err = fix.position_ecef_m - small.position(name, 0.3)
    assert not fix.ambiguous
    assert np.linalg.norm(err) < 40.0
    assert err @ np.linalg.solve(fix.cov[:3, :3], err) < 16.3  # chi-square 3 dof, 0.1 %
    uncorrected = locate_balloon(scene, caps, name, surface_n_units=1e-6)
    assert np.linalg.norm(uncorrected.position_ecef_m - fix.position_ecef_m) > 20.0  # ignoring the air is a visible bias
    frames = decode_lora_frame(caps["R5"].iq[0], caps["R5"].rate_hz, sf=8, bw_hz=62_500.0)
    assert any(decode_reports(bytes(f["payload"]))[0].origin == 2 for f in frames if f.get("crc_ok") and len(f["payload"]) == 12)


def test_gnss_aloft_acquires_at_the_true_delay_and_doppler(small):
    scene = small.gnss_scene("B00", signals=("GPS_L1CA",), duration_s=0.012, max_satellites=4)
    cap, truth = scene.capture("B00"), scene.truth(np.array([0.0]))
    assert len(scene.transmitters) == 4
    for tx, link in truth.links.items():
        prn = int(scene.transmitters[tx[0]].waveform.name.split("/")[1])
        found = acquire_gnss(cap.iq[0], cap.rate_hz, "GPS_L1CA", prn, doppler_grid_hz=np.arange(-6000.0, 6001.0, 250.0), noncoherent=10)
        assert found["doppler_hz"] == pytest.approx(link.apparent_doppler_hz[0], abs=200.0)
        miss = (found["delay_s"] - link.apparent_delay_s[0] + 5e-4) % 1e-3 - 5e-4
        assert abs(miss) < 0.15e-6


def test_stated_covariance_matches_the_error_over_seeds():
    """Normalised squared errors of position and velocity follow chi-square with 3 degrees of freedom: new fleet, clocks and noise."""
    nees = []
    for seed in range(6):
        cfg = BalloonMeshConfig(num_balloons=3, region_m=(300_000.0, 200_000.0), ground_stations_enu_m=((0.0, 0.0),), lora=LoRaConfig(sf=8, bw_hz=62_500.0), seed=seed)
        fleet = BalloonMesh(EPOCH, cfg)
        scene = fleet.downlink_scene(["B01"], ring(fleet, "B01"), duration_s=0.6, start_s=0.0 if seed % 2 else 5.0, effects=(TroposphereEffect(standard_atmosphere(300.0)),))
        fix = locate_balloon(scene, {r: scene.capture(r) for r in scene.receivers}, "B01")
        p, v = (x[0] for x in fleet.balloons["B01"].state_ecef(np.array([scene.start_s + 0.3])))
        for part, err in ((slice(0, 3), fix.position_ecef_m - p), (slice(3, 6), fix.velocity_mps - v)):
            nees.append(err @ np.linalg.solve(fix.cov[part, part], err))
    for part in (nees[::2], nees[1::2]):
        assert 5.0 < sum(part) < 42.3  # 0.1 % limits of chi-square with 18 degrees of freedom


def test_l5_aloft_survives_pulses_after_blanking(small):
    """DME pulses 28 dB above the noise bury the correlation peak; blanking them brings back the clean one."""
    lat, lon, _ = ecef_to_lla(small.position("B00"))
    beacon = Transmitter("DME", static_lla(lat + 0.5, lon, 330.0), PulsePairSource(8e6, seed=1), 1176e6, 1000.0, Dipole())
    options = {"signals": ("GPS_L5", "GAL_E5A"), "duration_s": 0.013, "max_satellites": 1}
    clean, pulsed = small.gnss_scene("B00", **options), small.gnss_scene("B00", interferers=[beacon], **options)
    quiet, loud, truth = clean.capture("B00"), pulsed.capture("B00"), pulsed.truth(np.array([0.006]))
    strong = np.abs(loud.iq[0]) ** 2 > 12.0 * loud.noise_power_w
    blanked = np.where(strong, 0.0, loud.iq[0])
    assert 0.02 < np.mean(strong) < 0.10  # 2700 pairs of pulses per second, each some 10 us wide at the noise level
    for tx in clean.transmitters:
        signal, prn = tx.split("/")[0], int(clean.transmitters[tx].waveform.name.split("/")[1])
        link = truth.links[tx, "B00"]
        peaks = [acquire_gnss(iq, loud.rate_hz, signal, prn, doppler_grid_hz=link.apparent_doppler_hz, noncoherent=10) for iq in (quiet.iq[0], loud.iq[0], blanked)]
        db = [10.0 * np.log10(p["peak_to_mean"]) for p in peaks]
        assert db[1] < db[0] - 6.0
        assert db[2] == pytest.approx(db[0], abs=1.0)
        miss = (peaks[2]["delay_s"] - link.apparent_delay_s[0] + 5e-4) % 1e-3 - 5e-4
        assert abs(miss) < 10e-9


def test_l5_reflection_from_a_calm_sea_arrives_at_the_mirror_path_delay(small):
    """A nadir LHCP antenna hears the reflection; path length minimised numerically over a sphere of the local curvature."""
    sea = SurfaceScatter(RoughSurface.sea(3.0, 1176.45e6, height_rms_m=0.0), facets=8)
    down = Mounted(QuadrifilarHelix("LHCP"), pitch_deg=180.0)
    scene = small.gnss_scene("B00", signals=("GPS_L5",), duration_s=0.013, max_satellites=1, scatter_models=[sea], antenna=down)
    (tx,) = scene.transmitters
    (link,) = scene.truth(np.array([0.006])).links.values()
    direct = scene.transmitters[tx].trajectory.state_ecef(np.array([0.006]))[0][0]
    rx = small.position("B00", 0.006)
    up = enu_rotation(*ecef_to_lla(rx)[:2])[2]
    foot, radius = rx - ecef_to_lla(rx)[2] * up, 6_371_000.0
    side = direct - rx
    zenith_m = side @ up
    along = np.linalg.norm(side - zenith_m * up)
    height = (rx - foot) @ up
    mirror = lambda a: np.hypot(radius * np.sin(a), height + radius * (1 - np.cos(a))) + np.hypot(along - radius * np.sin(a), height + zenith_m + radius * (1 - np.cos(a)))
    excess = minimize_scalar(mirror, bounds=(0.0, 0.05), method="bounded", options={"xatol": 1e-10}).fun - np.linalg.norm(side)
    cap = scene.capture("B00")
    found = acquire_gnss(cap.iq[0], cap.rate_hz, "GPS_L5", int(scene.transmitters[tx].waveform.name.split("/")[1]), doppler_grid_hz=link.apparent_doppler_hz + np.arange(-100.0, 101.0, 50.0), noncoherent=10)
    late = (found["delay_s"] - link.apparent_delay_s[0]) % 1e-3
    assert excess / C_LIGHT_MPS > 50e-6
    assert late == pytest.approx(excess / C_LIGHT_MPS, abs=0.02e-6)
