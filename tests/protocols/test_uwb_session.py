
"""Bluetooth to UWB hand-off end to end: bursts through the path renderer and the world scene, ranges from received IQ."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from itertools import pairwise

import numpy as np
import pytest

from torchsig.protocols.bluetooth.le_link import channel_center_hz, parse_ad, parse_aux_pointer
from torchsig.protocols.bluetooth.le_phy import receive_le
from torchsig.protocols.uwb.phy import HrpConfig, emission_levels, modulate
from torchsig.protocols.uwb.ranging import SPEED_OF_LIGHT, pdoa_angle, ss_twr_drift_bias, tdoa_position
from torchsig.protocols.uwb.receiver import receive
from torchsig.protocols.uwb.session import BLE_CARRIER_HZ, RSTU_S, Device, UwbSessionParameters, build_handoff_session, twr_ranges
from torchsig.world.antennas import ArrayGeometry
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import ArrayWaveform, BurstWaveform, PathTrack, StaticTrajectory
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import enu_to_ecef
from torchsig.world.renderer import render_path
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

KEY = bytes.fromhex("4a5572bc90798c8e518d2449092f1b55")
UWB_RATE = 998.4e6


def _capture(session, event, receiver, *, snr_db, seed, rate=UWB_RATE, before=400, after=900):
    """Receiver IQ around one event: ``(iq, first sample index)`` in the receiver's own clock."""
    radio = session.radios[event.device, event.band]
    delay = session.delay_s(event.device, receiver, event.marker_time_s)
    centre = radio.carrier_hz if event.band == "uwb" else channel_center_hz(event.channel)
    lead = event.marker_index - max(s for s, _, _ in radio.bursts if s <= event.marker_index)
    reading = session.arrival_reading_s(event, receiver)
    start = round((reading - lead / radio.sample_rate_hz) * rate) - before
    count = round(event.air_time_s * rate) + before + after
    knots = event.marker_time_s + np.linspace(-2e-3, 2e-3, 5)
    track = PathTrack("los", "los", knots, np.full(5, delay), np.ones(5, dtype=complex))
    iq = render_path(
        BurstWaveform(radio.bursts, radio.sample_rate_hz),
        track,
        tx_carrier_hz=radio.carrier_hz,
        rx_center_hz=centre,
        rx_rate_hz=rate,
        start_index=start,
        num_samples=count,
        tx_clock=session.devices[event.device].clock,
        rx_clock=session.devices[receiver].clock,
    )[0]
    rng = np.random.default_rng(seed)
    sigma = 10 ** (-snr_db / 20) / np.sqrt(2)
    return iq + sigma * (rng.normal(size=count) + 1j * rng.normal(size=count)), start


def _measure(session, *, snr_db=5.0):
    """Receive every UWB frame that a ranging party needs; returns arrivals, carrier offsets and receptions."""
    arrivals, offsets, receptions = {}, {}, {}
    for k, event in enumerate(e for e in session.events if e.band == "uwb" and e.kind != "report"):
        for receiver in session.anchors if event.device == session.tag else (session.tag,):
            iq, start = _capture(session, event, receiver, snr_db=snr_db, seed=1000 + 10 * k + len(receiver))
            rx = receive(iq, session.parameters.frame_config(event.block, event.slot))
            assert rx.fcs_ok
            assert rx.psdu == event.payload
            assert rx.sts_ok
            arrivals[receiver, event] = (start + rx.toa_sample) / UWB_RATE
            offsets[receiver, event] = rx.clock_offset
            receptions[receiver, event] = rx
    return arrivals, offsets, receptions


@pytest.fixture(scope="module")
def ds_session():
    """A tag 20 ppm fast against two anchors 20 and 10 ppm slow, all with unknown clock offsets.

    Offsets stay in the millisecond range because the path renderer inverts the receiver clock with a single fixed-point
    step, which leaves a timing error of offset * ffo**2 (400 ps for 1 s at 20 ppm).
    """
    tag = Device("tag", (1.0, 2.0, 1.2), ClockModel(offset_s=3.7e-3, ffo=20e-6))
    anchors = [Device("a1", (0.0, 0.0, 2.5), ClockModel(offset_s=-2e-3, ffo=-20e-6)), Device("a2", (14.0, 9.0, 2.5), ClockModel(offset_s=5e-3, ffo=-10e-6))]
    parameters = UwbSessionParameters(session_id=77, phy=HrpConfig(channel=9, sts_config=1, sts_key=KEY), blocks=2)
    return build_handoff_session(tag, anchors, parameters, start_s=0.4, seed=4)


def test_ranges_from_iq_match_geometry_with_20_ppm_clocks(ds_session):
    arrivals, offsets, _ = _measure(ds_session)
    rows = twr_ranges(ds_session, arrivals, offsets)
    assert len(rows) == 4
    ffo = {n: d.clock.ffo for n, d in ds_session.devices.items()}
    for row in rows:
        assert row["ds_m"] == pytest.approx(row["truth_m"], abs=0.01)
        response = next(e for e in ds_session.events if (e.block, e.kind, e.device) == (row["block"], "response", row["anchor"]))
        reply = response.slot * 2400 * RSTU_S
        bias = ss_twr_drift_bias(reply, ffo["tag"], ffo[row["anchor"]]) * SPEED_OF_LIGHT
        assert bias > 8.0  # metres: 30-40 ppm over a 2-4 ms reply
        assert row["ss_m"] - row["truth_m"] == pytest.approx(bias, abs=0.05)
        assert row["ss_corrected_m"] == pytest.approx(row["truth_m"], abs=0.10)


class _Walker:
    """Straight walk at constant velocity from an east-north-up start point."""

    def __init__(self, start_enu, velocity_enu, origin):
        self.p, self.v = enu_to_ecef(np.array(start_enu), origin), enu_to_ecef(np.array(velocity_enu), origin, vector=True)

    def state_ecef(self, t_s):
        t = np.atleast_1d(np.asarray(t_s, dtype=float))
        return self.p + t[:, None] * self.v, np.tile(self.v, (t.size, 1))


def test_session_sources_inside_a_world_scene():
    """The scene adds what the direct rendering lacks: ECEF light time, link budget at legal power, noise, wandering clocks."""
    origin = (35.0, -100.0, 300.0)
    start, velocity = np.array([1.0, 2.0, 1.2]), np.array([1.0, 1.0, 0.0])
    fixed = {"a1": np.array([0.0, 0.0, 2.5]), "a2": np.array([14.0, 9.0, 2.5])}
    path = {n: StaticTrajectory(tuple(enu_to_ecef(p, origin))) for n, p in fixed.items()} | {"tag": _Walker(start, velocity, origin)}
    errors = {"tag": (3.7e-3, 20e-6), "a1": (-2e-3, -20e-6), "a2": (5e-3, -10e-6)}
    clock = {n: ClockModel(*v, white_fm_adev_1s=1e-10, random_walk_fm=1e-10, seed=i) for i, (n, v) in enumerate(errors.items())}
    tag, *anchors = (Device(n, path[n], clock[n]) for n in errors)
    session = build_handoff_session(tag, anchors, UwbSessionParameters(phy=HrpConfig(sts_config=1, sts_key=KEY)), start_s=0.05, seed=4)
    power = {"ble": 1e-3, "uwb": 1e-3 * 10 ** (emission_levels(session.radios["tag", "uwb"].bursts[0][1], UWB_RATE)["max_eirp_dbm"] / 10)}

    def capture(event, receiver, channel):
        transmitters = [
            Transmitter(f"{n}/{band}", path[n], BurstWaveform(r.bursts, r.sample_rate_hz), r.carrier_hz, power[band], clock=clock[n])
            for (n, band), r in session.radios.items()
            if n != receiver
        ]
        lead = 80e-6 if event.band == "uwb" else 20e-6  # the RMARKER follows a 73 us preamble
        begin = session.arrival_reading_s(event, receiver) - lead
        rx = Receiver(receiver, path[receiver], (channel,), clock=clock[receiver])
        scene = WorldScene(SimEpoch(datetime(2026, 6, 1, tzinfo=UTC)), transmitters, [rx], start_s=begin, duration_s=event.air_time_s + 40e-6, surface_height_m=300.0)
        return scene.capture(receiver)

    connect = next(e for e in session.events if e.kind == "CONNECT_IND")
    heard = receive_le(capture(connect, "tag", Channel(channel_center_hz(connect.channel), 8e6)).iq[0], 8e6, connect.channel)
    assert heard.crc_ok
    assert heard.pdu == connect.payload

    arrivals = {}
    for event in session.events:
        if event.band == "uwb" and event.kind != "report":
            for receiver in session.anchors if event.device == "tag" else ("tag",):
                got = capture(event, receiver, Channel(session.parameters.phy.center_hz, UWB_RATE))
                rx = receive(got.iq[0], session.parameters.frame_config(event.block, event.slot))
                assert rx.fcs_ok
                assert rx.sts_ok
                arrivals[receiver, event] = (got.start_index + rx.toa_sample) / UWB_RATE
    poll = next(e for e in session.events if e.kind == "poll")
    for row in twr_ranges(session, arrivals):
        distance = np.linalg.norm(start + velocity * poll.marker_time_s - fixed[row["anchor"]])
        assert row["truth_m"] == pytest.approx(distance, abs=1e-5)  # Earth rotation during 50 ns is micrometres
        assert row["ds_m"] == pytest.approx(distance, abs=0.02)  # the tag walks up to 11 mm during the exchange
        assert row["ss_m"] > distance + 8.0


@pytest.mark.parametrize("bearing_deg", [-50, 25])
def test_angle_of_arrival_from_a_scene_array(bearing_deg):
    """A north-facing two-element anchor: antenna 1 of ``ArrayGeometry.ula`` is on its left, so angles to the west are positive."""
    origin, spacing = (35.0, -100.0, 300.0), 0.018
    b = np.deg2rad(bearing_deg)
    place = {n: StaticTrajectory(tuple(enu_to_ecef(np.array(p), origin))) for n, p in {"tag": (5 * np.sin(b), 5 * np.cos(b), 2.0), "anchor": (0.0, 0.0, 2.0)}.items()}
    config = HrpConfig(sts_config=1, sts_key=KEY)
    source = ArrayWaveform(modulate(config, bytes(10)).iq, UWB_RATE, 1000)
    anchor = Receiver("anchor", place["anchor"], (Channel(config.center_hz, UWB_RATE),), array=ArrayGeometry.ula(2, spacing))
    scene = WorldScene(SimEpoch(datetime(2026, 6, 1, tzinfo=UTC)), [Transmitter("tag", place["tag"], source, config.center_hz, 1e-4)], [anchor], duration_s=250e-6, surface_height_m=300.0)
    rx = receive(scene.capture("anchor").iq, config)
    assert np.rad2deg(pdoa_angle(rx.first_path, spacing, config.center_hz)) == pytest.approx(-bearing_deg, abs=0.5)


def test_final_and_report_carry_the_double_sided_intervals(ds_session):
    """Reports received over the air let the tag compute the same range as the truth."""
    events = {(e.block, e.kind, e.device): e for e in ds_session.events if e.band == "uwb"}
    tick = 1 / (128 * 499.2e6)
    for k, anchor in enumerate(ds_session.anchors):
        final = events[0, "final", "tag"].payload[10:-2]
        report = events[0, "report", anchor].payload[10:-2]
        ra, da = (int.from_bytes(final[10 * k + 5 * i : 10 * k + 5 * i + 5], "little") * tick for i in range(2))
        db, rb = (int.from_bytes(report[5 * i : 5 * i + 5], "little") * tick for i in range(2))
        tof = (ra * rb - da * db) / (ra + rb + da + db)
        assert tof * SPEED_OF_LIGHT == pytest.approx(ds_session.delay_s("tag", anchor, 0) * SPEED_OF_LIGHT, abs=0.01)


def test_hand_off_parameters_recovered_from_ble_iq(ds_session):
    """The tag decodes CONNECT_IND and the ATT write from IQ and rebuilds the UWB session parameters."""
    ble = [e for e in ds_session.events if e.band == "ble"]
    assert [e.kind for e in ble[:7]] == ["ADV_IND"] * 6 + ["CONNECT_IND"]
    assert [e.channel for e in ble[:3]] == [37, 38, 39]
    received = b""
    for i, event in enumerate(ble):
        if event.device != "a1":
            continue
        iq, _ = _capture(ds_session, event, "tag", snr_db=20, seed=i, rate=8e6, before=100, after=100)
        rx = receive_le(iq, 8e6, event.channel, access_address=event.access_address, crc_init=event.crc_init)
        assert rx.crc_ok
        assert rx.pdu == event.payload
        assert rx.cfo_hz == pytest.approx(-40e-6 * channel_center_hz(event.channel), abs=12e3)
        if event.kind == "CONNECT_IND":
            assert int.from_bytes(rx.pdu[14:18], "little") == ble[-1].access_address
        elif rx.pdu[1]:
            received += rx.pdu[2:]
    length = int.from_bytes(received[:2], "little")
    assert UwbSessionParameters.decode(received[7 : 4 + length]) == ds_session.parameters


def test_ble_spacing_and_uwb_slots_hold_in_the_senders_clock(ds_session):
    """T_IFS is 150 us at the receiver's antenna; polls sit on the block grid of the tag's clock."""
    ble = [e for e in ds_session.events if e.band == "ble"]
    for a, b in pairwise(ble):
        if a.kind == b.kind == "LL_DATA" and a.device != b.device and a.channel == b.channel:
            gap = ds_session.devices[b.device].reading(b.marker_time_s) - ds_session.arrival_reading_s(a, b.device) - a.air_time_s
            assert gap == pytest.approx(150e-6, abs=20e-9)
    advert, request = ble[5], ble[6]
    assert request.kind == "CONNECT_IND"
    gap = ds_session.devices["a1"].reading(request.marker_time_s) - ds_session.arrival_reading_s(advert, "a1") - advert.air_time_s
    assert gap == pytest.approx(150e-6, abs=20e-9)
    # Acknowledgement: every PDU carries a new sequence number per direction and asks for the peer's next one.
    last_sn = {}
    peer = {"tag": "a1", "a1": "tag"}
    for event in (e for e in ble if e.kind == "LL_DATA"):
        nesn, sn = event.payload[0] >> 2 & 1, event.payload[0] >> 3 & 1
        assert sn == 1 - last_sn.get(event.device, 1)
        assert nesn == 1 - last_sn.get(peer[event.device], 1)
        last_sn[event.device] = sn
    polls = [e.marker_index / UWB_RATE for e in ds_session.events if e.kind == "poll"]
    assert np.diff(polls) == pytest.approx([0.1], abs=1.1e-9)
    ble_anchor = [e for e in ble if e.device == "a1"][-1]
    start = ds_session.arrival_reading_s(ble_anchor, "tag")
    assert polls[0] - start == pytest.approx(10e-3, abs=20e-9)


def test_extended_advertising_hands_off_without_connection():
    tag = Device("tag", (0, 0, 0), ClockModel(ffo=-15e-6))
    anchors = [Device("a1", (5, 0, 0)), Device("a2", (0, 7, 0))]
    parameters = UwbSessionParameters(phy=HrpConfig(sts_config=1, sts_key=KEY), method="ss-twr", start_offset_ms=5)
    session = build_handoff_session(tag, anchors, parameters, discovery="extended", seed=1)
    ble = [e for e in session.events if e.band == "ble"]
    assert [e.kind for e in ble] == ["ADV_EXT_IND"] * 3 + ["AUX_ADV_IND"]
    for primary in ble[:3]:
        pointer = parse_aux_pointer(primary.payload[6:9])
        assert pointer.channel == ble[3].channel
        assert 0 <= ble[3].marker_time_s - primary.marker_time_s - pointer.offset_s < 30.1e-6
    iq, _ = _capture(session, ble[3], "a1", snr_db=20, seed=0, rate=8e6, before=100, after=100)
    rx = receive_le(iq, 8e6, ble[3].channel)
    assert rx.crc_ok
    header = 3 + (rx.pdu[2] & 0x3F)
    (ad_type, value), = parse_ad(rx.pdu[header:])
    assert ad_type == 0xFF
    assert UwbSessionParameters.decode(value[2:]) == parameters
    assert [e.kind for e in session.events if e.band == "uwb"] == ["poll", "response", "response"]


def test_ul_and_dl_tdoa_positions_from_iq():
    """Synchronised anchors locate a blinking tag; a tag locates itself from anchor messages despite a 20 ppm clock."""
    points = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (0.0, 12.0)]
    truth = np.array([6.0, 4.5])
    anchors = [Device(f"a{i}", (*p, 0.0)) for i, p in enumerate(points)]
    phy = HrpConfig(sts_config=1, sts_key=KEY)
    tag = Device("tag", (*truth, 0.0), ClockModel(offset_s=0.02, ffo=20e-6))
    up = build_handoff_session(tag, anchors, UwbSessionParameters(phy=phy, method="ul-tdoa"), discovery="extended", seed=2)
    arrivals, _, _ = _measure(up)
    toa = np.array([next(v for (r, _), v in arrivals.items() if r == a) for a in up.anchors])
    x, _ = tdoa_position(np.array(points), toa - toa.min(), np.array([10.0, 6.0]))
    np.testing.assert_allclose(x, truth, atol=0.03)
    down = build_handoff_session(tag, anchors, UwbSessionParameters(phy=phy, method="dl-tdoa"), discovery="extended", seed=3)
    arrivals, offsets, _ = _measure(down)
    keys = sorted(arrivals, key=lambda k: k[1].slot)
    sent = np.array([k[1].marker_index / UWB_RATE for k in keys])
    seen = np.array([arrivals[k] for k in keys])
    # The tag scales elapsed time by its own clock rate, measured from the carriers.
    local = (seen - seen[0]) * (1 + np.mean([offsets[k] for k in keys]))
    x, _ = tdoa_position(np.array(points), local - (sent - sent[0]), np.array([10.0, 6.0]))
    np.testing.assert_allclose(x, truth, atol=0.15)


def test_moving_tag_and_determinism():
    tag = Device("tag", lambda t: (1.0 + 2.0 * t, 0.0, 0.0))
    kwargs = {"discovery": "extended", "seed": 9}
    parameters = UwbSessionParameters(blocks=2, method="ss-twr")
    a, b = (build_handoff_session(tag, [Device("a", (0, 0, 0))], parameters, **kwargs) for _ in range(2))
    assert a.events == b.events
    for key, radio in a.radios.items():
        for (i, x, _), (j, y, _) in zip(radio.bursts, b.radios[key].bursts, strict=True):
            assert i == j
            np.testing.assert_array_equal(x, y)
    polls = [e for e in a.events if e.kind == "poll"]
    travelled = (a.delay_s("tag", "a", polls[1].marker_time_s) - a.delay_s("tag", "a", polls[0].marker_time_s)) * SPEED_OF_LIGHT
    assert travelled == pytest.approx(0.2, abs=1e-6)
    seeds = [parameters.frame_config(e.block, e.slot).sts_v for e in a.events if e.band == "uwb"]
    assert len(set(seeds)) == len(seeds)


@pytest.mark.parametrize(
    "phy",
    [
        HrpConfig(channel=5, code_index=4, sfd="long", psr=1024, data_rate_mbps=0.11, delta_l=64),
        HrpConfig(sfd=0, data_rate_mbps=27.24, phr_rate_mbps=6.81, ranging=False),
        HrpConfig(code_index=27, psr=24, sfd=3, mean_prf_mhz=249.6, constraint_length=7, sts_config=2, sts_segments=3, sts_segment_length=256, sts_key=KEY, sts_gap_index=2, sts_extra_gap=127),
    ],
)
def test_out_of_band_parameters_keep_every_phy_field(phy):
    sent = UwbSessionParameters(0xDEADBEEF, phy, "dl-tdoa", 4800, 200, 3, 40)
    assert UwbSessionParameters.decode(sent.encode()) == sent


def test_hprf_session_ranges_after_parameter_decoding():
    """The receiver is configured only from the decoded out-of-band block."""
    phy = HrpConfig(code_index=25, psr=32, sfd=3, mean_prf_mhz=249.6, constraint_length=7, sts_config=1, sts_key=KEY)
    tag, anchor = Device("tag", (0, 0, 0), ClockModel(ffo=20e-6)), Device("a", (3, 4, 0), ClockModel(ffo=-20e-6))
    session = build_handoff_session(tag, [anchor], UwbSessionParameters(phy=phy), discovery="extended", seed=6)
    aux = next(e for e in session.events if e.kind == "AUX_ADV_IND")
    (_, value), = parse_ad(aux.payload[3 + (aux.payload[2] & 0x3F) :])
    arrivals, _, _ = _measure(replace(session, parameters=UwbSessionParameters.decode(value[2:])))
    assert twr_ranges(session, arrivals)[0]["ds_m"] == pytest.approx(5.0, abs=0.01)


def test_schedules_that_would_overlap_are_rejected():
    tag, anchor = Device("tag", (0, 0, 0)), Device("a", (1, 0, 0))
    long = HrpConfig(psr=4096)  # 4.2 ms of preamble
    with pytest.raises(ValueError, match="does not fit a 2.00 ms slot"):
        build_handoff_session(tag, [anchor], UwbSessionParameters(phy=long))
    with pytest.raises(ValueError, match="start_offset_ms"):
        build_handoff_session(tag, [anchor], UwbSessionParameters(phy=long, slot_rstu=6000, start_offset_ms=2), discovery="extended")
    session = build_handoff_session(tag, [anchor], UwbSessionParameters(phy=long, slot_rstu=6000))
    frames = sorted((i, i + iq.size) for (_, band), r in session.radios.items() if band == "uwb" for i, iq, _ in r.bursts)
    assert all(a[1] <= b[0] for a, b in pairwise(frames))


def test_invalid_arguments():
    tag, anchor = Device("tag", (0, 0, 0)), Device("a", (1, 0, 0))
    with pytest.raises(ValueError, match="do not fit"):
        build_handoff_session(tag, [anchor], UwbSessionParameters(block_ms=5))
    with pytest.raises(ValueError, match="unique"):
        build_handoff_session(tag, [tag])
    with pytest.raises(ValueError, match="discovery"):
        build_handoff_session(tag, [anchor], discovery="nfc")
    with pytest.raises(ValueError, match="method"):
        UwbSessionParameters(method="tof")
    with pytest.raises(ValueError, match="16-bit"):
        UwbSessionParameters(blocks=1 << 16)
    with pytest.raises(ValueError, match="advertising_events"):
        build_handoff_session(tag, [anchor], advertising_events=0)
    with pytest.raises(ValueError, match="80 MHz"):
        build_handoff_session(tag, [anchor], ble_rate_hz=8e6)
    assert abs(channel_center_hz(39) - BLE_CARRIER_HZ) < 48e6
