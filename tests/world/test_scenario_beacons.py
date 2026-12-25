"""Bluetooth to UWB hand-off in a room: reflections against independent geometry, ranges and tracks from IQ."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest
from scipy.optimize import minimize

from torchsig.geo.channels.materials import ITU_MATERIALS
from torchsig.protocols.uwb.channel import body_blockage
from torchsig.protocols.uwb.phy import HrpConfig
from torchsig.protocols.uwb.session import UwbSessionParameters
from torchsig.world.antennas import Isotropic
from torchsig.world.contracts import C_LIGHT_MPS, ArrayWaveform
from torchsig.world.epoch import SimEpoch
from torchsig.world.scenarios import BeaconRoom, RoomReflections, Walk
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene

EPOCH = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
ORIGIN = (35.0, -100.0, 300.0)
SIZE = (12.0, 8.0, 3.0)
FC = 6.4896e9
A, B = np.array([3.0, 2.0, 1.2]), np.array([9.0, 6.5, 2.6])


def tracks(a, b, *, pol=("V", "V"), people=(), eps=5.24 - 0.35j):
    tx = Transmitter("t", Walk((tuple(a),), 1.0, ORIGIN), ArrayWaveform(np.ones(8, dtype=np.complex64), 1e6), FC, 1.0, Isotropic(pol[0]))
    rx = Receiver("r", Walk((tuple(b),), 1.0, ORIGIN), (Channel(FC, 1e6),), Isotropic(pol[1]))
    scene = WorldScene(EPOCH, [tx], [rx], duration_s=1e-3, surface_height_m=200.0)
    got = RoomReflections(SIZE, ORIGIN, eps, tuple(people))(scene, tx, rx, np.array([0.0, 1e-3, 2e-3, 3e-3]), FC)
    los = scene.tracks("t", "r")[0].gain[0]
    return {t.path_id: replace(t, gain=t.gain * np.sign(los.real)) for t in got}  # phase relative to the direct path


def test_reflected_paths_are_the_shortest_via_each_wall():
    got = tracks(A, B)
    assert len(got) == 6
    for axis in range(3):
        for k, wall in enumerate((0.0, SIZE[axis])):

            def via(q, axis=axis, wall=wall):
                p = np.insert(q, axis, wall)
                return np.linalg.norm(p - A) + np.linalg.norm(p - B)

            shortest = minimize(via, np.delete(0.5 * (A + B), axis), tol=1e-14).fun
            assert got[f"wall{axis}{k}"].delay_s[0] * C_LIGHT_MPS == pytest.approx(shortest, abs=1e-6)


def test_reflection_coefficients_and_reciprocity():
    low_a, low_b = np.array([3.0, 4.0, 1.0]), np.array([9.0, 4.0, 1.0])
    grazing = np.arctan2(2.0, 6.0)
    eps = 5.24 - 0.35j
    root = np.sqrt(eps - np.cos(grazing) ** 2)
    r = np.hypot(6.0, 2.0)
    free = C_LIGHT_MPS / FC / (4 * np.pi * r)
    rv = (eps * np.sin(grazing) - root) / (eps * np.sin(grazing) + root)
    rh = (np.sin(grazing) - root) / (np.sin(grazing) + root)
    np.testing.assert_allclose(tracks(low_a, low_b)["wall20"].gain, free * rv, rtol=1e-4)
    np.testing.assert_allclose(tracks(low_a, low_b, pol=("H", "H"))["wall20"].gain, free * rh, rtol=1e-4)
    # a vertical wall sees vertical polarisation as its transverse-electric case
    s = np.sin(np.arctan2(8.0, 6.0))
    side = np.sqrt(eps - 1.0 + s * s)
    np.testing.assert_allclose(tracks(low_a, low_b)["wall10"].gain, C_LIGHT_MPS / FC / (4 * np.pi * 10.0) * (s - side) / (s + side), rtol=1e-4)
    there, back = tracks(A, B, pol=("V", "H")), tracks(B, A, pol=("H", "V"))
    for name, t in there.items():
        np.testing.assert_allclose(t.gain, back[name].gain, rtol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 0.15, 0.6])
def test_person_changes_the_direct_path_to_the_diffracted_field(offset):
    mid = 0.5 * (A + B)[:2] + offset * np.array([-0.6, 0.8])
    got = tracks(A, B, people=[Walk(((*mid, 0.0),), 1.0, ORIGIN)])
    r = np.linalg.norm(A - B)
    free = C_LIGHT_MPS / FC / (4 * np.pi * r)
    parts = [t for n, t in got.items() if n.startswith("person")]
    dtheta = [2 * np.pi * FC * (t.delay_s[0] - r / C_LIGHT_MPS) for t in parts]
    total = 1.0 + sum(t.gain[0] / free * np.exp(-1j * d) for t, d in zip(parts, dtheta, strict=True))
    want = body_blockage(A[:2], B[:2], mid, FC)
    assert abs(total) == pytest.approx(abs(np.sum(want.gain * np.exp(-2j * np.pi * FC * want.delay_s))), rel=0.05)
    assert (abs(total) < 0.5) == (offset < 0.2)  # shadow half-width 0.2 m; both edge waves add in the middle


def test_device_hearing_its_own_echoes_ignores_people():
    """With both ends at one point there is no direct path to block, only wall echoes at normal incidence."""
    here = Walk((tuple(A),), 1.0, ORIGIN)
    tx = Transmitter("t", here, ArrayWaveform(np.ones(8, dtype=np.complex64), 1e6), FC, 1.0, Isotropic("V"))
    rx = Receiver("r", here, (Channel(FC, 1e6),), Isotropic("V"))
    model = RoomReflections(SIZE, ORIGIN, people=(Walk(((4.0, 3.0, 0.0),), 1.0, ORIGIN),))
    got = {t.path_id: t for t in WorldScene(EPOCH, [tx], [rx], duration_s=1e-3, surface_height_m=200.0, scatter_models=[model]).tracks("t", "r")}
    assert set(got) == {f"wall{a}{k}" for a in range(3) for k in range(2)}
    assert got["wall01"].delay_s[0] * C_LIGHT_MPS == pytest.approx(2 * (SIZE[0] - A[0]), abs=1e-6)
    assert all(np.isfinite(t.gain).all() for t in got.values())


def test_default_walls_are_concrete_at_the_uwb_carrier():
    spec = ITU_MATERIALS["concrete"]  # P.2040: eps' = a f^b, sigma = c f^d, eps'' = 17.98 sigma / f with f in GHz
    f = FC / 1e9
    eps = RoomReflections(SIZE, ORIGIN).permittivity
    assert eps.real == pytest.approx(spec.a * f**spec.b, abs=0.01)
    assert -eps.imag == pytest.approx(17.98 * spec.c * f**spec.d / f, abs=0.01)


def room(**kwargs) -> BeaconRoom:
    anchors = {"A1": (1.0, 1.0, 2.2), "A2": (11.0, 1.2, 2.2), "A3": (10.8, 7.0, 2.2), "A4": (1.2, 6.8, 2.2)}
    parameters = UwbSessionParameters(phy=HrpConfig(sts_config=1, sts_key=bytes(range(16))), blocks=1)
    return BeaconRoom(EPOCH, anchors, Walk(((4.0, 3.0, 1.2), (8.0, 5.0, 1.2)), 1.4, ORIGIN), parameters=parameters, **kwargs)


def test_tag_is_found_over_bluetooth_and_located_over_uwb_in_a_reflecting_room():
    r = room()
    assert r.discover("A3") == r.parameters
    (fix,) = r.track()
    assert set(fix.ranges_m) == set(r.anchors_m)
    assert fix.error_m < 0.12
    assert abs(r.clocks["tag"].ffo - r.clocks["A1"].ffo) > 1e-6  # crystals do differ


def test_free_space_ranges_are_millimetres():
    r = room(reflections=False)
    for row in r.range_blocks():
        assert row["ds_m"] == pytest.approx(row["truth_m"], abs=0.02)
