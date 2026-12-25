"""Orbcomm and CubeSat downlinks against published packets, standard examples, code properties and full link recovery."""

from __future__ import annotations

import math

import numpy as np
import pytest

from torchsig.protocols.satellite import cubesat, orbcomm
from torchsig.world.contracts import PathTrack, StaticTrajectory, WaveformSource
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import lla_to_ecef
from torchsig.world.orbits.constellations import orbcomm as orbcomm_satellites
from torchsig.world.orbits.constellations import visible_satellites
from torchsig.world.orbits.lighttime import light_time
from torchsig.world.renderer import render_path


def impair(iq: np.ndarray, fs: float, cfo_hz: float, noise_power: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = np.arange(iq.size)
    return iq * np.exp(2j * np.pi * cfo_hz / fs * n) + math.sqrt(noise_power / 2.0) * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))


# --- Orbcomm -----------------------------------------------------------------------------------------------------------------
def test_received_ephemeris_packet_describes_a_circular_low_orbit() -> None:
    """A packet printed in public receiver logs: its check passes and the decoded state obeys two-body mechanics."""
    eph = orbcomm.OrbcommEphemeris.from_bytes(bytes.fromhex("1F2C98E3D5043B9BC34CDDF04C3CE66F98D5A307FB07E1D8"))
    assert (eph.satellite_id, eph.gps_week, eph.tow_s) == (0x2C, 2043, 500_693)
    r = np.array(eph.position_ecef_m)
    v = np.array(eph.velocity_ecef_mps) + np.cross([0.0, 0.0, 7.2921151467e-5], r)  # inertial
    radius = np.linalg.norm(r)
    assert 7.06e6 < radius < 7.11e6  # 700 km class
    assert np.linalg.norm(v) == pytest.approx(math.sqrt(3.986004418e14 / radius), rel=2e-3)
    assert abs(r @ v) / radius / np.linalg.norm(v) < 2e-3
    inclination = np.degrees(np.arccos(np.cross(r, v)[2] / np.linalg.norm(np.cross(r, v))))
    assert 44.0 < inclination < 48.0  # the 45 and 47 degree planes


def test_checks_of_printed_packets() -> None:
    assert orbcomm.orbcomm_check(bytes.fromhex("0B011C2AEDEEEE409B02A761"))
    assert not orbcomm.orbcomm_check(bytes.fromhex("AF0C3958A56A1A7A9BE0ED2B"))  # marked as failed in its source
    sealed = orbcomm.orbcomm_seal(bytes.fromhex("0B011C2AEDEEEE409B02"))
    assert sealed.hex().upper() == "0B011C2AEDEEEE409B02A761"
    for i in range(12):
        bad = bytearray(sealed)
        bad[i] ^= 0x10
        assert not orbcomm.orbcomm_check(bytes(bad))


def test_sync_header_on_the_air() -> None:
    """Octets go out least significant bit first, giving the 24-bit pattern A6159F used by open receivers."""
    packet = orbcomm.orbcomm_sync_packet(44, 137.8e6, 3)
    assert np.packbits(np.unpackbits(np.frombuffer(packet[:3], np.uint8), bitorder="little")).tobytes().hex() == "a6159f"


def test_orbcomm_link_from_orbit() -> None:
    """A rendered pass segment: every packet survives, the ephemeris is the flown orbit, Doppler is that of the geometry."""
    epoch = SimEpoch.from_gps_week(2400, 100_000)
    rx = StaticTrajectory(tuple(lla_to_ecef(np.array([35.0, -100.0, 300.0]))))
    sat = visible_satellites(orbcomm_satellites(epoch), rx, 0.0, 5.0).satellites[0]
    eph = orbcomm.orbcomm_ephemerides(44, sat.trajectory, epoch, 3)
    text = b"HELLO ORBCOMM WORLD, 0123456789 " * 3
    extra = [orbcomm.orbcomm_channel_packet(orbcomm.ORBCOMM_CHANNELS_HZ[:5]), *orbcomm.orbcomm_message_packets(text)]
    fc, fs = 137.8e6, 25e3
    src = orbcomm.orbcomm_source(orbcomm.orbcomm_frames(eph, channel_hz=fc, packets=extra), sample_rate_hz=fs)
    assert isinstance(src, WaveformSource)
    t = np.linspace(-0.5, 4.5, 60)
    link = light_time(sat.trajectory, rx, t)
    y = render_path(src, PathTrack("los", "orb", t, link.delay_s, np.ones(t.size, complex)), tx_carrier_hz=fc, rx_center_hz=fc, rx_rate_hz=fs, start_index=1000, num_samples=95_000)[0]
    got = orbcomm.receive_orbcomm(impair(y, fs, 0.0, 0.4), fs)
    assert got.failed <= 1  # a slot cut by the end of the capture
    assert len(got.packets) > 170
    assert got.channels_hz[:5] == list(orbcomm.ORBCOMM_CHANNELS_HZ[:5])
    assert text in got.messages
    assert {(s, f) for s, f, _ in got.sync} == {(44, fc)}
    for e in got.ephemerides:
        flown, velocity = sat.trajectory.state_ecef(np.array([float(e.gps_week * 604_800 + e.tow_s - epoch.gps_seconds)]))
        assert np.abs(np.array(e.position_ecef_m) - flown[0]).max() <= 8.0
        assert np.abs(np.array(e.velocity_ecef_mps) - velocity[0]).max() <= 0.008


@pytest.mark.parametrize("cfo_hz", [-3300.0, -1210.0, 2400.0])
def test_orbcomm_offset_drift_and_chunks(cfo_hz: float) -> None:
    eph = orbcomm.OrbcommEphemeris(9, 2400, 10, (7e6, 1e6, -5e5), (100.0, -7000.0, 50.0))
    src = orbcomm.orbcomm_source(orbcomm.orbcomm_frames([eph], channel_hz=137.25e6), sample_rate_hz=25e3)
    iq = src.read(-5000, 60_000)
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, abs=0.02)
    assert np.array_equal(np.concatenate([src.read(-5000, 777), src.read(-4223, 3000)]), iq[:3777])
    got = orbcomm.receive_orbcomm(impair(iq, 25e3, cfo_hz, 0.36), 25e3 * (1 + 2e-5))
    assert len(got.packets) > 100
    assert got.failed <= 1


# --- AX.25 -------------------------------------------------------------------------------------------------------------------
def test_ax25_reference_values() -> None:
    assert cubesat.crc16_x25(b"123456789") == 0x906E  # catalogue check value of CRC-16/X-25
    frame = cubesat.AX25Frame("K8MMO", "WB4JFI", b"", 0x3E, 0xF0)  # the example addresses of the AX.25 specification
    assert frame.to_bytes().hex() == "96709a9a9e40e0ae8468948c92613ef0"
    assert cubesat.AX25Frame.from_bytes(frame.to_bytes()) == frame


def test_hdlc_is_transparent() -> None:
    rng = np.random.default_rng(0)
    frames = [bytes([255] * 40), bytes([0x7E] * 20), rng.bytes(100), b"\0" * 17]
    bits = cubesat.hdlc_encode(frames)
    inside = "".join(map(str, bits)).split("01111110")
    assert not any("111111" in part for part in inside)
    assert cubesat.hdlc_decode(bits) == frames
    assert cubesat.hdlc_decode(np.concatenate([rng.integers(0, 2, 300, dtype=np.uint8), bits]))[-4:] == frames


def test_g3ruh_scrambler_polynomial() -> None:
    """1 + x^12 + x^17: a single channel error becomes errors 0, 12 and 17 bits later; the scrambler obeys the recursion."""
    bits = np.random.default_rng(1).integers(0, 2, 400, dtype=np.uint8)
    y = cubesat.g3ruh_scramble(bits)
    assert np.array_equal(y[17:], bits[17:] ^ y[5:-12] ^ y[:-17])
    hit = y.copy()
    hit[100] ^= 1
    assert np.flatnonzero(cubesat.g3ruh_descramble(hit)[17:] != bits[17:]).tolist() == [83, 95, 100]


def test_golay_code_has_the_published_weights_and_corrects_three_errors() -> None:
    words = np.array([cubesat.golay24_encode(d) for d in range(4096)], dtype=np.uint32)
    weights, counts = np.unique(np.bitwise_count(words), return_counts=True)
    assert dict(zip(weights.tolist(), counts.tolist(), strict=True)) == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}
    rng = np.random.default_rng(2)
    for d in rng.integers(0, 4096, 50):
        flips = rng.permutation(24)
        assert cubesat.golay24_decode(int(words[d]) ^ sum(1 << int(b) for b in flips[:3])) == d
        assert cubesat.golay24_decode(int(words[d]) ^ sum(1 << int(b) for b in flips[:4])) is None


def test_gmsk_occupied_bandwidth() -> None:
    """99 % power bandwidth of GMSK with BT = 0.5 is 1.04 bit rates (Murota and Hirade 1981)."""
    fs = 96e3
    src = cubesat.gfsk_source(np.random.default_rng(3).integers(0, 2, 20_000), sample_rate_hz=fs)
    assert isinstance(src, WaveformSource)
    iq = src.read(0, int(2.0 * fs))
    assert np.allclose(np.abs(iq), 1.0, atol=1e-6)
    psd = np.mean(np.abs(np.fft.fft(iq.reshape(-1, 1000) * np.hanning(1000))) ** 2, axis=0)
    f = np.abs(np.fft.fftfreq(1000, 1.0 / fs))
    order = np.argsort(f)
    inside = np.interp(0.99, np.cumsum(psd[order]) / psd.sum(), f[order])
    assert 2.0 * inside / 9600.0 == pytest.approx(1.04, abs=0.05)


@pytest.mark.parametrize("cfo_hz", [-10e3, 0.0, 7e3])
def test_cubesat_links(cfo_hz: float) -> None:
    """Every framing survives +/-10 kHz of Doppler, 30 ppm of clock error and noise 18 dB below the carrier in 58 kHz."""
    rng = np.random.default_rng(4)
    frames = [cubesat.AX25Frame("CQ", "TSCUBE-1", rng.bytes(120)), cubesat.AX25Frame("CQ", "TSCUBE-1", bytes([255] * 60))]
    fs, noise = 58_349.0, 10**-1.8
    src = cubesat.gfsk_source(cubesat.ax25_bits(frames, g3ruh=True), sample_rate_hz=fs, period_s=0.5)
    iq = src.read(-3000, int(1.2 * fs))
    assert np.array_equal(src.read(700, 99), iq[3700:3799])
    got = cubesat.ax25_decode(cubesat.receive_gfsk(impair(iq, fs, cfo_hz, noise), fs * (1 + 3e-5)), g3ruh=True)
    assert got == [frames[i % 2].to_bytes() for i in range(len(got))]
    assert len(got) >= 4
    for mode in ("ASM", "RS"):
        payload = rng.bytes(150)
        src = cubesat.gfsk_source(cubesat.ax100_encode(payload, mode=mode), sample_rate_hz=fs, bit_rate_hz=4800.0, deviation_hz=1200.0, period_s=0.6)
        soft = cubesat.receive_gfsk(impair(src.read(-3000, int(1.3 * fs)), fs, cfo_hz, noise), fs, bit_rate_hz=4800.0, deviation_hz=1200.0)
        assert cubesat.ax100_decode(soft, mode=mode) == [payload, payload]
    src = cubesat.afsk_source(cubesat.ax25_bits(frames[:1], g3ruh=False), sample_rate_hz=fs)
    iq = src.read(-3000, int((src.duration_s + 0.1) * fs))
    soft = cubesat.receive_afsk(impair(iq, fs, cfo_hz, noise), fs * (1 + 3e-5))
    assert cubesat.ax25_decode(soft, g3ruh=False) == [frames[0].to_bytes()]


@pytest.mark.parametrize(("mode", "size"), [("ASM", 223), ("RS", 222)])
def test_longest_ax100_frame(mode: str, size: int) -> None:
    payload = bytes(range(size))
    assert cubesat.ax100_decode(2.0 * cubesat.ax100_encode(payload, mode=mode) - 1.0, mode=mode) == [payload]


def test_invalid_input_is_rejected() -> None:
    eph = orbcomm.OrbcommEphemeris(1, 2400, 10, (9e6, 0.0, 0.0), (0.0, 0.0, 0.0))
    for call in (
        eph.to_bytes,
        lambda: orbcomm.OrbcommEphemeris.from_bytes(bytes(24)[1:]),
        lambda: orbcomm.orbcomm_sync_packet(1, 138.2e6, 0),
        lambda: orbcomm.orbcomm_message_packets(b""),
        lambda: orbcomm.orbcomm_frames([], channel_hz=137.25e6),
        lambda: cubesat.AX25Frame("TOOLONGCALL", "CQ", b"").to_bytes(),
        lambda: cubesat.ax100_encode(bytes(224)),
        lambda: cubesat.ax100_encode(bytes(223), mode="RS"),
        lambda: cubesat.ax100_encode(b"x", mode="CSP"),
        lambda: cubesat.golay24_encode(4096),
        lambda: cubesat.gfsk_source(np.ones(8), sample_rate_hz=9600.0),
        lambda: cubesat.afsk_source(np.ones(8), sample_rate_hz=9600.0),
        lambda: cubesat.gfsk_source(np.ones(8), sample_rate_hz=48e3, period_s=1e-6),
    ):
        with pytest.raises(ValueError):
            call()
