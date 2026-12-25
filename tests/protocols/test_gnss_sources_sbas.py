"""SBAS messages: real broadcast frames, bit positions read independently, grid points and refusals.

The real frames are the examples printed in the proposal for the exchange format of geostationary SBAS data (2002-01-29).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from torchsig.protocols.gnss import sbas
from torchsig.protocols.gnss.nav_messages import crc24q
from torchsig.world.orbits.broadcast_ephemeris import KeplerEphemeris, SbasEphemeris

T0 = 2400 * 604_800 + 100_000
GEO = SbasEphemeris(131, T0 + 160, (-19_000e3 + 0.24, -37_600e3, 10e3), (1.0, -0.5, 0.004), (0.0125e-3, -0.025e-3, 0.0625e-3), 2.0**-24, -(2.0**-39))
GEO_L5 = KeplerEphemeris("G", 131, T0 + 160, T0 + 160, 6493.41, 1e-4, 1e-3, 2.0, -1.0, 0.5, idot_rad_s=2e-10, cuc_rad=1e-6, cus_rad=-2e-6, af0_s=1e-7, af1_ss=1e-12, iod=2)

REAL = {
    "120 mask": "9A 07 FF BB 7F F8 00 00 00 00 00 00 00 00 00 00 04 00 00 00 00 00 00 00 00 00 00 00 3C 94 43 C0",
    "120 fast 1-13": "53 08 00 50 00 00 00 01 80 00 00 00 00 00 00 00 00 00 03 FF 40 01 7B 97 BA FB BB 97 8B FB 54 40",
    "120 fast 14-26": "C6 0C 00 00 00 00 03 FB 40 00 00 00 00 03 00 00 00 00 38 00 00 03 BB 97 BB A7 B9 FB 83 06 37 40",
    "122 fast 1-13": "53 09 40 00 00 3F B4 00 00 00 00 00 00 00 00 00 00 00 1C 00 00 13 B9 BB BB BB B9 39 D0 58 1D 40",
    "122 fast 14-26": "C6 0D 40 00 00 00 03 FE 00 00 00 00 00 00 00 00 00 00 00 00 80 03 BB AB BB BB BB 93 95 93 73 00",
    "122 ionosphere": "9A 69 44 0C 80 65 03 18 1C C0 C4 04 20 19 81 50 1B 61 19 03 28 19 00 E6 07 40 29 80 06 14 B4 C0",
}  # fmt: skip


def unhex(text: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(text), dtype=np.uint8))[:250]


def number(bits: np.ndarray, start: int, width: int, signed: bool = False) -> int:
    value = int("".join(map(str, bits[start : start + width])), 2)
    return value - (1 << width) if signed and bits[start] else value


def messages(source: sbas.SBASL1Message | sbas.SBASL5Message, kind_at: int, seconds: int = 60) -> dict[int, np.ndarray]:
    """One message of every type found in ``seconds``, by type number."""
    return {number(b, kind_at, 6): b for b in (source.message_bits(T0 + i) for i in range(seconds))}


def decode(bits: np.ndarray) -> dict:
    """Fields of one message sent twice, so that the tail of the convolutional code is known."""
    frames = sbas.decode_sbas_l1(1.0 - 2.0 * sbas.conv_encode(np.concatenate([bits, bits, np.zeros(8, dtype=np.uint8)]), invert_g2=False))
    assert frames[0].kind == f"SBAS-{number(bits, 8, 6)}"
    return frames[0].fields


# --- real messages -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", REAL)
def test_real_messages_pass_the_checksum(key: str) -> None:
    bits = unhex(REAL[key])
    assert np.array_equal(crc24q(bits[:226]), bits[226:])
    bits[100] ^= 1
    assert not np.array_equal(crc24q(bits[:226]), bits[226:])


def test_real_mask_and_fast_corrections() -> None:
    mask = decode(unhex(REAL["120 mask"]))
    # GPS satellites in service early in 2002 (12, 16 and 19 were not) and the geostationary satellite itself.
    assert mask == {"slots": [*range(1, 12), 13, 14, 15, 17, 18, *range(20, 32), 120], "iodp": 0}
    for key in ("120 fast 1-13", "120 fast 14-26", "122 fast 1-13", "122 fast 14-26"):
        f = decode(unhex(REAL[key]))
        # A satellite that is "not monitored" (14) carries no correction, so misplaced fields would show here.
        assert all(prc == 0.0 for prc, udrei in zip(f["prc_m"], f["udrei"]) if udrei == 14)
        assert 0.0 < max(map(abs, f["prc_m"])) < 10.0
    assert decode(unhex(REAL["120 fast 1-13"]))["prc_m"] == [2.5, 0, 0, 0.75, 0, 0, 0, 0, 0, 0, 0, -0.375, 0]


def test_real_ionospheric_delays() -> None:
    """Vertical delays near the 2002 solar maximum: metres to about 15 m, all quite certain or marked unusable (63.875 m)."""
    f = decode(unhex(REAL["122 ionosphere"]))
    delays = np.array(f["delay_m"])
    usable = delays < 63.0
    assert usable.sum() > 5
    assert (delays[usable] >= 0.0).all()
    assert (delays[usable] < 20.0).all()


# --- our messages, read at the bit positions other receivers use --------------------------------------------------------------
CORRECTIONS = sbas.SBASCorrections(
    fast_m={p: 0.125 * p - 2.0 for p in (*range(1, 19), 40, 120)},
    long_term={3: (77, 1.125, -2.0, 3.0, 2.0**-28), 9: (1, 0.0, 0.0, 1.0, 0.0), 12: (5, -1.0, 1.0, 1.0, -(2.0**-30))},
    iono_m={(lat, lon): 3.0 + 0.125 * lat for lat in range(20, 55, 5) for lon in (-120, -115, -95)},
)
L1 = sbas.SBASL1Message(GEO, CORRECTIONS)


def test_l1_field_positions() -> None:
    """Bit offsets as in the RTKLIB receiver (counted from the start of the message)."""
    by_kind = messages(L1, 8)
    assert sorted(by_kind) == [1, 2, 3, 7, 9, 18, 25, 26, 63]
    slots = [i for i in range(1, 211) if by_kind[1][13 + i]]
    assert slots == sorted(CORRECTIONS.fast_m)
    for kind in (2, 3):
        for i, slot in enumerate(slots[13 * (kind - 2) : 13 * (kind - 1)]):
            assert number(by_kind[kind], 18 + 12 * i, 12, signed=True) * 0.125 == CORRECTIONS.fast_m[slot]
            assert number(by_kind[kind], 174 + 4 * i, 4) < 14
    b = by_kind[9]
    assert number(b, 22, 13) * 16 == GEO.toe_gps_s % 86_400
    position = [number(b, at, width, True) * scale for at, width, scale in ((39, 30, 0.08), (69, 30, 0.08), (99, 25, 0.4))]
    velocity = [number(b, at, width, True) * scale for at, width, scale in ((124, 17, 0.000625), (141, 17, 0.000625), (158, 18, 0.004))]
    acceleration = [number(b, at, 10, True) * scale for at, scale in ((176, 1.25e-5), (186, 1.25e-5), (196, 6.25e-5))]
    assert position == pytest.approx(GEO.position_m, abs=1e-6)
    assert velocity == pytest.approx(GEO.velocity_mps, abs=1e-12)
    assert acceleration == pytest.approx(GEO.acceleration_mps2, abs=1e-15)
    assert (number(b, 206, 12, True) * 2.0**-31, number(b, 218, 8, True) * 2.0**-40) == (GEO.clock_bias_s, GEO.clock_drift)
    b = by_kind[25]
    got = {}
    for at in (14, 14 + 51, 120, 120 + 51):
        slot, iode, *d = (number(b, at + 1 + o, w, s) for o, w, s in ((0, 6, False), (6, 8, False), (14, 9, True), (23, 9, True), (32, 9, True), (41, 10, True)))
        if slot:
            got[slots[slot - 1]] = (iode, *(x * 0.125 for x in d[:3]), d[3] * 2.0**-31)
    assert got == CORRECTIONS.long_term


def test_l1_ionospheric_grid() -> None:
    """Type 18 lists the grid points of a band and type 26 their delays in that order."""
    all_messages = [L1.message_bits(T0 + i) for i in range(60)]
    points: dict[int, list[int]] = {}
    delays: dict[tuple[int, int], float] = {}
    for b in all_messages:
        if number(b, 8, 6) == 18:
            points[number(b, 18, 4)] = [i for i in range(1, 202) if b[23 + i]]
    for b in all_messages:
        if number(b, 8, 6) == 26:
            band, block = number(b, 14, 4), number(b, 18, 4)
            for i, k in enumerate(points[band][15 * block : 15 * block + 15]):
                delays[sbas.igp_location(band, k)] = number(b, 22 + 13 * i, 9) * 0.125
    assert delays == CORRECTIONS.iono_m


def test_grid_point_table() -> None:
    """Column starts of DO-229 table A-14 (as tabulated in RTKLIB), and the columns that reach 85 degrees."""
    starts = {
        0: (1, 29, 52, 79, 102, 129, 152, 179), 1: (1, 29, 52, 79, 102, 129, 152, 179), 2: (1, 28, 51, 79, 102, 129, 152, 179), 3: (1, 28, 51, 79, 102, 129, 152, 179),
        4: (1, 28, 51, 78, 101, 129, 152, 179), 5: (1, 28, 51, 78, 101, 129, 152, 179), 6: (1, 28, 51, 78, 101, 128, 151, 179), 7: (1, 28, 51, 78, 101, 128, 151, 179),
        8: (1, 28, 51, 78, 101, 128, 151, 178),
    }  # fmt: skip
    south = {(1, 1), (3, 51), (5, 101), (7, 151)}
    for band, row in starts.items():
        for column, first in enumerate(row):
            lat = -85 if (band, first) in south else -55 if column % 2 else -75
            assert sbas.igp_location(band, first) == (lat, -180 + 40 * band + 5 * column)
    assert [sbas.igp_location(b, k) for b, k in ((0, 28), (2, 78), (4, 128), (6, 178))] == [(85, -180), (85, -90), (85, 0), (85, 90)]
    assert sbas.igp_location(0, 201) == (55, -145)
    for band, number_ in ((8, 201), (9, 1), (0, 202), (0, 0)):
        with pytest.raises(ValueError, match="band"):
            sbas.igp_location(band, number_)


def test_l5_field_positions() -> None:
    """Bit offsets of the geostationary ephemeris from ICAO Annex 10 volume I tables for message types 39 and 40."""
    source = sbas.SBASL5Message(GEO_L5, (1, 32, 75, 160))
    by_kind = messages(source, 4)
    assert sorted(by_kind) == [31, 39, 40, 63]
    assert [i + 1 for i in range(214) if by_kind[31][10 + i]] == [1, 32, 75, 160]
    b = by_kind[39]
    assert (number(b, 10, 6), number(b, 16, 2), number(b, 18, 5)) == (131 - 119, 2, 14)
    assert number(b, 23, 19, True) * math.pi * 2.0**-19 * 1e-4 == pytest.approx(GEO_L5.cuc_rad, abs=4e-10)
    assert number(b, 42, 19, True) * math.pi * 2.0**-19 * 1e-4 == pytest.approx(GEO_L5.cus_rad, abs=4e-10)
    assert number(b, 61, 22, True) * 7 * math.pi / 6 * 2.0**-21 * 1e-6 == pytest.approx(GEO_L5.idot_rad_s, abs=1e-12)
    angles = [number(b, at, 34, True) * math.pi * 2.0**-33 for at in (83, 117, 151)]
    assert angles == pytest.approx([GEO_L5.omega_rad, GEO_L5.omega0_rad, GEO_L5.m0_rad], abs=2e-10)
    assert number(b, 185, 25, True) * 0.02 == pytest.approx(GEO_L5.af0_s * 299_792_458.0, abs=0.01)
    assert number(b, 210, 16, True) * 4e-5 == pytest.approx(GEO_L5.af1_ss * 299_792_458.0, abs=2e-5)
    b = by_kind[40]
    assert number(b, 10, 2) == 2
    assert number(b, 12, 33) * math.pi * 2.0**-33 == pytest.approx(GEO_L5.i0_rad, abs=2e-10)
    assert number(b, 45, 30) * 2.0**-30 == pytest.approx(GEO_L5.ecc, abs=5e-10)
    assert number(b, 75, 31) * 0.02 + 6_370_000.0 == pytest.approx(GEO_L5.sqrt_a_m05**2, abs=0.01)
    assert number(b, 106, 13) * 16 == GEO_L5.toe_gps_s % 86_400


# --- streams -----------------------------------------------------------------------------------------------------------------
def test_stream_round_trip_places_every_second() -> None:
    first = T0 * 500 - 137
    symbols = L1.symbols(first, 500 * 40)
    assert np.array_equal(np.concatenate([L1.symbols(first, 777), L1.symbols(first + 777, 19_223)]), symbols)
    noisy = symbols + np.random.default_rng(5).normal(0.0, 0.5, symbols.size)
    for polarity in (1.0, -1.0):
        frames = sbas.decode_sbas_l1(polarity * noisy)
        assert len(frames) >= 38
        assert all((first + f.start) % 500 == 0 for f in frames)
        geo = next(f.fields for f in frames if f.kind == "SBAS-9")
        assert [geo[c] for c in "xyz"] == pytest.approx(GEO.position_m, abs=1e-6)
        long_term = next(f.fields["corrections"] for f in frames if f.kind == "SBAS-25")
        assert [(r["iode"], r["dx"]) for r in long_term] == [(77, 1.125), (1, 0.0), (5, -1.0)]


def test_l5_round_trip() -> None:
    first = T0 * 500 - 61
    symbols = sbas.SBASL5Message(GEO_L5, (1, 32, 75, 160)).symbols(first, 500 * 12)
    fields = {f.kind: f.fields for f in sbas.decode_sbas_l5(-1.0 * symbols)}
    assert set(fields) == {"SBAS5-31", "SBAS5-39", "SBAS5-40", "SBAS5-63"}
    v = {**fields["SBAS5-39"], **fields["SBAS5-40"]}
    orbit = KeplerEphemeris(
        "G", v["prn"], T0 + 160, T0 + 160, math.sqrt(v["a_m"]), *(v[k] for k in ("ecc", "i0_rad", "omega0_rad", "omega_rad", "m0_rad")), cuc_rad=v["cuc_rad"], cus_rad=v["cus_rad"], idot_rad_s=v["idot_rad_s"]
    )
    t = np.linspace(-120.0, 120.0, 5)
    assert np.abs(orbit.state(t)[0] - GEO_L5.state(t)[0]).max() < 0.1


# --- refusals ----------------------------------------------------------------------------------------------------------------
def test_invalid_content_is_refused() -> None:
    with pytest.raises(ValueError, match="mask slots"):
        sbas.SBASCorrections(fast_m={211: 1.0})
    with pytest.raises(ValueError, match="mask slots"):
        sbas.SBASCorrections(fast_m=dict.fromkeys(range(1, 53), 0.0))
    with pytest.raises(ValueError, match="long-term"):
        sbas.SBASCorrections(long_term={1: (0, 0.0, 0.0, 0.0, 0.0)})
    for point in ((22, -100), (65, -95), (20, 180)):
        with pytest.raises(ValueError, match="grid point"):
            sbas.SBASCorrections(iono_m={point: 1.0})
    with pytest.raises(ValueError, match="prc_m"):
        sbas.SBASL1Message(GEO, sbas.SBASCorrections(fast_m={1: 300.0})).symbols(T0 * 500, 5000)
    with pytest.raises(ValueError, match="multiple of 16"):
        sbas.SBASL1Message(replace(GEO, toe_gps_s=T0 + 165)).symbols(T0 * 500, 5000)
    with pytest.raises(ValueError, match="crc_m"):
        sbas.SBASL5Message(replace(GEO_L5, crc_m=1.0))
    with pytest.raises(ValueError, match="mask_slots"):
        sbas.SBASL5Message(GEO_L5, (215,))
    with pytest.raises(ValueError, match="coincide"):
        sbas.SBASL5Message(replace(GEO_L5, toc_gps_s=T0))
