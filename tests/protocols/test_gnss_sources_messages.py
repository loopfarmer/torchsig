"""Navigation messages: real broadcast frames, coding written out independently, timing and refusals.

The frames and the values expected from them are the unit-test data of the open GNSSTk library (its ``NewNav`` tests), captured
from GPS PRN 1, Galileo E01, BeiDou-2 C06 and GLONASS slot 1.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from torchsig.protocols.gnss import nav_messages as nav
from torchsig.protocols.gnss.gps_l1ca import LNAVEphemeris
from torchsig.world.orbits.broadcast_ephemeris import GlonassEphemeris, KeplerEphemeris, from_lnav

WEEK = 604_800

LNAV = (
    "8b0d348400029d4d351000091b1de770cdd1baf701369e7d4f2d528070a800ffd153eafc2f0",
    "8b0d34840004a444aff2ce8d7a9094ee67eebffc081b82745c7844b0a8470d25d9580709fa0",
    "8b0d34840006bccff853b505abbb58ff8d262d45ee03a18bb2dbdc48068fffa578792844624",
)
CNAV = {
    10: "8b04a1c2110184240099007726dffd06c2b03800727d755854b824e9119076616618606303a",
    11: "8b04b1c220993694994a49f20ed4609da079400f6015dff0224015eee02e43ff20e7c9ce3fe",
    30: "8b05e1c230246cf265f190cbffa6e8000c0ffa7e501ba0e10502fffe2805fff80c142a67d56",
    33: "8b0611c280246cf265f190cbffa6e800008801100240a8c80c3c4b891e0b69e5f8fb362a4bd",
}
FNAV = {
    1: "04117a1acfee8487bffdc701ac5b82a00581f607ecfd200aaaaaaa0c20700",
    2: "085e8518180affc81b000e6e2faa04fb1d78bb0e29f7fcfd9fa42863906c0",
    3: "0c5e2854403c05b723ff1bab09ab19670c0b0c4986b0fd9fa45157348a300",
    4: "105efff8fffeffffffff0000011278f689e2521fe4ffe3b3f48f299b07040",
}
INAV = {
    1: "045e86b2146060280039b8bea813ec77",
    2: "085e78bb0e292854403c05b723fff7fd",
    3: "0c5effc81b1bab09ab19670c0b0c496b",
    4: "105e07ffe3fffa1acfee8486fffdc601",
    5: "145b82a00581f67d401fb3f48caaaaaa",
}
D1 = (
    "e240550580000201952a11b0052f4eb41c109fec1cdc2c2fe0215c0028c1fd1f80e1a8ae13d",
    "e240950d818347397da3277fc826506c705e9470e01072c17b891ad7f7d40cf2b933b50a9bc",
    "e240d531831468201340a03c6d0016155ffe7d90dffb2db8993f363dcf4dead4e8d145ab4d0",
)
GNAV = ("080e84525a9449e91b364800", "108f0186b0304527cd987800", "1c003435a69496461dcbc800", "20500c0900000113e82ae800", "2cfa8000001216000110f800")

ORBIT = ("cuc_rad", "cus_rad", "crc_m", "crs_m", "cis_rad", "cic_rad", "m0_rad", "delta_n_rad_s", "ecc", "sqrt_a_m05", "omega0_rad", "i0_rad", "omega_rad", "omega_dot_rad_s", "idot_rad_s")
EXPECTED = {
    "LNAV": (
        -4.73111868e-07, 8.94442200660e-06, 1.97843750e02, -6.625, -2.14204192e-07, -2.29105353355e-07, 1.6427405986254530745, 4.92949105e-09, 0.012018375913612544537, 5153.6434803009033203,
        1.4502525982818956773, 0.9404723483911350268, 1.1153119288528794417, -8.27748765e-09, 3.90730561e-10,
    ),
    "CNAV": (
        -6.6496431827545e-06, 1.10296532511711e-05, 175.46484375, -126.9296875, 1.14552676677704e-07, 1.62050128e-07, -0.99809220403226028839, 3.93284239e-09, 0.0090113340411335229874, math.sqrt(26560186.60546875),
        2.6792122624362644245, 0.97640098663170327153, 0.72637343022039169149, -7.717765e-09, 1.73221501e-10,
    ),
    "GAL": (
        4.610046744347e-06, 1.211278140545e-05, 96.34375, 98.28125, -3.725290298462e-09, -1.490116119385e-08, -3.0165642165792534435, 2.529748231311e-09, 1.100952504203e-04, 5440.6226139068603516,
        2.9631768162768818975, 0.98982515960810546485, 0.14027684908239376749, -5.110570018612e-09, -1.832219176426e-10,
    ),
    "D1": (
        -4.50620427727699e-06, 2.10246071219444e-05, -404.640625, -143.203125, -3.3993274e-08, 7.91624188e-08, -8.5672685685526606125e-02, 1.20183578e-09, 1.1284291860647499561e-02, math.sqrt(42170134.522822760046),
        -1.9160860634641034839, 0.9450732988963341796, -2.1772769963262814663, -1.78078846e-09, 4.37518224e-10,
    ),
}  # fmt: skip


def unhex(text: str, width: int) -> np.ndarray:
    """First ``width`` bits of a hexadecimal dump whose last digit may be padded."""
    bits = [int(c) for h in text for c in f"{int(h, 16):04b}"]
    if len(bits) < width:
        raise ValueError("dump too short")
    return np.array(bits[:width], dtype=np.uint8)


def crc(bits: np.ndarray) -> np.ndarray:
    """CRC-24Q by polynomial long division."""
    poly = [int(c) for c in f"{0x1864CFB:025b}"]
    work = [*map(int, bits), *[0] * 24]
    for i in range(len(bits)):
        if work[i]:
            for j, p in enumerate(poly):
                work[i + j] ^= p
    return np.array(work[-24:], dtype=np.uint8)


def fec(bits: np.ndarray, invert_second: bool = False, memory: tuple[int, ...] = (0,) * 6) -> np.ndarray:
    """Rate 1/2, K = 7 encoder: sums of current and past bits for 171 and 133 octal. ``memory`` is newest first."""
    history, out = list(memory), []
    for b in map(int, bits):
        window = [b, *history]
        out += [(window[0] + window[1] + window[2] + window[3] + window[6]) % 2, (window[0] + window[2] + window[3] + window[5] + window[6] + invert_second) % 2]
        history = window[:6]
    return np.array(out, dtype=np.uint8)


def galileo_symbols(bits: np.ndarray, sync: str) -> np.ndarray:
    """FEC, then the block interleaver of OS SIS ICD section 4.1.4: written column by column, read row by row."""
    coded = fec(bits, invert_second=True)
    columns = coded.size // 8
    grid = [[int(coded[8 * c + r]) for c in range(columns)] for r in range(8)]
    return np.array([*map(int, sync), *(v for row in grid for v in row)], dtype=np.uint8)


def inav_page(word: np.ndarray) -> np.ndarray:
    """Nominal E1-B page (even part, odd part) around a real 128-bit word."""
    zeros = np.zeros(6, dtype=np.uint8)
    even = np.concatenate([[0, 0], word[:112]])
    odd = np.concatenate([[1, 0], word[112:], np.zeros(64, dtype=np.uint8)])
    tail = np.concatenate([crc(np.concatenate([even, odd])), np.zeros(8, dtype=np.uint8), zeros])
    return np.concatenate([galileo_symbols(np.concatenate([even, zeros]), "0101100000"), galileo_symbols(np.concatenate([odd, tail]), "0101100000")])


def inav_word(page: np.ndarray) -> np.ndarray:
    """The 128 word bits of 500 +/-1 page symbols."""
    even, odd = (nav.viterbi_decode(half[10:].reshape(8, 30).T.ravel()) for half in page.astype(float).reshape(2, 250))
    return np.concatenate([even[2:114], odd[2:18]])


def soft(bits: np.ndarray) -> np.ndarray:
    return 1.0 - 2.0 * bits


def check_orbit(eph: KeplerEphemeris, key: str) -> None:
    got = [getattr(eph, name) for name in ORBIT]
    assert got == pytest.approx(list(EXPECTED[key]), rel=5e-9, abs=1e-20)


# --- coding ------------------------------------------------------------------------------------------------------------------
def test_galileo_numerical_examples() -> None:
    """OS SIS ICD 2.0 annex D: convolutional coding and interleaving of an F/NAV and an I/NAV block."""

    def octets(text: str) -> np.ndarray:
        return np.array([int(c) for h in text.split() for c in f"{int(h, 16):08b}"], dtype=np.uint8)

    data = octets("FF F0 CC AA 00 0F 33 55 E3 EC DF 8A 1C 13 20 75 55 61 62 63 AA 9E 9D 9C 1C 23 0D 39 DC EC 00")[:244]
    sent = "A0 5F 8C F3 81 7E B9 D0 BD 40 33 CB 12 ED 40 4E A1 41 3E F8 77 BD 8C BB C4 37 C8 3D 43 DD 8E 79 81 FE 02 DD 2D A1 C1 3E C1 3E E6 99 61 B5 D8 25 D2 2F 84 78 1B 63 6C 83 9C 64 DB 3A 42"
    assert np.array_equal(nav._galileo_fec(data, 61), octets(sent))
    assert np.array_equal(galileo_symbols(data, ""), octets(sent))  # the independent encoder of this file agrees
    assert np.array_equal(nav._galileo_unfec(soft(octets(sent)), 61), data)
    data = octets("FF F0 CC AA 00 0F 33 55 E3 EC DF 8A 1C 13 40")
    sent = "A0 5F 8C F0 5E A0 19 E3 A8 50 4F 57 78 86 FA E7 98 1F E2 09 F6 09 C7 60 97 48 C6 D9 07 3A"
    assert np.array_equal(nav._galileo_fec(data, 30), octets(sent))


# --- real frames -------------------------------------------------------------------------------------------------------------
def test_crc24q_check_value() -> None:
    """Catalogued check value of polynomial 864CFB with zero preset over the ASCII digits 1 to 9, and long division."""
    digits = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
    assert int("".join(map(str, nav.crc24q(digits))), 2) == 0xCDE703
    odd = np.random.default_rng(0).integers(0, 2, 277, dtype=np.uint8)
    assert np.array_equal(nav.crc24q(odd), crc(odd))


def test_real_lnav_subframes() -> None:
    # The capture stores true data bits; on the air they are complemented when the previous word ends in 1.
    real = np.concatenate([unhex(h, 300) for h in LNAV])
    for i in range(30, real.size, 30):
        real[i : i + 24] ^= real[i - 1]
    frames = nav.decode_lnav(1 - real)
    assert [(f.kind, f.start, f.fields["tow_count"]) for f in frames] == [("LNAV-1", 0, 1), ("LNAV-2", 300, 2), ("LNAV-3", 600, 3)]
    eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system="G", prn=1, near_gps_s=1869 * WEEK))
    check_orbit(eph, "LNAV")
    assert (eph.af0_s, eph.af1_ss, eph.af2_ss2) == pytest.approx((-4.0083192288875579834e-05, -5.34328137e-12, 0.0), rel=1e-8)
    assert eph.group_delay_s["L1CA"] == pytest.approx(-6.519258e-09, rel=1e-6)
    assert frames[0].fields["week_field"] == 1869 % 1024
    # Encoding the decoded orbit gives back words 3 to 10 as broadcast, parity included; the age of data offset is not modelled.
    ours = nav.LNAVMessage(eph)
    assert np.array_equal(ours.frame(1869 * WEEK // 6 + 1)[60:287], real[360:587])
    assert np.array_equal(ours.frame(1869 * WEEK // 6 + 2)[60:], real[660:900])


def test_real_cnav_messages() -> None:
    real = {k: unhex(h, 300) for k, h in CNAV.items()}
    # One continuous convolutional stream, although types 30 and 33 were not adjacent in the capture.
    symbols = fec(np.concatenate([*real.values(), np.zeros(8, dtype=np.uint8)]))
    frames = nav.decode_cnav(soft(symbols))
    assert [(f.kind, f.start) for f in frames] == [(f"CNAV-{k}", 600 * i) for i, k in enumerate(CNAV)]
    eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system="G", prn=1, near_gps_s=2060 * WEEK))
    check_orbit(eph, "CNAV")
    assert (eph.a_dot_m_s, eph.delta_n_dot_rad_s2) == pytest.approx((-0.0058078765869140625, 3.99142951e-14), rel=1e-8)
    assert (eph.af0_s, eph.af1_ss) == pytest.approx((-5.5062846513465046883e-05, -1.01287867e-11), rel=1e-8)
    tgd, isc = 5.58793545e-09, {"L1CA": -3.49245965e-10, "L2C": -3.14321369e-09, "L5I": 6.43194653e-09, "L5Q": 6.54836185e-09}
    assert eph.group_delay_s == pytest.approx({k: tgd - v for k, v in isc.items()}, abs=1e-17)
    leap = frames[3].fields
    assert (leap["dt_ls"], leap["dt_lsf"], leap["wn_lsf"], leap["dn"]) == (18, 18, 1929, 7)
    ours = nav.CNAVMessage(eph, "L2C")
    first = 2060 * WEEK // 12 + 86_400 // 12
    assert np.array_equal(ours.message_bits(first + 1)[:269], real[11][:269])  # all but the reserved bits
    assert np.array_equal(ours.message_bits(first)[70:273], real[10][70:273])  # from t_oe on; before it URA and health differ
    assert np.array_equal(ours.message_bits(first + 2)[60:128], real[30][60:128])  # clock block
    assert np.array_equal(ours.message_bits(first + 7)[:38], real[33][:38])


def test_real_fnav_pages() -> None:
    real = {k: unhex(h, 244) for k, h in FNAV.items()}
    symbols = np.concatenate([galileo_symbols(b, "101101110000") for b in real.values()])
    frames = nav.decode_fnav(-soft(symbols))
    assert [(f.kind, f.start) for f in frames] == [(f"FNAV-{k}", 500 * i) for i, k in enumerate(real)]
    near = (1024 + 1014) * WEEK + 518_400
    eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system="E", prn=1, near_gps_s=near))
    check_orbit(eph, "GAL")
    assert (eph.toe_gps_s % WEEK, eph.iod) == (517_200, 94)
    assert (eph.af0_s, eph.af1_ss) == pytest.approx((-5.3351762471720576286e-04, -8.0859763329499401152e-12), rel=1e-9)
    assert eph.group_delay_s["E1"] == pytest.approx(-4.656613e-09, rel=1e-6)
    ours = nav.FNAVMessage(eph)
    assert (near // 10) % 60_480 % 5 == 0  # page 1 opens the sub-frame at this time
    assert np.array_equal(ours.frame(near // 10 + 1), symbols[500:1000])  # page 2 comes back symbol for symbol
    third = nav.viterbi_decode(soft(ours.frame(near // 10 + 2)[12:]).reshape(8, 61).T.ravel())
    assert np.array_equal(third[:206], real[3][:206])  # page 3 but for its spare bits and thus the CRC


def test_real_inav_words() -> None:
    real = {k: unhex(h, 128) for k, h in INAV.items()}
    symbols = np.concatenate([inav_page(w) for w in real.values()])
    frames = nav.decode_inav(soft(symbols))
    assert [(f.kind, f.start) for f in frames] == [(f"INAV-{k}", 500 * i) for i, k in enumerate(real)]
    near = (1024 + 1014) * WEEK + 518_400
    eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system="E", prn=1, near_gps_s=near))
    check_orbit(eph, "GAL")  # the same satellite and issue of data as the F/NAV pages, through different layouts
    assert (eph.af0_s, eph.af1_ss) == pytest.approx((-5.335179739632e-04, -8.100187187665e-12), rel=1e-9)
    assert (frames[4].fields["week_field"], frames[4].fields["tow"]) == (1014, 518_425)
    gamma = (1575.42 / 1207.14) ** 2
    assert eph.group_delay_s == pytest.approx({"E1": -5.122274e-09, "E5B": -5.122274e-09 * gamma}, rel=1e-6)
    ours = nav.INAVMessage(eph, "E1B")
    received = {1: 518_421, 2: 518_401, 3: 518_423, 4: 518_403}  # GST at which the capture saw each word on E1-B
    for k, tow in received.items():
        page = ours.symbols((near - 518_400 + tow) * 250, 500)
        word = nav.decode_inav(page.astype(float))[0]
        assert word.kind == f"INAV-{k}"
        spare = 2 if k in {1, 2, 4} else 0  # the satellite fills spare bits with a pattern
        assert np.array_equal(inav_word(page)[: 128 - spare], real[k][: 128 - spare])


def test_real_d1_subframes() -> None:
    real = np.concatenate([unhex(h, 300).reshape(10, 30) for h in D1])
    # The capture lists every word de-interleaved: 22 information bits, then the parity of both BCH codewords.
    sent = []
    for i, w in enumerate(real):
        first, second = np.concatenate([w[:11], w[22:26]]), np.concatenate([w[11:22], w[26:]])
        sent.append(w if i % 10 == 0 else np.stack([first, second], axis=1).ravel())
    frames = nav.decode_d1(np.concatenate(sent))
    assert [(f.kind, f.start, f.fields["sow"]) for f in frames] == [("D1-1", 0, 345_600), ("D1-2", 300, 345_606), ("D1-3", 600, 345_612)]
    near = (1356 + 810) * WEEK + 345_600
    eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system="C", prn=6, near_gps_s=near))
    check_orbit(eph, "D1")
    assert (eph.toe_gps_s, eph.toc_gps_s) == (near + 14, near + 14)
    assert (eph.af0_s, eph.af1_ss) == pytest.approx((6.2543887179344892502e-04, 4.82804907e-11), rel=1e-8)
    assert eph.group_delay_s == pytest.approx({"B1I": 8.2e-9}, rel=1e-12)
    ours = nav.D1Message(eph)
    for i in (1, 2):
        assert np.array_equal(ours.frame(near // 6 + i), np.concatenate(sent[10 * i : 10 * i + 10]))


def test_real_glonass_strings_and_the_leap_seconds_of_their_date() -> None:
    """Captured on 2015-06-27 at 03:40:00 GLONASS time, when GPS-UTC was still 16 s."""
    mark = [int(c) for c in "111110001101110101000010010110"]
    symbols = []
    for text in GNAV:
        level = 0
        for b in unhex(text, 85):
            level ^= int(b)
            symbols += [level, 1 - level]
        symbols += mark
    frames = nav.decode_gnav(-soft(np.array(symbols)))
    assert [(f.kind, f.start) for f in frames] == [(f"GNAV-{i + 1}", 200 * i) for i in range(5)]
    v: dict[str, float] = {k: x for f in frames for k, x in f.fields.items()}
    assert [v[k] for k in ("x", "y", "z")] == pytest.approx([10148.4248046875e3, 5279.21240234375e3, 22808.46533203125e3], abs=1e-6)
    assert [v[k] for k in ("vx", "vy", "vz")] == pytest.approx([-643.3887481689453125, 3052.2518157958984375, -419.1455841064453125], abs=1e-9)
    assert [v[k] for k in ("ax", "ay", "az")] == pytest.approx([-9.3132257461547851562e-07, 9.3132257461547851562e-07, -1.8626451492309570312e-06], abs=1e-15)
    assert (v["clock_bias_s"], v["gamma"], v["tb"], v["nt"], v["n4"], v["slot"]) == (-0.00015267729759216308594, 0.0, 15, 1274, 5, 1)
    assert (v["tk_hour"], v["tk_min"], v["tk_half"]) == (3, 40, 0)

    utc_seconds = (35 * 365 + 9 + 31 + 28 + 31 + 30 + 31 + 26 - 5) * 86_400 + 40 * 60  # 1980-01-06 to 2015-06-27 00:40 UTC
    gps = utc_seconds + 16
    assert nav.glonass_minus_gps_s(gps) == 10_800 - 16
    assert nav.glonass_minus_gps_s(gps + 5 * 86_400) == 10_800 - 17  # after the leap second of 2015-06-30
    eph = GlonassEphemeris(1, gps + 300, (v["x"], v["y"], v["z"]), (v["vx"], v["vy"], v["vz"]), (v["ax"], v["ay"], v["az"]), v["clock_bias_s"], v["gamma"])
    ours = nav.GNAVMessage(eph)
    first = (gps + 10_800 - 16) // 2
    for i in range(3):  # position, velocity and time fields; P1 (bits 7, 8) and health spares may differ
        assert np.array_equal(ours.string_bits(first + i)[9:77], unhex(GNAV[i], 85)[9:77])
    mine = {k: x for f in nav.decode_gnav(ours.symbols(first * 200, 1000).astype(float)) for k, x in f.fields.items()}
    assert {k: mine[k] for k in ("nt", "na", "n4", "tb", "tk_hour", "tk_min", "x", "vz")} == {k: v[k] for k in ("nt", "na", "n4", "tb", "tk_hour", "tk_min", "x", "vz")}


# --- streams -----------------------------------------------------------------------------------------------------------------
TOE = 2400 * WEEK + 7200
EPH = KeplerEphemeris(
    "G", 7, TOE, TOE, 5153.7, 0.0071, 0.961, 1.25, -2.5, 3.1, delta_n_rad_s=4.4e-9, omega_dot_rad_s=-8.1e-9, idot_rad_s=2e-10, cuc_rad=1.1e-6, cus_rad=-7e-6,
    crc_m=211.0, crs_m=-33.5, cic_rad=5e-8, cis_rad=-9e-8, af0_s=-3.21e-4, af1_ss=4.5e-12, group_delay_s={"L1CA": -5.1e-9, "L2C": -2.2e-9, "L5I": 3.3e-9, "L5Q": 3.4e-9}, iod=61,
)  # fmt: skip
GAL = replace(EPH, system="E", sqrt_a_m05=5440.6, omega_dot_rad_s=-5.4e-9, group_delay_s={"E1": -2e-9, "E5A": -2e-9 * nav._GAMMA_E5A})
GAL_B = replace(GAL, group_delay_s={"E1": -3e-9, "E5B": -3e-9 * nav._GAMMA_E5B})
BDS = replace(EPH, system="C", prn=24, toe_gps_s=TOE + 14, toc_gps_s=TOE + 14, sqrt_a_m05=5282.6, group_delay_s={"B1I": 4.4e-9}, iod=5)

STREAMS = {
    "LNAV": (nav.LNAVMessage(EPH), lambda x: nav.decode_lnav(x < 0), EPH, 50, 0, 30),
    "CNAV-L2C": (nav.CNAVMessage(EPH, "L2C"), nav.decode_cnav, EPH, 50, 0, 60),
    "CNAV-L5": (nav.CNAVMessage(EPH, "L5"), nav.decode_cnav, EPH, 100, 0, 30),
    "FNAV": (nav.FNAVMessage(GAL), nav.decode_fnav, GAL, 50, 0, 50),
    "INAV-E1B": (nav.INAVMessage(GAL_B, "E1B"), nav.decode_inav, GAL_B, 250, 0, 32),
    "INAV-E5B": (nav.INAVMessage(GAL_B, "E5B"), nav.decode_inav, GAL_B, 250, 0, 32),
    "D1": (nav.D1Message(BDS), lambda x: nav.decode_d1(x < 0), BDS, 50, -14, 30),
}


def test_a_long_stream_does_not_keep_every_frame() -> None:
    """An hour of frames, block by block: the message holds a bounded number and still repeats itself exactly."""
    message = nav.INAVMessage(GAL_B, "E1B")
    first, block = TOE * 250, 2500
    start = message.symbols(first, block)
    held = 0
    for k in range(360):
        message.symbols(first + k * block, block)
        held = max(held, len(message._cache))
    assert held <= 64
    assert np.array_equal(message.symbols(first, block), start)
    whole = message.symbols(first, 100 * block)  # one read longer than what is kept
    assert np.array_equal(whole[:block], start)
    assert np.array_equal(whole[-block:], message.symbols(first + 99 * block, block))


@pytest.mark.parametrize("name", STREAMS)
def test_any_stretch_of_the_stream_yields_the_orbit(name: str) -> None:
    """A receiver switched on at an arbitrary moment decodes the ephemeris and places every frame at the right second."""
    message, decode, truth, rate, offset, repeat_s = STREAMS[name]
    start_s = TOE + 1801
    first, count = (start_s + offset) * rate + 13, int(rate * (repeat_s + 14))
    symbols = message.symbols(first, count)
    assert np.array_equal(np.concatenate([message.symbols(first, 777), message.symbols(first + 777, count - 777)]), symbols)
    noisy = symbols.astype(float)
    sigma = {"LNAV": 0.0, "D1": 0.0, "CNAV-L2C": 0.5, "CNAV-L5": 0.5}.get(name, 0.3)  # Galileo needs error-free synchronisation patterns
    noisy += np.random.default_rng(3).normal(0.0, sigma, count)
    frames = decode(-noisy)
    system = truth.system
    eph = KeplerEphemeris(**nav.merge_ephemeris(frames, system=system, prn=truth.prn, near_gps_s=start_s))
    assert (eph.toe_gps_s, eph.toc_gps_s) == (truth.toe_gps_s, truth.toc_gps_s)
    t = np.linspace(-3600.0, 3600.0, 9)
    assert np.abs(eph.state(t)[0] - truth.state(t)[0]).max() < 0.25  # field resolution, metres
    assert np.abs(eph.clock(t)[0] - truth.clock(t)[0]).max() < 4e-10
    for signal, delay in eph.group_delay_s.items():
        assert delay == pytest.approx(truth.group_delay_s[signal], abs=5e-10)
    for f in frames:
        begin = (first + f.start) / rate  # system time of the first symbol of the frame
        assert begin == pytest.approx(round(begin), abs=1e-9)
        if "tow_count" in f.fields:  # GPS counts the start of the NEXT message in units of 6 s
            assert f.fields["tow_count"] * 6 == (begin + message.FRAME_S) % WEEK
        elif "tow" in f.fields:
            assert f.fields["tow"] == begin % WEEK
        elif "sow" in f.fields:
            assert f.fields["sow"] == begin % WEEK


def test_time_fields_across_the_week_boundary() -> None:
    eph = replace(EPH, toe_gps_s=2401 * WEEK, toc_gps_s=2401 * WEEK)
    frames = nav.decode_lnav(nav.LNAVMessage(eph).symbols((2401 * WEEK - 30) * 50, 3000) < 0)
    assert [f.fields["tow_count"] for f in frames] == [100_796, 100_797, 100_798, 100_799, 0, 1, 2, 3, 4, 5]
    assert [f.fields["week_field"] for f in frames if f.kind == "LNAV-1"] == [2400 % 1024, 2401 % 1024]
    pages = nav.decode_fnav(nav.FNAVMessage(replace(eph, system="E", group_delay_s={})).symbols((2401 * WEEK - 50) * 50, 5000).astype(float))
    assert [(f.fields["week_field"], f.fields["tow"]) for f in pages if f.kind == "FNAV-2"] == [(1376, WEEK - 40), (1377, 10)]


@pytest.mark.parametrize(("gps_week", "expected"), [(2400, (18, 1929, 7)), (1880, (17, 1851, 3)), (1600, (15, 1512, 4))])
def test_leap_second_fields(gps_week: int, expected: tuple[int, int, int]) -> None:
    """Leap seconds ended 2016-12-31 (Saturday), 2015-06-30 (Tuesday) and 2008-12-31 (Wednesday)."""
    eph = replace(EPH, toe_gps_s=gps_week * WEEK + 7200, toc_gps_s=gps_week * WEEK + 7200)
    frames = nav.decode_cnav(nav.CNAVMessage(eph, "L5").symbols((gps_week * WEEK + 7200) * 100, 3000).astype(float))
    f = next(f.fields for f in frames if f.kind == "CNAV-33")
    assert (f["dt_ls"], f["wn_lsf"], f["dn"]) == expected
    assert f["dt_lsf"] == expected[0]


def test_corrupted_frames_are_rejected() -> None:
    """Every single-bit error in a hard-decision frame, and a burst that defeats the convolutional code, must be noticed."""
    lnav, d1 = (m.symbols((TOE + o) * 50, 300) < 0 for m, o in ((nav.LNAVMessage(EPH), 0), (nav.D1Message(BDS), 0)))
    for bits, decode in ((lnav, nav.decode_lnav), (d1, nav.decode_d1)):
        assert len(decode(bits)) == 1
        for i in (0, 10, *range(15, 300, 7)):  # D1 leaves its reserved bits 12 to 15 unprotected
            bad = bits.copy()
            bad[i] ^= True
            assert not decode(bad)
    page = nav.FNAVMessage(GAL).symbols(TOE * 50, 500).astype(float)
    assert len(nav.decode_fnav(page)) == 1
    page[12:80] *= -1.0
    assert not nav.decode_fnav(page)


# --- refusals ----------------------------------------------------------------------------------------------------------------
def test_values_that_do_not_fit_are_refused_not_clipped() -> None:
    at = TOE // 6 // 5 * 5
    with pytest.raises(ValueError, match="af0_s"):
        nav.LNAVMessage(replace(EPH, af0_s=2e-3)).symbols(at * 300, 1500)
    with pytest.raises(ValueError, match="multiple of 16"):
        nav.LNAVMessage(replace(EPH, toe_gps_s=TOE + 8)).symbols(at * 300, 1500)
    with pytest.raises(ValueError, match="multiple of 300"):
        nav.CNAVMessage(replace(EPH, toe_gps_s=TOE + 60)).symbols(TOE * 50, 10)
    with pytest.raises(ValueError, match="half a week"):
        nav.LNAVMessage(EPH).symbols((TOE + 400_000) * 50, 10)
    with pytest.raises(ValueError, match="group_delay_s of E1"):  # one broadcast number cannot carry two unrelated delays
        nav.FNAVMessage(replace(GAL, group_delay_s={"E1": -4e-9, "E5A": -2e-9})).symbols(TOE // 10 * 500, 10)
    with pytest.raises(ValueError, match="signal"):
        nav.CNAVMessage(EPH, "L1")
    with pytest.raises(ValueError, match="signal"):
        nav.INAVMessage(GAL, "E5A")


def test_merge_needs_a_complete_and_consistent_set() -> None:
    frames = nav.decode_lnav(nav.LNAVMessage(EPH).symbols(TOE * 50, 1500) < 0)
    with pytest.raises(ValueError, match="incomplete"):
        nav.merge_ephemeris(frames[:2], system="G", prn=7, near_gps_s=TOE)
    other = nav.decode_lnav(nav.LNAVMessage(replace(EPH, iod=62)).symbols(TOE * 50, 1500) < 0)
    with pytest.raises(ValueError, match="issues of data"):
        nav.merge_ephemeris([frames[0], other[1], frames[2]], system="G", prn=7, near_gps_s=TOE)


def test_the_emitter_ephemeris_class_gives_the_same_message() -> None:
    lnav = LNAVEphemeris(9, 2400, 40, 40, 7184.0, 7200.0, af0_s=1e-5, tgd_s=2.0**-30, ecc=0.01)
    at = (2400 * WEEK + 7200) * 50
    assert np.array_equal(nav.LNAVMessage(lnav).symbols(at, 1500), nav.LNAVMessage(from_lnav(lnav)).symbols(at, 1500))
