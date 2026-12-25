"""GNSS ranging codes against the check values of the interface documents and registers written stage by stage."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.gnss import l1_constellation as gnss
from torchsig.protocols.gnss.gps_l1ca import generate_ca_bits


def bits(code: np.ndarray) -> list[int]:
    """+/-1 chips to logic levels."""
    return [int(c < 0) for c in code]


def number(chips: list[int]) -> int:
    return int("".join(map(str, chips)), 2)


def register(polynomial: tuple[int, ...], start: list[int], count: int, taps: tuple[int, ...] = (), reset: int = 0) -> list[int]:
    """Textbook shift register: stages 1..n, feedback from the stages in ``polynomial``, output from ``taps`` (default: last)."""
    stages, out = list(start), []
    for i in range(count):
        if reset and i == reset:
            stages = list(start)
        out.append(sum(stages[t - 1] for t in (taps or (len(stages),))) % 2)
        stages = [sum(stages[p - 1] for p in polynomial) % 2, *stages[:-1]]
    return out


def periodic_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.rint(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))).real)


# --- GPS and SBAS ------------------------------------------------------------------------------------------------------------
def test_ca_codes_start_as_tabulated() -> None:
    """IS-GPS-200N table 3-Ia (first 10 chips, octal) and table 6-I for SBAS."""
    first = {1: 0o1440, 2: 0o1620, 3: 0o1710, 4: 0o1744, 5: 0o1133, 6: 0o1455, 7: 0o1131, 8: 0o1454, 9: 0o1626, 10: 0o1504}
    assert {prn: number(list(generate_ca_bits(prn)[:10])) for prn in first} == first
    sbas = {120: 0o0671, 121: 0o0536, 122: 0o1510, 123: 0o1545, 138: 0o1327, 158: 0o0235}
    assert {prn: number(bits(gnss.sbas_l1_code(prn))[:10]) for prn in sbas} == sbas


def test_sbas_codes_are_members_of_the_ca_gold_family() -> None:
    """Every cross-correlation of the 1023-chip Gold family takes the values -65, -1 and 63 only."""
    ca = 1 - 2 * generate_ca_bits(7).astype(int)
    for prn in range(120, 159):
        assert set(periodic_correlation(gnss.sbas_l1_code(prn), ca)) <= {-65.0, -1.0, 63.0}


@pytest.mark.parametrize(
    ("prn", "component", "end_state"),
    [(1, "CM", 0o552566002), (2, "CM", 0o034445034), (19, "CM", 0o412120105), (1, "CL", 0o267724236), (2, "CL", 0o167516066), (19, "CL", 0o232674654)],
)
def test_l2c_codes_end_in_the_tabulated_state(prn: int, component: str, end_state: int) -> None:
    """IS-GPS-200N table 3-IIa lists the state at the last chip; running the register backwards must give the code's tail."""
    tail, state = [], end_state
    for _ in range(200):
        tail.append(state & 1)
        fed = state >> 26
        state = ((state ^ fed * 0o445112474) << 1) & (1 << 27) - 1 | fed
    code = bits(gnss.gps_l2c_code(prn, component))
    assert len(code) == {"CM": 10_230, "CL": 767_250}[component]
    assert code[-200:] == tail[::-1]


@pytest.mark.parametrize(
    ("prn", "component", "xb_state"),
    [(1, "I", "0101011100100"), (1, "Q", "1001011001100"), (2, "I", "1100000110101"), (2, "Q", "0100011110110"), (32, "I", "0000010111001"), (32, "Q", "1001000101010"), (120, "I", "1101001100010"), (127, "I", "0001101001101")],
)
def test_l5_codes_from_the_tabulated_initial_states(prn: int, component: str, xb_state: str) -> None:
    """IS-GPS-705J table 3-Ia and, for SBAS, ICAO Annex 10 table B-89 give the initial XB state (stages 1 to 13)."""
    xa = register((9, 10, 12, 13), [1] * 13, 10_230, reset=8190)
    xb = register((1, 3, 4, 6, 7, 8, 12, 13), [int(c) for c in xb_state], 10_230)
    assert bits(gnss.gps_l5_code(prn, component)) == [a ^ b for a, b in zip(xa, xb, strict=True)]


@pytest.mark.parametrize(
    ("prn", "component", "first", "last"),
    [
        (1, "P", 0o05752067, 0o20173742), (1, "D", 0o77001425, 0o52231646), (2, "P", 0o70146401, 0o35437154), (2, "D", 0o23342754, 0o46703351),
        (32, "P", 0o73527653, 0o40745656), (32, "D", 0o10171147, 0o26204176),
    ],
)  # fmt: skip
def test_l1c_codes_match_the_tabulated_ends(prn: int, component: str, first: int, last: int) -> None:
    """IS-GPS-800J table 3.2-2: first and last 24 chips."""
    code = bits(gnss.gps_l1c_code(prn, component))
    assert len(code) == 10_230
    assert (number(code[:24]), number(code[-24:])) == (first, last)


def test_l1c_overlay_matches_the_tabulated_ends() -> None:
    """IS-GPS-800J table 3.2-3: first and last 11 bits."""
    table = {1: (0o3266, 0o0410), 2: (0o2040, 0o3153), 32: (0o0571, 0o0535)}
    for prn, ends in table.items():
        code = bits(gnss.gps_l1c_overlay(prn))
        assert (len(code), number(code[:11]), number(code[-11:])) == (1800, *ends)


# --- Galileo -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("component", "table"),
    [
        ("aI", {1: 0x3CEA9D, 11: 0x446D38, 26: 0x9BFAC7, 36: 0xE881D9}), ("aQ", {1: 0x515537, 11: 0xA8C239, 26: 0x79E450, 36: 0xEF79F2}),
        ("bI", {1: 0xC5BEA1, 11: 0xEC2D91, 26: 0x512FA9, 36: 0xA68E1C}), ("bQ", {1: 0xE49AF0, 11: 0x3E4B58, 26: 0x7E8CFB, 36: 0xB43640}),
    ],
)  # fmt: skip
def test_e5_codes_start_as_tabulated(component: str, table: dict[int, int]) -> None:
    """Galileo OS SIS ICD 2.0 tables 16 to 19: first 24 chips."""
    assert {prn: number(bits(gnss.galileo_e5_code(prn, component))[:24]) for prn in table} == table


def test_e5_code_against_a_textbook_register() -> None:
    """Whole period of E5b-Q SVID 1: polynomials 64021 and 43143 (octal), start value 03331."""

    def polynomial(octal: int) -> tuple[int, ...]:
        return tuple(i for i in range(1, 15) if octal >> i & 1)

    one = register(polynomial(0o64021), [1] * 14, 10_230)
    two = register(polynomial(0o43143), [int(c) for c in f"{0o03331:014b}"][::-1], 10_230)
    assert bits(gnss.galileo_e5_code(1, "bQ")) == [a ^ b for a, b in zip(one, two, strict=True)]


def test_e1_memory_codes_have_the_designed_correlation_properties() -> None:
    """The E1 codes were optimised for zero autocorrelation one chip off the peak; a single wrong chip breaks that."""
    codes = np.array([gnss.galileo_e1_code(prn, c) for c in "BC" for prn in range(1, 37)], dtype=np.int64)
    assert codes.shape == (72, 4092)
    assert not np.any(np.sum(codes * np.roll(codes, 1, axis=1), axis=1))
    assert number(bits(codes[0][:32])) == 0xF5D71013  # OS SIS ICD annex C, E1-B SVID 1
    spectra = np.fft.fft(codes, axis=1)
    for i in range(0, 72, 7):
        cross = np.abs(np.fft.ifft(spectra * np.conj(spectra[i]), axis=1))
        cross[i, 0] = 0.0
        assert cross.max() < 0.08 * 4092


def test_galileo_secondary_codes() -> None:
    """Table 21 of the ICD; every CS100 code is distinct and has low off-peak correlation."""
    assert bits(gnss.galileo_e5_secondary(3, "bI")) == [1, 1, 1, 0]
    assert number(bits(gnss.galileo_e5_secondary(3, "aI"))) == 0x842E9
    pilots = np.array([gnss.galileo_e5_secondary(prn, c) for c in ("aQ", "bQ") for prn in range(1, 37)], dtype=np.int64)
    assert np.unique(pilots, axis=0).shape == (72, 100)
    for code in pilots:
        assert np.abs(periodic_correlation(code, code)[1:]).max() <= 28


# --- BeiDou and GLONASS --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("prn", "stages"), [(6, (1, 9)), (30, (6, 10)), (37, (10, 11)), (46, (1, 5, 6)), (58, (3, 4, 9))])
def test_b1i_codes_from_the_phase_selection_table(prn: int, stages: tuple[int, ...]) -> None:
    """BDS-SIS-ICD-B1I-3.0 figure 5-1 and table 4-1, chip by chip; the codes are balanced."""
    start = [0, 1] * 5 + [0]
    g1 = register((1, 7, 8, 9, 10, 11), start, 2046)
    g2 = register((1, 2, 3, 4, 5, 8, 9, 11), start, 2046, taps=stages)
    code = bits(gnss.beidou_b1i_code(prn))
    assert code == [a ^ b for a, b in zip(g1, g2, strict=True)]
    assert sum(code) == 1023


def test_b2a_codes() -> None:
    """BDS-SIS-ICD-B2a-1.0 table 5-2 for PRN 1, and both components against a stage-by-stage register."""
    data = bits(gnss.beidou_b2a_code(1, "D"))
    assert (number(data[:24]), number(data[-24:])) == (0o26771056, 0o42646672)
    start = [int(c) for c in "1000000100101"]
    for component, p1, p2 in (("D", (1, 5, 11, 13), (3, 5, 9, 11, 12, 13)), ("P", (3, 6, 7, 13), (1, 5, 7, 8, 12, 13))):
        g1, g2 = register(p1, [1] * 13, 10_230, reset=8190), register(p2, start, 10_230)
        assert bits(gnss.beidou_b2a_code(1, component)) == [a ^ b for a, b in zip(g1, g2, strict=True)]
    secondary = np.array([gnss.beidou_b2a_pilot_secondary(prn) for prn in range(1, 64)])
    assert np.unique(secondary, axis=0).shape == (63, 100)


def test_glonass_code_is_the_icd_m_sequence() -> None:
    """ICD L1, L2 5.1 section 3.3.2.1: 1 + x^5 + x^9, output of the 7th stage, starting 111111100 (octal 774)."""
    code = bits(gnss.glonass_st_code())
    assert code == register((5, 9), [1] * 9, 511, taps=(7,))
    assert number(code[:9]) == 0o774
    assert set(periodic_correlation(gnss.glonass_st_code(), gnss.glonass_st_code())) == {511.0, -1.0}


@pytest.mark.parametrize(
    "call",
    [
        lambda: gnss.gps_l5_code(33, "I"), lambda: gnss.gps_l5_code(120, "Q"), lambda: gnss.gps_l5_code(1, "X"), lambda: gnss.gps_l2c_code(0, "CM"), lambda: gnss.gps_l2c_code(1, "C"),
        lambda: gnss.gps_l1c_code(1, "O"), lambda: gnss.galileo_e1_code(37, "B"), lambda: gnss.galileo_e1_code(1, "A"), lambda: gnss.galileo_e5_code(1, "I"), lambda: gnss.galileo_e5_secondary(1, "Q"),
        lambda: gnss.beidou_b1i_code(64), lambda: gnss.beidou_b2a_code(1, "I"), lambda: gnss.sbas_l1_code(119), lambda: gnss.glonass_l1of_carrier_hz(7),
    ],
)  # fmt: skip
def test_unknown_codes_are_refused(call) -> None:
    with pytest.raises(ValueError, match=r".+"):
        call()
