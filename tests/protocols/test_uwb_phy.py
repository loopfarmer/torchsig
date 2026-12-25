
"""HRP UWB transmitter: IEEE test vectors, coding, pulse and emission limits."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from torchsig.protocols.uwb.codes import CHANNELS, PREAMBLE_CODES, SFD_SEQUENCES, preamble_code, scrambler_bits, sfd_sequence
from torchsig.protocols.uwb.fec import (
    K3_POLYS,
    K7_POLYS,
    bits_to_bytes,
    conv_encode,
    fcs16,
    llr_to_metrics,
    rs_decode,
    rs_encode,
    secded_correct,
    secded_parity,
    viterbi_decode,
)
from torchsig.protocols.uwb.phy import HrpConfig, emission_levels, frame_chips, modulate, pulse_compliance, pulse_taps
from torchsig.protocols.uwb.sts import advance_v, aes128_encrypt, sts_pulses

SEED_A = {"sts_key": bytes.fromhex("4a5572bc90798c8e518d2449092f1b55"), "sts_v": bytes.fromhex("68debd3a599939dd57fdbb0e2a10fac0")}
SEED_B = {"sts_key": bytes.fromhex("14148674d1d336aaf86050a814eb220f"), "sts_v": bytes.fromhex("362eeb34c44fa8fbd37ec3ca1f9a3de4")}

# IEEE P802.15-20-0002-01-004z BPRF/HPRF packets: SHA-256 of the published ternary chips as int8. This is a selection; the
# generator reproduces all 93 published packets.
_IEEE_PACKETS = {
    "bprf_1": ({"code_index": 9, "psr": 64, "sfd": 0}, "0xBABE..BABE", 20, "3dc38ab5d8936094c1e05d1d0480f92699fbafebb71f9940391a9fd00cf84c4f"),
    "bprf_1a": ({"code_index": 9, "psr": 64, "sfd": 0, "phr_rate_mbps": 6.81}, "0xBABE..BABE", 20, "21fba7e2371b0b14f8ac545425caf2105f98163c75b646bc537275e9a5cc596e"),
    "bprf_2b": ({"code_index": 10, "psr": 64, "sfd": 2}, "0xBABE..BABE+CRC16", 20, "fbf11d3d7a5763e1e034b82e7b44b3611e3b06becabbc396cb14292ea023cb42"),
    "bprf_3a": ({"code_index": 11, "psr": 64, "sfd": 2, "sts_config": 1, "sts_segments": 1, "sts_segment_length": 64, **SEED_A}, "0xABAB..AB", 127, "a2aa3cb571c5aba55270b04abf77d74c95abaabf50a0279296ecc2a363a887b3"),
    "bprf_4": ({"code_index": 12, "psr": 64, "sfd": 2, "sts_config": 3, "sts_segments": 1, "sts_segment_length": 64, **SEED_A}, "", 0, "e8bf0dbf1023bd5e170040275e490ee5ec428bda613a519e98b36ac2d7ce43f3"),
    "bprf_5": ({"code_index": 11, "psr": 64, "sfd": 2, "sts_config": 2, "sts_segments": 1, "sts_segment_length": 64, **SEED_B}, "0xBABE..BABE", 20, "953d010b0b957bb8e3789febce71406bf2677f1116f8fa1e3dda6bf638ef2ddf"),
    "hprf_1d": ({"code_index": 25, "psr": 64, "sfd": 2, "mean_prf_mhz": 124.8}, "0xABAB..AB", 4095, "aa5d406896ee51ccf4c4fb332cebfeb77dfc7a26be5134dca0405e534152527a"),
    "hprf_1h": ({"code_index": 25, "psr": 64, "sfd": 2, "mean_prf_mhz": 124.8, "constraint_length": 7}, "0xBABE..BABE+CRC16", 20, "8f1a96a155c0a55cf1833aa4662853b8d13509137b9200aa65118a408447667f"),
    "hprf_3e": ({"code_index": 27, "psr": 32, "sfd": 2, "mean_prf_mhz": 249.6, "constraint_length": 7}, "0xBABE..BABE", 20, "ef1d0078b146502354134d593704230bcb5f25181464a4afc1624e13b6eda34a"),
    "hprf_5a": ({"code_index": 29, "psr": 64, "sfd": 2, "mean_prf_mhz": 124.8, "constraint_length": 7, "sts_config": 1, "sts_segments": 2, "sts_segment_length": 32, **SEED_A}, "0xBABE..BABE", 20, "13dcbb0ceafc2d914f567444930415979e673a3da4bf2bc5e394d23c3cd91ab0"),
    "hprf_14a": ({"code_index": 25, "psr": 32, "sfd": 2, "mean_prf_mhz": 249.6, "constraint_length": 7, "sts_config": 1, "sts_segments": 1, "sts_segment_length": 64, **SEED_A}, "0xBABE..BABE", 20, "b2d32591c500d82ff56a0f6bb84cf09c8a52548609f43da926baadde6bf1c821"),
    "hprf_20b": ({"code_index": 25, "psr": 64, "sfd": 4, "mean_prf_mhz": 124.8, "sts_config": 3, "sts_segments": 1, "sts_segment_length": 128, **SEED_A}, "", 0, "20ba7874201a789d47678d0d9f26b96b74a67535e2d61212b31f784019b9e19f"),
    "hprf_21a": ({"code_index": 25, "psr": 64, "sfd": 3, "mean_prf_mhz": 124.8, "sts_config": 3, "sts_segments": 2, "sts_segment_length": 256, **SEED_A}, "", 0, "5d7e35cadc76c2c7949c58cc0a95bdcadf3ca46e1c49258441c290605bd2d2d4"),
    "hprf_27b": ({"code_index": 25, "psr": 32, "sfd": 2, "mean_prf_mhz": 124.8, "sts_config": 3, "sts_segments": 4, "sts_segment_length": 64, **SEED_A}, "", 0, "f071d5f011a54bf60a8313422b32ee8effa65acbde0f6e15b09f48fd8ffc4fdf"),
    "hprf_30a": ({"code_index": 25, "psr": 16, "sfd": 1, "mean_prf_mhz": 124.8, "sts_config": 3, "sts_segments": 1, "sts_segment_length": 32, **SEED_A}, "", 0, "b3d43c9a54a9d5d9fd044469423460696d49cdae53beb8a124c93f908c818f4c"),
    "hprf_33c": ({"code_index": 25, "psr": 32, "sfd": 2, "mean_prf_mhz": 124.8, "sts_config": 2, "sts_segments": 1, "sts_segment_length": 256, **SEED_A}, "0xBABE..BABE", 20, "33cc6661abb8a8acf4c989c7ce280344e9eb10a4a291b2451a3ed1466ed5a7a4"),
    "hprf_35a": ({"code_index": 25, "psr": 32, "sfd": 2, "mean_prf_mhz": 249.6, "sts_config": 2, "sts_segments": 3, "sts_segment_length": 64, **SEED_A}, "0xBABE..BABE", 20, "96145d32bfe7cf58ed41293e145d25e09e4790460480d692619cc239bbb71dee"),
    "hprf_36c": ({"code_index": 25, "psr": 32, "sfd": 2, "mean_prf_mhz": 249.6, "sts_config": 2, "sts_segments": 1, "sts_segment_length": 32, "sts_gap_index": 3, "sts_extra_gap": 66, **SEED_A}, "0xBABE..BABE", 20, "2b21c983a5912cc878943f590237a255f90ba063ed5faa15bc4c85dd4d3e46f5"),
    "hprf_36e": ({"code_index": 25, "psr": 256, "sfd": 4, "mean_prf_mhz": 249.6, "sts_config": 2, "sts_segments": 4, "sts_segment_length": 256, **SEED_A}, "0xABAB..AB", 4095, "77e0538b0a2ee75c9c00b2ad1cb2ed14476b1be3b57af71cc397d8b13b9aba2c"),
}


def _published_psdu(pattern: str, length: int) -> bytes:
    if pattern == "0xBABE..BABE+CRC16":
        body = (b"\xba\xbe" * length)[: length - 2]
        return body + fcs16(body)
    return {"0xBABE..BABE": b"\xba\xbe", "0xABAB..AB": b"\xab", "": b""}[pattern] * length


@pytest.mark.parametrize("name", _IEEE_PACKETS)
def test_ieee_802_15_4z_packet_vectors(name):
    kwargs, pattern, length, digest = _IEEE_PACKETS[name]
    chips, _ = frame_chips(HrpConfig(ranging=False, **kwargs), _published_psdu(pattern, length)[:length])
    assert hashlib.sha256(chips.tobytes()).hexdigest() == digest


def test_aes_and_sts_generator_vectors():
    """FIPS-197 appendix C.1 and the STS bits of IEEE 802.15.4z annex G."""
    block = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8)[None]
    assert aes128_encrypt(bytes(range(16)), block).tobytes().hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    pulses = sts_pulses(SEED_B["sts_key"], SEED_B["sts_v"], 256)
    text = f"{int('7AA6F63EF917AE47115EB6FE3B5A579141DA0C7503566357EBF38B2C12BB3E92', 16):0256b}"
    np.testing.assert_array_equal(pulses, [1 - 2 * int(b) for b in text])
    later = sts_pulses(SEED_B["sts_key"], advance_v(SEED_B["sts_v"], 1), 128)
    np.testing.assert_array_equal(later, pulses[128:])
    wrapped = advance_v(bytes(12) + b"\xff" * 4, 1)
    assert wrapped == bytes(16)  # only the 32-bit counter part increments


@pytest.mark.parametrize("index", PREAMBLE_CODES)
def test_preamble_codes_have_perfect_periodic_autocorrelation(index):
    code = preamble_code(index).astype(np.int64)
    acf = np.array([code @ np.roll(code, k) for k in range(code.size)])
    assert acf[0] == {31: 16, 127: 64, 91: 81}[code.size]
    assert not np.any(acf[1:])


def test_sfd_and_scrambler():
    assert [sfd_sequence(s).size for s in SFD_SEQUENCES] == [8, 4, 8, 16, 32, 64]
    np.testing.assert_array_equal(sfd_sequence(0), [0, 1, 0, -1, 1, 0, 0, -1])
    np.testing.assert_array_equal(scrambler_bits(6, 16), [int(c) for c in "0010011101101110"])  # worked example in 16.3.2
    bits = scrambler_bits(9, 2 * 32767)
    np.testing.assert_array_equal(bits[:32767], bits[32767:])  # maximal length x^15 + x^14 + 1
    assert bits[:32767].sum() == 16384


def test_fcs_example_and_reed_solomon_correction():
    assert bits_to_bytes(np.array([int(c) for c in "0010011110011110"], dtype=np.uint8)) == fcs16(bytes([0x02, 0x00, 0x6A]))
    rng = np.random.default_rng(1)
    for size in (160, 330, 700):
        info = rng.integers(0, 2, size, dtype=np.uint8)
        coded = rs_encode(info)
        coded[rng.choice(200 // 12, 4, replace=False) * 12] ^= 1  # four symbols of the first block
        decoded, fixed = rs_decode(coded, size)
        assert fixed == 4
        np.testing.assert_array_equal(decoded, info)


def test_secded_corrects_one_and_detects_two_errors():
    info = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.uint8)
    word = np.concatenate([info, secded_parity(info)])
    for i in range(19):
        bad = word.copy()
        bad[i] ^= 1
        fixed, ok = secded_correct(bad)
        assert ok
        np.testing.assert_array_equal(fixed, word)
        for j in range(i + 1, 19):
            twice = bad.copy()
            twice[j] ^= 1
            assert not secded_correct(twice)[1]


@pytest.mark.parametrize(("polys", "k", "free_distance"), [(K3_POLYS, 3, 3), (K7_POLYS, 7, 10)])
def test_convolutional_codes_reach_their_free_distance(polys, k, free_distance):
    """133/171 has the published free distance 10; the K = 3 pair (D, 1 + D^2) gives 3, the weight of a lone 1."""
    weights = []
    for value in range(1, 256, 2):
        bits = np.array([value >> i & 1 for i in range(8)] + [0] * (k - 1), dtype=np.uint8)
        weights.append(int(sum(np.sum(a) for a in conv_encode(bits, polys, k))))
    assert min(weights) == free_distance
    rng = np.random.default_rng(0)
    bits = np.concatenate([rng.integers(0, 2, 200, dtype=np.uint8), np.zeros(k - 1, dtype=np.uint8)])
    a0, a1 = (1.0 - 2.0 * v + 0.5 * rng.normal(size=v.size) for v in conv_encode(bits, polys, k))
    np.testing.assert_array_equal(viterbi_decode(llr_to_metrics(a0, a1), polys, k), bits)


@pytest.mark.parametrize(
    ("kwargs", "prf", "mbps"),
    [
        ({"code_index": 3, "sfd": 0}, 15.6, 6.81),
        ({"code_index": 9, "data_rate_mbps": 0.85}, 62.4, 0.85),
        ({"code_index": 9}, 62.4, 6.81),
        ({"code_index": 9, "data_rate_mbps": 27.24}, 62.4, 27.24),
        ({"code_index": 25, "mean_prf_mhz": 124.8}, 124.8, 6.81),
        ({"code_index": 25, "mean_prf_mhz": 249.6}, 249.6, 27.24),
    ],
)
def test_mean_prf_and_data_rate_follow_from_the_frame(kwargs, prf, mbps):
    """Pulse density and field durations reproduce the rates tabulated in the standard (330 information bits per 378)."""
    psdu = bytes(82)  # 656 bits: two Reed-Solomon blocks
    chips, layout = frame_chips(HrpConfig(**kwargs), psdu)
    a, b = layout["psdu"]
    assert np.count_nonzero(chips[a:b]) / (b - a) * 499.2 == pytest.approx(prf, rel=1e-3)
    symbol_rate = (656 + 96) / ((b - a) / 499.2)
    assert symbol_rate * 330 / 378 == pytest.approx(mbps, rel=2e-3)


@pytest.mark.parametrize("osr", [2, 4])
def test_pulse_meets_correlation_and_spectrum_limits(osr):
    result = pulse_compliance(pulse_taps(osr), osr)
    assert result["compliant"]
    assert result["peak"] == pytest.approx(1.0, abs=1e-4)
    # Main lobe of the raised cosine (roll-off 0.5) above 0.8, solved numerically from its closed form.
    u = np.linspace(0, 0.9, 90001)
    rc = np.sinc(u) * np.cos(np.pi * u / 2) / (1 - u**2)
    width_ns = 2 * u[np.argmax(rc < 0.8)] / 0.4992
    assert result["main_lobe_ns"] == pytest.approx(width_ns, abs=0.13)
    assert not pulse_compliance(np.ones(2 * osr), osr)["compliant"]
    ringing = np.pad(pulse_taps(osr), (0, 4 * osr)) + 0.5 * np.pad(pulse_taps(osr), (4 * osr, 0))  # an echo four chips later
    echo = pulse_compliance(ringing, osr)
    assert echo["side_lobe"] == pytest.approx(0.5 / np.sqrt(1.25), abs=0.01)
    assert echo["transition_dbr"] < -10.0
    assert not echo["compliant"]


def test_emission_levels_of_known_signals():
    """A 1 ms tone puts all its power in 1 MHz; white noise spreads it; a short burst gains by averaging over 1 ms."""
    fs = 998.4e6
    n = round(1e-3 * fs)
    tone = np.exp(2j * np.pi * 30e6 * np.arange(n) / fs)
    levels = emission_levels(tone, fs, -10.0)
    assert levels["mean_dbm_mhz"] == pytest.approx(-10.0, abs=0.05)
    assert levels["peak_dbm_50mhz"] == pytest.approx(-10.0, abs=0.2)
    rng = np.random.default_rng(0)
    noise = emission_levels(rng.normal(size=n) + 1j * rng.normal(size=n), fs, -10.0)
    assert noise["mean_dbm_mhz"] == pytest.approx(-10.0 - 10 * np.log10(998.4), abs=1.0)  # largest of about 1000 bands
    short = emission_levels(tone[: n // 10], fs, -10.0)
    assert short["mean_dbm_mhz"] == pytest.approx(-20.0, abs=0.2)
    four = emission_levels(tone[: n // 10], fs, -10.0, period_s=0.25e-3)
    assert four["mean_dbm_mhz"] - short["mean_dbm_mhz"] == pytest.approx(10 * np.log10(4))
    frame = modulate(HrpConfig(sts_config=1), b"\x00" * 20)
    legal = emission_levels(frame.iq, fs, 0.0)
    again = emission_levels(frame.iq, fs, legal["max_eirp_dbm"])
    assert max(again["mean_dbm_mhz"] + 41.3, again["peak_dbm_50mhz"]) == pytest.approx(0.0, abs=1e-6)


def test_frame_iq_conventions():
    config = HrpConfig(sts_config=1)
    frame = modulate(config, bytes(20))
    assert np.mean(np.abs(frame.iq) ** 2) == pytest.approx(1.0, abs=1e-4)
    first = frame.layout["sfd"][1]
    assert first == (64 + 8) * 127 * 4
    data = modulate(HrpConfig(), bytes(20))
    start = data.layout["phr"][0]
    active = start + int(np.flatnonzero(data.chips[start:])[0])
    assert np.abs(data.iq[data.rmarker_sample + 2 * (active - start)]) > 0.5 * np.abs(data.iq).max()
    assert {c: CHANNELS[c].center_hz / 1e6 for c in (5, 6, 8, 9)} == {5: 6489.6, 6: 6988.8, 8: 7488.0, 9: 7987.2}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"channel": 7}, "channel"),
        ({"channel": 5, "code_index": 1}, "not assigned"),
        ({"code_index": 9, "psr": 128}, "PSR"),
        ({"code_index": 25, "mean_prf_mhz": 62.4}, "HPRF"),
        ({"data_rate_mbps": 1.0}, "rate"),
        ({"sts_config": 4}, "sts_config"),
        ({"channel": 5, "code_index": 3, "sts_config": 1}, "STS"),
        ({"sts_config": 1, "sts_key": b"short"}, "16 bytes"),
        ({"sts_extra_gap": 3}, "SP2"),
    ],
)
def test_undefined_formats_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        HrpConfig(**kwargs)


def test_payload_limits():
    with pytest.raises(ValueError, match="0-127"):
        frame_chips(HrpConfig(), bytes(128))
    with pytest.raises(ValueError, match="no PSDU"):
        frame_chips(HrpConfig(sts_config=3), b"\x00")
