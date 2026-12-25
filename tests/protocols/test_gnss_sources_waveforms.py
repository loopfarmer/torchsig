"""GNSS signal sources: chip-by-chip structure, exact timing, and recovery through the renderer by the reference receiver."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from torchsig.protocols.gnss import l1_constellation as gnss
from torchsig.protocols.gnss import nav_messages as nav
from torchsig.protocols.gnss.gps_l1ca import LNAVEphemeris, compute_sv_ecef_and_clock, generate_ca_bits
from torchsig.world.contracts import PathTrack, WaveformSource
from torchsig.world.epoch import SimEpoch
from torchsig.world.orbits.broadcast_ephemeris import GlonassEphemeris, KeplerEphemeris, SatelliteClock, SbasEphemeris, from_lnav
from torchsig.world.renderer import render_path

WEEK = 604_800
TOE = 2400 * WEEK + 7200
GPS = KeplerEphemeris(
    "G", 7, TOE, TOE, 5153.7, 0.018, 0.961, 1.25, -2.5, 3.1, delta_n_rad_s=4.4e-9, omega_dot_rad_s=-8.1e-9, af0_s=-3.21e-4, af1_ss=4.5e-12, af2_ss2=2.0**-55,
    group_delay_s={"L1CA": -5.1e-9, "L2C": -2.2e-9, "L5I": 3.3e-9}, iod=61,
)  # fmt: skip
GAL = replace(GPS, system="E", prn=11, sqrt_a_m05=5440.6, group_delay_s={"E1": -2e-9}, af2_ss2=0.0)
EPHEMERIS = {
    "GPS": GPS,
    "GAL": GAL,
    "BDS": replace(GPS, system="C", prn=24, toe_gps_s=TOE + 14, toc_gps_s=TOE + 14, sqrt_a_m05=5282.6, group_delay_s={"B1I": 4.4e-9}, af2_ss2=0.0),
    "GLO": GlonassEphemeris(3, TOE + 18, (10_148e3, 5_279e3, 22_808e3), (-643.0, 3052.0, -419.0), clock_bias_s=1e-5),
    "SBAS": SbasEphemeris(131, TOE, (-19_000e3, -37_600e3, 0.0)),
}
SBAS_L5 = replace(GPS, prn=131, sqrt_a_m05=6493.41, ecc=1e-4, i0_rad=1e-3, delta_n_rad_s=0.0, omega_dot_rad_s=0.0, af0_s=1e-7, af2_ss2=0.0)
SIGNALS = tuple(gnss.GNSS_SIGNALS)


def satellite(signal: str) -> KeplerEphemeris | GlonassEphemeris | SbasEphemeris:
    return SBAS_L5 if signal == "SBAS_L5" else EPHEMERIS[gnss.GNSS_SIGNALS[signal].system]


def build(signal: str, rate: float, gps_seconds: int = TOE + 600, **kwargs) -> gnss.GNSSSignalSource:
    eph = satellite(signal)
    if "message" not in kwargs:
        kwargs["ephemeris"] = eph
    return gnss.gnss_signal_source(signal, eph.prn, sample_rate_hz=rate, gps_seconds=gps_seconds, **kwargs)


# --- structure ---------------------------------------------------------------------------------------------------------------
class Scrambled:
    """Arbitrary but computable data symbols."""

    def symbols(self, first: int, count: int) -> np.ndarray:
        k = np.arange(first, first + count, dtype=np.uint64)
        return 1 - 2 * ((k * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(63)).astype(np.int8)


def levels(text: str) -> np.ndarray:
    return np.array([1 - 2 * int(c) for c in text])


# Table 7 of the Galileo OS SIS ICD 2.0: k in exp(j k pi/4), one row per eighth of a sub-carrier period. The columns count up
# in binary (-1 first) through E5a-I, E5b-I, E5a-Q, E5b-Q.
ALTBOC = np.array([[int(k) for k in row.split()] for row in (
    "5 4 4 3 6 3 1 2 6 5 7 2 7 8 8 1", "5 4 8 3 2 3 1 2 6 5 7 6 7 4 8 1", "1 4 8 7 2 3 1 2 6 5 7 6 3 4 8 5", "1 8 8 7 2 3 1 6 2 5 7 6 3 4 4 5",
    "1 8 8 7 2 7 5 6 2 1 3 6 3 4 4 5", "1 8 4 7 6 7 5 6 2 1 3 2 3 8 4 5", "5 8 4 3 6 7 5 6 2 1 3 2 7 8 4 1", "5 4 4 3 6 7 5 2 6 1 3 2 7 8 8 1",
)])  # fmt: skip


def textbook(signal: str, prn: int, n: np.ndarray, steps_per_chip: int) -> np.ndarray:
    """The interface document's signal definition at table step ``n`` counted from system time zero."""
    c = n // steps_per_chip  # absolute chip number
    phase = (n % steps_per_chip + 0.5) / steps_per_chip  # position within the chip

    def code(chips: np.ndarray) -> np.ndarray:
        return chips[c % chips.size]

    def second(chips: str, chips_per_period: int) -> np.ndarray:
        s = levels(chips)
        return s[c // chips_per_period % s.size]

    def data(chips_per_symbol: int, message: object = None) -> np.ndarray:
        k = c // chips_per_symbol
        return (message or Scrambled()).symbols(int(k[0]), int(k[-1] - k[0]) + 1)[k - k[0]]

    def l1c() -> np.ndarray:
        tmboc = np.where(np.isin(c % 10_230 % 33, (0, 4, 6, 29)), boc6, boc1)
        pilot = code(gnss.gps_l1c_code(prn, "P")) * gnss.gps_l1c_overlay(prn)[c // 10_230 % 1800] * tmboc
        return 0.5 * code(gnss.gps_l1c_code(prn, "D")) * data(10_230) * boc1 + np.sqrt(0.75) * pilot

    def e1() -> np.ndarray:
        a, b = np.sqrt(10 / 11), np.sqrt(1 / 11)
        e_b = code(gnss.galileo_e1_code(prn, "B")) * data(4092)
        e_c = code(gnss.galileo_e1_code(prn, "C")) * second(f"{0x380AD90:028b}"[:25], 4092)  # 28 bits, the last three are padding
        return (e_b * (a * boc1 + b * boc6) - e_c * (a * boc1 - b * boc6)) / np.sqrt(2)

    def e5(x: str) -> np.ndarray:
        chips = gnss.galileo_e5_secondary(prn, x)
        return code(gnss.galileo_e5_code(prn, x)) * chips[c // 10_230 % chips.size]

    def altboc() -> np.ndarray:
        a_i, b_i = e5("aI") * data(204_600, nav.FNAVMessage(GAL)), e5("bI") * data(40_920, nav.INAVMessage(GAL, "E5B"))
        column = 8 * (a_i > 0) + 4 * (b_i > 0) + 2 * (e5("aQ") > 0) + (e5("bQ") > 0)
        return np.exp(0.25j * np.pi * ALTBOC[n % 8, column])  # 12 steps per chip, 8 per sub-carrier period

    boc1, boc6 = (np.sign(np.sin(2 * np.pi * m * phase)) for m in (1, 6))
    nh20, r = "00000100110101001110", np.sqrt(0.5)
    definition = {
        "GPS_L1CA": lambda: code(1 - 2.0 * generate_ca_bits(prn)) * data(20_460),
        "GPS_L1C": l1c,
        # Odd-numbered (first) chips are CM with data, even-numbered ones CL.
        "GPS_L2C": lambda: np.where(c % 2 == 0, gnss.gps_l2c_code(prn, "CM")[c // 2 % 10_230] * data(20_460), gnss.gps_l2c_code(prn, "CL")[c // 2 % 767_250]),
        "GPS_L5": lambda: r * (code(gnss.gps_l5_code(prn, "I")) * second("0000110101", 10_230) * data(102_300) - 1j * code(gnss.gps_l5_code(prn, "Q")) * second(nh20, 10_230)),
        "GAL_E1": e1,
        "GAL_E5A": lambda: r * (e5("aI") * data(204_600) + 1j * e5("aQ")),
        "GAL_E5B": lambda: r * (e5("bI") * data(40_920) + 1j * e5("bQ")),
        "GAL_E5": altboc,
        "BDS_B1I": lambda: code(gnss.beidou_b1i_code(prn)) * second(nh20, 2046) * data(40_920),
        "BDS_B2A": lambda: (
            r * (code(gnss.beidou_b2a_code(prn, "D")) * second("00010", 10_230) * data(51_150) + 1j * code(gnss.beidou_b2a_code(prn, "P")) * gnss.beidou_b2a_pilot_secondary(prn)[c // 10_230 % 100])
        ),
        "GLO_L1OF": lambda: code(gnss.glonass_st_code()) * data(5110),
        "SBAS_L1": lambda: code(gnss.sbas_l1_code(prn)) * data(2046),
        "SBAS_L5": lambda: code(gnss.gps_l5_code(prn, "I")) * second("01", 10_230) * data(20_460),  # Manchester: 0 is sent as 0, 1
    }
    return definition[signal]()


@pytest.mark.parametrize("signal", SIGNALS)
def test_every_step_follows_the_interface_document(signal: str) -> None:
    """Sampling twice per table step puts every odd sample wholly inside one step, where the signal is constant."""
    kwargs = {} if signal == "GAL_E5" else {"message": Scrambled()}
    step_rate = build(signal, 60e6, **kwargs).step_rate_hz
    source = build(signal, 2.0 * step_rate, **kwargs)
    steps_per_chip = 1 if signal == "GPS_L2C" else round(step_rate / gnss.GNSS_SIGNALS[signal].chip_rate_hz)
    offset = {"BDS": -14, "GLO": 10_800 - 18}.get(signal[:3], 0)  # system time minus GPS time
    start = int(0.7371 * step_rate)
    n = (TOE + 600 + offset) * step_rate + np.arange(start, start + min(3 * 12 * 10_230, step_rate // 8), dtype=np.int64)
    got = source.read(2 * start + 1, 2 * n.size)[::2]
    assert np.abs(got - textbook(signal, satellite(signal).prn, n, steps_per_chip)).max() < 1e-6


@pytest.mark.parametrize("signal", SIGNALS)
def test_random_access_and_exact_time(signal: str) -> None:
    rate = round(1.0371 * gnss.GNSS_SIGNALS[signal].min_rate_hz)
    source = build(signal, rate)
    assert isinstance(source, WaveformSource)
    whole = source.read(-40_000, 90_000)
    assert whole.dtype == np.complex64
    parts = [source.read(a, b - a) for a, b in ((-40_000, -39_999), (-39_999, -7), (-7, 32_768), (32_768, 50_000))]
    assert np.array_equal(np.concatenate(parts), whole)
    assert 0.55 < np.mean(np.abs(whole) ** 2) < 1.02  # unit power less the part outside the sampled band
    hour = 3600 * rate  # whole samples: an hour later is the same as a scene that starts an hour later
    assert np.array_equal(source.read(hour + 5, 2000), build(signal, rate, TOE + 4200).read(5, 2000))


# --- through the renderer ----------------------------------------------------------------------------------------------------
def received(source: gnss.GNSSSignalSource, rate: float, count: int, delay_s: float, delay_rate: float, *, center_hz: float | None = None) -> np.ndarray:
    t = np.linspace(-0.1, count / rate + 0.1, 8)
    track = PathTrack("los", "p", t, delay_s + delay_rate * t, np.ones(t.size))
    return render_path(source, track, tx_carrier_hz=source.carrier_hz, rx_center_hz=center_hz or source.carrier_hz, rx_rate_hz=rate, start_index=0, num_samples=count)[0]


def follow(iq: np.ndarray, rate: float, signal: str, prn: int, doppler_hz: float) -> dict[str, np.ndarray]:
    """Acquire from a coarse grid around zero Doppler and track."""
    period = gnss.GNSS_SIGNALS[signal].code_period_s
    step = 0.4 / period
    grid = np.arange(np.floor((doppler_hz - 3 * step) / step), 4 + np.floor(doppler_hz / step)) * step
    found = gnss.acquire_gnss(iq, rate, signal, prn, doppler_grid_hz=grid, noncoherent=4)
    assert abs(found["doppler_hz"] - doppler_hz) <= step
    return gnss.track_gnss(iq, rate, signal, prn, delay_s=found["delay_s"], doppler_hz=found["doppler_hz"], dll_bandwidth_hz=4.0)


@pytest.mark.parametrize("signal", SIGNALS)
def test_acquired_delay_is_unbiased_between_samples(signal: str) -> None:
    """Noise-free signals late by a known fraction of a sample, at rates that are and are not multiples of the chip rate."""
    spec, fine, whole = gnss.GNSS_SIGNALS[signal], 11, 37  # the mean of 11 short intervals is one sample at the wanted time
    for ratio in (1.0, 1.0371, 1.25):
        rate = round(ratio * spec.min_rate_hz)
        count = int(3 * spec.code_period_s * rate) + 6
        source = build(signal, fine * rate)
        for part in (0, 3, 8):
            iq = source.read(-whole * fine - part - fine // 2, count * fine).reshape(count, fine).mean(axis=1)
            found = gnss.acquire_gnss(iq, rate, signal, satellite(signal).prn, doppler_grid_hz=np.zeros(1), noncoherent=2)
            exact = ratio == 1.0 and signal != "GAL_E5"  # whole samples per table step or chip: a true triangle
            assert found["delay_s"] * rate == pytest.approx(whole + part / fine, abs=0.02 if exact else 0.1), (rate, part)


@pytest.mark.parametrize("signal", SIGNALS)
def test_receiver_recovers_delay_doppler_and_symbols(signal: str) -> None:
    spec = gnss.GNSS_SIGNALS[signal]
    rate = 1.0971 * spec.min_rate_hz
    periods = {2e-2: 110, 1e-2: 120, 4e-3: 180, 1e-3: 260}[spec.code_period_s]
    source = build(signal, rate)
    delay, delay_rate = 0.0712345678, -1.7e-6
    out = follow(received(source, rate, int(periods * spec.code_period_s * rate), delay, delay_rate), rate, signal, satellite(signal).prn, -spec.carrier_hz * delay_rate)
    use = slice(periods // 2, None)
    arrival = out["delay_s"][use]
    emitted = arrival - (delay + delay_rate * arrival)  # satellite time of each code epoch, seconds after the scene start
    index = np.rint(emitted / spec.code_period_s)
    tolerance = 0.15 if signal == "GPS_L2C" else 0.02  # chips; the interleaved CL chips are self-noise for a CM-only receiver
    assert np.abs(emitted - index * spec.code_period_s).max() * spec.chip_rate_hz < tolerance
    assert np.mean(out["doppler_hz"][use]) == pytest.approx(-spec.carrier_hz * delay_rate, abs=0.4)
    # The data symbols are those of the message at that satellite time, up to the sign no Costas loop can know.
    second = index.astype(np.int64) + round(source.system_seconds / spec.code_period_s)
    sent = np.array([source.components[0].period_factors(int(k), 1)[0] for k in second])
    seen = np.sign(out["prompt"][use].real)
    assert abs(np.sum(seen * sent)) == seen.size
    settled = out["prompt"][-periods // 5 :]
    assert np.abs(settled.imag).max() < 0.1 * np.abs(settled.real).min()


def test_code_tracking_is_not_blind_between_samples() -> None:
    """At exactly two samples per chip, a replica that is merely sampled cannot see errors below half a chip (147 m)."""
    rate, delay, delay_rate = 2.046e6, 0.0777, 2.1e-6
    out = follow(received(build("GPS_L1CA", rate), rate, int(2.5 * rate), delay, delay_rate), rate, "GPS_L1CA", GPS.prn, -1575.42e6 * delay_rate)
    arrival = out["delay_s"][600:]
    emitted = arrival - (delay + delay_rate * arrival)
    assert np.abs(emitted - np.rint(emitted * 1e3) * 1e-3).max() * 299_792_458.0 < 5.0


@pytest.mark.parametrize(("signal", "side"), [("GAL_E5A", -1), ("GAL_E5B", 1)])
def test_a_single_band_receiver_hears_its_half_of_altboc(signal: str, side: int) -> None:
    """The E5 signal of a satellite seen at the E5a or E5b carrier carries that band's codes, secondary codes and message."""
    rate, count = 22.4e6, int(0.12 * 22.4e6)
    centre = gnss.gnss_carrier_hz(signal)
    assert centre == gnss.gnss_carrier_hz("GAL_E5") + side * 15.345e6
    iq = received(build("GAL_E5", 57.3e6), rate, count, 0.0712345678, 0.0, center_hz=centre)
    out = follow(iq, rate, signal, GAL.prn, 0.0)
    emitted = out["delay_s"][60:] - 0.0712345678
    index = np.rint(emitted * 1e3).astype(np.int64)
    assert np.abs(emitted - index * 1e-3).max() * 10.23e6 < 0.05
    alone = build(signal, rate).components[0]
    sent = np.array([alone.period_factors(int(k) + 1000 * (TOE + 600), 1)[0] for k in index])
    assert abs(np.sum(np.sign(out["prompt"][60:].real) * sent)) == sent.size


# --- satellite clock ---------------------------------------------------------------------------------------------------------
def test_clock_model_matches_the_broadcast_clock() -> None:
    start = TOE + 1800
    t = np.linspace(-300.0, 300.0, 13)
    for signal in (None, "L1CA", "L5I"):
        exact = SatelliteClock(GPS, SimEpoch(start), signal=signal)
        model = gnss.broadcast_clock_model(GPS, start, signal=signal)
        assert np.abs(model.error_s(t) - exact.error_s(t)).max() < 3e-12
        assert np.abs(model.rate(t) - exact.rate(t)).max() < 1e-13
    # The emitter's own ephemeris class, through its separate implementation of the user algorithm.
    lnav = LNAVEphemeris(9, 2400, 40, 40, 7184.0, 7200.0, af0_s=1e-5, tgd_s=2.0**-30, ecc=0.01)
    model = gnss.broadcast_clock_model(lnav, start)
    assert np.abs(model.error_s(t) - [compute_sv_ecef_and_clock(lnav, start + x)[1] for x in t]).max() < 3e-12
    assert np.abs(model.error_s(t) - gnss.broadcast_clock_model(from_lnav(lnav), start, signal="L1CA").error_s(t)).max() < 1e-13


# --- refusals ----------------------------------------------------------------------------------------------------------------
def test_wrong_requests_are_refused() -> None:
    def make(signal: str = "GPS_L1CA", prn: int = 7, rate: float = 3e6, start: float = TOE, **kwargs) -> gnss.GNSSSignalSource:
        return gnss.gnss_signal_source(signal, prn, sample_rate_hz=rate, gps_seconds=start, **kwargs)

    with pytest.raises(ValueError, match="samples/s"):
        make(rate=1.5e6)
    with pytest.raises(ValueError, match="whole number"):
        make(start=TOE + 0.5)
    with pytest.raises(ValueError, match="does not belong"):
        make(prn=8, ephemeris=GPS)
    with pytest.raises(ValueError, match="does not belong"):
        make("GAL_E1", 7, 6e6, ephemeris=GPS)
    with pytest.raises(ValueError, match="unknown GNSS signal"):
        make("GPS_L1P")
    with pytest.raises(ValueError, match="two messages"):
        make("GAL_E5", 11, 60e6, message=Scrambled())
    with pytest.raises(ValueError, match=r"6\.\.58"):
        make("BDS_B1I", 3, 5e6)
    with pytest.raises(ValueError, match="need at least"):
        gnss.acquire_gnss(np.zeros(100), 3e6, "GPS_L1CA", 7, doppler_grid_hz=np.zeros(1))
