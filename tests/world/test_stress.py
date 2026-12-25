"""Every hard case hurts its reference receiver by about as much as theory says, and its benign twin does not."""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from torchsig.protocols.gnss.l1_constellation import acquire_gnss
from torchsig.protocols.spread_spectrum import dsss_receiver
from torchsig.world.stress import HARD_CASES, HardCase, hard_case


@cache
def run(name: str) -> tuple[HardCase, float, float]:
    case = hard_case(name)
    return case, *case.compare().values()


# name: (best and worst value allowed for the control, then for the stressed scene)
BOUNDS = {
    "pulsed_l5": ((22.0, 24.0), (8.0, 11.5)),
    "swept_l1_interference": ((21.0, 22.2), (4.5, 6.5)),
    "aircraft_shadow": ((0.0, 1.0), (16.0, 23.0)),
    "equatorial_scintillation": ((0.0, 1.0), (7.5, 11.0)),
    "low_orbit_chirp": ((-0.1, 0.1), (5.5, 8.0)),
    "ducted_cochannel": ((45.0, 54.0), (-4.0, 2.0)),
    "strong_neighbours": ((25.0, 38.0), (-33.0, -28.0)),
    "near_far": ((0.0, 0.0), (0.42, 0.52)),
    "hop_follower": ((0.0, 0.0), (0.2, 0.35)),
    "message_garble": ((2.0, 2.0), (0.0, 1.0)),
    "collinear_receivers": ((1.0, 60.0), (10e3, 14e3)),
    "blocked_beacon": ((0.0, 0.04), (0.10, 0.20)),
    "folded_doppler": ((0.0, 1.0), (98.0, 102.0)),
}


def test_every_case_is_covered():
    assert set(BOUNDS) == set(HARD_CASES)
    assert all(f.__doc__ for f in HARD_CASES.values())
    with pytest.raises(KeyError, match="choose from"):
        hard_case("nothing")


@pytest.mark.parametrize("name", sorted(BOUNDS))
def test_difficulty_and_its_absence(name):
    case, control, stressed = run(name)
    for got, (lo, hi) in zip((control, stressed), BOUNDS[name], strict=True):
        assert lo <= got <= hi, (case.metric, control, stressed)
    assert (stressed > control) == case.higher_is_worse


def test_blanking_recovers_most_of_the_pulsed_l5_loss():
    case, control, stressed = run("pulsed_l5")
    cap = case.scene.capture("rx")
    x = cap.iq[0]
    hot = np.abs(x) > 3.0 * np.sqrt(cap.noise_power_w)
    hot = np.convolve(hot, np.ones(41), mode="same") > 0
    doppler = case.scene.truth(np.array([0.01])).links["sat", "rx"].apparent_doppler_hz
    found = acquire_gnss(np.where(hot, 0.0, x), cap.rate_hz, "GPS_L5", case.truth["prn"], doppler_grid_hz=doppler, noncoherent=10)
    assert 10 * np.log10(found["peak_to_mean"]) > 0.5 * (control + stressed)


def test_shadow_depth_matches_the_diffraction_truth():
    case, _, fade = run("aircraft_shadow")
    assert fade == pytest.approx(case.truth["peak_fade_db"], abs=8.0)  # noise fills the deepest part of the shadow
    track = case.scene.tracks("sat", "rx")[0]
    free = case.control.tracks("sat", "rx")[0]
    ratio = np.abs(track.gain) / np.median(np.abs(free.gain))
    assert -20 * np.log10(ratio.min()) == pytest.approx(case.truth["peak_fade_db"], abs=0.1)
    assert ratio.max() > 1.1  # the ripple outside the shadow exceeds the free level


def test_uncompensated_chirp_loss_matches_the_fresnel_integral():
    case, _, loss = run("low_orbit_chirp")
    t = np.linspace(0.0, 0.05, 20_001)
    chirp = np.exp(1j * np.pi * case.truth["doppler_rate_hz_s"] * t * t)
    best = max(abs(np.mean(chirp * np.exp(-2j * np.pi * f * t))) for f in np.linspace(-200.0, 200.0, 801))
    assert loss == pytest.approx(-20 * np.log10(best), abs=0.3)


def test_near_far_limit_follows_processing_gain():
    """At equal range the same receiver is error-free; the crossover is where the near user eats the processing gain."""
    milder = hard_case("near_far", near_m=450.0)  # 10.5 dB stronger, 14.9 dB processing gain
    rate = milder.measure(milder.scene)
    ratio = 10 ** (0.1 * (milder.truth["processing_gain_db"] - milder.truth["power_ratio_db"]))
    # Gaussian approximation, Eb/I0 = k * ratio: k = 1 for a random carrier phase between the users and half that when the
    # binary interferer happens to be in phase, times about 1.1 for the pulse shape
    low, high = (dsss_receiver.psk_ber(10 * np.log10(k * ratio), "dbpsk") for k in (1.6, 0.5))
    assert low <= rate <= high


def test_follower_errors_scale_with_the_exposed_part_of_the_dwell():
    for reaction in (2e-3, 8e-3):
        case = hard_case("hop_follower", reaction_s=reaction)
        assert case.measure(case.scene) == pytest.approx(0.47 * case.truth["exposed_fraction"], abs=0.06)


@pytest.mark.parametrize(
    ("name", "options", "match"),
    [
        ("strong_neighbours", {"spacing_hz": 200e3}, "overlap the weak channel"),
        ("message_garble", {"overlap_s": 200e-6}, "120 us"),
        ("message_garble", {"overlap_s": -1e-6}, "120 us"),
        ("equatorial_scintillation", {"duration_s": 0.1}, "capture of at least"),
    ],
)
def test_options_outside_the_case_are_refused(name, options, match):
    with pytest.raises(ValueError, match=match):
        hard_case(name, **options).compare()


def test_controls_stay_benign_away_from_the_default_options():
    """The control must not contain the difficulty, whatever the options."""
    for spacing in (300e3, 4e6 / 3.0):  # at a third of a fixed 4 MHz rate the upper product would fold onto the weak channel
        assert BOUNDS["strong_neighbours"][0][0] < (case := hard_case("strong_neighbours", spacing_hz=spacing)).measure(case.control) < 38.0
        assert case.measure(case.scene) < -20.0
    case = hard_case("hop_follower", hops=1)
    assert case.measure(case.control) == 0.0
    assert case.measure(case.scene) > 0.1
    fast = hard_case("equatorial_scintillation", tau0_s=0.05, duration_s=0.5)
    assert fast.measure(fast.scene) > 3.0
    gone = hard_case("ducted_cochannel", distant_km=2000.0)
    assert gone.compare() == {"control": np.inf, "stressed": np.inf}


def test_duct_and_its_control_share_the_air_near_the_ground():
    case, _, _ = run("ducted_cochannel")
    duct, plain = (next(e.profile for e in s.effects if hasattr(e, "profile")) for s in (case.scene, case.control))
    height = plain.height_m[0] + np.linspace(0.0, 90.0, 10)  # the trapping layer starts at 100 m
    np.testing.assert_allclose(np.interp(height, duct.height_m, duct.n_units), np.interp(height, plain.height_m, plain.n_units), atol=0.5)


def test_chirp_loss_at_ka_band_is_the_channel_not_the_receiver_filter():
    """At 40 GHz the shift exceeds the 200 kHz channel; a receiver tuned to it still loses only what the rate costs."""
    case = hard_case("low_orbit_chirp", carrier_hz=40e9)
    t = np.linspace(0.0, 0.05, 20_001)
    chirp = np.exp(1j * np.pi * case.truth["doppler_rate_hz_s"] * t * t)
    best = max(abs(np.mean(chirp * np.exp(-2j * np.pi * f * t))) for f in np.linspace(-600.0, 600.0, 1201))
    assert case.measure(case.scene) == pytest.approx(-20 * np.log10(best), abs=0.5)
