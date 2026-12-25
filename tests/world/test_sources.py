"""World sources: every existing stateful emitter, and pulsed or swept interference."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from torchsig.protocols.aviation.adsb import ADSB1090ESEmitter
from torchsig.protocols.cellular.lte_nr_ssb import NRSSBEmitter
from torchsig.protocols.iot.lora import LoRaCSSEmitter
from torchsig.protocols.maritime.ais import AISGMSKEmitter
from torchsig.world.contracts import WaveformSource
from torchsig.world.sources import ChirpRadarSource, EmitterSource, PulsePairSource, SweptToneSource

FS = 20e6


@pytest.mark.parametrize("emitter", [LoRaCSSEmitter, AISGMSKEmitter, ADSB1090ESEmitter, NRSSBEmitter])
def test_emitters_read_the_same_in_any_order_with_unit_power(emitter):
    a, b = (EmitterSource(emitter("x"), seed=4) for _ in range(2))
    assert isinstance(a, WaveformSource)
    n = 200_000
    whole = a.read(0, n)
    parts = {s: b.read(s, 50_000) for s in (150_000, 0, 100_000, 50_000)}
    np.testing.assert_array_equal(whole, np.concatenate([parts[s] for s in sorted(parts)]))
    p = np.abs(whole) ** 2
    assert p[p > 1e-3 * p.max()].mean() == pytest.approx(1.0, abs=0.1)
    assert not a.read(-10, 10).any()


@pytest.mark.parametrize("source", [PulsePairSource(FS, offset_hz=1e6), ChirpRadarSource(FS, pri_s=(1e-3, 1.3e-3), scan_s=0.5), SweptToneSource(FS, 4e6, offset_hz=-2e6)])
def test_generated_sources_do_not_depend_on_the_split(source):
    whole = source.read(12_345, 60_000)
    cuts = [0, 7, 20_001, 60_000]
    np.testing.assert_allclose(whole, np.concatenate([source.read(12_345 + a, b - a) for a, b in itertools.pairwise(cuts)]), atol=1e-6)


def test_continuous_sources_are_on_the_air_before_time_zero():
    """A satellite signal heard at time 0 was radiated up to 0.3 s earlier."""
    radar = ChirpRadarSource(FS, pri_s=(1e-3, 1.3e-3))
    period = round(2.3e-3 * FS)
    np.testing.assert_allclose(radar.read(-period, period), radar.read(0, period), atol=1e-6)
    np.testing.assert_allclose(np.abs(SweptToneSource(FS, 4e6).read(-500, 1000)), 1.0, atol=1e-6)
    assert np.abs(PulsePairSource(FS).read(-round(0.02 * FS), round(0.02 * FS))).max() > 0.9


def test_pulse_pairs_have_the_standard_shape_and_rate():
    src = PulsePairSource(FS, seed=1)
    pairs = sum(src.pair_times(k)[0].size for k in range(300))
    assert pairs / 3.0 == pytest.approx(2700.0, rel=0.03)
    t0 = src.pair_times(5)[0][3]
    env = np.abs(src.read(round(t0 * FS), 600))
    assert env.max() == pytest.approx(1.0, abs=0.01)
    peaks = [int(np.argmax(env[:300])), 300 + int(np.argmax(env[300:]))]
    assert np.diff(peaks)[0] / FS == pytest.approx(12e-6, abs=0.1e-6)
    assert np.count_nonzero(env[:300] > 0.5) / FS == pytest.approx(3.5e-6, abs=0.1e-6)


def test_radar_compresses_to_its_bandwidth_and_swept_tone_covers_its_width():
    radar = ChirpRadarSource(FS, pulse_s=50e-6, bandwidth_hz=5e6)
    pulse = radar.read(0, 1000)
    comp = np.abs(np.correlate(np.pad(pulse, 200), pulse, "valid"))
    assert np.count_nonzero(comp > comp.max() / np.sqrt(2)) / FS == pytest.approx(0.886 / 5e6, rel=0.3)
    assert np.abs(radar.read(1000, 19_000)).max() == 0.0
    f = np.diff(np.unwrap(np.angle(SweptToneSource(FS, 8e6).read(0, 200)))) * FS / (2 * np.pi)
    assert f.min() == pytest.approx(-4e6, rel=0.02)
    assert f.max() == pytest.approx(4e6, rel=0.02)


def test_sources_reject_settings_that_would_alias_or_blank_them():
    with pytest.raises(ValueError, match="fit inside"):
        SweptToneSource(FS, -1.5 * FS)  # a falling sweep as wide as this folds just as a rising one does
    for scan in ({"scan_s": 1.0, "beam_dwell_s": 0.0}, {"scan_s": -1.0}):
        with pytest.raises(ValueError, match="scan_s"):
            ChirpRadarSource(FS, **scan)


def test_search_radar_beam_dwell_is_its_half_power_width():
    radar = ChirpRadarSource(FS, pri_s=(1e-3,), scan_s=0.4, beam_dwell_s=0.03, first_look_s=0.1)
    power = [np.abs(radar.read(round(k * 1e-3 * FS) + 5, 1)[0]) ** 2 for k in (85, 100, 115, 485, 500, 515, 300)]
    np.testing.assert_allclose(power, [0.5, 1.0, 0.5, 0.5, 1.0, 0.5, 0.0], atol=1e-3)
