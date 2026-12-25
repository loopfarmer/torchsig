"""Tests for fractional-delay ChannelRenderer, shared ReceiverChain, moving links, and GeoDataset opt-in seam."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.geo.channels.analytical import AnalyticalChannelProvider, PlanarReflector
from torchsig.geo.channels.base import EndpointPose, SceneManifest
from torchsig.geo.channels.renderer import ChannelRenderer, StatefulFractionalDelayLine
from torchsig.geo.datasets import Receiver, TorchSigGeoDataset, Transmitter
from torchsig.geo.transforms import PathDelay, PathLoss
from torchsig.geo.types import GeoPoint
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import PowerPlane, watts_to_dbm
from torchsig.receivers.tx_stateful import StatefulTransmitterProfile
from torchsig.sessions.ledger import DuplicateEffectError
from torchsig.transforms.transforms import AWGN
from torchsig.transforms.transmitter_profile import TransmitterProfile
from torchsig.utils.defaults import TorchSigDefaults


def test_fractional_delay_phase_slope_and_20msps_echo_separation() -> None:
    fs = 20_000_000.0
    delay_line = StatefulFractionalDelayLine(fs, num_taps=63)
    # 5.544 ns excess delay (~0.11088 samples at 20 MS/s) from Sionna-RT-checks facade geometry
    tau_direct = 33.356407e-9
    tau_echo = 38.899923e-9

    # Multi-tone probe in [-6 MHz, +6 MHz] with df = 125 kHz so 2*pi*df*(latency+tau) < pi (no unwrap aliasing)
    n = 4096
    freqs = np.linspace(-6.0e6, 6.0e6, 97)
    t = np.arange(n, dtype=np.float64) / fs
    probe = np.sum([np.exp(2j * np.pi * f * t) for f in freqs], axis=0).astype(np.complex64)

    one_shot = StatefulFractionalDelayLine(fs, num_taps=63).apply_paths(probe, [tau_direct], [1.0 + 0.0j])
    chunker = StatefulFractionalDelayLine(fs, num_taps=63)
    chunked = np.concatenate([chunker.apply_paths(probe[i : i + 777], [tau_direct], [1.0 + 0.0j]) for i in range(0, n, 777)])
    assert float(np.max(np.abs(one_shot - chunked))) <= 1e-5

    # Phase-slope check against causal pipeline latency + tau_direct
    h_latency = delay_line.pipeline_latency_s
    tail = one_shot[1024:]
    t_tail = t[1024:]
    phases = []
    for f in freqs:
        corr = np.vdot(np.exp(2j * np.pi * f * t_tail), tail)
        phases.append(np.angle(corr))
    phases_unwrapped = np.unwrap(phases)
    slope, _ = np.polyfit(freqs, phases_unwrapped, 1)
    est_delay = -slope / (2.0 * np.pi) - h_latency
    assert abs(est_delay - tau_direct) < 2e-11  # sub-20 ps accuracy on 0.667-sample delay!

    # Echo notch check: direct (gain 1) + delayed echo (tau_echo - tau_direct = 5.544 ns, gain 0.9)
    n_imp = 256
    imp = np.zeros(n_imp, dtype=np.complex64)
    imp[64] = 1.0 + 0.0j
    resp = StatefulFractionalDelayLine(fs, num_taps=63).apply_paths(
        imp,
        [tau_direct, tau_echo],
        [1.0 + 0.0j, 0.9 * np.exp(-2j * np.pi * 2.4e9 * (tau_echo - tau_direct))],
    )
    # Spectrum exhibits smooth interference slope reflecting 5.544 ns (0.111 sample) delay difference
    spec = np.abs(np.fft.fft(resp))
    assert float(np.std(spec)) > 0.01


def test_analytical_provider_two_receiver_coherent_tdoa_and_weak_strong_compression() -> None:
    provider = AnalyticalChannelProvider(
        reflectors=(PlanarReflector(axis=2, coordinate_m=0.0, reflection_coeff=-0.7 + 0.0j),),
    )
    scene = SceneManifest(scene_id="two_rx_plane")
    tx = EndpointPose("tx0", (0.0, 0.0, 1.0))
    rx0 = EndpointPose("rx0", (10.0, 0.0, 1.0))
    rx1 = EndpointPose("rx1", (25.0, 0.0, 1.0))
    table = provider.solve(scene, [tx], [rx0, rx1], carrier_hz=2.4e9)

    d0, _ = table.link_taps("rx0", "tx0")
    d1, _ = table.link_taps("rx1", "tx0")
    assert abs((d1[0] - d0[0]) * 1e9 - 50.034615) < 1e-3

    # Weak GNSS-like tone + strong adjacent blocker burst through ONE shared ReceiverChain
    fs = 1_000_000.0
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs
    weak = np.sqrt(1e-13) * np.exp(2j * np.pi * 50_000.0 * t)  # -100 dBm
    strong_burst = np.zeros(n, dtype=np.complex128)
    strong_burst[1500:3000] = np.sqrt(1e-2) * np.exp(2j * np.pi * 200_000.0 * t[1500:3000])  # +10 dBm burst

    cfg = ReceiverConfig(
        receiver_id="rx_shared",
        center_freq_hz=1.57542e9,
        sample_rate_hz=fs,
        lna_gain_db=15.0,
        lna_p1db_dbm=-20.0,
        agc_enabled=True,
        adc_full_scale_dbm=0.0,
        adc_bits=12,
        seed=42,
    )
    out = ReceiverChain(cfg).process_components({"weak": weak, "strong": strong_burst})
    assert out.power_plane == PowerPlane.ADC_DBFS
    assert out.clipped_fraction > 0.0
    assert out.agc_gain_db_min < 0.0  # AGC backed off during strong burst before recovering in quiet tail
    assert out.agc_gain_db_final > out.agc_gain_db_min
    assert out.c_n0_estimates_dbhz["strong"] > out.c_n0_estimates_dbhz["weak"] + 90.0

    # Stateful TX profile keeps power calibrated (no auto_scale reset)
    prof = TransmitterProfile.sample("tx-test", np.random.default_rng(7), severity="mild")
    st_prof = StatefulTransmitterProfile(prof, sample_rate_hz=fs, carrier_freq_hz=2.4e9, seed=7)
    scaled_in = (np.sqrt(1e-3) * np.exp(2j * np.pi * 1000.0 * t)).astype(np.complex64)  # 0 dBm
    out_p1 = st_prof.apply(scaled_in[:2048], is_burst_start=True)
    out_p2 = st_prof.apply(scaled_in[2048:], is_burst_end=True)
    assert out_p1.shape == (2048,)
    assert out_p2.shape == (2048,)
    assert abs(watts_to_dbm(float(np.mean(np.abs(out_p1) ** 2)))) < 5.0


def test_moving_link_carrier_phase_stripped_matches_analytic_doppler() -> None:
    provider = AnalyticalChannelProvider()
    scene = SceneManifest("moving_los")
    fc = 2.4e9
    v_mps = 30.0
    fs = 100_000.0
    dur_s = 0.05
    kf_times = np.linspace(0.0, dur_s, 6)
    tables = [
        provider.solve(
            scene,
            [EndpointPose("tx0", (0.0, 0.0, 10.0))],
            [EndpointPose("rx0", (100.0 + v_mps * float(tk), 0.0, 10.0))],
            carrier_hz=fc,
            epoch_s=float(tk),
        )
        for tk in kf_times
    ]
    n = round(dur_s * fs)
    t_s = np.arange(n, dtype=np.float64) / fs
    tx_iq = np.ones(n, dtype=np.complex64)
    rx_iq = ChannelRenderer(fs).apply_moving(tx_iq, kf_times, tables, t_s, tx_id="tx0", rx_id="rx0")

    # Moving away (+v) => frequency shift -fc * v / c
    expected_doppler_hz = -fc * v_mps / 299_792_458.0
    tail = rx_iq[512:]
    dphi = np.angle(tail[1:] * np.conj(tail[:-1]))
    est_doppler_hz = float(np.median(dphi)) * fs / (2.0 * np.pi)
    assert abs(est_doppler_hz - expected_doppler_hz) < 1.0


def test_geo_dataset_physical_opt_in_and_duplicate_effect_rejection() -> None:
    meta = dict(TorchSigDefaults().default_dataset_metadata)
    tx_ds = TorchSigIterableDataset(metadata=meta, signal_generators=["bpsk"], seed=99)
    tx = Transmitter(tx_ds, GeoPoint(lat=35.0, lon=-140.0, alt=30.0), identifier="tx0")
    rx0 = Receiver(GeoPoint(lat=35.0, lon=-140.0001, alt=1.5), sample_rate=float(meta["sample_rate"]), identifier="rx0")
    rx1 = Receiver(GeoPoint(lat=35.0, lon=-140.0006, alt=1.5), sample_rate=float(meta["sample_rate"]), identifier="rx1")

    provider = AnalyticalChannelProvider()
    rx_chain = ReceiverChain(ReceiverConfig("rx_shared", center_freq_hz=2.4e9, sample_rate_hz=float(meta["sample_rate"]), seed=99))

    # Rejects duplicate legacy effects
    with pytest.raises(DuplicateEffectError, match="already owned"):
        TorchSigGeoDataset(
            transmitters=[tx],
            receivers=[rx0],
            channel_transforms=[PathLoss(model="free_space")],
            channel_provider=provider,
        )
    with pytest.raises(DuplicateEffectError, match="already owned"):
        TorchSigGeoDataset(
            transmitters=[tx],
            receivers=[rx0],
            channel_transforms=[PathDelay()],
            channel_provider=provider,
        )
    rx_bad = Receiver(GeoPoint(lat=35.0, lon=-140.0001, alt=1.5), sample_rate=float(meta["sample_rate"]), identifier="rx_bad", receiver_transforms=[AWGN(noise_power_db=-100.0)])
    with pytest.raises(DuplicateEffectError, match="already owned"):
        TorchSigGeoDataset(
            transmitters=[tx],
            receivers=[rx_bad],
            receiver_chain=rx_chain,
        )

    # Clean opt-in run generates tx once per frame across rx0 & rx1 cleanly
    geo_ds = TorchSigGeoDataset(
        transmitters=[tx],
        receivers=[rx0, rx1],
        channel_provider=provider,
        receiver_chain=rx_chain,
        carrier_freq_hz=2.4e9,
        emitter_power_dbm=20.0,
        seed=99,
    )
    it = iter(geo_ds)
    s0 = next(it)
    s1 = next(it)
    assert s0["rx_id"] == "rx0"
    assert s1["rx_id"] == "rx1"
    assert s0["power_plane"] == PowerPlane.ADC_DBFS.value


def test_geo_dataset_keeps_baseband_offsets_and_uses_the_receiver_carrier() -> None:
    """``center_freq`` is already in the IQ: the receiver must neither shift by it again nor take it for the RF carrier."""

    class Spy(AnalyticalChannelProvider):
        carriers: list[float] = []

        def solve(self, *args, carrier_hz, **kwargs):
            self.carriers.append(carrier_hz)
            return super().solve(*args, carrier_hz=carrier_hz, **kwargs)

    meta = dict(TorchSigDefaults().default_dataset_metadata)
    rate = float(meta["sample_rate"])
    rf = 2.4e9 + 0.2371 * rate  # not a multiple of the sample rate, so a wrong shift cannot alias back to zero
    tx = Transmitter(TorchSigIterableDataset(metadata=meta, signal_generators=["bpsk"], seed=5), GeoPoint(lat=35.0, lon=-140.0, alt=30.0), identifier="tx0")
    rx = Receiver(GeoPoint(lat=35.0, lon=-140.0003, alt=1.5), sample_rate=rate, identifier="rx0")
    chain = ReceiverChain(ReceiverConfig("rx", center_freq_hz=rf, sample_rate_hz=rate, seed=1))
    out = next(iter(TorchSigGeoDataset(transmitters=[tx], receivers=[rx], channel_provider=Spy(), receiver_chain=chain, emitter_power_dbm=20.0, seed=5)))
    assert Spy.carriers == [rf]
    (part,) = out.component_signals

    def centroid(iq):
        p = np.abs(np.fft.fft(iq)) ** 2
        p[p < 0.05 * p.max()] = 0.0
        return float(np.angle(np.sum(p * np.exp(2j * np.pi * np.fft.fftfreq(p.size)))) / (2 * np.pi) * rate)

    assert abs(centroid(out.data) - centroid(part.data)) < 0.01 * rate
