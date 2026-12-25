
"""Hop sequences, hopping transmitters and hopping receivers against theory, an ODE solver and the world renderer."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.special import ive
from scipy.stats import chisquare

from torchsig.protocols.spread_spectrum import fhss, hop_sequences
from torchsig.protocols.spread_spectrum import fhss_receiver as rx
from torchsig.protocols.spread_spectrum.codes import barker, bipolar
from torchsig.protocols.spread_spectrum.dsss_receiver import psk_ber
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack, WaveformSource
from torchsig.world.renderer import render_path


def noise(rng, n, power=1.0):
    return np.sqrt(0.5 * power) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def receive(source, delay_s, n, fs, center, *, rate=0.0, carrier=None):
    t = np.linspace(-1e-3, n / fs + 1e-3, 9)
    track = PathTrack("los", "p", t, delay_s + rate * t, np.ones(9, complex))
    return render_path(source, track, tx_carrier_hz=carrier or source.carrier_hz, rx_center_hz=center, rx_rate_hz=fs, start_index=0, num_samples=n)[0]


# --------------------------------------------------------------------------------------------------------------------- sequences


def test_lempel_greenberger_family_is_optimal():
    for degree, k in ((5, 2), (6, 3), (7, 3)):
        a, b = (hop_sequences.lempel_greenberger_sequence(degree, k, v) for v in (0, 3))
        auto = hop_sequences.hamming_correlation(a, a)[1:]
        assert auto.max() == (1 << (degree - k)) - 1 == hop_sequences.lempel_greenberger_bound(a.size, 1 << k)
        assert hop_sequences.hamming_correlation(a, b).max() == 1 << (degree - k)


def test_reed_solomon_sequences_coincide_at_most_degree_times():
    p = 31
    nets = [hop_sequences.reed_solomon_sequence(p, (c0, 1)) for c0 in range(p)]
    assert all(np.unique(s).size == p - 1 for s in nets)
    assert max(hop_sequences.hamming_correlation(nets[0], s).max() for s in nets[1:]) == 1
    quadratic = [hop_sequences.reed_solomon_sequence(p, c) for c in ((0, 1, 1), (3, 5, 1), (7, 2, 1))]
    assert max(hop_sequences.hamming_correlation(quadratic[i], quadratic[j]).max() for i in range(3) for j in range(i)) == 2


def test_costas_coset_and_adaptive_sequences():
    for p in (11, 23, 53):
        for shift in (0, 4):
            seq = hop_sequences.welch_costas_sequence(p, shift)
            np.testing.assert_array_equal(np.sort(seq), np.arange(p - 1))
            assert hop_sequences.costas_sidelobe(seq) == 1
    assert hop_sequences.costas_sidelobe(np.arange(10)) == 9
    base = hop_sequences.keyed_hop_sequence(3, 40, 20_000)
    assert chisquare(np.bincount(base, minlength=40)).pvalue > 1e-3
    assert not np.any(hop_sequences.coset_net(base, 40, 7) == hop_sequences.coset_net(base, 40, 8))
    used = np.r_[0:10, 25:40]
    remapped = hop_sequences.adaptive_remap(base, used)
    assert set(remapped) == set(used)
    np.testing.assert_array_equal(remapped[np.isin(base, used)], base[np.isin(base, used)])
    apart = hop_sequences.keyed_hop_sequence(3, 40, 20_000, min_separation=6)
    assert np.abs(np.diff(apart)).min() >= 6
    assert chisquare(np.bincount(apart, minlength=40)).pvalue > 1e-3
    blocks = hop_sequences.block_hop_sequence(1, 5, 8, 20, 4000) // 8
    assert np.all(blocks.reshape(-1, 20) == blocks[::20, None])
    assert np.all(np.diff(blocks[::20]) != 0)
    counts = np.bincount(hop_sequences.lfsr_hop_sequence(10, 50, 1023), minlength=50)
    assert np.ptp(counts) <= 1


# --------------------------------------------------------------------------------------------------------------------- transmitter


@pytest.mark.parametrize("damping", [0.3, 0.7, 0.95])
def test_synthesizer_transient_solves_the_loop_equation(damping):
    """Integrate theta'' = -2 z w theta' - w^2 theta numerically from the retune state."""
    synth = fhss.Synthesizer(natural_freq_hz=20e3, damping=damping)
    w, step, t = 2 * np.pi * 20e3, 5e6, np.linspace(0, 200e-6, 50)
    # loop: theta' = 2 pi step_state - 2 z w theta - w^2 integral(theta); the integrator starts at the old frequency
    sol = solve_ivp(lambda _, s: [2 * np.pi * step - 2 * damping * w * s[0] - w**2 * s[1], s[0]], (0, t[-1]), [0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(synth.phase_error(step, t), sol.y[0], atol=1e-4 * np.max(np.abs(sol.y[0])))
    slope = (2 * np.pi * step - 2 * damping * w * sol.y[0] - w**2 * sol.y[1]) / (2 * np.pi)
    np.testing.assert_allclose(synth.frequency_error(step, t), slope, atol=1e-4 * step)
    settle = float(synth.settling_time(step))
    late = np.linspace(settle, 3 * settle, 2000)
    assert np.max(np.abs(synth.frequency_error(step, late))) <= synth.tolerance_hz * (1 + 1e-9)
    assert np.max(np.abs(synth.frequency_error(step, np.linspace(0.6 * settle, settle, 2000)))) > synth.tolerance_hz


def test_oscillator_phase_models():
    """Coherent: every channel is a gated always-on carrier. Continuous: the phase is the running integral of frequency."""
    kw = {"slot_s": 100e-6, "symbols_per_hop": 8, "modulation": fhss.HopModulation("tone", 100e3), "guard_s": 10e-6, "carrier_hz": 0.0, "sample_rate_hz": 10e6}
    ch, seq = 1e3 * np.array([-3100.0, 700.0, 1900.0, 4213.0]), [0, 3, 1, 2, 3]
    t = np.arange(5000) / 10e6
    build = lambda phase: fhss.build_hopper(ch, seq, synthesizer=fhss.Synthesizer(phase=phase), seed=1, **kw)
    freq = ch[np.asarray(seq)[np.minimum((t / 100e-6 + 1e-9).astype(int), 4)]]
    on = np.abs(build("coherent").read(0, 5000)) > 0.5
    assert np.mean(on) == pytest.approx(0.8, abs=1e-3)
    np.testing.assert_allclose((build("coherent").read(0, 5000) * np.exp(-2j * np.pi * freq * t))[on], 1.0, atol=1e-5)
    integral = np.concatenate([[0.0], np.cumsum(freq[:-1])]) / 10e6
    np.testing.assert_allclose((build("continuous").read(0, 5000) * np.exp(-2j * np.pi * integral))[on], 1.0, atol=1e-5)
    loose = (build("random").read(0, 5000) * np.exp(-2j * np.pi * freq * t))[500::1000]
    assert np.std(np.angle(loose[np.abs(loose) > 0])) > 0.3


def test_one_oscillator_moves_carrier_and_clock_together():
    ffo = 40e-6
    kw = {"slot_s": 1e-3, "symbols_per_hop": 80, "modulation": fhss.HopModulation("tone", 100e3), "guard_s": 0.1e-3}
    w = fhss.build_hopper(np.array([2.40e9, 2.42e9]), np.tile([0, 1], 25), ffo=ffo, **kw)
    table = w.table()
    x = w.read(0, int(0.05 * w.sample_rate_hz)).astype(complex)
    for k in (0, 49):
        a, b = (int(table[f][k] * w.sample_rate_hz) + d for f, d in (("start_s", 2), ("stop_s", -2)))
        assert np.all(np.abs(x[a:b]) > 0.9)
        assert not x[a - 200 : a - 3].any()
        f = np.polyfit(np.arange(b - a) / w.sample_rate_hz, np.unwrap(np.angle(x[a:b])), 1)[0] / (2 * np.pi)
        assert f + w.carrier_hz == pytest.approx((2.40e9, 2.42e9)[k % 2] * (1 + ffo), abs=2.0)
    nominal = fhss.build_hopper(np.array([2.40e9, 2.42e9]), np.tile([0, 1], 25), **kw).table()
    np.testing.assert_allclose(nominal["start_s"] / table["start_s"], 1 + ffo, rtol=1e-12)


def test_spurs_ripple_ramp_and_jitter():
    kw = {"slot_s": 1e-3, "symbols_per_hop": 80, "modulation": fhss.HopModulation("tone", 100e3)}
    w = fhss.build_hopper(np.array([0.0]), [0], synthesizer=fhss.Synthesizer(spurs=((200e3, -40.0),)), carrier_hz=0.0, sample_rate_hz=2e6, **kw)
    x = w.read(0, 1600) * np.blackman(1600)
    level = lambda f: abs(np.sum(x * np.exp(-2j * np.pi * f / 2e6 * np.arange(1600))))
    for f in (-200e3, 200e3):
        assert 20 * np.log10(level(f) / level(0.0)) == pytest.approx(-40.0, abs=0.05)
    ch = 900e6 + 1e6 * np.arange(100)
    r = fhss.build_hopper(ch, np.arange(100), ripple_db=1.5, ripple_period_hz=40e6, **kw).table()
    gain = 20 * np.log10(r["amplitude"])
    assert gain.max() == pytest.approx(1.5, abs=0.02)
    np.testing.assert_allclose(gain[:60], gain[40:], atol=1e-6)
    j = fhss.build_hopper(ch, np.arange(100), ramp_s=20e-6, jitter_s=5e-6, seed=3, **kw)
    start = j.table()["start_s"] - 1e-3 * np.arange(100)
    assert np.std(start) == pytest.approx(5e-6, rel=0.2)
    ramp = np.abs(j.view(900e6, 1e6, 10e6).read(int(j.table()["start_s"][0] * 10e6), 260))
    assert ramp[100] == pytest.approx(0.5, abs=0.02)
    assert ramp[250] == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError):
        fhss.build_hopper(ch, np.arange(100), guard_s=0.3e-3, **kw)


@pytest.mark.parametrize("kind", fhss.HOP_MODULATIONS)
def test_hop_modulations_have_unit_power_and_stated_bandwidth(kind):
    mod = fhss.HopModulation(kind, 20e3, pilot_symbols=8 if "psk" in kind else 0, chirp_bits=4)
    w = fhss.build_hopper(np.array([0.0]), [0], slot_s=0.11, symbols_per_hop=2000, modulation=mod, carrier_hz=0.0, sample_rate_hz=2e6)
    x = w.read(2000, 190_000)
    assert np.mean(np.abs(x) ** 2) == pytest.approx(1.0, abs=0.04)
    psd = np.abs(np.fft.fft(x * np.hanning(x.size))) ** 2
    f = np.abs(np.fft.fftfreq(x.size, 1 / 2e6))
    assert psd[f <= 0.5 * mod.bandwidth_hz + 100.0].sum() > 0.95 * psd.sum()


def test_wide_hop_set_through_a_narrow_receiver():
    """A 200 MHz hop set seen by a 20 MHz receiver: the view renders the same IQ as the full-rate source."""
    plan = fhss.uniform_plan(225e6, 425e6, 400e3)
    seq = np.tile(np.r_[250, 3, 262, 498, 231, 275], 40)
    mod = fhss.HopModulation("gfsk", 200e3)
    synth = fhss.Synthesizer(phase="random", natural_freq_hz=150e3)
    w = fhss.build_hopper(plan.centers_hz, seq, slot_s=50e-6, symbols_per_hop=8, modulation=mod, guard_s=4e-6, ramp_s=1e-6, synthesizer=synth, seed=2)
    assert isinstance(w, WaveformSource)
    assert w.sample_rate_hz > 200e6
    center = plan.centers_hz[250] + 1.3e6
    view = w.view(center, 25e6)
    assert view.sample_rate_hz < 40e6
    assert set(view.hops["channel"]) == {250, 262, 231, 275}
    full = receive(w, 7.77e-6, 12_000, 20e6, center, rate=-1e-6)
    part = receive(view, 7.77e-6, 12_000, 20e6, center, rate=-1e-6)
    assert np.mean(np.abs(full) ** 2) > 0.2
    assert np.mean(np.abs(full - part) ** 2) < 1e-5 * np.mean(np.abs(full) ** 2)
    np.testing.assert_array_equal(np.concatenate([w.read(0, 9001), w.read(9001, 20_000)]), w.read(0, 29_001))
    table = w.table(center, 20e6)
    np.testing.assert_array_equal(table["in_band"], np.isin(seq, [250, 262, 231]) | (np.abs(plan.centers_hz[seq] - center) + 0.5 * mod.bandwidth_hz <= 10e6))
    with pytest.raises(ValueError):
        w.view(center, 25e6, 20e6)


def test_view_of_an_unsettled_synthesizer_has_no_aliases():
    """Hops still sweeping at key-up reach far outside the view; compare its in-band spectrum with a 1 GHz rendering."""
    plan = fhss.uniform_plan(225e6, 425e6, 400e3)
    seq = np.random.default_rng(0).integers(0, 500, 60)
    kw = {"slot_s": 50e-6, "symbols_per_hop": 8, "modulation": fhss.HopModulation("gfsk", 200e3), "guard_s": 4e-6}
    w = fhss.build_hopper(plan.centers_hz, seq, synthesizer=fhss.Synthesizer(natural_freq_hz=60e3), seed=2, sample_rate_hz=1e9, **kw)
    center = plan.centers_hz[250]
    spectra = []
    for source, rate in ((w, 1e9), (w.view(center, 25e6, 40e6), 40e6)):
        n = round(60 * 50e-6 * rate)
        f = np.fft.fftfreq(n, 1 / rate) + source.carrier_hz - center
        order = np.argsort(f)
        spectra.append((np.fft.fft(source.read(0, n)) / n)[order][np.abs(f[order]) < 12.49e6])
    full, part = spectra
    assert full.size == part.size
    assert np.sum(np.abs(full - part) ** 2) < 0.01 * np.sum(np.abs(full) ** 2)


def test_occupancy_against_a_sliding_window():
    """A second visit that starts just inside the window counts only for the part inside."""
    plan, mod = fhss.fcc_915_plan(50), fhss.HopModulation("gfsk", 50e3)
    kw = {"slot_s": 0.4, "modulation": mod, "jitter_s": 3e-3, "seed": 1}
    legal = fhss.build_hopper(plan.centers_hz, np.tile(np.arange(50), 3), symbols_per_hop=18_000, **kw).table()
    assert not fhss.check_fcc_15_247(legal, mod.bandwidth_hz, plan)
    early = legal.copy()
    early["start_s"][50:] -= 0.1  # every return is 0.1 s early: 0.36 + 0.1 s in the worst 20 s
    early["stop_s"][50:] -= 0.1
    on = np.zeros((50, 70_001))
    for row in early:
        on[row["channel"], round(row["start_s"] * 1e3) + 1 : round(row["stop_s"] * 1e3) + 1] = 1e-3
    total = np.cumsum(on, axis=1)
    worst = np.max(total[:, 20_000:] - total[:, :-20_000])
    message = fhss.check_fcc_15_247(early, mod.bandwidth_hz, plan)[0]
    assert float(message.split()[0]) == pytest.approx(worst, abs=2e-3)


def test_fcc_occupancy_rules():
    plan = fhss.fcc_915_plan(50)
    mod = fhss.HopModulation("gfsk", 50e3)
    build = lambda seq: fhss.build_hopper(plan.centers_hz, seq, slot_s=0.4, symbols_per_hop=19_000, modulation=mod).table()
    assert not fhss.check_fcc_15_247(build(np.tile(np.random.default_rng(0).permutation(50), 3)), mod.bandwidth_hz, plan)
    assert "on one channel" in fhss.check_fcc_15_247(build(hop_sequences.keyed_hop_sequence(1, 50, 150)), mod.bandwidth_hz, plan)[0]
    few = fhss.uniform_plan(902e6, 928e6, 1e6)
    assert "at least 50" in fhss.check_fcc_15_247(build(np.arange(26)), mod.bandwidth_hz, few)[0]
    assert fhss.ism_2400_plan().centers_hz[[0, -1]].tolist() == [2402e6, 2480e6]
    assert fhss.etsi_868_plan().centers_hz.size >= 47


# --------------------------------------------------------------------------------------------------------------------- demodulation


def _orthogonal_error(order, ebn0_db):
    """Symbol error of non-coherent M-ary orthogonal signalling by numerical integration (Proakis 5.4-46)."""
    a = np.sqrt(2 * np.log2(order) * 10 ** (ebn0_db / 10))
    f = lambda x: x * np.exp(-0.5 * (x - a) ** 2) * ive(0, a * x) * (-np.expm1((order - 1) * np.log1p(-np.exp(-0.5 * x * x))) if x > 0 else 1.0)
    return quad(f, 0, a + 12, limit=300, points=[a])[0]


def _hop_ber(modulation, ebn0_db, symbols, hops=60, observation=1):
    rs = modulation.symbol_rate_hz
    plan = fhss.uniform_plan(915e6, 916e6, 100e3)
    slot = (symbols + modulation.pilot_symbols + 12) / rs
    w = fhss.build_hopper(plan.centers_hz, hop_sequences.keyed_hop_sequence(1, 10, hops), slot_s=slot, symbols_per_hop=symbols, modulation=modulation, guard_s=4 / rs, ramp_s=2 / rs, seed=2)
    n = int(hops * slot * w.sample_rate_hz) + 1
    n0 = 1 / (rs * modulation.bits_per_symbol * 10 ** (ebn0_db / 10))
    y = w.read(0, n) + noise(np.random.default_rng(4), n, n0 * w.sample_rate_hz)
    out = rx.demodulate_hops(y, w.sample_rate_hz, w.carrier_hz, w.table(), modulation, observation=observation)
    assert all(b is not None for b in out)
    return np.mean(np.concatenate(out) != np.concatenate(w.bits))


def test_dehopped_fsk_and_chirp_error_rates():
    assert _hop_ber(fhss.HopModulation("2fsk", 20e3), 8.0, 300) == pytest.approx(0.5 * np.exp(-(10**0.8) / 2), rel=0.12)
    assert _orthogonal_error(2, 8.0) == pytest.approx(0.5 * np.exp(-(10**0.8) / 2), rel=1e-6)
    assert _hop_ber(fhss.HopModulation("4fsk", 10e3), 6.0, 200) == pytest.approx(2 / 3 * _orthogonal_error(4, 6.0), rel=0.2)
    assert _hop_ber(fhss.HopModulation("chirp", 500.0, chirp_bits=7), 3.0, 40) == pytest.approx(64 / 127 * _orthogonal_error(128, 3.0), rel=0.35)


def test_dehopped_psk_msk_and_hybrid_error_rates():
    """Pilot-aided QPSK loses only the pilot noise; block-detected MSK lies between coherent PSK and DPSK."""
    loss = 10 * np.log10(1 + 1 / 32)
    assert _hop_ber(fhss.HopModulation("qpsk", 20e3, pilot_symbols=32), 5.0, 200) == pytest.approx(float(psk_ber(5.0 - loss, "qpsk")), rel=0.2)
    hybrid = fhss.HopModulation("bpsk", 4e3, pilot_symbols=32, code=bipolar(barker(11)))
    assert hybrid.bandwidth_hz == pytest.approx(1.35 * 44e3)
    assert _hop_ber(hybrid, 4.0, 200, 40) == pytest.approx(float(psk_ber(4.0 - loss, "bpsk")), rel=0.2)
    msk = _hop_ber(fhss.HopModulation("msk", 20e3), 6.0, 300, observation=5)
    assert psk_ber(6.0, "bpsk") < msk < psk_ber(6.0, "dbpsk")
    for kind in ("gfsk", "4gfsk", "gmsk"):
        assert _hop_ber(fhss.HopModulation(kind, 20e3), 30.0, 200, 10, observation=3) == 0.0


def test_fast_hopping_and_time_hopping():
    """Five hops per symbol: majority voting beats a single jammed channel. Time hopping uses every position."""
    ch = 915e6 + 100e3 * np.arange(8)
    mod = fhss.HopModulation("2fsk", 20e3)
    w = fhss.build_hopper(ch, hop_sequences.keyed_hop_sequence(5, 8, 1000), slot_s=100e-6, symbols_per_hop=1, modulation=mod, guard_s=20e-6, hops_per_symbol=5, time_positions=4, seed=6)
    table = w.table()
    delay = table["start_s"] - table["tune_s"] - 20e-6
    np.testing.assert_allclose(np.unique(np.round(delay * 1e6, 6)), [0, 10, 20, 30], atol=1e-6)
    n = int(0.1 * w.sample_rate_hz)
    y = w.read(0, n) + 3.0 * np.exp(2j * np.pi * (ch[3] + 10e3 - w.carrier_hz) / w.sample_rate_hz * np.arange(n))
    votes = np.concatenate(rx.demodulate_hops(y, w.sample_rate_hz, w.carrier_hz, table, mod)).reshape(-1, 5)
    sent = np.array([b[0] for b in w.bits]).reshape(-1, 5)
    assert np.all(sent == sent[:, :1])
    assert np.mean(votes != sent) > 0.03
    assert np.mean((votes.sum(axis=1) > 2) != sent[:, 0]) < 0.05


# --------------------------------------------------------------------------------------------------------------------- networks


def test_network_collisions_match_theory():
    q, k, hops = 20, 12, 1500
    plan = fhss.uniform_plan(902e6, 904e6, 100e3)
    kw = {"slot_s": 10e-3, "symbols_per_hop": 160, "modulation": fhss.HopModulation("msk", 20e3), "guard_s": 1e-3}
    aligned = fhss.build_network(plan, k, hops, orthogonal=True, seed=3, **kw)
    assert not any(f.any() for f in aligned.collisions())
    free = fhss.build_network(plan, k, hops, orthogonal=False, seed=3, **kw)
    # on-time 0.8 of a slot: an interferer with uniform offset overlaps one hop (p = 0.4) or two (p = 0.6)
    clear = 0.4 * (1 - 1 / q) + 0.6 * (1 - 1 / q) ** 2
    assert np.mean([f[5:-5].mean() for f in free.collisions()]) == pytest.approx(1 - clear ** (k - 1), abs=0.03)
    x = free.read(1000, 500)
    np.testing.assert_allclose(x, sum(h.read(1000, 500) for h in free.hoppers), atol=1e-5)


def test_follower_hits_only_the_part_of_the_dwell_after_its_reaction_time():
    plan = fhss.uniform_plan(400e6, 410e6, 100e3)
    mod = fhss.HopModulation("2fsk", 20e3)
    victim = fhss.build_hopper(plan.centers_hz, hop_sequences.keyed_hop_sequence(1, 100, 40), slot_s=11e-3, symbols_per_hop=200, modulation=mod, guard_s=1e-3)
    chaser = fhss.follower_interferer(victim, reaction_s=4e-3, bandwidth_hz=60e3, seed=2)
    np.testing.assert_allclose(chaser.table()["start_s"], victim.table()["start_s"] + 4e-3, atol=1e-12)
    net = fhss.HopNetwork((victim, chaser), np.array([1.0, 3.0]))
    y = net.read(0, int(0.44 * net.sample_rate_hz))
    wrong = np.stack(rx.demodulate_hops(y, net.sample_rate_hz, net.carrier_hz, victim.table(), mod)) != np.stack(victim.bits)
    assert wrong[:, :78].mean() == 0.0
    assert wrong[:, 82:].mean() > 0.2
    with pytest.raises(ValueError):
        fhss.follower_interferer(victim, reaction_s=10.1e-3, bandwidth_hz=60e3, seed=2)


# --------------------------------------------------------------------------------------------------------------------- detection and sorting


def test_detector_is_quiet_on_noise():
    rng = np.random.default_rng(8)
    assert sum(rx.detect_hops(noise(rng, 200_000), 2e6, 0.0, resolution_hz=20e3, min_duration_s=0.3e-3).size for _ in range(10)) == 0


def test_detect_sort_and_characterise_three_hoppers():
    """100 MHz hop band, 20 MHz receiver, three unsynchronised hoppers with the same hop period."""
    plan = fhss.uniform_plan(900e6, 1000e6, 500e3)
    kw = {"slot_s": 5e-3, "symbols_per_hop": 400, "modulation": fhss.HopModulation("gfsk", 100e3), "guard_s": 0.4e-3, "ramp_s": 20e-6}
    net = fhss.build_network(plan, 3, 200, orthogonal=False, seed=4, **kw)
    offsets = np.array([3.0, -4.0, 8.0])
    net = fhss.HopNetwork(tuple(replace(h, ffo=1e-6 * f) for h, f in zip(net.hoppers, offsets)))
    fs, center, n = 24e6, 950e6, int(0.4 * 24e6)
    view = net.view(center, 20e6, fs)
    y = view.read(0, n) + noise(np.random.default_rng(9), n, fs / 100e3 / 10**1.8)
    hops = rx.detect_hops(y, fs, center, resolution_hz=50e3, min_duration_s=2e-3)
    truth = [h.table(center, 20e6) for h in net.hoppers]
    clash = net.collisions()
    truth = [t[t["in_band"] & (t["stop_s"] < 0.4) & ~c] for t, c in zip(truth, clash)]
    spacing, origin, index = rx.estimate_channel_raster(hops["carrier_hz"], min_spacing_hz=100e3, max_spacing_hz=2e6)
    assert spacing == pytest.approx(500e3, abs=100.0)
    assert (origin - 900.25e6) / 500e3 == pytest.approx(round((origin - 900.25e6) / 500e3), abs=0.02)
    assert index.max() <= 40
    labels, emitters = rx.sort_hops(hops, min_period_s=1e-3, max_period_s=20e-3, timing_tolerance_s=60e-6, raster=(500e3, 900.25e6), ppm_tolerance=2.5)
    assert len(emitters) == 3
    total = 0
    for i, t in enumerate(truth):
        near = [np.flatnonzero((np.abs(hops["start_s"] - r["start_s"]) < 0.1e-3) & (np.abs(hops["carrier_hz"] - r["carrier_hz"]) < 20e3)) for r in t]
        assert np.mean([k.size == 1 for k in near]) > 0.93
        rows = np.concatenate(near)
        assert np.median(hops["stop_s"][rows] - hops["start_s"][rows]) == pytest.approx(4.02e-3, abs=20e-6)  # half-power width
        own = np.bincount(labels[rows][labels[rows] >= 0]).argmax()
        assert np.mean(labels[rows] == own) > 0.93
        assert emitters[own].period_s == pytest.approx(5e-3, abs=2e-6)
        assert emitters[own].offset_ppm == pytest.approx(offsets[i], abs=0.7)
        total += rows.size
    assert abs(hops.size - total) <= 0.1 * total + 2 * sum(c.sum() for c in clash)
    alone = hops["start_s"][labels == 0]
    assert rx.estimate_hop_period(alone, min_period_s=1e-3, max_period_s=20e-3)[0] == pytest.approx(5e-3, abs=2e-6)


@pytest.mark.parametrize(
    "periods_ms,phases_ms",
    [((5.0, 5.0, 5.0), (1.0, 2.6, 0.3)), ((5.0, 7.3, 3.1), (1.0, 2.6, 0.3)), ((5.0, 5.0, 5.0), (1.0, 1.0, 1.0)), ((4.0,) * 5, (0.0, 0.9, 1.7, 2.2, 3.3)), ((4.0, 8.0), (0.0, 1.0))],
    ids=["same clock", "different clocks", "synchronous", "five emitters", "commensurate"],
)
def test_sorting_with_most_hops_out_of_band(periods_ms, phases_ms):
    """A quarter of the hops visible, 3 us and 300 Hz measurement noise, plus spurious detections on no clock."""
    for seed in range(4):
        rng, rows, owner = np.random.default_rng(seed), [], []
        for i, (period, phase) in enumerate(zip(periods_ms, phases_ms)):
            t = 1e-3 * (phase + period * np.flatnonzero(rng.random(int(1000 / period)) < 0.25))
            f = (900.25e6 + 0.5e6 * rng.integers(80, 120, t.size)) * (1 + 3e-6 * i) + rng.normal(0, 300.0, t.size)
            rows += [(a, a + 1e-3, b, 2e5, 10.0) for a, b in zip(t + rng.normal(0, 3e-6, t.size), f)]
            owner += [i] * t.size
        rows += [(a, a + 1e-3, 940e6 + 1e5 * a, 1e5, 3.0) for a in rng.uniform(0, 1, 5)]
        owner = np.array(owner + [-1] * 5)
        labels, emitters = rx.sort_hops(np.array(rows, dtype=rx.DETECTION_DTYPE), min_period_s=1e-3, max_period_s=20e-3, timing_tolerance_s=20e-6, raster=(500e3, 900.25e6))
        assert len(emitters) == len(periods_ms)
        for i, period in enumerate(periods_ms):
            own = np.bincount(labels[owner == i] + 1)[1:].argmax()
            assert np.mean(labels[owner == i] == own) > 0.85  # chance hits near another emitter's clock may go there
            assert emitters[own].period_s == pytest.approx(1e-3 * period, rel=1e-4)
    chance = np.zeros(60, dtype=rx.DETECTION_DTYPE)
    chance["start_s"], chance["carrier_hz"] = rng.uniform(0, 1, 60), 940e6
    assert not rx.sort_hops(chance, min_period_s=1e-3, max_period_s=20e-3, timing_tolerance_s=20e-6)[1]


def test_key_up_transient_separates_synthesizers():
    ch, seq = np.array([430e6, 430e6 + 2e6]), np.tile([0, 1], 10)
    measured, kw = [], {"slot_s": 5e-3, "symbols_per_hop": 80, "modulation": fhss.HopModulation("tone", 20e3), "guard_s": 0.3e-3}
    for f in (3e3, 30e3):
        w = fhss.build_hopper(ch, seq, synthesizer=fhss.Synthesizer(natural_freq_hz=f), **kw)
        y = w.read(0, int(0.1 * w.sample_rate_hz)) + noise(np.random.default_rng(1), int(0.1 * w.sample_rate_hz), 0.05)
        table = w.table()
        got = np.array([rx.hop_transient_hz(y, w.sample_rate_hz, w.carrier_hz, h, window_s=0.1e-3, bandwidth_hz=100e3) for h in table[1:]])
        t = np.linspace(0.3e-3, 0.4e-3, 400)
        want = [np.mean(w.synthesizer.frequency_error(h["previous_hz"] - h["carrier_hz"], t)) for h in table[1:]]
        np.testing.assert_allclose(got, want, atol=700.0 + 0.05 * np.max(np.abs(want)))
        measured.append(np.mean(np.abs(got)))
    assert measured[0] > 10 * measured[1]


# --------------------------------------------------------------------------------------------------------------------- delay


@pytest.fixture(scope="module")
def two_receivers():
    """30 hops over 90 MHz received by two wideband receivers; one capture per synthesiser type."""
    ch = 300e6 + 1e6 * np.arange(91)
    seq = np.r_[0, 90, np.random.default_rng(3).permutation(np.arange(1, 90))[:28]]
    out = {}
    for phase in ("continuous", "random"):
        w = fhss.build_hopper(
            ch, seq, slot_s=100e-6, symbols_per_hop=40, modulation=fhss.HopModulation("gfsk", 500e3), guard_s=10e-6, synthesizer=fhss.Synthesizer(phase=phase), sample_rate_hz=100e6, seed=7
        )
        n, rng = 300_000, np.random.default_rng(5)
        y = [receive(w, tau, n, 100e6, w.carrier_hz) + noise(rng, n, 5.0) for tau in (11.0e-6, 11.35791e-6)]
        out[phase] = (w, y)
    return out


@pytest.mark.parametrize("phase", ["continuous", "random"])
def test_time_difference_uses_the_whole_hop_span_for_any_transmitter_phase(two_receivers, phase):
    w, (a, b) = two_receivers[phase]
    table = w.table()
    d = rx.hop_delays(b, a, 100e6, w.carrier_hz, table, bandwidth_hz=1e6, max_delay_s=2e-6)
    single = d["delay_s"] - 0.35791e-6
    assert 1e-9 < np.std(single) < 40e-9
    mean = np.mean(d["delay_s"])
    wide = rx.synthetic_bandwidth_delay(d["carrier_hz"], d["phasor"], search_s=(mean - 0.1e-6, mean + 0.1e-6))
    assert wide.coherence > 0.9
    assert wide.sidelobe < 0.7
    assert wide.delay_s == pytest.approx(0.35791e-6, abs=0.15e-9)
    # a receiver that relocks at a random phase on every hop loses the synthetic bandwidth
    relock = np.exp(2j * np.pi * np.random.default_rng(1).random(d.size))
    assert rx.synthetic_bandwidth_delay(d["carrier_hz"], d["phasor"] * relock, search_s=(mean - 0.1e-6, mean + 0.1e-6)).coherence < 0.6


def test_hop_delays_with_a_coarse_delay_are_not_off_by_a_sample():
    """Hop edges on the sample grid: rounding must not move one capture by a sample against the other on some hops."""
    fs, ch = 20e6, 300e6 + 0.5e6 * np.arange(20)
    w = fhss.build_hopper(ch, np.tile(np.arange(20), 5), slot_s=100e-6, symbols_per_hop=40, modulation=fhss.HopModulation("gfsk", 500e3), guard_s=10e-6, sample_rate_hz=fs, seed=7)
    x = w.read(0, 220_000)
    for shift in (37, 1100):
        d = rx.hop_delays(np.concatenate([np.zeros(shift), x[:-shift]]), x, fs, w.carrier_hz, w.table(), bandwidth_hz=1e6, max_delay_s=1e-6, coarse_delay_s=shift / fs)
        np.testing.assert_allclose(d["delay_s"], shift / fs, atol=1e-10)
        # delayed samples, not a delayed carrier: the baseband phase of the hop offset is all that is left
        np.testing.assert_allclose(np.exp(1j * np.angle(d["phasor"])), np.exp(-2j * np.pi * (d["carrier_hz"] - w.carrier_hz) * shift / fs), atol=1e-2)


def test_time_of_arrival_needs_a_predictable_transmitter_phase(two_receivers):
    """Against a replica, a phase-continuous synthesiser gives the full span and a relocking one does not."""
    result = {}
    for phase, (w, (a, _)) in two_receivers.items():
        model = replace(w, hops=w.hops.copy())
        if phase == "random":
            model.hops["phase_rad"] = 0.0  # the receiver cannot know these
        replica = model.read(0, a.size)
        d = rx.hop_delays(a, replica, 100e6, w.carrier_hz, w.table(), bandwidth_hz=1e6, max_delay_s=1e-6, coarse_delay_s=11e-6)
        assert np.mean(d["delay_s"]) == pytest.approx(11.0e-6, abs=5e-9)
        result[phase] = rx.synthetic_bandwidth_delay(d["carrier_hz"], d["phasor"], search_s=(10.9e-6, 11.1e-6))
    assert result["continuous"].coherence > 0.95
    assert result["continuous"].delay_s == pytest.approx(11.0e-6, abs=0.1e-9)
    assert result["random"].coherence < 0.6


def test_synthetic_bandwidth_reaches_the_cramer_rao_bound():
    rng = np.random.default_rng(6)
    f = np.sort(rng.uniform(900e6, 1000e6, 40))
    snr, tau = 10.0, 3.21e-9
    z = np.exp(-2j * np.pi * f * tau) + noise(rng, (400 * 40), 1 / snr).reshape(400, 40)
    got = np.array([rx.synthetic_bandwidth_delay(f, row, search_s=(-15e-9, 15e-9)).delay_s for row in z])
    bound = 1 / (2 * np.pi * np.std(f) * np.sqrt(2 * snr * f.size))
    assert np.std(got) == pytest.approx(bound, rel=0.12)
    assert abs(np.mean(got) - tau) < 4 * bound / np.sqrt(400)
    assert C_LIGHT_MPS * bound < 0.1  # decimetres become centimetres
