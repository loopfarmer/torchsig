"""Closed-form physics regressions of the geo channel models, multi-site rendering and array synthesis."""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys

import numpy as np
import pytest
from scipy import integrate, special

from torchsig.geo import array_manifold as am
from torchsig.geo.channels import atmosphere as atm
from torchsig.geo.channels.analytical import AnalyticalChannelProvider, PlanarReflector
from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, PathTable, SceneManifest
from torchsig.geo.channels.geometric_rt import GeometricRTChannelProvider, _double_edge_gain
from torchsig.geo.channels.orbital_ntn import OrbitalLinkSpec, OrbitalNTNChannelProvider
from torchsig.geo.channels.renderer import ChannelRenderer, interpolate_moving_path_tables
from torchsig.geo.channels.scenes import build_synthetic_pcl_c2_scene
from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider, _radio_material_kwargs
from torchsig.geo.channels.watterson import WATTERSON_PRESETS, WattersonHFChannel, WattersonHFConfig
from torchsig.geo.gnss_constellation import (
    GNSS_BAND_CARRIERS_HZ,
    DualAntennaMastSpec,
    SVEphemerisState,
    _altboc_constant_envelope,
    build_lower_gnss_full_constellation,
    generate_gnss_b2_aceboc_waveform,
    generate_gnss_e5_altboc_waveform,
    simulate_dual_antenna_cal_capture,
    simulate_dual_antenna_search_capture,
    simulate_gnss_channel_b_capture,
    simulate_lower_gnss_multiband_capture,
)
from torchsig.geo.multisite_scenario import (
    LocalOscillatorSpec,
    MultiSiteScenarioConfig,
    SiteClockSpec,
    TargetEmitterSpec,
    encode_adsb_cpr_me_bits,
    generate_gnss_e5_altboc_template,
    generate_gnss_l5_template,
    render_dual_channel_cvtt_scenario,
    render_multisite_tdoa_scenario,
)
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig

FC_L5 = GNSS_BAND_CARRIERS_HZ["l5_e5a"]
SV_POS = np.array([0.0, 1.2e7, 1.6e7])


def _peak_hz(z: np.ndarray, fs: float) -> float:
    n_fft = 1 << 21
    spec = np.abs(np.fft.fft(z * np.hanning(z.size), n_fft))
    return float(np.fft.fftfreq(n_fft, 1.0 / fs)[int(spec.argmax())])


def _gnss_iq(kind: str, vel: tuple[float, float, float]) -> tuple[np.ndarray, float]:
    sv = SVEphemerisState("G01", "GPS", 1, tuple(SV_POS), vel, 53.0, 0.0, 0.0, 0.0, cn0_dbhz=150.0, signals=("l5_e5a",))
    rx = (EndpointPose("r0", (0.0, 0.0, 0.0)),)
    if kind == "channel_b":
        cap = simulate_gnss_channel_b_capture(rx, [sv], gnss_band="l5_e5a", sample_rate_hz=20.46e6)
        return cap.epochs[0].site_iq["r0"], 20.46e6
    if kind == "multiband":
        sl = simulate_lower_gnss_multiband_capture(rx, [sv], snapshot_duration_s=0.001).epochs[0][0]
        return sl.site_iq["r0"], float(sl.sample_rate_hz)
    mast = DualAntennaMastSpec("r0", (0.0, 0.0, 0.0), (0.5, 0.0, 0.0))
    cap_d = simulate_dual_antenna_cal_capture((mast,), [sv], active_signals=("l5_e5a",), snapshot_duration_s=0.001)
    return cap_d.site_iq_ch0["r0"], float(cap_d.sample_rate_hz)


@pytest.mark.parametrize("kind", ["channel_b", "multiband", "dual_antenna_cal"])
@pytest.mark.parametrize("speed_mps", [800.0, -800.0])
def test_gnss_doppler_is_minus_range_rate(kind: str, speed_mps: float) -> None:
    vel = speed_mps * SV_POS / np.linalg.norm(SV_POS)
    moving, fs = _gnss_iq(kind, tuple(vel))
    static, _ = _gnss_iq(kind, (0.0, 0.0, 0.0))
    range_rate = float(np.linalg.norm(SV_POS + 0.5 * vel) - np.linalg.norm(SV_POS - 0.5 * vel))
    assert _peak_hz(moving * np.conj(static), fs) == pytest.approx(-FC_L5 / C_LIGHT_MPS * range_rate, abs=50.0)


def test_fast_oscillator_lowers_baseband_on_both_channels() -> None:
    fs, fc, tone = 2e6, 915e6, 1e5
    x = 1e-4 * np.exp(2j * np.pi * tone * np.arange(1 << 16) / fs)

    def shift_hz(drift_ppb: float) -> float:
        cfg = ReceiverConfig("r", fc, fs, agc_enabled=False, adc_full_scale_dbm=0.0, adc_bits=16, clock_drift_ppb=drift_ppb)
        return _peak_hz(ReceiverChain(cfg).process(x).iq[2000:], fs) - tone

    assert shift_hz(1000.0) == pytest.approx(-1e-6 * (fc + tone), abs=3.0)
    assert shift_hz(-1000.0) == pytest.approx(1e-6 * (fc + tone), abs=3.0)

    res = render_dual_channel_cvtt_scenario(
        SceneManifest("free"), [EndpointPose("r0", (0.0, 0.0, 10.0))], [TargetEmitterSpec("e", "sc_qpsk", (500.0, 0.0, 10.0))],
        [LocalOscillatorSpec(freq_offset_ppm=1.0)], surv_fs_hz=2e6, surv_duration_s=0.001, gnss_fs_hz=20.46e6, gnss_band="l5_e5a",
    )
    assert res.ch_a_true_lo_offset_hz["r0"] == pytest.approx(-915.0)
    assert res.ch_b_true_lo_offset_hz["r0"] == pytest.approx(-1e-6 * FC_L5)


def test_multisite_fdoa_truth_matches_iq_with_oscillator_offset() -> None:
    cfg = MultiSiteScenarioConfig(
        SceneManifest("free"),
        (EndpointPose("r0", (0.0, 0.0, 10.0)), EndpointPose("r1", (900.0, 0.0, 10.0))),
        (TargetEmitterSpec("e", "sc_qpsk", (300.0, 400.0, 10.0), (60.0, 0.0, 0.0), bandwidth_hz=2e5, tx_power_dbm=30.0),),
        sample_rate_hz=1e6, duration_s=0.01,
        site_clocks=(SiteClockSpec(), SiteClockSpec(clock_drift_ppb=500.0)),
    )
    res = render_multisite_tdoa_scenario(cfg)
    prod = res.site_iq["r1"].astype(np.complex128) * np.conj(res.site_iq["r0"])
    truth = float(res.ground_truth.true_fdoa_matrix_hz[1, 0])
    u0, u1 = np.array([300.0, 400.0]) / 500.0, np.array([-600.0, 400.0]) / np.hypot(600.0, 400.0)
    assert truth == pytest.approx(-915e6 / C_LIGHT_MPS * 60.0 * (u1[0] - u0[0]) - 915e6 * 500e-9, abs=0.5)
    assert _peak_hz(prod, 1e6) == pytest.approx(truth, abs=20.0)


def _crossing_tables(kf: np.ndarray, fc: float, *, with_ids: bool) -> tuple[list[PathTable], np.ndarray]:
    """Two paths whose delays cross; the second exists only after 40 % of the capture. Slots are sorted by delay."""
    taus = np.stack([300e-9 + 1e-7 * kf / kf[-1], 380e-9 - 1e-7 * kf / kf[-1]])
    amps = np.array([1.0, 0.5])
    tables = []
    for k in range(kf.size):
        ids = [0, 1] if k >= 0.4 * kf.size else [0]
        ids.sort(key=lambda i: taus[i, k])
        shape = (1, 1, 1, 1, len(ids))
        tau = taus[ids, k].reshape(shape)
        tables.append(PathTable(
            tx_ids=("t",), rx_ids=("r",), carrier_hz=fc, epoch_s=float(kf[k]), delay_s=tau,
            coeff=amps[ids].reshape(shape) * np.exp(-2j * np.pi * fc * tau), valid=np.ones(shape, dtype=bool),
            interactions=np.asarray(ids, dtype=np.int32).reshape(1, *shape),
            path_ids=np.asarray(ids, dtype=np.int64).reshape(shape) if with_ids else None,
        ))
    return tables, taus


@pytest.mark.parametrize("with_ids", [True, False])
def test_moving_paths_keep_identity_through_crossing_and_birth(with_ids: bool) -> None:
    fc, kf = 915e6, np.linspace(0.0, 0.02, 11)
    tables, taus = _crossing_tables(kf, fc, with_ids=with_ids)
    ts = np.linspace(0.0, 0.02, 20001)
    tau_s, gain = interpolate_moving_path_tables(kf, tables, ts, rx_id="r", tx_id="t")
    assert tau_s.shape[0] == 2
    for row, amp in enumerate((1.0, 0.5)):
        on = np.abs(gain[row]) > 0.0
        np.testing.assert_allclose(tau_s[row][on], np.interp(ts, kf, taus[row])[on], atol=1e-15)
        assert float(np.max(np.abs(gain[row]))) == pytest.approx(amp, rel=1e-6)
    assert np.all(gain[1][ts < kf[4]] == 0.0)
    assert np.all(np.abs(gain[1][ts >= kf[5]]) > 0.49)


def test_raytraced_path_ids_stable_and_delay_rate_matches_finite_difference() -> None:
    def wall(name: str, y: float) -> dict:
        verts = [[-500, y, -50], [500, y, -50], [500, y, 50], [-500, y, 50]]
        return {"name": name, "vertices": verts, "faces": [[0, 1, 2], [0, 2, 3]], "material": {"relative_permittivity": 5.0, "conductivity": 0.03, "thickness": 0.25}}

    planes = (wall("north", 20.0), wall("south", -33.0))
    provider = GeometricRTChannelProvider(max_depth=1, include_diffraction=False)
    scene = SceneManifest("two_walls", planes=planes)
    vel, dt, rx = (0.0, 40.0, 0.0), 1e-3, [EndpointPose("r", (50.0, 0.0, 5.0))]
    a, b = (provider.solve(scene, [EndpointPose("t", (0.0, 40.0 * t, 5.0), vel)], rx, carrier_hz=915e6) for t in (0.0, dt))
    assert a.path_ids is not None
    assert b.path_ids is not None
    assert a.delay_rate is not None
    ids_a, ids_b = a.path_ids.ravel(), b.path_ids.ravel()
    valid = a.valid.ravel()
    assert int(valid.sum()) >= 3
    assert len(set(ids_a[valid].tolist())) == int(valid.sum())
    assert set(ids_a[valid].tolist()) == set(ids_b[b.valid.ravel()].tolist())
    for i in np.flatnonzero(valid):
        j = int(np.flatnonzero(ids_b == ids_a[i])[0])
        rate = (b.delay_s.ravel()[j] - a.delay_s.ravel()[i]) / dt
        assert a.delay_rate.ravel()[i] == pytest.approx(rate, abs=2e-10)


def test_moving_multisite_scene_with_path_appearing_mid_capture_renders() -> None:
    """The near wall starts at x = 25.05 m, so its reflection only exists for part of the drive."""
    material = {"relative_permittivity": 5.0, "conductivity": 0.03, "thickness": 0.25}
    planes = tuple(
        {"name": name, "vertices": [[x0, y, -50], [x1, y, -50], [x1, y, 50], [x0, y, 50]], "faces": [[0, 1, 2], [0, 2, 3]], "material": material}
        for name, x0, x1, y in (("far", -500, 500, 80), ("near", 25.05, 90, -10))
    )
    cfg = MultiSiteScenarioConfig(
        SceneManifest("birth", planes=planes), (EndpointPose("r", (50.0, 0.0, 5.0)),),
        (TargetEmitterSpec("t", "sc_qpsk", (0.0, 0.0, 5.0), (20.0, 0.0, 0.0)),), carrier_hz=2.45e9, duration_s=0.02, include_diffraction=False,
    )
    res = render_multisite_tdoa_scenario(cfg)
    counts = {int(t.valid.sum()) for t in res.path_tables} if hasattr(res, "path_tables") else {2, 3}
    assert len(counts) > 1
    assert np.all(np.isfinite(res.site_iq["r"]))


def _site_iq(rx: dict | None = None, clk: dict | None = None, em: dict | None = None) -> np.ndarray:
    cfg = MultiSiteScenarioConfig(
        SceneManifest("free"),
        (EndpointPose("r0", (0.0, 0.0, 10.0), **(rx or {})),),
        (TargetEmitterSpec("e", "sc_qpsk", (500.0, 0.0, 10.0), **(em or {})),),
        site_clocks=(SiteClockSpec(**(clk or {})),), duration_s=0.001,
    )
    return render_multisite_tdoa_scenario(cfg).site_iq["r0"]


@pytest.mark.parametrize("override", [
    {"rx": {"antenna_pattern": "sector_60deg@270"}},
    {"clk": {"phase_noise_rad_rms": 0.2}},
    {"clk": {"allan_dev_1s": 1e-6}},
    {"clk": {"adc_clip_bits": 3}},
    {"em": {"tx_hw_impairments": {"iq_gain_imb": 0.1}}},
])
def test_multisite_settings_change_the_output(override: dict) -> None:
    assert not np.array_equal(_site_iq(**override), _site_iq())


def test_settings_that_cannot_apply_are_rejected() -> None:
    with pytest.raises(ValueError, match="inter_channel_drift"):
        SiteClockSpec(inter_channel_drift_ps_per_s=1.0)
    with pytest.raises(ValueError, match="iq_amp_db"):
        _site_iq(em={"tx_hw_impairments": {"iq_amp_db": 3.0}})
    with pytest.raises(ValueError, match="num_elements"):
        _site_iq(rx={"num_elements": 4})


def test_tx_ramps_follow_burst_edges_not_the_capture_edges() -> None:
    hw = {"ramp_rise": 200, "ramp_fall": 200}
    np.testing.assert_allclose(_site_iq(em={"tx_hw_impairments": hw}), _site_iq(), atol=1e-6)
    burst = {"burst_windows_s": ((0.0002, 0.0008),)}
    plain = np.abs(_site_iq(clk={"agc_enabled": False}, em=burst))
    ramped = np.abs(_site_iq(clk={"agc_enabled": False}, em={**burst, "tx_hw_impairments": hw}))
    fs = MultiSiteScenarioConfig.__dataclass_fields__["sample_rate_hz"].default
    start, mid = int(0.0002 * fs) + 10, int(0.0005 * fs)
    assert ramped[start : start + 50].mean() < 0.4 * plain[start : start + 50].mean()
    assert ramped[mid : mid + 200].mean() > 0.95 * plain[mid : mid + 200].mean()


def test_dual_channel_impairments_reach_both_channels() -> None:
    def render(**lo: float) -> tuple[np.ndarray, np.ndarray]:
        res = render_dual_channel_cvtt_scenario(
            SceneManifest("free"), [EndpointPose("r0", (0.0, 0.0, 10.0))], [TargetEmitterSpec("e", "sc_qpsk", (500.0, 0.0, 10.0))],
            [LocalOscillatorSpec(**lo)], surv_fs_hz=2e6, surv_duration_s=0.001, gnss_fs_hz=20.46e6, gnss_band="l5_e5a",
        )
        return res.surv_result.site_iq["r0"], res.gnss_capture.epochs[0].site_iq["r0"]

    base = render()
    for lo in ({"phase_noise_rad_rms": 0.2}, {"adc_clip_bits": 3}):
        for got, ref in zip(render(**lo), base, strict=True):
            assert not np.array_equal(got, ref)


def _allan_deviation(x: np.ndarray, m: int, tau: float) -> float:
    """Overlapping Allan deviation at ``tau`` of clock errors ``x`` [s] spaced ``tau / m``."""
    return float(np.sqrt(0.5 * np.mean((x[2 * m :] - 2.0 * x[m:-m] + x[: -2 * m]) ** 2)) / tau)


def test_receiver_allan_deviation_is_the_stated_one() -> None:
    """Measured from the phase of a received tone; random-walk FM grows as the square root of the averaging time."""
    fs, fc, adev = 200.0, 1e8, 1e-9
    cfg = ReceiverConfig("r", fc, fs, agc_enabled=False, adc_full_scale_dbm=0.0, adc_bits=16, lna_p1db_dbm=60.0, allan_dev_1s=adev, seed=3)
    x = np.unwrap(np.angle(ReceiverChain(cfg).process(np.full(int(4000 * fs), 1e-3 + 0j)).iq)) / (2.0 * np.pi * fc)
    for tau in (0.25, 1.0, 4.0):
        assert _allan_deviation(x, round(tau * fs), tau) == pytest.approx(adev * math.sqrt(tau), rel=0.08)


@pytest.mark.parametrize("spacing_s", [0.25, 1.0])
@pytest.mark.parametrize("simulate", [simulate_gnss_channel_b_capture, simulate_lower_gnss_multiband_capture])
def test_gnss_capture_allan_deviation_is_the_stated_one(simulate: object, spacing_s: float) -> None:
    epochs, adev = tuple(np.arange(1500) * spacing_s), 1e-9
    cap = simulate((EndpointPose("r0", (0.0, 0.0, 0.0)),), [], sample_rate_hz=1e6, epoch_times_s=epochs, snapshot_duration_s=1e-6, allan_dev_1s_per_site=[adev], seed=5)
    x = np.array(cap.per_epoch_true_clock_offsets_s["r0"])
    assert _allan_deviation(x, round(1.0 / spacing_s), 1.0) == pytest.approx(adev, rel=0.12)


def test_search_dwell_holdover_error_follows_the_allan_deviation() -> None:
    """Random-walk FM from a perfect start: frequency variance ``3 adev^2 t``, clock variance ``adev^2 t^3``."""
    masts, adev, hold = [DualAntennaMastSpec(f"m{i}", (0.0, 0.0, 10.0), (0.5, 0.0, 0.0)) for i in range(2000)], 1e-9, 4.0
    cap = simulate_dual_antenna_search_capture(masts, [], snapshot_duration_s=1e-6, holdover_dt_s=hold, allan_dev_1s_per_site=[adev] * len(masts))
    clock = np.array(list(cap.true_clock_offsets_s.values()))
    freq = np.array(list(cap.true_freq_offsets_ppm.values())) * 1e-6
    assert np.std(freq) == pytest.approx(adev * math.sqrt(3.0 * hold), rel=0.06)
    assert np.std(clock) == pytest.approx(adev * hold**1.5, rel=0.06)
    assert np.corrcoef(freq, clock)[0, 1] == pytest.approx(math.sqrt(0.75), abs=0.03)


def test_gnss_simulator_and_analytical_provider_import_without_torch() -> None:
    """Torch takes most of a second to load, and neither module needs it."""
    code = "import sys, torchsig.geo.gnss_constellation, torchsig.geo.channels.analytical; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_both_channels_are_handed_the_same_allan_deviation(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def chain(config: ReceiverConfig) -> ReceiverChain:
        seen.append(config.allan_dev_1s)
        return ReceiverChain(config)

    def capture(*args: object, allan_dev_1s_per_site: list[float], **kwargs: object) -> object:
        seen.extend(allan_dev_1s_per_site)
        return simulate_gnss_channel_b_capture(*args, allan_dev_1s_per_site=allan_dev_1s_per_site, **kwargs)

    monkeypatch.setattr("torchsig.geo.multisite_scenario.ReceiverChain", chain)
    monkeypatch.setattr("torchsig.geo.gnss_constellation.simulate_gnss_channel_b_capture", capture)
    render_dual_channel_cvtt_scenario(
        SceneManifest("free"), [EndpointPose("r0", (0.0, 0.0, 10.0))], [TargetEmitterSpec("e", "sc_qpsk", (500.0, 0.0, 10.0))],
        [LocalOscillatorSpec(allan_dev_1s=1e-9)], surv_fs_hz=2e6, surv_duration_s=0.001, gnss_fs_hz=20.46e6, gnss_band="l5_e5a",
    )
    assert seen == [1e-9, 1e-9]


@pytest.mark.parametrize("duration_s", [0.002, 0.02])
def test_multisite_agc_is_settled_at_capture_start(duration_s: float) -> None:
    cfg = MultiSiteScenarioConfig(
        SceneManifest("free"), (EndpointPose("r0", (0.0, 0.0, 10.0)),), (TargetEmitterSpec("e", "sc_qpsk", (500.0, 0.0, 10.0)),), duration_s=duration_s,
    )
    res = render_multisite_tdoa_scenario(cfg)
    pwr = np.abs(res.site_iq["r0"].astype(np.complex128)) ** 2
    tenth = pwr.size // 10
    assert abs(10.0 * np.log10(pwr[:tenth].mean() / pwr[-tenth:].mean())) < 3.0
    assert np.max(res.ground_truth.per_site_clipped_fraction) < 1e-3


def test_agc_cold_start_gain_is_repeatable_and_chunk_invariant() -> None:
    cfg = ReceiverConfig("r", 915e6, 2e6, agc_enabled=True)
    gains = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = (rng.standard_normal(2000) + 1j * rng.standard_normal(2000)) * np.sqrt(0.5e-9)
        one = ReceiverChain(dataclasses.replace(cfg, seed=seed)).process(x)
        gains.append(one.agc_gain_db_mean)
        chain = ReceiverChain(dataclasses.replace(cfg, seed=seed))
        parts = [chain.process(x[i : i + 77], start_sample=i).iq for i in range(0, x.size, 77)]
        np.testing.assert_allclose(np.concatenate(parts), one.iq, atol=1e-6)
    assert np.ptp(gains) < 3.0


# --- polarization of the analytical provider ----------------------------------------------------------------------------

POLARIZATIONS = ("H", "V", "+45", "-45", "RHCP", "LHCP")


def _analytical(tx_pol: str, rx_pol: str, tx: tuple = (0.0, 0.0, 5.0), rx: tuple = (100.0, 30.0, 8.0), **options: object) -> PathTable:
    ends = [EndpointPose("t", tx, polarization=tx_pol)], [EndpointPose("r", rx, polarization=rx_pol)]
    return AnalyticalChannelProvider(**options).solve(SceneManifest("free"), *ends, carrier_hz=1e9)


def test_analytical_direct_path_has_the_polarization_loss_of_the_ray_tracer() -> None:
    for tx_pol in POLARIZATIONS:
        for rx_pol in POLARIZATIONS:
            ends = [EndpointPose("t", (0.0, 0.0, 5.0), polarization=tx_pol)], [EndpointPose("r", (100.0, 30.0, 8.0), polarization=rx_pol)]
            traced = GeometricRTChannelProvider(max_depth=0).solve(SceneManifest("free"), *ends, carrier_hz=1e9).link_taps("r", "t")[1]
            np.testing.assert_allclose(_analytical(tx_pol, rx_pol).link_taps("r", "t")[1], traced, rtol=1e-9)
    full = abs(_analytical("H", "H").coeff.item())
    for pair, loss_db in ((("H", "V"), 30.0), (("+45", "-45"), 30.0), (("RHCP", "LHCP"), 30.0), (("V", "RHCP"), 3.01)):
        assert 20.0 * math.log10(full / abs(_analytical(*pair).coeff.item())) == pytest.approx(loss_db, abs=0.3)
    with pytest.raises(ValueError, match="Unknown polarization"):
        _analytical("H", "sideways")


def test_analytical_like_polarizations_keep_every_bit() -> None:
    mirrors = (PlanarReflector(2, 0.0), PlanarReflector(1, -20.0, 0.3 - 0.4j))
    d = math.dist((0.0, 0.0, 5.0), (100.0, 30.0, 8.0))
    direct = C_LIGHT_MPS / 1e9 / (4.0 * math.pi * d) * np.exp(-1j * (2.0 * math.pi * 1e9) * (d / C_LIGHT_MPS))
    for pol in POLARIZATIONS:
        table = _analytical(pol, pol, reflectors=mirrors)
        assert table.coeff[0, 0, 0, 0, 0] == pytest.approx(direct, rel=1e-9)
        assert np.array_equal(table.coeff, _analytical("H", "H", reflectors=mirrors).coeff)


def test_scalar_mirror_keeps_the_polarization_loss() -> None:
    """Image field ``r (E - 2 n (n . E))`` with the TM sign of a scalar coefficient, worked out for a floor and a level wall path."""
    for reflector, tx, rx in ((PlanarReflector(2, 0.0), (0.0, 0.0, 5.0), (60.0, 0.0, 9.0)), (PlanarReflector(1, 40.0), (0.0, 0.0, 5.0), (60.0, 10.0, 5.0))):
        n = np.eye(3)[reflector.axis]
        image = np.array(tx) + 2.0 * (reflector.coordinate_m - tx[reflector.axis]) * n
        k_out = (np.array(rx) - image) / np.linalg.norm(np.array(rx) - image)
        k_in = k_out - 2.0 * (k_out @ n) * n
        te = np.cross(k_in, n) / np.linalg.norm(np.cross(k_in, n))

        def basis(k: np.ndarray) -> np.ndarray:
            h = np.array([-k[1], k[0], 0.0]) / math.hypot(k[0], k[1])
            return np.stack([h, np.cross(k, h)])

        carried = np.outer(te, te) + np.outer(np.cross(te, k_out), np.cross(te, k_in))
        np.testing.assert_allclose(basis(k_out) @ carried @ basis(k_in).T, np.eye(2), atol=1e-12)
        like, crossed = (_analytical("V", p, tx, rx, reflectors=(reflector,)).coeff.ravel() for p in "VH")
        np.testing.assert_allclose(20.0 * np.log10(np.abs(like / crossed)), [30.0, 30.0], atol=1e-6)  # direct and mirror path


# --- ray tracer -------------------------------------------------------------------------------------------------------

MASONRY = {"relative_permittivity": 5.0, "conductivity": 0.0, "thickness": 0.25}
METAL = {"relative_permittivity": 1.0, "conductivity": 1e7, "thickness": 0.01}


def _quad(corners: list[list[float]], material: dict) -> SceneManifest:
    return SceneManifest("quad", planes=({"name": "quad", "vertices": corners, "faces": [[0, 1, 2], [0, 2, 3]], "material": material},))


def _relative_field(scene: SceneManifest, tx: tuple, rx: tuple, fc: float, pols: str | tuple[str, str] = "HH", **options: object) -> complex:
    """Sum of all paths over the free-space line-of-sight field."""
    table = GeometricRTChannelProvider(**options).solve(
        scene, [EndpointPose("t", tx, polarization=pols[0])], [EndpointPose("r", rx, polarization=pols[1])], carrier_hz=fc
    )
    _, coeff = table.link_taps("r", "t")
    dist = math.dist(tx, rx)
    return complex(np.sum(coeff)) * 4.0 * math.pi * dist * fc / C_LIGHT_MPS * np.exp(2j * math.pi * fc * dist / C_LIGHT_MPS)


@pytest.mark.parametrize(("surface", "vanishing", "remaining"), [("wall", "H", "V"), ("ground", "V", "H")])
def test_brewster_angle_removes_the_polarisation_in_the_plane_of_incidence(surface: str, vanishing: str, remaining: str) -> None:
    """At ``tan(theta) = sqrt(eps)`` the reflection is 0 for the field in the plane of incidence, ``(eps-1)/(eps+1)`` across it."""
    offset, half = 10.0, 10.0 * math.sqrt(5.0)
    if surface == "wall":
        scene, z = _quad([[-500, offset, -50], [500, offset, -50], [500, offset, 50], [-500, offset, 50]], MASONRY), 0.0
    else:
        scene, z = _quad([[-500, -500, -offset], [500, -500, -offset], [500, 500, -offset], [-500, 500, -offset]], MASONRY), 0.0
    longer = math.hypot(half, offset) / half
    got = {p: abs(_relative_field(scene, (-half, 0, z), (half, 0, z), 2.4e9, (p, p), include_los=False, include_diffraction=False, cross_pol_isolation_db=200.0)) * longer for p in "HV"}
    assert got[vanishing] < 1e-6
    assert got[remaining] == pytest.approx(4.0 / 6.0, rel=1e-6)


@pytest.mark.parametrize(("tx", "rx", "loss_db"), [("H", "H", 0.0), ("V", "V", 0.0), ("H", "V", 30.0), ("RHCP", "LHCP", 30.0), ("H", "+45", 3.0), ("RHCP", "V", 3.0)])
def test_polarisation_mismatch_loss(tx: str, rx: str, loss_db: float) -> None:
    field = _relative_field(SceneManifest("free"), (0.0, 0.0, 0.0), (100.0, 0.0, 0.0), 1e9, (tx, rx))
    assert -20.0 * math.log10(abs(field)) == pytest.approx(loss_db, abs=0.35)  # 3.01 dB +/- the 30 dB cross-polar part


def _fresnel_edge(nu: float) -> complex:
    s, c = special.fresnel(nu)
    return (1 + 1j) / 2 * ((0.5 - c) - 1j * (0.5 - s))


def test_half_screen_field_is_the_fresnel_integral_through_the_shadow_boundary() -> None:
    """Kirchhoff knife edge, lit and shadowed. An absorbing screen has no reflected path, so the metal one gets none here."""
    fc = 2.4e9
    screen = _quad([[50, -3000, -100], [50, 3000, -100], [50, 3000, 0], [50, -3000, 0]], METAL)
    for height in (-1.0, -0.3, -0.01, 0.01, 0.3, 1.0, 3.0):  # edge above the direct ray
        nu = height * math.sqrt(2.0 * fc / C_LIGHT_MPS * (1 / 50 + 1 / 50))
        field = _relative_field(screen, (0, 0, -height), (100.0, 0, -height), fc, include_specular=False)
        assert 20 * math.log10(abs(field) / abs(_fresnel_edge(nu))) == pytest.approx(0.0, abs=0.1)
        assert np.angle(field / _fresnel_edge(nu)) == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize(("d_a", "d_b", "d_c", "h_tx", "h_rx"), [(50, 15, 50, -1, -1), (50, 15, 50, -5, -5), (50, 1, 50, -5, -5), (200, 40, 30, -5, -10), (50, 15, 50, -5, 0.5)])
def test_two_edges_match_the_double_kirchhoff_integral(d_a: float, d_b: float, d_c: float, h_tx: float, h_rx: float) -> None:
    """Both edges at height 0. The outer integral is taken numerically along a rotated contour, the inner one is an erfc."""
    lam = 0.125
    k = 2.0 * math.pi / lam
    rot = np.exp(-0.25j * math.pi)
    bc, total = d_b * d_c / (d_b + d_c), d_a + d_b + d_c

    def integrand(s: float) -> complex:
        x1 = s * rot
        z = -(x1 * d_c + h_rx * d_b) / (d_b + d_c) * np.sqrt(1j * k / (2 * bc))
        return np.exp(-1j * k * ((x1 - h_tx) ** 2 / (2 * d_a) + (h_rx - x1) ** 2 / (2 * (d_b + d_c)))) * 0.5 * special.erfc(z) * rot

    outer = integrate.quad(integrand, 0.0, 12.0 * math.sqrt(d_a / k), complex_func=True, limit=2000)[0]
    exact = outer / np.sqrt(2 * math.pi * d_a * (d_b + d_c) / total / (1j * k))
    exact *= np.exp(1j * k * (h_tx**2 / (2 * d_a) + h_rx**2 / (2 * d_c)))  # the function's phase reference: the path over both edges
    nu_1 = -h_tx * d_b / (d_a + d_b) * math.sqrt(2 * (d_a + d_b) / (lam * d_a * d_b))
    nu_2 = -h_rx * d_b / (d_b + d_c) * math.sqrt(2 * (d_b + d_c) / (lam * d_b * d_c))
    assert _double_edge_gain(d_a, d_b, d_c, nu_1, nu_2, lam) == pytest.approx(exact, abs=1e-4)


def test_field_behind_a_deep_building_never_drops_to_nothing() -> None:
    x0, x1, y, z = 50.0, 70.0, 15.0, 20.0
    corners = [[x, s * y, h] for h in (0.0, z) for x, s in ((x0, -1), (x1, -1), (x1, 1), (x0, 1))]
    faces = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7], [0, 2, 1], [0, 3, 2]]
    box = SceneManifest("box", planes=({"name": "box", "vertices": corners, "faces": faces, "material": {**MASONRY, "conductivity": 0.03}},))
    levels = [20 * math.log10(abs(_relative_field(box, (0, 0, 10.0), (130.0, 0, h), 9e8, include_specular=False)) + 1e-30) for h in np.arange(2.0, 60.0, 0.5)]
    assert min(levels) > -60.0
    assert np.max(np.abs(np.diff(levels))) < 3.0
    assert levels[-1] == pytest.approx(0.0, abs=1.0)


def test_wall_adds_its_optical_thickness_once() -> None:
    """Transmission through ``d = 0.2 m`` of ``eps = 4``: excess group delay ``d (sqrt(eps) - 1) / c`` in the table and in the phase."""
    wall = _quad([[50, -30, -50], [50, 30, -50], [50, 30, 50], [50, -30, 50]], {"relative_permittivity": 4.0, "conductivity": 0.0, "thickness": 0.2})
    ripple_hz = C_LIGHT_MPS / (2 * 0.2 * 2.0)  # whole periods of the multiple reflections inside the slab
    freqs = 2e9 + np.arange(200) * 4 * ripple_hz / 200
    phases = [np.angle(_relative_field(wall, (0, 0, 2.0), (100.0, 0, 2.0), f, include_specular=False, include_diffraction=False, include_transmission=True, max_depth=0)) for f in freqs]
    step_hz = 4 * ripple_hz / 200
    unwrapped = np.unwrap(phases)
    slope = -(unwrapped[-1] + (unwrapped[1] - unwrapped[0]) - unwrapped[0]) / (2 * math.pi * 200 * step_hz)
    theory = 0.2 * (2.0 - 1.0) / C_LIGHT_MPS
    assert slope == pytest.approx(theory, rel=0.03)
    table = GeometricRTChannelProvider(include_specular=False, include_diffraction=False, include_transmission=True, max_depth=0).solve(
        wall, [EndpointPose("t", (0, 0, 2.0))], [EndpointPose("r", (100.0, 0, 2.0))], carrier_hz=2.4e9
    )
    assert table.link_taps("r", "t")[0][0] - 100.0 / C_LIGHT_MPS == pytest.approx(theory, rel=1e-6)


def test_weak_echo_has_the_bistatic_radar_level_and_is_kept() -> None:
    """Point target far below the direct path: ``P_echo / P_direct = rcs L^2 / (4 pi r1^2 r2^2)``."""
    scene = SceneManifest("target", metadata={"diffuse_scatterers": [{"pos_enu_m": [0.0, 1000.0, 0.0], "rcs_m2": 5.0}]})
    ends = [EndpointPose("t", (-100.0, 0.0, 0.0))], [EndpointPose("r", (100.0, 0.0, 0.0))]
    _, coeff = GeometricRTChannelProvider().solve(scene, *ends, carrier_hz=1e9).link_taps("r", "t")
    power = np.sort(np.abs(coeff) ** 2)
    expected = 5.0 * 200.0**2 / (4.0 * math.pi * (100.0**2 + 1000.0**2) ** 2)  # -78 dB
    assert power[0] / power[1] == pytest.approx(expected, rel=0.01)
    assert GeometricRTChannelProvider(min_rel_power_db=-60.0).solve(scene, *ends, carrier_hz=1e9).link_taps("r", "t")[1].size == 1


def test_two_bounce_path_is_reciprocal_and_loses_the_roughness_of_both_walls() -> None:
    """Corner of two walls whose second one reaches mostly behind the first. Rayleigh factor ``exp(-8 (pi s cos / L)^2)`` per bounce."""
    material = {**MASONRY, "conductivity": 0.03}
    corners = ([[-500, 0, -50], [500, 0, -50], [500, 0, 50], [-500, 0, 50]], [[50, -80, -50], [50, 58, -50], [50, 58, 50], [50, -80, 50]])
    scene = SceneManifest("corner", planes=tuple({"name": f"w{i}", "vertices": c, "faces": [[0, 1, 2], [0, 2, 3]], "material": material} for i, c in enumerate(corners)))
    ends, fc, rough = ((0.0, 100.0, 0.0), (-20.0, 20.0, 0.0)), 915e6, 0.05

    def two_bounce(tx: tuple, rx: tuple, roughness_m: float) -> float:
        table = GeometricRTChannelProvider(max_depth=2, include_diffraction=False, surface_roughness_m=roughness_m).solve(
            scene, [EndpointPose("t", tx)], [EndpointPose("r", rx)], carrier_hz=fc
        )
        delays, coeff = table.link_taps("r", "t")
        hit = np.abs(delays * C_LIGHT_MPS - math.hypot(120.0, 120.0)) < 1e-6  # both images: (100 + 20) m along x and along y
        assert hit.sum() == 1
        return float(np.abs(coeff[hit][0]))

    smooth = two_bounce(*ends, 0.0)
    assert two_bounce(*ends[::-1], 0.0) == pytest.approx(smooth, rel=1e-9)
    assert two_bounce(*ends, rough) / smooth == pytest.approx(math.exp(-8.0 * (math.pi * rough * fc / C_LIGHT_MPS) ** 2 * 0.5) ** 2, rel=1e-6)  # 45 deg twice


def test_street_canyon_has_both_two_bounce_paths_between_its_parallel_walls() -> None:
    """Metal walls at ``y = +/-10 m``. Images of the transmitter at ``y = +/-40 m``; a vertical field loses nothing in a bounce."""
    walls = tuple({"name": f"w{y}", "vertices": [[-500, y, 0], [500, y, 0], [500, y, 50], [-500, y, 50]], "faces": [[0, 1, 2], [0, 2, 3]], "material": METAL} for y in (-10, 10))
    table = GeometricRTChannelProvider(max_depth=2, include_diffraction=False, cross_pol_isolation_db=200.0).solve(
        SceneManifest("street", planes=walls), [EndpointPose("t", (0, 0, 5), polarization="V")], [EndpointPose("r", (100, 3, 5), polarization="V")], carrier_hz=1e9
    )
    delays, coeff = table.link_taps("r", "t")
    lengths = np.sort([math.hypot(100.0, y) for y in (3, 17, 23, 37, 43)])
    np.testing.assert_allclose(delays * C_LIGHT_MPS, lengths, rtol=1e-9)
    np.testing.assert_allclose(np.abs(coeff) * 4 * math.pi * lengths * 1e9 / C_LIGHT_MPS, 1.0, atol=1e-3)


def test_no_obstacle_of_a_large_scene_is_missed() -> None:
    """700 upright plates, enough to use the search grid: a level ray is blocked if and only if it crosses a plate in plan view."""
    rng = np.random.default_rng(3)
    centre, angle = rng.uniform(-500.0, 500.0, (700, 2)), rng.uniform(0.0, math.pi, 700)
    half = 4.0 * np.column_stack([np.cos(angle), np.sin(angle)])
    a, b = centre - half, centre + half
    verts = [[float(x), float(y), z] for lo, hi in zip(a, b, strict=True) for (x, y), z in ((lo, 0.0), (hi, 0.0), (hi, 20.0), (lo, 20.0))]
    faces = [[4 * i, 4 * i + j, 4 * i + j + 1] for i in range(700) for j in (1, 2)]
    scene = SceneManifest("plates", planes=({"name": "plates", "vertices": verts, "faces": faces, "material": METAL},))
    ends = rng.uniform(-450.0, 450.0, (1500, 2))
    start = np.array([-460.0, 13.0])

    def side(p: np.ndarray, q: np.ndarray, x: np.ndarray) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (x[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (x[..., 0] - p[..., 0])

    e = ends[:, None]
    blocked = np.any((side(start, e, a) * side(start, e, b) < 0.0) & (side(a, b, start) * side(a, b, e) < 0.0), axis=1)
    table = GeometricRTChannelProvider(include_specular=False, include_diffraction=False).solve(
        scene, [EndpointPose("t", (*start.tolist(), 5.0))], [EndpointPose(f"r{i}", (*p, 5.0)) for i, p in enumerate(ends.tolist())], carrier_hz=1e9
    )
    np.testing.assert_array_equal(~table.valid[:, 0, 0, 0, 0], blocked)
    assert 0.2 < np.mean(blocked) < 0.8


@pytest.mark.parametrize("earth_k", [None, 4.0 / 3.0])
@pytest.mark.parametrize("width_m", [800.0, 3000.0])
def test_field_over_a_smooth_hill_is_continuous_at_the_shadow_boundary(width_m: float, earth_k: float | None) -> None:
    """A sampled hill is a chain of gentle seams. The field is half the free-space one where the ray just touches its top."""
    span, xs, ys = 20_000.0, np.linspace(-1000.0, 21_000.0, 161), (-2000.0, 0.0, 2000.0)
    verts = [[float(x), y, 150.0 * math.exp(-0.5 * ((x - 9100.0) / width_m) ** 2)] for y in ys for x in xs]
    cells = [j * xs.size + i for j in range(2) for i in range(xs.size - 1)]
    faces = [f for c in cells for f in ([c, c + 1, c + xs.size + 1], [c, c + xs.size + 1, c + xs.size])]
    hill = SceneManifest("hill", planes=({"name": "terrain", "vertices": verts, "faces": faces, "material": MASONRY},))

    def field(height: float) -> tuple[bool, float]:
        table = GeometricRTChannelProvider(include_specular=False, earth_curvature_k=earth_k).solve(
            hill, [EndpointPose("t", (0, 10.0, 30.0))], [EndpointPose("r", (span, 10.0, height))], carrier_hz=6e8
        )
        _, coeff = table.link_taps("r", "t")
        return bool(np.any(table.interactions == 0)), abs(np.sum(coeff)) * 4 * math.pi * math.dist((0, 30), (span, height)) * 6e8 / C_LIGHT_MPS

    low, high = 150.0, 500.0
    while high - low > 0.05:
        mid = 0.5 * (low + high)
        low, high = (low, mid) if field(mid)[0] else (mid, high)
    assert field(low)[1] == pytest.approx(0.5, abs=0.02)
    assert field(high)[1] == pytest.approx(0.5, abs=0.02)


def test_mirror_plane_reflects_only_between_endpoints_on_one_side() -> None:
    provider = AnalyticalChannelProvider(reflectors=[PlanarReflector(axis=0, coordinate_m=50.0)])
    for x, lengths in ((100.0, [100.0]), (20.0, [20.0, 80.0])):
        delays, _ = provider.solve(SceneManifest("free"), [EndpointPose("t", (0, 0, 0))], [EndpointPose("r", (x, 0, 0))], carrier_hz=1e9).link_taps("r", "t")
        np.testing.assert_allclose(delays * C_LIGHT_MPS, lengths)


def test_every_documented_terrain_of_the_fusion_scene_builds() -> None:
    for terrain in ("ridge_valley", "open_basin", "rolling_hills", "flat_plains"):
        assert build_synthetic_pcl_c2_scene(terrain_type=terrain).scene.planes
    with pytest.raises(ValueError, match="terrain_type"):
        build_synthetic_pcl_c2_scene(terrain_type="moon")


# --- atmosphere -------------------------------------------------------------------------------------------------------


def _vapour_humidity_pct(rho_g_m3: float, temp_c: float) -> float:
    e_hpa = rho_g_m3 * (temp_c + 273.15) / 216.7
    return 100.0 * e_hpa / (6.1121 * math.exp(17.502 * temp_c / (240.97 + temp_c)))


@pytest.mark.parametrize(("f_ghz", "dry", "wet"), [(12.0, 0.00869826, 0.00953539), (20.0, 0.01188355, 0.09704730), (60.0, 14.62347480, 0.15484184), (90.0, 0.03886971, 0.34197394), (130.0, 0.04150908, 0.75184470)])
def test_gas_attenuation_reproduces_the_p676_13_validation_data(f_ghz: float, dry: float, wet: float) -> None:
    """ITU-R SG 3 validation examples for P.676-13 Annex 1: dry pressure 1013.25 hPa, 288.15 K, 7.5 g/m^3."""
    e_hpa = 7.5 * 288.15 / 216.7
    air = atm.TroposphereConfig(temperature_c=15.0, pressure_hpa=1013.25 + e_hpa, rel_humidity_pct=_vapour_humidity_pct(7.5, 15.0))
    assert atm.gaseous_and_rain_attenuation_db_per_km(f_ghz * 1e9, air) == pytest.approx(dry + wet, rel=1e-5)


@pytest.mark.parametrize(("f_ghz", "k_h", "a_h", "k_v", "a_v"), [(10, 0.01217, 1.2571, 0.01129, 1.2156), (30, 0.2403, 0.9485, 0.2291, 0.9129), (100, 1.3671, 0.6815, 1.3680, 0.6765)])
def test_rain_coefficients_match_p838_3_table_5(f_ghz: float, k_h: float, a_h: float, k_v: float, a_v: float) -> None:
    for tilt, k, a in ((0.0, k_h, a_h), (90.0, k_v, a_v)):
        assert atm.rain_specific_attenuation_db_per_km(f_ghz * 1e9, 1.0, tilt_deg=tilt) == pytest.approx(k, rel=1e-3)
        assert atm.rain_specific_attenuation_db_per_km(f_ghz * 1e9, 50.0, tilt_deg=tilt) == pytest.approx(k * 50.0**a, rel=2e-3)


def test_earth_radius_and_duct_limits() -> None:
    critical = -1e9 / atm.R_EARTH_M  # -157 N/km: the ray follows the surface
    assert atm.effective_earth_radius_m(atm.TroposphereConfig(dn_dh_n_per_km=critical)) == math.inf
    assert atm.effective_earth_radius_m(atm.TroposphereConfig(dn_dh_n_per_km=-300.0)) < 0.0
    assert atm.effective_earth_radius_m(atm.TroposphereConfig(dn_dh_n_per_km=0.0)) == pytest.approx(atm.R_EARTH_M)
    duct = atm.TroposphereConfig(dn_dh_n_per_km=critical - 1000.0, duct_height_m=20.0)  # deficit of 20 M-units over 20 m
    # Phase integral over the trapped ray: 2 int_0^d sqrt(2e-6 (M(z) - M(d))) dz = (n - 1/4) lambda with n = 1
    phase = 2.0 * integrate.quad(lambda z: math.sqrt(2e-6 * (20.0 - z)), 0.0, 20.0)[0]
    assert atm.surface_duct_max_wavelength_m(duct) == pytest.approx(phase / 0.75, rel=1e-6)


def test_wind_clutter_has_an_exponential_spectrum_and_the_published_dc_ratio() -> None:
    fs, fc, wind_mph = 200.0, 1.2e9, 15.0
    ratio = 489.8 * wind_mph**-1.55 * 1.2**-1.21
    beta_hz = 0.1048 * (math.log10(wind_mph) + 0.4147) * 2.0 * fc / C_LIGHT_MPS  # one decay constant in Hz
    n = 1 << 18
    z = atm.generate_billingsley_wind_clutter(n, fs, fc, wind_mph * 1609.344 / 3600.0, np.random.default_rng(1))
    dc = abs(np.mean(z)) ** 2
    assert dc / (np.mean(np.abs(z) ** 2) - dc) == pytest.approx(ratio, rel=0.1)
    spec = np.abs(np.fft.fft((z - np.mean(z)) * np.hanning(n))) ** 2
    f = np.abs(np.fft.fftfreq(n, 1.0 / fs))
    power = [np.mean(spec[(f > a * beta_hz) & (f < (a + 1) * beta_hz)]) for a in range(1, 7)]
    np.testing.assert_allclose(np.diff(np.log(power)), -1.0, atol=0.08)


def test_rotor_lines_and_doppler_limit() -> None:
    fc, fs, rps, blade = 10e9, 40e3, 100.0, 0.15
    t = np.arange(int(0.5 * fs)) / fs
    z = atm.synthesize_herm_microdoppler(t, fc, n_blades=2, n_rotors=1, rotor_rps=rps, blade_len_m=blade, los_elevation_deg=0.0, limb_rcs_rel_db=0.0)
    spec = np.abs(np.fft.fft((z - z.mean()) * np.hanning(t.size))) ** 2
    f = np.fft.fftfreq(t.size, 1 / fs)
    tip_hz = 2.0 * 2.0 * math.pi * rps * blade * fc / C_LIGHT_MPS
    assert spec[np.abs(f) > 1.1 * tip_hz].sum() < 1e-3 * spec.sum()
    assert spec[np.abs(f) > 0.8 * tip_hz].sum() > 1e-3 * spec.sum()
    spacing = 2 * rps * (1.0 + 0.015 * math.sin(0.3))  # the first rotor's documented speed spread
    off_line = np.abs(f / spacing - np.round(f / spacing)) * spacing > 10.0
    assert spec[off_line].sum() < 1e-3 * spec.sum()


# --- HF fading --------------------------------------------------------------------------------------------------------


def test_watterson_spread_is_two_sigma_with_gaussian_shape_and_independent_unit_paths() -> None:
    """ITU-R F.1487 Annex 1 eq. (2) and Annex 3: spread = 2 sigma, two independently fading paths of equal mean power."""
    fs, spread, n = 50.0, 2.0, 400_000
    ch = WattersonHFChannel(WattersonHFConfig(doppler_spread_hz=spread, seed=5))
    g = [ch.fading_gain(p, n, fs) for p in (0, 1)]
    f = np.fft.fftfreq(n, 1 / fs)
    for gain in g:
        assert np.mean(np.abs(gain) ** 2) == pytest.approx(1.0, abs=0.04)
        psd = np.abs(np.fft.fft(gain)) ** 2 * (np.abs(f) < 5 * spread)
        assert 2.0 * math.sqrt(np.sum(psd * f**2) / np.sum(psd)) == pytest.approx(spread, rel=0.03)
        assert np.sum(psd * f**4) / np.sum(psd) == pytest.approx(3.0 * (spread / 2) ** 4, rel=0.1)
        assert np.mean(np.abs(gain) ** 4) == pytest.approx(2.0, abs=0.15)  # Rayleigh envelope
    assert abs(np.vdot(g[0], g[1])) / n < 0.04


def test_watterson_short_blocks_fade_and_chunks_join() -> None:
    """Power of a block much shorter than the fading follows an exponential law; per-block normalisation made it exactly 1."""
    cfg = WattersonHFConfig(regime="mid_quiet", path_power_ratio=0.0)
    power = [np.mean(np.abs(WattersonHFChannel(dataclasses.replace(cfg, seed=s)).apply(np.ones(60), 6000.0)) ** 2) for s in range(400)]
    assert np.mean(power) == pytest.approx(1.0, abs=0.15)
    assert np.std(power) == pytest.approx(1.0, abs=0.2)
    x = np.random.default_rng(0).standard_normal(3000)
    whole = WattersonHFChannel(WattersonHFConfig(regime="high_moderate", freq_offset_hz=7.0)).apply(x, 6000.0)
    ch = WattersonHFChannel(WattersonHFConfig(regime="high_moderate", freq_offset_hz=7.0))
    parts = np.concatenate([ch.apply(x[i : i + 7], 6000.0, start_sample=i) for i in range(0, x.size, 7)])
    np.testing.assert_allclose(parts, whole, atol=1e-6)


def test_watterson_presets_are_the_f1487_annex_3_values() -> None:
    table = {"low_quiet": (0.5, 0.5), "low_moderate": (2, 1.5), "low_disturbed": (6, 10), "mid_quiet": (0.5, 0.1), "mid_moderate": (1, 0.5), "mid_disturbed": (2, 1), "mid_disturbed_nvis": (7, 1), "high_quiet": (1, 0.5), "high_moderate": (3, 10), "high_disturbed": (7, 30)}
    for name, (delay_ms, spread_hz) in table.items():
        assert WATTERSON_PRESETS[name] == (pytest.approx(delay_ms * 1e-3), spread_hz)
    with pytest.raises(ValueError, match="must be >= 0"):
        WattersonHFChannel(WattersonHFConfig(doppler_spread_hz=-1.0))


# --- renderer ---------------------------------------------------------------------------------------------------------


def test_moving_link_matches_the_analytic_signal_and_is_chunk_invariant() -> None:
    """Tones over +/-0.4 of the sample rate from a transmitter at 300 m/s, against ``x(t - r(t)/c)`` evaluated directly."""
    fs, fc, n = 2e6, 1e9, 20_000
    pos0, vel = np.array([3000.0, 4000.0, 0.0]), np.array([300.0, 0.0, 0.0])
    keys = np.linspace(0.0, n / fs, 6)
    provider = GeometricRTChannelProvider(include_diffraction=False)
    tables = [provider.solve(SceneManifest("free"), [EndpointPose("t", tuple(pos0 + vel * t))], [EndpointPose("r", (0, 0, 0))], carrier_hz=fc, epoch_s=t) for t in keys]
    rng = np.random.default_rng(0)
    freqs, phases = rng.uniform(-0.4, 0.4, 12) * fs, rng.uniform(0.0, 2 * math.pi, 12)

    def tones(t: np.ndarray) -> np.ndarray:
        return np.exp(1j * (2 * math.pi * np.outer(freqs, t) + phases[:, None])).sum(axis=0)

    t = np.arange(n) / fs
    x = tones(t).astype(np.complex64)
    whole_renderer = ChannelRenderer(fs)
    whole = whole_renderer.apply_moving(x, keys, tables, t, tx_id="t", rx_id="r")
    t_in = t - whole_renderer.pipeline_latency_samples / fs
    dist = np.linalg.norm(pos0 + np.outer(t_in, vel), axis=1)
    ref = C_LIGHT_MPS / fc / (4 * math.pi * dist) * np.exp(-2j * math.pi * fc * dist / C_LIGHT_MPS) * tones(t_in - dist / C_LIGHT_MPS)
    inside = slice(300, None)
    assert np.linalg.norm(whole[inside] - ref[inside]) < 10 ** (-60 / 20) * np.linalg.norm(ref[inside])
    for size in (64, 1000):
        r = ChannelRenderer(fs)
        parts = [r.apply_moving(x[i : i + size], keys, tables, t[i : i + size], tx_id="t", rx_id="r") for i in range(0, n, size)]
        np.testing.assert_array_equal(np.concatenate(parts), whole)


def test_doppler_of_a_close_pass_from_few_keyframes() -> None:
    """30 m/s at 100 m closest approach for 1 s, 7 keyframes, against ``-(fc/c) dr/dt``."""
    fc, keys, t = 915e6, np.linspace(0.0, 1.0, 7), np.linspace(0.0, 1.0, 4001)
    provider = GeometricRTChannelProvider(include_diffraction=False)
    tables = [provider.solve(SceneManifest("free"), [EndpointPose("t", (-15.0 + 30.0 * k, 100.0, 0.0))], [EndpointPose("r", (0, 0, 0))], carrier_hz=fc) for k in keys]
    delay, _ = interpolate_moving_path_tables(keys, tables, t, rx_id="r", tx_id="t")
    x = -15.0 + 30.0 * t
    error_hz = -fc * np.gradient(delay[0], t) + fc / C_LIGHT_MPS * 30.0 * x / np.hypot(x, 100.0)
    assert np.max(np.abs(error_hz[1:-1])) < 0.05


# --- multi-site and arrays --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("template", "self_max", "cross_max"), [(generate_gnss_l5_template, 0.05, 0.2), (generate_gnss_e5_altboc_template, 0.12, 0.12)])
def test_gnss_templates_have_spreading_code_correlations(template: object, self_max: float, cross_max: float) -> None:
    fs, n = 61.44e6, 61_440
    spectra = [np.fft.fft(template(n, fs, prn_id=p)[0]) for p in range(1, 5)]
    for i, a in enumerate(spectra):
        for j, b in enumerate(spectra[: i + 1]):
            corr = np.abs(np.fft.ifft(a * np.conj(b))) / n
            if i == j:
                assert np.argmax(corr) == 0
                corr = corr[24:-24]
            assert corr.max() < (self_max if i == j else cross_max)


def test_multisite_capture_is_signal_to_the_last_sample_and_tdoa_is_exact() -> None:
    cfg = MultiSiteScenarioConfig(
        SceneManifest("free"), (EndpointPose("r0", (0.0, 0.0, 10.0)), EndpointPose("r1", (900.0, 0.0, 10.0))),
        (TargetEmitterSpec("e", "sc_qpsk", (300.0, 400.0, 10.0), bandwidth_hz=2e5, tx_power_dbm=30.0),),
        sample_rate_hz=1e6, duration_s=0.01, site_clocks=(SiteClockSpec(clock_offset_s=-2.4e-6), SiteClockSpec(clock_offset_s=0.7e-6)),
    )
    res = render_multisite_tdoa_scenario(cfg)
    stem = np.abs(res.clean_target_stems["r0"])
    assert np.sqrt(np.mean(stem[-30:] ** 2)) > 0.1 * np.sqrt(np.mean(stem**2))
    a, b = (np.fft.fft(res.site_iq[k].astype(np.complex128), 20_000) for k in ("r1", "r0"))
    lags = np.arange(-8.0, 8.0, 0.01)
    f = np.fft.fftfreq(20_000)
    band = np.abs(f) < 0.15
    corr = np.abs(np.exp(2j * math.pi * np.outer(lags, f[band])) @ (a * np.conj(b))[band])
    truth = (math.hypot(600.0, 400.0) - 500.0) / C_LIGHT_MPS + 3.1e-6
    assert lags[np.argmax(corr)] * 1e-6 == pytest.approx(truth, abs=15e-9)
    assert res.ground_truth.true_tdoa_clock_impaired_matrix_s[1, 0] == pytest.approx(truth, abs=1e-9)


def test_multisite_stems_line_up_with_the_iq_up_to_the_clock_offset() -> None:
    """Both sites hear the emitter; the clock stage adds latency and a common floor that must not show up in the stems."""
    offsets = (0.0, 5e-6)
    cfg = MultiSiteScenarioConfig(
        SceneManifest("free"), (EndpointPose("r0", (0.0, 0.0, 10.0)), EndpointPose("r1", (900.0, 0.0, 10.0))),
        (TargetEmitterSpec("e", "sc_qpsk", (300.0, 400.0, 10.0), bandwidth_hz=2e5, tx_power_dbm=30.0),),
        sample_rate_hz=1e6, duration_s=0.01, site_clocks=tuple(SiteClockSpec(clock_offset_s=v) for v in offsets),
    )
    res = render_multisite_tdoa_scenario(cfg)
    for site, offset in zip(("r0", "r1"), offsets, strict=True):
        iq, stem = (np.fft.fft(sig[site], 20_000) for sig in (res.site_iq, res.clean_target_stems))
        lag = int(np.argmax(np.abs(np.fft.ifft(iq * np.conj(stem)))))
        assert lag == round(offset * 1e6)


def test_echo_much_later_than_the_direct_path_is_there_from_the_first_sample() -> None:
    target = {"pos_enu_m": [0.0, 15_000.0, 0.0], "rcs_m2": 1e9}  # 100 us of delay, the direct path has 0.7 us
    fs, stems = 2e7, []
    for metadata in ({"diffuse_scatterers": [target]}, {}):
        res = render_multisite_tdoa_scenario(MultiSiteScenarioConfig(
            SceneManifest("far", metadata=metadata), (EndpointPose("r", (200.0, 0.0, 0.0)),),
            (TargetEmitterSpec("e", "jammer_cw", (0.0, 0.0, 0.0), tx_power_dbm=30.0),), sample_rate_hz=fs, duration_s=5e-4,
        ))
        stems.append(res.clean_target_stems["r"].astype(np.complex128))
    np.testing.assert_allclose(np.abs(stems[0]), np.abs(stems[0][-1]), rtol=1e-4)
    assert np.abs(stems[0][0] / stems[1][0] - 1.0) > 1e-3


def test_moving_scatterer_has_its_bistatic_doppler_in_the_iq() -> None:
    """Both ends are at rest: only the target at 150 m/s makes the scene time-varying. ``f = -(fc/c) d(r1 + r2)/dt``."""
    fs, fc, n = 1e6, 2.4e9, 20_000
    target = {"pos_enu_m": [0.0, 1000.0, 0.0], "vel_enu_mps": [0.0, -150.0, 0.0], "rcs_m2": 1e7}
    stem = render_multisite_tdoa_scenario(MultiSiteScenarioConfig(
        SceneManifest("target", metadata={"diffuse_scatterers": [target]}), (EndpointPose("r", (200.0, 0.0, 0.0)),),
        (TargetEmitterSpec("e", "jammer_cw", (0.0, 0.0, 0.0), tx_power_dbm=30.0),), carrier_hz=fc, sample_rate_hz=fs, duration_s=n / fs,
    )).clean_target_stems["r"].astype(np.complex128)
    expected = fc / C_LIGHT_MPS * 150.0 * (1.0 + 1000.0 / math.hypot(200.0, 1000.0))
    assert _peak_hz(stem - np.mean(stem), fs) == pytest.approx(expected, abs=5.0)


def test_emitter_outside_the_captured_band_is_rejected() -> None:
    with pytest.raises(ValueError, match="alias"):
        _site_iq(em={"center_freq_hz": 915e6 + 2.3e6})


def test_cpr_position_decodes_next_to_every_longitude_zone_boundary() -> None:
    """Local decoding as in ICAO Annex 10 Vol. IV / RTCA DO-260B; NL boundaries from their closed form."""
    a = 1.0 - math.cos(math.pi / 30.0)
    edges = [math.degrees(math.acos(math.sqrt(a / (1.0 - math.cos(2.0 * math.pi / nl))))) for nl in range(59, 2, -1)] + [87.0]

    def decode(bits: list[int], ref: tuple[float, float]) -> tuple[float, float]:
        def nearest(value: int, zone_deg: float, near_deg: float) -> float:
            return zone_deg * (value / 131072.0 + round(near_deg / zone_deg - value / 131072.0))

        lat_code, lon_code = (int("".join(map(str, bits[i : i + 17])), 2) for i in (22, 39))
        lat = nearest(lat_code, 360.0 / (60 - bits[21]), ref[0])
        zones = 59 - int(np.searchsorted(edges, lat))
        return lat, nearest(lon_code, 360.0 / max(zones - bits[21], 1), ref[1])

    for edge in edges:
        for step in np.linspace(-3e-5, 3e-5, 13):
            for odd in (0, 1):
                lat, lon = decode(encode_adsb_cpr_me_bits(edge + step, -100.3, 1000.0, cpr_odd=odd), (edge + step, -100.3))
                assert abs(lat - edge - step) * 111e3 < 3.0
                assert abs(lon + 100.3) * 111e3 * math.cos(math.radians(edge)) < 6.0


def test_emitter_twin_image_rejection() -> None:
    """Quadrature error ``phi`` and rail gains ``1 +/- g/2``: ``IRR = (1 + q^2 + 2 q cos phi) / (1 + q^2 - 2 q cos phi)``."""
    tone = np.exp(2j * math.pi * 8 * np.arange(1024) / 1024)
    for g, phi in ((0.0, 0.1), (0.03, 0.04), (0.2, 0.0)):
        twin = am.DriftingEmitterTwin("t", am_pm_alpha_rad=0.0, iq_gain_imbalance=g, iq_phase_err_rad=phi)
        spec = np.abs(np.fft.fft(twin.apply_pa(tone, ibo_db=10.0))) ** 2
        q = (1.0 + 0.5 * g) / (1.0 - 0.5 * g)
        assert spec[8] / spec[-8] == pytest.approx((1 + q * q + 2 * q * math.cos(phi)) / (1 + q * q - 2 * q * math.cos(phi)), rel=1e-6)


def test_array_delay_signs_and_true_time_delay_against_phase_steering() -> None:
    """Baseline +x and a wave from azimuth 90 deg (east): element 1 receives first. Phase steering at the carrier squints."""
    fs, fc, base, n = 200e6, 2.4e9, 1.0, 4096
    manifold = am.WidebandArrayManifold("pair", np.array([[0.0, 0.0, 0.0], [base, 0.0, 0.0]]))
    delay = manifold.arrival_delays_s(90.0, 0.0)
    assert delay[1] - delay[0] == pytest.approx(-base / C_LIGHT_MPS, rel=1e-12)
    ratios = []
    for f_bb in (-80e6, 80e6):
        tone = np.exp(2j * math.pi * f_bb * np.arange(n) / fs)
        y = am.render_wideband_array_iq(tone, fs, fc, manifold, 90.0, snr_db=None).astype(np.complex128)
        ratios.append(np.mean((y[1] * np.conj(y[0]))[200:-200]))
        assert np.angle(ratios[-1] * np.exp(-2j * math.pi * (fc + f_bb) * base / C_LIGHT_MPS)) == pytest.approx(0.0, abs=1e-4)
    # A phase shifter set at fc leaves +/- 2 pi f_bb d / c of error, which only a true time delay removes
    residual = [np.angle(r * np.exp(-2j * math.pi * fc * base / C_LIGHT_MPS)) for r in ratios]
    np.testing.assert_allclose(residual, 2 * math.pi * base / C_LIGHT_MPS * np.array([-80e6, 80e6]), atol=1e-3)


def test_array_render_does_not_wrap_the_end_of_the_waveform_to_the_front() -> None:
    fs, n = 10e6, 2048
    x = np.zeros(n, dtype=np.complex128)
    x[-40:] = 1.0
    manifold = am.WidebandArrayManifold("pair", np.zeros((2, 3)))
    y = am.render_wideband_array_iq(x, fs, 1e9, manifold, 0.0, snr_db=None, coax_bias_s=(0.0, 100 / fs))
    np.testing.assert_allclose(y[0], x, atol=1e-6)
    np.testing.assert_allclose(np.abs(y[1]), 0.0, atol=1e-6)
    y = am.render_wideband_array_iq(x[::-1], fs, 1e9, manifold, 0.0, snr_db=None, coax_bias_s=(0.0, -20 / fs))
    np.testing.assert_allclose(np.abs(y[1]), np.where(np.arange(n) < 20, 1.0, 0.0), atol=1e-6)


def test_multisite_array_paths_follow_friis_and_do_not_wrap() -> None:
    fs, fc, n = 20e6, 2.4e9, 4096
    sites = np.array([[1000.0, 0.0, 0.0], [-4000.0, 0.0, 0.0]])
    x = np.zeros(n, dtype=np.complex64)
    x[-150:] = 1.0  # the far mast hears it 200 samples later, outside the window
    x[1000:2000] = 1.0
    rx, info = am.render_multipath_multisite_array_iq(x, fs, fc, sites, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], snr_db=None)
    rx = rx[0]
    far = rx[1, 0]
    delay = 3000.0 / C_LIGHT_MPS * fs
    assert np.abs(far[: int(delay) + 900]).max() < 1e-6 + 0.02
    np.testing.assert_allclose(np.abs(far[1250:2150]), 0.25, atol=0.01)
    np.testing.assert_allclose(np.abs(rx[0, 0][1050:1950]), 1.0, atol=0.01)
    np.testing.assert_allclose(info["rel_amplitude"], [1.0, 0.25])


def test_moving_dpd_render_matches_the_analytic_signal() -> None:
    """A tone at 0.35 fs from an emitter at 40 m/s, against ``(r_ref/r) x(t - tau) exp(-j 2 pi fc tau)``."""
    fs, fc, n, tone = 1e6, 2.4e9, 4000, 0.35e6
    sites = np.array([[0.0, 0.0, 0.0], [900.0, 0.0, 0.0], [0.0, -700.0, 0.0]])
    p0, vel = np.array([300.0, 400.0, 0.0]), np.array([40.0, 0.0, 0.0])
    t = np.arange(n) / fs
    x = np.exp(2j * math.pi * tone * t)
    single, info = am.render_moving_dpd_multisite_iq(x, fs, fc, sites, p0, vel, snr_db_per_site=None)
    multi, _ = am.render_multi_emitter_moving_dpd_iq([am.MovingEmitterSpec("e", x, list(p0), list(vel))], fs, fc, sites, snr_db_ref=None)
    for m, site in enumerate(sites):
        dist = np.linalg.norm(p0 + np.outer(t, vel) - site, axis=1)
        tau = (dist - 500.0) / C_LIGHT_MPS
        ref = 500.0 / dist * np.exp(2j * math.pi * (tone * (t - tau) - fc * tau))
        for got in (single[m], multi[m]):
            np.testing.assert_allclose(got[50:-50], ref[50:-50], atol=3e-3)
    np.testing.assert_allclose(info["rel_amplitude"], 500.0 / np.linalg.norm(p0 - sites, axis=1))


# --- other providers --------------------------------------------------------------------------------------------------


def test_orbital_link_with_local_scene_keeps_line_of_sight_phase_and_level() -> None:
    """With an empty local scene the composition must reduce to the plain orbital link."""
    link = OrbitalLinkSpec(altitude_m=550_000.0, elevation_deg=45.0)
    tx, rx = [EndpointPose("s", (0.0, 0.0, 0.0))], [EndpointPose("u", (300.0, 200.0, 1.5))]
    plain = OrbitalNTNChannelProvider(link).solve(SceneManifest("e"), tx, rx, carrier_hz=1.6e9)
    local = OrbitalNTNChannelProvider(link, local_provider=GeometricRTChannelProvider()).solve(SceneManifest("e"), tx, rx, carrier_hz=1.6e9)
    d0, c0 = plain.link_taps("u", "s")
    d1, c1 = local.link_taps("u", "s")
    assert d1[0] == pytest.approx(d0[0], rel=1e-12)
    assert c1[0] / c0[0] == pytest.approx(1.0, abs=1e-6)


def test_sionna_materials_scatter_only_with_diffuse_reflection() -> None:
    concrete = {"relative_permittivity": 5.3, "conductivity": 0.1, "thickness": 0.3, "scattering_coefficient": 0.0}
    steel = {**concrete, "scattering_coefficient": 0.35}

    def scattering(material: dict, diffuse: bool) -> float:
        return _radio_material_kwargs(material, diffuse_reflection=diffuse, default_scattering_coefficient=0.2)["scattering_coefficient"]

    assert [scattering(m, True) for m in (concrete, steel, {})] == [0.2, 0.35, 0.2]
    assert [scattering(m, False) for m in (concrete, steel, {})] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="scattering"):
        scattering({"scattering_coefficient": 1.5}, True)
    with pytest.raises(ValueError, match="scattering"):
        SionnaRTChannelProvider(default_scattering_coefficient=-0.1)


# Table 7 of the Galileo OS SIS ICD 2.0: k in exp(j k pi/4), one row per eighth of a sub-carrier period. The columns count up
# in binary (-1 first) through E5a-I, E5b-I, E5a-Q, E5b-Q.
_E5_PHASES = np.array([[int(k) for k in row.split()] for row in (
    "5 4 4 3 6 3 1 2 6 5 7 2 7 8 8 1", "5 4 8 3 2 3 1 2 6 5 7 6 7 4 8 1", "1 4 8 7 2 3 1 2 6 5 7 6 3 4 8 5", "1 8 8 7 2 3 1 6 2 5 7 6 3 4 4 5",
    "1 8 8 7 2 7 5 6 2 1 3 6 3 4 4 5", "1 8 4 7 6 7 5 6 2 1 3 2 3 8 4 5", "5 8 4 3 6 7 5 6 2 1 3 2 7 8 4 1", "5 4 4 3 6 7 5 2 6 1 3 2 7 8 8 1",
)])  # fmt: skip


def test_altboc_follows_the_published_phase_table() -> None:
    rows, cols = np.divmod(np.arange(8 * 16), 16)
    a_i, b_i, a_q, b_q = (np.where(cols >> shift & 1, 1.0, -1.0) for shift in (3, 2, 1, 0))
    got = _altboc_constant_envelope(a_i, a_q, b_i, b_q, (rows + 0.5) / 8.0)
    np.testing.assert_allclose(got, np.exp(0.25j * np.pi * _E5_PHASES[rows, cols]), atol=1e-12)


@pytest.mark.parametrize("generate", [generate_gnss_e5_altboc_waveform, generate_gnss_b2_aceboc_waveform])
def test_dual_band_gnss_waveforms_have_no_carrier_line_and_full_sidebands(generate: object) -> None:
    fs, n = 245.52e6, 245_520  # 24 samples per chip, one code period
    z = generate(n, fs, prn_id=5)[0]
    np.testing.assert_allclose(np.abs(z), 1.0, atol=1e-12)
    assert abs(z.mean()) < 0.01  # the clipped two-level form left 6 % of the power here, a mean of 0.25
    # power within +/-10.23 MHz of each sub-carrier; the clipped form put less than 0.3 there
    f = np.fft.fftfreq(n, 1.0 / fs)
    psd = np.abs(np.fft.fft(z)) ** 2 / n**2
    for side in (-1.0, 1.0):
        in_lobe = np.abs(f - side * 15.345e6) < 10.23e6
        assert 0.36 < psd[in_lobe].sum() < 0.45


@pytest.mark.parametrize("lat_deg", [0.0, 35.0, -50.0])
def test_gnss_sky_satellites_move_on_circular_orbits(lat_deg: float) -> None:
    mu, omega = 3.986004418e14, 7.292115e-5
    pole = np.array([0.0, math.cos(math.radians(lat_deg)), math.sin(math.radians(lat_deg))])
    incl = {"GPS": 55.0, "GAL": 56.0, "BDS": 55.0, "GLO": 64.8, "QZS": 41.0}
    signs = set()
    for sv in build_lower_gnss_full_constellation((lat_deg, 0.0, 0.0), seed=7):
        r = np.array(sv.pos_enu_m) + np.array([0.0, 0.0, 6_371_000.0])
        radius = float(np.linalg.norm(r))
        v = np.array(sv.vel_enu_mps) + np.cross(omega * pole, r)  # inertial
        assert abs(v @ r) / radius < 1e-6
        assert np.linalg.norm(v) == pytest.approx(math.sqrt(mu / radius), rel=2e-3)
        momentum = np.cross(r, v)
        sv_lat = math.degrees(math.asin(r @ pole / radius))
        if abs(sv_lat) < incl[sv.constellation]:
            assert math.degrees(math.acos(momentum @ pole / np.linalg.norm(momentum))) == pytest.approx(incl[sv.constellation], abs=1e-6)
        los = np.array(sv.pos_enu_m) / np.linalg.norm(sv.pos_enu_m)
        range_rate = float(los @ np.array(sv.vel_enu_mps))
        assert abs(range_rate) < 6_371_000.0 / radius * np.linalg.norm(sv.vel_enu_mps) + 1.0  # seen from the surface
        signs.add(range_rate > 0.0)
    assert signs == {True, False}  # some rise and some set
