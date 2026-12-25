"""DAB, HD Radio and DRM against tables of the standards, structural identities and end-to-end reception."""

from __future__ import annotations

import numpy as np
import pytest

from torchsig.protocols.broadcast import dab, drm, hd_radio
from torchsig.world.contracts import WaveformSource


def _impair(iq: np.ndarray, fs: float, *, skip: int, cfo: float, snr_db: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    y = iq[skip:] * np.exp(2j * np.pi * cfo / fs * np.arange(iq.size - skip))
    return y + (rng.normal(size=y.size) + 1j * rng.normal(size=y.size)) * 10 ** (-snr_db / 20) / np.sqrt(2.0)


# --- DAB (EN 300 401) --------------------------------------------------------------------------------------------------------


def test_dab_tables() -> None:
    assert "".join(map(str, dab._prbs()[:16])) == "0000011110111110"  # table 28
    carriers = dab._carriers()[dab._frequency_interleaver()]  # table 44
    assert carriers[:12].tolist() == [-513, -14, 329, 692, -733, 13, 680, 273, -36, 43, 85, -432]
    assert carriers[[1533, 1534]].tolist() == [652, 606]
    assert np.array_equal(np.sort(carriers), dab._carriers())
    # capacity units of EEP profiles: 1-A..4-A are 12, 8, 6, 4 units per 8 kbit/s
    for protection, bitrate, units in (("1-A", 128, 192), ("2-A", 128, 128), ("3-A", 128, 96), ("4-A", 128, 64), ("3-B", 128, 72)):
        sub = dab.DabSubchannel(1, 0, bitrate, protection)
        assert sub.size_cu == units
        assert dab._code_mask(dab._eep_blocks(protection, bitrate)).sum() == 64 * units
    assert dab._code_mask(dab._FIC_BLOCKS).sum() == 2304


def test_dab_phase_reference_is_a_channel_sounder() -> None:
    """The phase reference symbol has constant spectrum and a cyclic autocorrelation without strong side peaks."""
    spectrum = np.zeros(2048, dtype=complex)
    spectrum[dab._carriers()] = dab._phase_reference()
    corr = np.abs(np.fft.ifft(np.abs(spectrum) ** 2))
    assert corr[0] == pytest.approx(1536 / 2048)
    shifted = np.abs(np.fft.ifft(spectrum * np.conj(np.roll(spectrum, 1))))
    assert shifted.max() < 0.25 * corr[0]  # one-carrier frequency error destroys the peak


def test_dab_reception_with_multiplex_and_tii() -> None:
    cfg = dab.DabConfig(tii=(5, 3))
    iq, fs, truth = dab.modulate_dab(cfg, 6, seed=2)
    assert truth["frame_len"] / fs == pytest.approx(96e-3)
    r = dab.demodulate_dab(_impair(iq, fs, skip=50000, cfo=4321.0, snr_db=12.0))
    assert r["fib_errors"] == 0
    assert r["cfo_hz"] == pytest.approx(4321.0, abs=2.0)
    assert set(r["payload"]) == {s.subchannel_id for s in cfg.subchannels}
    for sid, got in r["payload"].items():
        assert np.array_equal(got, truth["payload"][sid][r["first_cif"] : r["first_cif"] + len(got)])
    assert "TORCHSIG DAB" in {str(v).strip() for v in r["info"]["labels"].values()}


@pytest.mark.parametrize("services", [1, 5, 11, 23, 28])
def test_dab_information_channel_carries_every_service_and_label(services: int) -> None:
    cfg = dab.DabConfig(tuple(dab.DabSubchannel(i, 6 * i, 8, "3-A", f"S{i}") for i in range(services)))
    labels = set()
    for frame in range(services + 1):
        info = dab._parse_fibs(dab._fibs(cfg, frame))
        assert set(info["subchannels"]) == set(range(services))
        assert info["cif_count"] == 4 * frame
        labels |= set(info["labels"].values())
    assert labels == {cfg.label, *(f"S{i}" for i in range(services))}


def test_dab_rejects_a_multiplex_that_overflows_the_information_channel() -> None:
    with pytest.raises(ValueError):
        dab.DabConfig(tuple(dab.DabSubchannel(i, 6 * i, 8) for i in range(33)))


# --- HD Radio (NRSC-5) --------------------------------------------------------------------------------------------------------


def test_hd_radio_framing_identities() -> None:
    p1, pids = hd_radio._interleaver()
    assert p1.size == 146176 * 5 // 2  # P1 transfer frame of service mode MP1
    assert np.array_equal(np.sort(np.concatenate([p1, pids])), np.arange(512 * 720))  # every matrix cell exactly once
    assert not (hd_radio._system_control().reshape(16, 32, 22).sum(axis=1) % 2).any()
    assert 65536 / 44100 * hd_radio.HD_RADIO_SAMPLE_RATE_HZ == 512 * 2160  # frame of 1.486 s holds 512 symbols


@pytest.mark.parametrize(("lower", "upper"), [(-23.0, -23.0), (-20.0, -14.0)])
def test_hd_radio_hybrid_spectrum_and_reception(lower: float, upper: float) -> None:
    iq, fs, truth = hd_radio.modulate_hd_radio(hd_radio.HdRadioConfig(lower, upper), 2, seed=4)
    f, psd = np.fft.fftfreq(iq.size, 1 / fs), np.abs(np.fft.fft(iq)) ** 2

    def band(lo: float, hi: float) -> float:
        return float(psd[(f > lo) & (f < hi)].sum())

    host = band(-125e3, 125e3)
    assert 10 * np.log10(band(-199e3, -129e3) / host) == pytest.approx(lower, abs=0.3)
    assert 10 * np.log10(band(129e3, 199e3) / host) == pytest.approx(upper, abs=0.3)
    assert band(205e3, 370e3) + band(-370e3, -205e3) < 3e-3 * (band(129e3, 199e3) + band(-199e3, -129e3))
    r = hd_radio.demodulate_hd_radio(_impair(iq, fs, skip=100_000, cfo=700.0, snr_db=35.0))
    assert np.array_equal(r["p1_bits"][0], truth["p1_bits"][1])
    assert np.array_equal(r["pids_bits"][0], truth["pids_bits"][1])
    assert r["cfo_hz"] == pytest.approx(700.0, abs=3.0)


def test_fm_stereo_source_is_a_waveform_source() -> None:
    src = hd_radio.FmStereoSource(seed=1)
    assert isinstance(src, WaveformSource)
    whole = src.read(47_000, 3000)
    assert np.array_equal(np.concatenate([src.read(47_000, 1111), src.read(48_111, 1889)]), whole)
    assert np.allclose(np.abs(whole), 1.0, atol=1e-3)


def test_fm_programmes_of_two_stations_are_independent_and_endless() -> None:
    """Stations that share a programme would correlate, and a programme that ends leaves a bare carrier without range resolution."""
    a, b = hd_radio.FmStereoSource(seed=1), hd_radio.FmStereoSource(seed=2)
    fs = a.sample_rate_hz

    def frequency(src: hd_radio.FmStereoSource, second: int) -> np.ndarray:
        iq = src.read(int(second * fs), int(fs))
        return np.angle(iq[1:] * np.conj(iq[:-1])) * fs / (2 * np.pi)

    first, late, other = frequency(a, 1), frequency(a, 6), frequency(b, 1)
    for deviation in (first, late, other):
        assert 15e3 < deviation.std() < 21e3
        assert np.mean(np.abs(deviation) > 75e3) < 1e-3
    assert abs(np.corrcoef(first, other)[0, 1]) < 0.15  # the 19 kHz pilot and RDS are common
    assert abs(np.corrcoef(first, late)[0, 1]) < 0.15
    iq = a.read(int(6 * fs), int(fs))
    psd = np.fft.fftshift(np.abs(np.fft.fft(iq)) ** 2)
    share = np.cumsum(psd) / psd.sum()
    assert (np.searchsorted(share, 0.995) - np.searchsorted(share, 0.005)) == pytest.approx(100e3, rel=0.12)  # 1 Hz bins; BROADCAST_BANDS value


# --- DRM (ES 201 980) ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "cells"),
    [  # tables 41-45: MSC cells per super frame for each spectrum occupancy
        ("A", {0: 3778, 1: 4268, 2: 7897, 3: 8877, 4: 16394, 5: 18354}),
        ("B", {0: 2900, 1: 3330, 2: 6153, 3: 7013, 4: 12747, 5: 14323}),
        ("C", {3: 5532, 5: 11603}),
        ("D", {3: 3679, 5: 7819}),
        ("E", {0: 29842}),
    ],
)
def test_drm_cell_budget(mode: str, cells: dict[int, int]) -> None:
    assert set(drm._MODES[mode].carriers) == set(cells)
    for occupancy, count in cells.items():
        lay = drm._layout(mode, occupancy)
        assert lay.msc.size == count
        assert lay.fac.shape == ((4, 244) if mode == "E" else (3, 65))


def test_drm_reference_phases_agree_between_tables() -> None:
    """Gain references that coincide with AFS references of mode E must have the tabulated AFS phase."""
    m, shared = drm._MODES["E"], 0
    for (_, s), phases in drm._AFS_PHASES.items():
        for k, value in zip(drm._AFS_CARRIERS, phases, strict=True):
            if (k - m.k0 - m.x * (s % m.y)) % (m.x * m.y) == 0:
                assert drm._reference_phase(m, s, k) == value
                shared += 1
    assert shared > 20


def test_drm_frame_durations_and_crc() -> None:
    for mode, seconds in (("A", 1.2), ("B", 1.2), ("C", 1.2), ("D", 1.2), ("E", 0.4)):
        cfg = drm.DrmConfig("E", 0, "16qam", "4qam") if mode == "E" else drm.DrmConfig(mode)
        assert cfg.superframe_len / cfg.sample_rate_hz == pytest.approx(seconds, abs=1e-12)
    check = drm._crc8(np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8)))
    assert np.packbits(check)[0] == 0x4B  # CRC-8/SAE-J1850 catalogue value: same polynomial, preset and inversion


@pytest.mark.parametrize(
    "cfg",
    [
        drm.DrmConfig("A", 5),
        drm.DrmConfig("B", 3, service_id=0xABCDEF),
        drm.DrmConfig("C", 3, "16qam", "4qam"),
        drm.DrmConfig("D", 5, "16qam", "4qam"),
        drm.DrmConfig("E", 0, "16qam", "4qam"),
    ],
)
def test_drm_reception(cfg: drm.DrmConfig) -> None:
    iq, fs, truth = drm.modulate_drm(cfg, 2, seed=6)
    y = _impair(iq + 0.3 * np.roll(iq, 20), fs, skip=9000, cfo=123.4, snr_db=25.0)
    r = drm.demodulate_drm(y, cfg)
    assert r["fac_ok"].all()
    assert r["start_sample"] == pytest.approx(cfg.superframe_len - 9000, abs=2)
    assert r["cfo_hz"] == pytest.approx(123.4, abs=0.5)
    assert np.array_equal(r["msc_bits"][0], truth["msc_bits"][1])
    assert np.array_equal(r["sdc_bits"][0], truth["sdc_bits"][1])
    if cfg.mode == "B":
        assert int("".join(map(str, r["fac_bits"][0][20:44])), 2) == 0xABCDEF


def test_drm_rejects_undefined_combinations() -> None:
    for args in (("C", 0), ("E", 0, "64qam"), ("B", 3, "4qam"), ("F", 3)):
        with pytest.raises(ValueError):
            drm.DrmConfig(*args)
