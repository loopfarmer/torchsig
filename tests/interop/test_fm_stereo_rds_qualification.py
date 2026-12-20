"""Independent interoperability qualification for SigMF streaming and Stereo FM + RDS."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import signal as sp_signal

if TYPE_CHECKING:
    from pathlib import Path

from tests.interop.docker_runner import docker_available, image_available, run_in_interop_container
from torchsig.content.sources import SyntheticStereoProgramSource
from torchsig.protocols.base import EvidenceReport
from torchsig.protocols.broadcast.fm_stereo import (
    RDS_BITRATE_HZ,
    RDS_OFFSETS,
    RDS_POLY,
    FMRDSConfig,
    FMRDSStereoEmitter,
)
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig
from torchsig.signals.signal_types import Signal
from torchsig.utils.file_handlers.sigmf import SigMFReader, SigMFStreamWriter, SigMFWriter


def _rds_syndrome(word26: int) -> int:
    reg = word26 & 0x3FFFFFF
    for shift in range(25, 9, -1):
        if (reg >> shift) & 1:
            reg ^= RDS_POLY << (shift - 10)
    return reg & 0x3FF


def _decode_fm_mpx_and_rds(iq: np.ndarray, fs_hz: float, peak_dev_hz: float, audio_level: float) -> dict[str, object]:
    """Independent reference FM stereo + IEC 62106 RDS decoder (reads IQ only)."""
    # 1. FM polar discriminator
    dphi = np.angle(iq[1:].astype(np.complex128) * np.conj(iq[:-1].astype(np.complex128)))
    mpx = dphi * (fs_hz / (2.0 * math.pi * peak_dev_hz))

    # 2. 19 kHz pilot frequency check + analytic phase tracking
    fft_n = 1 << 18
    seg = mpx[: min(fft_n, mpx.size)]
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win, n=fft_n))
    freqs = np.fft.rfftfreq(fft_n, d=1.0 / fs_hz)
    mask_19 = (freqs >= 18_000.0) & (freqs <= 20_000.0)
    f_pilot_est = float(freqs[mask_19][int(np.argmax(spec[mask_19]))])

    sos_bp19 = sp_signal.butter(4, [18_500.0, 19_500.0], btype="bandpass", fs=fs_hz, output="sos")
    pilot_band = sp_signal.sosfiltfilt(sos_bp19, mpx)
    # Analytic signal of sin(phi) is -j*exp(+j*phi), so +1j * hilbert(sin(phi)) -> +exp(+j*phi)
    analytic_19 = 1j * sp_signal.hilbert(pilot_band)
    u19 = analytic_19 / np.maximum(np.abs(analytic_19), 1e-12)

    # 3. Coherent mono (L+R) & stereo (L-R) demodulation
    sos_15k = sp_signal.butter(6, 15_000.0, fs=fs_hz, output="sos")
    sum_lr = sp_signal.sosfiltfilt(sos_15k, mpx) / audio_level
    sin_38 = np.imag(u19 * u19)
    diff_lr = sp_signal.sosfiltfilt(sos_15k, mpx * (2.0 * sin_38)) / audio_level
    left = 0.5 * (sum_lr + diff_lr)
    right = 0.5 * (sum_lr - diff_lr)

    # Undo 75 us pre-emphasis (pole 22 kHz matching ITU-R BS.450 curve)
    tau1 = 75e-6
    tau2 = 1.0 / (2.0 * math.pi * 22_000.0)
    b_d, a_d = sp_signal.bilinear([tau2, 1.0], [tau1, 1.0], fs=fs_hz)
    sos_de = sp_signal.tf2sos(b_d, a_d)
    left = sp_signal.sosfilt(sos_de, left)
    right = sp_signal.sosfilt(sos_de, right)

    # 4. Coherent 57 kHz RDS BPSK + biphase symbol matched filter & IEC 62106 sync
    cos_57 = np.real(u19 * u19 * u19)
    sos_rds = sp_signal.butter(4, 2_400.0, fs=fs_hz, output="sos")
    rds_bb = sp_signal.sosfiltfilt(sos_rds, mpx * (2.0 * cos_57))

    spb = fs_hz / RDS_BITRATE_HZ
    n_bits = int(math.floor((rds_bb.size - int(spb)) / spb)) - 2
    sym_scores = np.zeros(n_bits, dtype=np.float64)
    for k in range(1, n_bits + 1):
        i0 = int(round(k * spb))
        i1 = int(round((k + 1) * spb))
        if i1 > rds_bb.size:
            break
        u = np.linspace(0.0, 1.0, i1 - i0, endpoint=False)
        basis = np.sin(2.0 * math.pi * u)
        sym_scores[k - 1] = float(np.dot(rds_bb[i0:i1], basis))

    raw_diff = (sym_scores >= 0.0).astype(np.uint8)
    # Handle 180-deg phase inversion on u19 if any by testing both polarities, plus differential decode
    ps_chars = [" "] * 8
    rt_chars = [" "] * 64
    groups_ok = 0
    pi_decoded: int | None = None

    for polarity in (0, 1):
        d = raw_diff ^ polarity
        info = d[1:] ^ d[:-1]
        pos = 0
        while pos + 104 <= info.size:
            w1 = 0
            for b in info[pos : pos + 26]:
                w1 = (w1 << 1) | int(b)
            if _rds_syndrome(w1) == RDS_OFFSETS["A"]:
                w2 = w3 = w4 = 0
                for b in info[pos + 26 : pos + 52]:
                    w2 = (w2 << 1) | int(b)
                for b in info[pos + 52 : pos + 78]:
                    w3 = (w3 << 1) | int(b)
                for b in info[pos + 78 : pos + 104]:
                    w4 = (w4 << 1) | int(b)
                if (
                    _rds_syndrome(w2) == RDS_OFFSETS["B"]
                    and _rds_syndrome(w3) == RDS_OFFSETS["C"]
                    and _rds_syndrome(w4) == RDS_OFFSETS["D"]
                ):
                    groups_ok += 1
                    pi_decoded = w1 >> 10
                    b2 = w2 >> 10
                    b3 = w3 >> 10
                    b4 = w4 >> 10
                    gtype = (b2 >> 12) & 0xF
                    ver = (b2 >> 11) & 1
                    if gtype == 0 and ver == 0:
                        seg_ps = b2 & 0x03
                        ps_chars[2 * seg_ps] = chr((b4 >> 8) & 0x7F)
                        ps_chars[2 * seg_ps + 1] = chr(b4 & 0x7F)
                    elif gtype == 2 and ver == 0:
                        seg_rt = b2 & 0x0F
                        rt_chars[4 * seg_rt + 0] = chr((b3 >> 8) & 0x7F)
                        rt_chars[4 * seg_rt + 1] = chr(b3 & 0x7F)
                        rt_chars[4 * seg_rt + 2] = chr((b4 >> 8) & 0x7F)
                        rt_chars[4 * seg_rt + 3] = chr(b4 & 0x7F)
                    pos += 104
                    continue
            pos += 1
        if groups_ok > 0:
            break

    return {
        "pilot_freq_hz": f_pilot_est,
        "left": left,
        "right": right,
        "groups_ok": groups_ok,
        "pi_code": pi_decoded,
        "ps_name": "".join(ps_chars),
        "radio_text": "".join(rt_chars).split("\r", 1)[0],
    }


def test_sigmf_writer_single_freq_and_stream_partial_reload(tmp_path: Path) -> None:
    sig = Signal(data=np.ones(100, dtype=np.complex64), sample_rate=480_000.0, center_freq=99_500_000.0, class_name="fm")
    wdir = tmp_path / "batch_single"
    with SigMFWriter(wdir, datatype="ci16_le", full_scale=2.0) as w:
        w.write(0, [sig])
    reader = SigMFReader(wdir)
    loaded = reader.read(0)
    assert float(loaded["center_freq"]) == pytest.approx(99_500_000.0)
    # full_scale=2.0 maps real=1.0 cleanly to half full-scale (~16384), ignoring _PRESCALED_IQ_THRESHOLD
    assert abs(float(np.mean(loaded.data.real)) - 16383.5) < 2.0

    # SigMFStreamWriter + partial last window reader
    stem = tmp_path / "stream_out" / "rec0"
    iq_all = (np.arange(1, 251, dtype=np.float32) / 250.0 + 0.0j).astype(np.complex64)
    with SigMFStreamWriter(stem, sample_rate_hz=480_000.0, center_freq_hz=99_500_000.0) as sw:
        sw.write_chunk(iq_all[:100])
        sw.write_chunk(iq_all[100:])
    with pytest.raises(ValueError, match="not divisible"):
        SigMFReader(stem.with_suffix(".sigmf-data"), num_iq_samples=100, allow_partial_last_record=False)
    part_reader = SigMFReader(stem.with_suffix(".sigmf-data"), num_iq_samples=100, allow_partial_last_record=True)
    assert len(part_reader) == 3
    assert len(part_reader.read(2).data) == 50


def test_fm_stereo_rds_sigmf_end_to_end_independent_decode(tmp_path: Path) -> None:
    duration_s = 3.0
    audio_src = SyntheticStereoProgramSource(sample_rate_hz=48_000, duration_s=duration_s, left_freq_hz=1000.0, right_freq_hz=2500.0, include_silence=True)
    fm_cfg = FMRDSConfig(emitter_id="studio_a", center_freq_hz=99_500_000.0, native_sample_rate_hz=480_000.0, ps_name="TESTFM  ", radio_text="TORCHSIG SESSION\r")
    emitter = FMRDSStereoEmitter(fm_cfg, audio_src)

    sess_cfg = SessionConfig(
        session_id="fm_rds_qual",
        seed=20261214,
        duration_s=duration_s,
        emitters=(EmitterSpec("studio_a", "fm.broadcast.stereo.rds", 99_500_000.0, 480_000.0),),
        receivers=(ReceiverSpec("rx_0", 99_500_000.0, 480_000.0),),
    )
    renderer = SessionRenderer(sess_cfg, {"studio_a": emitter})
    total_samples = round(duration_s * 480_000)

    stem = tmp_path / "fm_station"
    with SigMFStreamWriter(stem, sample_rate_hz=480_000.0, center_freq_hz=99_500_000.0, description="Stereo FM+RDS qual") as writer:
        for blk in renderer.render_chunks("rx_0", total_samples, 120_000):
            writer.write_chunk(blk.post_rx_iq)

    reloaded = SigMFReader(stem.with_suffix(".sigmf-data"))
    iq_rx = reloaded.read(0).data
    dec = _decode_fm_mpx_and_rds(iq_rx, fs_hz=480_000.0, peak_dev_hz=fm_cfg.peak_deviation_hz, audio_level=fm_cfg.audio_level)

    pilot_err_hz = abs(float(dec["pilot_freq_hz"]) - 19_000.0)
    assert pilot_err_hz < 1.0

    # Check stereo separation in L-only (0.1..0.8 s) and R-only (1.0..1.7 s), plus true silence (1.9..2.15 s)
    left = dec["left"]  # type: ignore[assignment]
    right = dec["right"]  # type: ignore[assignment]
    l_seg = slice(round(0.15 * 480_000), round(0.75 * 480_000))
    r_seg = slice(round(1.05 * 480_000), round(1.65 * 480_000))
    s_seg = slice(round(1.90 * 480_000), round(2.15 * 480_000))

    rms_l_in_l = float(np.sqrt(np.mean(left[l_seg] ** 2)))  # type: ignore[index]
    rms_r_in_l = float(np.sqrt(np.mean(right[l_seg] ** 2)))  # type: ignore[index]
    sep_l_db = 20.0 * math.log10(rms_l_in_l / max(1e-9, rms_r_in_l))
    assert sep_l_db >= 25.0

    rms_r_in_r = float(np.sqrt(np.mean(right[r_seg] ** 2)))  # type: ignore[index]
    rms_l_in_r = float(np.sqrt(np.mean(left[r_seg] ** 2)))  # type: ignore[index]
    sep_r_db = 20.0 * math.log10(rms_r_in_r / max(1e-9, rms_l_in_r))
    assert sep_r_db >= 25.0

    rms_silence = float(np.sqrt(np.mean(left[s_seg] ** 2)))  # type: ignore[index]
    silence_db = 20.0 * math.log10(max(1e-9, rms_silence) / rms_l_in_l)
    assert silence_db <= -45.0

    assert dec["groups_ok"] >= 8
    assert dec["pi_code"] == fm_cfg.pi_code
    assert dec["ps_name"] == "TESTFM  "
    assert dec["radio_text"].startswith("TORCHSIG SESSION")

    report = EvidenceReport(
        profile_id="fm.broadcast.stereo.rds",
        highest_verified_layer="stereo_mpx_rds_text",
        decoder_name="torchsig_independent_mpx_rds_ref",
        decoder_version="1.0",
        supplied_knowledge=("sample_rate_hz", "peak_deviation_hz"),
        passed=True,
        metrics={"pilot_err_hz": pilot_err_hz, "sep_l_db": sep_l_db, "sep_r_db": sep_r_db, "silence_db": silence_db},
    )
    assert report.passed


@pytest.mark.skipif(not docker_available() or not image_available(), reason="Docker daemon or torchsig-interop image unavailable")
def test_fm_rds_docker_redsea_decode(tmp_path: Path) -> None:
    """Verify FMRDSStereoEmitter MPX + IEC 62106 RDS output using external redsea inside Docker."""
    duration_s = 4.5
    src = SyntheticStereoProgramSource(sample_rate_hz=48_000, duration_s=duration_s)
    fm_cfg = FMRDSConfig(
        emitter_id="studio_docker",
        center_freq_hz=99_500_000.0,
        native_sample_rate_hz=480_000.0,
        pi_code=0x2026,
        ps_name="TESTFM  ",
        radio_text="TORCHSIG SESSION 100 PCT",
    )
    sess_cfg = SessionConfig(
        session_id="fm_rds_docker",
        seed=20261216,
        duration_s=duration_s,
        emitters=(EmitterSpec("studio_docker", "fm.broadcast.stereo.rds", 99_500_000.0, 480_000.0),),
        receivers=(ReceiverSpec("rx_0", 99_500_000.0, 480_000.0),),
    )
    renderer = SessionRenderer(sess_cfg, {"studio_docker": FMRDSStereoEmitter(fm_cfg, src)})
    total_samples = round(duration_s * 480_000)

    stem = tmp_path / "fm_station"
    with SigMFStreamWriter(stem, sample_rate_hz=480_000.0, center_freq_hz=99_500_000.0, description="Docker redsea RDS test") as writer:
        for blk in renderer.render_chunks("rx_0", total_samples, 120_000):
            writer.write_chunk(blk.post_rx_iq)

    in_container_script = """
import json, subprocess, wave
import numpy as np
from scipy import signal as sp_signal

iq = np.fromfile("/workspace/fm_station.sigmf-data", dtype=np.complex64)
dphi = np.angle(iq[1:].astype(np.complex64) * np.conj(iq[:-1].astype(np.complex64)))
mpx_171 = sp_signal.resample_poly(dphi, 57, 160)
mpx_s16 = np.clip(mpx_171 * 12000.0, -32767, 32767).astype(np.int16)
with wave.open("/workspace/mpx.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(171000)
    wf.writeframes(mpx_s16.tobytes())

proc = subprocess.run(["redsea", "-f", "/workspace/mpx.wav"], check=True, capture_output=True, text=True)
groups = 0
pi = None
ps = None
rt = None
for line in proc.stdout.splitlines():
    if not line.strip():
        continue
    obj = json.loads(line)
    groups += 1
    pi = obj.get("pi", pi)
    ps = obj.get("ps", ps)
    rt = obj.get("radiotext", obj.get("partial_radiotext", rt))
print(json.dumps({"groups": groups, "pi": pi, "ps": ps, "radiotext": rt}))
"""
    (tmp_path / "decode_redsea.py").write_text(in_container_script, encoding="utf-8")
    res = run_in_interop_container(["python3", "/workspace/decode_redsea.py"], workdir_mount=tmp_path)
    assert res.returncode == 0, f"Container failed: stdout={res.stdout}\nstderr={res.stderr}"
    decoded = json.loads(res.stdout.strip().splitlines()[-1])
    min_rds_groups = 20
    assert decoded["groups"] >= min_rds_groups
    assert decoded["pi"] == "0x2026"
    assert decoded["ps"] == "TESTFM  "
    assert decoded["radiotext"] == "TORCHSIG SESSION 100 PCT"
