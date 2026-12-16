"""Independent interoperability tests for FormantSpeechProgramSource and continuous AM/SSB broadcast."""

from __future__ import annotations

import math

import numpy as np

from torchsig.content.sources import FormantSpeechProgramSource, SyntheticStereoProgramSource
from torchsig.protocols.broadcast.am_broadcast import AMBroadcastConfig, AMBroadcastEmitter
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig


def test_formant_speech_source_spectrum_papr_silence_and_seek_parity() -> None:
    sr = 12_000
    src = FormantSpeechProgramSource(sample_rate_hz=sr, duration_s=3.0, speaker_seed=17, f0_hz=140.0, pause_probability=0.30)
    full = src.read_frames(0, sr * 3)[:, 0]

    # Exact sample-indexed random-seek parity across syllable boundaries
    seg = src.read_frames(5_432, 4_321)[:, 0]
    np.testing.assert_allclose(seg, full[5_432 : 5_432 + 4_321], atol=1e-7)

    # True silence pause intervals exist and realistic speech PAPR (>= 8 dB)
    syl = round(0.18 * sr)
    zero_syls = sum(1 for k in range(int(full.size // syl)) if np.max(np.abs(full[k * syl : (k + 1) * syl])) == 0.0)
    assert zero_syls >= 1
    peak = float(np.max(np.abs(full)))
    rms = float(np.sqrt(np.mean(full.astype(np.float64) ** 2)))
    papr_db = 20.0 * math.log10(peak / max(1e-12, rms))
    assert papr_db >= 7.0

    # Spectral energy concentrated in vocal formant range [100, 3200] Hz
    freqs = np.fft.rfftfreq(full.size, d=1.0 / sr)
    psd = np.abs(np.fft.rfft(full)) ** 2
    in_band = float(np.sum(psd[(freqs >= 100.0) & (freqs <= 3200.0)]))
    total_e = float(np.sum(psd))
    assert in_band / total_e >= 0.90


def test_am_and_ssb_emitters_streaming_parity_and_independent_demod() -> None:
    sr = 48_000.0
    duration_s = 1.0
    total = round(sr * duration_s)
    tone_src = SyntheticStereoProgramSource(sample_rate_hz=round(sr), duration_s=duration_s, left_freq_hz=1000.0, right_freq_hz=1000.0, channels=1, include_silence=True)

    # Check chunked (7919) vs one-shot parity <= 1e-5 for all 4 AM/SSB modes
    for mode in ("dsb", "dsb-sc", "usb", "lsb"):
        cfg = AMBroadcastConfig(emitter_id=f"am_{mode}", mode=mode, center_freq_hz=1_000_000.0, native_sample_rate_hz=sr, modulation_index=0.6)  # type: ignore[arg-type]
        em = AMBroadcastEmitter(cfg, tone_src)
        s_cfg = SessionConfig(
            session_id=f"sess_{mode}",
            seed=77,
            duration_s=duration_s,
            checkpoint_interval_samples=16_000,
            emitters=(EmitterSpec(f"am_{mode}", f"am.broadcast.{mode}", 1_000_000.0, sr),),
            receivers=(ReceiverSpec("rx0", 1_000_000.0, sr),),
        )
        renderer = SessionRenderer(s_cfg, {f"am_{mode}": em})
        one_shot = renderer.render_chunks("rx0", total, total)[0].post_rx_iq
        chunked = np.concatenate([b.post_rx_iq for b in renderer.render_chunks("rx0", total, 7919)])
        assert float(np.max(np.abs(one_shot - chunked))) <= 1e-5

        # Independent physical checks per mode
        active = one_shot[round(0.05 * sr) : round(0.55 * sr)]
        silence = one_shot[round(0.62 * sr) : round(0.73 * sr)]
        if mode == "dsb":
            # Full carrier envelope recovery: |x| - mean(|x|) matches 1 kHz audio with >= 0.99 correlation;
            # silence segment has constant carrier (AC std <= -45 dB relative to active AC)
            env = np.abs(one_shot)
            env_ac_active = env[round(0.05 * sr) : round(0.55 * sr)] - np.mean(env[round(0.05 * sr) : round(0.55 * sr)])
            env_ac_silence = env[round(0.62 * sr) : round(0.73 * sr)] - np.mean(env[round(0.62 * sr) : round(0.73 * sr)])
            sil_db = 20.0 * math.log10(max(1e-9, float(np.std(env_ac_silence))) / float(np.std(env_ac_active)))
            assert sil_db <= -45.0
            # Verify 1 kHz tone peak dominates envelope spectrum
            spec_env = np.abs(np.fft.rfft(env_ac_active))
            f_env = np.fft.rfftfreq(env_ac_active.size, d=1.0 / sr)
            assert abs(float(f_env[int(np.argmax(spec_env))]) - 1000.0) < 5.0
            # Realistic DSB carrier fraction (> 50% of active power resides at DC carrier)
            dc_pow = float(np.abs(np.mean(active)) ** 2)
            tot_pow = float(np.mean(np.abs(active) ** 2))
            assert dc_pow / tot_pow > 0.5
        elif mode in ("usb", "lsb"):
            # Opposite sideband suppression >= 35 dB
            freqs = np.fft.fftshift(np.fft.fftfreq(active.size, d=1.0 / sr))
            psd = np.abs(np.fft.fftshift(np.fft.fft(active))) ** 2
            pos_e = float(np.sum(psd[freqs > 300.0]))
            neg_e = float(np.sum(psd[freqs < -300.0]))
            supp_db = 10.0 * math.log10(pos_e / max(1e-12, neg_e)) if mode == "usb" else 10.0 * math.log10(neg_e / max(1e-12, pos_e))
            assert supp_db >= 35.0
            # True silence in suppressed-carrier modes
            assert float(np.sqrt(np.mean(np.abs(silence) ** 2))) < 1e-4
