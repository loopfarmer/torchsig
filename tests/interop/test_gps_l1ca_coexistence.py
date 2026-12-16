"""Tests for PR 12 IS-GPS-200 GPS L1 C/A emitter, acquisition, and weak/strong L-band coexistence."""

from __future__ import annotations

import math

import numpy as np

from torchsig.protocols.base import DEFAULT_PROTOCOL_REGISTRY
from torchsig.protocols.gnss.gps_l1ca import (
    GPS_L1_CARRIER_HZ,
    GPSL1CAConfig,
    GPSL1CAEmitter,
    acquire_gps_l1ca,
    generate_ca_bits,
    generate_ca_code,
)
from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import dbm_to_watts
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import EffectKind, EffectLedger
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig


def _first_10_octal(prn: int) -> int:
    bits = generate_ca_bits(prn)[:10]
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def test_is_gps_200_ca_gold_code_vectors_and_autocorrelation() -> None:
    prof = DEFAULT_PROTOCOL_REGISTRY.get("gnss.gps.l1ca")
    assert prof.family == "gnss"
    assert _first_10_octal(1) == 0o1440
    assert _first_10_octal(2) == 0o1620
    assert _first_10_octal(5) == 0o1133
    assert _first_10_octal(19) == 0o1633

    c1 = generate_ca_code(1)
    c2 = generate_ca_code(2)
    assert c1.size == 1023
    # Periodic normalized autocorrelation & cross-correlation margin > 20 dB
    ac = np.abs(np.fft.ifft(np.abs(np.fft.fft(c1)) ** 2))
    xc = np.abs(np.fft.ifft(np.fft.fft(c1) * np.conj(np.fft.fft(c2))))
    peak = float(ac[0])
    sidelobe = float(max(np.max(ac[1:]), np.max(xc)))
    assert 20.0 * math.log10(peak / sidelobe) > 20.0


def test_gps_l1ca_streaming_parity_acquisition_and_blocker_desensitization() -> None:
    fs = 4_092_000.0
    total_samples = 24_552  # 6 ms (6 full C/A code epochs)
    true_code_phase = 317.4
    true_doppler = 1750.0
    cfg = GPSL1CAConfig(
        emitter_id="gps_sv1",
        prn=1,
        center_freq_hz=GPS_L1_CARRIER_HZ,
        native_sample_rate_hz=fs,
        doppler_hz=true_doppler,
        code_phase_chips=true_code_phase,
        amplitude=1.0,
    )
    emitter = GPSL1CAEmitter(cfg)
    sess_cfg = SessionConfig(
        session_id="gps_parity",
        seed=2026,
        duration_s=total_samples / fs,
        emitters=(EmitterSpec("gps_sv1", "gnss.gps.l1ca", GPS_L1_CARRIER_HZ, fs),),
        receivers=(ReceiverSpec("rx0", GPS_L1_CARRIER_HZ, fs),),
        checkpoint_interval_samples=8192,
    )
    renderer = SessionRenderer(sess_cfg, {"gps_sv1": emitter})
    one_shot = renderer.render_chunks("rx0", total_samples, total_samples)[0]
    chunked = np.concatenate([b.post_rx_iq for b in renderer.render_chunks("rx0", total_samples, 2503)])
    assert float(np.max(np.abs(one_shot.post_rx_iq - chunked))) <= 1e-5
    assert len(one_shot.events) == 7
    assert all(ev.kind == "gps_l1ca_epoch" for ev in one_shot.events)

    # Acquire from noisy clean L1 C/A signal (-125 dBm -> ~48 dB-Hz C/N0 over 4.092 MHz thermal noise)
    weak_sig_w = dbm_to_watts(-125.0)
    weak_gps = one_shot.post_rx_iq.astype(np.complex128) * math.sqrt(weak_sig_w)

    rx_clean_cfg = ReceiverConfig(
        receiver_id="rx_l1",
        center_freq_hz=GPS_L1_CARRIER_HZ,
        sample_rate_hz=fs,
        noise_figure_db=3.0,
        lna_gain_db=20.0,
        lna_p1db_dbm=-25.0,
        agc_enabled=True,
        agc_target_dbfs=-18.0,
        agc_alpha=0.05,
        agc_max_gain_db=95.0,
        adc_full_scale_dbm=0.0,
        adc_bits=12,
        seed=123,
    )
    ledger_clean = EffectLedger()
    ledger_clean.claim(EffectKind.TX_PROFILE, owner="gps_sv1", stage="transmitter")
    rx_clean = ReceiverChain(rx_clean_cfg)
    rx_clean.register_effects(ledger_clean)
    out_clean = rx_clean.process_components({"gps_sv1": weak_gps}, component_freqs_hz={"gps_sv1": GPS_L1_CARRIER_HZ})

    acq_clean = acquire_gps_l1ca(out_clean.iq, fs, prn=1, coherent_ms=5)
    phase_err = abs(((acq_clean["code_phase_chips"] - true_code_phase + 511.5) % 1023.0) - 511.5)
    assert phase_err <= 0.5
    assert abs(acq_clean["doppler_hz"] - true_doppler) <= 250.0
    assert acq_clean["peak_to_median_db"] >= 14.0

    # Inject a strong +500 kHz adjacent-channel blocker (-15 dBm, 110 dB stronger than GNSS!)
    t = np.arange(total_samples, dtype=np.float64) / fs
    blocker = math.sqrt(dbm_to_watts(-15.0)) * np.exp(2j * np.pi * 500_000.0 * t)
    rx_jammed = ReceiverChain(rx_clean_cfg)
    out_jammed = rx_jammed.process_components(
        {"gps_sv1": weak_gps, "blocker": blocker},
        component_freqs_hz={"gps_sv1": GPS_L1_CARRIER_HZ, "blocker": GPS_L1_CARRIER_HZ + 500_000.0},
    )
    # Shared LNA saturation + AGC backoff measurably desensitize weak GPS correlation peak
    assert out_jammed.agc_gain_db_mean < out_clean.agc_gain_db_mean - 30.0
    acq_jammed = acquire_gps_l1ca(out_jammed.iq, fs, prn=1, coherent_ms=5)
    assert acq_jammed["peak_to_median_db"] < acq_clean["peak_to_median_db"] - 4.0
