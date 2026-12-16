"""Determinism, counter-based RNG, time-domain AGC, and realism tests for ReceiverChain."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.receivers.chain import ReceiverChain, ReceiverConfig
from torchsig.receivers.power import dbm_to_watts
from torchsig.sessions.clock import PhaseAccumulator, SessionClock
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.schemas import EmitterSpec, EventRecord, ReceiverSpec, SessionConfig


@dataclass
class _CWOrAMSource:
    emitter_id: str
    native_sample_rate_hz: float
    center_freq_hz: float
    mod_freq_hz: float = 1_000.0
    mod_index: float = 0.7
    amplitude: float = 1e-4

    def initial_state(self, seed: int) -> dict[str, Any]:
        return {"seed": int(seed), "acc": PhaseAccumulator(0.0).snapshot()}

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        _ = (start_sample, clock)
        acc = PhaseAccumulator()
        acc.restore(state["acc"])
        ph = acc.advance_radians(num_samples, self.mod_freq_hz, self.native_sample_rate_hz)
        iq = (self.amplitude * (1.0 + self.mod_index * np.cos(ph))).astype(np.complex64)
        return iq, {"seed": state["seed"], "acc": acc.snapshot()}, []


def test_receiver_chain_session_determinism_and_disjoint_noise() -> None:
    fs = 64_000.0
    total_samples = 16_384
    em = _CWOrAMSource("am0", fs, 1_020_000.0, mod_freq_hz=800.0, mod_index=0.65, amplitude=1e-4)
    rx_cfg = ReceiverConfig(
        receiver_id="rx0",
        center_freq_hz=1_020_000.0,
        sample_rate_hz=fs,
        noise_figure_db=6.0,
        agc_enabled=True,
        agc_attack_s=0.010,
        agc_decay_s=0.250,
        agc_hang_s=0.020,
        phase_noise_psd_dbc_hz=(-85.0, -105.0, -120.0),
        dc_offset_dbfs=-35.0,
        adc_enob=10.5,
        adc_dither_lsb=0.5,
        seed=2026,
    )
    sc = SessionConfig(
        session_id="rx_det",
        seed=42,
        duration_s=total_samples / fs,
        emitters=(EmitterSpec("am0", "am.test", 1_020_000.0, fs),),
        receivers=(ReceiverSpec("rx0", 1_020_000.0, fs),),
        checkpoint_interval_samples=4096,
    )
    renderer = SessionRenderer(sc, {"am0": em}, receiver_processors={"rx0": ReceiverChain(rx_cfg)})
    one_shot = renderer.render_chunks("rx0", total_samples, total_samples)[0].post_rx_iq

    for chunk_sz in (997, 1024, 4096):
        chunked = np.concatenate([b.post_rx_iq for b in renderer.render_chunks("rx0", total_samples, chunk_sz)])
        assert float(np.max(np.abs(one_shot - chunked))) <= 1e-6

    ckpts = renderer.build_checkpoints("rx0", total_samples)
    for start, length in ((1000, 500), (2000, 1000), (5123, 1999)):
        win = renderer.render_window("rx0", start, length, checkpoints=ckpts).post_rx_iq
        assert float(np.max(np.abs(win - one_shot[start : start + length]))) <= 1e-6

    # Regression check for P0-6b: disjoint windows with equal start//num_samples quotient MUST NOT share noise!
    noise_cfg = ReceiverConfig(receiver_id="rx_n", center_freq_hz=1e6, sample_rate_hz=fs, agc_enabled=False, seed=77)
    zero_em = _CWOrAMSource("z0", fs, 1e6, amplitude=0.0)
    sc_n = SessionConfig(
        session_id="noise_indep",
        seed=7,
        duration_s=total_samples / fs,
        emitters=(EmitterSpec("z0", "noise.only", 1e6, fs),),
        receivers=(ReceiverSpec("rx_n", 1e6, fs),),
    )
    ren_n = SessionRenderer(sc_n, {"z0": zero_em}, receiver_processors={"rx_n": ReceiverChain(noise_cfg)})
    w_a = ren_n.render_window("rx_n", 1000, 500).post_rx_iq
    w_b = ren_n.render_window("rx_n", 2000, 1000).post_rx_iq[:500]
    corr = abs(complex(np.vdot(w_a, w_b))) / max(float(np.linalg.norm(w_a) * np.linalg.norm(w_b)), 1e-12)
    assert corr < 0.15


def test_time_domain_agc_preserves_am_envelope_and_cumulants() -> None:
    for fs in (6_000.0, 64_000.0):
        n = round(0.8 * fs)
        t = np.arange(n, dtype=np.float64) / fs
        msg = 0.7 * np.cos(2.0 * math.pi * 650.0 * t)
        am_tx = (1.0 + msg) * math.sqrt(dbm_to_watts(-55.0))
        rx = ReceiverChain(
            ReceiverConfig(
                receiver_id="rx_am",
                center_freq_hz=1_020_000.0,
                sample_rate_hz=fs,
                noise_figure_db=6.0,
                agc_enabled=True,
                agc_target_dbfs=-18.0,
                agc_attack_s=0.015,
                agc_decay_s=0.400,
                agc_hang_s=0.050,
                adc_bits=12,
                seed=99,
            )
        )
        out = rx.process(am_tx).iq.astype(np.complex128)
        seg = out[round(0.2 * fs) :]
        z = seg / max(float(np.sqrt(np.mean(np.abs(seg) ** 2))), 1e-12)
        env = np.abs(z)
        env_cv = float(np.std(env) / max(float(np.mean(env)), 1e-12))
        m20 = complex(np.mean(z * z))
        c40 = abs(complex(np.mean(z**4) - 3.0 * (m20**2)))
        assert env_cv > 0.25, f"AM envelope was stripped at fs={fs}: env_cv={env_cv:.3f}"
        assert c40 < 1.5, f"AM collapsed toward CW at fs={fs}: |c40|={c40:.3f}"
