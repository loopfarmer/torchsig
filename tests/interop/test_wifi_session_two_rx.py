"""Two-receiver mixed-service interop test: FM+RDS + IEEE 802.11a/g through AnalyticalChannelProvider."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from tests.interop.test_wifi_11a_qualification import _decode_wifi_11a_ppdu
from torchsig.content.sources import BytePayloadSource, SyntheticStereoProgramSource
from torchsig.geo.channels.analytical import AnalyticalChannelProvider
from torchsig.geo.channels.base import EndpointPose, SceneManifest
from torchsig.geo.channels.renderer import ChannelRenderer
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter
from torchsig.protocols.wifi.emitter import (
    Wifi11aEmitterConfig,
    Wifi11aSessionEmitter,
    stack_trace_from_json,
    stack_trace_to_json,
)
from torchsig.protocols.wifi.phy_11a import parse_udp_payload, schedule_udp_file_transfer
from torchsig.sessions.engine import SessionRenderer
from torchsig.sessions.ledger import EffectLedger
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_wifi_session_emitter_two_receivers_tdoa_beacon_and_sha256(tmp_path: Path) -> None:
    payload = BytePayloadSource.from_deterministic_pattern(384, seed=20261215, content_id="two_rx_file")
    trace = schedule_udp_file_transfer(
        payload.data,
        chunk_size=128,
        rate_mbps=18.0,
        drop_chunk_indices=(1,),
        duplicate_chunk_indices=(0,),
    )
    # Verify JSON StackTrace export/import round-trip (external Linux mac80211_hwsim / ns-3 seam)
    trace_json = tmp_path / "wifi_trace.json"
    stack_trace_to_json(trace, trace_json)
    reloaded_trace = stack_trace_from_json(trace_json)
    assert reloaded_trace == trace

    wifi_cfg = Wifi11aEmitterConfig(
        emitter_id="wifi_ap",
        band_mode="80211g",
        center_freq_hz=2_437_000_000.0,
        include_beacon=True,
        ssid="TORCHSIG_G",
    )
    wifi_em = Wifi11aSessionEmitter(wifi_cfg, reloaded_trace)
    total_samples = wifi_em.total_required_samples(tail_pad=400)
    duration_s = total_samples / 20_000_000.0

    # Pair with a 2.4 GHz co-existing stereo FM station at an offset center (justifying wideband SessionRenderer)
    fm_src = SyntheticStereoProgramSource(sample_rate_hz=48_000, duration_s=max(0.2, duration_s))
    fm_em = FMRDSStereoEmitter(FMRDSConfig(emitter_id="fm_aux", center_freq_hz=2_430_000_000.0, native_sample_rate_hz=480_000.0), fm_src)

    # Analytical propagation to rx0 (10 m) and rx1 (25 m) -> 50.035 ns TDOA difference
    provider = AnalyticalChannelProvider()
    scene = SceneManifest("shared_two_rx_room")
    pt = provider.solve(
        scene,
        [EndpointPose("wifi_ap", (0.0, 0.0, 1.0)), EndpointPose("fm_aux", (-10.0, 5.0, 1.0))],
        [EndpointPose("rx0", (10.0, 0.0, 1.0)), EndpointPose("rx1", (25.0, 0.0, 1.0))],
        carrier_hz=2_437_000_000.0,
    )
    ledger = EffectLedger()
    provider.register_effects(ledger)

    link_appliers = {
        ("wifi_ap", "rx0"): _LinkApplier(pt, "wifi_ap", "rx0", 20_000_000.0),
        ("wifi_ap", "rx1"): _LinkApplier(pt, "wifi_ap", "rx1", 20_000_000.0),
        ("fm_aux", "rx0"): _LinkApplier(pt, "fm_aux", "rx0", 20_000_000.0),
        ("fm_aux", "rx1"): _LinkApplier(pt, "fm_aux", "rx1", 20_000_000.0),
    }

    sess_cfg = SessionConfig(
        session_id="two_rx_mixed_wifi_fm",
        seed=2026,
        duration_s=duration_s,
        checkpoint_interval_samples=4096,
        emitters=(
            EmitterSpec("wifi_ap", "wifi.80211g.ofdm.udp", 2_437_000_000.0, 20_000_000.0),
            EmitterSpec("fm_aux", "fm.broadcast.stereo.rds", 2_430_000_000.0, 480_000.0),
        ),
        receivers=(
            ReceiverSpec("rx0", 2_437_000_000.0, 20_000_000.0),
            ReceiverSpec("rx1", 2_437_000_000.0, 20_000_000.0),
        ),
    )
    renderer = SessionRenderer(sess_cfg, {"wifi_ap": wifi_em, "fm_aux": fm_em}, ledger=ledger, link_appliers=link_appliers)

    # Check chunked (7919) vs one-shot parity on rx0 <= 1e-5
    one_shot_0 = renderer.render_chunks("rx0", total_samples, total_samples)[0]
    chunked_0 = np.concatenate([b.pre_mix_stems["wifi_ap"] for b in renderer.render_chunks("rx0", total_samples, 7919)])
    assert float(np.max(np.abs(one_shot_0.pre_mix_stems["wifi_ap"] - chunked_0))) <= 1e-5

    one_shot_1 = renderer.render_chunks("rx1", total_samples, total_samples)[0]

    # Measure fractional TDOA directly on propagated Wi-Fi stems (~1.0007 samples at 20 MS/s = 50.035 ns)
    w0 = one_shot_0.pre_mix_stems["wifi_ap"].astype(np.complex128)
    w1 = one_shot_1.pre_mix_stems["wifi_ap"].astype(np.complex128)
    # Cross-correlate complex envelopes over integer lag + quadratic sub-sample refinement
    corr = np.abs(np.correlate(w1[:4000], w0[:4000], mode="full"))
    mid = 3999
    pk = int(np.argmax(corr))
    y_l, y_c, y_r = corr[pk - 1], corr[pk], corr[pk + 1]
    denom = y_l - 2.0 * y_c + y_r
    delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
    lag_samples = (pk - mid) + delta
    tdoa_ns = lag_samples * (1e9 / 20_000_000.0)
    assert abs(tdoa_ns - 50.035) < 3.0  # Within 0.06 sample (~3 ns) from parabolic correlation on 20 MHz OFDM!

    # Independently decode Beacon + UDP file transfer from BOTH rx0 and rx1 stems
    for rx_stem in (w0.astype(np.complex64), w1.astype(np.complex64)):
        seen_seqs: set[tuple[bytes, int]] = set()
        chunks: dict[int, bytes] = {}
        beacon_ok = False
        n_expected = 0
        for s0, s1, _, ev in wifi_em._bursts:
            if ev.dropped:
                continue
            parsed = _decode_wifi_11a_ppdu(rx_stem[max(0, s0) : min(rx_stem.size, s1 + 140)])
            assert parsed is not None
            assert parsed["fcs_ok"]
            if parsed["kind"] == "beacon":
                beacon_ok = True
                assert parsed["ssid"] == "TORCHSIG_G"
            elif parsed["kind"] == "data":
                k = (bytes(parsed["src_mac"]), int(parsed["seq_num"]))  # type: ignore[arg-type]
                if k not in seen_seqs:
                    seen_seqs.add(k)
                    udp = parse_udp_payload(bytes(parsed["payload"]))  # type: ignore[arg-type]
                    assert udp is not None
                    _, c_idx, n_expected, c_bytes = udp
                    chunks[c_idx] = c_bytes
        assert beacon_ok
        recovered = b"".join(chunks[i] for i in range(n_expected))
        assert hashlib.sha256(recovered).hexdigest() == payload.sha256


class _LinkApplier:
    def __init__(self, path_table, tx_id: str, rx_id: str, sample_rate_hz: float) -> None:
        self.path_table = path_table
        self.tx_id = tx_id
        self.rx_id = rx_id
        self.renderer = ChannelRenderer(sample_rate_hz)

    def process(self, iq: np.ndarray, *, start_sample: int = 0) -> np.ndarray:
        _ = start_sample
        return self.renderer.apply(iq, self.path_table, tx_id=self.tx_id, rx_id=self.rx_id)

    def snapshot(self) -> dict:
        return self.renderer.snapshot()

    def restore(self, state: dict) -> None:
        self.renderer.restore(state)
