#!/usr/bin/env python3
"""Capture pinned Docker external-decoder interoperability evidence (redsea, gr-ieee802-11, tshark)."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.interop.docker_runner import (  # noqa: E402
    DEFAULT_INTEROP_IMAGE,
    docker_available,
    image_available,
    run_in_interop_container,
)
from torchsig.content.sources import BytePayloadSource, SyntheticStereoProgramSource  # noqa: E402
from torchsig.protocols.base import EvidenceReport  # noqa: E402
from torchsig.protocols.broadcast.fm_stereo import FMRDSConfig, FMRDSStereoEmitter  # noqa: E402
from torchsig.protocols.wifi.emitter import Wifi11aEmitterConfig, Wifi11aSessionEmitter  # noqa: E402
from torchsig.protocols.wifi.phy_11a import (  # noqa: E402
    MCS_TABLE,
    build_mac_data_frame,
    encode_wifi_11a_ppdu,
    schedule_udp_file_transfer,
)
from torchsig.sessions.engine import SessionRenderer  # noqa: E402
from torchsig.sessions.schemas import EmitterSpec, ReceiverSpec, SessionConfig  # noqa: E402
from torchsig.utils.file_handlers.sigmf import SigMFStreamWriter  # noqa: E402

PINNED_UPSTREAM_REVS: dict[str, str] = {
    "redsea": "b16943e17f6b954c87a70a35307691fc1bf5b735",
    "gr_foo_maint_3_10": "4c2a471b0453b9dca669b2d9dfcbfba6278741d7",
    "gr_ieee802_11_maint_3_10": "ad0598e4a874f4b8e1f391a1e0323e80df2b34ff",
}


def _collect_environment_versions(image_tag: str) -> dict[str, Any]:
    docker_bin = shutil.which("docker") or "docker"
    docker_ver = subprocess.run(  # noqa: S603
        [docker_bin, "info", "--format", "{{.ServerVersion}} ({{.Architecture}})"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    img_id = subprocess.run(  # noqa: S603
        [docker_bin, "image", "inspect", image_tag, "--format", "{{.Id}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        probe = run_in_interop_container(
            [
                "bash",
                "-lc",
                (
                    'echo "redsea=$(redsea --version)" && '
                    'echo "gnuradio=$(gnuradio-config-info --version)" && '
                    'echo "tshark=$(tshark --version | head -n 1)"'
                ),
            ],
            workdir_mount=Path(tmp),
            image_tag=image_tag,
        )
    versions: dict[str, str] = {}
    for line in probe.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            versions[k.strip()] = v.strip()
    return {
        "docker_server": docker_ver,
        "image_tag": image_tag,
        "image_id": img_id,
        "tool_versions": versions,
        "pinned_upstream_commits": PINNED_UPSTREAM_REVS,
    }


def _run_fm_rds_evidence(tmp_dir: Path, image_tag: str) -> dict[str, Any]:
    duration_s = 4.5
    src = SyntheticStereoProgramSource(sample_rate_hz=48_000, duration_s=duration_s)
    fm_cfg = FMRDSConfig(
        emitter_id="ev_fm0",
        center_freq_hz=99_500_000.0,
        native_sample_rate_hz=480_000.0,
        pi_code=0x2026,
        ps_name="TESTFM  ",
        radio_text="TORCHSIG SESSION 100 PCT",
    )
    sess_cfg = SessionConfig(
        session_id="ev_fm_rds",
        seed=20261216,
        duration_s=duration_s,
        emitters=(EmitterSpec("ev_fm0", "fm.broadcast.stereo.rds", 99_500_000.0, 480_000.0),),
        receivers=(ReceiverSpec("rx0", 99_500_000.0, 480_000.0),),
    )
    blks = SessionRenderer(sess_cfg, {"ev_fm0": FMRDSStereoEmitter(fm_cfg, src)}).render_chunks(
        "rx0", round(duration_s * 480_000), 120_000
    )
    with SigMFStreamWriter(tmp_dir / "fm_ev", sample_rate_hz=480_000.0, center_freq_hz=99_500_000.0) as writer:
        for blk in blks:
            writer.write_chunk(blk.post_rx_iq)

    (tmp_dir / "ev_redsea.py").write_text(
        """
import json, subprocess, wave
import numpy as np
from scipy import signal as sp_signal

iq = np.fromfile("/workspace/fm_ev.sigmf-data", dtype=np.complex64)
dphi = np.angle(iq[1:].astype(np.complex64) * np.conj(iq[:-1].astype(np.complex64)))
mpx_171 = sp_signal.resample_poly(dphi, 57, 160)
mpx_s16 = np.clip(mpx_171 * 12000.0, -32767, 32767).astype(np.int16)
with wave.open("/workspace/fm_ev_mpx.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(171000)
    wf.writeframes(mpx_s16.tobytes())

proc = subprocess.run(["redsea", "-f", "/workspace/fm_ev_mpx.wav"], check=True, capture_output=True, text=True)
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
""",
        encoding="utf-8",
    )
    res = run_in_interop_container(["python3", "/workspace/ev_redsea.py"], workdir_mount=tmp_dir, image_tag=image_tag)
    if res.returncode != 0:
        raise RuntimeError(f"redsea container failed: {res.stdout}\n{res.stderr}")
    dec = json.loads(res.stdout.strip().splitlines()[-1])
    passed = bool(dec["groups"] >= 20 and dec["pi"] == "0x2026" and dec["ps"] == "TESTFM  " and dec["radiotext"] == "TORCHSIG SESSION 100 PCT")  # noqa: PLR2004
    return EvidenceReport(
        profile_id="fm.broadcast.stereo.rds",
        highest_verified_layer="stereo_mpx_rds_text",
        decoder_name="redsea",
        decoder_version=PINNED_UPSTREAM_REVS["redsea"][:12],
        supplied_knowledge=("sample_rate_hz", "fm_deviation_hz"),
        passed=passed,
        metrics=dec,
    ).to_dict()


def _run_wifi_evidence(tmp_dir: Path, image_tag: str) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    noise_sigma = 1e-4

    for rate in MCS_TABLE:
        mpdu = build_mac_data_frame(
            b"\x02\x00\x00\x00\x00\x01",
            b"\x02\x00\x00\x00\x00\x02",
            b"\x02\x00\x00\x00\x00\xff",
            round(rate),
            b"\xaa\xaa\x03\x00\x00\x00\x08\x00" + f"MCS_{rate}".encode() * 4,
        )
        iq_one = np.concatenate([np.zeros(4000, dtype=np.complex64), encode_wifi_11a_ppdu(mpdu, rate_mbps=rate), np.zeros(4000, dtype=np.complex64)])
        iq_one = (iq_one + noise_sigma * (rng.normal(size=iq_one.size) + 1j * rng.normal(size=iq_one.size))).astype(np.complex64)
        iq_one.tofile(tmp_dir / f"mcs_{round(rate)}.cf32")

    payload_src = BytePayloadSource.from_deterministic_pattern(384, seed=20261216, content_id="docker_ev_wifi")
    trace = schedule_udp_file_transfer(payload_src.data, chunk_size=128, rate_mbps=18.0, drop_chunk_indices=(1,), duplicate_chunk_indices=(0,))
    wem = Wifi11aSessionEmitter(Wifi11aEmitterConfig("ap0", band_mode="80211a", include_beacon=True, ssid="TORCHSIG_DOCKER"), trace)
    n_tot = wem.total_required_samples(tail_pad=6000)
    wsess = SessionConfig(
        "wifi_ev",
        1,
        n_tot / 20_000_000.0,
        (EmitterSpec("ap0", "wifi.80211a.ofdm.udp", 5_180_000_000.0, 20_000_000.0),),
        (ReceiverSpec("rx0", 5_180_000_000.0, 20_000_000.0),),
        checkpoint_interval_samples=n_tot,
    )
    blk = SessionRenderer(wsess, {"ap0": wem}).render_chunks("rx0", n_tot, n_tot)[0]
    iq_sess = np.concatenate([np.zeros(4000, dtype=np.complex64), blk.post_rx_iq])
    iq_sess = (iq_sess + noise_sigma * (rng.normal(size=iq_sess.size) + 1j * rng.normal(size=iq_sess.size))).astype(np.complex64)
    with SigMFStreamWriter(tmp_dir / "wifi_ev_sess", sample_rate_hz=20_000_000.0, center_freq_hz=5_180_000_000.0) as writer:
        writer.write_chunk(iq_sess)

    (tmp_dir / "ev_wifi.py").write_text(
        """
import json, subprocess, foo, ieee802_11
from gnuradio import blocks, fft, gr
from gnuradio.fft import window

def decode_file_to_pcap(in_path: str, out_pcap: str) -> None:
    class Rx(gr.top_block):
        def __init__(self) -> None:
            super().__init__("wifi_ev_rx")
            self.src = blocks.file_source(gr.sizeof_gr_complex, in_path, False)
            self.d16 = blocks.delay(gr.sizeof_gr_complex, 16)
            self.conj = blocks.conjugate_cc()
            self.mul = blocks.multiply_vcc(1)
            self.ma0 = blocks.moving_average_cc(48, 1.0, 4000, 1)
            self.c2m = blocks.complex_to_mag(1)
            self.msq = blocks.complex_to_mag_squared(1)
            self.ma1 = blocks.moving_average_ff(64, 1.0, 4000, 1)
            self.div = blocks.divide_ff(1)
            self.ss = ieee802_11.sync_short(0.75, 4, False, False)
            self.d320 = blocks.delay(gr.sizeof_gr_complex, 320)
            self.sl = ieee802_11.sync_long(320, False, False)
            self.s2v = blocks.stream_to_vector(gr.sizeof_gr_complex, 64)
            self.fft = fft.fft_vcc(64, True, window.rectangular(64), True, 1)
            self.eq = ieee802_11.frame_equalizer(ieee802_11.LS, 5.18e9, 20e6, False, False)
            self.dec = ieee802_11.decode_mac(False, False)
            self.pcap = foo.wireshark_connector(127, False)
            self.sink = blocks.file_sink(gr.sizeof_char, out_pcap, False)
            self.connect(self.src, self.d16, (self.ss, 0))
            self.connect(self.d16, self.conj, (self.mul, 1))
            self.connect(self.src, (self.mul, 0))
            self.connect(self.mul, self.ma0, (self.ss, 1))
            self.connect(self.ma0, self.c2m, (self.div, 0))
            self.connect(self.src, self.msq, self.ma1, (self.div, 1))
            self.connect(self.div, (self.ss, 2))
            self.connect(self.ss, self.d320, (self.sl, 1))
            self.connect(self.ss, (self.sl, 0))
            self.connect(self.sl, self.s2v, self.fft, self.eq, self.dec)
            self.msg_connect((self.dec, "out"), (self.pcap, "in"))
            self.connect(self.pcap, self.sink)
    Rx().run()

mcs_seqs = []
for seq in (6, 9, 12, 18, 24, 36, 48, 54):
    pcap_p = f"/workspace/mcs_{seq}.pcap"
    decode_file_to_pcap(f"/workspace/mcs_{seq}.cf32", pcap_p)
    ts_m = subprocess.run(["tshark", "-r", pcap_p, "-T", "fields", "-e", "wlan.seq"], check=True, capture_output=True, text=True)
    mcs_seqs.extend(int(x) for x in ts_m.stdout.splitlines() if x.strip())

decode_file_to_pcap("/workspace/wifi_ev_sess.sigmf-data", "/workspace/wifi_ev_sess.pcap")
ts_sess = subprocess.run(
    ["tshark", "-r", "/workspace/wifi_ev_sess.pcap", "-T", "fields", "-e", "wlan.fc.type_subtype", "-e", "wlan.ssid", "-e", "udp.payload"],
    check=True, capture_output=True, text=True,
)
rows = [line.split("\\t") for line in ts_sess.stdout.splitlines() if line.strip()]
print(json.dumps({"mcs_seqs": mcs_seqs, "session_rows": rows}))
""",
        encoding="utf-8",
    )
    res = run_in_interop_container(["python3", "/workspace/ev_wifi.py"], workdir_mount=tmp_dir, image_tag=image_tag)
    if res.returncode != 0:
        raise RuntimeError(f"gr-ieee802-11 container failed: {res.stdout}\n{res.stderr}")
    parsed = json.loads(res.stdout.strip().splitlines()[-1])

    ssids = [bytes.fromhex(r[1]).decode("utf-8") for r in parsed["session_rows"] if len(r) > 1 and r[1]]
    subtypes = [r[0] for r in parsed["session_rows"]]
    chunks: dict[int, bytes] = {}
    n_expected = 0
    for row in parsed["session_rows"]:
        min_cols = 2
        if len(row) > min_cols and row[2]:
            app_pdu = bytes.fromhex(row[2])
            hdr_len = 8
            _, c_idx, n_expected = struct.unpack(">IHH", app_pdu[:hdr_len])
            chunks[c_idx] = app_pdu[hdr_len:]
    recovered = b"".join(chunks[i] for i in range(n_expected)) if n_expected > 0 and len(chunks) == n_expected else b""
    rec_sha = hashlib.sha256(recovered).hexdigest() if recovered else ""
    mcs_ok = sorted(set(parsed["mcs_seqs"])) == [6, 9, 12, 18, 24, 36, 48, 54]
    passed = bool(mcs_ok and "TORCHSIG_DOCKER" in ssids and "0x001d" in subtypes and rec_sha == payload_src.sha256)
    return EvidenceReport(
        profile_id="wifi.80211a.ofdm.udp",
        highest_verified_layer="application_file_sha256",
        decoder_name="gr-ieee802-11 + gr-foo + tshark",
        decoder_version=PINNED_UPSTREAM_REVS["gr_ieee802_11_maint_3_10"][:12],
        supplied_knowledge=("sample_rate_hz", "center_freq_hz"),
        passed=passed,
        metrics={
            "mcs_rates_decoded": sorted(set(parsed["mcs_seqs"])),
            "decoded_pcap_frames": len(parsed["session_rows"]),
            "beacon_ssids": ssids,
            "ack_frames": subtypes.count("0x001d"),
            "expected_sha256": payload_src.sha256,
            "recovered_sha256": rec_sha,
            "sha256_exact_match": rec_sha == payload_src.sha256,
        },
    ).to_dict()


def _render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    tv = env["tool_versions"]
    fm_m = report["reports"][0]["metrics"]
    wf_m = report["reports"][1]["metrics"]
    lines = [
        "# Docker External Decoder Interoperability Evidence",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Docker Engine:** `{env['docker_server']}`",
        f"- **Image:** `{env['image_tag']}` (`{env['image_id']}`)",
        f"- **Installed Tool Versions:** `{tv.get('redsea', 'unknown')}`, GNU Radio `{tv.get('gnuradio', 'unknown')}`, `{tv.get('tshark', 'unknown')}`",
        (
            f"- **Pinned Upstream Commits:** `redsea={PINNED_UPSTREAM_REVS['redsea'][:12]}`, "
            f"`gr-foo={PINNED_UPSTREAM_REVS['gr_foo_maint_3_10'][:12]}`, "
            f"`gr-ieee802-11={PINNED_UPSTREAM_REVS['gr_ieee802_11_maint_3_10'][:12]}`"
        ),
        "",
        "| Protocol Profile | External Decoder | Highest Verified Layer | Passed | Key Decoded Metrics |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| `fm.broadcast.stereo.rds` | `redsea` | `{report['reports'][0]['highest_verified_layer']}` | `{report['reports'][0]['passed']}` "
            f"| groups=`{fm_m['groups']}`, PI=`{fm_m['pi']}`, PS=`{fm_m['ps']!r}`, RT=`{fm_m['radiotext']}` |"
        ),
        (
            f"| `wifi.80211a.ofdm.udp` | `gr-ieee802-11 + tshark` | `{report['reports'][1]['highest_verified_layer']}` | `{report['reports'][1]['passed']}` "
            f"| MCS=`{wf_m['mcs_rates_decoded']}`, Beacon SSID=`{wf_m['beacon_ssids'][0]}`, ACKs=`{wf_m['ack_frames']}`, SHA-256 exact=`{wf_m['sha256_exact_match']}` |"
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    """Execute pinned Docker external decoders and write JSON/Markdown evidence reports."""
    if not docker_available() or not image_available(DEFAULT_INTEROP_IMAGE):
        raise RuntimeError(f"Docker daemon or image {DEFAULT_INTEROP_IMAGE!r} unavailable")

    env = _collect_environment_versions(DEFAULT_INTEROP_IMAGE)
    with tempfile.TemporaryDirectory(prefix="torchsig_docker_ev_") as tmp:
        tmp_dir = Path(tmp)
        fm_rep = _run_fm_rds_evidence(tmp_dir, DEFAULT_INTEROP_IMAGE)
        wifi_rep = _run_wifi_evidence(tmp_dir, DEFAULT_INTEROP_IMAGE)

    out = {
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "environment": env,
        "reports": [fm_rep, wifi_rep],
    }
    out_json = Path("reports/docker_external_interop_evidence.json")
    out_md = Path("reports/docker_external_interop_evidence.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(_render_markdown(out), encoding="utf-8")
    print(f"Docker external interop evidence complete -> {out_json} & {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
