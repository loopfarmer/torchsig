"""SigMF export of a world scene: one recording per receiver channel and antenna element plus a JSON truth sidecar.

IQ is streamed, so long captures need no more memory than one block. ``cf32_le`` recordings of receivers without a front end
keep antenna-port scaling (``mean(|iq|^2)`` in watts); front-end recordings are ADC full-scale units.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.utils.file_handlers.sigmf import SigMFStreamWriter
from torchsig.world.frames import ecef_to_lla

if TYPE_CHECKING:
    from torchsig.world.scene import SceneTruth, WorldScene

__all__ = ["TRUTH_FILENAME", "export_sigmf", "truth_to_dict"]

TRUTH_FILENAME = "scene_truth.json"


def _json_safe(obj: Any) -> Any:
    """Plain JSON types; NaN and infinities become ``null`` (they mean "no such path", never zero)."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return int(obj) if isinstance(obj, np.integer) else obj


def truth_to_dict(truth: SceneTruth) -> dict[str, Any]:
    """JSON-ready form of a scene truth: ``t_s`` plus lists of links, receiver pairs and skipped links."""
    return _json_safe({"t_s": truth.t_s, "links": [asdict(v) for v in truth.links.values()], "pairs": [asdict(v) for v in truth.pairs.values()], "skipped": [asdict(s) for s in truth.skipped]})


def _annotations(scene: WorldScene, truth: SceneTruth, rx_id: str, channel: int) -> list[dict[str, Any]]:
    """One annotation per rendered transmitter, spanning the samples and band in which it can be present.

    The SNR is left out if no truth time falls inside the transmitter's visible interval.
    """
    rx = scene.receivers[rx_id]
    ch = rx.channels[channel]
    start, count = scene.sample_range(rx_id, channel)
    absent = {(s.tx_id, s.path_id) for s in truth.skipped if s.rx_id == rx_id and s.channel == channel}
    out = []
    for tx in scene.transmitters.values():
        link = truth.links[tx.id, rx_id]
        paths = [p for p in scene.tracks(tx.id, rx_id) if (tx.id, p.path_id) not in absent]
        if channel not in link.snr_db or not paths:
            continue
        firsts, stops = zip(*(scene.track_samples(rx_id, p, ch.rate_hz) for p in paths), strict=True)
        first, last = max(0, min(firsts) - start), min(count, max(stops) - start)
        if first >= last:
            continue
        half = 0.5 * tx.waveform.sample_rate_hz
        snr_db = float(np.max(link.snr_db[channel]))
        out.append(
            {
                "core:sample_start": first,
                "core:sample_count": last - first,
                "core:freq_lower_edge": max(tx.carrier_hz - half, ch.center_hz - 0.5 * ch.rate_hz),
                "core:freq_upper_edge": min(tx.carrier_hz + half, ch.center_hz + 0.5 * ch.rate_hz),
                "core:label": tx.id,
                **({"torchsig:snr_db": snr_db} if math.isfinite(snr_db) else {}),
                "torchsig_world:carrier_hz": tx.carrier_hz,
                "torchsig_world:paths": [p.path_id for p in paths],
            }
        )
    return out


def export_sigmf(
    scene: WorldScene,
    out_dir: str | Path,
    *,
    datatype: str = "cf32_le",
    full_scale: float | None = None,
    truth_times_s: np.ndarray | None = None,
    block_size: int = 262_144,
) -> list[Path]:
    """Render and write the scene; returns the ``.sigmf-data`` paths. Truth goes to ``scene_truth.json`` in ``out_dir``.

    Files are named ``rx-<id>_ch<n>`` with ``_el<m>`` for array elements. Integer datatypes need ``full_scale``, the amplitude
    mapped to integer full scale, so that every block and element shares one factor; it is stored as
    ``torchsig_world:full_scale``. Annotation SNR is the peak over the truth times.
    """
    if datatype != "cf32_le" and full_scale is None:
        raise ValueError("integer datatypes need full_scale")
    names = {rx_id: "".join(c if c.isalnum() or c in "-_" else "_" for c in rx_id) for rx_id in scene.receivers}
    if len(set(names.values())) != len(names):
        raise ValueError("receiver ids collide once made file-name safe")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    truth = scene.truth(truth_times_s)
    recordings, files = [], []
    for rx in scene.receivers.values():
        for c, ch in enumerate(rx.channels):
            start, _ = scene.sample_range(rx.id, c)
            stem = f"rx-{names[rx.id]}_ch{c}"
            stems = [stem] if rx.array is None else [f"{stem}_el{m}" for m in range(rx.num_elements)]
            extra = {
                "core:recorder": "torchsig.world",
                "core:extensions": [{"name": "torchsig_world", "version": "1.0.0", "optional": True}, {"name": "torchsig", "version": "1.0.0", "optional": True}],
                "torchsig_world:receiver": rx.id,
                "torchsig_world:channel": c,
                "torchsig_world:start_index": start,
                "torchsig_world:epoch_utc": scene.epoch.to_utc().isoformat(),
                "torchsig_world:amplitude_unit": "sqrt(W) at antenna port" if rx.frontend is None else "ADC full scale",
                "torchsig_world:noise_power_w": rx.noise_power_w(ch),
                "torchsig_world:truth": TRUTH_FILENAME,
            }
            if full_scale is not None:
                extra["torchsig_world:full_scale"] = float(full_scale)
            writers = [
                SigMFStreamWriter(out / s, sample_rate_hz=ch.rate_hz, center_freq_hz=ch.center_hz, datatype=datatype, full_scale=full_scale, description=f"receiver {rx.id} channel {c}", extra_global=extra | {"torchsig_world:element": m})
                for m, s in enumerate(stems)
            ]
            notes = _annotations(scene, truth, rx.id, c)
            for w in writers:
                w.__enter__()
                for note in notes:
                    w.add_annotation(note)
            try:
                for block in scene.iter_blocks(rx.id, c, block_size=block_size):
                    for m, w in enumerate(writers):
                        w.write_chunk(block.iq[m])
            finally:
                for w in writers:
                    w.close()
            files += [w.data_path for w in writers]
            recordings.append({"receiver": rx.id, "channel": c, "center_hz": ch.center_hz, "rate_hz": ch.rate_hz, "start_index": start, "files": [w.data_path.name for w in writers]})
    lla = {rx.id: ecef_to_lla(rx.trajectory.state_ecef(truth.t_s)[0]) for rx in scene.receivers.values()}
    doc = {"epoch_utc": scene.epoch.to_utc().isoformat(), "gps_seconds": scene.epoch.gps_seconds, "recordings": recordings, "receiver_lla_deg_m": lla, **truth_to_dict(truth)}
    (out / TRUTH_FILENAME).write_text(json.dumps(_json_safe(doc), indent=1), encoding="utf-8")
    return files
