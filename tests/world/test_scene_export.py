"""SigMF round trip of a rendered scene, including the truth sidecar."""

import json

import numpy as np
import pytest

from torchsig.utils.file_handlers.sigmf import SigMFReader
from torchsig.world import antennas as ant
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import ArrayWaveform, PathTrack
from torchsig.world.export import TRUTH_FILENAME, export_sigmf
from torchsig.world.scene import Channel, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import static_lla

from .test_scene_measurements import EPOCH, FS, noise_waveform


@pytest.fixture(scope="module")
def scene():
    tx = [Transmitter("tower", static_lla(35.05, -100.0, 350.0), noise_waveform(), 1.0003e9, 1.0), Transmitter("hidden", static_lla(38.0, -100.0, 350.0), noise_waveform(), 1e9, 1.0)]
    rx = [
        Receiver("site 1.a", static_lla(35.0, -100.0, 300.0), (Channel(1e9, FS), Channel(0.9e9, FS))),
        Receiver("array", static_lla(35.0, -99.9, 300.0), (Channel(1e9, FS),), array=ant.ArrayGeometry.ula(2, 0.15)),
    ]
    return WorldScene(EPOCH, tx, rx, duration_s=0.01, start_s=0.5)


def test_round_trip(scene, tmp_path):
    files = export_sigmf(scene, tmp_path, block_size=6_000)
    assert [f.name for f in files] == ["rx-site_1_a_ch0.sigmf-data", "rx-site_1_a_ch1.sigmf-data", "rx-array_ch0_el0.sigmf-data", "rx-array_ch0_el1.sigmf-data"]
    np.testing.assert_array_equal(np.fromfile(files[3], "<c8"), scene.capture("array").iq[1])
    signal = SigMFReader(files[0]).read(0)
    np.testing.assert_array_equal(np.asarray(signal.data).ravel(), scene.capture("site 1.a").iq[0])
    meta = json.loads(files[0].with_suffix(".sigmf-meta").read_text())
    assert meta["captures"] == [{"core:sample_start": 0, "core:frequency": 1e9}]
    assert meta["global"]["core:sample_rate"] == FS
    (note,) = meta["annotations"]
    assert (note["core:label"], note["core:sample_start"], note["core:sample_count"]) == ("tower", 0, 20_000)
    assert note["core:freq_lower_edge"] == pytest.approx(0.9993e9)
    assert note["core:freq_upper_edge"] == pytest.approx(1.001e9)
    assert json.loads(files[1].with_suffix(".sigmf-meta").read_text())["annotations"] == []

    doc = json.loads((tmp_path / TRUTH_FILENAME).read_text(), parse_constant=lambda c: pytest.fail(f"non-standard JSON {c}"))
    truth = scene.truth()
    link = next(x for x in doc["links"] if (x["tx_id"], x["rx_id"]) == ("tower", "array"))
    np.testing.assert_allclose(link["delay_s"], truth.links["tower", "array"].delay_s, rtol=0)
    pair = next(x for x in doc["pairs"] if x["tx_id"] == "tower")
    np.testing.assert_allclose(pair["tdoa_s"], truth.pairs["tower", "site 1.a", "array"].tdoa_s, rtol=0)
    assert next(x for x in doc["links"] if x["tx_id"] == "hidden")["delay_s"] == [None] * 11
    assert {s["reason"] for s in doc["skipped"]} == {"earth_blocked", "out_of_band"}
    np.testing.assert_allclose(doc["receiver_lla_deg_m"]["array"][0], [35.0, -99.9, 300.0], atol=1e-6)


def test_integer_export_uses_one_scale(scene, tmp_path):
    with pytest.raises(ValueError, match="full_scale"):
        export_sigmf(scene, tmp_path, datatype="ci16_le")
    full = 4.0 * np.abs(scene.capture("site 1.a").iq).max()
    files = export_sigmf(scene, tmp_path, datatype="ci16_le", full_scale=full, block_size=3_000)
    raw = np.fromfile(files[0], "<i2").reshape(-1, 2) @ [1, 1j]
    scale = json.loads(files[0].with_suffix(".sigmf-meta").read_text())["global"]["torchsig_world:full_scale"]
    np.testing.assert_allclose(raw * scale / 32767.0, scene.capture("site 1.a").iq[0], atol=scale / 32767.0)


def test_annotation_spans_exactly_the_samples_with_signal(tmp_path):
    """A 4 ms echo seen by a receiver whose clock runs 10 ms ahead, with no truth time inside it."""
    echo = lambda scene, tx, rx, t, f: [PathTrack("scatter", "echo", np.linspace(0.0205, 0.0245, 8), np.full(8, 1e-4), np.full(8, 1e-4 + 0j))]
    carrier = ArrayWaveform(np.ones(64), FS, period=64)
    rx = Receiver("r", static_lla(35.0, -100.0, 300.0), (Channel(1e9, FS),), clock=ClockModel(offset_s=0.01))
    scene = WorldScene(EPOCH, [Transmitter("far", static_lla(38.0, -100.0, 350.0), carrier, 1e9, 1.0)], [rx], duration_s=0.05, scatter_models=[echo])
    (data,) = export_sigmf(scene, tmp_path)
    (note,) = json.loads(data.with_suffix(".sigmf-meta").read_text())["annotations"]
    on = np.flatnonzero(scene.capture("r", stems=True).stems["far"][0])
    assert (note["core:sample_start"], note["core:sample_count"]) == (on[0], on[-1] + 1 - on[0])
    assert on[0] / FS == pytest.approx(0.0305, abs=1 / FS)
    assert "torchsig:snr_db" not in note
