"""Tests for canonical open-set / OOD YAML configs and signal_generators YAML loading."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from torchsig.datasets import TorchSigDataModule, TorchSigIterableDataset
from torchsig.datasets.datamodules import SplitTorchSigDataModule
from torchsig.signals.signal_lists import CLASS_FAMILY_DICT
from torchsig.utils.yaml import load_config_from_yaml

CONFIGS_DIR = Path(__file__).parent.parent.parent / "torchsig" / "datasets" / "default_configs"

OPENSET_CONFIGS = {
    "known_train": "narrowband_openset_known_train.yaml",
    "known_calibration": "narrowband_openset_calibration.yaml",
    "enrolled_novel": "narrowband_openset_enrolled_novel.yaml",
    "unseen_ood": "narrowband_openset_unseen_ood.yaml",
}


def test_openset_configs_load_valid_disjoint_class_partitions(tmp_path) -> None:
    loaded = {role: load_config_from_yaml(CONFIGS_DIR / fname) for role, fname in OPENSET_CONFIGS.items()}

    for role, cfg in loaded.items():
        assert cfg.output_representation == "iq"
        assert cfg.impairment_level == 2
        assert cfg.open_set_metadata.get("split_role") == role
        assert isinstance(cfg.signal_generators, list)
        assert len(cfg.signal_generators) > 0
        for cls_name in cfg.signal_generators:
            assert cls_name in CLASS_FAMILY_DICT, f"{cls_name!r} missing from CLASS_FAMILY_DICT"

    known_train = set(loaded["known_train"].signal_generators)
    known_cal = set(loaded["known_calibration"].signal_generators)
    novel = set(loaded["enrolled_novel"].signal_generators)
    ood = set(loaded["unseen_ood"].signal_generators)

    assert known_train == known_cal
    assert loaded["known_train"].seed != loaded["known_calibration"].seed
    assert known_train.isdisjoint(novel)
    assert known_train.isdisjoint(ood)
    assert novel.isdisjoint(ood)

    # Verify TorchSigDataModule.from_config honors YAML-defined signal_generators
    dm = TorchSigDataModule.from_config(
        loaded["unseen_ood"],
        root=tmp_path / "ood_dm",
        dataset_size=10,
        overwrite=True,
    )
    assert dm.signal_generators == loaded["unseen_ood"].signal_generators


def test_openset_generated_labels_use_one_vocabulary():
    expected = {"known_train": range(51), "known_calibration": range(51), "enrolled_novel": range(51, 57), "unseen_ood": range(57, 62)}
    for role, filename in OPENSET_CONFIGS.items():
        cfg = load_config_from_yaml(CONFIGS_DIR / filename)
        ds = TorchSigIterableDataset(metadata=cfg.dataset_metadata, signal_generators=cfg.signal_generators, seed=cfg.seed)
        assert [g.class_index for g in ds.signal_generators] == list(expected[role])
        comp = next(ds).component_signals[0]
        assert comp.class_index in expected[role]
        assert ds["class_names"][comp.class_index] == comp.class_name


def test_split_module_materializes_only_configured_classes(tmp_path):
    configs = [replace(load_config_from_yaml(CONFIGS_DIR / OPENSET_CONFIGS[key]), dataset_length=2) for key in ("known_train", "enrolled_novel", "unseen_ood")]
    dm = SplitTorchSigDataModule(*configs, root=tmp_path, create_batch_size=2, create_num_workers=0)
    dm.prepare_data()
    dm.setup()
    for split, ids in zip((dm.train, dm.val, dm.test), (range(51), range(51, 57), range(57, 62)), strict=True):
        for i in range(2):
            _, label = split[i]
            assert int(label) in ids
