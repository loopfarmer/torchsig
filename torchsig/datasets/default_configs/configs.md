# Default Configs

These YAML configs represent TorchSig benchmark dataset configurations for
training and evaluating a model with independent train, validation, and test
datasets. Each split uses a distinct deterministic seed. Distinct seeds make
generation reproducible but do not guarantee that independently generated
datasets contain no overlapping examples.

| Name | YAML |
| ---- | ---- |
| Narrowband: Clean Train Dataset (all signals) | `narrowband_clean_train_all.yaml` |
| Narrowband: Clean Validation Dataset (all signals) | `narrowband_clean_val_all.yaml` |
| Narrowband: Clean Test Dataset (all signals) | `narrowband_clean_test_all.yaml` |
| Narrowband: Impaired Train Dataset (all signals) | `narrowband_impaired_train_all.yaml` |
| Narrowband: Impaired Validation Dataset (all signals) | `narrowband_impaired_val_all.yaml` |
| Narrowband: Impaired Test Dataset (all signals) | `narrowband_impaired_test_all.yaml` |
| Wideband: Clean Train Dataset (all signals) | `wideband_clean_train_all.yaml` |
| Wideband: Clean Validation Dataset (all signals) | `wideband_clean_val_all.yaml` |
| Wideband: Clean Test Dataset (all signals) | `wideband_clean_test_all.yaml` |
| Wideband: Impaired Train Dataset (all signals) | `wideband_impaired_train_all.yaml` |
| Wideband: Impaired Validation Dataset (all signals) | `wideband_impaired_val_all.yaml` |
| Wideband: Impaired Test Dataset (all signals) | `wideband_impaired_test_all.yaml` |

## Open-Set & OOD Evaluation Splits

These configs partition TorchSig signal classes into disjoint splits for
evaluating open-set recognition, threshold calibration, and few-shot novel-class
enrollment:

| Role | YAML |
| ---- | ---- |
| Narrowband Open-Set: Known Base Train (51 classes) | `narrowband_openset_known_train.yaml` |
| Narrowband Open-Set: Known Threshold Calibration (51 classes) | `narrowband_openset_calibration.yaml` |
| Narrowband Open-Set: Enrolled Novel Protocols (6 classes) | `narrowband_openset_enrolled_novel.yaml` |
| Narrowband Open-Set: Unseen OOD Distractors (5 classes) | `narrowband_openset_unseen_ood.yaml` |

All four configs use the same `torchsig-openset-v1` class vocabulary.
Training and calibration share IDs 0–50, novel classes use 51–56, and
unseen classes use 57–61. Access the ordered names via
`cfg.dataset_metadata["class_vocabulary"]`. Regenerate cached splits
created with split-local IDs before comparing numeric labels.
