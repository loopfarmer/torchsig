"""TorchSig datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import cochannel as cochannel
    from . import datamodules as datamodules
    from . import dataset_utils as dataset_utils
    from . import datasets as datasets
    from . import sessions as sessions
    from . import split_manifest as split_manifest
    from . import structured as structured
    from .cochannel import OVERLAP_REGIME_NAMES as OVERLAP_REGIME_NAMES
    from .cochannel import OVERLAP_REGIMES as OVERLAP_REGIMES
    from .cochannel import CoChannelStemDataset as CoChannelStemDataset
    from .cochannel import classify_overlap_regime as classify_overlap_regime
    from .cochannel import compute_pairwise_sir_db as compute_pairwise_sir_db
    from .cochannel import extract_cochannel_stems as extract_cochannel_stems
    from .datamodules import TorchSigDataModule as TorchSigDataModule
    from .datasets import SafeTorchSigIterableDataset as SafeTorchSigIterableDataset
    from .datasets import TorchSigIterableDataset as TorchSigIterableDataset
    from .sessions import SessionMaterializationItem as SessionMaterializationItem
    from .sessions import SessionMaterializer as SessionMaterializer
    from .sessions import SessionSidecarIndex as SessionSidecarIndex
    from .sessions import SessionWindowDataset as SessionWindowDataset
    from .sessions import TruthLevel as TruthLevel
    from .sessions import validate_gpu_impairments_ledger as validate_gpu_impairments_ledger
    from .split_manifest import DatasetSplitManifest as DatasetSplitManifest
    from .split_manifest import ManifestProvenance as ManifestProvenance
    from .split_manifest import MembershipReference as MembershipReference
    from .split_manifest import SplitManifestEntry as SplitManifestEntry
    from .split_manifest import dump_split_manifest as dump_split_manifest
    from .split_manifest import load_split_manifest as load_split_manifest
    from .split_manifest import save_split_manifest as save_split_manifest
    from .structured import StructuredHDF5Dataset as StructuredHDF5Dataset
    from .structured import materialize_structured_dataset as materialize_structured_dataset

_EXPORTS = {
    "cochannel": ("torchsig.datasets.cochannel", None),
    "datamodules": ("torchsig.datasets.datamodules", None),
    "dataset_utils": ("torchsig.datasets.dataset_utils", None),
    "datasets": ("torchsig.datasets.datasets", None),
    "sessions": ("torchsig.datasets.sessions", None),
    "split_manifest": ("torchsig.datasets.split_manifest", None),
    "structured": ("torchsig.datasets.structured", None),
    "SessionMaterializationItem": ("torchsig.datasets.sessions", "SessionMaterializationItem"),
    "SessionMaterializer": ("torchsig.datasets.sessions", "SessionMaterializer"),
    "SessionSidecarIndex": ("torchsig.datasets.sessions", "SessionSidecarIndex"),
    "SessionWindowDataset": ("torchsig.datasets.sessions", "SessionWindowDataset"),
    "TruthLevel": ("torchsig.datasets.sessions", "TruthLevel"),
    "validate_gpu_impairments_ledger": ("torchsig.datasets.sessions", "validate_gpu_impairments_ledger"),
    "OVERLAP_REGIMES": ("torchsig.datasets.cochannel", "OVERLAP_REGIMES"),
    "OVERLAP_REGIME_NAMES": ("torchsig.datasets.cochannel", "OVERLAP_REGIME_NAMES"),
    "CoChannelStemDataset": ("torchsig.datasets.cochannel", "CoChannelStemDataset"),
    "classify_overlap_regime": ("torchsig.datasets.cochannel", "classify_overlap_regime"),
    "compute_pairwise_sir_db": ("torchsig.datasets.cochannel", "compute_pairwise_sir_db"),
    "extract_cochannel_stems": ("torchsig.datasets.cochannel", "extract_cochannel_stems"),
    "SafeTorchSigIterableDataset": ("torchsig.datasets.datasets", "SafeTorchSigIterableDataset"),
    "TorchSigDataModule": ("torchsig.datasets.datamodules", "TorchSigDataModule"),
    "TorchSigIterableDataset": ("torchsig.datasets.datasets", "TorchSigIterableDataset"),
    "DatasetSplitManifest": ("torchsig.datasets.split_manifest", "DatasetSplitManifest"),
    "ManifestProvenance": ("torchsig.datasets.split_manifest", "ManifestProvenance"),
    "MembershipReference": ("torchsig.datasets.split_manifest", "MembershipReference"),
    "SplitManifestEntry": ("torchsig.datasets.split_manifest", "SplitManifestEntry"),
    "dump_split_manifest": ("torchsig.datasets.split_manifest", "dump_split_manifest"),
    "load_split_manifest": ("torchsig.datasets.split_manifest", "load_split_manifest"),
    "save_split_manifest": ("torchsig.datasets.split_manifest", "save_split_manifest"),
    "StructuredHDF5Dataset": ("torchsig.datasets.structured", "StructuredHDF5Dataset"),
    "materialize_structured_dataset": ("torchsig.datasets.structured", "materialize_structured_dataset"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load dataset modules and public classes on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
