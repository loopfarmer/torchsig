"""Co-channel signal alignment, overlap regime classification, and stem extraction."""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from torchsig.datasets.datasets import TorchSigIterableDataset
    from torchsig.signals.signal_types import Signal

__all__ = [
    "OVERLAP_REGIMES",
    "OVERLAP_REGIME_NAMES",
    "CoChannelStemDataset",
    "classify_overlap_regime",
    "compute_pairwise_sir_db",
    "extract_cochannel_stems",
]

OVERLAP_REGIMES: dict[str, int] = {
    "none": 0,
    "spectral_offset": 1,
    "partial_time": 2,
    "full_overlap": 3,
}
OVERLAP_REGIME_NAMES: tuple[str, ...] = ("none", "spectral_offset", "partial_time", "full_overlap")
_MIN_PAIR_COUNT = 2


def _interval_iou(start_a: float, stop_a: float, start_b: float, stop_b: float) -> tuple[float, float]:
    """Return ``(intersection, iou)`` for two 1D intervals."""
    inter = max(0.0, min(stop_a, stop_b) - max(start_a, start_b))
    if inter <= 0.0:
        return 0.0, 0.0
    union = max(stop_a, stop_b) - min(start_a, start_b)
    if union <= 0.0:
        return inter, 0.0
    return inter, inter / union


def _time_bounds(comp: Signal) -> tuple[float, float]:
    try:
        start = float(comp["start_in_samples"])
    except (AttributeError, KeyError):
        start = 0.0
    try:
        dur = float(comp["duration_in_samples"])
    except (AttributeError, KeyError):
        dur = float(len(comp.data))
    return start, start + max(0.0, dur)


def _freq_bounds(comp: Signal) -> tuple[float, float]:
    try:
        return float(comp.lower_freq), float(comp.upper_freq)
    except (AttributeError, KeyError, ValueError):
        try:
            fc = float(comp["center_freq"])
        except (AttributeError, KeyError):
            fc = 0.0
        try:
            bw = float(comp["bandwidth"])
        except (AttributeError, KeyError):
            bw = 0.0
        half_bw = 0.5 * max(0.0, bw)
        return fc - half_bw, fc + half_bw


def classify_overlap_regime(
    comp_a: Signal,
    comp_b: Signal,
    *,
    full_time_iou_threshold: float = 0.8,
    full_freq_iou_threshold: float = 0.5,
) -> str:
    """Classify the time-frequency overlap regime between two component signals.

    Regimes:
        - ``"none"``: Disjoint in time or disjoint in frequency.
        - ``"full_overlap"``: High overlap in both time and frequency
          (``time_iou >= full_time_iou_threshold`` and ``freq_iou >= full_freq_iou_threshold``).
        - ``"spectral_offset"``: High time overlap with offset / low-IoU spectra
          (``time_iou >= full_time_iou_threshold`` and ``0 < freq_iou < full_freq_iou_threshold``).
        - ``"partial_time"``: Overlapping in both time and frequency with
          ``time_iou < full_time_iou_threshold``.
    """
    t0_a, t1_a = _time_bounds(comp_a)
    t0_b, t1_b = _time_bounds(comp_b)
    t_inter, t_iou = _interval_iou(t0_a, t1_a, t0_b, t1_b)

    f0_a, f1_a = _freq_bounds(comp_a)
    f0_b, f1_b = _freq_bounds(comp_b)
    f_inter, f_iou = _interval_iou(f0_a, f1_a, f0_b, f1_b)

    if t_inter <= 0.0 or f_inter <= 0.0:
        return "none"
    if t_iou >= full_time_iou_threshold and f_iou >= full_freq_iou_threshold:
        return "full_overlap"
    if t_iou >= full_time_iou_threshold:
        return "spectral_offset"
    return "partial_time"


def compute_pairwise_sir_db(
    stems: np.ndarray,
    stem_mask: np.ndarray,
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise and per-stem Signal-to-Interference Ratios (dB).

    Args:
        stems: Complex stem array of shape ``(K, N)``.
        stem_mask: Boolean active-slot mask of shape ``(K,)``.
        eps: Numerical floor for power division.

    Returns:
        Tuple ``(pairwise_sir_db, stem_sir_db)`` with shapes ``(K, K)`` and
        ``(K,)`` in ``float32``. Entries with undefined SIR (diagonal, inactive
        slots, or fewer than two active stems) are ``np.nan``.
    """
    stems_arr = np.asarray(stems)
    mask = np.asarray(stem_mask, dtype=bool)
    max_k = stems_arr.shape[0]

    pairwise = np.full((max_k, max_k), np.nan, dtype=np.float32)
    per_stem = np.full(max_k, np.nan, dtype=np.float32)

    powers = np.zeros(max_k, dtype=np.float64)
    for idx in range(max_k):
        if mask[idx] and stems_arr.shape[1] > 0:
            s = stems_arr[idx]
            powers[idx] = float(np.mean(s.real.astype(np.float64) ** 2 + s.imag.astype(np.float64) ** 2))

    active_indices = np.flatnonzero(mask)
    if active_indices.size < _MIN_PAIR_COUNT:
        return pairwise, per_stem

    total_active_power = float(np.sum(powers[active_indices]))
    for i in active_indices:
        p_i = powers[i]
        interf_total = total_active_power - p_i
        per_stem[i] = np.float32(10.0 * np.log10(max(p_i, eps) / max(interf_total, eps)))
        for j in active_indices:
            if i == j:
                continue
            p_j = powers[j]
            pairwise[i, j] = np.float32(10.0 * np.log10(max(p_i, eps) / max(p_j, eps)))

    return pairwise, per_stem


def _align_component_to_window(comp: Signal, num_samples: int) -> np.ndarray:
    aligned = np.zeros(num_samples, dtype=np.complex64)
    comp_data = np.asarray(comp.data, dtype=np.complex64).reshape(-1)
    if comp_data.size == 0:
        raise ValueError("Stem extraction requires component IQ samples. Annotation-only components cannot be separated.")
    if num_samples <= 0:
        return aligned
    try:
        start = int(comp["start_in_samples"])
    except (AttributeError, KeyError):
        start = 0

    src_start = max(0, -start)
    dst_start = max(0, start)
    copy_len = min(comp_data.size - src_start, num_samples - dst_start)
    if copy_len > 0:
        aligned[dst_start : dst_start + copy_len] = comp_data[src_start : src_start + copy_len]
    return aligned


def _resolve_class_index(
    comp: Signal,
    sample: Signal,
    class_to_index: Mapping[str, int] | None,
) -> int:
    class_name: str | None = None
    try:
        class_name = str(comp["class_name"])
    except (AttributeError, KeyError):
        class_name = None

    if class_to_index is not None and class_name is not None and class_name in class_to_index:
        return int(class_to_index[class_name])
    try:
        return int(comp["class_index"])
    except (AttributeError, KeyError):
        pass
    if class_name is not None:
        try:
            class_names = list(sample["class_names"])
            if class_name in class_names:
                return int(class_names.index(class_name))
        except (AttributeError, KeyError, ValueError):
            pass
    return -1


def extract_cochannel_stems(
    sample: Signal,
    *,
    max_components: int = 2,
    sort_by_power: bool = True,
    include_noise_stem: bool = True,
    class_to_index: Mapping[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Extract fixed-shape aligned component stems and interference metadata from a ``Signal``.

    Designed for direct consumption by PyTorch collation and
    :func:`~torchsig.datasets.structured.materialize_structured_dataset`.

    Args:
        sample: Composite :class:`~torchsig.signals.signal_types.Signal`.
        max_components: Fixed stem slot budget ``K`` (must be >= 1).
        sort_by_power: Order kept components by descending window power.
        include_noise_stem: Include ``noise_stem = mixture - sum(all aligned stems)``.
        class_to_index: Optional explicit class name to integer index mapping.

    Returns:
        Dictionary of fixed-shape numeric/boolean NumPy arrays and scalars.
    """
    if isinstance(max_components, bool) or not isinstance(max_components, int) or max_components < 1:
        raise ValueError("max_components must be an integer >= 1")

    mixture = np.asarray(sample.data, dtype=np.complex64).reshape(-1)
    num_samples = int(mixture.size)
    components = list(sample.component_signals)

    aligned_all: list[np.ndarray] = [_align_component_to_window(comp, num_samples) for comp in components]
    powers_all: list[float] = [
        float(np.mean(arr.real.astype(np.float64) ** 2 + arr.imag.astype(np.float64) ** 2)) if num_samples > 0 else 0.0
        for arr in aligned_all
    ]

    noise_stem = mixture.copy()
    if aligned_all:
        total_signal = np.sum(np.stack(aligned_all, axis=0), axis=0, dtype=np.complex64)
        noise_stem = (mixture - total_signal).astype(np.complex64, copy=False)

    order = list(range(len(components)))
    if sort_by_power and len(order) > 1:
        order.sort(key=lambda idx: powers_all[idx], reverse=True)

    kept_indices = order[:max_components]
    n_active = len(kept_indices)

    stems = np.zeros((max_components, num_samples), dtype=np.complex64)
    stem_mask = np.zeros(max_components, dtype=bool)
    stem_power_linear = np.zeros(max_components, dtype=np.float32)
    stem_snr_db = np.full(max_components, np.nan, dtype=np.float32)
    class_indices = np.full(max_components, -1, dtype=np.int64)
    boxes = np.zeros((max_components, 4), dtype=np.float32)

    kept_comps: list[Signal] = []
    for slot, orig_idx in enumerate(kept_indices):
        comp = components[orig_idx]
        kept_comps.append(comp)
        stems[slot] = aligned_all[orig_idx]
        stem_mask[slot] = True
        stem_power_linear[slot] = np.float32(powers_all[orig_idx])
        class_indices[slot] = np.int64(_resolve_class_index(comp, sample, class_to_index))
        try:
            stem_snr_db[slot] = np.float32(float(comp["snr_db"]))
        except (AttributeError, KeyError, TypeError, ValueError):
            stem_snr_db[slot] = np.float32(np.nan)

        t0, t1 = _time_bounds(comp)
        f0, f1 = _freq_bounds(comp)
        denom = float(max(num_samples, 1))
        boxes[slot] = np.array([t0 / denom, t1 / denom, f0, f1], dtype=np.float32)

    pairwise_sir_db, stem_sir_db = compute_pairwise_sir_db(stems, stem_mask)

    pairwise_overlap_regime = np.full((max_components, max_components), -1, dtype=np.int64)
    max_regime = 0
    for i in range(n_active):
        for j in range(n_active):
            if i == j:
                continue
            code = OVERLAP_REGIMES[classify_overlap_regime(kept_comps[i], kept_comps[j])]
            pairwise_overlap_regime[i, j] = np.int64(code)
            max_regime = max(max_regime, code)

    out: dict[str, np.ndarray] = {
        "mixture": mixture,
        "stems": stems,
        "stem_mask": stem_mask,
        "num_components": np.int64(len(components)),
        "stem_power_linear": stem_power_linear,
        "stem_snr_db": stem_snr_db,
        "stem_sir_db": stem_sir_db,
        "pairwise_sir_db": pairwise_sir_db,
        "pairwise_overlap_regime": pairwise_overlap_regime,
        "overlap_regime": np.int64(max_regime if n_active >= _MIN_PAIR_COUNT else 0),
        "class_indices": class_indices,
        "boxes": boxes,
    }
    if include_noise_stem:
        out["noise_stem"] = noise_stem
    return out


class CoChannelStemDataset(IterableDataset):
    """Iterable wrapper yielding fixed-shape co-channel separation stem dicts.

    Intended to wrap a :class:`~torchsig.datasets.datasets.TorchSigIterableDataset`
    configured with ``target_labels=None`` so full ``Signal.component_signals``
    waveforms and metadata are available for alignment and SIR calculation.
    """

    def __init__(
        self,
        source: TorchSigIterableDataset,
        *,
        max_components: int = 2,
        length: int | None = None,
        sort_by_power: bool = True,
        include_noise_stem: bool = True,
        class_to_index: Mapping[str, int] | None = None,
        require_overlap: bool = False,
        max_resample_attempts: int = 100,
    ) -> None:
        if getattr(source, "target_labels", None) is not None:
            raise ValueError("CoChannelStemDataset requires source.target_labels to be None so full Signal objects are returned")
        if isinstance(max_components, bool) or not isinstance(max_components, int) or max_components < 1:
            raise ValueError("max_components must be an integer >= 1")
        if length is not None and (isinstance(length, bool) or not isinstance(length, int) or length < 0):
            raise ValueError("length must be None or a non-negative integer")
        if isinstance(max_resample_attempts, bool) or not isinstance(max_resample_attempts, int) or max_resample_attempts < 1:
            raise ValueError("max_resample_attempts must be an integer >= 1")

        self.source = source
        self._worker_seeded = False
        self.max_components = max_components
        self.length = length
        self.sort_by_power = sort_by_power
        self.include_noise_stem = include_noise_stem
        self.class_to_index = None if class_to_index is None else dict(class_to_index)
        self.require_overlap = require_overlap
        self.max_resample_attempts = max_resample_attempts

    def __len__(self) -> int:
        """Return configured sample count when finite."""
        if self.length is None:
            raise TypeError("CoChannelStemDataset has no fixed length when length=None")
        return self.length

    def seed(self, seed: int) -> None:
        """Forward TorchSig loader seeds to the waveform generator."""
        if hasattr(self.source, "seed"):
            self.source.seed(seed)
            self._worker_seeded = get_worker_info() is not None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield extracted co-channel separation stem dicts from ``self.source``."""
        worker = get_worker_info()
        limit = self.length
        if worker is not None:
            if limit is not None:
                limit = len(range(worker.id, limit, worker.num_workers))
            if hasattr(self.source, "seed") and not self._worker_seeded:
                self.seed(worker.seed)
        iterator = iter(self.source)
        if worker is not None and not hasattr(self.source, "seed"):
            iterator = islice(iterator, worker.id, None, worker.num_workers)
        emitted = 0
        while limit is None or emitted < limit:
            for _ in range(self.max_resample_attempts):
                sample = next(iterator, None)
                if sample is None:
                    return
                stems_dict = extract_cochannel_stems(
                    sample,
                    max_components=self.max_components,
                    sort_by_power=self.sort_by_power,
                    include_noise_stem=self.include_noise_stem,
                    class_to_index=self.class_to_index,
                )
                if not self.require_overlap or int(stems_dict["overlap_regime"]) > 0:
                    yield stems_dict
                    emitted += 1
                    break
            else:
                raise RuntimeError(
                    f"Failed to draw an overlapping co-channel sample within {self.max_resample_attempts} attempts; check cochannel_overlap_probability and num_signals_min"
                )
