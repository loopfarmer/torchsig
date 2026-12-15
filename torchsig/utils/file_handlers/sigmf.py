"""Bidirectional SigMF dataset reader, writer, and real-capture background source.

Supports two reading layouts:
  1. Legacy TorchSIG SigMF sidecar mode (``metadata.csv`` + optional ``info.json``
     plus ``*.sigmf-data`` / ``*.sigmf-meta``).
  2. Standalone SigMF v1.x mode without ``metadata.csv``: parses standard
     ``.sigmf-meta`` ``global``, ``captures``, and ``annotations`` fields
     (``core:sample_start``, ``core:sample_count``, ``core:freq_lower_edge``,
     ``core:freq_upper_edge``, ``core:label``) into ``Signal`` objects with
     reconstructed ``component_signals``.

Also provides :class:`SigMFWriter` (implementing :class:`FileWriter`) and
:class:`SigMFBackgroundGenerator` (implementing
:class:`~torchsig.datasets.datasets.BackgroundGenerator`).
"""

from __future__ import annotations

import bisect
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from torchsig.signals.signal_types import Signal
from torchsig.utils.file_handlers.base_handler import FileWriter
from torchsig.utils.file_handlers.metadata_reader import MetadataReader

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["SigMFBackgroundGenerator", "SigMFReader", "SigMFStreamWriter", "SigMFWriter"]

_PRESCALED_IQ_THRESHOLD = 2.0
_BATCH_PAIR_LEN = 2

_SIGMF_DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "cf32_le": np.dtype("<c8"),
    "cf32_be": np.dtype(">c8"),
    "ci16_le": np.dtype([("i", "<i2"), ("q", "<i2")]),
    "ci16_be": np.dtype([("i", ">i2"), ("q", ">i2")]),
    "ci8": np.dtype([("i", "i1"), ("q", "i1")]),
    "cu8": np.dtype([("i", "u1"), ("q", "u1")]),
}


def _resolve_sigmf_numpy_dtype(sigmf_dtype: str) -> np.dtype[Any]:
    try:
        return _SIGMF_DTYPE_MAP[sigmf_dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported SigMF datatype: {sigmf_dtype}") from exc


def _discover_sigmf_data_files(root: Path | Sequence[str | Path]) -> list[Path]:
    """Locate ``.sigmf-data`` files from a directory, single file, or path sequence."""
    if isinstance(root, (str, Path)):
        p = Path(root).resolve()
        if p.is_file():
            if p.suffix == ".sigmf-data":
                return [p]
            if p.suffix == ".sigmf-meta":
                data_p = p.with_suffix(".sigmf-data")
                if not data_p.exists():
                    raise FileNotFoundError(f"No .sigmf-data file found for {p}")
                return [data_p]
        return sorted(p.rglob("*.sigmf-data"), key=str)

    files: list[Path] = []
    for item in root:
        files.extend(_discover_sigmf_data_files(Path(item)))
    return sorted(dict.fromkeys(files), key=str)


def _raw_to_complex64(raw: np.ndarray) -> np.ndarray:
    """Convert raw SigMF array records (complex or interleaved int) to complex64."""
    if raw.dtype.fields is None:
        return raw.astype(np.complex64, copy=False)
    return (raw["i"].astype(np.float32) + 1j * raw["q"].astype(np.float32)).astype(np.complex64)


def _complex_to_sigmf_raw(
    samples: np.ndarray,
    sigmf_dtype: str,
    *,
    full_scale: float | None = None,
) -> np.ndarray:
    """Convert complex IQ samples into the requested SigMF binary layout."""
    np_dtype = _resolve_sigmf_numpy_dtype(sigmf_dtype)
    arr = np.asarray(samples, dtype=np.complex64).reshape(-1)
    if np_dtype.fields is None:
        return arr.astype(np_dtype)

    out = np.empty(arr.shape, dtype=np_dtype)
    if sigmf_dtype in ("ci16_le", "ci16_be"):
        lo, hi = -32768.0, 32767.0
        scale = 32767.0
    elif sigmf_dtype == "ci8":
        lo, hi = -128.0, 127.0
        scale = 127.0
    else:  # cu8
        lo, hi = 0.0, 255.0
        scale = 127.5

    if full_scale is not None:
        if full_scale <= 0.0:
            raise ValueError("full_scale must be positive")
        use_scale = scale / float(full_scale)
    else:
        max_mag = max(float(np.max(np.abs(arr.real))), float(np.max(np.abs(arr.imag)))) if arr.size else 1.0
        # Preserve exact integer values if callers pass pre-scaled IQ; otherwise scale normalized [-1, 1] IQ
        use_scale = 1.0 if max_mag > _PRESCALED_IQ_THRESHOLD else scale
    re_v = arr.real * use_scale + (127.5 if sigmf_dtype == "cu8" else 0.0)
    im_v = arr.imag * use_scale + (127.5 if sigmf_dtype == "cu8" else 0.0)
    field_i = np_dtype.fields["i"][0]
    field_q = np_dtype.fields["q"][0]
    out["i"] = np.clip(np.rint(re_v), lo, hi).astype(field_i)
    out["q"] = np.clip(np.rint(im_v), lo, hi).astype(field_q)
    return out


class SigMFReader(MetadataReader):
    """Read a TorchSIG SigMF dataset (with ``metadata.csv``) or standalone SigMF recording(s).

    Modes
    -----
    * **Sidecar mode** (when ``metadata.csv`` exists in ``root``): preserves
      fixed-record ``elements_per_file`` x ``num_iq_samples`` layout and parses
      per-record rows via :class:`MetadataReader`.
    * **Standalone SigMF mode** (no ``metadata.csv``): reads standard
      ``.sigmf-data`` / ``.sigmf-meta`` pairs (directory or single file path) and
      reconstructs ``component_signals`` from standard SigMF ``annotations``
      (``core:sample_start``, ``core:sample_count``, ``core:freq_lower_edge``,
      ``core:freq_upper_edge``, ``core:label``).
    """

    DEFAULT_DTYPE = "cf32_le"

    SIGMF_DTYPE_MAP: ClassVar[dict[str, np.dtype[Any]]] = _SIGMF_DTYPE_MAP

    def __init__(
        self,
        root: str | Path,
        *,
        num_iq_samples: int | None = None,
        allow_partial_last_record: bool = False,
    ) -> None:
        base_dir = Path(root).resolve()
        if base_dir.is_file():
            base_dir = base_dir.parent
        super().__init__(base_dir)
        self.root = Path(root).resolve()
        self._explicit_num_iq_samples = num_iq_samples
        self.allow_partial_last_record = bool(allow_partial_last_record)

        self.data_files = _discover_sigmf_data_files(self.root)
        if not self.data_files:
            raise FileNotFoundError(f"No .sigmf-data files found in {self.root}")

        search_dir = self.root.parent if self.root.is_file() else self.root
        self.meta_files = {path.with_suffix(".sigmf-data"): path for path in search_dir.rglob("*.sigmf-meta")}

        self.sigmf_metadata = [self._load_sigmf_meta(path) for path in self.data_files]
        self.sample_dtype = self._resolve_dtype()
        self.numpy_dtype = self._numpy_dtype(self.sample_dtype)

        self._standalone_mode = not self.metadata_path.exists()
        self._records: list[tuple[int, int, int]] = []  # (file_idx, start_sample, length_samples)
        self.file_start_indices: list[int] = []

        if self._standalone_mode:
            self._init_standalone(num_iq_samples=num_iq_samples, allow_partial_last_record=self.allow_partial_last_record)
        else:
            self._init_sidecar()

    def _init_sidecar(self) -> None:
        if self.num_iq_samples == 0 or self.elements_per_file == 0:
            first_samples = self._num_complex_samples(self.data_files[0])

            if self.elements_per_file == 0:
                if self.dataset_size > 0 and self.dataset_size % len(self.data_files) == 0:
                    self.elements_per_file = self.dataset_size // len(self.data_files)
                else:
                    self.elements_per_file = 1

            if self.num_iq_samples == 0:
                if first_samples % self.elements_per_file != 0:
                    raise ValueError("Cannot infer num_iq_samples: first SigMF data file does not contain a whole number of elements.")
                self.num_iq_samples = first_samples // self.elements_per_file

        cum = 0
        for data_file in self.data_files:
            samples = self._num_complex_samples(data_file)
            if samples % self.num_iq_samples != 0:
                raise ValueError(f"{data_file} contains {samples} complex samples, which is not a multiple of num_iq_samples={self.num_iq_samples}.")

            elements_in_file = samples // self.num_iq_samples
            if elements_in_file != self.elements_per_file:
                raise ValueError(f"{data_file} contains {elements_in_file} elements, expected {self.elements_per_file}.")

            self.file_start_indices.append(cum)
            cum += elements_in_file

        self.total_elements = cum
        if self.dataset_size != self.total_elements:
            raise ValueError(f"Metadata contains {self.dataset_size} elements, but SigMF files contain {self.total_elements}.")

    def _init_standalone(self, *, num_iq_samples: int | None, allow_partial_last_record: bool = False) -> None:
        all_labels: list[str] = []
        sample_rates: list[float] = []
        cum = 0

        for file_idx, (data_file, meta) in enumerate(zip(self.data_files, self.sigmf_metadata, strict=True)):
            file_dtype = _resolve_sigmf_numpy_dtype(str(meta.get("global", {}).get("core:datatype", self.sample_dtype)))
            size_bytes = data_file.stat().st_size
            if size_bytes % file_dtype.itemsize != 0:
                raise ValueError(f"{data_file} size is not divisible by dtype size {file_dtype.itemsize}.")
            n_total = size_bytes // file_dtype.itemsize

            global_meta = meta.get("global", {})
            if global_meta.get("core:sample_rate") is not None:
                sample_rates.append(float(global_meta["core:sample_rate"]))

            for ann in meta.get("annotations", []) or []:
                lbl = ann.get("core:label")
                if isinstance(lbl, str) and lbl:
                    all_labels.append(lbl)

            self.file_start_indices.append(cum)
            rec_len = num_iq_samples or global_meta.get("torchsig:num_iq_samples")
            captures = meta.get("captures") or []

            if rec_len is not None:
                rec_len_i = int(rec_len)
                if rec_len_i <= 0 or (n_total % rec_len_i != 0 and not allow_partial_last_record):
                    raise ValueError(f"{data_file} ({n_total} samples) is not divisible by num_iq_samples={rec_len_i}.")
                n_recs = n_total // rec_len_i
                for k in range(n_recs):
                    self._records.append((file_idx, k * rec_len_i, rec_len_i))
                rem = n_total % rec_len_i
                if rem > 0 and allow_partial_last_record:
                    self._records.append((file_idx, n_recs * rec_len_i, rem))
                    cum += 1
                cum += n_recs
            elif len(captures) > 1 and all("core:sample_start" in c for c in captures):
                starts = sorted(int(c["core:sample_start"]) for c in captures if 0 <= int(c["core:sample_start"]) < n_total)
                if not starts or starts[0] != 0:
                    starts = [0, *starts]
                for idx_s, s0 in enumerate(starts):
                    s1 = starts[idx_s + 1] if idx_s + 1 < len(starts) else n_total
                    if s1 > s0:
                        self._records.append((file_idx, s0, s1 - s0))
                        cum += 1
            else:
                self._records.append((file_idx, 0, n_total))
                cum += 1

        self.total_elements = cum
        self.dataset_size = cum
        lengths = {rec[2] for rec in self._records}
        self.num_iq_samples = next(iter(lengths)) if len(lengths) == 1 else 0
        self.elements_per_file = cum // len(self.data_files) if len(self.data_files) > 0 and cum % len(self.data_files) == 0 else 0
        if sample_rates:
            self.sample_rate = float(sample_rates[0])
        if all_labels:
            self.class_list = list(dict.fromkeys(all_labels))

    @staticmethod
    def _capture_for_sample(captures: list[dict[str, Any]], start_sample: int) -> dict[str, Any]:
        active: dict[str, Any] = {}
        best_start = -1
        for cap in captures:
            c_start = int(cap.get("core:sample_start", 0))
            if c_start <= start_sample and c_start >= best_start:
                best_start = c_start
                active = cap
        return active

    def _build_annotations_components(
        self,
        meta: dict[str, Any],
        start_sample: int,
        length_samples: int,
        sample_rate: float | None,
        capture_center_freq: float,
    ) -> list[Signal]:
        end_sample = start_sample + length_samples
        components: list[Signal] = []
        for ann in meta.get("annotations", []) or []:
            a_start = int(ann.get("core:sample_start", 0))
            a_count = ann.get("core:sample_count")
            a_end = end_sample if a_count is None else (a_start + int(a_count))
            if a_end <= start_sample or a_start >= end_sample:
                continue

            ov_start = max(a_start, start_sample) - start_sample
            ov_end = min(a_end, end_sample) - start_sample

            kw: dict[str, Any] = {
                "start_in_samples": int(ov_start),
                "duration_in_samples": int(max(1, ov_end - ov_start)),
            }
            if sample_rate is not None:
                kw["sample_rate"] = float(sample_rate)

            label = ann.get("core:label")
            if label is not None:
                kw["class_name"] = str(label)
                if ann.get("torchsig:class_index") is None and label in self.class_list:
                    kw["class_index"] = self.class_list.index(label)

            f_lo = ann.get("core:freq_lower_edge")
            f_hi = ann.get("core:freq_upper_edge")
            if f_lo is not None and f_hi is not None:
                f_lo_f = float(f_lo)
                f_hi_f = float(f_hi)
                kw["center_freq"] = float(0.5 * (f_lo_f + f_hi_f) - capture_center_freq)
                kw["bandwidth"] = float(max(0.0, f_hi_f - f_lo_f))
            else:
                kw["center_freq"] = 0.0
                if sample_rate is not None:
                    kw["bandwidth"] = float(sample_rate)

            if ann.get("torchsig:snr_db") is not None:
                kw["snr_db"] = float(ann["torchsig:snr_db"])
            if ann.get("torchsig:class_index") is not None:
                kw["class_index"] = int(ann["torchsig:class_index"])
            if ann.get("core:comment") is not None:
                kw["comment"] = str(ann["core:comment"])

            components.append(Signal(data=np.empty(0, dtype=np.complex64), **kw))
        return components

    def read(self, idx: int) -> Signal:
        """Read one dataset element by global element index."""
        idx = self.validate_index(idx)

        if not self._standalone_mode:
            file_idx = bisect.bisect_right(self.file_start_indices, idx) - 1
            element_offset = idx - self.file_start_indices[file_idx]
            data_path = self.data_files[file_idx]

            start_sample = element_offset * self.num_iq_samples
            raw = np.fromfile(
                data_path,
                dtype=self.numpy_dtype,
                count=self.num_iq_samples,
                offset=start_sample * self.numpy_dtype.itemsize,
            )

            complex_vec = self._to_complex64(raw)
            metadata = self.load_row(idx, self.class_list)
            meta = self.sigmf_metadata[file_idx]
            global_meta = meta.get("global", {})
            cap = self._capture_for_sample(meta.get("captures") or [], start_sample)
            sr = float(metadata["sample_rate"]) if metadata.get("sample_rate") is not None else (
                float(global_meta["core:sample_rate"]) if global_meta.get("core:sample_rate") is not None else None
            )
            cap_fc = float(cap.get("core:frequency", 0.0))
            components = self._build_annotations_components(meta, start_sample, self.num_iq_samples, sr, cap_fc)

            return Signal(
                data=complex_vec,
                component_signals=components,
                metadata=metadata,
            )

        file_idx, start_sample, length_samples = self._records[idx]
        data_path = self.data_files[file_idx]
        meta = self.sigmf_metadata[file_idx]
        global_meta = meta.get("global", {})
        file_dtype_str = str(global_meta.get("core:datatype", self.sample_dtype))
        np_dtype = _resolve_sigmf_numpy_dtype(file_dtype_str)

        raw = np.fromfile(
            data_path,
            dtype=np_dtype,
            count=length_samples,
            offset=start_sample * np_dtype.itemsize,
        )
        complex_vec = _raw_to_complex64(raw)

        cap = self._capture_for_sample(meta.get("captures") or [], start_sample)
        sample_rate = float(global_meta["core:sample_rate"]) if global_meta.get("core:sample_rate") is not None else None
        cap_freq = float(cap.get("core:frequency", 0.0))
        components = self._build_annotations_components(meta, start_sample, length_samples, sample_rate, cap_freq)

        rec_meta: dict[str, Any] = {
            "index": idx,
            "sigmf_file": data_path.name,
            "sample_start": start_sample,
            "num_iq_samples": length_samples,
            "center_freq": cap_freq,
        }
        if sample_rate is not None:
            rec_meta["sample_rate"] = sample_rate
        if global_meta.get("core:description") is not None:
            rec_meta["description"] = str(global_meta["core:description"])
        if len(components) == 1:
            comp0_meta = components[0].metadata
            if "class_name" in comp0_meta:
                rec_meta["class_name"] = comp0_meta["class_name"]
            if "class_index" in comp0_meta:
                rec_meta["class_index"] = comp0_meta["class_index"]
            if "snr_db" in comp0_meta:
                rec_meta["snr_db"] = comp0_meta["snr_db"]

        return Signal(
            data=complex_vec,
            component_signals=components,
            **rec_meta,
        )

    def __len__(self) -> int:
        """Number of elements in the dataset."""
        return self.dataset_size

    def _load_sigmf_meta(self, data_path: Path) -> dict[str, Any]:
        meta_path = data_path.with_suffix(".sigmf-meta")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing SigMF metadata file for {data_path}")

        with meta_path.open(encoding="utf-8") as f:
            return json.load(f)

    def _resolve_dtype(self) -> str:
        for meta in self.sigmf_metadata:
            datatype = meta.get("global", {}).get("core:datatype")
            if datatype:
                return str(datatype)

        return getattr(self, "datatype", self.DEFAULT_DTYPE)

    def _numpy_dtype(self, sigmf_dtype: str) -> np.dtype[Any]:
        return _resolve_sigmf_numpy_dtype(sigmf_dtype)

    def _num_complex_samples(self, data_path: Path) -> int:
        size_bytes = data_path.stat().st_size
        if size_bytes % self.numpy_dtype.itemsize != 0:
            raise ValueError(f"{data_path} size is not divisible by dtype size {self.numpy_dtype.itemsize}.")

        return size_bytes // self.numpy_dtype.itemsize

    def _to_complex64(self, raw: np.ndarray) -> np.ndarray:
        return _raw_to_complex64(raw)


class SigMFWriter(FileWriter):
    """Write TorchSIG :class:`~torchsig.signals.signal_types.Signal` records as standard SigMF v1.x pairs.

    Each written batch emits a ``batch_XXXXXX.sigmf-data`` and matching
    ``batch_XXXXXX.sigmf-meta`` pair containing compliant ``global``,
    ``captures``, and ``annotations`` fields (without requiring non-standard
    CSV sidecars). Round-trips cleanly through :class:`SigMFReader`.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        datatype: str = "cf32_le",
        sample_rate: float | None = None,
        author: str | None = None,
        description: str | None = None,
        hw: str | None = None,
        full_scale: float | None = None,
    ) -> None:
        """Initialize a SigMF dataset writer.

        Args:
            root: Output directory for ``.sigmf-data`` and ``.sigmf-meta`` files.
            datatype: SigMF sample datatype (default ``"cf32_le"``).
            sample_rate: Fallback sample rate (Hz) when not stored on signals.
            author: Optional ``core:author`` metadata string.
            description: Optional ``core:description`` metadata string.
            hw: Optional ``core:hw`` metadata string.
            full_scale: Optional explicit full-scale magnitude for integer conversion.
        """
        super().__init__(root=root)
        _resolve_sigmf_numpy_dtype(datatype)
        self.datatype = datatype
        self.sample_rate = None if sample_rate is None else float(sample_rate)
        self.author = author
        self.description = description
        self.hw = hw
        self.full_scale = None if full_scale is None else float(full_scale)
        self._lock = threading.Lock()
        self._is_open = False
        self._records_written = 0
        self._batches_written: set[int] = set()

    def _setup(self) -> None:
        self._records_written = 0
        self._batches_written.clear()
        self._is_open = True

    @staticmethod
    def _coerce_signals(data: Any) -> list[Signal]:
        if isinstance(data, Signal):
            return [data]
        if isinstance(data, np.ndarray):
            return [Signal(data=data)]
        if isinstance(data, tuple) and len(data) == _BATCH_PAIR_LEN and not isinstance(data[0], Signal):
            arr = np.asarray(data[0])
            targets = data[1]
            if arr.ndim >= _BATCH_PAIR_LEN:
                signals: list[Signal] = []
                for idx in range(arr.shape[0]):
                    meta: dict[str, Any] = {}
                    if targets is not None and len(targets) > idx:
                        t_val = targets[idx]
                        if isinstance(t_val, (int, np.integer)):
                            meta["class_index"] = int(t_val)
                        elif isinstance(t_val, str):
                            meta["class_name"] = t_val
                    signals.append(Signal(data=arr[idx], **meta))
                return signals
            return [Signal(data=arr)]
        signals_out: list[Signal] = []
        for item in data:
            if isinstance(item, Signal):
                signals_out.append(item)
            elif isinstance(item, np.ndarray):
                signals_out.append(Signal(data=item))
            elif isinstance(item, tuple) and len(item) >= 1 and isinstance(item[0], Signal):
                signals_out.append(item[0])
            else:
                raise TypeError(f"SigMFWriter expected Signal elements, got {type(item).__name__}")
        return signals_out

    def _annotation_from_signal(
        self,
        sig: Signal,
        *,
        sample_offset: int,
        rec_len: int,
        capture_center_freq: float,
        default_sr: float | None,
    ) -> dict[str, Any]:
        meta = sig.get_full_metadata()
        s0 = int(meta.get("start_in_samples", 0))
        dur = int(meta.get("duration_in_samples", rec_len - s0))
        sr = meta.get("sample_rate", default_sr)
        fc_rel = float(meta.get("center_freq", 0.0))
        bw = meta.get("bandwidth", float(sr) if sr is not None else None)

        ann: dict[str, Any] = {
            "core:sample_start": int(sample_offset + max(0, s0)),
            "core:sample_count": int(max(1, dur)),
        }
        if bw is not None and float(bw) > 0.0:
            fc_abs = capture_center_freq + fc_rel
            ann["core:freq_lower_edge"] = float(fc_abs - 0.5 * float(bw))
            ann["core:freq_upper_edge"] = float(fc_abs + 0.5 * float(bw))
        if meta.get("class_name") is not None:
            ann["core:label"] = str(meta["class_name"])
        elif meta.get("label") is not None:
            ann["core:label"] = str(meta["label"])
        if meta.get("snr_db") is not None:
            ann["torchsig:snr_db"] = float(meta["snr_db"])
        if meta.get("class_index") is not None:
            ann["torchsig:class_index"] = int(meta["class_index"])
        return ann

    def write(self, batch_idx: int, data: Any) -> None:
        """Write a batch of signals to ``batch_XXXXXX.sigmf-data`` and ``.sigmf-meta``."""
        if not self._is_open:
            raise RuntimeError("SigMFWriter is not open; use as a context manager or call setup()")
        if isinstance(batch_idx, bool) or not isinstance(batch_idx, int) or batch_idx < 0:
            raise ValueError("SigMFWriter batch_idx must be a non-negative integer")

        signals = self._coerce_signals(data)
        if not signals:
            raise ValueError("SigMFWriter batches must not be empty")

        raw_chunks: list[np.ndarray] = []
        captures: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        sample_rates: list[float] = []
        rec_lengths: set[int] = set()
        offset = 0

        for sig in signals:
            arr = np.asarray(sig.data).reshape(-1)
            rec_len = int(arr.size)
            rec_lengths.add(rec_len)
            raw_chunks.append(_complex_to_sigmf_raw(arr, self.datatype, full_scale=self.full_scale))

            sig_meta = sig.get_full_metadata()
            sr = sig_meta.get("sample_rate", self.sample_rate)
            if sr is not None:
                sample_rates.append(float(sr))
            cap_fc = float(sig_meta.get("center_freq", 0.0))
            captures.append({"core:sample_start": int(offset), "core:frequency": cap_fc})

            if sig.component_signals:
                annotations.extend(
                    self._annotation_from_signal(
                        comp,
                        sample_offset=offset,
                        rec_len=rec_len,
                        capture_center_freq=cap_fc,
                        default_sr=float(sr) if sr is not None else self.sample_rate,
                    )
                    for comp in sig.component_signals
                )
            elif sig_meta.get("class_name") is not None or sig_meta.get("label") is not None or sig_meta.get("class_index") is not None:
                annotations.append(
                    self._annotation_from_signal(
                        sig,
                        sample_offset=offset,
                        rec_len=rec_len,
                        capture_center_freq=0.0,
                        default_sr=float(sr) if sr is not None else self.sample_rate,
                    )
                )

            offset += rec_len

        global_meta: dict[str, Any] = {
            "core:datatype": self.datatype,
            "core:version": "1.0.0",
            "core:recorder": "torchsig",
        }
        if sample_rates:
            if len(set(sample_rates)) > 1:
                raise ValueError("SigMF requires a single sample rate per batch. Write different rates in separate batches.")
            global_meta["core:sample_rate"] = float(sample_rates[0])
        elif self.sample_rate is not None:
            global_meta["core:sample_rate"] = float(self.sample_rate)
        if self.author is not None:
            global_meta["core:author"] = self.author
        if self.description is not None:
            global_meta["core:description"] = self.description
        if self.hw is not None:
            global_meta["core:hw"] = self.hw
        if len(rec_lengths) == 1:
            global_meta["torchsig:num_iq_samples"] = next(iter(rec_lengths))
            global_meta["torchsig:elements_per_file"] = len(signals)

        meta_payload = {
            "global": global_meta,
            "captures": captures,
            "annotations": annotations,
        }

        with self._lock:
            if batch_idx in self._batches_written:
                raise ValueError(f"Duplicate SigMF batch index: {batch_idx}")
            stem = self.root / f"batch_{batch_idx:06d}"
            out_dtype = _resolve_sigmf_numpy_dtype(self.datatype)
            np.concatenate(raw_chunks, dtype=out_dtype).tofile(stem.with_suffix(".sigmf-data"))
            stem.with_suffix(".sigmf-meta").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            self._batches_written.add(batch_idx)
            self._records_written += len(signals)

    def __len__(self) -> int:
        """Return the number of signal records written so far."""
        return self._records_written

    def teardown(self) -> None:
        """Close the SigMF writer."""
        self._is_open = False


class SigMFStreamWriter:
    """Append continuous IQ blocks to a single SigMF v1.x recording with ``torchsig_session`` extension."""

    def __init__(
        self,
        stem: str | Path,
        *,
        sample_rate_hz: float,
        center_freq_hz: float = 0.0,
        datatype: str = "cf32_le",
        description: str | None = None,
        full_scale: float | None = None,
        extra_global: dict[str, Any] | None = None,
    ) -> None:
        self.stem = Path(stem)
        self.data_path = self.stem.with_suffix(".sigmf-data")
        self.meta_path = self.stem.with_suffix(".sigmf-meta")
        _resolve_sigmf_numpy_dtype(datatype)
        self.datatype = datatype
        self.sample_rate_hz = float(sample_rate_hz)
        self.center_freq_hz = float(center_freq_hz)
        self.description = description
        self.full_scale = None if full_scale is None else float(full_scale)
        self.extra_global = dict(extra_global or {})
        self.samples_written = 0
        self._annotations: list[dict[str, Any]] = []
        self._handle: Any = None

    def __enter__(self) -> Self:
        """Open the SigMF data file for binary chunk writes."""
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.data_path.open("wb")
        return self

    def write_chunk(self, iq: np.ndarray, *, annotations: Sequence[dict[str, Any]] = ()) -> None:
        """Append one IQ chunk and optional annotation entries."""
        if self._handle is None:
            raise RuntimeError("SigMFStreamWriter is not open; use as a context manager")
        raw = _complex_to_sigmf_raw(iq, self.datatype, full_scale=self.full_scale)
        if raw.size > 0:
            self._handle.write(raw.tobytes())
            self.samples_written += int(raw.size)
        for ann in annotations:
            self._annotations.append(dict(ann))

    def add_annotation(self, annotation: dict[str, Any]) -> None:
        """Append a SigMF annotation mapping."""
        self._annotations.append(dict(annotation))

    def close(self) -> None:
        """Flush IQ file and finalize `.sigmf-meta` JSON."""
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
            self._handle = None
        global_meta: dict[str, Any] = {
            "core:datatype": self.datatype,
            "core:version": "1.0.0",
            "core:sample_rate": self.sample_rate_hz,
            "core:recorder": "torchsig-session",
            "core:extensions": [{"name": "torchsig_session", "version": "1.0.0", "optional": True}],
            **self.extra_global,
        }
        if self.description is not None:
            global_meta["core:description"] = self.description
        meta = {
            "global": global_meta,
            "captures": [{"core:sample_start": 0, "core:frequency": self.center_freq_hz}],
            "annotations": self._annotations,
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Flush IQ data and write finalized SigMF metadata on context exit."""
        self.close()


class SigMFBackgroundGenerator:
    """Real-capture IQ background source implementing TorchSIG's ``BackgroundGenerator`` protocol.

    Randomly samples contiguous IQ slices from one or more ``.sigmf-data`` /
    ``.sigmf-meta`` recordings so synthetic datasets can be overlaid directly onto
    real RF environments (e.g., spectral clutter, adjacent-channel interferers,
    passband droop, and non-Gaussian noise).
    """

    def __init__(
        self,
        root: str | Path | Sequence[str | Path],
        *,
        remove_dc: bool = True,
        normalize_power: bool = True,
        target_power: float = 1.0,
    ) -> None:
        """Initialize the SigMF background sampler.

        Args:
            root: Directory of ``.sigmf-data``/``.sigmf-meta`` files, a single
                recording path, or a sequence of recording paths.
            remove_dc: Subtract complex window mean before scaling (default ``True``).
            normalize_power: Scale sliced IQ to ``target_power`` mean squared
                magnitude so dataset SNR calibration matches linear background
                power (default ``True``).
            target_power: Target mean complex power when ``normalize_power=True``.
        """
        if target_power <= 0.0:
            raise ValueError("target_power must be positive")
        self.remove_dc = bool(remove_dc)
        self.normalize_power = bool(normalize_power)
        self.target_power = float(target_power)
        self.data_files = _discover_sigmf_data_files(root)
        if not self.data_files:
            raise FileNotFoundError(f"No .sigmf-data files found in {root}")

        self._recordings: list[tuple[Path, np.dtype[Any], int]] = []
        for data_path in self.data_files:
            meta_path = data_path.with_suffix(".sigmf-meta")
            if not meta_path.exists():
                raise FileNotFoundError(f"Missing SigMF metadata file for {data_path}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sigmf_dtype = str(meta.get("global", {}).get("core:datatype", SigMFReader.DEFAULT_DTYPE))
            np_dtype = _resolve_sigmf_numpy_dtype(sigmf_dtype)
            size_bytes = data_path.stat().st_size
            if size_bytes % np_dtype.itemsize != 0 or size_bytes == 0:
                raise ValueError(f"{data_path} contains an invalid sample byte size ({size_bytes})")
            n_samples = size_bytes // np_dtype.itemsize
            self._recordings.append((data_path, np_dtype, n_samples))

    def __call__(self, data: np.ndarray, /, *, rng: np.random.Generator) -> np.ndarray:
        """Sample a complex64 background slice matching ``data.shape``."""
        num_samples = int(data.size)
        rec_idx = int(rng.integers(0, len(self._recordings)))
        data_path, np_dtype, total_samples = self._recordings[rec_idx]

        if total_samples >= num_samples:
            start = int(rng.integers(0, total_samples - num_samples + 1))
            raw = np.fromfile(data_path, dtype=np_dtype, count=num_samples, offset=start * np_dtype.itemsize)
            iq = _raw_to_complex64(raw)
        else:
            raw = np.fromfile(data_path, dtype=np_dtype, count=total_samples, offset=0)
            base_iq = _raw_to_complex64(raw)
            offset = int(rng.integers(0, total_samples))
            rolled = np.roll(base_iq, -offset)
            reps = (num_samples + total_samples - 1) // total_samples
            iq = np.tile(rolled, reps)[:num_samples]

        if self.remove_dc and iq.size > 0:
            iq = iq - np.mean(iq)
        if self.normalize_power and iq.size > 0:
            mean_power = float(np.mean(iq.real.astype(np.float64) ** 2 + iq.imag.astype(np.float64) ** 2))
            if mean_power > 0.0:
                iq = iq * np.float32(np.sqrt(self.target_power / mean_power))

        return iq.astype(np.complex64, copy=False).reshape(data.shape)
