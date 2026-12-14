"""Real-audio baseband source helpers for AM and FM modulators."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.signal as sp
import soundfile as sf

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["AudioBasebandSource", "resolve_baseband_message"]

_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg"}
_MAX_CHANNEL_COUNT = 8
_MAX_RESAMPLE_DENOM = 1000


def _discover_audio_files(root: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(root, (str, Path)):
        p = Path(root).resolve()
        if p.is_file():
            return [p]
        if not p.is_dir():
            raise FileNotFoundError(f"Audio baseband path does not exist: {p}")
        return sorted(path for path in p.rglob("*") if path.is_file() and path.suffix.lower() in _AUDIO_EXTENSIONS)

    files: list[Path] = []
    for item in root:
        files.extend(_discover_audio_files(Path(item)))
    return sorted(dict.fromkeys(files), key=str)


def _to_mono_1d(arr: np.ndarray) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 1:
        return data
    if data.ndim == 2:  # noqa: PLR2004
        if data.shape[0] <= _MAX_CHANNEL_COUNT < data.shape[1]:
            return data.mean(axis=0, dtype=np.float32)
        return data.mean(axis=1, dtype=np.float32)
    return data.reshape(-1)


def _fit_to_length(vec: np.ndarray, num_samples: int, rng: np.random.Generator) -> np.ndarray:
    if vec.size == 0:
        raise ValueError("Audio baseband recording is empty")
    if vec.size == num_samples:
        return vec
    if vec.size > num_samples:
        start = int(rng.integers(0, vec.size - num_samples + 1))
        return vec[start : start + num_samples]
    offset = int(rng.integers(0, vec.size))
    rolled = np.roll(vec, -offset)
    reps = (num_samples + vec.size - 1) // vec.size
    return np.tile(rolled, reps)[:num_samples]


class AudioBasebandSource:
    """Callable real-audio message source for :func:`am_modulator` and :func:`fm_modulator`.

    Randomly slices contiguous windows from mono/multi-channel ``.wav``,
    ``.flac``, or ``.ogg`` audio recordings (wrapping short clips), mixes to
    mono, optionally removes DC offset, optionally resamples to the target RF
    sample rate, and normalizes to unit RMS power.
    """

    def __init__(
        self,
        root: str | Path | Sequence[str | Path],
        *,
        remove_dc: bool = True,
        normalize_rms: bool = True,
        resample_to_sample_rate: bool = False,
    ) -> None:
        """Initialize the audio baseband source from a file, directory, or path list."""
        self.remove_dc = bool(remove_dc)
        self.normalize_rms = bool(normalize_rms)
        self.resample_to_sample_rate = bool(resample_to_sample_rate)
        self.audio_files = _discover_audio_files(root)
        if not self.audio_files:
            raise FileNotFoundError(f"No audio files found in {root}")

        self._recordings: list[tuple[Path, int, int]] = []
        for path in self.audio_files:
            info = sf.info(path)
            if int(info.frames) <= 0:
                raise ValueError(f"Audio file {path} has zero frames")
            self._recordings.append((path, int(info.frames), int(info.samplerate)))

    def __call__(
        self,
        num_samples: int,
        sample_rate: float,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return a real-valued ``float32`` message buffer of length ``num_samples``."""
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        rec_idx = int(rng.integers(0, len(self._recordings)))
        path, total_frames, file_sr = self._recordings[rec_idx]

        need_resample = self.resample_to_sample_rate and file_sr > 0 and float(file_sr) != float(sample_rate)
        if not need_resample and total_frames >= num_samples:
            start_frame = int(rng.integers(0, total_frames - num_samples + 1))
            raw, _ = sf.read(path, frames=num_samples, start=start_frame, dtype="float32", always_2d=True)
            mono = _to_mono_1d(raw)
        elif not need_resample:
            raw, _ = sf.read(path, dtype="float32", always_2d=True)
            mono = _fit_to_length(_to_mono_1d(raw), num_samples, rng)
        else:
            src_needed = max(1, int(np.ceil(num_samples * float(file_sr) / float(sample_rate))) + 32)
            if total_frames >= src_needed:
                start_frame = int(rng.integers(0, total_frames - src_needed + 1))
                raw, _ = sf.read(path, frames=src_needed, start=start_frame, dtype="float32", always_2d=True)
            else:
                raw, _ = sf.read(path, dtype="float32", always_2d=True)
            mono = _to_mono_1d(raw)
            ratio = Fraction(float(sample_rate) / float(file_sr)).limit_denominator(_MAX_RESAMPLE_DENOM)
            mono = sp.resample_poly(mono, ratio.numerator, ratio.denominator).astype(np.float32)
            mono = _fit_to_length(mono, num_samples, rng)

        if self.remove_dc and mono.size > 0:
            mono = (mono - np.mean(mono)).astype(np.float32, copy=False)
        if self.normalize_rms and mono.size > 0:
            rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
            if rms > 0.0:
                mono = (mono / rms).astype(np.float32, copy=False)
        return mono


def resolve_baseband_message(
    baseband_source: Any,
    num_samples: int,
    sample_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resolve a callable or array-like message source into a unit-RMS real 1D vector."""
    if callable(baseband_source):
        msg = baseband_source(num_samples, sample_rate, rng=rng)
        vec = np.asarray(msg, dtype=np.float32).reshape(-1)
        if vec.size != num_samples:
            raise ValueError(f"baseband_source callable returned {vec.size} samples, expected {num_samples}")
    else:
        arr = np.asarray(baseband_source)
        if np.iscomplexobj(arr):
            arr = arr.real
        vec = _fit_to_length(_to_mono_1d(arr), num_samples, rng)

    if not np.isfinite(vec).all():
        raise ValueError("baseband_source produced non-finite values")
    rms = float(np.sqrt(np.mean(vec.astype(np.float64) ** 2)))
    if rms > 0.0:
        vec = (vec / rms).astype(np.float32, copy=False)
    return vec
