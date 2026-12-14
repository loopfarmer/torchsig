"""Helpers for opt-in PHY ground-truth extraction in signal builders."""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np

__all__ = ["should_include_phy_truth", "symbol_indices_to_bits"]


def symbol_indices_to_bits(symbol_indices: np.ndarray, modulation_order: int) -> np.ndarray:
    """Convert integer symbol indices into a flat MSB-first uint8 bit array.

    Args:
        symbol_indices: Array of non-negative integer symbol indices.
        modulation_order: Constellation / alphabet cardinality (must be >= 2).

    Returns:
        1D ``np.uint8`` bit array of length ``indices.size * ceil(log2(modulation_order))``.

    Raises:
        TypeError: If ``modulation_order`` is not an integer.
        ValueError: If ``modulation_order < 2`` or any symbol index is negative.
    """
    if isinstance(modulation_order, bool) or not isinstance(modulation_order, Integral):
        raise TypeError("modulation_order must be an integer")
    order = int(modulation_order)
    if order < 2:  # noqa: PLR2004
        raise ValueError("modulation_order must be >= 2")

    bits_per_symbol = int(np.ceil(np.log2(order)))
    flat = np.asarray(symbol_indices, dtype=np.int64).reshape(-1)
    if flat.size == 0:
        return np.empty(0, dtype=np.uint8)
    if np.any(flat < 0):
        raise ValueError("symbol_indices must be non-negative")

    shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.int64)
    return ((flat[:, None] >> shifts[None, :]) & 1).astype(np.uint8).reshape(-1)


def should_include_phy_truth(obj: Any) -> bool:
    """Resolve the optional ``include_phy_truth`` metadata flag safely."""
    try:
        return bool(obj["include_phy_truth"])
    except (AttributeError, KeyError):
        return False
