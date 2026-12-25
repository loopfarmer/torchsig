"""Base contracts and immutable path-table dataclasses for physical RF propagation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from torchsig.sessions.ledger import EffectLedger

__all__ = [
    "C_LIGHT_MPS",
    "ChannelProvider",
    "EndpointPose",
    "PathTable",
    "SceneManifest",
]

C_LIGHT_MPS = 299792458.0


@dataclass(frozen=True)
class EndpointPose:
    """Single transmitter or receiver position/velocity in local ENU meters."""

    entity_id: str
    position_enu_m: tuple[float, float, float]
    velocity_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    num_elements: int = 1
    antenna_pattern: str = "iso"
    polarization: str = "H"

    def __post_init__(self) -> None:
        """Validate endpoint pose dimensions."""
        if not self.entity_id:
            raise ValueError("entity_id must be non-empty")
        if len(self.position_enu_m) != 3 or len(self.velocity_enu_mps) != 3:  # noqa: PLR2004
            raise ValueError("position_enu_m and velocity_enu_mps must be 3-tuples")
        if self.num_elements < 1:
            raise ValueError("num_elements must be >= 1")


@dataclass(frozen=True)
class SceneManifest:
    """Portable description of propagation scene geometry, planes, and coordinate frame."""

    scene_id: str
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vertical_datum: str = "agl"
    planes: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        """Canonical SHA-256 digest of scene geometry for propagation cache keys."""
        raw = json.dumps(
            {
                "scene_id": self.scene_id,
                "origin_lla": self.origin_lla,
                "vertical_datum": self.vertical_datum,
                "planes": list(self.planes),
                "metadata": self.metadata,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PathTable:
    """Immutable 5D channel impulse response table ``(n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths)``.

    Conventions:
      - ``delay_s``: absolute propagation delay in seconds (never delay-normalized).
      - ``coeff``: complex baseband path gain ``sqrt(P_rx_iso / P_tx_eirp)`` already containing
        the carrier phase factor ``exp(-j * 2 * pi * carrier_hz * delay_s)``.
      - ``valid``: boolean mask distinguishing valid rays from padded path slots.
      - ``path_ids``: optional stable identity of the physical path in each slot (same reflector / edge /
        scatterer => same ID in every table of the same scene; ``-1`` = padding). Slots are ordered by delay,
        so slot index alone does NOT identify a path across moving keyframes.
      - ``delay_rate``: optional ``d(delay)/dt`` [s/s] from endpoint and scatterer velocities.
    """

    tx_ids: tuple[str, ...]
    rx_ids: tuple[str, ...]
    carrier_hz: float
    epoch_s: float
    delay_s: np.ndarray  # float64 (n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths)
    coeff: np.ndarray  # complex128 (n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths)
    valid: np.ndarray  # bool (n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths)
    interactions: np.ndarray | None = None
    backend: str = "analytical"
    backend_versions: dict[str, str] = field(default_factory=dict)
    includes_carrier_phase: bool = True
    cache_digest: str = ""
    path_ids: np.ndarray | None = None  # int64 (n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths)
    delay_rate: np.ndarray | None = None  # float64 (n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths)

    def __post_init__(self) -> None:
        """Validate 5D PathTable shapes and positive carrier."""
        if self.delay_s.ndim != 5 or self.coeff.shape != self.delay_s.shape or self.valid.shape != self.delay_s.shape:  # noqa: PLR2004
            raise ValueError(f"PathTable tensors must share 5D shape; got delay={self.delay_s.shape}, coeff={self.coeff.shape}, valid={self.valid.shape}")
        for name, arr in (("path_ids", self.path_ids), ("delay_rate", self.delay_rate)):
            if arr is not None and arr.shape != self.delay_s.shape:
                raise ValueError(f"PathTable {name} must match delay_s shape; got {arr.shape} vs {self.delay_s.shape}")
        if self.carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")

    def link_taps(self, rx_id: str, tx_id: str, *, rx_ant: int = 0, tx_ant: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(valid_delays_s, valid_coeffs)`` for one ``(tx -> rx)`` port pair."""
        r_idx = self.rx_ids.index(rx_id)
        t_idx = self.tx_ids.index(tx_id)
        mask = self.valid[r_idx, rx_ant, t_idx, tx_ant]
        return self.delay_s[r_idx, rx_ant, t_idx, tx_ant, mask], self.coeff[r_idx, rx_ant, t_idx, tx_ant, mask]


class ChannelProvider(Protocol):
    """Contract implemented identically by analytical, measured, and Sionna RT providers."""

    provider_name: str

    def register_effects(self, ledger: EffectLedger) -> None:
        """Claim single-ownership effects on ``ledger``."""
        ...

    def solve(
        self,
        scene: SceneManifest,
        transmitters: Sequence[EndpointPose],
        receivers: Sequence[EndpointPose],
        *,
        carrier_hz: float,
        epoch_s: float = 0.0,
    ) -> PathTable:
        """Compute immutable :class:`PathTable` for all endpoints at ``epoch_s``."""
        ...
