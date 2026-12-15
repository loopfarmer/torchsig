"""Single-ownership physical effect ledger preventing double application of RF effects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

__all__ = [
    "DuplicateEffectError",
    "EffectClaim",
    "EffectKind",
    "EffectLedger",
]


class EffectKind(str, Enum):
    """Distinct physical effects tracked across transmitter, channel, and receiver stages."""

    TX_PROFILE = "tx_profile"
    PATH_LOSS = "path_loss"
    PROPAGATION_DELAY = "propagation_delay"
    CARRIER_PHASE = "carrier_phase"
    DOPPLER = "doppler"
    MULTIPATH = "multipath"
    ANTENNA_PATTERN = "antenna_pattern"
    RX_PRESELECTION = "rx_preselection"
    RX_NOISE = "rx_noise"
    RX_NONLINEARITY = "rx_nonlinearity"
    RX_AGC = "rx_agc"
    RX_CFO = "rx_cfo"
    RX_ADC = "rx_adc"


class DuplicateEffectError(ValueError):
    """Raised when two non-residual providers claim the same physical effect."""


@dataclass(frozen=True)
class EffectClaim:
    """Record declaring which component owns a specific physical effect."""

    effect: EffectKind
    owner: str
    stage: str
    residual: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize claim to JSON/YAML-compatible dict."""
        out = asdict(self)
        out["effect"] = self.effect.value
        return out


class EffectLedger:
    """Enforce single non-residual ownership for every modeled physical effect."""

    def __init__(self) -> None:
        self._claims: dict[EffectKind, list[EffectClaim]] = {}

    def claim(
        self,
        effect: EffectKind | str,
        *,
        owner: str,
        stage: str,
        residual: bool = False,
        notes: str = "",
    ) -> EffectClaim:
        """Register ownership of ``effect``, raising :class:`DuplicateEffectError` on conflict."""
        kind = EffectKind(effect)
        existing = self._claims.get(kind, [])
        if not residual:
            non_residual = [c for c in existing if not c.residual]
            if non_residual:
                prev = non_residual[0]
                raise DuplicateEffectError(
                    f"Effect {kind.value!r} already owned by {prev.owner!r} (stage={prev.stage!r}); "
                    f"refusing duplicate non-residual claim by {owner!r} (stage={stage!r})"
                )
        entry = EffectClaim(effect=kind, owner=owner, stage=stage, residual=residual, notes=notes)
        self._claims.setdefault(kind, []).append(entry)
        return entry

    def claim_many(
        self,
        effects: tuple[EffectKind | str, ...],
        *,
        owner: str,
        stage: str,
        residual: bool = False,
        notes: str = "",
    ) -> list[EffectClaim]:
        """Atomically register multiple effect claims."""
        return [self.claim(e, owner=owner, stage=stage, residual=residual, notes=notes) for e in effects]

    def has_owner(self, effect: EffectKind | str) -> bool:
        """Return True if at least one non-residual owner is recorded for ``effect``."""
        kind = EffectKind(effect)
        return any(not c.residual for c in self._claims.get(kind, []))

    def owners(self, effect: EffectKind | str) -> list[EffectClaim]:
        """Return all recorded claims for ``effect``."""
        return list(self._claims.get(EffectKind(effect), []))

    def merge(self, other: EffectLedger) -> EffectLedger:
        """Return a new merged ledger enforcing single-ownership across both ledgers."""
        merged = EffectLedger()
        for claims in self._claims.values():
            for c in claims:
                merged.claim(c.effect, owner=c.owner, stage=c.stage, residual=c.residual, notes=c.notes)
        for claims in other._claims.values():
            for c in claims:
                merged.claim(c.effect, owner=c.owner, stage=c.stage, residual=c.residual, notes=c.notes)
        return merged

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        """Serialize ledger claims sorted by effect name."""
        return {
            kind.value: [c.to_dict() for c in claims]
            for kind, claims in sorted(self._claims.items(), key=lambda kv: kv[0].value)
        }
