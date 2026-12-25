"""Analytical free-space and planar-reflection channel provider."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, PathTable, SceneManifest
from torchsig.geo.channels.geometric_rt import GeometricRTChannelProvider, _port_vector
from torchsig.sessions.ledger import EffectKind, EffectLedger

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["AnalyticalChannelProvider", "PlanarReflector"]

_ISOLATION_DB = GeometricRTChannelProvider().cross_pol_isolation_db


def _polarization_coupling(tx: str, rx: str) -> complex:
    """Field coupling of two endpoints whose path keeps the ``(h, v)`` components, as on the direct path of ``geometric_rt``."""
    if tx == rx:
        return 1.0 + 0.0j
    return complex(_port_vector(rx, _ISOLATION_DB).conj() @ _port_vector(tx, _ISOLATION_DB))


@dataclass(frozen=True)
class PlanarReflector:
    """Infinite mirror plane in ENU coordinates; it reflects between endpoints on the same side and does not block others.

    The scalar ``reflection_coeff`` applies to the TE and TM fields alike.
    """

    axis: int  # 0=x, 1=y, 2=z
    coordinate_m: float
    reflection_coeff: complex = -0.6 + 0.0j


class AnalyticalChannelProvider:
    """Exact Friis free-space + optional planar image-method reflection channel provider.

    Endpoint polarizations and their isolation (30 dB between orthogonal ones) are those of ``geometric_rt``. Equal TE and TM
    reflection coefficients keep the ``(h, v)`` components at a floor, and at a wall for level paths, so a reflected path has the
    coupling of the direct path. Real surfaces have unequal ones (a metal mirror reverses circular polarization), and tilted
    paths off a wall rotate the field: use ``geometric_rt`` where that matters.
    """

    provider_name = "analytical"

    def __init__(
        self,
        *,
        reflectors: Sequence[PlanarReflector] = (),
        include_los: bool = True,
    ) -> None:
        self.reflectors = tuple(reflectors)
        self.include_los = bool(include_los)

    def register_effects(self, ledger: EffectLedger) -> None:
        """Claim single-ownership propagation effects on ``ledger``."""
        ledger.claim_many(
            (
                EffectKind.PATH_LOSS,
                EffectKind.PROPAGATION_DELAY,
                EffectKind.CARRIER_PHASE,
                EffectKind.MULTIPATH,
                EffectKind.ANTENNA_PATTERN,
            ),
            owner="analytical_channel",
            stage="channel",
        )

    def solve(
        self,
        scene: SceneManifest,
        transmitters: Sequence[EndpointPose],
        receivers: Sequence[EndpointPose],
        *,
        carrier_hz: float,
        epoch_s: float = 0.0,
    ) -> PathTable:
        """Compute exact analytical LOS and planar image paths for all ``(rx, tx)`` pairs."""
        if carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")
        n_rx = len(receivers)
        n_tx = len(transmitters)
        n_paths = (1 if self.include_los else 0) + len(self.reflectors)
        n_paths = max(1, n_paths)

        delays = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=np.float64)
        coeffs = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=np.complex128)
        valid = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=bool)
        interactions = np.zeros((1, n_rx, 1, n_tx, 1, n_paths), dtype=np.int32)

        lam = C_LIGHT_MPS / float(carrier_hz)
        two_pi_fc = 2.0 * math.pi * float(carrier_hz)

        for r_i, rx in enumerate(receivers):
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64)
            for t_i, tx in enumerate(transmitters):
                p_tx = np.asarray(tx.position_enu_m, dtype=np.float64)
                coupling = _polarization_coupling(tx.polarization, rx.polarization)
                slot = 0
                if self.include_los:
                    d = float(np.linalg.norm(p_tx - p_rx))
                    tau = d / C_LIGHT_MPS
                    amp = lam / (4.0 * math.pi * max(1e-6, d))
                    delays[r_i, 0, t_i, 0, slot] = tau
                    coeffs[r_i, 0, t_i, 0, slot] = amp * np.exp(-1j * two_pi_fc * tau)
                    valid[r_i, 0, t_i, 0, slot] = True
                    interactions[0, r_i, 0, t_i, 0, slot] = 0
                    slot += 1

                for refl in self.reflectors:
                    p_img = p_tx.copy()
                    p_img[refl.axis] = 2.0 * float(refl.coordinate_m) - p_img[refl.axis]
                    d_r = float(np.linalg.norm(p_img - p_rx))
                    tau_r = d_r / C_LIGHT_MPS
                    amp_r = (lam / (4.0 * math.pi * max(1e-6, d_r))) * complex(refl.reflection_coeff)
                    delays[r_i, 0, t_i, 0, slot] = tau_r
                    coeffs[r_i, 0, t_i, 0, slot] = amp_r * np.exp(-1j * two_pi_fc * tau_r)
                    valid[r_i, 0, t_i, 0, slot] = (p_tx[refl.axis] - refl.coordinate_m) * (p_rx[refl.axis] - refl.coordinate_m) > 0.0
                    interactions[0, r_i, 0, t_i, 0, slot] = 1
                    slot += 1
                if coupling != 1.0:  # like polarizations keep every bit
                    coeffs[r_i, 0, t_i, 0] *= coupling

        return PathTable(
            tx_ids=tuple(tx.entity_id for tx in transmitters),
            rx_ids=tuple(rx.entity_id for rx in receivers),
            carrier_hz=float(carrier_hz),
            epoch_s=float(epoch_s),
            delay_s=delays,
            coeff=coeffs,
            valid=valid,
            interactions=interactions,
            backend=self.provider_name,
            includes_carrier_phase=True,
            cache_digest=scene.digest,
            # Slots are fixed (LOS, then one per configured reflector), so the slot index IS the identity
            path_ids=np.where(valid, np.arange(delays.shape[-1], dtype=np.int64), -1),
        )
