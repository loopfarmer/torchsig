"""Curved-Earth orbital / NTN channel propagation provider with optional local excess-path composition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS, ChannelProvider, EndpointPose, PathTable, SceneManifest
from torchsig.sessions.ledger import EffectKind, EffectLedger

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "EARTH_RADIUS_M",
    "OrbitalLinkSpec",
    "OrbitalNTNChannelProvider",
    "curved_earth_slant_range_m",
]

EARTH_RADIUS_M = 6_371_000.0
_MIN_ELEV_DEG = 0.0
_MAX_ELEV_DEG = 90.0


def curved_earth_slant_range_m(altitude_m: float, elevation_deg: float) -> float:
    """Exact spherical-Earth slant range `d = -R_E sin(el) + sqrt((R_E sin(el))^2 + h^2 + 2 R_E h)`."""
    if altitude_m <= 0.0:
        raise ValueError("altitude_m must be positive")
    if not (_MIN_ELEV_DEG <= elevation_deg <= _MAX_ELEV_DEG):
        raise ValueError("elevation_deg must be in [0, 90]")
    sin_el = math.sin(math.radians(float(elevation_deg)))
    r_e = EARTH_RADIUS_M
    h = float(altitude_m)
    return -r_e * sin_el + math.sqrt((r_e * sin_el) ** 2 + h * h + 2.0 * r_e * h)


@dataclass(frozen=True)
class OrbitalLinkSpec:
    """Orbital geometry specification for an NTN satellite/aerial link."""

    altitude_m: float = 550_000.0
    elevation_deg: float = 45.0
    orbital_speed_mps: float = 7_585.0
    heading_rad: float = 0.0
    approach: bool = True

    def slant_range_m(self, epoch_s: float = 0.0) -> float:
        """Instantaneous slant range at ``epoch_s`` including first-order radial motion."""
        d0 = curved_earth_slant_range_m(self.altitude_m, self.elevation_deg)
        vr = self.radial_velocity_mps()
        return max(1_000.0, d0 - vr * float(epoch_s))

    def radial_velocity_mps(self) -> float:
        """Radial closing velocity (`> 0` means approaching -> positive Doppler shift)."""
        cos_el = math.cos(math.radians(float(self.elevation_deg)))
        # Spherical-geometry projection factor R_E / (R_E + h) * cos(el)
        ratio = EARTH_RADIUS_M / (EARTH_RADIUS_M + float(self.altitude_m))
        sign = 1.0 if self.approach else -1.0
        return sign * float(self.orbital_speed_mps) * ratio * cos_el

    def doppler_hz(self, carrier_hz: float) -> float:
        """Classical relativistic/first-order carrier Doppler shift ``f_c * v_r / c``."""
        return float(carrier_hz) * (self.radial_velocity_mps() / C_LIGHT_MPS)


def _los_reference(table: PathTable, r_i: int, t_i: int) -> tuple[float, float]:
    """Return dominant valid LOS `(delay_s, gain_linear)` from a local empty-scene `PathTable`."""
    mask = table.valid[r_i, 0, t_i, 0]
    if not np.any(mask):
        return 0.0, 1.0
    mags = np.abs(table.coeff[r_i, 0, t_i, 0, mask])
    best = int(np.argmax(mags))
    delays = table.delay_s[r_i, 0, t_i, 0, mask]
    return float(delays[best]), max(1e-18, float(mags[best]))


class OrbitalNTNChannelProvider:
    """Curved-Earth orbital LOS + optional local excess-path channel provider without double-counting FSPL."""

    provider_name = "orbital_ntn"

    def __init__(
        self,
        link: OrbitalLinkSpec,
        *,
        local_provider: ChannelProvider | None = None,
        reference_empty_scene: SceneManifest | None = None,
    ) -> None:
        self.link = link
        self.local_provider = local_provider
        self.reference_empty_scene = reference_empty_scene

    def register_effects(self, ledger: EffectLedger) -> None:
        """Claim single-ownership propagation, orbital Doppler, and multipath effects."""
        ledger.claim_many(
            (
                EffectKind.PATH_LOSS,
                EffectKind.PROPAGATION_DELAY,
                EffectKind.CARRIER_PHASE,
                EffectKind.DOPPLER,
                EffectKind.MULTIPATH,
                EffectKind.ANTENNA_PATTERN,
            ),
            owner="orbital_ntn_channel",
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
        """Compute orbital NTN PathTable composing single orbital FSPL/delay/Doppler with local excess paths."""
        if carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")
        n_rx = len(receivers)
        n_tx = len(transmitters)
        lam = C_LIGHT_MPS / float(carrier_hz)
        two_pi_fc = 2.0 * math.pi * float(carrier_hz)
        vr = self.link.radial_velocity_mps()

        local_tbl: PathTable | None = None
        ref_tbl: PathTable | None = None
        if self.local_provider is not None:
            local_tbl = self.local_provider.solve(scene, transmitters, receivers, carrier_hz=carrier_hz, epoch_s=epoch_s)
            ref_scene = self.reference_empty_scene or SceneManifest(
                scene_id=f"{scene.scene_id}_empty_ref",
                origin_lla=scene.origin_lla,
                vertical_datum=scene.vertical_datum,
            )
            ref_tbl = self.local_provider.solve(ref_scene, transmitters, receivers, carrier_hz=carrier_hz, epoch_s=epoch_s)

        n_paths = 1 if local_tbl is None else local_tbl.delay_s.shape[-1]
        delays = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=np.float64)
        coeffs = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=np.complex128)
        valid = np.zeros((n_rx, 1, n_tx, 1, n_paths), dtype=bool)
        interactions = np.zeros((1, n_rx, 1, n_tx, 1, n_paths), dtype=np.int32)

        # Curved-Earth orbital slant range -> single orbital FSPL & propagation delay
        d_orb = self.link.slant_range_m(epoch_s=epoch_s)
        tau_orb = d_orb / C_LIGHT_MPS
        amp_orb = lam / (4.0 * math.pi * max(1.0, d_orb))

        for r_i, rx in enumerate(receivers):
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64)
            # Small local receiver geometric projection delta relative to origin
            el_rad = math.radians(float(self.link.elevation_deg))
            u_sat = np.array([math.cos(el_rad) * math.cos(self.link.heading_rad), math.cos(el_rad) * math.sin(self.link.heading_rad), math.sin(el_rad)])
            for t_i, tx in enumerate(transmitters):
                _ = tx
                if local_tbl is None or ref_tbl is None:
                    d_eff = d_orb - float(np.dot(p_rx, u_sat))
                    tau = d_eff / C_LIGHT_MPS
                    amp = lam / (4.0 * math.pi * max(1.0, d_eff))
                    phase = -two_pi_fc * tau + 2.0 * math.pi * (float(carrier_hz) * vr / C_LIGHT_MPS) * float(epoch_s)
                    delays[r_i, 0, t_i, 0, 0] = tau
                    coeffs[r_i, 0, t_i, 0, 0] = amp * np.exp(1j * phase)
                    valid[r_i, 0, t_i, 0, 0] = True
                    continue

                ref_delay, ref_gain = _los_reference(ref_tbl, r_i, t_i)
                loc_mask = local_tbl.valid[r_i, 0, t_i, 0]
                for p_i in range(n_paths):
                    if not loc_mask[p_i]:
                        continue
                    loc_delay = float(local_tbl.delay_s[r_i, 0, t_i, 0, p_i])
                    loc_coeff = complex(local_tbl.coeff[r_i, 0, t_i, 0, p_i])
                    excess_delay = max(0.0, loc_delay - ref_delay)
                    excess_rel_gain = loc_coeff / ref_gain
                    tau_total = tau_orb + excess_delay
                    # Apply single orbital FSPL times local excess amplitude ratio (never local + orbital FSPL!)
                    # Preserve local phase relative to reference LOS while shifting carrier phase by orbital delay & Doppler
                    orb_phase = -two_pi_fc * tau_orb + 2.0 * math.pi * (float(carrier_hz) * vr / C_LIGHT_MPS) * float(epoch_s)
                    delays[r_i, 0, t_i, 0, p_i] = tau_total
                    coeffs[r_i, 0, t_i, 0, p_i] = amp_orb * excess_rel_gain * np.exp(1j * orb_phase)
                    valid[r_i, 0, t_i, 0, p_i] = True

        return PathTable(
            tx_ids=tuple(t.entity_id for t in transmitters),
            rx_ids=tuple(r.entity_id for r in receivers),
            carrier_hz=float(carrier_hz),
            epoch_s=float(epoch_s),
            delay_s=delays,
            coeff=coeffs,
            valid=valid,
            interactions=interactions if local_tbl is None else local_tbl.interactions,
            backend="orbital_ntn" if local_tbl is None else f"orbital_ntn+{local_tbl.backend}",
            cache_digest=f"{scene.digest[:16]}_{round(self.link.altitude_m)}_{round(self.link.elevation_deg * 10)}_{epoch_s:.6f}",
        )
