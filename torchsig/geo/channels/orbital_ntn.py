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
EARTH_ROTATION_RAD_S = 7.2921159e-5
_MIN_ELEV_DEG = 0.0
_MAX_ELEV_DEG = 90.0


def curved_earth_slant_range_m(altitude_m: float, elevation_deg: float) -> float:
    """Exact spherical-Earth slant range `d = -R_E sin(el) + sqrt((R_E sin(el))^2 + h^2 + 2 R_E h)`."""
    if altitude_m <= 0.0:
        raise ValueError("altitude_m must be positive")
    if not _MIN_ELEV_DEG <= elevation_deg <= _MAX_ELEV_DEG:
        raise ValueError("elevation_deg must be in [0, 90]")
    sin_el = math.sin(math.radians(float(elevation_deg)))
    r_e = EARTH_RADIUS_M
    h = float(altitude_m)
    return -r_e * sin_el + math.sqrt((r_e * sin_el) ** 2 + h * h + 2.0 * r_e * h)


def _rodrigues_rotate(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate 3D vector ``v`` around unit ``axis`` by ``angle_rad``."""
    if abs(angle_rad) <= 0.0:
        return v
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return v * c + np.cross(axis, v) * s + axis * (float(np.dot(axis, v)) * (1.0 - c))


@dataclass(frozen=True)
class OrbitalLinkSpec:
    """Orbital geometry specification for an NTN satellite/aerial link."""

    altitude_m: float = 550_000.0
    elevation_deg: float = 45.0
    orbital_speed_mps: float = 7_585.0
    heading_rad: float = 0.0
    approach: bool = True
    include_earth_rotation: bool = True
    observer_lat_deg: float = 35.0

    def sat_enu_at(self, epoch_s: float) -> np.ndarray:
        """Return 3D satellite position in observer ENU meters at ``epoch_s`` under circular Keplerian + Earth-rotation motion."""
        r_e = EARTH_RADIUS_M
        r_orb = r_e + float(self.altitude_m)
        el0 = math.radians(float(self.elevation_deg))
        arg = min(1.0, max(-1.0, (r_e / r_orb) * math.cos(el0)))
        psi0 = max(0.0, math.acos(arg) - el0)
        omega_orb = float(self.orbital_speed_mps) / r_orb
        psi_t = (psi0 - omega_orb * float(epoch_s)) if self.approach else (psi0 + omega_orb * float(epoch_s))
        e_h = np.array([math.cos(self.heading_rad), math.sin(self.heading_rad), 0.0], dtype=np.float64)
        e_u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pos_ec = r_orb * (math.sin(psi_t) * e_h + math.cos(psi_t) * e_u)
        if self.include_earth_rotation and abs(float(epoch_s)) > 0.0:
            lat = math.radians(float(self.observer_lat_deg))
            spin_axis = np.array([0.0, math.cos(lat), math.sin(lat)], dtype=np.float64)
            pos_ec = _rodrigues_rotate(pos_ec, spin_axis, -EARTH_ROTATION_RAD_S * float(epoch_s))
        return pos_ec - r_e * e_u

    def elevation_at_deg(self, epoch_s: float = 0.0) -> float:
        """Instantaneous topocentric elevation angle (degrees, signed) at ``epoch_s``."""
        p = self.sat_enu_at(float(epoch_s))
        r = max(1.0, float(np.linalg.norm(p)))
        return math.degrees(math.asin(max(-1.0, min(1.0, float(p[2]) / r))))

    def slant_range_m(self, epoch_s: float = 0.0) -> float:
        """Instantaneous slant range at ``epoch_s`` from circular orbital propagation."""
        if not float(epoch_s):
            return curved_earth_slant_range_m(self.altitude_m, self.elevation_deg)
        p = self.sat_enu_at(float(epoch_s))
        return max(1_000.0, float(np.linalg.norm(p)))

    def radial_velocity_mps(self, epoch_s: float = 0.0) -> float:
        """Exact closing radial velocity ``-d(d_orb)/dt`` (`> 0` means approaching -> positive Doppler shift)."""
        dt = 1e-4
        d_p = float(np.linalg.norm(self.sat_enu_at(float(epoch_s) + dt)))
        d_m = float(np.linalg.norm(self.sat_enu_at(float(epoch_s) - dt)))
        return -(d_p - d_m) / (2.0 * dt)

    def doppler_hz(self, carrier_hz: float, epoch_s: float = 0.0) -> float:
        """Classical first-order carrier Doppler shift ``f_c * v_r(t) / c``."""
        return float(carrier_hz) * (self.radial_velocity_mps(epoch_s=epoch_s) / C_LIGHT_MPS)

    def doppler_rate_hz_s(self, carrier_hz: float, epoch_s: float = 0.0) -> float:
        """Instantaneous Doppler rate ``d(f_D)/dt`` (Hz/s) at ``epoch_s``."""
        dt = 1e-3
        return (self.doppler_hz(carrier_hz, epoch_s + dt) - self.doppler_hz(carrier_hz, epoch_s - dt)) / (2.0 * dt)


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

        # Curved-Earth orbital position & slant range -> single orbital FSPL & propagation delay
        p_sat = self.link.sat_enu_at(float(epoch_s))
        d_orb = max(1_000.0, float(np.linalg.norm(p_sat)))
        amp_orb = lam / (4.0 * math.pi * max(1.0, d_orb))

        for r_i, rx in enumerate(receivers):
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64)
            for t_i, tx in enumerate(transmitters):
                p_tx = np.asarray(tx.position_enu_m, dtype=np.float64)
                p_rel = p_rx - p_tx
                d_eff = max(1_000.0, float(np.linalg.norm(p_sat - p_rel)))
                tau_link = d_eff / C_LIGHT_MPS
                amp_link = lam / (4.0 * math.pi * max(1.0, d_eff))
                if local_tbl is None or ref_tbl is None:
                    # Carrier phase -2*pi*f_c*tau(t) ALREADY encodes exact Doppler without double-counting
                    phase = -two_pi_fc * tau_link
                    delays[r_i, 0, t_i, 0, 0] = tau_link
                    coeffs[r_i, 0, t_i, 0, 0] = amp_link * np.exp(1j * phase)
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
                    tau_total = tau_link + excess_delay
                    # Apply single orbital FSPL times local excess amplitude ratio; carrier phase strictly -2*pi*f_c*tau_link
                    orb_phase = -two_pi_fc * tau_link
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
