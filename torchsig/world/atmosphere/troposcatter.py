"""Scatter from atmospheric turbulence beyond the horizon, the usual field of distant VHF/UHF stations on a normal day.

Median loss follows ITU-R P.617-3 section 4.1 (equations 1-5, 13 and 14 at 50 % of the time)::

    L = M + 30 log f + 10 log d + 30 log theta + 20 log(5 + gamma H) + 4.34 gamma h + 0.07 exp(0.055 (Gt + Gr))

with f in MHz, d in km, k a the effective Earth radius, the scatter angle ``theta`` in mrad, ``H = theta d / 4000`` and ``h = theta^2 k a / 8e6`` in km. The formula is
empirical for 0.2 to 4 GHz, usable to 5 GHz; FM broadcasting near 100 MHz lies outside and is extrapolated. Fast fading comes from summing independent drifting scatterers.

The formula was fitted well beyond the horizon and has no meaning at small angles, where ``30 log theta`` lets the loss drop towards that of free
space. :class:`Troposcatter` therefore applies the lower limit of ITU-R P.2001-3 equation (E.13), ``M + 30 log f + 20 log d + 0.573 theta + 20``,
which leaves the field some 45 dB below free space at the horizon and raises the loss by about 1 dB at 200 to 300 km.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from torchsig.sessions.clock import derive_seed
from torchsig.world.contracts import C_LIGHT_MPS, PathTrack
from torchsig.world.frames import ecef_to_lla, enu_rotation, unit
from torchsig.world.orbits.lighttime import light_time

if TYPE_CHECKING:
    from torchsig.world.scene import Receiver, Transmitter, WorldScene

__all__ = ["CLIMATES", "Troposcatter", "troposcatter_loss_db"]

# P.617-3 table 2 (climates 1-6 and sea; names from the earlier editions): meteorological structure M (dB) and atmospheric decay gamma (1/km)
CLIMATES: dict[str, tuple[float, float]] = {
    "equatorial": (39.60, 0.33),
    "continental_subtropical": (29.73, 0.27),
    "maritime_subtropical": (19.30, 0.32),
    "desert": (38.50, 0.27),
    "continental_temperate": (29.73, 0.27),
    "maritime_temperate_land": (33.20, 0.27),
    "maritime_temperate_sea": (26.00, 0.27),
}
_EARTH_M = 6_371_000.0
_MAX_HEIGHT_M = 30_000.0
_SURFACE_N, _N_SCALE_M = 315e-6, 7350.0  # mean global reference refractivity (n - 1) at sea level and its scale height, ITU-R P.453-14 section 2


def troposcatter_loss_db(freq_hz: np.ndarray | float, distance_m: np.ndarray | float, angle_rad: np.ndarray | float, *, climate: str = "continental_temperate", gains_dbi: float = 0.0, effective_radius_m: float = 4.0 / 3.0 * _EARTH_M) -> np.ndarray:
    """Median basic transmission loss (dB) between isotropic antennas, with the coupling loss of antennas of total gain ``gains_dbi``."""
    if climate not in CLIMATES:
        raise ValueError(f"climate must be one of {sorted(CLIMATES)}")
    m, gamma = CLIMATES[climate]
    d, mrad = np.asarray(distance_m, dtype=np.float64) / 1e3, np.asarray(angle_rad, dtype=np.float64) * 1e3
    volume, chord = 1e-3 * mrad * d / 4.0, 1e-6 * mrad**2 * effective_radius_m / 1e3 / 8.0
    layer = 20.0 * np.log10(5.0 + gamma * volume) + 4.34 * gamma * chord
    return m + 30.0 * np.log10(np.asarray(freq_hz) / 1e6) + 10.0 * np.log10(d) + 30.0 * np.log10(mrad) + layer + 0.07 * math.exp(0.055 * gains_dbi)


def _chord(h1: np.ndarray, h2: np.ndarray, arc_m: np.ndarray, radius_m: float) -> np.ndarray:
    """Straight-line distance between two heights over an arc of a sphere."""
    return np.sqrt((h2 - h1) ** 2 + 4.0 * (radius_m + h1) * (radius_m + h2) * np.sin(0.5 * arc_m / radius_m) ** 2)


@dataclass(frozen=True)
class Troposcatter:
    """Scene scatter model for links whose radio horizons do not meet.

    The common volume is sampled by ``paths`` scatterers above the crossing of the two horizon rays, weighted by the
    turbulence spectrum (``theta^(-11/3)``), which gives the delay spread; each drifts vertically with a random velocity of
    standard deviation ``drift_mps``, which gives a Rayleigh-fading, slowly turning signal around the hourly median. Rays are
    straight over an Earth of ``k_factor`` times its radius, and the delay includes the air at the reference refractivity
    of ITU-R P.453 (scene effects do not act on scatter models). Terminal heights are measured from ``surface_height_m``.

    Knots within the radio horizon, or with a terminal above 30 km, get no such path: bending by a constant factor holds in
    the lower atmosphere only (the horizon comes out 1 % too far from 10 km and 4 % from 25 km). Fading is independent
    between links, so receivers metres apart do not share it. At 2 GHz and 220 km the default drift gives 1.6 fades per
    second; P.617-3 quotes measured medians of 0.3 to 0.5 at 2 GHz, but also a few hertz at UHF. The antenna patterns weight
    every scatterer, but as these are spread in elevation only, narrow beams suffer less than the coupling loss of
    :func:`troposcatter_loss_db`.
    """

    surface_height_m: float = 0.0
    climate: str = "continental_temperate"
    paths: int = 12
    drift_mps: float = 5.0
    k_factor: float = 4.0 / 3.0
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate."""
        if self.climate not in CLIMATES or self.paths < 1 or self.drift_mps < 0.0 or self.k_factor <= 0.0:
            raise ValueError(f"need paths >= 1, drift_mps >= 0, k_factor > 0 and climate one of {sorted(CLIMATES)}")

    def _horizon_rays(self, tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Angles (rad) of the two horizon rays above the straight line joining the terminals, ground distance and terminal heights (m)."""
        arc = np.arccos(np.clip(np.sum(unit(tx_ecef) * unit(rx_ecef), axis=-1), -1.0, 1.0)) * _EARTH_M
        h_tx, h_rx = (np.maximum(ecef_to_lla(p)[..., 2] - self.surface_height_m, 0.0) for p in (tx_ecef, rx_ecef))
        radius = self.k_factor * _EARTH_M
        tilt = (h_rx - h_tx) / np.maximum(arc, 1.0)
        return 0.5 * arc / radius - tilt - np.sqrt(2.0 * h_tx / radius), 0.5 * arc / radius + tilt - np.sqrt(2.0 * h_rx / radius), arc, h_tx, h_rx

    def scatter_angle_rad(self, tx_ecef: np.ndarray, rx_ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Angle between the two horizon rays over smooth ground, and the ground distance (m)."""
        at_tx, at_rx, arc, _, _ = self._horizon_rays(tx_ecef, rx_ecef)
        return at_tx + at_rx, arc

    def __call__(self, scene: WorldScene, tx: Transmitter, rx: Receiver, t_s: np.ndarray, carrier_hz: float) -> list[PathTrack]:
        """Drifting scatter paths of one link, one set for every run of knots beyond the horizon."""
        lt = light_time(tx.trajectory, rx.trajectory, t_s)
        at_tx, at_rx, _, h_tx, h_rx = self._horizon_rays(lt.tx_ecef_rx_frame, lt.rx_ecef)
        active = np.concatenate([[False], (at_tx + at_rx > 0.0) & (np.maximum(h_tx, h_rx) + self.surface_height_m <= _MAX_HEIGHT_M), [False]])
        starts, stops = np.flatnonzero(np.diff(active.astype(np.int8))).reshape(-1, 2).T
        runs = [slice(a, b) for a, b in zip(starts, stops, strict=True) if b - a > 1]
        return [scene.with_antennas(tx, rx, track, mirror=False) for n, run in enumerate(runs) for track in self._paths(tx, rx, t_s, run, "" if len(runs) == 1 else f"#{n}", carrier_hz)]

    def _paths(self, tx: Transmitter, rx: Receiver, t_s: np.ndarray, run: slice, suffix: str, carrier_hz: float) -> list[PathTrack]:
        """Paths between isotropic antennas over one run of knots."""
        t = t_s[run]
        lt = light_time(tx.trajectory, rx.trajectory, t)
        at_tx, at_rx, ground, h_tx, h_rx = self._horizon_rays(lt.tx_ecef_rx_frame, lt.rx_ecef)
        angle, radius = at_tx + at_rx, self.k_factor * _EARTH_M
        near_limit = CLIMATES[self.climate][0] + 30.0 * math.log10(carrier_hz / 1e6) + 20.0 * np.log10(ground / 1e3) + 573.0 * angle + 20.0
        loss = np.maximum(troposcatter_loss_db(carrier_hz, ground, angle, climate=self.climate, effective_radius_m=radius), near_limit)
        amplitude = 10.0 ** (-loss / 20.0) / math.sqrt(math.log(2.0))  # the loss is a median, 1.6 dB below the mean of Rayleigh fading
        rng = np.random.default_rng(derive_seed(self.seed, "troposcatter", f"{tx.id}>{rx.id}"))
        # Uniform strata in the angle excess, up to where the spectrum has dropped by 15 dB
        excess = 1.6 * (np.arange(self.paths) + rng.uniform(size=self.paths)) / self.paths
        weight = (1.0 + excess) ** (-11.0 / 3.0)
        field = np.sqrt(weight / weight.sum() / 2.0) * (rng.standard_normal(self.paths) + 1j * rng.standard_normal(self.paths))
        drift = rng.normal(0.0, self.drift_mps, self.paths)
        up_tx, up_rx = (enu_rotation(*ecef_to_lla(p)[:, :2].T)[:, 2] for p in (lt.tx_ecef_rx_frame, lt.rx_ecef))
        # The straight line over the enlarged Earth leaves both ends higher than the true one, and is optically longer.
        lift = 0.5 * ground * (1.0 / _EARTH_M - 1.0 / radius)
        air = _SURFACE_N * math.exp(-self.surface_height_m / _N_SCALE_M) * ground + _chord(h_tx, h_rx, ground, radius) - _chord(h_tx, h_rx, ground, _EARTH_M)
        out = []
        for i, factor in enumerate(1.0 + excess):
            aod = unit(lt.aod_ecef + (factor * at_tx + lift)[:, None] * up_tx)
            aoa = unit(lt.aoa_ecef + (factor * at_rx + lift)[:, None] * up_rx)
            # A broken line leaving the ends at angles a and b above the straight line is longer by a b d / 2; raising its corner by dz adds (a + b) dz
            detour = air + 0.5 * ground * factor**2 * at_tx * at_rx + drift[i] * factor * angle * (t - t_s[0])
            out.append(PathTrack("troposcatter", f"tropo{i}{suffix}", t, lt.delay_s + detour / C_LIGHT_MPS, field[i] * amplitude.astype(np.complex128), aoa_ecef=aoa, aod_ecef=aod))
        return out
