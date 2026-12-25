"""Pure-NumPy 3D geometric raytracer implementing the :class:`ChannelProvider` contract.

Models:
  - Direct LOS with vectorized Moller-Trumbore triangle occlusion & AABB pre-filtering.
  - 1st- and optional 2nd-order finite-facet specular reflections with exact coplanar
    plane grouping (no split-quad double counting) and ITU-R P.2040-3 Fresnel TE/TM
    complex reflection coefficients applied to the 3D field vector.
  - Optional dielectric slab transmission through non-opaque walls (1-2 walls).
  - ITU-R P.526 Fresnel-integral diffraction at one edge, or at two edges in succession, of terrain
    ridges and buildings. The direct path passes smoothly through the shadow boundary.

Polarization: an endpoint is ``"H"``, ``"V"``, ``"+45"``, ``"-45"``, ``"RHCP"`` or ``"LHCP"`` in the basis
``h = z x k / |z x k|``, ``v = k x h`` transverse to the propagation direction ``k`` (IEEE handedness, ``exp(+j w t)``).
Antennas have the same polarization in every direction. Diffraction and point scatterers keep the ``(h, v)``
components unchanged; walls are treated as a half space for reflection and as a slab for transmission.

Produces immutable 5D :class:`PathTable` tensors matching :class:`SionnaRTChannelProvider`
conventions (absolute un-normalized ``delay_s``, complex ``coeff`` with carrier phase
``exp(-j * 2 * pi * carrier_hz * delay_s)``, ``valid`` mask, and ``interactions``).
"""

# ruff: noqa: PLR2004 - tolerances and geometric cut-offs are explained where they are used
from __future__ import annotations

import cmath
import hashlib
import importlib.util
import json
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import erfc, fresnel

from torchsig.geo.channels.atmosphere import (
    TroposphereConfig,
    gaseous_and_rain_attenuation_db_per_km,
    rayleigh_roughness_factor,
)
from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, PathTable, SceneManifest
from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider
from torchsig.sessions.ledger import EffectKind, EffectLedger

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "INTERACTION_DIFFRACTION",
    "INTERACTION_DIFFUSE",
    "INTERACTION_LOS",
    "INTERACTION_SPECULAR_1",
    "INTERACTION_SPECULAR_2",
    "INTERACTION_TRANSMISSION",
    "GeometricRTChannelProvider",
    "resolve_rt_provider",
]

_EPS0 = 8.8541878128e-12
_MU0 = 4.0e-7 * math.pi
INTERACTION_DIFFUSE = 5
_ETA0 = math.sqrt(_MU0 / _EPS0)

INTERACTION_LOS = 0
INTERACTION_SPECULAR_1 = 1
INTERACTION_DIFFRACTION = 2
INTERACTION_TRANSMISSION = 3
INTERACTION_SPECULAR_2 = 4

_R2 = math.sqrt(0.5)
# name -> (h, v) of the wanted polarization, (h, v) of the orthogonal one, tilt from horizontal for ITU-R P.838 (45 = circular)
_POLARIZATIONS: dict[str, tuple[tuple[complex, complex], tuple[complex, complex], float]] = {
    "H": ((1.0, 0.0), (0.0, 1.0), 0.0),
    "V": ((0.0, 1.0), (1.0, 0.0), 90.0),
    "+45": ((_R2, _R2), (_R2, -_R2), 45.0),
    "-45": ((_R2, -_R2), (_R2, _R2), 45.0),
    "RHCP": ((_R2, -1j * _R2), (_R2, 1j * _R2), 45.0),
    "LHCP": ((_R2, 1j * _R2), (_R2, -1j * _R2), 45.0),
}
# The direct path keeps the interference of an edge below it until the edge is this many v units clear of the ray:
# full effect up to the first value, none beyond the second (the edge wave is then 13-17 dB down)
_LIT_TAPER_NU = (2.0, 3.0)
# An edge only diffracts if its two faces bend by more than this (length of the sum of the unit vectors into them);
# seams of flat walls do not. A gentler crest of the terrain counts once each endpoint has lost sight of the face on the far side
_MIN_EDGE_BEND = 0.1
_MIN_CREST_BEND = 1e-3
_NUDGE_M = 0.05  # visibility is tested this far off an edge so that the faces which meet there are no obstacle
_MIN_EDGE_DISTANCE_M = 0.5  # edges closer than this to an endpoint are ignored (the knife-edge formula needs a far edge)
_MAX_TESTED_EDGES = 48  # visibility tests per link, in order of increasing detour
_MAX_PAIRED_EDGES = 8  # edges per side tried for a two-edge path


@dataclass
class _TriangleMeshCache:
    """Vectorized flat triangle representation built from a :class:`SceneManifest`."""

    v0: np.ndarray  # (T, 3)
    v1: np.ndarray  # (T, 3)
    v2: np.ndarray  # (T, 3)
    e1: np.ndarray  # (T, 3)
    e2: np.ndarray  # (T, 3)
    normal: np.ndarray  # (T, 3) unit normal (canonical sign)
    plane_d: np.ndarray  # (T,) n . x = plane_d
    aabb_min: np.ndarray  # (T, 3)
    aabb_max: np.ndarray  # (T, 3)
    eps_r: np.ndarray  # (T,)
    sigma: np.ndarray  # (T,)
    thickness: np.ndarray  # (T,)
    plane_id: np.ndarray  # (T,) int32 coplanar group id
    object_id: np.ndarray  # (T,) int32 source plane/object index
    is_terrain: np.ndarray  # (T,) bool
    # Unique coplanar reflector groups
    grp_normal: np.ndarray  # (G, 3)
    grp_d: np.ndarray  # (G,)
    grp_eps_r: np.ndarray  # (G,)
    grp_sigma: np.ndarray  # (G,)
    grp_thickness: np.ndarray  # (G,)
    grp_tri_indices: list[np.ndarray]
    grp_aabb_min: np.ndarray  # (G, 3)
    grp_aabb_max: np.ndarray  # (G, 3)
    grp_area: np.ndarray  # (G,)
    grp_is_terrain: np.ndarray  # (G,) bool
    # Unique mesh edges (for diffraction)
    edge_a: np.ndarray  # (E, 3)
    edge_b: np.ndarray  # (E, 3)
    edge_obj_id: np.ndarray  # (E,) int32
    edge_is_terrain: np.ndarray  # (E,) bool
    edge_in1: np.ndarray  # (E, 3) unit vector from the edge into its first face
    edge_in2: np.ndarray  # (E, 3) unit vector from the edge into its second face (= edge_in1 for a free edge)
    # Optional 2D uniform spatial grid accelerator (active when n_tri >= 128)
    grid_res: int = 0
    grid_xy_min: np.ndarray | None = None
    grid_xy_step: np.ndarray | None = None
    grid_cells: list[list[np.ndarray]] | None = None


def _canonical_normal_and_d(normal: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, float]:
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    n = normal / norm
    # Canonical sign so split triangles on the same geometric plane share the same group key
    for k in range(3):
        if abs(float(n[k])) > 1e-6:
            if n[k] < 0.0:
                n = -n
            break
    d = float(np.dot(n, p0))
    return n, d


def _compile_scene_mesh(scene: SceneManifest) -> _TriangleMeshCache:
    v0_l: list[np.ndarray] = []
    v1_l: list[np.ndarray] = []
    v2_l: list[np.ndarray] = []
    n_l: list[np.ndarray] = []
    d_l: list[float] = []
    eps_l: list[float] = []
    sig_l: list[float] = []
    thk_l: list[float] = []
    pid_l: list[int] = []
    oid_l: list[int] = []
    terr_l: list[bool] = []
    edge_map: dict[tuple[tuple[int, int, int], tuple[int, int, int], int], tuple[np.ndarray, np.ndarray, int, bool, list[tuple[np.ndarray, int]]]] = {}

    plane_groups: dict[tuple[int, int, int, int], int] = {}
    grp_meta: list[tuple[np.ndarray, float, float, float, float]] = []

    def _qpt(p: np.ndarray) -> tuple[int, int, int]:
        return (round(float(p[0]) * 100.0), round(float(p[1]) * 100.0), round(float(p[2]) * 100.0))

    for obj_i, plane in enumerate(scene.planes):
        verts = np.asarray(plane.get("vertices", ()), dtype=np.float64)
        faces = np.asarray(plane.get("faces", ()), dtype=np.int64)
        if verts.size == 0 or faces.size == 0:
            continue
        mat = plane.get("material", {})
        eps_r = max(1.0, float(mat.get("relative_permittivity", 5.0)))
        sigma = max(0.0, float(mat.get("conductivity", 0.03)))
        thickness = max(1e-3, float(mat.get("thickness", 0.25)))
        pname = str(plane.get("name", "")).lower()
        is_terrain = ("terrain" in pname) or ("ridge" in pname) or ("ground" in pname) or ("hill" in pname) or ("valley" in pname)

        for f in faces:
            if f.size < 3:
                continue
            a, b, c = verts[int(f[0])], verts[int(f[1])], verts[int(f[2])]
            raw_n = np.cross(b - a, c - a)
            area2 = float(np.linalg.norm(raw_n))
            if area2 <= 1e-10:
                continue
            u_n, p_d = _canonical_normal_and_d(raw_n, a)
            g_key = (
                round(float(u_n[0]) * 1000.0),
                round(float(u_n[1]) * 1000.0),
                round(float(u_n[2]) * 1000.0),
                round(p_d * 100.0),
            )
            if g_key not in plane_groups:
                plane_groups[g_key] = len(grp_meta)
                grp_meta.append((u_n, p_d, eps_r, sigma, thickness))
            gid = plane_groups[g_key]

            v0_l.append(a)
            v1_l.append(b)
            v2_l.append(c)
            n_l.append(u_n)
            d_l.append(p_d)
            eps_l.append(eps_r)
            sig_l.append(sigma)
            thk_l.append(thickness)
            pid_l.append(gid)
            oid_l.append(obj_i)
            terr_l.append(is_terrain)

            for p_x, p_y, p_z in ((a, b, c), (b, c, a), (c, a, b)):
                qx, qy = _qpt(p_x), _qpt(p_y)
                if qx == qy:
                    continue
                ek = (qx, qy, obj_i) if qx <= qy else (qy, qx, obj_i)
                along = p_y - p_x
                inward = (p_z - p_x) - (float(np.dot(p_z - p_x, along)) / float(np.dot(along, along))) * along
                face = (inward / float(np.linalg.norm(inward)), gid)
                if ek in edge_map:
                    edge_map[ek][4].append(face)
                else:
                    edge_map[ek] = (p_x, p_y, obj_i, is_terrain, [face])

    if not v0_l:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        emptyi = np.zeros(0, dtype=np.int32)
        emptyb = np.zeros(0, dtype=bool)
        return _TriangleMeshCache(
            v0=empty3, v1=empty3, v2=empty3, e1=empty3, e2=empty3,
            normal=empty3, plane_d=empty1, aabb_min=empty3, aabb_max=empty3,
            eps_r=empty1, sigma=empty1, thickness=empty1,
            plane_id=emptyi, object_id=emptyi, is_terrain=emptyb,
            grp_normal=empty3, grp_d=empty1, grp_eps_r=empty1, grp_sigma=empty1, grp_thickness=empty1,
            grp_tri_indices=[], grp_aabb_min=empty3, grp_aabb_max=empty3, grp_area=empty1, grp_is_terrain=emptyb,
            edge_a=empty3, edge_b=empty3, edge_obj_id=emptyi, edge_is_terrain=emptyb,
            edge_in1=empty3, edge_in2=empty3,
        )

    v0 = np.stack(v0_l, axis=0)
    v1 = np.stack(v1_l, axis=0)
    v2 = np.stack(v2_l, axis=0)
    e1 = v1 - v0
    e2 = v2 - v0
    tri_areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    aabb_min = np.minimum(np.minimum(v0, v1), v2)
    aabb_max = np.maximum(np.maximum(v0, v1), v2)
    pid_arr = np.asarray(pid_l, dtype=np.int32)

    n_g = len(grp_meta)
    grp_normal = np.stack([m[0] for m in grp_meta], axis=0)
    grp_d = np.asarray([m[1] for m in grp_meta], dtype=np.float64)
    grp_eps_r = np.asarray([m[2] for m in grp_meta], dtype=np.float64)
    grp_sigma = np.asarray([m[3] for m in grp_meta], dtype=np.float64)
    grp_thickness = np.asarray([m[4] for m in grp_meta], dtype=np.float64)
    is_terrain_arr = np.asarray(terr_l, dtype=bool)
    grp_tri_indices: list[np.ndarray] = []
    grp_aabb_min = np.zeros((n_g, 3), dtype=np.float64)
    grp_aabb_max = np.zeros((n_g, 3), dtype=np.float64)
    grp_area = np.zeros(n_g, dtype=np.float64)
    grp_is_terrain = np.zeros(n_g, dtype=bool)
    for g_i in range(n_g):
        idxs = np.flatnonzero(pid_arr == g_i)
        grp_tri_indices.append(idxs)
        grp_aabb_min[g_i] = np.min(aabb_min[idxs], axis=0)
        grp_aabb_max[g_i] = np.max(aabb_max[idxs], axis=0)
        grp_area[g_i] = float(np.sum(tri_areas[idxs]))
        grp_is_terrain[g_i] = bool(np.all(is_terrain_arr[idxs]))

    edge_vals = list(edge_map.values())
    edge_a = np.stack([ev[0] for ev in edge_vals], axis=0)
    edge_b = np.stack([ev[1] for ev in edge_vals], axis=0)
    edge_obj_id = np.asarray([ev[2] for ev in edge_vals], dtype=np.int32)
    edge_is_terrain = np.asarray([ev[3] for ev in edge_vals], dtype=bool)
    edge_in1 = np.stack([ev[4][0][0] for ev in edge_vals], axis=0)
    edge_in2 = np.stack([ev[4][-1][0] for ev in edge_vals], axis=0)

    # Build 2D spatial grid accelerator on large meshes (DEM terrains / big cities)
    grid_res = 0
    grid_xy_min: np.ndarray | None = None
    grid_xy_step: np.ndarray | None = None
    grid_cells: list[list[np.ndarray]] | None = None
    n_tri_tot = v0.shape[0]
    if n_tri_tot >= 128:
        grid_res = 24
        xy_min = np.min(aabb_min[:, :2], axis=0) - 1.0
        xy_max = np.max(aabb_max[:, :2], axis=0) + 1.0
        xy_span = np.maximum(xy_max - xy_min, 1.0)
        step = xy_span / float(grid_res)
        buckets: list[list[list[int]]] = [[[] for _ in range(grid_res)] for _ in range(grid_res)]
        ix0_a = np.clip(np.floor((aabb_min[:, 0] - xy_min[0]) / step[0]).astype(np.int64), 0, grid_res - 1)
        ix1_a = np.clip(np.floor((aabb_max[:, 0] - xy_min[0]) / step[0]).astype(np.int64), 0, grid_res - 1)
        iy0_a = np.clip(np.floor((aabb_min[:, 1] - xy_min[1]) / step[1]).astype(np.int64), 0, grid_res - 1)
        iy1_a = np.clip(np.floor((aabb_max[:, 1] - xy_min[1]) / step[1]).astype(np.int64), 0, grid_res - 1)
        for ti in range(n_tri_tot):
            for gx in range(int(ix0_a[ti]), int(ix1_a[ti]) + 1):
                for gy in range(int(iy0_a[ti]), int(iy1_a[ti]) + 1):
                    buckets[gx][gy].append(ti)
        grid_cells = [
            [np.asarray(buckets[gx][gy], dtype=np.int32) for gy in range(grid_res)]
            for gx in range(grid_res)
        ]
        grid_xy_min = xy_min
        grid_xy_step = step

    return _TriangleMeshCache(
        v0=v0,
        v1=v1,
        v2=v2,
        e1=e1,
        e2=e2,
        normal=np.stack(n_l, axis=0),
        plane_d=np.asarray(d_l, dtype=np.float64),
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        eps_r=np.asarray(eps_l, dtype=np.float64),
        sigma=np.asarray(sig_l, dtype=np.float64),
        thickness=np.asarray(thk_l, dtype=np.float64),
        plane_id=pid_arr,
        object_id=np.asarray(oid_l, dtype=np.int32),
        is_terrain=is_terrain_arr,
        grp_normal=grp_normal,
        grp_d=grp_d,
        grp_eps_r=grp_eps_r,
        grp_sigma=grp_sigma,
        grp_thickness=grp_thickness,
        grp_tri_indices=grp_tri_indices,
        grp_aabb_min=grp_aabb_min,
        grp_aabb_max=grp_aabb_max,
        grp_area=grp_area,
        grp_is_terrain=grp_is_terrain,
        edge_a=edge_a,
        edge_b=edge_b,
        edge_obj_id=edge_obj_id,
        edge_is_terrain=edge_is_terrain,
        edge_in1=edge_in1,
        edge_in2=edge_in2,
        grid_res=grid_res,
        grid_xy_min=grid_xy_min,
        grid_xy_step=grid_xy_step,
        grid_cells=grid_cells,
    )


def _complex_permittivity(eps_r: float, sigma: float, carrier_hz: float) -> complex:
    omega = 2.0 * math.pi * float(carrier_hz)
    return complex(float(eps_r), -float(sigma) / (omega * _EPS0))


def _fresnel_te_tm(cos_theta: float, eps_r: float, sigma: float, carrier_hz: float) -> tuple[complex, complex]:
    """Half-space reflection coefficients ``(TE, TM)`` of ITU-R P.2040-3 eq. (31)-(32).

    TE has the electric field perpendicular to the plane of incidence. TM refers to field directions ``s x k`` before
    and after reflection, so both tend to -1 at grazing incidence and have opposite signs at normal incidence.
    """
    ct = max(0.0, min(1.0, abs(float(cos_theta))))
    st2 = max(0.0, 1.0 - ct * ct)
    eps_c = _complex_permittivity(eps_r, sigma, carrier_hz)
    root = cmath.sqrt(eps_c - st2)
    r_te = (ct - root) / (ct + root) if abs(ct + root) > 1e-12 else -1.0 + 0.0j
    r_tm = (eps_c * ct - root) / (eps_c * ct + root) if abs(eps_c * ct + root) > 1e-12 else 1.0 + 0.0j
    return r_te, r_tm


def _fresnel_reflection(cos_theta: float, eps_r: float, sigma: float, carrier_hz: float, polarization: str = "H") -> complex:
    """TE (``"H"``) or TM (``"V"``) reflection coefficient; the letters are those of a horizontal surface, not of a wall."""
    r_te, r_tm = _fresnel_te_tm(cos_theta, eps_r, sigma, carrier_hz)
    return {"H": r_te, "V": r_tm}[polarization]


def _slab_te_tm(cos_theta: float, eps_r: float, sigma: float, thickness_m: float, carrier_hz: float) -> tuple[complex, complex]:
    """Transmission coefficients ``(TE, TM)`` through a finite lossy slab between its two faces (ITU-R P.2040-3 eq. 43-44)."""
    if sigma >= 1e3:  # Opaque metallic blocker
        return 0.0 + 0.0j, 0.0 + 0.0j
    ct = max(0.0, min(1.0, abs(float(cos_theta))))
    root = cmath.sqrt(_complex_permittivity(eps_r, sigma, carrier_hz) - (1.0 - ct * ct))
    if root.imag > 0.0:  # attenuate, not amplify, along exp(-j k0 root d)
        root = -root
    one_way = cmath.exp(-2j * math.pi * float(carrier_hz) / C_LIGHT_MPS * float(thickness_m) * root)
    r_te, r_tm = _fresnel_te_tm(ct, eps_r, sigma, carrier_hz)
    out = []
    for r in (r_te, r_tm):
        denom = 1.0 - (r * one_way) ** 2
        out.append((1.0 - r * r) * one_way / denom if abs(denom) > 1e-12 else 0.0 + 0.0j)
    return out[0], out[1]


def _slab_transmission(
    cos_theta: float,
    eps_r: float,
    sigma: float,
    thickness_m: float,
    carrier_hz: float,
    polarization: str = "H",
) -> complex:
    """TE (``"H"``) or TM (``"V"``) slab transmission coefficient, including the phase from face to face."""
    t_te, t_tm = _slab_te_tm(cos_theta, eps_r, sigma, thickness_m, carrier_hz)
    return {"H": t_te, "V": t_tm}[polarization]


def _port_vector(polarization: str, isolation_db: float) -> np.ndarray:
    """Complex ``(h, v)`` response of an antenna whose cross-polar coupling to a like antenna is ``-isolation_db``."""
    name = str(polarization).strip().upper()
    if name not in _POLARIZATIONS:
        raise ValueError(f"Unknown polarization {polarization!r}; expected one of {sorted(_POLARIZATIONS)}")
    co, cross, _ = _POLARIZATIONS[name]
    delta = 0.5 * math.asin(10.0 ** (-isolation_db / 20.0))
    return math.cos(delta) * np.array(co, dtype=np.complex128) + math.sin(delta) * np.array(cross, dtype=np.complex128)


def _hv_basis(k_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit ``(h, v)`` transverse to the propagation direction (``h = y`` for a vertical ray)."""
    n = math.hypot(float(k_dir[0]), float(k_dir[1]))
    h = np.array([-k_dir[1] / n, k_dir[0] / n, 0.0]) if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    return h, np.cross(k_dir, h)


def _split_te_tm(field_vec: np.ndarray, k_dir: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, complex, complex]:
    """TE unit vector ``s`` and the field's ``(TE, TM)`` components along ``s`` and ``s x k_dir``."""
    s = np.cross(k_dir, normal)
    n = float(np.linalg.norm(s))
    s = s / n if n > 1e-9 else _hv_basis(k_dir)[0]
    return s, complex(field_vec @ s), complex(field_vec @ np.cross(s, k_dir))


def _reflect_field(field_vec: np.ndarray, k_in: np.ndarray, normal: np.ndarray, r_te: complex, r_tm: complex) -> tuple[np.ndarray, np.ndarray]:
    """Field vector and direction after specular reflection at a plane."""
    k_out = k_in - 2.0 * float(np.dot(k_in, normal)) * normal
    s, e_te, e_tm = _split_te_tm(field_vec, k_in, normal)
    return r_te * e_te * s + r_tm * e_tm * np.cross(s, k_out), k_out


def _fresnel_edge_gain(nu: float) -> complex:
    """Total field behind a knife edge over the free-space field, ITU-R P.526-15 eq. (27)-(30).

    ``nu > 0``: the edge protrudes above the direct ray. 1 far below it, 0.5 at ``nu = 0``.
    """
    s_v, c_v = fresnel(float(nu))
    return 0.5 * (1.0 + 1.0j) * complex(0.5 - c_v, -(0.5 - s_v))


def _knife_edge_gain(nu: float) -> complex:
    """:func:`_fresnel_edge_gain` for a path delayed by the detour over the edge, whose carrier phase carries ``pi nu^2 / 2``."""
    return _fresnel_edge_gain(nu) * cmath.exp(0.5j * math.pi * nu * nu)


def _double_edge_gain(d_a: float, d_b: float, d_c: float, nu_1: float, nu_2: float, lam: float) -> complex:
    """Field behind two successive parallel edges over free space, with the detour's carrier phase removed.

    Solves the two-screen Kirchhoff integral (the double knife edge of Millington, Hewitt and Immirzi, 1962) by quadrature
    along the path of steepest descent. ``nu_1`` and ``nu_2`` belong to the sub-paths source-edge-edge and edge-edge-receiver;
    either may be negative (an edge just below its sub-path).
    """
    k = 2.0 * math.pi / lam
    # Heights over the line through both edge tips
    h_t = -nu_1 * math.sqrt(0.5 * lam * d_a * d_b / (d_a + d_b)) * (d_a + d_b) / d_b
    h_r = -nu_2 * math.sqrt(0.5 * lam * d_b * d_c / (d_b + d_c)) * (d_b + d_c) / d_b
    d_tot = d_a + d_b + d_c
    s = 8.0 * math.sqrt(d_a / k) * np.linspace(0.0, 1.0, 513) ** 2
    x = s * cmath.exp(-0.25j * math.pi)
    bc = d_b * d_c / (d_b + d_c)
    arg = -(x * d_c + h_r * d_b) / (d_b + d_c) * cmath.sqrt(0.5j * k / bc)
    # Phases relative to the ray over both tips
    integrand = np.exp(-0.5j * k * (x * x - 2.0 * x * h_t) / d_a - 0.5j * k * ((h_r - x) ** 2 / (d_b + d_c) - h_r * h_r / d_c)) * erfc(arg)
    return complex(0.5 * math.sqrt(d_tot / (lam * d_a * (d_b + d_c))) * np.trapezoid(integrand, s))


def _query_grid_candidates(mesh: _TriangleMeshCache, p0: np.ndarray, p1: np.ndarray) -> np.ndarray | None:
    """Walk the 2D uniform grid along segment ``p0 -> p1`` and return unique candidate triangle IDs."""
    if mesh.grid_res <= 0 or mesh.grid_cells is None or mesh.grid_xy_min is None or mesh.grid_xy_step is None:
        return None
    a = (p0[:2] - mesh.grid_xy_min) / mesh.grid_xy_step
    b = (p1[:2] - mesh.grid_xy_min) / mesh.grid_xy_step
    # Cut the segment at every grid line it crosses: each piece lies in one cell, the one that holds its middle
    lines = np.arange(mesh.grid_res + 1, dtype=np.float64)
    cuts = np.concatenate([(lines - a[ax]) / (b[ax] - a[ax]) for ax in (0, 1) if abs(b[ax] - a[ax]) > 1e-12] or [lines[:0]])
    ts = np.concatenate(([0.0], np.sort(cuts[(cuts > 0.0) & (cuts < 1.0)]), [1.0]))
    cells = np.floor(a + (b - a) * (0.5 * (ts[1:] + ts[:-1]))[:, None]).astype(np.int64)
    parts = [mesh.grid_cells[gx][gy] for gx, gy in set(map(tuple, np.clip(cells, 0, mesh.grid_res - 1).tolist()))]
    parts = [ids for ids in parts if ids.size > 0]
    if not parts:
        return np.zeros(0, dtype=np.int32)
    return np.unique(np.concatenate(parts))


def _segment_triangle_hits(
    mesh: _TriangleMeshCache,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    ignore_plane_ids: tuple[int, ...] = (),
    t_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(hit_tri_indices, hit_t)`` for segment ``p0 -> p1`` strictly inside ``(t_eps, 1 - t_eps)`` (Moller-Trumbore)."""
    seg_min = np.minimum(p0, p1) - 1e-6
    seg_max = np.maximum(p0, p1) + 1e-6
    idx = _query_grid_candidates(mesh, p0, p1)
    if idx is None:
        idx = np.arange(mesh.v0.shape[0])
    keep = np.all((mesh.aabb_max[idx] >= seg_min) & (mesh.aabb_min[idx] <= seg_max), axis=1)
    for ip in ignore_plane_ids:
        keep &= mesh.plane_id[idx] != ip
    idx = idx[keep]
    d_vec = p1 - p0
    # Vectorized 3D ray-AABB slab pre-filter before the cross products
    if idx.size > 16:
        b_min = mesh.aabb_min[idx] - 1e-6
        b_max = mesh.aabb_max[idx] + 1e-6
        t_min = np.zeros(idx.size, dtype=np.float64)
        t_max = np.ones(idx.size, dtype=np.float64)
        for ax in np.flatnonzero(np.abs(d_vec) > 1e-12):  # an axis without travel was settled by the box overlap above
            ta = (b_min[:, ax] - p0[ax]) / d_vec[ax]
            tb = (b_max[:, ax] - p0[ax]) / d_vec[ax]
            t_min = np.maximum(t_min, np.minimum(ta, tb))
            t_max = np.minimum(t_max, np.maximum(ta, tb))
        idx = idx[(t_max >= t_min) & (t_max > t_eps) & (t_min < 1.0 - t_eps)]
    if idx.size == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    e1, e2 = mesh.e1[idx], mesh.e2[idx]
    h = np.cross(d_vec, e2)
    det = np.einsum("ij,ij->i", e1, h)
    crossing = np.abs(det) > 1e-12
    inv_det = 1.0 / np.where(crossing, det, 1.0)
    s = p0 - mesh.v0[idx]
    u = inv_det * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv_det * (q @ d_vec)
    t = inv_det * np.einsum("ij,ij->i", e2, q)
    ok = crossing & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7) & (t > t_eps) & (t < 1.0 - t_eps)
    return idx[ok], t[ok]


def _triangle_at_point(mesh: _TriangleMeshCache, grp_id: int, pt: np.ndarray, tol: float = 1e-6) -> int:
    """Index of the triangle of coplanar group ``grp_id`` that contains the coplanar point ``pt``, or -1."""
    gmin = mesh.grp_aabb_min[grp_id] - tol
    gmax = mesh.grp_aabb_max[grp_id] + tol
    if np.any(pt < gmin) or np.any(pt > gmax):
        return -1
    t_idxs = mesh.grp_tri_indices[grp_id]
    v0 = mesh.v0[t_idxs]
    e1 = mesh.e1[t_idxs]
    e2 = mesh.e2[t_idxs]
    vp = pt[None, :] - v0
    d00 = np.einsum("ij,ij->i", e1, e1)
    d01 = np.einsum("ij,ij->i", e1, e2)
    d11 = np.einsum("ij,ij->i", e2, e2)
    d20 = np.einsum("ij,ij->i", vp, e1)
    d21 = np.einsum("ij,ij->i", vp, e2)
    denom = d00 * d11 - d01 * d01
    u = (d11 * d20 - d01 * d21) / denom
    v = (d00 * d21 - d01 * d20) / denom
    inside = np.flatnonzero((u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol))
    return int(t_idxs[inside[0]]) if inside.size else -1


def _edge_detours(mesh: _TriangleMeshCache, edges: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shortest path ``p0 -> edge -> p1`` for each edge index: ``(points (n, 3), detour over the straight line [m], interior)``."""
    a = mesh.edge_a[edges]
    along = mesh.edge_b[edges] - a
    length = np.linalg.norm(along, axis=1)
    along = along / length[:, None]
    z0, z1 = np.einsum("ij,ij->i", p0 - a, along), np.einsum("ij,ij->i", p1 - a, along)
    r0 = np.linalg.norm(p0 - a - z0[:, None] * along, axis=1)
    r1 = np.linalg.norm(p1 - a - z1[:, None] * along, axis=1)
    z = (z0 * r1 + z1 * r0) / np.maximum(r0 + r1, 1e-12)  # equal angles to the edge on both sides (Fermat, Keller cone)
    pts = a + np.clip(z, 0.0, length)[:, None] * along
    detour = np.linalg.norm(pts - p0, axis=1) + np.linalg.norm(pts - p1, axis=1) - float(np.linalg.norm(p1 - p0))
    return pts, np.maximum(detour, 0.0), (z > 0.0) & (z < length)


def _nearest_edge_below(
    mesh: _TriangleMeshCache, p0: np.ndarray, p1: np.ndarray, lam: float, skip_edge: int = -1, slack_m: float = 0.0, earth_radius_m: float | None = None
) -> tuple[float, float, np.ndarray]:
    """Edge just clear of the ray ``p0 -> p1``: ``(v <= 0, weight, point)``; the weight tapers to 0 at ``v = -3``.

    With ``slack_m`` an edge that stands up to that far into the ray counts too and gives ``v > 0``. With ``earth_radius_m``
    the edges are raised by the Earth's bulge between the ends of the ray.
    """
    none = (-_LIT_TAPER_NU[1], 0.0, p0)
    if mesh.edge_a.shape[0] == 0:
        return none
    pts, detour, interior = _edge_detours(mesh, np.arange(mesh.edge_a.shape[0]), p0, p1)
    ends = [np.broadcast_to(p, pts.shape) - pts for p in (p0, p1)]  # as seen from the edge
    if earth_radius_m is not None:
        d0, d1 = (np.hypot(e[:, 0], e[:, 1]) for e in ends)
        pts[:, 2] += d0 * d1 / (2.0 * earth_radius_m)
        for e, d in zip(ends, (d0, d1), strict=True):
            e[:, 2] -= d * d / (2.0 * earth_radius_m)
        detour = np.linalg.norm(pts - p0, axis=1) + np.linalg.norm(pts - p1, axis=1) - _dist(p0, p1)
    ok = interior & (detour < 0.25 * lam * _LIT_TAPER_NU[1] ** 2)
    ok &= (np.linalg.norm(pts - p0, axis=1) > _MIN_EDGE_DISTANCE_M) & (np.linalg.norm(pts - p1, axis=1) > _MIN_EDGE_DISTANCE_M)
    if skip_edge >= 0:
        ok[skip_edge] = False
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return none
    u = (p1 - p0) / float(np.linalg.norm(p1 - p0))
    away = pts[idx] - p0
    away = away - (away @ u)[:, None] * u
    clearance = np.linalg.norm(away, axis=1)
    away /= np.maximum(clearance, 1e-12)[:, None]
    in_1, in_2 = mesh.edge_in1[idx], mesh.edge_in2[idx]
    fall_1, fall_2 = np.einsum("ij,ij->i", in_1, away), np.einsum("ij,ij->i", in_2, away)
    bend = np.linalg.norm(in_1 + in_2, axis=1)
    # Heights of the endpoints over the planes of the two faces; the component of the other face tells which side is outside
    along = mesh.edge_b[idx] - mesh.edge_a[idx]
    n_1, n_2 = np.cross(along, in_1), np.cross(along, in_2)
    n_1, n_2 = n_1 * -np.sign(np.einsum("ij,ij->i", n_1, in_2))[:, None], n_2 * -np.sign(np.einsum("ij,ij->i", n_2, in_1))[:, None]
    hidden = [np.einsum("ij,ij->i", n_1, e[idx]) * np.einsum("ij,ij->i", n_2, e[idx]) < 0.0 for e in ends]
    crest = mesh.edge_is_terrain[idx] & (bend > _MIN_CREST_BEND) & hidden[0] & hidden[1]
    touching = (clearance < 1e-9) & ((bend > _MIN_EDGE_BEND) | crest)
    below = touching | ((fall_1 + fall_2 > _MIN_EDGE_BEND) & (np.minimum(fall_1, fall_2) > -0.5 * _MIN_EDGE_BEND)) | (crest & (fall_1 + fall_2 > 0.0))
    above = (clearance < slack_m) & ((fall_1 + fall_2 < -_MIN_EDGE_BEND) | (crest & (fall_1 + fall_2 < 0.0)))
    nu = np.where(above, 2.0, -2.0) * np.sqrt(detour[idx] / lam)
    if not np.any(below | above):
        return none
    best = int(np.argmax(np.where(below | above, nu, -np.inf)))
    return float(nu[best]), min(1.0, (_LIT_TAPER_NU[1] + float(nu[best])) / (_LIT_TAPER_NU[1] - _LIT_TAPER_NU[0])), pts[idx[best]]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(b - a))


def _path_over_two_edges(
    p0: np.ndarray, q1: np.ndarray, q2: np.ndarray, p1: np.ndarray, lam: float, sign_1: float = 1.0, sign_2: float = 1.0
) -> tuple[float, complex]:
    """``(length [m], gain over free space)`` of ``p0 -> q1 -> q2 -> p1``; a negative sign puts that edge below its sub-path."""
    d_a, d_b, d_c = _dist(p0, q1), _dist(q1, q2), _dist(q2, p1)
    nu_1 = 2.0 * math.sqrt(max(0.0, d_a + d_b - _dist(p0, q2)) / lam)
    nu_2 = 2.0 * math.sqrt(max(0.0, d_b + d_c - _dist(q1, p1)) / lam)
    return d_a + d_b + d_c, _double_edge_gain(d_a, d_b, d_c, math.copysign(nu_1, sign_1), math.copysign(nu_2, sign_2), lam)


def _path_over_one_edge(mesh: _TriangleMeshCache, p0: np.ndarray, q: np.ndarray, p1: np.ndarray, lam: float, edge: int) -> tuple[float, complex]:
    """``(length [m], gain over free space)`` of ``p0 -> q -> p1``, including a second edge just clear of either half."""
    d = _dist(p0, q) + _dist(q, p1)
    gain = _knife_edge_gain(2.0 * math.sqrt(max(0.0, d - _dist(p0, p1)) / lam))
    slack = 1.5 * _NUDGE_M
    near, far = _nearest_edge_below(mesh, p0, q, lam, edge, slack), _nearest_edge_below(mesh, q, p1, lam, edge, slack)
    nu, weight, q2 = max(near, far, key=lambda item: item[0])
    if weight > 0.0:
        d2, gain2 = _path_over_two_edges(p0, q2, q, p1, lam, sign_1=nu) if near[0] > far[0] else _path_over_two_edges(p0, q, q2, p1, lam, sign_2=nu)
        gain += weight * (gain2 * cmath.exp(-2j * math.pi * (d2 - d) / lam) - gain)
    return d, gain


def _diffract_over_objects(
    mesh: _TriangleMeshCache, p_tx: np.ndarray, p_rx: np.ndarray, lam: float, blockers: np.ndarray
) -> tuple[float, complex, list[np.ndarray], tuple[int, ...]] | None:
    """Strongest path over one edge, or else over two, of the blocking objects: ``(length, gain, points, edge ids)``."""
    bend = np.linalg.norm(mesh.edge_in1 + mesh.edge_in2, axis=1)
    edges = np.flatnonzero(np.isin(mesh.edge_obj_id, blockers) & (bend > _MIN_EDGE_BEND))
    if edges.size == 0:
        return None
    outward = -(mesh.edge_in1 + mesh.edge_in2) / np.maximum(bend, 1e-12)[:, None]
    pts, detour, _ = _edge_detours(mesh, edges, p_tx, p_rx)
    off = _NUDGE_M * outward
    from_tx: list[int] = []
    from_rx: list[int] = []
    for i in np.argsort(detour)[:_MAX_TESTED_EDGES]:
        e, q = int(edges[i]), pts[i]
        if min(_dist(p_tx, q), _dist(q, p_rx)) < _MIN_EDGE_DISTANCE_M:
            continue
        ahead = 0.01 * (p_rx - p_tx) / _dist(p_tx, p_rx)
        if _segment_triangle_hits(mesh, q + off[e] - ahead, q + off[e] + ahead)[0].size > 0:
            continue  # a seam inside a larger surface, not a free edge
        seen_tx = _segment_triangle_hits(mesh, p_tx, q + off[e], t_eps=1e-4)[0].size == 0
        seen_rx = _segment_triangle_hits(mesh, q + off[e], p_rx, t_eps=1e-4)[0].size == 0
        if seen_tx and seen_rx:
            d, gain = _path_over_one_edge(mesh, p_tx, q, p_rx, lam, e)
            return d, gain, [q], (e,)
        if seen_tx:
            from_tx.append(e)
        elif seen_rx:
            from_rx.append(e)

    pairs = []
    for e1 in from_tx[:_MAX_PAIRED_EDGES]:
        for e2 in from_rx[:_MAX_PAIRED_EDGES]:
            q2 = p_rx
            for _ in range(3):  # alternate the one-edge solution
                q1 = _edge_detours(mesh, np.array([e1]), p_tx, q2)[0][0]
                q2 = _edge_detours(mesh, np.array([e2]), q1, p_rx)[0][0]
            if min(_dist(p_tx, q1), _dist(q1, q2), _dist(q2, p_rx)) > _MIN_EDGE_DISTANCE_M:
                pairs.append((_dist(p_tx, q1) + _dist(q1, q2) + _dist(q2, p_rx), e1, e2, q1, q2))
    for _, e1, e2, q1, q2 in sorted(pairs, key=lambda item: item[0]):
        hops = ((p_tx, q1 + off[e1]), (q1 + off[e1], q2 + off[e2]), (q2 + off[e2], p_rx))
        if all(_segment_triangle_hits(mesh, a, b, t_eps=1e-4)[0].size == 0 for a, b in hops):
            d, gain = _path_over_two_edges(p_tx, q1, q2, p_rx, lam)
            return d, gain, [q1, q2], (e1, e2)
    return None


def _diffract_over_terrain(
    mesh: _TriangleMeshCache, p_tx: np.ndarray, p_rx: np.ndarray, lam: float, earth_radius_m: float | None, bulge_pt: np.ndarray | None
) -> tuple[float, complex, list[np.ndarray], tuple[int, ...]] | None:
    """Path over the one or two dominant crests of the terrain profile below the ray: ``(length, gain, points, edge ids)``.

    The crests are the vertices of the taut string over the profile. Of more than two, the edge with the largest ``v`` and
    the one with the largest ``v`` on the sub-paths beside it are kept.
    """
    v_xy = p_rx[:2] - p_tx[:2]
    d_xy = float(np.linalg.norm(v_xy))
    if d_xy < 1e-3:
        return None
    edges = np.flatnonzero(mesh.edge_is_terrain)
    a, w = mesh.edge_a[edges], mesh.edge_b[edges] - mesh.edge_a[edges]
    denom = v_xy[0] * w[:, 1] - v_xy[1] * w[:, 0]
    ok = np.abs(denom) > 1e-9
    edges, a, w, denom = edges[ok], a[ok], w[ok], denom[ok]
    d0 = a[:, :2] - p_tx[:2]
    t = (d0[:, 0] * w[:, 1] - d0[:, 1] * w[:, 0]) / denom
    s_e = (d0[:, 0] * v_xy[1] - d0[:, 1] * v_xy[0]) / denom
    ok = (t > 1e-3) & (t < 1.0 - 1e-3) & (s_e >= -1e-6) & (s_e <= 1.0 + 1e-6)
    edges, t = edges[ok], t[ok]
    pts = a[ok] + s_e[ok, None] * w[ok]
    if earth_radius_m is not None:
        pts[:, 2] += t * (1.0 - t) * d_xy * d_xy / (2.0 * earth_radius_m)
    if bulge_pt is not None:
        edges, pts = np.append(edges, -1), np.vstack([pts, bulge_pt])
        t = np.append(t, float(np.dot(bulge_pt[:2] - p_tx[:2], v_xy)) / d_xy**2)
    hull: list[tuple[float, np.ndarray, int]] = [(0.0, p_tx, -1)]
    for i in [*np.argsort(t), -1]:
        new = (1.0, p_rx, -1) if i < 0 else (float(t[i]), pts[i], int(edges[i]))
        while len(hull) > 1:
            (t0, q0, _), (t1, q1, _) = hull[-2:]
            if q1[2] > q0[2] + (new[1][2] - q0[2]) * (t1 - t0) / (new[0] - t0) + 1e-6 and new[0] - t1 > 1e-6:
                break
            hull.pop()
        hull.append(new)
    crests = hull[1:-1]
    if not crests:
        if t.size == 0:
            return None
        i = int(np.argmax(pts[:, 2] - t * (p_rx[2] - p_tx[2])))  # grazing: the highest point just touches the ray
        crests = [(float(t[i]), pts[i], int(edges[i]))]

    def _main(p0: np.ndarray, p1: np.ndarray, items: list[tuple[float, np.ndarray, int]]) -> tuple[float, int]:
        return max(((_dist(p0, q) + _dist(q, p1) - _dist(p0, p1), i) for i, (_, q, _) in enumerate(items)), default=(-1.0, 0))

    m = _main(p_tx, p_rx, crests)[1]
    q_m = crests[m][1]
    left, right = _main(p_tx, q_m, crests[:m]), _main(q_m, p_rx, crests[m + 1 :])
    if max(left[0], right[0]) < 0.0:
        d, gain = _path_over_one_edge(mesh, p_tx, q_m, p_rx, lam, crests[m][2])
        return d, gain, [q_m], (crests[m][2],)
    second = left[1] if left[0] > right[0] else m + 1 + right[1]
    (_, q1, e1), (_, q2, e2) = crests[min(m, second)], crests[max(m, second)]
    d, gain = _path_over_two_edges(p_tx, q1, q2, p_rx, lam)
    return d, gain, [q1, q2], (e1, e2)


def _dir_to_az_el_deg(vec: np.ndarray) -> tuple[float, float]:
    """Convert a unit ENU direction vector to ``(az_deg_east_of_north, el_deg)``."""
    n = float(np.linalg.norm(vec))
    if n < 1e-12:
        return 0.0, 0.0
    u = vec / n
    az = math.degrees(math.atan2(float(u[0]), float(u[1])))
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
    return az, el


def _antenna_amplitude_gain(pattern: str, dir_enu: np.ndarray) -> float:
    """Fast scalar voltage gain for ``EndpointPose.antenna_pattern`` along departure/arrival ray.

    ``dir_enu`` points away from the antenna toward the propagation link / scatterer.
    """
    pat, _, boresight = str(pattern).lower().strip().partition("@")
    n = float(np.linalg.norm(dir_enu))
    gain = 1.0
    if pat in ("", "iso", "isotropic", "omni") or n < 1e-12:
        return gain
    el_rad = math.asin(max(-1.0, min(1.0, float(dir_enu[2]) / n)))
    if pat == "dipole":
        # Vertical half-wave dipole, sin(theta) approximation
        gain = max(0.05, math.cos(el_rad))
    elif pat == "zenith_cone":
        # Zenith-peaked dome/cone pattern (good for sky/GNSS or overhead UAV)
        gain = max(0.08, math.sin(max(0.0, el_rad)) * 0.85 + 0.15)
    elif pat in ("sector_60deg", "hex_panel_db4e"):
        # 60-deg azimuth raised-cosine panel with optional @az_deg suffix (e.g. "hex_panel_db4e@120"); 0 = North (+Y)
        off_rad = math.atan2(float(dir_enu[0]), float(dir_enu[1])) - math.radians(float(boresight or 0.0))
        fb = 0.10 if pat == "sector_60deg" else 0.14  # -20 dB / -17 dB front-to-back
        gain = (fb + (1.0 - fb) * max(0.0, math.cos(off_rad)) ** 3.2) * max(0.15, math.cos(el_rad) ** 1.2)
    else:
        warnings.warn(f"Unknown antenna_pattern {pattern!r}: treated as isotropic", stacklevel=2)
    return gain


def _correlated_shadow_gain_linear(
    scene_digest: str,
    rx_id: str,
    p_tx: np.ndarray,
    std_db: float,
    corr_dist_m: float,
) -> float:
    """Deterministic spatially-correlated log-normal shadow fading via random Fourier features."""
    if std_db <= 0.0:
        return 1.0
    seed_bytes = hashlib.sha256(f"{scene_digest}|{rx_id}|shadow".encode()).digest()[:8]
    seed = int.from_bytes(seed_bytes, "little") & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    n_modes = 16
    scale = 1.0 / max(1.0, float(corr_dist_m))
    k_vecs = rng.standard_normal((n_modes, 3)) * scale
    phases = rng.uniform(0.0, 2.0 * math.pi, size=n_modes)
    val = float(np.sum(np.cos(k_vecs @ np.asarray(p_tx, dtype=np.float64) + phases))) * math.sqrt(2.0 / float(n_modes))
    gain_db = float(std_db) * val
    return 10.0 ** (gain_db / 20.0)


def _stable_path_id(key: tuple[Any, ...]) -> int:
    """Deterministic non-negative int64 identity for a physical path key."""
    return int.from_bytes(hashlib.sha256(repr(key).encode("utf-8")).digest()[:8], "little") >> 1


class GeometricRTChannelProvider:
    """Fast pure-NumPy 3D geometric raytracer compatible with :class:`SionnaRTChannelProvider`.

    ``min_rel_power_db`` drops paths weaker than this relative to the strongest one. The default of -100 dB is the dynamic
    range of a 16-bit converter (98 dB); echoes 60-90 dB below the direct path are what a passive radar works with.
    ``max_paths_per_link`` keeps the strongest paths. ``cross_pol_isolation_db`` is the coupling loss between orthogonally
    polarized endpoints on the direct path; 30 dB is an engineering choice for a good linear antenna, not a standard value.
    """

    provider_name = "geometric_rt"

    def __init__(
        self,
        *,
        max_depth: int = 1,
        include_los: bool = True,
        include_specular: bool = True,
        include_diffraction: bool = True,
        include_transmission: bool = False,
        max_transmission_walls: int = 2,
        max_second_order_planes: int = 16,
        max_specular_planes: int = 48,
        max_paths_per_link: int = 12,
        min_rel_power_db: float = -100.0,
        cross_pol_isolation_db: float = 30.0,
        earth_curvature_k: float | None = None,
        shadow_fading_std_db: float = 0.0,
        shadow_corr_dist_m: float = 25.0,
        atmosphere: TroposphereConfig | None = None,
        surface_roughness_m: float = 0.0,
        enable_lambertian_diffuse: bool = False,
        diffuse_scattering_coeff: float = 0.12,
        max_diffuse_taps: int = 8,
    ) -> None:
        self.max_depth = max(0, int(max_depth))
        self.include_los = bool(include_los)
        self.include_specular = bool(include_specular)
        self.include_diffraction = bool(include_diffraction)
        self.include_transmission = bool(include_transmission)
        self.max_transmission_walls = max(1, int(max_transmission_walls))
        self.max_second_order_planes = max(2, int(max_second_order_planes))
        self.max_specular_planes = max(4, int(max_specular_planes))
        self.max_paths_per_link = max(1, int(max_paths_per_link))
        self.min_rel_power_db = float(min_rel_power_db)
        self.cross_pol_isolation_db = float(cross_pol_isolation_db)
        if self.cross_pol_isolation_db < 0.0:
            raise ValueError("cross_pol_isolation_db must be >= 0")
        self.earth_curvature_k = None if earth_curvature_k is None else float(earth_curvature_k)
        self.shadow_fading_std_db = max(0.0, float(shadow_fading_std_db))
        self.shadow_corr_dist_m = max(1.0, float(shadow_corr_dist_m))
        self.atmosphere = atmosphere
        self.surface_roughness_m = max(0.0, float(surface_roughness_m))
        self.enable_lambertian_diffuse = bool(enable_lambertian_diffuse)
        self.diffuse_scattering_coeff = max(0.0, min(1.0, float(diffuse_scattering_coeff)))
        self.max_diffuse_taps = max(0, int(max_diffuse_taps))
        self._mesh_cache: dict[str, _TriangleMeshCache] = {}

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
            owner=self.provider_name,
            stage="channel",
        )

    def _get_mesh(self, scene: SceneManifest) -> _TriangleMeshCache:
        dig = scene.digest
        if dig not in self._mesh_cache:
            self._mesh_cache[dig] = _compile_scene_mesh(scene)
        return self._mesh_cache[dig]

    @staticmethod
    def _mirror_point(pt: np.ndarray, normal: np.ndarray, plane_d: float) -> np.ndarray:
        signed_dist = float(np.dot(normal, pt)) - plane_d
        return pt - 2.0 * signed_dist * normal

    def _solve_pair_detailed(
        self,
        mesh: _TriangleMeshCache,
        p_tx: np.ndarray,
        p_rx: np.ndarray,
        carrier_hz: float,
        tx_pol: str,
        rx_pol: str,
        tx_pattern: str = "iso",
        rx_pattern: str = "iso",
        shadow_gain: float = 1.0,
        diffuse_scatterers: Sequence[dict[str, Any]] = (),
        epoch_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Solve one (tx -> rx) pair returning full path details.

        Direction sign convention:
          - ``k_tx_dir``: unit vector pointing AWAY from TX along the departing ray.
          - ``k_rx_dir``: unit vector pointing AWAY from RX toward the apparent source / last scatterer
            (so ``_dir_to_az_el_deg(k_rx_dir)`` gives the incoming AOA bearing and elevation).
        """
        lam = C_LIGHT_MPS / carrier_hz
        two_pi_fc = 2.0 * math.pi * carrier_hz
        e_tx = _port_vector(tx_pol, self.cross_pol_isolation_db)
        e_rx = _port_vector(rx_pol, self.cross_pol_isolation_db).conj()
        same_basis = complex(e_rx @ e_tx)  # coupling of a path that keeps the (h, v) components
        atmo_db_per_m = 0.0
        if self.atmosphere is not None:
            tilt = _POLARIZATIONS[str(tx_pol).strip().upper()][2]
            atmo_db_per_m = gaseous_and_rain_attenuation_db_per_km(carrier_hz, self.atmosphere, rain_tilt_deg=tilt) / 1000.0

        def _launch(k_dir: np.ndarray) -> np.ndarray:
            h_u, v_u = _hv_basis(k_dir)
            return e_tx[0] * h_u + e_tx[1] * v_u

        def _receive(field_vec: np.ndarray, k_dir: np.ndarray) -> complex:
            h_u, v_u = _hv_basis(k_dir)
            return complex(e_rx[0] * (field_vec @ h_u) + e_rx[1] * (field_vec @ v_u))

        def _bounce(field_vec: np.ndarray, k_dir: np.ndarray, tri: int) -> tuple[np.ndarray, np.ndarray]:
            n_t = mesh.normal[tri]
            r_te, r_tm = _fresnel_te_tm(float(np.dot(k_dir, n_t)), float(mesh.eps_r[tri]), float(mesh.sigma[tri]), carrier_hz)
            return _reflect_field(field_vec, k_dir, n_t, r_te, r_tm)

        def _smoothness(k_dir: np.ndarray, tri: int) -> float:
            return rayleigh_roughness_factor(float(np.dot(k_dir, mesh.normal[tri])), self.surface_roughness_m, carrier_hz)

        # Delay, coefficient, interaction, hit point, departure and arrival directions, planes, path id, scatterer delay rate
        raw_paths: list[tuple[float, complex, int, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...], int, float]] = []
        d_los = float(np.linalg.norm(p_rx - p_tx))
        if d_los < 1e-6:
            az0, el0 = 0.0, 0.0
            return [{
                "delay_s": 0.0,
                "coeff": 1.0 + 0.0j,
                "interaction": INTERACTION_LOS,
                "hit_point_enu_m": (float(p_tx[0]), float(p_tx[1]), float(p_tx[2])),
                "plane_ids": (),
                "aoa_az_deg": az0,
                "aoa_el_deg": el0,
                "aod_az_deg": az0,
                "aod_el_deg": el0,
                "path_id": _stable_path_id((INTERACTION_LOS,)),
                "scatterer_delay_rate": 0.0,
                "departure_enu": (0.0, 1.0, 0.0),
                "arrival_enu": (0.0, 1.0, 0.0),
            }]

        u_tx_to_rx = (p_rx - p_tx) / d_los
        u_rx_to_tx = -u_tx_to_rx

        def _push(
            tau_v: float,
            coef_v: complex,
            kind_v: int,
            hp_v: np.ndarray,
            k_tx: np.ndarray,
            k_rx: np.ndarray,
            pids: tuple[int, ...],
            key: tuple[Any, ...] = (),
            sc_rate: float = 0.0,
        ) -> None:
            g_ant = _antenna_amplitude_gain(tx_pattern, k_tx) * _antenna_amplitude_gain(rx_pattern, k_rx)
            g_atmo = 10.0 ** (-atmo_db_per_m * float(tau_v) * C_LIGHT_MPS / 20.0)
            raw_paths.append((tau_v, coef_v * g_ant * g_atmo, kind_v, hp_v, k_tx, k_rx, pids, _stable_path_id((kind_v, *pids, *key)), sc_rate))

        # Optional 4/3-Earth bulge check over multi-km baselines (k_e * R_earth)
        re_m = (self.earth_curvature_k * 6_371_000.0) if (self.earth_curvature_k is not None and self.earth_curvature_k > 0.0) else None
        hit_idx, hit_t = _segment_triangle_hits(mesh, p_tx, p_rx)
        los_blocked = hit_idx.size > 0
        curved_bulge_pt: np.ndarray | None = None
        if re_m is not None and d_los > 500.0:
            d_xy = float(np.linalg.norm(p_rx[:2] - p_tx[:2]))
            if d_xy > 500.0 and mesh.edge_a.shape[0] > 0:
                t_samp = np.linspace(0.05, 0.95, 25)
                pts_xy = p_tx[:2][None, :] + t_samp[:, None] * (p_rx[:2] - p_tx[:2])[None, :]
                z_los = p_tx[2] + t_samp * (p_rx[2] - p_tx[2])
                bulge = (t_samp * (1.0 - t_samp) * d_xy * d_xy) / (2.0 * re_m)
                max_h_over = -1e18
                max_pt: np.ndarray | None = None
                z_lo_m = float(np.min(mesh.v0[:, 2])) - 50.0
                z_hi_m = float(np.max(mesh.v0[:, 2])) + 50.0
                for si in range(t_samp.size):
                    px_s, py_s = float(pts_xy[si, 0]), float(pts_xy[si, 1])
                    p_top = np.array([px_s, py_s, z_hi_m], dtype=np.float64)
                    p_bot = np.array([px_s, py_s, z_lo_m], dtype=np.float64)
                    ti_s, tt_s = _segment_triangle_hits(mesh, p_top, p_bot)
                    if ti_s.size > 0:
                        z_terr = float(np.max(z_hi_m + tt_s * (z_lo_m - z_hi_m)))
                        h_over = (z_terr + float(bulge[si])) - float(z_los[si])
                        if h_over > max_h_over:
                            max_h_over = h_over
                            max_pt = np.array([px_s, py_s, z_terr + float(bulge[si])], dtype=np.float64)
                if max_h_over > 0.0 and max_pt is not None:
                    los_blocked = True
                    curved_bulge_pt = max_pt
                elif not los_blocked:  # a crest between two samples may still stand in the way
                    nu, _, crest_pt = _nearest_edge_below(mesh, p_tx, p_rx, lam, slack_m=d_xy * d_xy / (8.0 * re_m), earth_radius_m=re_m)
                    if nu > 0.0:
                        los_blocked = True
                        curved_bulge_pt = crest_pt

        # 1. Direct LOS or dielectric slab transmission
        if self.include_los and not los_blocked:
            tau = d_los / C_LIGHT_MPS
            amp = same_basis * lam / (4.0 * math.pi * d_los)
            if self.include_diffraction:
                nu, weight, _ = _nearest_edge_below(mesh, p_tx, p_rx, lam, earth_radius_m=re_m)
                amp *= 1.0 + weight * (_fresnel_edge_gain(nu) - 1.0)
            _push(tau, amp * cmath.exp(-1j * two_pi_fc * tau), INTERACTION_LOS, 0.5 * (p_tx + p_rx), u_tx_to_rx, u_rx_to_tx, ())
        elif self.include_transmission and los_blocked and not np.any(mesh.is_terrain[hit_idx]):
            wall_tris: list[int] = []
            exit_t: dict[int, float] = {}  # object -> where the ray has left the slab entered last
            for oi in np.argsort(hit_t):
                ti, obj_id = int(hit_idx[oi]), int(mesh.object_id[hit_idx[oi]])
                if float(hit_t[oi]) <= exit_t.get(obj_id, -1.0):
                    continue  # second triangle of a split face, or the back of a wall modelled as a box
                cos_th = abs(float(np.dot(mesh.normal[ti], u_tx_to_rx)))
                exit_t[obj_id] = float(hit_t[oi]) + (1.01 * float(mesh.thickness[ti]) / max(cos_th, 0.05) + 1e-6) / d_los
                wall_tris.append(ti)
            if wall_tris and len(wall_tris) <= self.max_transmission_walls:
                field_t = _launch(u_tx_to_rx)
                extra_m = 0.0
                phase = 0.0
                for ti in wall_tris:
                    n_w, d_w = mesh.normal[ti], float(mesh.thickness[ti])
                    cos_th = abs(float(np.dot(n_w, u_tx_to_rx)))
                    t_te, t_tm = _slab_te_tm(cos_th, float(mesh.eps_r[ti]), float(mesh.sigma[ti]), d_w, carrier_hz)
                    s_w, e_te, e_tm = _split_te_tm(field_t, u_tx_to_rx, n_w)
                    field_t = t_te * e_te * s_w + t_tm * e_tm * np.cross(s_w, u_tx_to_rx)
                    root = cmath.sqrt(_complex_permittivity(float(mesh.eps_r[ti]), float(mesh.sigma[ti]), carrier_hz) - (1.0 - cos_th**2))
                    extra_m += d_w * (root.real - cos_th)
                    phase += 2.0 * math.pi * d_w * cos_th / lam  # the slab coefficient already carries the phase inside the wall
                amp = lam / (4.0 * math.pi * d_los) * _receive(field_t, u_tx_to_rx) * cmath.exp(1j * phase)
                if float(np.linalg.norm(field_t)) > 1e-6:
                    _push((d_los + extra_m) / C_LIGHT_MPS, amp * cmath.exp(-1j * two_pi_fc * d_los / C_LIGHT_MPS), INTERACTION_TRANSMISSION, 0.5 * (p_tx + p_rx), u_tx_to_rx, u_rx_to_tx, tuple(int(mesh.plane_id[ti]) for ti in wall_tris))

        # 2. 1st-order finite-facet specular reflections
        n_grp = mesh.grp_normal.shape[0]
        if self.include_specular and self.max_depth >= 1 and n_grp > 0:
            if n_grp > 80:
                mid = 0.5 * (p_tx + p_rx)
                grp_c = 0.5 * (mesh.grp_aabb_min + mesh.grp_aabb_max)
                gd = np.linalg.norm(grp_c - mid[None, :], axis=1)
                in_rng = np.flatnonzero(gd <= max(200.0, 1.2 * d_los))
                if in_rng.size == 0:
                    in_rng = np.arange(n_grp)
                score = gd[in_rng] / np.maximum(np.sqrt(mesh.grp_area[in_rng]), 1.0)
                is_terr_r = mesh.grp_is_terrain[in_rng]
                nt_idx = in_rng[~is_terr_r]
                tr_idx = in_rng[is_terr_r]
                nt_ord = nt_idx[np.argsort(score[~is_terr_r])] if nt_idx.size > 0 else nt_idx
                tr_ord = tr_idx[np.argsort(score[is_terr_r])] if tr_idx.size > 0 else tr_idx
                budget = self.max_specular_planes
                tr_res = min(8, int(tr_idx.size))
                nt_keep = nt_ord[: max(1, budget - tr_res)]
                tr_keep = tr_ord[: max(0, budget - int(nt_keep.size))]
                spec_groups = np.concatenate((nt_keep, tr_keep)) if (nt_keep.size > 0 and tr_keep.size > 0) else (nt_keep if nt_keep.size > 0 else tr_keep)
            else:
                spec_groups = range(n_grp)
            spec_arr = np.asarray(spec_groups, dtype=np.int64) if not isinstance(spec_groups, np.ndarray) else spec_groups
            if spec_arr.size > 0:
                # Vectorized same-side check, mirror projection, plane hit & AABB slab pre-filter!
                n_all = mesh.grp_normal[spec_arr]
                d_all = mesh.grp_d[spec_arr]
                s_tx_a = n_all @ p_tx - d_all
                s_rx_a = n_all @ p_rx - d_all
                same_side = (s_tx_a * s_rx_a) > 1e-12
                spec_arr = spec_arr[same_side]
                if spec_arr.size > 0:
                    n_s = mesh.grp_normal[spec_arr]
                    d_s = mesh.grp_d[spec_arr]
                    st_s = s_tx_a[same_side]
                    p_img_s = p_tx[None, :] - 2.0 * st_s[:, None] * n_s
                    vec_s = p_rx[None, :] - p_img_s
                    den_s = np.einsum("ij,ij->i", n_s, vec_s)
                    valid_d = np.abs(den_s) >= 1e-12
                    t_s = np.zeros(spec_arr.size, dtype=np.float64)
                    t_s[valid_d] = (d_s[valid_d] - np.einsum("ij,ij->i", n_s[valid_d], p_img_s[valid_d])) / den_s[valid_d]
                    valid_t = valid_d & (t_s > 1e-6) & (t_s < 1.0 - 1e-6)
                    if np.any(valid_t):
                        spec_arr = spec_arr[valid_t]
                        p_img_s = p_img_s[valid_t]
                        p_hit_s = p_img_s + t_s[valid_t, None] * vec_s[valid_t]
                        in_box = np.all(
                            (p_hit_s >= (mesh.grp_aabb_min[spec_arr] - 1e-5))
                            & (p_hit_s <= (mesh.grp_aabb_max[spec_arr] + 1e-5)),
                            axis=1,
                        )
                        spec_arr = spec_arr[in_box]
                        p_img_s = p_img_s[in_box]
                        p_hit_s = p_hit_s[in_box]
                        n_s = n_s[valid_t][in_box]
                    else:
                        spec_arr = np.zeros(0, dtype=np.int64)
                        p_img_s = np.zeros((0, 3), dtype=np.float64)
                        p_hit_s = np.zeros((0, 3), dtype=np.float64)
                        n_s = np.zeros((0, 3), dtype=np.float64)
            else:
                p_img_s = np.zeros((0, 3), dtype=np.float64)
                p_hit_s = np.zeros((0, 3), dtype=np.float64)
                n_s = np.zeros((0, 3), dtype=np.float64)

            for row_i, g_i in enumerate(spec_arr):
                g_i = int(g_i)
                n_g = n_s[row_i]
                p_img = p_img_s[row_i]
                p_hit = p_hit_s[row_i]
                tri = _triangle_at_point(mesh, g_i, p_hit)
                if tri < 0:
                    continue
                h1, _ = _segment_triangle_hits(mesh, p_tx, p_hit, ignore_plane_ids=(g_i,))
                if h1.size > 0:
                    continue
                h2, _ = _segment_triangle_hits(mesh, p_hit, p_rx, ignore_plane_ids=(g_i,))
                if h2.size > 0:
                    continue
                d_ref = float(np.linalg.norm(p_rx - p_img))
                tau_r = d_ref / C_LIGHT_MPS
                k_tx_r = (p_hit - p_tx) / max(1e-9, float(np.linalg.norm(p_hit - p_tx)))
                k_rx_r = (p_hit - p_rx) / max(1e-9, float(np.linalg.norm(p_hit - p_rx)))
                cos_th = abs(float(np.dot(k_tx_r, n_g)))
                r_coeff = _receive(*_bounce(_launch(k_tx_r), k_tx_r, tri))
                rho_s = _smoothness(k_tx_r, tri)
                amp_r = (lam / (4.0 * math.pi * max(1e-6, d_ref))) * r_coeff * rho_s
                _push(tau_r, amp_r * cmath.exp(-1j * two_pi_fc * tau_r), INTERACTION_SPECULAR_1, p_hit, k_tx_r, k_rx_r, (g_i,))
                # Optional deterministic Lambertian diffuse scatter component around rough specular facet
                if self.enable_lambertian_diffuse and self.diffuse_scattering_coeff > 0.0 and self.max_diffuse_taps > 0:
                    d_diff_off = max(0.35, min(4.0, 0.08 * math.sqrt(float(mesh.grp_area[g_i]))))
                    tau_df = tau_r + d_diff_off / C_LIGHT_MPS
                    s_amp = self.diffuse_scattering_coeff * math.sqrt(max(0.0, 1.0 - rho_s * rho_s) + 0.08) * max(0.15, cos_th)
                    amp_df = (lam / (4.0 * math.pi * max(1e-6, d_ref + d_diff_off))) * r_coeff * s_amp
                    _push(tau_df, amp_df * cmath.exp(-1j * two_pi_fc * tau_df), INTERACTION_DIFFUSE, p_hit, k_tx_r, k_rx_r, (g_i,), key=("facet",))

        # 3. Optional 2nd-order finite-facet specular reflections (with fast same-side pre-culling)
        if self.include_specular and self.max_depth >= 2 and n_grp >= 2:
            mid = 0.5 * (p_tx + p_rx)
            grp_centers = 0.5 * (mesh.grp_aabb_min + mesh.grp_aabb_max)
            grp_dist = np.linalg.norm(grp_centers - mid[None, :], axis=1)
            score = grp_dist / np.maximum(np.sqrt(mesh.grp_area), 1.0)
            budget2 = min(n_grp, self.max_second_order_planes)
            nt_idx2 = np.flatnonzero(~mesh.grp_is_terrain)
            tr_idx2 = np.flatnonzero(mesh.grp_is_terrain)
            nt_ord2 = nt_idx2[np.argsort(score[nt_idx2])] if nt_idx2.size > 0 else nt_idx2
            tr_ord2 = tr_idx2[np.argsort(score[tr_idx2])] if tr_idx2.size > 0 else tr_idx2
            tr_res2 = min(8, int(tr_idx2.size))
            nt_keep2 = nt_ord2[: max(1, budget2 - tr_res2)]
            tr_keep2 = tr_ord2[: max(0, budget2 - int(nt_keep2.size))]
            cand_g = np.concatenate((nt_keep2, tr_keep2)) if (nt_keep2.size > 0 and tr_keep2.size > 0) else (nt_keep2 if nt_keep2.size > 0 else tr_keep2)
            s_tx_all = mesh.grp_normal[cand_g] @ p_tx - mesh.grp_d[cand_g]
            s_rx_all = mesh.grp_normal[cand_g] @ p_rx - mesh.grp_d[cand_g]
            for ii, ga in enumerate(cand_g):
                ga_i = int(ga)
                n_a = mesh.grp_normal[ga_i]
                d_a = float(mesh.grp_d[ga_i])
                s_tx_a = float(s_tx_all[ii])
                if abs(s_tx_a) <= 1e-6:
                    continue
                p_tx_a = p_tx - 2.0 * s_tx_a * n_a
                for jj, gb in enumerate(cand_g):
                    gb_i = int(gb)
                    if gb_i == ga_i:
                        continue
                    s_rx_b = float(s_rx_all[jj])
                    if abs(s_rx_b) <= 1e-6:
                        continue
                    n_b = mesh.grp_normal[gb_i]
                    d_b = float(mesh.grp_d[gb_i])
                    # Fast plane-center same-side pre-cull before expensive mirror/triangle intersection
                    s_gb_to_a = float(np.dot(n_a, grp_centers[gb_i])) - d_a
                    if math.copysign(1.0, s_tx_a) * s_gb_to_a <= -0.5 * float(np.linalg.norm(mesh.grp_aabb_max[gb_i] - mesh.grp_aabb_min[gb_i])):
                        continue
                    p_tx_ab = self._mirror_point(p_tx_a, n_b, d_b)
                    vec_b = p_rx - p_tx_ab
                    den_b = float(np.dot(n_b, vec_b))
                    if abs(den_b) < 1e-12:
                        continue
                    tb = (d_b - float(np.dot(n_b, p_tx_ab))) / den_b
                    if not (1e-6 < tb < 1.0 - 1e-6):
                        continue
                    p_b = p_tx_ab + tb * vec_b
                    tri_b = _triangle_at_point(mesh, gb_i, p_b)
                    if tri_b < 0:
                        continue
                    vec_a = p_b - p_tx_a
                    den_a = float(np.dot(n_a, vec_a))
                    if abs(den_a) < 1e-12:
                        continue
                    ta = (d_a - float(np.dot(n_a, p_tx_a))) / den_a
                    if not (1e-6 < ta < 1.0 - 1e-6):
                        continue
                    p_a = p_tx_a + ta * vec_a
                    tri_a = _triangle_at_point(mesh, ga_i, p_a)
                    if tri_a < 0:
                        continue
                    if s_tx_a * (float(np.dot(n_a, p_b)) - d_a) <= 1e-12:
                        continue
                    if (float(np.dot(n_b, p_a)) - d_b) * s_rx_b <= 1e-12:
                        continue
                    if _segment_triangle_hits(mesh, p_tx, p_a, ignore_plane_ids=(ga_i,))[0].size > 0:
                        continue
                    if _segment_triangle_hits(mesh, p_a, p_b, ignore_plane_ids=(ga_i, gb_i))[0].size > 0:
                        continue
                    if _segment_triangle_hits(mesh, p_b, p_rx, ignore_plane_ids=(gb_i,))[0].size > 0:
                        continue
                    d_2 = float(np.linalg.norm(p_a - p_tx) + np.linalg.norm(p_b - p_a) + np.linalg.norm(p_rx - p_b))
                    tau_2 = d_2 / C_LIGHT_MPS
                    inc_a = (p_a - p_tx) / max(1e-9, float(np.linalg.norm(p_a - p_tx)))
                    k_rx_2 = (p_b - p_rx) / max(1e-9, float(np.linalg.norm(p_b - p_rx)))
                    field_a, k_ab = _bounce(_launch(inc_a), inc_a, tri_a)
                    r_ab = _receive(*_bounce(field_a, k_ab, tri_b)) * _smoothness(inc_a, tri_a) * _smoothness(k_ab, tri_b)
                    amp_2 = (lam / (4.0 * math.pi * max(1e-6, d_2))) * r_ab
                    _push(tau_2, amp_2 * cmath.exp(-1j * two_pi_fc * tau_2), INTERACTION_SPECULAR_2, 0.5 * (p_a + p_b), inc_a, k_rx_2, (ga_i, gb_i))

        # 4. Diffraction over the obstacles in front of the direct path
        if self.include_diffraction and los_blocked:
            found = None
            solid = hit_idx[~mesh.is_terrain[hit_idx]]
            if solid.size > 0 and curved_bulge_pt is None:
                found = _diffract_over_objects(mesh, p_tx, p_rx, lam, np.unique(mesh.object_id[solid]))
            if found is None and (curved_bulge_pt is not None or solid.size < hit_idx.size):
                found = _diffract_over_terrain(mesh, p_tx, p_rx, lam, re_m, curved_bulge_pt)
            if found is not None:
                d_diff, gain, q_pts, edge_ids = found
                tau_d = d_diff / C_LIGHT_MPS
                amp_d = same_basis * gain * lam / (4.0 * math.pi * d_los)
                k_tx_d, k_rx_d = (q_pts[0] - p_tx) / _dist(p_tx, q_pts[0]), (q_pts[-1] - p_rx) / _dist(p_rx, q_pts[-1])
                _push(tau_d, amp_d * cmath.exp(-1j * two_pi_fc * tau_d), INTERACTION_DIFFRACTION, q_pts[0], k_tx_d, k_rx_d, (), key=("edge", *edge_ids))

        # 5. Bistatic point/diffuse clutter & optional moving scatterers
        if diffuse_scatterers:
            ep_f = float(epoch_s)
            denom_4pi = (4.0 * math.pi) ** 1.5
            for sc_i, sc in enumerate(diffuse_scatterers):
                p_sc0 = np.asarray(sc.get("pos_enu_m", (0.0, 0.0, 0.0)), dtype=np.float64)
                v_sc = np.asarray(sc.get("vel_enu_mps", (0.0, 0.0, 0.0)), dtype=np.float64)
                p_sc = p_sc0 + v_sc * ep_f
                rcs_m2 = max(1e-4, float(sc.get("rcs_m2", 2.0)))
                d1 = float(np.linalg.norm(p_sc - p_tx))
                d2 = float(np.linalg.norm(p_rx - p_sc))
                if d1 < 0.25 or d2 < 0.25:
                    continue
                if _segment_triangle_hits(mesh, p_tx, p_sc, t_eps=1e-3)[0].size > 0:
                    continue
                if _segment_triangle_hits(mesh, p_sc, p_rx, t_eps=1e-3)[0].size > 0:
                    continue
                tau_sc = (d1 + d2) / C_LIGHT_MPS
                amp_sc = same_basis * (lam / (denom_4pi * max(1.0, d1 * d2))) * math.sqrt(rcs_m2)
                k_tx_s = (p_sc - p_tx) / d1
                k_rx_s = (p_sc - p_rx) / d2
                _push(tau_sc, amp_sc * cmath.exp(-1j * two_pi_fc * tau_sc), INTERACTION_DIFFUSE, p_sc, k_tx_s, k_rx_s, (),
                      key=("scatterer", sc_i), sc_rate=float(np.dot(v_sc, k_tx_s + k_rx_s)) / C_LIGHT_MPS)

        if not raw_paths:
            return []

        dedup: list[tuple[float, complex, int, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...], int, float]] = []
        for item in raw_paths:
            tau_p, _coef_p, kind_p, hp = item[0], item[1], item[2], item[3]
            dup = False
            for existing in dedup:
                if existing[2] == kind_p and abs(existing[0] - tau_p) < 1e-11 and float(np.linalg.norm(existing[3] - hp)) < 1e-2:
                    dup = True
                    break
            if not dup:
                dedup.append(item)

        max_pwr = max(abs(p[1]) ** 2 for p in dedup)
        min_pwr = max_pwr * (10.0 ** (self.min_rel_power_db / 10.0))
        los_items = [p for p in dedup if p[2] == INTERACTION_LOS]
        non_los = [p for p in dedup if p[2] != INTERACTION_LOS and (abs(p[1]) ** 2) >= min_pwr]
        non_los.sort(key=lambda p: abs(p[1]) ** 2, reverse=True)
        selected = los_items + non_los[: max(0, self.max_paths_per_link - len(los_items))]
        selected.sort(key=lambda p: p[0])

        out: list[dict[str, Any]] = []
        for tau_p, coef_p, kind_p, hp, k_tx, k_rx, pids, path_id, sc_rate in selected:
            aoa_az, aoa_el = _dir_to_az_el_deg(k_rx)
            aod_az, aod_el = _dir_to_az_el_deg(k_tx)
            out.append({
                "delay_s": float(tau_p),
                "coeff": complex(coef_p * shadow_gain),
                "interaction": int(kind_p),
                "hit_point_enu_m": (float(hp[0]), float(hp[1]), float(hp[2])),
                "plane_ids": tuple(int(v) for v in pids),
                "aoa_az_deg": round(float(aoa_az), 3),
                "aoa_el_deg": round(float(aoa_el), 3),
                "aod_az_deg": round(float(aod_az), 3),
                "aod_el_deg": round(float(aod_el), 3),
                "path_id": path_id,
                "scatterer_delay_rate": sc_rate,
                "departure_enu": tuple(float(v) for v in k_tx),
                "arrival_enu": tuple(float(v) for v in k_rx),
            })
        return out

    def solve_with_details(
        self,
        scene: SceneManifest,
        transmitters: Sequence[EndpointPose],
        receivers: Sequence[EndpointPose],
        *,
        carrier_hz: float,
        epoch_s: float = 0.0,
    ) -> tuple[PathTable, dict[tuple[str, str], list[dict[str, Any]]]]:
        """Compute immutable 5D :class:`PathTable` AND per-``(rx_id, tx_id)`` path detail records."""
        if carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")
        mesh = self._get_mesh(scene)
        s_dig = scene.digest
        diffuse_list = scene.metadata.get("diffuse_scatterers", ())
        n_rx = len(receivers)
        n_tx = len(transmitters)
        per_pair: list[list[list[dict[str, Any]]]] = []
        details: dict[tuple[str, str], list[dict[str, Any]]] = {}
        max_p = 1
        for rx in receivers:
            p_rx = np.asarray(rx.position_enu_m, dtype=np.float64)
            row: list[list[dict[str, Any]]] = []
            for tx in transmitters:
                p_tx = np.asarray(tx.position_enu_m, dtype=np.float64)
                sh_g = _correlated_shadow_gain_linear(
                    s_dig, rx.entity_id, p_tx, self.shadow_fading_std_db, self.shadow_corr_dist_m
                )
                paths = self._solve_pair_detailed(
                    mesh,
                    p_tx,
                    p_rx,
                    float(carrier_hz),
                    tx.polarization,
                    rx.polarization,
                    tx_pattern=tx.antenna_pattern,
                    rx_pattern=rx.antenna_pattern,
                    shadow_gain=sh_g,
                    diffuse_scatterers=diffuse_list,
                    epoch_s=float(epoch_s),
                )
                row.append(paths)
                details[(rx.entity_id, tx.entity_id)] = paths
                max_p = max(max_p, len(paths))
            per_pair.append(row)

        delays = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=np.float64)
        coeffs = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=np.complex128)
        valid = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=bool)
        interactions = np.full((1, n_rx, 1, n_tx, 1, max_p), -1, dtype=np.int32)
        path_ids = np.full((n_rx, 1, n_tx, 1, max_p), -1, dtype=np.int64)
        delay_rate = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=np.float64)

        for r_i in range(n_rx):
            for t_i in range(n_tx):
                for p_i, rec in enumerate(per_pair[r_i][t_i]):
                    delays[r_i, 0, t_i, 0, p_i] = rec["delay_s"]
                    coeffs[r_i, 0, t_i, 0, p_i] = rec["coeff"]
                    valid[r_i, 0, t_i, 0, p_i] = True
                    interactions[0, r_i, 0, t_i, 0, p_i] = rec["interaction"]
                    path_ids[r_i, 0, t_i, 0, p_i] = rec["path_id"]
                    # By Fermat's principle only endpoint (and scatterer) motion along the ray changes path length
                    closing = float(np.dot(rec["departure_enu"], transmitters[t_i].velocity_enu_mps) + np.dot(rec["arrival_enu"], receivers[r_i].velocity_enu_mps))
                    delay_rate[r_i, 0, t_i, 0, p_i] = rec["scatterer_delay_rate"] - closing / C_LIGHT_MPS

        cache_payload = json.dumps(
            {
                "scene_digest": s_dig,
                "carrier_hz": float(carrier_hz),
                "epoch_s": float(epoch_s),
                "max_depth": self.max_depth,
                "flags": [self.include_los, self.include_specular, self.include_diffraction, self.include_transmission],
                "shadow": [self.shadow_fading_std_db, self.shadow_corr_dist_m],
                "limits": [self.max_transmission_walls, self.max_second_order_planes, self.max_specular_planes, self.max_paths_per_link, self.min_rel_power_db],
                "model": [self.cross_pol_isolation_db, self.earth_curvature_k, self.surface_roughness_m, repr(self.atmosphere)],
                "diffuse": [self.enable_lambertian_diffuse, self.diffuse_scattering_coeff, self.max_diffuse_taps],
                "tx": [(t.position_enu_m, t.velocity_enu_mps, t.antenna_pattern, t.polarization) for t in transmitters],
                "rx": [(r.position_enu_m, r.velocity_enu_mps, r.antenna_pattern, r.polarization) for r in receivers],
            },
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(cache_payload).hexdigest()[:24]

        table = PathTable(
            tx_ids=tuple(tx.entity_id for tx in transmitters),
            rx_ids=tuple(rx.entity_id for rx in receivers),
            carrier_hz=float(carrier_hz),
            epoch_s=float(epoch_s),
            delay_s=delays,
            coeff=coeffs,
            valid=valid,
            interactions=interactions,
            backend=self.provider_name,
            backend_versions={"geometric_rt": "3.0.0", "numpy": np.__version__},
            includes_carrier_phase=True,
            cache_digest=digest,
            path_ids=path_ids,
            delay_rate=delay_rate,
        )
        return table, details

    def solve(
        self,
        scene: SceneManifest,
        transmitters: Sequence[EndpointPose],
        receivers: Sequence[EndpointPose],
        *,
        carrier_hz: float,
        epoch_s: float = 0.0,
    ) -> PathTable:
        """Compute immutable 5D :class:`PathTable` for all ``(rx, tx)`` pairs via 3D geometric RT."""
        table, _ = self.solve_with_details(scene, transmitters, receivers, carrier_hz=carrier_hz, epoch_s=epoch_s)
        return table


def resolve_rt_provider(
    backend: str = "auto",
    *,
    prefer_sionna: bool = False,
    **kwargs: Any,
) -> GeometricRTChannelProvider | SionnaRTChannelProvider:
    """Instantiate either :class:`GeometricRTChannelProvider` or :class:`SionnaRTChannelProvider`."""
    b = str(backend).strip().lower()
    if b == "geometric":
        return GeometricRTChannelProvider(**kwargs)
    if b == "sionna":
        return SionnaRTChannelProvider(**kwargs)
    if b != "auto":
        raise ValueError(f"Unknown raytracing backend {backend!r}; expected 'auto', 'geometric', or 'sionna'")
    if prefer_sionna and all(importlib.util.find_spec(m) is not None for m in ("sionna", "mitsuba", "trimesh")):
        return SionnaRTChannelProvider(**kwargs)
    return GeometricRTChannelProvider(**kwargs)
