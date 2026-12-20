"""Pure-NumPy 3D geometric raytracer implementing the :class:`ChannelProvider` contract.

Models:
  - Direct LOS with vectorized Moller-Trumbore triangle occlusion & AABB pre-filtering.
  - 1st- and optional 2nd-order finite-facet specular reflections with exact coplanar
    plane grouping (no split-quad double counting) and ITU-R P.2040-3 Fresnel TE/TM
    complex reflection coefficients.
  - Optional dielectric slab transmission through non-opaque walls (1-2 walls).
  - ITU-R P.526 knife-edge diffraction over obstructing terrain ridge crests and
    building rooftop / vertical corner edges.

Produces immutable 5D :class:`PathTable` tensors matching :class:`SionnaRTChannelProvider`
conventions (absolute un-normalized ``delay_s``, complex ``coeff`` with carrier phase
``exp(-j * 2 * pi * carrier_hz * delay_s)``, ``valid`` mask, and ``interactions``).
"""

from __future__ import annotations

import cmath
import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.geo.channels.atmosphere import (
    TroposphereConfig,
    rayleigh_roughness_factor,
    total_atmospheric_loss_db,
)
from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, PathTable, SceneManifest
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
    edge_map: dict[tuple[tuple[int, int, int], tuple[int, int, int], int], tuple[np.ndarray, np.ndarray, int, bool]] = {}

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

            for p_x, p_y in ((a, b), (b, c), (c, a)):
                qx, qy = _qpt(p_x), _qpt(p_y)
                ek = (qx, qy, obj_i) if qx <= qy else (qy, qx, obj_i)
                if ek not in edge_map:
                    edge_map[ek] = (p_x, p_y, obj_i, is_terrain)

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

    # Build 2D spatial grid accelerator on large meshes (DEM terrains / big cities)
    grid_res = 0
    grid_xy_min: np.ndarray | None = None
    grid_xy_step: np.ndarray | None = None
    grid_cells: list[list[np.ndarray]] | None = None
    n_tri_tot = v0.shape[0]
    if n_tri_tot >= 128:  # noqa: PLR2004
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
        grid_res=grid_res,
        grid_xy_min=grid_xy_min,
        grid_xy_step=grid_xy_step,
        grid_cells=grid_cells,
    )


def _complex_permittivity(eps_r: float, sigma: float, carrier_hz: float) -> complex:
    omega = 2.0 * math.pi * float(carrier_hz)
    return complex(float(eps_r), -float(sigma) / (omega * _EPS0))


def _fresnel_reflection(
    cos_theta: float,
    eps_r: float,
    sigma: float,
    carrier_hz: float,
    polarization: str = "H",
) -> complex:
    """Exact complex Fresnel reflection coefficient for TE (H) or TM (V) polarization."""
    ct = max(0.0, min(1.0, abs(float(cos_theta))))
    st2 = max(0.0, 1.0 - ct * ct)
    eps_c = _complex_permittivity(eps_r, sigma, carrier_hz)
    root = cmath.sqrt(eps_c - st2)
    r_te = (ct - root) / (ct + root) if abs(ct + root) > 1e-12 else -1.0 + 0.0j
    r_tm = (eps_c * ct - root) / (eps_c * ct + root) if abs(eps_c * ct + root) > 1e-12 else 1.0 + 0.0j
    pol = str(polarization).upper()
    if pol == "H":
        return r_te
    if pol == "V":
        return r_tm
    return 0.5 * (r_te + r_tm)


def _slab_transmission(
    cos_theta: float,
    eps_r: float,
    sigma: float,
    thickness_m: float,
    carrier_hz: float,
    polarization: str = "H",
) -> complex:
    """Complex transmission coefficient through a finite lossy dielectric slab (ITU-R P.2040-3)."""
    if sigma >= 1e3:  # Opaque metallic blocker
        return 0.0 + 0.0j
    ct = max(0.05, min(1.0, abs(float(cos_theta))))
    st2 = max(0.0, 1.0 - ct * ct)
    eps_c = _complex_permittivity(eps_r, sigma, carrier_hz)
    root = cmath.sqrt(eps_c - st2)
    r_prime = _fresnel_reflection(ct, eps_r, sigma, carrier_hz, polarization=polarization)
    # Complex propagation constant inside slab along normal component
    k0 = 2.0 * math.pi * float(carrier_hz) / C_LIGHT_MPS
    # Ensure negative imaginary part maps to attenuation exp(-j * k0 * root * d)
    if root.imag > 0.0:
        root = -root
    q_exp = cmath.exp(-1j * k0 * float(thickness_m) * root)
    denom = 1.0 - (r_prime * r_prime) * (q_exp * q_exp)
    if abs(denom) < 1e-12:
        return 0.0 + 0.0j
    t_coeff = (1.0 - r_prime * r_prime) * q_exp / denom
    # Clamp numerical overshoot on tiny thickness
    if abs(t_coeff) > 1.0:
        t_coeff /= abs(t_coeff)
    return t_coeff


def _knife_edge_gain(nu: float) -> complex:
    """Complex amplitude ratio of ITU-R P.526 single knife-edge diffraction."""
    if nu <= -0.78:
        return 1.0 + 0.0j
    j_db = 6.9 + 20.0 * math.log10(math.sqrt((nu - 0.1) ** 2 + 1.0) + nu - 0.1)
    amp = 10.0 ** (-j_db / 20.0)
    # Approximate Fresnel diffraction phase lag (-pi/4 for deep shadow)
    phase = -0.25 * math.pi * max(0.0, min(1.0, (nu + 0.78) / 1.5))
    return amp * cmath.exp(1j * phase)


def _query_grid_candidates(mesh: _TriangleMeshCache, p0: np.ndarray, p1: np.ndarray) -> np.ndarray | None:
    """Walk the 2D uniform grid along segment ``p0 -> p1`` and return unique candidate triangle IDs."""
    if mesh.grid_res <= 0 or mesh.grid_cells is None or mesh.grid_xy_min is None or mesh.grid_xy_step is None:
        return None
    g = mesh.grid_res
    x0 = float((p0[0] - mesh.grid_xy_min[0]) / mesh.grid_xy_step[0])
    y0 = float((p0[1] - mesh.grid_xy_min[1]) / mesh.grid_xy_step[1])
    x1 = float((p1[0] - mesh.grid_xy_min[0]) / mesh.grid_xy_step[0])
    y1 = float((p1[1] - mesh.grid_xy_min[1]) / mesh.grid_xy_step[1])
    n_steps = max(1, int(math.ceil(max(abs(x1 - x0), abs(y1 - y0)) * 2.0)))
    if n_steps > g * 4:
        return None
    ts = np.linspace(0.0, 1.0, n_steps + 1)
    gxs = np.clip(np.floor(x0 + (x1 - x0) * ts).astype(np.int64), 0, g - 1)
    gys = np.clip(np.floor(y0 + (y1 - y0) * ts).astype(np.int64), 0, g - 1)
    seen: set[tuple[int, int]] = set()
    parts: list[np.ndarray] = []
    for gx, gy in zip(gxs, gys, strict=True):
        key = (int(gx), int(gy))
        if key in seen:
            continue
        seen.add(key)
        arr = mesh.grid_cells[key[0]][key[1]]
        if arr.size > 0:
            parts.append(arr)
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
    """Return ``(hit_tri_indices, hit_t)`` for segment ``p0 -> p1`` strictly inside ``(t_eps, 1 - t_eps)``."""
    n_tri = mesh.v0.shape[0]
    if n_tri == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    seg_min = np.minimum(p0, p1) - 1e-6
    seg_max = np.maximum(p0, p1) + 1e-6
    grid_cand = _query_grid_candidates(mesh, p0, p1)
    if grid_cand is not None:
        if grid_cand.size == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
        cand_mask = np.all((mesh.aabb_max[grid_cand] >= seg_min[None, :]) & (mesh.aabb_min[grid_cand] <= seg_max[None, :]), axis=1)
        idx = grid_cand[cand_mask]
        if ignore_plane_ids and idx.size > 0:
            keep = np.ones(idx.size, dtype=bool)
            for ip in ignore_plane_ids:
                keep &= mesh.plane_id[idx] != ip
            idx = idx[keep]
    else:
        cand = np.all((mesh.aabb_max >= seg_min[None, :]) & (mesh.aabb_min <= seg_max[None, :]), axis=1)
        if ignore_plane_ids:
            for ip in ignore_plane_ids:
                cand &= mesh.plane_id != ip
        idx = np.flatnonzero(cand)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    d_vec = p1 - p0
    # Vectorized 3D ray-AABB slab pre-filter before Moller-Trumbore cross products
    if idx.size > 16:
        inv_d = np.where(np.abs(d_vec) > 1e-12, 1.0 / np.where(np.abs(d_vec) > 1e-12, d_vec, 1.0), 0.0)
        b_min = mesh.aabb_min[idx] - 1e-6
        b_max = mesh.aabb_max[idx] + 1e-6
        t_min = np.zeros(idx.size, dtype=np.float64)
        t_max = np.ones(idx.size, dtype=np.float64)
        slab_ok = np.ones(idx.size, dtype=bool)
        for ax in range(3):
            if abs(float(d_vec[ax])) <= 1e-12:
                slab_ok &= (p0[ax] >= b_min[:, ax]) & (p0[ax] <= b_max[:, ax])
            else:
                ta = (b_min[:, ax] - p0[ax]) * inv_d[ax]
                tb = (b_max[:, ax] - p0[ax]) * inv_d[ax]
                t_min = np.maximum(t_min, np.minimum(ta, tb))
                t_max = np.minimum(t_max, np.maximum(ta, tb))
        slab_ok &= (t_max >= t_min) & (t_max > t_eps) & (t_min < 1.0 - t_eps)
        if not np.any(slab_ok):
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
        idx = idx[slab_ok]

    e1 = mesh.e1[idx]
    e2 = mesh.e2[idx]
    h = np.cross(d_vec[None, :], e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    if not np.any(ok):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    idx = idx[ok]
    e1 = e1[ok]
    e2 = e2[ok]
    h = h[ok]
    inv_det = 1.0 / det[ok]
    s = p0[None, :] - mesh.v0[idx]
    u = inv_det * np.einsum("ij,ij->i", s, h)
    ok_u = (u >= -1e-7) & (u <= 1.0 + 1e-7)
    if not np.any(ok_u):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    idx = idx[ok_u]
    e1 = e1[ok_u]
    e2 = e2[ok_u]
    inv_det = inv_det[ok_u]
    s = s[ok_u]
    u = u[ok_u]
    q = np.cross(s, e1)
    v = inv_det * np.einsum("ij,j->i", q, d_vec)
    ok_v = (v >= -1e-7) & (u + v <= 1.0 + 1e-7)
    if not np.any(ok_v):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    idx = idx[ok_v]
    e2 = e2[ok_v]
    inv_det = inv_det[ok_v]
    q = q[ok_v]
    t = inv_det * np.einsum("ij,ij->i", e2, q)
    ok_t = (t > t_eps) & (t < 1.0 - t_eps)
    return idx[ok_t], t[ok_t]


def _point_in_plane_group(mesh: _TriangleMeshCache, grp_id: int, pt: np.ndarray, tol: float = 1e-6) -> bool:
    """Return True if ``pt`` (known coplanar with group ``grp_id``) lies inside any group triangle."""
    gmin = mesh.grp_aabb_min[grp_id] - tol
    gmax = mesh.grp_aabb_max[grp_id] + tol
    if np.any(pt < gmin) or np.any(pt > gmax):
        return False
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
    good = np.abs(denom) > 1e-18
    if not np.any(good):
        return False
    inv_den = 1.0 / denom[good]
    u = (d11[good] * d20[good] - d01[good] * d21[good]) * inv_den
    v = (d00[good] * d21[good] - d01[good] * d20[good]) * inv_den
    return bool(np.any((u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol)))


def _closest_point_on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return a
    s = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    return a + s * ab


def _closest_approach_on_edge_to_los(
    p_tx: np.ndarray,
    p_rx: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Return ``(s_edge, t_los, h_signed_above_los, edge_pt)`` via 3D skew-segment geometry."""
    u = eb - ea
    v = p_rx - p_tx
    w0 = ea - p_tx
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w0))
    e = float(np.dot(v, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-12:
        s_e = 0.5
        t_l = max(0.01, min(0.99, e / max(c, 1e-12)))
    else:
        s_e = (b * e - c * d) / denom
        t_l = (a * e - b * d) / denom
    s_e = max(0.0, min(1.0, s_e))
    t_l = max(0.01, min(0.99, t_l))
    pe = ea + s_e * u
    pl = p_tx + t_l * v
    h = float(np.linalg.norm(pe - pl))
    # Signed vertical clearance: positive when edge sits above the LOS ray
    if pe[2] < pl[2] - 1e-6:
        h = -h
    return s_e, t_l, h, pe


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
    pat = str(pattern).lower().strip()
    if pat in ("", "iso", "isotropic", "omni"):
        return 1.0
    n = float(np.linalg.norm(dir_enu))
    if n < 1e-12:
        return 1.0
    u = dir_enu / n
    el_rad = math.asin(max(-1.0, min(1.0, float(u[2]))))
    az_rad = math.atan2(float(u[0]), float(u[1]))  # 0 = North (+Y)
    if pat == "dipole":
        # Normalized vertical half-wave dipole sin(theta) ≈ cos(el)
        return max(0.05, abs(math.cos(el_rad)))
    if pat == "zenith_cone":
        # Zenith-peaked dome/cone pattern (good for sky/GNSS or overhead UAV)
        g = max(0.08, math.sin(max(0.0, el_rad)) * 0.85 + 0.15)
        return g
    if pat in ("sector_60deg", "hex_panel_db4e"):
        # 60-deg azimuth raised-cosine panel with optional @az_deg suffix (e.g. "hex_panel_db4e@120")
        c_az = math.cos(az_rad)
        fb = 0.10 if pat == "sector_60deg" else 0.14  # -20 dB / -17 dB front-to-back
        az_g = fb + (1.0 - fb) * (max(0.0, c_az) ** 3.2)
        el_g = max(0.15, math.cos(el_rad) ** 1.2)
        return az_g * el_g
    if pat.startswith("sector_60deg@") or pat.startswith("hex_panel_db4e@"):
        try:
            bore_deg = float(pat.split("@", 1)[1])
        except ValueError:
            bore_deg = 0.0
        d_az = math.radians(((math.degrees(az_rad) - bore_deg + 180.0) % 360.0) - 180.0)
        fb = 0.10 if pat.startswith("sector_60deg") else 0.14
        az_g = fb + (1.0 - fb) * (max(0.0, math.cos(d_az)) ** 3.2)
        el_g = max(0.15, math.cos(el_rad) ** 1.2)
        return az_g * el_g
    return 1.0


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
    seed_bytes = hashlib.sha256(f"{scene_digest}|{rx_id}|shadow".encode("utf-8")).digest()[:8]
    seed = int.from_bytes(seed_bytes, "little") & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    n_modes = 16
    scale = 1.0 / max(1.0, float(corr_dist_m))
    k_vecs = rng.standard_normal((n_modes, 3)) * scale
    phases = rng.uniform(0.0, 2.0 * math.pi, size=n_modes)
    val = float(np.sum(np.cos(k_vecs @ np.asarray(p_tx, dtype=np.float64) + phases))) * math.sqrt(2.0 / float(n_modes))
    gain_db = float(std_db) * val
    return 10.0 ** (gain_db / 20.0)


def _solve_pair_record_type() -> None:
    pass


class GeometricRTChannelProvider:
    """Fast pure-NumPy 3D geometric raytracer compatible with :class:`SionnaRTChannelProvider`."""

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
        min_rel_power_db: float = -45.0,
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
        pol = tx_pol if tx_pol == rx_pol else "AVG"

        # Record: (tau, coeff, kind, hit_point, k_tx_dir, k_rx_dir, plane_ids)
        raw_paths: list[tuple[float, complex, int, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]] = []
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
        ) -> None:
            g_ant = _antenna_amplitude_gain(tx_pattern, k_tx) * _antenna_amplitude_gain(rx_pattern, k_rx)
            g_atmo = 1.0
            if self.atmosphere is not None:
                path_len_m = float(tau_v) * C_LIGHT_MPS
                atmo_db = total_atmospheric_loss_db(path_len_m, carrier_hz, self.atmosphere)
                if atmo_db > 0.0:
                    g_atmo = 10.0 ** (-atmo_db / 20.0)
            raw_paths.append((tau_v, coef_v * g_ant * g_atmo, kind_v, hp_v, k_tx, k_rx, pids))

        # Optional 4/3-Earth bulge check over multi-km baselines (k_e * R_earth)
        re_m = (self.earth_curvature_k * 6_371_000.0) if (self.earth_curvature_k is not None and self.earth_curvature_k > 0.0) else None
        hit_idx, hit_t = _segment_triangle_hits(mesh, p_tx, p_rx)
        los_blocked = hit_idx.size > 0
        curved_bulge_pt: np.ndarray | None = None
        if re_m is not None and d_los > 500.0:  # noqa: PLR2004
            d_xy = float(np.linalg.norm(p_rx[:2] - p_tx[:2]))
            if d_xy > 500.0 and mesh.edge_a.shape[0] > 0:  # noqa: PLR2004
                t_samp = np.linspace(0.05, 0.95, 25)
                pts_xy = p_tx[:2][None, :] + t_samp[:, None] * (p_rx[:2] - p_tx[:2])[None, :]
                z_los = p_tx[2] + t_samp * (p_rx[2] - p_tx[2])
                bulge = (t_samp * (1.0 - t_samp) * d_xy * d_xy) / (2.0 * re_m)
                max_h_over = -1e18
                max_pt: np.ndarray | None = None
                z_lo_m = float(np.min(mesh.v0[:, 2])) - 50.0
                z_hi_m = float(np.max(mesh.v0[:, 2])) + 50.0
                for si, tv in enumerate(t_samp):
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

        # 1. Direct LOS or dielectric slab transmission
        if self.include_los and not los_blocked:
            tau = d_los / C_LIGHT_MPS
            amp = lam / (4.0 * math.pi * d_los)
            _push(tau, amp * cmath.exp(-1j * two_pi_fc * tau), INTERACTION_LOS, 0.5 * (p_tx + p_rx), u_tx_to_rx, u_rx_to_tx, ())
        elif self.include_transmission and los_blocked:
            if not np.any(mesh.is_terrain[hit_idx]):
                order = np.argsort(hit_t)
                u_objs: list[int] = []
                hit_pids: list[int] = []
                total_gain = 1.0 + 0.0j
                extra_delay_s = 0.0
                ok_tx = True
                for oi in order:
                    ti = int(hit_idx[oi])
                    obj_id = int(mesh.object_id[ti])
                    if obj_id in u_objs:
                        continue
                    u_objs.append(obj_id)
                    hit_pids.append(int(mesh.plane_id[ti]))
                    if len(u_objs) > self.max_transmission_walls:
                        ok_tx = False
                        break
                    cos_th = abs(float(np.dot(mesh.normal[ti], u_tx_to_rx)))
                    t_wall = _slab_transmission(
                        cos_th,
                        float(mesh.eps_r[ti]),
                        float(mesh.sigma[ti]),
                        float(mesh.thickness[ti]),
                        carrier_hz,
                        polarization=pol,
                    )
                    total_gain *= t_wall
                    extra_delay_s += float(mesh.thickness[ti]) * (math.sqrt(max(1.0, float(mesh.eps_r[ti]))) - 1.0) / C_LIGHT_MPS
                if ok_tx and abs(total_gain) > 1e-6:
                    tau = d_los / C_LIGHT_MPS + extra_delay_s
                    amp = (lam / (4.0 * math.pi * d_los)) * total_gain
                    _push(tau, amp * cmath.exp(-1j * two_pi_fc * tau), INTERACTION_TRANSMISSION, 0.5 * (p_tx + p_rx), u_tx_to_rx, u_rx_to_tx, tuple(hit_pids))

        # 2. 1st-order finite-facet specular reflections
        n_grp = mesh.grp_normal.shape[0]
        if self.include_specular and self.max_depth >= 1 and n_grp > 0:
            if n_grp > 80:  # noqa: PLR2004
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
                if not _point_in_plane_group(mesh, g_i, p_hit):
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
                r_coeff = _fresnel_reflection(
                    cos_th,
                    float(mesh.grp_eps_r[g_i]),
                    float(mesh.grp_sigma[g_i]),
                    carrier_hz,
                    polarization=pol,
                )
                rho_s = rayleigh_roughness_factor(cos_th, self.surface_roughness_m, carrier_hz) if self.surface_roughness_m > 0.0 else 1.0
                amp_r = (lam / (4.0 * math.pi * max(1e-6, d_ref))) * r_coeff * rho_s
                _push(tau_r, amp_r * cmath.exp(-1j * two_pi_fc * tau_r), INTERACTION_SPECULAR_1, p_hit, k_tx_r, k_rx_r, (g_i,))
                # Optional deterministic Lambertian diffuse scatter component around rough specular facet
                if self.enable_lambertian_diffuse and self.diffuse_scattering_coeff > 0.0 and self.max_diffuse_taps > 0:
                    d_diff_off = max(0.35, min(4.0, 0.08 * math.sqrt(float(mesh.grp_area[g_i]))))
                    tau_df = tau_r + d_diff_off / C_LIGHT_MPS
                    s_amp = self.diffuse_scattering_coeff * math.sqrt(max(0.0, 1.0 - rho_s * rho_s) + 0.08) * max(0.15, cos_th)
                    amp_df = (lam / (4.0 * math.pi * max(1e-6, d_ref + d_diff_off))) * r_coeff * s_amp
                    _push(tau_df, amp_df * cmath.exp(-1j * two_pi_fc * tau_df), INTERACTION_DIFFUSE, p_hit, k_tx_r, k_rx_r, (g_i,))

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
                    if abs(float(np.dot(n_a, n_b))) > 0.999:
                        continue
                    # Fast plane-center same-side pre-cull before expensive mirror/triangle intersection
                    s_gb_to_a = float(np.dot(n_a, grp_centers[gb_i])) - d_a
                    if s_tx_a * s_gb_to_a <= -float(np.linalg.norm(mesh.grp_aabb_max[gb_i] - mesh.grp_aabb_min[gb_i])):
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
                    if not _point_in_plane_group(mesh, gb_i, p_b):
                        continue
                    vec_a = p_b - p_tx_a
                    den_a = float(np.dot(n_a, vec_a))
                    if abs(den_a) < 1e-12:
                        continue
                    ta = (d_a - float(np.dot(n_a, p_tx_a))) / den_a
                    if not (1e-6 < ta < 1.0 - 1e-6):
                        continue
                    p_a = p_tx_a + ta * vec_a
                    if not _point_in_plane_group(mesh, ga_i, p_a):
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
                    inc_b = (p_b - p_a) / max(1e-9, float(np.linalg.norm(p_b - p_a)))
                    k_rx_2 = (p_b - p_rx) / max(1e-9, float(np.linalg.norm(p_b - p_rx)))
                    r_a = _fresnel_reflection(abs(float(np.dot(inc_a, n_a))), float(mesh.grp_eps_r[ga_i]), float(mesh.grp_sigma[ga_i]), carrier_hz, pol)
                    r_b = _fresnel_reflection(abs(float(np.dot(inc_b, n_b))), float(mesh.grp_eps_r[gb_i]), float(mesh.grp_sigma[gb_i]), carrier_hz, pol)
                    amp_2 = (lam / (4.0 * math.pi * max(1e-6, d_2))) * r_a * r_b
                    _push(tau_2, amp_2 * cmath.exp(-1j * two_pi_fc * tau_2), INTERACTION_SPECULAR_2, 0.5 * (p_a + p_b), inc_a, k_rx_2, (ga_i, gb_i))

        # 4. Single-edge / multi-km Deygout knife-edge diffraction when LOS is blocked
        if self.include_diffraction and los_blocked and (mesh.edge_a.shape[0] > 0 or curved_bulge_pt is not None):
            blocked_objs = set(int(o) for o in mesh.object_id[hit_idx]) if hit_idx.size > 0 else set()
            best_diff: tuple[float, complex, np.ndarray] | None = None
            best_diff_pwr = -1.0
            if curved_bulge_pt is not None:
                d1 = float(np.linalg.norm(curved_bulge_pt - p_tx))
                d2 = float(np.linalg.norm(p_rx - curved_bulge_pt))
                d_diff = d1 + d2
                delta_d = max(0.0, d_diff - d_los)
                nu = math.sqrt(max(0.0, 2.0 * delta_d / lam))
                ke_gain = _knife_edge_gain(nu)
                tau_d = d_diff / C_LIGHT_MPS
                amp_d = (lam / (4.0 * math.pi * max(1e-6, d_diff))) * ke_gain
                best_diff = (tau_d, amp_d * cmath.exp(-1j * two_pi_fc * tau_d), curved_bulge_pt)
                best_diff_pwr = abs(amp_d) ** 2
            if best_diff is None and mesh.edge_a.shape[0] <= 800:  # noqa: PLR2004
                for e_i in range(mesh.edge_a.shape[0]):
                    if int(mesh.edge_obj_id[e_i]) not in blocked_objs:
                        continue
                    ea = mesh.edge_a[e_i]
                    eb = mesh.edge_b[e_i]
                    if max(float(ea[2]), float(eb[2])) <= min(float(p_tx[2]), float(p_rx[2])) - 1.0:
                        continue
                    _, t_l, h_signed, pe = _closest_approach_on_edge_to_los(p_tx, p_rx, ea, eb)
                    if not (0.01 < t_l < 0.99):
                        continue
                    is_horiz_edge = abs(float(ea[2] - eb[2])) < 0.5
                    is_vert_edge = abs(float(ea[0] - eb[0])) < 0.5 and abs(float(ea[1] - eb[1])) < 0.5
                    if is_horiz_edge and h_signed <= -1e-3:
                        continue
                    if not is_horiz_edge and not is_vert_edge and h_signed <= -1e-3:
                        continue
                    lift = np.array([0.0, 0.0, 0.05]) if is_horiz_edge else (pe - (p_tx + t_l * (p_rx - p_tx)))
                    lift_norm = float(np.linalg.norm(lift))
                    pe_chk = pe + (0.05 * lift / lift_norm if lift_norm > 1e-6 else np.zeros(3))
                    d1 = float(np.linalg.norm(pe - p_tx))
                    d2 = float(np.linalg.norm(p_rx - pe))
                    if d1 < 0.5 or d2 < 0.5:
                        continue
                    if _segment_triangle_hits(mesh, p_tx, pe_chk, t_eps=1e-4)[0].size > 0:
                        continue
                    if _segment_triangle_hits(mesh, pe_chk, p_rx, t_eps=1e-4)[0].size > 0:
                        continue
                    d_diff = d1 + d2
                    delta_d = max(0.0, d_diff - d_los)
                    nu = math.sqrt(max(0.0, 2.0 * delta_d / lam))
                    if h_signed < 0.0 and is_horiz_edge:
                        nu = -nu
                    ke_gain = _knife_edge_gain(nu)
                    tau_d = d_diff / C_LIGHT_MPS
                    amp_d = (lam / (4.0 * math.pi * d_diff)) * ke_gain
                    pwr = abs(amp_d) ** 2
                    if pwr > best_diff_pwr:
                        best_diff_pwr = pwr
                        best_diff = (tau_d, amp_d * cmath.exp(-1j * two_pi_fc * tau_d), pe)

            if best_diff is None and (hit_idx.size > 0 and np.any(mesh.is_terrain[hit_idx])):
                v_xy = p_rx[:2] - p_tx[:2]
                v_len = float(np.linalg.norm(v_xy))
                if v_len > 1e-3:
                    best_z = -1e18
                    best_pe: np.ndarray | None = None
                    for e_i in range(mesh.edge_a.shape[0]):
                        if not mesh.edge_is_terrain[e_i]:
                            continue
                        ea = mesh.edge_a[e_i]
                        eb = mesh.edge_b[e_i]
                        w_xy = eb[:2] - ea[:2]
                        denom_2d = float(v_xy[0] * w_xy[1] - v_xy[1] * w_xy[0])
                        if abs(denom_2d) < 1e-9:
                            continue
                        d0 = ea[:2] - p_tx[:2]
                        t_l = float((d0[0] * w_xy[1] - d0[1] * w_xy[0]) / denom_2d)
                        s_e = float((d0[0] * v_xy[1] - d0[1] * v_xy[0]) / denom_2d)
                        if 0.01 < t_l < 0.99 and -1e-6 <= s_e <= 1.0 + 1e-6:
                            pe = ea + s_e * (eb - ea)
                            if pe[2] > best_z:
                                best_z = float(pe[2])
                                best_pe = pe
                    if best_pe is not None:
                        d1 = float(np.linalg.norm(best_pe - p_tx))
                        d2 = float(np.linalg.norm(p_rx - best_pe))
                        d_diff = d1 + d2
                        delta_d = max(0.0, d_diff - d_los)
                        nu = math.sqrt(max(0.0, 2.0 * delta_d / lam))
                        ke_gain = _knife_edge_gain(nu)
                        tau_d = d_diff / C_LIGHT_MPS
                        amp_d = (lam / (4.0 * math.pi * max(1e-6, d_diff))) * ke_gain
                        best_diff = (tau_d, amp_d * cmath.exp(-1j * two_pi_fc * tau_d), best_pe)

            if best_diff is not None:
                pe_d = best_diff[2]
                k_tx_d = (pe_d - p_tx) / max(1e-9, float(np.linalg.norm(pe_d - p_tx)))
                k_rx_d = (pe_d - p_rx) / max(1e-9, float(np.linalg.norm(pe_d - p_rx)))
                _push(best_diff[0], best_diff[1], INTERACTION_DIFFRACTION, pe_d, k_tx_d, k_rx_d, ())

        # 5. Bistatic point/diffuse clutter & optional moving scatterers
        if diffuse_scatterers:
            ep_f = float(epoch_s)
            denom_4pi = (4.0 * math.pi) ** 1.5
            for sc in diffuse_scatterers:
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
                amp_sc = (lam / (denom_4pi * max(1.0, d1 * d2))) * math.sqrt(rcs_m2)
                k_tx_s = (p_sc - p_tx) / d1
                k_rx_s = (p_sc - p_rx) / d2
                _push(tau_sc, amp_sc * cmath.exp(-1j * two_pi_fc * tau_sc), INTERACTION_DIFFUSE, p_sc, k_tx_s, k_rx_s, ())

        if not raw_paths:
            return []

        dedup: list[tuple[float, complex, int, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]] = []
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
        for tau_p, coef_p, kind_p, hp, k_tx, k_rx, pids in selected:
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
            })
        return out

    def _solve_pair(
        self,
        mesh: _TriangleMeshCache,
        p_tx: np.ndarray,
        p_rx: np.ndarray,
        carrier_hz: float,
        tx_pol: str,
        rx_pol: str,
    ) -> list[tuple[float, complex, int]]:
        recs = self._solve_pair_detailed(mesh, p_tx, p_rx, carrier_hz, tx_pol, rx_pol)
        return [(r["delay_s"], r["coeff"], r["interaction"]) for r in recs]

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
                if len(paths) > max_p:
                    max_p = len(paths)
            per_pair.append(row)

        delays = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=np.float64)
        coeffs = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=np.complex128)
        valid = np.zeros((n_rx, 1, n_tx, 1, max_p), dtype=bool)
        interactions = np.full((1, n_rx, 1, n_tx, 1, max_p), -1, dtype=np.int32)

        for r_i in range(n_rx):
            for t_i in range(n_tx):
                for p_i, rec in enumerate(per_pair[r_i][t_i]):
                    delays[r_i, 0, t_i, 0, p_i] = rec["delay_s"]
                    coeffs[r_i, 0, t_i, 0, p_i] = rec["coeff"]
                    valid[r_i, 0, t_i, 0, p_i] = True
                    interactions[0, r_i, 0, t_i, 0, p_i] = rec["interaction"]

        cache_payload = json.dumps(
            {
                "scene_digest": s_dig,
                "carrier_hz": float(carrier_hz),
                "epoch_s": float(epoch_s),
                "max_depth": self.max_depth,
                "flags": [self.include_los, self.include_specular, self.include_diffraction, self.include_transmission],
                "shadow": [self.shadow_fading_std_db, self.shadow_corr_dist_m],
                "tx": [(t.position_enu_m, t.antenna_pattern) for t in transmitters],
                "rx": [(r.position_enu_m, r.antenna_pattern) for r in receivers],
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
            backend_versions={"geometric_rt": "2.0.0", "numpy": np.__version__},
            includes_carrier_phase=True,
            cache_digest=digest,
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
) -> GeometricRTChannelProvider | Any:
    """Instantiate either :class:`GeometricRTChannelProvider` or :class:`SionnaRTChannelProvider`."""
    b = str(backend).strip().lower()
    if b == "geometric":
        return GeometricRTChannelProvider(**kwargs)
    if b == "sionna":
        from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider

        return SionnaRTChannelProvider(**kwargs)
    if b != "auto":
        raise ValueError(f"Unknown raytracing backend {backend!r}; expected 'auto', 'geometric', or 'sionna'")
    if prefer_sionna:
        import importlib.util

        if all(importlib.util.find_spec(m) is not None for m in ("sionna", "mitsuba", "trimesh")):
            from torchsig.geo.channels.sionna_rt import SionnaRTChannelProvider

            return SionnaRTChannelProvider(**kwargs)
    return GeometricRTChannelProvider(**kwargs)
