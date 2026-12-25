"""Portable triangulated propagation scenes (synthetic rural, urban, canyon, and architectural buildings)."""

# ruff: noqa: PLR2004, N806 - geometry thresholds; L, W, H, B are the usual symbols for building dimensions

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.geo.channels.base import EndpointPose, SceneManifest
from torchsig.geo.channels.materials import (
    MATERIAL_REVISION,
    get_building_style,
    get_itu_material,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "SYNTHETIC_BROADCAST_TOWERS",
    "SYNTHETIC_ORIGIN_LLA",
    "MultiSiteLayout",
    "build_asymmetric_jammed_tdoa_scene",
    "build_canyon_compound_tdoa_scene",
    "build_indoor_hallway_scene",
    "build_indoor_scene",
    "build_moving_trajectory_poses",
    "build_ridge_scene",
    "build_street_scene",
    "build_synthetic_building_scene",
    "build_synthetic_rural_scene",
    "build_synthetic_urban_scene",
    "build_terrain_valley_tdoa_scene",
    "build_wide_area_urban_tdoa_scene",
    "compute_virtual_anchors",
    "extract_scene_reflectors",
    "sample_terrain_elevation_m",
]

# Pure synthetic WGS84 reference origin (no real-world site coordinates)
SYNTHETIC_ORIGIN_LLA: tuple[float, float, float] = (0.0, 0.0, 0.0)

# Generic synthetic distant broadcast beacons for passive-radar / anchor evaluation
SYNTHETIC_BROADCAST_TOWERS: tuple[dict[str, Any], ...] = (
    {"id": "SYNTH_TX_0", "east_m": -12000.0, "north_m": -6000.0, "alt_m": 250.0, "freq_hz": 479.0e6},
    {"id": "SYNTH_TX_1", "east_m": 28000.0, "north_m": 800.0, "alt_m": 270.0, "freq_hz": 515.0e6},
    {"id": "SYNTH_TX_2", "east_m": 14000.0, "north_m": 48000.0, "alt_m": 295.0, "freq_hz": 521.0e6},
    {"id": "SYNTH_TX_3", "east_m": -85000.0, "north_m": 30000.0, "alt_m": 560.0, "freq_hz": 527.0e6},
    {"id": "SYNTH_TX_4", "east_m": 25000.0, "north_m": 36000.0, "alt_m": 305.0, "freq_hz": 539.0e6},
    {"id": "SYNTH_TX_5", "east_m": 25000.0, "north_m": 36000.0, "alt_m": 305.0, "freq_hz": 545.0e6},
    {"id": "SYNTH_TX_6", "east_m": 25000.0, "north_m": 36000.0, "alt_m": 305.0, "freq_hz": 551.0e6},
    {"id": "SYNTH_TX_7", "east_m": -32000.0, "north_m": 28000.0, "alt_m": 400.0, "freq_hz": 557.0e6},
)

_RURAL_TERRAIN_TYPES = ("basin_ridge", "rolling_hills", "canyon_corridor", "flat_plains")
_URBAN_DISTRICTS = ("downtown_core", "mixed_campus", "suburban_residential", "industrial_park")
_BUILDING_MODES = ("outdoor_to_indoor", "indoor_to_indoor", "multi_floor")


@dataclass(frozen=True)
class MultiSiteLayout:
    """Wide-area scene paired with receiver poses and optional local interferer pose."""

    scene: SceneManifest
    rx_poses: tuple[EndpointPose, ...]
    suggested_target_enu_m: tuple[float, float, float]
    jammer_pose: EndpointPose | None = None
    jammed_site_idx: int | None = None


def _quad_mesh(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    material: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": name,
        "vertices": [list(map(float, p0)), list(map(float, p1)), list(map(float, p2)), list(map(float, p3))],
        "faces": [[0, 1, 2], [0, 2, 3]],
        "material": dict(material),
    }


def _box_mesh(
    name: str,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    material: dict[str, Any],
) -> dict[str, Any]:
    verts = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
    faces = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
    return {"name": name, "vertices": verts, "faces": faces, "material": dict(material)}


def _rotated_box_mesh(
    name: str,
    *,
    cx: float,
    cy: float,
    w: float,
    d: float,
    z0: float,
    z1: float,
    yaw_deg: float,
    material: dict[str, Any],
) -> dict[str, Any]:
    hw, hd = 0.5 * float(w), 0.5 * float(d)
    cyw, syw = math.cos(math.radians(float(yaw_deg))), math.sin(math.radians(float(yaw_deg)))
    local = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
    bot = [[float(cx) + lx * cyw - ly * syw, float(cy) + lx * syw + ly * cyw, float(z0)] for lx, ly in local]
    top = [[float(cx) + lx * cyw - ly * syw, float(cy) + lx * syw + ly * cyw, float(z1)] for lx, ly in local]
    verts = bot + top
    faces = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
    return {"name": name, "vertices": verts, "faces": faces, "material": dict(material)}


def _triangulate_dem_plane(
    name: str,
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    z_m: np.ndarray,
    material: dict[str, Any],
) -> dict[str, Any]:
    ny, nx = z_m.shape
    xx, yy = np.meshgrid(xs_m, ys_m)
    verts = np.column_stack([xx.ravel(), yy.ravel(), z_m.ravel()]).tolist()
    faces: list[list[int]] = []
    for r in range(ny - 1):
        base = r * nx
        for c in range(nx - 1):
            i0 = base + c
            i1 = i0 + 1
            i2 = i0 + nx
            i3 = i2 + 1
            faces.append([i0, i1, i3])
            faces.append([i0, i3, i2])
    return {"name": name, "vertices": verts, "faces": faces, "material": dict(material)}


def _bilinear_sample_grid(xs_m: np.ndarray, ys_m: np.ndarray, z_m: np.ndarray, x_v: float, y_v: float) -> float:
    xc = float(np.clip(x_v, xs_m[0], xs_m[-1]))
    yc = float(np.clip(y_v, ys_m[0], ys_m[-1]))
    ix = int(np.clip(np.searchsorted(xs_m, xc) - 1, 0, xs_m.size - 2))
    iy = int(np.clip(np.searchsorted(ys_m, yc) - 1, 0, ys_m.size - 2))
    tx = (xc - xs_m[ix]) / max(1e-9, xs_m[ix + 1] - xs_m[ix])
    ty = (yc - ys_m[iy]) / max(1e-9, ys_m[iy + 1] - ys_m[iy])
    return float(
        (1.0 - ty) * ((1.0 - tx) * z_m[iy, ix] + tx * z_m[iy, ix + 1])
        + ty * ((1.0 - tx) * z_m[iy + 1, ix] + tx * z_m[iy + 1, ix + 1])
    )


def sample_terrain_elevation_m(scene: SceneManifest, x_m: float, y_m: float) -> float:
    """Bilinearly query terrain elevation (m MSL/ENU) from scene metadata DEM if attached."""
    meta = scene.metadata
    if "dem_xs_m" not in meta or "dem_ys_m" not in meta or "dem_z_m" not in meta:
        return float(meta.get("nominal_ground_m", 0.0))
    xs = np.asarray(meta["dem_xs_m"], dtype=np.float64)
    ys = np.asarray(meta["dem_ys_m"], dtype=np.float64)
    zz = np.asarray(meta["dem_z_m"], dtype=np.float64)
    return _bilinear_sample_grid(xs, ys, zz, x_m, y_m)


def _windowed_wall_meshes(
    wall_name: str,
    p_start_xy: tuple[float, float],
    p_end_xy: tuple[float, float],
    *,
    z0: float,
    z1: float,
    wall_mat: dict[str, Any],
    window_mat: dict[str, Any],
    mullion_mat: dict[str, Any],
    num_windows: int,
    window_to_wall_ratio: float,
) -> list[dict[str, Any]]:
    """Decompose an exterior wall into solid wall piers, window-pane quads, and vertical mullions."""
    sx, sy = float(p_start_xy[0]), float(p_start_xy[1])
    ex, ey = float(p_end_xy[0]), float(p_end_xy[1])
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    height = float(z1) - float(z0)
    if length <= 1e-6 or height <= 1e-6:
        return []

    def _pt(u_frac: float, z_val: float) -> tuple[float, float, float]:
        return (sx + u_frac * dx, sy + u_frac * dy, float(z_val))

    wwr = max(0.0, min(0.85, float(window_to_wall_ratio)))
    n_win = max(0, int(num_windows))
    if n_win == 0 or wwr <= 0.01:
        return [_quad_mesh(f"{wall_name}_solid", _pt(0.0, z0), _pt(1.0, z0), _pt(1.0, z1), _pt(0.0, z1), wall_mat)]

    # Split target WWR evenly between horizontal span ratio and vertical height ratio
    h_frac = min(0.82, max(0.28, math.sqrt(wwr * 1.15)))
    w_frac_tot = min(0.90, max(0.10, wwr / max(h_frac, 1e-6)))
    sill_z = z0 + 0.5 * (1.0 - h_frac) * height
    # Keep typical lower sill closer to floor on tall glazing (e.g. LEED curtain wall)
    if h_frac > 0.65:
        sill_z = z0 + 0.12 * height
    lintel_z = min(z1 - 0.08 * height, sill_z + h_frac * height)

    # Distribute n_win bays symmetrically with equal pier margins (center bay hits u=0.5 for odd n_win)
    w_each = w_frac_tot / float(n_win)
    gap = (1.0 - w_frac_tot) / float(n_win + 1)
    mullion_w = min(0.012, 0.08 * w_each)

    meshes: list[dict[str, Any]] = []
    # Full-width spandrel below sill & lintel above windows
    if sill_z > z0 + 1e-3:
        meshes.append(_quad_mesh(f"{wall_name}_sill", _pt(0.0, z0), _pt(1.0, z0), _pt(1.0, sill_z), _pt(0.0, sill_z), wall_mat))
    if z1 > lintel_z + 1e-3:
        meshes.append(_quad_mesh(f"{wall_name}_lintel", _pt(0.0, lintel_z), _pt(1.0, lintel_z), _pt(1.0, z1), _pt(0.0, z1), wall_mat))

    u_cur = 0.0
    for wi in range(n_win):
        u_w0 = gap + wi * (w_each + gap)
        u_w1 = u_w0 + w_each
        if u_w0 > u_cur + 1e-4:
            meshes.append(
                _quad_mesh(f"{wall_name}_pier_{wi}", _pt(u_cur, sill_z), _pt(u_w0, sill_z), _pt(u_w0, lintel_z), _pt(u_cur, lintel_z), wall_mat)
            )
        # Window pane quad
        meshes.append(
            _quad_mesh(
                f"{wall_name}_window_{wi}",
                _pt(u_w0, sill_z),
                _pt(u_w1, sill_z),
                _pt(u_w1, lintel_z),
                _pt(u_w0, lintel_z),
                window_mat,
            )
        )
        # Thin vertical edge mullion along left frame of window bay
        if mullion_w > 0.0:
            um0 = max(0.0, u_w0 - 0.5 * mullion_w)
            um1 = min(1.0, u_w0 + 0.5 * mullion_w)
            meshes.append(
                _quad_mesh(f"{wall_name}_mullion_{wi}", _pt(um0, sill_z), _pt(um1, sill_z), _pt(um1, lintel_z), _pt(um0, lintel_z), mullion_mat)
            )
        u_cur = u_w1
    if u_cur < 1.0 - 1e-4:
        meshes.append(
            _quad_mesh(f"{wall_name}_pier_end", _pt(u_cur, sill_z), _pt(1.0, sill_z), _pt(1.0, lintel_z), _pt(u_cur, lintel_z), wall_mat)
        )
    return meshes


def build_ridge_scene(
    carrier_hz: float = 900e6,
    *,
    ridge_x_m: float = 50.0,
    ridge_height_m: float = 15.0,
    ridge_half_width_m: float = 12.0,
    span_y_m: float = 100.0,
    x_min_m: float = -20.0,
    x_max_m: float = 120.0,
    ground_material: str = "medium_dry_ground",
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertical_datum: str = "msl_egm96",
) -> SceneManifest:
    """Build a portable triangulated bare-earth terrain ridge scene for diffraction & terrain studies."""
    if ridge_height_m <= 0.0 or ridge_half_width_m <= 0.0 or span_y_m <= 0.0:
        raise ValueError("ridge_height_m, ridge_half_width_m, and span_y_m must be positive")
    mat = get_itu_material(ground_material, carrier_hz)
    y0, y1 = -0.5 * span_y_m, 0.5 * span_y_m
    xl = ridge_x_m - ridge_half_width_m
    xr = ridge_x_m + ridge_half_width_m
    if not (x_min_m < xl < ridge_x_m < xr < x_max_m):
        raise ValueError("Ridge bounds must lie strictly inside [x_min_m, x_max_m]")

    xs = [float(x_min_m), float(xl), float(ridge_x_m), float(xr), float(x_max_m)]
    zs = [0.0, 0.0, float(ridge_height_m), 0.0, 0.0]
    verts: list[list[float]] = []
    for x_v, z_v in zip(xs, zs, strict=True):
        verts.append([x_v, float(y0), z_v])
        verts.append([x_v, float(y1), z_v])

    faces: list[list[int]] = []
    for seg in range(len(xs) - 1):
        i = 2 * seg
        faces.append([i, i + 2, i + 3])
        faces.append([i, i + 3, i + 1])

    terrain_mesh = {"name": "terrain_ridge", "vertices": verts, "faces": faces, "material": mat}
    return SceneManifest(
        scene_id=f"ridge_{round(ridge_height_m)}m_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum=vertical_datum,
        planes=(terrain_mesh,),
        metadata={
            "scene_kind": "bare_earth_ridge",
            "crs": "ENU_WGS84",
            "geometry_source": "surveyed_dem_profile",
            "carrier_hz": float(carrier_hz),
            "ground_material": ground_material,
            "material_revision": MATERIAL_REVISION,
            "ridge_x_m": float(ridge_x_m),
            "ridge_height_m": float(ridge_height_m),
        },
    )


def build_street_scene(
    carrier_hz: float = 2.4e9,
    *,
    street_length_m: float = 80.0,
    street_width_m: float = 16.0,
    building_heights_m: Sequence[float] = (12.0, 18.0, 14.0, 16.0),
    include_buildings: bool = True,
    randomize_seed: int | None = None,
    ground_material: str = "concrete",
    facade_material: str = "brick",
    building_style: str | None = None,
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertical_datum: str = "agl",
) -> SceneManifest:
    """Build a portable street-canyon scene with paved roadbed and side building prisms."""
    if street_length_m <= 0.0 or street_width_m <= 0.0:
        raise ValueError("street_length_m and street_width_m must be positive")
    if len(building_heights_m) < 2:
        raise ValueError("Provide at least two building heights")

    style_spec = get_building_style(building_style) if building_style is not None else None
    eff_facade = style_spec.exterior_wall_material if style_spec is not None else facade_material
    road_mat = get_itu_material(ground_material, carrier_hz)
    wall_mat = get_itu_material(eff_facade, carrier_hz)
    half_w = 0.5 * street_width_m
    bldg_depth = 14.0
    margin_y = half_w + bldg_depth + 8.0
    road_mesh = _quad_mesh(
        "street_roadbed",
        (-10.0, -margin_y, 0.0),
        (street_length_m + 10.0, -margin_y, 0.0),
        (street_length_m + 10.0, margin_y, 0.0),
        (-10.0, margin_y, 0.0),
        road_mat,
    )
    planes: list[dict[str, Any]] = [road_mesh]

    geom_source = "surveyed_footprints"
    if include_buildings:
        n_blocks = max(2, len(building_heights_m) // 2)
        gap = 4.0
        usable = street_length_m - gap * (n_blocks - 1)
        block_len = max(4.0, usable / float(n_blocks))
        rng = None
        if randomize_seed is not None:
            rng = np.random.default_rng(int(randomize_seed) & 0xFFFFFFFF)
            geom_source = "seeded_prisms"

        h_list = list(building_heights_m)
        idx_h = 0
        for b_i in range(n_blocks):
            x0 = b_i * (block_len + gap)
            x1 = x0 + block_len
            for side_name, y0, y1 in (
                ("north", half_w, half_w + bldg_depth),
                ("south", -half_w - bldg_depth, -half_w),
            ):
                base_h = float(h_list[idx_h % len(h_list)])
                idx_h += 1
                h_val = float(base_h * rng.uniform(0.82, 1.18)) if rng is not None else base_h
                planes.append(
                    _box_mesh(
                        f"building_{side_name}_{b_i}",
                        x0=x0,
                        x1=x1,
                        y0=y0,
                        y1=y1,
                        z0=0.0,
                        z1=max(2.5, h_val),
                        material=wall_mat,
                    )
                )

    return SceneManifest(
        scene_id=f"street_{'canyon' if include_buildings else 'open'}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum=vertical_datum,
        planes=tuple(planes),
        metadata={
            "scene_kind": "street_canyon" if include_buildings else "bare_street_ground",
            "crs": "ENU_WGS84",
            "geometry_source": geom_source,
            "carrier_hz": float(carrier_hz),
            "include_buildings": bool(include_buildings),
            "building_style": style_spec.name if style_spec is not None else None,
            "randomize_seed": randomize_seed,
            "material_revision": MATERIAL_REVISION,
        },
    )


def build_indoor_scene(
    carrier_hz: float = 2.4e9,
    *,
    room_x_m: float = 12.0,
    room_y_m: float = 8.0,
    ceiling_z_m: float = 3.0,
    partition_x_m: float = 6.0,
    doorway_width_m: float = 1.2,
    doorway_height_m: float = 2.1,
    wall_material: str = "concrete",
    partition_material: str = "plasterboard",
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertical_datum: str = "floor_agl",
) -> SceneManifest:
    """Build a two-room indoor floor plan with a penetrable partition and geometric doorway opening."""
    if not (0.0 < partition_x_m < room_x_m):
        raise ValueError("partition_x_m must lie strictly inside (0, room_x_m)")
    if not (0.0 <= doorway_width_m < room_y_m) or not (0.0 < doorway_height_m <= ceiling_z_m):
        raise ValueError("Invalid doorway dimensions")

    floor_mat = get_itu_material(wall_material, carrier_hz)
    part_mat = get_itu_material(partition_material, carrier_hz)
    y_lo, y_hi = -0.5 * room_y_m, 0.5 * room_y_m

    planes: list[dict[str, Any]] = [
        _quad_mesh("floor", (0.0, y_lo, 0.0), (room_x_m, y_lo, 0.0), (room_x_m, y_hi, 0.0), (0.0, y_hi, 0.0), floor_mat),
        _quad_mesh("ceiling", (0.0, y_lo, ceiling_z_m), (0.0, y_hi, ceiling_z_m), (room_x_m, y_hi, ceiling_z_m), (room_x_m, y_lo, ceiling_z_m), floor_mat),
        _quad_mesh("wall_west", (0.0, y_lo, 0.0), (0.0, y_hi, 0.0), (0.0, y_hi, ceiling_z_m), (0.0, y_lo, ceiling_z_m), floor_mat),
        _quad_mesh("wall_east", (room_x_m, y_lo, 0.0), (room_x_m, y_lo, ceiling_z_m), (room_x_m, y_hi, ceiling_z_m), (room_x_m, y_hi, 0.0), floor_mat),
        _quad_mesh("wall_south", (0.0, y_lo, 0.0), (0.0, y_lo, ceiling_z_m), (room_x_m, y_lo, ceiling_z_m), (room_x_m, y_lo, 0.0), floor_mat),
        _quad_mesh("wall_north", (0.0, y_hi, 0.0), (room_x_m, y_hi, 0.0), (room_x_m, y_hi, ceiling_z_m), (0.0, y_hi, ceiling_z_m), floor_mat),
    ]

    half_d = 0.5 * doorway_width_m
    if half_d > 0.0:
        planes.append(
            _quad_mesh("partition_south", (partition_x_m, y_lo, 0.0), (partition_x_m, -half_d, 0.0), (partition_x_m, -half_d, ceiling_z_m), (partition_x_m, y_lo, ceiling_z_m), part_mat)
        )
        planes.append(
            _quad_mesh("partition_north", (partition_x_m, half_d, 0.0), (partition_x_m, y_hi, 0.0), (partition_x_m, y_hi, ceiling_z_m), (partition_x_m, half_d, ceiling_z_m), part_mat)
        )
        if doorway_height_m < ceiling_z_m:
            planes.append(
                _quad_mesh("partition_lintel", (partition_x_m, -half_d, doorway_height_m), (partition_x_m, half_d, doorway_height_m), (partition_x_m, half_d, ceiling_z_m), (partition_x_m, -half_d, ceiling_z_m), part_mat)
            )
    else:
        planes.append(
            _quad_mesh("partition_solid", (partition_x_m, y_lo, 0.0), (partition_x_m, y_hi, 0.0), (partition_x_m, y_hi, ceiling_z_m), (partition_x_m, y_lo, ceiling_z_m), part_mat)
        )

    return SceneManifest(
        scene_id=f"indoor_{partition_material}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum=vertical_datum,
        planes=tuple(planes),
        metadata={
            "scene_kind": "indoor_floor_plan",
            "crs": "ENU_WGS84",
            "geometry_source": "measured_floor_plan",
            "carrier_hz": float(carrier_hz),
            "partition_material": partition_material,
            "doorway_width_m": float(doorway_width_m),
            "material_revision": MATERIAL_REVISION,
        },
    )


def build_moving_trajectory_poses(
    entity_id: str,
    start_enu_m: tuple[float, float, float],
    velocity_enu_mps: tuple[float, float, float],
    epochs_s: Sequence[float],
    *,
    antenna_pattern: str = "iso",
    polarization: str = "H",
) -> list[EndpointPose]:
    """Sample a constant-velocity ENU trajectory into :class:`EndpointPose` frames."""
    p0 = np.asarray(start_enu_m, dtype=np.float64)
    vel = np.asarray(velocity_enu_mps, dtype=np.float64)
    out: list[EndpointPose] = []
    for t_s in epochs_s:
        pos = p0 + vel * float(t_s)
        out.append(
            EndpointPose(
                entity_id=entity_id,
                position_enu_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                velocity_enu_mps=(float(vel[0]), float(vel[1]), float(vel[2])),
                antenna_pattern=antenna_pattern,
                polarization=polarization,
            )
        )
    return out


def build_wide_area_urban_tdoa_scene(
    carrier_hz: float = 915e6,
    *,
    area_span_m: float = 4000.0,
    num_sites: int = 5,
    num_buildings: int = 18,
    building_height_range_m: tuple[float, float] = (18.0, 55.0),
    site_height_m: float = 20.0,
    building_styles: Sequence[str] | None = None,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertical_datum: str = "agl",
) -> MultiSiteLayout:
    """Build a km-scale multi-site urban TDOA scene with mixed LOS, specular multipath, and NLOS blocks."""
    if num_sites < 3:
        raise ValueError("num_sites must be >= 3")
    if area_span_m < 200.0:
        raise ValueError("area_span_m must be >= 200.0")
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    ground_mat = get_itu_material("concrete", carrier_hz)
    if building_styles:
        style_specs = [get_building_style(s) for s in building_styles]
        wall_mats = [get_itu_material(sp.exterior_wall_material, carrier_hz) for sp in style_specs]
        style_names = [sp.name for sp in style_specs]
    else:
        style_names = ["concrete", "brick_masonry", "glass"]
        wall_mats = [
            get_itu_material("concrete", carrier_hz),
            get_itu_material("brick", carrier_hz),
            get_itu_material("glass", carrier_hz),
        ]

    half = 0.65 * float(area_span_m)
    planes: list[dict[str, Any]] = [
        _quad_mesh("ground_urban", (-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0), ground_mat),
    ]

    radius = 0.44 * float(area_span_m)
    rx_poses: list[EndpointPose] = []
    for i in range(int(num_sites)):
        ang = 2.0 * math.pi * i / float(num_sites) + float(rng.uniform(-0.12, 0.12))
        r_i = radius * float(rng.uniform(0.88, 1.08))
        z_i = float(site_height_m) + 18.0 if i == 0 else float(site_height_m) + float(rng.uniform(-4.0, 10.0))
        rx_poses.append(
            EndpointPose(
                entity_id=f"rx{i}",
                position_enu_m=(float(r_i * math.cos(ang)), float(r_i * math.sin(ang)), max(5.0, z_i)),
            )
        )

    core_r = 0.24 * float(area_span_m)
    lo_h, hi_h = float(building_height_range_m[0]), float(building_height_range_m[1])
    target_xy = np.array([120.0, -80.0], dtype=np.float64)
    placed_b = 0
    attempts = 0
    while placed_b < int(num_buildings) and attempts < int(num_buildings) * 12:
        attempts += 1
        cx = float(rng.uniform(-core_r, core_r))
        cy = float(rng.uniform(-core_r, core_r))
        w = float(rng.uniform(45.0, 125.0))
        d = float(rng.uniform(45.0, 125.0))
        if abs(cx - target_xy[0]) < 0.5 * w + 28.0 and abs(cy - target_xy[1]) < 0.5 * d + 28.0:
            continue
        h = float(rng.uniform(lo_h, hi_h))
        mat = wall_mats[placed_b % len(wall_mats)]
        planes.append(
            _box_mesh(
                f"building_{placed_b}",
                x0=cx - 0.5 * w, x1=cx + 0.5 * w, y0=cy - 0.5 * d, y1=cy + 0.5 * d, z0=0.0, z1=h, material=mat,
            )
        )
        placed_b += 1

    p_tgt = np.array([float(target_xy[0]), float(target_xy[1]), 8.0], dtype=np.float64)
    p_last = np.asarray(rx_poses[-1].position_enu_m, dtype=np.float64)
    u_dir = p_last[:2] - p_tgt[:2]
    u_len = max(1e-6, float(np.linalg.norm(u_dir)))
    u_hat = u_dir / u_len
    blk_c = p_tgt[:2] + u_hat * min(380.0, 0.25 * u_len)
    planes.append(
        _box_mesh(
            "building_nlos_blocker",
            x0=float(blk_c[0] - 55.0), x1=float(blk_c[0] + 55.0),
            y0=float(blk_c[1] - 55.0), y1=float(blk_c[1] + 55.0),
            z0=0.0, z1=max(55.0, float(p_last[2]) + 32.0), material=wall_mats[0],
        )
    )

    scene = SceneManifest(
        scene_id=f"urban_tdoa_{round(area_span_m)}m_{num_sites}rx_s{seed}",
        origin_lla=origin_lla,
        vertical_datum=vertical_datum,
        planes=tuple(planes),
        metadata={
            "scene_kind": "wide_area_urban_tdoa",
            "crs": "ENU_WGS84",
            "geometry_source": "seeded_urban_prisms",
            "area_span_m": float(area_span_m),
            "num_sites": int(num_sites),
            "num_buildings": placed_b + 1,
            "building_styles": list(style_names),
            "carrier_hz": float(carrier_hz),
            "seed": int(seed),
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(
        scene=scene,
        rx_poses=tuple(rx_poses),
        suggested_target_enu_m=(float(p_tgt[0]), float(p_tgt[1]), float(p_tgt[2])),
    )


def build_terrain_valley_tdoa_scene(
    carrier_hz: float = 915e6,
    *,
    span_m: float = 8000.0,
    num_sites: int = 4,
    ridge_height_m: float = 180.0,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 1250.0),
    vertical_datum: str = "msl_egm96",
) -> MultiSiteLayout:
    """Build a km-scale terrain valley + ridge diffraction TDOA scene with hilltop LOS and valley NLOS sites."""
    if num_sites < 3:
        raise ValueError("num_sites must be >= 3")
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    gnd_mat = get_itu_material("medium_dry_ground", carrier_hz)
    rock_mat = get_itu_material("concrete", carrier_hz)

    half = 0.60 * float(span_m)
    ridge_x = 0.14 * float(span_m)
    ridge_hw = 0.08 * float(span_m)
    xs = [-half, ridge_x - ridge_hw, ridge_x, ridge_x + ridge_hw, half]
    zs = [0.0, 0.0, float(ridge_height_m), 0.0, 0.0]

    verts: list[list[float]] = []
    for x_v, z_v in zip(xs, zs, strict=True):
        verts.append([float(x_v), -half, float(z_v)])
        verts.append([float(x_v), half, float(z_v)])
    faces: list[list[int]] = []
    for seg in range(len(xs) - 1):
        i = 2 * seg
        faces.append([i, i + 2, i + 3])
        faces.append([i, i + 3, i + 1])

    planes: list[dict[str, Any]] = [
        {"name": "terrain_valley_ridge", "vertices": verts, "faces": faces, "material": gnd_mat},
        _box_mesh(
            "valley_cliff_reflector",
            x0=-0.38 * float(span_m), x1=-0.35 * float(span_m),
            y0=-0.12 * float(span_m), y1=0.12 * float(span_m),
            z0=0.0, z1=0.65 * float(ridge_height_m), material=rock_mat,
        ),
    ]

    r_m = 0.36 * float(span_m)
    rx_poses: list[EndpointPose] = [
        EndpointPose("rx0", (-0.28 * float(span_m), -0.15 * float(span_m), 95.0)),
        EndpointPose("rx1", (-0.18 * float(span_m), 0.34 * float(span_m), 45.0)),
        EndpointPose("rx2", (0.02 * float(span_m), -0.35 * float(span_m), 35.0)),
        EndpointPose("rx3", (0.36 * float(span_m), 0.04 * float(span_m) + float(rng.uniform(-80.0, 80.0)), 18.0)),
    ]
    for i in range(4, int(num_sites)):
        ang = 2.0 * math.pi * i / float(num_sites)
        x_i = float(r_m * math.cos(ang))
        y_i = float(r_m * math.sin(ang))
        z_i = 40.0 if x_i < ridge_x else 20.0
        rx_poses.append(EndpointPose(f"rx{i}", (x_i, y_i, z_i)))
    rx_poses = rx_poses[: int(num_sites)]

    scene = SceneManifest(
        scene_id=f"terrain_valley_{round(span_m)}m_{num_sites}rx_s{seed}",
        origin_lla=origin_lla,
        vertical_datum=vertical_datum,
        planes=tuple(planes),
        metadata={
            "scene_kind": "terrain_valley_tdoa",
            "crs": "ENU_WGS84",
            "geometry_source": "analytic_ridge_dem",
            "span_m": float(span_m),
            "ridge_x_m": float(ridge_x),
            "ridge_height_m": float(ridge_height_m),
            "carrier_hz": float(carrier_hz),
            "seed": int(seed),
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=tuple(rx_poses), suggested_target_enu_m=(-220.0, 60.0, 12.0))


def build_asymmetric_jammed_tdoa_scene(
    carrier_hz: float = 915e6,
    *,
    span_m: float = 5000.0,
    num_sites: int = 4,
    jammed_site_idx: int = 0,
    jammer_offset_m: tuple[float, float, float] = (45.0, 20.0, 0.0),
    seed: int = 42,
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 25.0),
    vertical_datum: str = "agl",
) -> MultiSiteLayout:
    """Build a multi-site layout with a local interferer 40-100 m from one receiver."""
    if num_sites < 3:
        raise ValueError("num_sites must be >= 3")
    j_idx = int(jammed_site_idx) % int(num_sites)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    ground_mat = get_itu_material("medium_dry_ground", carrier_hz)
    half = 0.65 * float(span_m)
    planes: list[dict[str, Any]] = [
        _quad_mesh("ground_open", (-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0), ground_mat),
    ]

    radius = 0.42 * float(span_m)
    rx_poses: list[EndpointPose] = []
    for i in range(int(num_sites)):
        ang = 2.0 * math.pi * i / float(num_sites) + 0.25
        rx_poses.append(
            EndpointPose(
                entity_id=f"rx{i}",
                position_enu_m=(float(radius * math.cos(ang)), float(radius * math.sin(ang)), float(25.0 + rng.uniform(-3.0, 8.0))),
            )
        )

    p_j_rx = np.asarray(rx_poses[j_idx].position_enu_m, dtype=np.float64)
    off = np.asarray(jammer_offset_m, dtype=np.float64)
    jammer_pose = EndpointPose(
        entity_id="local_jammer",
        position_enu_m=(float(p_j_rx[0] + off[0]), float(p_j_rx[1] + off[1]), max(2.0, float(p_j_rx[2] + off[2]))),
    )

    scene = SceneManifest(
        scene_id=f"asymmetric_jammed_{round(span_m)}m_{num_sites}rx_j{j_idx}_s{seed}",
        origin_lla=origin_lla,
        vertical_datum=vertical_datum,
        planes=tuple(planes),
        metadata={
            "scene_kind": "asymmetric_jammed_tdoa",
            "crs": "ENU_WGS84",
            "geometry_source": "analytic_open_ground",
            "span_m": float(span_m),
            "jammed_site_idx": j_idx,
            "carrier_hz": float(carrier_hz),
            "seed": int(seed),
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(
        scene=scene,
        rx_poses=tuple(rx_poses),
        suggested_target_enu_m=(180.0, -140.0, 10.0),
        jammer_pose=jammer_pose,
        jammed_site_idx=j_idx,
    )


def build_canyon_compound_tdoa_scene(
    carrier_hz: float = 2.4e9,
    *,
    span_m: float = 3200.0,
    num_sites: int = 6,
    num_buildings: int = 10,
    wall_height_m: float = 160.0,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 1400.0),
) -> MultiSiteLayout:
    """Build a complex mixed canyon-wall + walled compound 3D TDOA scene with staggered mast heights."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    gnd_mat = get_itu_material("medium_dry_ground", carrier_hz)
    rock_mat = get_itu_material("concrete", carrier_hz)
    bldg_mat = get_itu_material("brick", carrier_hz)

    half = 0.60 * float(span_m)
    xs = np.linspace(-half, half, 13)
    ys = np.array([-half, -780.0, -480.0, -320.0, 0.0, 320.0, 480.0, 780.0, half], dtype=np.float64)
    z_profile = np.array([wall_height_m, wall_height_m, 0.45 * wall_height_m, 0.0, 0.0, 0.0, 0.45 * wall_height_m, wall_height_m, wall_height_m], dtype=np.float64)
    z_grid = np.tile(z_profile[:, None], (1, xs.size))
    planes: list[dict[str, Any]] = [_triangulate_dem_plane("terrain_canyon", xs, ys, z_grid, gnd_mat)]

    tgt_xy = (110.0, -40.0)
    placed = 0
    for _ in range(int(num_buildings) * 6):
        if placed >= int(num_buildings):
            break
        cx = float(rng.uniform(-420.0, 420.0))
        cy = float(rng.uniform(-220.0, 220.0))
        w = float(rng.uniform(35.0, 85.0))
        d = float(rng.uniform(30.0, 70.0))
        if abs(cx - tgt_xy[0]) < 0.5 * w + 25.0 and abs(cy - tgt_xy[1]) < 0.5 * d + 25.0:
            continue
        h = float(rng.uniform(12.0, 34.0))
        planes.append(_box_mesh(f"compound_bldg_{placed}", x0=cx - 0.5 * w, x1=cx + 0.5 * w, y0=cy - 0.5 * d, y1=cy + 0.5 * d, z0=0.0, z1=h, material=bldg_mat if placed % 2 else rock_mat))
        placed += 1

    rx_specs = [
        (-950.0, -560.0, wall_height_m * 0.72 + 18.0),
        (880.0, -520.0, wall_height_m * 0.65 + 15.0),
        (980.0, 560.0, wall_height_m * 0.70 + 18.0),
        (-920.0, 540.0, wall_height_m * 0.60 + 20.0),
        (-320.0, -180.0, 22.0),
        (380.0, 170.0, 28.0),
    ]
    rx_poses = tuple(EndpointPose(f"rx{i}", rx_specs[i]) for i in range(min(int(num_sites), len(rx_specs))))
    scene = SceneManifest(
        scene_id=f"canyon_compound_{round(span_m)}m_{len(rx_poses)}rx_s{seed}",
        origin_lla=origin_lla,
        vertical_datum="agl",
        planes=tuple(planes),
        metadata={
            "scene_kind": "canyon_compound_tdoa",
            "crs": "ENU_WGS84",
            "geometry_source": "parametric_canyon_compound",
            "carrier_hz": float(carrier_hz),
            "nominal_ground_m": 0.0,
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=rx_poses, suggested_target_enu_m=(tgt_xy[0], tgt_xy[1], 45.0))


def _synthetic_terrain_heightfield(
    terrain_type: str,
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    *,
    span_m: float,
    seed: int,
) -> np.ndarray:
    xx, yy = np.meshgrid(xs_m, ys_m)
    half = max(0.5 * float(span_m), 1.0)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    if terrain_type == "flat_plains":
        return 100.0 + 0.0004 * xx + 0.0003 * yy
    if terrain_type == "rolling_hills":
        ph1, ph2 = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.0, 2.0 * math.pi))
        return (
            180.0
            + 65.0 * np.sin(2.0 * math.pi * xx / (0.65 * half) + ph1) * np.cos(2.0 * math.pi * yy / (0.8 * half))
            + 38.0 * np.sin(2.0 * math.pi * (0.7 * xx + 0.6 * yy) / (0.45 * half) + ph2)
        )
    if terrain_type == "canyon_corridor":
        dist_y = np.abs(yy) / (0.28 * half)
        walls = np.clip((dist_y - 0.35) / 0.55, 0.0, 1.8) ** 1.45 * 290.0
        meander = 25.0 * np.sin(2.0 * math.pi * xx / (0.9 * half))
        return 220.0 + walls + meander
    # Default: basin_ridge (wide arid basin flanked by asymmetric ridges with pass notch)
    z = np.full_like(xx, 400.0, dtype=np.float64)
    z += 0.0012 * np.abs(xx) + 0.0005 * np.abs(yy)
    west_rise = np.clip((-0.50 * half - xx) / (0.25 * half), 0.0, 1.6) ** 1.35 * 680.0
    notch = 1.0 - 0.55 * np.exp(-((yy - 0.35 * half) / (0.14 * half)) ** 2)
    east_rise = np.clip((xx - 0.56 * half) / (0.28 * half), 0.0, 1.5) ** 1.25 * 490.0
    return z + west_rise * notch + east_rise


def build_synthetic_rural_scene(
    carrier_hz: float = 915e6,
    *,
    terrain_type: str = "basin_ridge",
    num_sites: int = 8,
    subset: str = "all",
    span_m: float = 40_000.0,
    mast_agl_m: float = 10.0,
    include_structures: bool = True,
    dem_npz_path: str | Path | None = None,
    grid_stride: int = 3,
    target_enu_m: tuple[float, float, float] | None = None,
    target_agl_m: float = 150.0,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = SYNTHETIC_ORIGIN_LLA,
) -> MultiSiteLayout:
    """Build a fully synthetic wide-area rural multi-site scene with analytic terrain & optional outbuildings."""
    t_type = str(terrain_type).lower().strip()
    if t_type not in _RURAL_TERRAIN_TYPES:
        raise ValueError(f"Unsupported terrain_type {terrain_type!r}; expected one of {_RURAL_TERRAIN_TYPES}")
    sub = str(subset).lower().strip()
    if sub not in ("all", "corners", "perimeter"):
        raise ValueError(f"Unsupported subset {subset!r}; expected 'all', 'corners', or 'perimeter'")
    n_sites = max(3, int(num_sites))
    span = max(2_000.0, float(span_m))
    half = 0.5 * span
    stride = max(1, int(grid_stride))

    gnd_key = "very_dry_ground" if t_type == "basin_ridge" else ("wet_ground" if t_type == "flat_plains" else "medium_dry_ground")
    gnd_mat = get_itu_material(gnd_key, carrier_hz)

    geom_source = f"synthetic_{t_type}"
    p_dem = Path(dem_npz_path) if dem_npz_path is not None else None
    if p_dem is not None and p_dem.is_file():
        with np.load(p_dem, allow_pickle=False) as dz:
            raw_x = np.asarray(dz["xs_km"], dtype=np.float64) * 1000.0
            raw_y = np.asarray(dz["ys_km"], dtype=np.float64) * 1000.0
            raw_z = np.asarray(dz["dem_m"], dtype=np.float64)
        xm = (raw_x >= -half) & (raw_x <= half)
        ym = (raw_y >= -half) & (raw_y <= half)
        xs_m = raw_x[xm][::stride]
        ys_m = raw_y[ym][::stride]
        z_m = raw_z[np.ix_(ym, xm)][::stride, ::stride]
        geom_source = f"dem:{p_dem.name}"
    else:
        xs_m = np.linspace(-half, half, 25)
        ys_m = np.linspace(-half, half, 25)
        z_m = _synthetic_terrain_heightfield(t_type, xs_m, ys_m, span_m=span, seed=seed)

    planes: list[dict[str, Any]] = [_triangulate_dem_plane(f"terrain_rural_{t_type}", xs_m, ys_m, z_m, gnd_mat)]

    # Optional isolated rural wood-frame barn and corrugated-steel equipment shed
    if include_structures:
        wood_style = get_building_style("wood_frame")
        steel_style = get_building_style("industrial_steel")
        bx, by = -0.06 * span, 0.04 * span
        bz = _bilinear_sample_grid(xs_m, ys_m, z_m, bx, by)
        planes.append(
            _box_mesh(
                "rural_wood_barn",
                x0=bx - 12.0, x1=bx + 12.0, y0=by - 8.0, y1=by + 8.0, z0=bz, z1=bz + 9.0,
                material=get_itu_material(wood_style.exterior_wall_material, carrier_hz),
            )
        )
        sx, sy = 0.05 * span, -0.05 * span
        sz = _bilinear_sample_grid(xs_m, ys_m, z_m, sx, sy)
        planes.append(
            _box_mesh(
                "rural_steel_shed",
                x0=sx - 10.0, x1=sx + 10.0, y0=sy - 7.0, y1=sy + 7.0, z0=sz, z1=sz + 6.5,
                material=get_itu_material(steel_style.exterior_wall_material, carrier_hz),
            )
        )

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    if sub == "corners":
        use_n = 4
        ring_r = 0.36 * span
        base_angles = [math.pi * 0.25 + k * math.pi * 0.5 for k in range(4)]
    elif sub == "perimeter":
        use_n = max(4, n_sites)
        ring_r = 0.43 * span
        base_angles = [2.0 * math.pi * k / float(use_n) for k in range(use_n)]
    else:
        use_n = n_sites
        ring_r = 0.32 * span
        base_angles = [2.0 * math.pi * k / float(use_n) for k in range(use_n)]

    rx_poses: list[EndpointPose] = []
    for i, ang in enumerate(base_angles):
        r_i = ring_r * (1.0 if sub == "corners" else float(rng.uniform(0.84, 1.08)))
        e_m = float(r_i * math.cos(ang))
        n_m = float(r_i * math.sin(ang))
        z_surf = _bilinear_sample_grid(xs_m, ys_m, z_m, e_m, n_m)
        rx_poses.append(EndpointPose(entity_id=f"rural_site_{i}", position_enu_m=(e_m, n_m, z_surf + float(mast_agl_m))))

    if target_enu_m is not None:
        tgt_pos = tuple(float(v) for v in target_enu_m)
    else:
        tx_x, tx_y = 0.04 * span, 0.07 * span
        tgt_pos = (tx_x, tx_y, _bilinear_sample_grid(xs_m, ys_m, z_m, tx_x, tx_y) + float(target_agl_m))

    ds_x = max(1, xs_m.size // 21)
    ds_y = max(1, ys_m.size // 21)
    scene = SceneManifest(
        scene_id=f"synthetic_rural_{t_type}_{sub}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum="msl_egm96",
        planes=tuple(planes),
        metadata={
            "scene_kind": "synthetic_rural",
            "terrain_type": t_type,
            "subset": sub,
            "crs": "ENU_WGS84",
            "geometry_source": geom_source,
            "carrier_hz": float(carrier_hz),
            "mast_agl_m": float(mast_agl_m),
            "nominal_ground_m": float(np.median(z_m)),
            "dem_xs_m": np.round(xs_m[::ds_x], 1).tolist(),
            "dem_ys_m": np.round(ys_m[::ds_y], 1).tolist(),
            "dem_z_m": np.round(z_m[::ds_y, ::ds_x], 1).tolist(),
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=tuple(rx_poses), suggested_target_enu_m=tgt_pos)


def build_synthetic_urban_scene(
    carrier_hz: float = 915e6,
    *,
    district_type: str = "mixed_campus",
    layout_mode: str = "1_roof_scalar",
    num_buildings: int = 24,
    building_styles: Sequence[str] | None = None,
    include_rooftop_parapet: bool = True,
    include_diffuse_clutter: bool = False,
    roof_agl_m: float = 20.0,
    dem_npz_path: str | Path | None = None,
    grid_stride: int = 3,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = SYNTHETIC_ORIGIN_LLA,
) -> MultiSiteLayout:
    """Build a fully synthetic urban/campus propagation scene mixing architectural building styles."""
    d_type = str(district_type).lower().strip()
    if d_type not in _URBAN_DISTRICTS:
        raise ValueError(f"Unsupported district_type {district_type!r}; expected one of {_URBAN_DISTRICTS}")
    mode = str(layout_mode).lower().strip()
    if mode not in ("1_roof_scalar", "1_roof_8port_ring", "4_roof_urban", "6_roof_urban", "street_canyon"):
        raise ValueError(f"Unsupported layout_mode {layout_mode!r}")

    district_defaults: dict[str, dict[str, Any]] = {
        "downtown_core": {
            "styles": ("leed_low_e", "concrete", "metal_frame"),
            "h_range": (28.0, 95.0),
            "fp_range": (38.0, 82.0),
            "ground": "concrete",
        },
        "mixed_campus": {
            "styles": ("concrete", "brick_masonry", "leed_low_e", "metal_frame"),
            "h_range": (12.0, 36.0),
            "fp_range": (30.0, 75.0),
            "ground": "medium_dry_ground",
        },
        "suburban_residential": {
            "styles": ("wood_frame", "brick_masonry"),
            "h_range": (6.0, 12.0),
            "fp_range": (14.0, 28.0),
            "ground": "vegetation",
        },
        "industrial_park": {
            "styles": ("industrial_steel", "concrete", "metal_frame"),
            "h_range": (9.0, 20.0),
            "fp_range": (45.0, 110.0),
            "ground": "concrete",
        },
    }
    cfg = district_defaults[d_type]
    style_list = [get_building_style(s) for s in (building_styles or cfg["styles"])]
    gnd_mat = get_itu_material(cfg["ground"], carrier_hz)
    conc_mat = get_itu_material("concrete", carrier_hz)
    metal_mat = get_itu_material("metal_deck", carrier_hz)

    geom_source = f"synthetic_urban_{d_type}"
    p_dem = Path(dem_npz_path) if dem_npz_path is not None else None
    stride = max(1, int(grid_stride))
    if p_dem is not None and p_dem.is_file():
        with np.load(p_dem, allow_pickle=False) as dz:
            raw_x = np.asarray(dz["xs_km"], dtype=np.float64) * 1000.0
            raw_y = np.asarray(dz["ys_km"], dtype=np.float64) * 1000.0
            raw_z = np.asarray(dz["dem_m"], dtype=np.float64)
        xm = (raw_x >= -3000.0) & (raw_x <= 3000.0)
        ym = (raw_y >= -3000.0) & (raw_y <= 3000.0)
        xs_m = raw_x[xm][::stride]
        ys_m = raw_y[ym][::stride]
        z_m = raw_z[np.ix_(ym, xm)][::stride, ::stride]
        z_m = z_m - float(z_m[int(np.argmin(np.abs(ys_m))), int(np.argmin(np.abs(xs_m)))]) + float(origin_lla[2])
        geom_source = f"dem:{p_dem.name}"
    else:
        xs_m = np.linspace(-3000.0, 3000.0, 17)
        ys_m = np.linspace(-3000.0, 3000.0, 17)
        xx, yy = np.meshgrid(xs_m, ys_m)
        z_m = float(origin_lla[2]) + 0.003 * (yy - 0.4 * xx) + 8.0 * np.exp(-(((xx + 1200.0) ** 2 + (yy - 900.0) ** 2) / (1600.0**2)))

    def _gz(x_v: float, y_v: float) -> float:
        return _bilinear_sample_grid(xs_m, ys_m, z_m, x_v, y_v)

    planes: list[dict[str, Any]] = [_triangulate_dem_plane(f"terrain_urban_{d_type}", xs_m, ys_m, z_m, gnd_mat)]

    # Deterministic inner ring of 7 core reflectors + seeded outer blocks
    core_blocks = [
        (220.0, 140.0, 55.0, 34.0, 12.0),
        (-310.0, 260.0, 70.0, 42.0, -25.0),
        (410.0, -290.0, 62.0, 38.0, 35.0),
        (-480.0, -340.0, 80.0, 48.0, 8.0),
        (680.0, 520.0, 95.0, 40.0, 42.0),
        (-740.0, 610.0, 65.0, 50.0, -15.0),
        (920.0, -640.0, 85.0, 45.0, 0.0),
    ]
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    lo_h, hi_h = cfg["h_range"]
    lo_fp, hi_fp = cfg["fp_range"]
    all_blocks: list[tuple[float, float, float, float, float, float]] = [
        (cx, cy, w, d, float(rng.uniform(lo_h, hi_h)), yaw) for cx, cy, w, d, yaw in core_blocks
    ]
    for _ in range(max(0, int(num_buildings) - len(core_blocks))):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.uniform(220.0, 2200.0))
        all_blocks.append(
            (
                rad * math.cos(ang),
                rad * math.sin(ang),
                float(rng.uniform(lo_fp, hi_fp)),
                float(rng.uniform(lo_fp, hi_fp)),
                float(rng.uniform(lo_h, hi_h)),
                float(rng.uniform(-90.0, 90.0)),
            )
        )

    style_counts: dict[str, int] = {}
    for bi, (cx, cy, w, d, h, yaw) in enumerate(all_blocks):
        sp = style_list[bi % len(style_list)]
        style_counts[sp.name] = style_counts.get(sp.name, 0) + 1
        # LEED low-E curtain walls expose reflective glazing over high fraction of facade
        mat_name = sp.window_material if (sp.name == "leed_low_e" and sp.window_to_wall_ratio >= 0.5) else sp.exterior_wall_material
        gz = _gz(cx, cy)
        planes.append(
            _rotated_box_mesh(
                f"urban_bldg_{sp.name}_{bi}",
                cx=cx, cy=cy, w=w, d=d, z0=gz, z1=gz + h, yaw_deg=yaw,
                material=get_itu_material(mat_name, carrier_hz),
            )
        )

    z_origin_gnd = _gz(0.0, 0.0)
    z_rx0 = z_origin_gnd + float(roof_agl_m)
    if include_rooftop_parapet:
        planes.append(
            _rotated_box_mesh("urban_roof_penthouse_e", cx=28.0, cy=6.0, w=12.0, d=18.0, z0=z_origin_gnd + 12.0, z1=z_rx0 + 10.0, yaw_deg=0.0, material=conc_mat)
        )
        planes.append(
            _rotated_box_mesh("urban_roof_hvac_n", cx=-6.0, cy=36.0, w=16.0, d=8.0, z0=z_origin_gnd + 12.0, z1=z_rx0 + 8.0, yaw_deg=15.0, material=metal_mat)
        )
        planes.append(
            _rotated_box_mesh("urban_roof_parapet_sw", cx=-44.0, cy=-34.0, w=22.0, d=6.0, z0=z_origin_gnd + 10.0, z1=z_rx0 + 12.0, yaw_deg=-35.0, material=get_itu_material(style_list[0].exterior_wall_material, carrier_hz))
        )

    rx_poses: list[EndpointPose] = []
    if mode == "1_roof_scalar":
        rx_poses.append(EndpointPose("urban_rx_0", (0.0, 0.0, z_rx0)))
    elif mode == "1_roof_8port_ring":
        lam = 299_792_458.0 / float(carrier_hz)
        ring_r = min(0.65, max(0.18, 0.65 * lam))
        for k in range(8):
            az_k = 2.0 * math.pi * k / 8.0
            rx_poses.append(EndpointPose(f"urban_port_{k}", (ring_r * math.sin(az_k), ring_r * math.cos(az_k), z_rx0), antenna_pattern="iso"))
    elif mode == "street_canyon":
        rx_poses.append(EndpointPose("urban_rx_0", (-80.0, -4.0, z_origin_gnd + 8.0)))
        rx_poses.append(EndpointPose("urban_rx_1", (90.0, 4.0, z_origin_gnd + 8.0)))
        rx_poses.append(EndpointPose("urban_rx_2", (0.0, 120.0, z_origin_gnd + 18.0)))
        rx_poses.append(EndpointPose("urban_rx_3", (0.0, -120.0, z_origin_gnd + 18.0)))
    else:
        n_roof = 4 if mode == "4_roof_urban" else 6
        roof_anchors = [
            ("urban_rx_0", 0.0, 0.0, float(roof_agl_m)),
            ("urban_rx_1", 680.0, 520.0, 30.0),
            ("urban_rx_2", -740.0, 610.0, 39.0),
            ("urban_rx_3", 920.0, -640.0, 28.0),
            ("urban_rx_4", -480.0, -340.0, 34.0),
            ("urban_rx_5", 410.0, -290.0, 22.0),
        ]
        for rid, rx_x, rx_y, rx_h in roof_anchors[:n_roof]:
            rx_poses.append(EndpointPose(rid, (rx_x, rx_y, _gz(rx_x, rx_y) + rx_h)))

    tgt_x, tgt_y = 140.0, -90.0
    tgt_z = _gz(tgt_x, tgt_y) + 38.0
    ds_x = max(1, xs_m.size // 17)
    ds_y = max(1, ys_m.size // 17)
    scene = SceneManifest(
        scene_id=f"synthetic_urban_{d_type}_{mode}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum="msl_egm96",
        planes=tuple(planes),
        metadata={
            "scene_kind": "synthetic_urban",
            "district_type": d_type,
            "layout_mode": mode,
            "building_styles": [s.name for s in style_list],
            "style_counts": style_counts,
            "crs": "ENU_WGS84",
            "geometry_source": geom_source,
            "carrier_hz": float(carrier_hz),
            "roof_agl_m": float(roof_agl_m),
            "nominal_ground_m": float(z_origin_gnd),
            "dem_xs_m": np.round(xs_m[::ds_x], 1).tolist(),
            "dem_ys_m": np.round(ys_m[::ds_y], 1).tolist(),
            "dem_z_m": np.round(z_m[::ds_y, ::ds_x], 1).tolist(),
            "material_revision": MATERIAL_REVISION,
            **(
                {
                    "diffuse_scatterers": [
                        {"id": "hvac_ne", "pos_enu_m": (18.0, 22.0, z_rx0 + 2.5), "vel_enu_mps": (0.0, 0.0, 0.0), "rcs_m2": 6.0},
                        {"id": "parapet_e", "pos_enu_m": (24.0, -8.0, z_rx0 + 1.5), "vel_enu_mps": (0.0, 0.0, 0.0), "rcs_m2": 4.5},
                        {"id": "vent_w", "pos_enu_m": (-16.0, 12.0, z_rx0 + 3.0), "vel_enu_mps": (0.0, 0.0, 0.0), "rcs_m2": 3.5},
                        {"id": "penthouse_se", "pos_enu_m": (55.0, -42.0, z_rx0 + 7.5), "vel_enu_mps": (0.0, 0.0, 0.0), "rcs_m2": 10.0},
                        {"id": "mast_nw", "pos_enu_m": (-38.0, 28.0, z_rx0 + 5.0), "vel_enu_mps": (0.0, 0.0, 0.0), "rcs_m2": 8.0},
                        {"id": "tower_s", "pos_enu_m": (12.0, -95.0, z_rx0 + 9.0), "vel_enu_mps": (0.0, 0.0, 0.0), "rcs_m2": 12.0},
                    ]
                }
                if include_diffuse_clutter
                else {}
            ),
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=tuple(rx_poses), suggested_target_enu_m=(tgt_x, tgt_y, tgt_z))


def build_synthetic_building_scene(
    carrier_hz: float = 2.4e9,
    *,
    building_style: str = "concrete",
    scenario_mode: str = "outdoor_to_indoor",
    length_m: float = 18.0,
    width_m: float = 12.0,
    floor_height_m: float = 3.2,
    num_floors: int = 1,
    num_windows_per_wall: int = 3,
    window_to_wall_ratio: float | None = None,
    include_interior_partitions: bool = True,
    num_rx: int = 1,
    rx_array_n: int = 1,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = SYNTHETIC_ORIGIN_LLA,
) -> MultiSiteLayout:
    """Build a synthetic architectural building with windowed walls, mullions, slabs, and style-specific ITU materials.

    Supported ``building_style`` values:
      ``concrete``, ``wood_frame``, ``metal_frame``, ``leed_low_e`` (IR/RF-reflective film glass),
      ``brick_masonry``, and ``industrial_steel``.
    """
    _ = seed
    spec = get_building_style(building_style)
    mode = str(scenario_mode).lower().strip()
    if mode not in _BUILDING_MODES:
        raise ValueError(f"Unsupported scenario_mode {scenario_mode!r}; expected one of {_BUILDING_MODES}")

    n_fl = max(2, int(num_floors)) if mode == "multi_floor" else max(1, int(num_floors))
    L = max(6.0, float(length_m))
    W = max(5.0, float(width_m))
    hw = 0.5 * W
    H = max(2.4, float(floor_height_m))
    H_tot = n_fl * H
    wwr = float(spec.window_to_wall_ratio if window_to_wall_ratio is None else window_to_wall_ratio)
    n_win = max(0, int(num_windows_per_wall))

    ext_mat = get_itu_material(spec.exterior_wall_material, carrier_hz)
    win_mat = get_itu_material(spec.window_material, carrier_hz)
    part_mat = get_itu_material(spec.interior_partition_material, carrier_hz)
    fl_mat = get_itu_material(spec.floor_material, carrier_hz)
    ceil_mat = get_itu_material(spec.ceiling_material, carrier_hz)
    roof_mat = get_itu_material(spec.roof_material, carrier_hz)
    mul_mat = get_itu_material(spec.mullion_material, carrier_hz)
    gnd_mat = get_itu_material("medium_dry_ground", carrier_hz)

    planes: list[dict[str, Any]] = [
        _quad_mesh("ground_exterior", (-35.0, -35.0, 0.0), (L + 35.0, -35.0, 0.0), (L + 35.0, 35.0, 0.0), (-35.0, 35.0, 0.0), gnd_mat),
        _quad_mesh("slab_floor_0", (0.0, -hw, 0.02), (L, -hw, 0.02), (L, hw, 0.02), (0.0, hw, 0.02), fl_mat),
        _quad_mesh("slab_roof", (0.0, -hw, H_tot), (0.0, hw, H_tot), (L, hw, H_tot), (L, -hw, H_tot), roof_mat),
    ]

    for fi in range(n_fl):
        zf0 = fi * H
        zf1 = (fi + 1) * H
        if fi > 0:
            planes.append(_quad_mesh(f"slab_floor_{fi}", (0.0, -hw, zf0), (L, -hw, zf0), (L, hw, zf0), (0.0, hw, zf0), fl_mat))
        if fi < n_fl - 1:
            planes.append(_quad_mesh(f"slab_ceiling_{fi}", (0.0, -hw, zf1 - 0.05), (0.0, hw, zf1 - 0.05), (L, hw, zf1 - 0.05), (L, -hw, zf1 - 0.05), ceil_mat))

        # Four windowed exterior facades per floor
        for wname, p0, p1 in (
            (f"wall_west_f{fi}", (0.0, -hw), (0.0, hw)),
            (f"wall_east_f{fi}", (L, -hw), (L, hw)),
            (f"wall_south_f{fi}", (0.0, -hw), (L, -hw)),
            (f"wall_north_f{fi}", (0.0, hw), (L, hw)),
        ):
            planes.extend(
                _windowed_wall_meshes(
                    wname, p0, p1, z0=zf0, z1=zf1,
                    wall_mat=ext_mat, window_mat=win_mat, mullion_mat=mul_mat,
                    num_windows=n_win, window_to_wall_ratio=wwr,
                )
            )

        # Optional interior room divider leaving a doorway opening offset toward +y
        if include_interior_partitions:
            px = 0.55 * L
            dy0, dy1 = 0.8, 2.0
            planes.append(_quad_mesh(f"partition_s_f{fi}", (px, -hw, zf0), (px, dy0, zf0), (px, dy0, zf1), (px, -hw, zf1), part_mat))
            planes.append(_quad_mesh(f"partition_n_f{fi}", (px, dy1, zf0), (px, hw, zf0), (px, hw, zf1), (px, dy1, zf1), part_mat))
            planes.append(_quad_mesh(f"partition_lintel_f{fi}", (px, dy0, zf0 + 2.1), (px, dy1, zf0 + 2.1), (px, dy1, zf1), (px, dy0, zf1), part_mat))

    # Align O2I direct line cleanly through center window bay (y=0.0, z=0.5*H for odd n_win)
    z_mid0 = 0.5 * H
    if mode == "outdoor_to_indoor":
        rx_pt = (-12.0, 0.0, z_mid0)
        tgt_pt = (0.30 * L, 0.0, z_mid0)
        perimeter_rxs = [
            ("bldg_rx_0", rx_pt),
            ("bldg_rx_1", (L + 12.0, 0.0, z_mid0)),
            ("bldg_rx_2", (0.5 * L, -hw - 12.0, z_mid0)),
            ("bldg_rx_3", (0.5 * L, hw + 12.0, z_mid0)),
        ]
    elif mode == "indoor_to_indoor":
        rx_pt = (0.20 * L, -0.5, z_mid0)
        tgt_pt = (0.78 * L, -0.5, z_mid0)
        perimeter_rxs = [(f"bldg_rx_{i}", (0.20 * L + i * 1.2, -0.5 + (0.6 if i % 2 else -0.6), z_mid0)) for i in range(max(1, int(num_rx)))]
    else:  # multi_floor
        rx_pt = (0.25 * L, -0.4, 0.5 * H)
        tgt_pt = (0.35 * L, 0.2, H + 0.5 * H)
        perimeter_rxs = [(f"bldg_rx_{i}", (0.25 * L + i * 2.0, -0.4, 0.5 * H)) for i in range(max(1, int(num_rx)))]

    rx_poses: list[EndpointPose] = []
    if int(rx_array_n) > 1:
        lam = 299_792_458.0 / float(carrier_hz)
        r_uca = 0.5 * lam / max(1e-3, 2.0 * math.sin(math.pi / float(rx_array_n)))
        for k in range(int(rx_array_n)):
            ang = 2.0 * math.pi * k / float(rx_array_n)
            rx_poses.append(EndpointPose(f"bldg_ant_{k}", (rx_pt[0] + r_uca * math.sin(ang), rx_pt[1] + r_uca * math.cos(ang), rx_pt[2])))
    else:
        for rid, pos in perimeter_rxs[: max(1, int(num_rx))]:
            rx_poses.append(EndpointPose(rid, pos))

    scene = SceneManifest(
        scene_id=f"synthetic_building_{spec.name}_{mode}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum="floor_agl",
        planes=tuple(planes),
        metadata={
            "scene_kind": "synthetic_building",
            "building_style": spec.name,
            "building_style_description": spec.description,
            "itu_p2109_class": spec.itu_p2109_class,
            "exterior_wall_material": spec.exterior_wall_material,
            "window_material": spec.window_material,
            "interior_partition_material": spec.interior_partition_material,
            "floor_material": spec.floor_material,
            "ceiling_material": spec.ceiling_material,
            "roof_material": spec.roof_material,
            "window_to_wall_ratio": round(wwr, 4),
            "num_windows_per_wall": n_win,
            "num_floors": n_fl,
            "scenario_mode": mode,
            "crs": "ENU_WGS84",
            "geometry_source": "synthetic_architectural_envelope",
            "carrier_hz": float(carrier_hz),
            "nominal_ground_m": 0.0,
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=tuple(rx_poses), suggested_target_enu_m=tgt_pt)


def build_indoor_hallway_scene(
    carrier_hz: float = 2.4e9,
    *,
    geometry: str = "L_corridor",
    corridor_length_m: float = 36.0,
    branch_length_m: float = 22.0,
    corridor_width_m: float = 3.2,
    ceiling_z_m: float = 3.0,
    include_metal_elevator: bool = True,
    building_style: str | None = None,
    num_rx: int = 1,
    rx_array_n: int = 1,
    origin_lla: tuple[float, float, float] = (0.0, 0.0, 50.0),
) -> MultiSiteLayout:
    """Build an indoor hallway floor plan (straight, L-corridor, or T-junction) for heavy-multipath tests."""
    geom = str(geometry).lower().strip()
    if geom not in ("straight", "l_corridor", "t_junction"):
        raise ValueError(f"Unsupported hallway geometry {geometry!r}")

    if building_style is not None:
        sp = get_building_style(building_style)
        conc_mat = get_itu_material(sp.exterior_wall_material, carrier_hz)
        part_mat = get_itu_material(sp.interior_partition_material, carrier_hz)
        floor_mat = get_itu_material(sp.floor_material, carrier_hz)
        ceil_mat = get_itu_material(sp.ceiling_material, carrier_hz)
        style_name: str | None = sp.name
    else:
        conc_mat = get_itu_material("concrete", carrier_hz)
        part_mat = get_itu_material("plasterboard", carrier_hz)
        floor_mat = conc_mat
        ceil_mat = conc_mat
        style_name = None
    metal_mat = {"name": "elevator_metal", "relative_permittivity": 1.0, "conductivity": 1.0e6, "thickness": 0.04}

    L = float(corridor_length_m)
    B = float(branch_length_m)
    W = float(corridor_width_m)
    hw = 0.5 * W
    H = float(ceiling_z_m)

    planes: list[dict[str, Any]] = []
    if geom == "straight":
        planes.extend([
            _quad_mesh("floor_main", (0.0, -hw, 0.0), (L, -hw, 0.0), (L, hw, 0.0), (0.0, hw, 0.0), floor_mat),
            _quad_mesh("ceiling_main", (0.0, -hw, H), (0.0, hw, H), (L, hw, H), (L, -hw, H), ceil_mat),
            _quad_mesh("wall_south", (0.0, -hw, 0.0), (L, -hw, 0.0), (L, -hw, H), (0.0, -hw, H), conc_mat),
            _quad_mesh("wall_north", (0.0, hw, 0.0), (0.0, hw, H), (L, hw, H), (L, hw, 0.0), conc_mat),
            _quad_mesh("wall_west", (0.0, -hw, 0.0), (0.0, -hw, H), (0.0, hw, H), (0.0, hw, 0.0), conc_mat),
            _quad_mesh("wall_east", (L, -hw, 0.0), (L, hw, 0.0), (L, hw, H), (L, -hw, H), conc_mat),
        ])
        if include_metal_elevator:
            planes.append(_quad_mesh("metal_elevator_east", (L - 0.05, -1.0, 0.0), (L - 0.05, 1.0, 0.0), (L - 0.05, 1.0, 2.4), (L - 0.05, -1.0, 2.4), metal_mat))
        planes.append(_quad_mesh("partition_mid_north", (0.55 * L, hw - 0.25, 0.0), (0.72 * L, hw - 0.25, 0.0), (0.72 * L, hw - 0.25, H), (0.55 * L, hw - 0.25, H), part_mat))
        rx_pt = (3.5, -0.3, 1.5)
        tgt_pt = (19.5, 0.4, 1.5)
    elif geom == "l_corridor":
        xc = L - W
        y_top = hw + B
        planes.extend([
            _quad_mesh("floor_main", (0.0, -hw, 0.0), (L, -hw, 0.0), (L, y_top, 0.0), (0.0, y_top, 0.0), floor_mat),
            _quad_mesh("ceiling_main", (0.0, -hw, H), (0.0, y_top, H), (L, y_top, H), (L, -hw, H), ceil_mat),
            _quad_mesh("wall_south", (0.0, -hw, 0.0), (L, -hw, 0.0), (L, -hw, H), (0.0, -hw, H), conc_mat),
            _quad_mesh("wall_east", (L, -hw, 0.0), (L, y_top, 0.0), (L, y_top, H), (L, -hw, H), conc_mat),
            _quad_mesh("wall_west_main", (0.0, -hw, 0.0), (0.0, -hw, H), (0.0, hw, H), (0.0, hw, 0.0), conc_mat),
            _quad_mesh("wall_north_main", (0.0, hw, 0.0), (0.0, hw, H), (xc, hw, H), (xc, hw, 0.0), part_mat),
            _quad_mesh("wall_branch_west", (xc, hw, 0.0), (xc, hw, H), (xc, y_top, H), (xc, y_top, 0.0), conc_mat),
            _quad_mesh("wall_branch_north", (xc, y_top, 0.0), (L, y_top, 0.0), (L, y_top, H), (xc, y_top, H), conc_mat),
        ])
        if include_metal_elevator:
            planes.append(_quad_mesh("metal_elevator_corner", (L - 0.05, -1.2, 0.0), (L - 0.05, 1.2, 0.0), (L - 0.05, 1.2, 2.5), (L - 0.05, -1.2, 2.5), metal_mat))
        rx_pt = (4.5, -0.35, 1.5)
        tgt_pt = (xc + 0.5 * W, hw + 0.45 * B, 1.5)
    else:
        xc = L - W
        yb = hw + B
        planes.extend([
            _quad_mesh("floor_main", (0.0, -yb, 0.0), (L, -yb, 0.0), (L, yb, 0.0), (0.0, yb, 0.0), floor_mat),
            _quad_mesh("ceiling_main", (0.0, -yb, H), (0.0, yb, H), (L, yb, H), (L, -yb, H), ceil_mat),
            _quad_mesh("wall_east_full", (L, -yb, 0.0), (L, yb, 0.0), (L, yb, H), (L, -yb, H), conc_mat),
            _quad_mesh("wall_west_stem", (0.0, -hw, 0.0), (0.0, -hw, H), (0.0, hw, H), (0.0, hw, 0.0), conc_mat),
            _quad_mesh("wall_south_stem", (0.0, -hw, 0.0), (xc, -hw, 0.0), (xc, -hw, H), (0.0, -hw, H), part_mat),
            _quad_mesh("wall_north_stem", (0.0, hw, 0.0), (0.0, hw, H), (xc, hw, H), (xc, hw, 0.0), part_mat),
            _quad_mesh("wall_cross_west_n", (xc, hw, 0.0), (xc, hw, H), (xc, yb, H), (xc, yb, 0.0), conc_mat),
            _quad_mesh("wall_cross_west_s", (xc, -yb, 0.0), (xc, -hw, 0.0), (xc, -hw, H), (xc, -yb, H), conc_mat),
            _quad_mesh("wall_cross_north", (xc, yb, 0.0), (L, yb, 0.0), (L, yb, H), (xc, yb, H), conc_mat),
            _quad_mesh("wall_cross_south", (xc, -yb, 0.0), (xc, -yb, H), (L, -yb, H), (L, -yb, 0.0), conc_mat),
        ])
        if include_metal_elevator:
            planes.append(_quad_mesh("metal_elevator_t", (L - 0.05, -1.2, 0.0), (L - 0.05, 1.2, 0.0), (L - 0.05, 1.2, 2.5), (L - 0.05, -1.2, 2.5), metal_mat))
        rx_pt = (4.5, 0.2, 1.5)
        tgt_pt = (xc + 0.5 * W, hw + 0.5 * B, 1.5)

    rx_poses: list[EndpointPose] = []
    if rx_array_n > 1:
        lam = 299_792_458.0 / float(carrier_hz)
        r_uca = 0.5 * lam / max(1e-3, 2.0 * math.sin(math.pi / float(rx_array_n)))
        for k in range(int(rx_array_n)):
            ang = 2.0 * math.pi * k / float(rx_array_n)
            rx_poses.append(EndpointPose(f"hall_ant_{k}", (rx_pt[0] + r_uca * math.sin(ang), rx_pt[1] + r_uca * math.cos(ang), rx_pt[2])))
    else:
        for i in range(max(1, int(num_rx))):
            if i == 0:
                rx_poses.append(EndpointPose("hall_rx0", rx_pt))
            else:
                x_off = min(L - 2.0, rx_pt[0] + i * 8.0)
                y_off = -0.6 if i % 2 else 0.6
                rx_poses.append(EndpointPose(f"hall_rx{i}", (x_off, y_off, rx_pt[2])))

    scene = SceneManifest(
        scene_id=f"indoor_hallway_{geom}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum="floor_agl",
        planes=tuple(planes),
        metadata={
            "scene_kind": "indoor_hallway",
            "geometry": geom,
            "building_style": style_name,
            "corridor_length_m": L,
            "branch_length_m": B,
            "corridor_width_m": W,
            "ceiling_z_m": H,
            "include_metal_elevator": bool(include_metal_elevator),
            "crs": "ENU_WGS84",
            "carrier_hz": float(carrier_hz),
            "nominal_ground_m": 0.0,
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=tuple(rx_poses), suggested_target_enu_m=tgt_pt)


def extract_scene_reflectors(scene: SceneManifest, *, exclude_terrain: bool = True) -> list[dict[str, Any]]:
    """Extract canonical coplanar reflector groups from ``scene`` for Virtual Anchor & SLAM modeling."""
    from torchsig.geo.channels.geometric_rt import _compile_scene_mesh  # noqa: PLC0415 - loads the numba ray tracer only when used

    mesh = _compile_scene_mesh(scene)
    out: list[dict[str, Any]] = []
    for g_i in range(mesh.grp_normal.shape[0]):
        t_idxs = mesh.grp_tri_indices[g_i]
        is_terr = bool(np.any(mesh.is_terrain[t_idxs]))
        if exclude_terrain and is_terr:
            continue
        out.append({
            "plane_id": int(g_i),
            "normal": tuple(float(v) for v in mesh.grp_normal[g_i]),
            "plane_d": float(mesh.grp_d[g_i]),
            "aabb_min": tuple(float(v) for v in mesh.grp_aabb_min[g_i]),
            "aabb_max": tuple(float(v) for v in mesh.grp_aabb_max[g_i]),
            "area_m2": float(mesh.grp_area[g_i]),
            "eps_r": float(mesh.grp_eps_r[g_i]),
            "sigma": float(mesh.grp_sigma[g_i]),
            "is_terrain": is_terr,
        })
    return out


def compute_virtual_anchors(
    scene: SceneManifest,
    rx_pos_enu_m: Sequence[float],
    *,
    max_order: int = 1,
    exclude_terrain: bool = True,
    max_distance_m: float | None = None,
    min_plane_area_m2: float = 2.0,
    dedup_tol_m: float = 0.25,
) -> list[dict[str, Any]]:
    """Compute exact 1st- and optional 2nd-order Virtual Anchor (mirror receiver) positions."""
    p_rx = np.asarray(rx_pos_enu_m, dtype=np.float64).ravel()[:3]
    refs = extract_scene_reflectors(scene, exclude_terrain=exclude_terrain)
    refs = [r for r in refs if r["area_m2"] >= float(min_plane_area_m2)]

    vas: list[dict[str, Any]] = []

    def _mirror(pt: np.ndarray, n_v: np.ndarray, d_v: float) -> np.ndarray:
        return pt - 2.0 * (float(np.dot(n_v, pt)) - d_v) * n_v

    def _est_refl_db(eps_r: float, sigma: float) -> float:
        if sigma >= 1e3:
            return -0.2
        r0 = abs((1.0 - math.sqrt(max(1.0, eps_r))) / (1.0 + math.sqrt(max(1.0, eps_r))))
        return 20.0 * math.log10(max(r0, 1e-3))

    def _is_dup(pt: np.ndarray) -> bool:
        return any(float(np.linalg.norm(pt - np.asarray(v["position_enu_m"], dtype=np.float64))) < dedup_tol_m for v in vas)

    first_order: list[dict[str, Any]] = []
    for r in refs:
        n_v = np.asarray(r["normal"], dtype=np.float64)
        d_v = float(r["plane_d"])
        if abs(float(np.dot(n_v, p_rx)) - d_v) < 0.05:
            continue
        va_pt = _mirror(p_rx, n_v, d_v)
        dist = float(np.linalg.norm(va_pt - p_rx))
        if max_distance_m is not None and dist > float(max_distance_m):
            continue
        if _is_dup(va_pt):
            continue
        rec = {
            "va_id": f"va1_p{r['plane_id']}",
            "order": 1,
            "position_enu_m": tuple(float(x) for x in va_pt),
            "plane_ids": (int(r["plane_id"]),),
            "plane_normal": r["normal"],
            "plane_d": d_v,
            "aabb_min": r["aabb_min"],
            "aabb_max": r["aabb_max"],
            "est_refl_db": round(_est_refl_db(r["eps_r"], r["sigma"]), 2),
        }
        vas.append(rec)
        first_order.append(rec)

    if int(max_order) >= 2:
        for v1 in first_order:
            p1 = np.asarray(v1["position_enu_m"], dtype=np.float64)
            n1 = np.asarray(v1["plane_normal"], dtype=np.float64)
            pid1 = v1["plane_ids"][0]
            for r in refs:
                pid2 = int(r["plane_id"])
                if pid2 == pid1:
                    continue
                n2 = np.asarray(r["normal"], dtype=np.float64)
                if abs(float(np.dot(n1, n2))) > 0.999:
                    continue
                d2 = float(r["plane_d"])
                p2 = _mirror(p1, n2, d2)
                dist = float(np.linalg.norm(p2 - p_rx))
                if max_distance_m is not None and dist > float(max_distance_m):
                    continue
                if _is_dup(p2):
                    continue
                vas.append({
                    "va_id": f"va2_p{pid1}_p{pid2}",
                    "order": 2,
                    "position_enu_m": tuple(float(x) for x in p2),
                    "plane_ids": (pid1, pid2),
                    "plane_normal": r["normal"],
                    "plane_d": d2,
                    "aabb_min": r["aabb_min"],
                    "aabb_max": r["aabb_max"],
                    "est_refl_db": round(v1["est_refl_db"] + _est_refl_db(r["eps_r"], r["sigma"]), 2),
                })
    return vas


def build_cluttered_indoor_scene(
    carrier_hz: float = 2.4e9,
    *,
    building_style: str = "concrete",
    length_m: float = 36.0,
    width_m: float = 20.0,
    ceiling_m: float = 4.5,
    include_furniture_clutter: bool = True,
    include_diffuse_scatterers: bool = True,
    seed: int = 17,
    origin_lla: tuple[float, float, float] = SYNTHETIC_ORIGIN_LLA,
) -> MultiSiteLayout:
    """Build a 100% synthetic cluttered multi-room indoor office/warehouse scene."""
    style = get_building_style(building_style)
    wall_mat = get_itu_material(style.exterior_wall_material, carrier_hz)
    floor_mat = get_itu_material("concrete", carrier_hz)
    ceil_mat = get_itu_material(style.roof_material, carrier_hz)
    part_mat = get_itu_material("plasterboard", carrier_hz)
    metal_mat = get_itu_material("metal", carrier_hz)
    glass_mat = get_itu_material("irr_glass" if building_style == "leed_low_e" else "glass", carrier_hz)

    l_m, w_m, h_m = float(length_m), float(width_m), float(ceiling_m)
    hw = 0.5 * w_m
    planes: list[dict[str, Any]] = [
        _quad_mesh("floor_slab", (0, -hw, 0), (l_m, -hw, 0), (l_m, hw, 0), (0, hw, 0), floor_mat),
        _quad_mesh("ceiling_slab", (0, -hw, h_m), (0, hw, h_m), (l_m, hw, h_m), (l_m, -hw, h_m), ceil_mat),
        _quad_mesh("wall_south", (0, -hw, 0), (0, -hw, h_m), (l_m, -hw, h_m), (l_m, -hw, 0), wall_mat),
        _quad_mesh("wall_north", (0, hw, 0), (l_m, hw, 0), (l_m, hw, h_m), (0, hw, h_m), wall_mat),
        _quad_mesh("wall_west", (0, -hw, 0), (0, hw, 0), (0, hw, h_m), (0, -hw, h_m), wall_mat),
        _quad_mesh("wall_east", (l_m, -hw, 0), (l_m, -hw, h_m), (l_m, hw, h_m), (l_m, hw, 0), wall_mat),
        # Central metallic elevator / utility core
        _box_mesh("core_elevator_metal", x0=l_m - 6.0, x1=l_m - 2.0, y0=-2.2, y1=2.2, z0=0.0, z1=h_m, material=metal_mat),
        # Partial interior glass & drywall office partitions leaving wide doorway corridors
        _box_mesh("partition_drywall_n", x0=13.5, x1=13.75, y0=3.5, y1=hw - 0.1, z0=0.0, z1=h_m - 0.1, material=part_mat),
        _box_mesh("partition_glass_s", x0=23.0, x1=23.15, y0=-hw + 0.1, y1=-3.2, z0=0.0, z1=3.2, material=glass_mat),
    ]
    if include_furniture_clutter:
        # 2 structural steel columns + 3 warehouse/office metallic racks (create realistic shadow & bounce clutter)
        planes.extend([
            _box_mesh("pillar_metal_0", x0=10.0, x1=10.6, y0=2.8, y1=3.4, z0=0.0, z1=h_m, material=metal_mat),
            _box_mesh("pillar_metal_1", x0=20.0, x1=20.6, y0=-3.4, y1=-2.8, z0=0.0, z1=h_m, material=metal_mat),
            _box_mesh("rack_metal_0", x0=15.5, x1=18.5, y0=-hw + 1.2, y1=-hw + 2.4, z0=0.0, z1=2.4, material=metal_mat),
            _box_mesh("rack_metal_1", x0=18.0, x1=21.2, y0=hw - 2.4, y1=hw - 1.2, z0=0.0, z1=2.4, material=metal_mat),
            _box_mesh("desk_cluster_0", x0=25.5, x1=28.0, y0=2.0, y1=4.2, z0=0.0, z1=1.2, material=part_mat),
        ])

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    diffuse_list: list[dict[str, Any]] = []
    if include_diffuse_scatterers:
        for i in range(12):
            sx = float(rng.uniform(2.5, l_m - 2.5))
            sy = float(rng.choice([-hw + 0.4, hw - 0.4]) if i < 8 else rng.uniform(-hw + 2.0, hw - 2.0))
            sz = float(rng.uniform(1.0, h_m - 0.8))
            diffuse_list.append({
                "pos_enu_m": [round(sx, 2), round(sy, 2), round(sz, 2)],
                "vel_enu_mps": [0.0, 0.0, 0.0],
                "rcs_m2": round(float(rng.uniform(0.3, 1.8)), 2),
                "kind": "indoor_wall_clutter",
            })

    rx_poses = (
        EndpointPose("rx_indoor_0", (5.5, -1.5, 1.8)),
        EndpointPose("rx_indoor_1", (5.5, 4.5, 1.8)),
    )
    scene = SceneManifest(
        scene_id=f"synthetic_cluttered_indoor_{building_style}_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum="local_floor",
        planes=tuple(planes),
        metadata={
            "scene_kind": "synthetic_cluttered_indoor",
            "building_style": building_style,
            "carrier_hz": float(carrier_hz),
            "dimensions_m": [l_m, w_m, h_m],
            "diffuse_scatterers": diffuse_list,
            "include_furniture_clutter": bool(include_furniture_clutter),
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=rx_poses, suggested_target_enu_m=(24.5, 0.8, 1.8))


def build_cluttered_urban_scene(
    carrier_hz: float = 2.4e9,
    *,
    num_buildings: int = 30,
    include_foliage: bool = True,
    include_moving_vehicles: bool = True,
    include_diffuse_clutter: bool = True,
    seed: int = 42,
    origin_lla: tuple[float, float, float] = SYNTHETIC_ORIGIN_LLA,
) -> MultiSiteLayout:
    """Build a dense 100% synthetic urban canyon mixing 5 building styles, foliage, and vehicles."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    gnd_mat = get_itu_material("concrete", carrier_hz)
    half = 420.0
    planes: list[dict[str, Any]] = [
        _quad_mesh("terrain_urban_ground", (-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0), gnd_mat),
    ]
    styles_pool = ("leed_low_e", "concrete", "metal_frame", "brick_masonry", "industrial_steel")
    bldg_meta: list[dict[str, Any]] = []
    # Guarantee an open central canyon/plaza around (-55..+55, -55..+55) for target + RX street visibility
    placed = 0
    attempts = 0
    while placed < int(num_buildings) and attempts < int(num_buildings) * 12:
        attempts += 1
        cx = float(rng.uniform(-300.0, 300.0))
        cy = float(rng.uniform(-300.0, 300.0))
        w = float(rng.uniform(28.0, 62.0))
        d = float(rng.uniform(28.0, 62.0))
        if abs(cx) < 55.0 + 0.5 * w and abs(cy) < 55.0 + 0.5 * d:
            continue
        overlap = False
        for bm in bldg_meta:
            if abs(cx - bm["cx"]) < 0.5 * (w + bm["w"]) + 10.0 and abs(cy - bm["cy"]) < 0.5 * (d + bm["d"]) + 10.0:
                overlap = True
                break
        if overlap:
            continue
        st_name = styles_pool[placed % len(styles_pool)]
        sp = get_building_style(st_name)
        mat_name = sp.window_material if st_name == "leed_low_e" else sp.exterior_wall_material
        h_b = float(rng.uniform(18.0, 68.0) if st_name in ("leed_low_e", "concrete", "metal_frame") else rng.uniform(10.0, 28.0))
        planes.append(
            _box_mesh(
                f"urban_bldg_{placed}_{st_name}",
                x0=cx - 0.5 * w,
                x1=cx + 0.5 * w,
                y0=cy - 0.5 * d,
                y1=cy + 0.5 * d,
                z0=0.0,
                z1=h_b,
                material=get_itu_material(mat_name, carrier_hz),
            )
        )
        bldg_meta.append({"id": placed, "style": st_name, "cx": cx, "cy": cy, "w": w, "d": d, "h": h_b})
        placed += 1

    # Add optional synthetic foliage tree-row clusters (canopy attenuation/scatter boxes)
    foliage_zones: list[dict[str, Any]] = []
    if include_foliage:
        veg_mat = get_itu_material("vegetation", carrier_hz)
        for fi, (fx, fy) in enumerate([(-62.0, 12.0), (62.0, -18.0), (14.0, 64.0), (-22.0, -64.0)]):
            planes.append(_box_mesh(f"foliage_canopy_{fi}", x0=fx - 8.0, x1=fx + 8.0, y0=fy - 8.0, y1=fy + 8.0, z0=2.5, z1=11.0, material=veg_mat))
            foliage_zones.append({"pos_enu_m": [fx, fy, 6.5], "depth_m": 16.0})

    diffuse_list: list[dict[str, Any]] = []
    if include_moving_vehicles:
        for vi in range(6):
            vx = float(rng.uniform(-90.0, 90.0))
            vy = float(-42.0 if vi % 2 == 0 else 42.0)
            diffuse_list.append({
                "pos_enu_m": [round(vx, 1), round(vy, 1), 1.6],
                "vel_enu_mps": [round(float(rng.choice([-12.0, 12.0])), 1), 0.0, 0.0],
                "rcs_m2": round(float(rng.uniform(8.0, 22.0)), 1),
                "kind": "moving_vehicle",
            })
    if include_diffuse_clutter:
        for _ in range(10):
            dx = float(rng.uniform(-160.0, 160.0))
            dy = float(rng.uniform(-160.0, 160.0))
            diffuse_list.append({
                "pos_enu_m": [round(dx, 1), round(dy, 1), round(float(rng.uniform(3.0, 24.0)), 1)],
                "vel_enu_mps": [0.0, 0.0, 0.0],
                "rcs_m2": round(float(rng.uniform(2.0, 12.0)), 1),
                "kind": "urban_facade_clutter",
            })

    # 6 perimeter / rooftop-elevation synthetic RX masts around the urban canyon
    ring_r = 260.0
    rx_poses = tuple(
        EndpointPose(
            entity_id=f"urb_rx_{i}",
            position_enu_m=(
                round(ring_r * math.cos(2.0 * math.pi * i / 6.0), 1),
                round(ring_r * math.sin(2.0 * math.pi * i / 6.0), 1),
                round(22.0 + 6.0 * (i % 3), 1),
            ),
        )
        for i in range(6)
    )
    scene = SceneManifest(
        scene_id=f"synthetic_cluttered_urban_{round(carrier_hz / 1e6)}mhz",
        origin_lla=origin_lla,
        vertical_datum="local_ground",
        planes=tuple(planes),
        metadata={
            "scene_kind": "synthetic_cluttered_urban",
            "carrier_hz": float(carrier_hz),
            "n_buildings": len(bldg_meta),
            "buildings": bldg_meta,
            "foliage_zones": foliage_zones,
            "diffuse_scatterers": diffuse_list,
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=rx_poses, suggested_target_enu_m=(12.0, -8.0, 6.0))


def build_synthetic_pcl_c2_scene(
    carrier_hz: float = 539.0e6,
    *,
    terrain_type: str = "ridge_valley",
    span_m: float = 16_000.0,
    n_illuminators: int = 3,
    n_c2_masts: int = 5,
    seed: int = 77,
    origin_lla: tuple[float, float, float] = SYNTHETIC_ORIGIN_LLA,
) -> MultiSiteLayout:
    """Build a 100% synthetic outdoor PCL + C2 + PTZ fusion scene over curved-Earth terrain.

    Contains:
      - `16 x 16 km` synthetic DEM (`ridge_valley` / `rolling_hills` / `open_basin`)
      - Central 12-ch UHF PCL receiver + co-located EO/SWIR PTZ gimbal
      - `n_illuminators` (default 3) azimuthally separated ATSC 3.0 broadcast towers (`8-14 km`)
      - `n_c2_masts` (default 5) distributed C2 TDOA/FDOA/AOA masts (`2.2-5.5 km` baseline)
      - Foliage clutter zones & zero real-world site names or coordinates.
    """
    half = 0.5 * float(span_m)
    xs_m = np.linspace(-half, half, 33)
    ys_m = np.linspace(-half, half, 33)
    t_type = str(terrain_type).lower().strip()
    if t_type not in ("ridge_valley", "open_basin", *_RURAL_TERRAIN_TYPES):
        raise ValueError(f"Unsupported terrain_type {terrain_type!r}; expected 'ridge_valley', 'open_basin' or one of {_RURAL_TERRAIN_TYPES}")
    if t_type == "ridge_valley":
        xx, yy = np.meshgrid(xs_m, ys_m, indexing="xy")
        # Gentle valley floor around origin + north-west ridge crest (~280 m) creating real P.526 diffraction!
        ridge = 280.0 * np.exp(-0.5 * (((xx + 3400.0) / 1400.0) ** 2 + ((yy - 1800.0) / 3800.0) ** 2))
        hills = 75.0 * np.sin(xx / 2900.0) * np.cos(yy / 3100.0)
        z_m = np.maximum(0.0, 25.0 + ridge + 0.5 * hills)
    else:
        z_m = _synthetic_terrain_heightfield("basin_ridge" if t_type == "open_basin" else t_type, xs_m, ys_m, span_m=span_m, seed=seed)

    gnd_mat = get_itu_material("medium_dry_ground", carrier_hz)
    planes: list[dict[str, Any]] = [_triangulate_dem_plane(f"terrain_pcl_{t_type}", xs_m, ys_m, z_m, gnd_mat)]

    # Central PCL 12-ch UCA + PTZ optical turret
    pcl_z0 = _bilinear_sample_grid(xs_m, ys_m, z_m, 0.0, 0.0)
    pcl_pos = (0.0, 0.0, round(pcl_z0 + 18.0, 2))

    # Broadcast illuminators (ATSC 3.0 UHF towers, well-separated in azimuth)
    tx_presets = [
        ("tx_atsc3_a", 539.0e6, 10_200.0, 25.0, 260.0),
        ("tx_atsc3_b", 551.0e6, 11_800.0, 148.0, 290.0),
        ("tx_atsc3_c", 563.0e6, 12_600.0, 268.0, 240.0),
        ("tx_atsc3_d", 575.0e6, 9_400.0, 325.0, 210.0),
    ]
    illuminators: list[dict[str, Any]] = []
    for name, freq_hz, rng_m, az_deg, tower_agl in tx_presets[: max(1, min(4, int(n_illuminators)))]:
        ex = rng_m * math.sin(math.radians(az_deg))
        ny = rng_m * math.cos(math.radians(az_deg))
        gz = _bilinear_sample_grid(xs_m, ys_m, z_m, ex, ny)
        illuminators.append({
            "name": name,
            "freq_hz": float(freq_hz),
            "eirp_dbw": 55.0,
            "bw_hz": 5.83e6,
            "pos_enu_m": [round(ex, 1), round(ny, 1), round(gz + tower_agl, 1)],
        })

    # Distributed C2 receiver masts (2.4 - 5.2 km baseline around the central PCL mast)
    rx_poses: list[EndpointPose] = []
    c2_masts: list[dict[str, Any]] = []
    for i in range(max(3, int(n_c2_masts))):
        ang = 2.0 * math.pi * i / float(max(3, int(n_c2_masts))) + 0.35
        r_m = 2_400.0 + 700.0 * (i % 3)
        mx = r_m * math.cos(ang)
        my = r_m * math.sin(ang)
        mz = _bilinear_sample_grid(xs_m, ys_m, z_m, mx, my) + 22.0
        mid = f"c2_mast_{i}"
        rx_poses.append(EndpointPose(entity_id=mid, position_enu_m=(round(mx, 1), round(my, 1), round(mz, 1))))
        c2_masts.append({"id": mid, "pos_enu_m": [round(mx, 1), round(my, 1), round(mz, 1)]})

    # Foliage clutter patches around the PCL mast & valley approaches
    foliage_zones = [
        {"pos_enu_m": [420.0, 260.0, round(_bilinear_sample_grid(xs_m, ys_m, z_m, 420.0, 260.0) + 8.0, 1)], "depth_m": 25.0, "wind_area_m2": 800.0},
        {"pos_enu_m": [-510.0, 380.0, round(_bilinear_sample_grid(xs_m, ys_m, z_m, -510.0, 380.0) + 8.0, 1)], "depth_m": 32.0, "wind_area_m2": 1100.0},
        {"pos_enu_m": [180.0, -640.0, round(_bilinear_sample_grid(xs_m, ys_m, z_m, 180.0, -640.0) + 8.0, 1)], "depth_m": 22.0, "wind_area_m2": 650.0},
    ]

    ds = max(1, xs_m.size // 33)
    scene = SceneManifest(
        scene_id=f"synthetic_pcl_c2_{t_type}",
        origin_lla=origin_lla,
        vertical_datum="synthetic_local_msl",
        planes=tuple(planes),
        metadata={
            "scene_kind": "synthetic_pcl_c2",
            "terrain_type": t_type,
            "carrier_hz": float(carrier_hz),
            "pcl_rx_pos_enu_m": list(pcl_pos),
            "ptz_pos_enu_m": [pcl_pos[0], pcl_pos[1], round(pcl_pos[2] + 2.5, 2)],
            "illuminators": illuminators,
            "c2_masts": c2_masts,
            "foliage_zones": foliage_zones,
            "dem_xs_m": np.round(xs_m[::ds], 1).tolist(),
            "dem_ys_m": np.round(ys_m[::ds], 1).tolist(),
            "dem_z_m": np.round(z_m[::ds, ::ds], 1).tolist(),
            "material_revision": MATERIAL_REVISION,
        },
    )
    return MultiSiteLayout(scene=scene, rx_poses=tuple(rx_poses), suggested_target_enu_m=(2_200.0, 1_400.0, 260.0))
