"""Portable triangulated propagation scenes (ridge, street canyon, indoor floor plan)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.geo.channels.base import EndpointPose, SceneManifest
from torchsig.geo.channels.materials import MATERIAL_REVISION, get_itu_material

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "build_indoor_scene",
    "build_moving_trajectory_poses",
    "build_ridge_scene",
    "build_street_scene",
]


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
    origin_lla: tuple[float, float, float] = (34.0, -106.5, 1200.0),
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
    origin_lla: tuple[float, float, float] = (41.88, -87.63, 180.0),
    vertical_datum: str = "agl",
) -> SceneManifest:
    """Build a portable street-canyon scene with paved roadbed and side building prisms."""
    if street_length_m <= 0.0 or street_width_m <= 0.0:
        raise ValueError("street_length_m and street_width_m must be positive")
    if len(building_heights_m) < 2:  # noqa: PLR2004
        raise ValueError("Provide at least two building heights")

    road_mat = get_itu_material(ground_material, carrier_hz)
    wall_mat = get_itu_material(facade_material, carrier_hz)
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
    origin_lla: tuple[float, float, float] = (37.42, -122.08, 10.0),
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

    # Partition wall centered on doorway opening y in [-doorway_width/2, +doorway_width/2], z in [0, doorway_height]
    half_d = 0.5 * doorway_width_m
    if half_d > 0.0:
        planes.append(
            _quad_mesh(
                "partition_south",
                (partition_x_m, y_lo, 0.0),
                (partition_x_m, -half_d, 0.0),
                (partition_x_m, -half_d, ceiling_z_m),
                (partition_x_m, y_lo, ceiling_z_m),
                part_mat,
            )
        )
        planes.append(
            _quad_mesh(
                "partition_north",
                (partition_x_m, half_d, 0.0),
                (partition_x_m, y_hi, 0.0),
                (partition_x_m, y_hi, ceiling_z_m),
                (partition_x_m, half_d, ceiling_z_m),
                part_mat,
            )
        )
        if doorway_height_m < ceiling_z_m:
            planes.append(
                _quad_mesh(
                    "partition_lintel",
                    (partition_x_m, -half_d, doorway_height_m),
                    (partition_x_m, half_d, doorway_height_m),
                    (partition_x_m, half_d, ceiling_z_m),
                    (partition_x_m, -half_d, ceiling_z_m),
                    part_mat,
                )
            )
    else:
        planes.append(
            _quad_mesh(
                "partition_solid",
                (partition_x_m, y_lo, 0.0),
                (partition_x_m, y_hi, 0.0),
                (partition_x_m, y_hi, ceiling_z_m),
                (partition_x_m, y_lo, ceiling_z_m),
                part_mat,
            )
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
