"""Physics tests for ITU-R P.2040-3 architectural materials and synthetic building/urban/rural styles."""

from __future__ import annotations

import math

import numpy as np

from torchsig.geo.channels.base import EndpointPose
from torchsig.geo.channels.geometric_rt import (
    INTERACTION_LOS,
    INTERACTION_TRANSMISSION,
    GeometricRTChannelProvider,
    _fresnel_reflection,
    _slab_transmission,
)
from torchsig.geo.channels.materials import (
    get_building_style,
    get_itu_material,
    list_building_styles,
    list_itu_materials,
)
from torchsig.geo.channels.scenes import (
    build_street_scene,
    build_synthetic_building_scene,
    build_synthetic_rural_scene,
    build_synthetic_urban_scene,
    build_wide_area_urban_tdoa_scene,
)


def _direct_path_loss_db(style: str, *, carrier_hz: float = 2.4e9, offset_y_m: float = 0.0, scenario_mode: str = "outdoor_to_indoor") -> float:
    lay = build_synthetic_building_scene(
        carrier_hz=carrier_hz,
        building_style=style,
        scenario_mode=scenario_mode,
        num_windows_per_wall=3,
    )
    rx = EndpointPose("rx0", (lay.rx_poses[0].position_enu_m[0], lay.rx_poses[0].position_enu_m[1] + offset_y_m, lay.rx_poses[0].position_enu_m[2]))
    tx = EndpointPose("tx0", (lay.suggested_target_enu_m[0], lay.suggested_target_enu_m[1] + offset_y_m, lay.suggested_target_enu_m[2]))
    prov = GeometricRTChannelProvider(max_depth=1, include_transmission=True, include_diffraction=False, min_rel_power_db=-120.0)
    _, details = prov.solve_with_details(lay.scene, [tx], [rx], carrier_hz=carrier_hz)
    recs = details[("rx0", "tx0")]
    direct_recs = [r for r in recs if r["interaction"] in (INTERACTION_LOS, INTERACTION_TRANSMISSION)]
    assert direct_recs, f"Expected direct path record for style={style} mode={scenario_mode}"
    amp = abs(complex(direct_recs[0]["coeff"]))
    return -20.0 * math.log10(max(amp, 1e-12))


def _slab_loss_and_refl_db(mat_name: str, carrier_hz: float) -> tuple[float, float]:
    m = get_itu_material(mat_name, carrier_hz)
    t_c = _slab_transmission(1.0, m["relative_permittivity"], m["conductivity"], m["thickness"], carrier_hz, "H")
    r_c = _fresnel_reflection(1.0, m["relative_permittivity"], m["conductivity"], carrier_hz, "H")
    return -20.0 * math.log10(max(abs(t_c), 1e-12)), 20.0 * math.log10(max(abs(r_c), 1e-12))


def test_architectural_materials_and_leed_irr_glass_physics() -> None:
    mats = list_itu_materials()
    for required in (
        "concrete", "brick", "plasterboard", "wood", "glass", "metal",
        "irr_glass", "leed_low_e_glass", "reinforced_concrete",
        "wood_frame_wall", "metal_frame_wall", "insulated_foil_wall",
        "metal_deck", "corrugated_steel", "ceiling_board", "floorboard",
    ):
        assert required in mats

    styles = list_building_styles()
    assert set(styles) == {"brick_masonry", "concrete", "industrial_steel", "leed_low_e", "metal_frame", "wood_frame"}
    assert get_building_style("leed_low_e").window_material == "irr_glass"
    assert get_building_style("leed_low_e").itu_p2109_class == "thermally_efficient"

    for fc in (0.915e9, 2.4e9, 5.8e9):
        l_clear, r_clear = _slab_loss_and_refl_db("glass", fc)
        l_irr, r_irr = _slab_loss_and_refl_db("irr_glass", fc)
        l_wood, _ = _slab_loss_and_refl_db("wood_frame_wall", fc)
        l_conc, _ = _slab_loss_and_refl_db("reinforced_concrete", fc)
        l_metal, _ = _slab_loss_and_refl_db("metal_frame_wall", fc)
        # LEED IR/RF-reflective glass adds >= 18 dB loss and stronger exterior reflection vs clear glass
        assert (l_irr - l_clear) >= 18.0
        assert r_irr > r_clear + 4.0
        # Physical ordering across wall types (at 5.8 GHz 320 mm reinforced concrete can exceed 150 mm steel-stud wall)
        assert l_wood < l_conc
        assert l_wood < l_metal
        if fc <= 3.0e9:
            assert l_conc < l_metal


def test_synthetic_building_styles_o2i_window_vs_wall_and_multifloor() -> None:
    # 1. All 6 styles build valid windowed envelopes with metadata
    for style in list_building_styles():
        lay = build_synthetic_building_scene(carrier_hz=2.4e9, building_style=style, scenario_mode="outdoor_to_indoor")
        assert lay.scene.metadata["building_style"] == style
        assert lay.scene.origin_lla == (0.0, 0.0, 0.0)
        assert any("_window_" in p["name"] for p in lay.scene.planes)
        assert any("_sill" in p["name"] for p in lay.scene.planes)

    # 2. Through-window O2I loss: LEED low-E reflective glass >= 12 dB higher than clear-glass concrete/wood
    l_wood_win = _direct_path_loss_db("wood_frame", carrier_hz=2.4e9, offset_y_m=0.0)
    l_conc_win = _direct_path_loss_db("concrete", carrier_hz=2.4e9, offset_y_m=0.0)
    l_leed_win = _direct_path_loss_db("leed_low_e", carrier_hz=2.4e9, offset_y_m=0.0)
    assert (l_leed_win - l_conc_win) >= 18.0
    assert (l_leed_win - l_wood_win) >= 18.0

    # 3. Through-wall pier O2I (midpoint between center and north window bays): wood_frame < concrete < metal_frame
    def _mid_pier_y(style_name: str) -> float:
        lay_p = build_synthetic_building_scene(carrier_hz=2.4e9, building_style=style_name, scenario_mode="outdoor_to_indoor", num_windows_per_wall=3)
        wins = sorted(
            ((min(v[1] for v in p["vertices"]), max(v[1] for v in p["vertices"])) for p in lay_p.scene.planes if p["name"].startswith("wall_west_f0_window_")),
            key=lambda pair: pair[0],
        )
        return 0.5 * (wins[1][1] + wins[2][0])

    l_wood_wall = _direct_path_loss_db("wood_frame", carrier_hz=2.4e9, offset_y_m=_mid_pier_y("wood_frame"))
    l_conc_wall = _direct_path_loss_db("concrete", carrier_hz=2.4e9, offset_y_m=_mid_pier_y("concrete"))
    l_metal_wall = _direct_path_loss_db("metal_frame", carrier_hz=2.4e9, offset_y_m=_mid_pier_y("metal_frame"))
    l_metal_win = _direct_path_loss_db("metal_frame", carrier_hz=2.4e9, offset_y_m=0.0)
    assert l_wood_wall < l_conc_wall < l_metal_wall
    # Metal-framed building: window bay admits much more energy than solid steel-stud wall pier
    assert (l_metal_wall - l_metal_win) >= 20.0

    # 4. Multi-floor and indoor-to-indoor scenarios
    mf_wood = build_synthetic_building_scene(carrier_hz=2.4e9, building_style="wood_frame", scenario_mode="multi_floor", num_floors=2)
    mf_conc = build_synthetic_building_scene(carrier_hz=2.4e9, building_style="concrete", scenario_mode="multi_floor", num_floors=2)
    assert mf_wood.scene.metadata["num_floors"] == 2
    assert mf_conc.scene.metadata["num_floors"] == 2
    l_mf_wood = _direct_path_loss_db("wood_frame", carrier_hz=2.4e9, scenario_mode="multi_floor")
    l_mf_conc = _direct_path_loss_db("concrete", carrier_hz=2.4e9, scenario_mode="multi_floor")
    assert np.isfinite(l_mf_wood) and np.isfinite(l_mf_conc)
    assert l_mf_wood < l_mf_conc

    i2i = build_synthetic_building_scene(carrier_hz=2.4e9, building_style="brick_masonry", scenario_mode="indoor_to_indoor", num_rx=2)
    assert len(i2i.rx_poses) == 2


def test_synthetic_urban_districts_rural_terrains_and_style_hooks() -> None:
    for dist in ("downtown_core", "mixed_campus", "suburban_residential", "industrial_park"):
        urb = build_synthetic_urban_scene(district_type=dist, layout_mode="4_roof_urban", seed=17)
        assert len(urb.rx_poses) == 4
        assert urb.scene.metadata["district_type"] == dist
        assert sum(urb.scene.metadata["style_counts"].values()) >= 24

    for terr in ("basin_ridge", "rolling_hills", "canyon_corridor", "flat_plains"):
        rur = build_synthetic_rural_scene(terrain_type=terr, include_structures=True, seed=5)
        assert rur.scene.metadata["terrain_type"] == terr
        assert any(p["name"] == "rural_wood_barn" for p in rur.scene.planes)
        assert any(p["name"] == "rural_steel_shed" for p in rur.scene.planes)

    st = build_street_scene(2.4e9, building_style="leed_low_e")
    assert st.metadata["building_style"] == "leed_low_e"
    wa = build_wide_area_urban_tdoa_scene(915e6, building_styles=("leed_low_e", "wood_frame", "industrial_steel"), num_buildings=9, seed=3)
    assert wa.scene.metadata["building_styles"] == ["leed_low_e", "wood_frame", "industrial_steel"]
