"""Band-appropriate ITU-R P.2040-3 radio material properties & architectural building styles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "BUILDING_STYLES",
    "ITU_MATERIALS",
    "MATERIAL_REVISION",
    "BuildingStyleSpec",
    "RadioMaterialSpec",
    "get_building_style",
    "get_itu_material",
    "list_building_styles",
    "list_itu_materials",
]

MATERIAL_REVISION = "itu-r-p2040-3-v2"


@dataclass(frozen=True)
class RadioMaterialSpec:
    """Frequency-dependent ITU-R P.2040-3 electromagnetic parameterization.

    Real permittivity: ``eps_r(f_ghz) = a * (f_ghz ** b)``.
    Conductivity (S/m): ``sigma(f_ghz) = c * (f_ghz ** d)``.
    """

    name: str
    a: float
    b: float
    c: float
    d: float
    default_thickness_m: float
    scattering_coefficient: float = 0.0

    def evaluate(self, carrier_hz: float, *, thickness_m: float | None = None) -> dict[str, Any]:
        """Evaluate dielectric properties at ``carrier_hz`` (clamped cleanly to 30 MHz-100 GHz)."""
        if carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")
        f_ghz = min(100.0, max(0.03, float(carrier_hz) / 1e9))
        eps_r = float(self.a * (f_ghz**self.b))
        sigma = float(self.c * (f_ghz**self.d))
        thick = float(thickness_m) if thickness_m is not None else float(self.default_thickness_m)
        return {
            "name": self.name,
            "relative_permittivity": round(max(1.0, eps_r), 6),
            "conductivity": round(max(1e-6, sigma), 6),
            "thickness": round(max(1e-3, thick), 4),
            "scattering_coefficient": float(self.scattering_coefficient),
            "carrier_hz": float(carrier_hz),
            "material_revision": MATERIAL_REVISION,
        }


@dataclass(frozen=True)
class BuildingStyleSpec:
    """Architectural construction style mapping envelope elements to ITU-R P.2040-3 materials."""

    name: str
    description: str
    exterior_wall_material: str
    window_material: str
    interior_partition_material: str
    floor_material: str
    ceiling_material: str
    roof_material: str
    mullion_material: str
    window_to_wall_ratio: float
    itu_p2109_class: str


ITU_MATERIALS: dict[str, RadioMaterialSpec] = {
    # Legacy 10 core ITU-R P.2040-3 entries (kept bit-for-bit unchanged)
    "concrete": RadioMaterialSpec("concrete", a=5.24, b=0.0, c=0.0462, d=0.7822, default_thickness_m=0.30),
    "brick": RadioMaterialSpec("brick", a=3.91, b=0.0, c=0.0238, d=0.16, default_thickness_m=0.20),
    "plasterboard": RadioMaterialSpec("plasterboard", a=2.73, b=0.0, c=0.0085, d=0.9395, default_thickness_m=0.12),
    "wood": RadioMaterialSpec("wood", a=1.99, b=0.0, c=0.0047, d=1.0718, default_thickness_m=0.05),
    "glass": RadioMaterialSpec("glass", a=6.31, b=0.0, c=0.0036, d=1.3394, default_thickness_m=0.02),
    "metal": RadioMaterialSpec("metal", a=1.0, b=0.0, c=1.0e7, d=0.0, default_thickness_m=0.01),
    "very_dry_ground": RadioMaterialSpec("very_dry_ground", a=3.0, b=0.0, c=0.00015, d=2.52, default_thickness_m=1.0),
    "medium_dry_ground": RadioMaterialSpec("medium_dry_ground", a=15.0, b=-0.1, c=0.035, d=1.63, default_thickness_m=1.0),
    "wet_ground": RadioMaterialSpec("wet_ground", a=30.0, b=-0.4, c=0.15, d=1.30, default_thickness_m=1.0),
    "vegetation": RadioMaterialSpec("vegetation", a=2.2, b=0.0, c=0.012, d=1.1, default_thickness_m=0.80, scattering_coefficient=0.2),
    # Architectural envelope & LEED / low-E glazing materials (0.915-5.8 GHz calibrated)
    # IRR/low-E glass: ~22.3-24.6 dB penetration loss, -0.5 to -1.2 dB reflection (ITU-R P.2040-3 IRR glass)
    "irr_glass": RadioMaterialSpec(
        "irr_glass", a=6.31, b=0.0, c=32.0, d=0.04, default_thickness_m=0.002, scattering_coefficient=0.02
    ),
    "leed_low_e_glass": RadioMaterialSpec(
        "leed_low_e_glass", a=6.31, b=0.0, c=32.0, d=0.04, default_thickness_m=0.002, scattering_coefficient=0.02
    ),
    "reinforced_concrete": RadioMaterialSpec(
        "reinforced_concrete", a=5.31, b=0.0, c=0.068, d=0.72, default_thickness_m=0.32, scattering_coefficient=0.08
    ),
    "wood_frame_wall": RadioMaterialSpec(
        "wood_frame_wall", a=2.35, b=0.0, c=0.016, d=0.75, default_thickness_m=0.15, scattering_coefficient=0.05
    ),
    "metal_frame_wall": RadioMaterialSpec(
        "metal_frame_wall", a=3.80, b=0.0, c=0.24, d=0.25, default_thickness_m=0.15, scattering_coefficient=0.22
    ),
    "insulated_foil_wall": RadioMaterialSpec(
        "insulated_foil_wall", a=4.50, b=0.0, c=0.30, d=0.12, default_thickness_m=0.14, scattering_coefficient=0.15
    ),
    "metal_deck": RadioMaterialSpec(
        "metal_deck", a=1.0, b=0.0, c=5.0e5, d=0.0, default_thickness_m=0.05, scattering_coefficient=0.18
    ),
    "corrugated_steel": RadioMaterialSpec(
        "corrugated_steel", a=1.0, b=0.0, c=2.0e6, d=0.0, default_thickness_m=0.015, scattering_coefficient=0.35
    ),
    "ceiling_board": RadioMaterialSpec("ceiling_board", a=1.50, b=0.0, c=0.0005, d=1.1634, default_thickness_m=0.02),
    "floorboard": RadioMaterialSpec("floorboard", a=3.66, b=0.0, c=0.0044, d=1.3515, default_thickness_m=0.03),
}


BUILDING_STYLES: dict[str, BuildingStyleSpec] = {
    "concrete": BuildingStyleSpec(
        name="concrete",
        description="Cast-in-place reinforced concrete structure with clear double-pane glazing.",
        exterior_wall_material="reinforced_concrete",
        window_material="glass",
        interior_partition_material="plasterboard",
        floor_material="concrete",
        ceiling_material="concrete",
        roof_material="concrete",
        mullion_material="metal",
        window_to_wall_ratio=0.32,
        itu_p2109_class="traditional",
    ),
    "wood_frame": BuildingStyleSpec(
        name="wood_frame",
        description="Timber-framed residential/light-commercial envelope with drywall interior and clear windows.",
        exterior_wall_material="wood_frame_wall",
        window_material="glass",
        interior_partition_material="plasterboard",
        floor_material="floorboard",
        ceiling_material="ceiling_board",
        roof_material="wood",
        mullion_material="wood",
        window_to_wall_ratio=0.28,
        itu_p2109_class="traditional",
    ),
    "metal_frame": BuildingStyleSpec(
        name="metal_frame",
        description="Steel-stud commercial frame with composite metal decks and clear glazing.",
        exterior_wall_material="metal_frame_wall",
        window_material="glass",
        interior_partition_material="plasterboard",
        floor_material="metal_deck",
        ceiling_material="metal_deck",
        roof_material="metal_deck",
        mullion_material="metal",
        window_to_wall_ratio=0.35,
        itu_p2109_class="metal_framed",
    ),
    "leed_low_e": BuildingStyleSpec(
        name="leed_low_e",
        description="LEED thermally efficient curtain wall with foil-backed spandrels and IR/RF-reflective low-E glass.",
        exterior_wall_material="insulated_foil_wall",
        window_material="irr_glass",
        interior_partition_material="plasterboard",
        floor_material="reinforced_concrete",
        ceiling_material="ceiling_board",
        roof_material="metal_deck",
        mullion_material="metal",
        window_to_wall_ratio=0.55,
        itu_p2109_class="thermally_efficient",
    ),
    "brick_masonry": BuildingStyleSpec(
        name="brick_masonry",
        description="Unreinforced or veneer brick masonry envelope with clear windows and concrete slab floor.",
        exterior_wall_material="brick",
        window_material="glass",
        interior_partition_material="plasterboard",
        floor_material="concrete",
        ceiling_material="ceiling_board",
        roof_material="wood",
        mullion_material="wood",
        window_to_wall_ratio=0.26,
        itu_p2109_class="traditional",
    ),
    "industrial_steel": BuildingStyleSpec(
        name="industrial_steel",
        description="Corrugated steel warehouse/hangar enclosure with small high clerestory windows.",
        exterior_wall_material="corrugated_steel",
        window_material="glass",
        interior_partition_material="metal_frame_wall",
        floor_material="concrete",
        ceiling_material="metal_deck",
        roof_material="corrugated_steel",
        mullion_material="metal",
        window_to_wall_ratio=0.10,
        itu_p2109_class="metallic_enclosure",
    ),
}


def list_itu_materials() -> tuple[str, ...]:
    """Return supported ITU material names in sorted order."""
    return tuple(sorted(ITU_MATERIALS))


def get_itu_material(material_name: str, carrier_hz: float, *, thickness_m: float | None = None) -> dict[str, Any]:
    """Return band-evaluated ITU-R P.2040-3 material parameters for ``material_name``."""
    key = str(material_name).strip().lower()
    if key not in ITU_MATERIALS:
        raise KeyError(f"Unknown ITU material {material_name!r}; expected one of {sorted(ITU_MATERIALS)}")
    return ITU_MATERIALS[key].evaluate(carrier_hz, thickness_m=thickness_m)


def list_building_styles() -> tuple[str, ...]:
    """Return supported architectural building style names in sorted order."""
    return tuple(sorted(BUILDING_STYLES))


def get_building_style(style_name: str) -> BuildingStyleSpec:
    """Return the :class:`BuildingStyleSpec` for ``style_name``."""
    key = str(style_name).strip().lower()
    if key not in BUILDING_STYLES:
        raise KeyError(f"Unknown building style {style_name!r}; expected one of {sorted(BUILDING_STYLES)}")
    return BUILDING_STYLES[key]
