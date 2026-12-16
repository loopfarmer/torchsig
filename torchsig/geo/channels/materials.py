"""Band-appropriate ITU-R P.2040-3 radio material properties for Sionna RT scenes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "ITU_MATERIALS",
    "MATERIAL_REVISION",
    "RadioMaterialSpec",
    "get_itu_material",
    "list_itu_materials",
]

MATERIAL_REVISION = "itu-r-p2040-3-v1"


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


ITU_MATERIALS: dict[str, RadioMaterialSpec] = {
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
