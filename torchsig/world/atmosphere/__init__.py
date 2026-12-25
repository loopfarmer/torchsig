"""Layered neutral atmosphere and ionosphere: refraction, ducting, delay, scintillation and absorption."""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_MODULES = {
    "absorption": ("cloud_mass_coefficient", "gas_specific_attenuation", "path_gas_attenuation", "rain_coefficients", "rain_specific_attenuation", "sky_noise_temperature"),
    "effects": ("DuctingEffect", "GasRainEffect", "IonosphereEffect", "ScintillationEffect", "TroposphereEffect"),
    "ionosphere": (
        "ChapmanIonosphere",
        "TravellingDisturbance",
        "dispersion_phase",
        "faraday_rotation",
        "group_and_phase_delay",
        "klobuchar_delay",
        "maximum_usable_frequency",
        "skywave_modes",
        "statistical_scintillation",
    ),
    "parabolic": ("GroundSurface", "PropagationFactor", "duct_modes", "ground_permittivity", "propagation_factor"),
    "profile": (
        "AtmosphereProfile",
        "Duct",
        "RangeDependentProfile",
        "desert_profile",
        "elevated_duct",
        "evaporation_duct",
        "find_ducts",
        "itu_regional",
        "nocturnal_inversion",
        "refractivity",
        "standard_atmosphere",
        "subrefractive_layer",
        "surface_duct",
    ),
    "rays": ("bending_angle", "osculating_geometry", "ray_fan", "trace_direct", "trace_multipath"),
    "troposcatter": ("Troposcatter", "troposcatter_loss_db"),
    "troposphere": ("FrozenScreen", "niell_delay", "niell_mapping", "saastamoinen", "tropospheric_screen", "zenith_delays"),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names} | {m: (f"{__name__}.{m}", None) for m in _MODULES}
__all__ = sorted(_EXPORTS)  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    """Load submodules and their public names on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
