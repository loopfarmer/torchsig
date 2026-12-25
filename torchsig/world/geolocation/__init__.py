"""Passive emitter geolocation: measurements from IQ, error bounds, solvers, tracking and association.

Works on plain arrays and small dataclasses in ECEF; see :mod:`~torchsig.world.geolocation.model` for the sign conventions.
"""

from __future__ import annotations

from typing import Any

from torchsig._lazy import lazy_dir, lazy_getattr

_MODULES = {
    "aoa": ("DirectionEstimate", "aoa_spectrum", "calibrate_array", "count_sources", "estimate_aoa", "root_music"),
    "arrays": ("phase_error_covariance", "random_array_errors", "steering_derivatives", "steering_matrix"),
    "association": ("AssociatedEmitter", "PairDetections", "associate_emitters"),
    "bounds": (
        "ErrorEllipse",
        "circular_error_probable",
        "crlb_aoa",
        "crlb_fdoa_hz",
        "crlb_rssi_db",
        "crlb_state",
        "crlb_tdoa_from_spectra",
        "crlb_tdoa_s",
        "crlb_toa_s",
        "effective_snr",
        "error_ellipse",
        "error_map",
        "gdop_map",
        "position_covariance_enu",
        "rms_width",
        "with_receiver_errors",
    ),
    "dpd": ("DirectFix", "direct_position"),
    "measure": ("AmbiguitySurface", "DelayDopplerEstimate", "RssiEstimate", "cross_ambiguity", "detect_delay_doppler", "estimate_delay_doppler", "estimate_rssi", "estimate_toa"),
    "model": (
        "Observations",
        "Receivers",
        "exponential_excess_delay",
        "jacobian",
        "make_state",
        "observe",
        "predict",
        "residual",
        "stack",
        "tdoa_covariance",
        "track_tdoa_fdoa",
    ),
    "solve": ("ClockSync", "Solution", "locate", "locate_robust", "spherical_intersection", "synchronise_clocks"),
    "tracking": ("EmitterTracker", "TrackUpdate"),
}
_EXPORTS = {name: (f"{__name__}.{module}", name) for module, names in _MODULES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load geolocation symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
