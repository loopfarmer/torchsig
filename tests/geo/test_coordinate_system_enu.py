"""Tests for ENU geodetic conversions and VerticalDatum."""

from __future__ import annotations

import numpy as np

from torchsig.geo.utils.coordinate_system import (
    VerticalDatum,
    ecef_distance,
    ecef_to_enu,
    enu_to_ecef,
    lla_to_ecef,
    lla_to_enu,
)


def test_ecef_enu_round_trip_and_lla_to_enu_distance() -> None:
    ref_lat, ref_lon, ref_alt = 38.9869, -76.9426, 25.0
    vec_enu = (125.5, -43.25, 18.75)
    dx, dy, dz = enu_to_ecef(ref_lat, ref_lon, *vec_enu)
    recovered = ecef_to_enu(ref_lat, ref_lon, dx, dy, dz)
    np.testing.assert_allclose(recovered, vec_enu, atol=1e-9)

    lat2, lon2, alt2 = 38.9885, -76.9401, 42.0
    enu = lla_to_enu(lat2, lon2, alt2, ref_lat, ref_lon, ref_alt)
    d_enu = float(np.linalg.norm(enu))
    d_ecef = ecef_distance(ref_lat, ref_lon, ref_alt, lat2, lon2, alt2)
    assert abs(d_enu - d_ecef) < 1e-8

    p2 = lla_to_ecef(lat2, lon2, alt2)
    p1 = lla_to_ecef(ref_lat, ref_lon, ref_alt)
    assert len(p2) == 3
    assert len(p1) == 3
    assert VerticalDatum.WGS84_ELLIPSOID.value == "wgs84_ellipsoid"
