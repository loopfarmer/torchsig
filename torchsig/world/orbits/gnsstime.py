"""Calendar and GNSS system-time conversions used by the ephemeris readers.

Absolute instants are carried as GPS seconds since 1980-01-06, split into a whole second and a fraction where sub-µs
resolution matters (float64 resolves only 0.24 µs at 1.4e9 s).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from torchsig.world.epoch import GPS_EPOCH_UTC, SECONDS_PER_WEEK, gps_minus_utc_s

__all__ = ["BDT_MINUS_GPS_S", "BDT_WEEK0_GPS_WEEK", "WEEK_MODULUS", "calendar_to_gps", "gps_minus_utc_s", "resolve_week", "utc_to_gps"]

BDT_MINUS_GPS_S = -14  # BDS-SIS-ICD: BDT started aligned to UTC at 2006-01-01, when GPS-UTC was 14 s
BDT_WEEK0_GPS_WEEK = 1356  # GPS week containing 2006-01-01

# Broadcast week-number field: (GPS week of system week 0, roll-over modulus). IS-GPS-200 20.3.3.3.1.1 and 30.3.3,
# Galileo OS SIS ICD 5.1.2, BDS-SIS-ICD 5.2.4.3, IRNSS SPS ICD 3.8 (week 0 at the 1999-08-22 GPS roll-over).
WEEK_MODULUS: dict[str, tuple[int, int]] = {
    "LNAV": (0, 1024),
    "CNAV": (0, 8192),
    "GAL": (1024, 4096),
    "BDS": (BDT_WEEK0_GPS_WEEK, 8192),
    "NAVIC": (1024, 1024),
}


def calendar_to_gps(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: float = 0.0) -> tuple[int, float]:
    """Seconds since 1980-01-06 of a calendar date on a CONTINUOUS scale, split ``(whole, fraction)``.

    The date is read in whatever continuous system time it is written in (GPS, Galileo, QZSS); add the scale offset for BDT.
    """
    whole = int(second // 1)
    delta = datetime(year, month, day, hour, minute, tzinfo=timezone.utc) + timedelta(seconds=whole) - GPS_EPOCH_UTC
    return delta.days * 86_400 + delta.seconds, float(second) - whole


def utc_to_gps(when_utc: datetime) -> tuple[int, float]:
    """GPS seconds ``(whole, fraction)`` of an aware datetime, using the leap-second table."""
    if when_utc.tzinfo is None:
        raise ValueError("when_utc must be timezone-aware")
    when_utc = when_utc.astimezone(timezone.utc)
    delta = when_utc - GPS_EPOCH_UTC
    return delta.days * 86_400 + delta.seconds + gps_minus_utc_s(when_utc), delta.microseconds * 1e-6


def resolve_week(week_field: int, kind: str, near_gps_s: float) -> int:
    """Un-roll a broadcast week field to the continuous GPS week closest to ``near_gps_s``.

    ``kind`` is a key of :data:`WEEK_MODULUS`. The caller's approximate time must be right to within half a roll-over
    (about +-10 years for the 10-bit fields).
    """
    week0, modulus = WEEK_MODULUS[kind]
    if not 0 <= week_field < modulus:
        raise ValueError(f"{kind} week field must lie in [0, {modulus})")
    base = week0 + int(week_field)
    return base + modulus * round((near_gps_s / SECONDS_PER_WEEK - base) / modulus)
