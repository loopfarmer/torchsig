"""Absolute scenario epoch: GPS time, UTC, Julian dates and Earth rotation angle.

Scenario code works in ``t_s`` = SI seconds since :class:`SimEpoch`. Keeping ``t_s`` small preserves
sub-picosecond float64 resolution that absolute GPS seconds (~1.4e9) would lose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

__all__ = ["GPS_EPOCH_UTC", "SECONDS_PER_WEEK", "SimEpoch", "gps_minus_utc_s"]

GPS_EPOCH_UTC = datetime(1980, 1, 6, tzinfo=timezone.utc)
SECONDS_PER_WEEK = 604_800
_JD_GPS_EPOCH = 2_444_244.5
_JD_J2000 = 2_451_545.0

# Dates from which GPS-UTC is 1, 2, ... 18 s (IERS Bulletin C).
_LEAPS = (
    (1981, 7), (1982, 7), (1983, 7), (1985, 7), (1988, 1), (1990, 1), (1991, 1), (1992, 7), (1993, 7),
    (1994, 7), (1996, 1), (1997, 7), (1999, 1), (2006, 1), (2009, 1), (2012, 7), (2015, 7), (2017, 1),
)  # fmt: skip


def gps_minus_utc_s(when_utc: datetime) -> int:
    """Leap-second offset GPS-UTC at a UTC instant from 1980-01-06 on (no leap second announced after 2017)."""
    if when_utc < GPS_EPOCH_UTC:
        raise ValueError("GPS time is undefined before 1980-01-06")
    return sum((when_utc.year, when_utc.month) >= d for d in _LEAPS)


@dataclass(frozen=True)
class SimEpoch:
    """Scenario time origin as integer GPS seconds since 1980-01-06 00:00:00 UTC.

    ``ut1_minus_utc_s`` defaults to zero (|UT1-UTC| < 0.9 s, i.e. < 0.4 km of Earth rotation at the equator).
    """

    gps_seconds: int
    ut1_minus_utc_s: float = 0.0

    @classmethod
    def from_utc(cls, when: datetime, *, ut1_minus_utc_s: float = 0.0) -> SimEpoch:
        """Build from an aware UTC datetime on a whole second."""
        if when.tzinfo is None:
            raise ValueError("when must be timezone-aware")
        when = when.astimezone(timezone.utc)
        if when.microsecond:
            raise ValueError("epoch must fall on a whole second; put the fraction in t_s")
        delta = when - GPS_EPOCH_UTC
        return cls(delta.days * 86_400 + delta.seconds + gps_minus_utc_s(when), ut1_minus_utc_s)

    @classmethod
    def from_gps_week(cls, week: int, tow_s: int, *, ut1_minus_utc_s: float = 0.0) -> SimEpoch:
        """Build from an un-rolled GPS week number and integer time of week."""
        return cls(int(week) * SECONDS_PER_WEEK + int(tow_s), ut1_minus_utc_s)

    def _utc_seconds(self) -> int:
        """UTC seconds since 1980-01-06, leap seconds removed as of the epoch."""
        utc = GPS_EPOCH_UTC + timedelta(seconds=self.gps_seconds)
        return self.gps_seconds - gps_minus_utc_s(utc - timedelta(seconds=gps_minus_utc_s(utc)))

    def to_utc(self, t_s: float = 0.0) -> datetime:
        """UTC datetime at ``t_s``."""
        return GPS_EPOCH_UTC + timedelta(seconds=self._utc_seconds()) + timedelta(seconds=float(t_s))

    @property
    def gps_week(self) -> int:
        """Un-rolled GPS week of the epoch."""
        return self.gps_seconds // SECONDS_PER_WEEK

    @property
    def gps_tow_s(self) -> int:
        """Integer GPS time of week of the epoch."""
        return self.gps_seconds % SECONDS_PER_WEEK

    def gps_seconds_since(self, gps_ref_s: float, t_s: np.ndarray | float) -> np.ndarray:
        """Seconds elapsed from absolute GPS second ``gps_ref_s`` (e.g. an ephemeris toe) to ``t_s``."""
        return (self.gps_seconds - float(gps_ref_s)) + np.asarray(t_s, dtype=np.float64)

    def julian_date_utc(self, t_s: np.ndarray | float = 0.0) -> tuple[float, np.ndarray]:
        """Split UTC Julian date ``(whole_part_ending_in_.5, day_fraction)``."""
        days, rem = divmod(self._utc_seconds(), 86_400)
        return _JD_GPS_EPOCH + days, (rem + np.asarray(t_s, dtype=np.float64)) / 86_400.0

    def gmst_rad(self, t_s: np.ndarray | float = 0.0) -> np.ndarray:
        """Greenwich mean sidereal time (IAU 1982, the convention SGP4/TEME uses) in ``[0, 2*pi)``."""
        jd0, frac = self.julian_date_utc(np.asarray(t_s, dtype=np.float64) + self.ut1_minus_utc_s)
        d0 = jd0 - _JD_J2000  # exact multiple of 0.5
        d = d0 + frac
        cent = d / 36_525.0
        # GMST[s] = 67310.54841 + (876600 h + 8640184.812866) T + 0.093104 T^2 - 6.2e-6 T^3. The 876600 h term is one
        # turn per UT1 day, so it is evaluated from the small day fraction to keep full precision.
        turns = math.fmod(d0, 1.0) + frac + (67_310.54841 + 8_640_184.812866 * cent + 0.093104 * cent**2 - 6.2e-6 * cent**3) / 86_400.0
        return np.mod(turns, 1.0) * (2.0 * math.pi)
