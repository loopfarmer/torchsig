"""Mean orbital elements (TLE and CCSDS OMM records) and their SGP4/SDP4 trajectories.

TLE columns and the alpha-5 catalogue-number scheme follow the CelesTrak/Space-Track format notes; OMM keywords follow
CCSDS 502.0-B. Accuracy of the theory itself is about 1 km at epoch in LEO, growing 1-3 km per day; polar motion
(< 15 m) and, unless given in the ``SimEpoch``, UT1-UTC (< 0.42 km at the equator) are ignored.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.world.frames import inertial_to_ecef
from torchsig.world.orbits.gnsstime import utc_to_gps
from torchsig.world.orbits.sgp4 import ERRORS, RECORD, init_records, propagate

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from torchsig.world.epoch import SimEpoch

__all__ = ["MeanElements", "Sgp4Batch", "Sgp4Trajectory", "parse_omm", "parse_tle", "parse_tle_file"]

_EPOCH_1950 = datetime(1949, 12, 31, tzinfo=timezone.utc)
_ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O are not used
_LINE_LEN = 69
_DIFF_STEP_S = 0.5


@dataclass(frozen=True)
class MeanElements:
    """SGP4 mean elements (TEME of epoch, Kozai mean motion) in TLE units."""

    epoch_utc: datetime
    inclination_deg: float
    raan_deg: float
    eccentricity: float
    arg_perigee_deg: float
    mean_anomaly_deg: float
    mean_motion_rev_day: float
    bstar: float = 0.0
    norad_id: int = 0
    name: str = ""
    intl_designator: str = ""

    def __post_init__(self) -> None:
        """Reject elements the theory cannot represent."""
        if self.epoch_utc.tzinfo is None:
            raise ValueError("epoch_utc must be timezone-aware")
        if not (0.0 <= self.eccentricity < 1.0 and self.mean_motion_rev_day > 0.0 and 0.0 <= self.inclination_deg <= 180.0):  # noqa: PLR2004
            raise ValueError(f"mean elements of {self.name or self.norad_id} are out of range")


def _satnum(field: str) -> int:
    """Catalogue number, plain or alpha-5 (``A0000`` = 100000)."""
    field = field.strip()
    if field[:1].isalpha():
        if field[0] not in _ALPHA5:
            raise ValueError(f"{field!r} is not an alpha-5 catalogue number")
        return (10 + _ALPHA5.index(field[0])) * 10_000 + int(field[1:])
    return int(field)


def _implied(field: str) -> float:
    """``-12345-6`` meaning -0.12345e-6."""
    sign = -1.0 if field[0] == "-" else 1.0
    return sign * float("0." + field[1:6].replace(" ", "0")) * 10.0 ** int(field[6:].strip() or 0)


def _check_line(line: str, number: str) -> str:
    line = line.rstrip("\r\n ")
    if len(line) != _LINE_LEN or line[0] != number or line[1] != " ":
        raise ValueError(f"not a {_LINE_LEN}-column TLE line {number}: {line!r}")
    total = sum(int(c) if c.isdigit() else c == "-" for c in line[:-1]) % 10
    if str(total) != line[-1]:
        raise ValueError(f"TLE line {number} checksum is {line[-1]}, computed {total}")
    return line


def parse_tle(line1: str, line2: str, name: str = "") -> MeanElements:
    """Parse one two-line element set; raises ``ValueError`` on any format or checksum error."""
    l1, l2 = _check_line(line1, "1"), _check_line(line2, "2")
    if l1[2:7] != l2[2:7]:
        raise ValueError(f"TLE lines belong to different objects: {l1[2:7]} and {l2[2:7]}")
    if l1[62] not in " 02":
        raise ValueError(f"ephemeris type {l1[62]} is not SGP4 (type 4 is SGP4-XP)")
    yy = int(l1[18:20])
    year = yy + (1900 if yy >= 57 else 2000)  # noqa: PLR2004
    epoch = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=int(l1[20:23]) - 1, microseconds=round(float("0" + l1[23:32]) * 86_400e6))
    return MeanElements(
        epoch_utc=epoch,
        inclination_deg=float(l2[8:16]),
        raan_deg=float(l2[17:25]),
        eccentricity=float("0." + l2[26:33].replace(" ", "0")),
        arg_perigee_deg=float(l2[34:42]),
        mean_anomaly_deg=float(l2[43:51]),
        mean_motion_rev_day=float(l2[52:63]),
        bstar=_implied(l1[53:61]),
        norad_id=_satnum(l1[2:7]),
        name=name.removeprefix("0 ").strip(),
        intl_designator=l1[9:17].strip(),
    )


def parse_tle_file(text: str) -> list[MeanElements]:
    """Parse 2LE or 3LE text (optional name line before each pair); a damaged element line raises, it is never skipped."""
    out, name, first = [], "", ""
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line or line.startswith("#"):
            continue
        if first:
            out.append(parse_tle(first, line, name))
            name = first = ""
        elif line.startswith("1 ") and len(line) == _LINE_LEN:
            first = line
        elif name:
            raise ValueError(f"expected TLE line 1 after {name!r}, got {line!r}")
        else:
            name = line
    if first or name:
        raise ValueError("TLE text ends with an incomplete element set")
    return out


def _omm_records(text: str) -> Iterable[dict[str, Any]]:
    head = text.lstrip("\ufeff \t\r\n")
    if head[:1] in "[{":
        data = json.loads(head)
        return data if isinstance(data, list) else [data]
    first = head.split("\n", 1)[0]
    if "=" not in first and "," in first:
        return list(csv.DictReader(io.StringIO(head)))
    records: list[dict[str, str]] = []
    for line in head.splitlines():
        key, eq, value = line.partition("=")
        key = key.strip()
        if not eq or key.startswith("COMMENT"):
            continue
        if not records or key in records[-1]:  # the first repeated keyword starts the next concatenated message
            records.append({})
        records[-1][key] = value.strip() if key == "OBJECT_NAME" else value.partition("[")[0].strip()  # "[deg]" unit notes
    return records


def parse_omm(text: str) -> list[MeanElements]:
    """Parse CCSDS OMM records as distributed by CelesTrak: JSON (object or list), CSV with header, or KVN."""
    out = []
    for rec in _omm_records(text):
        for key, allowed in (("TIME_SYSTEM", ("UTC",)), ("REF_FRAME", ("TEME",)), ("MEAN_ELEMENT_THEORY", ("SGP4", "SGP/SGP4")), ("EPHEMERIS_TYPE", ("0", "2"))):
            if str(rec.get(key) or allowed[0]).strip() not in allowed:
                raise ValueError(f"unsupported OMM {key} = {rec[key]!r}")
        try:
            stamp = datetime.fromisoformat(str(rec["EPOCH"]).strip())
            out.append(
                MeanElements(
                    epoch_utc=stamp.astimezone(timezone.utc) if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc),
                    inclination_deg=float(rec["INCLINATION"]),
                    raan_deg=float(rec["RA_OF_ASC_NODE"]),
                    eccentricity=float(rec["ECCENTRICITY"]),
                    arg_perigee_deg=float(rec["ARG_OF_PERICENTER"]),
                    mean_anomaly_deg=float(rec["MEAN_ANOMALY"]),
                    mean_motion_rev_day=float(rec["MEAN_MOTION"]),
                    bstar=float(rec["BSTAR"]),
                    norad_id=int(rec.get("NORAD_CAT_ID") or 0),
                    name=str(rec.get("OBJECT_NAME") or ""),
                    intl_designator=str(rec.get("OBJECT_ID") or ""),
                )
            )
        except KeyError as exc:
            raise ValueError(f"OMM record lacks {exc.args[0]}") from None
    return out


class Sgp4Batch:
    """Many element sets propagated together on one scenario time axis."""

    def __init__(self, elements: Sequence[MeanElements], epoch: SimEpoch) -> None:
        self.elements = tuple(elements)
        self.epoch = epoch
        self._recs = np.zeros(len(self.elements), dtype=RECORD)
        self._t0 = np.empty(len(self.elements))  # seconds from element epoch to t_s = 0
        for i, e in enumerate(self.elements):
            whole, frac = utc_to_gps(e.epoch_utc)
            self._t0[i] = (epoch.gps_seconds - whole) - frac
            angles = (math.radians(a) for a in (e.inclination_deg, e.raan_deg, e.arg_perigee_deg, e.mean_anomaly_deg))
            inclo, nodeo, argpo, mo = angles
            row = (e.mean_motion_rev_day * 2.0 * math.pi / 1440.0, e.eccentricity, inclo, nodeo, argpo, mo, e.bstar, (e.epoch_utc - _EPOCH_1950) / timedelta(days=1))
            for name, value in zip(RECORD.names[: len(row)], row, strict=True):
                self._recs[name][i] = value
        init_records(self._recs)

    def state_teme(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """SGP4's own TEME ``(position m, velocity m/s, error code)`` with shapes ``(S, N, 3), (S, N, 3), (S, N)``."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        if not np.isfinite(t).all():
            raise ValueError("t_s must be finite")
        r, v, err = propagate(self._recs, (self._t0[:, None] + t) / 60.0)
        return r * 1e3, v * 1e3, err

    def states_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position and SGP4 velocity ``(S, N, 3)``; satellites the theory rejects (decayed) are NaN.

        SGP4's velocity differs from the derivative of its position by 0.02-0.2 m/s; use :class:`Sgp4Trajectory`
        where delay rate must match delay.
        """
        r, v, _ = self.state_teme(t_s)
        return inertial_to_ecef(r, v, self.epoch.gmst_rad(np.atleast_1d(t_s)))


class Sgp4Trajectory:
    """One element set as a ``Trajectory``; raises ``ValueError`` where SGP4 reports decay or invalid elements.

    The velocity is the numerical derivative of the SGP4 position (4th-order central difference), not SGP4's own output, so
    Doppler, delay rate and delay are mutually consistent.
    """

    def __init__(self, elements: MeanElements, epoch: SimEpoch) -> None:
        self.elements = elements
        self.epoch = epoch
        self._batch = Sgp4Batch([elements], epoch)

    def _position(self, t: np.ndarray) -> np.ndarray:
        r, v, err = self._batch.state_teme(t)
        if err.any():
            raise ValueError(f"SGP4 failed for {self.elements.name or self.elements.norad_id}: {ERRORS[int(err[err > 0][0])]}")
        return inertial_to_ecef(r[0], v[0], self.epoch.gmst_rad(t))[0]

    def state_ecef(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ECEF position (m) and velocity (m/s) at scenario times ``t_s``."""
        t = np.atleast_1d(np.asarray(t_s, dtype=np.float64))
        h = _DIFF_STEP_S
        p = self._position((t[:, None] + h * np.array([0.0, -2.0, -1.0, 1.0, 2.0])).ravel()).reshape(-1, 5, 3)
        return p[:, 0], ((p[:, 1] - p[:, 4]) + 8.0 * (p[:, 3] - p[:, 2])) / (12.0 * h)
