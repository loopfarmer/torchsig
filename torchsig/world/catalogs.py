"""Transmitter catalogues: load stations from a file you supply, or draw a synthetic region from the public band plans.

No station data ships with the package. :func:`load_stations` reads a CSV file with a header, or an SQLite file with tables ``sites``
(``site_id, lat, lon, ground_elev_m``) and ``emitters`` (``emitter_id, site_id, standard, status, role, center_freq_hz, erp_max_w,
polarization, ant_agl_m, ant_amsl_m``). Records that lack a value needed by the physics are left out and counted by reason in
:attr:`Stations.skipped`, unless you give a default for it.
"""

from __future__ import annotations

import csv
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from torchsig.protocols.broadcast.bands import BROADCAST_BANDS
from torchsig.sessions.clock import derive_seed
from torchsig.world.antennas import Isotropic
from torchsig.world.clocks import ClockModel
from torchsig.world.contracts import StaticTrajectory
from torchsig.world.frames import ecef_to_lla, enu_to_ecef, lla_to_ecef
from torchsig.world.scene import Transmitter

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping

    from torchsig.world.contracts import WaveformSource

__all__ = ["Station", "Stations", "load_stations", "synthetic_stations"]

_DIPOLE = 1.64  # gain over isotropic; ERP is stated relative to a half-wave dipole
# Catalogue standard -> service of torchsig.world.scenarios.passive_radar.SERVICES
_SERVICE = {"FM": "fm", "HD": "hd_radio", "DRM": "drm_plus", "DAB": "dab", "DVBT": "dvbt", "ISDBT": "isdbt", "ATSC1": "atsc1", "ATSC3": "atsc3"}
_POLARIZATION = {"H": ("H", 1.0), "V": ("V", 1.0), "C": ("RHCP", 2.0)}  # circular stations state their ERP per plane
_CSV_FIELDS = ("id", "standard", "center_freq_hz", "lat", "lon", "antenna_height_m", "erp_w", "polarization")
_SQL = """
select e.emitter_id, e.standard, e.center_freq_hz, s.lat, s.lon,
       coalesce(e.ant_amsl_m, s.ground_elev_m + e.ant_agl_m), e.erp_max_w, e.polarization
from emitters e left join sites s using (site_id)
where e.status = 'LICENSED' and e.role = 'MAIN'
  and (typeof(s.lat) not in ('real', 'integer') or s.lat between ? and ?)
  and (typeof(e.center_freq_hz) not in ('real', 'integer') or e.center_freq_hz between ? and ?)
"""


@dataclass(frozen=True)
class Station:
    """One transmitter. ``height_m`` is the antenna's height above sea level, used here as height above the ellipsoid.

    The geoid undulation (up to about 100 m, nearly the same for neighbouring stations) is ignored.
    """

    id: str
    standard: str
    carrier_hz: float
    lat_deg: float
    lon_deg: float
    height_m: float
    erp_w: float
    polarization: str

    @property
    def position(self) -> StaticTrajectory:
        """Antenna position."""
        return StaticTrajectory(tuple(lla_to_ecef(np.array([self.lat_deg, self.lon_deg, self.height_m]))))

    @property
    def bandwidth_hz(self) -> float:
        """Occupied bandwidth of the station's waveform; 0 for a standard without one."""
        from torchsig.world.scenarios.passive_radar import SERVICES  # noqa: PLC0415

        return SERVICES[_SERVICE[self.standard]].bandwidth_hz if self.standard in _SERVICE else 0.0

    def transmitter(self, *, seed: int = 0, waveform: WaveformSource | None = None) -> Transmitter:
        """Scene transmitter with the station's modulation (or your ``waveform``) and an exciter of the usual tolerance."""
        from torchsig.world.scenarios.passive_radar import SERVICES  # noqa: PLC0415

        if self.standard not in _SERVICE:
            raise ValueError(f"no waveform for standard {self.standard!r}; available: {sorted(_SERVICE)}")
        name, planes = _POLARIZATION[self.polarization]
        own = derive_seed(seed, "station", self.id)
        # FCC 47 CFR 73.1545: FM within 2 kHz. Digital networks are locked to GNSS.
        ffo = np.random.default_rng(own).uniform(-2e-7, 2e-7) if self.standard == "FM" else 0.0
        source = waveform or SERVICES[_SERVICE[self.standard]].make(own)
        return Transmitter(self.id, self.position, source, self.carrier_hz, self.erp_w * _DIPOLE * planes, Isotropic(name), clock=ClockModel(ffo=ffo))


@dataclass(frozen=True)
class Stations:
    """Stations in range, and how many records were left out for each reason."""

    stations: tuple[Station, ...]
    skipped: Mapping[str, int] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Station]:
        """Iterate over the stations."""
        return iter(self.stations)

    def __len__(self) -> int:
        """Number of stations kept."""
        return len(self.stations)

    def in_band(self, low_hz: float, high_hz: float) -> Stations:
        """Stations whose carrier lies in a band."""
        return replace(self, stations=tuple(s for s in self.stations if low_hz <= s.carrier_hz <= high_hz))


def _ground_distance_m(lat: float, lon: float, near: tuple[float, float]) -> float:
    a, b = (lla_to_ecef(np.array([*p, 0.0])) for p in ((lat, lon), near))
    return float(np.linalg.norm(a - b))


def _text(value: object) -> str | None:
    return (str(value).strip() or None) if value is not None else None


def _number(value: object, ident: object) -> float | None:
    """Number in a catalogue field; ``None`` if it is blank, NaN or infinite."""
    text = _text(value)
    if text is None:
        return None
    try:
        x = float(text)
    except ValueError:
        raise ValueError(f"station {ident!r}: {text!r} is not a number") from None
    return x if math.isfinite(x) else None


def _rows(path: Path, near: tuple[float, float], radius_m: float, band_hz: tuple[float, float]) -> Iterable[tuple]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = set(_CSV_FIELDS) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path.name} lacks the columns {sorted(missing)}")
            for row in reader:
                yield tuple(row[k] for k in _CSV_FIELDS)
        return
    span = math.degrees(radius_m / 6.3e6)
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        yield from db.execute(_SQL, (near[0] - span, near[0] + span, *band_hz))
    finally:
        db.close()


def load_stations(
    path: str | Path,
    *,
    near: tuple[float, float],
    radius_m: float,
    band_hz: tuple[float, float] = (0.0, 1e12),
    standards: Collection[str] = tuple(_SERVICE),
    default_erp_w: float | None = None,
    default_polarization: str | None = None,
) -> Stations:
    """Stations within ``radius_m`` of ``near`` (latitude, longitude) from a CSV or SQLite file, opened read-only.

    Args:
        path: File to read; the format follows from the suffix (``.csv``, otherwise SQLite).
        near: Centre of the region.
        radius_m: Largest distance.
        band_hz: Carrier limits.
        standards: Standards to keep.
        default_erp_w: Power for records without one; ``None`` leaves them out.
        default_polarization: ``"H"``, ``"V"`` or ``"C"`` for records without one; ``None`` leaves them out.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    kept, skipped = [], Counter()
    for ident, standard, *numbers, polarization in _rows(path, near, radius_m, band_hz):
        ident, standard, polarization = _text(ident), _text(standard), _text(polarization)
        carrier, lat, lon, height, erp = (_number(v, ident) for v in numbers)
        if lat is None or lon is None or carrier is None:
            skipped["no position or frequency"] += 1
            continue
        if _ground_distance_m(lat, lon, near) > radius_m or not band_hz[0] <= carrier <= band_hz[1]:
            continue
        power, plane = default_erp_w if erp is None else erp, polarization or default_polarization
        reason = None
        if standard not in standards:
            reason = f"standard {standard}"
        elif power is None:
            reason = "no ERP"
        elif power <= 0.0:
            reason = "ERP not positive"
        elif plane not in _POLARIZATION:
            reason = "no polarization"
        elif height is None:
            reason = "no antenna height"
        if reason:
            skipped[reason] += 1
        else:
            kept.append(Station(str(ident), standard, carrier, lat, lon, height, float(power), plane))
    return Stations(tuple(kept), dict(skipped))


_SYNTHETIC = {  # band -> (catalogue standard, polarisation, stations per market, channel spacing within a market)
    "fm_us": ("FM", "C", 6, 4),
    "atsc_vhf_high": ("ATSC1", "H", 1, 2),
    "atsc_uhf": ("ATSC1", "H", 4, 2),
    "dab_band3": ("DAB", "V", 3, 2),
    "dvbt_uhf_eu": ("DVBT", "H", 4, 2),
    "isdbt_uhf_jp": ("ISDBT", "H", 4, 2),
}


def synthetic_stations(
    origin_lla: tuple[float, float, float],
    *,
    radius_m: float = 250_000.0,
    markets: int = 5,
    bands: Collection[str] = ("fm_us", "atsc_vhf_high", "atsc_uhf"),
    seed: int = 0,
) -> Stations:
    """Invented stations around ``origin_lla``: ``markets`` towns, each with its own masts and channels from the band plan.

    Channels within a market keep the spacing planners use; different markets reuse them freely, so co-channel and
    adjacent-channel interference between towns occurs as it does on air. Powers fall between 1 % and 100 % of the band maximum.
    """
    unknown = set(bands) - set(_SYNTHETIC)
    if unknown:
        raise ValueError(f"no synthetic plan for {sorted(unknown)}; choose from {sorted(_SYNTHETIC)}")
    rng = np.random.default_rng(derive_seed(seed, "synthetic_stations", "sites"))
    r, a = radius_m * np.sqrt(rng.uniform(0.01, 1.0, markets)), rng.uniform(0.0, 2.0 * np.pi, markets)
    out = []
    for m in range(markets):
        for name in bands:
            band = BROADCAST_BANDS[name]
            standard, plane, count, spacing = _SYNTHETIC[name]
            offset = rng.integers(spacing)
            channels = rng.choice(np.arange(offset, len(band.channels), spacing), count, replace=False)
            for c in sorted(channels.tolist()):
                channel = band.channels[c]
                east, north = r[m] * np.sin(a[m]) + rng.normal(0.0, 5e3), r[m] * np.cos(a[m]) + rng.normal(0.0, 5e3)
                lat, lon, _ = ecef_to_lla(enu_to_ecef(np.array([[east, north, 0.0]]), origin_lla))[0]
                scale = 10.0 ** rng.uniform(-2.0, 0.0)
                height = origin_lla[2] + max(30.0, band.height_m * scale**0.25)
                out.append(Station(f"M{m}/{name}/{channel}", standard, float(band.channel_hz(channel)), float(lat), float(lon), height, band.erp_w * scale, plane))
    return Stations(tuple(out))
