"""Table of satellite downlinks: carriers, power, modulation, open demodulators and what this repository implements.

``orbit`` names a builder in ``torchsig.world.orbits.constellations``. Powers are given only where a document states them, as
the EIRP or as the minimum received power near the ground; ``None`` means that no reliable figure was found, not zero.
GNSS rows are taken from :data:`torchsig.protocols.gnss.l1_constellation.GNSS_SIGNALS`.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchsig.protocols.gnss.l1_constellation import GNSS_SIGNALS

from .hrit import HRIT_CARRIER_HZ, HRIT_SYMBOL_RATE_HZ
from .hrpt import AHRPT_SYMBOL_RATE_HZ, HRPT_BIT_RATE_HZ
from .iridium_schedule import iridium_simplex_channel_hz
from .lrpt import LRPT_SYMBOL_RATE_HZ, LRPT_VARIANTS
from .orbcomm import ORBCOMM_BIT_RATE_HZ, ORBCOMM_CHANNELS_HZ
from .starlink_dl import STARLINK_SAMPLE_RATE_HZ, starlink_channel_hz

__all__ = ["SATELLITE_DOWNLINKS", "SatelliteDownlink"]


@dataclass(frozen=True)
class SatelliteDownlink:
    """One downlink service.

    ``symbol_rate_hz`` is the channel symbol rate before spreading (OFDM: subcarrier-sample rate; APT: word rate).
    ``received_dbw`` is the specified minimum at the reference antenna of the ``power_source``. ``implementation`` is
    ``"source and receiver"``, ``"source"`` or ``"none"``, and ``module`` the module under ``torchsig.protocols``.
    """

    service: str
    orbit: str
    carriers_hz: tuple[float, ...]
    modulation: str
    symbol_rate_hz: float
    polarisation: str
    demodulators: tuple[str, ...]
    implementation: str
    module: str | None
    eirp_dbw: float | None = None
    received_dbw: float | None = None
    power_source: str = ""
    active: bool = True
    note: str = ""


_FULL, _NONE = "source and receiver", "none"
_KLM = "NOAA KLM User's Guide (2014), radiated power at 63 deg from nadir"
_GRSAT = ("gr-satellites",)

SATELLITE_DOWNLINKS: dict[str, SatelliteDownlink] = {
    "NOAA_APT": SatelliteDownlink(
        "NOAA APT", "polar_weather", (137.1e6, 137.5e6, 137.62e6, 137.9125e6), "FM with 2400 Hz AM subcarrier", 4160.0, "RHCP", ("SatDump", "noaa-apt", "aptdec"), _FULL, "satellite.apt",
        eirp_dbw=6.7, power_source=_KLM, active=False, note="last satellites decommissioned in 2025",
    ),
    "NOAA_HRPT": SatelliteDownlink(
        "NOAA HRPT", "polar_weather", (1698.0e6, 1702.5e6, 1707.0e6), "split-phase PM, 67 deg", HRPT_BIT_RATE_HZ, "RHCP (1702.5 MHz: LHCP)", ("SatDump",), _FULL, "satellite.hrpt",
        eirp_dbw=10.1, power_source=_KLM, active=False, note="last satellites decommissioned in 2025",
    ),
    "METOP_AHRPT": SatelliteDownlink("MetOp AHRPT", "polar_weather", (1701.3e6, 1707.0e6), "QPSK, r=3/4 K=7 + RS(255,223)", AHRPT_SYMBOL_RATE_HZ, "RHCP", ("SatDump",), _FULL, "satellite.hrpt"),
    "METEOR_LRPT": SatelliteDownlink(
        "Meteor-M LRPT", "polar_weather", tuple(v.carrier_hz for v in LRPT_VARIANTS.values()), "QPSK or OQPSK, r=1/2 K=7 + RS(255,223)", LRPT_SYMBOL_RATE_HZ, "RHCP", ("SatDump", "medet"), _FULL, "satellite.lrpt",
        note="the 80 ksym/s interleaved mode is not implemented",
    ),
    "GOES_HRIT": SatelliteDownlink(
        "GOES-R HRIT/EMWIN", "weather_geo", (HRIT_CARRIER_HZ,), "BPSK, r=1/2 K=7 + RS(255,223)", HRIT_SYMBOL_RATE_HZ, "linear", ("SatDump", "goestools"), _FULL, "satellite.hrit",
        eirp_dbw=26.7, power_source="NOAA GRB and HRIT/EMWIN link budget, 56.7 dBm",
    ),
    "GOES_GRB": SatelliteDownlink("GOES-R rebroadcast (GRB)", "weather_geo", (1686.6e6,), "DVB-S2", 8_665_938.0, "dual circular", ("SatDump",), _NONE, None, note="needs a decodable DVB-S2 generator"),
    "GK2A_LRIT": SatelliteDownlink(
        "GEO-KOMPSAT-2A LRIT", "weather_geo", (1692.14e6,), "BPSK, r=1/2 K=7 + RS(255,223)", 128e3, "linear", ("SatDump", "xrit-rx"), _NONE, None, note="same layers as GOES HRIT; operational files are encrypted"
    ),
    "ORBCOMM": SatelliteDownlink(
        "Orbcomm subscriber downlink", "orbcomm", ORBCOMM_CHANNELS_HZ, "SDPSK", ORBCOMM_BIT_RATE_HZ, "RHCP", ("SatDump", "ORBCOMM-receiver"), _FULL, "satellite.orbcomm",
        eirp_dbw=12.0, power_source="ORBCOMM System Overview A80TD0008 rev. G, table C.2, at 5 deg elevation; ground flux held below -125 dB(W/m2) in 4 kHz",
    ),
    "IRIDIUM_RING_ALERT": SatelliteDownlink(
        "Iridium ring alert", "iridium", (iridium_simplex_channel_hz(7),), "DE-QPSK bursts, BCH(31,21)", 25e3, "RHCP", ("gr-iridium", "iridium-toolkit"), _FULL, "satellite.iridium_schedule",
    ),
    "IRIDIUM_MESSAGING": SatelliteDownlink(
        "Iridium simplex messaging", "iridium", tuple(iridium_simplex_channel_hz(c) for c in (3, 4, 10, 11)), "DE-QPSK bursts", 25e3, "RHCP", ("gr-iridium", "iridium-toolkit"), "source", "satellite.iridium_schedule",
        note="real burst shape, random contents",
    ),
    "STARLINK_KU": SatelliteDownlink(
        "Starlink Ku-band user downlink", "starlink", tuple(starlink_channel_hz(c) for c in range(1, 9)), "OFDM, N=1024, 4QAM and higher", STARLINK_SAMPLE_RATE_HZ, "circular", (), _FULL, "satellite.starlink_dl",
        note="synchronisation sequences and edge pilots are real, all other cells random; the receiver tracks, it does not decode",
    ),
    "CUBESAT_AFSK_1K2": SatelliteDownlink("AX.25 1200 baud", "iss", (145.825e6, 437.825e6), "AFSK (Bell 202) on FM", 1200.0, "linear", _GRSAT, _FULL, "satellite.cubesat", note="ISS carriers; CubeSats use 435-438 MHz"),
    "CUBESAT_GMSK_9K6": SatelliteDownlink("AX.25 G3RUH 9600 baud", "iss", (435.103e6,), "GFSK, scrambled NRZ-I", 9600.0, "linear", _GRSAT, _FULL, "satellite.cubesat", note="FalconSat-3 as an example; carriers are coordinated per satellite in 435-438 MHz"),
    "CUBESAT_AX100": SatelliteDownlink("GomSpace AX100", "iss", (437.25e6,), "GFSK, RS(255,223)", 19_200.0, "linear", _GRSAT, _FULL, "satellite.cubesat", note="GOMX-3 as an example; 1200-19200 baud in use"),
}  # fmt: skip

_ORBITS = {"GPS": "gps", "GAL": "galileo", "BDS": "beidou", "GLO": "glonass", "SBAS": "sbas"}
SATELLITE_DOWNLINKS |= {
    name: SatelliteDownlink(
        name.replace("_", " "), _ORBITS[spec.system], (spec.carrier_hz,), spec.modulation, spec.symbol_rate_hz, "RHCP", ("gnss-sdr", "PocketSDR"), _FULL, "gnss.l1_constellation",
        received_dbw=spec.min_power_dbw, power_source="interface control document, minimum near the ground", note=f"navigation message: {spec.message}",
    )
    for name, spec in GNSS_SIGNALS.items()
}  # fmt: skip
