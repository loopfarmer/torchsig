"""Orbit-ready GNSS signal sources: any satellite, any signal, evaluated at arbitrary transmit time.

Every source implements ``torchsig.world.contracts.WaveformSource``. Sample ``k`` is what the satellite radiates when
ITS OWN clock reads ``gps_seconds + k / sample_rate_hz``; code phase, secondary codes and navigation symbols are computed
from that reading with integer arithmetic, so a source needs no per-scene storage and is exact after days. Satellite clock
error enters only through the scene's transmitter :class:`~torchsig.world.clocks.ClockModel`
(see :func:`broadcast_clock_model`), exactly as in orbit: a receiver that applies the broadcast correction gets GPS time.

Samples are the signal averaged over one sample interval centred on ``k / rate``. Chip edges therefore keep sub-sample
timing at any (even incommensurate) sample rate, without the common half-sample bias of point sampling. The full signal
has unit power; the averaged samples hold slightly less (0.83 at two samples per chip) because the outer spectrum is lost.
What folds back at two samples per chip makes a tracked C/A code delay wander by 1 to 3 m over seconds; a source at five
samples per chip and a receiver at 2.5 Msample/s or more bring that to centimetres.

The codes are in :mod:`torchsig.protocols.gnss.ranging_codes`.

Data channels whose message coding is not implemented (GPS CNAV-2 on L1C-D, BeiDou B-CNAV2 on B2a-D) carry
reproducible pseudo-random symbols instead; :attr:`GNSSSignalSpec.message` says which.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numba import njit

from torchsig.protocols.gnss.gps_l1ca import compute_sv_ecef_and_clock, generate_ca_bits
from torchsig.protocols.gnss.nav_messages import CNAVMessage, D1Message, FNAVMessage, GNAVMessage, INAVMessage, LNAVMessage, glonass_minus_gps_s
from torchsig.protocols.gnss.ranging_codes import (
    _B2AD_SECONDARY,
    _E1C_CS25,
    _NH10,
    _NH20,
    _bipolar,
    _bits,
    beidou_b1i_code,
    beidou_b2a_code,
    beidou_b2a_pilot_secondary,
    galileo_e1_code,
    galileo_e5_code,
    galileo_e5_secondary,
    glonass_st_code,
    gps_l1c_code,
    gps_l1c_overlay,
    gps_l2c_code,
    gps_l5_code,
    sbas_l1_code,
)
from torchsig.protocols.gnss.sbas import SBASL1Message, SBASL5Message
from torchsig.sessions.clock import derive_seed
from torchsig.world.clocks import ClockModel

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "GNSS_SIGNALS",
    "GNSSComponent",
    "GNSSSignalSource",
    "GNSSSignalSpec",
    "NavMessage",
    "PseudoRandomSymbols",
    "acquire_gnss",
    "beidou_b1i_code",
    "beidou_b2a_code",
    "beidou_b2a_pilot_secondary",
    "broadcast_clock_model",
    "galileo_e1_code",
    "galileo_e5_code",
    "galileo_e5_secondary",
    "glonass_l1of_carrier_hz",
    "glonass_st_code",
    "gnss_carrier_hz",
    "gnss_signal_source",
    "gps_l1c_code",
    "gps_l1c_overlay",
    "gps_l2c_code",
    "gps_l5_code",
    "sbas_l1_code",
    "track_gnss",
]

_CHIP = 1_023_000
_GLONASS_L1_HZ = 1_602_000_000.0
_GLONASS_L1_STEP_HZ = 562_500.0


class NavMessage(Protocol):
    """Navigation symbol stream indexed by satellite system time."""

    def symbols(self, first: int, count: int) -> np.ndarray:
        """+/-1 symbols ``first .. first+count-1``; symbol 0 starts at system time 0."""
        ...


@dataclass(frozen=True)
class PseudoRandomSymbols:
    """Reproducible random data symbols for channels whose message structure is not modelled."""

    seed: int
    tag: str
    _BLOCK = 4096

    def symbols(self, first: int, count: int) -> np.ndarray:
        """+/-1 symbols, independent of how reads are split."""
        lo, hi = first // self._BLOCK, (first + max(count, 1) - 1) // self._BLOCK
        parts = [np.random.default_rng(derive_seed(self.seed, "gnss_symbols", self.tag, b)).integers(0, 2, self._BLOCK, dtype=np.int8) for b in range(lo, hi + 1)]
        return _bipolar(np.concatenate(parts)[first - lo * self._BLOCK :][:count])


@dataclass(frozen=True)
class GNSSComponent:
    """One coherent signal component: a complex table spanning one primary code period times per-period +/-1 factors.

    ``overlays`` are secondary codes (one chip per code period); ``data`` are ``(message, periods_per_symbol)`` pairs.
    """

    table: np.ndarray
    overlays: tuple[np.ndarray, ...] = ()
    data: tuple[tuple[NavMessage, int], ...] = ()

    def period_factors(self, first: int, count: int) -> np.ndarray:
        """Product of all secondary codes and data symbols for ``count`` code periods from absolute period ``first``."""
        out = np.ones(count)
        periods = [first + i for i in range(count)]
        for ov in self.overlays:
            out *= ov[[p % ov.size for p in periods]]
        for msg, per in self.data:
            s0 = first // per
            sym = msg.symbols(s0, periods[-1] // per - s0 + 1)
            out *= sym[[p // per - s0 for p in periods]]
        return out


@njit(cache=True, nogil=True)
def _average(table: np.ndarray, factors: np.ndarray, base: int, num: int, den: int, edge0: int, n: int, out: np.ndarray) -> None:
    """Mean of the piecewise-constant signal over ``n`` consecutive sample intervals.

    Interval ``i`` runs from ``(edge0 + i*num)/den`` to ``(edge0 + (i+1)*num)/den`` table steps after step ``base``.
    """
    size = table.size
    a = edge0
    for i in range(n):
        b = a + num
        acc = 0.0 + 0.0j
        pos = a
        step = a // den
        while pos < b:
            end = min((step + 1) * den, b)
            j = base + step
            acc += (end - pos) * factors[j // size] * table[j % size]
            pos = end
            step += 1
        out[i] += acc / num
        a = b


_GRID = 32_768


@dataclass(frozen=True)
class GNSSSignalSource:
    """Random-access unit-power complex baseband of one satellite signal (a ``WaveformSource``).

    ``step_rate_hz`` is the rate of the component tables (chip rate times sub-chips). ``system_seconds`` is the integer
    system time (GPST, GST, BDT or GLONASS time, seconds) at sample 0; symbol and secondary-code phase follow from it.
    Negative sample indices are earlier times, not zeros, because satellites never stop transmitting.
    """

    components: tuple[GNSSComponent, ...]
    step_rate_hz: int
    sample_rate_hz: float
    system_seconds: int
    carrier_hz: float
    name: str = ""
    _ratio: Fraction = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate rates and freeze the exact table-steps-per-sample ratio."""
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if int(self.system_seconds) != self.system_seconds:
            raise ValueError("system_seconds must be a whole number of seconds")
        ratio = Fraction(int(self.step_rate_hz)) / Fraction(float(self.sample_rate_hz)).limit_denominator(1_000_000)
        if ratio.numerator * 2 * (_GRID + 1) >= 1 << 62:
            raise ValueError("sample rate is too incommensurate with the chip rate for exact arithmetic")
        object.__setattr__(self, "_ratio", ratio)

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``; identical for any split of a capture."""
        start, count = int(start), int(count)
        out = np.zeros(count, dtype=np.complex128)
        num, den = self._ratio.numerator, 2 * self._ratio.denominator
        origin = int(self.system_seconds) * int(self.step_rate_hz)
        done = 0
        while done < count:
            k = start + done
            n = min(count - done, _GRID - k % _GRID)
            first_edge = (2 * k - 1) * num  # lower edge of sample k, in table steps times den
            whole, edge0 = divmod(first_edge, den)
            step0 = origin + whole
            for comp in self.components:
                size = comp.table.size
                period0, base = divmod(step0, size)
                last = base + (edge0 + 2 * num * n) // den
                factors = comp.period_factors(period0, last // size + 1)
                _average(comp.table, factors, base, 2 * num, den, edge0, n, out[done : done + n])
            done += n
        return out.astype(np.complex64)


@dataclass(frozen=True)
class GNSSSignalSpec:
    """Catalogue entry of one GNSS signal.

    ``min_power_dbw`` is the interface document's minimum received power of the whole signal near the ground at 5 deg
    elevation (GPS III / BeiDou MEO values where satellite types differ): 3 dBi linear reference antenna, except Galileo
    (0 dBi). ``message`` states what modulates the data channel.
    """

    system: str
    carrier_hz: float
    chip_rate_hz: float
    code_period_s: float
    symbol_rate_hz: float
    modulation: str
    min_rate_hz: float
    min_power_dbw: float
    message: str


GNSS_SIGNALS: dict[str, GNSSSignalSpec] = {
    "GPS_L1CA": GNSSSignalSpec("GPS", 1_575_420_000.0, 1.023e6, 1e-3, 50.0, "BPSK(1)", 2.046e6, -158.5, "LNAV"),
    "GPS_L1C": GNSSSignalSpec("GPS", 1_575_420_000.0, 1.023e6, 1e-2, 100.0, "BOC(1,1) + TMBOC(6,1,4/33)", 4.092e6, -157.0, "pseudo-random (CNAV-2 LDPC not implemented)"),
    "GPS_L2C": GNSSSignalSpec("GPS", 1_227_600_000.0, 0.5115e6, 2e-2, 50.0, "BPSK(1) time-multiplexed CM/CL", 2.046e6, -158.5, "CNAV"),
    "GPS_L5": GNSSSignalSpec("GPS", 1_176_450_000.0, 10.23e6, 1e-3, 100.0, "QPSK(10)", 20.46e6, -154.0, "CNAV"),
    "GAL_E1": GNSSSignalSpec("GAL", 1_575_420_000.0, 1.023e6, 4e-3, 250.0, "CBOC(6,1,1/11)", 4.092e6, -157.25, "I/NAV"),
    "GAL_E5A": GNSSSignalSpec("GAL", 1_176_450_000.0, 10.23e6, 1e-3, 50.0, "QPSK(10)", 20.46e6, -155.25, "F/NAV"),
    "GAL_E5B": GNSSSignalSpec("GAL", 1_207_140_000.0, 10.23e6, 1e-3, 250.0, "QPSK(10)", 20.46e6, -155.25, "I/NAV"),
    "GAL_E5": GNSSSignalSpec("GAL", 1_191_795_000.0, 10.23e6, 1e-3, 250.0, "AltBOC(15,10)", 51.15e6, -152.25, "F/NAV + I/NAV"),
    "BDS_B1I": GNSSSignalSpec("BDS", 1_561_098_000.0, 2.046e6, 1e-3, 50.0, "BPSK(2)", 4.092e6, -163.0, "D1 (MEO/IGSO)"),
    "BDS_B2A": GNSSSignalSpec("BDS", 1_176_450_000.0, 10.23e6, 1e-3, 200.0, "QPSK(10)", 20.46e6, -156.0, "pseudo-random (B-CNAV2 LDPC not implemented)"),
    "GLO_L1OF": GNSSSignalSpec("GLO", _GLONASS_L1_HZ, 0.511e6, 1e-3, 100.0, "BPSK(0.5) FDMA", 1.022e6, -161.0, "GNAV"),
    "SBAS_L1": GNSSSignalSpec("SBAS", 1_575_420_000.0, 1.023e6, 1e-3, 500.0, "BPSK(1)", 2.046e6, -161.0, "SBAS L1"),
    "SBAS_L5": GNSSSignalSpec("SBAS", 1_176_450_000.0, 10.23e6, 1e-3, 500.0, "BPSK(10)", 20.46e6, -158.0, "SBAS L5 (DFMC)"),
}


def glonass_l1of_carrier_hz(channel: int) -> float:
    """L1OF FDMA carrier ``1602 MHz + k * 562.5 kHz`` for frequency number ``k`` in ``-7..+6``."""
    if not -7 <= int(channel) <= 6:  # noqa: PLR2004
        raise ValueError("GLONASS frequency number must be in -7..6")
    return _GLONASS_L1_HZ + int(channel) * _GLONASS_L1_STEP_HZ


def gnss_carrier_hz(signal: str, *, glonass_channel: int = 0) -> float:
    """Carrier frequency of ``signal`` (``glonass_channel`` applies to GLO_L1OF only)."""
    if signal not in GNSS_SIGNALS:
        raise ValueError(f"unknown GNSS signal {signal!r}; choose from {sorted(GNSS_SIGNALS)}")
    return glonass_l1of_carrier_hz(glonass_channel) if signal == "GLO_L1OF" else GNSS_SIGNALS[signal].carrier_hz


# System letter an ephemeris must carry; SBAS L5 orbits are Keplerian with GPS constants, and KeplerEphemeris has no "S".
_RINEX = {"GPS": "G", "GAL": "E", "BDS": "C", "GLO": "R", "SBAS_L1": "S", "SBAS_L5": "G"}
_BOC11 = np.repeat([1.0, -1.0], 6)
_BOC61 = np.tile([1.0, -1.0], 6)


def _e5_altboc_components(prn: int, data_a: NavMessage, data_b: NavMessage) -> tuple[GNSSComponent, ...]:
    """The eight terms of Galileo OS SIS ICD equation 3 on a 12-steps-per-chip grid (8 steps per sub-carrier period)."""
    code = {c: galileo_e5_code(prn, c).astype(np.float64) for c in ("aI", "aQ", "bI", "bQ")}
    ovl = {c: galileo_e5_secondary(prn, c) for c in ("aI", "aQ", "bI", "bQ")}
    data = {"aI": ((data_a, 20),), "bI": ((data_b, 4),), "aQ": (), "bQ": ()}
    r2 = math.sqrt(2.0)
    single = 0.5 * np.array([r2 + 1, 1, -1, -r2 - 1, -r2 - 1, -1, 1, r2 + 1])
    product = 0.5 * np.array([1 - r2, 1, -1, r2 - 1, r2 - 1, -1, 1, 1 - r2])
    step = np.arange(12 * 10_230) % 8
    comps = []
    for term, members in (("aI", ("aI",)), ("aQ", ("aQ",)), ("bI", ("bI",)), ("bQ", ("bQ",)), ("aI", ("aQ", "bI", "bQ")), ("aQ", ("aI", "bI", "bQ")), ("bI", ("bQ", "aI", "aQ")), ("bQ", ("bI", "aI", "aQ"))):
        sc = single if len(members) == 1 else product
        side = -1j if term[0] == "a" else 1j
        sub = (1j if term[1] == "Q" else 1.0) * (sc[step] + side * sc[(step - 2) % 8]) / (2.0 * r2)
        chips = np.prod([code[m] for m in members], axis=0)
        comps.append(GNSSComponent(np.repeat(chips, 12) * sub, tuple(ovl[m] for m in members), sum((data[m] for m in members), ())))
    return tuple(comps)


def gnss_signal_source(
    signal: str,
    prn: int,
    *,
    sample_rate_hz: float,
    gps_seconds: int,
    ephemeris: Any | None = None,
    message: NavMessage | None = None,
    glonass_channel: int = 0,
    seed: int = 0,
) -> GNSSSignalSource:
    """Build the signal of one satellite for a scene that starts at absolute GPS second ``gps_seconds``.

    ``ephemeris`` is an ``LNAVEphemeris`` or an ephemeris of ``torchsig.world.orbits`` (``GlonassEphemeris`` for GLO_L1OF,
    ``SbasEphemeris`` for SBAS_L1, else ``KeplerEphemeris``, with system "G" for SBAS_L5) that is encoded into the genuine navigation message.
    ``message`` overrides it, e.g. with an ``SBASL1Message`` that carries corrections.
    With neither, the data channel carries reproducible pseudo-random symbols derived from ``seed``.
    GNSS system times are taken as synchronous with GPST: GST = GPST, BDT = GPST - 14 s, GLONASS time = UTC + 3 h.
    """
    carrier = gnss_carrier_hz(signal, glonass_channel=glonass_channel)
    letter = _RINEX.get(signal) or _RINEX[signal[:3]]
    if ephemeris is not None and (int(ephemeris.prn) != int(prn) or getattr(ephemeris, "system", letter) != letter):
        raise ValueError(f"the ephemeris does not belong to satellite {int(prn)} of {signal}")
    rnd = PseudoRandomSymbols(seed, f"{signal}/{int(prn)}")

    def nav(factory: Callable[[object], NavMessage]) -> NavMessage:
        if message is not None:
            return message
        return rnd if ephemeris is None else factory(ephemeris)

    if int(gps_seconds) != gps_seconds:
        raise ValueError("gps_seconds must be a whole number of seconds")
    t, step = int(gps_seconds), _CHIP
    if sample_rate_hz < GNSS_SIGNALS[signal].min_rate_hz:
        raise ValueError(f"{signal} needs at least {GNSS_SIGNALS[signal].min_rate_hz:.4g} samples/s to avoid folding its main lobes")
    if signal == "GPS_L1CA":
        comps = (GNSSComponent(_bipolar(generate_ca_bits(prn)).astype(np.complex128), data=((nav(LNAVMessage), 20),)),)
    elif signal == "GPS_L1C":
        step = 12 * _CHIP
        tmboc = np.isin(np.arange(10_230) % 33, (0, 4, 6, 29))[:, None]  # IS-GPS-800J section 3.3
        pilot = gps_l1c_code(prn, "P")[:, None] * np.where(tmboc, _BOC61, _BOC11)
        comps = (
            GNSSComponent(0.5 * (gps_l1c_code(prn, "D")[:, None] * _BOC11).ravel().astype(np.complex128), data=((nav(lambda _: rnd), 1),)),
            GNSSComponent(math.sqrt(0.75) * pilot.ravel().astype(np.complex128), (gps_l1c_overlay(prn),)),
        )
    elif signal == "GPS_L2C":
        cm, cl = np.zeros(20_460, dtype=np.complex128), np.zeros(1_534_500, dtype=np.complex128)
        cm[0::2], cl[1::2] = gps_l2c_code(prn, "CM"), gps_l2c_code(prn, "CL")
        comps = (GNSSComponent(cm, data=((nav(lambda e: CNAVMessage(e, "L2C")), 1),)), GNSSComponent(cl))
    elif signal == "GPS_L5":
        step = 10 * _CHIP
        r = math.sqrt(0.5)
        comps = (
            GNSSComponent(r * gps_l5_code(prn, "I").astype(np.complex128), (_bipolar(_bits(_NH10)),), ((nav(lambda e: CNAVMessage(e, "L5")), 10),)),
            GNSSComponent(-1j * r * gps_l5_code(prn, "Q"), (_bipolar(_bits(_NH20)),)),  # Q5 lags I5 by 90 deg
        )
    elif signal == "GAL_E1":
        step = 12 * _CHIP
        a, b = math.sqrt(10 / 22), math.sqrt(1 / 22)
        eb = galileo_e1_code(prn, "B")[:, None] * (a * _BOC11 + b * _BOC61)
        ec = -galileo_e1_code(prn, "C")[:, None] * (a * _BOC11 - b * _BOC61)
        comps = (
            GNSSComponent(eb.ravel().astype(np.complex128), data=((nav(lambda e: INAVMessage(e, "E1B")), 1),)),
            GNSSComponent(ec.ravel().astype(np.complex128), (_bipolar(_bits(_E1C_CS25)),)),
        )
    elif signal in {"GAL_E5A", "GAL_E5B"}:
        step = 10 * _CHIP
        r, x = math.sqrt(0.5), signal[-1].lower()
        msg, per = (nav(FNAVMessage), 20) if x == "a" else (nav(lambda e: INAVMessage(e, "E5B")), 4)
        comps = (
            GNSSComponent(r * galileo_e5_code(prn, x + "I").astype(np.complex128), (galileo_e5_secondary(prn, x + "I"),), ((msg, per),)),
            GNSSComponent(1j * r * galileo_e5_code(prn, x + "Q"), (galileo_e5_secondary(prn, x + "Q"),)),
        )
    elif signal == "GAL_E5":
        if message is not None:
            raise ValueError("GAL_E5 carries two messages; pass ephemeris instead of message")
        step = 120 * _CHIP
        rnd_b = PseudoRandomSymbols(seed, f"{signal}b/{int(prn)}")
        comps = _e5_altboc_components(prn, *((rnd, rnd_b) if ephemeris is None else (FNAVMessage(ephemeris), INAVMessage(ephemeris, "E5B"))))
    elif signal == "BDS_B1I":
        if not 6 <= int(prn) <= 58:  # noqa: PLR2004
            raise ValueError("B1I is implemented for the D1 message of MEO/IGSO satellites, PRN 6..58")
        step, t = 2 * _CHIP, t - 14
        comps = (GNSSComponent(beidou_b1i_code(prn).astype(np.complex128), (_bipolar(_bits(_NH20)),), ((nav(D1Message), 20),)),)
    elif signal == "BDS_B2A":
        step, t = 10 * _CHIP, t - 14
        r = math.sqrt(0.5)
        comps = (
            GNSSComponent(r * beidou_b2a_code(prn, "D").astype(np.complex128), (_bipolar(_bits(_B2AD_SECONDARY)),), ((nav(lambda _: rnd), 5),)),
            GNSSComponent(1j * r * beidou_b2a_code(prn, "P"), (beidou_b2a_pilot_secondary(prn),)),
        )
    elif signal == "GLO_L1OF":
        step, t = 511_000, t + glonass_minus_gps_s(t)
        comps = (GNSSComponent(glonass_st_code().astype(np.complex128), data=((nav(GNAVMessage), 10),)),)
    elif signal == "SBAS_L1":
        comps = (GNSSComponent(sbas_l1_code(prn).astype(np.complex128), data=((nav(SBASL1Message), 2),)),)
    else:  # SBAS_L5
        step = 10 * _CHIP
        comps = (GNSSComponent(gps_l5_code(prn, "I").astype(np.complex128), (_bipolar(_bits("01")),), ((nav(SBASL5Message), 2),)),)
    return GNSSSignalSource(comps, step, float(sample_rate_hz), t, carrier, f"{signal}/{int(prn)}")


def broadcast_clock_model(ephemeris: Any, gps_seconds: int, *, signal: str | None = None) -> ClockModel:
    """Transmit clock whose error equals the broadcast correction, for use as the renderer's ``tx_clock``.

    ``dt_sv = af0 + af1 (t - toc) + af2 (t - toc)^2 + F e sqrt(A) sin E - T`` (IS-GPS-200N 20.3.3.3.3) is expanded to
    second order about scene time 0; the neglected third-order relativistic term stays below 3 ps for 10 minutes.
    ``ephemeris`` is an ``LNAVEphemeris`` (whose ``T_GD`` is always applied) or a ``torchsig.world.orbits`` ephemeris, for
    which ``signal`` selects the entry of ``group_delay_s`` to subtract (``None``: no group delay).
    """
    h = 60.0
    if hasattr(ephemeris, "clock"):
        x = ephemeris.clock(np.array([-h, 0.0, h]) + (gps_seconds - ephemeris.toe_gps_s))[0]
        m, z, p = x - (0.0 if signal is None else ephemeris.group_delay_s[signal])
    else:
        m, z, p = (compute_sv_ecef_and_clock(ephemeris, gps_seconds + d)[1] for d in (-h, 0.0, h))
    return ClockModel(offset_s=float(z), ffo=float(p - m) / (2 * h), drift_per_s=float(p - 2 * z + m) / h**2)


def _primary_replica(signal: str, prn: int) -> tuple[np.ndarray, int]:
    """Complex table and step rate of the component a receiver acquires (data-free sign, no secondary code)."""
    src = gnss_signal_source(signal, prn, sample_rate_hz=GNSS_SIGNALS[signal].min_rate_hz, gps_seconds=0)
    return src.components[0].table, src.step_rate_hz


def _averaged_replicas(table: np.ndarray, steps_per_sample: float, start: np.ndarray, n: int) -> np.ndarray:
    """Means of the periodic replica over ``n`` consecutive sample intervals, the first of row ``m`` from sample position ``start[m]``."""
    turns, steps = np.divmod((start[:, None] + np.arange(n + 1)) * steps_per_sample, table.size)
    total = np.concatenate([[0.0], np.cumsum(table)])
    return np.diff(turns * total[-1] + np.interp(steps, np.arange(total.size), total)) / steps_per_sample


def acquire_gnss(iq: np.ndarray, sample_rate_hz: float, signal: str, prn: int, *, doppler_grid_hz: np.ndarray, noncoherent: int = 1) -> dict[str, float]:
    """FFT code/Doppler search on received IQ centred on the signal's carrier.

    Coherent time is one primary code period. Each correlation takes one zero-padded period of code against two periods of
    signal, so at the right delay no data or secondary-code sign change falls inside it; ``noncoherent`` sums need
    ``noncoherent + 1`` periods of IQ. Returns ``delay_s`` (arrival time of a code epoch, modulo the code period, relative to
    sample 0; the mean over the IQ used, during which it drifts by ``-doppler / carrier``), ``doppler_hz`` and ``peak_to_mean``
    power ratio.
    """
    table, step = _primary_replica(signal, prn)
    fs = float(sample_rate_hz)
    period = fs * table.size / step  # samples per code period, rarely an integer
    n = round(period)
    x = np.asarray(iq, dtype=np.complex128)
    begin = np.arange(noncoherent) * period
    first = np.rint(begin).astype(np.int64)
    pick = first[:, None] + np.arange(2 * n)
    if x.size <= pick[-1, -1]:
        raise ValueError(f"need at least {pick[-1, -1] + 1} samples, got {x.size}")
    x = x[pick]
    # A period starts between two samples, so each replica is shifted by the rounding of its first sample. Replica intervals
    # start, rather than are centred, on the samples: at whole numbers of samples per chip they then end on the chip edges and
    # the correlation peak is a true triangle. This puts the peak half a sample late, which the returned delay takes off.
    ref = np.conj(np.fft.fft(_averaged_replicas(table, step / fs, first - begin, n), 2 * n, axis=1))
    best = (-1.0, 0.0, 0.0, 1.0)
    for fd in np.asarray(doppler_grid_hz, dtype=np.float64):
        w = x * np.exp((-2j * np.pi * fd / fs) * np.arange(2 * n))
        power = np.sum(np.abs(np.fft.ifft(np.fft.fft(w, axis=1) * ref, axis=1)) ** 2, axis=0)
        k = int(np.argmax(power[:n]))
        if power[k] > best[0]:
            early, peak, late = np.sqrt(power[[k - 1, k, k + 1]])
            shift = 0.5 * (late - early) / (peak - min(early, late))  # exact for a triangle; a rounded tip (other rates) costs below 0.1 sample
            best = (float(power[k]), k + float(shift) - 0.5, float(fd), float(np.mean(power[:n])))
    return {"delay_s": best[1] % period / fs, "doppler_hz": best[2], "peak_to_mean": best[0] / best[3]}


_PULL_IN_PERIODS = 40


@njit(cache=True, nogil=True)
def _integral(total: np.ndarray, u: float) -> complex:
    """Integral of the periodic replica from step 0 to position ``u``; ``total`` holds its running sum with a leading zero."""
    size = total.size - 1
    turns = np.floor(u / size)
    v = u - turns * size
    j = min(int(v), size - 1)
    return turns * total[size] + total[j] + (v - j) * (total[j + 1] - total[j])


@njit(cache=True, nogil=True)
def _track(
    x: np.ndarray, fs: float, table: np.ndarray, step_rate: float, carrier: float, tau: float, fd: float, spacing: float, slope: float, bn_pll: float, bn_dll: float, n_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correlate period by period. ``slope`` converts ``(E - L) / (E + L)`` into a timing error in table steps.

    Replicas are averaged over each sample interval like the sources; point samples would be blind to delays below one sample
    when the rate is a small multiple of the chip rate.
    """
    size = table.size
    total = np.zeros(size + 1, dtype=np.complex128)
    total[1:] = np.cumsum(np.conj(table))
    period = size / step_rate
    prompt = np.zeros(n_out, dtype=np.complex128)
    delay = np.zeros(n_out)
    freq = np.zeros(n_out)
    w = bn_pll / 0.53
    k1, k2 = 1.414 * w, w * w
    phase = 0.0  # carrier phase in cycles at the start of the current epoch
    f = fd
    epoch = tau
    for m in range(n_out):
        rate = 1.0 + f / carrier
        length = period / rate
        i0, i1 = int(np.ceil(epoch * fs)), int(np.ceil((epoch + length) * fs))
        if i1 > x.size:
            return prompt[:m], delay[:m], freq[:m]
        e = p = q = 0.0 + 0.0j
        width = rate * step_rate / fs  # table steps per sample
        edge = ((i0 - 0.5) / fs - epoch) * rate * step_rate
        e0, p0, q0 = _integral(total, edge + spacing), _integral(total, edge), _integral(total, edge - spacing)
        for i in range(i0, i1):
            s = x[i] * np.exp(-2j * np.pi * (phase + f * (i / fs - epoch)))
            edge += width
            e1, p1, q1 = _integral(total, edge + spacing), _integral(total, edge), _integral(total, edge - spacing)
            e += s * (e1 - e0)
            p += s * (p1 - p0)
            q += s * (q1 - q0)
            e0, p0, q0 = e1, p1, q1
        prompt[m] = p / ((i1 - i0) * width)
        delay[m] = epoch
        freq[m] = f
        phase += f * length
        err = np.arctan(p.imag / p.real) / (2.0 * np.pi) if p.real != 0.0 else 0.0
        if m < _PULL_IN_PERIODS:  # frequency-locked start on the phase step between periods, blind to sign flips
            turn = p * np.conj(prompt[m - 1]) if m else 0.0j
            if turn.real != 0.0:
                f += np.arctan(turn.imag / turn.real) / (np.pi * length * (m + 1))  # gain 2 / (m + 1) forgets the start as 1 / m^2
            if m == _PULL_IN_PERIODS - 1:
                phase += err
        else:
            phase += k1 * length * err
            f += k2 * length * err
        phase -= np.floor(phase)
        ae, aq = abs(e), abs(q)
        code_err = (ae - aq) / (ae + aq) * slope if ae + aq > 0.0 else 0.0  # table steps, early arrival positive
        epoch += length - 4.0 * bn_dll * length * code_err / step_rate
    return prompt, delay, freq


def track_gnss(
    iq: np.ndarray, sample_rate_hz: float, signal: str, prn: int, *, delay_s: float, doppler_hz: float, glonass_channel: int = 0, pll_bandwidth_hz: float = 18.0, dll_bandwidth_hz: float = 1.0
) -> dict[str, np.ndarray]:
    """Carrier-aided DLL + Costas PLL on the first component of ``signal`` (one update per primary code period).

    ``delay_s``/``doppler_hz`` come from :func:`acquire_gnss`; the Doppler must be right to a quarter of the code repetition
    rate (250 Hz for 1 ms codes, 12.5 Hz for L2C) because the first 40 periods only lock the frequency. Returns per-period ``prompt`` (complex), ``delay_s`` (arrival time of each code epoch in
    receiver time from sample 0) and ``doppler_hz``. Symbol signs carry the usual Costas 180-degree ambiguity.
    """
    table, step = _primary_replica(signal, prn)
    half_chip = 0.5 * step / GNSS_SIGNALS[signal].chip_rate_hz
    # Early and late replicas: half a chip off the peak of a BPSK triangle (one AltBOC side band is one too), or 1/12 chip off
    # the BOC(1,1) peak, whose sides fall three times as fast: 1 - k|x| gives (E - L) / (E + L) = k * error / (1 - k * spacing).
    spacing, slope = (1.0, 3.0) if signal in {"GPS_L1C", "GAL_E1"} else (half_chip, half_chip)
    x = np.ascontiguousarray(iq)
    n_out = int((x.size / float(sample_rate_hz) - delay_s) * step / table.size) + 1
    carrier = gnss_carrier_hz(signal, glonass_channel=glonass_channel)
    prompt, delay, freq = _track(x, float(sample_rate_hz), table, float(step), carrier, float(delay_s), float(doppler_hz), spacing, slope, float(pll_bandwidth_hz), float(dll_bandwidth_hz), n_out)
    return {"prompt": prompt, "delay_s": delay, "doppler_hz": freq}
