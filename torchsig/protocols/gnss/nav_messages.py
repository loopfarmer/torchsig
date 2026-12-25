"""Genuine GNSS navigation messages built from any broadcast-style ephemeris, and decoders for them.

Each encoder is a symbol stream indexed by absolute satellite system time (seconds since 1980-01-06 in the system's own
scale), so symbol 0 needs no storage and week, time-of-week and frame position are always right. Symbols are +1 for
logic 0 and -1 for logic 1.

==============  =======================================  =================================================
class           signal                                   source
==============  =======================================  =================================================
LNAVMessage     GPS L1 C/A, 50 bit/s                     IS-GPS-200N section 20.3 (subframe 4/5: dummy)
CNAVMessage     GPS L2C 25 bit/s, L5 50 bit/s            IS-GPS-200N section 30.3, IS-GPS-705J section 20.3
FNAVMessage     Galileo E5a-I, 25 bit/s                  OS SIS ICD 2.0 section 4.2
INAVMessage     Galileo E1-B and E5b-I, 125 bit/s        OS SIS ICD 2.0 section 4.3
D1Message       BeiDou B1I (MEO/IGSO), 50 bit/s          BDS-SIS-ICD-B1I-3.0 section 5.2 (almanac: filler)
GNAVMessage     GLONASS L1OF, 50 bit/s                   ICD L1, L2 edition 5.1 section 4 (almanac: filler)
==============  =======================================  =================================================

Ephemeris input is duck-typed. Keplerian messages accept the repository's ``LNAVEphemeris`` or any object with the
``KeplerEphemeris`` attributes (``toe_gps_s``, ``toc_gps_s``, ``sqrt_a_m05``, ...); GLONASS needs ``GlonassEphemeris``
attributes. A value that does not fit its field, or an epoch that is not a multiple of the field's scale, raises
``ValueError`` instead of being clipped. Decoders return plain field dictionaries; :func:`merge_ephemeris` combines them
into keyword arguments for ``KeplerEphemeris``.

Not generated: almanacs, Galileo I/NAV words 7-10 and 16-20 (reduced CED, FEC2, ICT; sent as spare word 0), search-and-
rescue return links, GPS CNAV types other than 10, 11, 30 and 33. Ionosphere and inter-system terms are broadcast as zero.
Leap-second fields describe the latest leap second before the message time; a coming one is never announced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.protocols.gnss.gps_l1ca import _pack_lnav_subframe, encode_lnav_word_30
from torchsig.protocols.satellite.ccsds import conv_encode, viterbi_decode
from torchsig.world.epoch import SimEpoch, gps_minus_utc_s

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

__all__ = [
    "CNAVMessage",
    "D1Message",
    "FNAVMessage",
    "GNAVMessage",
    "INAVMessage",
    "LNAVMessage",
    "NavFrame",
    "crc24q",
    "decode_cnav",
    "decode_d1",
    "decode_fnav",
    "decode_gnav",
    "decode_inav",
    "decode_lnav",
    "glonass_minus_gps_s",
    "merge_ephemeris",
]

_WEEK = 604_800
_DAY = 86_400
_PI = 3.1415926535898  # IS-GPS-200 and Galileo OS SIS ICD value for semicircle conversion
_GAL_WEEK0, _BDS_WEEK0 = 1024, 1356
_A_REF_M, _OMEGA_DOT_REF = 26_559_710.0, -2.6e-9 * _PI
_GAMMA_E5A = (1575.42 / 1176.45) ** 2
_GAMMA_E5B = (1575.42 / 1207.14) ** 2


# --------------------------------------------------------------------------- bit tools
def _bits(text: str) -> np.ndarray:
    return np.array([int(c) for c in text], dtype=np.uint8)


def _int_bits(value: int, width: int) -> np.ndarray:
    return np.array([value >> (width - 1 - i) & 1 for i in range(width)], dtype=np.uint8)


def _to_int(bits: np.ndarray) -> int:
    v = 0
    for b in bits:
        v = v << 1 | int(b)
    return v


@dataclass(frozen=True)
class _Field:
    """One message field: ``kind`` is u(nsigned), s(igned two's complement), a(ngle, wraps) or m(sign-magnitude)."""

    name: str
    width: int
    lsb: float = 1.0
    kind: str = "u"

    def encode(self, value: float) -> np.ndarray:
        q = round(value if self.lsb == 1.0 else value / self.lsb)
        n = self.width
        if self.kind == "a":  # full-circle angles are defined modulo one turn
            return _int_bits(q % (1 << n), n)
        lo, hi = (0, (1 << n) - 1) if self.kind == "u" else (-(1 << (n - 1)) + (self.kind == "m"), (1 << (n - 1)) - 1)
        if not lo <= q <= hi:
            raise ValueError(f"{self.name}={value!r} does not fit a {n}-bit field with scale {self.lsb!r}")
        if self.kind == "m":
            return _int_bits((1 << (n - 1) if q < 0 else 0) | abs(q), n)
        return _int_bits(q % (1 << n), n)

    def decode(self, bits: np.ndarray) -> float | int:
        q = _to_int(bits)
        top = 1 << (self.width - 1)
        if self.kind in {"s", "a"} and q & top:
            q -= 2 * top
        elif self.kind == "m" and q & top:
            q = -(q - top)
        return q if self.lsb == 1.0 else q * self.lsb


_Table = tuple[_Field, ...]


def _table(spec: str) -> _Table:
    """Parse ``name:width[:exponent][kind]`` items. Exponent ``-31`` means 2^-31, ``x16`` means 16; ``p`` multiplies by pi."""
    out = []
    for item in spec.split():
        name, width, *rest = item.split(":")
        scale, kind = 1.0, "u"
        if rest:
            text = rest[0]
            if text[-1] in "usam":
                kind, text = text[-1], text[:-1]
            pi = text.endswith("p")
            text = text.rstrip("p")
            if text:
                scale = float(text[1:]) if text[0] == "x" else 2.0 ** int(text)
            if pi:
                scale *= _PI
        out.append(_Field(name, int(width), scale, kind))
    return tuple(out)


def _pack(table: _Table, values: Mapping[str, float]) -> np.ndarray:
    """Concatenate fields; names starting with ``_`` are reserved and default to zero."""
    return np.concatenate([f.encode(values.get(f.name, 0) if f.name[0] == "_" else values[f.name]) for f in table])


def _unpack(table: _Table, bits: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    at = 0
    for f in table:
        if f.name[0] != "_":
            out[f.name] = f.decode(bits[at : at + f.width])
        at += f.width
    return out


def _crc24q_table() -> np.ndarray:
    t = np.arange(256, dtype=np.int64) << 16
    for _ in range(8):
        t = ((t << 1) ^ np.where(t & 0x800000, 0x1864CFB, 0)) & 0xFFFFFF
    return t


_CRC24Q = _crc24q_table()


def crc24q(bits: np.ndarray) -> np.ndarray:
    """24 parity bits of CRC-24Q (IS-GPS-200N section 30.3.5, generator 0x1864CFB, zero preset) over ``bits``."""
    b = np.asarray(bits, dtype=np.uint8)
    crc = 0
    for byte in np.packbits(np.concatenate([np.zeros(-b.size % 8, dtype=np.uint8), b])):  # leading zeros change nothing
        crc = ((crc << 8) & 0xFFFFFF) ^ int(_CRC24Q[(crc >> 16) ^ int(byte)])
    return _int_bits(crc, 24)


# --------------------------------------------------------------------------- ephemeris view
_KEPLER = (
    "sqrt_a_m05", "ecc", "i0_rad", "omega0_rad", "omega_rad", "m0_rad", "delta_n_rad_s", "omega_dot_rad_s", "idot_rad_s",
    "cuc_rad", "cus_rad", "crc_m", "crs_m", "cic_rad", "cis_rad", "af0_s", "af1_ss", "af2_ss2",
)  # fmt: skip


def _abs_epoch(eph: Any, name: str) -> int:
    """Reference epoch as absolute GPS seconds (``LNAVEphemeris`` stores a time of week plus the week of ``toe``)."""
    if hasattr(eph, "toe_gps_s"):
        value = getattr(eph, f"{name}_gps_s")
    else:
        value = eph.week_number * _WEEK + eph.toe_s
        if name == "toc":
            value += (eph.toc_s - eph.toe_s + _WEEK // 2) % _WEEK - _WEEK // 2
    if int(value) != value:
        raise ValueError(f"{name} must be a whole second")
    return int(value)


def _kepler_values(eph: Any, time_offset_s: int, scale_s: int) -> dict[str, float]:
    """Field values of a Keplerian message; ``toe_s``/``toc_s`` are times of week in the target system's scale."""
    out: dict[str, float] = {k: float(getattr(eph, k)) for k in _KEPLER}
    out["a_dot_m_s"] = float(getattr(eph, "a_dot_m_s", 0.0))
    out["delta_n_dot_rad_s2"] = float(getattr(eph, "delta_n_dot_rad_s2", 0.0))
    out["prn"] = int(eph.prn)
    out["iod"] = int(eph.iod if hasattr(eph, "iod") else eph.iode)
    for name in ("toe", "toc"):
        tow = (_abs_epoch(eph, name) + time_offset_s) % _WEEK
        if tow % scale_s:
            raise ValueError(f"{name} must be a multiple of {scale_s} s in this message, got time of week {tow}")
        out[f"{name}_s"] = tow
    return out


def _group_delay(eph: Any, signal: str, default: float = 0.0) -> float:
    """Seconds to subtract from the broadcast clock for a user of ``signal`` alone."""
    table = getattr(eph, "group_delay_s", None)
    if table is None:
        return float(eph.tgd_s)
    return float(table.get(signal, default))


def _leap_fields(gps_s: int) -> dict[str, int]:
    """Leap-second fields: GPS-UTC, and the GPS week and day (1 = Sunday) at whose end it took this value."""
    utc = SimEpoch(gps_s).to_utc()
    leap = gps_minus_utc_s(utc)
    first = datetime(utc.year, 7 if utc.month > 6 else 1, 1, tzinfo=utc.tzinfo)  # noqa: PLR2004 - leap seconds end June or December
    while gps_minus_utc_s(first - timedelta(days=1)) == leap:
        first = datetime(first.year - (first.month == 1), 8 - first.month, 1, tzinfo=utc.tzinfo)
    week, day = divmod((first.date() - date(1980, 1, 6)).days - 1, 7)
    return {"dt_ls": leap, "dt_lsf": leap, "lsf_week": week, "dn": day + 1}


def glonass_minus_gps_s(gps_s: int) -> int:
    """GLONASS time (UTC(SU) + 3 h, so it follows leap seconds) minus GPS time at absolute GPS second ``gps_s``."""
    return 10_800 - gps_minus_utc_s(SimEpoch(gps_s).to_utc())


# --------------------------------------------------------------------------- streaming base
_FRAME_CACHE = 32  # frames kept per message, oldest dropped first; a block of samples needs one or two


@dataclass(frozen=True)
class _FramedMessage:
    """Symbol stream made of fixed-length frames; subclasses define ``FRAME_S``, ``FRAME_SYMBOLS`` and ``_encode``."""

    ephemeris: Any
    _cache: dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)

    FRAME_S = 0
    FRAME_SYMBOLS = 0
    TIME_OFFSET_S = 0  # system time minus GPS time

    def _encode(self, index: int) -> np.ndarray:
        raise NotImplementedError

    def frame(self, index: int) -> np.ndarray:
        """0/1 symbols of the frame that starts at system time ``index * FRAME_S``."""
        if index not in self._cache:
            t = index * self.FRAME_S - self.TIME_OFFSET_S
            if abs(t - _abs_epoch(self.ephemeris, "toe")) > _WEEK // 2:
                raise ValueError("message time is more than half a week from the ephemeris epoch, which its time-of-week field cannot express")
            encoded = self._encode(index)
            if len(self._cache) >= _FRAME_CACHE:
                del self._cache[next(iter(self._cache))]
            self._cache[index] = encoded
        return self._cache[index]

    def symbols(self, first: int, count: int) -> np.ndarray:
        """+/-1 ``int8`` symbols ``first .. first+count-1``; symbol 0 starts at system time 0."""
        lo, hi = first // self.FRAME_SYMBOLS, (first + max(count, 1) - 1) // self.FRAME_SYMBOLS
        joined = np.concatenate([self.frame(i) for i in range(lo, hi + 1)])
        return 1 - 2 * joined[first - lo * self.FRAME_SYMBOLS :][:count].astype(np.int8)


@dataclass(frozen=True)
class NavFrame:
    """One decoded message frame: index of its first symbol in the decoder input, frame type and scaled fields."""

    start: int
    kind: str
    fields: dict[str, Any]


def merge_ephemeris(frames: Iterable[NavFrame], *, system: str, prn: int, near_gps_s: float) -> dict[str, Any]:
    """Combine frames of one satellite into ``KeplerEphemeris`` keyword arguments.

    Times of week are resolved to the week closest to ``near_gps_s``. Raises ``ValueError`` while a field is missing or
    if the frames carry different issues of data.
    """
    merged: dict[str, float] = {}
    for f in frames:
        for k, v in f.fields.items():
            if k == "iod" and merged.get("iod", v) != v:
                raise ValueError("frames mix different issues of data")
            merged[k] = v
    missing = [k for k in (*_KEPLER, "toe_s", "toc_s") if k not in merged]
    if missing:
        raise ValueError(f"incomplete ephemeris, missing {missing}")
    offset = 14 if system == "C" else 0
    out: dict[str, Any] = {k: merged[k] for k in (*_KEPLER, "a_dot_m_s", "delta_n_dot_rad_s2") if k in merged}
    for name in ("toe", "toc"):
        tow = merged[f"{name}_s"] + offset
        out[f"{name}_gps_s"] = int(tow + _WEEK * round((near_gps_s - tow) / _WEEK))
    delays = {k[3:]: v for k, v in merged.items() if k.startswith("gd_")}
    return {"system": system, "prn": int(prn), "iod": int(merged.get("iod", 0)), "group_delay_s": delays, **out}


def _find_frames(bits: np.ndarray, preamble: np.ndarray, length: int) -> Iterable[tuple[int, int]]:
    """Candidate frame starts ``(index, inverted)`` whose first bits equal the preamble or its complement."""
    b = np.asarray(bits, dtype=np.uint8)
    if b.size < length:
        return
    windows = np.lib.stride_tricks.sliding_window_view(b, preamble.size)[: b.size - length + 1]
    errors = np.count_nonzero(windows != preamble, axis=1)
    for i in np.flatnonzero((errors == 0) | (errors == preamble.size)):
        yield int(i), int(errors[i] != 0)


# --------------------------------------------------------------------------- GPS LNAV
_LNAV_HEAD = "_tlm:24 tow_count:17 _flags:2 subframe:3 _t:2 "
_LNAV_TABLES = {
    1: _table(
        _LNAV_HEAD + "week_field:10 l2_code:2 ura:4 health:6 iodc_msb:2 l2p_reserved:88 gd_L1CA:8:-31s iod:8 toc_s:16:x16 af2_ss2:8:-55s af1_ss:16:-43s af0_s:22:-31s _t2:2"
    ),
    2: _table(
        _LNAV_HEAD + "iod:8 crs_m:16:-5s delta_n_rad_s:16:-43ps m0_rad:32:-31pa cuc_rad:16:-29s ecc:32:-33 cus_rad:16:-29s sqrt_a_m05:32:-19 toe_s:16:x16 _r:6 _t2:2"
    ),
    3: _table(
        _LNAV_HEAD + "cic_rad:16:-29s omega0_rad:32:-31pa cis_rad:16:-29s i0_rad:32:-31pa crc_m:16:-5s omega_rad:32:-31pa omega_dot_rad_s:24:-43ps iod:8 idot_rad_s:14:-43ps _t2:2"
    ),
}


_LNAV_FILLER = int("01" * 44, 2)  # L2 P data flag 0, reserved bits alternating


class LNAVMessage(_FramedMessage):
    """GPS L1 C/A LNAV. Subframes 1-3 carry the ephemeris; 4 and 5 are dummy almanac pages."""

    FRAME_S, FRAME_SYMBOLS = 6, 300

    def _encode(self, index: int) -> np.ndarray:
        week, count = divmod(index, _WEEK // 6)
        sf, tow_next = count % 5 + 1, (count + 1) % (_WEEK // 6)
        if sf not in _LNAV_TABLES:  # dummy page: satellite 0 and alternating bits (IS-GPS-200N section 20.3.3.5.1.2)
            return _pack_lnav_subframe(sf, tow_next, [0x40AAAA, *[0xAAAAAA] * 6], 0x2AAAAA)
        v = _kepler_values(self.ephemeris, 0, 16)
        v.update(tow_count=tow_next, subframe=sf, week_field=week % 1024, l2_code=1, ura=0, health=0, iodc_msb=v["iod"] >> 8 & 3, l2p_reserved=_LNAV_FILLER, gd_L1CA=_group_delay(self.ephemeris, "L1CA"), iod=v["iod"] & 0xFF)
        words = _pack(_LNAV_TABLES[sf], v).reshape(10, 24)
        return _pack_lnav_subframe(sf, tow_next, [_to_int(w) for w in words[2:9]], _to_int(words[9, :22]))


def decode_lnav(bits: np.ndarray) -> list[NavFrame]:
    """Parity-checked LNAV subframes in a 0/1 bit stream of either polarity (50 bit/s, one entry per bit)."""
    out: list[NavFrame] = []
    b = np.asarray(bits, dtype=np.uint8)
    for start, inverted in _find_frames(b, _bits("10001011"), 300):
        words = (b[start : start + 300] ^ inverted).reshape(10, 30)
        source, d29, d30 = [], 0, 0
        for w in words:
            data = w[:24] ^ d30
            if not np.array_equal(encode_lnav_word_30(_to_int(data), d29_prev=d29, d30_prev=d30), w):
                break
            source.append(data)
            d29, d30 = int(w[28]), int(w[29])
        else:
            joined = np.concatenate(source)
            sf = _to_int(joined[43:46])
            table = _LNAV_TABLES.get(sf, _table(_LNAV_HEAD))
            out.append(NavFrame(start, f"LNAV-{sf}", _unpack(table, joined)))
    return out


# --------------------------------------------------------------------------- GPS CNAV
_CNAV_HEAD = "preamble:8 prn:6 type:6 tow_count:17 _alert:1 "
_CNAV_CLOCK = "top:11:x300 _ura:11 toc_s:11:x300 af0_s:26:-35s af1_ss:20:-48s af2_ss2:10:-60s "
_CNAV_TABLES = {
    10: _table(
        _CNAV_HEAD + "week_field:13 health:3 top:11:x300 _uraed:5:0s toe_s:11:x300 delta_a_m:26:-9s a_dot_m_s:25:-21s delta_n_rad_s:17:-44ps"
        " delta_n_dot_rad_s2:23:-57ps m0_rad:33:-32pa ecc:33:-34 omega_rad:33:-32pa _isf:1 _phasing:1 _r:3"
    ),
    11: _table(
        _CNAV_HEAD + "toe_s:11:x300 omega0_rad:33:-32pa i0_rad:33:-32pa delta_omega_dot:17:-44ps idot_rad_s:15:-44ps cis_rad:16:-30s cic_rad:16:-30s"
        " crs_m:24:-8s crc_m:24:-8s cus_rad:21:-30s cuc_rad:21:-30s _r:7"
    ),
    30: _table(_CNAV_HEAD + _CNAV_CLOCK + "tgd_s:13:-35s isc_L1CA:13:-35s isc_L2C:13:-35s isc_L5I:13:-35s isc_L5Q:13:-35s _iono:64 _wnop:8 _r:12"),
    33: _table(_CNAV_HEAD + _CNAV_CLOCK + "_a0:16 _a1:13 _a2:7 dt_ls:8:0s tot:16:x16 wn_ot:13 wn_lsf:13 dn:4 dt_lsf:8:0s _r:51"),
}
_CNAV_SEQUENCE = (10, 11, 30, 33)


@dataclass(frozen=True)
class CNAVMessage(_FramedMessage):
    """GPS CNAV types 10, 11, 30, 33 in rotation on ``"L2C"`` (12 s per message) or ``"L5"`` (6 s), rate-1/2 FEC.

    The clock terms are those of the ephemeris object. Inter-signal corrections are ``ISC = T_GD - group delay`` with
    ``T_GD`` taken as the L1 C/A group delay; a signal without its own delay gets the L1 C/A one.
    """

    signal: str = "L2C"
    FRAME_SYMBOLS = 600

    def __post_init__(self) -> None:
        """Validate the carrier signal, which sets the message duration."""
        if self.signal not in {"L2C", "L5"}:
            raise ValueError("signal must be 'L2C' or 'L5'")
        object.__setattr__(self, "FRAME_S", 12 if self.signal == "L2C" else 6)

    def message_bits(self, index: int) -> np.ndarray:
        """300 message bits (before FEC) of the message starting at GPS time ``index * FRAME_S``."""
        kind = _CNAV_SEQUENCE[index % 4]
        t = index * self.FRAME_S
        v = _kepler_values(self.ephemeris, 0, 300)
        tgd = _group_delay(self.ephemeris, "L1CA")
        leap = _leap_fields(t)
        v.update(
            leap,
            preamble=0x8B, type=kind, tow_count=(t + self.FRAME_S) % _WEEK // 6, week_field=t // _WEEK % 8192, health=0, top=v["toe_s"], tgd_s=tgd, isc_L1CA=0.0,
            delta_a_m=v["sqrt_a_m05"] ** 2 - _A_REF_M, delta_omega_dot=v["omega_dot_rad_s"] - _OMEGA_DOT_REF, **{f"isc_{s}": tgd - _group_delay(self.ephemeris, s, tgd) for s in ("L2C", "L5I", "L5Q")},
            tot=v["toe_s"] // 16 * 16, wn_ot=t // _WEEK % 8192, wn_lsf=leap["lsf_week"] % 8192,
        )  # fmt: skip
        body = _pack(_CNAV_TABLES[kind], v)
        return np.concatenate([body, crc24q(body)])

    def _encode(self, index: int) -> np.ndarray:
        state = _to_int(self.message_bits(index - 1)[-6:][::-1])  # the encoder runs on across messages
        return conv_encode(self.message_bits(index), invert_g2=False, state=state)


def _best_fec_bits(soft: np.ndarray) -> tuple[int, np.ndarray]:
    """Symbol pairing (0 or 1) whose Viterbi output re-encodes to the received signs best, and that output."""
    s = np.asarray(soft, dtype=np.float64)
    scored = []
    for offset in (0, 1):
        x = s[offset : offset + (s.size - offset) // 2 * 2]
        bits = viterbi_decode(x, invert_g2=False)
        # Skip the first bits, whose encoder memory is unknown.
        score = float(np.sum((x * (1.0 - 2.0 * conv_encode(bits, invert_g2=False)))[12:]))
        scored.append((score, offset, bits))
    return max(scored, key=lambda r: r[0])[1:]


def _crc_frames(soft: np.ndarray, preambles: tuple[np.ndarray, ...], length: int) -> list[tuple[int, np.ndarray]]:
    """Frames of ``length`` bits passing CRC-24Q in a continuous rate-1/2 stream: ``(first symbol, bits)``."""
    offset, bits = _best_fec_bits(soft)
    hits = []
    for pre in preambles:
        for start, inverted in _find_frames(bits, pre, length):
            frame = bits[start : start + length] ^ inverted
            if np.array_equal(crc24q(frame[:-24]), frame[-24:]):
                hits.append((start, frame))
    if not hits:
        return []
    # A cyclic code also accepts frames shifted by a bit or two when the edge bits are zero: keep the common alignment.
    phase = np.bincount([start % length for start, _ in hits]).argmax()
    return [(offset + 2 * start, frame) for start, frame in sorted(hits, key=lambda h: h[0]) if start % length == phase]


def decode_cnav(soft: np.ndarray) -> list[NavFrame]:
    """CNAV messages in soft (positive = logic 0) L2C or L5 I5 data symbols of either polarity."""
    out = []
    for start, frame in _crc_frames(soft, (_bits("10001011"),), 300):
        kind = _to_int(frame[14:20])
        out.append(NavFrame(start, f"CNAV-{kind}", _cnav_fields(kind, frame)))
    return out


def _cnav_fields(kind: int, frame: np.ndarray) -> dict[str, float]:
    f = _unpack(_CNAV_TABLES.get(kind, _table(_CNAV_HEAD)), frame)
    if kind == 10:  # noqa: PLR2004
        f["sqrt_a_m05"] = math.sqrt(_A_REF_M + f.pop("delta_a_m"))
    if kind == 11:  # noqa: PLR2004
        f["omega_dot_rad_s"] = _OMEGA_DOT_REF + f.pop("delta_omega_dot")
    if "tgd_s" in f:
        tgd = f.pop("tgd_s")
        f.update({f"gd_{s}": tgd - f.pop(f"isc_{s}") for s in ("L1CA", "L2C", "L5I", "L5Q")})
    return f


# --------------------------------------------------------------------------- Galileo
_CEH = "delta_n_rad_s:16:-43ps cuc_rad:16:-29s cus_rad:16:-29s crc_m:16:-5s crs_m:16:-5s "
_CLOCK_GAL = "toc_s:14:x60 af0_s:31:-34s af1_ss:21:-46s af2_ss2:6:-59s "
_IONO_GAL = "_ai0:11 _ai1:11 _ai2:14 _regions:5 "
_UTC_GAL = "_a0:32 _a1:24 dt_ls:8:0s tot:8:x3600 wn_ot:8 wn_lsf:8 dn:3 dt_lsf:8:0s "
_GST = "week_field:12 tow:20 "
_FNAV_TABLES = {
    1: _table("type:6 prn:6 iod:10 " + _CLOCK_GAL + "sisa:8 " + _IONO_GAL + "bgd_a:10:-32s _hs:2 " + _GST + "_dvs:1 _r:26"),
    2: _table("type:6 iod:10 m0_rad:32:-31pa omega_dot_rad_s:24:-43ps ecc:32:-33 sqrt_a_m05:32:-19 omega0_rad:32:-31pa idot_rad_s:14:-43ps " + _GST),
    3: _table("type:6 iod:10 i0_rad:32:-31pa omega_rad:32:-31pa " + _CEH + "toe_s:14:x60 " + _GST + "_r:8"),
    4: _table("type:6 iod:10 cic_rad:16:-29s cis_rad:16:-29s " + _UTC_GAL + "_t0g:8 _a0g:16 _a1g:12 _wn0g:6 tow:20 _r:5"),
    63: _table("type:6 _r:208"),
}
_INAV_TABLES = {
    0: _table("type:6 time_flag:2 _r:88 " + _GST),
    1: _table("type:6 iod:10 toe_s:14:x60 m0_rad:32:-31pa ecc:32:-33 sqrt_a_m05:32:-19 _r:2"),
    2: _table("type:6 iod:10 omega0_rad:32:-31pa i0_rad:32:-31pa omega_rad:32:-31pa idot_rad_s:14:-43ps _r:2"),
    3: _table("type:6 iod:10 omega_dot_rad_s:24:-43ps " + _CEH + "sisa:8"),
    4: _table("type:6 iod:10 prn:6 cic_rad:16:-29s cis_rad:16:-29s " + _CLOCK_GAL + "_r:2"),
    5: _table("type:6 " + _IONO_GAL + "bgd_a:10:-32s bgd_b:10:-32s _hs:4 _dvs:2 " + _GST + "_r:23"),
    6: _table("type:6 " + _UTC_GAL + "tow:20 _r:3"),
}
_SISA_INDEX = 107  # 3.12 m, a typical healthy value (OS SIS ICD table 77 step 0.04 m above index 100)


def _galileo_values(eph: Any, t: int) -> dict[str, float]:
    v = _kepler_values(eph, 0, 60)
    has_delay = getattr(eph, "group_delay_s", {})
    e1 = _group_delay(eph, "E1")
    bgd = {k: has_delay[k] / g for k, g in (("E5A", _GAMMA_E5A), ("E5B", _GAMMA_E5B)) if k in has_delay}
    if bgd and "E1" in has_delay and min(abs(e1 - b) for b in bgd.values()) > 2.0**-32:
        raise ValueError("group_delay_s of E1 must be that of E5A or E5B times (f_E5 / f_E1)^2, the only relation the message can carry")
    leap = _leap_fields(t)
    v.update(
        leap,
        week_field=(t // _WEEK - _GAL_WEEK0) % 4096, tow=t % _WEEK, sisa=_SISA_INDEX, time_flag=2, tot=v["toe_s"] // 3600 * 3600,
        wn_ot=(t // _WEEK - _GAL_WEEK0) % 256, wn_lsf=(leap["lsf_week"] - _GAL_WEEK0) % 256,
        bgd_a=bgd.get("E5A", e1), bgd_b=bgd.get("E5B", e1),
    )  # fmt: skip
    v["iod"] = int(v["iod"]) & 0x3FF
    return v


def _galileo_fec(bits: np.ndarray, columns: int) -> np.ndarray:
    """Block FEC (second branch inverted) and the write-by-column, read-by-row interleaver with eight rows."""
    return conv_encode(bits, invert_g2=True).reshape(columns, 8).T.ravel()


def _galileo_unfec(soft: np.ndarray, columns: int) -> np.ndarray:
    return viterbi_decode(np.asarray(soft).reshape(8, columns).T.ravel(), invert_g2=True, start_state=0, end_state=0)


_FNAV_SYNC, _INAV_SYNC = _bits("101101110000"), _bits("0101100000")


class FNAVMessage(_FramedMessage):
    """Galileo F/NAV: 10 s pages 1, 2, 3, 4 and a dummy page (type 63) in place of the almanac pages 5/6."""

    FRAME_S, FRAME_SYMBOLS = 10, 500

    def _encode(self, index: int) -> np.ndarray:
        kind = (1, 2, 3, 4, 63)[index % (_WEEK // 10) % 5]
        body = _pack(_FNAV_TABLES[kind], {**_galileo_values(self.ephemeris, index * 10), "type": kind})
        return np.concatenate([_FNAV_SYNC, _galileo_fec(np.concatenate([body, crc24q(body), np.zeros(6, dtype=np.uint8)]), 61)])


def _galileo_delays(f: dict[str, float]) -> dict[str, float]:
    a, b = f.pop("bgd_a", None), f.pop("bgd_b", None)
    if b is not None:  # I/NAV clock refers to the (E1, E5b) pair
        f.update(gd_E1=b, gd_E5B=b * _GAMMA_E5B)
    elif a is not None:
        f.update(gd_E1=a, gd_E5A=a * _GAMMA_E5A)
    return f


def decode_fnav(soft: np.ndarray) -> list[NavFrame]:
    """F/NAV pages in soft E5a-I data symbols (secondary code removed) of either polarity."""
    s = np.asarray(soft, dtype=np.float64)
    out = []
    for start, inverted in _find_frames((s < 0).astype(np.uint8), _FNAV_SYNC, 500):
        bits = _galileo_unfec(s[start + 12 : start + 500] * (1 - 2 * inverted), 61)
        if np.array_equal(crc24q(bits[:214]), bits[214:238]):
            kind = _to_int(bits[:6])
            out.append(NavFrame(start, f"FNAV-{kind}", _galileo_delays(_unpack(_FNAV_TABLES.get(kind, _table("type:6")), bits))))
    return out


_INAV_E1B = (2, 4, 6, 0, 0, 0, 0, 0, 0, 0, 1, 3, 5, 0, 0)  # word per 2 s page from the E1-B sub-frame start, T0 = 1 (mod 30)
_INAV_E5B = (1, 3, 5, 0, 0, 0, 0, 0, 0, 0, 2, 4, 6, 0, 0)  # E5b-I sub-frame start, T0 = 0 (mod 30)
_SSP = tuple(_bits(f"{v:08b}") for v in (0b00101111, 0b00000100, 0b00101011))  # SSP3, SSP1, SSP2


@dataclass(frozen=True)
class INAVMessage(_FramedMessage):
    """Galileo I/NAV on ``"E1B"`` or ``"E5B"``: words 1-6 at their nominal place, every other word slot spare (type 0).

    Frames here are 1 s page parts. On E1-B a page's even part starts at an odd GST second, on E5b-I at an even one.
    """

    signal: str = "E1B"
    FRAME_S, FRAME_SYMBOLS = 1, 250

    def __post_init__(self) -> None:
        """Validate the carrier signal."""
        if self.signal not in {"E1B", "E5B"}:
            raise ValueError("signal must be 'E1B' or 'E5B'")

    def _encode(self, index: int) -> np.ndarray:
        first = int(self.signal == "E1B")
        odd_part = (index - first) % 2
        page_start = index - odd_part
        kind = (_INAV_E1B if first else _INAV_E5B)[(page_start - first) % 30 // 2]
        word = _pack(_INAV_TABLES[kind], {**_galileo_values(self.ephemeris, page_start), "type": kind})
        even = np.concatenate([[0, 0], word[:112]]).astype(np.uint8)
        tail = np.zeros(6, dtype=np.uint8)
        if odd_part:
            odd = np.concatenate([[1, 0], word[112:], np.zeros(64, dtype=np.uint8)]).astype(np.uint8)
            last = _SSP[index // 2 % 3] if first else np.zeros(8, dtype=np.uint8)
            bits = np.concatenate([odd, crc24q(np.concatenate([even, odd])), last, tail])
        else:
            bits = np.concatenate([even, tail])
        return np.concatenate([_INAV_SYNC, _galileo_fec(bits, 30)])


def decode_inav(soft: np.ndarray) -> list[NavFrame]:
    """I/NAV words in soft E1-B or E5b-I data symbols of either polarity; ``start`` points at the even page part."""
    s = np.asarray(soft, dtype=np.float64)
    out = []
    for start, inverted in _find_frames((s < 0).astype(np.uint8), _INAV_SYNC, 500):
        x = s[start : start + 500] * (1 - 2 * inverted)
        if not np.array_equal(x[250:260] < 0, _INAV_SYNC):
            continue
        even, odd = _galileo_unfec(x[10:250], 30), _galileo_unfec(x[260:500], 30)
        if (even[0], odd[0]) == (0, 1) and np.array_equal(crc24q(np.concatenate([even[:114], odd[:82]])), odd[82:106]):
            word = np.concatenate([even[2:114], odd[2:18]])
            kind = _to_int(word[:6])
            out.append(NavFrame(start, f"INAV-{kind}", _galileo_delays(_unpack(_INAV_TABLES.get(kind, _table("type:6")), word))))
    return out


# --------------------------------------------------------------------------- BeiDou D1
_D1_HEAD = "preamble:11 _rev:4 subframe:3 sow:20 "
_D1_TABLES = {
    1: _table(
        _D1_HEAD + "_sath1:1 iodc:5 ura:4 week_field:13 toc_s:17:x8 gd_B1I:10:x1e-10s tgd2:10:x1e-10s _iono:64 af2_ss2:11:-66s af0_s:24:-33s af1_ss:22:-50s iod:5"
    ),
    2: _table(_D1_HEAD + "delta_n_rad_s:16:-43ps cuc_rad:18:-31s m0_rad:32:-31pa ecc:32:-33 cus_rad:18:-31s crc_m:18:-6s crs_m:18:-6s sqrt_a_m05:32:-19 toe_msb:2"),
    3: _table(
        _D1_HEAD + "toe_lsb:15 i0_rad:32:-31pa cic_rad:18:-31s omega_dot_rad_s:24:-43ps cis_rad:18:-31s idot_rad_s:14:-43ps omega0_rad:32:-31pa omega_rad:32:-31pa _r:1"
    ),
}


def _bch15(info: np.ndarray) -> np.ndarray:
    """BCH(15, 11, 1), generator ``x^4 + x + 1``: ``(..., 11)`` information bits to ``(..., 15)``."""
    word = np.concatenate([info, np.zeros((*info.shape[:-1], 4), dtype=np.uint8)], axis=-1).astype(np.uint8)
    rem = word.copy()
    for i in range(11):
        rem[..., i : i + 5] ^= rem[..., i : i + 1] * _bits("10011")
    word[..., 11:] = rem[..., 11:]
    return word


def _d1_protect(info: np.ndarray) -> np.ndarray:
    """224 information bits to a 300-bit subframe: word 1 half protected, words 2-10 as two interleaved codewords."""
    pairs = _bch15(info[26:].reshape(9, 2, 11))
    return np.concatenate([info[:15], _bch15(info[15:26]), pairs.transpose(0, 2, 1).ravel()])


class D1Message(_FramedMessage):
    """BeiDou D1 for MEO/IGSO satellites. Subframes 4 and 5 carry valid headers with zero almanac fields."""

    FRAME_S, FRAME_SYMBOLS, TIME_OFFSET_S = 6, 300, -14

    def _encode(self, index: int) -> np.ndarray:
        sow = index * 6 % _WEEK
        sf = sow // 6 % 5 + 1
        head = {"preamble": 0x712, "subframe": sf, "sow": sow}
        if sf not in _D1_TABLES:
            page = sow // 30 % 24 + 1
            return _d1_protect(_pack(_table(_D1_HEAD + "_r1:1 page:7 _r:178"), {**head, "page": page}))
        v = _kepler_values(self.ephemeris, -14, 8)
        toe = int(v["toe_s"]) // 8
        v.update(head, iod=int(v["iod"]) & 31, iodc=int(v["iod"]) & 31, ura=0, week_field=(index * 6 // _WEEK - _BDS_WEEK0) % 8192, tgd2=0.0, toe_msb=toe >> 15, toe_lsb=toe & 0x7FFF)
        v["gd_B1I"] = _group_delay(self.ephemeris, "B1I")
        return _d1_protect(_pack(_D1_TABLES[sf], v))


def decode_d1(bits: np.ndarray) -> list[NavFrame]:
    """D1 subframes with error-free BCH words in a 0/1 bit stream of either polarity (secondary code removed)."""
    out: list[NavFrame] = []
    toe: dict[str, float] = {}
    b = np.asarray(bits, dtype=np.uint8)
    for start, inverted in _find_frames(b, _bits("11100010010"), 300):
        sub = b[start : start + 300] ^ inverted
        info = np.concatenate([sub[:26], sub[30:].reshape(9, 15, 2).transpose(0, 2, 1)[:, :, :11].ravel()])
        if not np.array_equal(_d1_protect(info), sub):
            continue
        sf = _to_int(info[15:18])
        f = _unpack(_D1_TABLES.get(sf, _table(_D1_HEAD)), info)
        toe.update({k: f.pop(k) for k in ("toe_msb", "toe_lsb") if k in f})
        if len(toe) == 2 and sf in {2, 3}:  # noqa: PLR2004
            f["toe_s"] = 8 * (int(toe["toe_msb"]) << 15 | int(toe["toe_lsb"]))
        out.append(NavFrame(start, f"D1-{sf}", f))
    return out


# --------------------------------------------------------------------------- GLONASS GNAV
_GLO_MARK = _bits("111110001101110101000010010110")
_GLO_HEAD = "_idle:1 string:4 "
_GLO_TABLES = {
    1: _table(_GLO_HEAD + "_s:2 p1:2 tk_hour:5 tk_min:6 tk_half:1 vx:24:-20m ax:5:-30m x:27:-11m"),
    2: _table(_GLO_HEAD + "health:3 p2:1 tb:7 _s:5 vy:24:-20m ay:5:-30m y:27:-11m"),
    3: _table(_GLO_HEAD + "p3:1 gamma:11:-40m _s:1 p:2 ln:1 vz:24:-20m az:5:-30m z:27:-11m"),
    4: _table(_GLO_HEAD + "tau_n:22:-30m dtau_n:5:-30m age:5 _s:14 p4:1 ft:4 _s2:3 nt:11 slot:5 sat_type:2"),
    5: _table(_GLO_HEAD + "na:11 _tau_c:32 _s:1 n4:5 _tau_gps:22 ln:1"),
}


def _hamming_masks() -> np.ndarray:
    """Check matrix of the (85, 77) code of ICD table 4.13 over the 77 information bits, first transmitted bit first.

    Information bits 9..85 carry the successive non-power-of-two column labels 3, 5, 6, 7, 9, ... of a Hamming code; checks 1-7
    cover the bits whose label has that binary digit, check 8 is overall parity.
    """
    labels = np.array([n for n in range(3, 86) if n & (n - 1)])[:77]
    rows = [(labels >> i & 1) for i in range(7)] + [np.ones(77, dtype=np.int64)]
    return np.stack(rows)[:, ::-1]


_GLO_CHECK = _hamming_masks()


def _glonass_parity(info: np.ndarray) -> np.ndarray:
    """Eight check bits, transmitted order (bit 8 first), for the 77 information bits (bit 85 first)."""
    c = _GLO_CHECK @ info % 2
    c[7] = (c[7] + c[:7].sum()) % 2
    return c[::-1].astype(np.uint8)


@dataclass(frozen=True)
class GNAVMessage(_FramedMessage):
    """GLONASS L1OF/L2OF strings: relative code, 100 Hz meander and 0.3 s time mark, 200 symbols of 10 ms per string.

    Strings 1-5 are genuine immediate data and time parameters; almanac strings 6-15 are zero filler with valid checks.
    Meander phase follows open receiver implementations (relative bit 1 = symbols 1, 0 with the time mark sent true).
    """

    FRAME_S, FRAME_SYMBOLS = 2, 200

    def __post_init__(self) -> None:
        """Fix the leap-second dependent offset of GLONASS time at the ephemeris epoch."""
        object.__setattr__(self, "TIME_OFFSET_S", glonass_minus_gps_s(_abs_epoch(self.ephemeris, "toe")))

    def string_bits(self, index: int) -> np.ndarray:
        """85 bits (bit 85 first) of the string starting at GLONASS time ``2 * index``."""
        eph = self.ephemeris
        t = index * 2
        tod = t % _DAY
        number = tod // 2 % 15 + 1
        day = date(1980, 1, 6) + timedelta(days=t // _DAY)
        four_year = (day.year - 1996) // 4
        day_count = (day - date(1996 + 4 * four_year, 1, 1)).days + 1
        if number not in _GLO_TABLES:
            info = _pack(_table(_GLO_HEAD + "_r:72"), {"string": number})
            return np.concatenate([info, _glonass_parity(info)])
        tb = (int(eph.toe_gps_s) + self.TIME_OFFSET_S) % _DAY
        if tb % 900 or not tb:
            raise ValueError("GLONASS t_b must be a non-zero multiple of 15 min of the Moscow day")
        frame_start = tod // 30 * 30
        pos, vel, acc = eph.position_m, eph.velocity_mps, eph.acceleration_mps2
        v = {
            "string": number, "p1": 1, "tk_hour": frame_start // 3600, "tk_min": frame_start % 3600 // 60, "tk_half": frame_start % 60 // 30, "health": 0, "p2": tb // 900 & 1, "tb": tb // 900,
            "p3": 1, "gamma": eph.gamma, "p": 3, "ln": 0, "tau_n": -eph.clock_bias_s, "dtau_n": 0.0, "age": 0, "p4": 0, "ft": 1, "nt": day_count, "slot": int(eph.prn), "sat_type": 1, "na": day_count, "n4": four_year + 1,
        }  # fmt: skip
        for i, c in enumerate("xyz"):
            v.update({c: pos[i] / 1e3, f"v{c}": vel[i] / 1e3, f"a{c}": acc[i] / 1e3})
        info = _pack(_GLO_TABLES[number], v)
        return np.concatenate([info, _glonass_parity(info)])

    def _encode(self, index: int) -> np.ndarray:
        relative = np.cumsum(self.string_bits(index)) % 2
        return np.concatenate([np.stack([relative, 1 - relative], axis=1).ravel(), _GLO_MARK]).astype(np.uint8)


def decode_gnav(soft: np.ndarray) -> list[NavFrame]:
    """GLONASS strings in soft 10 ms symbols of either polarity.

    Fields use SI units (``x`` m, ``vx`` m/s, ``ax`` m/s^2, ``clock_bias_s`` = -tau_n) and the ICD's own names otherwise.
    """
    s = np.asarray(soft, dtype=np.float64)
    out = []
    for mark, _ in _find_frames((s < 0).astype(np.uint8), _GLO_MARK, _GLO_MARK.size):
        start = mark - 170
        if start < 0:
            continue
        half = (s[start:mark:2] - s[start + 1 : mark : 2]) < 0
        bits = np.concatenate([[False], half[1:] ^ half[:-1]]).astype(np.uint8)
        if not np.array_equal(_glonass_parity(bits[:77]), bits[77:]):
            continue
        number = _to_int(bits[1:5])
        f = _unpack(_GLO_TABLES.get(number, _table(_GLO_HEAD)), bits)
        for k in ("x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az"):
            if k in f:
                f[k] *= 1e3
        if "tau_n" in f:
            f["clock_bias_s"] = -f.pop("tau_n")
        out.append(NavFrame(start, f"GNAV-{number}", f))
    return out
