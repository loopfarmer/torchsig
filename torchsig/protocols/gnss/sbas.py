"""SBAS broadcast messages (WAAS, EGNOS, MSAS, GAGAN, ...) for L1 and the dual-frequency L5 service.

L1 message contents follow ICAO Annex 10 volume I, appendix B section 3.5 (identical to RTCA DO-229 appendix A); L5 follows
the DFMC SBAS amendment (appendix B sections 3.5.9 to 3.5.13). Both send 250 bit/s with rate-1/2, K = 7 FEC that runs on
across messages: one 250-bit message per second, aligned to SBAS network time (taken equal to GPS time here).

Generated on L1: types 1 (PRN mask), 2-5 (fast corrections), 7 (degradation), 9 (GEO navigation), 18 and 26 (ionospheric
grid), 25 (long-term corrections, velocity code 0) and 63 (null). On L5: types 31 (mask), 39 and 40 (GEO Keplerian
ephemeris) and 63. Integrity content is a plain consistent placeholder: this is a signal simulator, not an SBAS master
station. Types 6, 10, 12, 17, 24, 27, 28 and L5 types 32, 34-37, 42, 47 are not generated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.protocols.gnss.nav_messages import NavFrame, _abs_epoch, _bits, _crc_frames, _Field, _FramedMessage, _int_bits, _pack, _table, _to_int, _unpack, crc24q
from torchsig.protocols.satellite.ccsds import conv_encode
from torchsig.world.contracts import C_LIGHT_MPS

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["SBASCorrections", "SBASL1Message", "SBASL5Message", "decode_sbas_l1", "decode_sbas_l5", "igp_location"]

_DAY = 86_400
_L1_PREAMBLES = tuple(_bits(f"{v:08b}") for v in (0x53, 0x9A, 0xC6))
_L5_PREAMBLES = tuple(_bits(b) for b in ("0101", "1100", "0110", "1001", "0011", "1010"))
_MT9 = _table(
    "_iodn:8 t0_s:13:x16 ura:4 x:30:x0.08s y:30:x0.08s z:25:x0.4s vx:17:x0.000625s vy:17:x0.000625s vz:18:x0.004s"
    " ax:10:x0.0000125s ay:10:x0.0000125s az:10:x0.0000625s clock_bias_s:12:-31s clock_drift:8:-40s"
)
_LONG = _table("mask_number:6 iode:8 dx:9:x0.125s dy:9:x0.125s dz:9:x0.125s daf0_s:10:-31s")
_PRC = _Field("prc_m", 12, 0.125, "s")
_DELAY = _Field("delay_m", 9, 0.125)
_MT39 = _table(
    "slot_delta:6 iodg:2 provider:5 cuc_rad:19:x{cu}s cus_rad:19:x{cu}s idot_rad_s:22:x{idot}s omega_rad:34:-33pa omega0_rad:34:-33pa m0_rad:34:-33pa"
    " clock_m:25:x0.02s clock_mps:16:x0.00004s".format(cu=repr(math.pi * 2.0**-19 * 1e-4), idot=repr(7 * math.pi / 6 * 2.0**-21 * 1e-6))
)
_MT40 = _table("iodg:2 i0_rad:33:-33p ecc:30:-30 a_m:31:x0.02 te_s:13:x16 scale:3 _e:96 dfrei:4 drcorr:3 _spare:1")
_A_MIN_M = 6_370_000.0
_DFREI, _URA, _GIVEI = 5, 5, 5
_NOT_MONITORED = 14


def igp_location(band: int, number: int) -> tuple[int, int]:
    """Latitude and longitude (deg) of ionospheric grid point ``number`` (1..201) of band 0-8 (DO-229 table A-14).

    Bands are 40 deg wide with columns every 5 deg. Columns at odd multiples of 5 deg hold 55S..55N in 5 deg steps, the
    others add 65 and 75 deg; four columns also hold 85N and four 85S. The polar bands 9 and 10 are not implemented.
    """
    if not 0 <= band <= 8 or number < 1:  # noqa: PLR2004
        raise ValueError("band must be 0..8 and number 1 or more")
    for column in range(8):
        lon = -180 + 40 * band + 5 * column
        lats = _column_latitudes(lon)
        if number <= len(lats):
            return lats[number - 1], lon
        number -= len(lats)
    raise ValueError("band has no such grid point")


def _column_latitudes(lon: int) -> list[int]:
    core = list(range(-55, 60, 5))
    if lon % 10:
        return core
    south = [-85] if lon in {-140, -50, 40, 130} else []
    north = [85] if lon in {-180, -90, 0, 90} else []
    return [*south, -75, -65, *core, 65, 75, *north]


def _grid_number(lat: int, lon: int) -> tuple[int, int]:
    band, column = divmod((lon + 180) // 5, 8)
    lats = _column_latitudes(lon)
    if lon % 5 or not -180 <= lon < 180 or lat not in lats:  # noqa: PLR2004
        raise ValueError(f"({lat}, {lon}) is not an ionospheric grid point of bands 0-8")
    return band, sum(len(_column_latitudes(lon - 5 * k)) for k in range(1, column + 1)) + lats.index(lat) + 1


@dataclass(frozen=True)
class SBASCorrections:
    """Differential data to broadcast.

    ``fast_m`` maps PRN mask slot (GPS PRN 1-37, GLONASS slot + 37, SBAS PRN 120-138) to a pseudorange correction in
    metres; ``long_term`` maps slot to ``(iode, dx_m, dy_m, dz_m, daf0_s)``; ``iono_m`` maps grid point ``(lat, lon)`` in
    degrees to vertical L1 delay in metres (below 63.875 m).
    """

    fast_m: Mapping[int, float] = field(default_factory=dict)
    long_term: Mapping[int, tuple[int, float, float, float, float]] = field(default_factory=dict)
    iono_m: Mapping[tuple[int, int], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate mask slots and grid points."""
        slots = set(self.fast_m)
        if not slots <= set(range(1, 211)) or len(slots) > 51:  # noqa: PLR2004
            raise ValueError("fast corrections need at most 51 mask slots within 1..210")
        if not set(self.long_term) <= slots:
            raise ValueError("a long-term correction needs a fast correction (mask entry) for the same slot")
        for lat, lon in self.iono_m:
            _grid_number(lat, lon)


@dataclass(frozen=True)
class _SBASMessage(_FramedMessage):
    """Common 1 s framing: preamble, body, CRC-24Q and FEC running on from the previous message."""

    FRAME_S, FRAME_SYMBOLS = 1, 500

    def message_bits(self, index: int) -> np.ndarray:
        """250 message bits broadcast at GPS second ``index``."""
        raise NotImplementedError

    def _encode(self, index: int) -> np.ndarray:
        state = _to_int(self.message_bits(index - 1)[-6:][::-1])
        return conv_encode(self.message_bits(index), invert_g2=False, state=state)


@dataclass(frozen=True)
class SBASL1Message(_SBASMessage):
    """L1 message stream. ``ephemeris`` is an ``SbasEphemeris``-like geostationary state (type 9).

    Every third second carries fast corrections; the other types rotate in the remaining slots, which keeps all intervals
    below the DO-229 maxima for up to some tens of grid blocks.
    """

    corrections: SBASCorrections = field(default_factory=SBASCorrections)

    @cached_property
    def _slots(self) -> list[int]:
        return sorted(self.corrections.fast_m)

    @cached_property
    def _bands(self) -> dict[int, dict[int, float]]:
        out: dict[int, dict[int, float]] = {}
        for (lat, lon), delay in self.corrections.iono_m.items():
            band, number = _grid_number(lat, lon)
            out.setdefault(band, {})[number] = delay
        return {b: dict(sorted(v.items())) for b, v in sorted(out.items())}

    @cached_property
    def _slow_bodies(self) -> list[tuple[int, np.ndarray]]:
        eph = self.ephemeris
        toe = _abs_epoch(eph, "toe") % _DAY
        if toe % 16:
            raise ValueError("toe_gps_s must be a multiple of 16 s in message type 9")
        nav = {"t0_s": toe, "ura": _URA, "clock_bias_s": eph.clock_bias_s, "clock_drift": eph.clock_drift}
        for i, c in enumerate("xyz"):
            nav.update({c: eph.position_m[i], f"v{c}": eph.velocity_mps[i], f"a{c}": eph.acceleration_mps2[i]})
        mask = np.isin(np.arange(1, 211), self._slots).astype(np.uint8)
        zero2 = np.zeros(2, dtype=np.uint8)
        out = [(1, np.concatenate([mask, zero2])), (9, _pack(_MT9, nav)), (7, np.zeros(212, dtype=np.uint8)), (63, np.zeros(212, dtype=np.uint8))]
        long_term = sorted(self.corrections.long_term.items())
        for i in range(0, len(long_term), 4):
            halves = []
            for j in (i, i + 2):
                part = [np.zeros(1, dtype=np.uint8)]  # velocity code 0
                for slot, (iode, dx, dy, dz, daf0) in long_term[j : j + 2]:
                    part.append(_pack(_LONG, {"mask_number": self._slots.index(slot) + 1, "iode": iode, "dx": dx, "dy": dy, "dz": dz, "daf0_s": daf0}))
                used = np.concatenate(part)
                halves.append(np.concatenate([used, np.zeros(106 - used.size, dtype=np.uint8)]))
            out.append((25, np.concatenate(halves)))
        for band, points in self._bands.items():
            grid = np.isin(np.arange(1, 202), list(points)).astype(np.uint8)
            out.append((18, np.concatenate([_int_bits(len(self._bands), 4), _int_bits(band, 4), zero2, grid, zero2[:1]])))
            delays = list(points.values())
            for block in range(math.ceil(len(delays) / 15)):
                body = [_int_bits(band, 4), _int_bits(block, 4)]
                body += [np.concatenate([_DELAY.encode(d), _int_bits(_GIVEI, 4)]) for d in delays[15 * block : 15 * block + 15]]
                used = np.concatenate(body)
                out.append((26, np.concatenate([used, np.zeros(212 - used.size, dtype=np.uint8)])))
        return out

    def _fast_body(self, block: int) -> np.ndarray:
        slots = self._slots[13 * block : 13 * block + 13]
        prc = [_PRC.encode(self.corrections.fast_m[s]) for s in slots] + [np.zeros(12, dtype=np.uint8)] * (13 - len(slots))
        udrei = [_int_bits(_URA if i < len(slots) else _NOT_MONITORED, 4) for i in range(13)]
        return np.concatenate([np.zeros(4, dtype=np.uint8), *prc, *udrei])

    def message_bits(self, index: int) -> np.ndarray:
        """250 message bits broadcast at GPS second ``index``."""
        turn, phase = divmod(index, 3)
        if phase == 0 and self._slots:
            block = turn % math.ceil(len(self._slots) / 13)
            kind, body = 2 + block, self._fast_body(block)
        else:
            slow = self._slow_bodies
            kind, body = slow[(index - turn - 1 if self._slots else index) % len(slow)]
        bits = np.concatenate([_L1_PREAMBLES[index % 3], _int_bits(kind, 6), body])
        return np.concatenate([bits, crc24q(bits)])


@dataclass(frozen=True)
class SBASL5Message(_SBASMessage):
    """DFMC L5 message stream. ``ephemeris`` is a ``KeplerEphemeris``-like geostationary orbit for types 39/40.

    ``mask_slots`` are augmented satellite slots (GPS PRN; GLONASS + 37; Galileo + 74; BeiDou + 158). Harmonic terms the
    format does not carry (``crc``, ``crs``, ``cic``, ``cis``, ``delta_n``, ``omega_dot``) and ``af2`` must be zero.
    """

    mask_slots: tuple[int, ...] = ()
    provider_id: int = 14

    def __post_init__(self) -> None:
        """Validate the mask and the orbit terms that types 39/40 cannot express."""
        if not set(self.mask_slots) <= set(range(1, 215)) or len(set(self.mask_slots)) > 92:  # noqa: PLR2004
            raise ValueError("mask_slots must be at most 92 numbers within 1..214")
        eph = self.ephemeris
        bad = [n for n in ("crc_m", "crs_m", "cic_rad", "cis_rad", "delta_n_rad_s", "omega_dot_rad_s", "af2_ss2") if getattr(eph, n, 0.0)]
        if bad:
            raise ValueError(f"L5 ephemeris messages cannot carry {bad}")
        if _abs_epoch(eph, "toe") != _abs_epoch(eph, "toc") or _abs_epoch(eph, "toe") % 16:
            raise ValueError("toe and toc must coincide on a multiple of 16 s")

    @cached_property
    def _bodies(self) -> list[tuple[int, np.ndarray]]:
        eph = self.ephemeris
        v: dict[str, Any] = {k: getattr(eph, k) for k in ("cuc_rad", "cus_rad", "idot_rad_s", "omega_rad", "omega0_rad", "m0_rad", "i0_rad", "ecc")}
        v.update(slot_delta=int(eph.prn) - 119, iodg=int(getattr(eph, "iod", 0)) & 3, provider=self.provider_id, clock_m=eph.af0_s * C_LIGHT_MPS, clock_mps=eph.af1_ss * C_LIGHT_MPS)
        v.update(a_m=eph.sqrt_a_m05**2 - _A_MIN_M, te_s=_abs_epoch(eph, "toe") % _DAY, scale=0, dfrei=_DFREI, drcorr=7)
        mask = np.isin(np.arange(1, 215), self.mask_slots).astype(np.uint8)
        return [(31, np.concatenate([mask, np.zeros(2, dtype=np.uint8)])), (39, _pack(_MT39, v)), (40, _pack(_MT40, v)), (63, np.zeros(216, dtype=np.uint8))]

    def message_bits(self, index: int) -> np.ndarray:
        """250 message bits broadcast at GPS second ``index``."""
        kind, body = self._bodies[index % 4]
        bits = np.concatenate([_L5_PREAMBLES[index % 6], _int_bits(kind, 6), body])
        return np.concatenate([bits, crc24q(bits)])


def _l1_fields(kind: int, d: np.ndarray) -> dict[str, Any]:  # noqa: PLR0911 - one return per message type
    if kind == 1:
        return {"slots": (np.flatnonzero(d[:210]) + 1).tolist(), "iodp": _to_int(d[210:])}
    if kind in {2, 3, 4, 5}:
        return {
            "iodf": _to_int(d[:2]), "iodp": _to_int(d[2:4]),
            "prc_m": [_PRC.decode(d[4 + 12 * i : 16 + 12 * i]) for i in range(13)], "udrei": [_to_int(d[160 + 4 * i : 164 + 4 * i]) for i in range(13)],
        }  # fmt: skip
    if kind == 9:  # noqa: PLR2004
        return _unpack(_MT9, d)
    if kind == 18:  # noqa: PLR2004
        return {"band": _to_int(d[4:8]), "iodi": _to_int(d[8:10]), "points": (np.flatnonzero(d[10:211]) + 1).tolist()}
    if kind == 25 and not (d[0] or d[106]):  # noqa: PLR2004 - velocity code 0 only
        rows = [_unpack(_LONG, d[at : at + 51]) for at in (1, 52, 107, 158)]
        return {"corrections": [r for r in rows if r["mask_number"]]}
    if kind == 26:  # noqa: PLR2004
        at = [8 + 13 * i for i in range(15)]
        return {"band": _to_int(d[:4]), "block": _to_int(d[4:8]), "delay_m": [_DELAY.decode(d[a : a + 9]) for a in at], "givei": [_to_int(d[a + 9 : a + 13]) for a in at]}
    return {}


def decode_sbas_l1(soft: np.ndarray) -> list[NavFrame]:
    """L1 messages in soft (positive = logic 0) 500 symbol/s data of either polarity; the first frame may be lost."""
    out = []
    for start, frame in _crc_frames(soft, _L1_PREAMBLES, 250):
        kind = _to_int(frame[8:14])
        out.append(NavFrame(start, f"SBAS-{kind}", _l1_fields(kind, frame[14:226])))
    return out


def decode_sbas_l5(soft: np.ndarray) -> list[NavFrame]:
    """L5 messages in soft 500 symbol/s data (bi-binary code removed) of either polarity."""
    out = []
    for start, frame in _crc_frames(soft, _L5_PREAMBLES, 250):
        kind = _to_int(frame[4:10])
        d = frame[10:226]
        f: dict[str, Any] = {}
        if kind == 31:  # noqa: PLR2004
            f = {"slots": (np.flatnonzero(d[:214]) + 1).tolist()}
        elif kind == 39:  # noqa: PLR2004
            f = _unpack(_MT39, d)
            f["prn"] = f.pop("slot_delta") + 119
        elif kind == 40:  # noqa: PLR2004
            f = _unpack(_MT40, d)
            f["a_m"] += _A_MIN_M
        out.append(NavFrame(start, f"SBAS5-{kind}", f))
    return out
