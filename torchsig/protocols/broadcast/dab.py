"""DAB transmission mode I ensemble and reference receiver (ETSI EN 300 401 V1.4.1).

Implemented: null symbol with optional transmitter identification (TII, 14.8), phase reference symbol (14.3.2), pi/4-DQPSK
with frequency interleaving (14.5-14.7), FIC with CRC-protected FIBs carrying FIG 0/0, 0/1, 0/2, 1/0 and 1/1 (5.2, 6, 8.1),
energy dispersal (10), the punctured rate-1/4 code with all EEP profiles of sets A and B (11), 16-CIF time interleaving (12) and
CIF assembly with PRBS padding (13).

Omitted: transmission modes II-IV, UEP profiles, packet mode, multiplex reconfiguration, and the audio layer. Sub-channels carry
seeded random bytes and are signalled as stream-mode data, so the DAB+ superframe (TS 102 563: Fire code, RS(120,110)) is not
present; the radiated waveform of a DAB+ ensemble has the same structure.

IQ is centred on the ensemble frequency at 2.048 MHz with unit mean power outside the null symbol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations, pairwise
from typing import Any

import numpy as np
from scipy import fft as sp_fft

from torchsig.protocols.broadcast import _coding as cc
from torchsig.sessions.clock import derive_seed

__all__ = ["DAB_SAMPLE_RATE_HZ", "DabConfig", "DabSource", "DabSubchannel", "demodulate_dab", "modulate_dab"]

DAB_SAMPLE_RATE_HZ = 2_048_000.0
_NFFT, _GUARD, _NULL = 2048, 504, 2656
_SYMBOL = _NFFT + _GUARD
_CARRIERS = 1536
_SYMBOLS = 76  # phase reference + 3 FIC + 72 MSC
_FRAME_LEN = _NULL + _SYMBOLS * _SYMBOL
_BITS_PER_SYMBOL = 2 * _CARRIERS
_CIFS = 4
_CIF_BITS = 55_296
_CU_BITS = 64
_FIC_BITS = 2304
_FIBS_PER_FRAME = 12
_FIB_DATA = 30
_POLYS = (0o133, 0o171, 0o145, 0o133)
_TAIL = 6
_INTERLEAVE_DELAY = np.array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15])  # table 37
_MAX_DELAY = 15
_PUNCTURE_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)  # table 29: order in which the eight groups of four gain a further bit
_CIF_COUNT = 5000

# Table 39: (i, n) of each 32-carrier group from k = -768 and from k = 1
_PRS_NEGATIVE = ((0, 1), (1, 2), (2, 0), (3, 1), (0, 3), (1, 2), (2, 2), (3, 3), (0, 2), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (2, 3), (3, 3), (0, 2), (1, 2), (2, 2), (3, 1), (0, 1), (1, 3), (2, 1), (3, 2))
_PRS_POSITIVE = ((0, 3), (3, 1), (2, 1), (1, 1), (0, 2), (3, 2), (2, 1), (1, 0), (0, 2), (3, 2), (2, 3), (1, 3), (0, 0), (3, 2), (2, 1), (1, 3), (0, 3), (3, 3), (2, 3), (1, 0), (0, 3), (3, 0), (2, 1), (1, 1))
_PRS_H = np.array([[int(c) for c in row] for row in ("0200001120002211", "0323013021232330", "0002021322022013", "0121033223212132")])  # table 43, period 16 in j


@dataclass(frozen=True)
class DabSubchannel:
    """Stream-mode sub-channel with equal error protection ``"1-A"`` ... ``"4-A"`` (8n kbit/s) or ``"1-B"`` ... ``"4-B"`` (32n)."""

    subchannel_id: int
    start_cu: int
    bitrate_kbps: int = 88
    protection: str = "3-A"
    label: str = ""

    def __post_init__(self) -> None:
        """Validate the profile."""
        if self.protection not in _EEP_CU:
            raise ValueError(f"protection must be one of {sorted(_EEP_CU)}")
        step = 8 if self.protection.endswith("A") else 32
        if self.bitrate_kbps < step or self.bitrate_kbps % step:
            raise ValueError(f"protection {self.protection} needs a bit rate that is a multiple of {step} kbit/s")
        if not 0 <= self.subchannel_id < 64 or self.start_cu < 0 or self.start_cu + self.size_cu > _CIF_BITS // _CU_BITS:  # noqa: PLR2004
            raise ValueError("sub-channel identifier or capacity-unit range outside the CIF")

    @property
    def size_cu(self) -> int:
        """Capacity units occupied (tables 7 and 8)."""
        unit = 8 if self.protection.endswith("A") else 32
        return _EEP_CU[self.protection] * self.bitrate_kbps // unit

    @property
    def frame_bytes(self) -> int:
        """Bytes of one 24 ms logical frame."""
        return 3 * self.bitrate_kbps


_EEP_CU = {"1-A": 12, "2-A": 8, "3-A": 6, "4-A": 4, "1-B": 27, "2-B": 21, "3-B": 18, "4-B": 15}


def _default_multiplex() -> tuple[DabSubchannel, ...]:
    return tuple(DabSubchannel(i, 66 * i, 88, "3-A", f"SERVICE {i + 1:02d}") for i in range(13))


@dataclass(frozen=True)
class DabConfig:
    """Ensemble description. The default fills 858 of 864 CUs with 13 services; empty CUs repeat the same padding every CIF.

    ``tii`` is the optional ``(main_id 0..69, sub_id 0..23)`` of this transmitter: SFN members share everything else.
    """

    subchannels: tuple[DabSubchannel, ...] = field(default_factory=_default_multiplex)
    ensemble_id: int = 0xF001
    label: str = "TORCHSIG DAB"
    tii: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Validate the multiplex."""
        used = sorted((s.start_cu, s.start_cu + s.size_cu) for s in self.subchannels)
        if any(a[1] > b[0] for a, b in pairwise(used)):
            raise ValueError("sub-channels overlap")
        if len({s.subchannel_id for s in self.subchannels}) != len(self.subchannels):
            raise ValueError("sub-channel identifiers must be unique")
        if self.tii is not None and not (0 <= self.tii[0] < 70 and 0 <= self.tii[1] < 24):  # noqa: PLR2004
            raise ValueError("tii must be (0..69, 0..23)")
        if len(_multiplex_figs(self)) > _FIBS_PER_FRAME - 2:  # one FIB for the ensemble information and at least one for labels
            raise ValueError("multiplex description does not fit in one frame of the FIC")

    @property
    def sample_rate_hz(self) -> float:
        """Reciprocal of the elementary period."""
        return DAB_SAMPLE_RATE_HZ

    @property
    def occupied_bandwidth_hz(self) -> float:
        """Spacing between the outer carriers."""
        return _CARRIERS * DAB_SAMPLE_RATE_HZ / _NFFT


# --- Tables ---------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _prbs() -> np.ndarray:
    return cc.lfsr_sequence((5, 9), (1,) * 9, 9 + _CIF_BITS)[9:]


@lru_cache(maxsize=1)
def _carriers() -> np.ndarray:
    """Carrier numbers ``-768 ... 768`` without 0, in ascending order."""
    return np.concatenate([np.arange(-_CARRIERS // 2, 0), np.arange(1, _CARRIERS // 2 + 1)])


@lru_cache(maxsize=1)
def _phase_reference() -> np.ndarray:
    """``z_{1,k}`` in ascending carrier order."""
    quarter = [(_PRS_H[i, np.arange(32) % 16] + n) for i, n in _PRS_NEGATIVE + _PRS_POSITIVE]
    return np.array([1, 1j, -1, -1j])[np.concatenate(quarter) % 4]


@lru_cache(maxsize=1)
def _frequency_interleaver() -> np.ndarray:
    """Position in ascending carrier order of QPSK symbol ``n`` (14.6.1)."""
    p = np.zeros(_NFFT, dtype=np.int64)
    for i in range(1, _NFFT):
        p[i] = (13 * p[i - 1] + 511) % _NFFT
    k = p[(p >= 256) & (p <= 1792) & (p != 1024)] - 1024  # noqa: PLR2004
    return np.searchsorted(_carriers(), k)


def _tii_carriers(main_id: int, sub_id: int) -> np.ndarray:
    """Boolean mask over ascending carriers of the TII comb (14.8.1); pattern ``p`` is the ``p``-th 4-out-of-8 word of table 48."""
    words = sorted(sum(0x80 >> b for b in chosen) for chosen in combinations(range(8), 4))
    blocks = [b for b in range(8) if words[main_id] & (0x80 >> b)]
    k = np.array([base + 2 * sub_id + 48 * b for base in (-768, -384, 1, 385) for b in blocks])
    return np.isin(_carriers(), np.concatenate([k, k + 1]))


def _puncture_vector(index: int) -> np.ndarray:
    """Puncturing vector ``V_PI`` of table 29 as an ``(8, 4)`` mask."""
    ones = np.ones(8, dtype=np.int64)
    for i in range(index):
        ones[_PUNCTURE_ORDER[i % 8]] += 1
    return np.arange(4)[None, :] < ones[:, None]


@lru_cache(maxsize=64)
def _code_mask(blocks: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Transmitted positions ``(I + 6, 4)`` of the mother code for ``((number of 128-bit blocks, PI), ...)`` plus the tail (11.1.2)."""
    parts = [np.tile(_puncture_vector(pi), (4 * count, 1)) for count, pi in blocks]
    return np.concatenate([*parts, np.tile([True, True, False, False], (_TAIL, 1))])


_FIC_BLOCKS = ((21, 16), (3, 15))


def _eep_blocks(protection: str, bitrate_kbps: int) -> tuple[tuple[int, int], ...]:
    """Protection profiles of tables 34 and 36."""
    if protection.endswith("B"):
        n = bitrate_kbps // 32
        pi1, pi2 = {"4-B": (2, 1), "3-B": (4, 3), "2-B": (6, 5), "1-B": (10, 9)}[protection]
        return (24 * n - 3, pi1), (3, pi2)
    n = bitrate_kbps // 8
    if protection == "2-A":
        return ((5, 13), (1, 12)) if n == 1 else ((2 * n - 3, 14), (4 * n + 3, 13))
    return {"4-A": ((4 * n - 3, 3), (2 * n + 3, 2)), "3-A": ((6 * n - 3, 8), (3, 7)), "1-A": ((6 * n - 3, 24), (3, 23))}[protection]


def _encode(data: np.ndarray, blocks: tuple[tuple[int, int], ...]) -> np.ndarray:
    bits = np.unpackbits(data)
    mother = cc.convolutional_encode(np.concatenate([bits ^ _prbs()[: bits.size], np.zeros(_TAIL, dtype=np.uint8)]), _POLYS)
    return mother[_code_mask(blocks)]


def _decode(soft: np.ndarray, blocks: tuple[tuple[int, int], ...]) -> np.ndarray:
    mask = _code_mask(blocks)
    bits = cc.viterbi_decode(cc.depuncture(soft, mask, len(mask)), _POLYS, start_state=0, end_state=0)[:-_TAIL]
    return np.packbits(bits ^ _prbs()[: bits.size])


# --- Fast information channel ---------------------------------------------------------------------------------------------


def _fig(kind: int, body: bytes) -> bytes:
    return bytes([(kind << 5) | len(body)]) + body


def _label_fig(extension: int, identifier: int, text: str) -> bytes:
    name = text[:16].ljust(16).encode("ascii", errors="replace")
    return _fig(1, bytes([extension]) + identifier.to_bytes(2, "big") + name + (0xFF00).to_bytes(2, "big"))


def _service_id(config: DabConfig, sub: DabSubchannel) -> int:
    return (config.ensemble_id & 0xF000) | (0x200 + sub.subchannel_id)


def _multiplex_figs(config: DabConfig) -> list[bytes]:
    """FIG 0/1 (sub-channel organisation, long form) and FIG 0/2 (one stream-data component per service), one FIG per FIB."""
    organisation, services = [], []
    for s in config.subchannels:
        option = 0 if s.protection.endswith("A") else 1
        word = (s.subchannel_id << 26) | (s.start_cu << 16) | (1 << 15) | (option << 12) | ((int(s.protection[0]) - 1) << 10) | s.size_cu
        organisation.append(word.to_bytes(4, "big"))
        component = (0b01 << 14) | (s.subchannel_id << 2) | 0b10  # TMId 01 stream data, DSCTy 0 unspecified, primary
        services.append(_service_id(config, s).to_bytes(2, "big") + b"\x01" + component.to_bytes(2, "big"))
    figs = [_fig(0, b"\x01" + b"".join(organisation[i : i + 7])) for i in range(0, len(organisation), 7)]
    return figs + [_fig(0, b"\x02" + b"".join(services[i : i + 5])) for i in range(0, len(services), 5)]


def _fibs(config: DabConfig, frame: int) -> np.ndarray:
    """The twelve 32-byte FIBs of one transmission frame."""
    cif = (_CIFS * frame) % _CIF_COUNT
    ensemble = _fig(0, b"\x00" + config.ensemble_id.to_bytes(2, "big") + bytes([cif // 250, cif % 250]))
    labels = [_label_fig(0, config.ensemble_id, config.label)] + [_label_fig(1, _service_id(config, s), s.label) for s in config.subchannels]
    figs = [ensemble, *_multiplex_figs(config)]
    out = np.zeros((_FIBS_PER_FRAME, _FIB_DATA + 2), dtype=np.uint8)
    contents = [b""]
    for fig in figs:
        if len(contents[-1]) + len(fig) > _FIB_DATA:
            contents.append(b"")
        contents[-1] += fig
    contents += [b""] * (_FIBS_PER_FRAME - len(contents))
    free = [i for i in range(len(contents)) if not any(contents[i:])]  # label carousel in the FIBs left empty
    for turn, i in enumerate(free, start=frame * len(free)):
        contents[i] = labels[turn % len(labels)]
    for i, content in enumerate(contents):
        padded = (content + b"\xff").ljust(_FIB_DATA, b"\x00")[:_FIB_DATA]
        out[i, :_FIB_DATA] = np.frombuffer(padded, dtype=np.uint8)
        out[i, _FIB_DATA:] = np.frombuffer(cc.crc16_ccitt(out[i, :_FIB_DATA]).to_bytes(2, "big"), dtype=np.uint8)
    return out


def _parse_fibs(fibs: np.ndarray) -> dict[str, Any]:
    """Recover ensemble identity, CIF count, labels and EEP sub-channels from CRC-checked FIBs."""
    subs: dict[int, dict[str, int | str]] = {}
    labels: dict[int, str] = {}
    info: dict[str, Any] = {"subchannels": subs, "labels": labels}
    for fib in fibs:
        pos, raw = 0, fib[:_FIB_DATA].tobytes()
        while pos < _FIB_DATA and raw[pos] != 0xFF:  # noqa: PLR2004
            kind, length = raw[pos] >> 5, raw[pos] & 31
            body = raw[pos + 1 : pos + 1 + length]
            pos += 1 + length
            if kind == 0 and body[0] & 31 == 0:
                info["ensemble_id"] = int.from_bytes(body[1:3], "big")
                info["cif_count"] = (body[3] & 31) * 250 + body[4]
            elif kind == 0 and body[0] & 31 == 1:
                for i in range(1, len(body), 4):
                    word = int.from_bytes(body[i : i + 4], "big")
                    protection = f"{((word >> 10) & 3) + 1}-{'AB'[(word >> 12) & 1]}"
                    size = word & 0x3FF
                    subs[word >> 26] = {"start_cu": (word >> 16) & 0x3FF, "size_cu": size, "protection": protection, "bitrate_kbps": size * (8 if protection[-1] == "A" else 32) // _EEP_CU[protection]}
            elif kind == 1:
                labels[int.from_bytes(body[1:3], "big")] = body[3:19].decode("ascii").rstrip()
    return info


# --- Transmitter ----------------------------------------------------------------------------------------------------------


class DabSource(cc.FramedSource):
    """Continuous ensemble; one frame is one 96 ms transmission frame (4 CIFs) with fresh sub-channel data."""

    sample_rate_hz = DAB_SAMPLE_RATE_HZ
    frame_len = _FRAME_LEN

    def __init__(self, config: DabConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or DabConfig()
        self.seed = int(seed)
        self._codewords = lru_cache(maxsize=32)(self._encode_cif)

    def logical_frame(self, subchannel_id: int, cif: int) -> np.ndarray:
        """Payload bytes that enter sub-channel ``subchannel_id`` with CIF ``cif`` (radiated over CIFs ``cif`` ... ``cif + 15``)."""
        sub = next(s for s in self.config.subchannels if s.subchannel_id == subchannel_id)
        rng = np.random.default_rng(derive_seed(self.seed, "dab_msc", str(subchannel_id), cif))
        return rng.integers(0, 256, sub.frame_bytes, dtype=np.uint8)

    def _encode_cif(self, cif: int) -> np.ndarray:
        """CIF-shaped convolutional codewords before time interleaving; free capacity units hold the padding PRBS."""
        out = _prbs().copy()
        for s in self.config.subchannels:
            start = s.start_cu * _CU_BITS
            out[start : start + s.size_cu * _CU_BITS] = _encode(self.logical_frame(s.subchannel_id, cif), _eep_blocks(s.protection, s.bitrate_kbps))
        return out

    def symbols(self, frame: int) -> np.ndarray:
        """Carrier values ``(76, 1536)`` in ascending carrier order, phase reference first."""
        fic = np.concatenate([_encode(group, _FIC_BLOCKS) for group in _fibs(self.config, frame).reshape(_CIFS, -1)])
        history = np.stack([self._codewords(c) for c in range(_CIFS * frame - _MAX_DELAY, _CIFS * (frame + 1))])
        lag = np.resize(_INTERLEAVE_DELAY, _CIF_BITS)
        cifs = history[(_MAX_DELAY + np.arange(_CIFS))[:, None] - lag, np.arange(_CIF_BITS)]  # padding is identical in every row
        p = np.concatenate([fic, cifs.reshape(-1)]).reshape(_SYMBOLS - 1, 2, _CARRIERS)
        q = ((1.0 - 2.0 * p[:, 0]) + 1j * (1.0 - 2.0 * p[:, 1])) / np.sqrt(2.0)
        y = np.empty((_SYMBOLS, _CARRIERS), dtype=np.complex128)
        y[0] = _phase_reference()
        y[1:, _frequency_interleaver()] = q
        return np.cumprod(y, axis=0)

    def _render(self, frame_index: int) -> np.ndarray:
        def to_time(z: np.ndarray) -> np.ndarray:
            spec = np.zeros((len(z), _NFFT), dtype=np.complex64)
            spec[:, _carriers() % _NFFT] = z
            return sp_fft.ifft(spec, axis=1) * np.float32(_NFFT / np.sqrt(_CARRIERS))

        null = np.zeros(_NULL, dtype=np.complex64)
        if self.config.tii is not None and frame_index % 2 == 0:
            mask = _tii_carriers(*self.config.tii)
            phase = _phase_reference().copy()
            second = np.flatnonzero(mask)[1::2]  # both carriers of a pair take the phase of the lower one
            phase[second] = phase[second - 1]
            null = np.resize(to_time((mask * phase)[None])[0], _NULL + _NFFT)[-_NULL % _NFFT :][:_NULL]
        x = to_time(self.symbols(frame_index))
        return np.concatenate([null, np.concatenate([x[:, -_GUARD:], x], axis=1).reshape(-1)])


def modulate_dab(config: DabConfig | None = None, num_frames: int = 1, *, seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return ``(iq, sample_rate_hz, truth)`` for ``num_frames`` transmission frames of 96 ms, starting with a null symbol.

    ``truth["payload"][subchannel_id]`` holds the logical frames ``(4 * num_frames, bytes)`` by CIF; those of the last 15 CIFs are
    only partly on air. ``truth["fibs"]`` is ``(12 * num_frames, 32)``.
    """
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1")
    src = DabSource(config, seed=seed)
    truth = {
        "payload": {s.subchannel_id: np.stack([src.logical_frame(s.subchannel_id, c) for c in range(_CIFS * num_frames)]) for s in src.config.subchannels},
        "fibs": np.concatenate([_fibs(src.config, k) for k in range(num_frames)]),
        "frame_len": _FRAME_LEN,
        "null_len": _NULL,
        "symbol_len": _SYMBOL,
        "occupied_bandwidth_hz": src.config.occupied_bandwidth_hz,
    }
    return np.concatenate([src.frame(k) for k in range(num_frames)]), DAB_SAMPLE_RATE_HZ, truth


# --- Receiver -------------------------------------------------------------------------------------------------------------


def _find_frames(iq: np.ndarray) -> tuple[int, float]:
    """Null-symbol position of the first whole frame and carrier offset [carrier spacings], from power dip and guard correlation."""
    if iq.size < _FRAME_LEN + _NULL:
        raise ValueError("capture is shorter than one frame plus a null symbol")
    power = np.concatenate([[0.0], np.cumsum(np.abs(iq) ** 2)])
    window = (power[_NULL:] - power[:-_NULL])[:_FRAME_LEN]
    start = int(np.argmin(window))
    first = start + _NULL
    count = min((iq.size - first) // _SYMBOL, _SYMBOLS)
    body = iq[first : first + count * _SYMBOL].reshape(count, _SYMBOL)
    frac = np.angle(np.sum(np.conj(body[:, 100:_GUARD]) * body[:, 100 + _NFFT :])) / (2 * np.pi)
    ref = iq[first + _GUARD : first + _SYMBOL] * np.exp(-2j * np.pi * frac / _NFFT * np.arange(_NFFT))
    spec = sp_fft.fft(ref)
    best = (0.0, 0, 0)
    for shift in range(-32, 33):  # channel impulse response against the phase reference symbol
        response = np.zeros(_NFFT, dtype=np.complex128)
        response[_carriers() % _NFFT] = spec[(_carriers() + shift) % _NFFT] * np.conj(_phase_reference())
        cir = np.abs(sp_fft.ifft(response))
        best = max(best, (float(cir.max()), shift, int(np.argmax(cir))))
    delay = (best[2] + _NFFT // 2) % _NFFT - _NFFT // 2
    return start + delay, best[1] + float(frac)


def demodulate_dab(iq: np.ndarray, *, num_frames: int | None = None) -> dict[str, Any]:
    """Blind reference receiver at 2.048 MHz: everything about the multiplex is learnt from the FIC.

    Handles any start sample, carrier offsets up to +/-32 kHz and echoes inside the guard interval; no sample-clock tracking.
    Returns ``fibs`` (CRC-valid ones), ``fib_errors``, ``info`` (FIG contents), ``payload`` ``{subchannel_id: (cifs, bytes)}`` for
    the logical frames completely received (the first one entered with CIF count ``first_cif``), ``mer_db`` of the differential
    symbols, ``cfo_hz`` and ``start_sample`` of the first null symbol. Sub-channel data need at least 5 frames.
    """
    iq = np.asarray(iq, dtype=np.complex128)
    start, cfo = _find_frames(iq)
    start = start % _FRAME_LEN
    frames = (iq.size - start) // _FRAME_LEN if num_frames is None else num_frames
    if frames < 1 or start + frames * _FRAME_LEN > iq.size:
        raise ValueError("capture does not contain the requested whole frames")
    advance = _GUARD // 4
    n = np.arange(start, start + frames * _FRAME_LEN)
    x = (iq[n] * np.exp(-2j * np.pi * cfo / _NFFT * n)).reshape(frames, _FRAME_LEN)[:, _NULL:].reshape(frames, _SYMBOLS, _SYMBOL)
    z = sp_fft.fft(x[:, :, _GUARD - advance : _GUARD - advance + _NFFT], axis=2)[:, :, _carriers() % _NFFT]
    y = (z[:, 1:] * np.conj(z[:, :-1]))[:, :, _frequency_interleaver()]
    y /= np.sqrt(np.mean(np.abs(y) ** 2))
    decided = (np.sign(y.real) + 1j * np.sign(y.imag)) / np.sqrt(2.0)
    soft = np.concatenate([y.real, y.imag], axis=2)
    fic = soft[:, :3].reshape(-1, _FIC_BITS)
    fibs = np.concatenate([_decode(block, _FIC_BLOCKS).reshape(3, 32) for block in fic])
    valid = np.array([cc.crc16_ccitt(f[:_FIB_DATA]) == int.from_bytes(f[_FIB_DATA:].tobytes(), "big") for f in fibs])
    info = _parse_fibs(fibs[valid]) if valid.any() else {"subchannels": {}, "labels": {}}
    cifs = soft[:, 3:].reshape(-1, _CIF_BITS)
    whole = len(cifs) - _MAX_DELAY
    payload = {}
    if whole > 0:
        lag = np.resize(_INTERLEAVE_DELAY, _CIF_BITS)
        aligned = cifs[np.arange(whole)[:, None] + lag, np.arange(_CIF_BITS)]
        for sid, s in info["subchannels"].items():
            span = slice(s["start_cu"] * _CU_BITS, (s["start_cu"] + s["size_cu"]) * _CU_BITS)
            payload[sid] = np.stack([_decode(row[span], _eep_blocks(s["protection"], s["bitrate_kbps"])) for row in aligned])
    first = _parse_fibs(fibs[:1])["cif_count"] if valid[0] else None
    return {
        "fibs": fibs[valid],
        "fib_errors": int(np.sum(~valid)),
        "info": info,
        "payload": payload,
        "first_cif": first,
        "mer_db": cc.mer_db(y.reshape(-1), decided.reshape(-1) * np.mean(np.abs(y))),
        "cfo_hz": cfo * DAB_SAMPLE_RATE_HZ / _NFFT,
        "start_sample": start,
    }
