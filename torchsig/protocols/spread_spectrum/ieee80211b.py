"""IEEE 802.11b DSSS/CCK physical layer: 1 and 2 Mbit/s Barker, 5.5 and 11 Mbit/s CCK, long and short PLCP.

Section numbers refer to IEEE Std 802.11b-1999 clause 18. The scrambler seeds are those of the published standard
(18.2.4); receivers self-synchronise, so they do not depend on them. PBCC is not implemented. The standard does not fix
the chip pulse; RRC is used here to fit the 22 MHz mask.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import numpy as np

from torchsig.protocols.spread_spectrum.codes import barker, bipolar
from torchsig.protocols.spread_spectrum.dsss import DsssWaveform, bits_to_bytes, bytes_to_bits, psk_bits, psk_symbols, spread
from torchsig.protocols.spread_spectrum.dsss_receiver import chip_matched_filter, sample_at

__all__ = ["CHIP_RATE_80211B_HZ", "Packet80211b", "append_fcs32", "cck_codewords", "check_fcs32", "demodulate_80211b", "encode_80211b", "modulate_80211b", "plcp_crc16", "scramble_80211b"]

CHIP_RATE_80211B_HZ = 11.0e6
_SIGNAL = {1.0: 0x0A, 2.0: 0x14, 5.5: 0x37, 11.0: 0x6E}
_RATE = {v: k for k, v in _SIGNAL.items()}
_SFD_LONG, _SFD_SHORT = 0xF3A0, 0x05CF  # transmitted least significant bit first
_SEED_LONG, _SEED_SHORT = (1, 1, 0, 1, 1, 0, 0), (0, 0, 1, 1, 0, 1, 1)  # Z1 ... Z7
_BARKER = bipolar(barker(11))[::-1]  # + - + + - + + + - - -: the DSSS PHY sends the leftmost chip first
_LOCKED_CLOCKS = 0x04  # SERVICE b2: carrier and chip clock share one oscillator (18.2.3.4)
_LENGTH_EXTENSION = 0x80
_CCK_CHIPS = 8
_MAX_PSDU = 4095


def _to_bits(value: int, width: int) -> np.ndarray:
    return ((value >> np.arange(width)) & 1).astype(np.uint8)


def _to_int(bits: np.ndarray) -> int:
    return int(np.sum(np.asarray(bits, dtype=np.int64) << np.arange(len(bits))))


def scramble_80211b(bits: np.ndarray, seed: tuple[int, ...] = _SEED_LONG) -> np.ndarray:
    """Self-synchronising scrambler ``z^-7 + z^-4 + 1``; ``seed`` is ``(Z1, ..., Z7)`` (18.2.4)."""
    z = list(seed)
    out = np.empty(len(bits), dtype=np.uint8)
    for i, b in enumerate(np.asarray(bits).tolist()):
        out[i] = b ^ z[3] ^ z[6]
        z = [int(out[i]), *z[:-1]]
    return out


def _descramble(bits: np.ndarray) -> np.ndarray:
    """Inverse of the scrambler; the first seven outputs are undefined."""
    b = np.concatenate([np.zeros(7, dtype=np.uint8), np.asarray(bits, dtype=np.uint8)])
    return b[7:] ^ b[3:-4] ^ b[:-7]


def plcp_crc16(bits: np.ndarray) -> np.ndarray:
    """PLCP header CRC (18.2.3.6): CCITT polynomial, preset to ones, complemented, in transmit order."""
    reg = 0xFFFF
    for b in np.asarray(bits).tolist():
        reg = ((reg << 1) & 0xFFFF) ^ (0x1021 if (reg >> 15) ^ b else 0)
    return _to_bits(reg ^ 0xFFFF, 16)[::-1]


def append_fcs32(mpdu: bytes) -> bytes:
    """Append the IEEE 802 CRC-32 frame check sequence."""
    return mpdu + zlib.crc32(mpdu).to_bytes(4, "little")


def check_fcs32(psdu: bytes) -> bool:
    """True when the last four bytes are the CRC-32 of the rest."""
    return len(psdu) > 4 and append_fcs32(psdu[:-4]) == psdu  # noqa: PLR2004


@lru_cache(maxsize=2)
def cck_codewords(rate_mbps: float) -> np.ndarray:
    """CCK base code words with ``phi1 = 0`` (18.4.6.5), row index = data bits ``d2 + 2*d3 + ...`` (``d2`` first in time)."""
    if rate_mbps == 11.0:  # noqa: PLR2004
        d = (np.arange(64)[:, None] >> np.arange(6)) & 1
        p2, p3, p4 = ((2 * d[:, 2 * i] + d[:, 2 * i + 1]) * (np.pi / 2) for i in range(3))
    elif rate_mbps == 5.5:  # noqa: PLR2004
        d = (np.arange(4)[:, None] >> np.arange(2)) & 1
        p2, p3, p4 = d[:, 0] * np.pi + np.pi / 2, np.zeros(4), d[:, 1] * np.pi
    else:
        raise ValueError("CCK rates are 5.5 and 11 Mbit/s")
    phase = np.stack([p2 + p3 + p4, p3 + p4, p2 + p4, p4, p2 + p3, p3, p2, np.zeros_like(p2)], axis=1)
    return np.exp(1j * phase) * np.array([1, 1, 1, -1, 1, 1, -1, 1])


def _length_field(octets: int, rate: float) -> tuple[int, int]:
    """LENGTH in microseconds and the SERVICE length-extension bit (18.2.3.5)."""
    us = ceil(round(octets * 80 / (10 * rate), 9))
    return us, int(rate == 11.0 and 11 * us - 8 * octets >= 8)  # noqa: PLR2004


def _octets(length_us: int, rate: float, extension: int) -> int:
    return int(length_us * round(10 * rate)) // 80 - extension


def encode_80211b(psdu: bytes, rate_mbps: float = 11.0, *, short_preamble: bool = False) -> np.ndarray:
    """Complex unit-power chips of a complete PPDU at 11 Mchip/s (``psdu`` includes its FCS, see :func:`append_fcs32`)."""
    rate = float(rate_mbps)
    if rate not in _SIGNAL:
        raise ValueError(f"rate must be one of {sorted(_SIGNAL)} Mbit/s")
    if short_preamble and rate == 1.0:
        raise ValueError("the short PLCP does not support 1 Mbit/s")
    if not 0 < len(psdu) <= _MAX_PSDU:
        raise ValueError(f"PSDU must hold 1..{_MAX_PSDU} octets")
    length, extension = _length_field(len(psdu), rate)
    header = np.concatenate([_to_bits(_SIGNAL[rate], 8), _to_bits(_LOCKED_CLOCKS | (extension * _LENGTH_EXTENSION), 8), _to_bits(length, 16)])
    header = np.concatenate([header, plcp_crc16(header)])
    sync = np.zeros(56, dtype=np.uint8) if short_preamble else np.ones(128, dtype=np.uint8)
    n_sync = sync.size + 16
    raw = np.concatenate([sync, _to_bits(_SFD_SHORT if short_preamble else _SFD_LONG, 16), header, bytes_to_bits(psdu, lsb_first=True)])
    s = scramble_80211b(raw, _SEED_SHORT if short_preamble else _SEED_LONG)
    n_head = n_sync + 48
    sym = psk_symbols(s[:n_sync], "dbpsk")
    sym = np.concatenate([sym, psk_symbols(s[n_sync:n_head], "dqpsk" if short_preamble else "dbpsk", reference=sym[-1])])
    data = s[n_head:]
    if rate <= 2.0:  # noqa: PLR2004
        body = psk_symbols(data, "dbpsk" if rate == 1.0 else "dqpsk", reference=sym[-1])
        return spread(np.concatenate([sym, body]), _BARKER)
    group = data.reshape(-1, 8 if rate == 11.0 else 4)  # noqa: PLR2004
    phi1 = psk_symbols(group[:, :2].reshape(-1), "dqpsk", reference=sym[-1])
    # every odd symbol adds pi to the phase *change*, so the accumulated extra phase is 0, pi, pi, 0, 0, pi, pi, ...
    phi1 = phi1 * np.where((np.arange(phi1.size) + 1) // 2 % 2, -1.0, 1.0)
    words = cck_codewords(rate)[np.sum(group[:, 2:].astype(np.int64) << np.arange(group.shape[1] - 2), axis=1)]
    return np.concatenate([spread(sym, _BARKER), (phi1[:, None] * words).reshape(-1)])


def modulate_80211b(psdu: bytes, sample_rate_hz: float, *, rate_mbps: float = 11.0, short_preamble: bool = False, **waveform_args: float) -> DsssWaveform:
    """PPDU as a continuous-time waveform with one trailing symbol to ramp down on; extra arguments go to :class:`DsssWaveform`."""
    args = {"pulse": "rrc", "rolloff": 0.5, "ramp_chips": 11.0} | waveform_args
    chips = np.concatenate([encode_80211b(psdu, rate_mbps, short_preamble=short_preamble), _BARKER])
    return DsssWaveform(chips, CHIP_RATE_80211B_HZ, sample_rate_hz, **args)


@dataclass(frozen=True)
class Packet80211b:
    """Decoded PPDU. ``start_s`` is the leading edge of the first SYNC chip."""

    psdu: bytes
    rate_mbps: float
    short_preamble: bool
    start_s: float
    cfo_hz: float
    fcs_ok: bool


def demodulate_80211b(iq: np.ndarray, sample_rate_hz: float, *, carrier_hz: float | None = None, rolloff: float = 0.5) -> Packet80211b | None:
    """Decode the first strong PPDU in ``iq``; ``None`` if no valid PLCP header is found.

    Differential detection of Barker symbols and maximum-likelihood CCK word decisions, without equaliser. Carrier offset
    is estimated from the preamble (up to +/-250 kHz). With ``carrier_hz`` the chip clock is corrected by the same ratio,
    which long packets need (25 ppm over 2 ms is half a chip).
    """
    fs, tc = float(sample_rate_hz), 1.0 / CHIP_RATE_80211B_HZ
    if fs < 2.0 * CHIP_RATE_80211B_HZ:
        raise ValueError("sample_rate_hz must be at least 22 MHz")
    y = chip_matched_filter(iq, fs, CHIP_RATE_80211B_HZ, rolloff=rolloff)
    n = np.arange(y.size, dtype=np.float64)
    b = sum(c * sample_at(y, n + k * tc * fs) for k, c in enumerate(_BARKER)) / _BARKER.size
    # symbol timing: energy of 40 successive Barker peaks
    span = 40
    comb = np.round(np.arange(span) * 1e-6 * fs).astype(np.int64)
    if b.size <= comb[-1]:
        return None
    energy = np.concatenate([[0.0], np.abs(b) ** 2])
    folded = sum(energy[1 + c : 1 + b.size - comb[-1] + c] for c in comb)
    onset = int(np.argmax(folded > 0.7 * folded.max()))  # the preamble, not a DQPSK body, must set the carrier estimate
    first = onset + int(np.argmax(folded[onset : onset + round(1e-6 * fs)]))
    near = np.arange(max(first - 1, 0), min(first + 2, folded.size))
    peak = float(first)
    if near.size == 3:  # noqa: PLR2004
        a0, a1, a2 = np.sqrt(folded[near])
        peak += 0.5 * (a0 - a2) / (a0 - 2.0 * a1 + a2)
    t0 = peak / fs - np.floor(peak / fs * 1e6) * 1e-6
    count = int((len(iq) / fs - t0) * 1e6)
    sym = sample_at(b, (t0 + np.arange(count) * 1e-6) * fs)
    # differential products: BPSK data vanish in the square
    strong = round((peak / fs - t0) * 1e6)
    d = sym[1:] * np.conj(sym[:-1])
    cfo = float(np.angle(np.sum(d[strong : strong + span - 1] ** 2)) / 2.0 / (2.0 * np.pi * 1e-6))
    eta = cfo / carrier_hz if carrier_hz else 0.0
    sym *= np.exp(-2j * np.pi * cfo * np.arange(count) * 1e-6)
    bits = _descramble(psk_bits(sym, "dbpsk"))
    for short in (False, True):
        pattern = np.concatenate([np.full(24, 0 if short else 1, dtype=np.uint8), _to_bits(_SFD_SHORT if short else _SFD_LONG, 16)])
        match = np.correlate(2.0 * bits - 1.0, 2.0 * pattern - 1.0, mode="valid") if bits.size >= pattern.size else np.empty(0)
        for hit in np.flatnonzero(match == pattern.size):
            i_head = int(hit) + pattern.size  # first header symbol
            packet = _decode_after_sfd(y, sym, bits, i_head, short, fs, t0, cfo, eta)
            if packet is not None:
                return packet
    return None


def _decode_after_sfd(y: np.ndarray, sym: np.ndarray, bits: np.ndarray, i_head: int, short: bool, fs: float, t0: float, cfo: float, eta: float) -> Packet80211b | None:
    n_head = 24 if short else 48
    if i_head + n_head > sym.size:
        return None
    rx = psk_bits(sym[i_head : i_head + n_head], "dqpsk", reference=sym[i_head - 1]) if short else None
    # the descrambler needs the seven scrambled bits before the header
    head = bits[i_head : i_head + 48] if rx is None else _descramble(np.concatenate([psk_bits(sym[: i_head], "dbpsk")[-7:], rx]))[7:]
    if not np.array_equal(plcp_crc16(head[:32]), head[32:]):
        return None
    rate = _RATE.get(_to_int(head[:8]))
    if rate is None:
        return None
    service = _to_int(head[8:16])
    octets = _octets(_to_int(head[16:32]), rate, service >> 7)
    # carrier refinement: strip the decided preamble bits, then compare phases 32 symbols apart
    clean = sym[i_head - 72 : i_head] if i_head >= 72 else sym[:i_head]  # noqa: PLR2004
    clean = clean * np.conj(psk_symbols(psk_bits(clean, "dbpsk"), "dbpsk"))
    slope = np.angle(np.vdot(clean[:-1], clean[1:]))
    turns = slope * 32 + np.angle(np.vdot(clean[:-32], clean[32:]) * np.exp(-32j * slope))
    cfo += float(turns / (32 * 2.0 * np.pi * 1e-6))
    scrambled = psk_bits(sym[: i_head + n_head], "dbpsk")[-7:] if rx is None else rx[-7:]
    n_sync = 72 if short else 144
    start = t0 + (i_head - n_sync) * 1e-6
    t_body = t0 + (i_head + n_head) * 1e-6
    tc = (1.0 - eta) / CHIP_RATE_80211B_HZ
    n_sf = 11 if rate <= 2.0 else _CCK_CHIPS  # noqa: PLR2004
    bits_per_symbol = {1.0: 1, 2.0: 2, 5.5: 4, 11.0: 8}[rate]
    n_sym = 8 * octets // bits_per_symbol
    times = t_body + np.arange(-11, n_sym * n_sf) * tc
    if times[-1] * fs > y.size - 2 or octets < 1:
        return None
    chips = sample_at(y, times * fs) * np.exp(-2j * np.pi * cfo * times)
    ref = np.sum(chips[:11] * _BARKER)
    blocks = chips[11:].reshape(n_sym, n_sf)
    if rate <= 2.0:  # noqa: PLR2004
        rx_body = psk_bits(blocks @ _BARKER, "dbpsk" if rate == 1.0 else "dqpsk", reference=ref)
    else:
        words = cck_codewords(rate)
        corr = blocks @ np.conj(words.T)
        best = np.argmax(np.abs(corr), axis=1)
        phi1 = corr[np.arange(n_sym), best] * np.where((np.arange(n_sym) + 1) // 2 % 2, -1.0, 1.0)
        dibits = psk_bits(phi1, "dqpsk", reference=ref).reshape(-1, 2)
        rest = (best[:, None] >> np.arange(bits_per_symbol - 2)) & 1
        rx_body = np.concatenate([dibits, rest.astype(np.uint8)], axis=1).reshape(-1)
    psdu = bits_to_bytes(_descramble(np.concatenate([scrambled, rx_body]))[7:], lsb_first=True)
    return Packet80211b(psdu, rate, short, float(start), cfo, check_fcs32(psdu))
