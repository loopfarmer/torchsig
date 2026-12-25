"""Bluetooth BR/EDR baseband: hop selection, sync word, packet coding and GFSK, pi/4-DQPSK, 8DPSK modulation.

Bluetooth Core Specification 5.4 Vol 2 Part B (2.6 hop selection, 6.3 access code, 6.4 header, 6.5 packets, 7 error checks and
whitening) and Part A (modulation). Covers the connection hop sequence (basic and adapted) at 1600 hop/s and
the single-slot ACL packets DH1, DM1, 2-DH1, 3-DH1. Not covered: inquiry and page sequences, multi-slot, SCO/eSCO,
encryption, retransmission. Bits are ``uint8`` in transmission order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate, fftconvolve, firwin, upfirdn

from torchsig.protocols.bluetooth.le_phy import gfsk_frequency, gfsk_modulate
from torchsig.protocols.uwb.fec import bits_to_bytes, bytes_to_bits
from torchsig.utils.dsp import srrc_taps

__all__ = ["SLOT_S", "BrPacket", "BrReception", "br_symbols", "hop_channel", "modulate_br", "receive_br", "sync_word"]

SLOT_S = 625e-6
_CHANNELS = 79
_SYMBOL_HZ = 1e6
BR_MODULATION_INDEX = 0.32  # allowed 0.28-0.35
_EDR_ALPHA = 0.4
_EDR_GUARD_S = 5e-6  # allowed 4.75-5.25 us
_EDR_SYNC = np.array([3, -3, 3, -3, 3, -3, -3, 3, 3, 3])  # phase steps in pi/4 after the reference symbol
_DQPSK = {(0, 0): 1, (0, 1): 3, (1, 1): -3, (1, 0): -1}  # pi/4 units
_D8PSK = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 1): 2, (0, 1, 0): 3, (1, 1, 0): 4, (1, 1, 1): -3, (1, 0, 1): -2, (1, 0, 0): -1}
# name -> (TYPE code, maximum user octets, bits per payload symbol, rate-2/3 FEC)
_TYPES = {"DM1": (3, 17, 1, True), "DH1": (4, 27, 1, False), "2-DH1": (4, 54, 2, False), "3-DH1": (8, 83, 3, False)}
_BUTTERFLIES = ((0, 1), (2, 3), (1, 2), (3, 4), (0, 4), (1, 3), (0, 2), (3, 4), (1, 4), (0, 3), (2, 4), (1, 3), (0, 3), (1, 2))
_SYNC_GENERATOR = 0o260534236651
_SYNC_PN = 0x3F2A33DD69B121C1
_HEADER_BITS = 54
_LAP_BITS = 24


def _field(value: int, positions: tuple[int, ...]) -> int:
    """Integer built from bits of ``value``, most significant position first."""
    out = 0
    for p in positions:
        out = out << 1 | value >> p & 1
    return out


def hop_channel(address: int, clock: int, *, used_channels: tuple[int, ...] | None = None) -> int:
    """RF channel (0-78, centre ``2402 + n`` MHz) of the connection hop sequence at the piconet clock ``clock``.

    ``address`` holds the LAP in bits 0-23 and the four UAP least significant bits in bits 24-27. ``clock`` counts
    312.5 us ticks; bit 1 selects the peripheral-to-central slot. With ``used_channels`` the adapted sequence is returned,
    where the peripheral slot reuses the central's channel.
    """
    if used_channels is not None:
        clock &= ~2
    c, a = clock, address
    x = c >> 2 & 0x1F
    y1 = c >> 1 & 1
    a5 = (a >> 23 & 0x1F) ^ (c >> 21 & 0x1F)
    b4 = a >> 19 & 0xF
    c5 = _field(a, (8, 6, 4, 2, 0)) ^ (c >> 16 & 0x1F)
    d9 = (a >> 10 & 0x1FF) ^ (c >> 7 & 0x1FF)
    e7 = _field(a, (13, 11, 9, 7, 5, 3, 1))
    word = ((x + a5) % 32) ^ b4
    control = d9 | (c5 ^ (0x1F * y1)) << 9
    for i in range(13, -1, -1):
        if control >> i & 1:
            p, q = _BUTTERFLIES[i]
            if (word >> p ^ word >> q) & 1:
                word ^= 1 << p | 1 << q
    f = 16 * (c >> 7 & 0x1FFFFF)
    channel = 2 * ((word + e7 + f % _CHANNELS + 32 * y1) % _CHANNELS) % _CHANNELS
    if used_channels is None or channel in used_channels:
        return channel
    table = [k for k in used_channels if k % 2 == 0] + [k for k in used_channels if k % 2]
    return table[(word + e7 + f % len(table) + 32 * y1) % len(table)]


def _gf2_mod(value: int, generator: int) -> int:
    degree = generator.bit_length() - 1
    while value.bit_length() > degree:
        value ^= generator << (value.bit_length() - 1 - degree)
    return value


def sync_word(lap: int) -> np.ndarray:
    """64-bit sync word of ``lap`` in transmission order: BCH(64,30) code word of the LAP with a Barker extension."""
    if not 0 <= lap < 1 << _LAP_BITS:
        raise ValueError("lap is 24 bits")
    barker = 0b110010 if lap >> 23 else 0b001101  # b0 is the leftmost printed bit in the specification
    info = np.array([lap >> i & 1 for i in range(_LAP_BITS)] + [barker >> (5 - i) & 1 for i in range(6)], dtype=np.uint8)
    pn = np.array([_SYNC_PN >> (63 - i) & 1 for i in range(64)], dtype=np.uint8)
    scrambled = info ^ pn[34:]
    message = sum(int(b) << i for i, b in enumerate(scrambled))
    parity = _gf2_mod(message << 34, _SYNC_GENERATOR)
    code = message << 34 | parity
    return np.array([code >> i & 1 for i in range(64)], dtype=np.uint8) ^ pn


def _access_code(lap: int, *, trailer: bool = True) -> np.ndarray:
    word = sync_word(lap)
    head = np.array([word[0], 1 - word[0]] * 2, dtype=np.uint8)
    tail = np.array([1 - word[-1], word[-1]] * 2, dtype=np.uint8)
    return np.concatenate([head, word, tail]) if trailer else np.concatenate([head, word])


def _lfsr_check(bits: np.ndarray, init: int, poly: int, width: int) -> np.ndarray:
    """Remainder register after ``bits``, most significant stage first (the transmission order of HEC and CRC)."""
    reg = init
    top = width - 1
    for b in bits:
        feedback = reg >> top ^ int(b)
        reg = reg << 1 & (1 << width) - 1
        if feedback:
            reg ^= poly
    return np.array([reg >> (top - i) & 1 for i in range(width)], dtype=np.uint8)


def _hec(bits: np.ndarray, uap: int) -> np.ndarray:
    """Header error check, polynomial D^8 + D^7 + D^5 + D^2 + D + 1, register preset with the UAP."""
    return _lfsr_check(bits, uap, 0xA7, 8)


def _crc16(bits: np.ndarray, uap: int) -> np.ndarray:
    """CRC-CCITT with the UAP in the low register stages."""
    return _lfsr_check(bits, uap, 0x1021, 16)


def _whitening(clock: int, count: int) -> np.ndarray:
    """Whitening of ``D^7 + D^4 + 1`` seeded with CLK bits 6-1 and a leading one."""
    state = 0x40 | clock >> 1 & 0x3F
    out = np.empty(count, dtype=np.uint8)
    for i in range(count):
        bit = state >> 6
        out[i] = bit
        state = (state << 1 & 0x7F | bit) ^ bit << 4
    return out


def _fec23(bits: np.ndarray) -> np.ndarray:
    """(15, 10) shortened Hamming code, generator (D + 1)(D^4 + D + 1), zero padded to whole blocks."""
    padded = np.concatenate([bits, np.zeros(-bits.size % 10, dtype=np.uint8)]).reshape(-1, 10)
    return np.concatenate([np.concatenate([row, _lfsr_check(row, 0, 0x15, 5)]) for row in padded])


def _fec23_decode(bits: np.ndarray) -> np.ndarray:
    """Correct one error per (15, 10) block and return the information bits."""
    blocks = bits.reshape(-1, 15).copy()
    syndromes = {tuple(_lfsr_check(np.eye(10, dtype=np.uint8)[i], 0, 0x15, 5)): i for i in range(10)}
    for row in blocks:
        s = tuple(_lfsr_check(row[:10], 0, 0x15, 5) ^ row[10:])
        if s in syndromes:
            row[syndromes[s]] ^= 1
    return blocks[:, :10].ravel()


@dataclass(frozen=True)
class BrPacket:
    """Single-slot ACL packet of ``kind`` (DM1, DH1, 2-DH1, 3-DH1) for piconet address ``lap``/``uap`` at ``clock``."""

    kind: str
    data: bytes
    lap: int
    uap: int
    clock: int = 0
    lt_addr: int = 1
    flow: int = 1
    arqn: int = 0
    seqn: int = 0
    llid: int = 2
    whiten: bool = True

    def __post_init__(self) -> None:
        """Validate the packet type and payload length."""
        if self.kind not in _TYPES:
            raise ValueError(f"kind must be one of {sorted(_TYPES)}")
        if len(self.data) > _TYPES[self.kind][1]:
            raise ValueError(f"{self.kind} carries at most {_TYPES[self.kind][1]} octets")
        if not 0 <= self.lap < 1 << 24 or not 0 <= self.uap < 1 << 8 or not 0 <= self.lt_addr < 8:  # noqa: PLR2004
            raise ValueError("lap is 24 bits, uap 8 bits, lt_addr 3 bits")


@dataclass(frozen=True)
class BrReception:
    """Decoder output; ``start_sample`` is the start of the access code in the input."""

    detected: bool
    header_ok: bool = False
    crc_ok: bool = False
    data: bytes | None = None
    lt_addr: int | None = None
    start_sample: float = float("nan")
    cfo_hz: float = float("nan")


def _header_info(packet: BrPacket) -> np.ndarray:
    fields = ((packet.lt_addr, 3), (_TYPES[packet.kind][0], 4), (packet.flow, 1), (packet.arqn, 1), (packet.seqn, 1))
    return np.array([v >> i & 1 for v, n in fields for i in range(n)], dtype=np.uint8)


def _payload_bits(packet: BrPacket) -> np.ndarray:
    """Payload header, data and CRC before whitening and coding."""
    value = packet.llid | 1 << 2 | len(packet.data) << 3
    header = value.to_bytes(2 if _TYPES[packet.kind][2] > 1 else 1, "little")
    body = bytes_to_bits(header + packet.data)
    return np.concatenate([body, _crc16(body, packet.uap)])


def br_symbols(packet: BrPacket) -> tuple[np.ndarray, np.ndarray]:
    """``(GFSK bits, payload phase steps in pi/4 units)``; the second part is empty for basic-rate packets."""
    info = _header_info(packet)
    header = np.concatenate([info, _hec(info, packet.uap)])
    payload = _payload_bits(packet)
    per_symbol, fec = _TYPES[packet.kind][2:]
    if fec:
        payload = np.concatenate([payload, np.zeros(-payload.size % 10, dtype=np.uint8)])
    payload = np.concatenate([payload, np.zeros(-payload.size % per_symbol, dtype=np.uint8)])
    if packet.whiten:
        mask = _whitening(packet.clock, header.size + payload.size)
        header, payload = header ^ mask[: header.size], payload ^ mask[header.size :]
    head = np.concatenate([_access_code(packet.lap), np.repeat(header, 3)])
    if per_symbol == 1:
        return np.concatenate([head, _fec23(payload) if fec else payload]), np.empty(0, dtype=np.int64)
    table = _DQPSK if per_symbol == 2 else _D8PSK  # noqa: PLR2004
    steps = np.array([table[tuple(int(b) for b in row)] for row in payload.reshape(-1, per_symbol)])
    trailer = np.array([table[(0,) * per_symbol]] * 2)
    return head, np.concatenate([_EDR_SYNC, steps, trailer])


def _edr_offset(sps: int) -> int:
    """Samples from the start of the access code to the EDR reference symbol centre."""
    return (72 + _HEADER_BITS) * sps + round(_EDR_GUARD_S * _SYMBOL_HZ * sps) + sps // 2


def modulate_br(packet: BrPacket, sample_rate_hz: float, *, modulation_index: float = BR_MODULATION_INDEX) -> np.ndarray:
    """Complex baseband with unit mean power per part; sample 0 starts the access code. Needs a multiple of 1 MHz."""
    sps = sample_rate_hz / _SYMBOL_HZ
    if sps != round(sps) or sps < 4:  # noqa: PLR2004
        raise ValueError("sample_rate_hz must be a multiple of 1 MHz, at least 4 MHz")
    sps = round(sps)
    bits, steps = br_symbols(packet)
    head = gfsk_modulate(bits, sps, modulation_index=modulation_index)
    if not steps.size:
        return head
    symbols = np.exp(1j * np.pi / 4 * np.concatenate([[0], np.cumsum(steps)]))
    taps = srrc_taps(sps, 4, _EDR_ALPHA)
    wave = upfirdn(taps, symbols, up=sps)
    start = _edr_offset(sps) - (taps.size - 1) // 2
    out = np.zeros(start + wave.size, dtype=np.complex128)
    out[: head.size] = head
    out[start:] += wave
    return out.astype(np.complex64)


def _psk_bits(z: np.ndarray, per_symbol: int) -> np.ndarray:
    table = _DQPSK if per_symbol == 2 else _D8PSK  # noqa: PLR2004
    labels, phases = np.array(list(table)), np.array(list(table.values())) * np.pi / 4
    metric = np.real((z[1:] * np.conj(z[:-1]))[:, None] * np.exp(-1j * phases))
    return labels[np.argmax(metric, axis=1)].ravel().astype(np.uint8)


def receive_br(iq: np.ndarray, sample_rate_hz: float, kind: str, lap: int, uap: int, clock: int, *, threshold: float = 0.7) -> BrReception:
    """Find and decode one packet of ``kind`` in ``iq`` centred on its channel (limiter-discriminator / differential PSK).

    ``clock`` is the piconet clock of the slot (needed for the whitening). The TYPE field alone does not tell EDR from
    basic rate, so the expected ``kind`` is an argument.
    """
    if kind not in _TYPES:
        raise ValueError(f"kind must be one of {sorted(_TYPES)}")
    sps = round(sample_rate_hz / _SYMBOL_HZ)
    n = np.arange(np.size(iq))
    raw = np.asarray(iq, dtype=np.complex128)
    x = fftconvolve(raw, firwin(4 * sps + 1, 0.65e6, fs=sample_rate_hz), mode="same")
    freq = np.angle(x[1:] * np.conj(x[:-1])) * sample_rate_hz / (2 * np.pi)
    reference = gfsk_frequency(_access_code(lap), sps)
    mean = reference.mean()
    centred = reference - mean
    if freq.size < reference.size:
        return BrReception(detected=False)
    ones = np.ones(reference.size)
    dot = correlate(freq, centred, mode="valid", method="fft")
    total = correlate(freq, ones, mode="valid", method="fft")
    spread = correlate(freq**2, ones, mode="valid", method="fft") - total**2 / reference.size
    rho = dot / np.sqrt(np.maximum(spread, 1e8 * reference.size) * (centred @ centred))
    k = int(np.argmax(rho))
    if rho[k] < threshold:
        return BrReception(detected=False)
    cfo = float(total[k] / reference.size - mean * dot[k] / (centred @ centred))
    smooth = np.convolve(freq - cfo, np.hanning(sps + 2)[1:-1] / np.hanning(sps + 2).sum(), mode="same")
    centres = k + np.arange((smooth.size - k) // sps) * sps + sps // 2
    soft = smooth[centres[centres < smooth.size]]
    found = {"detected": True, "start_sample": float(k), "cfo_hz": cfo}
    head = (soft[72 : 72 + _HEADER_BITS] > 0).astype(np.uint8)
    if head.size < _HEADER_BITS:
        return BrReception(**found)
    _, _, per_symbol, fec = _TYPES[kind]
    mask = _whitening(clock, 18 + 8 * 90)
    header = (head.reshape(18, 3).sum(axis=1) >= 2).astype(np.uint8) ^ mask[:18]  # noqa: PLR2004
    found |= {"header_ok": bool(np.array_equal(_hec(header[:10], uap), header[10:])), "lt_addr": int(header[:3] @ [1, 2, 4])}
    if per_symbol == 1:
        payload = (soft[72 + _HEADER_BITS :] > 0).astype(np.uint8)
        if fec:
            payload = _fec23_decode(payload[: payload.size // 15 * 15])
    else:
        # The CFO measured on the header is refined on the known synchronisation symbols.
        matched = fftconvolve(raw * np.exp(-2j * np.pi * cfo * n / sample_rate_hz), srrc_taps(sps, 4, _EDR_ALPHA), mode="same")
        first = k + _edr_offset(sps)
        z = matched[first::sps]
        steps = z[1:11] * np.conj(z[:10]) * np.exp(-1j * np.pi / 4 * _EDR_SYNC)
        z = z[10:] * np.exp(-1j * np.angle(steps.sum()) * np.arange(z.size - 10))
        payload = _psk_bits(z, per_symbol)
    payload = payload[: mask.size - 18] ^ mask[18 : 18 + payload.size]
    octets = 2 if per_symbol > 1 else 1
    if payload.size < 8 * octets:
        return BrReception(**found)
    value = int.from_bytes(bits_to_bytes(payload[: 8 * octets]), "little")
    size = 8 * (octets + (value >> 3 & (0x3FF if octets == 2 else 0x1F)))  # noqa: PLR2004
    if payload.size < size + 16:
        return BrReception(**found)
    ok = bool(np.array_equal(_crc16(payload[:size], uap), payload[size : size + 16]))
    return BrReception(crc_ok=ok, data=bits_to_bytes(payload[8 * octets : size]), **found)
