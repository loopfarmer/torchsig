"""Bluetooth LE physical layer: LE 1M, LE 2M and LE Coded packets, GFSK modulation and an IQ decoder.

Follows Bluetooth Core Specification 5.4, Vol 6 Part A (radio) and Part B sections 2 and 3 (packets, CRC, whitening, FEC).
Bits are ``uint8`` arrays in transmission order (least significant bit of each octet first). Not covered: encryption,
frequency-hopping timing (see ``le_link``) and stable-modulation-index variants beyond choosing ``modulation_index``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate, fftconvolve, firwin
from scipy.special import erf

from torchsig.protocols.uwb.fec import bits_to_bytes, bytes_to_bits, conv_encode, llr_to_metrics, viterbi_decode

__all__ = [
    "ADV_ACCESS_ADDRESS",
    "ADV_CRC_INIT",
    "LE_PHYS",
    "LePacket",
    "LeReception",
    "crc24",
    "gfsk_frequency",
    "gfsk_modulate",
    "le_air_time_s",
    "le_symbols",
    "modulate_le",
    "receive_le",
    "whitening_bits",
]

ADV_ACCESS_ADDRESS = 0x8E89BED6
ADV_CRC_INIT = 0x555555
LE_PHYS = {"1M": 1e6, "2M": 2e6, "S2": 1e6, "S8": 1e6}  # symbol rate; S2 and S8 are LE Coded at 500 and 125 kb/s
_FEC_POLYS = (0b1111, 0b1011)
_FEC_K = 4
_CODING_INDICATOR = {"S8": (0, 0), "S2": (1, 0)}
_CODED_PREAMBLE = np.tile(np.array([0, 0, 1, 1, 1, 1, 0, 0], dtype=np.uint8), 10)
_MAX_CHANNEL = 39
_CP_FLAG = 0x20
_BAND_CENTRE_HZ = 2441e6


@dataclass(frozen=True)
class LePacket:
    """One LE packet. ``pdu`` includes its header but not the CRC; ``cte_us`` appends a constant tone extension."""

    pdu: bytes
    channel: int
    access_address: int = ADV_ACCESS_ADDRESS
    crc_init: int = ADV_CRC_INIT
    phy: str = "1M"
    cte_us: int = 0

    def __post_init__(self) -> None:
        """Validate ranges."""
        if self.phy not in LE_PHYS:
            raise ValueError(f"phy must be one of {sorted(LE_PHYS)}")
        if not 0 <= self.channel <= _MAX_CHANNEL:
            raise ValueError("channel index must be 0-39")
        if not 2 <= len(self.pdu) <= 258:  # noqa: PLR2004
            raise ValueError("a PDU has 2-258 octets")
        if not 0 <= self.access_address < 1 << 32 or not 0 <= self.crc_init < 1 << 24:
            raise ValueError("access_address is 32 bits and crc_init 24 bits")
        if self.cte_us and (self.phy in ("S2", "S8") or self.cte_us % 8 or not 16 <= self.cte_us <= 160):  # noqa: PLR2004
            raise ValueError("a CTE is 16-160 us in steps of 8 us and not allowed on LE Coded")


@dataclass(frozen=True)
class LeReception:
    """Decoder output. ``start_sample`` is the (fractional) input index where the first preamble symbol begins."""

    detected: bool
    crc_ok: bool = False
    pdu: bytes | None = None
    start_sample: float = float("nan")
    cfo_hz: float = float("nan")
    power_w: float = float("nan")
    correlation: float = 0.0
    cte_start_sample: float | None = None
    coding: str | None = None


def whitening_bits(channel: int, count: int) -> np.ndarray:
    """Whitening sequence of ``x^7 + x^4 + 1`` seeded with the channel index (Vol 6 Part B 3.2)."""
    out = np.empty(count, dtype=np.uint8)
    # Register position 0 is bit 0; positions 1-6 take the channel index, most significant bit in position 1.
    state = 1 | sum(((channel >> (5 - i)) & 1) << (i + 1) for i in range(6))
    for i in range(count):
        bit = state >> 6
        out[i] = bit
        state = ((state << 1) & 0x7F | bit) ^ (bit << 4)
    return out


def crc24(bits: np.ndarray, init: int = ADV_CRC_INIT) -> np.ndarray:
    """24 CRC bits in transmission order (Vol 6 Part B 3.1.1, polynomial 0x00065B)."""
    reg = init
    for b in bits:
        feedback = (reg >> 23) ^ int(b)
        reg = (reg << 1) & 0xFFFFFF
        if feedback:
            reg ^= 0x00065B
    return np.array([(reg >> (23 - i)) & 1 for i in range(24)], dtype=np.uint8)


def _address_bits(access_address: int) -> np.ndarray:
    return bytes_to_bits(access_address.to_bytes(4, "little"))


def _spread(coded: np.ndarray, phy: str) -> np.ndarray:
    """Pattern mapper: each coded bit becomes 0011 or 1100 for S = 8, itself for S = 2."""
    if phy == "S2":
        return coded
    return np.where(coded[:, None] == 1, np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1])).ravel().astype(np.uint8)


def _fec(bits: np.ndarray, phy: str) -> np.ndarray:
    """Terminated K = 4 convolutional code followed by the pattern mapper."""
    a0, a1 = conv_encode(np.concatenate([bits, np.zeros(3, dtype=np.uint8)]), _FEC_POLYS, _FEC_K)
    return _spread(np.column_stack([a0, a1]).ravel(), phy)


def _sync_symbols(access_address: int, phy: str) -> np.ndarray:
    """Preamble and access address: every symbol known before decoding."""
    address = _address_bits(access_address)
    if phy in ("S2", "S8"):
        return np.concatenate([_CODED_PREAMBLE, _fec(address, "S8")[: 8 * 32]])
    preamble = np.tile(np.array([address[0], 1 - address[0]], dtype=np.uint8), 8 if phy == "2M" else 4)
    return np.concatenate([preamble, address])


def le_symbols(packet: LePacket) -> np.ndarray:
    """On-air binary symbols of the whole packet, constant tone extension included."""
    pdu = bytes_to_bits(packet.pdu)
    body = np.concatenate([pdu, crc24(pdu, packet.crc_init)])
    body = body ^ whitening_bits(packet.channel, body.size)
    if packet.phy in ("S2", "S8"):
        head = _fec(np.concatenate([_address_bits(packet.access_address), np.array(_CODING_INDICATOR[packet.phy], dtype=np.uint8)]), "S8")
        return np.concatenate([_CODED_PREAMBLE, head, _fec(body, packet.phy)])
    tone = np.ones(round(packet.cte_us * 1e-6 * LE_PHYS[packet.phy]), dtype=np.uint8)
    return np.concatenate([_sync_symbols(packet.access_address, packet.phy), body, tone])


def le_air_time_s(pdu_octets: int, phy: str = "1M", cte_us: int = 0) -> float:
    """Packet duration for a PDU of ``pdu_octets`` octets including its 2-octet header."""
    body = 8 * pdu_octets + 24
    if phy in ("S2", "S8"):
        return (80 + 8 * 37 + (body + 3) * int(phy[1])) * 1e-6
    return (8 * LE_PHYS[phy] / 1e6 + 32 + body) / LE_PHYS[phy] + cte_us * 1e-6


def gfsk_frequency(symbols: np.ndarray, sps: int, bt: float = 0.5) -> np.ndarray:
    """Normalised frequency (+/-1 = full deviation) of Gaussian-filtered NRZ at ``sps`` samples per symbol.

    Value ``n`` is the frequency at time ``(n + 0.5) / sps`` symbols; the first and last symbols are held beyond the ends.
    """
    if sps < 2:  # noqa: PLR2004
        raise ValueError("sps must be at least 2")
    t = (np.arange(-2 * sps, 3 * sps) + 0.5) / sps - 0.5
    a = np.pi * bt * np.sqrt(2.0 / np.log(2.0))
    pulse = 0.5 * (erf(a * (t + 0.5)) - erf(a * (t - 0.5)))
    nrz = 2.0 * np.pad(np.asarray(symbols, dtype=np.float64), 3, mode="edge") - 1.0
    train = np.zeros(nrz.size * sps)
    train[::sps] = nrz
    return np.convolve(train, pulse)[5 * sps : (len(symbols) + 5) * sps]


def gfsk_modulate(symbols: np.ndarray, sps: int, *, modulation_index: float = 0.5, bt: float = 0.5) -> np.ndarray:
    """Unit-envelope complex64 GFSK; a 1 is a positive deviation of ``modulation_index / 2`` of the symbol rate."""
    phase = np.pi * modulation_index / sps * np.cumsum(gfsk_frequency(symbols, sps, bt))
    return np.exp(1j * np.concatenate([[0.0], phase[:-1]])).astype(np.complex64)


def modulate_le(packet: LePacket, sample_rate_hz: float, *, modulation_index: float = 0.5) -> np.ndarray:
    """Complex baseband of ``packet``, centred on its RF channel; sample 0 is the start of the preamble."""
    sps = sample_rate_hz / LE_PHYS[packet.phy]
    if sps != round(sps):
        raise ValueError("sample_rate_hz must be a multiple of the symbol rate")
    return gfsk_modulate(le_symbols(packet), round(sps), modulation_index=modulation_index)


def _decode_coded(soft: np.ndarray, phy: str, count: int, *, terminated: bool) -> np.ndarray:
    """Decode ``count`` information bits from soft symbols (positive = 1)."""
    per_bit = 4 if phy == "S8" else 1
    s = soft[: 2 * count * per_bit].reshape(-1, per_bit)
    coded = s @ np.array([1.0, 1.0, -1.0, -1.0]) if phy == "S8" else s[:, 0]
    return viterbi_decode(llr_to_metrics(-coded[::2], -coded[1::2]), _FEC_POLYS, _FEC_K, terminated=terminated)


def _pdu_octets(header: bytes, access_address: int) -> int:
    """Total PDU length from its first two octets; data PDUs with the CP flag carry one CTEInfo octet more."""
    extra = 1 if access_address != ADV_ACCESS_ADDRESS and header[0] & _CP_FLAG else 0
    return 2 + header[1] + extra


def receive_le(
    iq: np.ndarray,
    sample_rate_hz: float,
    channel: int,
    *,
    access_address: int = ADV_ACCESS_ADDRESS,
    crc_init: int = ADV_CRC_INIT,
    phy: str = "1M",
    offset_hz: float = 0.0,
    threshold: float | None = None,
) -> LeReception:
    """Find and decode the packet best matching ``access_address`` in ``iq``.

    The RF channel is centred at ``offset_hz`` in ``iq``; carrier errors of roughly +/-150 kHz are estimated and removed.
    Carrier and symbol clock are taken to come from one oscillator, so the carrier error also corrects the symbol period (a
    17 ms LE Coded packet slips by more than a symbol at 100 ppm).
    For LE Coded pass either ``"S2"`` or ``"S8"``: the coding indicator of the packet decides. A limiter-discriminator
    receiver, a few dB less sensitive than a coherent one. ``threshold`` applies to the normalised sync
    correlation (default 0.65, or 0.35 for the longer LE Coded sync).
    """
    rate = LE_PHYS[phy]
    sps = sample_rate_hz / rate
    if sps != round(sps) or sps < 4:  # noqa: PLR2004
        raise ValueError("sample_rate_hz must be a multiple of the symbol rate, at least 4")
    sps = round(sps)
    x = np.asarray(iq, dtype=np.complex128)
    x = x * np.exp(-2j * np.pi * offset_hz * np.arange(x.size) / sample_rate_hz)

    def discriminate(samples: np.ndarray, cutoff_hz: float) -> tuple[np.ndarray, np.ndarray]:
        """Channel filter (two symbols each side, so the eye stays open) and instantaneous frequency in Hz."""
        out = fftconvolve(samples, firwin(4 * sps + 1, cutoff_hz, fs=sample_rate_hz), mode="same")
        return out, np.angle(out[1:] * np.conj(out[:-1])) * sample_rate_hz / (2 * np.pi)

    wide, freq = discriminate(x, 0.6 * rate + 150e3)
    sync = _sync_symbols(access_address, phy)
    reference = gfsk_frequency(sync, sps)
    if freq.size < reference.size + sps:
        return LeReception(detected=False)
    mean = reference.mean()
    centred = reference - mean
    ones = np.ones(reference.size)
    dot = correlate(freq, centred, mode="valid", method="fft")
    total = correlate(freq, ones, mode="valid", method="fft")
    square = correlate(freq**2, ones, mode="valid", method="fft")
    spread = np.maximum(square - total**2 / reference.size, 1e-3 * reference.size * rate**2 / 16)
    rho = dot / np.sqrt(spread * (centred @ centred))
    k = int(np.argmax(rho))
    if threshold is None:
        threshold = 0.35 if phy in ("S2", "S8") else 0.65
    if rho[k] < threshold:
        return LeReception(detected=False, correlation=float(rho[k]))
    shift = 0.0
    if 0 < k < rho.size - 1:
        a, b, c = rho[k - 1], rho[k], rho[k + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
    cfo = float(total[k] / reference.size - mean * dot[k] / (centred @ centred))
    start = k + float(shift)
    # Second pass: centred on the measured carrier, a tighter filter admits less noise.
    freq = discriminate(x * np.exp(-2j * np.pi * cfo * np.arange(x.size) / sample_rate_hz), 0.55 * rate)[1]
    smooth = np.convolve(freq, np.hanning(sps + 2)[1:-1] / np.hanning(sps + 2).sum(), mode="same")
    period = sps * (1.0 - cfo / _BAND_CENTRE_HZ)
    available = int((freq.size - start) // period)
    centres = start + (np.arange(available) + 0.5) * period - 0.5
    soft = np.interp(centres, np.arange(smooth.size), smooth)[sync.size :]
    power = float(np.mean(np.abs(wide[k : k + reference.size]) ** 2))
    found = {"detected": True, "start_sample": start, "cfo_hz": cfo, "power_w": power, "correlation": float(rho[k])}

    whiten = whitening_bits(channel, 8 * 258 + 24)
    coding, body_at = None, sync.size
    if phy in ("S2", "S8"):
        # The last three address bits seed the decoder's memory before the coding indicator and its termination.
        head = np.concatenate([2.0 * sync[80:] - 1.0, soft[:40]])
        if head.size < 37 * 8:
            return LeReception(**found)
        coding = "S2" if _decode_coded(head, "S8", 37, terminated=True)[32] else "S8"
        soft = soft[40:]
        body_at += 40
        step = 2 * (4 if coding == "S8" else 1)
        look = min(soft.size // step, 40)
        header_bits = _decode_coded(soft, coding, look, terminated=False)[:16]
    else:
        header_bits = (soft[:16] > 0).astype(np.uint8)
    if header_bits.size < 16:  # noqa: PLR2004
        return LeReception(coding=coding, **found)
    octets = _pdu_octets(bits_to_bytes(header_bits ^ whiten[:16]), access_address)
    count = 8 * octets + 24
    if coding is None:
        symbols, bits = count, (soft[:count] > 0).astype(np.uint8)
    else:
        symbols = (count + 3) * step
        bits = _decode_coded(soft, coding, count + 3, terminated=True)[:count] if soft.size >= symbols else soft[:0].astype(np.uint8)
    if bits.size < count:
        return LeReception(coding=coding, **found)
    bits = bits ^ whiten[:count]
    ok = bool(np.array_equal(crc24(bits[:-24], crc_init), bits[-24:]))
    return LeReception(crc_ok=ok, pdu=bits_to_bytes(bits[:-24]), coding=coding, cte_start_sample=start + (body_at + symbols) * period, **found)
