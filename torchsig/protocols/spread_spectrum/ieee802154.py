"""IEEE 802.15.4 2.4 GHz O-QPSK physical layer: 250 kbit/s, 32-chip quasi-orthogonal words at 2 Mchip/s.

Chip words follow IEEE Std 802.15.4-2006 table 24. They are generated from the first row by the structure the standard
gives them (4-chip rotations, and inversion of the odd chips for symbols 8 to 15). The table in
``torchsig.signals.builders.zigbee`` differs from the standard, so it is not reused here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from torchsig.protocols.spread_spectrum.codes import bipolar
from torchsig.protocols.spread_spectrum.dsss import DsssWaveform, bytes_to_bits
from torchsig.protocols.spread_spectrum.dsss_receiver import acquire, chip_matched_filter, sample_at

__all__ = ["CHIP_WORDS_802154", "Packet802154", "crc16_802154", "demodulate_802154", "modulate_802154"]

_WORD0 = np.array([int(b) for b in "11011001110000110101001000101110"], dtype=np.uint8)
CHIP_WORDS_802154 = np.stack([np.roll(_WORD0, 4 * k) for k in range(8)] + [np.roll(_WORD0, 4 * k) ^ (np.arange(32) & 1).astype(np.uint8) for k in range(8)])
_RAIL_RATE_HZ = 1.0e6
_SYMBOL_S = 16e-6
_SHR = bytes([0, 0, 0, 0, 0xA7])
_MAX_PSDU = 127
_LOBE = {"pulse": "half_sine"}


def crc16_802154(data: bytes) -> int:
    """MAC frame check sequence (7.2.1.9): ``x^16 + x^12 + x^5 + 1``, zero preset, LSB first (check value 0x2189)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc


def _nibbles(data: bytes) -> np.ndarray:
    return np.sum(bytes_to_bits(data, lsb_first=True).reshape(-1, 4) << np.arange(4), axis=1)


def _rail_chips(symbols: np.ndarray) -> np.ndarray:
    """Even chips on I, odd chips on Q, chip 1 -> positive half sine."""
    c = -bipolar(CHIP_WORDS_802154[symbols].reshape(-1))
    return (c[0::2] + 1j * c[1::2]) / np.sqrt(2.0)


def modulate_802154(mpdu: bytes, sample_rate_hz: float, **waveform_args: float) -> DsssWaveform:
    """PPDU (4-byte preamble, SFD 0xA7, length, MPDU, 16-bit FCS) as a constant-envelope O-QPSK waveform."""
    psdu = mpdu + crc16_802154(mpdu).to_bytes(2, "little")
    if len(psdu) > _MAX_PSDU:
        raise ValueError(f"MPDU must be at most {_MAX_PSDU - 2} octets")
    chips = _rail_chips(_nibbles(_SHR + bytes([len(psdu)]) + psdu))
    return DsssWaveform(chips, _RAIL_RATE_HZ, sample_rate_hz, offset_quadrature=True, **_LOBE, **waveform_args)


@dataclass(frozen=True)
class Packet802154:
    """Decoded PPDU; ``start_s`` is the leading edge of the first preamble chip."""

    mpdu: bytes
    fcs_ok: bool
    start_s: float
    cfo_hz: float


def demodulate_802154(iq: np.ndarray, sample_rate_hz: float, *, max_cfo_hz: float = 200e3, pfa: float = 1e-4) -> Packet802154 | None:
    """Acquire the synchronisation header, then take non-coherent maximum-correlation symbol decisions."""
    fs = float(sample_rate_hz)
    template = DsssWaveform(_rail_chips(_nibbles(_SHR)), _RAIL_RATE_HZ, fs, offset_quadrature=True, **_LOBE)
    step = 0.6 / _SYMBOL_S
    k = int(np.ceil(max_cfo_hz / step))
    coarse = acquire(iq, template, step * np.arange(-k, k + 1), num_blocks=10, pfa=pfa)
    if not coarse.detected:
        return None
    first = max(0, int((coarse.delay_s - 2e-6) * fs))
    window = np.asarray(iq)[first : int((coarse.delay_s + 2e-6 + template.duration_s) * fs) + 2]
    if window.size < round(template.duration_s * fs):
        return None
    fine = acquire(window, template, coarse.doppler_hz + np.arange(-14, 15) / (3.0 * template.duration_s))
    start = fine.delay_s + first / fs
    y = chip_matched_filter(iq, fs, _RAIL_RATE_HZ, **_LOBE)
    num = int((len(iq) / fs - start) / _SYMBOL_S)
    if num <= 12:  # noqa: PLR2004
        return None
    t = start + np.arange(16 * num) / _RAIL_RATE_HZ
    # rotate each matched-filter output to the carrier phase at its own instant (half-sine centre is 0.5 us later)
    rot = np.exp(-2j * np.pi * fine.doppler_hz * t)
    i_rail = (sample_at(y, t * fs) * rot).reshape(num, 16)
    q_rail = (sample_at(y, (t + 0.5e-6) * fs) * rot * np.exp(-1j * np.pi * fine.doppler_hz * 1e-6)).reshape(num, 16)
    words = _rail_chips(np.arange(16)).reshape(16, 16)
    # each rail leaks the other rail's chips in quadrature; one common phase per word makes the metric coherent
    metric = np.abs(i_rail @ words.real.T - 1j * (q_rail @ words.imag.T))
    sym = np.argmax(metric, axis=1).astype(np.uint8)
    if not np.array_equal(sym[:10], _nibbles(_SHR)):
        return None
    octets = sym[0::2][: num // 2] | (sym[1::2] << 4)
    length = int(octets[5]) & 0x7F
    if length < 2 or octets.size < 6 + length:  # noqa: PLR2004
        return None
    psdu = octets[6 : 6 + length].tobytes()
    return Packet802154(psdu[:-2], crc16_802154(psdu[:-2]) == int.from_bytes(psdu[-2:], "little"), start, fine.doppler_hz)
