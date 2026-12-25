"""IEEE 802.15.4a/4z HRP UWB transmitter: packet structure, ternary chips and pulse-shaped complex baseband.

Covered: 499.2 MHz channels 5, 6, 8, 9; base mode with length-31 codes (15.6 MHz mean PRF) and length-127 codes
(62.4 MHz, which at 6.81 Mb/s is BPRF); HPRF with length-91 codes at 124.8 and 249.6 MHz mean PRF, K = 3 or K = 7;
STS packet configurations SP0-SP3. Not covered: 3.9 MHz mean PRF, the Viterbi-rate-1 modes, wideband channels 4/7/11/15,
802.15.4ab.

Chip-level output equals the IEEE P802.15-20-0002-01-004z BPRF/HPRF test vectors. The RMARKER is the peak of the pulse of
the first chip after the SFD, for every STS packet configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, upfirdn

from torchsig.protocols.uwb.codes import CHANNELS, CHIP_RATE_HZ, code_allowed, preamble_code, scrambler_bits, sfd_sequence
from torchsig.protocols.uwb.fec import K3_POLYS, K7_POLYS, bytes_to_bits, conv_encode, rs_encode, rs_encoded_bits, secded_parity
from torchsig.protocols.uwb.sts import sts_pulses
from torchsig.utils.dsp import srrc_taps

__all__ = ["HrpConfig", "SymbolMap", "UwbFrame", "emission_levels", "frame_chips", "frame_layout", "modulate", "phr_bits", "pulse_compliance", "pulse_taps", "sts_pulse_chips", "symbol_map"]

STS_GAP_CHIPS = 512
STS_UNIT_CHIPS = 512
PHR_BITS = 19
_PULSE_SPAN = 8  # chips each side
_PRF_BY_CODE_LEN = {31: 15.6, 127: 62.4, 91: 124.8}
_LEGACY_PSR = {16: (0, 0), 64: (0, 1), 1024: (1, 0), 4096: (1, 1)}  # PHR preamble-duration field
_HPRF_PSR = (16, 24, 32, 48, 64, 96, 128, 256)
_STS_SEGMENT_LENGTHS = (16, 32, 64, 128, 256)
# mean PRF -> (burst positions, hop positions); (mean PRF, rate) -> (chips per burst, PHR rate field)
_BPM_BURSTS = {15.6: (32, 8), 62.4: (8, 2)}
_BPM_RATES = {
    (15.6, 0.11): (128, (0, 0)),
    (15.6, 0.85): (16, (0, 1)),
    (15.6, 6.81): (2, (1, 0)),
    (62.4, 0.11): (512, (0, 0)),
    (62.4, 0.85): (64, (0, 1)),
    (62.4, 6.81): (8, (1, 0)),
    (62.4, 27.24): (2, (1, 1)),
}
_HPRF_BURST = {124.8: (8, 2, 32), 249.6: (4, 1, 8)}  # pulses per burst, pulse spacing, burst slot (chips)
# Amplitude of the two symbol halves for coded pair 2*g0 + g1.
_BPM_AMPLITUDES = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int8)
_HPRF_K3_AMPLITUDES = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], dtype=np.int8)
_HPRF_K7_AMPLITUDES = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.int8)
_MAX_PSDU_BASE, _MAX_PSDU_HPRF, _MAX_PSDU_HPRF_GAP = 127, 4095, 1023
_K7 = 7


@dataclass(frozen=True)
class HrpConfig:
    """One HRP packet format. The preamble code length selects the mode (31: 15.6 MHz, 127: 62.4 MHz, 91: HPRF).

    ``data_rate_mbps`` applies to base modes only; HPRF rates follow from ``mean_prf_mhz`` and ``constraint_length``.
    ``sts_segment_length`` is in units of 512 chips. ``sts_extra_gap`` (4-chip units) and ``sts_gap_index`` apply to SP2.
    """

    channel: int = 9
    code_index: int = 9
    psr: int = 64
    sfd: int | str = 2
    data_rate_mbps: float = 6.81
    phr_rate_mbps: float | None = None
    mean_prf_mhz: float | None = None
    constraint_length: int = 3
    ranging: bool = True
    sts_config: int = 0
    sts_segments: int = 1
    sts_segment_length: int = 64
    sts_key: bytes = bytes(16)
    sts_v: bytes = bytes(16)
    sts_extra_gap: int = 0
    sts_gap_index: int = 0
    delta_l: int | None = None

    def __post_init__(self) -> None:
        """Resolve defaults and reject combinations the standard does not define."""
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {sorted(CHANNELS)}, got {self.channel}")
        code_len = preamble_code(self.code_index).size
        if not code_allowed(self.code_index, self.channel):
            raise ValueError(f"preamble code {self.code_index} is not assigned to channel {self.channel}")
        sfd_sequence(self.sfd)
        prf = self.mean_prf_mhz or _PRF_BY_CODE_LEN[code_len]
        object.__setattr__(self, "mean_prf_mhz", prf)
        if self.hprf:
            if prf not in _HPRF_BURST or self.psr not in _HPRF_PSR or self.constraint_length not in (3, 7) or self.sfd == "long":
                raise ValueError(f"HPRF needs mean PRF 124.8/249.6 MHz, PSR in {_HPRF_PSR}, K of 3 or 7 and SFD 0-4")
        else:
            if prf != _PRF_BY_CODE_LEN[code_len] or self.constraint_length != 3:  # noqa: PLR2004
                raise ValueError(f"length-{code_len} codes use {_PRF_BY_CODE_LEN[code_len]} MHz mean PRF and K = 3")
            if self.psr not in _LEGACY_PSR:
                raise ValueError(f"PSR must be one of {sorted(_LEGACY_PSR)}")
            default_phr = 0.11 if self.data_rate_mbps == 0.11 else 0.85  # noqa: PLR2004
            object.__setattr__(self, "phr_rate_mbps", self.phr_rate_mbps or default_phr)
            if (prf, self.data_rate_mbps) not in _BPM_RATES or (prf, self.phr_rate_mbps) not in _BPM_RATES:
                raise ValueError(f"unsupported data/PHR rate {self.data_rate_mbps}/{self.phr_rate_mbps} Mb/s at {prf} MHz mean PRF")
        spreads = (16, 64) if code_len == 31 else (4,)  # noqa: PLR2004
        object.__setattr__(self, "delta_l", self.delta_l or spreads[0])
        if self.delta_l not in spreads:
            raise ValueError(f"delta_l must be one of {spreads} for length-{code_len} codes")
        if self.sts_config not in (0, 1, 2, 3) or self.sts_segments not in (1, 2, 3, 4) or self.sts_segment_length not in _STS_SEGMENT_LENGTHS:
            raise ValueError("sts_config is 0-3, sts_segments 1-4, sts_segment_length 16/32/64/128/256")
        if self.sts_config and code_len == 31:  # noqa: PLR2004
            raise ValueError("an STS needs a length-127 or length-91 preamble code")
        if self.sts_config and not self.hprf and (self.sts_segments, self.sts_segment_length) != (1, 64):
            raise ValueError("BPRF uses one STS segment of 64 x 512 chips")
        if len(self.sts_key) != 16 or len(self.sts_v) != 16:  # noqa: PLR2004
            raise ValueError("sts_key and sts_v must be 16 bytes")
        if (self.sts_extra_gap or self.sts_gap_index) and self.sts_config != 2:  # noqa: PLR2004
            raise ValueError("STS gap parameters apply to SP2 only")
        if not 0 <= self.sts_extra_gap <= 127 or not 0 <= self.sts_gap_index <= 3 or (self.sts_gap_index and not self.hprf):  # noqa: PLR2004
            raise ValueError("sts_extra_gap is 0-127 (x4 chips); sts_gap_index is 0-3 and HPRF only")

    @property
    def hprf(self) -> bool:
        """True for the length-91-code HPRF modes."""
        return preamble_code(self.code_index).size == 91  # noqa: PLR2004

    @property
    def center_hz(self) -> float:
        """Channel centre frequency."""
        return CHANNELS[self.channel].center_hz

    @property
    def sts_spread(self) -> int:
        """Chips per STS pulse: 4 in HPRF, 8 in BPRF."""
        return 4 if self.hprf else 8

    @property
    def pulses_per_segment(self) -> int:
        """STS pulses in one segment."""
        return self.sts_segment_length * STS_UNIT_CHIPS // self.sts_spread

    def preamble_symbol(self) -> np.ndarray:
        """One spread preamble symbol (code with ``delta_l - 1`` zeros after each element)."""
        code = preamble_code(self.code_index)
        symbol = np.zeros(code.size * int(self.delta_l or 1), dtype=np.int8)
        symbol[:: self.delta_l] = code
        return symbol


@dataclass(frozen=True)
class SymbolMap:
    """Pulse positions of ``n`` data symbols: ``chip`` and scrambler ``polarity`` are ``(n, 2 halves, pulses)``.

    A symbol with coded pair ``2*g0 + g1`` radiates ``amplitudes[pair, half] * polarity`` at ``chip``.
    """

    chip: np.ndarray
    polarity: np.ndarray
    amplitudes: np.ndarray


@dataclass(frozen=True)
class UwbFrame:
    """Modulated packet: unit mean-power complex64 ``iq``; ``rmarker_sample`` indexes the RMARKER pulse peak in ``iq``."""

    iq: np.ndarray
    sample_rate_hz: float
    rmarker_sample: int
    chips: np.ndarray
    layout: dict[str, tuple[int, int]]


def _phr_info(config: HrpConfig, psdu_len: int) -> list[int]:
    if config.hprf:
        field = config.sts_gap_index << 10 | psdu_len  # A1 A0 carry the STS gap index or length bits 11 and 10
        return [*((field >> (11 - i)) & 1 for i in range(12)), int(config.ranging)]
    rate = _BPM_RATES[config.mean_prf_mhz, config.data_rate_mbps][1]
    return [*rate, *((psdu_len >> (6 - i)) & 1 for i in range(7)), int(config.ranging), 0, *_LEGACY_PSR[config.psr]]


def phr_bits(config: HrpConfig, psdu_len: int) -> np.ndarray:
    """19-bit PHR: rate/length/ranging/preamble fields (base) or A1, A0, length, ranging (HPRF), plus SECDED.

    A1/A0 hold the STS gap index when it is non-zero, otherwise PSDU length bits 11 and 10.
    """
    limit = _MAX_PSDU_BASE if not config.hprf else _MAX_PSDU_HPRF_GAP if config.sts_gap_index else _MAX_PSDU_HPRF
    if not 0 <= psdu_len <= limit:
        raise ValueError(f"PSDU length must be 0-{limit} octets")
    info = np.array(_phr_info(config, psdu_len), dtype=np.uint8)
    return np.concatenate([info, secded_parity(info)])


def _symbol_counts(config: HrpConfig, psdu_len: int) -> tuple[int, int]:
    """(PHR symbols, PSDU symbols)."""
    if config.constraint_length == _K7:
        return PHR_BITS + 6, 8 * psdu_len + 6
    return PHR_BITS + 2, rs_encoded_bits(8 * psdu_len)


def _symbol_chips(config: HrpConfig, *, phr: bool) -> tuple[int, int]:
    """(chips per symbol, pulses per symbol half)."""
    if config.hprf:
        pulses, _, slot = _HPRF_BURST[config.mean_prf_mhz]
        repeat = 2 if phr and config.constraint_length == 3 else 1  # noqa: PLR2004
        return 2 * slot * repeat, pulses * repeat
    n_cpb = _BPM_RATES[config.mean_prf_mhz, config.phr_rate_mbps if phr else config.data_rate_mbps][0]
    return _BPM_BURSTS[config.mean_prf_mhz][0] * n_cpb, n_cpb


def frame_layout(config: HrpConfig, psdu_len: int = 0) -> dict[str, tuple[int, int]]:
    """Half-open chip ranges of the fields ``sync, sfd, sts, phr, psdu`` (absent fields omitted).

    ``sts`` includes its leading 512-chip gap and, in SP1, the gap before the PHR. The silent gap the standard draws after
    a trailing STS (SP2, SP3) carries nothing and is not included.
    """
    symbol = preamble_code(config.code_index).size * int(config.delta_l or 1)
    out, pos = {}, 0

    def add(name: str, chips: int) -> None:
        nonlocal pos
        if chips:
            out[name] = (pos, pos + chips)
            pos += chips

    sts = config.sts_segments * (STS_GAP_CHIPS + config.sts_segment_length * STS_UNIT_CHIPS)
    add("sync", config.psr * symbol)
    add("sfd", sfd_sequence(config.sfd).size * symbol)
    if config.sts_config in (1, 3):
        add("sts", sts + (STS_GAP_CHIPS if config.sts_config == 1 else 0))
    if config.sts_config != 3:  # noqa: PLR2004
        n_phr, n_psdu = _symbol_counts(config, psdu_len)
        add("phr", n_phr * _symbol_chips(config, phr=True)[0])
        add("psdu", n_psdu * _symbol_chips(config, phr=False)[0])
    if config.sts_config == 2:  # noqa: PLR2004
        add("sts", 4 * config.sts_extra_gap + sts)
    return out


def sts_pulse_chips(config: HrpConfig, layout: dict[str, tuple[int, int]]) -> np.ndarray:
    """Chip index of every STS pulse, ``(segments, pulses_per_segment)``."""
    extra = 4 * config.sts_extra_gap if config.sts_config == 2 else 0  # noqa: PLR2004
    first = layout["sts"][0] + extra + STS_GAP_CHIPS
    step = STS_GAP_CHIPS + config.sts_segment_length * STS_UNIT_CHIPS
    return first + step * np.arange(config.sts_segments)[:, None] + config.sts_spread * np.arange(config.pulses_per_segment)[None, :]


def symbol_map(config: HrpConfig, layout: dict[str, tuple[int, int]], field: str) -> SymbolMap:
    """Pulse positions and scrambling of the ``"phr"`` or ``"psdu"`` symbols (16.3.1, 16.3.2, 16.3.4)."""
    is_phr = field == "phr"
    chips, pulses = _symbol_chips(config, phr=is_phr)
    start, stop = layout[field]
    n = (stop - start) // chips
    first = start + chips * np.arange(n)[:, None, None]
    phr_chips, phr_pulses = _symbol_chips(config, phr=True)
    n_phr = (layout["phr"][1] - layout["phr"][0]) // phr_chips
    if config.hprf:
        per_burst, spacing, slot = _HPRF_BURST[config.mean_prf_mhz]
        half = np.arange(2)[None, :, None]
        p = np.arange(pulses)[None, None, :]
        rep, idx = p // per_burst, p % per_burst  # a repeated PHR symbol interleaves its halves: 0, 1, 0, 1
        seq = (2 * rep + half) * per_burst + idx
        base = 0 if is_phr else n_phr * 2 * phr_pulses
        bit = base + 2 * pulses * np.arange(n)[:, None, None] + seq
        chip = first + (2 * rep + half) * slot + idx * spacing
        amplitudes = _HPRF_K3_AMPLITUDES if config.constraint_length != _K7 else _HPRF_K7_AMPLITUDES
    else:
        n_hop = _BPM_BURSTS[config.mean_prf_mhz][1]
        base = 0 if is_phr else n_phr * phr_pulses
        offset = base + pulses * np.arange(n)
        weights = 1 << np.arange(n_hop.bit_length() - 1)
        scr = scrambler_bits(config.code_index, base + pulses * n + 16)
        hop = scr[offset[:, None] + np.arange(weights.size)] @ weights
        bit = np.broadcast_to(offset[:, None, None] + np.arange(pulses), (n, 2, pulses))
        chip = first + (chips // 2) * np.arange(2)[None, :, None] + pulses * hop[:, None, None] + np.arange(pulses)
        amplitudes = _BPM_AMPLITUDES
    scr = scrambler_bits(config.code_index, int(bit.max()) + 1)
    return SymbolMap(chip, 1 - 2 * scr[bit].astype(np.int8), amplitudes)


def _coded_pairs(config: HrpConfig, psdu: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Coded pair index ``2*g0 + g1`` for each PHR and PSDU symbol."""
    header, payload = phr_bits(config, len(psdu)), bytes_to_bits(psdu)
    if config.constraint_length == _K7:
        tail = np.zeros(_K7 - 1, dtype=np.uint8)
        parts = [conv_encode(np.concatenate([b, tail]), K7_POLYS, _K7) for b in (header, payload)]
        return tuple(2 * a + b for a, b in parts)
    g0, g1 = conv_encode(np.concatenate([header, rs_encode(payload), np.zeros(2, dtype=np.uint8)]), K3_POLYS, 3)
    pairs = 2 * g0 + g1
    return pairs[: PHR_BITS + 2], pairs[PHR_BITS + 2 :]


def frame_chips(config: HrpConfig, psdu: bytes = b"") -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Ternary chips (int8, 499.2 MHz) of one packet and its field layout. ``psdu`` must include any FCS."""
    if config.sts_config == 3 and psdu:  # noqa: PLR2004
        raise ValueError("SP3 packets carry no PSDU")
    layout = frame_layout(config, len(psdu))
    chips = np.zeros(max(stop for _, stop in layout.values()), dtype=np.int8)
    symbol = config.preamble_symbol()
    pattern = np.concatenate([np.ones(config.psr, dtype=np.int8), sfd_sequence(config.sfd)])
    chips[: layout["sfd"][1]] = np.kron(pattern, symbol)
    if "phr" in layout:
        for field, pairs in zip(("phr", "psdu"), _coded_pairs(config, psdu), strict=True):
            if field in layout:
                m = symbol_map(config, layout, field)
                chips[m.chip] = m.polarity * m.amplitudes[pairs][:, :, None]
    if "sts" in layout:
        where = sts_pulse_chips(config, layout)
        chips[where.ravel()] = sts_pulses(config.sts_key, config.sts_v, where.size)
    return chips, layout


def pulse_taps(osr: int) -> np.ndarray:
    """Unit-energy root-raised-cosine reference pulse, roll-off 0.5, Tp = 1 chip (16.4.4), ``osr`` samples per chip."""
    if osr < 2:  # noqa: PLR2004
        raise ValueError("osr must be at least 2: the pulse occupies 749 MHz")
    return srrc_taps(osr, _PULSE_SPAN, 0.5) / np.sqrt(osr)


def modulate(config: HrpConfig, psdu: bytes = b"", *, osr: int = 2) -> UwbFrame:
    """Pulse-shaped packet at ``osr * 499.2 MHz``. Set ``tx_power_w`` from :func:`emission_levels` for legal levels."""
    chips, layout = frame_chips(config, psdu)
    taps = pulse_taps(osr)
    iq = upfirdn(taps, chips.astype(np.float64), up=osr)
    iq = (iq / np.sqrt(np.mean(iq**2))).astype(np.complex64)
    return UwbFrame(iq, osr * CHIP_RATE_HZ, (taps.size - 1) // 2 + layout["sfd"][1] * osr, chips, layout)


def pulse_compliance(taps: np.ndarray, osr: int) -> dict[str, float | bool]:
    """Transmit pulse checks of 802.15.4 16.4.4 and 16.4.5 for a real or complex pulse at ``osr`` samples per chip.

    Cross-correlation with the reference pulse: main lobe at or above 0.8 for at least 0.5 ns, side lobes at most 0.3.
    Spectrum: below -10 dBr for 0.65/Tp < abs(f) < 0.8/Tp and below -18 dBr beyond.
    """
    fine, nfft = 32, 1 << 14
    up = fine * osr
    spec = np.fft.fft(taps, nfft)
    f = np.fft.fftfreq(nfft, 1.0 / osr)  # cycles per chip
    dbr = 20 * np.log10(np.maximum(np.abs(spec) / np.abs(spec).max(), 1e-12))
    af = np.abs(f)
    transition = float(dbr[(af > 0.65) & (af < 0.8)].max())  # noqa: PLR2004
    stop = float(dbr[af >= 0.8].max())  # noqa: PLR2004
    cross = spec * np.conj(np.fft.fft(pulse_taps(osr), nfft))
    padded = np.zeros(nfft * fine, dtype=np.complex128)
    padded[: nfft // 2], padded[-nfft // 2 :] = cross[: nfft // 2], cross[-nfft // 2 :]
    phi = np.abs(np.fft.fftshift(np.fft.ifft(padded))) * fine / np.linalg.norm(taps)
    peak = int(np.argmax(phi))
    below = np.flatnonzero(phi < 0.8)  # noqa: PLR2004
    width_chips = 0.0 if phi[peak] < 0.8 else (below[below > peak].min() - below[below < peak].max() - 1) / up  # noqa: PLR2004
    side = [float(phi[i]) for i in find_peaks(phi, height=1e-3)[0] if i != peak]
    width_ns = width_chips / CHIP_RATE_HZ * 1e9
    result = {"peak": float(phi[peak]), "main_lobe_ns": float(width_ns), "side_lobe": max(side, default=0.0), "transition_dbr": transition, "stop_dbr": stop}
    result["compliant"] = bool(width_ns >= 0.5 and result["side_lobe"] <= 0.3 and transition < -10.0 and stop < -18.0)  # noqa: PLR2004
    return result


def emission_levels(iq: np.ndarray, sample_rate_hz: float, eirp_dbm: float = 0.0, *, period_s: float = 1e-3) -> dict[str, float]:
    """Regulatory emission levels of one burst per ``period_s`` whose mean power while on is ``eirp_dbm``.

    ``mean_dbm_mhz`` is the largest RMS power in any 1 MHz averaged over 1 ms (limit -41.3 dBm/MHz) and ``peak_dbm_50mhz``
    the largest envelope power in a 50 MHz filter centred on the strongest frequency (limit 0 dBm): FCC 47 CFR 15.519 and
    ETSI EN 302 065-1. ``max_eirp_dbm`` is the highest ``eirp_dbm`` meeting both.
    """
    window_s = 1e-3
    x = np.asarray(iq, dtype=np.complex128)
    x = x * np.sqrt(1e-3 * 10 ** (eirp_dbm / 10) / np.mean(np.abs(x) ** 2))
    size = round(window_s * sample_rate_hz)
    repeats = max(1.0, window_s / period_s)
    mean_w = 0.0

    def band_sums(power: np.ndarray, width: int) -> np.ndarray:
        """Circular sums over ``width`` consecutive bins, starting at each bin."""
        total = np.cumsum(np.concatenate([[0.0], power, power[:width]]))
        return total[width:-1] - total[: -width - 1]

    for a in range(0, x.size, size):
        seg = x[a : a + size]
        esd = np.abs(np.fft.fft(seg)) ** 2 / (seg.size * sample_rate_hz)  # joules per bin
        in_1mhz = band_sums(esd, min(max(1, round(1e6 * seg.size / sample_rate_hz)), seg.size))
        mean_w = max(mean_w, float(in_1mhz.max()) * repeats / window_s)
    spec, freq = np.fft.fft(x), np.fft.fftfreq(x.size, 1.0 / sample_rate_hz)
    width = min(max(1, round(50e6 * x.size / sample_rate_hz)), x.size)
    f0 = freq[(int(np.argmax(band_sums(np.abs(spec) ** 2, width))) + width // 2) % x.size]
    peak_w = float(np.max(np.abs(np.fft.ifft(np.where(np.abs(freq - f0) <= 25e6, spec, 0))) ** 2))  # noqa: PLR2004
    out = {"mean_dbm_mhz": 10 * np.log10(mean_w * 1e3), "peak_dbm_50mhz": 10 * np.log10(peak_w * 1e3)}
    out["max_eirp_dbm"] = eirp_dbm + min(-41.3 - out["mean_dbm_mhz"], -out["peak_dbm_50mhz"])
    return out
