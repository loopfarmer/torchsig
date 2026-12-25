"""Coded LoRa Chirp Spread Spectrum (CSS) PHY emitter and dechirp+FEC decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.resampler import apply_sfo_ppm
from torchsig.sessions.schemas import EventRecord

__all__ = [
    "LORA_CARRIER_HZ",
    "LoRaCSSEmitter",
    "LoRaConfig",
    "decode_lora_frame",
    "encode_lora_symbols",
    "is_ldro_enabled",
]

LORA_CARRIER_HZ = 915_000_000.0
_LDRO_MIN_SYM_DUR_S = 0.016 - 1e-12
_DEFAULT_PAYLOAD = b"TORCHSIG_LORA"
_SF_MIN = 7
_SF_MAX = 12
_CR_MIN = 1
_CR_MAX = 4
_CR_FEC_MIN = 3
_MAX_PAYLOAD_BYTES = 250
_SYN_D0 = 0b101
_SYN_D1 = 0b111
_SYN_D2 = 0b011
_SYN_D3 = 0b110
_LFSR_POLY_MSB_MASK = 0xFF
_MIN_HEADER_NIBBLES = 5
_MAGIC_HEADER_CHECK = 0x1021
_TWO_BYTES = 2
_BITS_PER_BYTE = 8


def _crc16_ccitt(data: bytes) -> int:
    """Standard Semtech LoRa payload CRC-16."""
    if not data:
        return 0
    if len(data) == 1:
        return int(data[0])
    crc = 0x0000
    for byte in data[:-_TWO_BYTES]:
        for bit_idx in range(7, -1, -1):
            bit = (int(byte) >> bit_idx) & 1
            c15 = (crc >> 15) & 1
            crc = ((crc << 1) ^ (_MAGIC_HEADER_CHECK if (c15 ^ bit) else 0)) & 0xFFFF
    return crc ^ (int(data[-1]) | (int(data[-2]) << _BITS_PER_BYTE))


def _whitening_bytes(length: int) -> bytes:
    """Semtech SX127x 8-bit LFSR whitening sequence (`x^8 + x^6 + x^5 + x^4 + 1`, init `0xFF`)."""
    reg = _LFSR_POLY_MSB_MASK
    out = bytearray(length)
    for idx in range(length):
        out[idx] = reg
        new_bit = ((reg >> 7) ^ (reg >> 5) ^ (reg >> 4) ^ (reg >> 3)) & 1
        reg = ((reg << 1) | new_bit) & 0xFF
    return bytes(out)


def _gray_encode(val: int) -> int:
    return val ^ (val >> 1)


def _gray_decode(val: int) -> int:
    out = val
    shift = 1
    while (val >> shift) > 0:
        out ^= val >> shift
        shift += 1
    return out


def _header_nibbles(pay_len: int, cr: int, *, has_crc: bool = True) -> list[int]:
    """Build Semtech 5-nibble explicit PHY header `[len_hi, len_lo, cr_crc, csum_hi, csum_lo]`."""
    n0 = (pay_len >> 4) & 0xF
    n1 = pay_len & 0xF
    n2 = ((cr & 0x7) << 1) | (1 if has_crc else 0)
    c4 = ((n0 >> 3) ^ (n0 >> 2) ^ (n0 >> 1) ^ n0) & 1
    c3 = ((n0 >> 3) ^ (n1 >> 3) ^ (n1 >> 2) ^ (n1 >> 1) ^ n2) & 1
    c2 = ((n0 >> 2) ^ (n1 >> 3) ^ n1 ^ (n2 >> 3) ^ (n2 >> 1)) & 1
    c1 = ((n0 >> 1) ^ (n1 >> 2) ^ n1 ^ (n2 >> 2) ^ (n2 >> 1) ^ n2) & 1
    c0 = (n0 ^ (n1 >> 1) ^ (n2 >> 3) ^ (n2 >> 2) ^ (n2 >> 1) ^ n2) & 1
    return [n0, n1, n2, c4, (c3 << 3) | (c2 << 2) | (c1 << 1) | c0]


def _hamming_encode_nibble(nibble: int, cr: int) -> int:
    """Encode 4-bit nibble using Semtech / `gr-lora_sdr` MSB-reversed Hamming `(4, 4+cr)`."""
    d0 = (nibble >> 0) & 1
    d1 = (nibble >> 1) & 1
    d2 = (nibble >> 2) & 1
    d3 = (nibble >> 3) & 1
    rev4 = (d0 << 3) | (d1 << 2) | (d2 << 1) | d3
    p0 = d0 ^ d1 ^ d2
    p1 = d1 ^ d2 ^ d3
    p2 = d0 ^ d1 ^ d3
    p3 = d0 ^ d2 ^ d3
    p4 = d0 ^ d1 ^ d2 ^ d3
    if cr == 1:
        return (rev4 << 1) | p4
    if cr == _TWO_BYTES:
        return (rev4 << 2) | (p0 << 1) | p1
    if cr == _CR_FEC_MIN:
        return (rev4 << 3) | (p0 << 2) | (p1 << 1) | p2
    return (rev4 << 4) | (p0 << 3) | (p1 << 2) | (p2 << 1) | p3


def _hamming_decode_codeword(cw: int, cr: int) -> int:
    """Decode `4 + cr` Semtech codeword back into 4-bit nibble (1-bit correction for `cr >= 3`)."""
    d0 = (cw >> (cr + 3)) & 1
    d1 = (cw >> (cr + 2)) & 1
    d2 = (cw >> (cr + 1)) & 1
    d3 = (cw >> cr) & 1
    if cr >= _CR_FEC_MIN:
        p0 = (cw >> (cr - 1)) & 1
        p1 = (cw >> (cr - 2)) & 1
        p2 = (cw >> (cr - 3)) & 1
        s0 = p0 ^ d0 ^ d1 ^ d2
        s1 = p1 ^ d1 ^ d2 ^ d3
        s2 = p2 ^ d0 ^ d1 ^ d3
        syn = (s2 << 2) | (s1 << 1) | s0
        if syn == _SYN_D0:
            d0 ^= 1
        elif syn == _SYN_D1:
            d1 ^= 1
        elif syn == _SYN_D2:
            d2 ^= 1
        elif syn == _SYN_D3:
            d3 ^= 1
    return (d3 << 3) | (d2 << 2) | (d1 << 1) | d0


def _diagonal_interleave(codewords: list[int], sf_eff: int, rdd: int, *, is_header: bool = False) -> list[int]:
    """Semtech / `gr-lora_sdr` diagonal bit-interleaver mapping `sf_eff` codewords to `rdd` symbols."""
    out_syms: list[int] = []
    for base in range(0, len(codewords), sf_eff):
        block = list(codewords[base : base + sf_eff])
        while len(block) < sf_eff:
            block.append(0)
        for row_i in range(rdd):
            sym = 0
            for col_j in range(sf_eff):
                bit = (block[col_j] >> (rdd - 1 - row_i)) & 1
                sym |= bit << ((col_j - row_i) % sf_eff)
            if is_header:
                sym <<= 2
            out_syms.append(sym)
    return out_syms


def _diagonal_deinterleave(syms: list[int], sf_eff: int, rdd: int, *, is_header: bool = False) -> list[int]:
    """Inverse Semtech / `gr-lora_sdr` diagonal interleaver recovering `sf_eff` codewords per `rdd` symbols."""
    out_cws: list[int] = []
    for base in range(0, len(syms), rdd):
        block = syms[base : base + rdd]
        if len(block) < rdd:
            break
        cws = [0] * sf_eff
        for row_i in range(rdd):
            sym = (block[row_i] >> 2) if is_header else block[row_i]
            for col_j in range(sf_eff):
                bit = (sym >> ((col_j - row_i) % sf_eff)) & 1
                cws[col_j] |= bit << (rdd - 1 - row_i)
        out_cws.extend(cws)
    return out_cws


def is_ldro_enabled(sf: int, bw_hz: float, override: bool | None = None) -> bool:
    """Resolve Semtech Low Data Rate Optimize (auto-enabled when T_sym >= 16 ms, e.g. SF11/12 @ 125 kHz)."""
    if override is not None:
        return bool(override)
    return (float(1 << int(sf)) / float(bw_hz)) >= _LDRO_MIN_SYM_DUR_S


def encode_lora_symbols(
    payload: bytes,
    *,
    sf: int = 7,
    cr: int = 2,
    header_cr: int = 4,
    low_data_rate_optimize: bool = False,
    implicit_header: bool = False,
    has_crc: bool = True,
) -> tuple[list[int], int]:
    """Encode Semtech / `gr-lora_sdr` LoRa CSS symbol indices (`0 .. 2^SF - 1`) with optional LDRO/implicit/CRC."""
    if not (_SF_MIN <= sf <= _SF_MAX):
        raise ValueError(f"Unsupported spreading factor SF={sf}; expected 7..12")
    if not (_CR_MIN <= cr <= _CR_MAX):
        raise ValueError(f"Unsupported coding rate CR={cr}; expected 1..4")
    if len(payload) > _MAX_PAYLOAD_BYTES:
        raise ValueError("LoRa payload exceeds 250 bytes")

    white = _whitening_bytes(len(payload))
    whitened = bytes(a ^ b for a, b in zip(payload, white, strict=True))
    nibs: list[int] = [] if implicit_header else _header_nibbles(len(payload), cr, has_crc=has_crc)
    for byte in whitened:
        nibs.append(byte & 0xF)
        nibs.append((byte >> 4) & 0xF)
    if has_crc:
        crc = _crc16_ccitt(payload)
        nibs.extend([(crc >> 0) & 0xF, (crc >> 4) & 0xF, (crc >> 8) & 0xF, (crc >> 12) & 0xF])

    pay_sf = (sf - 2) if low_data_rate_optimize else sf
    syms_int: list[int] = []
    n_hdr_syms = 0
    if implicit_header:
        rem = list(nibs)
    else:
        hdr_sf = sf - 2
        hdr_nibs = [nibs[idx] if idx < len(nibs) else 0 for idx in range(hdr_sf)]
        hdr_cws = [_hamming_encode_nibble(nib, header_cr) for nib in hdr_nibs]
        syms_int.extend(_diagonal_interleave(hdr_cws, hdr_sf, 4 + header_cr, is_header=True))
        n_hdr_syms = len(syms_int)
        rem = list(nibs[hdr_sf:])

    while len(rem) % pay_sf != 0:
        rem.append(0)
    if rem:
        pay_cws = [_hamming_encode_nibble(nib, cr) for nib in rem]
        syms_int.extend(_diagonal_interleave(pay_cws, pay_sf, 4 + cr, is_header=bool(low_data_rate_optimize)))

    n_fft = 1 << int(sf)
    syms = [(_gray_decode(sym) + 1) % n_fft for sym in syms_int]
    return syms, n_hdr_syms


def _chirp_symbol(sym: int, *, n_fft: int, sps: int, down: bool = False) -> np.ndarray:
    """Generate one complex baseband CSS chirp of `n_fft * sps` samples."""
    m = n_fft * sps
    t = np.arange(m, dtype=np.float64) / float(sps)
    s_mod = float(sym % n_fft)
    t_wrap = float(n_fft) - s_mod
    sign = -1.0 if down else 1.0
    phase = np.empty(m, dtype=np.float64)
    mask = t < t_wrap
    f0 = (s_mod / float(n_fft)) - 0.5
    phase[mask] = 2.0 * math.pi * sign * (f0 * t[mask] + 0.5 * (t[mask] ** 2) / float(n_fft))
    if np.any(~mask):
        t2 = t[~mask] - t_wrap
        phi_w = 2.0 * math.pi * sign * (f0 * t_wrap + 0.5 * (t_wrap ** 2) / float(n_fft))
        phase[~mask] = phi_w + 2.0 * math.pi * sign * (-0.5 * t2 + 0.5 * (t2 ** 2) / float(n_fft))
    return np.exp(1j * phase).astype(np.complex128)


@dataclass(frozen=True)
class LoRaConfig:
    """Configuration for `LoRaCSSEmitter`."""

    payload: bytes = _DEFAULT_PAYLOAD
    sf: int = 7
    bw_hz: float = 125_000.0
    cr: int = 2
    sync_word: int = 0x12
    n_preamble: int = 8
    oversample: int = 2
    burst_period_s: float = 0.08
    center_freq_hz: float = 0.0
    carrier_offset_hz: float = 0.0
    sfo_ppm: float = 0.0
    low_data_rate_optimize: bool | None = None
    implicit_header: bool = False
    has_crc: bool = True
    amplitude: float = 0.85
    noise_std: float = 0.0

    @property
    def effective_ldro(self) -> bool:
        """Resolved Low Data Rate Optimize flag for ``(sf, bw_hz)``."""
        return is_ldro_enabled(self.sf, self.bw_hz, self.low_data_rate_optimize)


class LoRaCSSEmitter:
    """Stateful coded LoRa CSS (`SF7..12`, `LDRO`, `Hamming FEC`, interleaver, whitening, CRC-16) emitter."""

    def __init__(self, emitter_id: str, config: LoRaConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or LoRaConfig()
        self.native_sample_rate_hz = float(self.config.bw_hz) * float(self.config.oversample)
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._n_fft = 1 << int(self.config.sf)
        self._sps = int(self.config.oversample)
        self._sym_len = self._n_fft * self._sps
        self._data_syms, self._n_hdr_syms = encode_lora_symbols(
            self.config.payload,
            sf=int(self.config.sf),
            cr=int(self.config.cr),
            low_data_rate_optimize=self.config.effective_ldro,
            implicit_header=bool(self.config.implicit_header),
            has_crc=bool(self.config.has_crc),
        )
        burst_iq = self._build_packet()
        if abs(float(self.config.sfo_ppm)) > 0.0:
            burst_iq = apply_sfo_ppm(burst_iq, float(self.config.sfo_ppm))
        self._burst_iq = burst_iq
        self._lead_samples = max(64, self._sym_len // 2)
        self._period_samples = max(
            self._burst_iq.size + 2 * self._sym_len,
            round(self.config.burst_period_s * self.native_sample_rate_hz),
        )

    def _build_packet(self) -> np.ndarray:
        base_up = _chirp_symbol(0, n_fft=self._n_fft, sps=self._sps, down=False)
        chunks: list[np.ndarray] = [base_up for _ in range(int(self.config.n_preamble))]
        sw = int(self.config.sync_word)
        sw0 = ((sw >> 4) & 0xF) * 8
        sw1 = (sw & 0xF) * 8
        chunks.append(_chirp_symbol(sw0, n_fft=self._n_fft, sps=self._sps, down=False))
        chunks.append(_chirp_symbol(sw1, n_fft=self._n_fft, sps=self._sps, down=False))
        base_down = _chirp_symbol(0, n_fft=self._n_fft, sps=self._sps, down=True)
        chunks.append(base_down)
        chunks.append(base_down)
        chunks.append(base_down[: self._sym_len // 4])
        chunks.extend(_chirp_symbol(sym, n_fft=self._n_fft, sps=self._sps, down=False) for sym in self._data_syms)
        return np.concatenate(chunks)

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Build deterministic initial state."""
        derived = derive_seed(seed, "emitter", self.emitter_id)
        rng = np.random.default_rng(derived)
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        return {
            "carrier_acc": PhaseAccumulator(phase0).snapshot(),
            "rng_state": rng.bit_generator.state,
        }

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: Any,
        clock: SessionClock,
    ) -> tuple[np.ndarray, Any, list[EventRecord]]:
        """Render ``[start_sample, start_sample + num_samples)`` of coded LoRa CSS packets."""
        if num_samples <= 0:
            return np.empty(0, dtype=np.complex64), state, []

        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]

        sig = np.zeros(num_samples, dtype=np.complex128)
        burst_len = self._burst_iq.size
        block_end = start_sample + num_samples
        first_idx = max(0, (start_sample - self._lead_samples - burst_len) // self._period_samples)
        last_idx = max(-1, (block_end - self._lead_samples) // self._period_samples)
        events: list[EventRecord] = []
        block_ticks = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)

        for k in range(first_idx, last_idx + 1):
            b_start = self._lead_samples + k * self._period_samples
            b_end = b_start + burst_len
            ov_start = max(start_sample, b_start)
            ov_end = min(block_end, b_end)
            if ov_end <= ov_start:
                continue
            sig[ov_start - start_sample : ov_end - start_sample] += self._burst_iq[ov_start - b_start : ov_end - b_start]
            ev_span = clock.sample_interval_to_ticks(ov_start, ov_end - ov_start, self.native_sample_rate_hz)
            events.append(
                EventRecord(
                    event_id=f"{self.emitter_id}_lora{k}",
                    emitter_id=self.emitter_id,
                    kind="lora_css_packet",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={
                        "sf": int(self.config.sf),
                        "bw_hz": float(self.config.bw_hz),
                        "cr": int(self.config.cr),
                        "payload_len": len(self.config.payload),
                        "packet_index": k,
                    },
                )
            )

        carrier_acc = PhaseAccumulator()
        carrier_acc.restore(state["carrier_acc"])
        osc = carrier_acc.advance_complex(num_samples, float(self.config.carrier_offset_hz), self.native_sample_rate_hz, dtype=np.complex128)
        sig = float(self.config.amplitude) * sig * osc
        if self.config.noise_std > 0.0:
            n_scale = float(self.config.noise_std) / math.sqrt(2.0)
            draws = rng.standard_normal((num_samples, 2))
            sig = sig + n_scale * (draws[:, 0] + 1j * draws[:, 1])

        next_state = {
            "carrier_acc": carrier_acc.snapshot(),
            "rng_state": rng.bit_generator.state,
        }
        return sig.astype(np.complex64), next_state, events


def _dechirp_bin(chunk: np.ndarray, ref_conj: np.ndarray, n_fft: int, sps: int) -> tuple[int, float]:
    mixed = chunk * ref_conj
    dec = mixed[::sps][:n_fft]
    spec = np.abs(np.fft.fft(dec))
    pk = int(np.argmax(spec))
    med = max(1e-12, float(np.median(spec)))
    return pk, float(spec[pk]) / med


def decode_lora_frame(
    iq: np.ndarray,
    sample_rate_hz: float,
    *,
    sf: int = 7,
    bw_hz: float = 125_000.0,
    n_preamble: int = 8,
    low_data_rate_optimize: bool | None = None,
) -> list[dict[str, Any]]:
    """Independent LoRa CSS preamble+SFD synchronizer, FFT dechirper, and Hamming/CRC-16 decoder."""
    ldro = is_ldro_enabled(sf, bw_hz, low_data_rate_optimize)
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    sps = max(1, round(float(sample_rate_hz) / float(bw_hz)))
    n_fft = 1 << int(sf)
    sym_len = n_fft * sps
    sfd_len = 2 * sym_len + (sym_len // 4)
    min_pkt = (n_preamble + 2 + 8) * sym_len + sfd_len
    if sig.size < min_pkt:
        return []

    base_up = _chirp_symbol(0, n_fft=n_fft, sps=sps, down=False)
    base_down = _chirp_symbol(0, n_fft=n_fft, sps=sps, down=True)
    ref_down = np.conj(base_up)
    ref_up = np.conj(base_down)

    env = np.abs(sig)
    thr = 0.3 * float(np.max(env))  # relative, so that IQ in physical units works too
    active = env > thr
    results: list[dict[str, Any]] = []
    idx = 0
    while idx < sig.size - min_pkt:
        if not active[idx]:
            idx += 1
            continue
        start = idx
        while idx < sig.size and (active[idx] or (idx + sym_len < sig.size and np.any(active[idx : idx + sym_len]))):
            idx += 1
        end = idx
        if end - start < min_pkt:
            continue

        # Locate the start of payload right after the 2.25-downchirp SFD
        sfd_ref = np.concatenate([base_down, base_down, base_down[: sym_len // 4]])
        search_end = min(end - sfd_len, start + (n_preamble + 6) * sym_len)
        best_sfd = -1
        best_sfd_score = -1.0
        for pos in range(start + n_preamble * sym_len, search_end + 1, max(1, sps // 2)):
            seg = sig[pos : pos + sfd_len]
            if seg.size < sfd_len:
                break
            score = abs(complex(np.vdot(sfd_ref, seg)))
            if score > best_sfd_score:
                best_sfd_score = score
                best_sfd = pos
        if best_sfd < 0:
            continue

        # Refine symbol boundary around +-sps samples by maximizing first-preamble FFT sharpness
        pay_start = best_sfd + sfd_len
        pre_coarse = best_sfd - (n_preamble + 2) * sym_len
        best_shift = 0
        best_ratio = -1.0
        if pre_coarse >= 0:
            for sh in range(-sps * 2, sps * 2 + 1):
                p0 = pre_coarse + sh
                if p0 < 0 or p0 + sym_len > sig.size:
                    continue
                b0, r0 = _dechirp_bin(sig[p0 : p0 + sym_len], ref_down, n_fft, sps)
                if r0 > best_ratio and b0 == 0:
                    best_ratio = r0
                    best_shift = sh
            pay_start += best_shift

        # Extract sync word from 2 symbols before SFD
        sw0_bin, _ = _dechirp_bin(sig[best_sfd - 2 * sym_len + best_shift : best_sfd - sym_len + best_shift], ref_down, n_fft, sps)
        sw1_bin, _ = _dechirp_bin(sig[best_sfd - sym_len + best_shift : best_sfd + best_shift], ref_down, n_fft, sps)
        step = 8
        sync_word = ((round(sw0_bin / step) & 0xF) << 4) | (round(sw1_bin / step) & 0xF)

        # Decode reduced-rate explicit header (`CR=4/8`, `sf_eff=sf-2`, `8` symbols)
        hdr_sf = sf - 2
        n_hdr_syms = 8
        if pay_start + n_hdr_syms * sym_len > sig.size:
            continue
        hdr_raw: list[int] = []
        for s_i in range(n_hdr_syms):
            c0 = pay_start + s_i * sym_len
            pk, _ = _dechirp_bin(sig[c0 : c0 + sym_len], ref_down, n_fft, sps)
            hdr_raw.append(_gray_encode((pk - 1) % n_fft))
        hdr_cws = _diagonal_deinterleave(hdr_raw, hdr_sf, 8, is_header=True)
        hdr_nibs = [_hamming_decode_codeword(cw, 4) for cw in hdr_cws]
        if len(hdr_nibs) < _MIN_HEADER_NIBBLES:
            continue
        payload_len = ((int(hdr_nibs[0]) & 0xF) << 4) | (int(hdr_nibs[1]) & 0xF)
        cr = (int(hdr_nibs[2]) >> 1) & 0x7
        has_crc = bool(int(hdr_nibs[2]) & 1)
        if not (_CR_MIN <= cr <= _CR_MAX) or payload_len > _MAX_PAYLOAD_BYTES:
            continue
        expected_hdr = _header_nibbles(payload_len, cr, has_crc=has_crc)
        if hdr_nibs[3] != expected_hdr[3] or hdr_nibs[4] != expected_hdr[4]:
            continue

        # Recover all remaining nibbles (payload nibbles + 4 CRC nibbles when enabled)
        pay_sf = (sf - 2) if ldro else sf
        total_nibs = _MIN_HEADER_NIBBLES + 2 * payload_len + (4 if has_crc else 0)
        rem_nibs = max(0, total_nibs - hdr_sf)
        n_blocks = (rem_nibs + pay_sf - 1) // pay_sf
        n_pay_syms = n_blocks * (4 + cr)
        data_start = pay_start + n_hdr_syms * sym_len
        if data_start + n_pay_syms * sym_len > sig.size:
            continue
        pay_raw: list[int] = []
        for s_i in range(n_pay_syms):
            c0 = data_start + s_i * sym_len
            pk, _ = _dechirp_bin(sig[c0 : c0 + sym_len], ref_down, n_fft, sps)
            pay_raw.append(_gray_encode((pk - 1) % n_fft))
        pay_cws = _diagonal_deinterleave(pay_raw, pay_sf, 4 + cr, is_header=bool(ldro))
        all_nibs = hdr_nibs + [_hamming_decode_codeword(cw, cr) for cw in pay_cws]
        data_nibs = all_nibs[_MIN_HEADER_NIBBLES:total_nibs]
        whitened = bytes(
            (data_nibs[2 * i] & 0xF) | ((data_nibs[2 * i + 1] & 0xF) << 4)
            for i in range(payload_len)
        )
        white = _whitening_bytes(payload_len)
        rx_payload = bytes(a ^ b for a, b in zip(whitened, white, strict=True))
        _ = ref_up
        crc_ok = True
        if has_crc:
            crc_nibs = data_nibs[2 * payload_len : 2 * payload_len + 4]
            rx_crc = (
                (int(crc_nibs[0]) & 0xF)
                | ((int(crc_nibs[1]) & 0xF) << 4)
                | ((int(crc_nibs[2]) & 0xF) << 8)
                | ((int(crc_nibs[3]) & 0xF) << 12)
            )
            crc_ok = rx_crc == _crc16_ccitt(rx_payload)
        if crc_ok:
            results.append(
                {
                    "sample_start": start,
                    "sf": sf,
                    "cr": cr,
                    "sync_word": sync_word,
                    "payload": rx_payload,
                    "crc_ok": True,
                }
            )
    return results
