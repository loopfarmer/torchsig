"""Coded LoRa Chirp Spread Spectrum (CSS) PHY emitter and dechirp+FEC decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

__all__ = [
    "LORA_CARRIER_HZ",
    "LoRaCSSEmitter",
    "LoRaConfig",
    "decode_lora_frame",
    "encode_lora_symbols",
]

LORA_CARRIER_HZ = 915_000_000.0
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
_MIN_HEADER_BYTES = 3


def _crc16_ccitt(data: bytes) -> int:
    crc = 0x0000
    for byte in data:
        crc ^= int(byte) << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def _whitening_bytes(length: int) -> bytes:
    """Deterministic 9-bit LFSR whitening sequence."""
    reg = 0x1FF
    out = bytearray(length)
    for idx in range(length):
        out[idx] = reg & 0xFF
        new_bit = ((reg >> 8) ^ (reg >> 4)) & 1
        reg = ((reg << 1) | new_bit) & 0x1FF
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


def _hamming_encode_nibble(nibble: int, cr: int) -> int:
    """Encode 4-bit nibble `[d0,d1,d2,d3]` into `4 + cr` bits (`cr` in 1..4)."""
    d0 = (nibble >> 0) & 1
    d1 = (nibble >> 1) & 1
    d2 = (nibble >> 2) & 1
    d3 = (nibble >> 3) & 1
    p0 = d0 ^ d1 ^ d2
    p1 = d1 ^ d2 ^ d3
    p2 = d0 ^ d1 ^ d3
    p3 = d0 ^ d2 ^ d3
    p4 = d0 ^ d1 ^ d2 ^ d3
    if cr == 1:
        return (nibble & 0xF) | (p4 << 4)
    bits = [d0, d1, d2, d3, p0, p1, p2, p3][: 4 + cr]
    code = 0
    for idx, b in enumerate(bits):
        code |= b << idx
    return code


def _hamming_decode_codeword(cw: int, cr: int) -> int:
    """Decode `4 + cr` codeword back into 4-bit nibble (1-bit correction for `cr >= 3`)."""
    if cr < _CR_FEC_MIN:
        return cw & 0xF
    d0 = (cw >> 0) & 1
    d1 = (cw >> 1) & 1
    d2 = (cw >> 2) & 1
    d3 = (cw >> 3) & 1
    p0 = (cw >> 4) & 1
    p1 = (cw >> 5) & 1
    p2 = (cw >> 6) & 1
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


def _diagonal_interleave(codewords: list[int], sf_eff: int, rdd: int) -> list[int]:
    """LoRa diagonal bit-interleaver mapping groups of `sf_eff` codewords to `rdd` symbols."""
    out_syms: list[int] = []
    for base in range(0, len(codewords), sf_eff):
        block = codewords[base : base + sf_eff]
        while len(block) < sf_eff:
            block.append(0)
        for j in range(rdd):
            sym = 0
            for i in range(sf_eff):
                cw = block[(i + j) % sf_eff]
                bit = (cw >> j) & 1
                sym |= bit << i
            out_syms.append(sym)
    return out_syms


def _diagonal_deinterleave(syms: list[int], sf_eff: int, rdd: int) -> list[int]:
    """Inverse LoRa diagonal interleaver recovering `4 + cr` codewords."""
    out_cws: list[int] = []
    for base in range(0, len(syms), rdd):
        block = syms[base : base + rdd]
        if len(block) < rdd:
            break
        cws = [0] * sf_eff
        for i in range(sf_eff):
            for j in range(rdd):
                bit = (block[j] >> i) & 1
                cws[(i + j) % sf_eff] |= bit << j
        out_cws.extend(cws)
    return out_cws


def encode_lora_symbols(
    payload: bytes,
    *,
    sf: int = 7,
    cr: int = 2,
    header_cr: int = 4,
) -> tuple[list[int], int]:
    """Encode explicit-header LoRa packet into LoRa CSS symbol indices (`0 .. 2^SF - 1`).

    Returns `(symbols, header_sym_count)` where the first `header_sym_count` symbols use
    reduced-rate (`SF - 2`, `CR = 4/8`) protection and the remaining symbols use `(SF, CR)`.
    """
    if not (_SF_MIN <= sf <= _SF_MAX):
        raise ValueError(f"Unsupported spreading factor SF={sf}; expected 7..12")
    if not (_CR_MIN <= cr <= _CR_MAX):
        raise ValueError(f"Unsupported coding rate CR={cr}; expected 1..4")
    if len(payload) > _MAX_PAYLOAD_BYTES:
        raise ValueError("LoRa payload exceeds 250 bytes")

    crc = _crc16_ccitt(payload)
    body = bytes([len(payload), cr & 0x7]) + payload + crc.to_bytes(2, "big")
    white = _whitening_bytes(len(body))
    whitened = bytes(a ^ b for a, b in zip(body, white, strict=True))

    # Header block: 4-byte robust header descriptor encoded with CR=4/8 & SF-2 so RX learns (len, cr)
    hdr_bytes = bytes([len(payload), cr & 0x7, (len(payload) ^ (cr * 17)) & 0xFF])
    hdr_nibbles: list[int] = []
    for byte in hdr_bytes:
        hdr_nibbles.append(byte & 0xF)
        hdr_nibbles.append((byte >> 4) & 0xF)
    hdr_cws = [_hamming_encode_nibble(n, header_cr) for n in hdr_nibbles]
    hdr_sf = sf - 2
    hdr_syms_raw = _diagonal_interleave(hdr_cws, hdr_sf, 4 + header_cr)
    # Gray-map header symbols cleanly up to full 2^SF constellation (`* 4`)
    hdr_syms = [(_gray_encode(s) << 2) & ((1 << sf) - 1) for s in hdr_syms_raw]

    pay_nibbles: list[int] = []
    for byte in whitened:
        pay_nibbles.append(byte & 0xF)
        pay_nibbles.append((byte >> 4) & 0xF)
    pay_cws = [_hamming_encode_nibble(n, cr) for n in pay_nibbles]
    pay_syms_raw = _diagonal_interleave(pay_cws, sf, 4 + cr)
    pay_syms = [_gray_encode(s) for s in pay_syms_raw]
    return hdr_syms + pay_syms, len(hdr_syms)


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
    amplitude: float = 0.85
    noise_std: float = 0.008


class LoRaCSSEmitter:
    """Stateful coded LoRa CSS (`SF7..12`, `Hamming FEC`, interleaver, whitening, CRC-16) emitter."""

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
        )
        self._burst_iq = self._build_packet()
        self._lead_samples = max(64, self._sym_len // 2)
        self._period_samples = max(
            self._burst_iq.size + 2 * self._sym_len,
            round(self.config.burst_period_s * self.native_sample_rate_hz),
        )

    def _build_packet(self) -> np.ndarray:
        base_up = _chirp_symbol(0, n_fft=self._n_fft, sps=self._sps, down=False)
        chunks: list[np.ndarray] = [base_up for _ in range(int(self.config.n_preamble))]
        sw = int(self.config.sync_word)
        sw0 = ((sw >> 4) & 0xF) * max(1, self._n_fft // 16)
        sw1 = (sw & 0xF) * max(1, self._n_fft // 16)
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
) -> list[dict[str, Any]]:
    """Independent LoRa CSS preamble+SFD synchronizer, FFT dechirper, and Hamming/CRC-16 decoder."""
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
    thr = max(float(np.max(env)) * 0.3, 1e-4)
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
        step = max(1, n_fft // 16)
        sync_word = ((round(sw0_bin / step) & 0xF) << 4) | (round(sw1_bin / step) & 0xF)

        # Decode reduced-rate header symbols (`CR=4/8`, `sf_eff=sf-2`, 6 nibbles for 3 header bytes)
        hdr_sf = sf - 2
        n_hdr_syms = ((6 + hdr_sf - 1) // hdr_sf) * 8
        if pay_start + n_hdr_syms * sym_len > sig.size:
            continue
        hdr_raw: list[int] = []
        for s_i in range(n_hdr_syms):
            c0 = pay_start + s_i * sym_len
            pk, _ = _dechirp_bin(sig[c0 : c0 + sym_len], ref_down, n_fft, sps)
            hdr_raw.append(_gray_decode((pk >> 2) & ((1 << hdr_sf) - 1)))
        hdr_cws = _diagonal_deinterleave(hdr_raw, hdr_sf, 8)
        hdr_nibbles = [_hamming_decode_codeword(cw, 4) for cw in hdr_cws]
        hdr_bytes = bytes((hdr_nibbles[2 * i] & 0xF) | ((hdr_nibbles[2 * i + 1] & 0xF) << 4) for i in range(len(hdr_nibbles) // 2))
        if len(hdr_bytes) < _MIN_HEADER_BYTES or hdr_bytes[2] != ((hdr_bytes[0] ^ (hdr_bytes[1] * 17)) & 0xFF):
            continue
        payload_len = int(hdr_bytes[0])
        cr = int(hdr_bytes[1])
        if not (_CR_MIN <= cr <= _CR_MAX):
            continue

        # Compute number of coded payload symbols
        total_body_bytes = 2 + payload_len + 2
        n_cws = total_body_bytes * 2
        n_blocks = (n_cws + sf - 1) // sf
        n_pay_syms = n_blocks * (4 + cr)
        data_start = pay_start + n_hdr_syms * sym_len
        if data_start + n_pay_syms * sym_len > sig.size:
            continue
        pay_raw: list[int] = []
        for s_i in range(n_pay_syms):
            c0 = data_start + s_i * sym_len
            pk, _ = _dechirp_bin(sig[c0 : c0 + sym_len], ref_down, n_fft, sps)
            pay_raw.append(_gray_decode(pk))
        pay_cws = _diagonal_deinterleave(pay_raw, sf, 4 + cr)[:n_cws]
        pay_nibbles = [_hamming_decode_codeword(cw, cr) for cw in pay_cws]
        whitened = bytes((pay_nibbles[2 * i] & 0xF) | ((pay_nibbles[2 * i + 1] & 0xF) << 4) for i in range(total_body_bytes))
        white = _whitening_bytes(total_body_bytes)
        body = bytes(a ^ b for a, b in zip(whitened, white, strict=True))
        rx_payload = body[2 : 2 + payload_len]
        rx_crc = int.from_bytes(body[2 + payload_len : 4 + payload_len], "big")
        calc_crc = _crc16_ccitt(rx_payload)
        _ = ref_up
        if rx_crc == calc_crc:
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
