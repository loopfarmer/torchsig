"""Iridium L-band Ring Alert (`1626.270833 MHz`, `25 ksym/s` QPSK + `RRC alpha=0.4`) emitter and decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

__all__ = [
    "IRIDIUM_RA_CARRIER_HZ",
    "IRIDIUM_SYMBOL_RATE_HZ",
    "IridiumRingAlertConfig",
    "IridiumRingAlertEmitter",
    "decode_iridium_ring_alert",
    "encode_iridium_ra_bits",
]

IRIDIUM_RA_CARRIER_HZ = 1_626_270_833.0
IRIDIUM_SYMBOL_RATE_HZ = 25_000.0
IRIDIUM_RRC_ROLLOFF = 0.4
_UW_SYMBOLS = np.array([1, -1, -1, -1, -1, 1, 1, 1, -1, 1, 1, -1], dtype=np.complex128)  # 12-symbol BPSK UW_DOWNLINK (0x789)
_QPSK_MAP = (
    1.0 + 0.0j,
    0.0 - 1.0j,
    -1.0 + 0.0j,
    0.0 + 1.0j,
)
_QPSK_CONSTELLATION = np.asarray(_QPSK_MAP, dtype=np.complex128)
# Inverse of gr-iridium RAW symbol_reverse + imap=(0,1,3,2):
# Post-symbol_reverse pairs "00"->0, "10"->1, "11"->2, "01"->3.
_IRIDIUM_DIBIT_STEP = {"00": 0, "10": 1, "11": 2, "01": 3}
_IRIDIUM_STEP_TO_PRE_REV = ("00", "01", "11", "10")
_RINGALERT_BCH_POLY = 1207
_RA_HEADER_INFO_BITS = 63
_RA_PAGE_INFO_BITS = 42
_BCH_BLOCK_LEN = 32
_BCH_DATA_LEN = 21
_TAU_ZERO_EPS = 1e-12
_RRC_SINGULARITY_EPS = 1e-9
_IRIDIUM_MIN_SPS = 2
_IRIDIUM_MIN_DATA_SYMS = 48
_IRIDIUM_MIN_BYTES = 4
_PHASE_BLOCK = 31


def _rrc_taps(rolloff: float, sps: int, span_symbols: int = 8) -> np.ndarray:
    """Root-raised-cosine FIR taps normalized for unit passband energy."""
    n_taps = span_symbols * sps + 1
    half = n_taps // 2
    t = (np.arange(n_taps, dtype=np.float64) - half) / float(sps)
    h = np.zeros(n_taps, dtype=np.float64)
    a = float(rolloff)
    for idx, tau in enumerate(t):
        if abs(tau) < _TAU_ZERO_EPS:
            h[idx] = 1.0 - a + (4.0 * a / math.pi)
        elif a > 0.0 and abs(abs(4.0 * a * tau) - 1.0) < _RRC_SINGULARITY_EPS:
            h[idx] = (a / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * a))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * a))
            )
        else:
            num = math.sin(math.pi * tau * (1.0 - a)) + 4.0 * a * tau * math.cos(math.pi * tau * (1.0 + a))
            den = math.pi * tau * (1.0 - (4.0 * a * tau) ** 2)
            h[idx] = num / den
    h /= math.sqrt(float(np.sum(h**2)))
    return h


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= int(byte) << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def _gf2_rem(poly: int, num: int) -> int:
    """Compute polynomial remainder ``num mod poly`` in GF(2)."""
    if num == 0:
        return 0
    shifts = num.bit_length() - poly.bit_length()
    msb = 1 << (num.bit_length() - 1)
    while shifts >= 0:
        if num >= msb:
            num ^= poly << shifts
        msb >>= 1
        shifts -= 1
    return num


def _encode_bch31_21_even(bits21: str) -> str:
    """Encode 21 bits into 31-bit BCH(31,21) poly=1207 + 1 overall even parity bit (32 bits total)."""
    if len(bits21) != _BCH_DATA_LEN:
        raise ValueError(f"Expected {_BCH_DATA_LEN} bits, got {len(bits21)}")
    rem = _gf2_rem(_RINGALERT_BCH_POLY, int(bits21, 2) << 10)
    code31 = bits21 + f"{rem:010b}"
    parity = str(code31.count("1") & 1)
    return code31 + parity


def _decode_bch31_21_even(block32: str) -> tuple[bool, str]:
    """Decode 32-bit BCH(31,21)+parity block with single-error repair, returning ``(ok, bits21)``."""
    if len(block32) != _BCH_BLOCK_LEN:
        return False, ""
    code31 = block32[:31]
    val = int(code31, 2)
    rem = _gf2_rem(_RINGALERT_BCH_POLY, val)
    if rem == 0:
        even_ok = (block32.count("1") & 1) == 0
        return even_ok, code31[:21]
    for b_idx in range(31):
        cand = val ^ (1 << b_idx)
        if _gf2_rem(_RINGALERT_BCH_POLY, cand) == 0:
            repaired = f"{cand:031b}" + block32[31]
            even_ok = (repaired.count("1") & 1) == 0
            return even_ok, f"{cand:031b}"[:21]
    return False, ""


def _interleave3(b1: str, b2: str, b3: str) -> str:
    """Exact inverse of ``iridium-toolkit bitsparser.de_interleave3`` for three 32-bit blocks -> 96 bits."""
    p1 = [b1[30 - 2 * i : 32 - 2 * i] for i in range(16)]
    p2 = [b2[30 - 2 * i : 32 - 2 * i] for i in range(16)]
    p3 = [b3[30 - 2 * i : 32 - 2 * i] for i in range(16)]
    symbols = [""] * 48
    for i in range(16):
        symbols[3 * i + 2] = p1[i]
        symbols[3 * i + 1] = p2[i]
        symbols[3 * i] = p3[i]
    return "".join(s[1] + s[0] for s in symbols)


def _deinterleave3(group96: str) -> tuple[str, str, str]:
    symbols = [group96[z + 1] + group96[z] for z in range(0, 96, 2)]
    b1 = "".join(symbols[x] for x in range(47, -1, -3))
    b2 = "".join(symbols[x] for x in range(46, -1, -3))
    b3 = "".join(symbols[x] for x in range(45, -1, -3))
    return b1, b2, b3


def _interleave2(odd: str, even: str) -> str:
    """Exact inverse of ``iridium-toolkit bitsparser.de_interleave`` for two 32-bit blocks -> 64 bits."""
    po = [odd[30 - 2 * i : 32 - 2 * i] for i in range(16)]
    pe = [even[30 - 2 * i : 32 - 2 * i] for i in range(16)]
    symbols = [""] * 32
    for i in range(16):
        symbols[2 * i + 1] = po[i]
        symbols[2 * i] = pe[i]
    return "".join(s[1] + s[0] for s in symbols)


def _deinterleave2(group64: str) -> tuple[str, str]:
    symbols = [group64[z + 1] + group64[z] for z in range(0, 64, 2)]
    even = "".join(symbols[x] for x in range(30, -1, -2))
    odd = "".join(symbols[x] for x in range(31, -1, -2))
    return odd, even


def _signed_12b(val: int) -> str:
    v = int(val)
    sign = 1 if v < 0 else 0
    mag = abs(v) & 0x7FF
    return f"{sign}{(~mag + 1) & 0x7FF if v < 0 else mag:011b}" if False else (
        ("1" + f"{((v + (1 << 11)) & 0x7FF):011b}") if v < 0 else ("0" + f"{mag:011b}")
    )


def encode_iridium_ra_bits(
    *,
    sat_id: int = 42,
    beam_id: int = 17,
    pos_xyz: tuple[int, int, int] = (700, -1000, 1280),
    ra_int: int = 12,
    ra_ts: int = 1,
    ra_eip: int = 0,
    ra_bc_sb: int = 4,
    payload: bytes = b"IRIDIUM_RA_PAGE_01",
) -> str:
    """Build BCH(31,21)+interleaved Iridium Ring Alert post-UW bitstream matching ``iridium-parser.py``."""
    px, py, pz = pos_xyz
    hdr63 = (
        f"{int(sat_id) & 0x7F:07b}"
        f"{int(beam_id) & 0x3F:06b}"
        + _signed_12b(px)
        + _signed_12b(py)
        + _signed_12b(pz)
        + f"{int(ra_int) & 0x7F:07b}"
        + f"{int(ra_ts) & 1:01b}"
        + f"{int(ra_eip) & 1:01b}"
        + f"{int(ra_bc_sb) & 0x1F:05b}"
    )
    b1 = _encode_bch31_21_even(hdr63[0:21])
    b2 = _encode_bch31_21_even(hdr63[21:42])
    b3 = _encode_bch31_21_even(hdr63[42:63])
    bits = [_interleave3(b1, b2, b3)]

    # Pack [len(payload)] + payload + CRC16 into 32-bit TMSI fields across 42-bit paging entries, then END ("1"*42)
    framed = bytes([len(payload) & 0xFF]) + payload + _crc16_ccitt(payload).to_bytes(2, "big")
    n_pages = min(11, (len(framed) + 3) // 4)
    padded = framed.ljust(n_pages * 4, b"\x00")
    for p_idx in range(n_pages):
        tmsi = int.from_bytes(padded[4 * p_idx : 4 * (p_idx + 1)], "big")
        page42 = f"{tmsi:032b}" + "00" + "00000" + "000"
        bits.append(_interleave2(_encode_bch31_21_even(page42[:21]), _encode_bch31_21_even(page42[21:42])))
    end42 = "1" * _RA_PAGE_INFO_BITS
    bits.append(_interleave2(_encode_bch31_21_even(end42[:21]), _encode_bch31_21_even(end42[21:42])))
    return "".join(bits)


def _encode_ring_alert_symbols(config: IridiumRingAlertConfig) -> np.ndarray:
    ra_bits = encode_iridium_ra_bits(
        sat_id=config.sat_id,
        beam_id=config.beam_id,
        pos_xyz=config.pos_xyz,
        payload=config.payload,
    )
    # Differentially encode from last UW symbol (+2 phase = -1 + 0j -> sym index 2)
    prev_sym = 2
    syms = np.empty(len(ra_bits) // 2, dtype=np.complex128)
    for k in range(syms.size):
        step = _IRIDIUM_DIBIT_STEP[ra_bits[2 * k : 2 * k + 2]]
        prev_sym = (prev_sym + step) & 0x3
        syms[k] = _QPSK_MAP[prev_sym]
    return syms


@dataclass(frozen=True)
class IridiumRingAlertConfig:
    """Configuration for `IridiumRingAlertEmitter` (`IRA` DE-QPSK + BCH(31,21) Ring Alert)."""

    beam_id: int = 17
    sat_id: int = 42
    pos_xyz: tuple[int, int, int] = (700, -1000, 1280)
    payload: bytes = b"IRIDIUM_RA_PAGE_01"
    burst_period_s: float = 0.09
    native_sample_rate_hz: float = 200_000.0
    center_freq_hz: float = IRIDIUM_RA_CARRIER_HZ
    carrier_offset_hz: float = 0.0
    amplitude: float = 0.9
    noise_std: float = 0.0


class IridiumRingAlertEmitter:
    """Stateful Iridium L-band Ring Alert burst emitter (`25 ksym/s` QPSK + `RRC alpha=0.4`)."""

    def __init__(self, emitter_id: str, config: IridiumRingAlertConfig | None = None) -> None:
        self.emitter_id = str(emitter_id)
        self.config = config or IridiumRingAlertConfig()
        self.native_sample_rate_hz = float(self.config.native_sample_rate_hz)
        self.center_freq_hz = float(self.config.center_freq_hz)
        self._sps = round(self.native_sample_rate_hz / IRIDIUM_SYMBOL_RATE_HZ)
        if not math.isclose(self._sps * IRIDIUM_SYMBOL_RATE_HZ, self.native_sample_rate_hz, abs_tol=1e-6):
            raise ValueError("IridiumRingAlertEmitter requires native_sample_rate_hz = k * 25_000 Hz")
        self._rrc = _rrc_taps(IRIDIUM_RRC_ROLLOFF, self._sps, span_symbols=8)
        self._cw_syms = 64
        self._data_syms = _encode_ring_alert_symbols(self.config)
        self._burst_iq = self._build_burst()
        self._lead_samples = max(64, round(0.004 * self.native_sample_rate_hz))
        self._period_samples = max(
            self._burst_iq.size + 16 * self._sps,
            round(self.config.burst_period_s * self.native_sample_rate_hz),
        )

    def _build_burst(self) -> np.ndarray:
        cw = np.ones(self._cw_syms, dtype=np.complex128)
        all_syms = np.concatenate([cw, _UW_SYMBOLS, self._data_syms])
        upsampled = np.zeros(all_syms.size * self._sps, dtype=np.complex128)
        upsampled[:: self._sps] = all_syms
        return np.convolve(upsampled, self._rrc, mode="full") * math.sqrt(float(self._sps))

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
        """Render ``[start_sample, start_sample + num_samples)`` of Iridium Ring Alert bursts."""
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
                    event_id=f"{self.emitter_id}_ra{k}",
                    emitter_id=self.emitter_id,
                    kind="iridium_ring_alert",
                    start_tick=ev_span.start,
                    stop_tick=ev_span.stop,
                    partial_left=ev_span.start <= block_ticks.start and b_start < start_sample,
                    partial_right=ev_span.stop >= block_ticks.stop and b_end > block_end,
                    metadata={"beam_id": int(self.config.beam_id), "burst_index": k},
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


def _matched_filter(iq: np.ndarray, sps: int) -> np.ndarray:
    """RRC matched filter with unit gain for :class:`IridiumRingAlertEmitter` bursts."""
    rrc = _rrc_taps(IRIDIUM_RRC_ROLLOFF, sps, span_symbols=8)
    return np.convolve(np.asarray(iq, dtype=np.complex128).reshape(-1), rrc[::-1], mode="same") / math.sqrt(float(sps))


def _parse_ring_alert(bitstream: str) -> dict[str, Any] | None:
    """Fields of the bits after the unique word, or ``None`` when a BCH block or the payload check fails."""
    ra_hdr_bits = 96
    if len(bitstream) < ra_hdr_bits:
        return None
    ra_blocks = _deinterleave3(bitstream[:ra_hdr_bits])
    hdr_parts = [_decode_bch31_21_even(blk) for blk in ra_blocks]
    if not all(ok for ok, _ in hdr_parts):
        return None
    hdr63 = "".join(bits21 for _, bits21 in hdr_parts)
    sat_id = int(hdr63[0:7], 2)
    beam_id = int(hdr63[7:13], 2)
    pos_xyz = tuple(int(hdr63[k : k + 12], 2) - (int(hdr63[k]) << 12) for k in (13, 25, 37))

    tmsi_bytes = bytearray()
    rem = bitstream[96:]
    for g0 in range(0, len(rem) - 63, 64):
        o_blk, e_blk = _deinterleave2(rem[g0 : g0 + 64])
        ok_o, b_o = _decode_bch31_21_even(o_blk)
        ok_e, b_e = _decode_bch31_21_even(e_blk)
        if not (ok_o and ok_e):
            break
        page42 = b_o + b_e
        if page42 == "1" * _RA_PAGE_INFO_BITS:
            break
        tmsi_bytes.extend(int(page42[:32], 2).to_bytes(4, "big"))
    if len(tmsi_bytes) < _IRIDIUM_MIN_BYTES:
        return None
    pay_len = int(tmsi_bytes[0])
    if 1 + pay_len + 2 > len(tmsi_bytes):
        return None
    rx_payload = bytes(tmsi_bytes[1 : 1 + pay_len])
    rx_crc = int.from_bytes(tmsi_bytes[1 + pay_len : 3 + pay_len], "big")
    if rx_crc != _crc16_ccitt(rx_payload):
        return None
    return {
        "sat_id": sat_id,
        "beam_id": beam_id,
        "pos_xyz": pos_xyz,
        "bch_ok": True,
        "payload": rx_payload,
        "crc_ok": True,
    }


def _decode_burst(seg: np.ndarray, sps: int) -> dict[str, Any] | None:
    """Decode one matched-filtered ring alert whose preamble starts within about 8 symbols of ``seg[0]``."""
    uw_len = _UW_SYMBOLS.size
    # Estimate coarse CFO across CW preamble interior
    cw_slice = seg[12 * sps : 52 * sps]
    dphi_mean = float(np.angle(np.vdot(cw_slice[:-1], cw_slice[1:])))
    t_seg = np.arange(seg.size, dtype=np.float64)
    fine = (cw_slice * np.exp(-1j * dphi_mean * t_seg[: cw_slice.size])).reshape(2, -1).sum(axis=1)  # phase between the two halves
    dphi_mean += float(np.angle(fine[1] * np.conj(fine[0]))) / (20 * sps)
    seg_corr = seg * np.exp(-1j * dphi_mean * t_seg)

    best_uw_pos = -1
    best_uw_corr = 0.0 + 0.0j
    for pos in range(40 * sps, min(seg_corr.size - uw_len * sps - 16 * sps, 90 * sps)):
        syms_cand = seg_corr[pos : pos + uw_len * sps : sps]
        cval = complex(np.vdot(_UW_SYMBOLS, syms_cand))
        if abs(cval) > abs(best_uw_corr):
            best_uw_corr = cval
            best_uw_pos = pos
    if best_uw_pos < 0:
        return None

    # Normalize complex rotation from unique word correlation and DE-QPSK demodulate with last UW sym=2
    phase_ref = best_uw_corr / max(1e-12, abs(best_uw_corr))
    data_start = best_uw_pos + uw_len * sps
    data_syms = seg_corr[data_start::sps] * np.conj(phase_ref)
    if data_syms.size < _IRIDIUM_MIN_DATA_SYMS:
        return None
    # The preamble gives the carrier to a few Hz only: follow the remaining phase, anchored at the unique word, on the 4th power
    fourth = np.convolve(np.exp(4j * np.angle(data_syms)), np.ones(_PHASE_BLOCK), mode="same")
    drift = np.unwrap(np.angle(fourth)) / 4.0
    data_syms = data_syms * np.exp(-1j * (drift - round(drift[0] / (0.5 * math.pi)) * 0.5 * math.pi))
    dists = np.abs(data_syms[:, None] - _QPSK_CONSTELLATION[None, :])
    abs_idx = np.argmin(dists, axis=1)
    prev = 2
    bit_chars: list[str] = []
    for cur in abs_idx:
        step = (int(cur) - prev) & 0x3
        # Inverse of _IRIDIUM_DIBIT_STEP: 0->"00", 1->"10", 2->"11", 3->"01"
        bit_chars.append(("00", "10", "11", "01")[step])
        prev = int(cur)
    contents = _parse_ring_alert("".join(bit_chars))
    if contents is None:
        return None
    return {"uw_sample": best_uw_pos, "cfo_hz_est": dphi_mean * sps * IRIDIUM_SYMBOL_RATE_HZ / (2.0 * math.pi)} | contents


def decode_iridium_ring_alert(iq: np.ndarray, sample_rate_hz: float) -> list[dict[str, Any]]:
    """Independent RRC matched-filter + CW CFO recovery + UW-synchronized Iridium QPSK decoder."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    sps = round(float(sample_rate_hz) / IRIDIUM_SYMBOL_RATE_HZ)
    if sps < _IRIDIUM_MIN_SPS:
        raise ValueError("Sample rate too low for Iridium Ring Alert")
    mf = _matched_filter(sig, sps)

    env = np.abs(mf)
    thr = max(float(np.max(env)) * 0.4, 1e-4)
    active = env > thr
    min_burst_len = (64 + _UW_SYMBOLS.size + 16) * sps
    results: list[dict[str, Any]] = []
    idx = 0
    while idx < mf.size:
        if not active[idx]:
            idx += 1
            continue
        start = idx
        while idx < mf.size and (active[idx] or (idx + 3 * sps < mf.size and np.any(active[idx : idx + 3 * sps]))):
            idx += 1
        end = idx
        if end - start < min_burst_len:
            continue
        seg = mf[start:end]
        decoded = _decode_burst(seg, sps)
        if decoded is not None:
            results.append({"sample_start": start} | decoded)
    return results
