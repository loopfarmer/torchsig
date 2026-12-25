"""HRP UWB receiver: acquisition, carrier offset, channel impulse response, first-path timing, STS check and decoding.

All timing is reported as a fractional index into the input array for the RMARKER of the FIRST detected path, so the
receive timestamp in the receiver's own clock is ``(first_sample_index + toa_sample) / sample_rate``. Carrier and symbol
clocks are assumed to come from one oscillator (required by 802.15.4), which ties the time scale to the carrier offset.

Limits: one packet per call (the strongest), static channel over the packet, and paths closer than about one chip (2 ns)
are not resolved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.signal import correlate, oaconvolve

from torchsig.protocols.uwb.codes import CHIP_RATE_HZ, sfd_sequence
from torchsig.protocols.uwb.fec import K3_POLYS, K7_POLYS, bits_to_bytes, fcs16, rs_decode, secded_correct, viterbi_decode
from torchsig.protocols.uwb.phy import PHR_BITS, HrpConfig, frame_layout, pulse_taps, sts_pulse_chips, symbol_map
from torchsig.protocols.uwb.sts import sts_pulses

__all__ = ["FirstPathSearch", "UwbReception", "receive"]

_INTERP_HALF, _INTERP_PHASES = 16, 512
_MERGED_RATIO = 10 ** (-10 / 20)  # weakest credible path less than one chip ahead of a stronger one
_UPSAMPLE = 8
_ACQ_SYMBOLS = 64
_SFD_LEAD = 8  # preamble symbols used ahead of the SFD pattern
_CIR_SKIP = 2  # leading preamble symbols ignored while multipath builds up
_MAX_COMPONENTS = 32
_RAKE_SPAN_S = 100e-9
_STS_AGREEMENT_S = 3e-9
_K7 = 7


@dataclass(frozen=True)
class FirstPathSearch:
    """Leading-edge detector settings.

    A path counts when it exceeds ``noise_factor`` noise standard deviations and ``dynamic_range_db`` below the strongest
    path (10 dB if a stronger one follows within a chip); it is searched from ``back_s`` before the strongest path. ``max_cfo_ppm`` bounds acquisition.
    """

    noise_factor: float = 4.5
    dynamic_range_db: float = 20.0
    back_s: float = 100e-9
    max_cfo_ppm: float = 45.0


@dataclass(frozen=True)
class UwbReception:
    """Result of :func:`receive`. Arrays indexed by antenna have one entry per input row.

    ``toa_sample`` is the STS-derived first path when an STS is present, else the preamble one. ``clock_offset`` is
    (transmitter rate / receiver rate) - 1, Doppler included. ``sts_confidence`` is the despread amplitude of the first
    path a noise-floor-only detector would report, in units of the standard deviation that the energy actually received
    during the STS would produce by chance; ``sts_ok`` requires it to exceed the noise factor and the STS and preamble
    first paths to agree within 3 ns. ``cir`` is antenna 0's preamble impulse response at the input rate, whose sample
    ``cir_origin`` corresponds to input index ``cir_origin_sample``.
    """

    detected: bool
    toa_sample: float = float("nan")
    preamble_toa_sample: float = float("nan")
    sts_toa_sample: float = float("nan")
    unchecked_sts_toa_sample: float = float("nan")
    sts_confidence: float = float("nan")
    sts_ok: bool | None = None
    cfo_hz: float = float("nan")
    clock_offset: float = float("nan")
    snr_db: float = float("nan")
    power_w: float = float("nan")
    first_path: np.ndarray | None = None
    cir: np.ndarray | None = None
    cir_origin: int = 0
    cir_origin_sample: float = float("nan")
    phr_ok: bool | None = None
    psdu: bytes | None = None
    fcs_ok: bool | None = None
    corrected_symbols: int = 0


@njit(cache=True)
def _resample_uniform(x: np.ndarray, start: float, step: float, table: np.ndarray, out: np.ndarray) -> None:
    """Band-limited read of ``x`` at ``start + step * m``; samples outside ``x`` are zero."""
    phases, taps = table.shape[0] - 1, table.shape[1]
    half = taps // 2
    for m in range(out.size):
        pos = start + step * m
        whole = int(np.floor(pos))
        w = (pos - whole) * phases
        ip = int(w)
        w -= ip
        acc = 0.0 + 0.0j
        for k in range(taps):
            j = whole - half + 1 + k
            if 0 <= j < x.size:
                acc += x[j] * (table[ip, k] * (1.0 - w) + table[ip + 1, k] * w)
        out[m] = acc


def _interp_table() -> np.ndarray:
    k = np.arange(-_INTERP_HALF + 1, _INTERP_HALF + 1)
    u = k[None, :] - np.arange(_INTERP_PHASES + 1)[:, None] / _INTERP_PHASES
    win = np.i0(8.0 * np.sqrt(np.clip(1.0 - (u / _INTERP_HALF) ** 2, 0.0, 1.0))) / np.i0(8.0)
    table = np.sinc(u) * win
    return table / table.sum(axis=1, keepdims=True)


_TABLE = _interp_table()


def _acquire(z: np.ndarray, config: HrpConfig, osr: int, search: FirstPathSearch) -> tuple[np.ndarray, int, float] | None:
    """Symbol correlations, one preamble symbol start and a coarse CFO from differential accumulation of ``z``."""
    code = np.zeros(config.preamble_symbol().size * osr)
    code[::osr] = config.preamble_symbol()
    period = code.size
    t_sym = period / (osr * CHIP_RATE_HZ)
    drift = search.max_cfo_ppm * 1e-6 * period  # samples per symbol: the accumulation must not smear over a pulse
    span = min(config.psr, _ACQ_SYMBOLS, max(8, int(2 / drift))) - 1
    if z.size < (span + 2) * period:
        return None
    max_cfo = search.max_cfo_ppm * 1e-6 * config.center_hz
    grid = max(0, int(np.ceil((max_cfo * t_sym - 0.4) / 0.5)))  # keep intra-symbol rotation below 0.4 cycle
    best = None
    for h in range(-grid, grid + 1):
        f_h = 0.5 * h / t_sym
        rot = np.exp(-2j * np.pi * f_h * np.arange(period) / (osr * CHIP_RATE_HZ))
        c = correlate(z, code * np.conj(rot), mode="valid", method="fft")
        d = c[period:] * np.conj(c[:-period])
        rows = -(-d.size // period)
        acc = np.cumsum(np.concatenate([d, np.zeros(rows * period - d.size)]).reshape(rows, period), axis=0)
        acc[span:] -= acc[:-span].copy()
        flat = acc[span - 1 :].ravel()[: max(d.size - (span - 1) * period, 1)]
        n0 = int(np.argmax(np.abs(flat)))
        if best is None or abs(flat[n0]) > best[0]:
            energy = np.sum(np.abs(c[n0 : n0 + span * period + 1 : period]) ** 2)
            phase = np.angle(flat[n0] * np.exp(-2j * np.pi * f_h * t_sym))
            best = (abs(flat[n0]), abs(flat[n0]) / energy, c, n0, f_h + phase / (2 * np.pi * t_sym))
    if best is None or best[1] < min(0.7, 4.0 / np.sqrt(span)):
        return None
    return best[2], best[3], best[4]


def _find_sfd(c: np.ndarray, n0: int, cfo: float, config: HrpConfig, osr: int) -> tuple[float, float] | None:
    """Locate the first sample after the SFD and refine the CFO over the preamble."""
    period = config.preamble_symbol().size * osr
    t_sym = period / (osr * CHIP_RATE_HZ)
    sfd = sfd_sequence(config.sfd)
    pattern = np.concatenate([np.ones(_SFD_LEAD), sfd])
    for lag in (0, 4, 16, 64, 256, 1024):
        step = period * (1.0 - cfo / config.center_hz)
        first = -int(n0 // step)
        k = np.arange(first, first + int((c.size - 1 - n0 - first * step) // step) + 1)
        s = c[np.round(n0 + k * step).astype(np.int64)] * np.exp(-2j * np.pi * cfo * k * t_sym)
        if k.size < pattern.size:
            return None
        score = correlate(s, pattern, mode="valid", method="direct")
        j = int(np.argmax(np.abs(score)))
        sync = s[max(j + _SFD_LEAD - config.psr + _CIR_SKIP, 0) : j + _SFD_LEAD]
        if lag and 2 * lag <= sync.size:
            cfo += float(np.angle(np.sum(sync[lag:] * np.conj(sync[:-lag])))) / (2 * np.pi * lag * t_sym)
    window = s[j : j + pattern.size]
    if np.abs(score[j]) ** 2 < 0.35 * np.sum(pattern**2) * np.sum(np.abs(window) ** 2):
        return None
    step = period * (1.0 - cfo / config.center_hz)
    return n0 + (k[j] + _SFD_LEAD + sfd.size) * step, cfo


def _raised_cosine(u: np.ndarray) -> np.ndarray:
    """Matched-filter output of the roll-off 0.5 reference pulse at ``u`` chips from its peak."""
    den = 1.0 - u**2
    near = np.abs(den) < 1e-9  # noqa: PLR2004
    return np.where(near, np.pi / 4 * np.sinc(1.0), np.sinc(u) * np.cos(np.pi * 0.5 * u) / np.where(near, 1.0, den))


def _first_path(h: np.ndarray, sigma: np.ndarray | float, osr: int, search: FirstPathSearch) -> float:
    """Earliest path of an impulse response by search, subtract and readjust (Falsi et al., EURASIP JASP 2006).

    Returns its fractional lag index into ``h``.
    """
    spec = np.fft.fft(h)
    up = np.zeros(h.size * _UPSAMPLE, dtype=np.complex128)
    half = h.size // 2
    up[:half], up[-half:] = spec[:half], spec[-half:]
    fine = np.fft.ifft(up) * _UPSAMPLE
    rate = osr * _UPSAMPLE  # fine samples per chip
    noise = np.repeat(np.broadcast_to(sigma, h.shape), _UPSAMPLE)
    peak = int(np.argmax(np.abs(fine)))
    lo = max(0, peak - round(search.back_s * CHIP_RATE_HZ * rate))
    hi = min(fine.size, peak + 2 * rate)
    grid = np.arange(lo, hi)
    target = fine[lo:hi]
    floor = np.maximum(search.noise_factor * noise[lo:hi], abs(fine[peak]) * 10 ** (-search.dynamic_range_db / 20))
    delays: list[float] = []
    residual = target
    for _ in range(_MAX_COMPONENTS):
        mag = np.abs(residual)
        mag_ok = np.where(mag >= floor, mag, 0.0)
        i = int(np.argmax(mag_ok))
        if mag_ok[i] == 0.0:
            break
        shift = 0.0
        if 0 < i < mag.size - 1:
            a, b, c = mag[i - 1], mag[i], mag[i + 1]
            shift = float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5)) if a - 2 * b + c < 0 else 0.0
        if any(abs(grid[i] + shift - d) < 0.5 * rate for d in delays):
            break  # what is left next to a found path is pulse mismatch, not a new path
        delays.append(float(grid[i] + shift))
        basis = _raised_cosine((grid[:, None] - np.array(delays)[None, :]) / rate)
        residual = target - basis @ np.linalg.lstsq(basis, target, rcond=None)[0]
    if not delays:
        return peak / _UPSAMPLE
    level = np.abs(np.linalg.lstsq(_raised_cosine((grid[:, None] - np.array(delays)[None, :]) / rate), target, rcond=None)[0])
    # Several paths inside one pulse leave a misfit that looks like a weak path ahead of them
    trusted = [d for d, a in zip(delays, level, strict=True) if not any(0.0 < e - d < rate and a < _MERGED_RATIO * b for e, b in zip(delays, level, strict=True))]
    return min(trusted) / _UPSAMPLE


def _noise_sigma(h: np.ndarray) -> float:
    """Complex noise standard deviation from the median magnitude (most lags carry no path)."""
    return float(np.median(np.abs(h)) / np.sqrt(np.log(2.0)))


def _sts_timing(
    y: np.ndarray, chips: np.ndarray, config: HrpConfig, osr: int, search: FirstPathSearch, sigma_sample: float, half: int
) -> tuple[np.ndarray, float, float, float]:
    """STS impulse response of every antenna (lags ``-half .. half-1``) with checked and unchecked first paths.

    The checked detector scales its threshold with the energy received at the pulse instants of each lag, which includes
    any interference; the unchecked one uses only the thermal noise measured on the preamble. The last value is the
    unchecked first path's amplitude in units of the energy-based standard deviation.
    """
    pulses = sts_pulses(config.sts_key, config.sts_v, chips.size).reshape(chips.shape)
    width = (chips.shape[1] - 1) * config.sts_spread * osr + 1
    response = np.zeros((y.shape[0], 2 * half), dtype=np.complex128)
    power = np.zeros(2 * half)
    template = np.zeros(width)
    for row, first in zip(pulses, chips[:, 0], strict=True):
        template[:: config.sts_spread * osr] = row
        seg = y[:, first - half : first + half + width - 1]
        for i, s in enumerate(seg):
            response[i] += correlate(s, template, mode="valid", method="fft") / chips.size
        power += correlate(np.abs(seg[0]) ** 2, np.abs(template), mode="valid", method="fft") / chips.size
    local = np.sqrt(np.maximum(power, 0.0) / chips.size)
    checked = _first_path(response[0], local, osr, search)
    unchecked = _first_path(response[0], sigma_sample / np.sqrt(chips.size), osr, search)
    i = min(round(unchecked), 2 * half - 1)
    return response, checked, unchecked, float(np.abs(response[0, max(i - 1, 0) : i + 2]).max() / max(local[i], 1e-300))


def _decode(y: np.ndarray, origin: int, config: HrpConfig, osr: int) -> tuple[bool, bytes | None, bool, int]:
    """(PHR valid, PSDU, FCS valid, corrected RS symbols) from channel-matched samples; chip 0 is at ``origin``."""

    def metrics(layout: dict[str, tuple[int, int]], field: str) -> np.ndarray:
        m = symbol_map(config, layout, field)
        idx = origin + osr * m.chip
        soft = np.where(idx < y.size, y[np.minimum(idx, y.size - 1)].real, 0.0)
        return np.sum(soft * m.polarity, axis=2) @ m.amplitudes.T

    polys, k = (K7_POLYS, _K7) if config.constraint_length == _K7 else (K3_POLYS, 3)
    phr_soft = metrics(frame_layout(config, 0), "phr")
    word, ok = secded_correct(viterbi_decode(phr_soft, polys, k, terminated=k == _K7)[:PHR_BITS])
    if not ok:
        return False, None, False, 0
    length_bits = word[2:9] if not config.hprf else word[2:12] if config.sts_gap_index else word[:12]
    length = int("".join(map(str, length_bits)), 2)
    layout = frame_layout(config, length)
    if length == 0 or origin + osr * layout["psdu"][1] > y.size + osr * 8:
        return True, b"" if length == 0 else None, False, 0
    soft = metrics(layout, "psdu")
    if k == _K7:
        bits, fixed = viterbi_decode(soft, polys, k)[: 8 * length], 0
    else:
        coded = viterbi_decode(np.concatenate([phr_soft, soft]), polys, k)[PHR_BITS:-2]
        bits, fixed = rs_decode(coded, 8 * length)
    psdu = bits_to_bytes(bits)
    return True, psdu, length > 2 and fcs16(psdu[:-2]) == psdu[-2:], fixed  # noqa: PLR2004


def receive(iq: np.ndarray, config: HrpConfig, *, osr: int = 2, search: FirstPathSearch | None = None) -> UwbReception:
    """Receive the strongest packet of format ``config`` in ``iq`` at ``osr * 499.2 MHz``.

    ``iq`` is ``(N,)`` or ``(antennas, N)``; antenna 0 is used for detection and timing, and ``first_path`` holds the
    first-path phasor of every antenna for phase-difference angle of arrival.
    """
    search = search or FirstPathSearch()
    x = np.atleast_2d(np.asarray(iq, dtype=np.complex128))
    fs = osr * CHIP_RATE_HZ
    taps = pulse_taps(osr)
    acquired = _acquire(oaconvolve(x[0], taps, mode="same"), config, osr, search)
    located = None if acquired is None else _find_sfd(acquired[0], acquired[1], acquired[2], config, osr)
    if located is None:
        return UwbReception(detected=False)
    marker, cfo = located  # input index of the first post-SFD chip (strongest path), carrier offset
    step = 1.0 - cfo / config.center_hz

    # Remove the carrier (phase reference: the marker), pulse-match, and move to the transmitter's time base.
    symbol = np.zeros(config.preamble_symbol().size * osr)
    symbol[::osr] = config.preamble_symbol()
    head = (config.psr + sfd_sequence(config.sfd).size) * symbol.size
    margin = round(0.5e-6 * fs)
    tail = int((x.shape[1] - marker) / step) + margin
    origin = head + margin  # index in y of the marker
    carrier = np.exp(-2j * np.pi * cfo / fs * (np.arange(x.shape[1]) - marker))
    y = np.empty((x.shape[0], origin + tail), dtype=np.complex128)
    for row, out in zip(x, y, strict=True):
        _resample_uniform(oaconvolve(row * carrier, taps, mode="same"), marker - step * origin, step, _TABLE, out)

    period, energy = symbol.size, float(np.sum(symbol**2))
    first_symbol = _CIR_SKIP if marker - step * head >= 0 else int(np.ceil((step * head - marker) / (step * period))) + 1
    sync = y[:, margin + first_symbol * period : margin + config.psr * period].reshape(x.shape[0], -1, period).mean(axis=1)
    cir = np.fft.ifft(np.fft.fft(sync, axis=1) * np.conj(np.fft.fft(symbol)), axis=1) / energy
    centre = period // 2
    cir = np.roll(cir, centre, axis=1)
    sigma = _noise_sigma(cir[0])
    lag = _first_path(cir[0], sigma, osr, search)
    result: dict[str, object] = {
        "cfo_hz": cfo,
        "clock_offset": cfo / config.center_hz,
        "snr_db": 20 * np.log10(np.max(np.abs(cir[0])) / max(sigma, 1e-300)),
        "power_w": float(np.mean(np.abs(x[0, max(0, round(marker - step * head)) : max(1, round(marker))]) ** 2)),
        "cir": cir[0],
        "cir_origin": centre,
        "cir_origin_sample": marker,
    }
    psdu = b""
    if config.sts_config != 3:  # noqa: PLR2004
        span = round(_RAKE_SPAN_S * fs)
        near = cir[0, centre - span : centre + span]
        weights = np.where(np.abs(near) >= max(3 * sigma, 0.1 * np.abs(near).max()), near, 0.0)
        combined = correlate(y[0], weights, mode="full", method="fft")[near.size - 1 :]  # sample n holds lag -span
        phr_ok, psdu, fcs_ok, fixed = _decode(combined, margin - span, config, osr)
        result |= {"phr_ok": phr_ok, "psdu": psdu, "fcs_ok": fcs_ok, "corrected_symbols": fixed}

    preamble_toa = toa = marker + step * (lag - centre)
    response, at = cir, lag
    if config.sts_config and psdu is not None:
        chips = margin + osr * sts_pulse_chips(config, frame_layout(config, len(psdu)))
        if chips[-1, -1] + centre <= y.shape[1]:
            sigma_sample = sigma * np.sqrt(energy * (config.psr - first_symbol))
            response, at, unchecked, confidence = _sts_timing(y, chips, config, osr, search, sigma_sample, centre)
            toa = marker + step * (at - centre)
            agree = abs(toa - preamble_toa) <= _STS_AGREEMENT_S * fs
            result |= {"sts_toa_sample": toa, "unchecked_sts_toa_sample": marker + step * (unchecked - centre), "sts_confidence": confidence}
            result["sts_ok"] = bool(confidence >= search.noise_factor and agree)
    phasors = np.empty(x.shape[0], dtype=np.complex128)  # every antenna read at antenna 0's first-path delay
    for i, h in enumerate(response):
        _resample_uniform(np.ascontiguousarray(h), at, 1.0, _TABLE, phasors[i : i + 1])
    result |= {"preamble_toa_sample": preamble_toa, "toa_sample": toa, "first_path": phasors}
    return UwbReception(detected=True, **result)
