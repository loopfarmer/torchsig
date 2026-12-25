"""Direct-sequence receivers: acquisition, code/carrier tracking, interference cancellation, blind detection and theory.

Sample ``n`` of every ``iq`` argument is taken at ``n / sample_rate_hz``; delays are the arrival time of the leading edge
of chip 0 on that axis. Sources: Kaplan & Hegarty, "Understanding GPS/GNSS", ch. 8 (acquisition and loops); Pursley,
IEEE Trans. Comm. 25(8), 1977 (asynchronous CDMA); Gardner, IEEE Trans. Comm. 36(8), 1988 and Proakis (cyclostationary
lines and error rates).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy import fft as sfft
from scipy.signal import oaconvolve
from scipy.special import erfc, gammaincinv, gammaln, logsumexp
from scipy.stats import gamma, ncx2

from torchsig.protocols.spread_spectrum import _pulses
from torchsig.protocols.spread_spectrum.dsss import (
    CdmaUser,
    DsssWaveform,
    TelemetryBurstConfig,
    TelemetryHeader,
    bits_to_bytes,
    bytes_to_bits,
    crc16_ccitt,
    psk_bits,
    psk_symbols,
    spread,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "Acquisition",
    "DespreadTrack",
    "LineDetection",
    "TelemetryPacket",
    "acquire",
    "cdma_effective_ebn0_db",
    "chip_matched_filter",
    "cyclic_correlation_detector",
    "delay_multiply_detector",
    "delay_multiply_pd",
    "demodulate_telemetry_burst",
    "despread",
    "power_law_detector",
    "psk_ber",
    "sample_at",
    "successive_interference_cancellation",
    "track",
]


def chip_matched_filter(iq: np.ndarray, sample_rate_hz: float, chip_rate_hz: float, *, pulse: str = "rrc", rolloff: float = 0.35, bt: float = 0.5) -> np.ndarray:
    """Correlate with the chip pulse: output ``n`` is the soft value of a chip whose leading edge is at sample ``n``.

    A unit chip gives 1.0; white noise of variance ``s2`` gives variance ``s2 * chip_rate / sample_rate``. Rectangular
    chips at few samples per chip are noisier because the edge samples straddle two chips: ``s2 / (n - 0.5)`` for a
    whole number ``n`` of samples per chip.
    """
    table = _pulses.linear_pulse(pulse, rolloff, bt)
    sps = sample_rate_hz / chip_rate_hz
    lo, hi = int(np.floor(table.lo * sps)), int(np.ceil(table.hi * sps))
    m = np.arange(lo, hi + 1)
    # rectangular chips: weight each sample by the part of its cell inside the chip, which keeps the timing unbiased
    taps = np.maximum(np.minimum(m + 0.5, sps) - np.maximum(m - 0.5, 0.0), 0.0) if pulse == "rect" else table(m / sps)
    # y[n] = sum_m x[n + m] taps[m] / sum(taps^2)
    full = oaconvolve(np.asarray(iq, dtype=np.complex128), taps[::-1] / np.sum(taps**2))
    return full[hi : hi + len(iq)]


@dataclass(frozen=True, eq=False)
class Acquisition:
    """Peak of a delay-Doppler search. ``statistic`` is exceeded by noise anywhere in the search with probability ``pfa``."""

    delay_s: float
    doppler_hz: float
    statistic: float
    threshold: float
    detected: bool
    amplitude: float
    snr_db: float


def acquire(
    iq: np.ndarray,
    template: DsssWaveform,
    doppler_hz: np.ndarray,
    *,
    pfa: float = 1e-3,
    num_blocks: int = 1,
    max_delay_s: float | None = None,
) -> Acquisition:
    """Parallel code-phase search of ``template`` (chips known to the receiver) over a Doppler grid.

    The template is cut into ``num_blocks`` equal blocks that are correlated coherently and summed non-coherently. Delays
    run from 0 to ``max_delay_s`` (default: every delay at which the whole template fits). The noise level is taken from
    the median of the search surface, so the threshold ignores signal power. Doppler bins should be no wider than
    ``2 / (3 * T_block)``; code Doppler inside the template is included through ``template.carrier_hz``.
    """
    fs = template.sample_rate_hz
    n_t = round(template.duration_s * fs)
    n = len(iq)
    if num_blocks < 1 or n_t < num_blocks:
        raise ValueError("template is too short for num_blocks")
    n_lag = n - n_t + 1
    if max_delay_s is not None:
        n_lag = min(n_lag, int(np.floor(max_delay_s * fs)) + 1)
    if n_lag < 1:
        raise ValueError("iq is shorter than the template")
    doppler_hz = np.atleast_1d(np.asarray(doppler_hz, dtype=np.float64))
    nfft = sfft.next_fast_len(n)
    spec = sfft.fft(np.asarray(iq, dtype=np.complex128), nfft)
    edges = np.linspace(0, n_t, num_blocks + 1).astype(int)
    stationary = replace(template, start_s=0.0, doppler_hz=0.0, phase_rad=0.0)
    surface = np.empty((doppler_hz.size, n_lag))
    coherent = None
    energy = 1.0
    for i, fd in enumerate(doppler_hz):
        ref = (replace(stationary, doppler_hz=float(fd)) if template.carrier_hz else stationary).read(0, n_t).astype(np.complex128)
        if not template.carrier_hz:
            ref *= np.exp(2j * np.pi * fd * np.arange(n_t) / fs)
        energy = float(np.sum(np.abs(ref) ** 2))
        power = np.zeros(n_lag)
        for a, b in pairwise(edges):
            block = np.zeros(nfft, dtype=np.complex128)
            block[a:b] = ref[a:b]
            coherent = sfft.ifft(spec * np.conj(sfft.fft(block)))[:n_lag]
            power += np.abs(coherent) ** 2
        surface[i] = power
    # noise-only cells are Gamma(num_blocks, scale)
    scale = np.median(surface) / gammaincinv(num_blocks, 0.5)
    i, k = np.unravel_index(int(np.argmax(surface)), surface.shape)
    peak = surface[i, k]
    frac = _parabola(np.sqrt(surface[i, k - 1 : k + 2])) if 0 < k < n_lag - 1 else 0.0
    fd = float(doppler_hz[i])
    if 0 < i < doppler_hz.size - 1:
        fd += _parabola(np.sqrt(surface[i - 1 : i + 2, k])) * 0.5 * float(doppler_hz[i + 1] - doppler_hz[i - 1])
    threshold = float(gamma.isf(pfa / surface.size, num_blocks))
    statistic = float(peak / scale)
    # each block holds energy/num_blocks, so |A|^2 = (peak - noise) * num_blocks / energy^2
    amplitude = float(np.sqrt(max(peak - num_blocks * scale, 0.0) * num_blocks) / energy)
    snr = max(statistic / num_blocks - 1.0, 1e-12)
    if template.pulse == "rect":
        frac += _edge_lag(replace(stationary, doppler_hz=fd if template.carrier_hz else 0.0), n_t) - 0.5
    return Acquisition((k + frac) / fs, fd, statistic, threshold, statistic > threshold, amplitude, float(10 * np.log10(snr)))


def _edge_lag(template: DsssWaveform, count: int) -> float:
    """Mean time in samples from a hard chip edge of the template to the first sample after it.

    A received edge at an arbitrary delay lags by half a sample on average. The template lags by anything from 0 to 1,
    because its edges can keep a fixed relation to the sample grid.
    """
    u = template._chip_phase(np.arange(count) / template.sample_rate_hz)  # noqa: SLF001
    chip = np.floor(u)
    first = np.diff(chip, prepend=-1.0) > 0.0
    return float(np.mean((u - chip)[first])) * template.sample_rate_hz / template.chip_rate_hz


def _parabola(y: np.ndarray) -> float:
    d = y[0] - 2.0 * y[1] + y[2]
    return 0.0 if d >= 0.0 else float(np.clip(0.5 * (y[0] - y[2]) / d, -0.5, 0.5))


@njit(cache=True, nogil=True)
def _cubic(y: np.ndarray, x: float) -> complex:
    i = int(np.floor(x))
    if i < 0 or i >= y.size:
        return 0.0 + 0.0j
    f = x - i
    a = -f * (f - 1.0) * (f - 2.0) / 6.0
    b = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0
    c = -(f + 1.0) * f * (f - 2.0) / 2.0
    d = (f + 1.0) * f * (f - 1.0) / 6.0
    acc = b * y[i]
    if i >= 1:
        acc += a * y[i - 1]
    if i + 1 < y.size:
        acc += c * y[i + 1]
    if i + 2 < y.size:
        acc += d * y[i + 2]
    return acc


@njit(cache=True, nogil=True)
def sample_at(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cubic interpolation of complex ``y`` at fractional indices ``x`` (zero outside)."""
    out = np.empty(x.size, np.complex128)
    for i in range(x.size):
        out[i] = _cubic(y, x[i])
    return out


@njit(cache=True, nogil=True)
def _track_core(
    y: np.ndarray, fs: float, code: np.ndarray, sf: int, rc: float, t0: float, fd0: float, inv_fc: float, n_sym: int, dll: float, pll: float, qpsk: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prompt = np.zeros(n_sym, np.complex128)
    delay = np.zeros(n_sym)
    doppler = np.zeros(n_sym)
    phase = np.zeros(n_sym)
    t_sym = sf / rc
    zeta = np.sqrt(0.5)
    wn = pll * 8.0 * zeta / (4.0 * zeta**2 + 1.0)  # natural frequency for noise bandwidth `pll`
    t, fd, ph = t0, fd0, 0.0
    n_code = code.size
    n = 0
    while n < n_sym:
        tc = 1.0 / (rc * (1.0 + fd * inv_fc))
        early = p = late = 0.0 + 0.0j
        for k in range(sf):
            c = np.conj(code[(n * sf + k) % n_code])
            tk = t + k * tc
            rot = c * np.exp(-1j * (ph + 2.0 * np.pi * fd * (k + 0.5) * tc))  # the pulse is centred half a chip after its edge
            p += rot * _cubic(y, tk * fs)
            early += rot * _cubic(y, (tk - 0.5 * tc) * fs)
            late += rot * _cubic(y, (tk + 0.5 * tc) * fs)
        p /= sf
        prompt[n], delay[n], doppler[n] = p, t - n * t_sym, fd
        phase[n] = ph
        mag = abs(early) + abs(late)
        if abs(p) > 0.0 and mag > 0.0:
            if qpsk:
                q = p * np.exp(-0.25j * np.pi)
                turns = np.round(np.angle(q) / (0.5 * np.pi))
                err = np.angle(q) - turns * 0.5 * np.pi
            else:
                err = np.angle(p if p.real >= 0.0 else -p)
            ph += 2.0 * np.pi * fd * sf * tc + (err if n == 0 else 2.0 * zeta * wn * t_sym * err)  # first symbol: phase snap
            fd += wn**2 * t_sym * err / (2.0 * np.pi) if n else 0.0
            t += sf * tc + 4.0 * dll * t_sym * 0.5 * (abs(late) - abs(early)) / mag * tc
        else:
            t += sf * tc
            ph += 2.0 * np.pi * fd * sf * tc
        n += 1
    return prompt, delay, doppler, phase


@dataclass(frozen=True, eq=False)
class DespreadTrack:
    """Per-symbol loop outputs. ``delay_s`` is the code delay of the stream's chip 0 (constant for a static link);
    ``phase_rad`` is the carrier phase at the leading edge of each symbol.
    """

    symbols: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    phase_rad: np.ndarray


def track(
    iq: np.ndarray,
    sample_rate_hz: float,
    code: np.ndarray,
    chip_rate_hz: float,
    *,
    delay_s: float,
    doppler_hz: float,
    num_symbols: int,
    spreading_factor: int | None = None,
    carrier_hz: float | None = None,
    scheme: str = "bpsk",
    dll_bandwidth_hz: float = 20.0,
    pll_bandwidth_hz: float = 200.0,
    pulse: str = "rrc",
    rolloff: float = 0.35,
    bt: float = 0.5,
) -> DespreadTrack:
    """Second-order decision-directed Costas PLL and first-order non-coherent early-late DLL, updated every symbol.

    With ``carrier_hz`` the DLL is carrier-aided. Early/late spacing is +/-0.5 chip. Loop bandwidths are one-sided noise
    bandwidths and must be well below the symbol rate. Needs at least two samples per chip.
    """
    sf = len(code) if spreading_factor is None else int(spreading_factor)
    symbol_rate = chip_rate_hz / sf
    if max(dll_bandwidth_hz, pll_bandwidth_hz) > 0.1 * symbol_rate:
        raise ValueError("loop bandwidth must not exceed one tenth of the symbol rate")
    if sample_rate_hz < 2.0 * chip_rate_hz:
        raise ValueError("tracking needs at least two samples per chip")
    y = chip_matched_filter(iq, sample_rate_hz, chip_rate_hz, pulse=pulse, rolloff=rolloff, bt=bt)
    out = _track_core(
        y,
        float(sample_rate_hz),
        np.asarray(code, dtype=np.complex128),
        sf,
        float(chip_rate_hz),
        float(delay_s),
        float(doppler_hz),
        1.0 / carrier_hz if carrier_hz else 0.0,
        int(num_symbols),
        float(dll_bandwidth_hz),
        float(pll_bandwidth_hz),
        scheme.endswith("qpsk"),
    )
    return DespreadTrack(*out)


@njit(cache=True, nogil=True)
def _despread_core(y: np.ndarray, fs: float, code: np.ndarray, sf: int, rc: float, t0: float, fd: float, n_sym: int) -> np.ndarray:
    out = np.zeros(n_sym, np.complex128)
    for n in range(n_sym):
        acc = 0.0 + 0.0j
        for k in range(n * sf, (n + 1) * sf):
            t = t0 + k / rc
            # the matched output carries the carrier phase of the pulse centre, half a chip after its leading edge
            acc += np.conj(code[k % code.size]) * _cubic(y, t * fs) * np.exp(-2j * np.pi * ((fd * (t + 0.5 / rc)) % 1.0))
        out[n] = acc / sf
    return out


def despread(
    iq: np.ndarray,
    sample_rate_hz: float,
    code: np.ndarray,
    chip_rate_hz: float,
    *,
    delay_s: float,
    num_symbols: int,
    doppler_hz: float = 0.0,
    spreading_factor: int | None = None,
    carrier_hz: float | None = None,
    pulse: str = "rrc",
    rolloff: float = 0.35,
    bt: float = 0.5,
) -> np.ndarray:
    """Open-loop despreading at known delay and Doppler; phase is referenced to time zero. Mean of the matched chips."""
    sf = len(code) if spreading_factor is None else int(spreading_factor)
    y = chip_matched_filter(iq, sample_rate_hz, chip_rate_hz, pulse=pulse, rolloff=rolloff, bt=bt)
    rate = chip_rate_hz * (1.0 + (doppler_hz / carrier_hz if carrier_hz else 0.0))
    return _despread_core(y, float(sample_rate_hz), np.asarray(code, dtype=np.complex128), sf, float(rate), float(delay_s), float(doppler_hz), int(num_symbols))


def successive_interference_cancellation(iq: np.ndarray, users: Sequence[CdmaUser], *, passes: int = 1) -> tuple[list[np.ndarray], np.ndarray]:
    """Detect users strongest first, re-spread their hard decisions and subtract them.

    Delay, Doppler, carrier phase and code of each user are taken from its waveform (as if acquired and tracked: a wrong
    phase inverts or scrambles the bits); amplitude and bits are estimated from ``iq``. Further ``passes`` add each user back, re-detect and re-subtract. Returns bits per user (in
    input order) and the residual IQ. Coherent schemes only.
    """
    if any(u.scheme not in {"bpsk", "qpsk"} for u in users):
        raise ValueError("interference cancellation supports bpsk and qpsk users")
    residual = np.asarray(iq, dtype=np.complex128).copy()
    n = residual.size
    soft_power = [float(np.mean(np.abs(_user_symbols(residual, u)) ** 2)) for u in users]
    replicas = [np.zeros(n, dtype=np.complex128) for _ in users]
    bits: list[np.ndarray] = [np.empty(0, dtype=np.uint8) for _ in users]
    for _ in range(passes):
        for i in np.argsort(soft_power)[::-1]:
            u = users[i]
            residual += replicas[i]
            sym = _user_symbols(residual, u) * np.exp(-1j * u.waveform.phase_rad)
            bits[i] = psk_bits(sym, u.scheme)
            chips = spread(psk_symbols(bits[i], u.scheme), u.code, u.spreading_factor)
            ref = replace(u.waveform, chips=chips).read(0, n).astype(np.complex128)
            replicas[i] = ref * (np.vdot(ref, residual) / np.vdot(ref, ref))
            residual -= replicas[i]
    return bits, residual


def _user_symbols(iq: np.ndarray, u: CdmaUser) -> np.ndarray:
    w = u.waveform
    n_sym = np.size(w.chips) // u.spreading_factor
    return despread(
        iq,
        w.sample_rate_hz,
        u.code,
        w.chip_rate_hz,
        delay_s=w.start_s,
        num_symbols=n_sym,
        doppler_hz=w.doppler_hz,
        spreading_factor=u.spreading_factor,
        carrier_hz=w.carrier_hz,
        pulse=w.pulse,
        rolloff=w.rolloff,
        bt=w.bt,
    )


@dataclass(frozen=True)
class TelemetryPacket:
    """Decoded telemetry burst; ``start_s`` is the arrival time of the first preamble chip,
    measured over the whole burst when the CRC is good and over the preamble otherwise.
    """

    header: TelemetryHeader
    payload: bytes
    crc_ok: bool
    start_s: float
    doppler_hz: float
    amplitude: float
    snr_db: float


def demodulate_telemetry_burst(
    iq: np.ndarray, sample_rate_hz: float, config: TelemetryBurstConfig | None = None, *, max_doppler_hz: float = 2000.0, carrier_hz: float | None = None, pfa: float = 1e-4
) -> TelemetryPacket | None:
    """Acquire on the preamble plus sync word, track, and check the CRC. ``None`` when nothing is detected.

    ``snr_db`` is the per-symbol SNR after despreading, measured from the tracked symbols.
    Without ``carrier_hz`` code Doppler is ignored in the final timing, so ``start_s`` is off by half the chip slip over the
    burst (a quarter chip for 1.5 kHz at 403 MHz, 3 Mchip/s and 255 payload bytes).
    """
    cfg = config or TelemetryBurstConfig()
    code, n_sync = cfg.code, 16
    known = np.concatenate([np.zeros(cfg.preamble_symbols, dtype=np.uint8), bytes_to_bits(cfg.sync_word.to_bytes(2, "big"))])
    args = {"pulse": cfg.pulse, "rolloff": cfg.rolloff}
    template = DsssWaveform(spread(psk_symbols(known, "bpsk"), code), cfg.chip_rate_hz, sample_rate_hz, ramp_chips=cfg.ramp_chips, **args)
    t_sym = code.size / cfg.chip_rate_hz
    blocks = max(1, known.size // 16)
    step = 2.0 * blocks / (3.0 * known.size * t_sym)
    grid = step * np.arange(-np.ceil(max_doppler_hz / step), np.ceil(max_doppler_hz / step) + 1)
    acq = acquire(iq, template, grid, pfa=pfa, num_blocks=blocks)
    if not acq.detected:
        return None
    # second look, coherent over the whole known part, for a fine Doppler and delay estimate
    fine = acq.doppler_hz + np.arange(-6, 7) / (4.0 * known.size * t_sym)
    margin = 4.0 / cfg.chip_rate_hz
    first = max(0, int((acq.delay_s - margin) * sample_rate_hz))
    stop = min(len(iq), int((acq.delay_s + margin + template.duration_s) * sample_rate_hz) + 2)
    if stop - first < round(template.duration_s * sample_rate_hz):
        return None
    acq2 = acquire(iq[first:stop], template, fine, pfa=pfa)
    delay = acq2.delay_s + first / sample_rate_hz
    n_avail = int((len(iq) / sample_rate_hz - delay) / t_sym)
    min_bits = known.size + 8 * 8
    if n_avail < min_bits:
        return None
    trk = track(
        iq,
        sample_rate_hz,
        code,
        cfg.chip_rate_hz,
        delay_s=delay,
        doppler_hz=acq2.doppler_hz,
        num_symbols=min(n_avail, known.size + 8 * (6 + 255 + 2)),
        carrier_hz=carrier_hz,
        dll_bandwidth_hz=0.002 / t_sym,
        pll_bandwidth_hz=0.03 / t_sym,
        **args,
    )
    sign = np.sign(np.sum(trk.symbols[2 : known.size] * (1.0 - 2.0 * known[2:])).real) or 1.0
    sym = trk.symbols * sign
    body = psk_bits(sym, "bpsk")[cfg.preamble_symbols + n_sync :]
    header, length = TelemetryHeader.unpack(bits_to_bytes(body[:48]))
    need = 8 * (6 + length + 2)
    if body.size < need:
        return TelemetryPacket(header, b"", crc_ok=False, start_s=delay, doppler_hz=acq2.doppler_hz, amplitude=acq2.amplitude, snr_db=acq2.snr_db)
    raw = bits_to_bytes(body[:need])
    used = sym[2 : known.size + need]
    amp = float(np.mean(np.abs(used.real)))
    snr = amp**2 / max(2.0 * float(np.var(np.abs(used.real))), 1e-15)
    ok = crc16_ccitt(raw[:-2]) == int.from_bytes(raw[-2:], "big")
    fd = float(np.mean(trk.doppler_hz[known.size // 2 : known.size + need]))
    if ok:  # every bit is known now: arrival time from the whole burst instead of the preamble
        chips = spread(psk_symbols(np.concatenate([known, bytes_to_bits(raw)]), "bpsk"), code)
        whole = replace(template, chips=chips, carrier_hz=carrier_hz)
        stop = min(len(iq), int((delay + margin + whole.duration_s) * sample_rate_hz) + 2)
        if stop - first >= round(whole.duration_s * sample_rate_hz):
            last = acquire(iq[first:stop], whole, fd + np.arange(-4, 5) / (4.0 * whole.duration_s))
            delay, fd = last.delay_s + first / sample_rate_hz, last.doppler_hz
    return TelemetryPacket(header, raw[6:-2], ok, float(delay), fd, amp, float(10 * np.log10(snr)))


# ---------------------------------------------------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------------------------------------------------


def psk_ber(ebn0_db: np.ndarray | float, scheme: str) -> np.ndarray:
    """Bit error rate in white noise: coherent BPSK/QPSK, differentially detected DBPSK/DQPSK (Proakis eq. 5.2-61, 5.2-69 ff.)."""
    g = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    if scheme in {"bpsk", "qpsk"}:
        return 0.5 * erfc(np.sqrt(g))
    if scheme == "dbpsk":
        return 0.5 * np.exp(-g)
    if scheme != "dqpsk":
        raise ValueError(f"unknown scheme {scheme!r}")
    a2, b2 = 2.0 * g * (1.0 - np.sqrt(0.5)), 2.0 * g * (1.0 + np.sqrt(0.5))
    n = np.arange(200)[(...,) + (None,) * np.ndim(g)]
    x = np.sqrt(a2 * b2)
    log_i0 = logsumexp(2 * n * np.log(np.maximum(x, 1e-300) / 2.0) - 2 * gammaln(n + 1), axis=0)
    return ncx2.sf(b2, 2, a2) - 0.5 * np.exp(log_i0 - 0.5 * (a2 + b2))


def cdma_effective_ebn0_db(ebn0_db: float, spreading_factor: int, interferer_power_db: Sequence[float], *, pulse: str = "rect", rolloff: float = 0.35, bt: float = 0.5) -> float:
    """``Eb/(N0 + I0)`` of BPSK user 0 among asynchronous users with random long codes (Pursley's Gaussian approximation).

    ``interferer_power_db`` is each interferer's power relative to the wanted user. For rectangular chips this is the
    classic ``SNR^2 = 1 / (N0/2Eb + sum(P_k/P_0) / 3N)`` with ``Eb/N0_eff = SNR^2 / 2``.
    """
    chi = _pulses.pulse_mui_factor(_pulses.linear_pulse(pulse, rolloff, bt))
    ratio = float(np.sum(10.0 ** (np.asarray(interferer_power_db, dtype=np.float64) / 10.0)))
    return float(-10.0 * np.log10(10.0 ** (-ebn0_db / 10.0) + chi * ratio / spreading_factor))


# ---------------------------------------------------------------------------------------------------------------------
# Blind detection
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LineDetection:
    """Strongest spectral line of a non-linear transform. ``p_value`` accounts for the number of bins searched."""

    frequency_hz: float
    statistic: float
    threshold: float
    detected: bool
    p_value: float


def _line_search(z: np.ndarray, fs: float, band_hz: tuple[float, float], pfa: float) -> LineDetection:
    n = z.size
    nfft = sfft.next_fast_len(n)
    spec = np.abs(sfft.fft(z, nfft)) ** 2
    f = sfft.fftfreq(nfft, 1.0 / fs)
    order = np.flatnonzero((f >= band_hz[0]) & (f <= band_hz[1]))
    order = order[np.argsort(f[order])]
    if order.size < 32:  # noqa: PLR2004
        raise ValueError("search band holds fewer than 32 resolution cells")
    p, f = spec[order], f[order]
    cells = max(1.0, (f[-1] - f[0]) * n / fs)
    # local noise level: median over ~64 neighbouring blocks, so a sloping spectrum does not raise false lines
    n_block = max(1, min(64, p.size // 256))
    edges = np.linspace(0, p.size, n_block + 1).astype(int)
    level = np.array([np.median(p[a:b]) for a, b in pairwise(edges)]) / np.log(2.0)
    centre = 0.5 * (edges[:-1] + edges[1:])
    s = p / np.interp(np.arange(p.size), centre, level)
    k = int(np.argmax(s))
    threshold = float(-np.log(-np.expm1(np.log1p(-pfa) / cells)))
    return LineDetection(float(f[k]), float(s[k]), threshold, bool(s[k] > threshold), float(-np.expm1(cells * np.log1p(-np.exp(-s[k])))))


def delay_multiply_detector(iq: np.ndarray, sample_rate_hz: float, *, delay_samples: int, band_hz: tuple[float, float], pfa: float = 1e-3) -> LineDetection:
    """Chip-rate line of ``x(t) * conj(x(t - d))``. ``d = 0`` is the envelope detector (blind to constant-envelope signals);
    half a chip is best for rectangular chips. ``band_hz`` must exclude zero frequency. The line sits at the chip rate.
    """
    if delay_samples < 0:
        raise ValueError("delay_samples must be non-negative")
    x = np.asarray(iq, dtype=np.complex128)
    z = x[delay_samples:] * np.conj(x[: x.size - delay_samples])
    return _line_search(z - np.mean(z), sample_rate_hz, band_hz, pfa)


def power_law_detector(iq: np.ndarray, sample_rate_hz: float, *, order: int, max_offset_hz: float, pfa: float = 1e-3) -> LineDetection:
    """Suppressed-carrier line of ``x^order`` (2 for BPSK, 4 for QPSK); ``frequency_hz`` is divided back to the carrier offset.

    For shaped pulses, chip-rate sidelines at ``k * chip_rate / order`` exist too, so keep ``max_offset_hz`` below that.
    """
    if order not in {2, 4}:
        raise ValueError("order must be 2 (BPSK) or 4 (QPSK)")
    if order * max_offset_hz > 0.5 * sample_rate_hz:
        raise ValueError("order * max_offset_hz exceeds the Nyquist band: the line would alias")
    x = np.asarray(iq, dtype=np.complex128)
    line = _line_search(x**order, sample_rate_hz, (-order * max_offset_hz, order * max_offset_hz), pfa)
    return replace(line, frequency_hz=line.frequency_hz / order)


def cyclic_correlation_detector(iq: np.ndarray, sample_rate_hz: float, cycle_hz: np.ndarray, *, num_bands: int = 8, pfa: float = 1e-3) -> LineDetection:
    """Spectral-correlation test at candidate cycle frequencies ``cycle_hz`` (e.g. chip-rate hypotheses).

    ``S(f) = X(f + a/2) conj(X(f - a/2))`` is integrated coherently inside ``num_bands`` frequency bands and
    non-coherently across them, which works for any pulse without choosing a delay. Each candidate is rounded to the
    ``1/T`` grid. The noise-only statistic is Gamma(num_bands); it is normalised by the two shifted power spectra.
    """
    x = np.asarray(iq, dtype=np.complex128)
    n = x.size
    spec = sfft.fftshift(sfft.fft(x))
    cycle_hz = np.atleast_1d(np.asarray(cycle_hz, dtype=np.float64))
    shifts = np.round(cycle_hz * n / sample_rate_hz).astype(int)
    if np.any(shifts <= 0) or np.any(shifts >= n // 2):
        raise ValueError("cycle frequencies must be positive and below half the sample rate")
    stats = np.empty(shifts.size)
    for i, m in enumerate(shifts):
        hi, lo = spec[m:], spec[: n - m]
        edges = np.linspace(0, n - m, num_bands + 1).astype(int)[:-1]
        cross = np.add.reduceat(hi * np.conj(lo), edges)
        norm = np.add.reduceat(np.abs(hi) ** 2 * np.abs(lo) ** 2, edges)
        stats[i] = np.sum(np.abs(cross) ** 2 / norm)
    k = int(np.argmax(stats))
    threshold = float(gamma.isf(-np.expm1(np.log1p(-pfa) / shifts.size), num_bands))
    p_value = float(-np.expm1(shifts.size * np.log1p(-gamma.sf(stats[k], num_bands))))
    return LineDetection(float(shifts[k] * sample_rate_hz / n), float(stats[k]), threshold, bool(stats[k] > threshold), p_value)


def delay_multiply_pd(snr: float, num_samples: int, pfa_cell: float) -> float:
    """Detection probability of the half-chip delay-and-multiply line for rectangular BPSK/QPSK chips in white noise.

    ``snr`` is the linear in-band signal-to-noise ratio per sample. The line amplitude is ``S/pi`` (fundamental of a
    50 % duty square wave); the background is ``N^2 + 2SN + S^2/2`` per sample. Single known cell, probability ``pfa_cell``.
    """
    lam = num_samples * (snr / np.pi) ** 2 / (1.0 + 2.0 * snr + 0.5 * snr**2)
    return float(ncx2.sf(-2.0 * np.log(pfa_cell), 2, 2.0 * lam))
