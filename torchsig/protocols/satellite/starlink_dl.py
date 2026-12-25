"""Starlink Ku-band user downlink: OFDM frames with the published synchronisation sequences and edge pilots.

Sources: T. E. Humphreys, P. A. Iannucci, Z. M. Komodromos, A. M. Graff, "Signal Structure of the Starlink Ku-Band
Downlink", IEEE Trans. Aerospace and Electronic Systems, 2023 (parameters, PSS eq. 35-37, SSS eq. 38-40, channel plan);
W. Qin et al., "Pilots and Other Predictable Elements of the Starlink Ku-Band Downlink", arXiv:2602.02627 (edge pilots,
eq. 34-35 and appendix A); W. Jardak and R. Adam, Sensors 23(6):3234, 2023 (tone comb near 11.325 GHz).

**Only the PSS, SSS, vacant cells and edge pilots are the real signal.** Every other cell is random: header content, the
low-entropy "T-code" symbols, user data and its LDPC coding, the coda sequences (CSS, CM1SS) are not reproduced, as
they are unpublished or described only statistically. Whether a frame slot is occupied is an independent random draw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np
import scipy.fft
import scipy.signal

from torchsig.sessions.clock import derive_seed

from .ccsds import _tone_cycles

__all__ = [
    "STARLINK_EDGE_PILOTS",
    "STARLINK_FRAME_RATE_HZ",
    "STARLINK_FRAME_SAMPLES",
    "STARLINK_SAMPLE_RATE_HZ",
    "StarlinkSource",
    "StarlinkToneSource",
    "StarlinkTrack",
    "starlink_channel_hz",
    "starlink_edge_pilots",
    "starlink_frame_cells",
    "starlink_pss",
    "starlink_replica",
    "starlink_sss",
    "track_starlink",
]

STARLINK_SAMPLE_RATE_HZ = 240e6
STARLINK_FRAME_RATE_HZ = 750.0
STARLINK_FRAME_SAMPLES = 320_000
_N, _NG, _SYMBOLS = 1024, 32, 302
_SPACING_HZ = STARLINK_SAMPLE_RATE_HZ / _N
_TAPS = 24  # one-sided length of the correlation-peak interpolator
_Q_PSS = 0xC1B5D191024D3DC3F8EC52FAA16F3958
_Q_SSS = int(
    "BD565D5064E9B3A94958F28624DED560946199F5B40F0E4FB5EFCB473B4C24B2D1E0BD01A6A04D5017DE91A8ECC0DA09EBFE57F9F1B44C532F161C583A42490A"
    "5C09F2A117F9A28F9B2FD547A74C44BABB4BE85DA6A62B1235E2AD084C00180142A8F7F357DEC4F31316BC58FA404909A3FCA7F88E421902B6A2580AE8030803"
    "F65809DB347F590DBC46F010EBE3A25C060D74429FC46BDF9B63719279798D232C5ABA274122FF66AD7E449F44CB40C49C24A1E2629F5BFE82CE531FDC34F8C6"
    "4A43A963F40D5B71BDE6FB2F13492D6F2E8544B21D449722C635180342CD0026A1E7F7E80E91B175E852F919767E5AF9B6E909AF362F5218E2B908DC005803",
    16,
)
STARLINK_EDGE_PILOTS = (*range(488, 496), *range(528, 536))
_Q_PILOT = (  # one 300-symbol base-4 string per pilot subcarrier, last OFDM symbol in the least significant digit
    "7634046DA45F89042D0117E163167D4AE832D857515F3CAD90337697FB8F1CD048EFEF559ECD79688BCBBF44D2FA9BDFAE639DB5D7B1DD2DDCE4EC9733C0D4DCCF3172A0EC34CC226C530E",
    "CD9AFAA654147A5FE2B407B51FFE15215B3A71624139619628A9C33E8E3A32E5146C09BD3EE9026CA52032D7FD38960FFC52599E9B8A7F6942334BD4C6D99D4331DEF5674570B245FBB25F",
    "02481A2B278B88F096C8D174D369D0CF6781B70EBD402D6A6F4C985DA6265866A8374DC0B3E4917146FE3274CA5D61C3F9A31CB8125F291155CBD4F4F84E93C0D854BBC54EE14443EC2DF8",
    "D8DC99C2654265B8C32450114C37E2B725A822F1054B46F272877122E47109F113D59E37DFF418FEA3627C7A5CC0A93ABA0F9408E958DF4179C4DE40CEF842D333632B3E77BEB34B2E6045",
    "3CC5CA83B0D33089B14C3B6AC3D1946359726B4966B2E966BE61124A5D53E22A73EDBEB383A92F06CA6CAA8A5B1ECE695465145E286EEE1804CD79A00C84FC80C87DE9DF572F9B54AE798B",
    "C77BD59D15C2C917EEC97FB479B9F0B2BF5D2ECCD80248D2AC68C84CEA11BAD18D9F6F31B6AFD783347943562E2C6832EA76828FCDAB31EFF6A9A88EA48E3AFA625B2FCDA7B99B0295E926",
    "6152EF153B85110FB0B7E24D8334B1C4196DE872B598767BC3CB4A4827A09D924AA7F57EB946F1981D036E3001934B10C9E22ABB6AF1F047B3A874CA95E68CBA67063F605FD05D532AAD3C",
    "CD8CACF9DEFACD2CB9811439D8B7E16F9E09BED47370207150A86DFE24EA1298CCB0907F5BAB67D4660462C6B10F74B8D9FA7B6F9EC1399B30B43AF622A894B2220B6B509A84AABB58D023",
    "CCBF3A16929836160CEC6EB7417AE6C37DC1E828CEFB60CE0E6C3B546A76B0AE1E7BC0E9577528B0F78F82A4104EA2C316B945D385200C7E5A1C5B48F5F9F9AF5C4BA920ACA3A599DB9974",
    "9CF72F5F5B95CE7342C925CF1AAF457F182C32810E2F7486705D5FA2D9C8923B0173FB206B46045C6F162BB9FFD051DB5E5900EFD2DE24D4BB3FE87DD776F00B5613A7D22B2821E139A599",
    "296319D723210189953BB730DC6046E4EC5FB48F9718D5B600A01578CAC3159B58EE8A306663921FBE78EE7C1E8E049B4230A14EB4954933AB64F67B396DD6DB12BCBB3CCA60EA79E0614B",
    "1017FBBD3D03981EE9F4424D473B8A73E136C777956EAEBD4CA51E9B70D9F5D10657F268595A5C3687D2DD06C98630F817CABEF3EE660822350A70F10A29A8740212A9CF7E7D814D60A69C",
    "712EA482B28E96676E65D09994965587314F2B562D0E750FE566E89205A8D4DFED2C4FAFFC5ED1EA6FB63EC13513444006B78ADFB4BDB6CB05470601C9F8F4901423069C9FBD68D292C16F",
    "584E9F48ACA08784E696644C78ED9684FC484F32AA1B4DA8E95457358DF89FE8B9D84D47F30D3CA2F2DDF0E76E57F14A44675326EDCF15052CB62B7DF0EBE623057605CF2406E25BD56B3B",
    "4AF2ECF32983A9E781852F6E90DC6CCE901863F527E038DA22C0CE02E44FA0563718D93E7454293962B43594CC2EE427FAE6F15C1238D9C85ABC4E303F3AEC3404A52310CAC0378665E19A",
    "084AA73DF9F60535829A716EC94D95AA6901B41E81AEF28B03F08CDE7D45425B1164009D56459C4286E269F4B8EBDBA8BF6FC79847B08A69F79AF6E6A7AF05DA504455BA72727DD7BE7744",
)


def starlink_channel_hz(channel: int) -> float:
    """Carrier (subcarrier 0) of channel 1..8; channels 1 and 2 have been observed vacant.

    The band midpoint, in the centre of the four vacant subcarriers, is half a subcarrier (117 kHz) lower.
    """
    if not 1 <= channel <= 8:  # noqa: PLR2004
        raise ValueError("channel must be in 1..8")
    return 10.7e9 + 0.5 * _SPACING_HZ + 0.25e9 * (channel - 0.5)


@lru_cache(maxsize=1)
def starlink_pss() -> np.ndarray:
    """Primary synchronisation sequence: 32-sample inverted prefix plus 8 repetitions of 128 samples, unit modulus."""
    k = np.arange(-_NG, _N)
    b = np.array([2 * (_Q_PSS >> i & 1) - 1 for i in range(_N // 8)])
    p = np.exp(1j * np.pi * ((k < _N // 8) - 0.25 - 0.5 * np.cumsum(b)[k % (_N // 8)]))
    p.flags.writeable = False
    return p


@lru_cache(maxsize=1)
def starlink_sss() -> np.ndarray:
    """Secondary synchronisation sequence as 1024 frequency cells; subcarriers 0, 1, 1022 and 1023 are zero."""
    x = np.zeros(_N, dtype=np.complex128)
    x[2 : _N - 2] = 1j ** np.array([_Q_SSS >> 2 * (k - 2) & 3 for k in range(2, _N - 2)])
    x.flags.writeable = False
    return x


@lru_cache(maxsize=1)
def starlink_edge_pilots() -> np.ndarray:
    """Edge pilots ``(300, 16)`` for OFDM symbols 2..301 on the subcarriers :data:`STARLINK_EDGE_PILOTS`."""
    s = np.array([[int(q, 16) >> 2 * (301 - i) & 3 for q in _Q_PILOT] for i in range(2, _SYMBOLS)])
    x = np.exp(0.5j * np.pi * (s + 0.5))
    x.flags.writeable = False
    return x


def _modulate(cells: np.ndarray) -> np.ndarray:
    """Time-domain frame (320 000 samples) of cells ``(302, 1024)``; row 0 is replaced by the PSS."""
    x = scipy.fft.ifft(cells, axis=1, norm="ortho")
    out = np.zeros(STARLINK_FRAME_SAMPLES, dtype=np.complex128)
    out[: _SYMBOLS * (_N + _NG)] = np.concatenate([x[:, -_NG:], x], axis=1).ravel()
    out[: _N + _NG] = starlink_pss()
    return out


def starlink_frame_cells(frame: int, *, occupancy: float = 1.0, qam16_fraction: float = 0.3, seed: int = 0) -> np.ndarray | None:
    """Frequency cells ``(302, 1024)`` of a frame, or ``None`` when the slot is empty; the truth of :class:`StarlinkSource`.

    Row 0 (PSS slot) is zero. Data symbols are independently 4QAM or, with probability ``qam16_fraction`` after the
    first six symbols, 16QAM; all have unit mean power.
    """
    rng = np.random.default_rng(derive_seed(seed, "starlink_frame", "cells", frame))
    if rng.random() >= occupancy:
        return None
    bits = rng.integers(0, 2, (4, _SYMBOLS, _N), dtype=np.int8)
    sign_i, sign_q = 1.0 - 2.0 * bits[0], 1.0 - 2.0 * bits[1]
    wide = rng.random(_SYMBOLS) < qam16_fraction
    wide[:6] = False
    level_i = np.where(wide[:, None], (1.0 + 2.0 * bits[2]) / math.sqrt(5.0), 1.0)
    level_q = np.where(wide[:, None], (1.0 + 2.0 * bits[3]) / math.sqrt(5.0), 1.0)
    cells = (sign_i * level_i + 1j * sign_q * level_q) / math.sqrt(2.0)
    cells[:, [0, 1, _N - 2, _N - 1]] = 0.0
    cells[2:, STARLINK_EDGE_PILOTS] = starlink_edge_pilots()
    cells[1] = starlink_sss()
    cells[0] = 0.0
    return cells


@lru_cache(maxsize=6)
def _frame_iq(frame: int, occupancy: float, qam16_fraction: float, seed: int) -> np.ndarray | None:
    cells = starlink_frame_cells(frame, occupancy=occupancy, qam16_fraction=qam16_fraction, seed=seed)
    return None if cells is None else _modulate(cells).astype(np.complex64)


@dataclass(frozen=True)
class StarlinkSource:
    """One beam on one 240 MHz channel as a ``WaveformSource`` at 240 MHz; frame ``m`` starts at sample ``320000 m``.

    The transmit carrier is :func:`starlink_channel_hz`. ``occupancy`` is the probability that a frame slot is
    transmitted. Average power is 1 inside a transmitted frame (0 in its 4.53 us guard and in empty slots).
    """

    occupancy: float = 1.0
    qam16_fraction: float = 0.3
    seed: int = 0
    sample_rate_hz: float = STARLINK_SAMPLE_RATE_HZ

    def __post_init__(self) -> None:
        """Validate probabilities; the numerology fixes the sample rate."""
        if not (0.0 <= self.occupancy <= 1.0 and 0.0 <= self.qam16_fraction <= 1.0) or self.sample_rate_hz != STARLINK_SAMPLE_RATE_HZ:
            raise ValueError("occupancy and qam16_fraction must be in [0, 1] and sample_rate_hz 240e6")

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        start, stop = int(start), int(start) + int(count)
        out = np.zeros(stop - start, dtype=np.complex64)
        for m in range(start // STARLINK_FRAME_SAMPLES, (stop - 1) // STARLINK_FRAME_SAMPLES + 1):
            iq = _frame_iq(m, float(self.occupancy), float(self.qam16_fraction), int(self.seed))
            if iq is not None:
                origin = m * STARLINK_FRAME_SAMPLES
                a, b = max(start, origin), min(stop, origin + STARLINK_FRAME_SAMPLES)
                out[a - start : b - start] = iq[a - origin : b - origin]
        return out


@dataclass(frozen=True)
class StarlinkToneSource:
    """Comb of nine continuous leakage tones about 44 kHz apart, unit total power; relative levels and phases random.

    Humphreys et al. saw such combs (350 kHz wide) in some 10 MHz guard bands, i.e. around ``10.7 GHz + 0.25 n GHz``;
    Jardak and Adam tracked nine tones around 11.325 GHz, the midpoint of channel 3. Transmit it on either carrier.
    Levels vary between satellites and have fallen since 2023; no published level is implied.
    """

    seed: int = 0
    spacing_hz: float = 44e3
    level_spread_db: float = 6.0
    sample_rate_hz: float = 1e6

    def __post_init__(self) -> None:
        """Validate the comb against the sample rate."""
        if not 0.0 < 9.0 * self.spacing_hz <= self.sample_rate_hz:
            raise ValueError("the nine tones must fit in sample_rate_hz")

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        rng = np.random.default_rng(derive_seed(self.seed, "starlink_tones", "comb"))
        amp = 10.0 ** (-rng.uniform(0.0, self.level_spread_db, 9) / 20.0) * np.exp(2j * np.pi * rng.random(9))
        amp /= np.linalg.norm(amp)
        step = Fraction(self.spacing_hz).limit_denominator(1000) / Fraction(self.sample_rate_hz).limit_denominator(1000)
        base = 2j * np.pi / step.denominator
        n = _tone_cycles(step, start, count)
        return sum(a * np.exp(base * (n * k % step.denominator)) for a, k in zip(amp, range(-4, 5), strict=True)).astype(np.complex64)


# --------------------------------------------------------------------------- opportunistic receiver
def starlink_replica(sample_rate_hz: float, *, edge_pilots: bool = False) -> np.ndarray:
    """Known part of a frame at the capture rate, centred on the channel carrier and band-limited to that rate.

    PSS and SSS only (8.8 us), or the whole frame including the 16 edge-pilot subcarriers, which lie beyond +/-114 MHz.
    ``sample_rate_hz`` must be 240 MHz divided by a ratio of small integers.
    """
    cells = np.zeros((_SYMBOLS, _N), dtype=np.complex128)
    cells[1] = starlink_sss()
    if edge_pilots:
        cells[2:, STARLINK_EDGE_PILOTS] = starlink_edge_pilots()
    x = _modulate(cells)
    if not edge_pilots:
        x = x[: 2 * (_N + _NG)]
    ratio = Fraction(float(sample_rate_hz)).limit_denominator(1000) / Fraction(STARLINK_SAMPLE_RATE_HZ)
    if ratio > 1 or ratio.denominator > 1000:  # noqa: PLR2004
        raise ValueError("sample_rate_hz must be a simple fraction of 240 MHz")
    return x if ratio == 1 else scipy.signal.resample_poly(x, ratio.numerator, ratio.denominator, window=("kaiser", 8.0))


@dataclass(frozen=True)
class StarlinkTrack:
    """Per-frame observables: arrival time on the receiver clock (s), Doppler (Hz), phase (cycles) and correlation.

    ``quality`` is the normalised correlation with the replica: the square root of the known-signal share of the power.
    """

    toa_s: np.ndarray
    doppler_hz: float
    phase_cycles: np.ndarray
    quality: np.ndarray


def track_starlink(iq: np.ndarray, sample_rate_hz: float, *, max_doppler_hz: float = 300e3, threshold: float | None = None, edge_pilots: bool = False) -> StarlinkTrack:
    """Frame arrival times from PSS+SSS correlation of a capture centred on the channel carrier.

    A coarse Doppler search on a 40 kHz grid is refined from the phase between the PSS and SSS correlations, then every
    correlation peak above ``threshold`` is a frame; its time and phase come from band-limited interpolation of the peak.
    With ``edge_pilots`` the whole known frame is correlated, which needs nearly the full 240 MHz. ``threshold`` applies to
    ``quality`` and defaults to 0.25, or 0.05 with ``edge_pilots``, whose quality cannot exceed 0.15.
    """
    fs = float(sample_rate_hz)
    x = np.asarray(iq, dtype=np.complex128)
    sync = starlink_replica(fs)
    if x.size < 2 * sync.size:
        raise ValueError("capture shorter than two synchronisation sequences")
    size = scipy.fft.next_fast_len(x.size + sync.size)
    energy = np.concatenate([[0.0], np.cumsum(np.abs(x) ** 2)])

    def correlate(replica: np.ndarray, doppler: float) -> np.ndarray:
        r = replica * np.exp(2j * np.pi * doppler / fs * np.arange(replica.size))
        return scipy.fft.ifft(spectrum * np.conj(scipy.fft.fft(r, size)))[: x.size - replica.size + 1]

    def normalise(c: np.ndarray, replica: np.ndarray) -> np.ndarray:
        local = energy[replica.size :] - energy[: -replica.size]
        return np.abs(c) / np.sqrt(np.maximum(local, 1e-6 * local.max()) * np.sum(np.abs(replica) ** 2))

    spectrum = scipy.fft.fft(x, size)
    grid = np.arange(-math.ceil(max_doppler_hz / 40e3), math.ceil(max_doppler_hz / 40e3) + 1) * 40e3
    doppler = float(max(grid, key=lambda d: float(np.abs(correlate(sync, d)).max())))
    half = sync.size // 2
    for _ in range(3):
        peak = int(np.argmax(np.abs(correlate(sync, doppler))))
        z = x[peak : peak + sync.size] * np.conj(sync) * np.exp(-2j * np.pi * doppler / fs * np.arange(sync.size))
        doppler += float(np.angle(z[half:].sum() * np.conj(z[:half].sum()))) / (2.0 * np.pi * half / fs)
    replica = starlink_replica(fs, edge_pilots=True) if edge_pilots else sync
    corr = correlate(replica, doppler)
    rho = normalise(corr, replica)
    peaks, _ = scipy.signal.find_peaks(rho, height=threshold or (0.05 if edge_pilots else 0.25), distance=round(0.9 * fs / STARLINK_FRAME_RATE_HZ))
    fine, taps = np.arange(-16, 17) / 16.0, np.arange(-_TAPS, _TAPS + 1)
    u = fine[:, None] - taps
    local = np.pad(corr, _TAPS)[peaks[:, None] + _TAPS + taps] @ (np.sinc(u) * np.i0(6.0 * np.sqrt(1.0 - (u / (_TAPS + 1)) ** 2)) / np.i0(6.0)).T
    row, best = np.arange(peaks.size), np.clip(np.argmax(np.abs(local), axis=1), 1, fine.size - 2)
    a, b, c = (np.abs(local[row, best + d]) for d in (-1, 0, 1))
    toa = peaks + fine[best] + 0.5 * (a - c) / (a - 2.0 * b + c) / 16.0
    return StarlinkTrack(toa / fs, doppler, np.angle(local[row, best]) / (2.0 * np.pi), rho[peaks])
