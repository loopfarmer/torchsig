"""NOAA Automatic Picture Transmission (APT), the analogue 137 MHz weather-satellite picture downlink.

Source: NOAA KLM User's Guide (April 2014 revision) section 4.2: 120 lines/min, 2080 words per line at 4160 words/s,
two 909-word channels, 16 telemetry wedges of 8 lines, 2400 Hz AM subcarrier on an FM carrier at 137.50, 137.62 (and,
for the later spacecraft, 137.10 and 137.9125) MHz, right-hand circular polarisation, 5 W. The word split of a line
(39 sync, 47 space, 909 video, 45 telemetry per channel) and the sync pulses (A: seven cycles of 1040 Hz, B: seven
pulses at 832 per second) follow its figures 4.2.3-2 and 4.2.3-3.

This is a **legacy signal**: the last APT satellites, NOAA-15, -18 and -19, were decommissioned in 2025.

The subcarrier envelope is linear in the 8-bit word with the guide's 87 % modulation index between black and white
(section 4.2.2). Modelling choices the guide does not settle: a peak deviation of 17 kHz at steady white (the commonly
quoted value; the video filter overshoots at edges), a 2.08 kHz brick-wall video filter, sync pulses between black and
white, and constant space-view strips without minute markers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.fft

__all__ = [
    "APT_LINE_WORDS",
    "APT_SYNC_A",
    "APT_SYNC_B",
    "APT_WORD_RATE_HZ",
    "APTPicture",
    "APTSource",
    "apt_lines",
    "decode_apt",
    "synthetic_scene",
]

APT_WORD_RATE_HZ = 4160.0
APT_LINE_WORDS = 2080
APT_SUBCARRIER_HZ = 2400.0
APT_DEVIATION_HZ = 17_000.0
_BLACK = (1.0 - 0.87) / (1.0 + 0.87)  # envelope at black relative to white for an 87 % modulation index
_SYNC, _SPACE, _VIDEO, _TELEMETRY = 39, 47, 909, 45
_HALF = _SYNC + _SPACE + _VIDEO + _TELEMETRY
APT_SYNC_A = np.array([int(c) for c in "0000" + "1100" * 7 + "0000000"], dtype=np.uint8)
APT_SYNC_B = np.array([int(c) for c in "0000" + "11100" * 7], dtype=np.uint8)
_WEDGE_LINES, _WEDGES = 8, 16
_GREY_WEDGES = (31, 63, 95, 127, 159, 191, 223, 255, 0)  # wedges 1..9: eight equal steps to white, then black
_MIN_LINES = 3


def synthetic_scene(lines: int, width: int, seed: int = 0) -> np.ndarray:
    """Cloud-like 8-bit test picture ``(lines, width)``: power-law noise, a spiral storm and a coastline step.

    Purely synthetic, so that recovery through a downlink can be checked by eye as well as numerically.
    """
    if lines < 1 or width < 1:
        raise ValueError("lines and width must be positive")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:lines, 0:width] / float(width)
    k = np.hypot(np.fft.fftfreq(lines)[:, None], np.fft.rfftfreq(width)[None, :])
    k[0, 0] = np.inf
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((lines, width))) * k**-1.6, s=(lines, width))
    noise /= noise.std() + 1e-12
    dx, dy = x - rng.uniform(0.3, 0.7), y - 0.5 * lines / width
    r = np.hypot(dx, dy)
    storm = np.exp(-((r / 0.2) ** 2)) * np.cos(2.0 * np.arctan2(dy, dx) + 40.0 * r)
    land = x + 0.05 * np.sin(12.0 * y) > rng.uniform(0.55, 0.85)
    return np.clip(np.round(105.0 + 35.0 * noise + 75.0 * storm + 30.0 * land), 0, 255).astype(np.uint8)


def apt_lines(image_a: np.ndarray, image_b: np.ndarray, *, channel_ids: tuple[int, int] = (2, 4), telemetry: tuple[int, ...] = (105, 105, 105, 105, 120, 150)) -> np.ndarray:
    """Format two ``(lines, 909)`` 8-bit pictures as APT video lines ``(lines, 2080)`` starting at telemetry line 0.

    ``channel_ids`` are AVHRR channel numbers 1..6 (3 = 3A, 6 = 3B) coded in wedge 16 as the level of that wedge.
    ``telemetry`` holds the raw levels of wedges 10..15 (four blackbody thermometers, patch temperature, back scan).
    """
    a, b = np.asarray(image_a), np.asarray(image_b)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != _VIDEO or a.dtype != np.uint8 or b.dtype != np.uint8:  # noqa: PLR2004
        raise ValueError(f"both images must be uint8 arrays of shape (lines, {_VIDEO})")
    if not all(1 <= c <= 6 for c in channel_ids) or len(telemetry) != 6:  # noqa: PLR2004
        raise ValueError("channel_ids must be 1..6 and telemetry must give six wedges")
    wedge = np.arange(a.shape[0]) // _WEDGE_LINES % _WEDGES
    out = np.zeros((a.shape[0], APT_LINE_WORDS), dtype=np.uint8)
    for at, sync, image, channel, space in ((0, APT_SYNC_A, a, channel_ids[0], 0), (_HALF, APT_SYNC_B, b, channel_ids[1], 255)):
        levels = np.array([*_GREY_WEDGES, *telemetry, _GREY_WEDGES[channel - 1]], dtype=np.uint8)
        out[:, at : at + _SYNC] = 255 * sync
        out[:, at + _SYNC : at + _SYNC + _SPACE] = space
        out[:, at + _SYNC + _SPACE : at + _HALF - _TELEMETRY] = image
        out[:, at + _HALF - _TELEMETRY : at + _HALF] = levels[wedge][:, None]
    return out


_PHASE_OVERSAMPLE = 20


@dataclass(frozen=True)
class APTSource:
    """``WaveformSource`` that repeats ``lines`` (from :func:`apt_lines`) as constant-envelope FM IQ.

    Word ``w`` is centred at ``(w + 0.5) / 4160`` s on the transmitter clock. The occupied bandwidth is about 43 kHz.
    """

    lines: np.ndarray
    sample_rate_hz: float
    _phase: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Integrate the subcarrier once; the picture is periodic, so the phase table is too."""
        words = np.asarray(self.lines)
        if words.ndim != 2 or words.shape[1] != APT_LINE_WORDS:  # noqa: PLR2004
            raise ValueError("lines must have shape (n, 2080)")
        if self.sample_rate_hz < 2.0 * (APT_DEVIATION_HZ + 4480.0):
            raise ValueError("sample_rate_hz must cover the 43 kHz FM signal")
        n = words.size
        fine = n * _PHASE_OVERSAMPLE
        env = scipy.fft.rfft(np.repeat(_BLACK + (1.0 - _BLACK) * words.astype(np.float64).ravel() / 255.0, _PHASE_OVERSAMPLE))
        env[n // 2 :] = 0.0  # keep the video below 2080 Hz, hence clear of the 2400 Hz subcarrier
        t = np.arange(fine) / (APT_WORD_RATE_HZ * _PHASE_OVERSAMPLE)
        spec = scipy.fft.rfft(scipy.fft.irfft(env, fine) * np.cos(2.0 * np.pi * APT_SUBCARRIER_HZ * t))
        f = scipy.fft.rfftfreq(fine, t[1])
        spec[0], f[0] = 0.0, 1.0
        object.__setattr__(self, "_phase", scipy.fft.irfft(spec * APT_DEVIATION_HZ / (1j * f), fine))

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``."""
        n = self._phase.size
        period = n / (APT_WORD_RATE_HZ * _PHASE_OVERSAMPLE)
        pos = np.mod((int(start) + np.arange(int(count), dtype=np.int64)) / self.sample_rate_hz, period) * (n / period)
        k = np.floor(pos).astype(np.int64)
        u = pos - k
        y = [self._phase[(k + j) % n] for j in (-1, 0, 1, 2)]  # cubic Lagrange interpolation
        phase = -u * (u - 1) * (u - 2) / 6 * y[0] + (u + 1) * (u - 1) * (u - 2) / 2 * y[1] - (u + 1) * u * (u - 2) / 2 * y[2] + (u + 1) * u * (u - 1) / 6 * y[3]
        return np.exp(1j * phase).astype(np.complex64)


@dataclass(frozen=True)
class APTPicture:
    """Decoded lines: ``words`` ``(lines, 2080)`` float grey levels, line start times and sync correlation (0..1)."""

    words: np.ndarray
    line_start_s: np.ndarray
    sync_quality: np.ndarray

    @property
    def image_a(self) -> np.ndarray:
        """Channel A video as uint8."""
        return self._video(0)

    @property
    def image_b(self) -> np.ndarray:
        """Channel B video as uint8."""
        return self._video(_HALF)

    def _video(self, at: int) -> np.ndarray:
        return np.clip(np.round(self.words[:, at + _SYNC + _SPACE : at + _HALF - _TELEMETRY]), 0, 255).astype(np.uint8)

    @property
    def telemetry(self) -> np.ndarray:
        """Mean telemetry level per line for channels A and B, ``(lines, 2)``."""
        return np.stack([self.words[:, e - _TELEMETRY + 2 : e - 2].mean(axis=1) for e in (_HALF, 2 * _HALF)], axis=1)


def _envelope(iq: np.ndarray, fs: float) -> np.ndarray:
    """Discriminator, then coherent subcarrier detection; envelope at ``fs`` (sample ``k`` is time ``(k + 0.5) / fs``)."""
    x = np.asarray(iq, dtype=np.complex128)
    audio = np.angle(x[1:] * np.conj(x[:-1]))
    spec = scipy.fft.rfft(audio)
    f = scipy.fft.rfftfreq(audio.size, 1.0 / fs)
    spec[np.abs(f - APT_SUBCARRIER_HZ) > 0.5 * APT_WORD_RATE_HZ] = 0.0
    analytic = np.zeros(audio.size, dtype=np.complex128)
    analytic[: spec.size] = 2.0 * spec
    return np.abs(scipy.fft.ifft(analytic))


def decode_apt(iq: np.ndarray, sample_rate_hz: float) -> APTPicture:
    """Demodulate APT IQ: frequency discriminator, subcarrier envelope, sync-A line lock, grey scale from the sync pulses.

    Line starts are searched per line and smoothed by a robust straight-line fit, which absorbs a constant clock error;
    a carrier offset only adds a constant to the discriminator output and is removed with the subcarrier filter. The
    IQ should be filtered to about 45 kHz: the discriminator needs a carrier-to-noise ratio above some 10 dB.
    """
    fs = float(sample_rate_hz)
    env = _envelope(iq, fs)
    words_per_line = APT_LINE_WORDS
    total = int((env.size / fs) * APT_WORD_RATE_HZ)
    if total < (_MIN_LINES + 1) * words_per_line:
        raise ValueError("at least four picture lines are needed")
    k_env = (np.arange(env.size) + 0.5) / fs
    sub = 4  # correlate on a quarter-word grid
    grid = np.interp((np.arange(total * sub) + 0.5) / (sub * APT_WORD_RATE_HZ), k_env, env)
    ref = np.repeat(APT_SYNC_A.astype(np.float64), sub)
    ref -= ref.mean()
    corr = np.correlate(grid, ref, "valid")
    csum, csum2 = (np.concatenate([[0.0], np.cumsum(v)]) for v in (grid, grid**2))
    m = ref.size
    var = (csum2[m:] - csum2[:-m]) - (csum[m:] - csum[:-m]) ** 2 / m
    corr /= np.sqrt(np.maximum(var, 1e-3 * var.max())) * np.linalg.norm(ref)
    line = words_per_line * sub
    rows = corr.size // line
    first = int(np.argmax(np.median(corr[: rows * line].reshape(rows, line), axis=0)))
    guess = first + line * np.arange((corr.size - first - 1) // line + 1)
    window = np.arange(-6 * sub, 6 * sub + 1)
    local = corr[np.clip(guess[:, None] + window, 0, corr.size - 1)]
    offset, quality = window[np.argmax(local, axis=1)], local.max(axis=1)
    idx, use = np.arange(guess.size), quality > 0.5  # noqa: PLR2004
    if use.sum() < _MIN_LINES:
        raise ValueError("no APT line synchronisation found")
    for _ in range(3):
        fit = np.polyfit(idx[use], offset[use], 1)
        resid = np.abs(offset - np.polyval(fit, idx))
        use = (quality > 0.5) & (resid <= max(1.0, 3.0 * float(np.median(resid[use]))))  # noqa: PLR2004
    start = (guess + np.polyval(fit, idx)) / (sub * APT_WORD_RATE_HZ)
    keep = (start >= 0.0) & (start + words_per_line / APT_WORD_RATE_HZ <= k_env[-1])
    start = start[keep]
    word = 1.0 / APT_WORD_RATE_HZ * (1.0 + fit[0] / line)
    raw = np.interp((start[:, None] + (np.arange(words_per_line) + 0.5) * word).ravel(), k_env, env).reshape(-1, words_per_line)
    sync = raw[:, :_SYNC].mean(axis=0)
    flat = np.convolve(APT_SYNC_A, np.ones(3), "same")
    black = sync[flat == 0.0].mean()  # interior of the leading and trailing black runs
    # The video filter passes only the fundamental of the 1040 Hz pulses: amplitude 2/pi of the black-white step.
    white = black + np.pi * np.abs(np.mean(sync[4:32] * np.exp(-0.5j * np.pi * np.arange(28))))
    return APTPicture((raw - black) / (white - black) * 255.0, start, quality[keep])
