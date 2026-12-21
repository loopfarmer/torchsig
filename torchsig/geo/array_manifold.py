"""Wideband array manifold, drifting PA emitter twin, and moving multi-site DPD IQ synthesis.

All scenes, array coordinates, emitters, and channel parameters are 100% synthetic.
Coordinates follow local ENU (East=+x, North=+y, Up=+z) meters; azimuth is measured
clockwise from North (+y), elevation is measured above the horizontal plane:

    u(az, el) = [sin(az) * cos(el), cos(az) * cos(el), sin(el)]

A plane wave arriving FROM unit direction ``u`` reaches array element ``r_m`` at delay

    tau_m = -dot(r_m - r_origin, u) / c

relative to ``r_origin``. Applying true-time-delay in baseband gives exact frequency-dependent
phase shift ``exp(-j 2 pi (fc + f_bb) tau_m)`` across the entire instantaneous bandwidth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as scipy_fft

C_MPS = 299_792_458.0


def enu_unit_vector(az_deg: float, el_deg: float = 0.0) -> np.ndarray:
    """Return ENU unit vector pointing TOWARD the emitter (az clockwise from +y North)."""
    az = math.radians(float(az_deg))
    el = math.radians(float(el_deg))
    ce = math.cos(el)
    return np.array([math.sin(az) * ce, math.cos(az) * ce, math.sin(el)], dtype=np.float64)


@dataclass(frozen=True)
class WidebandArrayManifold:
    """3D antenna element geometry in local ENU meters."""

    name: str
    elements_enu_m: np.ndarray  # shape (M, 3), relative to origin_enu_m
    origin_enu_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def __post_init__(self) -> None:
        pts = np.asarray(self.elements_enu_m, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"elements_enu_m must have shape (M, 3), got {pts.shape}")
        org = np.asarray(self.origin_enu_m, dtype=np.float64).reshape(3)
        object.__setattr__(self, "elements_enu_m", pts)
        object.__setattr__(self, "origin_enu_m", org)

    @property
    def n_elements(self) -> int:
        return int(self.elements_enu_m.shape[0])

    @property
    def max_baseline_m(self) -> float:
        if self.n_elements < 2:
            return 0.0
        diff = self.elements_enu_m[:, None, :] - self.elements_enu_m[None, :, :]
        return float(np.max(np.linalg.norm(diff, axis=-1)))

    @classmethod
    def dual_32in(
        cls,
        baseline_m: float = 0.8128,
        yaw_deg: float = 0.0,
        origin_enu_m: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> "WidebandArrayManifold":
        """Two-element wideband interferometer with 32-inch (0.8128 m) default baseline.

        With ``yaw_deg=0``, elements lie symmetrically along East-West (+x / -x) so boresight
        (zero differential delay) points North (az=0 deg) and South (az=180 deg).
        """
        yaw = math.radians(float(yaw_deg))
        axis = np.array([math.cos(yaw), -math.sin(yaw), 0.0], dtype=np.float64)
        half = 0.5 * float(baseline_m)
        elems = np.vstack([-half * axis, half * axis])
        return cls(
            name=f"dual_{baseline_m:.4f}m",
            elements_enu_m=elems,
            origin_enu_m=np.asarray(origin_enu_m, dtype=np.float64),
        )

    @classmethod
    def uca(
        cls,
        n_elements: int = 12,
        radius_m: float = 0.85,
        origin_enu_m: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> "WidebandArrayManifold":
        """Uniform Circular Array in the horizontal ENU plane."""
        m = int(n_elements)
        if m < 3:
            raise ValueError("UCA requires at least 3 elements")
        angs = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
        elems = np.column_stack([radius_m * np.sin(angs), radius_m * np.cos(angs), np.zeros(m)])
        return cls(
            name=f"uca_{m}_{radius_m:.3f}m",
            elements_enu_m=elems,
            origin_enu_m=np.asarray(origin_enu_m, dtype=np.float64),
        )

    @classmethod
    def ula(
        cls,
        n_elements: int = 4,
        spacing_m: float = 0.25,
        yaw_deg: float = 0.0,
        origin_enu_m: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> "WidebandArrayManifold":
        """Uniform Linear Array centered at origin."""
        m = int(n_elements)
        if m < 2:
            raise ValueError("ULA requires at least 2 elements")
        yaw = math.radians(float(yaw_deg))
        axis = np.array([math.cos(yaw), -math.sin(yaw), 0.0], dtype=np.float64)
        offs = (np.arange(m, dtype=np.float64) - 0.5 * (m - 1)) * float(spacing_m)
        elems = offs[:, None] * axis[None, :]
        return cls(
            name=f"ula_{m}_{spacing_m:.3f}m",
            elements_enu_m=elems,
            origin_enu_m=np.asarray(origin_enu_m, dtype=np.float64),
        )

    def arrival_delays_s(self, az_deg: float, el_deg: float = 0.0) -> np.ndarray:
        """Exact plane-wave arrival delay ``tau_m`` (s) at each element relative to origin."""
        u = enu_unit_vector(az_deg, el_deg)
        return -(self.elements_enu_m @ u) / C_MPS

    def steering_vector(self, freq_hz: float, az_deg: float, el_deg: float = 0.0) -> np.ndarray:
        """Narrowband complex array steering vector ``exp(-j 2 pi f tau_m)``."""
        tau = self.arrival_delays_s(az_deg, el_deg)
        return np.exp(-2j * math.pi * float(freq_hz) * tau)


def make_bandlimited_tx_iq(
    n_samples: int,
    fs_hz: float,
    bw_hz: float,
    *,
    kind: str = "ofdm_noise",
    seed: int = 0,
) -> np.ndarray:
    """Synthesize unit-RMS complex baseband waveform occupying ``bw_hz`` within ``fs_hz``."""
    n = int(n_samples)
    rng = np.random.default_rng(int(seed))
    bw = min(max(float(bw_hz), 1.0), 0.96 * float(fs_hz))
    if kind == "qpsk":
        sps = max(2, int(round(float(fs_hz) / bw)))
        n_sym = int(math.ceil(n / sps)) + 8
        const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
        syms = const[rng.integers(0, 4, size=n_sym)]
        up = np.zeros(n_sym * sps, dtype=np.complex128)
        up[::sps] = syms
        # Root-raised-cosine-like spectral taper for smooth occupied BW
        freqs = scipy_fft.fftfreq(up.size, d=1.0 / float(fs_hz))
        h = np.zeros_like(freqs)
        f_abs = np.abs(freqs)
        f1 = 0.42 * bw
        f2 = 0.58 * bw
        h[f_abs <= f1] = 1.0
        trans = (f_abs > f1) & (f_abs < f2)
        h[trans] = 0.5 * (1.0 + np.cos(math.pi * (f_abs[trans] - f1) / max(f2 - f1, 1.0)))
        sig = scipy_fft.ifft(scipy_fft.fft(up) * h)[:n]
    else:
        freqs = scipy_fft.fftfreq(n, d=1.0 / float(fs_hz))
        mask = np.abs(freqs) <= 0.5 * bw
        spec = np.zeros(n, dtype=np.complex128)
        n_bins = int(np.sum(mask))
        if n_bins == 0:
            mask[0] = True
            n_bins = 1
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_bins)
        amps = np.sqrt(rng.exponential(1.0, size=n_bins))
        spec[mask] = amps * np.exp(1j * phases)
        sig = scipy_fft.ifft(spec)

    rms = float(np.sqrt(np.mean(np.abs(sig) ** 2)))
    if rms > 1e-18:
        sig = sig / rms
    return sig.astype(np.complex64)


def render_wideband_array_iq(
    tx_iq: np.ndarray,
    fs_hz: float,
    fc_hz: float,
    manifold: WidebandArrayManifold,
    az_deg: float,
    el_deg: float = 0.0,
    *,
    snr_db: Optional[float] = 15.0,
    coax_bias_s: Optional[Sequence[float]] = None,
    seed: int = 0,
) -> np.ndarray:
    """Render exact wideband true-time-delay ``(M, N)`` complex64 array IQ.

    Applies ``exp(-j 2 pi (fc + f_bb) (tau_m + coax_bias_m))`` in the frequency domain
    so both carrier phase AND intra-band phase slope (group delay / squint) are exact.
    """
    x = np.asarray(tx_iq, dtype=np.complex128).ravel()
    n = int(x.size)
    m = manifold.n_elements
    tau = manifold.arrival_delays_s(az_deg, el_deg)
    if coax_bias_s is not None:
        cb = np.asarray(coax_bias_s, dtype=np.float64).ravel()
        if cb.size != m:
            raise ValueError(f"coax_bias_s length {cb.size} != n_elements {m}")
        tau = tau + cb

    f_bb = scipy_fft.fftfreq(n, d=1.0 / float(fs_hz))
    x_fft = scipy_fft.fft(x)
    # Zero-pad free exact frequency-domain delay: phase at absolute RF frequency fc + f_bb
    phases = -2j * math.pi * (float(fc_hz) + f_bb[None, :]) * tau[:, None]
    y_fft = x_fft[None, :] * np.exp(phases)
    y = scipy_fft.ifft(y_fft, axis=-1)

    if snr_db is not None and math.isfinite(float(snr_db)):
        rng = np.random.default_rng(int(seed))
        sig_pow = max(float(np.mean(np.abs(x) ** 2)), 1e-18)
        noise_std = math.sqrt(sig_pow / (10.0 ** (float(snr_db) / 10.0)) / 2.0)
        noise = noise_std * (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n)))
        y = y + noise

    return y.astype(np.complex64)


def render_multiband_array_iq(
    tx_iq_per_band: Sequence[np.ndarray],
    fs_hz: float,
    fc_hz_per_band: Sequence[float],
    manifold: WidebandArrayManifold,
    az_deg: float,
    el_deg: float = 0.0,
    *,
    snr_db: Optional[float] = 15.0,
    coax_bias_s: Optional[Sequence[float]] = None,
    seed: int = 0,
) -> List[np.ndarray]:
    """Render synchronized multi-band/hopped wideband array IQ captures."""
    out: List[np.ndarray] = []
    for bi, (tx, fc) in enumerate(zip(tx_iq_per_band, fc_hz_per_band)):
        out.append(
            render_wideband_array_iq(
                tx,
                fs_hz,
                float(fc),
                manifold,
                az_deg,
                el_deg,
                snr_db=snr_db,
                coax_bias_s=coax_bias_s,
                seed=int(seed) + 101 * bi,
            )
        )
    return out


@dataclass(frozen=True)
class DriftingEmitterTwin:
    """Rapp SSPA + AM-PM + thermal IBO drift + LO/IQ impairment RF emitter twin."""

    name: str
    a_sat: float = 1.0
    rapp_p: float = 2.0
    am_pm_alpha_rad: float = 0.42
    am_pm_beta: float = 0.65
    iq_gain_imbalance: float = 0.03
    iq_phase_err_rad: float = 0.04
    lo_drift_rad_per_frame: float = 0.015
    cfo_rad_per_sym: float = 0.0

    def apply_pa(self, x: np.ndarray, ibo_db: float, *, frame_idx: int = 0) -> np.ndarray:
        """Apply Rapp AM-AM, AM-PM, IQ imbalance, and slow LO phase wander."""
        z = np.asarray(x, dtype=np.complex128).ravel()
        # Drive scale relative to saturation point A_sat (lower IBO => deeper compression)
        drive = self.a_sat * (10.0 ** (-float(ibo_db) / 20.0))
        rms = max(float(np.sqrt(np.mean(np.abs(z) ** 2))), 1e-12)
        u = z * (drive / rms)

        amp = np.abs(u)
        ratio = amp / max(self.a_sat, 1e-12)
        denom = (1.0 + ratio ** (2.0 * self.rapp_p)) ** (1.0 / (2.0 * self.rapp_p))
        g_amp = amp / denom
        phi_amp = self.am_pm_alpha_rad * (ratio ** 2) / (1.0 + self.am_pm_beta * (ratio ** 2))
        y = np.where(amp > 1e-15, (g_amp / np.maximum(amp, 1e-15)) * u * np.exp(1j * phi_amp), 0.0j)

        # Normalize back to unit-RMS so downstream receiver sees AGC'd constellation
        y_rms = max(float(np.sqrt(np.mean(np.abs(y) ** 2))), 1e-12)
        y = y / y_rms

        # IQ gain/phase imbalance
        re = y.real * (1.0 + 0.5 * self.iq_gain_imbalance)
        im = y.imag * (1.0 - 0.5 * self.iq_gain_imbalance)
        y_iq = (re * math.cos(0.5 * self.iq_phase_err_rad) - im * math.sin(0.5 * self.iq_phase_err_rad)) + 1j * (
            re * math.sin(0.5 * self.iq_phase_err_rad) + im * math.cos(0.5 * self.iq_phase_err_rad)
        )
        # Slow thermal LO wander across frames + residual CFO across symbols
        sym_idx = np.arange(y_iq.size, dtype=np.float64)
        phase = float(frame_idx) * self.lo_drift_rad_per_frame + self.cfo_rad_per_sym * sym_idx
        return y_iq * np.exp(1j * phase)


def make_constellation_symbols(n_symbols: int, mod: str = "16qam", *, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate normalized constellation symbols and their ideal alphabet."""
    rng = np.random.default_rng(int(seed))
    m = mod.lower()
    if m == "qpsk":
        alphabet = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
    elif m == "16apsk":
        r1, r2 = 0.48, 1.15
        inner = r1 * np.exp(1j * (np.arange(4) * math.pi / 2.0 + math.pi / 4.0))
        outer = r2 * np.exp(1j * (np.arange(12) * 2.0 * math.pi / 12.0 + math.pi / 12.0))
        alphabet = np.concatenate([inner, outer])
        alphabet = alphabet / math.sqrt(float(np.mean(np.abs(alphabet) ** 2)))
    else:  # 16qam
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        grid = np.array([re + 1j * im for re in levels for im in levels], dtype=np.complex128)
        alphabet = grid / math.sqrt(10.0)
    idx = rng.integers(0, alphabet.size, size=int(n_symbols))
    return alphabet[idx], alphabet


def render_drifting_constellation_iq(
    emitter: DriftingEmitterTwin,
    *,
    n_frames: int = 12,
    syms_per_frame: int = 512,
    ibo_start_db: float = 3.5,
    ibo_end_db: float = 8.5,
    snr_db: float = 20.0,
    mod: str = "16qam",
    seed: int = 0,
) -> Dict[str, object]:
    """Render a multi-frame stream of thermally drifting PA-distorted constellations."""
    rng = np.random.default_rng(int(seed))
    ibos = np.linspace(float(ibo_start_db), float(ibo_end_db), int(n_frames))
    frames_iq: List[np.ndarray] = []
    frames_tx: List[np.ndarray] = []
    alphabet_ref: Optional[np.ndarray] = None
    noise_std = math.sqrt((10.0 ** (-float(snr_db) / 10.0)) / 2.0)

    for fi, ibo in enumerate(ibos):
        tx, alpha = make_constellation_symbols(syms_per_frame, mod=mod, seed=int(seed) + 17 * fi + 3)
        if alphabet_ref is None:
            alphabet_ref = alpha
        distorted = emitter.apply_pa(tx, ibo_db=float(ibo), frame_idx=fi)
        noise = noise_std * (rng.standard_normal(syms_per_frame) + 1j * rng.standard_normal(syms_per_frame))
        frames_iq.append((distorted + noise).astype(np.complex64))
        frames_tx.append(tx.astype(np.complex64))

    return {
        "frames_iq": frames_iq,
        "frames_tx": frames_tx,
        "alphabet": alphabet_ref,
        "ibo_db_per_frame": ibos,
    }


def _fractional_sinc_resample(x: np.ndarray, t_src_idx: np.ndarray, half_tap: int = 8) -> np.ndarray:
    """Windowed-sinc fractional delay sampler evaluating ``x(t_src_idx)`` accurately."""
    n = int(x.size)
    k = np.arange(-half_tap, half_tap + 1, dtype=np.float64)
    # Chunk to bound temporary memory for long narrowband captures
    out = np.zeros(t_src_idx.size, dtype=np.complex128)
    chunk = 1024
    # Hann-like Blackman window on sinc kernel
    w_base = 2.0 * half_tap + 1.0
    for s in range(0, t_src_idx.size, chunk):
        e = min(s + chunk, t_src_idx.size)
        ts = t_src_idx[s:e]
        i0 = np.floor(ts).astype(np.int64)
        frac = ts - i0  # in [0, 1)
        idx = i0[:, None] + k[None, :].astype(np.int64)
        d = k[None, :] - frac[:, None]
        sinc_v = np.sinc(d)
        win = 0.5 * (1.0 + np.cos(math.pi * np.clip(d / (half_tap + 0.5), -1.0, 1.0)))
        kern = sinc_v * win
        kern /= np.maximum(np.sum(kern, axis=1, keepdims=True), 1e-12)
        valid = (idx >= 0) & (idx < n)
        idx_c = np.clip(idx, 0, n - 1)
        vals = np.where(valid, x[idx_c], 0.0j)
        out[s:e] = np.sum(vals * kern, axis=1)
    return out


def render_moving_dpd_multisite_iq(
    tx_iq: np.ndarray,
    fs_hz: float,
    fc_hz: float,
    site_positions_enu_m: np.ndarray,
    tx_pos0_enu_m: Sequence[float],
    tx_vel_mps: Sequence[float],
    *,
    snr_db_per_site: Optional[Sequence[float] | float] = -6.0,
    common_tx_clock_offset_s: float = 0.0,
    pad_samples: int = 0,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Render synchronized moving-emitter IQ across ``M`` masts with exact range/Doppler.

    Each mast ``m`` observes the emitter moving as ``p(t) = p0 + v * t`` with instantaneous
    propagation delay ``tau_m(t) = ||p(t) - s_m|| / c + common_tx_clock_offset_s``.
    Relative to ``tau_ref = min_m tau_m(0)``, mast ``m`` receives:

        r_m(t) = x(t - (tau_m(t) - tau_ref)) * exp(-j 2 pi fc * (tau_m(t) - tau_ref)) + w_m(t)

    Returns ``(rx_iq, info)`` where ``rx_iq`` has shape ``(M, N)`` complex64.
    """
    x = np.asarray(tx_iq, dtype=np.complex128).ravel()
    sites = np.asarray(site_positions_enu_m, dtype=np.float64)
    if sites.ndim != 2 or sites.shape[1] != 3:
        raise ValueError(f"site_positions_enu_m must be (M, 3), got {sites.shape}")
    p0 = np.asarray(tx_pos0_enu_m, dtype=np.float64).reshape(3)
    vel = np.asarray(tx_vel_mps, dtype=np.float64).reshape(3)
    m = int(sites.shape[0])
    n = int(x.size) + int(pad_samples)
    if pad_samples > 0:
        x_pad = np.pad(x, (pad_samples // 2, pad_samples - pad_samples // 2))
    else:
        x_pad = x

    t = np.arange(n, dtype=np.float64) / float(fs_hz)
    pos_t = p0[None, :] + t[:, None] * vel[None, :]  # (N, 3)

    # Instantaneous delays at each mast
    taus = np.zeros((m, n), dtype=np.float64)
    dopplers_hz = np.zeros(m, dtype=np.float64)
    for i in range(m):
        diff = pos_t - sites[i][None, :]
        rng_t = np.linalg.norm(diff, axis=1)
        taus[i] = rng_t / C_MPS + float(common_tx_clock_offset_s)
        d0 = p0 - sites[i]
        r0 = max(float(np.linalg.norm(d0)), 1e-6)
        # Positive radial velocity (moving away) => increasing delay => negative carrier Doppler
        dopplers_hz[i] = -float(fc_hz) * float(np.dot(d0, vel)) / (r0 * C_MPS)

    tau_ref = float(np.min(taus[:, 0]))
    rx = np.zeros((m, n), dtype=np.complex128)
    rng = np.random.default_rng(int(seed))

    if snr_db_per_site is None:
        snr_list: Optional[List[float]] = None
    elif np.ndim(snr_db_per_site) == 0:
        snr_list = [float(snr_db_per_site)] * m
    else:
        snr_list = [float(v) for v in snr_db_per_site]
        if len(snr_list) != m:
            raise ValueError(f"snr_db_per_site length {len(snr_list)} != n_sites {m}")

    sig_pow = max(float(np.mean(np.abs(x_pad) ** 2)), 1e-18)
    for i in range(m):
        dtau = taus[i] - tau_ref
        t_src_idx = (t - dtau) * float(fs_hz)
        env = _fractional_sinc_resample(x_pad, t_src_idx, half_tap=8)
        # Exact time-varying carrier Doppler phase exp(-j 2 pi fc dtau(t))
        carr = np.exp(-2j * math.pi * float(fc_hz) * dtau)
        yi = env * carr
        if snr_list is not None and math.isfinite(snr_list[i]):
            n_std = math.sqrt(sig_pow / (10.0 ** (snr_list[i] / 10.0)) / 2.0)
            yi = yi + n_std * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        rx[i] = yi

    info: Dict[str, object] = {
        "tau0_s": taus[:, 0].copy(),
        "delta_tau0_s": (taus[:, 0] - taus[0, 0]).copy(),
        "doppler_hz": dopplers_hz,
        "delta_doppler_hz": (dopplers_hz - dopplers_hz[0]).copy(),
        "tau_ref_s": tau_ref,
    }
    return rx.astype(np.complex64), info
