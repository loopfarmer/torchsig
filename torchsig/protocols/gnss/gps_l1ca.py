"""IS-GPS-200 GPS L1 C/A Gold-code generator, continuous emitter, and FFT acquisition verifier."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.sessions.clock import PhaseAccumulator, SessionClock, derive_seed
from torchsig.sessions.schemas import EventRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "GPS_L1CA_CHIP_RATE_HZ",
    "GPS_L1CA_CODE_LEN",
    "GPS_L1_CARRIER_HZ",
    "GPSConstellationEmitter",
    "GPSL1CAConfig",
    "GPSL1CAEmitter",
    "LNAVEphemeris",
    "acquire_gps_l1ca",
    "build_gps_scenario_constellation",
    "build_lnav_subframe_1",
    "build_lnav_subframes",
    "compute_sv_ecef_and_clock",
    "encode_lnav_word_30",
    "generate_ca_code",
    "llh_to_ecef_m",
]

GPS_L1_CARRIER_HZ = 1_575_420_000.0
GPS_L1CA_CHIP_RATE_HZ = 1_023_000.0
GPS_L1CA_CODE_LEN = 1023
GPS_L1CA_NAV_BIT_HZ = 50.0
_TLM_PREAMBLE = (1, 0, 0, 0, 1, 0, 1, 1)  # 0x8B
_GPS_MU = 3.986005e14
_GPS_OMEGA_E = 7.2921151467e-5
_GPS_C = 299_792_458.0
_GPS_PI = 3.1415926535898
_GPS_F_REL = -4.442807633e-10
_WGS84_A = 6_378_137.0
_WGS84_E2 = 6.69437999014e-3
_HALF_WEEK_S = 302_400.0
_WEEK_S = 604_800.0

# IS-GPS-200 Table 3-Ia G2 phase-selector taps (1-indexed) for PRNs 1..32
_G2_TAPS: dict[int, tuple[int, int]] = {
    1: (2, 6),
    2: (3, 7),
    3: (4, 8),
    4: (5, 9),
    5: (1, 9),
    6: (2, 10),
    7: (1, 8),
    8: (2, 9),
    9: (3, 10),
    10: (2, 3),
    11: (3, 4),
    12: (5, 6),
    13: (6, 7),
    14: (7, 8),
    15: (8, 9),
    16: (9, 10),
    17: (1, 4),
    18: (2, 5),
    19: (3, 6),
    20: (4, 7),
    21: (5, 8),
    22: (6, 9),
    23: (1, 3),
    24: (4, 6),
    25: (5, 7),
    26: (6, 8),
    27: (7, 9),
    28: (8, 10),
    29: (1, 6),
    30: (2, 7),
    31: (3, 8),
    32: (4, 9),
}


def generate_ca_bits(prn: int) -> np.ndarray:
    """Return 1023 binary `{0, 1}` IS-GPS-200 C/A chips for satellite PRN `1..32`."""
    prn_i = int(prn)
    if prn_i not in _G2_TAPS:
        raise ValueError(f"Unsupported GPS L1 C/A PRN {prn}; expected integer in 1..32")
    s1, s2 = _G2_TAPS[prn_i]
    g1 = [1] * 10
    g2 = [1] * 10
    chips = np.empty(GPS_L1CA_CODE_LEN, dtype=np.uint8)
    for idx in range(GPS_L1CA_CODE_LEN):
        chips[idx] = g1[9] ^ g2[s1 - 1] ^ g2[s2 - 1]
        fb1 = g1[2] ^ g1[9]
        fb2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1 = [fb1, *g1[:-1]]
        g2 = [fb2, *g2[:-1]]
    return chips


def generate_ca_code(prn: int) -> np.ndarray:
    """Return BPSK `float64` C/A spreading chips in `{+1.0, -1.0}` (`0 -> +1`, `1 -> -1`)."""
    bits = generate_ca_bits(prn)
    return np.where(bits == 0, 1.0, -1.0).astype(np.float64)


def _quant_signed(val: float, lsb: float, bits: int) -> int:
    q = round(float(val) / float(lsb))
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return max(lo, min(hi, q))


def _quant_unsigned(val: float, lsb: float, bits: int) -> int:
    q = round(float(val) / float(lsb))
    return max(0, min((1 << bits) - 1, q))


def llh_to_ecef_m(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> tuple[float, float, float]:
    """Convert WGS-84 geodetic `(lat_deg, lon_deg, alt_m)` to ECEF XYZ meters."""
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    s_lat = math.sin(lat)
    c_lat = math.cos(lat)
    n_phi = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * s_lat * s_lat)
    x = (n_phi + float(alt_m)) * c_lat * math.cos(lon)
    y = (n_phi + float(alt_m)) * c_lat * math.sin(lon)
    z = (n_phi * (1.0 - _WGS84_E2) + float(alt_m)) * s_lat
    return (x, y, z)


@dataclass(frozen=True)
class LNAVEphemeris:
    """IS-GPS-200 Subframes 1-3 Keplerian broadcast ephemeris parameters."""

    prn: int
    week_number: int = 2345
    iodc: int = 12
    iode: int = 12
    toc_s: float = 74064.0
    toe_s: float = 74064.0
    af0_s: float = 0.0
    af1_ss: float = 0.0
    af2_ss2: float = 0.0
    tgd_s: float = 0.0
    crs_m: float = 0.0
    crc_m: float = 0.0
    cuc_rad: float = 0.0
    cus_rad: float = 0.0
    cic_rad: float = 0.0
    cis_rad: float = 0.0
    delta_n_rad_s: float = 0.0
    m0_rad: float = 0.0
    ecc: float = 0.005
    sqrt_a_m05: float = 5153.65
    omega0_rad: float = 0.0
    i0_rad: float = 0.96
    omega_rad: float = 0.0
    omega_dot_rad_s: float = -8.0e-9
    idot_rad_s: float = 0.0

    def quantized(self) -> LNAVEphemeris:
        """Snap all parameters to exact IS-GPS-200 LNAV binary LSB resolution."""
        sc_231 = _GPS_PI * (2.0**-31)
        sc_243 = _GPS_PI * (2.0**-43)
        return replace(
            self,
            iodc=int(self.iodc) & 0x3FF,
            iode=int(self.iode) & 0xFF,
            toc_s=_quant_unsigned(self.toc_s, 16.0, 16) * 16.0,
            toe_s=_quant_unsigned(self.toe_s, 16.0, 16) * 16.0,
            af0_s=_quant_signed(self.af0_s, 2.0**-31, 22) * (2.0**-31),
            af1_ss=_quant_signed(self.af1_ss, 2.0**-43, 16) * (2.0**-43),
            af2_ss2=_quant_signed(self.af2_ss2, 2.0**-55, 8) * (2.0**-55),
            tgd_s=_quant_signed(self.tgd_s, 2.0**-31, 8) * (2.0**-31),
            crs_m=_quant_signed(self.crs_m, 2.0**-5, 16) * (2.0**-5),
            crc_m=_quant_signed(self.crc_m, 2.0**-5, 16) * (2.0**-5),
            cuc_rad=_quant_signed(self.cuc_rad, 2.0**-29, 16) * (2.0**-29),
            cus_rad=_quant_signed(self.cus_rad, 2.0**-29, 16) * (2.0**-29),
            cic_rad=_quant_signed(self.cic_rad, 2.0**-29, 16) * (2.0**-29),
            cis_rad=_quant_signed(self.cis_rad, 2.0**-29, 16) * (2.0**-29),
            delta_n_rad_s=_quant_signed(self.delta_n_rad_s, sc_243, 16) * sc_243,
            m0_rad=_quant_signed(self.m0_rad, sc_231, 32) * sc_231,
            ecc=_quant_unsigned(self.ecc, 2.0**-33, 32) * (2.0**-33),
            sqrt_a_m05=_quant_unsigned(self.sqrt_a_m05, 2.0**-19, 32) * (2.0**-19),
            omega0_rad=_quant_signed(self.omega0_rad, sc_231, 32) * sc_231,
            i0_rad=_quant_signed(self.i0_rad, sc_231, 32) * sc_231,
            omega_rad=_quant_signed(self.omega_rad, sc_231, 32) * sc_231,
            omega_dot_rad_s=_quant_signed(self.omega_dot_rad_s, sc_243, 24) * sc_243,
            idot_rad_s=_quant_signed(self.idot_rad_s, sc_243, 14) * sc_243,
        )


def compute_sv_ecef_and_clock(ephem: LNAVEphemeris, t_gps_s: float) -> tuple[np.ndarray, float]:
    """Evaluate IS-GPS-200 Table 20-IV SV ECEF position (meters) and clock bias ``dt_sv`` (seconds)."""
    tk = (float(t_gps_s) - ephem.toe_s + _HALF_WEEK_S) % _WEEK_S - _HALF_WEEK_S
    a_m = ephem.sqrt_a_m05**2
    n0 = math.sqrt(_GPS_MU / (a_m**3))
    n = n0 + ephem.delta_n_rad_s
    mk = ephem.m0_rad + n * tk
    ek = mk
    for _ in range(10):
        ek = mk + ephem.ecc * math.sin(ek)
    s_e = math.sin(ek)
    c_e = math.cos(ek)
    vk = math.atan2(math.sqrt(max(0.0, 1.0 - ephem.ecc * ephem.ecc)) * s_e, c_e - ephem.ecc)
    phi_k = vk + ephem.omega_rad
    s2p = math.sin(2.0 * phi_k)
    c2p = math.cos(2.0 * phi_k)
    uk = phi_k + ephem.cus_rad * s2p + ephem.cuc_rad * c2p
    rk = a_m * (1.0 - ephem.ecc * c_e) + ephem.crc_m * c2p + ephem.crs_m * s2p
    ik = ephem.i0_rad + ephem.idot_rad_s * tk + ephem.cis_rad * s2p + ephem.cic_rad * c2p
    xk_p = rk * math.cos(uk)
    yk_p = rk * math.sin(uk)
    omega_k = ephem.omega0_rad + (ephem.omega_dot_rad_s - _GPS_OMEGA_E) * tk - _GPS_OMEGA_E * ephem.toe_s
    s_o = math.sin(omega_k)
    c_o = math.cos(omega_k)
    c_i = math.cos(ik)
    x = xk_p * c_o - yk_p * c_i * s_o
    y = xk_p * s_o + yk_p * c_i * c_o
    z = yk_p * math.sin(ik)
    dt_rel = _GPS_F_REL * ephem.ecc * ephem.sqrt_a_m05 * s_e
    tc = (float(t_gps_s) - ephem.toc_s + _HALF_WEEK_S) % _WEEK_S - _HALF_WEEK_S
    dt_sv = ephem.af0_s + ephem.af1_ss * tc + ephem.af2_ss2 * (tc * tc) + dt_rel - ephem.tgd_s
    return np.array([x, y, z], dtype=np.float64), float(dt_sv)


def _propagation_delay_s(ephem: LNAVEphemeris, rx_ecef: np.ndarray, t_rx_s: float) -> float:
    """Solve light-time + Sagnac Earth-rotation propagation delay ``tau`` at RX GPS time."""
    tau = 0.072
    for _ in range(4):
        r_sv, dt_sv = compute_sv_ecef_and_clock(ephem, t_rx_s - tau)
        theta = _GPS_OMEGA_E * tau
        c_t = math.cos(theta)
        s_t = math.sin(theta)
        r_rot = np.array([c_t * r_sv[0] + s_t * r_sv[1], -s_t * r_sv[0] + c_t * r_sv[1], r_sv[2]], dtype=np.float64)
        tau = float(np.linalg.norm(r_rot - rx_ecef)) / _GPS_C - dt_sv
    return tau


@dataclass(frozen=True)
class GPSL1CAConfig:
    """Configuration for a continuous IS-GPS-200 GPS L1 C/A navigation signal."""

    emitter_id: str
    prn: int = 1
    center_freq_hz: float = GPS_L1_CARRIER_HZ
    native_sample_rate_hz: float = 4_092_000.0
    doppler_hz: float = 0.0
    code_phase_chips: float = 0.0
    amplitude: float = 1.0
    use_valid_lnav: bool = True
    emit_epoch_events: bool = True
    lnav_seed: int = 2026
    ephemeris: LNAVEphemeris | None = None
    rx_ecef_m: tuple[float, float, float] | None = None
    t0_gps_s: float = 74068.5

    def __post_init__(self) -> None:
        """Validate GPS L1 C/A parameters."""
        if not self.emitter_id or not self.emitter_id.strip():
            raise ValueError("emitter_id must be non-empty")
        if int(self.prn) not in _G2_TAPS:
            raise ValueError("prn must be in 1..32")
        if self.native_sample_rate_hz <= 0.0:
            raise ValueError("native_sample_rate_hz must be positive")
        if self.amplitude <= 0.0:
            raise ValueError("amplitude must be positive")


class GPSL1CAEmitter:
    """Stateful continuous GPS L1 C/A emitter implementing ``StatefulEmitter``."""

    def __init__(self, config: GPSL1CAConfig) -> None:
        self.config = config
        self.emitter_id = config.emitter_id
        self.native_sample_rate_hz = float(config.native_sample_rate_hz)
        self.center_freq_hz = float(config.center_freq_hz)
        self._chips = generate_ca_code(config.prn)
        self._chip_rate_hz = GPS_L1CA_CHIP_RATE_HZ * (1.0 + float(config.doppler_hz) / GPS_L1_CARRIER_HZ)
        self._ephem = config.ephemeris.quantized() if config.ephemeris is not None else None
        self._rx_ecef = np.asarray(config.rx_ecef_m, dtype=np.float64) if config.rx_ecef_m is not None else None
        self._sf_cache: dict[int, np.ndarray] = {}
        if self._ephem is not None:
            self._nav_bits = np.empty(0, dtype=np.float64)
        elif config.use_valid_lnav:
            sf_bits = build_lnav_subframes(
                LNAVEphemeris(prn=int(config.prn)).quantized(),
                tow_6s_start=12345,
            )
            self._nav_bits = np.where(sf_bits == 0, 1.0, -1.0)
        else:
            rng = np.random.default_rng(derive_seed(config.lnav_seed, "lnav", config.emitter_id, config.prn))
            rest = rng.integers(0, 2, size=512, dtype=np.int64)
            self._nav_bits = np.where(np.concatenate([np.asarray(_TLM_PREAMBLE, dtype=np.int64), rest]) == 0, 1.0, -1.0)

    def _subframe_nav_vals(self, sf_num: int) -> np.ndarray:
        vals = self._sf_cache.get(sf_num)
        if vals is not None:
            return vals
        if self._ephem is None:
            raise RuntimeError("GPS LNAV ephemeris is not initialized")
        sf_id = (sf_num % 5) + 1
        bits = _build_single_lnav_subframe(sf_id, self._ephem, tow_count_next=(sf_num + 1) & 0x1FFFF)
        vals = np.where(bits == 0, 1.0, -1.0)
        self._sf_cache[sf_num] = vals
        return vals

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Create zero-sample initial carrier-Doppler NCO and epoch state."""
        _ = seed
        return {"carrier_acc": PhaseAccumulator(0.0).snapshot()}

    def _render_keplerian_block(self, start_sample: int, num_samples: int) -> np.ndarray:
        if self._ephem is None or self._rx_ecef is None:
            raise RuntimeError("GPS Keplerian constellation state is not initialized")
        t0 = float(self.config.t0_gps_s) + float(start_sample) / self.native_sample_rate_hz
        dur = float(num_samples) / self.native_sample_rate_hz
        n_knots = max(2, round(dur / 0.02) + 2)
        t_knots = t0 + np.linspace(0.0, dur, n_knots, dtype=np.float64)
        tau_knots = np.array([_propagation_delay_s(self._ephem, self._rx_ecef, float(tk)) for tk in t_knots], dtype=np.float64)
        t_sample = t0 + np.arange(num_samples, dtype=np.float64) / self.native_sample_rate_hz
        tau = np.interp(t_sample, t_knots, tau_knots)
        t_tx = t_sample - tau
        code_vals = self._chips[np.mod(np.floor(t_tx * GPS_L1CA_CHIP_RATE_HZ).astype(np.int64), GPS_L1CA_CODE_LEN)]

        bit_idx = np.floor(t_tx * GPS_L1CA_NAV_BIT_HZ).astype(np.int64)
        sf_nums = np.floor_divide(bit_idx, 300)
        bit_in_sf = np.mod(bit_idx, 300)
        nav_vals = np.empty(num_samples, dtype=np.float32)
        for sf_n in range(int(sf_nums[0]), int(sf_nums[-1]) + 1):
            mask = sf_nums == sf_n
            if np.any(mask):
                nav_vals[mask] = self._subframe_nav_vals(sf_n)[bit_in_sf[mask]].astype(np.float32)

        cyc_frac = np.mod(-GPS_L1_CARRIER_HZ * tau, 1.0)
        ph32 = (2.0 * math.pi * cyc_frac).astype(np.float32)
        scale32 = (float(self.config.amplitude) * code_vals.astype(np.float32)) * nav_vals
        out = np.empty(num_samples, dtype=np.complex64)
        out.real = scale32 * np.cos(ph32)
        out.imag = scale32 * np.sin(ph32)
        return out

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render exact sample-indexed GPS L1 C/A baseband IQ over ``[start_sample, start_sample + num_samples)``."""
        if start_sample < 0 or num_samples < 0:
            raise ValueError("start_sample and num_samples must be non-negative")
        if num_samples == 0:
            return np.empty(0, dtype=np.complex64), state, []
        if self._ephem is not None and self._rx_ecef is not None:
            return self._render_keplerian_block(start_sample, num_samples), state, []

        idx = np.arange(start_sample, start_sample + num_samples, dtype=np.float64)
        total_chips = float(self.config.code_phase_chips) + idx * (self._chip_rate_hz / self.native_sample_rate_hz)
        chip_indices = np.floor(total_chips).astype(np.int64)
        epoch_indices = np.floor_divide(chip_indices, GPS_L1CA_CODE_LEN)
        code_vals = self._chips[np.mod(chip_indices, GPS_L1CA_CODE_LEN)]

        # 20 C/A epochs (20 ms) per 50 bps LNAV navigation data bit
        bit_indices = np.floor_divide(epoch_indices, 20)
        nav_vals = self._nav_bits[np.mod(bit_indices, self._nav_bits.size)]

        carrier_acc = PhaseAccumulator()
        carrier_acc.restore(state["carrier_acc"])
        osc = carrier_acc.advance_complex(num_samples, float(self.config.doppler_hz), self.native_sample_rate_hz, dtype=np.complex128)
        iq = (float(self.config.amplitude) * code_vals * nav_vals * osc).astype(np.complex64)

        events: list[EventRecord] = []
        if self.config.emit_epoch_events:
            ep_start = int(epoch_indices[0])
            ep_end = int(epoch_indices[-1])
            block_ticks = clock.sample_interval_to_ticks(start_sample, num_samples, self.native_sample_rate_hz)
            for ep in range(ep_start, ep_end + 1):
                s_begin = max(0.0, (float(ep * GPS_L1CA_CODE_LEN) - float(self.config.code_phase_chips)) * (self.native_sample_rate_hz / self._chip_rate_hz))
                s_finish = max(s_begin + 1.0, (float((ep + 1) * GPS_L1CA_CODE_LEN) - float(self.config.code_phase_chips)) * (self.native_sample_rate_hz / self._chip_rate_hz))
                i0 = max(start_sample, round(s_begin))
                i1 = min(start_sample + num_samples, round(s_finish))
                if i1 <= i0:
                    continue
                ev_span = clock.sample_interval_to_ticks(i0, i1 - i0, self.native_sample_rate_hz)
                events.append(
                    EventRecord(
                        event_id=f"{self.emitter_id}_prn{self.config.prn}_ep{ep}",
                        emitter_id=self.emitter_id,
                        kind="gps_l1ca_epoch",
                        start_tick=ev_span.start,
                        stop_tick=ev_span.stop,
                        partial_left=ev_span.start <= block_ticks.start and round(s_begin) < start_sample,
                        partial_right=ev_span.stop >= block_ticks.stop and round(s_finish) > start_sample + num_samples,
                        metadata={"prn": int(self.config.prn), "epoch_index": ep, "nav_bit_index": ep // 20},
                    )
                )

        next_state = {"carrier_acc": carrier_acc.snapshot()}
        return iq, next_state, events


def acquire_gps_l1ca(
    iq: np.ndarray,
    sample_rate_hz: float,
    prn: int,
    *,
    doppler_grid_hz: Sequence[float] | None = None,
    coherent_ms: int = 4,
) -> dict[str, float]:
    """Independent FFT parallel code-phase / Doppler acquisition verifier reading only IQ."""
    sig = np.asarray(iq, dtype=np.complex128).reshape(-1)
    n_1ms = round(1e-3 * float(sample_rate_hz))
    n_use = min(sig.size, n_1ms * max(1, int(coherent_ms)))
    n_ms_used = max(1, n_use // n_1ms)
    n_tot = n_ms_used * n_1ms
    if n_tot < n_1ms:
        raise ValueError("Need at least 1 ms of samples for GPS L1 C/A acquisition")
    seg = sig[:n_tot]

    chips = generate_ca_code(prn)
    idx_1ms = np.arange(n_1ms, dtype=np.float64)
    local_code = chips[np.mod(np.floor(idx_1ms * (GPS_L1CA_CHIP_RATE_HZ / float(sample_rate_hz))).astype(np.int64), GPS_L1CA_CODE_LEN)]
    local_fft_conj = np.conj(np.fft.fft(local_code))

    grid = np.arange(-5000.0, 5001.0, 250.0) if doppler_grid_hz is None else np.asarray(doppler_grid_hz, dtype=np.float64)
    t_all = np.arange(n_tot, dtype=np.float64) / float(sample_rate_hz)

    best_peak = -1.0
    best_doppler = 0.0
    best_sample_lag = 0
    all_peaks: list[np.ndarray] = []
    for fd in grid:
        wiped = seg * np.exp(-2j * np.pi * float(fd) * t_all)
        blocks = wiped.reshape(n_ms_used, n_1ms)
        coh = np.sum(blocks, axis=0)
        corr = np.abs(np.fft.ifft(np.fft.fft(coh) * local_fft_conj))
        all_peaks.append(corr)
        pk_idx = int(np.argmax(corr))
        pk_val = float(corr[pk_idx])
        if pk_val > best_peak:
            best_peak = pk_val
            best_doppler = float(fd)
            best_sample_lag = pk_idx

    flat = np.concatenate(all_peaks)
    med = max(1e-18, float(np.median(flat)))
    peak_to_med_db = 20.0 * math.log10(max(1e-18, best_peak) / med)
    # Positive lag index corresponds to delay -> initial code_phase = (N - lag) % N -> chips
    code_phase_chips = ((n_1ms - best_sample_lag) % n_1ms) * (GPS_L1CA_CHIP_RATE_HZ / float(sample_rate_hz))
    code_phase_chips %= GPS_L1CA_CODE_LEN
    return {
        "code_phase_chips": float(code_phase_chips),
        "doppler_hz": best_doppler,
        "peak_to_median_db": peak_to_med_db,
        "peak_value": best_peak,
    }


def _solve_zero_parity_bits(data22: int, d29_prev: int, d30_prev: int) -> int:
    """Solve bits 23..24 of a 24-bit LNAV source word so transmitted D29=0 and D30=0."""
    for tail2 in range(4):
        cand = ((int(data22) & 0x3FFFFF) << 2) | tail2
        word = encode_lnav_word_30(cand, d29_prev=d29_prev, d30_prev=d30_prev)
        if int(word[28]) == 0 and int(word[29]) == 0:
            return cand
    raise AssertionError("Failed to zero LNAV word bits 29..30")


def encode_lnav_word_30(
    data24: int,
    *,
    d29_prev: int = 0,
    d30_prev: int = 0,
) -> np.ndarray:
    """Encode a 24-bit IS-GPS-200 LNAV source word into a 30-bit parity-checked transmitted word."""
    d29_s = int(d29_prev) & 1
    d30_s = int(d30_prev) & 1
    # 1-indexed source bits d[1..24] where d[1] is MSB
    d = [0, *(((int(data24) >> (23 - idx)) & 1) for idx in range(24))]
    d25 = d29_s ^ d[1] ^ d[2] ^ d[3] ^ d[5] ^ d[6] ^ d[10] ^ d[11] ^ d[12] ^ d[13] ^ d[14] ^ d[17] ^ d[18] ^ d[20] ^ d[23]
    d26 = d30_s ^ d[2] ^ d[3] ^ d[4] ^ d[6] ^ d[7] ^ d[11] ^ d[12] ^ d[13] ^ d[14] ^ d[15] ^ d[18] ^ d[19] ^ d[21] ^ d[24]
    d27 = d29_s ^ d[1] ^ d[3] ^ d[4] ^ d[5] ^ d[7] ^ d[8] ^ d[12] ^ d[13] ^ d[14] ^ d[15] ^ d[16] ^ d[19] ^ d[20] ^ d[22]
    d28 = d30_s ^ d[2] ^ d[4] ^ d[5] ^ d[6] ^ d[8] ^ d[9] ^ d[13] ^ d[14] ^ d[15] ^ d[16] ^ d[17] ^ d[20] ^ d[21] ^ d[23]
    d29 = d30_s ^ d[1] ^ d[3] ^ d[5] ^ d[6] ^ d[7] ^ d[9] ^ d[10] ^ d[14] ^ d[15] ^ d[16] ^ d[17] ^ d[18] ^ d[21] ^ d[22] ^ d[24]
    d30 = d29_s ^ d[3] ^ d[5] ^ d[6] ^ d[8] ^ d[9] ^ d[10] ^ d[11] ^ d[13] ^ d[15] ^ d[19] ^ d[22] ^ d[23] ^ d[24]
    tx_data = [d[idx] ^ d30_s for idx in range(1, 25)]
    return np.asarray([*tx_data, d25, d26, d27, d28, d29, d30], dtype=np.uint8)


def _pack_lnav_subframe(sf_id: int, tow_count_next: int, words_3_to_9: Sequence[int], w10_top22: int) -> np.ndarray:
    w1 = encode_lnav_word_30((0x8B << 16), d29_prev=0, d30_prev=0)
    how22 = ((int(tow_count_next) & 0x1FFFF) << 5) | (int(sf_id) & 0x7)
    w2_data24 = _solve_zero_parity_bits(how22, int(w1[28]), int(w1[29]))
    w2 = encode_lnav_word_30(w2_data24, d29_prev=int(w1[28]), d30_prev=int(w1[29]))
    words = [w1, w2]
    d29, d30 = int(w2[28]), int(w2[29])
    for d24 in words_3_to_9:
        w = encode_lnav_word_30(int(d24) & 0xFFFFFF, d29_prev=d29, d30_prev=d30)
        words.append(w)
        d29, d30 = int(w[28]), int(w[29])
    w10_data24 = _solve_zero_parity_bits(int(w10_top22) & 0x3FFFFF, d29, d30)
    words.append(encode_lnav_word_30(w10_data24, d29_prev=d29, d30_prev=d30))
    return np.concatenate(words)


def _build_single_lnav_subframe(sf_id: int, ephem: LNAVEphemeris, *, tow_count_next: int) -> np.ndarray:
    """Build one 300-bit IS-GPS-200 Subframe (`1..5`) from a quantized ``LNAVEphemeris``."""
    sc_231 = _GPS_PI * (2.0**-31)
    sc_243 = _GPS_PI * (2.0**-43)
    if sf_id == 1:
        iodc = int(ephem.iodc) & 0x3FF
        toc_q = _quant_unsigned(ephem.toc_s, 16.0, 16)
        tgd_q = _quant_signed(ephem.tgd_s, 2.0**-31, 8) & 0xFF
        af2_q = _quant_signed(ephem.af2_ss2, 2.0**-55, 8) & 0xFF
        af1_q = _quant_signed(ephem.af1_ss, 2.0**-43, 16) & 0xFFFF
        af0_q = _quant_signed(ephem.af0_s, 2.0**-31, 22) & 0x3FFFFF
        w3 = ((int(ephem.week_number) & 0x3FF) << 14) | (1 << 12) | ((iodc >> 8) & 0x3)
        w8 = ((iodc & 0xFF) << 16) | toc_q
        w9 = (af2_q << 16) | af1_q
        return _pack_lnav_subframe(1, tow_count_next, [w3, 0x155555, 0xAAAAAA, 0x555555, 0xAAAA00 | tgd_q, w8, w9], af0_q)
    sf_eph1 = 2
    if sf_id == sf_eph1:
        iode = int(ephem.iode) & 0xFF
        crs_q = _quant_signed(ephem.crs_m, 2.0**-5, 16) & 0xFFFF
        dn_q = _quant_signed(ephem.delta_n_rad_s, sc_243, 16) & 0xFFFF
        m0_q = _quant_signed(ephem.m0_rad, sc_231, 32) & 0xFFFFFFFF
        cuc_q = _quant_signed(ephem.cuc_rad, 2.0**-29, 16) & 0xFFFF
        e_q = _quant_unsigned(ephem.ecc, 2.0**-33, 32) & 0xFFFFFFFF
        cus_q = _quant_signed(ephem.cus_rad, 2.0**-29, 16) & 0xFFFF
        sa_q = _quant_unsigned(ephem.sqrt_a_m05, 2.0**-19, 32) & 0xFFFFFFFF
        toe_q = _quant_unsigned(ephem.toe_s, 16.0, 16)
        w3 = (iode << 16) | crs_q
        w4 = (dn_q << 16) | ((m0_q >> 24) & 0xFF)
        w5 = m0_q & 0xFFFFFF
        w6 = (cuc_q << 16) | ((e_q >> 24) & 0xFF)
        w7 = e_q & 0xFFFFFF
        w8 = (cus_q << 16) | ((sa_q >> 24) & 0xFF)
        w9 = sa_q & 0xFFFFFF
        return _pack_lnav_subframe(2, tow_count_next, [w3, w4, w5, w6, w7, w8, w9], toe_q << 6)
    sf_eph2 = 3
    if sf_id == sf_eph2:
        iode = int(ephem.iode) & 0xFF
        cic_q = _quant_signed(ephem.cic_rad, 2.0**-29, 16) & 0xFFFF
        o0_q = _quant_signed(ephem.omega0_rad, sc_231, 32) & 0xFFFFFFFF
        cis_q = _quant_signed(ephem.cis_rad, 2.0**-29, 16) & 0xFFFF
        i0_q = _quant_signed(ephem.i0_rad, sc_231, 32) & 0xFFFFFFFF
        crc_q = _quant_signed(ephem.crc_m, 2.0**-5, 16) & 0xFFFF
        w_q = _quant_signed(ephem.omega_rad, sc_231, 32) & 0xFFFFFFFF
        odot_q = _quant_signed(ephem.omega_dot_rad_s, sc_243, 24) & 0xFFFFFF
        idot_q = _quant_signed(ephem.idot_rad_s, sc_243, 14) & 0x3FFF
        w3 = (cic_q << 16) | ((o0_q >> 24) & 0xFF)
        w4 = o0_q & 0xFFFFFF
        w5 = (cis_q << 16) | ((i0_q >> 24) & 0xFF)
        w6 = i0_q & 0xFFFFFF
        w7 = (crc_q << 16) | ((w_q >> 24) & 0xFF)
        w8 = w_q & 0xFFFFFF
        return _pack_lnav_subframe(3, tow_count_next, [w3, w4, w5, w6, w7, w8, odot_q], (iode << 14) | idot_q)
    return _pack_lnav_subframe(
        sf_id,
        tow_count_next,
        [(1 << 22) | (63 << 16) | 0xAAAA, 0x555555, 0xAAAAAA, 0x555555, 0xAAAAAA, 0x555555, 0xAAAAAA],
        0x2AAAAA,
    )


def build_lnav_subframes(ephem: LNAVEphemeris, *, tow_6s_start: int = 12345) -> np.ndarray:
    """Build full 1500-bit IS-GPS-200 Subframes 1..5 LNAV master frame with incrementing HOW TOW."""
    q_eph = ephem.quantized()
    subframes = [
        _build_single_lnav_subframe(sf_id, q_eph, tow_count_next=(int(tow_6s_start) + sf_id) & 0x1FFFF)
        for sf_id in range(1, 6)
    ]
    return np.concatenate(subframes)


def build_lnav_subframe_1(*, tow_count: int = 12345, prn: int = 1, week_number: int = 2345) -> np.ndarray:
    """Build a 300-bit IS-GPS-200 Subframe 1 (TLM + HOW + Words 3..10) with valid Hamming parity."""
    return _build_single_lnav_subframe(
        1,
        LNAVEphemeris(prn=int(prn), week_number=int(week_number), iodc=int(prn)).quantized(),
        tow_count_next=tow_count,
    )


def build_gps_scenario_constellation(
    emitter_id: str = "gps_constellation",
    *,
    rx_llh_deg: tuple[float, float, float] = (37.422, -122.084, 30.0),
    t0_gps_s: float = 74068.5,
    week_number: int = 2345,
    prns: Sequence[int] = (1, 3, 6, 11, 17, 24),
    sample_rate_hz: float = 2_048_000.0,
    amplitude: float = 1.0,
) -> tuple[GPSConstellationEmitter, tuple[float, float, float]]:
    """Construct a multi-SV visible Keplerian GPS L1 C/A constellation for ``rx_llh_deg``."""
    rx_ecef = llh_to_ecef_m(*rx_llh_deg)
    rx_lat, rx_lon, _ = rx_llh_deg
    toe_s = round((t0_gps_s + 16.0) / 16.0) * 16.0
    i0 = 0.96
    sky_offsets = ((-48.0, 0.0), (14.0, 0.0), (-25.0, -52.0), (-25.0, 52.0), (10.0, -48.0), (10.0, 48.0))
    configs: list[GPSL1CAConfig] = []
    for idx, prn in enumerate(prns):
        d_lat, d_lon = sky_offsets[idx % len(sky_offsets)]
        sv_lat = math.radians(max(-50.0, min(50.0, rx_lat + d_lat)))
        sv_lon = math.radians(rx_lon + d_lon)
        u0 = math.asin(max(-0.98, min(0.98, math.sin(sv_lat) / math.sin(i0))))
        if idx % 2 == 1:
            u0 = math.pi - u0
        dlon_node = math.atan2(math.cos(i0) * math.sin(u0), math.cos(u0))
        omega0 = ((sv_lon - dlon_node + _GPS_OMEGA_E * toe_s + math.pi) % (2.0 * math.pi)) - math.pi
        eph = LNAVEphemeris(
            prn=int(prn),
            week_number=int(week_number),
            iodc=int(prn) + 10,
            iode=int(prn) + 10,
            toc_s=toe_s,
            toe_s=toe_s,
            m0_rad=u0,
            omega0_rad=omega0,
            i0_rad=i0,
        ).quantized()
        configs.append(
            GPSL1CAConfig(
                emitter_id=f"{emitter_id}_sv{int(prn)}",
                prn=int(prn),
                native_sample_rate_hz=float(sample_rate_hz),
                amplitude=float(amplitude),
                emit_epoch_events=False,
                ephemeris=eph,
                rx_ecef_m=rx_ecef,
                t0_gps_s=float(t0_gps_s),
            )
        )
    return GPSConstellationEmitter(emitter_id, configs), rx_ecef


class GPSConstellationEmitter:
    """Coherent multi-SV GPS L1 C/A constellation combiner implementing ``StatefulEmitter``."""

    def __init__(
        self,
        emitter_id: str,
        satellites: Sequence[GPSL1CAConfig],
    ) -> None:
        if not satellites:
            raise ValueError("GPSConstellationEmitter requires at least one satellite")
        self.emitter_id = str(emitter_id)
        self._sats = [GPSL1CAEmitter(cfg) for cfg in satellites]
        self.native_sample_rate_hz = float(self._sats[0].native_sample_rate_hz)
        self.center_freq_hz = float(self._sats[0].center_freq_hz)
        for sat in self._sats[1:]:
            if not math.isclose(sat.native_sample_rate_hz, self.native_sample_rate_hz, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError("All constellation satellites must share native_sample_rate_hz")
            if not math.isclose(sat.center_freq_hz, self.center_freq_hz, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError("All constellation satellites must share center_freq_hz")

    def initial_state(self, seed: int) -> dict[str, Any]:
        """Build per-SV initial states."""
        return {"sat_states": [sat.initial_state(seed) for sat in self._sats]}

    def render_block(
        self,
        start_sample: int,
        num_samples: int,
        state: dict[str, Any],
        clock: SessionClock,
    ) -> tuple[np.ndarray, dict[str, Any], list[EventRecord]]:
        """Render coherent sum of all GPS L1 C/A satellites over ``[start_sample, start_sample + num_samples)``."""
        acc = np.zeros(num_samples, dtype=np.complex128)
        next_states: list[dict[str, Any]] = []
        events: list[EventRecord] = []
        for sat, st in zip(self._sats, state["sat_states"], strict=True):
            iq_s, st_next, evs = sat.render_block(start_sample, num_samples, st, clock)
            acc += iq_s.astype(np.complex128)
            next_states.append(st_next)
            events.extend(evs)
        return acc.astype(np.complex64), {"sat_states": next_states}, events
