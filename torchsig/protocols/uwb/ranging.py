"""UWB two-way ranging, TDoA and phase-difference angle of arrival. Times in seconds, distances in metres, angles in rad.

Sign conventions: a clock running fast by ``ffo`` reads ``1 + ffo`` seconds per true second. ``antenna_delay_error_s`` is
the part of a device's transmit plus receive delay that calibration missed.
"""

from __future__ import annotations

import numpy as np

from torchsig.protocols.uwb.codes import CHIP_RATE_HZ

__all__ = [
    "RANGING_COUNTER_HZ",
    "SPEED_OF_LIGHT",
    "apply_antenna_delay",
    "ds_twr",
    "pdoa_angle",
    "pdoa_phase",
    "quantize_timestamp",
    "ss_twr",
    "ss_twr_drift_bias",
    "tdoa_position",
]

SPEED_OF_LIGHT = 299792458.0
RANGING_COUNTER_HZ = 128 * CHIP_RATE_HZ  # 802.15.4 ranging counter, 15.65 ps per count


def quantize_timestamp(t_s: float) -> float:
    """Round a clock reading to the 802.15.4 ranging counter."""
    return round(t_s * RANGING_COUNTER_HZ) / RANGING_COUNTER_HZ


def apply_antenna_delay(tx_s: float, rx_s: float, tx_error_s: float, rx_error_s: float) -> tuple[float, float]:
    """Timestamps a device reports when its true antenna delays exceed the calibrated ones by the given errors.

    Transmissions leave later than reported and receptions are stamped later than they reached the antenna.
    """
    return tx_s - tx_error_s, rx_s + rx_error_s


def ss_twr(t_round_s: float, t_reply_s: float, clock_offset: float = 0.0) -> float:
    """Single-sided two-way time of flight ``(Tround - Treply * (1 - clock_offset)) / 2``.

    ``clock_offset`` is the responder's rate relative to the initiator's minus one, for example measured from the carrier.
    """
    return 0.5 * (t_round_s - t_reply_s * (1.0 - clock_offset))


def ss_twr_drift_bias(t_reply_s: float, ffo_initiator: float, ffo_responder: float) -> float:
    """First-order time-of-flight error of uncorrected SS-TWR: ``Treply * (ffo_initiator - ffo_responder) / 2``."""
    return 0.5 * t_reply_s * (ffo_initiator - ffo_responder)


def ds_twr(t_round1_s: float, t_reply1_s: float, t_round2_s: float, t_reply2_s: float) -> float:
    """Asymmetric double-sided two-way time of flight (Neirynck, Luk, McLaughlin, WPNC 2016).

    ``t_round1``/``t_reply2`` are measured by the initiator, ``t_reply1``/``t_round2`` by the responder. The remaining clock
    error is of order ``ffo * tof``, not ``ffo * reply time``.
    """
    total = t_round1_s + t_round2_s + t_reply1_s + t_reply2_s
    return (t_round1_s * t_round2_s - t_reply1_s * t_reply2_s) / total


def pdoa_phase(angle_rad: float, spacing_m: float, center_hz: float) -> float:
    """Phase of antenna 1 relative to antenna 0 (rad, wrapped) for a plane wave ``angle_rad`` from broadside.

    Positive angles are towards antenna 1, which the wave then reaches first.
    """
    return float(np.angle(np.exp(2j * np.pi * center_hz * spacing_m * np.sin(angle_rad) / SPEED_OF_LIGHT)))


def pdoa_angle(first_path: np.ndarray, spacing_m: float, center_hz: float) -> float:
    """Angle from broadside from two first-path phasors; ``nan`` when the phase is not reachable at this spacing.

    Unambiguous over +/-90 degrees only for spacing up to half a wavelength.
    """
    a, b = np.asarray(first_path).ravel()
    s = np.angle(b * np.conj(a)) * SPEED_OF_LIGHT / (2 * np.pi * center_hz * spacing_m)
    return float(np.arcsin(s)) if abs(s) <= 1.0 else float("nan")


def tdoa_position(anchors_m: np.ndarray, toa_s: np.ndarray, guess_m: np.ndarray, *, iterations: int = 50) -> tuple[np.ndarray, float]:
    """Least-squares position and common time offset from arrival times at (or from) synchronised anchors.

    Solves ``toa[i] = abs(anchor[i] - x) / c + t0`` by damped Gauss-Newton, which for equal-variance times is the optimal use of
    the time differences. UL-TDoA: ``toa`` are anchor readings of one tag blink. DL-TDoA: ``toa`` are the tag's readings of
    anchor messages minus their announced transmit times. Needs one more anchor than position dimensions.
    """
    p = np.asarray(anchors_m, dtype=np.float64)
    r = np.asarray(toa_s, dtype=np.float64) * SPEED_OF_LIGHT
    if p.ndim != 2 or r.shape != (p.shape[0],) or p.shape[0] < p.shape[1] + 1:  # noqa: PLR2004
        raise ValueError("need (n, dims) anchors with n >= dims + 1 and one arrival time each")
    x = np.array(guess_m, dtype=np.float64)

    def residual(at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diff = at - p
        dist = np.linalg.norm(diff, axis=1)
        e = r - dist
        jac = diff / np.maximum(dist, 1e-9)[:, None]
        return e - e.mean(), jac - jac.mean(axis=0), e

    damping = 1e-6
    e, jac, raw = residual(x)
    for _ in range(iterations):
        step = np.linalg.solve(jac.T @ jac + damping * np.eye(x.size), jac.T @ e)
        trial = residual(x + step)
        if trial[0] @ trial[0] <= e @ e:
            x, (e, jac, raw), damping = x + step, trial, max(damping / 10, 1e-12)
            if np.linalg.norm(step) < 1e-9:  # noqa: PLR2004
                break
        else:
            damping *= 10
    return x, float(raw.mean() / SPEED_OF_LIGHT)
