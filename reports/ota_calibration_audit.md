# TorchSIG 3.0.0.dev0 Real-Capture OTA & Watterson HF Calibration Audit

- **Generated (UTC):** `2026-12-16T19:57:28.635297+00:00`
- **Hardware Check:** `No physical USB SDR attached (ioreg); audited on cached real RTL-SDR & HF captures`
- **Strict Calibration Gate:** `KS D <= 0.30 AND p_eff >= 0.01`

## Real OTA: Chicago MW AM Broadcast (`chicago_am_slice.sigmf` @ 64 kHz channelized)

Reference segments: `32` | Simulated matched segments: `32`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 78.125 (1019.531) | 187.500 (8054.688) | 0.281 | 0.9951 | 2108.398 | `calibrated` |
| `obw_99_hz` | 5671.875 (13886.719) | 13679.688 (8625.000) | 0.625 | 0.6348 | 6427.734 | `gap` |
| `papr_db` | 4.788 (3.226) | 4.584 (2.022) | 0.281 | 0.9910 | 0.770 | `calibrated` |
| `env_cv` | 0.312 (0.297) | 0.295 (0.154) | 0.344 | 0.4979 | 0.063 | `gap` |
| `cspr_db` | 16.379 (16.606) | 10.941 (7.600) | 0.312 | 0.7170 | 4.399 | `gap` |
| `usb_lsb_asym_db` | 0.257 (0.543) | 0.290 (0.634) | 0.250 | 0.3682 | 0.478 | `calibrated` |
| `hi_lo_pk_asym` | -0.334 (1.125) | 0.837 (1.755) | 0.438 | 0.6666 | 0.491 | `gap` |
| `abs_c40` | 1.281 (0.486) | 1.660 (0.498) | 0.469 | 0.6587 | 0.439 | `gap` |
| `abs_c42` | 1.101 (0.655) | 1.660 (0.502) | 0.594 | 0.2808 | 0.439 | `gap` |

## Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `AM` (`panoradio_hf_subset.npz` @ 6 kHz)

Reference segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 11.719 (128.906) | 395.508 (1672.852) | 0.356 | 0.0404 | 509.505 | `gap` |
| `obw_99_hz` | 4004.883 (3770.508) | 4608.398 (1889.648) | 0.267 | 0.5787 | 892.513 | `calibrated` |
| `papr_db` | 5.870 (2.178) | 6.075 (2.343) | 0.178 | 0.8804 | 0.493 | `calibrated` |
| `env_cv` | 0.348 (0.247) | 0.331 (0.219) | 0.156 | 0.9839 | 0.033 | `calibrated` |
| `cspr_db` | 13.270 (7.410) | 9.989 (5.695) | 0.333 | 0.0792 | 4.121 | `gap` |
| `usb_lsb_asym_db` | 0.010 (0.666) | -0.054 (1.310) | 0.244 | 0.1359 | 1.118 | `calibrated` |
| `hi_lo_pk_asym` | 0.016 (0.965) | -0.192 (1.426) | 0.222 | 0.2165 | 0.183 | `calibrated` |
| `abs_c40` | 0.626 (0.961) | 0.592 (0.692) | 0.178 | 0.6272 | 0.112 | `calibrated` |
| `abs_c42` | 0.916 (0.744) | 0.804 (0.692) | 0.133 | 0.9896 | 0.118 | `calibrated` |

## Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `USB` (`panoradio_hf_subset.npz` @ 6 kHz)

Reference segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 2018.555 (2115.234) | 1784.180 (1054.688) | 0.222 | 0.3897 | 436.719 | `calibrated` |
| `obw_99_hz` | 5326.172 (3360.352) | 5159.180 (2428.711) | 0.156 | 0.9394 | 227.018 | `calibrated` |
| `papr_db` | 10.604 (2.586) | 10.213 (1.360) | 0.267 | 0.1502 | 0.700 | `calibrated` |
| `env_cv` | 0.620 (0.263) | 0.717 (0.175) | 0.333 | 0.0188 | 0.070 | `gap` |
| `cspr_db` | -12.332 (5.919) | -10.053 (5.261) | 0.333 | 0.0203 | 3.053 | `gap` |
| `usb_lsb_asym_db` | -10.250 (7.130) | -8.192 (8.528) | 0.267 | 0.1161 | 4.999 | `calibrated` |
| `hi_lo_pk_asym` | -0.407 (0.274) | -0.285 (0.456) | 0.244 | 0.3688 | 0.106 | `calibrated` |
| `abs_c40` | 0.094 (0.147) | 0.072 (0.108) | 0.222 | 0.2348 | 0.054 | `calibrated` |
| `abs_c42` | 0.602 (1.607) | 0.700 (0.882) | 0.200 | 0.5489 | 0.419 | `calibrated` |

## Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `LSB` (`panoradio_hf_subset.npz` @ 6 kHz)

Reference segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 1939.453 (1456.055) | 1725.586 (981.445) | 0.156 | 0.9899 | 352.604 | `calibrated` |
| `obw_99_hz` | 5047.852 (3014.648) | 5176.758 (3137.695) | 0.133 | 0.9552 | 246.224 | `calibrated` |
| `papr_db` | 10.483 (2.870) | 10.046 (1.389) | 0.178 | 0.6895 | 0.717 | `calibrated` |
| `env_cv` | 0.670 (0.275) | 0.734 (0.149) | 0.400 | 0.0089 | 0.069 | `gap` |
| `cspr_db` | -15.091 (6.942) | -10.328 (5.604) | 0.356 | 0.0242 | 3.636 | `gap` |
| `usb_lsb_asym_db` | 10.960 (4.178) | 8.162 (6.235) | 0.356 | 0.0371 | 5.338 | `gap` |
| `hi_lo_pk_asym` | 0.386 (0.415) | 0.442 (0.427) | 0.111 | 0.9440 | 0.050 | `calibrated` |
| `abs_c40` | 0.095 (0.133) | 0.082 (0.109) | 0.111 | 0.9440 | 0.033 | `calibrated` |
| `abs_c42` | 0.741 (1.766) | 0.861 (1.271) | 0.333 | 0.0873 | 0.680 | `gap` |

## Calibration & Polarity Verification

- **Panoradio `conj(iq)` check:** raw USB `-10.250 dB` -> conjugated `10.250 dB` (raw LSB `10.960 dB`, swap verified=`True`).
