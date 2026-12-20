# TorchSIG 3.0.0.dev0 Real-Capture OTA & Watterson HF Calibration Audit

- **Generated (UTC):** `2026-12-20T14:48:26.802945+00:00`
- **Hardware Check:** `No physical USB SDR attached (ioreg); audited on cached real RTL-SDR & HF captures`
- **Strict Calibration Gate:** `KS D <= 0.30 AND p_eff >= 0.01`

## Real OTA: Chicago MW AM Broadcast (`chicago_am_slice.sigmf` @ 64 kHz channelized)

Reference segments: `32` | Simulated matched segments: `32`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 78.125 (1019.531) | 31.250 (6289.062) | 0.250 | 0.9992 | 1791.016 | `calibrated` |
| `obw_99_hz` | 5671.875 (13886.719) | 9515.625 (15750.000) | 0.250 | 1.0000 | 2472.656 | `calibrated` |
| `papr_db` | 4.788 (3.226) | 4.174 (2.320) | 0.250 | 0.9997 | 0.571 | `calibrated` |
| `env_cv` | 0.312 (0.297) | 0.276 (0.170) | 0.250 | 0.9218 | 0.049 | `calibrated` |
| `cspr_db` | 16.379 (16.606) | 11.784 (6.740) | 0.281 | 0.9211 | 4.538 | `calibrated` |
| `usb_lsb_asym_db` | 0.257 (0.543) | 0.167 (0.517) | 0.156 | 0.9975 | 0.471 | `calibrated` |
| `hi_lo_pk_asym` | -0.334 (1.125) | -0.284 (1.124) | 0.156 | 0.9887 | 0.112 | `calibrated` |
| `abs_c40` | 1.281 (0.486) | 1.188 (0.273) | 0.250 | 0.9998 | 0.184 | `calibrated` |
| `abs_c42` | 1.101 (0.655) | 1.179 (0.517) | 0.156 | 1.0000 | 0.091 | `calibrated` |

## Real OTA (`open_iq_bench_v2`): Madrid ADS-B 1090ES (`adsb_madrid_8msps.sigmf` @ 8 MS/s)

Reference segments: `24` | Simulated matched segments: `24`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 4109375.000 (2716796.875) | 2851562.500 (1781250.000) | 0.292 | 0.3715 | 486979.167 | `calibrated` |
| `obw_99_hz` | 6949218.750 (1199218.750) | 6996093.750 (794921.875) | 0.292 | 0.2663 | 210286.458 | `calibrated` |
| `papr_db` | 12.022 (7.170) | 9.914 (5.917) | 0.292 | 0.6134 | 2.079 | `calibrated` |
| `env_cv` | 1.136 (0.422) | 1.191 (0.319) | 0.250 | 0.6273 | 0.320 | `calibrated` |
| `spec_flatness` | 0.290 (0.257) | 0.222 (0.116) | 0.292 | 0.3900 | 0.052 | `calibrated` |

## Real OTA (`open_iq_bench_v2`): USRP B205mini Live-Sky GPS L1 (`gps_l1_live_sky_usrp.sigmf` @ 4 MS/s)

Reference segments: `32` | Simulated matched segments: `32`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `papr_db` | 9.192 (0.894) | 9.204 (0.589) | 0.156 | 0.8296 | 0.115 | `calibrated` |
| `env_cv` | 0.519 (0.008) | 0.522 (0.006) | 0.250 | 0.6221 | 0.003 | `calibrated` |
| `spec_flatness` | 0.441 (0.014) | 0.440 (0.008) | 0.156 | 0.9322 | 0.002 | `calibrated` |

## Real OTA (`open_iq_bench_v2`): Zenodo Wi-Fi 802.11a/g RFFI (`wifi_rffi_zenodo_20186947.npz` @ 20 MS/s)

Reference segments: `24` | Simulated matched segments: `24`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 16190104.167 (114583.333) | 16247395.833 (121093.750) | 0.417 | 0.3257 | 55989.583 | `gap` |
| `obw_99_hz` | 17880208.333 (125000.000) | 18182291.667 (385416.667) | 0.583 | 0.0021 | 304470.486 | `gap` |
| `spec_flatness` | 0.516 (0.013) | 0.516 (0.011) | 0.125 | 0.9967 | 0.002 | `calibrated` |

## Real OTA (`open_iq_bench_v2`): GR4 400 MHz Packet Bursts (`gr4_pkt_400m_3p2msps.sigmf` @ 3.2 MS/s)

Reference segments: `24` | Simulated matched segments: `24`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `papr_db` | 9.436 (0.875) | 9.263 (0.709) | 0.250 | 0.4413 | 0.557 | `calibrated` |
| `env_cv` | 0.521 (0.012) | 0.520 (0.009) | 0.250 | 0.4413 | 0.074 | `calibrated` |

## Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `AM` (`panoradio_hf_subset.npz` @ 6 kHz)

Reference segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 11.719 (128.906) | 35.156 (1113.281) | 0.178 | 0.6632 | 263.607 | `calibrated` |
| `obw_99_hz` | 4004.883 (3770.508) | 4365.234 (3046.875) | 0.200 | 0.9047 | 559.115 | `calibrated` |
| `papr_db` | 5.870 (2.178) | 5.542 (2.181) | 0.133 | 0.9900 | 0.419 | `calibrated` |
| `env_cv` | 0.348 (0.247) | 0.316 (0.221) | 0.178 | 0.9450 | 0.031 | `calibrated` |
| `cspr_db` | 13.270 (7.410) | 11.418 (5.562) | 0.244 | 0.3296 | 2.731 | `calibrated` |
| `usb_lsb_asym_db` | 0.010 (0.666) | -0.019 (1.677) | 0.267 | 0.0901 | 1.043 | `calibrated` |
| `hi_lo_pk_asym` | 0.016 (0.965) | -0.318 (1.402) | 0.289 | 0.0468 | 0.188 | `calibrated` |
| `abs_c40` | 0.626 (0.961) | 0.645 (0.853) | 0.111 | 0.9842 | 0.091 | `calibrated` |
| `abs_c42` | 0.916 (0.744) | 0.900 (0.732) | 0.156 | 0.9386 | 0.100 | `calibrated` |

## Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `USB` (`panoradio_hf_subset.npz` @ 6 kHz)

Reference segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 2018.555 (2115.234) | 1749.023 (1168.945) | 0.200 | 0.5539 | 330.143 | `calibrated` |
| `obw_99_hz` | 5326.172 (3360.352) | 5018.555 (2332.031) | 0.178 | 0.8338 | 245.638 | `calibrated` |
| `papr_db` | 10.604 (2.586) | 9.609 (2.409) | 0.267 | 0.1502 | 1.092 | `calibrated` |
| `env_cv` | 0.620 (0.263) | 0.662 (0.161) | 0.178 | 0.5206 | 0.035 | `calibrated` |
| `cspr_db` | -12.332 (5.919) | -11.322 (8.572) | 0.289 | 0.0468 | 2.418 | `calibrated` |
| `usb_lsb_asym_db` | -10.250 (7.130) | -12.631 (8.338) | 0.200 | 0.4116 | 1.892 | `calibrated` |
| `hi_lo_pk_asym` | -0.407 (0.274) | -0.300 (0.505) | 0.222 | 0.4515 | 0.109 | `calibrated` |
| `abs_c40` | 0.094 (0.147) | 0.064 (0.130) | 0.222 | 0.2348 | 0.039 | `calibrated` |
| `abs_c42` | 0.602 (1.607) | 0.621 (1.000) | 0.133 | 0.9403 | 0.417 | `calibrated` |

## Synthetic Watterson HF Benchmark (NOT OTA): Panoradio `LSB` (`panoradio_hf_subset.npz` @ 6 kHz)

Reference segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | p_eff | W1 Dist | Status |
|---|---:|---:|---:|---:|---:|---|
| `obw_90_hz` | 1939.453 (1456.055) | 1666.992 (984.375) | 0.156 | 0.9896 | 290.365 | `calibrated` |
| `obw_99_hz` | 5047.852 (3014.648) | 4690.430 (3002.930) | 0.111 | 0.9948 | 213.737 | `calibrated` |
| `papr_db` | 10.483 (2.870) | 9.926 (2.228) | 0.178 | 0.6895 | 0.842 | `calibrated` |
| `env_cv` | 0.670 (0.275) | 0.658 (0.222) | 0.178 | 0.6587 | 0.040 | `calibrated` |
| `cspr_db` | -15.091 (6.942) | -11.168 (8.786) | 0.289 | 0.1083 | 3.780 | `calibrated` |
| `usb_lsb_asym_db` | 10.960 (4.178) | 12.700 (8.136) | 0.222 | 0.4197 | 2.270 | `calibrated` |
| `hi_lo_pk_asym` | 0.386 (0.415) | 0.474 (0.375) | 0.133 | 0.8186 | 0.043 | `calibrated` |
| `abs_c40` | 0.095 (0.133) | 0.112 (0.155) | 0.178 | 0.4756 | 0.062 | `calibrated` |
| `abs_c42` | 0.741 (1.766) | 0.665 (1.375) | 0.133 | 0.9636 | 0.552 | `calibrated` |

## RF Limiter & Wideband LNA OOB-Burst Physics Gate

| Physics Check | Measured Value | Gate | Status |
|---|---:|---|---|
| `oob_cross_compression_err_db` | 0.0043 | `< 0.25 dB` | `calibrated` |
| `imd3_slope_3to1` | 2.9166 | `3.0 ± 0.15` | `calibrated` |
| `pin_spike_and_recovery` | 3.638 | `spike>1.25 & rec<0.75` | `calibrated` |
| `circular_vs_rect_separation` | 129626.1 | `> 5.0x` | `calibrated` |

## Calibration & Polarity Verification

- **Panoradio `conj(iq)` check:** raw USB `-10.250 dB` -> conjugated `10.250 dB` (raw LSB `10.960 dB`, swap verified=`True`).
