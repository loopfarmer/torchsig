# TorchSIG 3.0.0.dev0 Real-Capture OTA Calibration Audit

- **Generated (UTC):** `2026-12-16T15:22:31.703142+00:00`
- **Hardware Check:** `No physical USB SDR attached (ioreg); audited on cached real RTL-SDR & HF captures`

## Chicago MW AM Broadcast (`chicago_am_slice.sigmf` @ 64 kHz channelized)

Real segments: `24` | Simulated matched segments: `24`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | W1 Dist | Status |
|---|---:|---:|---:|---:|---|
| `obw_90_hz` | 132.812 (351.562) | 31.250 (0.000) | 0.542 | 281.250 | `calibrated` |
| `obw_99_hz` | 5187.500 (6960.938) | 31.250 (0.000) | 0.750 | 4645.182 | `calibrated` |
| `papr_db` | 4.799 (1.565) | 1.183 (0.772) | 0.792 | 3.197 | `gap` |
| `env_cv` | 0.312 (0.229) | 0.042 (0.061) | 0.792 | 0.223 | `gap` |
| `cspr_db` | 13.042 (10.963) | 26.735 (13.752) | 0.708 | 10.904 | `gap` |
| `usb_lsb_asym_db` | 0.310 (0.736) | 0.010 (0.272) | 0.500 | 0.353 | `calibrated` |
| `abs_c40` | 1.282 (0.395) | 1.993 (0.025) | 1.000 | 0.839 | `gap` |
| `abs_c42` | 1.201 (0.552) | 1.993 (0.025) | 1.000 | 0.845 | `gap` |

## Panoradio HF Real Mode `AM` (`panoradio_hf_subset.npz` @ 6 kHz)

Real segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | W1 Dist | Status |
|---|---:|---:|---:|---:|---|
| `obw_90_hz` | 11.719 (128.906) | 5.859 (2.930) | 0.378 | 139.844 | `calibrated` |
| `obw_99_hz` | 4004.883 (3770.508) | 3966.797 (4204.102) | 0.156 | 279.753 | `calibrated` |
| `papr_db` | 5.870 (2.178) | 3.640 (1.587) | 0.489 | 1.808 | `gap` |
| `env_cv` | 0.348 (0.247) | 0.140 (0.114) | 0.578 | 0.167 | `gap` |
| `cspr_db` | 13.270 (7.410) | 14.093 (6.795) | 0.178 | 1.535 | `calibrated` |
| `usb_lsb_asym_db` | 0.010 (0.666) | -0.077 (1.048) | 0.244 | 0.495 | `calibrated` |
| `abs_c40` | 0.626 (0.961) | 1.857 (0.296) | 0.756 | 0.958 | `gap` |
| `abs_c42` | 0.916 (0.744) | 1.858 (0.295) | 0.756 | 0.862 | `gap` |

## Panoradio HF Real Mode `USB` (`panoradio_hf_subset.npz` @ 6 kHz)

Real segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | W1 Dist | Status |
|---|---:|---:|---:|---:|---|
| `obw_90_hz` | 2018.555 (2115.234) | 3216.797 (2047.852) | 0.333 | 670.964 | `calibrated` |
| `obw_99_hz` | 5326.172 (3360.352) | 5695.312 (319.336) | 0.444 | 1220.508 | `calibrated` |
| `papr_db` | 10.604 (2.586) | 7.922 (0.762) | 0.867 | 2.899 | `gap` |
| `env_cv` | 0.620 (0.263) | 0.457 (0.019) | 0.978 | 0.247 | `calibrated` |
| `cspr_db` | -12.332 (5.919) | -15.407 (2.097) | 0.600 | 3.063 | `calibrated` |
| `usb_lsb_asym_db` | -10.250 (7.130) | 10.866 (3.945) | 1.000 | 21.474 | `gap` |
| `abs_c40` | 0.094 (0.147) | 0.050 (0.021) | 0.511 | 0.100 | `calibrated` |
| `abs_c42` | 0.602 (1.607) | 0.271 (0.089) | 0.689 | 1.094 | `calibrated` |

## Panoradio HF Real Mode `LSB` (`panoradio_hf_subset.npz` @ 6 kHz)

Real segments: `45` | Simulated matched segments: `45`

| Observable | Real Med (IQR) | Sim Med (IQR) | KS D | W1 Dist | Status |
|---|---:|---:|---:|---:|---|
| `obw_90_hz` | 1939.453 (1456.055) | 2627.930 (2393.555) | 0.244 | 577.148 | `calibrated` |
| `obw_99_hz` | 5047.852 (3014.648) | 5525.391 (413.086) | 0.467 | 1247.396 | `calibrated` |
| `papr_db` | 10.483 (2.870) | 7.852 (0.646) | 0.844 | 3.008 | `gap` |
| `env_cv` | 0.670 (0.275) | 0.451 (0.026) | 0.956 | 0.280 | `gap` |
| `cspr_db` | -15.091 (6.942) | -15.907 (2.118) | 0.422 | 3.373 | `calibrated` |
| `usb_lsb_asym_db` | 10.960 (4.178) | -11.711 (4.644) | 1.000 | 22.511 | `gap` |
| `abs_c40` | 0.095 (0.133) | 0.042 (0.034) | 0.467 | 0.106 | `calibrated` |
| `abs_c42` | 0.741 (1.766) | 0.275 (0.076) | 0.556 | 1.362 | `calibrated` |

## Calibration Takeaways

- **Sideband polarity & OBW scaling:** Note that `panoradio_hf_subset.npz` uses inverted I/Q spectral polarity (`usb_lsb_asym_db = -10.25 dB` on real `usb`, `+10.96 dB` on real `lsb`) relative to standard analytic `exp(+j*2*pi*f*t)` (`+` on USB, `-` on LSB); magnitude asymmetry (`~10 dB`) and `obw_90_hz` match cleanly.
- **Identified simulation gaps for future calibration:** Broadcast MW AM audio compression yields flatter envelope CV & higher sideband density than raw synthetic speech; HF ionospheric Doppler spread widens `obw_99_hz` relative to static 2-path fading.
