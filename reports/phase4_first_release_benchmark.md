# Phase 4 First-Release Geometry & Content Replay Benchmark (PR 11)

- **Generated (UTC):** `2026-12-16T14:58:42.163049+00:00`
- **Episode:** `community_garden` (`digest=081d03f85ae56890...`, audio backend=`macos_say`)
- **Propagation Backend:** `sionna_rt_2.2.1` | Cache hit rate: `100.0%`
- **Cost Controls:** seek latency `8.669 ms`, `1632371 B / 0.5s session`, peak traced Python `38.75 MB`

## FM + RDS Two-Receiver Recovery (Real Speech Episode)

| Regime | Control | rx0 Power / DS | rx1 Power / DS | Δτ (ns) | rx0 RDS PS/Pilot | rx1 RDS PS/Pilot | RF s / Wall s |
| --- | --- | --- | --- | ---: | --- | --- | ---: |
| `free_space` | `physical` | -9.4 dBm / 0.0 ns | -17.4 dBm / 0.0 ns | 90.20 | OK / OK | OK / OK | 3.64 |
| `free_space` | `snr_matched` | -90.2 dBm / 0.0 ns | -90.2 dBm / 0.0 ns | 90.20 | OK / OK | OK / OK | 4.23 |
| `statistical_fading` | `physical` | -8.4 dBm / 8.8 ns | -15.3 dBm / 13.4 ns | 106.30 | OK / OK | OK / OK | 2.56 |
| `statistical_fading` | `snr_matched` | -90.2 dBm / 8.8 ns | -90.2 dBm / 13.4 ns | 106.30 | OK / OK | OK / OK | 2.66 |
| `terrain_ridge` | `physical` | -7.5 dBm / 1.4 ns | -39.4 dBm / 1.6 ns | 273.46 | OK / OK | OK / OK | 2.59 |
| `terrain_ridge` | `snr_matched` | -90.2 dBm / 1.4 ns | -90.2 dBm / 1.6 ns | 273.46 | OK / OK | OK / OK | 2.58 |
| `terrain_plus_structures` | `physical` | -8.4 dBm / 7.0 ns | -15.3 dBm / 3.8 ns | 106.30 | OK / OK | OK / OK | 0.50 |
| `terrain_plus_structures` | `snr_matched` | -90.2 dBm / 7.0 ns | -90.2 dBm / 3.8 ns | 106.30 | OK / OK | OK / OK | 0.50 |
| `indoor_and_randomized` | `physical` | -8.3 dBm / 8.2 ns | -16.0 dBm / 2.6 ns | 106.46 | OK / OK | OK / OK | 2.22 |
| `indoor_and_randomized` | `snr_matched` | -90.2 dBm / 8.2 ns | -90.2 dBm / 2.6 ns | 106.46 | OK / OK | OK / OK | 2.21 |

## IEEE 802.11g Wi-Fi Two-Receiver Recovery (Attachment SHA-256)

| Regime | Control | rx0 Power / DS | rx1 Power / DS | Δτ (ns) | rx0 PER / SHA | rx1 PER / SHA | RF s / Wall s |
| --- | --- | --- | --- | ---: | --- | --- | ---: |
| `free_space` | `physical` | -45.3 dBm / 0.0 ns | -53.3 dBm / 0.0 ns | 90.20 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `free_space` | `snr_matched` | -74.0 dBm / 0.0 ns | -74.0 dBm / 0.0 ns | 90.20 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `statistical_fading` | `physical` | -45.1 dBm / 11.9 ns | -51.7 dBm / 8.6 ns | 106.30 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `statistical_fading` | `snr_matched` | -74.0 dBm / 11.9 ns | -74.0 dBm / 8.6 ns | 106.30 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `terrain_ridge` | `physical` | -43.7 dBm / 0.7 ns | -89.6 dBm / 1.6 ns | 273.46 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `terrain_ridge` | `snr_matched` | -74.0 dBm / 0.7 ns | -74.0 dBm / 1.6 ns | 273.46 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `terrain_plus_structures` | `physical` | -45.1 dBm / 2.9 ns | -51.7 dBm / 2.4 ns | 106.30 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `terrain_plus_structures` | `snr_matched` | -74.0 dBm / 2.9 ns | -74.0 dBm / 2.4 ns | 106.30 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `indoor_and_randomized` | `physical` | -34.0 dBm / 4.4 ns | -38.1 dBm / 4.6 ns | 7.80 | 0.000 / PASS | 0.000 / PASS | 0.00 |
| `indoor_and_randomized` | `snr_matched` | -74.0 dBm / 4.4 ns | -74.0 dBm / 4.6 ns | 7.80 | 0.000 / PASS | 0.000 / PASS | 0.00 |
