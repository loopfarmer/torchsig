# DeciderFlow v4 x TorchSIG 3.0.0.dev0 Interoperability Report

- **Generated (UTC):** `2026-12-18T03:58:47.869304+00:00`
- **Engine Bundle (read-only):** `v5_clean_wave1_cand`
- **Audio Episode:** `community_garden` (`backend=macos_say`)

| Case | fs (Hz) | Obs / Tracks | Top Predicted Labels | Mean Conf | OOD Frac | Engine Wall (ms) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `am_dsb_speech_64k` | 64,000 | 1 / 1 | am-dsb:1 | 0.999 | 0.00 | 74.4 |
| `am_usb_speech_64k` | 64,000 | 1 / 1 | am-usb:1 | 0.841 | 0.00 | 376.1 |
| `am_lsb_speech_64k` | 64,000 | 1 / 1 | am-lsb:1 | 0.867 | 0.00 | 382.8 |
| `fm_rds_stereo_480k` | 480,000 | 1 / 1 | fm:1 | 1.000 | 0.00 | 97.4 |
| `wifi_11g_udp_20m` | 20,000,000 | 3 / 3 | ofdm-64:3 | 0.996 | 0.00 | 600.0 |
| `gps_l1ca_clean_4p092m` | 4,092,000 | 1 / 1 | gps-l1ca:1 | 0.990 | 0.00 | 54.6 |
| `gps_l1ca_blocker_-80dbm` | 4,092,000 | 2 / 2 | tone:1, gps-l1ca:1 | 0.980 | 0.00 | 42.0 |
| `gps_l1ca_blocker_-70dbm` | 4,092,000 | 2 / 2 | tone:1, gps-l1ca:1 | 0.980 | 0.00 | 43.5 |
| `gps_l1ca_blocker_-60dbm` | 4,092,000 | 2 / 2 | tone:1, gps-l1ca:1 | 0.980 | 0.00 | 44.2 |
| `gps_l1ca_blocker_-50dbm` | 4,092,000 | 2 / 2 | tone:1, gps-l1ca:1 | 0.837 | 0.00 | 44.8 |
| `gps_l1ca_blocker_-40dbm` | 4,092,000 | 1 / 1 | tone:1 | 0.970 | 0.00 | 62.4 |
| `gps_l1ca_blocker_-30dbm` | 4,092,000 | 1 / 1 | tone:1 | 0.970 | 0.00 | 104.1 |
| `gps_l1ca_blocker_-25dbm` | 4,092,000 | 1 / 1 | tone:1 | 0.970 | 0.00 | 100.7 |
| `gps_l1ca_blocker_-20dbm` | 4,092,000 | 1 / 1 | tone:1 | 0.970 | 0.00 | 98.3 |
| `gps_l1ca_with_blocker` | 4,092,000 | 1 / 1 | tone:1 | 0.970 | 0.00 | 221.5 |
