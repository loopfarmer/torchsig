# DeciderFlow v4 x TorchSIG 3.0.0.dev0 Interoperability Report

- **Generated (UTC):** `2026-12-16T15:27:25.774338+00:00`
- **Engine Bundle (read-only):** `/Users/matthardy/deciderflow/results/production_rf_pipeline/v4_clean_ts3_multiservice_cand`
- **Audio Episode:** `community_garden` (`backend=macos_say`)

| Case | fs (Hz) | Obs / Tracks | Top Predicted Labels | Mean Conf | OOD Frac | Engine Wall (ms) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `am_dsb_speech_64k` | 64,000 | 1 / 1 | am-dsb:1 | 0.718 | 0.00 | 24.4 |
| `am_usb_speech_64k` | 64,000 | 1 / 1 | am-usb:1 | 0.883 | 0.00 | 12.8 |
| `am_lsb_speech_64k` | 64,000 | 1 / 1 | am-lsb:1 | 0.883 | 0.00 | 12.8 |
| `fm_rds_stereo_480k` | 480,000 | 1 / 1 | fm:1 | 0.544 | 0.00 | 15.4 |
| `wifi_11g_udp_20m` | 20,000,000 | 7 / 7 | ofdm-64:7 | 0.516 | 1.00 | 983.2 |
| `gps_l1ca_clean_4p092m` | 4,092,000 | 1 / 1 | gps-l1ca:1 | 0.990 | 0.00 | 123.5 |
| `gps_l1ca_with_blocker` | 4,092,000 | 16 / 16 | am-dsb:16 | 0.986 | 0.00 | 145.4 |
