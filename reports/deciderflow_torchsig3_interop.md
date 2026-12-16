# DeciderFlow v4 x TorchSIG 3.0.0.dev0 Interoperability Report

- **Generated (UTC):** `2026-12-16T02:17:26.439398+00:00`
- **Engine Bundle (read-only):** `/Users/matthardy/deciderflow/results/production_rf_pipeline/v4_clean_p1_best`
- **Audio Episode:** `community_garden` (`backend=macos_say`)

| Case | fs (Hz) | Obs / Tracks | Top Predicted Labels | Mean Conf | OOD Frac | Engine Wall (ms) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `am_dsb_speech_64k` | 64,000 | 9 / 9 | tone:6, am-dsb:2, fm:1 | 0.606 | 0.00 | 93.3 |
| `am_usb_speech_64k` | 64,000 | 19 / 19 | tone:15, chirp_radar:3, am-usb:1 | 0.582 | 0.16 | 591.1 |
| `am_lsb_speech_64k` | 64,000 | 19 / 19 | tone:14, chirp_radar:3, am-lsb:1, am-usb:1 | 0.543 | 0.16 | 453.7 |
| `fm_rds_stereo_480k` | 480,000 | 27 / 27 | am-usb:8, chirp_radar:8, 32psk:3, 2fsk:3, am-dsb-sc:2 | 0.305 | 0.52 | 1666.7 |
| `wifi_11g_udp_20m` | 20,000,000 | 20 / 20 | am-dsb-sc:16, 256qam:1, qpsk:1, ofdm-64:1, 32apsk:1 | 0.658 | 0.05 | 1246.8 |
| `gps_l1ca_clean_4p092m` | 4,092,000 | 0 / 0 | none | 0.000 | 0.00 | 69.8 |
| `gps_l1ca_with_blocker` | 4,092,000 | 16 / 16 | am-dsb:16 | 0.976 | 0.00 | 76.8 |
