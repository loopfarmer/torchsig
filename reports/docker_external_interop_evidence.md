# Docker External Decoder Interoperability Evidence

- **Generated (UTC):** `2026-12-16T03:17:01.264480+00:00`
- **Docker Engine:** `29.8.0 (aarch64)`
- **Image:** `torchsig-interop:24.04` (`sha256:c55bb19e192659cd73c5e583827dcd38875b6a8cda8b201f5d13bdee1dcf5e29`)
- **Installed Tool Versions:** `redsea 1.4.0-SNAPSHOT by OH2EIQ`, GNU Radio `3.10.9.2`, `TShark (Wireshark) 4.2.2 (Git v4.2.2 packaged as 4.2.2-1.1build3).`
- **Pinned Upstream Commits:** `redsea=b16943e17f6b`, `gr-foo=4c2a471b0453`, `gr-ieee802-11=ad0598e4a874`

| Protocol Profile | External Decoder | Highest Verified Layer | Passed | Key Decoded Metrics |
| --- | --- | --- | --- | --- |
| `fm.broadcast.stereo.rds` | `redsea` | `stereo_mpx_rds_text` | `True` | groups=`49`, PI=`0x2026`, PS=`'TESTFM  '`, RT=`TORCHSIG SESSION 100 PCT` |
| `wifi.80211a.ofdm.udp` | `gr-ieee802-11 + tshark` | `application_file_sha256` | `True` | MCS=`[6, 9, 12, 18, 24, 36, 48, 54]`, Beacon SSID=`TORCHSIG_DOCKER`, ACKs=`3`, SHA-256 exact=`True` |
