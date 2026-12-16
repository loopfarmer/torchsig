# TorchSIG Phase 7 Multi-Service & Real Open-IQ Benchmark Report

- Generated UTC: `2026-12-16T20:14:42.298294+00:00`
- Real Open-IQ CorpusManifest audit: `True` (4 assets across {'train': 1, 'validation': 1, 'test': 2})

## External Containerized Decoders (`torchsig-interop:24.04`)

| Service Decoder | Passed | Wall (s) | Key Verified Summary |
|---|---|---|---|
| `redsea` | `True` | 1.59 | `{"groups": 49, "pi": "0x2026", "ps": "PHASE7  ", "rt": "TORCHSIG PHASE7 VERIFIED"}` |
| `gr-ieee802-11+tshark` | `True` | 2.64 | `{"frames": 4, "recovered_bytes": 48, "sha_match": true, "ssids": ["PHASE7_WIFI"]}` |
| `dump1090-mutability` | `True` | 0.57 | `{"callsign": "TORCH77", "icao24": "ABCDEF"}` |
| `pyais` | `True` | 0.47 | `{"count": 3, "mmsi": 366123456, "speed": 14.2}` |
| `rtl_433` | `True` | 0.42 | `{"battery_ok": 1, "channel": 2, "humidity": 57, "id": 115, "model": "Nexus-TH", "temperature_C": 23.` |
| `gnss-sdr` | `True` | 58.81 | `{"prn": 1, "tracking_started": true}` |
| `gr-lora_sdr` | `True` | 0.67 | `{"crc_valid": true, "payload_matched": true}` |
| `gr-iridium+iridium-parser` | `True` | 55.65 | `{"ira_bursts": 4, "ira_ok": true}` |
| `py3gpp` | `True` | 1.12 | `{"dmrs_corr": 0.9998589950362612, "n_id_1": 167, "n_id_2": 2, "pci": 503}` |

## Pure-Python Verified Protocol & Channel Engines

| Service / Engine | Passed | Wall (s) |
|---|---|---|
| `iot.lora.css` | `True` | 0.015 |
| `satellite.iridium.ring_alert` | `True` | 0.002 |
| `cellular.nr.ssb` | `True` | 0.258 |
| `orbital_ntn` | `True` | 0.000 |
