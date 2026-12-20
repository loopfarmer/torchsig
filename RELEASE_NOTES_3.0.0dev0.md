# TorchSIG 3.0.0.dev0 — Upgraded Fork Release Notes

- **Baseline Reference:** `54c8f1a` (TorchSIG 3.0 dev pre-PR snapshot)
- **Head Branch:** `main` (local release packaging, December 2026)

## Highlights

### 1. Six Core Foundation PRs
1. **GPU-Batched Impairments & Lean Extras** — on-device augmentation masks and opt-in dependencies.
2. **Modulated FHSS Builder** — occupancy-validated symbol-modulated frequency hopping bursts.
3. **Open-Set Splits & Real Audio AM/FM** — versioned class vocabularies and audio-modulated analog signals.
4. **Persistent Transmitter RF-DNA (`tx_stateful`)** — repeatable per-TX PA, I/Q, phase-noise, and CFO profiles.
5. **PHY Ground Truth & Co-Channel Stems** — isolated per-emitter stems with bit/symbol truth.
6. **SigMF Writer & Real-RF Background** — standards-compliant `.sigmf-data/.sigmf-meta` export and live noise floors.

### 2. Multi-Protocol & External Decoder Verification (9/9 Live Docker Decoders)
Verified inside `torchsig-interop:24.04` against unmodified third-party decoders:
- `redsea` (FM Stereo + 19 kHz pilot + 57 kHz RDS — 49 groups, PI `0x2026`, PS `PHASE7`)
- `gr-ieee802-11 + tshark` (Wi-Fi 802.11a/g/n all 8 MCS rates, exact SHA-256 payload)
- `dump1090-mutability` (ADS-B DO-260B CPR airborne position, ICAO `ABCDEF`, `TORCH77`)
- `pyais` (Marine AIS GMSK HDLC, MMSI `366123456`)
- `rtl_433` (ISM OOK/FSK Nexus-TH weather sensor)
- `gnss-sdr` (GPS L1 C/A PRN 1 acquisition & tracking)
- `gr-lora_sdr` (LoRa CSS CRC-valid payload match)
- `gr-iridium + iridium-parser` (4 IRA bursts, CRC OK)
- `py3gpp` (5G NR SSB PCI `503`, DMRS corr `0.99986`)

### 3. RF Limiter Nonlinearity & Wideband LNA Out-of-Band (OOB) Burst Saturation *(NEW)*
Added `torchsig.receivers.frontend_impairments`:
- `RFLimiterConfig` & `apply_pin_limiter`: circular Rapp AM-AM clamping, varactor AM-PM, finite PIN diode turn-on spike leakage (`spike_leakage_s`), and exponential minority-carrier recovery tail (`recovery_tau_s`).
- `OOBBurstSpec` & `synthesize_oob_envelope`: arbitrary off-channel radar/TDMA/noise bursts (`±50–500 MHz` outside digital IBW) with per-channel dual-antenna coupling asymmetry.
- `apply_wideband_lna_with_oob`: exact analytical small-signal complex cross-compression $G_{\text{ss}}(A) = \frac{1}{2}(F(A)/A + F'(A) + j F(A)\Phi'(A)) e^{j\Phi(A)}$ (matching oversampled wideband mixing to `< 0.15 dB` and `< 1°`), dynamic IMD3 splatter, and full backwards-compatible wiring into `ReceiverChain` and `geo.multisite_scenario`.

### 4. 3D Polarized Raytracing & Multi-Site Geo (`torchsig.geo`)
- **Sionna RT 2.2.1 + Mitsuba 3.9.1 Metal** polarized multipath & Doppler stress waterfalls.
- **Synthetic Geo & Building-Style Modules:** Fully synthetic rural terrains (`basin_ridge`, `rolling_hills`, `canyon_corridor`, `flat_plains`), urban districts (`downtown_core`, `mixed_campus`, `suburban_residential`, `industrial_park`), indoor hallways, and 6 architectural building styles (`concrete`, `wood_frame`, `metal_frame`, `leed_low_e` with IR/RF-reflective glazing, `brick_masonry`, `industrial_steel`).
- **12-Signal Lower-RNSS (`1164–1290 MHz`) + DO-260B ADS-B** ubiquitous calibration anchors.

### 5. Expanded OTA + Front-End Physics Calibration Audit
- **Real-world transfer (Stage 4a):** Panoradio HF 3-way conj F1 **`0.566 → 0.970` (`+40.5 pp`)**; live Chicago MW AM recall **`97.9%`** across 16 stations.
- **Strict calibration gate (`KS D <= 0.30, p_eff >= 0.01`):** Chicago MW AM (`9/9`), Madrid ADS-B (`5/5`), Live-Sky GPS L1 (`3/3`), Panoradio HF AM/USB/LSB (`27/27`), expanded `open_iq_bench_v2` captures (`wifi_rffi_zenodo_20186947`, `gr4_pkt_400m_3p2msps`), plus `frontend_impairments_physics` gate.
