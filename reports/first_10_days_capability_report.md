# TorchSig First-10-Days Capability & Qualification Report

- **Date (UTC):** 2026-12-15T03:35:49.812057+00:00
- **TorchSig Version:** `3.0.0.dev0`
- **Corpus Audit:** `torchsig_phase0_frozen_real_iq_v1` — 4 frozen blind assets, 0 split-leakage violations

## 1. Throughput & Cost Benchmarks

| Benchmark | Sample Rate | IQ s / Wall s | Speed (Samples/s) | Peak Python RAM (MB) | Key Interop / Seek Metric |
|---|---:|---:|---:|---:|---|
| Legacy `bpsk` | 10.0 MS/s | 1.471 | 14,710,533 | 24.77 | Legacy reference baseline |
| Legacy `fm` | 10.0 MS/s | 1.108 | 11,080,048 | 21.67 | Legacy reference baseline |
| Legacy `80211a` | 10.0 MS/s | 0.356 | 3,563,354 | 19.67 | Legacy reference baseline |
| Session `FMRDSStereoEmitter` | 480 kS/s | 12.359 | 5,932,324 | 154.58 | Seek 48k: 19.1 ms; PS=`TESTFM  `; RT=`TORCHSIG SESSION` |
| Pure-Python IEEE 802.11a Clause 17 | 20.0 MS/s | 0.0237 | 474,556 | 44.11 | SHA-256 recovery: `True` |

## 2. Sionna RT Reference Benchmark (`pcl/.venv-sim`, LLVM CPU)

- **Available:** `True`
- **Cold plane solve (incl. startup self-check):** `1.3914 s`
- **Immutable disk-cached solve:** `0.726 ms`
- **Pinned versions:** `{'sionna-rt': '2.2.1', 'mitsuba': '3.9.1', 'drjit': '1.5.0', 'trimesh': '5.2.5'}`

## 3. External Host & Container Decoder Readiness

- **Docker daemon running:** `False` (`interop_image_present=False`; `docker/interop.Dockerfile` ready)
- **Host tools present:** `['docker', 'lms']`
- **Host tools missing locally (handled via pure-Python ref decoders + Docker recipe):** `gnuradio`, `gr-rds`, `gr-ieee802-11`, `redsea`, `ffmpeg`, `sox`, `ns3`, `piper`

## 4. Locked Phase 1-3 PR Boundaries & Next Estimates

- **PR 01-02 + PR 07a:** Complete in `feat/first-10-days-sessions-foundation` baseline (`3.0.0.dev0`, corpus manifest, split-leakage auditor, dynamics-preserving stereo audio + byte sources).
- **PR 03-04 (Sessions + Storage):** Core engine, rational clock, `EffectLedger`, exact polyphase resampler, and `SigMFStreamWriter` verified (`<= 1e-5` parity). Next: add `SessionWindowDataset` + `StructuredHDF5` + SQLite/Parquet sidecar materializer (1-2 weeks).
- **PR 05-06 (Receivers + Geo + Sionna RT):** Analytical, Sionna RT 2.2+ (`normalize_delays=False`, 3D->5D `synthetic_array` fix), fractional-delay line (sub-20 ps accuracy), causal `ReceiverChain`, and `TorchSigGeoDataset` opt-in conflict gate verified. Next: portable 3-scene DEM/building/indoor compiler in Phase 4.
- **PR 08-09 (FM/RDS + Wi-Fi):** Broadcast Stereo FM+RDS and full Clause 17 802.11a PHY + UDP ARQ transfer verified end-to-end. Next: add continuous AM/DSB/SSB, 802.11g/p + contention trace adapters, build `docker/interop.Dockerfile` once Docker daemon is started, and run early real-IQ transfer gate against frozen `open_iq_bench` (Panoradio + Chicago AM + WiSig) before Phase 4 geometry.
