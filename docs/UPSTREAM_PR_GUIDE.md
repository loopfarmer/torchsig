# Upstream PR Guide — TorchSIG 3.0.0.dev0 Fork Extensions

This document maps our fork's modular upgrades cleanly into reviewable upstream PR slices (zero breaking changes to core APIs; all heavy extras opt-in).

| Suggested PR | Scope / Files | Verification Evidence |
| --- | --- | --- |
| **PR A — GPU Impairments & Lean Extras** | `torchsig/transforms/gpu_*.py`, `pyproject.toml` | Legacy BPSK throughput parity (`14.7 MS/s`) |
| **PR B — Modulated FHSS & Open-Set Vocab** | `torchsig/signals/builders/`, `torchsig/datasets/` | Split-locked vocabularies, occupancy checks |
| **PR C — Persistent TX RF-DNA & Co-Channel Stems** | `torchsig/receivers/tx_stateful.py`, `torchsig/signals/phy_truth.py` | Round-robin TX pool & exact isolated stems |
| **PR D — SigMF Writer & Real-RF Background** | `torchsig/utils/file_handlers/sigmf.py` | DeciderFlow `15/15` interop (0.00 OOD FA) |
| **PR E — Real Speech & Multi-Protocol Suite** | `torchsig/protocols/*`, `torchsig/content/*` | **`9/9` Docker decoders**, Stage 4a **`+40.5 pp`** |
| **PR F — RF Limiter & Wideband LNA OOB Saturation** | `torchsig/receivers/frontend_impairments.py`, `chain.py` | `test_limiter_and_oob_lna.py` (**5/5 pass**, `<0.15 dB` vs oversampled) |
| **PR G — Multi-Site Raytraced Geo, Synthetic Buildings & Lower-RNSS** | `torchsig/geo/*`, `sionna_rt.py` | Synthetic rural/urban/6-style buildings (incl. LEED low-E glazing), 12 lower-RNSS, DO-260B ADS-B |

## World Simulation Slices

`torchsig.world` and the waveforms it uses are additive; [world_simulation_plan.md](world_simulation_plan.md) has the architecture and limits.
Send them in this order. `torchsig.receivers`, `torchsig.sessions` and `torchsig.protocols` exist only in this fork, so PRs E and F
above come first.

| Slice | Scope | Needs | Tests |
| --- | --- | --- | --- |
| **F1 - Channel and receiver fixes** | `geo/channels/`, `geo/{array_manifold,multisite_scenario,datasets,gnss_constellation}.py`, `receivers/` | PRs F and G | `tests/geo`, `tests/receivers` |
| **P1 - UWB HRP and Bluetooth** | `protocols/{uwb,bluetooth}/` | PR E | `tests/protocols/test_{uwb,bluetooth}_*` |
| **P2 - Spread spectrum** | `protocols/spread_spectrum/` | PR E | `tests/protocols/test_spread_spectrum_*` |
| **P3 - Digital broadcast** | `protocols/broadcast/` | PR E | `tests/protocols/test_broadcast_*` |
| **P4 - Satellite downlinks and GNSS** | `protocols/{satellite,gnss}/` | PR E | `tests/protocols/test_{satellite,gnss}_*` |
| **P5 - Hardware twins** | `transforms/hardware_twin.py` | PR C | `tests/transforms/test_hardware_twin.py` |
| **W1 - Foundation** | `world/{epoch,frames,clocks,contracts,renderer}.py` | `sessions/clock.py` (seed derivation) | `tests/world/test_foundation.py` |
| **W2 to W4 - Orbits, atmosphere, occlusion** | `world/{orbits,atmosphere,occlusion}/` | W1 | `tests/world/test_{orbits,atmosphere,occlusion}*` |
| **W5 - Scene engine** | `world/{antennas,trajectories,scene,export,sources}.py` | W1, W2, PR F | `tests/world/test_{scene,sources}*` |
| **W6 and W7 - Geolocation, passive radar** | `world/{geolocation,passive_radar}/` | W5 | `tests/world/test_{geolocation,passive_radar}*` |
| **W8 - Scenarios and stress suite** | `world/{scenarios/,catalogs.py,stress.py}`, `examples/world/` | all above | `tests/world/test_{scenario_*,stress}.py` |

## Reproducing All Verification Gates

```bash
# 1. Full unit & integration test suite
.venv/bin/pytest -q

# 2. Expanded real-OTA + front-end physics calibration audit
.venv/bin/python scripts/run_ota_calibration_audit.py

# 3. Live Docker external decoder gate (requires torchsig-interop:24.04)
.venv/bin/python scripts/run_phase7_multi_service_benchmark.py
```
