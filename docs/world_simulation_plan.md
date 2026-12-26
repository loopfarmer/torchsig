# Region-scale RF world simulation: architecture and upstream plan

**Idea.** TorchSig stays an IQ engine. A new additive package, `torchsig.world`, simulates the physical world around it
(orbits, moving platforms, layered atmosphere, occluding bodies, clocks) and hands the IQ engine per-link tracks of delay,
carrier phase and complex gain. One renderer turns waveforms plus tracks into the IQ each receiver would record.

```text
 epoch + trajectories ──► light-time geometry ──► medium & obstruction effects ──► PathTrack (delay, phase, gain, AoA)
 (SGP4, broadcast          (Sagnac, elevation       (troposphere, ducting,                │
  ephemeris, balloons,      mask, arrays)            ionosphere, forward scatter,         ▼
  aircraft, towers)                                  targets, terrain)          retarded-time renderer ◄── WaveformSource
                                                                                          │                (protocols, builders)
 truth: TDOA / FDOA / AOA / RSSI per link ◄───────────────────────────────────────────────┤
                                                                                          ▼
                                                              existing ReceiverChain (LNA, AGC, ADC) ──► SigMF / HDF5
```

## Rules that keep it correct

1. **One owner per effect.** Delay, Doppler and carrier phase exist only as `delay_s` / `phase_delay_s` in a `PathTrack`,
   and only `world.renderer` applies them. Effects return modified tracks; they never touch IQ.
2. **One time axis.** `t_s` is SI seconds since `SimEpoch`. Transmit and receive clocks are separate `ClockModel`s that move
   sample timing and carrier phase together.
3. **Truth comes from the tracks that made the IQ**, never from a second formula.
4. **Every formula has an outside check:** a published test vector, a closed-form limit or an independent numerical method.
5. **Nothing is silently approximated.** Out-of-range requests raise. Simplified models say so in the docstring.

## Rules that keep it upstreamable

1. Additive only. No upstream module imports `torchsig.world`; removing the directory leaves upstream unchanged.
2. No new required dependency: NumPy, SciPy and Numba only. Sionna RT remains an optional path provider.
3. No downloaded data, real site coordinates or private project names. Ephemerides and transmitter catalogues are loaded
   from user-supplied files (TLE/OMM, RINEX navigation, SP3, SQLite/CSV); built-in constellations are nominal and synthetic.
4. New waveforms live under `torchsig.protocols` as plain modulator/decoder pairs that do not know `world` exists, so each
   can be reviewed and merged alone.
5. Bug fixes to existing files are separate from features.

## Work packages

| # | Package | Files | Upstream slice |
|---|---|---|---|
| 0 | Foundation: epoch, frames, clocks, contracts, renderer | `world/{epoch,frames,clocks,contracts,renderer}.py` | W1 |
| 1 | Orbits and ephemerides | `world/orbits/` | W2 |
| 2 | Atmosphere: refraction, ducting, ionosphere, gases, rain | `world/atmosphere/` | W3 |
| 3 | Occlusion, forward scatter, moving targets | `world/occlusion/` | W4 |
| 4 | Scene engine: antennas, trajectories, links, truth, export, sources | `world/{antennas,trajectories,scene,export,sources}.py` | W5 |
| 5 | Geolocation: measurements from IQ, solvers, error bounds | `world/geolocation/` | W6 |
| 6 | UWB HRP ranging with Bluetooth LE hand-off | `protocols/uwb/`, `protocols/bluetooth/` | P1 |
| 7 | FHSS and DSSS | `protocols/spread_spectrum/` | P2 |
| 8 | Digital broadcast for passive radar | `protocols/broadcast/` additions | P3 |
| 9 | Satellite downlinks | `protocols/satellite/`, `protocols/gnss/` additions | P4 |
| 10 | Transmitter hardware fingerprints | `transforms/hardware_twin.py` | P5 |
| 11 | Channel and receiver defect fixes in existing modules | `geo/channels/`, `receivers/` | F1 |
| 12 | Passive radar across broadcast bands | `world/passive_radar/` | W7 |
| 13 | Scenarios: balloon mesh, indoor beacons, passive radar site, regional spectrum, station catalogues, stress suite | `world/{scenarios/,catalogs.py,stress.py}` | W8 |

Order for upstream: F1 first (bug fixes stand alone), then P1–P5 in any order, then W1 followed by W2–W8.

## Quick start

```python
import numpy as np
from datetime import datetime, timezone
from torchsig.world.contracts import ArrayWaveform
from torchsig.world.epoch import SimEpoch
from torchsig.world.scene import Channel, GroundReflection, Receiver, Transmitter, WorldScene
from torchsig.world.trajectories import WaypointTrajectory, static_lla

rng = np.random.default_rng(0)
iq = (rng.normal(size=20_000) + 1j * rng.normal(size=20_000)) / np.sqrt(2)
epoch = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
aircraft = WaypointTrajectory.at_speed([(35.1, -100.1, 3000.0), (35.1, -99.8, 3000.0)], 120.0)
scene = WorldScene(
    epoch,
    [Transmitter("tx", aircraft, ArrayWaveform(iq.astype(np.complex64), 1e6, period=iq.size), 450e6, power_w=5.0)],
    [Receiver(f"rx{i}", static_lla(35.0 + 0.05 * i, -100.0, 310.0), (Channel(450e6, 2e6),)) for i in range(3)],
    duration_s=0.1,
    ground=GroundReflection(),
    surface_height_m=300.0,
)
print(scene.link_budget_table())
capture = scene.capture("rx0")  # antenna-port IQ in sqrt(W), with thermal noise
truth = scene.truth(np.array([0.05]))
print(truth.pairs["tx", "rx0", "rx1"].tdoa_s, truth.pairs["tx", "rx0", "rx1"].fdoa_hz)
```

`python examples/world/showcase.py --out figures` draws six results from rendered IQ and link budgets.

## Hard cases

`torchsig.world.stress` builds each difficulty next to a benign twin, so a change in performance has one cause. The values are
those of the simple built-in reference receivers with default options and seed 0; `tests/world/test_stress.py` holds them in place.

| Case | What breaks | Metric | Control | Stressed |
|---|---|---|---|---|
| `pulsed_l5` | DME/TACAN pulses in the L5 band at 20 km | acquisition peak over mean, dB | 22.8 | 9.6 |
| `swept_l1_interference` | swept carrier beside GPS L1 C/A | acquisition peak over mean, dB | 21.9 | 5.2 |
| `aircraft_shadow` | airliner crosses the line of sight to a satellite | deepest 20 ms fade, dB | 0.4 | 19.3 |
| `equatorial_scintillation` | S4 = 0.9 ionosphere | deepest 20 ms fade, dB | 0.4 | 9.0 |
| `low_orbit_chirp` | Doppler rate over 50 ms at 11 GHz | integration loss, dB | 0.0 | 6.7 |
| `ducted_cochannel` | station 250 km away arrives through a duct | wanted over co-channel, dB | 49.7 | -1.0 |
| `strong_neighbours` | third-order product of two strong carriers | signal to distortion plus noise, dB | 27.2 | -30.6 |
| `near_far` | code-division user 31 dB below another | bit error rate | 0 | 0.47 |
| `hop_follower` | follower interferer, 4 ms reaction, 10 ms dwell | bit error rate | 0 | 0.29 |
| `message_garble` | overlapping 1090 MHz messages | decoded out of two | 2 | 0 |
| `collinear_receivers` | time-difference receivers in a line | positions not excluded, m | 17 | 12,000 |
| `blocked_beacon` | person in front of one ultra-wideband anchor | largest range error, m | 0.02 | 0.13 |
| `folded_doppler` | passive radar on 20 ms bursts | Doppler error, Hz | 0.1 | 100 |

## Known limits

- **Medium.** Troposcatter follows ITU-R P.617-3, valid from 0.2 to 4 GHz; at FM frequencies it is an extrapolation. A duct acts as
  one complex gain at the carrier, so its delay spread is not in the IQ. There is no terrain database: terrain profiles come
  from the user. Ionospheric dispersion and Faraday rotation are reported but not applied across a wide band.
- **Obstruction.** Diffraction is scalar (Kirchhoff); bodies much smaller than a wavelength are flagged, not modelled.
  Targets have a few scattering centres with nominal radar cross-sections, not measured ones.
- **Scene.** Visibility windows that fall wholly between two knots (at most 0.5 s apart) are missed. Leakage from a transmitter into a receiver
  on the same platform is left out and listed in `skipped` as `co_located`. A waveform that begins at index 0 reaches a distant
  receiver one light time later; start scenes with geostationary satellites at 0.3 s.
- **Waveforms.** Some services carry the right physical layer but simplified content: ATSC 3.0 and DRM payloads are uncoded,
  Starlink frames have real synchronisation and random data, and the mesh and ranging-session messages are defined here. DRM A-D
  reference phases and the ISDB-T, DVB-T and ATSC 3.0 pilot tables have only one outside source each.
- **Ray tracing over terrain.** Specular reflections switch on and off abruptly at facet edges (steps up to about 7 dB), and
  diffraction uses at most two absorbing edges. The default 30 dB cross-polar isolation is an engineering choice. The Sionna
  adapter is tested for its arguments only.
- **Satellite downlinks.** No off-air recording was decoded: agreement rests on published tables, sync words and the source of open
  receivers. HRPT's channel-3 flag for NOAA-18/-19 follows the KLM guide, which at least one open receiver reads the other way.
  LRPT, HRIT and AHRPT roll-offs are the best available values, not confirmed ones.
- **Older GNSS module.** `geo.gnss_constellation` now sends the published primary and secondary codes on L5, L2C, E5a, E5b, B2a, B2I and
  GLONASS G2 (`PUBLISHED_CODE_SIGNALS`). L5S, B2b, B3I, G3, GLONASS L2 CDMA, E6 and L6 still use stand-in codes: they put the right
  power in the right band, but no receiver can track them. Its satellites have correct orbital motion but invented positions, and the
  navigation data is random. Use `protocols.gnss` with `world` orbits for real constellations.
- **Passive radar.** `PassiveRadarSite.process` filters out adjacent channels (80 dB, except on 5G bursts, where the receiver band
  is already the narrower one) and `detect_echoes` models and subtracts up to 16 strong echoes, so that their pilot and sidelobe
  ghosts are not reported. A DRM+ neighbour 100 kHz away overlaps in band and can still mask targets. Two targets within about one
  resolution cell are not separated reliably; two equal ones can appear as three. A target 10 dB weaker within the Doppler sweep of
  a turning one is not reported. Turns that sweep more than 16 Doppler cells per record can give several echoes. Echoes below about
  8 Hz Doppler, or below two cycles per record, are not reported. `PassiveRadarSite.locate` needs four stations, or three and a
  fourth in whose clutter notch the target must be hidden. The latter has little redundancy: it is withheld when other echoes of its
  stations stay unexplained, and can be wrong after a missed echo. A target hidden from two of four stations gets no position. Four
  echoes with a burst station among them are mixed up in about 2 % of the fixes among three targets, and targets up to about 1 km
  apart can be mixed up as well. An airliner is longer than the resolution cell of a TV station and can be reported there as two or
  three echoes; `locate` still gives one fix. The covariance of that fix does not contain the Doppler errors of 0.3 to 0.4 Hz that
  its length causes, so it is too small. Targets more than 100 m below the site's ground get a wrong position above it. Four-element
  arrays can give wrong bearings near the illuminator once the direct path has been removed. The height of low targets is poorly
  known; the covariance shows this, but 3 of 101 simulated fixes still lay far outside it. With fewer than three Dopplers the
  velocity is an order of magnitude only. The range-Doppler map does not compensate range walk on burst stations (about 11 dB at 400
  m/s path rate over 0.2 s).
- **Renderer.** The pass band follows Doppler in steps of 1/64 of the rate, once per 65,536-sample chunk, so levels within about 1 %
  of the band edge are approximate.
- **Hardware twins.** Device classes use published typical values, not measurements of real units.
- **Not covered.** Recorded signals have not been compared with the simulated ones. Absolute realism of levels, clutter
  and fading in a given place needs that comparison.
