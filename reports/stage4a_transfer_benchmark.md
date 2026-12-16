# Stage 4a Early Real-IQ Transfer Gate Benchmark

- **Generated (UTC):** `2026-12-16T02:08:37.838036+00:00`
- **Seeds:** `[101, 202, 303]`
- **Matched Training Budget:** `240 train + 60 val windows/class` (`fs = 6000.0 Hz`, `N = 2048`)

## Primary Blind Transfer Metrics (Mean ± Std over 3 Seeds)

| Arm | Val F1 | Panoradio AM-vs-SSB F1 | Panoradio 3-Way (Raw) F1 | Panoradio 3-Way (Conj-Aligned) F1 | Chicago MW AM Recall | C2ST AUROC (Panoradio) ↓ | C2ST AUROC (Chicago AM) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_legacy_am_modulator` | 0.596 ± 0.005 | 0.870 ± 0.069 | 0.592 ± 0.059 | 0.566 ± 0.019 | 0.979 ± 0.029 | 0.994 | 0.980 |
| `B_am_emitter_noise` | 1.000 ± 0.000 | 0.962 ± 0.013 | 0.322 ± 0.006 | 0.942 ± 0.030 | 0.979 ± 0.029 | 1.000 | 1.000 |
| `C_am_emitter_speech` | 0.989 ± 0.008 | 0.986 ± 0.004 | 0.332 ± 0.005 | 0.970 ± 0.006 | 0.979 ± 0.029 | 0.968 | 0.995 |
| `F0_full_session` | 0.985 ± 0.005 | 0.974 ± 0.019 | 0.336 ± 0.011 | 0.963 ± 0.022 | 0.979 ± 0.029 | 0.960 | 0.973 |

> **Panoradio IQ Sign Convention Note:** Empirical inspection of `panoradio_hf_subset.npz` shows `usb` concentrating 85.3% of energy in negative baseband frequencies and `lsb` 87.0% in positive frequencies (inverted spectral sign vs complex analytic `usb > 0 / lsb < 0`). Synthetic labels were NEVER tuned to Panoradio; both Raw and Conjugate-aligned (`np.conj`) 3-way scores plus sign-invariant AM-vs-SSB Macro-F1 are reported.

## Paired Bootstrap 95% CIs on Sequential Arm Upgrades

| Comparison | Δ AM-vs-SSB F1 [95% CI] | Δ 3-Way Conj F1 [95% CI] |
| --- | ---: | ---: |
| `B_vs_A` | +0.092 [+0.052, +0.137] | +0.376 [+0.321, +0.433] |
| `C_vs_B` | +0.024 [-0.004, +0.057] | +0.028 [-0.010, +0.068] |
| `F0_vs_C` | -0.012 [-0.030, +0.002] | -0.008 [-0.029, +0.012] |
| `F0_vs_A` | +0.104 [+0.054, +0.156] | +0.397 [+0.343, +0.455] |

## Panoradio Per-SNR Breakdown (Conjugate-Aligned 3-Way Macro-F1)

| Arm | 5 dB | 10 dB | 15 dB | 20 dB | 25 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_legacy_am_modulator` | 0.611 | 0.558 | 0.465 | 0.566 | 0.562 |
| `B_am_emitter_noise` | 0.920 | 0.944 | 0.939 | 0.955 | 0.939 |
| `C_am_emitter_speech` | 1.000 | 1.000 | 0.961 | 0.952 | 0.938 |
| `F0_full_session` | 0.964 | 0.976 | 0.972 | 0.963 | 0.940 |
