# Dataset method, step 1: 2D proof — v2 (band-limited dataset signals): report

- **Protocol:** `docs/dataset-2d-proof-protocol-v2.md`, committed in 53d7fdd before any v2 analysis.
- **Code:** `examples/dataset_2d_proof_v2.py`; test: `tests/test_dataset_band_filter.py`.
- **Results:** `docs/research-results/dataset-2d-proof-v2/`.
- **v1 stays on record:** v1 Case A FAIL (15.0% / 0.0069 periods), `docs/dataset-2d-proof.md`.

## Verdict

**Case A (absorbing ends) under v2: FAIL.** The worst envelope is 15.06% and the worst phase 0.0065 periods, against limits of 0.5% and 0.005 periods. The worst row is beside, u_x, 50 kHz.
- u_z passes everywhere: ≤ 0.34% and ≤ 0.0002 periods.
- u_x fails at every frequency: 1.0–15%.

The band filter barely changed the v1 numbers.

**Why it fails: the end of the 500 µs record, not the band.** This is a diagnosis made after the verdict; it does not change it.
- The error sits almost entirely after 500 µs, in the part of each burst response that is a convolution with an impulse response cut off at 500 µs (`record_end_error.png`).
- At 500 µs, the low-frequency part of the defect − healthy field is still 20–110% of its peak. The assembled signal's low-frequency part is wrong by a comparable amount (the band where v1 found the method inaccurate).
- Cutting the record turns that low-frequency error into a step. The burst convolution then turns the step into an in-band burst at 500–600 µs, which a band filter applied afterwards cannot remove.
- The protocol (written by me) applied the filter after the cut and kept v1's window, which runs one burst length past the record end. That is the definition that failed.

**Variants that show it** (Case A worst over both orders, both components and 6 frequencies; same bursts and metric; `diagnostics_record_end.json`):

| Variant | Envelope | Phase (periods) | vs limits |
|---|---|---|---|
| v2 as fixed: band after the 500 µs cut, window to 500 µs + one burst | 15.06% | 0.0065 | FAIL |
| D1: as v2, window ends at 500 µs | 0.34% | 0.00012 | within |
| D2: no band, window ends at 500 µs | 0.71% | 0.0016 | over |
| **D3: band applied before the cut** (untruncated signals: 1500 µs defect runs, assembled spectra back to 1000 µs), v2's window | **0.024%** | **0.00003** | within, 20× margin |
| D4: untruncated signals, no band | 0.88% | 0.0028 | over |

Both are needed: the band (D3 vs D4) and filtering before the record is cut (D3 vs v2).

**How much extra record the filter needs.** `guard_scan.json` repeats D3 with the signals cut at 650 to 1200 µs. The result is the same at every cut (Case A 0.0242–0.0243%; Case B with wall correction 0.016–0.017%). The worst-case burst window ends at 600 µs, so 50 µs of record past the window is enough here.

**This is a decision for you; I have not adopted it.** A v3 definition would be: "every dataset record is simulated or measured at least 50 µs (I'd use 100 µs) beyond the end of its evaluation window, and band-filtered before it is cut." D3 shows this definition, but it was found after the v2 verdict.

## Case A per frequency (v2 as fixed): envelope / phase (periods)

| Case A | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz |
|---|---|---|---|---|---|---|
| between-uz | 0.12% / 0.0002 | 0.14% / 0.0002 | 0.15% / 0.0002 | 0.16% / 0.0002 | 0.14% / 0.0002 | 0.11% / 0.0002 |
| between-ux | 6.54% / 0.0007 | 6.10% / 0.0004 | 5.72% / 0.0004 | 5.26% / 0.0004 | 3.64% / 0.0003 | 1.81% / 0.0002 |
| beside-uz | 0.33% / 0.0001 | 0.34% / 0.0001 | 0.28% / 0.0001 | 0.25% / 0.0001 | 0.15% / 0.0001 | 0.06% / 0.0000 |
| beside-ux | **15.06% / 0.0065** | 14.95% / 0.0042 | 7.65% / 0.0021 | 4.49% / 0.0015 | 2.51% / 0.0011 | 1.00% / 0.0005 |

## Case B (free ends, report only) under v2: envelope / phase (periods)

**Without the wall correction (first hit):**

| Case B | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz |
|---|---|---|---|---|---|---|
| between-uz | 31% / 0.104 | 90% / 0.100 | 144% / 0.122 | 89% / 0.132 | 46% / 0.124 | 37% / 0.105 |
| between-ux | 33% / 0.131 | 163% / 0.110 | 79% / 0.139 | 57% / 0.165 | 53% / 0.157 | 42% / 0.110 |
| beside-uz | 323% / 0.153 | 133% / 0.129 | 57% / 0.140 | 31% / 0.114 | 39% / 0.089 | 64% / 0.098 |
| beside-ux | 298% / 0.298 | 118% / 0.199 | 77% / 0.148 | 61% / 0.108 | 64% / 0.098 | 79% / 0.141 |

**With the wall correction** (reduction of the envelope error in brackets):

| Case B | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz |
|---|---|---|---|---|---|---|
| between-uz | 0.58% / 0.0007 (53×) | 0.70% / 0.0007 (129×) | 0.30% / 0.0010 (474×) | 0.20% / 0.0008 (445×) | 0.21% / 0.0004 (220×) | 0.13% / 0.0001 (290×) |
| between-ux | 8.99% / 0.0036 (4×) | 4.60% / 0.0103 (36×) | 5.43% / 0.0027 (15×) | 3.75% / 0.0032 (15×) | 1.90% / 0.0020 (28×) | 0.58% / 0.0012 (73×) |
| beside-uz | 0.30% / 0.0001 (1092×) | 0.16% / 0.0000 (858×) | 0.11% / 0.0000 (502×) | 0.08% / 0.0001 (380×) | 0.05% / 0.0000 (767×) | 0.02% / 0.0000 (3108×) |
| beside-ux | 2.98% / 0.0033 (100×) | 1.18% / 0.0006 (100×) | 0.60% / 0.0010 (128×) | 0.55% / 0.0007 (111×) | 0.24% / 0.0005 (264×) | 0.12% / 0.0002 (628×) |

With the band filter applied before the cut (D3), Case B with the wall correction is ≤ 0.016% envelope and ≤ 2e-5 periods in every row.

## Why Case B with the wall correction still reached 9% (item 4)

It is **not** a modelling error of the wall correction, and **not** the 2D no-spreading effect acting on the in-band echoes. It is low-frequency content made visible by the record end. The evidence follows.

1. **In the band, the wall correction is accurate.**
   - Compared per frequency bin with the exact spectrum from the 1500 µs defect runs (no truncation), the burst-weighted error of the wall-corrected spectrum is ≤ 8e-4 without the band filter and ≤ 5e-5 with it. The first-hit spectrum is 8e-2 to 3 (`spectral_errors.json`, `spectral_errors.png`).
   - 91–100% of the burst-weighted error energy of the wall-corrected spectrum lies below 20 kHz.
2. **In time, the 9% sits after the record end.** The peak of the error envelope for between-ux at 50 kHz is at 548 µs. Inside 500 µs the error is a few tenths of a percent of the peak signal (`record_end_error.png`, lower panel).
3. **Fixing the record end alone removes almost all of it:**

   | between-ux, 50 kHz | Envelope |
   |---|---|
   | v2 as fixed | 9.0% |
   | untruncated signals, no band (D4) | 0.53% |
   | untruncated signals, with band (D3) | 0.007% |

   The remaining 0.5% without the band is the low-frequency error leaking through the burst's sidelobes.

**Why the low-frequency content is so large here (the 2D part).**
- In plane strain the strip is a 1D waveguide: nothing spreads.
  - The S0 part of an impulse leaves a permanent step.
  - The A0 (flexural) response to an impulse keeps growing, about √t at low frequency.
- With free ends nothing leaves the strip. The recess also removes 3.3% of the mass, so the defect − healthy difference can carry a rigid-body drift. The late-time trends fitted to the 1500 µs records are consistent with this; I didn't separate translation from rotation.
- The assembly is least accurate exactly there:
  - The table is accurate to 2e-2 at 5 kHz.
  - The 0.36 m layers reflect S0 by 1–25% below 20 kHz.
  - The reverberation factor (I − S·M)⁻¹ compounds both.
- u_x is the most exposed component, because its in-band burst signal is small compared with its low-frequency drift.

**What it implies for 3D.**
- **In-band wall correction.** In 2D it is accurate to ≤ 5e-5 (frequency domain) and ≤ 0.016% (time domain, D3), so the method itself is not the limit. In 3D, edge echoes are weakened by spreading (amplitude ∝ r^(−1/2)), so the first-hit error will be smaller than the 31–320% here, but not negligible whenever an edge echo falls inside the window.
- **3D edges** add oblique incidence, S0/SH0/A0 conversion and corners. The wall operator becomes angle-dependent. None of that is tested by this 2D proof.
- **Low-frequency drift** is weaker in 3D. A point source's low-frequency field decays with distance, and the flexural response tends to a constant instead of growing. But a free plate still has rigid-body modes and the recess still changes its mass, so defect − healthy differences still drift.
- **The record-end effect applies to 3D unchanged.** A free plate's field does not decay within the record. Every 3D dataset record therefore needs the band filter applied before the cut, with at least the guard length found here (≥ 50 µs; 100 µs recommended).

## Absorber requirement for the recess tables (item 3, report only; nothing built)

**Requirement (recorded):** reflection ≤ 0.002 for S0 and A0, every entry of the S0/A0 block, from 20 to 500 kHz.

**Measurement.**
- Model: frequency-domain direct solves of the v1 wall strip (free left end, layer on the right), with 3 source types and the exact Bloch split. Reflection is referenced at the start of the layer.
- Profile: the module's cubic mass-proportional profile, η_max = 9·5400·4/L by default (∫η dx kept constant as L changes).
- Frequencies: 19 frequencies from 20 to 500 kHz.
- σ: σ = 1e3 /s, plus σ = 300 /s (near-real) for the length search.
- Results: `absorber_scan.json`, `absorber_scan.png`. Total solve time 212 s.

**S0 sets the requirement.**
- A0 reflection is ≤ 2e-6 at the default η_max, and ≤ 3e-4 even at half the default.
- S0↔A0 conversion is about 1e-11, because the layer is symmetric through the thickness.

**Worst S0/A0 reflection, default profile, near-real (σ = 300):**

| Layer | 20 kHz | 22.5 | 25 | 30 | 50 | 100 | 300 | 500 kHz | Worst 20–500 kHz |
|---|---|---|---|---|---|---|---|---|---|
| 0.36 m (v1) | 1.2e-2 | 5.6e-3 | 2.8e-3 | 4.1e-4 | 2.1e-4 | 1.4e-4 | 7.3e-5 | 1.3e-5 | **1.2e-2 ✗** |
| 0.42 m | 4.5e-3 | 1.8e-3 | 4.1e-4 | 2.7e-4 | 1.9e-4 | 1.3e-4 | 7.2e-5 | 1.3e-5 | 4.5e-3 ✗ |
| 0.45 m | 2.8e-3 | 6.6e-4 | 4.4e-4 | 4.5e-4 | 2.0e-4 | 1.2e-4 | 7.1e-5 | 1.2e-5 | 2.8e-3 ✗ |
| 0.48 m | 1.5e-3 | 4.1e-4 | 2.9e-4 | 3.8e-4 | 1.8e-4 | 1.2e-4 | 7.1e-5 | 1.2e-5 | 1.5e-3 ✓ (1.3× margin) |
| **0.54 m** | 4.1e-4 | 2.6e-4 | 4.5e-4 | 3.1e-4 | 1.7e-4 | 1.2e-4 | 7.0e-5 | 1.2e-5 | **4.5e-4 ✓ (4.4×)** |
| 0.63 m | 2.7e-4 | 4.1e-4 | 2.7e-4 | 2.4e-4 | 1.5e-4 | 1.1e-4 | 6.9e-5 | 1.2e-5 | 4.1e-4 ✓ |
| 0.72 m | 3.7e-4 | 3.0e-4 | 2.1e-4 | 2.1e-4 | 1.4e-4 | 1.1e-4 | 6.8e-5 | 1.2e-5 | 3.7e-4 ✓ |

- **The scaling of η_max** (σ = 1e3, `absorber_scan.png`):
  - ×0.5 fails at every length. With ∫η halved, the residual after one pass through the layer and back is about 1e-2.
  - ×2 strongly lowers the reflection above 30 kHz (≤ 1e-8 above 100 kHz at ≥ 0.72 m). At 20 kHz it is worse for short layers (0.54 m: 2.7e-3), and meets the requirement from 0.72 m (1.4e-4).
- **σ sensitivity:** at 0.36 m and 20 kHz the reflection is 1.18e-2 at σ = 300, 1.10e-2 at σ = 1e3 and 4.7e-3 at σ = 1e4. The v1 analysis frequency (σ = 1e4) therefore underestimates the physical reflection at 20 kHz by about 2.5×. At 0.72 m, σ = 300 and 1e3 agree within 20%.

**Estimate.**
- With the module's cubic damping profile, the layer must be **≥ 0.48 m; 0.54 m is recommended** (4× margin). That is about 2 S0 wavelengths at 20 kHz (λ_S0 ≈ 0.27 m), against 1.35 for the 0.36 m layer.
- That is 0.18 m more per end than v1. In 2D that adds about 13,000 DOFs per end (≈ 73,000 DOFs per metre of layer).
- In 3D the cost is much larger, because the layer surrounds the plate. The layer area grows by a factor of about (a + 2L)(b + 2L)/(ab) for an a × b plate.
- Only the sampled frequencies were checked. The 0.54 m layer has a 4× margin over them.

**Would a PML do it in less length?** This is an estimate from theory and the literature only; it has not been built or tested here.
- **Why a PML could be much shorter.** A continuous PML with coordinate stretching s = 1 + σ_p(x)/(iω) attenuates a propagating mode by exp(−∫σ_p dx / c_p). That depends on the phase speed, not on the frequency. So a fixed thickness works equally at 20 and 500 kHz.
  - The damping layer, by contrast, reflects at low frequency because its profile changes the impedance by η/ω over too few wavelengths.
  - Theoretical reflection 1e-4 for S0 (c_p ≈ 5,400 m/s) needs ∫σ_p dx ≈ 2.5e4 m/s, for example σ_max ≈ 2.5e6 /s over 30 mm with a quadratic profile.
  - Slow A0 (c_p ≈ 790 m/s at 20 kHz) then decays within about 10 mm, which is about 6 order-5 elements, so it is resolved.
  - High-order SEM practice typically uses PMLs about 10–20 elements thick (e.g. Komatitsch & Martin 2007, C-PML; Xie et al. 2014). I have not verified the reflection levels those papers report for plate guided waves.
  - **So 30–60 mm (20–40 elements at h = 1.5 mm) is a plausible PML thickness, about 10× shorter than 0.54 m.**
- **Caveats that could erase the gain** (each needs a test before relying on it):
  1. **Backward-wave modes make a classical PML unstable or amplifying** (Bécache, Fauqueux & Joly 2003; Skelton, Adams & Craster 2007, plates). In this plate the first backward-wave branch (S1, near its zero-group-velocity point) is at about 0.9 MHz. That is above the band, but an impulse-driven model contains it. The model must be driven with a band-limited pulse, or use a multiaxial or damped PML variant.
  2. **Modes near cut-off** (A1 at about 485 kHz, inside the 450–500 kHz ramp) have c_p → ∞ and are barely attenuated by a PML. A damping layer handles them, because it attenuates as η/c_g. A short hybrid (PML plus light damping) is the usual fix.
  3. A **real stretching** does not attenuate evanescent waves. That is acceptable here, because they decay by themselves, but a CFS-PML with α > 0, added for stability, loses absorption below ω ≈ α. That matters at 20 kHz.
  4. **Implementation:** the time-domain PML for central-difference SEM needs auxiliary (memory) variables and may lower the stable dt slightly. The existing solver has no PML.
- **Verdict on PML:** probably 30–60 mm instead of 0.54 m, which is decisive in 3D, but only after the backward-mode and near-cut-off checks. The safe choice now is the 0.54 m damping layer, which is measured.

## Checks (protocol v2)

| Check | Result |
|---|---|
| 1. Input integrity: `spectra.npz` and 8 records vs the v1 manifest | pass (9 files, 0 mismatched) |
| 2. W ≡ 1 reproduces every v1 envelope and phase | pass (difference 0.0) |
| 3. Filter on a lone burst (relative L2 change: 0.95% at 50 kHz; 0.28–0.57% at 100–300 kHz) | pass |

Tests: `tests.test_dataset_band_filter` (2), `tests.test_scattering_tables_2d`, `tests.test_dataset_profile`. 11 of 11 pass.

## Run times (local; no time-domain runs, no RunPod)

| Step | Time |
|---|---|
| Checks | 2 s |
| v2 analysis | 1.6 s |
| Record-end diagnostic and guard scan | not timed individually; each under 2 min |
| Spectral errors | under 1 min |
| Absorber scan (frequency domain, 26 configurations × 11–19 frequencies, ≤ 127,622 DOFs, ≤ 14 s per configuration) | 212 s |
| Peak RAM | not measured; the RAM guard (estimate ≤ available − 1.5 GB) passed for every absorber configuration |

## What did not work

- **The v2 dataset-signal definition I wrote** (band filter applied after the 500 µs cut, v1's window extending one burst length past the record end). It left the v1 failure in place (15.06% vs 15.0%).
  - I did not anticipate that the record-end step of a low-frequency error converts to in-band error that no later filter can remove.
  - v1 had the same flaw; the band filter only exposed it.
- **The σ = 1e4 absorber reflections quoted in v1** (`fd_low_frequency.json`) understate the physical reflection at 20 kHz by about 2.5×. The near-real values are in the table above.
- Nothing else failed. The checks passed, and no time-domain runs were needed.

## Figures

- `errors_v1_v2.png`: per-frequency envelope error, v1 (dotted) and v2 (solid). Case A, and Case B with the wall correction.
- `record_end_error.png`: band-filtered 50 kHz bursts, direct vs assembled, and their difference. Case A beside u_x and Case B between u_x; the error appears after the 500 µs record end.
- `spectral_errors.png`: per-bin spectral error against the exact long-record spectrum.
- `absorber_scan.png`: worst S0/A0 reflection vs frequency for layer length and η_max scale.

## Backup

Backed up to `E:\TRAXIS Project Outputs\dataset-scattering-tables\v2\`, with manifest `outputs/dataset-2d-proof-v2/SHA256SUMS.txt` (committed copy in `docs/research-results/dataset-2d-proof-v2/`). It was verified with `sha256sum -c` on E: after the copy; see the commit message.
