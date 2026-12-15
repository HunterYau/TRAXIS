# Literature validation Stage 1: Diligent (2003) Fig. 5.11, S0 reflection from 50 % flat-bottom holes — 2026-12-14

Scope:
- Diligent only, as instructed; Wandowski, Santoni and Fromme were not run.
- Stage 0 is in `docs/validation-literature.md` (unchanged).
- The protocol was committed before any Diligent run (`docs/research-results/validation-literature/diligent/protocol.md`, commit 5d3a0db).
- Results: `docs/research-results/validation-literature/diligent/results.json`.
- Code: `examples/validation_literature_diligent.py` (`run CASE | analyze | plots | analyze-width`).

## Summary

| Comparison | Points | PASS | FAIL | Inconclusive | Not judged |
|---|---|---|---|---|---|
| Diligent's experiment (15% limit) | 18 | 3 | 12 | 3 (digitising) | 0 |
| Diligent's own FE (5% limit) | 82 | 0 | 0 | 38 (digitising) + 37 (domain) | 7 (outside 50–200 kHz) |

**Verdict on S0 scattering by a part-depth hole: NOT validated.**
- Against the experiment, 12 of the 15 judged points fail. The failures are not explained by any tested assumption: the normalisation variants, the receiver variants and the hole depth (45–55%) change at most two verdicts.
- Against Diligent's FE, no point could be judged. In his FE geometry our truncated domain is contaminated by side-frame channelling over his 1020 mm source distance. The cause and what would fix it are given below.

## 1. What was built (new files only)

- **`traxis/q5_force_source.py`** (new; nothing in the default path imports it):
  - prescribed radial body-force disc source, uniform through the thickness (EMAT stand-in: near-pure S0);
  - bare-plate central-difference stepper using the default plate stack: FP32 constant-geometry plate kernel, the engine's fused CD update with frame damping, and 48-step CUDA graphs;
  - the PZT items (a, b, i) do not apply because there are no bodies.
- **`tests/test_q5_force_source.py`** (3 tests, OK):
  - fused/graph stepper vs a plain CuPy CD loop: 9.8e-15 (limit 1e-9);
  - A0 content of the source: u_x 1.2e-14, u_z 3.5e-14 (limit 1e-9);
  - not imported by the default modules.
- **`configs/validation-literature/materials/diligent2003-aluminium.json`**: Table 2.1, E 70.75 GPa, ν 0.33, ρ 2700.
- **Stack:** `SolverConfig(time_scheme='cd')`; no "dataset" profile exists.

## 2. Domain qualification (before the main runs)

The 40 mm absorbing frame reflects waves that graze along it.

**Width check** (healthy 3 mm plate, h 3 mm, gated burst amplitude compared with the Hankel law, normalised at 123 mm):
- 41 mm free half-width: up to 2.1× the cylindrical amplitude at 700 mm. The strip acts as a waveguide.
- 161 mm: within 1.4% to 390 mm at 150 kHz and within 1.5% to 700 mm at 270 kHz; 3.7% at 435 mm (150 kHz).

**Domain size:**
- Free RAM (7.2 GB) limited each model to about 20 M DOFs.
- Experiment geometry: 162.5 mm free half-width. Domain error over its legs is ≤ 2.2% at ≥ 180 kHz and 3.7–12.8% at 120–140 kHz. Points above 7.5% are marked inconclusive (domain).
- FE geometry: 230 mm free half-width. Over the 1020 mm leg a second, channelled arrival follows the direct packet about 70 µs later. Relative to the direct wave it grows from 0.11 at 200 mm to 0.38 at 950 mm.
  - The domain error is 7–65% at 50–200 kHz, against a limit of 2.5%.
  - The healthy run's signal in the reflection gate is 0.15–0.18 of the incident at 60 kHz, 0.02–0.05 at 100–150 kHz, and < 0.005 at 200 kHz.

## 3. Runs

All runs used FP32 plate, CD time stepping, and a fresh process per run. Every run was ≤ 255 s and ≤ 4.15 GB of device memory; peak RSS was 4.70 GB, and the RAM guard passed for every run.

| Run | DOFs | dt (ns) | Steps | Wall | RSS GB | Device GB |
|---|---|---|---|---|---|---|
| EXP-D30 H / D | 19.94 M | 6.764 | 28,089 | 191 / 191 s | 4.66 / 4.64 | 4.10 / 4.09 |
| EXP-D40 H / D | 20.15 M | 6.804 | 27,926 | 192 / 192 s | 4.69 / 4.66 | 4.12 / 4.10 |
| EXP-D50 H / D | 20.25 M | 7.507 | 25,310 | 174 / 176 s | 4.70 / 4.67 | 4.15 / 4.12 |
| EXP-D50 depth 45% H / D | 20.25 M | 7.482 | 25,394 | 178 / 177 s | 4.70 / 4.67 | 4.15 / 4.12 |
| EXP-D50 depth 55% H / D | 20.25 M | 7.483 | 25,393 | 177 / 176 s | 4.70 / 4.67 | 4.15 / 4.12 |
| FE-H (healthy, 5 mm) | 19.55 M | 29.485 | 14,924 | 100 s | 4.60 | 4.03 |
| FE-D30 … FE-D72 (7 runs) | 19.7–20.2 M | 11.8–13.0 | 33.8–37.3 k | 231–255 s | 4.62–4.66 | 4.06–4.10 |
| WIDTH-041 / WIDTH-161 | 6.06 / 14.98 M | 19.34 | 9,823 | 20 / 51 s | 1.48 / 3.77 | 2.04 / 3.36 |

**Total:** 20 runs, about 66 min of GPU time.

**Mesh:**
- Experiment geometry: h 2.25 mm, 3.07 elements per A0 wavelength at 340 kHz.
- FE geometry: h 3.75 mm, 3.11 at 200 kHz.
- Every hole-patch cell is ≤ h.

**Causality:** before the earliest possible echo, defect − healthy is ≤ 6e-8 of the incident.

## 4. Results against the experiment (Fig. 5.11 open circles; 15% limit)

R_sim is the normalised ratio at the same D/λ on each hole's curve; deviations are relative to R_exp.

| D/λ | R_exp | D30: f, R_sim, dev | D40 | D50 | Verdict |
|---|---|---|---|---|---|
| 0.723 | 0.0237 | 130 kHz, 0.053, +126% | — | — | FAIL |
| 0.856 | 0.0911 | 154, 0.049, −47% | — | — | FAIL |
| 1.056 | 0.0940 | 190, 0.024, −74% | 143, 0.025, −73% | — | FAIL |
| 1.164 | 0.0300 | 209, 0.036, +21% | 157, 0.043, +44% | 126, 0.028, −7% (domain 8.6%, excluded) | FAIL |
| 1.190 | 0.0229 | | | | inconclusive (digitising) |
| 1.325 | 0.0929 | −30% | −40% | −18% | FAIL |
| 1.340 | 0.0520 | +20% | **+13%** | +48% | PASS |
| 1.393 | 0.0985 | −49% | −31% | −25% | FAIL |
| 1.604 | 0.0775 | −51% | −74% | −62% | FAIL |
| 1.609 | 0.1045 | −63% | −78% | −71% | FAIL |
| 1.789 | 0.0151 | | | | inconclusive (digitising) |
| 1.827 | 0.0668 | −27% | **−1%** | **+5%** | PASS |
| 1.967 | 0.0913 | — | −70% | −49% | FAIL |
| 2.057 | 0.1029 | — | −58% | −83% | FAIL |
| 2.160 | 0.0710 | — | −50% | −27% | FAIL |
| 2.385 | 0.0192 | | | | inconclusive (digitising) |
| 2.609 | 0.0602 | — | — | −46% | FAIL |
| 2.723 | 0.0742 | — | — | **−13%** | PASS |

**The 15 nominal cases** (R_norm = R_raw × the normalisation factor of 0.572 / 0.503 / 0.493 for D30 / D40 / D50):

| f (kHz) | D30 D/λ | D30 R_norm | D40 D/λ | D40 R_norm | D50 D/λ | D50 R_norm |
|---|---|---|---|---|---|---|
| 150 | 0.832 | 0.053 | 1.110 | 0.037 | 1.387 | 0.075 |
| 190 | 1.056 | 0.025 | 1.408 | 0.068 | 1.760 | 0.065 |
| 220 | 1.225 | 0.059 | 1.633 | 0.040 | 2.041 | 0.020 |
| 270 | 1.508 | 0.018 | 2.011 | 0.037 | 2.514 | 0.032 |
| 340 | 1.912 | 0.049 | 2.550 | 0.010 | 3.187 | 0.059 |

Overlay: `docs/research-results/validation-literature/diligent/diligent_experiment_overlay.png`.

**Pattern:**
- Our curves oscillate with D/λ: near- and far-edge interference, with maxima near odd quarter-wavelengths, as Diligent describes.
- The normalised peaks reach only 0.067–0.082. Seven of the twelve failing experimental points lie at 0.09–0.105, above every simulated value.
- The remaining failures sit between our maxima and minima.
- The un-normalised ratios peak at 0.118–0.163, so the level difference depends directly on the normalisation, which Diligent describes only in words (p. 98–99).

## 5. Results against Diligent's own FE (5% limit)

No point could be judged:
- 38 points have R_FE < 0.068 (digitising rule).
- The other 37 in-band points have domain errors of 7–65% (limit 2.5%).
- 7 points (30 mm hole, f < 50 kHz) are outside the qualified band.
- Informational only: the deviations of the domain-flagged points range from −78% to +578%. They are dominated by the contamination at low frequencies and are not evidence either way.

Overlay: `docs/research-results/validation-literature/diligent/diligent_fe_overlay.png` (labelled information only).

## 6. Sensitivity (verdict counts PASS / FAIL / inconclusive; nominal 3 / 12 / 3)

| Variant | Counts | Change |
|---|---|---|
| Normalisation low (min of FE 900 mm / hole centre / D30 at 425 mm) | 3 / 12 / 3 | none |
| Normalisation high (incident taken at the hole centre) | 3 / 12 / 3 | 1.325 FAIL→PASS and 1.340 PASS→FAIL |
| Receiver u_x top only (EMAT-like surface) | 3 / 12 / 3 | none (the 15 values agree within 8e-5) |
| Receiver ±9 mm aperture | 3 / 12 / 3 | none |
| Hole depth 45% (D50) | 3 / 12 / 3 | none |
| Hole depth 55% (D50) | 2 / 13 / 3 | 2.723 PASS→FAIL |

- Depth changes individual D50 values strongly near minima: at 270 kHz, 0.013 / 0.032 / 0.047 for 45 / 50 / 55%.
- Depth does change the level: the D50 curve maximum is 0.078 / 0.077 / 0.103 at 45 / 50 / 55%. So a hole 10% deeper than nominal reaches the experimental peak level (0.09–0.105). It also shifts the oscillation, so the point verdicts do not improve (2 PASS at 55%).

## 7. What this says about the physics

- **S0 propagation:** confirmed.
  - The source is pure S0 (A0 1e-14).
  - The gated incident amplitude follows the exact cylindrical (Hankel) law within 1.5% in the qualified domain.
  - Arrival times follow the S0 group velocity; causality holds to 6e-8.
- **S0 scattering by a part-depth hole:** not validated.
  - Against the experiment it fails at the 15% level for 12 of 15 judged points.
  - Against Diligent's FE it is untestable with a ~20 M DOF local domain over his 1020 mm source distance.
  - The qualitative physics matches: the oscillation with D/λ, maxima near odd quarter-wavelengths, and R of order 0.05–0.15.
  - The quantitative level and the point-by-point values do not match. Likely contributors, none tested beyond the variants above:
    - the unstated normalisation;
    - the unknown hole/frequency mapping of the 18 points (15 measurements);
    - the strong D/λ sensitivity of a spectral ratio taken at one frequency;
    - the hole depth: 55% instead of 50% raises our D50 peak from 0.077 to 0.103;
    - the EMAT's true through-thickness force and its A0 content (the receiver variants exclude only the last).
- **PZT coupling:** not touched by this case (EMATs).

## 8. What would make the FE comparison testable (not run; needs approval)

- **Domain:** the FE geometry needs a free half-width of about 0.5 m, or an absorber that does not channel grazing waves.
  - At h 3.75 mm, 0.5 m is about 37 M DOFs (≈ 9 GB RAM, ≈ 8 GB device).
  - That exceeds the local machine and would need the H200 pod, which this task excludes.
- **Alternative:** a better side absorber (e.g. a graded wider frame on y = Ly only). This is new code and would need its own qualification.

## 9. Still unvalidated

- The salol bond, the SM412 transducer, and the receiving electronics (no Diligent element exercises them).
- PZT coupling against experiment (Santoni, not run).
- Healthy-plate arrivals against measured signals (Wandowski, not run).
- A0 scattering (Fromme: PDFs not supplied).

## Files and backup

- **Outputs** (gitignored): `outputs/validation-literature/diligent/` (20 `.npz` + `.json`, logs).
- **Backup:** `E:\TRAXIS Project Outputs\validation-literature\` with `SHA256-manifest.csv`, which covers Stage 0 and Stage 1.
- **Committed:**
  - `traxis/q5_force_source.py`, `tests/test_q5_force_source.py`, `examples/validation_literature_diligent.py`;
  - the material file;
  - `docs/research-results/validation-literature/diligent/` (protocol, results.json, width_check.json, plots, backup manifest);
  - this document.
