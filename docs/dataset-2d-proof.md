# Dataset method, step 1: 2D proof — report (2026-12-15)

Protocol: `docs/dataset-2d-proof-protocol.md`. It was committed in `2b7f185` before any run; its amendments are listed in §7. Code:
- `traxis/scattering_tables_2d.py`
- `examples/dataset_2d_proof.py`, with commands `run-all | analyze | fdcheck | fd-low | diagnose | plots`
- `tests/test_scattering_tables_2d.py`

Results are in `docs/research-results/dataset-2d-proof/`.

## Verdict

| Case | Fixed criterion | Result |
|---|---|---|
| **A (absorbing ends)** | worst envelope ≤ 0.5 %, worst phase ≤ 0.005 periods, both orders, u_z and u_x, 50–300 kHz | **FAIL**: worst envelope **15.0 %**, worst phase **0.0069** periods (beside, u_x, 50 kHz). u_z alone meets the limits at every frequency (≤ 0.34 %, ≤ 0.0004 periods). |
| **B (free ends)** | report only | First hit (no wall correction): 31–320 % envelope, 0.09–0.30 periods. With the wall correction: 0.03–9.0 % and ≤ 0.010 periods, a 4× to 1900× reduction (table in §3). |

**Why Case A fails.** It is not the assembly formulas or the record handling. The test set-up does not satisfy the method's assumptions below about 20 kHz, and the u_x responses carry enough content there to matter:

1. **The 0.36 m absorbing layers stop absorbing at low frequency.** S0 is reflected with amplitude 25 % at 2 kHz, 17 % at 5, 7.3 % at 10, 0.37 % at 20, 0.03 % at 30, and ≤ 3·10⁻⁵ from 50 kHz up. So "Case A" is a multiple-scattering case below 20 kHz, while the first-hit assembly assumes no end echoes.
2. **The evanescent bending near-field decays slowly at low frequency.** It decays 0.08–0.17 per element (2–10 kHz), against 0.24–0.57 above 30 kHz. The protocol's statement that dropped waves are attenuated by ≤ e⁻⁶ therefore fails below about 20 kHz. Built from sources only 60 mm away, the table is off by 2·10⁻³ at 10 kHz and 2·10⁻² at 5 kHz when checked on runs it was not built from. At 30 kHz the error is 2·10⁻⁵, and at 100 kHz and above it is ≤ 3·10⁻⁸.

**Evidence that this band is the whole error (diagnostic, not the verdict).** The assembled spectrum's bins below 20 kHz were replaced by the exact spectrum of a 1500 µs defect − healthy run, and the 500 µs burst comparison was repeated. Every Case A channel then meets the limits:

| Case A channel | as analysed (verdict) | bins < 10 kHz exact | **bins < 20 kHz exact** | all bins exact (floor of the comparison itself) |
|---|---|---|---|---|
| between u_z | 0.187 % / 4.4e-4 | 0.066 % / 1.1e-4 | **0.064 % / 1.0e-4** | 0.063 % / 1.0e-4 |
| between u_x | 6.57 % / 1.7e-3 | 0.373 % / 1.5e-4 | **0.075 % / 1.1e-4** | 0.076 % / 1.1e-4 |
| beside u_z | 0.344 % / 1.4e-4 | 0.037 % / 5.7e-5 | **0.036 % / 5.6e-5** | 0.035 % / 5.6e-5 |
| beside u_x | 15.0 % / 6.9e-3 | 1.06 % / 2.3e-4 | **0.055 % / 8.6e-5** | 0.054 % / 7.7e-5 |

Values are worst envelope / worst phase (periods) over the six bursts. The last column is the 800 kHz band limit plus the 1500 µs vs 500 µs record difference. It is ≤ 0.08 %, so the assembly from 20 to 800 kHz adds nothing measurable. Case B with the wall correction behaves the same way: ≤ 0.036 % / 5.8·10⁻⁵ once the bins below 20 kHz are exact.

The u_x channel is the one affected because u_x at the surface responds strongly to low-frequency S0 and to plate translation. A 5-cycle Hann burst at 50 kHz leaves enough sidelobe energy below 20 kHz for that content to weigh in. u_z is much less sensitive.

**What would fix it (not done; this is for the recess-table and absorber design):**
- Absorbing layers long enough for the lowest frequency that matters (S0 wavelength 0.54 m at 10 kHz), or a layer designed for low frequency.
- Below about 30 kHz, keep the evanescent A0 pair in the table and place table sources farther out.
- Alternatively, define the dataset band so that it excludes < 20 kHz, for example by high-passing the source signal. This is a protocol decision, not mine to make.

## 1. Method

**Per frequency.** Everything is done at complex frequency ω_c = ω − iσ, σ = 1·10⁴ s⁻¹:
- every record is multiplied by e^(−σt) and transformed with a zero-padded DFT (N = next_fast_len(8 × 29 238));
- 3 206 bins are used up to 800 kHz, and bins above are zeroed;
- the assembled spectrum is inverse-transformed and multiplied by e^(σt).

**Bloch waves (exact for the discrete CD model):**
- One element column (order 5, 22 section DOFs) is condensed onto its left/right sections at ω̃² = (2 − z − 1/z)/dt², with z = e^(iω_c dt). This is the exact CD frequency response.
- The waves come from λ²D_LR q + λ(D_LL + D_RR) q + D_RL q = 0. The 44 eigenpairs are found with the linearised generalized eigensolver. Every candidate with |ln|λ|| < 0.2 is then Newton-refined before classifying it.
- Right-going waves have |λ| < 1. After refinement: residual ≈ 1e-16, and |λ_R λ_L − 1| ≈ 1e-15.
- Check: the A0 phase velocity equals the analytic Lamb value (1574 m/s at 100 kHz, 2284 m/s at 300 kHz).

**Splitting into S0/A0 left/right at x_d — exactly how it is done:**
- **Sections.**
  - Each side uses two adjacent cross-sections: x_a = x_d − 45 mm and x_a + h on the left, x_b = x_d + 45 mm and x_b + h on the right.
  - h = 1.5 mm. Each section is the full set of 11 nodes × (u_x, u_z), ordered by z.
  - The sections are 30 mm (20 elements) from the recess edges.
- **Full split.** The 44 displacements on the two sections are solved exactly for all 44 Bloch-wave amplitudes (column-scaled linear solve). Nothing is truncated at this stage.
- **Table waves.** These are the right-going waves with |ln|λ|| < τ = 0.1 per element, each paired with its partner λ_L = 1/λ_R:
  - S0 and A0 at all frequencies;
  - A1 from about 485 kHz;
  - below about 3.2 kHz, the evanescent A0 pair as well (its decay is under τ there).
- **Partner choice.** The partner is chosen among all left-going waves, so a pair that straddles τ by roundoff cannot unbalance the set.
- **Labels.** S/A comes from top/bottom node symmetry. A0 is the slowest antisymmetric wave. "e" marks decay > 0.02 per element.
- **Evanescent handling.** All other waves are split off exactly at the section and then dropped. The slowest of them is the evanescent bending near-field: 0.24–0.57 per element above 30 kHz, but only 0.08–0.17 per element at 2–10 kHz (see the verdict).
- **Referencing.** Amplitudes are referenced to the recess centre by the exact discrete propagation factor λ^(−n), where n is the element offset of the section from x_d.

**Scattering table** (recess-only model, 0.30 m plate with absorbing layers):
- 3 source types from each side, 60 mm outside the sections:
  - S: F_x top + bottom;
  - A: F_z top + bottom;
  - X: F_x top − bottom.
- Each is run healthy and with the recess.
- Incoming waves a are taken from the healthy runs: right-going at x_a, left-going at x_b. Outgoing waves b come from the difference (recess − healthy): left-going at x_a, right-going at x_b.
- S = B A⁺ by least squares over the 6 runs. Condition number: median 1.9, max 1.3·10³ (low-frequency bins with 3 waves). Relative residual: median 1.7·10⁻⁶, max 5.5·10⁻³.
- `table.png` shows |S| for incidence from the left. "Forward-scattered" means (transmitted − incident), so it can reach 2 when the recess shifts the phase by about half a cycle; A0 reaches 1.9 near 50–80 kHz. Amplitudes are per unit-norm Bloch vector, not power-normalised.

**Source map:** a = the healthy run from x_s, split as above (right-going at x_a, left-going at x_b).

**Receiver map (reciprocity):**
- Healthy runs with a unit force at x_r, along z for u_z and along x for u_x.
- β_R is the right-going part at x_a; β_L is the left-going part at x_b. Each wave is taken at the section where it is paired (amendment 1).

**Assembly (first hit):**

  u_sc(x_r) = Σ_i W_i (β_R,i b_L,i + β_L,i b_R,i), with b = S a,
  W_i = W(φ_L,i, φ_R,i), W(φ_j, φ_k) = φ_jᵀ D_LR φ_k λ_k − φ_kᵀ D_LR φ_j λ_j.

- W is the discrete Wronskian. It is conserved along healthy strip, and only counter-propagating partners pair.
- The exact identity behind the formula, e_rᵀ u_sc = W_a(u_sc, v) − W_b(u_sc, v), was verified to 10⁻⁹–10⁻¹³ in direct solves at 10 and 100 kHz.

**Wall correction (Case B):**
- R_L and R_R are computed once: free-end strips (0.30 m), 3 source types each, section 60 mm from the free end, least squares.
- They are referenced at the wall and taken to x_d by exact propagation:
  - Γ_L = diag(λ_R^{n_d}) R_L diag(λ_L^{−n_d})
  - Γ_R = diag(λ_L^{n_d−n_W}) R_R diag(λ_R^{n_W−n_d})
  - M = [[I, −Γ_L], [−Γ_R, I]]⁻¹ blockdiag(Γ_L, Γ_R)
  - **b = (I − S M)⁻¹ S a**

## 2. Frequency-domain check of the formulas (`fdcheck.json`)

These are direct sparse complex solves of the same discrete models, with no time stepping. Each entry is the relative error of the assembled vs exact defect − healthy at the receiver.

| | 2 kHz | 10 kHz | 30 kHz | 100 kHz | 250 kHz | 480 kHz |
|---|---|---|---|---|---|---|
| A between u_z | 6.3e-3 | 1.4e-3 | 7.8e-6 | 1.6e-6 | 2.6e-6 | 5.8e-5 |
| A between u_x | 1.8e-1 | 2.2e-2 | 5.3e-5 | 2.8e-6 | 5.0e-6 | 2.7e-4 |
| A beside u_z | 1.0e-2 | 4.4e-3 | 1.1e-4 | 5.1e-6 | 2.3e-6 | 7.5e-4 |
| A beside u_x | 1.7e-1 | 7.9e-2 | 1.1e-4 | 4.4e-5 | 3.0e-5 | 2.8e-4 |
| B between u_z, first → wall-corr. | 4.4e-2 → 1.4e-2 | 9.4e-3 → 6.8e-4 | 2.2e-2 → 9.2e-6 | 2.6e-1 → 1.5e-6 | 2.6e-1 → 1.6e-6 | 2.6e-1 → 3.3e-4 |
| B between u_x | 1.7e-1 → 1.7e-1 | 5.8e-2 → 1.4e-2 | 1.7 → 4.2e-4 | 2.8e-1 → 4.4e-6 | 2.2e-1 → 4.1e-6 | 2.9e-1 → 2.9e-4 |
| B beside u_z | 8.5e-2 → 2.5e-2 | 6.2e-1 → 7.9e-3 | 4.4 → 8.3e-5 | 42 → 6.3e-5 | 2.1e-1 → 9.8e-7 | 1.5 → 1.9e-3 |
| B beside u_x | 1.7e-1 → 1.6e-1 | 2.9e-1 → 5.3e-2 | 1.2 → 1.7e-4 | 2.0 → 1.0e-5 | 4.9e-1 → 4.8e-6 | 6.2e-1 → 2.1e-4 |

- From 30 to 480 kHz the assembly is exact to ≤ 7.5·10⁻⁴, and Case B with the wall correction is too.
- At 2–10 kHz both fail, for the two reasons in the verdict. `fd_low_frequency.json` gives the absorber reflection, the table on independent runs, and the Wronskian at the section on the far side of the recess from the receiver. On that far side the exact total is ≤ 4·10⁻¹⁰, but the one pair the assembly uses is 18 % (2 kHz), 10 % (10 kHz) and 0.35 % (20 kHz). Without an end echo, the other pairs, which cancel it, are absent from a first-hit assembly.

## 3. Time-domain results (`results.json`, plots)

**Case A** (envelope % / phase in periods; limits 0.5 % / 0.005):

| Channel | 50 kHz | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| between u_z | 0.13 / 0.0003 | 0.14 / 0.0002 | 0.17 / 0.0003 | 0.18 / 0.0003 | 0.18 / 0.0004 | 0.19 / 0.0004 |
| between u_x | **6.57** / 0.0010 | **6.13** / 0.0010 | **5.75** / 0.0011 | **5.32** / 0.0014 | **3.78** / 0.0016 | **2.11** / 0.0017 |
| beside u_z | 0.33 / 0.0001 | 0.34 / 0.0001 | 0.28 / 0.0001 | 0.25 / 0.0001 | 0.15 / 0.0001 | 0.07 / 0.0001 |
| beside u_x | **15.03** / **0.0069** | **14.93** / 0.0047 | **7.65** / 0.0025 | **4.51** / 0.0018 | **2.55** / 0.0015 | **1.08** / 0.0010 |

**Case B** (envelope %; first hit → with wall correction; reduction factor):

| Channel | 50 kHz | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| between u_z | 31 → 0.56 (55×) | 90 → 0.70 (129×) | 144 → 0.30 (481×) | 89 → 0.21 (429×) | 46 → 0.22 (211×) | 37 → 0.14 (258×) |
| between u_x | 33 → 9.0 (4×) | 163 → 4.6 (35×) | 79 → 5.5 (14×) | 57 → 3.8 (15×) | 53 → 2.0 (27×) | 42 → 0.77 (55×) |
| beside u_z | 322 → 0.30 (1091×) | 133 → 0.16 (857×) | 57 → 0.11 (502×) | 31 → 0.08 (381×) | 39 → 0.05 (753×) | 64 → 0.03 (1939×) |
| beside u_x | 298 → 3.0 (100×) | 118 → 1.2 (99×) | 77 → 0.60 (127×) | 61 → 0.56 (109×) | 64 → 0.26 (252×) | 79 → 0.15 (511×) |

- Case B phase errors: first hit 0.088–0.30 periods; with the wall correction ≤ 0.0104 (u_z ≤ 0.0010).
- What remains after the wall correction is the same below-20 kHz content (see the diagnostic table in the verdict section).

**Plots:**
- `bursts_caseA.png`: u_z, 100 and 250 kHz, direct vs assembled, which overlay.
- `bursts_caseB.png`: first hit vs wall-corrected vs direct.
- `errors.png`: envelope error vs frequency, both cases.
- `table.png`: |S| for incidence from the left.

## 4. Runs and run times

All runs used the local RTX 3060 Ti, CD, dt = 17.10 ns (0.9 × the minimum stable dt), with the RAM guard; peak RSS was under 1 GB.

| Group | Runs | DOFs | Record | Time per run |
|---|---|---|---|---|
| Case A main (500 µs) | 8 | 85 822 / 84 832 | 29 237 steps | ≈ 36 s |
| Case B main (500 µs) | 8 | 33 022 / 32 032 | 29 237 | ≈ 10.5 s |
| Table (recess-only, absorbing) | 12 | ≈ 74 k | 87 709 | ≈ 92 s |
| Wall (free-end) | 6 | 48 422 | 87 709 | ≈ 55.5 s |
| Source and receiver maps, 1500 µs (amendment 2) | 12 | 85 822 / 33 022 | 87 709 | 106 s (A), 32 s (B) |
| Defect runs, 1500 µs (diagnostic only) | 4 | 84 832 / 32 032 | 87 709 | 105 s (A), 31 s (B) |

- Total GPU stepping time: 1818 + 835 + 273 s ≈ 49 min.
- `analyze`: 37 s (3 206 bins). `fdcheck`: about 6 s per frequency. `fd-low`: about 2 min.

## 5. What didn't work, in order

1. **τ = 0.6** (in the protocol draft) included the evanescent near-field in the table. Table sources cannot excite it, so the table was ill-conditioned. Set to τ = 0.1 before the protocol commit.
2. **Unrefined eigenpairs** had pairing error |λ_Rλ_L − 1| ≈ 1e-5. Fixed by Newton refinement.
3. **NumPy broadcasting bug in `assemble`.** β of shape (n,) times b of shape (n, 1) gave an outer product, so the assembly was O(1) wrong. Found with the exact Wronskian identity; fixed, with a regression test.
4. **"Table waves do not pair"** (twice):
   - a pair straddled τ by roundoff; partners are now chosen among all left-going waves;
   - at 5 kHz the unrefined eigenvalue error exceeded the σ-induced S0 decay (3·10⁻⁶ per element), so S0 was misclassified; candidates are now refined before classification.
5. **First time-domain analysis:** Case A worst 15.1 % / 0.0109 periods, with β averaged over x_a and x_b and 500 µs maps. Two record-handling corrections followed (amendments 1–2):
   - each β taken at its own section;
   - 1500 µs maps.

   They made the per-bin pairing exact on untruncated data: with the true b, from 3.8·10⁻² down to 1.7·10⁻⁴. They moved the verdict only to 15.0 % / 0.0069, because the dominant error was the low-frequency band found later.
6. **Larger σ** (4·10⁴, tried as a diagnostic) made things far worse: up to 170× envelope error. The e^(σt) re-amplification magnifies the 800 kHz band-limit error. Discarded; σ stays at the protocol value.
7. **End correction for the absorbing layers.** The Case B wall formula was tried with absorber reflection matrices (frequency domain only). It did not fix 2–10 kHz (u_x errors stayed 9–16 %), because the table is also inexact there. Not adopted.
8. **Assembling Case A from the receiver-side section only.** This is exact in the far-side Wronskian sense. It helped at 2 kHz (17 % → 4–7 % for u_x) but was worse from 30 kHz up, because the far-side pair approximates the far-end echo. Reverted; not adopted.

## 6. Scope notes

- The 2D proof uses the 2D plane-strain solver with CD, as specified. The 3D `dataset` profile (`examples/q5_plate8_protocol.dataset_config()`, branch `research/q5-spectral-qualification`, commit `c24fd5a`) applies to 3D runs only.
- Every number above is for the discrete model. The method reproduces the discrete solver, not experiment.

## 7. Protocol amendments (after runs, limits unchanged)

The amendments are listed in the protocol file:
1. Receiver-map waves are taken at the section where they are paired.
2. Source and receiver maps are recorded for 1500 µs.
3. Diagnostic-only additions: 1500 µs defect runs, `fd-low`, `diagnose`, and `fdcheck` extended to 2, 10 and 30 kHz. These do not enter the verdict.

## 8. Backup

- The SHA256 manifest of all 2D-proof outputs, docs and code is at `outputs/dataset-2d-proof/SHA256SUMS.txt`, with a committed copy at `docs/research-results/dataset-2d-proof/SHA256SUMS_outputs.txt`. It was verified in place.
- **The backup to `E:\TRAXIS Project Outputs\dataset-scattering-tables\` is still pending:** drive E: was not connected at the end of this work, and no other drive was substituted.
- To complete it, copy `outputs/dataset-2d-proof/` and the files listed in the manifest to E:, then run `sha256sum -c` against the manifest there.
