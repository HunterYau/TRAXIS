# Step 1b — recess patch: large-domain windowed rerun, redefined checks, cause tests

Follow-up to `docs/q5-step1-recess-patch.md`, done after the Step 1 decisions:
- flat floor interface;
- Q5 2.5 vs 2.0 on a larger interior;
- redefined causality, pre-recess and symmetry checks;
- three cause-confirmation tests.

## 1. Goal

1. Get a Phase 2 windowed verdict for the recess scattered field, Q5 2.5 vs 2.0, at 150–300 kHz, with unchanged thresholds:
   - arrival < 0.05 T;
   - windowed envelope and phase < 2%.
2. Apply the redefined checks.
3. Confirm their causes with cheap tests.

**Redefined checks.** The Step 1 checks were set up incorrectly. They compared finite-bandwidth bursts against a time computed from the centre-frequency group velocity, and symmetry against 1e-12. The convergence thresholds are unchanged.

| check | Step 1 definition | redefined (user decision) |
|---|---|---|
| causality (ring) and pre-recess defect − healthy | roundoff (1e-12) before the c_g(f_c) arrival | below 1e-6 of the point's signal peak before the **bulk-P time** (c_L, path via the nearest recess edge), **and** smaller on the finer Q5 mesh |
| symmetry | 1e-12 | 1e-10 relative; also report growth with step count |

## 2. What was built or changed

New features are off by default, and existing defaults are unchanged.

**Changed files**
- `traxis/recess_slab.py`:
  - `build_mesh(..., interface_z=None)`: `None` (default) keeps the warped interface; a value gives a flat layer interface at that height everywhere. It must equal the recess depth.
  - `geometry()` is computed in element chunks, which bounds host memory; the values are identical.
  - `HostOperator(..., deterministic=False)`: when `True`, uses the fixed-order kernel below.
- `examples/q5_recess_patch.py`: module settings `INTERFACE_Z = None` and `DETERMINISTIC = False`, so Step 1 behaviour is unchanged.

**New files**
- `traxis/deterministic_mapped.py`, `DeterministicMappedStorage`:
  - the existing mapped-GLL kernel with its `atomicAdd` scatter replaced by a per-element buffer;
  - a gather kernel then sums each node's contributions in ascending element order, so results are bitwise reproducible;
  - `gpu_mapped_tensor` is untouched.
  - Cost: +6% per step (101 s vs 95 s over 19,213 steps on 4.6M DOFs).
- `examples/q5_recess_large.py`: the large-domain rerun and the redefined checks.
- `examples/q5_recess_causes.py`: the cause tests (`sym`, `dod`, `burst10`, `analyze`).
- `examples/q5_recess_halfdt.py`, `q5_recess_support.py`, `q5_recess_tail.py`: diagnostics for the one failing sub-check (section 7).
- `tests/test_recess_slab.py`, new test `test_flat_interface_and_deterministic_kernel`:
  - the default stays warped;
  - a wrong interface height raises;
  - the flat-interface patch test is exact (< 1e-10);
  - the deterministic and atomic operators agree (< 1e-14);
  - the deterministic operator is bitwise reproducible.

## 3. Exact configuration

**Plate:** aluminium E 68.9 GPa, ν 0.33, ρ 2700 kg/m³ (code defaults), so c_L = 6149 m/s. T = 3.175 mm.

**Domain**
- Half symmetry, 440 × 220 mm, with a 50 mm absorbing frame (η = η_max s³) on three sides.
- Interior: x 50–390 mm, y 0–170 mm, i.e. **340 × 340 mm about the symmetry plane**.
- This is larger than the suggested ~160 × 160 mm. I sized it from the Step 1 packet end times: at 150 kHz the windows need a half-width of up to about 200 mm (median 170 mm), so 160 × 160 would have left most 150 kHz rows not applicable.

**Recess**
- Centre (220, 0) mm, R = 15 mm, depth 1.5 mm, on the bottom face.
- **Flat layer interface at z = 1.5 mm.**
- Patch half-sizes P = 17.5 mm (coarse) and 18 mm (fine), with n_in/n_out = 3/4 and 4/5, as in Step 1.

**Meshes**

| mesh | DOFs | elements (healthy / defect) | min edge | stable dt (healthy / defect) |
|---|---|---|---|---|
| Q5-2.5 | 12,984,048 | 31,368 / 31,186 | 0.625 mm | 9.84 / 9.59 ns |
| Q5-2.0 | 20,288,268 | 49,048 / 48,742 | 0.600 mm | 8.22 / 8.24 ns |

**Source and recording**
- Line traction at x = 180 mm, i.e. 25 mm before the recess rim, as in Step 1.
- Pure S0 (top = bottom) or pure A0 (top = −bottom).
- Unit impulse; 5-cycle Hann bursts at 50–300 kHz obtained by exact convolution.
- Common dt 7.806 ns, 11,529 steps (90 µs).

**Probes**
- Ring at r = 25 mm, 0–180° in 15° steps, top and bottom.
- Pre-recess points at x = 185, 190, 195 and 200 mm.

**Phase 2 windows:** `mesh_pass_metrics.defect_induced` with `window_end` as in Step 1, i.e. the earliest frame-reflection time. All thresholds were fixed before the runs.

**Cause tests:** the small Step 1 domain (180 × 90 mm), Q5-2.5, flat interface, defect plate, S0, dt 7.807 ns, 19,213 steps.

## 4. Every run

Peaks were sampled every 0.05 s during each run (`PeakMonitor`); "lifetime" is the Windows process `peak_wset`.

| run | DOFs | dt | steps | wall | peak RSS | lifetime | CuPy pool | device used |
|---|---|---|---|---|---|---|---|---|
| large setup (4 operators, both meshes) | — | — | — | ~3 min | 4.97 GB | 5.13 GB | 2.68 GB | 3.80 GB |
| large Q5-2.5 × {healthy, defect} × {S0, A0} | 12.98M | 7.806 ns | 11,529 | 159–162 s | 2.33–2.65 GB | ≤ 2.69 GB | ≤ 1.82 GB | ≤ 2.94 GB |
| large Q5-2.0 × {healthy, defect} × {S0, A0} | 20.29M | 7.806 ns | 11,529 | 251–254 s | 3.80–4.40 GB | ≤ 4.43 GB | ≤ 2.84 GB | ≤ 3.96 GB |
| half-dt diagnostic: large Q5-2.5 healthy × {S0, A0} | 12.98M | 3.903 ns | 23,058 | 322–323 s | ≤ 2.52 GB | ≤ 2.53 GB | ≤ 1.82 GB | ≤ 2.94 GB |
| sym: half, atomic kernel | 2.32M | 7.807 ns | 19,213 | 47 s | 0.68 GB | 0.69 GB | 0.30 GB | 1.42 GB |
| sym: full width, atomic, runs A and B | 4.62M | 7.807 ns | 19,213 | 94–95 s | ≤ 1.33 GB | ≤ 1.37 GB | 0.84 GB | 1.96 GB |
| sym: full width, deterministic, run A | 4.62M | 7.807 ns | 19,213 | 101 s | 1.34 GB | 1.38 GB | 0.87 GB | 2.00 GB |
| sym: full width, deterministic, run B | 4.62M | 7.807 ns | 2,000 | 11 s | 1.33 GB | 1.38 GB | 0.87 GB | 2.00 GB |
| sym: half, deterministic | 2.32M | 7.807 ns | 19,213 | 51 s | 1.13 GB | 1.38 GB | 0.87 GB | 2.00 GB |
| domain of dependence: {healthy, defect} × {deterministic, atomic} | 2.32M | 7.807 ns | 300 | 1 s each | ≤ 0.76 GB | ≤ 0.77 GB | 0.31 GB | 1.43 GB |

- Every run was under 10 min, 6 GB RAM and 6 GB VRAM.
- "Device used" includes the display and other processes.
- The large setup stage built and power-iterated all four operators in one process. Its lifetime peak of 5.13 GB is the highest of the step, still under 6 GB.
- Total GPU time was about 50 min.

## 5. Results

### 5a. Windowed Phase 2 verdict, Q5 2.5 vs 2.0 (scattered field, defect − healthy)

Each cell shows:
- rows where the windowed metric applies / all rows;
- the maximum windowed envelope error and phase error (in % of a period);
- the pass count.

| incident | channel | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz |
|---|---|---|---|---|---|---|---|
| S0 | S0 | 0/13 n/a | 2/13: 0.03%, 0.01%, 2/2 | 13/13: 0.06%, 0.02%, 13/13 | 13/13: 0.16%, 0.03%, 13/13 | 13/13: 0.16%, 0.05%, 13/13 | 13/13: 0.20%, 0.05%, 13/13 |
| S0 | A0 | 0/13 n/a | 2/13: 0.10%, 0.03%, 2/2 | 9/13: 0.10%, 0.03%, 9/9 | 13/13: 0.14%, 0.05%, 13/13 | 13/13: 0.22%, 0.07%, 13/13 | 13/13: 0.22%, 0.06%, 13/13 |
| S0 | SH0 | 0/11 n/a | 2/11: 0.03%, 0.01%, 2/2 | 10/11: 0.05%, 0.02%, 10/10 | 11/11: 0.09%, 0.01%, 11/11 | 11/11: 0.10%, 0.02%, 11/11 | 11/11: 0.16%, 0.03%, 11/11 |
| A0 | S0 | 0/13 n/a | 3/13: 0.05%, 0.03%, 3/3 | 10/13: 0.15%, 0.03%, 10/10 | 12/13: 0.16%, 0.05%, 12/12 | 13/13: 0.23%, 0.08%, 13/13 | 13/13: 0.19%, 0.08%, 13/13 |
| A0 | A0 | 0/13 n/a | 0/13 n/a | 5/13: 0.14%, 0.04%, 5/5 | 13/13: 0.20%, 0.07%, 13/13 | 13/13: 0.23%, 0.07%, 13/13 | 13/13: 0.33%, 0.08%, 13/13 |
| A0 | SH0 | 0/11 n/a | 1/11: 0.03%, 0.02%, 1/1 | 2/11: 0.16%, 0.05%, 2/2 | 11/11: 0.11%, 0.04%, 11/11 | 11/11: 0.13%, 0.05%, 11/11 | 11/11: 0.26%, 0.05%, 11/11 |

- **150–300 kHz: the windowed metric applies in 270/296 rows, and all 270 PASS.** The maximum is 0.33% envelope and 0.08% of a period phase, against the 2% limits. **PASS.**
- The 26 rows that are not applicable at 150 kHz are mainly A0-incident A0/SH0 channels, whose slow packets do not end before the frame reflection.
- 50 kHz is never applicable and 100 kHz rarely, because the packets are too long even in this domain.
- Arrivals: 404/404 PASS, with the largest difference 0.028 T (limit 0.05 T). The Step 1 packet-rank flips do not recur.
- Full record, for information: the envelope difference is at most 0.33%.
- SH0 conversion (peak SH0 on the ring / incident peak):
  - S0 incident: 0.15–0.29;
  - A0 incident: 0.04–0.27;
  - Q5 2.5 and 2.0 agree to ≤ 0.002;
  - consistent with Step 1 (0.16–0.29 / 0.03–0.27).

### 5b. Redefined causality and pre-recess checks (bulk-P time, limit 1e-6 and finer < coarser), 5-cycle Hann

| check | below 1e-6 | finer < coarser | worst value (coarse / fine) | verdict |
|---|---|---|---|---|
| pre-recess defect − healthy (4 points × 2 modes × 6 frequencies) | 48/48 | 48/48 | 3.2e-8 / 1.9e-8 (S0, 300 kHz) | **PASS** |
| causality at ring points, healthy field (13 angles × 2 modes × 6 frequencies) | 156/156 | **126/156** | 6.3e-7 / 1.6e-7 (S0, 300 kHz, 180°) | **FAIL (sub-check)** |

- The finer < coarser comparison fails in the same places at every frequency:
  - S0 incidence at 0°, 15° and 30° (the ring points farthest from the source);
  - A0 incidence at 90° and 135°.
- There the fine mesh is 2–25% higher (for example S0, 300 kHz, 0°: 3.2e-9 coarse vs 3.8e-9 fine).
- Section 7 traces the cause.

### 5c. Redefined symmetry check (limit 1e-10), full width vs half model, S0, 19,213 steps

| quantity | value | verdict |
|---|---|---|
| mirror-pair asymmetry (u_x, −u_y, u_z) and u_y at the symmetry-plane probes, relative | 5.99e-12 | **PASS** |
| u_y at all symmetry-plane nodes at the final step, relative | 7.2e-12 | **PASS** |
| full-width model vs half model at the shared probes, relative | 8.4e-12 | **PASS** |

How the asymmetry grows with step count (the same in all three full-width runs):

| step | 1,000 | 5,000 | 10,000 | 19,213 |
|---|---|---|---|---|
| asymmetry | 2.4e-13 | 7.6e-13 | 2.5e-12 | 6.0e-12 |

- It grows roughly linearly, slightly faster: the log-log slope after step 1,000 is 1.33.
- That is about 3e-16 ≈ 1.4 eps of new asymmetry per step.

### 5d. Cause test 1 — burst bandwidth (5- vs 10-cycle Hann, existing Step 1 impulse responses)

The quantity is the pre-recess defect − healthy before the Step 1 group-velocity time t_first. The prediction uses:
- the exact Lamb wavenumbers k(f) (`traxis.dispersion`);
- the incident mode over the 25 mm to the rim, then the fastest scattered mode (S0) back to the probe;
- a flat scattering transfer;
- the spectrum truncated at the fundamental-mode limit (~478 kHz).

Ratios are the 5-cycle value divided by the 10-cycle value at x = 65 and 80 mm, all three Step 1 meshes. Values are maxima over the two probes, Q5-2.0.

| incident | f | max 5-cyc | max 10-cyc | measured shrink | predicted shrink |
|---|---|---|---|---|---|
| S0 | 50 kHz | 1.1e-6 | 3.3e-7 | 3.1–3.2× | 1.7× |
| S0 | 100 kHz | 2.8e-5 | 9.7e-6 | 2.6–2.9× | 2.6–3.0× |
| S0 | 150 kHz | 1.2e-4 | 3.0e-5 | 3.9–4.0× | 3.8–3.9× |
| S0 | 200 kHz | 5.7e-4 | 1.7e-4 | 3.3–3.7× | 4.0× |
| S0 | 250 kHz | 2.3e-3 | 5.1e-4 | 4.0–4.5× | 4.2–4.3× |
| S0 | 300 kHz | 5.1e-3 | 1.2e-3 | 4.1–4.3× | 3.8–3.9× |
| A0 | 50 kHz | 2.0e-3 | 4.5e-4 | 4.4–5.0× | 4.0× |
| A0 | 100 kHz | 3.1e-3 | 8.1e-4 | 3.9–5.0× | 3.9× |
| A0 | 150 kHz | 2.7e-3 | 7.2e-4 | 3.7–4.7× | 3.9× |
| A0 | 200 kHz | 1.9e-3 | 4.7e-4 | 4.0× | 3.9× |
| A0 | 250 kHz | 2.7e-3 | 6.5e-4 | 4.0–4.1× | 3.5–3.8× |
| A0 | 300 kHz | 6.9e-3 | 1.6e-3 | 4.2–4.4× | 4.0–4.3× |

- **The early difference shrinks as predicted** (within ~15% at 100–300 kHz), identically on all three meshes.
- At 250–300 kHz the predicted absolute levels also agree within about 2×.
- At 50 kHz (S0), the flat-transfer prediction overestimates the absolute level about 100×, because the real scattering is much weaker at low frequency. The predicted ratio does not apply there.
- **Confirmed: the Step 1 pre-arrival difference was the burst's bandwidth.**

### 5e. Cause test 2 — domain of dependence (bitwise)

**Method**
- Element-adjacency hops: from the source nodes to the nearest recess-element node is 13 hops; from the recess to each probe's support nodes is 5–11 hops.
- The bound is the sum, giving steps 18–24 (one hop per step).
- Runs: healthy and defect, 300 steps each, with each kernel.

| probe | hop bound (step) | deterministic: bitwise zero before the bound | deterministic: first nonzero step | atomic: first nonzero step (max rel. before the bound) |
|---|---|---|---|---|
| pre65-top / -bot | 23 / 24 | yes / yes | 115 / 126 | 12 / 16 (4e-18 / 1e-17) |
| pre70-top / -bot | 22 / 22 | yes / yes | 100 / 102 | 14 / 9 (8e-21 / 4e-21) |
| pre75-top / -bot | 19 / 20 | yes / yes | 76 / 83 | 13 / 10 (1e-24 / 6e-24) |
| pre80-top / -bot | 18 / 18 | yes / yes | 60 / 53 | 9 / 11 (3e-29 / 1e-28) |

- **With deterministic summation, defect − healthy is exactly zero (bitwise) before the bound at all 8 probes. PASS.**
- With the default atomic kernel it is not bitwise zero. The differences (≤ 1e-17 relative) appear as soon as the incident wave reaches the probe (steps 2–8), long before any recess information could. They are run-to-run rounding noise in the incident field, because healthy and defect are separate runs with differently ordered atomic sums. They are not a causality leak.
- The hop bound is far from tight: the first real difference appears at steps 53–126.

### 5f. Cause test 3 — rounding

| quantity | value |
|---|---|
| atomic kernel, run A vs run B, full width, 19,213 steps | 1.3e-14 relative (5.4e-15 at step 1,000) |
| deterministic kernel, run A vs run B (2,000 steps) | **bitwise identical** (max difference 0.0) |
| asymmetry: atomic A / atomic B / deterministic | 5.99e-12 / 5.99e-12 / 5.99e-12 |
| mesh: mirror-pair coordinate mismatch | ≤ 2.8e-17 m (19% of pairs bit-exact) |
| one stiffness application on a mirror-symmetric random field: asymmetry (atomic / deterministic) | 2.1e-13 / 2.5e-13 |
| same, with coordinates made exactly mirror-symmetric | 2.0e-13 / 2.5e-13 |

- **The asymmetry does NOT drop to ~1e-15 with deterministic summation.**
- The expected cause, nondeterministic atomic adds, is ruled out: run-to-run noise is 1.3e-14, about 500× smaller than the 6e-12 asymmetry.
- Mesh coordinate rounding is also ruled out: exact mirror coordinates change nothing.
- The remaining cause is ordinary floating-point rounding that differs between mirror-image elements:
  - an element and its mirror image do the same arithmetic in a different operation order, because their local node numbering is not mirrored;
  - each nodal sum gathers mirror-image element contributions in a different order;
  - a fixed summation order makes this reproducible but not symmetric.
- This adds about 1.4 eps per step, which accumulates (slope 1.33) to 6e-12 over 19,213 steps.
- Getting ~1e-15 would require mirror-consistent element numbering, or arithmetic in higher precision. Neither is needed at the 1e-10 limit.

## 6. Checks and tests

- `python -m unittest tests.test_recess_slab tests.test_sparse_pzt tests.test_pzt_aniso`: 7 tests, OK. This includes the new flat-interface / deterministic-kernel test.
- Deterministic vs atomic operator on a small mesh: 4.0e-17 relative.
- Defaults unchanged:
  - `interface_z=None` (warped) and `deterministic=False` in `recess_slab`;
  - `INTERFACE_Z=None` and `DETERMINISTIC=False` in `q5_recess_patch`;
  - Step 1 scripts and results are untouched.

## 7. Problems, surprises, limits, skips

**1. Causality finer < coarser fails at 30/156 ring points (5 angles × 6 frequencies).** Three diagnostics:
- **Time step:** ruled out. A rerun of coarse healthy at dt/2 (2 runs) changes these values by 0–25%, mostly < 3%.
- **Discrete source/probe support:** ruled out. The line source sits exactly on nodes (support x_max = 180.000 mm). Using the probes' interpolation support to set an earlier "discrete" bulk-P time does not remove the failures.
- **Time profile:** before 90% of t_P the fine mesh is 10–1000× below the coarse. The failing maxima sit in the last ~5% before t_P, at the wavefront.

**Cause, shown by a diagnostic with a smoother window (the metric keeps the Hann burst):**
- The Hann window's sidelobes decay only as f⁻³. At the front, the burst therefore carries spectral content up to frequencies neither mesh resolves, and the finer mesh passes slightly more of it.
- With a 5-cycle sin⁴-windowed burst (sidelobes ~ f⁻⁵):
  - the precursor falls 100–1000× (300 kHz, 0°: 9.5e-12 coarse / 3.4e-12 fine);
  - **finer < coarser holds at 151/156 points**;
  - of the other 5, 4 are at the FFT/roundoff floor (2e-16 to 8e-15) and 1 is a 0.4% tie at 4.8e-13.

**Reading:** the 1e-6 limit is met everywhere. The failing sub-check measures the unresolved tail of the Hann spectrum, not a mesh defect. I have not changed the check or its threshold; it is reported as a FAIL.

**2. Rounding hypothesis refuted.** The asymmetry is rounding, but not from atomics (5f). It still meets 1e-10 with 17× margin at 19,213 steps. Extrapolating the slope of 1.33, it would reach 1e-10 at about 160,000 steps. This matters only for much longer records, e.g. full-plate runs, which need ~1e5 steps.

**3. Domain size.** I used 340 × 340 mm instead of ~160 × 160 mm (reason in section 3). It is still small-test compliant.

**4. Windowed metric not applicable at 50–100 kHz.** It applies in only a few 100 kHz rows; the convergence evidence there is the full-record comparison (≤ 0.33%).

**5. SH0 conversion: the S0 and A0 channel ratios are not normalized comparably.** The A0-channel ratio for A0 incidence exceeds 1 because of the ring-channel definition. Only SH0 is reported, as in Step 1.

**6. Patch-filled vs plain-grid healthy plate (Step 1 result, recorded here as decided).** The difference is ≤ 1.0e-4 of the defect signal, so **one plain-grid healthy run can serve many defect runs**. This was measured on Q5-2.5, the small domain and the warped interface. It is assumed to carry over to the flat interface, since the flat interface only removes the patch-test residual.

**7. Not rerun:** Q4, as instructed.

## 8. Assumptions

- **Material:** aluminium values are the code defaults, not measured; c_L comes from them.
- **Bulk-P path:**
  - ring points: straight-line distance from the source line;
  - pre-recess points: source → nearest recess edge → probe.
- **Burst prediction model (5d):** flat scattering transfer, an S0 return path, and the spectrum truncated at the fundamental-mode limit. It is an order-of-magnitude and ratio model, not exact.
- **sin⁴ burst:** a diagnostic only; all pass/fail verdicts use the 5-cycle Hann burst.

## 9. Commit

`ecc2e33` (Step 1b code, results and this report).

## 10. Recommendation

- **Accept the recess patch.** The windowed Phase 2 verdict passes at 150–300 kHz: 270/270, max 0.33% envelope and 0.08% phase. The pre-recess bulk-P check, symmetry (1e-10) and bitwise domain of dependence all pass.
- **Record the causality finer < coarser sub-check as a known FAIL** caused by the Hann window's unresolved spectral tail (section 7, item 1). Two options:
  - (a) keep it as a FAIL and treat it as informational;
  - (b) evaluate this sub-check on a band-limited reference burst such as sin⁴, which passes 151/156, the rest at roundoff.

  The choice is yours; I have not changed the check.
- **For long full-plate runs, use `deterministic=True`** where bitwise reproducibility matters, e.g. defect−healthy differencing, at about +6% cost. It makes the defect − healthy difference exactly zero outside the recess's domain of dependence.

STOP — waiting for approval before Step 2 (2D free-edge reflection).

---

## Decisions after review (user, approved Step 1b)

1. **The ring-causality "finer < coarser" sub-check is recorded as FAIL (informational).** The supporting evidence is the sin⁴ diagnostic in section 7; the main 1e-6 limit passed at all 156 points.
2. **Burst for causality checks in all future steps (decided before their results):** the causality and "finer mesh smaller" checks use a band-limited reference burst (5-cycle sin⁴ window, same centre frequencies). Convergence verdicts still use the 5-cycle Hann burst.
3. **Kernel:** `deterministic=True` for all defect − healthy differencing in convergence runs.

## Pre-Step-2 confirmation: patch-filled vs plain-grid healthy, flat interface

Setup: Step 1 domain (180 × 90 mm), Q5-2.5, flat floor interface at z = 1.5 mm, deterministic kernel, same dt (7.807 ns), steps (19,213) and probes as Step 1. Code: `examples/q5_recess_flat_plain.py`; results: `docs/research-results/q5-recess-flat-plain/results.json`.

Two plain grids:
- **plain-flat** (new): plain grid with its layer interface at 1.5 mm;
- **plain-mid** (reused): the Step 1 plain runs, layer interface at T/2.

| run | DOFs | wall | peak RSS | lifetime | CuPy pool | device used |
|---|---|---|---|---|---|---|
| Q5-2.5 patch, healthy and defect × S0, A0 (4 runs) | 2,319,108 | 52–53 s | ≤ 0.79 GB | ≤ 0.80 GB | ≤ 0.33 GB | ≤ 1.45 GB |
| Q5-2.5 plain-flat, healthy × S0, A0 (2 runs) | 2,156,253 | 50 s | ≤ 0.77 GB | ≤ 0.80 GB | ≤ 0.31 GB | ≤ 1.44 GB |

| comparison (all ring channels, 50–300 kHz) | max / local defect signal | max / ring-maximum defect signal |
|---|---|---|
| patch-filled vs plain-flat | **1.03e-4** (S0 incidence, 300 kHz, S0 channel, 30°) | 5.95e-5 |
| patch-filled vs plain-mid | 1.06e-4 | 6.08e-5 |
| Step 1 (warped interface) vs plain-mid | 1.02e-4 | 5.87e-5 |

- **Result: ≈ 1e-4.** The worst point is 3% above the expected ≤ 1e-4, and only at 300 kHz.
- **Correction:** the Step 1 report rounded its value to "≤ 1.0e-4"; it was 1.016e-4.
- **The flat interface changes this number by under 4%.** The difference is therefore the discretization difference between the patch and the regular grid, not the warp.
- **Conclusion:** one plain-grid healthy run can serve many defect runs at a level of about 1e-4 of the local defect signal.
