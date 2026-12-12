# Q5 speedup test round (a)–(f): TEST ONLY, nothing adopted

## Goal
1. Push 6d66fb2 and 2564170. **Done in the previous round:** the remote is at `2564170`; re-verified this round, no merges.
2. Test six speed methods as off-by-default options or prototypes on the Step 5 layout and small domains, within the
   small-test limits, against the reference:
   - the reference is the consistent body mass, FP64, current code, deterministic host kernel;
   - per method and cumulatively, fixed criteria: envelope ≤ 0.1% per method and ≤ 0.3% in total, phase ≤ 0.002
     periods, packet-matched arrival ≤ 0.005 periods;
   - evaluated on defect, healthy and defect − healthy, every channel, all frequencies 50–300 kHz.
3. No defaults were changed, the qualified setup is unchanged, and there were no full-plate runs.

## What was built

| File | Contents |
|---|---|
| `traxis/q5_fast_ops.py` (new, test-only) | `FastPlateStorage`, `DeterministicBodyGroup`, `FastSlab.run_fused` (details below) |
| `tests/test_q5_fast_ops.py` (new) | 3 GPU tests on the small test layout: FP64 general path bitwise = production deterministic kernel; scale −1 exact; affine 1e-11; FP32 < 1e-5 and deterministic; deterministic body CG bitwise-repeatable and within 1e-12 of the atomic CG; `run_fused` bitwise = `run` and repeatable |
| `examples/q5_speedup_tests.py` (new) | Runs, bit check, profile, comparisons, patch-free slab (ME4/CD), mesh counts, projections. Criteria are fixed in its docstring |
| `docs/research-results/q5-speedup-tests/*.json` | bitcheck, profile, compare (all rows), slab_compare, meshcount, projections |

`traxis/q5_fast_ops.py` contains:
- **`FastPlateStorage`:** a deterministic plate kernel (element buffer plus fixed-order gather) with two options:
  - `affine`: the constant-geometry path;
  - `fp32`: FP32 element arithmetic and geometry, with FP64 state, FP64 nodal accumulation and FP64 PZT solves.

  With both options off it is bitwise equal to `DeterministicMappedStorage`.
- **`DeterministicBodyGroup`:** CG dot products as per-block partials plus one fixed-order reduction kernel, with no
  atomicAdd.
- **`FastSlab.run_fused`:**
  - plate kernel with scale −1 instead of `r *= −1`;
  - dashpot velocity formed only on the body DOFs;
  - r·D⁻¹, the CD update and the constraint mask in one pass, with the body DOFs overwritten in a second small pass;
  - device-resident probe and receiver indices.

Production and qualified modules are untouched. The only earlier change is the off-by-default
`build_body(body_mass='lumped')` from round (a).

## Configuration
- **Layout:** Step 5 coarse layout: 2.62M DOFs (2,616,768 plate plus 15,056 body), 300 × 60 mm half model with a
  30 mm frame. NCE51, 30 µm damped bond.
- **Runs:** dt 4.6124 ns, 23,849 steps (110 µs), CG (50, 64), damped-mass CG count automatic, residual check every
  1000 steps.
- **Reference:** C-D / C-H with consistent mass, recorded in round (a) with the same code path
  (`outputs/q5-speedup-a/*-consistent.npz`).
- **Comparison:** 5-cycle Hann bursts by exact convolution, (k+1)·dt labels, whole record.
  - 7 channels × 8 frequencies (50, 100, 150, 200, 250, 270, 285, 300 kHz) = 56 rows per comparison, **all judged**.
  - Envelope and phase from `mesh_pass_metrics.compare`; packet-matched arrival with rules 1 and 2, limit 0.005
    periods.
- **Process and limits:** each run was a fresh process in a detached queue window, with a free-RAM gate of 4 GB. All
  runs stayed below 10 min, 1.1 GB RAM and 1.8 GB VRAM (including display).

## Every run (measured, RTX 3060 Ti)

| Run | Body mass | Options | Steps | Wall | ms/step | Own stable dt | Damped-mass CG | Max residual | Peak RAM | Peak device |
|---|---|---|---|---|---|---|---|---|---|---|
| bitcheck (2 × 2 × 2000 steps) | both | det, fused vs unfused | 2000 | ~1.5 min | see (b) | – | – | – | < 2 GB | < 2 GB |
| profile | both | components | – | ~4 min | – | – | – | – | < 4 GB | < 3 GB |
| C-D / C-H / C-D rep b | consistent | det + fused | 23,849 | 274 / 276 / 275 s | 11.50 / 11.58 / 11.51 | 6.8160 ns | 66 | 6.6e-16 | 1.05 GB | 1.75 GB |
| C-D / C-H c (v1, tolerance 1e-12) | consistent | affine | 23,849 | 276 / 276 s | 11.55 / 11.55 | 6.8160 | 66 | 6.8e-16 | 1.07 | 1.73 |
| C-D / C-H c | consistent | affine | 23,849 | 269 / 272 s | 11.30 / 11.38 | 6.8160 | 66 | 6.5e-16 | 1.03 | 1.67 |
| C-D / C-H d | consistent | FP32 | 23,849 | 238 / 236 s | 9.96 / 9.88 | 6.8160 | 66 | 6.9e-16 | 1.07 | 1.72 |
| C-D / C-H / C-D rep ab | lumped | det + fused | 23,849 | 121 / 123 / 122 s | 5.08 / 5.15 / 5.11 | 6.9261 | 15 | 6.7e-16 | 0.99 | 1.66 |
| C-D / C-H abc (v1) | lumped | det + fused + affine | 23,849 | 115 / 116 s | 4.81 / 4.86 | 6.9261 | 15 | 6.7e-16 | 1.05 | 1.57 |
| C-D / C-H abc | lumped | det + fused + affine | 23,849 | 111 / 112 s | 4.65 / 4.69 | 6.9261 | 15 | 6.4e-16 | 0.97 | 1.53 |
| C-D / C-H abcd (v1) | lumped | all four | 23,849 | 79 / 80 s | 3.32 / 3.34 | 6.9261 | 15 | 7.0e-16 | 0.99 | 1.54 |
| C-D / C-H abcd | lumped | all four | 23,849 | 78 / 79 s | 3.29 / 3.30 | 6.9261 | 15 | 6.7e-16 | 0.99 | 1.51 |
| C-D ab-350 (350 µs) | lumped | det + fused | 75,882 | 389 s | 5.12 | 6.9261 | 15 | 6.7e-16 | 0.99 | 1.66 |
| C-D abd-350 (350 µs) | lumped | det + fused + FP32 | 75,882 | 255 s | 3.36 | 6.9261 | 15 | 7.0e-16 | 1.05 | 1.57 |
| slab ref: ME4 at dt0/2 (0.80M DOFs) | – | – | 151,764 | 285 s | 1.879 | host 21.47 ns | – | – | 0.8 GB | 1.6 GB |
| slab CD 1×, 2×, 3×, 4× | – | – | 75,882 / 37,941 / 25,294 / 18,971 | 75 / 37 / 25 / 19 s | 0.983 | – | – | – | 0.8 | 1.6 |
| slab ME4 1×, 2×, 3×, 4× | – | – | same | 143 / 71 / 48 / 36 s | 1.879 | – | – | – | 0.8 | 1.6 |
| meshcount (CPU) | – | – | – | ~2 min | – | – | – | – | < 3 GB | – |

Reference and (a) runs from round (a), same code and dt:

| Run | ms/step |
|---|---|
| C-D / C-H consistent | 11.82 / 11.85 |
| C-D / C-H lumped | 5.61 / 5.83 |

### Projection basis
Projections use the model T_step = B_cfg + p_cfg × plate DOFs:
- **B_cfg (body cost per step, fixed):**
  - the reference value, 8.453 ms, comes from the speed investigation's instrumented step;
  - the lumped and deterministic-CG changes come from measured layout step differences.
- **p_cfg:** each config's measured layout ms/step minus B_cfg, divided by the layout plate DOFs.
- **8-PZT bodies:** B_cfg scaled by the measured 16-half / 2-half body-group micro-timing ratio: 6.9 (consistent),
  5.1 (lumped).
- **Check against full-plate measurements:**

  | Run | Projected | Measured |
  |---|---|---|
  | full-plate reference | 30.1 ms/step | 30.71 ms/step |
  | full-plate lumped (a) | 24.0 ms/step | 24.5 ms/step (partial run, stopped at 66%) |

- **8-PZT full model:** 33.9M plate DOFs (estimated from the half-plate pieces: 2 × plate + 16 half-PZT and 2
  half-recess increments). 97.8% of the cells are constant-geometry cells; 98.7% in the coarse half plate.
- **H100 (SXM; roofline projection, not measured):**
  - plate kernel from a bytes/flop model at 70% of 3.35 TB/s;
  - other plate-proportional passes and the body bandwidth part × 0.137 (bandwidth ratio);
  - body latency floor unchanged; CPU enqueue floor 1.07 ms (0.95 ms fused, estimated).
- **Run length:** 75,892 steps (350 µs).

**All full-plate, 8-PZT and H100 numbers below are projections; layout numbers are measured.**

## Results per method

In the accuracy tables, each cell gives the worst value over the 56 rows and the row where it occurs (channel,
frequency).

### (a) Diagonal (GLL-lumped) PZT mass: **PASS**
**What it is:** M_ii = ρ Σ w·det J at the GLL nodes. Tested in round (a); re-judged here with all frequencies
50–300 kHz.

| vs reference | Envelope (≤ 1e-3) | Phase (≤ 2e-3 periods) | Packet arrival (≤ 5e-3 periods) |
|---|---|---|---|
| Defect | 2.2e-6 (S0 pre x=100, 50 kHz) | 2.4e-7 (S0 pre x=100, 50) | 6.8e-7 (S0 side, 285) |
| Healthy | 2.2e-6 (S0 side, 100) | 4.5e-7 (S0 side, 50) | 5.7e-8 (A0 post, 50) |
| Defect − healthy | 7.7e-6 (S0 side, 100) | 9.7e-7 (S0 side, 100) | 1.5e-6 (A0 pre, 50) |

No packets were unpaired. Rule 2 (ambiguous split) was triggered in 20 / 12 / 24 rows.

- **Time per step (layout):** 5.61–5.83 ms vs 11.82–11.85 ms, ×2.07.
- **Stable step:** 6.926 ns vs 6.816 ns.
- **Projected run times:**

  | | 3060 Ti | H100 |
  |---|---|---|
  | Full-plate coarse half | 30.4 min (ref 38.1) | 3.8 min (ref 5.2) |
  | 8-PZT full model | 70.3 min (ref 129) | 7.8 min (ref 16.2) |

- **Memory:** body group 238 → 139 MB per 2 half bodies; 1.90 → 1.11 GB for 16 half bodies.
- **Risk:** the full-plate pair was not completed (stopped at 66% on your instruction).

### (b) Bit-identical fusion plus deterministic CG dot products: **PASS**
**How it was tested:**
- unit tests;
- layout bitcheck: fused vs unfused, both with deterministic CG, 2000 steps, consistent and lumped;
- full runs vs reference;
- one repeat run each for b and ab.

**Bit-identical:**
- fused = unfused **bitwise** on every record and on the final state (after normalising signed zeros), consistent and
  lumped;
- **run-to-run bit-reproducible: YES:** C-D-b = C-D-b-rep and C-D-ab = C-D-ab-rep, bitwise over the whole record;
- for comparison, the atomic path differs by 2.5e-13 (consistent) and 1.1e-13 (lumped) of peak between repeats.

| vs reference | Envelope | Phase | Packet arrival |
|---|---|---|---|
| Defect | 7.4e-13 (S0 post, 50) | 1.0e-13 | 8.3e-12 |
| Healthy | 6.1e-13 (S0 post, 50) | 6.8e-14 | 3.7e-12 |
| Defect − healthy | 6.1e-12 (A0 pre, 50) | 6.0e-13 | 4.0e-12 |

The differences are the reference's own atomic-ordering roundoff.

**Cost:**

| Effect | Consistent body | Lumped body |
|---|---|---|
| Deterministic CG (measured) | +0.46 ms/step | +0.23 ms/step |
| Fusion (measured) | −0.95 ms/step | −0.88 ms/step |

- **Time per step (layout):** 11.50–11.58 ms (×1.03 alone).
- **Projected run times:**

  | | 3060 Ti | H100 |
  |---|---|---|
  | Full-plate coarse half | 32.5 min (×1.17; the fusion saving is plate-proportional) | 4.5 min |
  | 8-PZT full model | 121 min | 15.2 min |

- **Memory:** +1 partial-sum buffer (≈ 0.15 MB).
- **Risks:**
  - `run_fused` covers circuit = None and energy off only;
  - it requires a unique body DOF map, which is checked;
  - the H100 enqueue saving is an estimate.

### (c) Constant-geometry fast path: **PASS**
**How it was tested:**
- axis-aligned constant-geometry cells read one (jx, jy, jz, det) row per class instead of a 3×3 inverse Jacobian and a
  weight per GLL point; geometry is stored only for the remaining cells;
- **first version (v1)** classified with tolerance 1e-12, which rejected about 3000 true boxes because their computed
  det varies by 1.0–1.4e-12. That version used 43.6% of cells and passed (envelope ≤ 2.5e-12);
- **fixed version:** tolerance 1e-10, 92.9% of layout cells (5–6 classes). v1 results are kept as `*-v1`.

| vs reference | Envelope | Phase | Packet arrival |
|---|---|---|---|
| Defect | 5.0e-12 (receiver voltage, 285) | 8.4e-13 | 2.3e-11 |
| Healthy | 3.5e-12 (A0 post, 300) | 1.0e-12 | 9.3e-12 |
| Defect − healthy | 5.5e-12 (A0 pre, 50) | 2.5e-12 | 1.5e-11 |

- **Time per step (layout):** 11.30–11.38 ms (×1.04 alone).
- **Projected run times:**

  | | 3060 Ti | H100 |
  |---|---|---|
  | Full-plate coarse half | 34.1 min (×1.12) | 4.7 min (×1.11) |
  | 8-PZT full model | 121 min | 15.2 min |

- **Memory:**
  - layout plate storage 160 → 62 MB (−61%);
  - projected full plate 2.91 → 2.26 GB;
  - projected 8-PZT 7.30 → 5.98 GB.
- **Risk:** roundoff-level only. Cells are recognised by exact geometry, so a non-box cell is never treated as a box.

### (d) FP32 plate kernel (FP64 state, accumulation and PZT solves): **PASS**

| vs reference | Envelope | Phase | Packet arrival |
|---|---|---|---|
| Defect | 1.7e-6 (A0 pre, 50) | 3.3e-7 (receiver voltage, 285) | 7.6e-7 (S0 side, 250) |
| Healthy | 3.2e-6 (S0 pre, 50) | 4.0e-7 (S0 pre, 50) | 6.8e-7 (S0 post, 50) |
| Defect − healthy | 1.0e-5 (S0 pre, 50) | 1.6e-6 (S0 pre, 50) | 4.2e-4 (S0 post, 50) |

**350 µs error growth** (defect, layout, FP32 stack vs the same stack in FP64, all 56 rows; lumped body because a
350 µs consistent reference would take about 15 min, above the limit):

| Window end | 110 µs | 230 µs | 350 µs |
|---|---|---|---|
| Worst envelope | 1.9e-6 | 2.3e-6 | 2.4e-6 |
| Worst phase | 3.2e-7 | 4.8e-7 | 5.1e-7 |
| Worst arrival | 2.1e-6 | 2.1e-6 | 2.1e-6 |

- **No error growth over the record.**
- The 110 µs window shows 4 rows (at 50/100 kHz) with no complete packet inside the window, so their arrival is
  undefined; envelope and phase for those rows are ~1e-6.
- The 230 and 350 µs windows pass all rows.

**Speed and memory:**
- **Time per step (layout):** 9.88–9.96 ms (×1.19 alone). Plate kernel micro: 2.20 → 0.54 ms.
- **Projected run times:**

  | | 3060 Ti | H100 |
  |---|---|---|
  | Full-plate coarse half | 22.6 min (×1.69) | 4.8 min (×1.08; memory-bound, so FP32 compute brings little) |
  | 8-PZT full model | 97.9 min | 15.4 min |

- **Memory:** plate storage 160 → 107 MB on the layout; projected full plate 2.56 GB.

**Risks:**
- The FP32 noise is the largest of the four methods, though still 60× (envelope) and 12× (arrival) inside the
  limits. The worst value is in defect − healthy at 50 kHz, where the D−H signal is weakest.
- The FP64-era roundoff thresholds (same-mesh noise floor, energy drift, reciprocity at 1e-6) were not re-run for FP32.

### (e) LTS + ME4: prototype NOT built; ME4 vs CD time error measured; LTS speed projected
**Why no prototype.** A minimal LTS prototype would fit the run limits on the layout. I did not build it in this
round:
- a correct one needs a stable local-time-stepping interface scheme (for example local leap-frog) around the patch,
  recess and body region;
- the damped frame and the coupled bodies must be handled at that interface;
- that is a separate, substantial implementation.

This departs from your preference to build it if it fits. I measured the scheme error instead.

**Measured** on a patch-free uniform slab:
- setup: 150 × 40 mm half model, h 2.5 mm, 0.80M DOFs, free edges, undamped;
- source: z impulse as an initial velocity, 5th-order Taylor start;
- 350 µs, 8 channels (S0/A0 at 4 distances) × 8 frequencies, bursts compared on a common 12·dt0 grid;
- "exact" = ME4 at dt0/2. dt0 = 4.6124 ns; host stable dt 21.47 ns; ME4 stable to √3 × that.

| Scheme, step | vs exact: envelope / phase / arrival | vs reference scheme (CD at dt0): envelope / phase / arrival | Verdict vs reference |
|---|---|---|---|
| CD 1× (reference scheme) | 3.2e-4 / 2.2e-4 / 1.2e-3 | – | – |
| CD 2× | 1.3e-3 / 8.9e-4 / 4.9e-3 | 9.7e-4 / 6.7e-4 / 3.6e-3 | pass, marginal |
| CD 3× | 2.9e-3 / 2.0e-3 / 1.1e-2 | 2.6e-3 / 1.8e-3 / 9.7e-3, 2 unpaired | FAIL |
| CD 4× | 5.1e-3 / 3.6e-3 / 2.0e-2 | 4.8e-3 / 3.3e-3 / 1.9e-2, 2 unpaired | FAIL |
| ME4 1× | 2.7e-7 / 4.4e-8 / 5.8e-7 | 3.2e-4 / 2.2e-4 / 1.2e-3 | pass |
| ME4 2× | 1.0e-6 / 1.7e-7 / 3.1e-6 | 3.2e-4 / 2.2e-4 / 1.2e-3 | pass |
| ME4 3× | 3.9e-5 / 3.9e-6 / 4.5e-4 | 3.2e-4 / 2.2e-4 / 1.2e-3 | pass |
| ME4 4× | 8.4e-5 / 8.5e-6 / 1.2e-3 | 3.2e-4 / 2.2e-4 / 1.2e-3 | pass |

Worst rows: CD at S0 x=50–110 mm, 300 kHz; ME4 at A0 x=50 mm, 250–300 kHz.

- **ME4 is essentially exact up to 4×.** Its difference from the reference equals **the reference's own CD time error**
  (0.032% envelope, 1.2e-3 periods arrival at 350 µs). It would therefore cost about 0.03% of the 0.3% budget, while
  being more accurate than the reference.
- **Cost (measured):** an ME4 step costs ×1.91 a CD step (two operator applications).

**Projected LTS speedup** on top of the a+b+c+d stack (bulk at m·dt, patch region (8.5% of plate cost) plus bodies at
dt0, +5% interface overhead):

| Bulk/patch step ratio | 3060 Ti full plate | 3060 Ti 8-PZT | H100 full plate | H100 8-PZT |
|---|---|---|---|---|
| ME4 2× | ×0.99 | ×1.00 | ×1.00 | ×1.00 |
| ME4 3× | ×1.22 | ×1.13 | ×1.11 | ×1.11 |
| ME4 4× | ×1.38 | ×1.22 | ×1.18 | ×1.18 |
| CD 2× (for comparison) | ×1.36 | ×1.21 | ×1.17 | ×1.17 |
| CD 3×, 4× | ×1.57, ×1.70 | ×1.31, ×1.37 | ×1.25, ×1.30 | ×1.24, ×1.29 |

CD 3× and 4× fail the accuracy criteria.

- **Measured:** scheme errors, the ME4/CD cost ratio, and the per-step times.
- **Estimated:** patch fraction, interface overhead, interface error (not measured), and the projected speedups.

**Risks:**
- interface stability and accuracy are unmeasured;
- the bodies stay at dt0, so the gain is capped by the body and patch cost.

### (f) Report only: shorter record and coarser mesh for 50–150 kHz

**Shorter record (200 µs instead of 350 µs):**
- **Speed:** 0.571 of the steps, ×1.75 on every configuration.
- **What is lost:** measured on the reference full-plate C-D/C-H bursts, 11 channels × 8 frequencies.

  | Signal | Band-limited energy after 200 µs, median | Worst case |
  |---|---|---|
  | Healthy | **46%** | 90% (A0 beyond x=420, 50 kHz) |
  | Defect − healthy | **63%** | 99.5% (A0 side, 50 kHz) |

  Most of the defect-scattered signal at the side and far probes, and the edge-reflected paths, arrive after 200 µs.

**Coarser mesh for 50–150 kHz:**
- **Wavelengths:** A0 λ is 12.2 mm at 150 kHz vs 7.6 mm at 300 kHz (S0: 35.6 vs 17.6 mm).
- **Mesh:** keeping points per A0 wavelength gives h ≈ 4.0 mm instead of 2.5 mm, so bulk DOFs × 0.39 (in-plane).
- **Unchanged:** patches, bodies and the coupled time step, which is set by the patches and bodies.
- **Projected speedup (3060 Ti full plate):**

  | Base | Speedup |
  |---|---|
  | Reference | ×1.79 |
  | ab | ×2.13 |
  | abcd | ×1.66 (the bodies dominate more) |

- **What is lost:**
  - all content above 150 kHz, including the 150–300 kHz rows of every current criterion;
  - sensitivity to smaller defects (A0 λ/2 ≈ 6 mm vs 3.8 mm);
  - the coarse/fine convergence qualification, which would have to be redone for the new band and mesh.

## Cumulative table (stacked in order a → e; every stage passing)

| Stack | Worst envelope (D / H / D−H) | Worst phase | Worst packet arrival | Layout ms/step, measured (speedup) | Full plate 3060 Ti | 8-PZT 3060 Ti | Full plate H100 | 8-PZT H100 |
|---|---|---|---|---|---|---|---|---|
| reference | – | – | – | 11.84 (×1) | 38.1 min | 129 min | 5.2 min | 16.2 min |
| a | 2.2e-6 / 2.2e-6 / 7.7e-6 | 9.7e-7 | 1.5e-6 | 5.72 (×2.07) | 30.4 min (×1.25) | 70.3 (×1.84) | 3.8 (×1.38) | 7.8 (×2.09) |
| a+b | 2.2e-6 / 2.2e-6 / 7.7e-6 | 9.7e-7 | 1.5e-6 | 5.12 (×2.31) | 23.9 (×1.59) | 58.2 (×2.22) | 3.0 (×1.74) | 6.2 (×2.61) |
| a+b+c | 2.2e-6 / 2.2e-6 / 7.7e-6 | 9.7e-7 | 1.5e-6 | 4.67 (×2.54) | 20.3 (×1.88) | 50.9 (×2.54) | 2.5 (×2.05) | 5.3 (×3.08) |
| **a+b+c+d** | 3.4e-6 / 2.2e-6 / **1.7e-5** | 2.8e-6 | 2.8e-4 (A0 pre, 50 kHz, D−H) | **3.29 (×3.60)** | **9.1 (×4.17)** | **28.3 (×4.56)** | 2.5 (×2.05) | 5.3 (×3.08) |
| + e (LTS-ME4 4×; **not built, estimate**) | + ~3.2e-4 (the reference's own CD time error; slab, measured) | + ~2.2e-4 | + ~1.2e-3 | – | ≈ 6.6 (≈ ×5.8) | ≈ 23 (≈ ×5.6) | ≈ 2.1 (≈ ×2.4) | ≈ 4.5 (≈ ×3.6) |

How to read it:
- The error values are measured on the layout against the reference.
- b and c add only roundoff (~1e-12), so their rows repeat a's errors.
- The ab/abc/abcd error budget column is checked against the 0.3% stack limit. All stages pass all three limits on all
  3 × 56 rows.

**Best combination within the 0.3% budget (measured): a + b + c + d.**
- Worst error: 0.0017% envelope (D−H), 2.8e-6 periods phase, 2.8e-4 periods arrival.
- Speedup: **×3.60 measured on the layout**; projected ×4.2 (full-plate coarse half, 3060 Ti: 38 → 9.1 min per run) and
  ×4.6 (8-PZT, 129 → 28 min).
- H100: ×2.0–3.1, projected. FP32 brings little there once the constant-geometry path is in, because the kernel is
  memory-bound.
- **Memory:** a+b+c+d also cuts projected device memory:

  | Model | Reference | a+b+c+d |
  |---|---|---|
  | Full plate | 2.91 GB | 2.14 GB |
  | 8-PZT | 7.30 GB (does not fit an 8 GB card with ~0.9 GB display) | 5.15 GB (+0.9 GB display: fits 8 GB, but above the 6 GB small-test limit) |

- Adding (e) LTS-ME4 at 4× would likely stay inside the budget (≈ 0.03% added) for another ×1.2–1.4, but it is not
  built or verified.

## Tests
- `tests.test_q5_fast_ops`: 3/3 pass (new).
- With `test_pzt_lumped`, `test_sparse_pzt`, `test_layout_slab` and `test_packet_arrival`: 18/18 pass.
- Bitcheck on the layout: fused = unfused bitwise (consistent and lumped). Repeat runs bitwise identical (b, ab).

## Problems
1. **Constant-geometry classification (fixed, re-run):** the 1e-12 tolerance rejected half the true box cells (computed
   det roundoff of 1.0–1.4e-12). Fixed at 1e-10; v1 runs kept and reported.
2. **Micro-benchmark outlier:** the first-timed body graph (atomic consistent stiffness, 4.1 ms vs 1.5 ms) was a
   clock-ramp outlier, as in the speed investigation. A first projection model built on micro-timings was therefore
   inconsistent (1.8× below the measured full plate). It was replaced by the run-based model, which matches the
   full-plate measurements within 2%.
3. **Mesh-count script:** an array-shape bug, fixed. The mesh-based box count agrees with the GPU classification on the
   layout (5,662 cells).
4. **Logging:** PowerShell Tee writes UTF-16; the monitor was switched to decoded polling.
5. **Arrival windows:** packet-arrival windows ending at 110 µs leave some 50–100 kHz rows without a complete packet
   (arrival undefined; envelope and phase ~1e-6 to 1e-11). Judged results use the whole record.

## Assumptions
- **(d) 350 µs test:** FP32 vs FP64 on the same lumped/deterministic/fused stack (layout, defect). The consistent
  reference at 350 µs would exceed 10 min.
- **(e) slab:** patch-free, undamped, IVP start. LTS patch fraction (8.5%) and interface overhead (5%) are estimates;
  the interface error is not measured.
- **8-PZT model:** composed from half-plate pieces, with non-overlapping patches and the same dt and record length.
  Body scaling is from 16 half bodies.
- **H100:** SXM roofline as stated. Body latency as on the 3060 Ti; CPU enqueue floor 1.07 / 0.95 ms.

## Commit
See the commit that adds this file (hash recorded in the following commit). Not pushed. Nothing adopted.

## Recommendation (for your decision; nothing adopted)
- **a + b + c + d** is the best measured combination inside the budget: ×3.6 on the layout, about ×4.2 projected on the
  full plate on the 3060 Ti. Before any adoption it would need:
  - one coarse full-plate pair against C-D/C-H (about 9 min per run projected);
  - for FP32, your decision on the FP64-era roundoff checks (same-mesh noise floor, energy drift, reciprocity).
- **(e):** if pursued, build the LTS prototype on the layout next. ME4 at 3–4× is accurate enough; the projected gain
  is ×1.2–1.4 on top of the stack.
- **(f):** a 200 µs record loses about half of the healthy energy and about 63% of the defect signal energy. Not
  recommended without a new acquisition design.
- **Side finding:** the lumped damped-mass CG is dominated by the warp-per-row SpMV on 1–2-nonzero rows (5.8 ms for
  8-PZT size). A row-per-thread kernel would cut most of it (not tested).
