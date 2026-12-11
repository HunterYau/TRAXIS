# Q5 speed investigation (report only)

## Goal
Find where the time goes in one coarse Step 5 layout run and estimate the possible gains:
- profile the step and the setup;
- the constant-geometry fast path;
- batching several runs in one time loop (bitwise-equivalent per run);
- kernel fusion and setup caching;
- for later, because they affect accuracy: local time stepping (LTS) and FP32 for the plate.

**No change to the qualified setup or to any production module.** All prototypes are in the new script
`examples/q5_speed_profile.py` and were only benchmarked against the production kernels.

## What was built
`examples/q5_speed_profile.py` has these subcommands:

| subcommand | what it does |
|---|---|
| `setup` | setup-time breakdown |
| `steps` | instrumented copy of `SparseCoupledSlab.run`: per-section GPU time (CUDA events) and CPU enqueue time; the production `run()` gives the uninstrumented total |
| `micro` | isolated throughput: copy bandwidth, FP64/FP32 peak, plate kernel, body graphs, launch latency |
| `proto` | prototype kernels: constant-geometry path, FP32-geometry, FP32 arithmetic, batched deterministic multi-field kernel |
| `spmm` | multi-RHS CSR SpMM for the body CG; stable step of uniform-grid-only slabs |
| `dtrun` / `dtana` | step-size sensitivity: C-D and C-H rerun at 0.9 × their own coupled step, compared on bursts |

- Nsight is not installed, so all timings come from CUDA events and isolated benchmarks.
- CuPy's curand DLL is missing, so random test vectors come from NumPy.

## Configuration
- Case: Step 5 **C-D** (coarse 2.5 mm, defect), 2,631,824 DOFs: plate 2,616,768 and 15,056 free body DOFs in two half PZT
  bodies (body system 18,820 DOFs including tied host entries). NCE51, 30 µm damped bond, frame, CG 50/64 (damped mass CG 66), `residual_check_every=1000`.
- dt 4.6124 ns, as in Step 5.
- The profile drive is a 300 kHz Hann burst. It is used for timing only; no response is analysed.
- GPU: RTX 3060 Ti. Measured: copy bandwidth 410 GB/s (spec 448), FP64 FMA peak 247 GFLOP/s, FP32 15.9 TFLOP/s.
- Kernel launch: 6.2 µs GPU, 5.8 µs CPU. One CuPy elementwise operation costs 11.7 µs of CPU time.

## Runs

| run | DOFs | dt | steps | wall | peak RAM | peak device |
|---|---|---|---|---|---|---|
| setup profile | 2.63 M | 4.6124 ns | — | 11.0 s setup | 1.07 GB | 1.74 GB |
| step profile (production run ×2, instrumented, idle-GPU probe) | 2.63 M | 4.6124 ns | 4 × 1000 | 11.46 ms/step | 1.03 GB | 1.77 GB |
| micro | 2.63 M | — | — | < 2 min | not monitored (same build + 0.6 GB test arrays) | not monitored |
| proto | 2.63 M | — | — | < 3 min | 1.99 GB | 2.43 GB |
| spmm (+ two 40 × 20 mm uniform slabs) | 2.63 M | — | — | < 2 min | not monitored | not monitored |
| dtrun C-D | 2.63 M | 6.1344 ns (own limit, policy raise) | 17,932 | 208 s | 1.01 GB | 1.78 GB |
| dtrun C-H | 2.63 M | 6.1344 ns | 17,932 | 211 s | ≈ 1.0 GB | ≈ 1.8 GB |

- Every run was under 10 min, 6 GB RAM and 6 GB VRAM.
- Max CG residual in the dt runs was ≤ 6.4e-16.

## Results

### 1. Profile of one coarse step (11.5 ms; production `run()` 11.46 ms/step)

| section | GPU ms/step | share | CPU enqueue on an idle GPU, ms |
|---|---|---|---|
| plate stiffness kernel (`fill` + mapped kernel) | 2.124 | 18.4% | 0.159 |
| **PZT body: mass solve** (damped CG, 66 iterations) | **6.782** | **58.9%** | 0.094 |
| **PZT body: stiffness** (potential CG 50 + K, B, G) | **1.274** | **11.1%** | 0.246 |
| bond dashpot (full-vector (u − uo)/dt, then gather) | 0.397 | 3.4% | 0.131 |
| other vector ops (r *= −1, r·D⁻¹, CD update, keep) | 0.715 | 6.2% | 0.050 |
| recording (3 probe gathers, receiver voltages) | 0.201 | 1.7% | 0.330 |
| force, residual check | 0.021 | 0.2% | 0.060 |
| **total** | **11.51** | | **1.07** |

- **The PZT bodies take 70% of the step;** the plate takes 25%. The run is GPU-bound: enqueuing a step costs
  1.07 ms of CPU time against 11.5 ms of GPU time.
- **Body mass CG** is bandwidth-bound:
  - each iteration streams the consistent mass matrix A_c (2.76 M nonzeros, 33 MB);
  - that is 66 × 94 µs = 6.2 ms per step, about 350 GB/s or 85% of copy bandwidth;
  - the CG vector kernels add ≈ 0.6 ms.
- **Potential CG** (D: 237 k nonzeros, 2.8 MB, L2-resident) is latency-bound: 50 × 3 launches.
- **The body cost is fixed per step** and does not grow with the plate.
  - Fine mesh: ≈ 14.2 ms per step, derived from the F-D wall time.
  - The plate-proportional cost is 1.223 ms per million DOFs per step.
- **Plate kernel:**
  - **FP64-compute-bound:** 401 FLOP per GLL point → 254 GFLOP/s ≈ 100% of the measured FP64 peak.
  - **Memory:** it moves only 93 GB/s of its minimum traffic (194 MB per application), 23% of peak.
  - Isolated it takes 2.08 ms (atomic) and 2.30 ms (deterministic, +11%). One early isolated reading of 3.7 ms was
    a clock-state outlier; repeated rounds give 2.06–2.09 ms.
- **Achieved bandwidth:** one figure for the whole step would mix compute-bound and bandwidth-bound sections, so it is
  given by section:

  | section | achieved |
  |---|---|
  | body SpMV | ~85% of copy bandwidth |
  | elementwise vector passes | 70–95% (CD update 391 GB/s) |
  | plate kernel | 23% (compute-bound) |

- **Run-to-run non-determinism source:** the body CG dot products reduce with `atomicAdd`. This confirms
  prerequisite P1 in the plan.

**Setup (11.0 s per run):**

| step | seconds |
|---|---|
| mesh build | 0.90 |
| host operator (geometry 0.60, upload, 150 power iterations ≈ 0.37) | 1.26 |
| 2 PZT bodies (assembly, potential factor) | 1.65 |
| SparseCoupledSlab (CSR upload, graph capture) | 0.24 |
| **coupled step (200 + 400 coupled power iterations)** | **6.62** |
| damped-mass CG count + graph | 0.30 |

Kernels are compiled once and cached on disk by CuPy.

### 2. Constant-geometry fast path for uniform cells: **not present**
- The production kernel reads a full 3 × 3 inverse Jacobian and a volume weight at every GLL point of every element
  (84 B per GLL point with the index). This is 57% of its minimum memory traffic.
- In the coarse layout, 43.6% of the elements are uniform axis-aligned cells (4 geometry classes).
- **Prototype** (`affine` kernel): diagonal inverse Jacobian and det per class; weights from the 1-D GLL weights.
  - Error vs production: 4e-13 relative (roundoff).
  - Uniform cells: 0.86 → 0.69 ms (×1.25). Whole kernel on this layout: ×1.14.

| | 3060 Ti (measured kernel ratio) | H100 (projected: memory-bound) |
|---|---|---|
| plate kernel, full plate (≈ 91.5% uniform cells) | ×1.22 | ≈ ×1.8–2 (geometry traffic −85%) |
| whole step, full-plate coarse half | **×1.09** | ≈ ×1.2–1.3 |

- It is not bitwise identical to the current path (roundoff-level, 1e-13).

### 3. Batching several runs in one time loop

**Plate kernel, batched, deterministic:** geometry is read once and B fields are applied in sequence. The per-field
code is the production code, textually derived from it.
- **Bitwise equal to the production deterministic kernel for every field at B = 1, 2, 4, 8.**
- Per-field time ×0.99–0.995 on the 3060 Ti: **no gain**, because the kernel is FP64-compute-bound.
- On a memory-bound H100 it saves the geometry traffic. Projected per-field gain:

  | B | 2 | 8 |
  |---|---|---|
  | per-field gain | ≈ ×1.4 | ≈ ×2 |

**Body CG with B right-hand sides** (CSR SpMM, warp per row; the matrix is read once):
- **Bitwise equal per right-hand side** to the production `csr_dot`.
- Per-RHS speedups (interleaved or separate vector layout, same result):

  | matrix | B = 2 | B = 4 | B = 8 |
  |---|---|---|---|
  | A_c | ×1.25 | ×1.50 | ×1.06 (register/gather limited) |
  | K | ×1.55 | ×1.66 | — |
  | D | ×1.16 | ×1.29 | — |

- CG vector ops and launches are amortized about B× (estimated).
- **Bitwise caveat:** batched CG is bitwise-equivalent to a single run only once the CG reductions are deterministic
  (P1). The current single run is not reproducible with itself.

**Defect + healthy** in one loop:
- All elements except the 182 recess elements and both PZT bodies are identical, so the body solves batch exactly.
- Per-field element masks, D⁻¹/keep vectors and deterministic gather lists are needed.
- **Transmitter excitations** (2/4/8 actuators, same operator) are plain multi-RHS.

| estimated time per run | B = 2 | B = 4 |
|---|---|---|
| coarse Step 5 layout, 3060 Ti | ×1.20 | ×1.36 |
| full-plate coarse half, 3060 Ti | ×1.07 | ×1.1 |
| full plate, H100 (projected) | ≈ ×1.3–1.4 | ≈ ×1.5–1.8 |

**Memory per extra run:**
- Measured: kernel fields + deterministic contributions = 27.9 B/DOF.
- Estimated: time-loop state (u, uo, r, a, temporaries) ≈ 48 B/DOF.
- **≈ 76 B/DOF per extra run**:

  | model | extra memory per run |
  |---|---|
  | coarse layout | +0.2 GB |
  | full-plate coarse half | +1.3 GB |
  | full-plate fine half | +2.0 GB |

- Bodies: ≈ +2 MB per extra right-hand side.
- The shared operator and geometry are paid once.

### 4. Kernel fusion and setup caching

**Fusion that keeps results bitwise identical** (same expressions, fewer passes):

| change | saving |
|---|---|
| plate kernel scale −1 instead of `r *= -1` (exact negation) | 0.10 ms |
| gather u, uo to the 18.8 k body DOFs before (u − uo)/dt, instead of two full-vector passes | 0.38 ms |
| fuse r·D⁻¹ + CD update + keep into one pass (7 vectors instead of 11) | 0.25 ms |
| **total** | **0.73 ms** |

- Coarse layout: ×1.07. Full-plate coarse half (plate-proportional): **×1.19**.
- The bitwise property of the fused elementwise kernel must be checked, because of FMA contraction.

**Other fusion:**
- **CG fusion** (cg_a/cg_b folded into the SpMV, or one persistent kernel per solve) saves about 230 launches,
  ≈ 0.5–0.7 ms per step. It changes the reduction order, so it is not bitwise identical to today's path, which is
  itself non-deterministic.
- **A whole-step CUDA graph** removes the 1.07 ms/step CPU enqueue. There is no gain on the 3060 Ti (GPU-bound). On
  the H100 it matters, because the GPU step is projected at ~3 ms. It needs device-resident probe and receiver index
  arrays: the current `volt[k] = ...[rec]` copies the Python list to the device every step.

**The biggest lever, outside the question:** a matrix-free (sum-factorized) body operator.
- It would replace the 33 MB consistent-mass CSR and the 99 MB K CSR.
- Estimated body mass solve: 6.8 → ~1 ms (latency-bound).
- Speedups: coarse layout ×1.8; full-plate coarse half ×1.2.
- It is mathematically identical, with roundoff-level (not bitwise) differences.

**Setup caching:**
- Cacheable without a policy change: mesh, geometry, bodies, CG counts ≈ 3.5 s of 11.0 s. That is 1.2% of a 276 s
  Step 5 run and ≈ 1% of a full-plate run (projected setup ≈ 35 s vs ≈ 36 min).
- Caching the coupled-step result (6.6 s) would conflict with "every run computes its own coupled step" unless it
  is keyed on an operator hash; that is your decision.
- **Not worth it for the convergence runs.** It only matters for data generation that reuses one mesh.

### 5. Accuracy-affecting options (for later)

**Local time stepping:**
- Uniform-grid-only stable step: **20.7 ns (2.5 mm), 18.9 ns (2.0 mm)**. Coupled steps with patches and bodies:
  6.82 / 5.12 ns.
- So the patches and PZT bodies force a 3–3.7× smaller step.
- Bodies sit inside the fine-step region, so their cost per unit time does not fall.

| bulk step | full-plate gain, 3060 Ti | H100 (projected) |
|---|---|---|
| m = 2 (9.2 ns) | ×1.47 | ≈ ×1.3 |
| m = 3 (13.8 ns) | ×1.75 | ≈ ×1.45 |

**Measured step sensitivity** (C-D and C-H at 6.134 ns vs Step 5 at 4.6124 ns; 110 µs; bursts):

| comparison | worst envelope (≥ 100 kHz) | worst phase | worst arrival |
|---|---|---|---|
| defect | 0.013% | 4.7e-5 periods | 1.4e-4 |
| healthy | 0.012% | 5.0e-5 | 1.3e-4 |
| defect − healthy | 0.013% | 4.5e-5 | 6.0e-4 |
| resampling error alone | 4e-11 | 4e-12 | 8e-12 |

- 50 kHz, not judged: 0.016–0.030%.
- Scaling ∝ dt² − dt₀² (central difference):
  - m = 2 → ≈ 0.05%;
  - m = 3 → ≈ 0.13% envelope at 110 µs;
  - about 3× more at 350 µs, plus the unmeasured LTS interface error.
- **m = 3 would not be "far below 0.2%" against Step 5; m = 2 is marginal.**
- Running each mesh at its own global limit (coarse 6.13 ns) costs only 0.013% and gives the coarse runs ×1.33. But
  coarse and fine would then no longer share dt, so time error would no longer cancel in coarse vs fine.

**FP32 for the plate** (FP64 state, FP64 accumulation, FP64 bodies):

| prototype | kernel time vs production | Ku relative error | gain |
|---|---|---|---|
| FP32 arithmetic and geometry | 0.355 ms, **×5.9** | 9.2e-7 (smooth 8 mm field), 1.1e-7 (random) | full-plate step 3060 Ti ×1.6; coarse layout ×1.18; H100 ≈ ×1.2–1.4 (memory-bound, half the geometry bytes) |
| FP32 geometry with FP64 arithmetic | no gain on the 3060 Ti | 5e-8 | H100 ≈ ×1.3 on the kernel |

### 6. Time-base finding (bookkeeping, no result changes)
- `SparseCoupledSlab.run` stores u^(k+1) in record slot k, so slot k belongs to time (k+1)·dt.
- Step 5 analyses used t = k·dt. This cancels in every Step 5 comparison (common dt), so no verdict changes.
- Absolute arrival times are early by one step: 4.6 ns, 1.4e-3 periods at 300 kHz.
- Before the time axis was corrected here, the 6.13 vs 4.61 ns comparison showed a spurious 0.04% / 5e-4 periods
  (a pure 1.5 ns shift).
- The full-plate and data pipeline should use t = (k+1)·dt.

### Revised full-plate projections (component-based; the plan doc is not changed)
The plan used 4.5e-9 s per DOF-step including the bodies. That overstates large plates, because the body cost is
fixed per step.

| run (75,883 steps) | 3060 Ti now (from measured components) | plan said | H100 (projected, roofline) | plan said |
|---|---|---|---|---|
| coarse half (16.8 M) | 28.8 ms/step, **≈ 36 min** (bodies 29%) | 1.6 h | ≈ 2.7 ms/step, **≈ 3.5 min** | 13 min |
| fine half (26.2 M) | 46.3 ms/step, **≈ 59 min** (bodies 31%) | 2.5 h | ≈ 4.3 ms/step, **≈ 5.5 min** | 20 min |

- **H100 assumptions:**
  - plate kernel memory-bound at ~70% of 3.35 TB/s;
  - vector passes ×8.2;
  - bodies ≈ 0.7 ms bandwidth plus ≈ 0.9 ms launch latency;
  - CPU enqueue 1.07 ms/step, overlapped.
- The H100 figures depend on the latency terms and must be replaced by run 0.

## Tests
- Production code is unchanged, so no unit tests were rerun.
- Prototype correctness was checked inside the runs:
  - batched kernel bitwise per field (B = 1–8);
  - SpMM bitwise per RHS (B = 1–8, both layouts);
  - affine 4e-13 and FP64 own-source 5e-18 vs production;
  - resampling error 4e-11.

## Problems
- No Nsight and no curand DLL, worked around as above.
- The first isolated atomic-kernel timing was a 3.7 ms outlier; repeated rounds settle at 2.08 ms.
- The first step-sensitivity analysis showed a spurious time shift, which revealed the time-base convention (§6).

## Assumptions
- **Flop count:** 401 / 272 FLOP per GLL point, counted from the source with FMA = 2.
- **Bandwidth figures:** the minimum-traffic model counts each unique node once for x and y.
- **H100 figures:** roofline projections, not measurements.
- **Full plate uniform-cell fraction:** 91.5%, from cell counts.
- **LTS gain model:** the patch region carries 8.5% of the plate-proportional cost.
- **dt-error extrapolation:** ∝ dt² − dt₀², from one measured pair.

## Recommendation (report only; nothing adopted)
**Bitwise-safe, in order of value:**
1. **P1 (already in the plan) together with the batched body CG.** Deterministic reductions make batched
   defect + healthy bitwise-equivalent per run.
2. **Bitwise-preserving fusion** (×1.19 on the full plate) and device-resident record indices.
3. **A whole-step CUDA graph for the H100.**

**Accuracy-neutral (roundoff-level, not bitwise):**
- the matrix-free body operator (largest single gain on the 3060 Ti);
- the constant-geometry path (×1.09 locally, more on the H100).

**Accuracy-affecting, only with your approval and fixed criteria first:**
- **FP32 plate kernel (most promising: ×1.6 locally on the full plate).** Verify before adopting:
  - rerun C-D, C-H, F-D, F-H (≈ 2–5 min each) and compare bursts to Step 5 (t = (k+1)·dt);
  - limits: envelope < 0.02%, phase < 0.002 periods, arrival < 0.005 periods on every channel and frequency, and on
    defect − healthy;
  - report the FP32 noise floor in the band-limited same-mesh check, energy drift (2000 steps) and reciprocity next to
    the FP64 values. Their 1e-6 roundoff thresholds were set for FP64 and need your decision for FP32;
  - one 350 µs record on a reduced domain within the limits checks error growth.
- **LTS:** not recommended at m = 3 (≈ 0.13–0.4% shift); m = 2 is marginal. If pursued:
  - m = 1 must reproduce production to ≤ 1e-13;
  - undamped energy and reciprocity < 1e-6;
  - limits vs Step 5 as for FP32, on both meshes with the same bulk step and substep;
  - coarse vs fine Phase 2 re-verdict.
- Then the 1000-step H100 timing run (plan item 0) should time the production path and, if implemented, the fused and
  batched paths.

**Commit:** `07f942b` (script, report, results; hash recorded in a follow-up commit). Not pushed or merged.
