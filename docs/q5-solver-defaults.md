# Q5 solver defaults (adopted speed stack)

Branch `research/q5-spectral-qualification`. Module: `traxis/q5_solver.py` (`SolverConfig`, `CoupledSolver`).
Adopted after speedup rounds 1 and 2 and the full-plate check below (Step 1 of the adoption request).
**No physics, mesh, material, bond, damping, source or probe settings changed.**

## What is on and off

| Item | Setting | Default |
|---|---|---|
| (a) lumped (GLL-diagonal) PZT body mass | `body_mass` | **on** (`'lumped'`) |
| (b) deterministic body CG + fused step | `deterministic_cg` | **on** |
| (c) constant-geometry (affine) plate kernel | `constant_geometry` | **on** |
| (d) FP32 plate kernel (FP64 state and nodal accumulation) | `plate_precision` | **`'auto'`** (rule below) |
| (i) condensed PZT potential (dense D⁻¹ per body) | `condensed_potential` | **on** |
| (g) CUDA graphs, 48-step blocks | `cuda_graph_steps` | **48** |
| (e2) ME4 time scheme at 2 × the model's CD step | `time_scheme`, `me4_multiple` | **`'me4'`, 2** |
| (h) batched transmitters | `batched_transmitters` | off (built in) |
| (j) on-GPU running DFT | `running_dft` | off (built in) |

- e2 was kept: ME4 2× was stable over the full 350 µs record on the full plate, and passed every limit (Step 1 below).
- With ME4, `CoupledSolver.run(dt0, signal, steps0)` takes the model's CD step and step count, and runs
  dt = 2·dt0 over the same record length.
  - Before running, it measures the coupled operator's stable CD step (and the condensed engine's own). It refuses
    the run if dt > 0.95 · √3 · that step.
  - A multiple-step ME4 run accepts only a unit impulse at step 0. Other drive signals must already be on the ME4 grid,
    so the run refuses anything else rather than resampling silently.
- Asking for several actuators, or for a DFT, while h or j is off raises an error. Nothing switches on silently.

**Library defaults unchanged.** `sparse_pzt.build_body(body_mass='consistent')`, `SparseCoupledSlab` and
`layout_slab.host_system` keep their old defaults. The adopted defaults live in `SolverConfig`. This is what keeps the
legacy path, the old drivers and the old tests reproducing their earlier results.

## Plate precision rule

- `plate_precision = 'fp32' | 'fp64' | 'auto'`, default `'auto'`.
- `'auto'` chooses by the GPU's CUDA compute capability:
  - **FP64** on the data-centre GPUs with full-rate FP64: CC 6.0 (P100), 7.0 (V100), 8.0 (A100/A30), 9.0 (H100/H200)
    and 10.0 (B100/B200).
  - **FP32** on everything else. This covers consumer GeForce/RTX cards (the 3060 Ti is CC 8.6) and workstation and
    L4/L40 cards (CC 8.9), which have 1:32 to 1:64 FP64.
- FP32 applies only to the plate element arithmetic and geometry. State, nodal accumulation, the PZT bodies and the
  time stepping stay FP64.
- Every run's metadata records:
  - `plate_precision_used` and `plate_precision_reason`;
  - the GPU name, compute capability and memory;
  - the full `SolverConfig`;
  - the git commit and dirty-file list;
  - dt0, dt, the step count, the stable steps used for the guard, wall time, ms/step and ms per dt0.
- CLI override, in both wired runners: `--plate-precision fp32|fp64|auto`.

## Legacy mode

- `--legacy-reference` (CLI) or `SolverConfig.legacy()` restores the old reference path exactly as the reference
  runs were made:
  - consistent PZT mass, FP64, central difference at dt0;
  - CG potential (50 iterations) and mass CG (64), no CUDA graphs, no condensation;
  - `sparse_pzt.SparseCoupledSlab.run`.
- It cannot be combined with `--plate-precision fp32`, `--batched-transmitters` or `--running-dft`.
- The old reference path uses atomic dot products in its body CG, so it is **not run-to-run bitwise reproducible**.
  Round (a) measured 2.5e-13 between two identical runs. See check 2 below.

## Wired runners

- **`examples/q5_step5_layout.py run CASES [--legacy-reference] [--plate-precision …]`**
  - Default stack: records go to `outputs/q5-step5/adopted/`, or `adopted-fp32/` or `adopted-fp64/` with an explicit
    precision.
  - Legacy: records go to `outputs/q5-step5/` as before.
  - The adopted path uses the deterministic host build, as rounds 1–2 did.
- **`examples/q5_fullplate_runs.py run|test NAMES [--legacy-reference] …`**
  - Default stack: records go to `outputs/q5-fullplate/<name>-adopted/`. The reference records are never overwritten.
  - Before it builds the GPU system, every component hash except the PZT bodies and the config must equal the verified
    D-report hash of that run.
  - Legacy: the original `_execute` path, unchanged.
- Other research drivers keep calling the low-level classes directly. They are unchanged and are not affected by the
  defaults.

## Full-plate time (coarse half plate, 2.5 mm, 16.78M DOFs, 350 µs, 3060 Ti)

| Run | Time stepping | Total incl. setup | ms per dt0 | Status |
|---|---|---|---|---|
| Reference (consistent, FP64, CD, 75,892 steps) | 38.8 min | 39.5 min | 30.71 | **MEASURED** |
| Adopted defaults (FP32 auto, ME4 2×, 37,946 steps) | **8.45 min** | **9.13 min** | 6.68 (13.36 per ME4 step) | **MEASURED** (C-D and C-H identical to 0.01%) |
| Adopted defaults, round-2 projection | 7.1 min | – | 5.60 | PROJECTED (measured is 19% slower) |

- Speedup: **×4.60** on time stepping and **×4.32** end to end.
- Peak memory: 4.09 GB RAM and 3.78 GB device (the reference used 4.02 GB and 3.83 GB).

**Round-2 projections (not measured):**

| Case | Projection | Status |
|---|---|---|
| 8-PZT single transmitter, 3060 Ti | 23.2 min, 5.57 GB device | PROJECTED |
| Full plate, H100 | 1.8 min | PROJECTED |
| 8-PZT, H100 | 4.3 min | PROJECTED |
| H100 B = 8 healthy wave maps | 0.61 / 1.82 / 3.03 h for 1 / 3 / 5 variants | PROJECTED |

- The round-2 projection model underestimated the measured 3060 Ti full-plate time by 19%. Read the other
  projections with at least that uncertainty.

## Not verified

- **All H100 timings.**
  - Under `'auto'` an H100 uses the FP64 plate kernel. The round-2 H100 projections assumed the FP32 kernel; round 1
    found FP32 brings little on the H100 because the kernel is memory-bound.
- **H100 batching (h).**
- **The 8-PZT model:** no 8-PZT builder exists; its numbers are composed projections.
- The FP64-plate default stack (the H100 choice under `'auto'`) has been checked only on the Step 5 layout on the
  3060 Ti (check 3). It has not been run on the full plate.

## Full-plate check (Step 1)

Full detail: `docs/q5-speedup-tests-2.md`, Step 3B. Stack a+b+c+d+i+g+e2, h off. Coarse defect/healthy pair; the
optional 8-PZT run was skipped.

- **Mesh match: PASS.** Every component hash is identical to C-D/C-H except the PZT body mass (lumped, diagonal).
  5,588,836 nodes and 40,520 elements; defect and healthy share one mesh.
- **ME4 2× stable over the full 350 µs:** coupled stable CD step 6.9255 ns, so the ME4 limit is 11.995 ns > 9.2237 ns.
  The record stays finite and decays, and energy is non-increasing.
- **Against C-D / C-H,** 88 rows each, all PASS:

  | | Worst envelope | Worst phase | Worst packet arrival |
  |---|---|---|---|
  | Defect | 4.05e-4 | 2.47e-4 | 1.86e-3 |
  | Healthy | 3.99e-4 | 2.57e-4 | 1.46e-3 |
  | D − H | 4.33e-4 | 2.60e-4 | 2.09e-3 |
  | Limit | 3e-3 | 2e-3 periods | 5e-3 periods |

- **Other checks:**

  | Check | Value | Limit |
  |---|---|---|
  | D4 | 4.6e-8 | 1e-6 |
  | Causality | 1.7e-8 | 1e-6 |
  | D − H floor | 3.2e-8 | 1e-6 |
  | CG residuals | ≤ 5.5e-16 | – |

- **Time:** 13.36 ms per ME4 step (6.68 ms per dt0); 8.45 min of time stepping, 9.13 min in total. The reference took
  38.8 min.

## Wiring checks (Step 3)

- Step 5 layout (2.63M DOFs, 110 µs), 3060 Ti. Each run was a fresh process through the wired runner, and each took
  ≤ 5 min.
- Driver: `examples/q5_adoption_checks.py`. Results: `docs/research-results/q5-adoption/wiring.json`.

| # | Check | Result | Verdict |
|---|---|---|---|
| 1 | New default config (`q5_step5_layout run C-D/C-H`, auto → FP32) vs round-2 best stack `C-?-ig-me4x2` | **bitwise identical** (disp and receiver voltages, both cases) | PASS |
| 2 | `--legacy-reference` path on C-D vs the original reference `outputs/q5-speedup-a/C-D-consistent.npz` | not bitwise: 1.46e-13 of peak. The reference itself differs by 2.46e-13 between two identical runs (atomic CG reductions) | PASS (within the reference's own repeat spread) |
| 3 | `plate_precision='fp64'` with the new stack | reciprocity **1.2e-13** (limit 1e-5); vs reference: envelope 1.25e-4, phase 7.8e-5, arrival 1.8e-4 periods (D, H, D−H, every row) | PASS |
| 4 | h and j off by default | metadata: `batched_transmitters=false`, `running_dft=false`; 4.382 / 4.449 ms/step vs round-2 4.398 / 4.437 (ratios 0.996 / 1.003) | PASS |
| 5 | Full test suite + new tests | 1,064 tests in one process: 1 failure and 23 errors, 36 skipped. All 18 Q5 solver tests pass (engine, fast ops, the 8 new solver tests). Of the 24 non-passing tests, 17 pass when their module runs alone (one-process RAM caps of 512 MiB to 1 GiB). The other 7 (6 modules) fail identically on the baseline commit 7bcd9f7 without these changes: a missing experimental `.mat` file and run folder in this worktree, a missing cublasLt DLL, and one `defect_capacitance_mass` check | PASS for everything this change touches; 7 pre-existing environment failures |

- **3060 Ti timing for the FP64 plate stack** (check 3): 7.08–7.18 ms per ME4 step, 3.54–3.59 ms per dt0. That is ×1.62
  slower than the FP32 default (2.19–2.22 ms per dt0) and ×3.3 faster than the reference (11.84 ms per dt0).
- **Reciprocity on the default (FP32) stack,** informational: 1.1e-6. This passes the new 1e-5 limit. The Step 5 FP64
  reference gives 1.9e-13.
- **Check 2 deviation.** Bitwise identity with the original reference is impossible because the reference cannot
  reproduce itself bitwise. The legacy path calls the same `SparseCoupledSlab.run` with the same arguments. Its
  difference from the stored reference is smaller than the reference's run-to-run spread, and its time is 11.81 ms/step
  (reference 11.84).
- **New tests** (`tests/test_q5_solver.py`, 8 tests):
  - the defaults and the legacy config;
  - the precision rule (consumer and data-centre compute capabilities);
  - the CLI flags and their conflicts; the git metadata;
  - the default solver vs the engine stack, bitwise, in FP32 and FP64;
  - legacy vs `SparseCoupledSlab`;
  - the h/j/stability guards.

## Commits

- a2e055a: solver defaults, runner wiring, tests.
- The following commit: Step 1 results and these docs.
- Local only, not pushed or merged.
- The Step 3 records' metadata names commit 7bcd9f7 with the then-uncommitted files listed as dirty. The checks ran on
  the code committed in a2e055a, apart from that metadata change: `git_commit` now also lists untracked files.
