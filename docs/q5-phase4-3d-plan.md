# Phase 4: 3-D Q5 GLL full-plate model: qualified plan and final run list (plan only, no full-plate runs)

**Status (2026-12-10, after Steps 0–5).**
- The 2.5 mm Q5 mesh with C2 PZT patches is qualified for the full-plate runs (Step 5 accepted).
- This document replaces the pre-qualification plan. That plan assumed P1 `attach_disk` bodies, a masked
  `TensorLayout` kernel and an optional ME4 LTS; it is kept in git history (`9f9f5ab` and earlier).
- Everything below is measured on the RTX 3060 Ti unless marked **projected**. H100 figures are projections until
  run 0 (below) has been done.

## 1. What the qualification established

| step | result | report |
|---|---|---|
| 0 | sparse PZT CG: fixed 50/64 counts; residual check every 1000 steps (≈ 1e-16) | `q5-step0-solver-residuals.md` |
| PZT body | Q5 × Q3 conforming PZT body on rim-aligned C2 patches; through-thickness order 3 within 1% of Q5 | `q5-pzt-plate-refinement.md`, `q5-step2-pzt-thickness-order.md` |
| 1/1b | recess patch, flat layer interface at the floor: windowed Phase 2 270/270 pass (≤ 0.33% env); `deterministic=True` makes defect − healthy exactly zero outside the recess domain of dependence | `q5-step1-recess-patch.md`, `q5-step1b-recess-rerun.md` |
| 2 | free-edge reflection: energy ≤ 0.21%; reflected packets ≤ 0.044% between meshes | `q5-step2-free-edge.md` |
| 3 | salol spring bond, config materials, seeded randomizer; perfect bond = previous C2 to 1.6e-13; adaptive ring rule | `q5-step3-bond-materials-randomizer.md` |
| 4 | C1/C2/C3 with 30 µm bond ≤ 0.21% (pass); adaptive ring rule 0.43% (pass); electrical loading and Al damping as post-processing (verified ≤ 0.026%); bond is first-order (≈ 30% receiver voltage at 30 µm) | `q5-step4-bond-loading-verification.md` |
| 5 | per-run coupled step guard; patch-void coverage; reduced 3-D layout PZT → recess → PZT: coarse/fine ≤ 0.14% defect, 0.006% healthy, 0.20% defect − healthy (Phase 2 limit 2%); reciprocity 4e-14; energy pass; same-mesh raw-impulse check FAIL (informational, see §6) | `q5-step5-layout.md` |

**Rules adopted along the way:**
- Fixed CG counts 50/64, with `residual_check_every=1000`.
- Every run computes its own coupled stable step (host + bodies + bond) and runs at ≤ 0.9 × that step
  (`traxis/time_step.py`, policy `'raise'` in production runs).
- Flat layer interface at the recess floor.
- Defect and healthy plates share one mesh (`traxis/layout_slab.py`: recess elements dropped / kept).
- Electrical loading and aluminum damping are applied in post-processing (`traxis/electrical_loading.py`,
  `traxis/aluminum_damping.py`).
- **Band-limited signals only.** All analysis, causality and same-mesh checks, and any training data use the burst
  responses (Hann / sin⁴ by exact convolution), never raw impulse responses. The impulse response is only an
  intermediate.
- Ties: "finer smaller" counts as a tie when both values are below 1e-12.

## 2. Full-plate model (nominal, for mesh convergence)

| item | choice |
|---|---|
| plate | aluminum 500 × 500 × 3.175 mm, all edges free |
| PZTs | top face, centres (150, 250) and (350, 250) mm, R 3.5 mm, 0.2 mm; A drives (1 V impulse), B open circuit |
| recess | centre (250, 250) mm, R 15 mm, depth 1.5 mm, bottom face |
| symmetry | **half model** about y = 250 mm (domain 500 × 250 mm, u_y = 0 on the symmetry plane): the nominal layout is symmetric. Randomized data generation (offsets, patch voids) needs full models, also projected below |
| mesh builder | `traxis.layout_slab.build_mesh` (as Step 5, no frame): uniform Q5 grid, two layers with a flat interface at z = 1.5 mm, C2 PZT patches, recess O-grid patch |
| coarse | h 2.5 mm; PZT patch P 5 mm, n_in 2, n_out 2, grade 1.5 (C2); recess patch P 17.5 mm, n_in 3, n_out 4 |
| fine | h 2.0 mm; PZT patch P 6 mm, n_in 2, n_out 3, grade 1.5; recess patch P 18 mm, n_in 4, n_out 5 (Step 5) |
| PZT body | sparse conforming Q5 × Q3 (`traxis.sparse_pzt`), refined with the patch |
| material | **NCE51** (Noliac, full 3-D tensor). The material does not affect mesh convergence. `sm412-fitted` (v2) is available but not adopted (§7) |
| bond | **nominal 30 µm salol, full coverage, json moduli (G 1.229 GPa, M 8.909 GPa), η 0.02 centred dashpot at 175 kHz: ASSUMED, not measured** |
| PZT damper | off |
| host kernel | **deterministic** (`layout_slab.host_system(..., deterministic=True)`), so defect − healthy carries no atomic-ordering roundoff |
| electrical loading, Al damping | post-processing (50 Ω source; 115 pF ∥ 1 MΩ load; η = 1.173e-3), configurable |
| record | 350 µs; 5-cycle Hann bursts 50–300 kHz by exact convolution of the impulse response |
| time step | common dt = 4.6124 ns for all four runs (0.9 × the fine coupled limit 5.125 ns; coarse limit 6.134 ns). Each run checks dt against its own coupled step with policy `'raise'`. One dt for coarse and fine keeps the time-discretization error identical, so coarse vs fine isolates the mesh. **75,883 steps** |
| solver checks | CG 50/64, `residual_check_every=1000`, PeakMonitor |
| probes | the receiver voltage; top/bottom points on the symmetry line before and after the recess and beside it (as Step 5), plus far-field points for the edge reflections |

**Determinism (measured on the coarse Step 5 layout, 1000 steps, twice each):**

| configuration | s per DOF-step | bitwise repeatable | note |
|---|---|---|---|
| default host kernel + GPU bodies | 4.38e-9 | no (8e-16) | |
| deterministic host kernel + GPU bodies | 4.45e-9 | **no** (8e-16) | the GPU body path (cuSPARSE products / CG reductions) is the remaining source |
| deterministic host kernel + CPU bodies | 7.1e-8 (0.175 s per step extra, plate-size independent) | **yes** | 16× slower on this layout |

- The default and deterministic results differ by 9.7e-16 relative. For comparison, defect − healthy is of order
  1.5× the healthy peak at the receiver.
- **A deterministic GPU body path is a prerequisite (P1, §5).** Without it, a fully bitwise-deterministic run needs
  CPU bodies at +3.7 h per run on any GPU.

## 3. Final run list

| # | run | mesh | plate | kernel | purpose |
|---|---|---|---|---|---|
| **0** | **H100 timing: 1000 steps** of run 1's model (coarse half, defect), plus setup and the 200 + 400 power iterations | coarse | defect | deterministic | measure s/step, peak device and host memory, setup time on the H100; replaces the 7.5× projection below. **First item; needs approval to start a pod** |
| 1 | coarse defect | 2.5 mm | defect | deterministic | coarse/fine; defect − healthy |
| 2 | coarse healthy | 2.5 mm | healthy (same mesh) | deterministic | |
| 3 | fine defect | 2.0 mm | defect | deterministic | |
| 4 | fine healthy | 2.0 mm | healthy (same mesh) | deterministic | |

**Analysis:**
- Phase 2 criteria (windowed envelope and phase < 2%, E1 arrival < 0.05 periods) for coarse vs fine on defect,
  healthy and defect − healthy.
- Window = first plate-edge reflection (free edges, mirrored observers) for the direct packets; the extended windows
  as in Step 2 for the reflected packets.
- Same-mesh and causality checks on the bursts only.
- Outputs: burst responses (displacement probes and receiver voltage), with electrical loading and damping applied in
  post-processing.

## 4. Time and memory projections

**Basis (measured, 3060 Ti, Step 5 layout runs):**
- Throughput: 4.4–4.7e-9 s per DOF-step, including the bodies → **4.5e-9 used**.
- Device memory: 256 B/DOF above a 1.1 GB baseline.
- Host RAM: 420 B/DOF (build and run).
- H100: **7.5× the 3060 Ti by memory bandwidth (3.35 vs 0.45 TB/s), projected, not measured.**
- DOFs: plain grid plus the measured patch increments (coarse +217 k, fine +369 k per half model).

| run (75,883 steps) | DOFs | 3060 Ti time | 3060 Ti device / host RAM | H100 time (projected) | H100 fits? |
|---|---|---|---|---|---|
| coarse, half (runs 1, 2) | 16.8 M | **1.6 h** | 4.3 GB (+1.1 GB baseline) / 7.1 GB | **≈ 13 min** | yes |
| fine, half (runs 3, 4) | 26.2 M | **2.5 h** | 6.7 GB (+1.1 baseline = 7.8 of 8 GB: no headroom) / 11.0 GB | **≈ 20 min** | yes |
| coarse, full model | 33.5 M | 3.2 h | 8.6 GB: does not fit / 14.1 GB | ≈ 25 min | yes |
| fine, full model | 52.4 M | 5.0 h | 13.4 GB: does not fit / 22.0 GB | ≈ 40 min | yes |
| fallback: CPU bodies (deterministic) | — | +3.7 h per run | — | +3.7 h per run (CPU bound) | — |
| run 0: H100 timing (coarse half, 1000 + 600 operator steps) | 16.8 M | (≈ 2 min of stepping) | as run 1 | ≈ 16 s stepping + setup (mesh build, ≈ 1–2 min CPU) | yes |

**Totals for runs 1–4 (half models):**
- 3060 Ti: ≈ 8.2 h, and the fine runs leave no headroom in 8 GB. **Not allowed locally anyway:** each run is far beyond the
  10 min and 6 GB limits. No full-plate runs on the 3060 Ti.
- H100: ≈ 66 min projected, plus about 4 × (2–3) min of setup. The deterministic GPU body path is assumed (P1).

**Scale reference:** the existing RunPod pod is an H200 NVL (about 141 GiB, 283 GB host). It is not an H100. Its
availability and price must be rechecked, and starting it needs explicit approval (AGENTS.md).

## 5. Prerequisites before run 0

**P1. Deterministic GPU body backend.**
- An off-by-default option in `sparse_pzt`: row-sequential CSR products and fixed-order reductions in the body CG.
- Verify bitwise reproducibility and unchanged results (≤ 1e-14) on the coarse Step 5 layout (≤ 10 min locally).
- Fallback: CPU bodies, measured bitwise reproducible, +0.175 s per step.

**P2. Full-plate driver.**
- `layout_slab` with free edges (no frame), half symmetry, probes and burst output.
- Per-run `coupled_step(policy='raise')`.
- Chunked host-memory checks.
- A dry run of the mesh build alone for the coarse half plate locally, if peak host RAM stays below 6 GB; otherwise on
  the pod.

**P3. Burst-only output path.**
- Convolve on the fly or store the impulse response only as a scratch intermediate.
- Never export raw impulse responses as analysis or training data.

**P4. Approval.** Run 0 (pod start) and then runs 1–4, each with explicit approval and the AGENTS.md pod checks. Never
auto-stop the pod.

## 6. Checks inherited from Steps 1–5 (per full-plate pair)
- **Defect and healthy on the same mesh** (identical node count; dropped-element count; mass deficit = recess volume
  × ρ). The **band-limited** defect − healthy difference before the earliest bulk-P echo must be at roundoff.
- **The Step 5 raw-impulse same-mesh check is recorded as FAIL (informational).** Unresolved impulse content travels
  faster than physical waves (apparent 8.5 km/s vs c_L 6.15 km/s). In bursts the onset follows the physical echo
  (20.6 µs vs 18.95 µs).
- **Energy:**
  - an undamped short segment, drift < 1e-6;
  - the damped run must not increase.
- **Reciprocity:** already verified at 4e-14 on the reduced layout; not repeated at full scale.
- **Residual log:** every 1000 steps, limit 1e-12.

## 7. Open items, not blocking the convergence runs
- **Material.**
  - NCE51 fails the SM412 datasheet radial resonance (269.9 vs 300 ± 10 kHz).
  - `sm412-fitted` v2 passes: 3.152 nF and 296.95 kHz. Its fit: in-plane compliances scaled to 2080 Hz·m; thickness
    terms, d33, d15 and ε11 from NCE51; d31 −190 pC/N; ε33T 1850.
  - Results: k33 0.750, k31 0.395, kp 0.675 (target 0.63); coupled stable step on C2 5.51 ns (NCE51 6.82 ns).
  - kp = 0.63 and 2080 Hz·m cannot both be met with d31 = −190 pC/N and ε33T = 1850 in the planar model: it would
    need ν ≈ −0.5.
  - Not adopted; the user decides.
- **Bond.** Thickness and coverage dominate amplitude (Step 4: ±15–45%; Step 5: patch voids ≤ 6% below 150 kHz, up to
  34% at 300 kHz). These are randomized in data generation; the nominal bond is assumed.
- **Recess tolerances** (1.5 ± 0.1 mm, 30 ± 0.1 mm) are provisional, until the plates are measured.
- **Data generation** (after convergence) needs full models wherever offsets or patch voids are sampled, and a
  per-sample coupled step (implemented).

**Commit:** `b3253d4` (plan update, SM412-fitted v2, determinism measurement; hash recorded in a follow-up commit). Not pushed or merged.
