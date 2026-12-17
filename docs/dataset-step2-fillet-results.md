# Dataset step 2: rounded recess corner (fillet), results

**Protocol.** `docs/dataset-step2-fillet-protocol.md`: commit 0ba19ba (before any run), plus addendum 1 (6891e15).

**Scope.** Round/table model only. The 3D solver is unchanged, no tables were built, and no limit elsewhere was changed. Every run was ≤ 15 min; longer level runs were split into order chunks.

**Data.**
- code: `examples/dataset_step2_fillet.py`
- results: `docs/research-results/dataset-step2/fillet/*.json`
- order files: `outputs/dataset-step2/fillet/`

## Summary

| Check | Result |
|---|---|
| Step 0, verification | PASS: all 4 protocol tests, plus 2 sharper tests added later |
| **Check 1**, convergence, 30 × 1.5 | **PASS**. Rate h^4.4 (sharp corner h^1.1). Extrapolated error of L3: 0.0035 % (far field), < 0.0001 % (receivers). Table level **L1** (0.18 % / 0.022 %). |
| Check 2, rounded vs sharp (information) | Rounding changes the **physics**, not only the convergence. See below. |
| **Check 3**, 20 × 0.75 | **PASS**. Rate h^4.5. L3 0.0026 % / 0.0001 %. Table level **L2**: L1 is 0.41 % on 2 tiny entries. |
| **Check 3**, 40 × 2 | **PASS**. Rate h^4.2–4.5. L3 0.0054 % / < 0.0001 %. Table level **L1** (0.14 % / 0.012 %). |

The fillet fixes the slow corner convergence. The measured rate goes from h^1.1 to h^4.2–4.6, and the coarsest graded mesh (L1) is within 0.3 % for 2 of the 3 shapes.

But a 0.25 mm fillet changes the scattering by much more than the sharp corner's own discretisation error:
- **Far field:** median 6 % per entry, up to 30 % of the per-frequency maximum at 450 kHz.
- **Check (b) receivers:** median 11 %, up to 80 % of the per-frequency maximum at 450 kHz.

The change scales as ρ^1.09, as corner theory predicts. **The fillet radius is therefore a physical parameter that the tables are sensitive to, not a numerical device.** The ρ = 0.25 mm ASSUMPTION sets the table values.

## Step 0: verification

| Test | Result |
|---|---|
| Curved element = rectangle element on a rectangle | max rel 3.9e-14 |
| Rigid modes of the deformed defect operators (n = 0 axial, n = 1 translation), 9 meshes | ≤ 9.7e-16 |
| Jacobians positive, 9 meshes | min ratio 0.62 (L1), 0.70 (L2), 0.78 (L3) |
| ∫ r dA of the defect section vs analytic, 9 meshes | ≤ 2.1e-15 |
| *Added:* ∫ r dA of the fillet sliver alone vs analytic (`sliver`) | ≤ 1.1e-8 |
| *Added after check 2:* distorted-interior patch test (`patch`) | ≤ 2.9e-7 (quadrature level) at min Jacobian ratio 0.08 |

The added patch test checks linear-field energies for n = 0, 1, 3. It catches Jacobian-inverse errors that the rectangle and rigid-mode tests cannot see. It was added to rule out an element error behind the large check 2 difference.

## Check 1: convergence, 30 × 1.5 (PASS)

| Quantity | Judged entries | β median [p10, p90] | L1 | L2 | L3 |
|---|---|---|---|---|---|
| (a) far-field T (fit annulus 1) | 1066 | **4.38** [3.52, 4.65] | 0.177 % | 0.072 % | **0.0035 %** |
| (b) check (b) receivers, scattered | 100 | **4.48** [4.35, 4.62] | 0.022 % | 0.0009 % | **< 0.0001 %** |

- **Errors** are extrapolated relative to each entry itself.
- **Order tail:** the largest |T| at the last order, n = 27, is 7.0e-7 of the frequency maximum.
- **Mode convention (addendum 1).** Each level's modes are first brought to one convention.
  - With the stored `aw.ModeSet` convention, L1 shows 200 % on 51 entries. These are exact sign flips of A0 at 250 kHz: `ModeSet` phases a mode by its largest in-plane node, and for A0 the top and bottom surfaces nearly tie. L2 and L3 are unchanged (0.0717 % / 0.0034 %).
  - **The table queue's C2 check (nominal vs refined thickness mesh) can show the same false failures.** It needs the same convention fix before it is run. This is not changed here.
- **Solver flags.** Some solves stalled just above `RES_TOL`, at a residual of 1.0–3.2e-10. All were at 50 kHz, at orders 9–21, on the L3 meshes of all three shapes. They were accepted on backward error: max 1.2e-17, i.e. machine level (addendum 1, item 2). Every flag is printed in the run logs.

## Check 2: rounded vs sharp, 30 × 1.5 (information)

**Sharp levels.**
- **S1** = nominal table mesh;
- **S2** = C2 refined mesh;
- **S3** = H/4 with 8 layers.

**Diagnostics added for interpretation** (no protocol criterion):
- **G1, G2:** the fillet's own graded grid with a **sharp** recess (map off), corner elements 0.25 and 0.125 mm;
- a **ρ = 0.125 mm** fillet at L1.

**Convergence rates.** Sharp: β = 1.17 (far field), 1.11 (receivers). A 5-level fit over S1, S2, S3, G1, G2 gives β = 1.11 / 1.10 and a limit within 2 % of the 3-level Richardson limit. G1 lands where Richardson predicts (0.328 vs 0.313, in units of S3 − S2). **The sharp limit is reliable.**

**Errors.** Each model's error vs the converged sharp result (for "rounded" rows, the converged rounded vs converged sharp difference):

| | Far field: median / p90 per entry | Far field: worst strong entry (≥ 0.1 max) | Far field: worst, rel. to freq. max | Receivers: median / p90 | Receivers: worst strong entry | Receivers: worst, rel. to freq. max |
|---|---|---|---|---|---|---|
| sharp S1 (nominal table mesh) | 1.18 % / 10.2 % | 26 % | 7.3 % | 2.4 % / 11.2 % | 37 % | 19.5 % |
| sharp S2 (C2 refined) | 0.53 % / 4.6 % | 12 % | 3.3 % | 1.1 % / 5.1 % | 17 % | 9.0 % |
| fillet L1 (vs converged fillet) | 0.001 % / 0.005 % | 0.11 % | 0.009 % | 0.001 % / 0.004 % | 0.022 % | 0.007 % |
| **rounded ρ = 0.25 mm vs sharp** | **5.9 % / 51 %** | **107 %** | **30 %** | **10.6 % / 46 %** | **158 %** | **80 %** |
| rounded ρ = 0.125 mm vs sharp | 2.6 % / 23 % | 52 % | 15 % | 4.9 % / 22 % | 76 % | 39 % |

**Worst per entry.** The worst entry-relative errors of the sharp meshes are 209 % (S1) and 96 % (S2) in the far field, and 59 % / 27 % at the receivers. These come from entries near the 1e-3 judging floor.

**Per frequency.** Worst entry relative to the frequency maximum:

| Frequency (kHz) | Far field: sharp S1 | Far field: rounded vs sharp | Receivers: sharp S1 | Receivers: rounded vs sharp |
|---|---|---|---|---|
| 50 | 0.5 % | 2.4 % | 1.0 % | 4.2 % |
| 100 | 1.6 % | 7.0 % | 1.9 % | 8.3 % |
| 150 | 1.2 % | 5.3 % | 3.4 % | 14.4 % |
| 200 | 2.1 % | 8.8 % | 2.9 % | 11.8 % |
| 250 | 2.5 % | 10.5 % | 2.8 % | 11.4 % |
| 300 | 3.0 % | 12.0 % | 2.5 % | 10.7 % |
| 350 | 3.9 % | 16.0 % | 5.0 % | 20.2 % |
| 400 | 4.6 % | 19.0 % | 12.1 % | 49.3 % |
| 450 | 7.3 % | 30.2 % | 19.5 % | 79.5 % |
| 468.9 | 5.1 % | 20.5 % | 6.3 % | 26.7 % |

**Why the rounding effect is physical, not a model error:**
1. The healthy fields of every mesh agree to 1e-6 of the maximum, so source, receivers and bulk mesh are consistent.
2. The curved elements pass the distorted patch test, and the sliver area is exact.
3. **Scaling with ρ.** Halving ρ multiplies the rounded-vs-sharp difference by 0.471 (far field) and 0.489 (receivers). Corner theory predicts 0.470 (ρ^(2λ), λ = 0.5445 for the 270° corner). The direction is unchanged (cosine 0.994 / 0.997), so ρ → 0 recovers the converged sharp result.
4. The difference points to the *stiff* side of the sharp convergence path (86 % collinear with S3 − S2). That is the side of added material.

**Sharp-mesh equivalent.** The nominal sharp mesh behaves like a corner rounded by ρ_eff ≈ 0.07 mm. A coarse Q5 mesh is stiffer than a sharp corner, but much less stiff than a 0.25 mm fillet.

**Consequences.**
- **Fillet radius as a parameter.** With ρ near 0.25 mm, ±20 % in ρ moves the tables by about ±1.3 % (far-field median) and up to ±7 % of the frequency maximum at 450 kHz.
  - Randomising ρ would add a real, sizeable source of variation to the dataset.
  - A fixed ρ is a modelling choice that should be justified by the parts being represented.
- **Check (b).** A filleted round model cannot be checked against the present 3D slab, which has a sharp 2-layer corner. The rounded-vs-sharp difference (up to 80 % of the frequency maximum at the receivers) is far above the 0.3 % limit. See the 3D section.

## Check 3: 20 × 0.75 and 40 × 2 (PASS)

Every run was split into order chunks of ≤ 15 min.

| Shape | Quantity | Judged entries | β median [p10, p90] | L1 | L2 | L3 | Table level |
|---|---|---|---|---|---|---|---|
| 20 × 0.75 | (a) far field | 817 | 4.57 [1.81, 5.54] | **0.41 %** | 0.061 % | 0.0026 % | **L2** |
| 20 × 0.75 | (b) receivers | 100 | 4.52 [2.42, 5.31] | 0.024 % | 0.0025 % | 0.0001 % | |
| 40 × 2 | (a) far field | 1341 | 4.23 [1.60, 4.91] | 0.144 % | 0.102 % | 0.0054 % | **L1** |
| 40 × 2 | (b) receivers | 100 | 4.49 [4.12, 4.78] | 0.012 % | 0.0005 % | < 0.0001 % | |

**20 × 0.75 at L1.** Only two entries exceed 0.3 %: S0↔A0 at n = 1, 400 kHz, of size 1.3e-3 of the frequency maximum, just above the judging floor. By the protocol rule this shape's table level is L2.

**Order tails:** 5.7e-6 (20 × 0.75, n = 19) and 1.2e-8 (40 × 2, n = 36).

## Cost and projection

### Per table order

Measured: order 8, all 404 bins, both fields, 30 × 1.5 fillet L1, 6 workers × 2 threads.

| Mesh | Wall | CPU | Peak worker RSS | DOFs | nnz |
|---|---|---|---|---|---|
| Fillet L1 | **282 s** | 1176 s | 1.03 GB | 199,113 | 10.6 M |
| Nominal sharp (v5 basis: 24.7 s per 202 bins × 2) | ~49 s | | | | |

So the fillet L1 order costs **×5.7** the nominal one.

**Cost drivers:**
- the graded z layers are global (6 instead of 2);
- the extra r edges.

The z-layer count is the main lever: fillet meshes have 2.8–6× the DOFs of the nominal sharp mesh.

**Level 2.** Estimated at 420 s per order by nnz scaling, or about 540 s using the measured L2/L1 time ratio of 1.9 from the 10-frequency study.

### Nine nominal tables

Orders N_D + 4, as in the v5 projection: 21 / 29 / 38 for D = 20 / 30 / 40.

| Mesh | Total | vs nominal sharp tables (v5: 14,487 s = 4.0 h) |
|---|---|---|
| All L1 | **74,561 s = 20.7 h** | ×5.1 |
| 20 × D at L2, the rest L1 (check 3 rule) | ≈ 83,400 s = **23.2 h** | |
| All L2 | 111,700 s (nnz) to ~141,000 s (measured ratio) = 31–39 h | |

Per shape at L1: 20 × d ≈ 1.6 h each, 30 × d ≈ 2.3 h, 40 × d ≈ 3.0 h.

The 20 × 1.5 and 20 × 2 shapes were not convergence-checked. The 20 × 0.75 result suggests they may need L2.

### Table convergence check

This is the 3-level fillet study at 10 frequencies. Measured times:

| Shape | L1 + L2 + L3 |
|---|---|
| 20 × 0.75 | 281 + 557 + 926 s = 29 min |
| 30 × 1.5 | 355 + 669 + 1539 s = 43 min |
| 40 × 2 | 529 + 1134 + 2084 s = 62 min |

- The queue's old C2 pair (20 × 0.75 and 40 × 2, sharp nominal vs refined, v5) was 7,460 s = 2.1 h. The fillet equivalent is 1.5 h, **and it has already been run (check 3)**.
- A full 404-bin 3-level check would be roughly 7× the L1 table time of each shape: about 32 h for the pair. The 10-frequency check is the efficient form.

**Hardware.** All of the above is local CPU (i7-12700F, 16 GB).
- **L3 memory.** L3 runs reach about 13 GB of committed memory with 4 workers: the main process holds 3.5 GB and each worker 2.4 GB.
- **MemoryError retries.** The pool retried after a MemoryError 24 times in total, and every retry succeeded.
- **Swap stops.** The 4 GB swap guard stopped a run three times (4.00, 4.15 and 4.38 GB). All three were in the 30 × 1.5 L3 runs, when stalled 50 kHz solves fell through to the memory-heavy PARDISO fallbacks. After addendum 1 moved the backward-error acceptance ahead of those fallbacks, there were no more stops, and swap stayed ≤ 2.7 GB. Interrupted chunks were re-run from the cached orders.
- **Tables.** The table runs at L1/L2 fit locally with 6 × 2 workers (1.0–1.5 GB per worker).

## 3D slab: can it represent the same fillet? (analysis only; nothing built)

**Yes, with mesh-builder changes only.** The 3D mapped-GLL kernel takes arbitrary node coordinates, so the solver is unchanged.

**Builder changes needed** (`traxis/layout_slab.py` / `traxis/recess_slab.py`):
1. **Graded radial rings** in the recess O-grid patch: rim circle at R, rings at R − ρ, graded on both sides as in the round mesh. `patch_quads` currently spaces its n_in / n_out rings linearly.
2. **N graded thickness layers** instead of the 2-layer flat interface: 6 at L1, 9 at L2. Layers are global in the layered slab, so every column carries them. Their heights could relax to uniform outside the patch (as the existing warped-interface option does), which keeps the thin layers local, but the DOF count rises anyway.
3. **The fillet node map** applied in (r, z) about the recess axis (a torus fillet). Patch rings are circles r = const, so the round-model map carries over directly.

**Cost estimate** (unverified, from measured references). Base: the thick-frame 3D run from the check (b) diagnosis, which a re-run needs:
- 28.2 M DOFs, host dt 5.33 ns, run dt 4.79 ns, 52,156 steps;
- 9.6 ms/step on the RTX 3060 Ti, 500 s per field;
- peak device memory 5.3 GB, peak host RSS 5.9 GB.

| | 3D fillet L1 (6 layers) | 3D fillet L2 (9 layers, its convergence partner) |
|---|---|---|
| DOFs | ×31/11 = 2.82 → **≈ 80 M** | ×4.27 → ≈ 121 M |
| Stable dt | ≈ 1.8–2.6 ns → 110–140 k steps (×2.1–2.7) | ≈ 1.0–1.2 ns |
| GPU memory | ≈ 15 GB | ≈ 23 GB |
| Host memory | ≈ 17 GB | |
| Fits locally? | **No** (8 GB GPU, 16 GB RAM) | No |
| H200 time, both fields | ≈ 15–35 min + build | ≈ 1–2.5 h |
| Local equivalent if memory allowed | 27 ms/step → 50–65 min per field | |

**Stable dt basis.** In the round model, the fillet elements lower the stable dt from 19.0 ns (nominal) to 2.57 / 1.22 / 0.56 ns at L1 / L2 / L3 (defect; healthy 3.6 / 1.8 / 0.9 ns). The 3D dt is currently 5.33 ns, set by the 0.55 mm patch edges, and would drop to roughly the round fillet value.

**H200 time basis.** The kernel is memory-bound, assumed 4–8× faster than the RTX 3060 Ti.

**Overall.** A filleted 3D check (b) re-run needs the H200 pod, with explicit approval, and about 1.5–3 h of GPU time including a 2-level 3D convergence pair. It also needs the builder work above.

**Cheaper alternative.** Compare a **sharp** round model against the sharp 3D slab, both refined at the corner. This validates the solver chain, but not the filleted tables.

## Files

**Code:** `examples/dataset_step2_fillet.py`.
- Protocol commands: `unit`, `run`, `check1`, `check2`, `cost`, `project`.
- Added commands: `check2_detail`, `patch`, `sliver`. Optional arguments: `run … n0 n1 [rho=<mm>]` and `project <level> [cost_level]`.
- Diagnostic mesh kind `graded`.
- The study solver adds iterative refinement and flagged backward-error acceptance (addendum 1).

**Results:** `docs/research-results/dataset-step2/fillet/`:
- `unit_checks.json`, `unit_sliver.json`, `unit_patch_test.json`;
- `check1_fillet_D30_d1.5.json`, `check1_fillet_D20_d0.75.json`, `check1_fillet_D40_d2.json`, `check1_sharp_D30_d1.5.json`;
- `check2_D30_d1.5.json`, `check2_detail_D30_d1.5.json`;
- `cost_L1.json`, `projection_L1.json`, `projection_L2.json`, `stable_dt_round.json`.

**Order files:** `outputs/dataset-step2/fillet/` (gitignored; backed up to E:).
