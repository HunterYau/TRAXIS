# Dataset step 2: scattering-table optimization, results

Protocol: `docs/dataset-step2-optimization-protocol.md` (addenda 1–2). Code:
- `examples/dataset_step2_localmesh.py` (mesh kinds `local_*`);
- `examples/dataset_step2_optim.py` (`v1`, `v2`);
- `examples/dataset_step2_fillet.py` (`run`, `cost`).

Machine-readable results: `docs/research-results/dataset-step2/optim/`, plus the fillet `cost_*.json`.

## O1. Local corner refinement

**Every variant tried**, in order. All are Q5 GLL with a 2-layer nominal base on the fillet r edges.
- **V1:** healthy fields against the nominal sharp mesh, worst over 8 orders × 10 frequencies × 7 load columns, at all nodes outside the span where the meshes differ. Limit 1e-6.
- **V2:** fit-annulus 1 far-field T against the converged L∞, using the check-1 mask. Limit 0.3 %.

| Mesh kind (zone, transition) | Level | V1 30 × 1.5 | V2 30 × 1.5 worst | Receivers worst | s/order (10 f, 4 × 3) |
|---|---|---|---|---|---|
| `local` (R − 2h … R + 2H, one 1.5 mm 3:1 column) | L1 | 1.72e-5 **FAIL** | not run | | |
| `local_z750_750_w187.5` (R ± 0.75 mm, 187.5 µm transitions) | L1 | 4.76e-7 PASS | 0.435 % **FAIL** | 0.088 % | 4.29 |
| `local_z1750_1750_w187.5` | L1 | 7.81e-7 PASS | 0.354 % **FAIL** | 0.071 % | 4.31 |
| **`local_z750_750_w187.5`** | **L2** | **5.59e-7 PASS** | **0.293 % PASS** | 0.056 % | 4.56 |
| `local_z1750_1750_w187.5` | L2 | 1.19e-6 **FAIL** | 0.247 % PASS | 0.050 % | 4.61 |
| `local_zaxis_750_w187.5` (axis … R + 0.75) | L1, L2 | INVALID | INVALID | | |
| *global fillet (reference)* | L1 | — | 0.177 % | | 12.67 |
| *global fillet (reference)* | L2 | — | < 0.3 % | | 23.89 |

The axis-zone runs are invalid for two reasons:
- the fine elements at the axis carried GLL nodes where the axis column needs GLJ nodes;
- `locate()` served inactive base elements.

Both are now guarded: a zone may not start at the axis, and `locate()` raises inside the refined region. The guard confirms that no other variant ever located a receiver or load inside the refined region.

**Generalization check** (added in addendum 2, not one of the user's criteria). The design was run on the two other check-3 shapes against their converged references:

| Mesh | Shape | V1 | V2 worst | s/order |
|---|---|---|---|---|
| `local_z750_750_w187.5` L2 | 20 × 0.75 | 1.34e-5 **FAIL** | 1.77 % **FAIL** (n = 1, 375 kHz S0↔A0, 1.3e-3 of the frequency maximum) | 4.71 (global L2 27.9) |
| `local_z750_750_w187.5` L2 | 40 × 2 | 2.19e-6 **FAIL** | 0.156 % PASS | 4.48 (global L2 30.7) |
| `local_zcol2_750_w187.5` L2 (fine layers over the floor from the 2nd r edge) | 20 × 0.75 | 3.17e-5 **FAIL** | 0.62 % **FAIL** | 4.90 |

**Why V1 cannot pass for every shape.** The healthy reflection is set by the nominal mesh's own error, not by the transition.
- The 2-layer nominal cell's A0 wavenumber error at 469 kHz, against a 16-layer cell, is 1.7e-6 for d = 0.75 mm, 2.7e-7 for d = 2 mm and 6.4e-8 for d = 1.5 mm. The cause is the thick 2.43 mm Q5 layer when d = 0.75.
- Any refined region is therefore an impedance step of this size. The V1 results rank the same way: 1.3–3e-5, 2.2e-6, 5e-7.
- Against this nominal mesh, the 1e-6 limit can be met only where the nominal cell is already accurate to about 1e-7 (d = 1.5 mm).
- In the tables, the transition reflection of the incident field appears in both the healthy and the defect solves and cancels in their difference. Only the scattered field's reflection off the transition remains (about 1e-6 × T). This is context; it does not relax the user's limit.

**Speedup** of the design that passes both user criteria (30 × 1.5, `local_z750_750_w187.5` L2; 78,078 active DOFs, nnz 4.04 M):

| Measure | Local L2 | Global fillet L1 | Global fillet L2 | Nominal sharp |
|---|---|---|---|---|
| 10-frequency study, s/order (4 × 3) | 4.56 | 12.67 (×2.8) | 23.89 (×5.2) | |
| 404-bin order n = 8 at 6 × 2, s | **59.2** | 282 (×4.8) | | ≈ 49 |

**Verdict for O1.**
- The user's stated criteria (30 × 1.5) **PASS** for `local_z750_750_w187.5` at level L2: V1 5.6e-7 ≤ 1e-6, and V2 0.293 % ≤ 0.3 % (2 % margin). The speedup is 4.8× against global L1 for a 404-bin order (2.8× in the 10-frequency study); a table order then costs about 1.2× the nominal sharp order.
- This passing design was selected after earlier variants failed V2, so its 2 % margin is not an independent confirmation.
- It does **not** generalize:
  - 20 × 0.75 fails both checks (V1 is physically unattainable against this nominal mesh; V2 fails 1.77 %, or 0.62 % with floor coverage);
  - 40 × 2 fails V1.
- **It is not adopted for table production** without a per-shape design and check. The projections below keep global meshes where the local design is not verified.

## O2. PARDISO and worker configuration (O1 local L2 mesh, 30 × 1.5)

**Deviation from the protocol.** The protocol's short 32-bin set would be dominated by pool start-up and assembly, so every configuration instead ran one full **404-bin order** (n = 8, healthy + defect). That is the production workload.

**Reference:** 6 × 2, default iparm, contiguous frequency chunks, i.e. the cost run of O1.

**Differences** are measured three ways, as the maximum over bins of |ΔT| / max|T| at each bin:
- over all bins;
- over bins ≥ 50 kHz (the study band starts at 50 kHz);
- against the table maximum.

| Layout W × T | iparm | Chunks | Order wall (s) | Worker RSS (GB) | ΔT1 all bins | ΔT1 ≥ 50 kHz | ΔT1 / table max | ΔT2 ≥ 50 kHz |
|---|---|---|---|---|---|---|---|---|
| 6 × 2 (repeat) | default | contiguous | 59.7 | 0.45 | **0** (bit-identical) | 0 | 0 | 0 |
| **12 × 1** | default | contiguous | **53.2** | 0.41 | 3.4e-4 | 1.2e-8 | 3.5e-9 | 3.1e-10 |
| 12 × 1 | default | interleaved | 52.1 | 0.43 | identical to 12 × 1 | | | |
| 4 × 3 | default | contiguous | 65.9 | 0.47 | 5.8e-5 | 4.1e-10 | 4.6e-10 | 4.6e-11 |
| 3 × 4 | default | contiguous | 77.6 | 0.49 | 4.6e-4 | 1.3e-9 | 3.6e-9 | 2.0e-10 |
| 2 × 6 | default | contiguous | 77.0 | 0.49 | 1.2e-3 | 6.6e-9 | 9.2e-9 | 3.0e-10 |
| 6 × 2 | default | interleaved | 59.1 | 0.46 | **0** | 0 | 0 | 0 |
| 6 × 2 | parallel METIS (iparm[1] = 3) | contiguous | 59.4 | 0.46 | **0** | 0 | 0 | 0 |
| 6 × 2 | two-level factorization (iparm[23] = 1) | contiguous | 57.9 | 0.45 | 7.1e-4 | 3.4e-8 | 5.6e-9 | 1.5e-9 |
| 4 × 3 | two-level factorization (iparm[23] = 1) | contiguous | 64.1 | 0.46 | 9.1e-4 | 3.4e-8 | 7.2e-9 | 1.5e-9 |

**Findings.**
1. **Results are deterministic for a given thread count and factor mode.** Repeating a configuration, changing which worker solves which bin, or using parallel METIS gives bit-identical tables. Changing the thread count or the factor mode changes the rounding of each solve; the solve residuals are about 1e-11 in every configuration.
2. **The bins below about 40 kHz are ill-conditioned for the table.** The modal-fit condition number there is 1e3–1.6e4, and the scattered field is a small difference of large fields.
   - Rounding-level changes move T1/T2 by up to 2e-3 of the per-bin maximum.
   - Individual judged entries (≥ 1e-3 of the bin maximum) at 22–30 kHz move by up to 11 % (T1) and 160 % (T2).
   - From 50 kHz up the differences are ≤ 3.4e-8 (T1) and ≤ 1.5e-9 (T2) of the bin maximum. They are ≤ 1.5e-8 of the table maximum everywhere.
   - These bins carry very little burst energy, but this limits any per-bin accuracy statement below 40 kHz. Under the band-limited rule it is to be judged on bursts.
3. **Fastest configuration: 12 × 1** at 53 s per order, against 60 s for 6 × 2 (×1.12). Interleaving the chunks adds 2 %, within run-to-run noise.
   - On the local mesh 12 workers need about 5 GB of RAM.
   - On the global fillet meshes (2.5–5× the DOFs) the worker RSS is 1.03 GB measured on global L1 (L2 and L3 larger, unmeasured). Twelve such workers need about 12 GB, more than the 7–10 GB free, so 6 × 2 stays the layout for global meshes.
   - Two-level factorization saves 3 % at 6 × 2 and is not worth a change of rounding. Parallel METIS gives no gain at 2 threads.

**Adopted.** 12 × 1 for meshes whose 12 workers fit in RAM, otherwise 6 × 2. Moving from 6 × 2 to 12 × 1 changes T1 by up to 1.2e-8 of the bin maximum at ≥ 50 kHz (3.5e-9 of the table maximum). That is rounding, not a model change, but it is **above the 1e-10 "unchanged" level**, so it is reported as such. O2b therefore compares within one fixed layout, where the floor is exactly 0.

## O2b. Redundant work (verification: results unchanged to ≤ 1e-10)

**Profile** of one 404-bin order (local L2 30 × 1.5, 6 × 2, 59.2 s wall, 320 s of worker time):

| Stage | Share of worker time |
|---|---|
| PARDISO factorization (phases 11 + 22) | 45 % |
| Solve (phase 33, 7 right-hand sides) | 27 % |
| **Residual check** | **21 %** |
| System build | 4 % |
| Refinement | < 1 % |

The main process adds 1.2 s of shape set-up per shape, 0.5 s of load assembly per order and 2.2 s of `split_fd` (0.9 s from the 2nd order on).

| Candidate | Finding | Effect | Verification | Decision |
|---|---|---|---|---|
| **Residual `K @ x` with real K, complex x** | scipy copies K to complex on every call, 808 times per order. Now one real product on the interleaved (re, im) columns (`traxis.axisym_fd.kx`), computed in place in the study solver. | residual 40 → 22 ms per call; order **59.2 → 52.5 s (−11 %)** at 6 × 2; 53.2 → 44.6 s at 12 × 1 | **bit-identical**: T1, T2 and receivers of the whole 404-bin order at 6 × 2 and at 12 × 1; the production path `fd.solve` (fields and residuals) and `kx` on 1-D and 2-D input | **adopted** (core `_residual` and study solver) |
| Re-assembly of K00/K01/K11 for every order (`_task` clears `mesh._cache`) | cached system build would take 0.15 s instead of 1.34 s per task | ≈ 2 % of the order | identical (cached system equals cold system bitwise) | not adopted: costs +0.37 GB per worker per field on the local mesh, +1.0 GB on global L1, which rules out 12 × 1 and risks the RAM guard |
| PARDISO symbolic analysis per task and order | 0.52 s per task. The pattern is identical across orders n ≥ 2 at the same clamp radius (checked n = 8/9; n = 2/20 differ in clamp). | ≈ 1–2 % | — | not adopted: small gain, and a worker-level cache of handles across orders adds memory and state |
| Factorization reuse across frequencies or orders | each frequency and order has a different matrix. Reuse is only possible as a preconditioner for an iterative solve, which does not reproduce the direct solve to 1e-10. | — | — | not applicable |
| Bloch mode sets (`split_fd`) | already cached per frequency across orders | — | — | nothing to remove |
| Mesh build in workers | already cached per worker (`_MESH`) | — | — | nothing to remove |
| Diagnostics | the check (b) receiver column is study-only; production `FDShape` solves only the 6 source columns. The fit diagnostics (cond, SVD) are 0.1 % of the order. | — | — | nothing to remove |
| Healthy solves | each (D, d) mesh has its own r/z edges, so no healthy field is shared across shapes. V1 shows that different discretizations differ at about 1e-6, far above 1e-10. Exact reuse exists only within the fixed-grid fillet-radius family (O3). | — | — | reuse only in O3 |

**Combined O2 + O2b** on the local L2 mesh: 404-bin order **44.6 s** at 12 × 1, against 59.7 s (6 × 2, before), i.e. ×1.34.
- Against global fillet L1 (282 s) that is ×6.3.
- The O2b part is bit-identical. The 12 × 1 part changes rounding as reported in O2.

## O3. Interpolation

All runs use the O1 local L2 mesh at 30 × 1.5, with T1 in the top-surface convention. The smallest |u_top| / max|u| is 0.72 for S0 and 1.0 for A0 and SH0, so the convention never flips. Judged entries follow the check-1 floor (addendum 4).

**Frequency interpolation.** The dense direct data are 404 bins × orders 0–27 at 12 × 1.
- Held-out points: all bins not used to build the interpolant, for coarse-grid offsets 0–2, plus 12 off-grid direct solves at the sharpest features.

| Scheme | m = 2 | m = 3 | m = 4 | m = 5 | m = 6 |
|---|---|---|---|---|---|
| Cubic spline | **FAIL** (3.4 %) | **FAIL** (35 %) | **FAIL** (110 %) | **FAIL** | **FAIL** |
| AAA | **FAIL** (0.67 % held-out; 0.61 % at offset 1) | PASS (≤ 0.077 %, off-grid ≤ 0.025 %) | PASS (≤ 0.089 %, off-grid ≤ 0.023 %) | PASS (≤ 0.118 %, off-grid ≤ 0.092 %) | **FAIL** (up to 8.5 %) |

- AAA passes at m = 3–5 on every held-out point. The verdict for AAA at m = 4 is PASS on this shape.
- The m = 2 failure, where more data gave a worse fit, shows the rational fit is not robust. Production use would need a per-table guard (direct spot checks) and validation on other shapes.

**Fillet-radius interpolation.** Fixed grid, 5 radii, orders 0–27, 10 study frequencies.
- The healthy solve is shared, and its reuse is bit-identical (checked at n = 5).

| Interpolant | Held-out radius | Worst | Entries over 0.3 % / judged | Worst at | Verdict |
|---|---|---|---|---|---|
| R-cubic | 0.25 mm | 3.66 % | 7 / 1066 | n = 1, 450 kHz, S0/A0 | **REJECTED** |
| R-quad | 0.1875 mm | 4.69 % | 71 / 1071 | n = 1, 450 kHz, S0/A0 | **REJECTED** |
| R-quad | 0.3125 mm | 45.2 % | 64 / 1062 | n = 1, 450 kHz, S0/S0 | **REJECTED** |

The median errors are 1e-3 to 1e-2 %. The failures concentrate near 450 kHz, where the rounded-vs-sharp difference was largest in the fillet study and the entries change by up to 28× over 0.125–0.375 mm. **Radius interpolation is rejected.**


**Deviation in O3.** The judged-entry floor follows addendum 4 (the check-1 rule). The per-order floor of addendum 3 judged rounding-noise orders. Its output is kept as `o3_freq_heldout_bins_per_order_floor.json`.

**Verdicts.**
- **Frequency interpolation:** AAA from every 3rd, 4th or 5th bin PASSES on 30 × 1.5 local L2. Cubic splines are REJECTED.
- **Fillet-radius interpolation:** REJECTED.
- **AAA is not adopted for production yet:**
  - it is validated on one shape and mesh;
  - its m = 2 failure shows a sampling-dependent break-down;
  - production would need a per-table guard: direct solves at a few held-out bins per order, with a fallback to direct solves on failure.

## O4. GPU and distributed computing (estimates only; nothing implemented)

**Measured basis** (MKL PARDISO, 12 threads, order 8, 30 × 1.5):

| Mesh | Reduced DOFs | nnz(K) | nnz(L) | GFLOP per factorization | Factorization | Solve (6 RHS) | 404-bin order (both fields) |
|---|---|---|---|---|---|---|---|
| Local L2 | 75,165 | 4.0 M | 7.4 M | 2.7 | 0.039 s | 0.035 s | 44.6 s (12 × 1) |
| Global fillet L1 | 196,365 | 10.6 M | 23.3 M (373 MB) | 13.2 | 0.130 s | 0.101 s | **242 s** (6 × 2, after O2b; was 282 s; bit-identical) |
| Nominal sharp | 69,225 | 3.6 M | 6.9 M | 2.5 | 0.036 s | 0.033 s | |

**Work and throughput.**
- One global-L1 order is about 12.5 TFLOP: 808 factorizations plus the solves.
- All 9 fillet tables at L1 (264 orders) are about 3.3 PFLOP.
- The local CPU sustains about 52 GFLOP/s on this workload.

| Option | Runtime (all-L1 fillet tables, now 16–18 h locally) | Memory | Cost | Complexity | Assessment |
|---|---|---|---|---|---|
| **RTX 3060 Ti, GPU sparse direct (cuDSS, complex symmetric)** | FP64 peak about 0.25 TFLOPS. Sparse fronts of a 2-D problem reach perhaps 20–40 % of it, i.e. 50–100 GFLOP/s, so **×1–2** (×2–3 with the CPU running in parallel) | factor 373 MB, fits 8 GB | none | new solver backend and its validation (rounding differs, as in O2), about 1–2 days | **not a clear win** (FP64-starved consumer GPU) |
| **H200 (cuDSS, batched frequencies)** | FP64 about 30 TFLOPS (60 with tensor cores), but small 2-D fronts and launch overhead keep efficiency low. Estimate 8–30 ms per factor+solve, so 7–25 s per order (**×10–30**) and **0.5–2 h** for all 9 tables | fits easily | GPU hours × the pod's hourly rate (**must be rechecked**), plus 1–2 h of pod time for setup and validation | as above, plus Linux deployment, data transfer and a GPU-vs-CPU acceptance check; about 2–3 days | **large wall-time win, but uncertain** (efficiency unmeasured) |
| **Distributed CPU** (cloud cores, one (shape, order) per job) | about 210 core-hours, so ~1–2 h wall on 100–200 cores | 1–2 GB per job | about 210 core-hours × the provider's per-core price (unverified) | packaging MKL PARDISO on Linux, a job splitter and a merge; results differ by rounding; about 1 day | moderate win in wall time, low risk |
| Already-validated local optimizations | 16.2 h (below) | fits | none | done | baseline |

**Verdict.** No option is a "big, clear win" that justifies implementation now.
- The table set finishes locally in about 16–18 h, i.e. overnight.
- The H200 route could shorten it to about 1–2 h, but its efficiency is unmeasured, and it needs a new solver backend, cloud approval and a pod price check.
- The cheaper lever is validating AAA frequency interpolation per shape, which could cut the local time by about 3×.
- **Nothing is implemented; asking first.**

**3D slab (estimate only).** Local corner refinement would also apply to the 3-D fillet check (b).
- The fine layers sit only in a ring around the recess wall, about 94 mm × 1.5 mm in plan. DOFs stay near the 28 M of the nominal thick-frame slab, against about 80 M for global layers.
- The explicit stable dt is still set by the fillet elements, at about 1.8–2.6 ns (110–140 k steps).
- Estimate: about 29–31 M DOFs and 6 GB of device memory, i.e. **about 20–25 min per field on the RTX 3060 Ti, if it fits**. This is unverified.
- It needs 3-D conforming hexahedral transitions, which is substantial builder work. V1 shows such transitions reflect at the level of the coarse mesh's own dispersion error.
- The global-layer route remains H200-only (fillet results: ≈ 80 M DOFs, 1.5–3 h).

## Updated projections (local CPU, i7-12700F, 16 GB)

The O2b residual (−14 % measured on global L1, bit-identical) is applied everywhere. The 30 × 1.5 table uses the validated local L2 mesh at 12 × 1 (44.6 s × 29 orders). Every other shape keeps the global fillet meshes at 6 × 2, because local refinement is not validated for them.

| Scenario | Before (fillet study) | Now |
|---|---|---|
| Nine fillet tables, all L1 | 74,561 s = 20.7 h | 64,030 s → with local 30 × 1.5: **58,300 s = 16.2 h** |
| Nine fillet tables, 20 × d at L2 (check-3 rule) | ≈ 83,400 s = 23.2 h | **≈ 65,900 s = 18.3 h** |
| Nine fillet tables, all L2 | 31–39 h | ≈ 27–33 h (×0.86, not measured at L2) |
| Nominal sharp tables (v5) | 14,487 s = 4.0 h | ≈ 3.0 h at 12 × 1 (×0.75 measured on the similar-size local mesh; not measured on the nominal mesh) |
| *If* AAA m = 4 with a 1-in-16 guard were validated for all shapes | — | about ×0.32, so **≈ 5.2 h** (all-L1 scenario); not adopted |
| Table convergence check (10-frequency, 3-level pair 20 × 0.75 + 40 × 2) | 1.5 h, **already run (check 3)** | ≈ 1.3 h if repeated (×0.86) |

The per-shape global-L1 table times scale from the measured 242 s order by nnz (`projection_L1.json` × 0.859).
