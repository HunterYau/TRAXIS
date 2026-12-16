# Dataset step 2: amendment 4 session (2026-12-15)

Amendment 4 (`docs/dataset-step2-protocol-amendment-4.md`, commit 6219794) was committed before any run it governs.
- No run exceeded 15 min. Swap stayed ≤ 0.13 GB (stop limit 4 GB).
- The queue was **not** launched.

## 1. Results

| Item | Result | Limit |
|---|---|---|
| **Band v4** (20/30/440/470 kHz) | adopted; tables solved only on k = 10…211 (22.2–468.9 kHz, 202 bins); order rule / C1 at 468.9 kHz | — |
| **PARDISO acceptance** (S1 cases, 6 × 602 frequencies) | **PASS**: receivers 5.4e-11 worst (at the near-zero frequency; ≤ 3.4e-12 elsewhere), full vectors 3.4e-12; no fallbacks, no perturbed pivots | 1e-10 |
| **3D refinement, source-matched** R0 vs R1s (h 0.75 mm) | **0.0017%** envelope, < 1e-5 periods | decision input |
| R0 vs R2s (4 layers) | **0.0003%**, < 1e-5 periods | decision input |
| R0 vs R1 (own source, info) / R1 vs R1s (source only) | 0.611% / 0.614%, 0.00077 periods | information |
| **V1**, real-frequency synthesis, 450 µs period | **FAIL** (phase): envelope 5.5e-5, phase **1.11e-5** (order 17) | 1e-4 / 1e-5 |
| **V1**, fallback 900 µs period | **PASS**: envelope 5.3e-6, phase 1.4e-6 | 1e-4 / 1e-5 |
| Queue self-test (PARDISO pool) | stop mid-run, resume, skip on re-run: all correct | — |
| Unit tests (axisym_harmonic, axisym_waves, dataset_band_filter) | 9/9 OK | — |

Files in `docs/research-results/dataset-step2/`:
- `pardiso_acceptance.json`;
- `check_b_3d_refinement_v4.json`;
- `check_b_v1_rf450.json`, `check_b_v1_rf900.json`;
- `fd_pilot_v4.json` (layouts, pilot measurements, projection).

## 2. Check (b), option 3: the 3D slab mesh is converged

**How R1s was built.** R0's nodal forces are applied as point forces through R1's shape functions. R0's space is nested in R1's, so the load work is identical for every R0 field:
- the x-forces and all first moments are reproduced to round-off;
- y-forces that land on the fixed u_y DOFs at y = 0 are dropped, which is exact on admissible fields.

R2's through-thickness nodes differ from R0's, so its lumped source differs too, and it was re-run the same way (R2s).

**Result.**
- The mesh-only change is **0.0017%** (in-plane) and **0.0003%** (thickness).
- The earlier 0.61% was entirely the disc source being re-sampled on the finer mesh: R1 vs R1s is 0.614%.
- My earlier exact-theory estimate of the mesh-only change (0.09%) was an overestimate; the correction method carried its own error.

**Consequences.**
- With the decision rule unchanged, the 3D change entering the decision is 0.0017%. The round model is very likely the less accurate one, and the queue then re-runs check (b) with A3.
- Check (b) itself is unaffected by the source effect, because the round model uses the 3D slab's own point forces.

**For your information (main solver).** The lumped radial disc source (`radial_disc_force`: the body force sampled at nodes, weighted by the lumped mass) changes the incoming wave by about 0.6% between h = 1.5 and 0.75 mm. The wave propagation is converged; the source model is not, at that level. This matters wherever absolute source amplitude or shape is compared across meshes. It does not matter for same-mesh comparisons.

## 3. Item 3: MKL PARDISO

`traxis/pardiso_mkl.py` calls MKL through ctypes: PyPardiso supports only real float64 matrices.

**Method:**
- complex-symmetric PARDISO (mtype 6; K is symmetric to 1.5e-16), METIS ordering;
- the analysis is reused for every frequency of an order;
- the residual ≤ 1e-10 is checked at every frequency, with fallbacks to unsymmetric PARDISO with matching, then SuperLU. None were needed.

**Throughput.**

| Measurement | SuperLU | PARDISO |
|---|---|---|
| One factor+solve, isolated, 65 k DOFs | 0.30 s | **0.14 s** (1 thread), 0.05 s (4 threads) |
| Table order, 30 × 1.5, 202 bins × 2 fields | 77 s (3 workers, commit-limited) | **24.7 s (10 workers × 1 thread)** |
| Commit per worker (table mesh, 3.0 M nonzeros) | 4.3 GB reserved | **1.0 GB** (mostly the model build) |
| Refined C2 order (6.75 M nonzeros) | 1 worker, about 1 s per solve | 68 s per order, 6 × 2, 1.8 GB per worker |

**Layouts** (30 × 1.5, one order, workers × threads):

| Layout | Order wall time |
|---|---|
| 10 × 1 | **24.7 s** |
| 6 × 2 | 27.5 s |
| 4 × 3 | 29.7 s |
| 3 × 4 | 34.1 s |

12 × 1 does not fit the commit headroom.
- Running concurrently, each solve takes about twice as long as in isolation (0.42 s vs 0.22 s per frequency at 10 × 1): this is the hardware limit (memory bandwidth, 8 performance + 4 efficiency cores).
- Submitting both fields together, with one field per worker, saved about 20% of scheduling overhead.

**Pagefile.** PARDISO removes the commit limit (1 GB per worker instead of a 4.3 GB reservation), so **no pagefile change is needed**. For reference, C: has 27 GB free. The queue will add about 7 GB of order caches; the fit-node fields stored for C9 make each order about 10 MB.

## 4. Item 4: check (b) by real-frequency synthesis

**Valid as a test of the round model against the 3D slab.** The real-frequency records are the periodic steady state of the same CD scheme:
- the same matrices, Δt and absorbing layer;
- the exact burst DTFT;
- the same W4 band;
- at 900 µs the period wrap is negligible.

V1 measures what remains: period wrap plus the record-truncation leak of the time-stepped side. Against the round model's own time-stepped records it is 5.3e-6 envelope and 1.4e-6 periods, about 0.2% and 0.07% of the check (b) limits (0.3%, 0.002 periods).

**Limitation.** V1 measures the round model's truncation leak. The 3D record's leak is of the same kind (same 250 µs record, same filter) but is not measured separately.

**At 450 µs** the wrap is 5.5e-5 envelope and 1.1e-5 periods, which fails V1's phase limit. Check (b) therefore uses **P = 900 µs, 405 bins** (20–470 kHz), as amendment 4 allowed.

**Projected time: 1.9 h** (target ≤ 3 h).

| Task | Hours |
|---|---|
| A0 incident | 0.17 |
| A1 incident | 0.23 |
| A2 incident | 0.44 |
| Decision | 0.05 |
| A3 re-run (defect + healthy) | 0.96 |

N_x ≈ 32 from the pilot's contribution estimate (orders run N_x + 4).

**Risk for C9.** The 450 µs wrap measured in V1 (about 5e-5 at the check (b) receivers) suggests that **C9** (near-field, unit-spectrum ring sources, limit 1e-4) may be close.
- If C9 fails, the queue halts after the tables, before Diligent.
- The options would then be a 900 µs table grid (404 bins: nominal tables about +2 h) or a measured wrap correction.
- I flag this now so the decision can be made in advance if you prefer.

## 5. Projected queue (PARDISO, band v4, current commit limits)

These are estimates from `fd_pilot_v4.json`:
- N per shape is N30 × D/30, with N30 = 25 from the decay at 468.9 kHz (1.7e-4 at n = 24, 1.3e-11 at n = 32);
- Diligent N is scaled by f_rule/468.9 kHz.

| Part | Hours |
|---|---|
| Check (b) (A0/A1/A2 incident, decision, A3 re-run) | **1.86** |
| 9 nominal tables (40 mm C1 tables and 20 × 0.75 first: 1.02) | **2.01** |
| Mesh convergence C2 (20 × 0.75, 40 × 2; all orders, under 2 h) | **1.04** |
| C5 + C4/C7/C8 + C9 | **0.24** |
| Diligent (16 shapes) + analysis | **2.25** |
| Tolerance grid (19 shapes, 51 bins) + report, **last** | **1.30** |
| **Total** | **≈ 8.7 h** (was ≈ 30 h with SuperLU) |

**Order:** check (b) → 40 mm tables, 20 × 0.75 → C2 → C5 → other tables → C4/C7/C8 → **C9** → Diligent → **tolerance grid (last)**.

## 6. Commands (unchanged)

```
cd C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.worktrees\dataset-scattering-tables
set PYTHONPATH=.
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue run --workers 10     :: launch / resume
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue console              :: debug console (2nd window)
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue stop                 :: safe stop (exits before the next solve batch)
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue status | plan
```

After a HALT: read `outputs/dataset-step2/queue/HALT.json`, decide, then delete it to continue.
