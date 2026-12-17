# Dataset step 2: rounded recess corner (fillet) in the round/table model

**Protocol, committed before any run.**

**Scope.** Round (axisymmetric) / table model only.
- The main 3D solver is not changed.
- No tables are built, and no limit elsewhere changes.
- Every run takes ≤ 15 min, with the RAM/commit guard of `traxis.axisym_fd` and the 4 GB swap stop.
- New files only:
  - code: `examples/dataset_step2_fillet.py`
  - results: `docs/research-results/dataset-step2/fillet/`
  - caches: `outputs/dataset-step2/fillet/`

**Motivation.** The check (b) diagnosis (`docs/dataset-step2-checkb-diagnosis.md`) found that the sharp 270° recess corner converges as h^1.1:
- the nominal table mesh is about 1.3–4.6% from the converged scattered field;
- the C2 refined mesh is about 0.6–2.2% from it.

## Geometry: ASSUMPTION

- **Fillet radius ρ = 0.25 mm** at the inside corner where the recess wall (r = R) meets the recess floor (z = d). The recess opens on the bottom face z = 0.
  - This is a typical small corner radius of a flat end mill.
  - It may be updated or randomised later; it is a parameter (`RHO_F`).
- The outer edge (wall meets the open surface, r = R, z = 0) stays **sharp**.
- The material section near the corner is bounded by three pieces:
  - the wall for z ≤ d − ρ;
  - the quarter arc centred at (R − ρ, d − ρ);
  - the floor for r ≤ R − ρ.

## Mesh (round model)

**Base.** The table mesh of `dataset_step2_tables.geometry`, unchanged outside the grading zones:
- nominal H = 1.5 mm;
- fit annuli and ring sources as now;
- absorbing layer from R + 80 mm, 0.54 m long.

**Grading** toward the fillet, ratio 2, with k = 2^(level−1):
- **r:** inside [R − 2h_R, R + 2H], where h_R is the nominal spacing on [0, R]: two nominal elements on each side of the wall, all other r edges as now.
  - k equal intervals on [R − ρ, R];
  - geometric growth outward from R − ρ (first interval 2ρ/k);
  - geometric growth outward from R (first interval ρ/k).
- **z:** global layers, as the tensor grid requires.
  - k equal intervals on [d − ρ, d];
  - growth downward to 0 (first interval 2ρ/k);
  - growth upward to T (first interval ρ/k).
- Remainders smaller than half the last interval are merged into it.

**Fillet map.** The material nodes within LB = 0.8 mm of the corner are moved by a smooth map:
- the wall segment [d − ρ, d] goes onto the arc at 0…45°, linear in angle;
- the floor segment [R − ρ, R] goes onto the arc at 45…90°;
- the map blends into the material with w(t) = (1 − t)³(1 + 3t), t = distance / LB.

The arc carries 2k Q5 elements (≥ 2 at level 1). Curved elements use the isoparametric Q5 map of their GLL nodes, with GLL quadrature. Elements touching the axis are never curved.

**Healthy and defect meshes.**
- The **healthy** plate (a flat plate) is solved on the undeformed grid.
- The **defect** plate is solved on the deformed grid with the recess elements removed.
- All nodes outside the 0.8 mm corner zone coincide, including the fit annuli, sources and receivers.

**Levels:**

| Level | k | Arc elements | Thickness layers (30 × 1.5) | Full DOFs |
|---|---|---|---|---|
| L1 | 1 | 2 | 6 | 199,113 |
| L2 | 2 | 4 | 9 | 297,528 |
| L3 | 4 | 8 | 13 | 430,848 |

For comparison, the nominal sharp table mesh has 2 layers and 69,993 DOFs.

**Sharp reference levels (check 2):**
- S1 = the nominal table mesh;
- S2 = the C2 refined mesh (H/2, 4 layers), from `geometry(refine=True)`;
- S3 = H/4 and 8 layers on [0, R + 80 mm]; the layer stays at H.

## Fixed numerics (all checks)

- **Solves.** Direct CD-consistent frequency-domain solves (`traxis.axisym_fd`: PARDISO, residual ≤ 1e-10) at real frequencies.
- **One time step for every mesh:** dt = 4.793342 ns (the check (b) dt). The CD correction is common to all levels.
- **Clamp.** For n ≥ 2, the clamp radius is that of the **nominal sharp** table mesh at this dt (amendment 3 rule, safety 1.0). It is applied as the same physical radius to every mesh.
- **Frequencies:** f = k / 900 µs for k = 45, 90, 135, 180, 225, 270, 315, 360, 405, 422, i.e. 50, 100, …, 450 and 468.9 kHz. These are 10 points on the table grid, including the top bin.
- **Orders:** 0 … N_max with N_max = ⌈25·D/30⌉ + 2. That is 27 for D = 30, 19 for D = 20, and 36 for D = 40.
  - The largest |T| entry of the last order relative to the largest entry at each frequency is reported. It must be < 1e-3; otherwise the orders are insufficient and that is reported.
- **Quantity (a), far-field table coefficients:**
  - T_n(f) at fit annulus 1 (the table split of `dataset_step2_fdtables.FDShape.split_fd`);
  - all propagating S0/A0/SH0 entries, every order, every frequency;
  - these are the coefficients the dataset propagates to the PZTs 100+ mm away.
- **Quantity (b), check (b) receivers:**
  - the scattered field (defect − healthy), Cartesian x/y/z at P1–P4;
  - excited by the 3D check (b) source (same point forces and projection as `dataset_step2b_accuracy.axi_load`);
  - summed over orders 0–20, per frequency (frequency domain).

## Check 1: convergence (shape 30 × 1.5), PASS/FAIL

Fillet levels L1, L2 and L3.

1. **Judging.** An entry is judged if |entry(L3)| ≥ 1e-3 × the largest |entry(L3)| at that frequency.
   - For (a), the maximum is taken over all orders and entries.
   - For (b), it is taken over receivers and components.
   - Non-propagating entries are excluded.
2. **Measured rate.** β = median over judged entries of log₂(|L1 − L2| / |L2 − L3|), separately for (a) and (b). The 10th and 90th percentiles are reported.
3. **Richardson extrapolation.** L∞ = L3 + (L3 − L2)/(2^β − 1). The extrapolated error of level ℓ is |Lℓ − L∞| / |L∞|, per judged entry, relative to the entry itself.
4. **PASS** if, for both (a) and (b):
   - the largest extrapolated error of L3 over judged entries is ≤ 0.3%; and
   - β ≥ 0.5, i.e. a convergence is actually measured.
5. **Table level** = the coarsest level whose extrapolated error is ≤ 0.3% on both (a) and (b). It sets the cost projection.

The rate is expected to be much faster than the sharp corner's h^1.1. It is reported, not a criterion.

## Check 2: rounded vs sharp (30 × 1.5), information only

Sharp levels S1, S2 and S3 at the same frequencies and orders, analysed with the same rules. Reported:
- the sharp rate;
- the sharp extrapolated error at the nominal mesh (S1) and at the C2 refined mesh (S2), for (a) and (b);
- the difference between the converged rounded and converged sharp coefficients, relative to the sharp ones: worst and median, per frequency, for (a) and (b).

This shows whether rounding changes the physics or only the convergence.

## Check 3: 20 × 0.75 and 40 × 2, PASS/FAIL

Run only if each run fits in 15 min; runs may be split into order ranges, each ≤ 15 min.
- Check 1 is repeated for both shapes: same rules, (a) and (b), receivers and source unchanged.
- Otherwise they are listed as pending for the table queue's convergence check.

## Cost and projection (reported)

- **Cost.** One table order (n = 8, as the PARDISO pilot) with all 404 bins and both fields, on 30 × 1.5 at the table level (L1 if no level qualifies): wall time, CPU time, worker RSS, nnz. Run with 6 workers × 2 threads.
- **Projection.** The 9 nominal tables use orders N_D + 4 (as the v5 projection), scaled per shape by nnz(A) of its fillet mesh at the table level, compared with the v5 sharp projection.
  - The table convergence check is projected from the measured check 1/3 run times (10 frequencies).
  - A full-bin variant is projected from the per-order cost.
- **3D slab.** Whether the 3D check (b) slab can represent the same fillet, and an estimate of its cost. Analysis only; nothing is built.

## Step 0: verification (not a protocol check; failures are fixed before step 1)

1. A curved element on a rectangle reproduces `axisym_harmonic.element_matrices` (relative difference ≤ 1e-12).
2. The deformed defect operators have zero-energy rigid modes: n = 0 axial translation, and n = 1 x-translation (U_r = 1, U_θ = −1).
3. Every fillet mesh of the study has positive Jacobians.
4. The defect section integral ∫ r dA matches the analytic filleted section (relative ≤ 1e-8).

## Run order

1. Step 0.
2. Check 1 runs: L1, L2, L3.
3. Check 1 analysis.
4. Check 2 runs: S1, S2, S3, then the analysis.
5. Cost.
6. Check 3, if the measured run times allow.
7. Projection, then the report.

## Addendum 1: mode sign convention and solver acceptance

Written after the check 1 runs and the first analysis, before any re-analysis. No limit or criterion changes.

### 1. Mode sign convention (analysis)

**Finding.** The first check 1 analysis gave L1 an extrapolated error of 200% on 51 of 1066 judged far-field entries.
- Every one is an exact sign flip: L1 = −L2 to 5 digits.
- They occur almost only at 250 kHz, and only in the A0-cross entries (S0↔A0, A0↔SH0).

**Cause.** `aw.ModeSet` phases each mode so that its largest |in-plane| node value is real positive (`traxis/axisym_waves.py:72`).
- For A0 the top-surface and bottom-surface u_r values are a near-tie.
- On a different thickness mesh the tie can break the other way, which flips the sign of the mode.
- The fillet levels have different far-field thickness meshes (6/9/13 layers), so L1's A0 at 250 kHz has the opposite sign to L2/L3.
- This is a coefficient convention, not physics.

**Fix (analysis only).** Every level's coefficients are compared in ONE mesh-independent convention: each mode's in-plane displacement at the top surface z = T is real positive.
- The factors c are computed from the same Bloch cells and `ModeSet` the split used.
- The coefficients are re-referenced as T'_ij = c_i·T_ij/c_j (`mode_conv`, used by `collect`).
- Measured |Im c| ≤ 1.1e-6, so c = ±1.
- This is applied to fillet and sharp levels alike.
- Quantity (b), physical receiver displacements, is unaffected.
- The stored-convention result is reported alongside.

**Consequence for other work (reported, not changed here).** Any comparison of table coefficients between meshes with different thickness nodes can show the same flips. This includes the table queue's C2 check, nominal vs refined. The production tables at one mesh are internally consistent.

### 2. Solver acceptance (study only)

Some L2/L3 solves at 50 kHz for orders n ≥ 13 stalled at relative residual 1–3e-10, above `RES_TOL` = 1e-10. The PARDISO fallbacks then ran out of memory or hit the swap stop.

The study solver now proceeds in this order:
1. up to 3 steps of iterative refinement with the same factorisation;
2. if the residual is still above `RES_TOL`, it accepts the solve only if the normwise backward error ‖r‖/(‖A‖_∞‖x‖ + ‖f‖) ≤ 1e-13, and prints every such solve as a FLAG;
3. otherwise it uses the existing fallbacks, or raises.

All flagged solves had backward error ≤ 1.2e-17, i.e. machine-level. `traxis.axisym_fd` and `RES_TOL` are unchanged.
