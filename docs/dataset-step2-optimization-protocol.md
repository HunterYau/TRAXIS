# Dataset step 2: scattering-table optimization, protocol

**Committed before any verification run.** This continues the fillet study (`docs/dataset-step2-fillet-results.md`) and the earlier pilot harness (commit fe1957e).

**Limits.**
- Each test is ≤ 15 min. Longer work is split into order chunks of ≤ 15 min, and anything that cannot be split is asked first.
- Local CPU only. No paid cloud use. GPU/distributed (O4) is estimates only.
- RAM guard and the 4 GB swap stop as before. Commit locally, no push.

**Reference data** (fillet study, unchanged):
- converged fillet reference L∞ for 30 × 1.5: `outputs/dataset-step2/fillet/fillet_D30_d1.5_{a_far_field,b_receivers}_Linf.npz`, with the judged-entry masks from check 1;
- global fillet levels L1–L3 (`fillet_D*_L*`);
- the nominal sharp table mesh (`sharp_mesh(D, d, 1)` = `dataset_step2_tables.geometry`).

**Fixed numerics** (as the fillet study):
- 10 study frequencies (50 … 468.9 kHz) unless stated;
- dt = 4.793342 ns;
- clamp radii from the nominal sharp mesh;
- solver = PARDISO plus the study's refinement and flagged backward-error acceptance;
- table coefficients in the top-surface mode convention (`mode_conv`), so that A0 has one sign convention across meshes, frequencies and radii.

## O1. Local corner refinement

**Mesh.** `examples/dataset_step2_localmesh.py`, mesh kind `local`.
- The base is the nominal 2-layer tensor mesh on the fillet's r edges (nominal outside [R − 2h_R, R + 2H]).
- In those zone columns, the fillet level's fine thickness layers replace the coarse ones. An even per-half count is made odd by splitting the thickest layer.
- One conforming transition column on each side uses a recursive strip template; m = 3 is the 3:1 quad template.
- All elements are Q5 GLL with a diagonal mass. The far field and the Bloch cell are nominal (2 layers).
- The refined region is the zone plus the two transition columns: 10.5–19.5 mm for 30 × 1.5.

**Structural verification (step 0)**, all 9 meshes:
- rigid modes ≤ 1e-12;
- ∫ r dA exact to ≤ 1e-12 (healthy plate; defect = plate − recess + fillet sliver);
- conformity: linear-field strain energy equal to the nominal mesh's to ≤ 1e-8.

**V1, no transition reflections.**
- **Solves:** healthy solves on the local L1 mesh and on the nominal sharp mesh, 30 × 1.5. The same loads (6 ring sources and the check (b) source column), 10 study frequencies, orders 0, 1, 2, 5, 10, 15, 20, 27.
- **Compared nodes:** every node outside the refined region, on both sides of it, matched by coordinate (identical elements there).
- **Metric:** for each order, frequency and load column, max|u_local − u_nominal| / max|u_nominal| over the compared nodes and components.
- **PASS if the worst value is ≤ 1e-6.**

**V2, far-field accuracy.**
- **Quantity:** the 30 × 1.5 fillet far-field coefficients T (fit annulus 1, all orders 0–27, 10 frequencies) on the local L1 mesh, against the converged reference L∞.
- **Judged entries:** the check 1 mask (entries ≥ 1e-3 of the frequency maximum).
- **Error:** relative to each entry, as in check 1.
- **PASS if the worst error is ≤ 0.3 %.**
- **Reported alongside (information):** the check (b) receivers against their L∞; local L2 and L3 if each run fits in 15 min; and the same comparison for 20 × 0.75 (local L2) and 40 × 2 (local L1) against their check 3 references.

**Speedup.** Wall time per order:
- at 10 frequencies, with the check 1 layout (4 × 3), against global L1;
- for one 404-bin order at 6 × 2 against the measured global L1 cost (282 s).

## O2. PARDISO and worker configuration (local mesh)

**Test case:** order 8 on the local L1 30 × 1.5 mesh, a fixed short set of 32 bins (every 13th bin, plus the last), healthy and defect.

**Grid.**
- Layouts W × T: 12 × 1, 6 × 2, 4 × 3, 3 × 4, 2 × 6.
- On the best layout, PARDISO ordering (iparm[1] = 2 METIS, 3 parallel METIS) and factor mode (iparm[23] = 0, 1).

**Choice:** the fastest configuration whose T1 differs from the reference configuration by no more than the measured rounding floor (O2b). The worker memory peak is reported.

## O2b. Redundant work (results unchanged)

**Candidates:**
- assembly repeated per order and worker (K00/K01/K11 rebuilt for every order);
- symbolic analysis repeated where the pattern is unchanged;
- solve-phase refinement and residual work beyond what the acceptance rule needs;
- redundant healthy solves (shared only where the healthy problem is identical, e.g. the same grid for several fillet radii);
- per-frequency Bloch mode sets, mesh rebuilds and diagnostics in the order loop;
- caching.

**Verification.** Each change must leave the order results (T1, T2, receivers) unchanged to **≤ 1e-10 relative** to the per-frequency maximum entry.

**Rounding floor.** Any change that alters the floating-point operation order changes PARDISO's output at the level of the conditioning-limited floor. The pilots already show up to 1.7e-9 (relative to the table maximum) just from the thread count. So the floor is measured first: the same configuration run twice, and the same run with a different thread count.
- A change is "unchanged" if it is bit-identical, or within 1e-10.
- A change whose differences are at the measured floor but above 1e-10 is reported as such, and is not adopted as "unchanged" without saying so.

## O3. Interpolation (each validated at held-out points; one consistent A0 sign convention)

**Frequency interpolation.**
- **Interpolant:** T(f) per entry, built from a subset of the 404 bins: every m-th bin, plus band edges and mode cut-on bins. The scheme is chosen before validation; a rational (AAA) and a piecewise-cubic variant are tested.
- **Held-out points:** direct solves at frequencies not used to build the interpolant. These include frequencies near the |T| resonances (local maxima) and minima found in the dense data, plus off-grid frequencies between bins near the sharpest features.
- **Rejected** if any held-out judged entry (≥ 1e-3 of the frequency maximum) misses 0.3 % relative to its direct solve.

**Fillet-radius interpolation.**
- **Interpolant:** T(ρ) per entry from a set of radii on one fixed grid (the healthy problem is then identical and solved once).
- **Held-out point:** a radius not used to build it, solved directly.
- **Rejected** if any judged entry misses 0.3 %.
- **Radius meaning:** "radius" is read as the fillet radius ρ (the parameter that may be randomised), not the recess radius. Recess-radius interpolation is reported as an estimate only.

## O4. GPU and distributed computing

Estimates only: runtime, memory, cost and complexity. No implementation unless the estimate shows a big, clear win, and then only after asking.

## Reporting

- One update per finished optimization.
- At the end, the full report: PASS/FAIL per check, rates and extrapolated errors, cost per table order, the projected time for the 9 nominal tables and the convergence check, and 3D feasibility, all updated with the adopted optimizations.

## Addendum 1 (after V1 on the first design, before any V2 run)

**First design failed V1.** The `local` mesh (zone [R − 2h_R, R + 2H], one full nominal-width 3:1 transition column per side) failed V1 at 30 × 1.5 L1.
- Worst: **1.72e-5** (n = 15, 468.9 kHz, check (b) column), against the 1e-6 limit.
- The error peaks just outside the transition (19.5–22 mm) and is 2–9e-7 further away. It grows with frequency (1e-10 at 50 kHz).
- The base mesh without the local layers matches the nominal mesh to 6e-10. The difference therefore comes from the transition and zone elements, not from the base mesh.

**Diagnosis.** Variant sweeps at n = 15 (`examples/dataset_step2_localmesh.py` options):

| Variant | Worst |
|---|---|
| Wider transition (2 or 3 columns) | 2.9e-5, 3.8e-4 |
| Moved inner template point | 1.6–1.8e-5 |
| Narrow transition sub-columns, w = 750 / 375 / 187.5 / 94 µm | 2.1e-6, 1.15e-6, 1.05e-6, 1.01e-6 |
| w = 187.5 µm with the fine-layer zone narrowed to R ± 1.75 mm | 7.8e-7 |
| w = 187.5 µm with the fine-layer zone narrowed to R ± 0.75 mm | 4.8e-7 |

R ± 0.25 mm is not possible, because the fillet map reaches the base elements.

The 2-layer nominal cell's A0 wavenumber differs from the refined cell's by up to 6e-8 at 469 kHz. Any fine-layer region is therefore a weak impedance step, and it shrinks with the region's width. A wide transition column of distorted elements adds a stronger one.

**Revised design (adopted for O1).** Mesh kind `local_z750_750_w187.5`:
- fine thickness layers in [R − 0.75, R + 0.75] mm (snapped to the fillet r edges);
- conforming transitions in 187.5 µm sub-columns on each side;
- everything else as the nominal 2-layer mesh on the fillet r edges.

**V1 result.** On the full V1 set (8 orders × 10 frequencies × 7 load columns), the revised mesh **PASSES at 4.76e-7**. The compared nodes are all nominal nodes outside 12–18 mm, the span where the r edges differ from the nominal mesh.

**V2** is run once on this revised design, with no further mesh changes before its result is recorded.

## Addendum 2 (V2 on the revised design: FAIL)

**V2 fails.** `local_z750_750_w187.5`, 30 × 1.5, L1, against L∞: worst **0.435 %** (limit 0.3 %), median 0.0011 %.
- Three judged entries exceed the limit, all at 1.4–2.5 % of the frequency maximum.
- The worst entry is n = 8 at 422 kHz, S0/S0 (1, 1). For comparison, global L1 had 0.177 % worst; that entry is 0.106 % on global L1.
- Receivers: 0.088 % worst.
- Speed: 4.3 s/order, against 12.7 s/order for global L1 (×2.96).

**Next variants, tried in this order.** The table records every variant tried, including failures.
1. A wider fine zone, R ± 1.75 mm.
2. Finer zone layers (local L2) at R ± 0.75 mm.

Each must pass V1 (full set) first. The variant chosen then gets an independent V2-type check on 20 × 0.75 and 40 × 2 against their check 3 references, so the choice is not tuned to the 30 × 1.5 reference alone.

## Addendum 3 (O3 details, fixed before any O3 data exist)

**Common to both interpolations.**
- **Mesh:** the O1 mesh `local_z750_750_w187.5` L2, 30 × 1.5.
- **Coefficients:** T1, all orders 0–27, in the **top-surface convention**. Each mode's factor c = u_top/|u_top| of its in-plane displacement is computed at every frequency used. The minimum |u_top| / max|u| over the band is reported, so that a sign flip of the convention can be detected.
- **Judged entries:** those ≥ 1e-3 of the largest |T1| entry at the same frequency and order (the check-1 floor rule, per order).
- **Error:** |T_interp − T_direct| / |T_direct|.
- **Rejected** if any judged held-out entry exceeds 0.3 %.
- **Two scopes are reported:** all bins, and bins ≥ 50 kHz. Bins below about 40 kHz are not reproducible beyond rounding (O2). **The verdict uses all bins, as the user's rule says**, and the ≥ 50 kHz scope is reported alongside.

**Frequency interpolation (F).**
- **Direct data:** 404 bins, every order, both fields, 12 × 1.
- **Interpolants:** built from every m-th bin (m = 2, 3, 4), always including the first and last bin. Each entry is interpolated only within its contiguous propagating range of the coarse set; held-out bins outside that range (e.g. next to a cut-on) count as **not interpolable** and are reported. Two schemes:
  - **F-cubic:** a not-a-knot cubic spline on the real and imaginary parts;
  - **F-AAA:** scipy `AAA` (rtol 1e-13, default max terms) on the complex values.
- **Held-out points:**
  1. every bin not in the coarse set;
  2. off-grid frequencies (midpoints of two adjacent bins), solved directly, at the 12 sharpest features of the dense data. Sharpness is the largest |second difference| / |T| over judged entries at ≥ 50 kHz, taken over all orders.

   Resonances (local maxima of |T|) and minima (local minima of |T| above the floor) are tagged and reported separately.

**Fillet-radius interpolation (R).**
- **Grid:** one fixed grid for all radii: the local mesh built at ρ = 0.25 mm. The nodes in the corner zone are redistributed along the wall and the floor to the radius ρ as in `fixed_grid_mesh`, using the zone's fine edges, and then mapped by `fillet_map`. The healthy problem is identical for all radii and is solved once.
- **Radii:** 0.125, 0.1875, 0.25, 0.3125 and 0.375 mm, at the 10 study frequencies and orders 0–27.
- **R-cubic:** Lagrange cubic through 0.125, 0.1875, 0.3125 and 0.375 mm; held out **0.25 mm**.
- **R-quad:** Lagrange quadratic through 0.125, 0.25 and 0.375 mm; held out **0.1875 and 0.3125 mm**.

## Addendum 4 (O3 judged-entry floor: check-1 rule, not per order)

**What addendum 3 said and why it fails.** Addendum 3 set the floor per order and frequency. Applied to the dense data, it judged entries of orders whose whole coefficient set is rounding noise:
- e.g. n = 27 at 22 kHz, about 1e-20 of the table;
- this gave "errors" of 1e18–1e37 % in every scheme.

That result is kept as `o3_freq_heldout_bins_per_order_floor.json`.

**Rule now used.** The **check-1 rule** that addendum 3 meant to cite: an entry is judged if it is ≥ 1e-3 of the largest |T1| at the same frequency over all orders and entries (`fl.judged`, frequency axis). Nothing else changes.
