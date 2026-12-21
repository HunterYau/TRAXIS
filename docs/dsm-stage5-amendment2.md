# DSM Stage 5 — Amendment 2: wall correction v2 (draft, written 2026-12-20 ~23:50, before the formal checks)

The user chose option A on 2026-12-20 (~22:10), with conditions 1–10 (see the conversation). No wall tables have
been rebuilt, and none will be until the user approves (condition 9). None of tests 5.8b, 5.9 or 5.10 has been run
since amendment 1.

## Original definitions (kept, not deleted)
- Time cut Π after every operator. In the coupled solver (examples/dsm_assemble_walls.py):
  `new = Π(T · Π(M b))`, with Π keeping [−40 µs, t0] and 20 µs cos² tapers. Results:
  docs/research-results/dsm/stage5/t58b_v2_run1_preregistered_Pi_on_a_and_b.json (diverged to inf).
- Wall paths: traxis/dsm_walls.py WallPaths, unchanged, with:
  - per-plane-wave ray order;
  - all plane waves passed to every edge in the word;
  - edge R from traxis/dsm_edge.py RInterp (60 Chebyshev nodes per segment, NaN nodes → 0);
  - corner legs with the poles subtracted.
- Failed results and diagnosis: docs/research-results/dsm/stage5/t58b_diag/README.md and the four t58b_v2_run*.json files.

## Changes (new files; the originals are untouched)
1. **Time cut on the scattered-wave coefficients only:** `new = Π(T · (M b))`.
   - This applies to the coupled-solver code (`examples/dsm_assemble_walls.py`, flag added when used) and to the
     analysis.
   - Reason: M b carries huge but harmless high orders at low f, and Π mixes bins.
2. **Edge reflection repairs** (`traxis/dsm_edge2.py`), all found with guard G1:
   - (a) EdgeReflection2: near-grazing eigenpairs are repaired by Newton from the analytic λ±. Before, the S0 pair
     next to kt = k_S0 was wrong: power balance error up to 6, and NaN nodes. After: ≤ 1.5e-4 at every node of the
     check bins.
   - (b) Refined real-kt tables (`tabulate2`: 120 Chebyshev nodes per segment plus 30 geometric nodes at each
     branch point, 1e-9 … 2e-2). The spline skips NaN nodes, and long NaN end runs are set to 0 (strongly evanescent).
   - (c) RBin2 evaluates R directly in the edge-wave pole zones (k_SH0 … 1.3 k_SH0, k_A0 … 1.3 k_A0). There the
     spline was off by up to 100 in |R|.
   - (d) A0 ↔ S0/SH0 couplings are set to exactly 0 (mid-plane symmetry). The tables carried about 1e-7 numerical
     couplings, and these seeded spurious chains.
3. **Corner-path rules** (`traxis/dsm_walls2.py`, WallPaths2):
   - E1: an evanescent component created at a u-edge is not passed to a v-edge (perpendicular). "Created" means it
     became evanescent there, or it was converted to another wave type there. It is still passed to parallel edges
     and to the receiver, with its decay. Every drop is counted (`e1_dropped`).
   - E3: in corner paths, a component that decays towards the next edge of its own axis meets that edge first, so its
     decay is applied before any perpendicular reflection.
   - Order-switch splitting: the real segment is split where any chain changes its edge order. These are jumps of
     the integrand; the suspected cause of the 0.5–4 % corner quadrature error at 240 kHz.
   - With R = identity, E1 and E3 change nothing, so the exact image test still applies.
4. **Guards, which raise an error and never clip:**
   - G1: for a reflection of a travelling wave, reflected power ≤ (1 + 1e-2) × incident power. This is relative to
     max(kx_i, 0.01 k_i), because grazing incidence is ill-conditioned.
   - G2: every evanescent component must decay from its anchor (the source or the last edge of its axis) to the point
     that consumes it. The limit is 1 + 1e-6.
   - Reported only, not a guard: the "gain" (the product of |R| a created near field collects × its decay). As a
     guard it flagged validated one-axis physics near branch points (2.7 at 24 kHz, single edge pair |TB).

## Pre-registered checks and limits (before they are run)
- **Check bins:** 4, 13, 26, 71, 197, 341 (25.6, 35.6, 50.0, 100.0, 240.0, 400.0 kHz).
- **K1 guards:** no G1 or G2 error at any check bin. Limit: zero errors.
- **K2 stability by frequency:** spectral radius of T M for B→B, by path class. Reported. The causal iteration can
  converge even with ρ > 1 at single frequencies (a lossless cavity), so ρ is diagnostic, and K5 decides.
- **K3 corner quadrature** (nalpha_per 2 vs 4, splitting on and off). Target ≤ 1e-3 relative. Reported; it is not
  a stop by itself.
- **K4 reciprocity** A↔B, orders ≤ 4, by path class. Reported. One-axis paths are expected ≤ 2e-4, as in
  Stage 4. Corner paths stay an approximation.
- **K5 B→B iteration** (needs B→B v2 at all 404 bins, about 2–3 h). With Π on the scattered coefficients only, the
  increment norm must fall to ≤ 1e-4 × the first increment by iteration N_b + 2 = 8, and keep falling.
  - N_b = 6 = floor((300 − 20 µs) / 43 µs), where 43 µs is the shortest B→wall→B round trip (230 mm at 5.4 mm/µs).
  - If K5 fails: STOP and report (condition 7).
- **K6 causality** (needs the same build): of the energy of the band-limited (W4) B→B wall kernels, the part before
  D_min / c_S0 − 10 µs must be ≤ 1e-4.
- **K7 recess table below 40 kHz:** ρ(T M) with one-axis M only, bins 0–17. If it is < 1, the table is not the
  source of the growth.

## Status at the time of writing (prototype runs while designing the fix, bin 3 = 24.4 kHz, B→B)
- ρ(T M), S0/SH0:
  - one-axis paths: 0.215;
  - corner real segments: 0.65;
  - corner legs: 113 (v1) → 93 (repairs 2, E1) → 38 (+E3) → 16.8 (+E1 with conversion counted as created).
- The remaining growth comes from corner legs (the evanescent continuation of the contour). There, a component that
  is the source's own near field, or its mirror image, is reflected at perpendicular edges with |R(kt = iκ)| > 1
  (≈ 6 at κ = 50 /m), several times, with no decay in between.
- Dropping corner legs entirely is stable, but it is wrong: the R = identity image error is 5–150 % (they carry the
  part of the spectrum outside the quadrant, not only the near field).
- So the corner-path fix is **not complete**. See the report to the user. Under condition 7, if K5 fails, work stops.
