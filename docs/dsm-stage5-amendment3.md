# DSM Stage 5 — Amendment 3: ray corner paths (written 2026-12-21, before the formal checks K0–K6 and 5.8b)

Instruction: the user's "Wall correction: ray corner paths with exact propagation, tested on the Stage 5 plate"
(steps 1–11). Amendment 2 (docs/dsm-stage5-amendment2.md) stays in force except where this file replaces it. Its
corner treatment (quadrant contour with evanescent legs) is retired: it grew without bound at low frequency (ρ = 16.8
at 24 kHz). Its checks K1–K4 were never completed (stopped on request). K7 (one-axis paths below 40 kHz, ρ ≤ 0.90)
and K0 (R = identity) were completed.

## Method v3 (traxis/dsm_walls3.py, examples/dsm_walls3_tables.py)
- **One-axis paths:** unchanged from v2. Spectral integral with legs, repaired edge tables, guards G1/G2.
- **Corner paths:** each path P (edge word) and initial wave i splits into plane-wave chains.
  - **Type-preserving chains** (no S0↔SH0 conversion; every A0 chain):
    - M = R_P,i(ray) × G_P,i.
    - G is the exact image solution: the source multipole mirrored through the edges of P (exact for every angular
      order), translated to the receiver with Graf's addition theorem (exact Hankel functions).
    - R(ray) is the product of the repaired edge reflections R_ii at the tangential wavenumbers of the geometric ray
      through P (from the image geometry).
  - **Converting chains** (at least one conversion): no image source exists. Treatment: numerical integration over
    the real (propagating) part of the quadrant contour only. No evanescent legs. Repaired R at every angle; ray edge
    order, with the integrand split at every order switch (located by batch refinement). E1 and G1/G2 as in v2.
    - Justification: the integrand of a converting chain vanishes at both ends of the segment. There is no conversion
      at normal incidence, and conversion → 0 at grazing (square-root behaviour), so dropping the legs leaves no
      endpoint jump, only an O((kD)^-3/2) endpoint term.
    - Remaining errors: corner diffraction, and evanescent conversion products at corners, are not modelled. A0 never
      converts.
- **Diagnostic stored alongside (not part of the main method):** M_corr, the real-segment integral of the
  type-preserving chains with amplitude R(α) − R(ray).
  - main + M_corr equals the real-segment integral with the true R(α), plus R(ray) × the evanescent part of the
    R = identity spectrum. In other words, the angle dependence of R is kept wherever the spectrum propagates.
  - M_corr is the first estimate of the error of the ray R.
- **Explicit cases:**
  - **Grazing:** R from the refined near-grazing tables. Real-angle table vs direct solve error ≤ 5e-5 at the 6 test
    bins.
  - **Edge-wave poles:** they lie above k_i for every real incident angle, so they are never on a corner integration
    path. Edge waves are not carried around corners; they stay in one-axis paths.
  - **Corner point:** self-return corner rays pass through the corner. The GO product R_x R_y is used; corner
    diffraction is not modelled. For converting chains the order switch sits on the ray and is split there.
- **Versioning:** VERSION = 'walls3-raycorner-1'. Edge tables are in outputs/dsm/edge3 with a version string; wall
  matrices are in outputs/dsm/walls3 with a tag (method version + edge version + build parameters). A file is reused
  only if the tag matches, and loaders raise on a mismatch.
- **Build parameters (fixed now):** nalpha_per 2, nmin 128, order-switch splitting on, taper 0, correction stored.
  Time limits, path weights and table orders are unchanged (examples/dsm_wall_tables CFG / n_table).

## Changes to existing files (recorded)
- **traxis/dsm_walls2.py.** The orders-only signature gains an opt-in, batch-independent hash (`_sig_additive`; and
  `_sig_conv_only`, which counts converting chains only). Orders-only waves carry a 'cv' flag. With the defaults
  (flags off), v2 output is unchanged.
  - Found while doing this: v2's bisection compared a single-angle hash with a batch hash. The batch hash depends on
    which chains are alive anywhere in the batch, so v2 switch points could be off by up to one grid step
    (3.8e-4 rad). v2 is superseded, and v3 locates switches with consistent batch hashes (verified: 1652 switches at
    24 kHz, B→B; single- and batch-angle signatures agree on both sides of each).
- **examples/dsm_assemble_walls.py.** assemble_walls gains `wall_loader` (default: the v1 tables, as before) and
  `pi_mode`:
  - 'a_and_b' (default; the original pre-registered definition): db ← Π T Π (M + G) db;
  - 'b_only' (amendment 2): db ← Π T (M + G) db.
  The defaults reproduce earlier runs.

## Pre-registered checks (6 test bins: 4, 13, 26, 71, 197, 341 = 25.6, 35.6, 50, 100, 240, 400 kHz; free plate)
- **K0 (propagation, R = identity).**
  - The full v3 operator (one-axis + corner) against exact image fields, evaluated at 60 points within 20 mm of the
    receiver.
  - Coverage: each bin's own wavenumbers, B→B and A→B, every path, each wave type, source orders 0, 3, 12 and nT(bin)
    (cos and sin families).
  - **Limit:** relative field error ≤ 1e-6 for every path class and order.
  - Also reported: corner G against the v2 spectral R = identity coefficients (orders ≤ 12 measured at 1e-11 while
    designing).
- **K1 (guards).** Zero G1/G2 errors in every build at the test bins (B→B, A→B, B→A, convergence variants).
  **Limit:** 0.
- **K2.** ρ(T M) for B→B by class (one-axis, corner ray, corner converting, main total, main + corr). Report only;
  ρ > 1 at single frequencies does not by itself decide anything.
- **K3 (numerical integration, corner real segment).**
  - nalpha_per 4 / nmin 256 vs 2 / 128, for the converting and correction parts. Target ≤ 1e-3 of max|part| at
    orders ≤ 4.
  - Taper 0.15 vs 0: report (sensitivity of the converting chains to the segment ends).
- **K4 (reciprocity, repaired tables).** A→B vs B→A, orders ≤ 4, ε-normalised, by class (one-axis, corner ray,
  corner converting, corr). Report, with the Stage 4 one-axis figure (2e-4) for comparison.
- **Error investigation (report).**
  - |M_corr| / |M_ray| at low orders and by order, per bin (angle dependence of R).
  - Converting-chain end sensitivity (K3 taper).
  - Corner diffraction: not computed; bounded only through 5.8b.
- **Runtime and memory:** per calculation (wall time, peak traced allocation, RSS) from build_bin.
- **STOP before the long build if:** K0 or K1 fails, or K3 shows quadrature error > 1e-2 of max|part| (the numbers
  could not be trusted).
- **K5 (B→B iteration; amendment 2 definition, made precise here).**
  - Setup: assemble 5.8b (single recess B, free plate, v2 maps of amendment 1) with the v3 B→B wall matrices of all
    404 bins, `pi_mode='b_only'`, maxit 30, tol 1e-8.
  - Increment e_j = ‖db_j‖ / ‖db_0‖, as logged by assemble_walls.
  - **Pass:** e_8 / e_1 ≤ 1e-4 (iteration N_b + 2 = 8, counting the first increment as 1), and e_{j+1} < e_j for
    every j ≥ 8 until tol or maxit.
  - Fail → STOP and report. Primary: variant main. Also reported: main + corr.
- **K6 (causality).**
  - Kernels: every entry of the B→B wall matrices (orders ≤ nT(bin); zero above), times W4, to time on the 900 µs
    period.
  - Fraction = energy in [−300 µs, t_min) / total energy (periodic axis; −300 µs = 600 µs). The latest included
    arrival is about 500 µs (1.52 m at c_SH0).
  - t_min = D_min / c_S0 − 10 µs, with D_min = 0.230 m (B → right edge → B) and c_S0 the largest S0 group speed in the
    band.
  - **Limit:** ≤ 1e-4, for main and for main + corr separately. Fail → STOP.
- **Main accuracy test 5.8b (repeat).**
  - Setup: the method vs the existing Stage 5 direct simulation (free_single_T, recess B), with the v2 maps
    (amendment 1: ramp 25 µs, end 250 µs, t_split 150 µs).
  - Comparison: as examples/dsm_stage5_free.compare (bursts dc.BURSTS, window 250 µs, judged rows ≥ 1 % of the max
    per burst).
  - **Limits:** worst envelope ≤ 1e-2 and worst phase ≤ 5e-3 periods.
  - Primary: variant main with `pi_mode='b_only'`.
  - Reported, not a pass: main + corr, no-wall (5.8a v2), and the error per burst frequency.

## Addendum A (2026-12-21, after the first check runs; original results kept)
1. **K0: the definition was wrong (original result: fail).**
   - Original: worst relative field error 1.3e-6 to 7.8e-6 at all 6 bins, for one-axis and corner paths alike, against
     the 1e-6 limit (docs/research-results/dsm/stage5/walls3/k0_<bin>.json, "passed": false).
   - Cause: the test truncates the receiver expansion at order nT(bin). The exact field at 20 mm then contains orders
     > nT, of size |J_{nT+1}(k_A0 × 20 mm)|. That floor is reached by the exact image solution itself: the exact
     image coefficients truncated at nT give 7.8e-6 (bin 4), 2.6e-6 (26), 1.6e-6 (197), 4.2e-6 (341). These equal the
     measured errors, so the test cannot pass at 1e-6 whatever the method.
   - Fix (limit unchanged, 1e-6):
     - K0a: the Graf image solution, with N = 60 orders, against the pointwise exact field.
     - K0b: the v3 coefficients (orders ≤ nT) against the exact image coefficients, for every path, type and order
       block.
   - Prototype values (bins 4, 26, 197, 341): K0a ≤ 1.7e-12. K0b one-axis ≤ 4.2e-7 (block-relative, orders 9..nT);
     the corner coefficients are the Graf coefficients themselves.
   - Also found: at low frequency the v2 spectral corner integral with R = identity differs from the exact image
     coefficients by up to 3e7 (relative to max|G|) in high-order near-field entries (|n − m| > kD). The retired corner
     legs were inaccurate there as well.
2. **G2: the definition was wrong for non-self pairs (original result: error).**
   - Original: every A→B / B→A build at the 6 bins raised "G2 growth 1 at the receiver on |B type 0" (a one-axis
     path, leg angle −0.2 + 1.7e-4 i).
   - Cause: on the legs of a one-axis path the tangential component of the source's own complex-angle spectrum may
     grow along a tangential source → receiver offset (0.15 m for A→B) while the normal component decays. This is the
     exact Weyl representation (K0 exact), not a growing physical wave. B→B (no offset) never met this case.
   - Fix (tolerance unchanged, 1e-6; flag `_g2_source_total`, used by WallPaths3): at the receiver, a source-anchored
     complex component is checked through the total propagation factor |exp(i(ph + tr))| ≤ 1 + 1e-6. Edge-anchored
     components are still checked axis by axis.
   - Values: max total factor 0.99936 (A→B bins 4 and 341, B→A bin 4, B→B bin 4). Values are unchanged: B→B bin 4
     rebuilt is bit-identical to the saved build at the same thread count.
