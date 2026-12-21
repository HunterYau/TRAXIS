# DSM Stage 5 — Amendment 3 results (ray corner paths): checks K0–K4; STOP before the long build

Protocol: docs/dsm-stage5-amendment3.md (pre-registered in c05dfb3, addendum A in b84322c). All runs were local. Data
is in docs/research-results/dsm/stage5/walls3/: k0_*, k0fix_*, k0b_relevance, check_*, edge3_real_angle_accuracy.json.

## Outcome
The pre-registered stop rule ("STOP before the long build if K0 or K1 fails, or K3 shows quadrature error > 1e-2")
is triggered twice:
- **K0 (fixed definition) fails** at 25.6, 35.6, 50 and 100 kHz. One-axis paths, orders 9..nT, A→B: up to 8.8e-4
  against the 1e-6 limit.
- **K3** quadrature error of the converting corner chains is 1.7e-2 at 240 kHz and 1.6e-2 at 400 kHz, against the
  1e-2 stop threshold.

Independently of the stop rule, K3 (taper) and K4 (reciprocity) show that the converting-chain part is uncertain at
the 10–58 % level, and the ray-R estimate (M_corr) is 30–100 % of the ray term. So the v3 corner treatment cannot
support the 1 % 5.8b limit as it stands.

**Not done (step 6 onward):** the B→B build at all 404 bins, K5, K6 and the 5.8b repeat.

## Results by check (6 bins: 25.6, 35.6, 50, 100, 240, 400 kHz)
**Edge tables (edge3, version-checked):**
- 660 nodes per bin, ~5 s per bin, no rejected nodes.
- Power balance ≤ 1.5e-4.
- Real-angle interpolation vs direct solve (35 kt per incident type per bin, including near grazing): ≤ 5.0e-6 (S0),
  ≤ 4.3e-5 (A0), ≤ 1.4e-5 (SH0).

**K0 (R = identity, propagation).**
- Original definition: fails at 1.3e-6 to 7.8e-6. That is exactly the truncation floor of the test (addendum A).
- K0a: Graf (N = 60) against the pointwise exact field: ≤ 1.7e-12. **Pass.**
- K0b: v3 coefficients against the exact image coefficients.
  - Corner paths: 0 (they are the Graf coefficients).
  - One-axis, orders 0–8: ≤ 1.1e-7.
  - One-axis, orders 9..nT: 6.9e-5 / 8.8e-4 / 7.5e-4 / 8.1e-6 / 4.2e-7 / 2.8e-8. **Fails at 4 bins.** All of it is
    in A→B (B→B ≤ 1.8e-6).
  - Weighted by the recess table, |T ΔM| / |T M| ≤ 8.2e-9 at every bin (k0b_relevance.json): these are high-order
    near-field entries (|n − m| > kD) that the recess does not rescatter.
  - The cause is the quadrature of the unchanged one-axis method (Stage 4 / v2 legs) for near-field entries.

**K1 (guards):** zero errors in every build at the 6 bins (B→B, A→B, B→A, convergence variants).
- G1 max 1.0001.
- G2 per-axis max 1.0000; G2 total (source-anchored components) max 0.99936.
- After addendum A2. The original result was a G2 error in every A→B build.

**K2: ρ(T M), B→B.**

| kHz | one-axis | corner ray | corner conv | main | main + corr |
|---|---|---|---|---|---|
| 25.6 | 0.61 | 0.64 | 0.38 | 0.67 | 0.73 |
| 35.6 | 0.73 | 0.37 | 0.82 | 0.83 | 0.93 |
| 50 | 0.54 | 0.55 | 0.43 | 0.89 | 1.15 |
| 100 | 1.59 | 0.68 | 0.70 | 1.52 | 1.75 |
| 240 | 1.21 | 0.62 | 0.55 | 1.25 | 1.38 |
| 400 | 2.47 | 0.91 | 0.76 | 2.44 | 2.64 |

- No corner-leg blow-up any more: the old v2 value at 24 kHz was 16.8.
- ρ > 1 above 100 kHz comes from the one-axis paths, which are validated. Report only.

**Size of the parts:** max |M|, B→B, orders ≤ 2.

| kHz | one-axis | corner ray | corner conv | corr (error estimate of ray R) |
|---|---|---|---|---|
| 25.6 | 1.10 | 2.22 | 2.42 | 1.13 |
| 35.6 | 2.68 | 1.22 | 2.41 | 1.98 |
| 50 | 2.23 | 1.74 | 1.22 | 1.63 |
| 100 | 1.34 | 0.90 | 1.08 | 0.69 |
| 240 | 0.53 | 0.48 | 0.79 | 0.22 |
| 400 | 0.84 | 0.48 | 0.38 | 0.31 |

- Corner paths are as large as the one-axis paths.
- Converting chains (S0 ↔ SH0) are as large as the type-preserving ones: oblique S0 mostly converts.
- The angle dependence of R that the ray approximation leaves out (corr) is 45–160 % of the ray term.

**K3:**
- **Quadrature (nalpha 4 / nmin 256 vs 2 / 128):**
  - converting: < 1e-5 up to 100 kHz, then 1.7e-2 (240) and 1.6e-2 (400);
  - corr: ≤ 1.2e-3 (240) and 3.8e-3 (400).
- **Taper 0.15 vs 0 (sensitivity to the segment ends):**
  - converting: 9–28 %;
  - corr: 12–35 %.

  The real-segment integrals are not determined by their stationary region alone, so the "vanishing at the ends"
  justification of amendment 3 does not hold in practice.

**K4 (reciprocity A↔B, orders ≤ 4, repaired tables):**
- one-axis ≤ 3e-6 (Stage 4 with the old tables: up to 2.2e-4);
- corner ray: 0 (exact);
- corr ≤ 8e-4;
- **corner converting: 0.32–0.58;**
- main: 0.19–0.47.

The Stage 4 corner figure (old method) was 0.14–0.68.

**Runtime and memory per bin** (6 processes in parallel, 2 threads each, 20-thread CPU):
- **Main builds** (one-axis + ray + converting + corr):
  - B→B 165–260 s, A→B 203–308 s, B→A 138–144 s;
  - peak traced allocation 66–662 MB, RSS ~125 MB.
- **By part:** one-axis 5–26 s, corner ray 2–7 s, corner real-segment integral (converting + corr) 120–280 s, of which
  order-switch detection is about half.
- **Projection for one full pair** (404 bins): ≈ 21 CPU-h, about 3 h on 7 workers. RAM < 1 GB per worker. Disk
  ≈ 0.6 GB per pair (npz with M and M_corr).

## Follow-up on the Codex review notes (after the STOP; diagnostics only; no limits changed)
1. **Cache safety (`examples/dsm_walls3_tables.py`, kept):**
   - `build_bin` refuses a path filter together with save=True.
   - It raises instead of saving a non-finite matrix.
   - A cache hit requires a matching tag and finite M / M_corr.
   - New `load_parts` (tag + finiteness checked) is used by `load_M` and by the check driver.

   No saved matrix was affected: all saved files are full, finite, and carry the current tag.
2. **Check driver (`examples/dsm_walls3_checks.py`, kept):**
   - A failed main build now records the K1 failure and returns; it no longer loads an older file.
   - K0b now covers all 9 receiver × source order blocks; the diagonal results are unchanged.
   - Outcome with full blocks (k0full/): the same 4 bins fail. Off-diagonal blocks > 1e-6 appear only where orders 9+
     are involved (5–8 ↔ 9+: 1.4e-6 to 9.6e-6). Every block with receiver and source orders ≤ 8 is ≤ 1.1e-7.
3. **K5 driver (`examples/dsm_stage5_free_v3.py`, kept; not yet run):**
   - An unmeasured e8/e1 (fewer than 8 increments) is now unresolved, never 0.
   - A failed K5 or K6 now stops the command loop (exit 2) before 5.8b.
4. **Corner quadrature (Codex suggestion 2, diagnostic, reverted):**
   - Tried exact quadrant ends instead of the first / last Gauss node, and every switch per bracket (switch count went
     1534 → 2350 at 25.6 kHz).
   - Result at 25.6 / 240 / 400 kHz: M changes ≤ 4.5e-9, M_corr ≤ 1e-5. K3, K4 and ρ are unchanged to 4 digits
     (diag_v2/).
   - Not the cause, so it was reverted: method version stays walls3-raycorner-1, and the patch is kept in
     diag_v2/quadrature_v2.patch.
5. **K3 at 240 kHz by path (Codex suggestion 1):**
   - The 1.67 % comes from the longest multi-bounce corner paths (D 1.35–1.50 m, 5–6 reflections), all SH0 input:
     SH0←SH0 ≤ 0.56 % and S0←SH0 ≤ 0.23 % per path. Paths with D < 1 m are ≤ 5e-4 (k3_per_path_197.json).
   - This is under-resolution of strongly oscillatory, switch-rich integrands on long paths. Finer quadrature would
     fix K3 at roughly 2× the corner cost.
   - It does **not** touch the K3 taper sensitivity (9–35 %) or the K4 non-reciprocity of the converting chains
     (32–58 %). Those are properties of the real-segment truncation itself.
6. **K0b one-axis (Codex suggestion 3): not pursued.** The failing entries are orders 9+ with |T ΔM| / |T M| ≤ 8.2e-9
   (k0b_relevance.json); they cannot affect the result.
