# Dataset step 2: diagnosis of the check (b) failure (report only)

**Status:** the check (b) verdict from amendment 6 stays recorded as **FAIL** (`check_b_compare_v6.json`). Nothing below changes a limit, a table, the protocol or an existing file. All runs were small (each ≤ 15 min; RAM guard on; swap ≤ 0.5 GB).

- Code: `examples/dataset_step2b_diag6.py` (new).
- Results: `docs/research-results/dataset-step2/check_b_diag6/*.json`.
- Large records: `outputs/dataset-step2/acc/diag6/`.

**Reference failure (A0, 21 orders):**

| Field | Worst envelope | Worst phase | Failing channels |
|---|---|---|---|
| Scattered | 0.647% | 0.00247 periods | 7/60 |
| Incident | 0.850% | — | 4/60 |
| Total | 0.811% | — | 5/60 |

The limits are 0.3% (envelope) and 0.002 periods (phase).

**Failing scattered channels:**
- 100 kHz: P2x, P4z
- 250 kHz: P1x, P1z
- 400 kHz: P1x, P1z, P4x

## Summary

Three independent causes. None of them is a defect in the scattering physics.

| Cause | Affects | Size | Evidence |
|---|---|---|---|
| **C-1: comparison sums too few incident orders.** `rerun()` sums the healthy and defect orders to the *scattered* rule's 21 orders; the incident rule needs 32. | Check (b) incident and total fields only. Not the scattered field; not the tables. | Incident up to 0.85% (400 kHz P3x/P3y) | Round, 21 orders vs exact: 0.852%. With 32 orders: 0.005%. With 62 orders: 0.005%. |
| **C-2: 3D slab frame (100 mm) reflects.** | 3D reference at 100 kHz: incident 0.2–0.33%; scattered up to 0.6%. Negligible at ≥ 150 kHz in the failing channels. | Scattered 100 kHz: P2x 0.44%, P4z 0.60% | Wider slab changes the 3D record by the same amount. A 151 mm frame brings the 3D incident to 0.036% of exact; the 100 kHz scattered failures vanish (A0 vs thick-frame 3D: 0.067% / 0.142%). |
| **C-3: round model A0 under-resolved near the recess corner.** H = 1.5 mm radially; the same element size the recess tables use. | Round-model scattered field at 250–400 kHz; **the tables**. | A0 vs A1 (radial H/2): 0.93% (400 kHz P4); 0.65% at P1 | A1 vs thick-frame 3D: 0/60 fail, worst 0.284% / 0.00121. |

**Underlying issue (test 6d/6e).** The recess corner (r = R, z = depth; a 270° re-entrant corner) converges only as h^1.1 under uniform refinement.
- The scattered field moves 2.46% from A0 to A3 (r and z halved) and 1.15% more from A3 to A4.
- Richardson estimate: A0 is about 1.3–4.6% from converged, A3 about 0.6–2.2%.
- The 3D slab shares the coarse two-layer thickness mesh, so check (b) cannot detect this.
- **This affects the recess tables**, which use the A0 discretisation at nominal resolution.

## Test 1: which model is off? (incident vs exact Lamb theory)

**Reference used.** Exact theory at complex frequency (`acc/exact_b.npz`, its design point; true ω), synthesised and processed exactly like the 3D record (`t1b_incident_vs_exact_complex.json`).

**A wrong reference I set aside.** A first attempt evaluated the exact theory on the real-frequency 900 µs grid (`exact_rf_*.npz`, `t1_incident_vs_exact.json`). The undamped real-ω exact response does not decay within the 900 µs period, so that comparison is meaningless: everything was about 200× off, even exact(true) vs exact(cd) differed by 103%. It is kept on file only as a record.

**Results** (envelope %, phase in periods). The first data column is the check (b) incident value (round A0, 21 orders, vs 3D).

| Channel | check (b) incident | 3D vs exact | round 21 orders vs exact | round 32 orders vs exact |
|---|---|---|---|---|
| 100 kHz P2x | 0.196% / 0.00045 | **0.196%** / 0.00020 | 0.001% | 0.000% |
| 100 kHz P4z | 0.193% / 0.00050 | **0.193%** / 0.00021 | 0.000% | 0.000% |
| 250 kHz P1x | 0.015% | 0.015% | 0.005% | 0.002% |
| 250 kHz P1z | 0.008% | 0.009% | 0.002% | 0.002% |
| 400 kHz P1x | 0.090% | 0.011% | **0.087%** | 0.005% |
| 400 kHz P1z | 0.072% | 0.006% | **0.071%** | 0.005% |
| 400 kHz P4x | 0.016% | 0.017% | 0.003% | 0.003% |
| *Incident failures:* | | | | |
| 100 kHz P1z | 0.329% / 0.00077 | **0.328%** | 0.000% | 0.000% |
| 100 kHz P2y | 0.303% / 0.00078 | **0.303%** | 0.001% | 0.000% |
| 400 kHz P3x | 0.850% / 0.00096 | 0.019% | **0.852%** | 0.002% |
| 400 kHz P3y | 0.543% / 0.00057 | 0.013% | **0.545%** | 0.002% |

- **Round model** (32 orders): within 0.005% / 0.00003 periods of exact on all 60 channels.
- **3D slab:** within 0.04% at 150–400 kHz, but **0.12–0.33% off at 100 kHz** on every receiver. Its amplitude ratio is 0.999–1.0014, so this is a shape error, not a gain error.
- **No timing offset.** A one-step dt offset would give phase ∝ f·dt (0.0019 periods at 400 kHz). The 3D phase error vs exact is ≤ 0.00035 and largest at 100 kHz.
- **Conclusion:** the incident failures are C-1 (400 kHz P3, round truncated) and C-2 (100 kHz, 3D).

## Test 2: incident orders (k·r)

Here r = max(source centre + disc radius, receiver) = 44 mm from the recess axis for every failing channel.

| Channel | A0 k·r at fc | S0 k·r | SH0 k·r | A0 k·r at band top |
|---|---|---|---|---|
| 100 kHz | 17.6 | 5.2 | 8.9 | 21.6 (140 kHz) |
| 250 kHz | 31.8 | 13.0 | 22.3 | 40.8 (350 kHz) |
| 400 kHz | 45.2 | 21.3 | 35.7 | 51.3 (470 kHz) |

- **Orders used:** 21 in the check (b) comparison. The incident rule found 32 (N = 28), and n = 20 still carries 1.2%.
- **Test:** I extended healthy and defect orders to 62 (≥ k·r + 10 at the band top), in a copied cache.

| Field | 21 orders vs 3D | 62 orders vs 3D |
|---|---|---|
| Incident | 0.850%, 4 fails | **0.329%, 2 fails** (100 kHz P1z, P2y: the 3D frame) |
| Scattered | 0.647% / 0.00247, 7 fails | **0.647% / 0.00247, 7 fails (unchanged)** |
| Total | 0.811% | 0.500% |

- Round incident vs exact: 32 orders and 62 orders both give 0.0051%. So 32 orders are enough; k·r overestimates the need for this weak far-field tail.
- **Conclusion:** the incident mismatch closes except where the 3D frame dominates. The scattered mismatch does not move (it converges at 21 orders, contribution 2.7e-6 at n = 20).

## Test 3: 3D slab absorbing frame

**(a) Timing.** The 3D − exact incident difference peaks *after* the direct packet:
- 100 kHz: diff peak at 58–81 µs, field peak at 33–37 µs;
- 400 kHz: at the packet.

That is consistent with frame echoes at 100 kHz. Frame image paths are 63–119 mm, against 40–65 mm direct.

**(b) η × 2** (same size).
- 3D incident vs exact gets **worse**: 1.06%. The mesh-proportional cubic ramp then reflects at its gradient.
- Scattered changes up to 1.54%.
- So the frame is clearly active, but η × 2 is not a clean removal.

**(c) Wider slab** (+39 mm interior on each absorbing side, same 100 mm frame, same interior mesh translated).

| Quantity | 100 kHz | 150 kHz | 250 kHz | 400 kHz |
|---|---|---|---|---|
| Incident 3D original vs exact | 0.328% | 0.064% | 0.036% | 0.027% |
| Incident 3D wide vs exact | 0.290% | 0.050% | 0.020% | 0.020% |
| Incident wide vs original | 0.276% | | | |
| Scattered wide vs original | **0.687%** | 0.124% | 0.067% | 0.059% |

- The interior mesh is identical, so mesh error cancels in "wide vs original". A 0.28% (incident) and 0.69% (scattered) change is therefore purely frame reflection.
- Its size does not fall with distance: it is the frame's reflection coefficient, which a wider interior only delays.

**(d) Thicker frame** (151 mm, same ∫η, same interior). This is decisive:
- Incident 3D vs exact: **0.036%** at 100 kHz (was 0.328%); 0.009–0.020% at 150–400 kHz.

**Per failing channel** (scattered):

| Channel | Scattered mismatch (check b) | Frame effect (thick vs original 3D) | A0 vs thick-frame 3D | A1 vs thick-frame 3D |
|---|---|---|---|---|
| 100 kHz P2x | 0.442% | **0.436%** | 0.067% | 0.038% |
| 100 kHz P4z | 0.560% | **0.598%** | 0.142% | 0.121% |
| 250 kHz P1x | 0.331% | 0.010% | **0.331%** | 0.167% |
| 250 kHz P1z | 0.355% | 0.017% | **0.354%** | 0.179% |
| 400 kHz P1x | 0.437% | 0.007% | **0.437%** | 0.210% |
| 400 kHz P1z | 0.350% | 0.008% | **0.350%** | 0.194% |
| 400 kHz P4x | 0.647% / 0.00247 | 0.013% | **0.646% / 0.00247** | 0.284% / 0.00121 |

**Conclusion:** the 100 kHz failures are the 3D frame. The 250/400 kHz failures are not.

## Test 4: 3D record processing

Truncating the 250 µs record at 237.5 / 225 µs:
- healthy: ≤ 0.008% / 0.029%;
- scattered: ≤ 0.007% / 0.021%;
- failing channels: ≤ 0.007% (`t4_record_truncation.json`).

Two closure checks:
- Re-synthesising the 3D scattered record from its DTFT through the round model's RF processing agrees with the time-domain processing to 0.0034% (`t6_ratio_62.json`, closure).
- V1 (amendment 5) compared round RF vs round time-domain records processed like the 3D: 5.3e-6 / 1.4e-6.

**Conclusion:** processing and truncation are negligible.

## Test 5: source representation

- The per-order round loads reproduce the 3D point forces' angular Fourier moments (force sums and first radial moments, r/θ/z components) for n = 0…61 to **3.7e-15** relative (`t5_source.json`).
- Input: 3190 merged point forces from the 6094 source DOFs of `b3d_source.npz`. The wide/thick slabs rebuild the source and verify it is identical.
- End to end: the round model (32 orders) matches exact theory to 0.005% with the same forces and time function.

**Conclusion:** the source is exact.

## Test 6: scattering itself

**(a) Scattering ratio** (round scattered × I_3D / I_round, per channel and bin): worst 0.646% / 0.00247, the same 7 fails. The failing channels' incident fields already agree, so normalising changes nothing.

**(b) Extra orders** (62): scattered unchanged, 0.647% / 0.00247. **Does not pass.**

**(c) Recess-region mesh convergence of the round model.** This was never tested before; the A-variant decision used healthy fields only. Scattered field, 21 orders:

| Comparison | 100 kHz | 150 | 200 | 250 | 300 | 400 kHz | Worst receiver |
|---|---|---|---|---|---|---|---|
| A0 vs A1 (r: H/2) | 0.297% | 0.212% | 0.292% | 0.532% | 0.293% | **0.925%** | P4 0.93%, P1 0.65% |
| A0 vs A2 (z: split) | 0.651% | 0.452% | 0.526% | 0.915% | 0.537% | **1.102%** | P4 1.10%, P1 0.92% |

Against 3D:

| Round variant | vs original 3D | vs thick-frame 3D |
|---|---|---|
| A0 | 7 fails (0.647%) | 5 fails (250/400 kHz only) |
| A1 | 2 fails (100 kHz only) | **0 fails (0.284% / 0.00121)** |
| A2 | 13 fails (0.593%) | — |

- The 3D slab (2 Q5 layers with the interface at the recess floor, curved patch in-plane) has the same thickness discretisation as A0/A1. It is finer in-plane than A0.
- So A1 (in-plane refined) agrees with it, and A2 (thickness refined) departs from both.
- Check (b) as built cannot detect a discretisation error that both models share in the thickness direction.

**(d) A3 (r H/2 and z split; the C2 "refined" level)**, orders 0–20 (`t6_A3_refinement_21.json`). Scattered field:

| Comparison | 100 kHz | 150 | 200 | 250 | 300 | 400 kHz |
|---|---|---|---|---|---|---|
| A0 vs A3 | 1.16% | 0.79% | 0.97% | 1.72% | 1.00% | **2.46%** (phase 0.0095) |
| A1 vs A3 | 0.86% | 0.60% | 0.71% | 1.23% | 0.72% | 1.55% |
| A2 vs A3 | 0.50% | 0.34% | 0.45% | 0.84% | 0.47% | 1.37% |
| A3 vs 3D (151 mm frame) | 0.95% | 0.66% | 0.79% | 1.41% | 0.81% | 1.83% (48/60 fail) |

**Mesh validity check.** Every variant removes exactly πR²D (ratio 1.000000000000), and the healthy fields of all variants agree to 1.8e-7. The changes are a genuine discretisation effect of the recess, not a mesh bug.

**(e) Convergence rate.** A third level, A4, adds one more uniform halving near the recess: r H/4 on 0–44 mm, 8 thickness layers. It was run for orders 0–1, which carry the complete field at P4 (r = 0) and part of it elsewhere (`t6_A4_rate_orders2.json`).

| Comparison | Worst envelope | Worst phase |
|---|---|---|
| A0 vs A3 | 2.46% | — |
| A3 vs A4 | 1.15% | — |
| A0 vs A4 | 3.60% | 0.0141 |

- **Exponent β = 1.10** (median; all 60 channels between 1.04 and 1.14). That is the theoretical rate for the 270° re-entrant corner at the recess floor edge (2λ ≈ 1.09). Each uniform halving reduces the error by only 2.1×.
- **Richardson estimate of the remaining scattered-field error** (worst channel; `t6_richardson_estimates.json`):

| Frequency | A0 (nominal = table mesh) | A3 (= C2 refined) | A4 |
|---|---|---|---|
| 100 kHz | 1.75% | 0.81% | 0.37% |
| 150 kHz | 1.30% | 0.63% | 0.31% |
| 200 kHz | 2.10% | 0.99% | 0.47% |
| 250 kHz | 2.48% | 1.16% | 0.54% |
| 300 kHz | 1.51% | 0.72% | 0.34% |
| 400 kHz | **4.62%** | **2.17%** | **1.01%** |

**What this means for check (b).**
- The 3D slab has the A0/A1 thickness mesh (2 Q5 layers) and a curved in-plane patch. It shares the slow corner convergence, which is why it agrees with A1 to 0.28% while both are 1–4% from the converged answer.
- **Check (b) tests whether the two solvers are equivalent at a comparable discretisation. It cannot test whether either is converged near the recess corner.**

## Conclusion

### Which causes explain the mismatches

**Incident mismatch** (0.850%, 4 fails):
- **C-1:** the comparison sums 21 orders instead of the incident rule's 32. This explains 400 kHz P3x/P3y: 0.852% → 0.002% vs exact.
- **C-2:** the 100 mm 3D frame. This explains 100 kHz P1z/P2y: 0.33% vs exact → 0.036% with a 151 mm frame.
- With both fixed, the incident field passes everywhere (round vs exact ≤ 0.005%; thick-frame 3D vs exact ≤ 0.036%).

**Scattered mismatch** (0.647% / 0.00247, 7 fails):
- **100 kHz P2x, P4z:** C-2, the frame. 3D frame effect 0.44% / 0.60%; A0 vs thick-frame 3D 0.067% / 0.142%.
- **250 kHz P1x/z, 400 kHz P1x/z/P4x:** C-3, the round A0 radial mesh at the recess corner. Frame effect ≤ 0.017% there. A1 vs thick-frame 3D: 0.167–0.284%, 0/60 fails.
- Not orders (unchanged at 62 orders), not processing (≤ 0.007%), not source (3.7e-15), not timing (phase not ∝ f·dt), not the incident normalisation (ratio test unchanged).

**Underlying issue (C-3 generalised).** The recess-corner singularity converges as h^1.1. A0 is about 1.3–4.6% from the converged scattered field, A3 about 0.6–2.2%. Check (b) could not see this, because the 3D slab shares the coarse thickness mesh.

### Are the tables affected?

**Yes, by C-3.** Not by C-1 or C-2.

- **The table mesh.** `dataset_step2_tables.geometry` at nominal resolution uses radial spacing H = 1.5 mm and 2 thickness layers with the interface at the recess floor: the A0 discretisation. The refined C2 mesh (H/2, 4 layers) is the A3 level.
- **Size for the check (b) shape** (30 mm × 1.5 mm, 47% depth), near-field receivers (`t6_table_impact_estimate.json`):

| | 100–300 kHz | 400 kHz |
|---|---|---|
| Nominal tables, scattered field | 1.3–2.5% (A0, extrapolated) | up to 4.6% |
| Refined C2 level, scattered field | — | up to 2.2% |
| Total field (scattered is 0.19–1.09 of incident) | about 0.2–2.0% | up to about 1.9% at P1, 3.5% over the recess (P4) |

  - P1–P3 estimates use orders 0–1 only; P4 is complete.
  - Far-field table coefficients were not computed here. They inherit the same corner error, since the corner is the only under-resolved feature, but their size can differ from the near field.
- **Prediction for C2.** The pending C2 check (nominal vs refined, 0.3%) is predicted to **fail**: A0 vs A3 is 2.46% here.
- **C-1** affects only the check (b) comparison code. The tables use incident fields from the 3D plate maps, and incoming orders beyond the scattered rule pass through unscattered.
- **C-2** belongs to the small check (b) slab. The full-plate maps are healthy plates with their own frames and were not examined here.

### What must be fixed first (before any table work)

1. **Resolve the recess corner in the round/table mesh.** Uniform refinement is too slow: reaching 0.3% would need about H/16 near the corner. The standard fix is geometric grading toward the corner (r = R, z = depth): a few element layers with ratio ≈ 0.15–0.2, plus a matching z-grading, which keeps p = 5 elements exponentially convergent.
2. **Verify the graded mesh by a three-level study**, the same A0 → A3 → A4 method used here, on the check (b) shape and the C2 shapes (20 × 0.75, 40 × 2).
   - Order 0–1 runs take about 2 min each locally.
   - Full order sets take about 50 s per order at the A3 cost and about 100 s at the A4 cost, so table run-time projections must be redone.
3. Then C2, and the table pilot or projection, with the graded mesh.

### Can check (b) be re-run cleanly?

Yes, as an **equivalence** check. It needs three protocol changes:

1. **Orders.** The incident and total fields sum orders to the *incident* rule's `orders_run` (32). The scattered field keeps the scattered rule (21).
2. **3D reference.** Frame width 0.151 m (∫η unchanged: η_max = 36·c_max/width).
   - Slab LX = 0.3975 m, LY = 0.1875 m, recess centre XC = 0.2085 m, source XS = XC − 40 mm; same H, mesh, dt and steps.
   - This is `t3wide(..., ext=0.051, thick=True)`.
3. **Round model.** Use the discretisation that matches the 3D slab's recess resolution, A1 (r H/2, 2 layers), for the equivalence comparison.
   - **Caveat: I chose A1 after seeing these results.** It agrees with the 3D slab (0.284% / 0.00121, 0/60 fails, measured in this diagnosis), but a pass says only that the two solvers are equivalent. It says nothing about convergence.
   - Corner convergence must be a separate fixed check (fix 2 above). That check should replace C2's role for the corner.

**Projected time** (local; same RAM guard):

| Step | Time | Resources |
|---|---|---|
| 3D healthy + defect, 151 mm frame | 2 × ~9.5 min | GPU 5.7 GB, host peak about 7 GB |
| Round A1 defect orders 0–31, official cache | ~11 min | A1 healthy 0–33 already cached |
| Comparison | ~2 min | |
| **Total** | **≈ 32 min** | |

**Expected outcome**, from the diagnostic records:
- scattered 0.284% / 0.00121, 0/60 fails;
- incident ≤ 0.04%.

**I have NOT re-run the official check (b).** It waits for your approval.

### Files

**Code:** `examples/dataset_step2b_diag6.py` (new). Commands: `exact`, `t1`, `t1b`, `kr`, `orders`, `orders_v`, `t2`, `t3`, `t3run`, `t3cmp`, `t3wide`, `t3thick`, `t3widecmp`, `t3thickcmp`, `t4`, `t5`, `t6`, `t6conv`, `a3cmp`, `a4orders`, `a4cmp`.

**Results:** `docs/research-results/dataset-step2/check_b_diag6/`
- `t1_incident_vs_exact.json` (real-ω, invalid), `t1b_incident_vs_exact_complex.json`
- `kr.json`, `t2_orders_62.json`, `t2_incident_orders.json`
- `t3_frame_incident.json`, `t3_frame_eta2.json`, `t3_frame_wide.json`, `t3_frame_thick.json`
- `t4_record_truncation.json`, `t5_source.json`
- `t6_ratio_62.json`, `t6_round_scattered_refinement_21.json`, `t6_scattered_A0_A1_vs_3D.json`, `t6_scattered_A2_vs_3D.json`
- `t6_A3_refinement_21.json`, `t6_A4_rate_orders2.json`, `t6_richardson_estimates.json`, `t6_table_impact_estimate.json`

**Large records:** `outputs/dataset-step2/acc/diag6/`
- 3D records: η×2, wide, 151 mm frame
- extended or refined order caches: A0 to 62 orders; A1/A2/A3 defect 0–20; A3 healthy 0–20; A4 orders 0–1
- exact theory on the RF grid

**Run log:**
- Every run ≤ 15 min; peak swap 0.72 GB; the RAM guard stopped one launch (wide defect while a CPU job ran), which was then relaunched alone.
- One metadata write failed (η×2 healthy JSON, duplicate key). The record itself was saved and verified, and a minimal JSON was written.
- No existing file was modified. The original order caches are untouched; extensions went to copies.
