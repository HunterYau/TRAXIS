# Dataset step 2: protocol amendment 6 (2026-12-16; decided AFTER seeing the check (b) decision result)

These are the user's decisions after the queue halted at `checkb_decide` (08:57, 2026-12-16). The protocol and amendments 1–5 stay in force except where changed here.

## 1. Check (b) decision: minimum size (changed after seeing the result)

**v1, the original rule, kept on record.** The rule (amendments 1, 2 and 4) says the model with the larger worst-envelope refinement change is the less accurate one, and the work stops if that is the 3D slab. It halted the queue:

| Refinement change | Envelope | Phase (periods) |
|---|---|---|
| 3D slab, R0 vs R1s / R2s (source-matched) | 1.72e-5 | 1.80e-6 |
| Round model, A0 vs A1 / A2 | 1.80e-7 | 6.97e-8 |

Records of v1:
- `docs/research-results/dataset-step2/check_b_decision_v4.json` (the decision);
- `check_b_HALT_v1.json` (a copy of the queue's HALT.json).

**v2, from this amendment.** If BOTH refinement changes are below 10% of the check (b) limits, the step passes. The thresholds are envelope < 3e-4 and phase < 2e-4 periods; the limits are 0.3% and 0.002 periods. The queue then goes on to the check (b) comparison. Otherwise the v1 rule applies unchanged.
- **Code:** `dataset_step2b_rf.decide(floor=FLOOR_V6)`, written to `check_b_decision_v6.json`.
- **On the halted data** (dry run, before relaunch): both changes are below the floor, so the step passes.

**Why the rule was changed, after the result was seen:**
1. Both changes are more than 100× below the check (b) limits.
2. The rule was meant to catch real accuracy problems. With no minimum size, it stops on differences far below any limit.
3. The 3D value (1.7e-5) matches the FP32 rounding level measured in speedup round 1 (a+b+c+d worst envelope 1.7e-5). The dataset profile runs the plate in FP32, so the 3D refinement change is at the rounding floor, not a discretisation error. This was not re-measured in float64; the user chose to skip that test.

**The comparison** (task `checkb_compare_v6`, formerly "the A3 comparison"):
- **Model:** with the step passed below the floor, the comparison uses the **unrefined round model (A0)**, as the user specified. A0 and the refined variants differ by ≤ 1.8e-7, which is negligible against the 0.3% limit. If the floor were not met and the round model were the less accurate, A3 would be used as before.
- **Unchanged:** the same 3D records and limits (envelope ≤ 0.3%, phase ≤ 0.002 periods, every judged scattered channel; judged = energy ≥ 1% of the receiver's largest).
- **Output:** `check_b_compare_v6.json`.
- **On FAIL:** recorded, and table work stops at the gate (section 3).

## 2. This run's queue order (the user's revised item 2)

**Order:** check (b) (incident A0, A1, A2, already done) → decision v6 → comparison (A0) → trimmed Diligent → Wandowski → **STOP**.

**Trimmed Diligent.** Limits and verdict rules are unchanged (protocol 2d, amendment 1; 900 µs bins, amendment 5).
- **Experiment:** holes 30, 40 and 50 mm in the 3 mm plate, at the nominal 50% depth (1.5 mm) only.
- **FE:** the 72 mm hole only, chosen by the Stage 1 fixed rule (most FE points with R_FE ≥ 0.068; ties go to the larger hole).
- **Pending:** the other six FE holes and the 45 / 55% depth sensitivity.
- **Output:** `diligent_fd_trimmed_v6.json` and `diligent_trimmed_gate_v6.json`.

**Wandowski:** as amendment 5, section 2.

**Pending, NOT run in this queue** (`dataset_step2_queue.pending_tasks`): the gate, the 9 nominal tables, C2, C5, C4/C7/C8, C9, the full Diligent set, and the tolerance grid. At STOP the queue reports the results and waits for the user before any table work, even if every gate condition passes.

## 3. Table gate (kept for later; not run this time)

Table work starts only if both of these pass; otherwise HALT.json is written before any table (`t_gate_tables`):
- **(a)** the check (b) comparison;
- **(b)** the Diligent FE comparison for the 72 mm hole: every judged point (PASS or FAIL; not inconclusive or out of band) passes its fixed per-point tolerance max(5%, his scatter), with at least one judged point.

The Diligent experiment comparison is reported but does not gate, because his hole depth and normalisation are uncertain.

Note that (b) adds a shape-level aggregation, "every judged point passes". The protocol gives verdicts per point only. This is the strictest reading of "passes its fixed limit".

## 4. Audit: remaining stop rules and minimum size (limits NOT changed)

| Rule | Comparison | Minimum size? |
|---|---|---|
| Check (b) comparison | absolute limits (0.3%, 0.002 periods) per judged channel | yes: channels below 1% of the receiver's largest energy are not judged |
| Solve residual ≤ 1e-10 per frequency (error, not HALT) | absolute | n/a |
| C1 order rule (< 1e-4 of the max for 3 orders) | sets N; not a stop | n/a |
| Diligent FE (per point; gate) | max(5%, scatter) | yes: inconclusive if R_FE < 0.0034 / tol |
| Diligent experiment (report only) | 15% | yes: inconclusive if R_exp < 0.023 |
| Wandowski (report only; last task) | 3% of the measured flight | yes: packets < 10% are not used (UNRESOLVED) |
| Swap guard (stop) | 4 GB absolute | n/a |
| **C2 (pending)** ≤ 0.3% | per (order, frequency): max\|ΔT\| / max\|T\| of that row | **low**: rows down to 1e-4 of the table's global max are judged against themselves, so a row at that level is held to 3e-7 of the global max |
| **C4 (pending)** ≤ 1e-3 (T2 vs T1) | same measure | **low**: same floor |
| **C5 (pending)** ≤ 1e-3 (clamp half vs full) | same measure | **low**: same floor |
| **C9 (pending)** ≤ 1e-4 | per (shape, order, source): wrap error / that order's own peak | **none**: a weak order (e.g. n = 5) is held to 1e-4 of itself, not of the summed field |

None of these limits is changed; the user decides before the table run. No other rule in the remaining run is comparative ("which model is worse") the way the v1 check (b) rule was.
