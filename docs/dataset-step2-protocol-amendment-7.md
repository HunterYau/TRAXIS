# Dataset step 2: protocol amendment 7 (2026-12-20; the user's decisions after the optimization report)

The protocol and amendments 1–6 stay in force except where changed here.

## 1. Decisions (the user's)

1. **No GPU/H200 or distributed implementation** for now.
2. **Build the 9 SHARP nominal tables** as a queue the user launches (`examples/dataset_step2_tables_queue.py`).
   - Apply the C2 mode sign-convention fix and the 1e-3 floor (relative to the frequency maximum over all orders) before the run.
   - HALT.json only on a real failure, not on entries below the floor.
   - A tiny dry run checks that the queue starts correctly. The queue is not launched by Claude.
3. **Fillet (rounded-corner) tables are deferred** until the later optimization steps are done.

## 2. What the queue runs, in order

| Task | What | Gate (HALT.json) |
|---|---|---|
| `table_20x0.75` … `table_40x2.0` | the 9 nominal sharp tables, 404 bins, C1 order rule (unchanged) | a non-finite T1/T2 coefficient inside the propagating block |
| `C4_C7_C8` | C4 T2 vs T1 (≤ 1e-3), C7 unitarity (flag > 1e-2), C8 reciprocity (report) | C4 only |
| `C5_40x2` | the two highest clamped orders of 40 × 2 with half the clamp radius (≤ 1e-3) | C5 |
| `C9_wrap` | 900 µs vs 1800 µs period wrap (≤ 1e-4), 20 × 1.5 and 40 × 2, orders 0, 1, 2, 5 | C9 |
| `C2_20x0.75`, `C2_40x2.0` | nominal vs refined (H/2, 4 layers), ≤ 0.3 % | C2 |
| `summary` | `docs/research-results/dataset-step2/tables_v7/summary.json`, including the list of failures | — |
| `gate` | every check result | HALT.json listing **every** real failure |

The tables come first, so no check failure can block a table. Each check records its result (`tables_v7/*.json`); the final `gate` writes HALT.json if any check has a real failure and lists all of them. A failure in one check therefore does not stop the others from running (changed after the dry run: C9 fails as defined, section 5, and would otherwise have blocked C2). A solver failure (residual above `RES_TOL` after every fallback) stops the queue with status `error`, as before; the swap guard (4 GB) stops it with status `stopped`. Both are resumable.

**Not in this queue:** the amendment 6 table gate (check (b) comparison and Diligent FE 72 mm). The user's decision 2 replaces it for this run. On record: the check (b) comparison FAILED (A0: envelope 0.65 %, phase 0.0025 periods; `check_b_compare_v6.json`), explained by the sharp-corner discretisation error (`dataset-step2-checkb-diagnosis.md`), and Diligent is INCONCLUSIVE (`diligent-decision.md`). Also not in this queue: the full Diligent set, Wandowski, the tolerance grid.

## 3. Judging rule (C2, C4, C5)

**Judged entry:** |T_ref| ≥ 1e-3 × the largest |T_ref| at the same frequency, over all orders and all entries. Non-finite entries (non-propagating modes) are not judged. This is the check-1 rule of the fillet study (`examples.dataset_step2_fillet.judged`), used for O1 V2 and O3.

**Error:** |T − T_ref| / |T_ref| per judged entry, against the unchanged limits (C2 0.3 %, C4 1e-3, C5 1e-3).

**Failure:** any judged entry over its limit, or a non-finite T where T_ref is judged.

**Reported, never gated:** the worst entry-relative error below the floor; the worst |ΔT| / frequency maximum over all entries; the protocol queue's row measure (`table_measure`, rows down to 1e-4 of the global maximum, row-relative).

**References and maxima:**
- C2: T_ref = the refined table; the frequency maximum is over the orders run (all orders unless the refined run projects above 2 h, then the protocol subset).
- C4: T_ref = T1 (fit annulus 1); maximum over all orders of the table.
- C5: T_ref = the half-clamp result; maximum over **all** orders of the nominal 40 × 2 table (the half-clamp run has only the 2 clamped orders). If no clamped entry reaches the floor, C5 has no judged entry and is reported as such (not a failure).

**Reading taken:** "the 1e-3 floor" is applied per entry with the entry-relative error, as in the fillet check 1, O1 V2 and O3 (the user's 0.3 % / 1e-3-floor criterion). The protocol's row-relative measure is reported alongside.

## 4. Mode sign convention (C2)

C2 compares meshes with different thickness nodes (2 vs 4 layers), where `aw.ModeSet`'s phase rule can flip a mode's sign (fillet protocol, addendum 1). Both tables are re-referenced to one convention before the comparison: each mode's in-plane displacement at the top surface is real positive, T'_ij = c_i T_ij / c_j. The factors are computed per bin from the same Bloch cells, h and dt the split used (`conv_table`, cached as `conv_top.npz` in the table directory). The stored-convention result and the number of flipped factors are reported alongside.

C4 and C5 compare coefficients of one mesh with one `ModeSet`: |c| = 1, so the convention cancels exactly in |ΔT| / |T|.

## 5. C9 floor

C9 is a time-domain check per (shape, order, source): max |y900 − y1800| over [0, 850 µs] / that record's own peak, limit 1e-4 (unchanged). A record is judged if its peak ≥ 1e-3 × the largest peak over the C9 orders for the same shape and source. The unfloored worst and the error relative to the largest peak are reported.

**Dry-run finding: C9 fails as defined, and the failure is the check's window, not the tables.** On the dry-run data (30 × 1.5, order 0, all 6 sources; not a C9 shape) the measure is 1.6e-3 to 1.5e-2, against 1e-4. From the 1800 µs record of source 0 (peak at 15 µs), as a fraction of the peak:

| 1800 µs record, interval | max | meaning |
|---|---|---|
| 800–900 µs | 5.6e-6 | causal tail |
| 900–1000 µs | 2.9e-6 | causal tail (what wraps into a 900 µs record) |
| 1500–1600 µs (= −300…−200 µs) | 3.5e-4 | pre-ringing before t = 0 |
| 1600–1700 µs (= −200…−100 µs) | 2.1e-3 | pre-ringing |
| 1700–1800 µs (= −100…0 µs) | 7.9e-2 | pre-ringing |

- The synthesis is exact: y900(t) = y1800(t) + y1800(t + 900 µs) to 5.7e-16 of the peak.
- The W4 band weight is zero-phase, so each band-limited record rings before t = 0 as well as after. That pre-ringing sits at the end of the period and wraps onto the end of the 900 µs window: |y900 − y1800| is 2.9e-6 over 0–100 µs and grows to 7.9e-2 over 800–900 µs.
- The window ends 50 µs before the period end (amendment 5), where the pre-ringing is still about 1e-2. The real period-wrap of the causal tail is about 3e-6, well under 1e-4.
- Not changed here: the check stays as defined and is expected to FAIL at the gate. The fit-node fields of both bin sets are stored, so a revised C9 window or measure can be evaluated later **without new solves**. For example, a window ending where the pre-ringing is < 1e-4 (about 400 µs before the period end on this record), or a measure of the causal tail only. This is the user's decision.

## 6. Prediction for C2 (made before the run)

C2 is expected to **FAIL for real**. From the existing sharp S1 (= nominal table mesh) and S2 (= C2 refined mesh) data at 30 × 1.5 (fillet study, 10 frequencies, all orders), with this rule:
- 1079 judged entries; 72 % exceed 0.3 %; median 0.67 %; worst 158 %;
- the same with the stored convention (no flips at these frequencies).

This is the slow sharp-corner convergence already measured (β ≈ 1.1; fillet results, check 2) and behind the check (b) failure. C2 runs after every table and the other checks; its failure is listed by the final gate. C4 on the same S1 data: worst 1.9e-5 (limit 1e-3), so no C4 failure is expected.

## 7. Solver layout

PARDISO, `LAYOUT = (12, 1)` (optimization O2), reduced by `fd.layout_for` to the commit headroom: 11 × 1 for the nominal meshes and 7 × 1 for the refined meshes at the dry run's headroom (16.4 GB). The thread count only changes rounding (≤ 1.2e-8 of the bin maximum, O2).

## 8. Dry run

`python -m examples.dataset_step2_tables_queue dryrun` (separate directory `outputs/dataset-step2/queue_tables_dry`, label `_dry7`; record `docs/research-results/dataset-step2/tables_v7/dryrun.json`). It uses the queue's own runner and task functions.

| Item | Result |
|---|---|
| Gate logic, synthetic data | PASS on all 6 cases: a 400 % error below the floor is ignored; 1 % on a judged entry fails; a non-finite judged entry fails; non-propagating modes are excluded; an A0 sign flip fails without the convention and passes with it |
| Preflight, 9 nominal + 2 refined meshes | all build; nnz 2.96–3.01 M (nominal), 6.67 / 6.85 M (refined); layout 11 × 1 / 7 × 1; no cached orders |
| 30 × 1.5, orders 0 and 8, 404 bins | 29 s and 36 s per order (11 × 1); max residual 2.1e-11; no fallbacks; no non-finite propagating coefficient |
| Stop request mid-run | the next order stopped before solving; status `stopped`; exit 0 |
| Resume | finished the stopped order, then C4/C7/C8, C9 and the gate |
| Gate | HALT.json written (C9, section 5); exit 2 |
| Restart while HALT.json exists | refused; exit 2 |
| Re-run after HALT.json removed | finished tasks skipped (5 ms); the gate ran again |
| C4 on the dry data | worst 4.5e-6 over 4622 judged entries. Below the floor, not judged: 9.0e4 (entry-relative), which is why the floor matters |
| Mode convention, 404 bins | 1.6 s; min \|u_top\|/max\|u\| = 0.72 (no ambiguous mode); \|Im c\| ≤ 1.1e-6 |

**Projection** (`tables_v7/projection.json`): the v5 estimate per task × 0.656, the measured 36 s order at 30 × 1.5 vs the v5 basis of 55.4 s per order.
- The 9 tables: **2.6 h**, from 0.21 h (20 mm) to 0.38 h (40 mm) each.
- C5 + C9: 0.1 h. C2: 0.46 + 0.90 h. Whole queue: **4.2 h**.
- These are estimates. N per shape comes from the C1 rule during the run. The refined meshes run at 7 × 1, and their scaling from the v5 basis is the least certain.

**Expected end state:** every task done, then HALT.json at `gate` listing C9 (section 5) and C2 (section 6). C4 and C5 are the checks of the tables themselves. A HALT at the gate does not stop or invalidate any table.
