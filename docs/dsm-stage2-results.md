# DSM Stage 2 results: the 40 × 2 mm sharp table

Protocol: `docs/dsm-stage2-protocol.md` (commit 92dec53, written before the run). Queue: `examples/dsm_table_queue.py`.
Raw results: `docs/research-results/dsm/stage2/` (table_D40_d2.json, table_D40_d2_ch.json, C4_C7_C8.json, C5.json,
C9.json, nearfield.json, below40.json). Log: `outputs/dsm/queue_table/queue.log`.

## Outcome
**The stage did not pass as defined. C9 (fixed window) is 1.21e-4 against its 1e-4 limit.** Every other check passes.
The limit stays as written, and C9 is recorded as a FAIL. The queue's gate wrote `HALT.json`, which stays in place as the
record. The near-field and below-40 kHz diagnostics do not depend on C9, so they were then run on their own (logged in
queue.log as manual runs).

| Check | Limit | Result | Verdict |
|---|---|---|---|
| Table build | finite, residual | N = 31 (C1 rule), 35 orders (0–34), max residual 4.0e-11, 0 fallbacks, 0 non-finite propagating, 20.1 min | done |
| C4 (T2 vs T1, judged entries) | ≤ 1e-3 | worst 8.77e-4 over 50,155 judged, 0 over limit (median 1.7e-8) | PASS |
| C7 (unitarity flag) | flag 1e-2 | 7.64e-4 | no flag |
| C8 (report) | — | 2.48e-4 | reported |
| C5 (orders 30, 31, half vs full clamp) | ≤ 1e-3 | 0 judged entries: both orders are below the 1e-3 floor at every bin (largest absolute difference 9.9e-7 of the frequency maximum) | PASS (no judged entry) |
| **C9 fixed, [0, 400 µs]** | **≤ 1e-4** | **worst 1.21e-4** (order 0, ring source 4; source 5: 1.20e-4); 24/24 records judged | **FAIL** |
| C9 original, [0, 850 µs] (report only) | (1e-4) | 3.11e-2 | FAIL as originally defined (expected: the zero-phase filter's pre-ringing lands at the end of the period) |
| Near field at the A–B gap | q ≤ 1e-3 | worst q 1.1e-14 (order 29, 468.9 kHz, res_s 3.8e-6) | PASS |
| Below 40 kHz | A_low·ε_low ≤ 1e-3 | worst 8.5e-5 (50 kHz burst) | cannot affect results |

## C9: what failed, and what it means
- C9 compares the scattered fit-node fields synthesised on the dataset's 900 µs bins with those on the 1800 µs grid, over
  0–400 µs. The difference is the part of the table's time response that wraps round the 900 µs period.
- Records over 5e-5 of their own peak (order, ring source: fixed / original):

  | order, source | [0, 400 µs] | [0, 850 µs] |
  |---|---|---|
  | 0, 4 | **1.21e-4** | 1.21e-2 |
  | 0, 5 | **1.20e-4** | 1.22e-2 |
  | 2, 4 / 2, 5 | 9.6e-5 | 3.7e-3 |
  | 1, 4 / 1, 5 | 7.8e-5 | 1.0e-2 |
  | 0, 1 | 7.0e-5 | 7.2e-3 |
  | 1, 1 | 6.5e-5 | 5.8e-3 |
  | 2, 1 / 2, 3 | 5.8e-5 | 4.1e-3 / 2.3e-2 |
- Likely cause: the scattered field's late time response (low-order, slowly decaying ringing) still has about 1e-4 of
  its peak after one 900 µs period, so it wraps into 0–400 µs. This is a property of the frequency grid, not an error in
  the table's values (C4, C5 and C7 pass).
- Size against the validation limits: 1.2e-4 of the peak is about 80× below Stage 6's 1% envelope limit, and the
  error is spread over the record rather than added to one arrival. Stage 6 measures the end-to-end effect directly.
- Not fixed: the only fixes would be a longer frequency period (a new table on a finer grid) or a looser limit. The
  second is not allowed. The first changes the agreed 900 µs processing, so it is the user's decision. Both are listed
  as options in the final report.

## Near field at the A–B gap
- res_s on annulus 1 (R+15..R+30 mm) is at most 3.8e-6 at every judged (order, bin). With the slowest evanescent decay
  over the remaining 137 mm, q ≤ 1.1e-14.
- The near field is gone at the gap by a very large margin. The two-defect layout (A–B edge gap 152.1 mm) stands.

## Content below 40 kHz
- Table error at bins below 40 kHz: ε_low = 8.77e-4 (C4 worst over 738 judged entries; C7 3.9e-4). For 40–50 kHz:
  2.5e-4.
- Burst fractions in 20–40 kHz after W4:

  | burst (kHz) | E_low | A_low | A_low · ε_low |
  |---|---|---|---|
  | 50 | 3.9e-2 | 9.7e-2 | 8.5e-5 |
  | 100 | 2.6e-5 | 2.5e-3 | 2.2e-6 |
  | 150–300 | ≤ 4.8e-6 | ≤ 7.3e-4 | ≤ 6.4e-7 |
- The 50 kHz burst puts about 10% of its amplitude in 20–40 kHz, but the table is accurate there (8.8e-4). The bound
  8.5e-5 is 12× below the 1e-3 threshold, so **it cannot affect results**. No STOP.

## Files
- New: this file. Results JSONs listed above.
- Table cache (large, gitignored): `outputs/dataset-step2/fdtables/D40_d2/` (35 orders), `D40_d2_ch/` (C5),
  `D40_d2_c9odd1800/` (C9). SHA256 manifest: `docs/research-results/dsm/stage2/table_manifest.json` (44 files).
