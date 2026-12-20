# DSM Stage 2 protocol: the single 40 × 2 mm sharp table and the C9 definition fix

Written 2026-12-20 before any Stage 2 run. Stage 1: `docs/dsm-stage1-results.md` (tag dsm-stage1-done).

## Table
One table, **40 × 2 mm, sharp corner, nominal mesh**: the amendment-7 sharp-table code path, which matches the 3D
solver's recess (vertical wall, flat floor, no fillet).
- 404 bins k/900 µs, k = 19..422 (21.1–468.9 kHz).
- C1 order rule at the top bin.
- Fit annuli R+15..R+30 mm (T1) and the second annulus (T2).
- Fit-node fields kept for orders 0, 1, 2, 5 (needed by C9).

Queue: `examples/dsm_table_queue.py` (new). It reuses the amendment-7 queue functions with its own state directory
`outputs/dsm/queue_table` and results `docs/research-results/dsm/stage2`. The table cache is the shared one
(`outputs/dataset-step2/fdtables/D40_d2`, empty before this run). PARDISO, 12 × 1 layout, swap stop 4 GB, HALT only on a
real failure.

## Checks and limits (unchanged from amendment 7 except C9's window)
- **C4** (T2 vs T1, every judged entry): ≤ 1e-3.
  - Judged: |T_ref| ≥ 1e-3 × the frequency maximum over all orders and entries.
  - C7 (|S^H S − I|) is a flag at 1e-2. C8 is reported.
- **C5** (the two highest clamped orders, half clamp vs full clamp, judged entries): ≤ 1e-3.
- **C9, fixed definition.** Scattered fit-node fields of orders 0, 1, 2, 5 (6 ring sources), band-limited with W4, are
  synthesised over a 900 µs period (the dataset's bins) and over 1800 µs (the 900 µs bins plus the odd 1800 µs bins).
  - Error = max |y900 − y1800| **over t ∈ [0, 400 µs]**, relative to the record's own peak.
  - An (order, source) record is judged if its peak is ≥ 1e-3 × the largest peak over the C9 orders.
  - Limit **1e-4**.
  - **Definition fix (recorded, not a limit change):** amendment 5/7 used [0, 850 µs]. The zero-phase W4 filter rings
    before t = 0, and this ringing lands at the end of the 900 µs period (the amendment-7 dry run: 1700–1800 µs
    content 7.9e-2 in y1800; causal tail 2.9e-6). The dataset never uses that part of the period: records are 450 µs,
    analysed over 0–400 µs. The original [0, 850 µs] measure is still computed and reported next to the fixed one, and
    the amendment-7 dry-run result (30 × 1.5, n = 0: 1.6e-3 to 1.46e-2, FAIL as defined) is kept.
- **C2** is dropped for this sharp table (user decision; the predicted failure is in amendment 7).

## Near-field confirmation of the safe gap (Stage 2 item 5)
- Measure: the scattered-field split residual res_s(f) on fit annulus 1 (R+15..R+30 mm). This is the part of the
  scattered field that the propagating outgoing waves do not explain: near field plus numerical error. It is relative to
  the scattered field on the annulus.
- Extrapolated to the other recess's rim with the slowest evanescent decay κ(f) from Stage 1 (`gap.json`, linear
  interpolation): q(f) = res_s(f) · exp(−κ(f) · (g_AB − 15 mm)), with g_AB = 152.1 mm the A–B edge gap.
- Judged bins: W4(f) > 0 and the order's largest |T1| ≥ 1e-3 × the frequency maximum over all orders.
- **Pass:** q ≤ 1e-3 for every judged (order, bin).
- If it fails, move the recesses farther apart if they still fit; otherwise skip the two-defect test.

## Content below 40 kHz (Stage 2 item 6)
For each burst (5-cycle Hann, 50, 100, 150, 200, 250, 270, 285, 300 kHz), with the band W4:
- E_low = ∫_{20}^{40} |B W4|² df / ∫ |B W4|² df (energy fraction);
- A_low = ∫_{20}^{40} |B W4| df / ∫ |B W4| df (amplitude fraction: the relative bound on a time-domain sample error from a
  relative spectral error confined to 20–40 kHz).

Table error below 40 kHz: ε_low = max over orders and judged entries at bins < 40 kHz of max(C4 relative error, C7).
- **Could affect results** if A_low · ε_low > 1e-3 (10 % of the 1 % validation limit) for any burst.
- If so: STOP and report.
- Reported either way, with the same quantities for 40–50 kHz.

## Records
Results go to `docs/research-results/dsm/stage2/`. Commit before the run (this file and the queue), after the run, and
after the checks. Tag `dsm-stage2-done` when the stage passes.
