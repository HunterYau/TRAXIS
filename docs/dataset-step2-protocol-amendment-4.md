# Dataset step 2: protocol amendment 4 (fixed before any run it governs)

These are the user's decisions of 2026-12-15, made after the amendment 2 session report (`docs/dataset-step2-amendment2-session.md`, commit 083c4bc). The protocol and amendments 1–3 stay in force except where changed here.

## 1. Dataset band v4 (replaces the v3 band everywhere from now on)

**W4(f):**
- 0 below 20 kHz;
- cosine ramp 20–30 kHz;
- 1 on 30–440 kHz;
- cosine ramp to 0 at **470 kHz**;
- 0 above.

Applied the same way as v3: to the full record first, then cut; windows end ≥ 50 µs before the record end. Code: `examples.dataset_step2_axisym.band_weight_v4` / `band_v4`.

**Reason.** The dataset assembly works frequency by frequency at real frequencies over a 450 µs period, so content that has not decayed within the period wraps into the record start.
- With the v3 band, the only non-decaying content was the A1/SH1 cut-off ring at about 485–488 kHz, where W3 = 0.12–0.135.
- The measured band-filtered tail near the defect was up to about 0.7% of the channel peak (`decay_failure.json`), above the 0.1% level.
- With W4 = 0 above 470 kHz, cut-off content is excluded.

Past results are not reopened:
- S1 v1 (FAIL) and S1 v2 (PASS) are synthesis checks made with the v3 band and stay on record.
- C3′ is band-independent.

**Tables** (amendment 1 frequencies changed):
- Bins f_k = k / 450 µs, **k = 10 … 211** (22.22–468.89 kHz, 202 bins). W4 > 0 at every bin; W4(471.1 kHz) = 0.
- The extra 500 kHz solve is dropped.
- The A1/SH1 cut-offs (≈ 485–488 kHz) lie above the band, so the extra rows and columns never occur.
- **C1** (and the order rule of every shape) is evaluated at the **top bin, 468.89 kHz**, instead of 500 kHz. The rule itself is unchanged.
- **C2** uses 20–470 kHz.
- **C7** uses all bins.
- The **tolerance grid** uses every 4th bin, k = 10, 14, …, 210 (51 bins).
- Diligent is unchanged: its bins are ≤ 340 kHz, where W4 = W3 = 1.

## 2. New fixed check C9: period wrap

**Inputs:**
- shapes 20 × 1.5 (the slowest measured decay) and 40 × 2 (the largest);
- orders {0, 1, 2, 5};
- the 6 ring-source types (unit spectrum);
- the scattered field (defect − healthy) at every fit-annulus node and component.

**Records.** Band-limited impulse responses by real-frequency synthesis, y_P(t) = irfft over f = k/P of W4(f)·S(f), for:
- P = 450 µs (the table bins);
- P = 900 µs, which adds the odd bins k′ = 19, 21, …, 421 of the 900 µs grid. The even bins are the table bins.

**Measure.** Per order and source type: max over t ∈ [0, 400 µs] and over channels of |y₄₅₀ − y₉₀₀|, divided by max over the same window and channels of |y₉₀₀|. The window ends 50 µs before the shorter period's end.

**Limit ≤ 1e-4.** A FAIL halts the queue (stop and report).

Notes:
- The fit-annulus fields are stored with each order from now on (`Xs`, `Xh` in the order cache) so that only the odd bins are solved for C9.
- Unit-spectrum ring sources are the most demanding excitation. The far-receiver assembly (step 3) has its own arrival-time span and is not covered by C9.

## 3. Check (b): source-matched 3D refinement (option 3)

**R1s** is the R1 mesh (h 0.75 mm) driven by **R0's exact nodal forces**:
- each R0 nodal force is applied as a point force at its node position, through R1's shape functions;
- R0's Q5 space is nested in R1's (same order, h/2), so for every R0 field the load work is identical;
- the R0 vs R1s change is therefore mesh-only.

R2 is re-run with R0's forces only if its source differs from R0's: same in-plane nodes, so it is checked numerically, not assumed. R1 (own source) stays on record as information.

**Decision rule unchanged** (amendment 2):
- 3D change = max(R0 vs R1s, R0 vs R2);
- round change = max(A0 vs A1, A0 vs A2);
- the larger worst-envelope change is the less accurate model; ties within 10% are decided by phase;
- STOP if the 3D slab is the less accurate.

All comparisons use the W4 band. The incident order rule (1e-4, 3 extra) is unchanged.

## 4. Solver: MKL PARDISO (`traxis/pardiso_mkl.py`), conditional on acceptance

**Method:**
- complex-symmetric PARDISO (mtype 6, upper triangle of A = K + diag(d), K real symmetric to 1.5e-16);
- METIS ordering, with the analysis reused for all frequencies of an order;
- pivot perturbation 1e-8 with automatic iterative refinement.

**Safeguards:**
- The residual ≤ 1e-10 is still checked at every frequency.
- Above it, the frequency is redone with complex-unsymmetric PARDISO (mtype 13, scaling and matching), then SuperLU. If all fail, the run raises an error.

**Acceptance (fixed, before any use):** on the S1 cases (round model A0, orders 0, 5, 17, healthy and defect, all 602 frequencies of the 1200 kHz complex grid), PARDISO vs SuperLU:
- receiver values: max over frequencies of ‖G_P − G_S‖/‖G_S‖ (12 receiver values per frequency, SuperLU values from the cache) **≤ 1e-10**;
- full solution vectors at 10 frequencies per case (fresh SuperLU): ‖x_P − x_S‖/‖x_S‖ **≤ 1e-10**.

If either fails, SuperLU stays and this is reported. Workers and threads per worker are set from the pilot's measured throughput.

## 5. Check (b) by real-frequency synthesis, conditional on validation V1

**Records.** Round-model records come from real-frequency synthesis, the method the dataset assembly will use:
- period P_b = N_b Δt with N_b = next_fast_len(⌈450 µs / Δt⌉) (Δt = the check (b) step);
- bins f = k/P_b with W4(f) > 0 (20–470 kHz);
- y = irfft(W4 · B · z · U)[0 … n_t − 1], with B the exact burst DTFT and z = e^{iωΔt} the record shift;
- the 3D records are processed as before (burst, W4 on the 250 µs record), windows to 200 µs.

**Validation V1 (fixed, before use)** on the S1 cases:
- round model A0, orders 0, 5, 17, healthy and defect;
- real-frequency records vs the model's own CD time-stepped records (`b_axi_n{0,5,17}.npz`), processed exactly like the 3D records;
- every channel with energy ≥ 1%, 6 bursts;
- limits: envelope **≤ 1e-4**, phase **≤ 1e-5** periods (the S1 limits).

**Outcomes:**
- If P_b = 450 µs fails, a single fallback to P_b = 900 µs is allowed.
- If both fail, check (b) stays on the complex-frequency synthesis (1200 kHz grid, W4 band), and this is reported.
- If V1 passes, the incident order rule, the A0/A1/A2 refinement comparisons, the decision and the A3 re-run all use real-frequency synthesis.

V1 measures the record-truncation leak and the period wrap of the round model. The 3D record's own truncation leak is of the same kind (same 250 µs record, same filter). This proxy is stated as a limitation.

## 6. Queue

The queue is prepared but not launched. Its order:
1. check (b) (incident A0/A1/A2, decision, A3 re-run);
2. 40 mm tables (C1), 20 × 0.75;
3. C2, C5;
4. the remaining nominal tables, then C4/C7/C8;
5. **C9**;
6. Diligent;
7. the **tolerance grid, last**.

Swap guard (4 GB), stop file and resumability are unchanged.
