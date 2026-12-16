# Dataset step 2: protocol amendment 2 (fixed before any run it governs)

These are the user's decisions of 2026-12-15, made after the S1 stop report (`docs/dataset-step2-fd-s1-stop.md`, commit ac7591e). Amendment 1 (`docs/dataset-step2-protocol-amendment-1.md`) and the protocol stay in force except where changed here.

## 1. S1, version 2

**S1 v1 stays on record as a FAIL** (`docs/research-results/dataset-step2/s1_synthesis.json`): order 17, envelope 9.18e-4 and phase 1.14e-4 periods, against limits of 1e-4 and 1e-5. Its rebuild cut-off was 800 kHz.

**Band rule.** The v3 band rule was adopted before S1 v1, and S1 v1 already used it on both records:
- the dataset band is W(f) = 0 below 20 kHz, a cosine ramp over 20–30 kHz, 1 on 30–450 kHz, and a cosine ramp to 0 at 500 kHz (`examples/dataset_2d_proof_v2.band_weight`);
- W is applied to the full record first, and the record is cut afterwards.

The user's first draft of this amendment named a 440/470 kHz band and a 500 kHz rebuild. Told that v1 had already filtered both records with the 450/500 band, the user chose: **keep the v3 band (450/500) and rebuild to 1200 kHz.**

**Synthesis (changed): cut-off 1200 kHz.** ω_m = 2πm/T_p − iσ for 0 ≤ f ≤ 1200 kHz, which is 602 frequencies on the check (b) grid. T_p, σ = ln(1e6)/T_p, the burst spectra and the rebuild formula are unchanged. This synthesis is used everywhere synthesis is used:
- S1 v2;
- the round-model records of the check (b) investigation and re-run;
- exact Lamb theory.

**S1 v2:**
- synthesised A0 vs the time-stepped records `b_axi_n{0,5,17}.npz`, healthy and defect;
- every channel with energy ≥ 1%, 6 bursts (100–400 kHz), v3 band on the full records, window ≤ 200 µs;
- limits unchanged: envelope ≤ **1e-4**, phase ≤ **1e-5** periods. A FAIL stops the work.

Disclosure:
- The order-17 values at 1200 kHz were already seen in the S1 v1 diagnostic: envelope 3.1e-5, phase 6.4e-6 (`s1_failure_diag.json`).
- Orders 0 and 5 at 1200 kHz have not been computed.
- Solves on the identical grid are reused from the cache: S1 v1 for ≤ 800 kHz, and the diagnostic for order 17 at 800–1200 kHz. Recomputing them gave identical results (bit-for-bit, and 1.9e-13 for the new solver path). Only the missing frequencies are solved.

## 2. Solver change (recorded)

`traxis/axisym_fd.solve`:
- Each frequency is first factorised **without pivoting** (SuperLU `diag_pivot_thresh = 0`, MMD ordering).
- The relative residual ‖A x − f‖/‖f‖ is checked at **every** frequency against 1e-10.
- Above 1e-10, the factorisation is redone with partial pivoting. If that is also above 1e-10, the run raises an error.
- Reason: partial pivoting exploded the fill when the operator is strongly indefinite (order 17 at 1.2 MHz: 7.7 M → 597 M entries, 0.3 s → 545 s), and this caused the memory failures.

Worker processes are restarted every 8 tasks; this releases memory SuperLU leaks after a failed allocation.

**Memory guard (new).** The work stops if swap use exceeds **4 GB**. The pool checks before every task submission and on every result; GPU runs check before launch.

## 3. Check (b) investigation: refinement variants

Amendment 1 used: 3D change = max over R1, R2; round change = max over A1, A2, A3.

To compare like with like, the decision now uses **separate in-plane and thickness refinements for both models:**
- 3D: max over **R1** (h 0.75 mm) and **R2** (4 layers);
- round: max over **A1** (r ≤ 0.75 mm in the plate region) and **A2** (z layers split).

A combined 3D refinement (h 0.75 mm and 4 layers, about 23 M DOFs, over 10 min) does not fit the run limits, so neither model uses a combined variant in the decision. A3 (both refinements) remains the round model for the check (b) re-run.

Everything else is as in amendment 1:
- signals: healthy, no recess, at P1–P4;
- bursts and processing: v3;
- order rule;
- decision rule (larger worst-envelope change = less accurate; ties within 10% decided by phase);
- **STOP if the 3D slab is the less accurate**;
- exact Lamb theory as information.

**Session budget (user, 2026-12-15).** No single run over 15 min. The round-model order loops count as one run per order, cached and resumable. Nothing that would take more than about 1.5 h is started in this session.

If the A3 check (b) re-run projects beyond the remaining session budget, it becomes the **first item of the long-run queue**, and a FAIL there halts the queue.

## 4. Tolerance grid (approved, runs later, after the nominal tables)

For each of the 9 nominal (D, d):
- two one-sided extra shapes: (D + 0.2 mm, d) and (D, d + 0.1 mm);
- on every 4th table bin: k = 10, 14, …, 222 (54 bins);
- orders 0 … N of the nominal shape (no new rule).

Linearity check: on the middle nominal shape (30 × 1.5), also (D − 0.2 mm, d).

Reported:
- sensitivities |ΔT|/0.2 mm and |ΔT|/0.1 mm (max over entries with |T| ≥ 1e-4 of the shape's global maximum);
- the implied ±0.1 mm spread;
- the linearity ratio (one-sided slope vs central difference).

## 5. Long runs: prepared in this session, launched later by the user

Queue order:
0. The A3 check (b) re-run, if deferred by section 3.
1. C1 (N at 40 × 2, 40 × 0.75, 40 × 1.5).
2. C2 (refined 20 × 0.75 and 40 × 2).
3. C5 (40 × 2, clamp r_c/2).
4. The 9 nominal tables with C4, C7 and C8.
5. Diligent 2d.
6. The tolerance grid.

C3′ (FD ≡ CD) is a short check and runs in this session, before the pilot.

The queue is resumable: every order of every shape is a cached file, and a finished task is never redone. A failed fixed check (C2, C3′, C4, C5, or the check (b) re-run) halts the queue.
