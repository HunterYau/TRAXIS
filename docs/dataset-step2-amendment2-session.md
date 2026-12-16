# Dataset step 2: amendment 2 session (2026-12-15)

Protocol: amendments 1–3 (`docs/dataset-step2-protocol-amendment-{1,2,3}.md`). Amendment 2 is commit 539e46e and amendment 3 is d7cdb9f; both were committed before the runs they govern. No run exceeded 15 min. Swap peaked at 1.04 GB (stop limit 4 GB). Nothing long was launched.

## 1. Results

| Item | Result | Limit |
|---|---|---|
| S1 v1 (800 kHz rebuild) | **FAIL**, kept on record (order 17: 9.2e-4 / 1.1e-4) | 1e-4 / 1e-5 |
| **S1 v2** (1200 kHz rebuild, v3 band 20/30/450/500 kHz) | **PASS**: worst envelope 3.08e-5, phase 6.44e-6 periods (order 17); orders 0 and 5 ≤ 3.4e-7 | 1e-4 / 1e-5 |
| **C3′** (direct solve ≡ CD time stepping, 40 × 2, orders 0/1/5/15) | **PASS**: worst 3.45e-7 | 1e-6 |
| Check (b), 3D refinement R0 → R1 (h 1.5 → 0.75 mm) | 0.611% envelope, 0.00077 periods | (decision input) |
| Check (b), 3D refinement R0 → R2 (2 → 4 layers) | 0.0002% / 0.000004 periods | (decision input) |
| Check (b), round refinement A0 → A1, A2, the decision, and the A3 re-run | **queued** (projected 15.6 h at the commit-limited worker counts) | — |
| Table pilot | outputs written correctly, re-run does no work, residual ≤ 4.7e-11, 0 retries | — |
| 9 nominal tables (incl. C1) | projected **5.6 h**, under the 8 h stop rule | 8 h |

Files: in `docs/research-results/dataset-step2/`:
- `s1_v2_synthesis.json`, `s1_mechanism.json`, `c3_fd_vs_cd.json`;
- `check_b_3d_refinement.json`, `check_b_3d_source_test.json`;
- `fd_pilot.json` (includes the projection).

## 2. Check (b) investigation: what is known, and a decision for you

**3D slab mesh.** The check (b) slab is Q5, h = 1.5 mm, 2 layers, recess patch 22.5 / 5 / 12. The qualified full-plate mesh is Q5, h = 2.5 mm, the same 2 layers, patch 17.5 / 3 / 4. So the slab is not the qualified mesh: it is finer in-plane and the same through the thickness.

**3D refinement.** Reduced healthy slab, 135 × 60 mm, 25 mm frame, receivers at shared nodes, common dt 8.20 ns. Run times: R0 31 s, R1 123 s, R2 about 60 s.
- Through-thickness refinement changes nothing measurable (0.0002%).
- In-plane refinement changes the incoming wave by up to **0.611%** (P2 u_y, 150 kHz).

**That 0.611% is almost entirely the source, not the mesh.**
- R1 re-discretises the 4 mm disc force on its own nodes.
- Exact Lamb theory driven by R0's and by R1's source nodes differs by **0.596%**.
- With the source change removed (R0 + exact(R1 source) − exact(R0 source), compared with R1), the mesh-only change is **0.091%** envelope, 0.00018 periods.
- The round-model variants all reuse the same check (b) point forces, so their refinement change is mesh only.
- The fixed decision rule compares raw changes. It is therefore biased toward calling the 3D slab less accurate. If that happens, the queue halts at `checkb_decide` ("3D less accurate → STOP"), as the rule requires.

Your options before launching:
- (a) keep the rule as fixed;
- (b) amend the 3D change to the source-matched value (0.091%);
- (c) rerun R1 with R0's point forces transferred, a cleaner mesh-only test that I can prepare.

**Exact Lamb theory (information).**
- Its cross-mode self-check fails only at **0–94 kHz** (0.89 at 2 kHz, falling to 1.2e-8 at 94 kHz). Every frequency above passes, and the radius check passes everywhere (≤ 4.4e-11). This is near-zero-frequency conditioning at complex frequency. Its values are kept as information only.
- Even so, the check (b) 3D record agrees with exact theory to **0.33%** worst (100 kHz, P1 u_z) and ≤ 0.2% elsewhere, with peak ratios of 1.0002 and 1.0000.
- The reduced slabs differ from exact theory by 76% because of reflections from their 25 mm frame. Refinement comparisons share the frame, so they remain valid.

## 3. Defect found and fixed: axis clamp rule (amendment 3)

The clamp rule applied the 0.9 margin twice: dt = 0.9 × min stable(n = 0, 1), then dt ≤ 0.9 × stable(n). The n² stiffness raises λ_max slightly everywhere: order 2's highest mode is at r = 640 mm, at −4.7e-9 relative. An axis clamp therefore never satisfies the rule, and the search clamps almost the whole model (order 15 kept 0.02 M of 3.6 M nonzeros).

Every table order ≥ 2 would have been wrong. The fix is dt ≤ stable(n, clamped), which gives genuine axis clamps of 0.6–3.0 mm for orders 2–45. S1 and check (b) were unaffected (dt there is 4.79 ns; the order-17 clamp is 0.63 mm).

## 4. Memory finding: SuperLU commit, not RAM, limits the workers

On Windows, scipy's SuperLU reserves about 1.25 kB of commit per nonzero of A up front: 4.3 GB at 3.4 M nonzeros, while it uses about 0.15 GB. Commit headroom is RAM + pagefile − committed, about 14–17 GB here. That allows:

| Matrix | Commit per worker | Workers |
|---|---|---|
| Table / A0 / A1 (about 3–3.8 M nonzeros) | ~4–5 GB | **3** |
| Refined C2 / A2 / A3 (about 6.7–7.4 M nonzeros) | ~9 GB | **1** |

Oversubscribing made allocations fail and retry. That caused the earlier failures, and order 17 of S1 v1 had 43 retries. The pool now sizes itself to the headroom (`axisym_fd.workers_for`).

**A larger Windows pagefile would raise the worker counts several-fold.** For example, a system-managed or fixed 48–64 GB pagefile only reserves address space; it does not use the disk unless touched. This is a system setting you would change. The projection below assumes the current limits.

## 5. Why S1 needed a rebuild above the band (analysis; your question)

Mechanism: **the complex-frequency (exponential-window) transform.** The record cut, the burst-convolution order and the time-step correction are not the cause.

**Order 17's spectrum is mostly outside the band.**
- At P1 u_z with the 150 kHz burst, the largest spectral value is 9.8e-16 at 585 kHz, against an in-band peak of 5.5e-16. Order 17 is evanescent at 150 kHz but propagates at 585 kHz, so the burst's small sidelobes there, multiplied by the steeply rising response, outweigh the in-band signal.
- Content above 800 kHz is still 13% of the in-band peak. For order 0 it is 2.5e-5.

**Why band-filtering both records doesn't remove it.**
- Each sample at ω − iσ is a growing exponential in time.
- The real-axis band filter removes content only on the real-frequency axis.
- A sample omitted above f_max leaves a hole whose real-axis spectrum has Lorentzian tails of relative size about σ/(2πΔf) (σ/2π = 4.4 kHz), amplified up to e^{σt} ≈ 1000 at the record end. Those tails fall inside the passband.

Measured at the worst channel (`s1_mechanism.json`):

| Test | Result |
|---|---|
| Rebuild cut-off 500 / 800 / 1200 kHz | 0.122 / 2.0e-3 / 1.6e-4 |
| Record cut moved from 250 µs to 450 µs | 500 kHz error worse (0.12 → 0.37), as e^{σT} predicts |
| 25 µs taper on the cut | no change |
| Pre-filtering the complex samples with W | 0.24 at every cut-off: W applied at complex frequency is a different filter |
| Burst order and time step | orders 0/5 agree to 2e-7; C3′ 3.5e-7 |

**Dataset assembly (real frequency bins, W applied per bin):** no σ, so no unwinding. W = 0 above 500 kHz and every bin the assembly needs (≤ 497.8 kHz) is solved. **The S1 effect does not occur there; its size is zero up to round-off.**

**What does occur instead is period wrap.** Content not decayed after the 450 µs period wraps into the record start. The only non-decaying content is the A1/SH1 cut-off at 488 kHz, where W = 0.135. From the measured decay of band-filtered ring-source responses at the defect's fit radius (`decay_failure.json`), the tail that would wrap into 150–250 µs is up to about **0.7%** of the channel peak for the worst source type, and about 0.06% for others. Far receivers see less, because cut-off energy barely propagates. **This can matter at the 0.1% level.**

**Proposed fix (needs your decision; it changes the dataset band):**
- End the band below the cut-off: a cosine ramp from 440 to 470 kHz, so W(488 kHz) = 0. This removes the only non-decaying content.
- Then check the wrap: assemble a scattered record with 450 µs and 900 µs periods, and require a difference ≤ 1e-4 in the window.

The alternative, assembling at complex frequencies, would need complex-frequency tables plus an S1-type rebuild beyond 1.2 MHz. Not recommended.

## 6. Pilot and projection

**Pilot** (30 × 1.5, label `_pilot`, kept apart from the real cache):
- one full 216-frequency order: **77 s wall at W = 3** (0.18 s wall per solve, 0.51 s CPU); 0 retries; residual ≤ 4.7e-11;
- a 13-frequency run at orders 0/8/16/24/32: max |T| at 500 kHz is 0.86 at order 16, 8.8e-4 at 24 and 3e-25 at 32, so **N ≈ 25** for 30 mm;
- one refined (C2) order: 1.0 s per solve at W = 1;
- re-run: no solves (3 s).

**Projection.** These are estimates: N is scaled from the pilot as N ≈ 25 × D/30. The round-model incident orders are assumed to be 35 and the Diligent orders 15 / 12.

| Part | Wall time at current commit limits |
|---|---|
| Check (b) round model: A0, A1 (W 3), A2 (W 1), decision, A3 re-run (W 1) | 15.6 h |
| 40 mm tables (C1) + 20 × 0.75 | 2.8 h |
| C2 (20 × 0.75, 40 × 2 refined; subset rule applies, W 1) | 3.1 h |
| C5 + remaining 5 nominal tables + C4/C7/C8 | 3.0 h |
| Diligent (16 shapes) + analysis | 2.9 h |
| Tolerance grid (19 shapes, 54 bins) + report | 2.7 h |
| **Total** | **≈ 30 h** (9 nominal tables alone: 5.6 h) |

With a larger pagefile (W ≈ 8 coarse, ≈ 4 refined), roughly 10–12 h is expected. This is an estimate: CPU scaling above 3 workers has not been measured.

## 7. The queue (prepared, not launched)

`examples/dataset_step2_queue.py`. There are 41 tasks in the protocol order; `plan` lists them with estimates. The queue is resumable:
- every order is an atomically written cache file;
- a task is marked done only after its result is written;
- a restarted queue skips finished tasks and cached orders.

These were verified by `selftest`: run, a stop mid-run, resume, and a re-run that skips everything.

A failed fixed check (check (b) decision or re-run, C2, C4, C5) writes `HALT.json` and stops. Swap above 4 GB stops it.

Commands (from the worktree):

```
cd C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.worktrees\dataset-scattering-tables
set PYTHONPATH=.
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue run --workers 10          :: launch / resume
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue console                   :: debug console (2nd window)
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue stop                      :: safe stop
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue status | plan
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue run --start-at table_40x2.0  :: tables first, check (b) left pending
```

- **Safe stop:** the `stop` command makes the runner exit before its next solve batch (within about 2 min). Closing the window or a PC restart is also safe: at most the order in progress is lost.
- **After a HALT:** read `outputs/dataset-step2/queue/HALT.json`, decide, then delete it to continue.
