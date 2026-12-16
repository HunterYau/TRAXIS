# Dataset step 2, amendment 1: stopped at check S1 (synthesis validation)

Date: 2026-12-15. Protocol: `docs/dataset-step2-protocol-amendment-1.md` (committed 8e60e0e before any run).
Result: **S1 FAILED at order 17. Work stopped there.** No check (b) investigation run, no table run, no Diligent run.
Amendment 1 limits and settings are unchanged.

## 1. What was asked and where it stands

| Item | State |
|---|---|
| Amendment written before any table run (reason: the A1 cut-off near 488 kHz does not decay in any finite record) | Done, 8e60e0e |
| Tools: direct CD-consistent FD solver (`traxis/axisym_fd.py`), exponential-window synthesis, exact Lamb theory (`traxis/lamb_exact.py`) | Written; exact theory checked (section 4) |
| S1: synthesised round-model records vs its time-stepped records (orders 0, 5, 17; healthy and defect) | **FAIL at n = 17** (section 2) |
| Check (b) investigation (refinement of each model, exact theory, decision) | Not run (scripts written, `examples/dataset_step2b_accuracy.py`) |
| C3′, pilot/projection, C1, C2 (20 × 0.75, 40 × 2), 9 nominal tables, Diligent 2d | Not run (driver written, `examples/dataset_step2_fdtables.py`) |

**3D slab mesh vs qualified full-plate mesh (asked in item 2).** They are not the same.
- The check (b) 3D slab uses Q5 GLL hexahedra, h = 1.5 mm in-plane, with 2 Q5 layers through 3.175 mm (interface at z = 1.5 mm). Its recess patch is P 22.5 mm, n_in 5, n_out 12, a_frac 0.55.
- The qualified full-plate mesh (`docs/q5-fullplate-runs.md`) uses Q5, h = 2.5 mm, the same 2 layers, and a recess patch of 17.5 / 3 / 4.
- So the slab is finer in-plane than the qualified mesh and identical through the thickness.

**CPU.** The CPU is an i7-12700F with 12 physical cores (8 performance + 4 efficiency) and 20 threads. S1 used 6–8 worker processes with BLAS at 1 thread each.

## 2. S1 result

S1 compares the synthesised record against the time-stepped record. Both come from the same round model (check-b mesh A0, dt 4.7933 ns, 250 µs), use the same v3 processing (bursts at 100–400 kHz, band() on the full record, window ≤ 200 µs), and are judged on the same channels. The limits were fixed beforehand: envelope ≤ 1e-4 and phase ≤ 1e-5 periods. Synthesis grid: T_p = 501.1 µs, σ = ln(1e6)/T_p, f ≤ 800 kHz, 401 frequencies.

| Order | Field | Worst envelope | Worst phase (periods) | Verdict |
|---|---|---|---|---|
| 0 | healthy / defect | 2.95e-6 / 2.53e-6 | 3.3e-7 / 3.3e-7 | pass |
| 5 | healthy / defect | 2.68e-6 / 3.21e-6 | 2.8e-7 / 3.6e-7 | pass |
| 17 | healthy / defect | **4.77e-4 / 9.18e-4** | **8.1e-5 / 1.14e-4** | **FAIL** |

- 19 of the 70 judged n = 17 channels fail. They are mostly u_z at P1 at 100–300 kHz (worst: defect, 150 kHz, P1 u_z).
- All FD solves had relative residual ≤ 1.2e-12.
- The cached n = 17 solves were recomputed single-process at 17 sampled frequencies and matched bit-for-bit, so the parallel run did not corrupt them.

**Diagnosis (information only; the verdict stands).** File: `docs/research-results/dataset-step2/s1_failure_diag.json`; script: `examples/dataset_step2b_s1_diag.py`.

| Synthesis cut-off | n = 17 worst envelope (healthy / defect) | Worst phase | Error / n = 0 peak at that burst |
|---|---|---|---|
| 800 kHz (amendment) | 4.8e-4 / 9.2e-4 | 8.1e-5 / 1.1e-4 | 2.7e-6 / 1.6e-6 |
| 1200 kHz (602 frequencies) | 2.4e-5 / 3.1e-5 | 6.2e-6 / 6.4e-6 | 3.1e-7 / 2.2e-7 |

- The error comes from truncating the synthesis at 800 kHz. At high order the response grows steeply with frequency, so burst-spectrum leakage above 800 kHz matters relative to the small n = 17 signal.
- In absolute terms the error is tiny: about 2.7e-6 of the n = 0 field at the same burst frequency.
- At 1200 kHz all n = 17 numbers are within the S1 limits, but the phase margin is thin (6.4e-6 against 1e-5).
- Orders 0 and 5 were not re-run at 1200 kHz.

## 3. Solver finding: SuperLU fill blow-up with partial pivoting

During S1 at n = 17, workers had intermittent SuperLU allocation failures ("malloc fails", "gstrf was called with invalid arguments"). Above 800 kHz, worker commit reached 5–8.5 GB. A single-process measurement on the A0 mesh (complex ω, MMD ordering) found the cause:

| Case | Partial pivoting (SciPy default) | No pivoting (diag_pivot_thresh = 0) |
|---|---|---|
| n = 0, 100–1000 kHz | 4.6 M fill, 0.16 s | identical |
| n = 0, 1200 kHz | **34.1 M, 1.09 s** | 4.6 M, 0.16 s, residual 2.4e-14 |
| n = 17, 100–1000 kHz | 7.7 M, 0.26 s | identical |
| n = 17, 1200 kHz | **596.6 M, 545 s** | 7.7 M, 0.50 s, residual 2.9e-14 |

Change made in `traxis/axisym_fd.py` (new file on this branch, not used by any qualified path):
- The factorisation now uses no pivoting first and checks the residual at **every** frequency (before, only the first). If the residual exceeds 1e-10, it refactors with partial pivoting; if that also exceeds 1e-10, it raises.
- Workers are recycled every 8 tasks.
- Against the cached partially-pivoted n = 17 solves, the results agree to 1.9e-13 (max residual 1.0e-12).
- The step-2 unit tests (`tests.test_axisym_harmonic`, `tests.test_axisym_waves`, `tests.test_dataset_band_filter`) pass, 9/9.

## 4. Exact Lamb theory (ready, not yet used for a decision)

- **Roots:** Rayleigh–Lamb roots are started from non-dimensionalised SAFE values and polished by Newton on the analytic F_S/F_A. Against `docs/research-results/defect-spatial-accuracy/analytical-reference.csv` (S0/A0/SH0, 50–475 kHz) the worst relative error is **2.1e-13**.
- **Self-checks on the check (b) geometry** (3190 source points), limit 1e-8:
  - 100 kHz: 15 orders, reciprocity-integral radius independence 4.3e-14, cross-orthogonality 4.5e-9.
  - 300 kHz: 18 orders, 1.3e-14 and 1.9e-11.
  - Both pass.

## 5. Options (need your decision; nothing run)

1. **Amendment 2, synthesis cut-off 1200 kHz** (or 1600 kHz for phase margin, about 33% more solves). Re-run S1 in full (orders 0, 5, 17; healthy and defect) at the unchanged limits before using synthesis. Cost per order and field: 401 → 602 solves, about 1–2 min wall with 6 workers. The table method (real-frequency steady state at the bins) does not use synthesis, so this affects only the check (b) re-run and the incident-field comparisons.
2. Record the solver change above (no pivoting first, residual-guarded at every frequency, pivoted fallback) as part of amendment 2.
3. The rest of the order of work is unchanged: check (b) investigation, then C3′, pilot/projection, C1, C2, the 9 tables, and Diligent.

**Rough table projection (from S1 throughput, not a pilot; the protocol pilot still decides):**
- Measured S1 throughput: about 0.1–0.27 s wall per solve with 6–8 workers on 66k DOFs.
- A table shape needs 216 frequencies × 2 (healthy, defect) × about 20 orders ≈ 8,600 solves, so about 15–40 min per shape.
- For the 9 nominal shapes that is about 2.5–6 h, under the 8 h stop rule. Refined C2 meshes cost more per solve.

**Tolerance grid (±0.1 mm), proposal only.**
- For each nominal (D, d), compute two one-sided extra shapes, D + 0.2 mm and d + 0.1 mm, on every 4th table bin and only up to the nominal N.
- Report |ΔT|/0.2 mm and |ΔT|/0.1 mm as sensitivities, and the implied ±0.1 mm table spread.
- At one nominal, add a central difference (D − 0.2 mm) to check linearity.
- Cost: about 2 × ¼ of a shape per nominal, i.e. about 0.5 extra shape-equivalents each, or about 4.5 shape-equivalents for all 9. A full ±0.1 mm grid would be 8 extra full shapes per nominal.

## 6. Files

- New: `traxis/axisym_fd.py`, `traxis/lamb_exact.py`, `examples/dataset_step2b_accuracy.py`, `examples/dataset_step2_fdtables.py`, `examples/dataset_step2b_s1_diag.py`.
- Results: `docs/research-results/dataset-step2/s1_synthesis.json`, `s1_failure_diag.json`.
- Outputs (gitignored, backed up to E:): `outputs/dataset-step2/acc/A0/*`, `acc/s1diag/*`, and the logs `outputs/dataset-step2-s1.log` and `outputs/dataset-step2-s1diag.log`.
