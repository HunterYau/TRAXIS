# Dataset method step 2: 3D recess scattering tables — STOPPED EARLY

Status (2026-12-15): **stopped early because two fixed checks failed**, as the protocol requires ("Stop early only if a fixed check fails").
- Check (b), the 3D cross-check, failed.
- The record-decay requirement of the table runs (protocol §Tables, "Record") failed.

Not run: the 2c tables, C1–C8, the 9 shapes, the tolerance grid and the 2d Diligent comparison. No limit was changed after seeing a result.

Protocol: `docs/dataset-step2-protocol.md`, committed in c795e4b before any run. The decision to accept the 2D proof (v3 re-analysis skipped by the user's decision) is in `docs/dataset-2d-proof-v3-decision.md`.

## 2b check (a): healthy-plate dispersion — PASS

Orders n = 0, 1, 5, 20, against analytical-reference.csv, 50–300 kHz. Phase 3 limits are 0.05 T for arrival and 0.05 T for phase. Packet-matched arrival uses `arrival_row`; tallest-peak is reported alongside.

| quantity | worst | limit |
|---|---|---|
| arrival (packet-matched) | 0.0068 T | 0.05 T |
| phase delay | 0.0007 T | 0.05 T |
| group-velocity error, S0 / A0 / SH0 | 0.10% / 0.026% / 0.014% | (follows from the two above) |
| phase-velocity error | ≤ 0.005% | |
| Lamb-family leakage | ≤ 6e-13 | |

- Details: `docs/research-results/dataset-step2/check_a.json`, `check_a_runs.json`.
- dt 17.567 ns; about 22–30 s per run.

## 2b check (b): 3D Cartesian slab vs sum over orders — FAIL

Setup: round recess 30 mm × 1.5 mm in a 1.5 mm plate, radial disc source 40 mm away, bursts 100–400 kHz. Limits: v3 band, window ending at 200 µs, 50 µs before the 250 µs record end.

| | result | limit |
|---|---|---|
| judged scattered channels passing | **53 / 60** | all |
| worst envelope | **0.560%** (P4 u_z, 100 kHz) | 0.3% |
| worst phase | **0.00281 periods** (P4 u_x, 400 kHz) | 0.002 |
| N_x (orders) | 17 (orders 0…20 run; 18–20 each < 1e-4) | — |

The 7 failing channels:

| f (kHz) | receiver | component | envelope | phase (periods) |
|---|---|---|---|---|
| 100 | P2 | u_x | 0.442% | 0.00076 |
| 100 | P4 | u_z | 0.560% | 0.00107 |
| 250 | P1 | u_x | 0.331% | 0.00062 |
| 250 | P1 | u_z | 0.355% | 0.00085 |
| 400 | P1 | u_x | 0.461% | 0.00097 |
| 400 | P1 | u_z | 0.383% | 0.00092 |
| 400 | P4 | u_x | 0.493% | 0.00281 |

- All other channels are within 0.04–0.29% envelope.
- Information only: the **healthy (incident) fields of the two models also differ** by up to **1.14%** envelope (P3, 400 kHz) and 0.33% at P1. So the two discretisations do not agree to 0.3% even without a recess.
- The scattered-field mismatch is therefore at least partly a 3D-vs-axisymmetric mesh difference, not the order sum. This was not investigated further, because of the stop rule.

Files:
- `docs/research-results/dataset-step2/check_b.json` (all 180 rows: scattered, incident, total);
- `check_b_axi_runs.json`.

Run times:
- 3D healthy: 293 s; 3D defect: 278 s. Each was 15.7 M DOFs, 52 156 steps, FP32 plate, peak RSS 3.8 GB, device 3.4 GB.
- Axisymmetric: about 21 s per order (healthy + defect).

### Bugs fixed before the verdict (no limit changed)
1. **Wrong torsional term at n = 0.** The half-model source projection doubled the n = 0 torsional (u_θ) component. Mirror symmetry should cancel it exactly; the "×2 for the symmetric half" rule holds only for the cos family.
   - The first analysis, with the bug, gave errors of up to 1256%.
   - Fixed in `examples/dataset_step2_crosscheck.py`. The buggy order-0 record is kept as `outputs/dataset-step2/b_axi_n0_torsion_bug.npz`.
2. **Order-stop rule on raw impulse responses.** The rule used raw impulse responses, which breaks the band-limited-only rule, and it did not converge (it stopped at order 26 with 5e-4).
   - It now uses the protocol metric: bursts, v3 band on the full record, the comparison window, and judged channels only.
   - Orders 21–28 from the first attempt are on disk but are not in the sum.
3. **Zero-thickness element.** `segment_edges` produced a 7e-18 m element from two fit radii that were equal to rounding, which drove dt to 0. Breakpoints within 1e-10 m are now merged. Check (a) and check (b) meshes are unchanged (smallest elements 1.47 mm and 1.33 mm).

## 2c: record-decay requirement — FAIL

Protocol: "The response must have decayed: |u(T)| ≤ 1e-6 of its peak in every recorded channel" (500 µs record). Tested on the 20 × 1.5 mm shape, order 0, 6 sources. Full numbers are in `docs/research-results/dataset-step2/decay_failure.json`.

**Remaining amplitude in the record (relative to peak):**

| | band-limited | raw |
|---|---|---|
| healthy, at 500 µs | **0.015** | 0.029 |
| defect, at 500 µs | **0.005** | 0.019 |
| 1500 µs diagnostic run (healthy), at 1300–1400 µs | 4e-6 – 1.8e-4 | — |

- The 1500 µs tail decays only slowly.
- **Cause:** the tail sits at **488 kHz**, the A1/SH1 cut-off. A wave at cut-off has near-zero group velocity, so it stays near the source and never reaches the damping layer. The third-derivative-of-Gaussian source (τ = 0.6 µs) excites it. So the limit cannot be reached in any practical record length.

**Effect on the tables.** The DFT of the 500 µs record differs from the exact steady state of the same CD scheme. The steady state comes from a direct sparse solve with the CD-exact ω² and the same damping.

| quantity | value |
|---|---|
| DFT error, per source, at 50 / 200 / 400 kHz | 0.06% – 10% (one source drives only the near-cut-off SH1 and is wrong entirely) |
| DFT error at 200 kHz vs record length 250 / 500 / 1000 / 1500 µs | 1.4e-3 → 6.6e-4 → 4.5e-4 → 2.9e-4 (source F_r+) |
| wave-fit residuals, from the time-domain DFT | 0.01–0.9 |
| wave-fit residuals, from the exact solve | **~1e-7** |

**Unitarity ‖SᴴS − I‖, order 0, from the time-domain run:**
- 2e-4 – 5e-3 over 50–400 kHz;
- 0.03 at 20 kHz;
- 0.08 – 0.24 at 480–490 kHz.

**Frequency-domain checks done earlier** (the exact solve, the same mesh and the 0.54 m layer):
- ‖SᴴS − I‖ ≤ 2e-4 and reciprocity ≤ 1e-4 at 20/50/200/400/490/500 kHz;
- 0.083 only at 485 kHz, just below the cut-off.

## Not done (because of the stop)
- **2c:** C1 N rule, C2 convergence, C3–C8, all 9 tables, tolerance grid.
- **2d:** the Diligent check.
- **Prepared but not run:**
  - `examples/dataset_step2_tables.py` (table driver; `fdcheck` diagnostic);
  - `examples/dataset_step2_diligent.py`;
  - the Diligent FE scatter, already digitised: `diligent_fe_scatter.json`. It has 82 points, and the half-range scatter median is 0.22.
- **Protocol deviation that would have applied:** the alternative fit annulus for C4 is R + 25.5…40.5 mm, not 25…40 mm, so that it stays on the 1.5 mm node grid.

## Options (your decision)
1. **Tables from the steady state of the CD scheme, solved directly in the frequency domain.**
   - It uses the same Q5 matrices, CD-exact ω², CD damping term and 0.54 m layer, so it is the exact limit of an infinitely long CD record. It needs no decay limit.
   - Measured cost: 0.33 s per (frequency, order, healthy/defect) on the CPU, at about 69 k DOFs.
   - At 1 kHz steps that is about 3–4 h per shape single-threaded, about 30 h for all 9. Running processes in parallel on the 20 CPU cores (memory per process not yet measured) or using a coarser frequency grid would cut this.
   - It replaces "CD time stepping" in the method, so it needs your approval and a protocol amendment.
2. **Keep time stepping and change the decay limit**, e.g. to the measured DFT-truncation error (about 1e-3 at 500 µs, a few 1e-4 at 1000 µs). The tables would then carry errors of that size, near cut-offs much larger.
3. **Check (b):** either investigate the healthy-model mismatch (refine the 3D slab or the axisymmetric mesh and rerun; a 3D run took about 5 min at the current mesh), or accept the 0.56% / 0.0028-period result.

## Storage and backup
- `outputs/dataset-step2/`: 7.7 GB, mostly 29 axisymmetric order records of 258 MB each for check (b). It is gitignored.
- Backup: `E:\TRAXIS Project Outputs\dataset-scattering-tables\step2\`, with `SHA256SUMS.txt`.
