# Q5 full-plate setup: time labels (A), PZT update (B), run setup (C), pre-run checks (D)

**Status: STOPPED at D.** One D2 check failed (`source_hash`, coarse vs fine). Per the instruction "If any check
fails, stop and report. Do not run," no E test or full run has been started.

## Goal

- **A:** label record slot k as t = (k+1)·dt in the full-plate pipeline, add a test, and confirm that no Step 0–5
  verdict changes.
- **B:** add the STEMINC SMD07T02R412WL spec and a published PZT-5A set; datasheet-check NCE51, SM412-fitted v2 and
  PZT-5A; recommend a training profile and ranges.
- **C:** set up the 4 half-model convergence runs (coarse/fine × defect/healthy, NCE51, nominal 30 µm bond, common dt).
- **D:** prove that the 4 models match before any run.

## What was built

| File | Purpose |
|---|---|
| `traxis/record_time.py` | `record_times(n, dt) = (k+1)·dt`; `with_rest_state`; `burst_response` (5 µs end taper + exact Hann-burst convolution, (k+1)·dt labels) |
| `tests/test_record_time.py` | 3 tests: helpers; slot k == state u^(k+1) bitwise (CD replayed by hand on a small layout slab); burst envelope peak at (k0+1)·dt + 2.5/fc |
| `examples/q5_time_label_check.py` | Re-runs the unchanged Step 1–5 analyses on copies of the saved outputs: `base` (as saved) and `shift` (rest state u^0 = 0 prepended, last sample dropped, i.e. every slot relabelled to (k+1)·dt); compares all JSON leaves |
| `configs/pzt/steminc-smd07t02r412wl.json` | Device spec (user-supplied manufacturer spec, 2026-12-10). Notes: kp is a minimum (≥ 0.55), not 0.63; "R" may mean a wrap-around electrode (to be confirmed on the part, not modelled) |
| `configs/pzt/pzt5a-berlincourt1964.json` | Published PZT-5A strain-charge set (full sE, d31/d33/d15, εT, ρ). Source: Berlincourt, Curran & Jaffe 1964, *Physical Acoustics* Vol. I-A ch. 3; cross-checked in Sensors 2011 11:7285 Table 5 and arXiv:1912.13210 Table 2. ε33T = 1700 ε0 is marked not independently verified (the primary-table page was behind a bot check) |
| `configs/materials/pzt-selection.json` | Profiles `pzt5a` and `steminc-smd07t02r412wl` added; **default unchanged (nce51)** |
| `examples/q5_pzt_candidates.py` | Datasheet check and coupled stable step for the three profiles |
| `examples/q5_fullplate_runs.py` | Full-plate driver: `plan` (coupled limits, common dt), `verify` (D1–D3), `test NAME` (1000 steps), `run` (queue), `analyze` (G + D4, bursts only). Progress log in JSON lines every 1000 steps |

No protected solver file was changed. No research module was changed.

## Configuration (C)

- **Plate and model:** aluminium plate 500 × 500 × 3.175 mm, all edges free. Half model 500 × 250 mm with u_y = 0 on
  y = 0. No absorbing frame (η = 0).
- **PZT A:** x = 150 mm; drive, 1 V unit impulse at step 0.
- **PZT B:** x = 350 mm; open circuit, receiver. Both disks are R 3.5 mm × 0.2 mm on the top face.
- **Material and bond:** NCE51; nominal 30 µm salol bond (`load_bond`, loss 0.02, centred dashpot at 175 kHz).
- **Recess:** R 15 mm, depth 1.5 mm, bottom face, centre x = 250 mm. Flat layer interface at z = 1.5 mm.
- **Meshes (as Step 5):**

  | Mesh | h | PZT patch (P / n_in / n_out / grade) | Recess patch (P / n_in / n_out) |
  |---|---|---|---|
  | coarse | 2.5 mm | 5 mm / 2 / 2 / 1.5 | 17.5 mm / 3 / 4 |
  | fine | 2.0 mm | 6 mm / 2 / 3 / 1.5 | 18 mm / 4 / 5 |

- **Solver:** deterministic host kernel; GPU body CG with 50 / 64 iterations; residual check every 1000 steps;
  FP64; no speed changes.
- **Common time step:** dt = 4.611860 ns (fine limit = 0.9 × coupled stable step 5.1243 ns), 75,892 steps,
  record 350.003 µs, every step saved. Each run re-checks its own limit with policy `raise`.
- **Probes:** mesh nodes on both grids, at top and bottom:
  - pre x = 200 mm;
  - post x = 300 mm;
  - side (250, 20) mm;
  - far (250, 120) mm;
  - beyond x = 420 mm.

  Receiver voltages are also recorded.
- **Outputs:** probe displacements and electrode voltages only; no field snapshots.

| Run | DOFs | Host DOFs | Elements | Min edge | Host dt | Coupled stable | 0.9 limit | Build + check (s) |
|---|---|---|---|---|---|---|---|---|
| C-D | 16,781,564 | 16,766,508 | 40,338 | 0.600 mm | 6.9306 ns | 6.8160 ns | 6.1344 ns | 36 |
| C-H | 16,781,564 | 16,766,508 | 40,520 | 0.600 mm | 6.9306 ns | 6.8160 ns | 6.1344 ns | 35 |
| F-D | 26,238,729 | 26,212,593 | 63,082 | 0.525 mm | 5.1325 ns | 5.1243 ns | 4.6119 ns | 56 |
| F-H | 26,238,729 | 26,212,593 | 63,388 | 0.525 mm | 5.1325 ns | 5.1243 ns | 4.6119 ns | 56 |

## Every run

| Run | Size | dt | Wall | Peak RAM | Peak VRAM |
|---|---|---|---|---|---|
| A: `test_record_time` (3 tests) | small slab | 0.45 × host dt | 18 s | small | small |
| A: 13 analysis jobs × base/shift (CPU) | saved records | as saved | ~1–3 min each | **first pass: 2 jobs `MemoryError`** (two variants ran concurrently); sequential rerun OK | none |
| B: datasheet NCE51 (n_in 2 / 3) | 14,892 / 19,692 | eigen | 56 / 72 s | 1.74 / 2.45 GB | none |
| B: datasheet SM412-fitted v2 | 14,892 / 19,692 | eigen | 45 / 66 s | 1.73 / 2.46 GB | none |
| B: datasheet PZT-5A | 14,892 / 19,692 | eigen | 45 / 66 s | 1.73 / 2.46 GB | none |
| B: coupled step (C2 slab, 30 µm bond), × 3 | small | power iteration | < 1 min | < 2 GB | < 1 GB |
| C: CPU dry build C-D | 16.8M DOFs | none | 10 s | 1.33 GB | none |
| C: `plan` (GPU build + 600 power iterations, × 4) | 16.8M / 26.2M | none | 3.1 min total | free RAM stayed ≥ 6.3 GB | **not measured** (the fine model built and ran on the 8 GB card) |
| D: `verify` (all 4 models built on CPU) | as above | none | 51 s | 2.75 GB | none |

No time-stepping run of the full plate has been made.

## Results

### A. Time labels: PASS (no verdict changes)

The pipeline's record slots hold u^(k+1). `test_slot_k_is_state_k_plus_1` proves this bitwise on a layout slab.
The full-plate driver labels them with `record_times` and analyses only `burst_response` bursts with (k+1)·dt labels.

The check re-ran the unchanged analyses for 13 result files from Steps 1, 1b, 4 and 5:
- **Reproduction** (committed JSON vs `base` rerun): 0 booleans flipped and 0 numbers changed in all 13 files.
- **Relabel** (`base` vs `shift`):

  | Result file | Booleans | Flipped |
  |---|---|---|
  | Step 1 recess-patch | 2064 | 0 |
  | Step 1 recess-large | 1540 | 0 |
  | Step 1 flat-plain | 0 | 0 |
  | Step 1b symmetry_rounding | 13 | 0 |
  | Step 1b burst10 / halfdt_precursor | 0 / 0 | 0 |
  | Step 1b support_causality | 312 | 0 |
  | Step 1b tail_causality | 312 | **6** (see below) |
  | Step 4 bond_loading_damping | 32 | 0 |
  | Step 4 ring_check | 105 | 0 |
  | Step 5 layout | 882 | 0 |
  | Step 5 coverage_patch_voids | 8 | 0 |
  | Step 5 sm412_vs_nce51 | 0 | 0 |

**The 6 tail_causality flips:**
- All 6 are the informational ordering flag `finer_smaller` ("is the fine-mesh leak smaller than the coarse one").
- They occur where both leaks are at roundoff, 2e-16 to 7.5e-15, plus one at 4.8e-13.
- Every `below_limit` verdict is unchanged.
- This sub-check was already FAIL-informational in Step 1b ("the rest at roundoff"). **No verdict changes.**

**Largest metric changes, Step 5 coarse vs fine:**

| Quantity | Before (slot k at k·dt) | After ((k+1)·dt) | Threshold |
|---|---|---|---|
| Defect envelope | 0.14246% | 0.14246% | 2% |
| Defect phase | 2.666e-4 periods | 2.666e-4 periods | 0.02 periods |
| Defect E1 arrival | 6.42e-4 periods | 4.58e-4 periods | 0.05 periods |
| D−H arrival | 1.53e-3 periods | 1.06e-3 periods | 0.05 periods |

- Healthy: unchanged at the 1e-7 level.
- The arrival metric improves because both meshes now use the same physical time axis. Step 5 used different dt
  per mesh, so the one-step offset differed between them.

**Not re-evaluated:**
- Step 0 has no time axis.
- Step 2's plane-strain records already store u^0 at slot 0.
- Step 3 is a bitwise regression using the same convention.
- Step 1b's domain-of-dependence check tests exact zeros on discrete states; re-evaluating it would need new runs.

Two problems were found and fixed in the check tool: the `shift` padding first lengthened the records, and the
concurrent `MemoryError` above.

### B. PZT datasheet check (free disk 7 mm × 0.2 mm; spec: C 3000 pF ± 15%, radial f_r 300 ± 10 kHz, kp ≥ 0.55)

| Profile | k31 | kp | k33 | k15 | C free | Radial f_r | f_a | k_eff | Coupled stable dt (C2, 30 µm) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| NCE51 | 0.389 | 0.665 | 0.740 | 0.73 | 3.237 nF ✓ | 269.9 kHz ✗ | 333.2 kHz | 0.586 | 6.816 ns | **FAIL** (f_r) |
| SM412-fitted v2 | 0.395 | 0.675 | 0.750 | 0.73 | 3.152 nF ✓ | 296.9 kHz ✓ | 369.6 kHz | 0.595 | 5.513 ns | **PASS** |
| PZT-5A (Berlincourt) | 0.344 | 0.604 | 0.703 | 0.685 | 2.896 nF ✓ | 283.0 kHz ✗ | 334.2 kHz | 0.532 | 6.932 ns | **FAIL** (f_r) |

- f_r was identical at n_in 2 and 3 to < 1e-6.
- The resonant impedance (≤ 10 Ω) is **not checked**: it needs a mechanical Q / loss model, which none of the
  profiles has.
- Rerunning the SM412-fitted v2 datasheet changed its JSON only at eigensolver tolerance (f_r 296.94785 →
  296.94795 kHz, k_eff ±5e-7). No booleans flipped.

**B4 recommendation (training data only; the convergence runs stay on NCE51).** Use SM412-fitted v2 as the base,
the only profile that passes all three spec items, and draw each sample independently:
- **In-plane compliance scale** on s11, s12 and s66 together (keeps ν): uniform 0.918–1.049. This maps f_r onto
  290–310 kHz, because f_r ∝ s^-1/2.
- **ε33T scale:** uniform 0.809–1.095. This maps the free capacitance onto 2550–3450 pF, because C_free = ε33T·A/t.
- **kp:** uniform 0.55–0.70. Set d31 = −kp·√((s11+s12)·ε33T/2) from the sampled s and ε. Scale d33 and d15 by the
  same factor as d31 (their ratios are not constrained by the spec).
- **Unmodelled:** the possible wrap-around electrode, the wire leads, and losses/impedance. Confirm the electrode on
  the physical part.
- **Stable step:** the stiffest draw (compliance scale 0.918) lowers the stable step by about 4%. The per-sample
  `coupled_step` check (policy `raise`) already covers this.

These ranges come from the spec tolerances; please confirm them before training data is generated.

### D. Pre-run checks: **FAIL (one item) → stopped**

**D1, defect vs healthy: PASS for both meshes.**
- Node coordinates and numbering, the full element list and the recess flags are identical.
- The defect drops exactly the recess elements:

  | Mesh | Dropped (recess) elements | Of total |
  |---|---|---|
  | coarse | 182 | 40,520 |
  | fine | 306 | 63,388 |

- The dropped set equals an independent centroid test, and every GLL node of those elements lies inside the
  cylinder. The removed volume equals πR²/2·depth to 5e-15.
- Constraint differences lie only on nodes left unused by the dropped elements: 22,650 coarse and 38,125 fine.
- PZT bodies are bitwise identical: K, M, B, D, C, g, gmap, tied, capacitance and electrical condition.
- Bond, materials, source, probes, damping, dt, steps, record length and sampling are identical (hashes equal).

**D2, coarse vs fine (side-by-side):**

| Item | Coarse | Fine | Status |
|---|---|---|---|
| Plate x / y-half / thickness | 0–0.5 / 0–0.25 / 0–3.175 mm | same | same |
| Interface z | 1.5 mm | 1.5 mm | same |
| Recess centre / R / depth | (250, 0) / 15 / 1.5 mm | same | same |
| Recess removed volume | 5.3014376e-7 m³ | 5.3014376e-7 m³ | same |
| Recess max node radius / z | 15.000 / 1.500 mm | same | same |
| PZT centres / R / t | (150, 0), (350, 0) / 3.5 / 0.2 mm | same | same |
| PZT capacitance (clamped body) | 700.66759 pF | 700.66759 pF (Δ 1e-14) | same |
| Bond | 30 µm salol json, loss 0.02, damper 175 kHz | same | same |
| Plate / PZT material (hash) | aluminium json / NCE51 (5171dbc8…) | same | same |
| Source | actuator A, unit 1 V impulse at step 0 | same | same |
| **Source hash** | d1d9b2af… | 73c45921… | **DIFFERENT** |
| Receivers | B, A | same | same |
| dt / steps / record | 4.61186005 ns / 75,892 / 350.0033 µs | same | same |
| Sampling | every step | same | same |
| Probe coordinates (10) | exact | exact (≤ 1e-12 m) | same |
| h | 2.5 mm | 2.0 mm | allowed (mesh) |
| PZT patch | P 5, 2/2, 1.5 | P 6, 2/3, 1.5 | allowed (mesh; P must be an even number of cells) |
| Recess patch | P 17.5, 3/4 | P 18, 4/5 | allowed (mesh) |

**Cause of the failure (read-only diagnosis, nothing changed).** The `source` hash I defined includes PZT A's
discretized electrode vector `g`:
- coarse body: 9,410 entries (7,528 free DOFs);
- fine body: 16,335 entries (13,068 free DOFs).

The PZT body follows the plate's patch rings, so `g` is a mesh quantity, like the mesh and PZT-body hashes. Those
are compared only within a mesh (D1). The physical source is identical on both meshes:
- actuator index, 1 V unit impulse at step 0;
- electrode condition;
- PZT position, radius and thickness;
- static capacitance, equal to 1e-14.

The mismatch is a defect in my check, which mixed a discretization quantity into a cross-mesh item. It is not a
setup difference. I have not changed the check or re-run it, because the rule says to stop on any failure.

**D3:** hashes of mesh nodes, elements, kept elements, recess elements, constraints, PZT bodies, bond, material,
source, probes, damping, time and config for all 4 runs are in `docs/research-results/q5-fullplate/D_report.json`.

**D4:** this runs after the runs; it is already implemented in `analyze`:
- burst |defect − healthy| < 1e-6 of the healthy peak at the pre-recess probe (x = 200 mm, top and bottom);
- every non-zero component and every burst frequency;
- for t < ((235 − 153.5) + (235 − 200)) mm / c_L.

## Tests

`tests/test_record_time.py`: 3/3 pass (18 s).

## Problems

1. The D2 `source_hash` item was designed wrongly (it mixes a discretization quantity into a cross-mesh check). This
   is the failure above.
2. The first time-label pass had two `MemoryError` jobs (concurrent variants) and a `shift` padding length bug. Both
   were fixed and rerun.
3. ε33T of the PZT-5A set is not independently verified against the primary table.
4. Resonant impedance cannot be checked without a loss model.
5. Peak VRAM during `plan` was not measured. It will be measured in the E 1000-step tests.

## Assumptions

- Bond loss 0.02 and the 175 kHz damper reference are as in Step 5 (ASSUMED).
- Probe set as listed; the plate edges are free.
- The recommended training ranges are uniform and independent.
- In SMD07T02R412WL, "WL" means wire leads.

## Commit

See the commit in which this file was added (hash recorded in the following commit).

## Recommendation

Approve this one change to D: split the source hash into
- `source_physical`: actuator, electrical conditions, signal, PZT A position, radius and thickness; compared across
  all 4 runs;
- `source_discrete`: the electrode vector `g`; compared defect vs healthy only, like the mesh and PZT-body hashes.

Then re-run D1–D3 and continue with E: 1000-step tests of C-D and F-D with peak GPU memory including display, then
the runs if coarse ≤ 6.5 GB and fine ≤ 7.2 GB, and F (progress console). Also confirm the B4 training ranges.
