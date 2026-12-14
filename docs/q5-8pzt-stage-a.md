# 8-PZT full plate, Stage A: build + checks (no full-plate runs)

Branch `research/q5-spectral-qualification`.
- Code:
  - `traxis/q5_plate8.py` (builder);
  - `examples/q5_plate8_stage_a.py` (checks, GPU build, record length, projections);
  - `examples/q5_plate8_sm412_body.py` (check 3b);
  - `tests/test_q5_plate8.py` (small 150 mm copy, 6 tests).
- Results: `docs/research-results/q5-8pzt/*.json` (`summary.json` collects them all).
- Logs: `outputs/q5-8pzt/`.

Nothing in physics, material, bond, mesh resolution or the solver defaults was changed. Every check below passed.

## Model

| Item | Value |
|---|---|
| Plate | 500 × 500 × 3.175 mm aluminium, free edges; same plate material file as C-D/C-H |
| PZT centres (mm) | P1 (40,40), P2 (250,40), P3 (460,40), P4 (460,250), P5 (460,460), P6 (250,460), P7 (40,460), P8 (40,250) |
| PZT | **SM412-fitted v2** (user decision 2026-12-13; C-D/C-H used NCE51), 7 mm × 0.2 mm, Q5 × Q3 body, lumped body mass |
| Patch / bond | rim-aligned conforming C2 patch (P 5 mm, n_in 2, n_out 2, grade 1.5); 30 µm salol, η 0.02, damper at 175 kHz |
| Mesh | 2.5 mm Q5 grid, two layers split at z = 1.5 mm |
| Test recess (defect variant) | 30 mm × 1.5 mm at (180, 300) mm, bottom face. Recess patch P 17.5 mm, n_in 3, n_out 4. Built nominal; tolerance ±0.1 mm on depth and diameter recorded (provisional, `configs/randomizer.json`) |
| Metadata | every config stores `pzt_id_to_position_m` and `channel_order` P1..P8. The engine's receiver order (non-actuators, then the actuator) is in each result, and its volt columns must be reordered to P1..P8 |

Variants:
- `healthy`: symmetric mesh, no recess patch.
- `healthy-shared`: has the recess patch, all elements kept.
- `defect`: recess elements removed, on the same mesh.
- Frames: `full`, and `half-x250` (P2 transmitter).

## 1. Mesh symmetry: PASS

The healthy mesh maps onto itself under all 8 symmetries of the square about (250, 250) mm, within 1e-9 m. The full plate has 11,162,811 nodes and 81,024 elements.

What was checked for every operation, with results:
- Nodes: bijective; largest distance 7.9e-17 m.
- Elements: every element maps onto an element.
- Each PZT patch: 160 elements; nodes and elements match.
- Bodies: 4,964 nodes, bijective; 1,241 bonded host nodes each.
- Body operators: K, M, B and D are invariant under each local symmetry, to ≤ 7e-15 relative.
- All 8 bodies are bitwise identical.
- Bond: one parameter set for all 8 PZTs; bonded areas are equal.

PZT permutation per symmetry:

| Symmetry | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | Cycles |
|---|---|---|---|---|---|---|---|---|---|
| identity | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | – |
| rot 90 | P3 | P4 | P5 | P6 | P7 | P8 | P1 | P2 | (P1 P3 P5 P7)(P2 P4 P6 P8) |
| rot 180 | P5 | P6 | P7 | P8 | P1 | P2 | P3 | P4 | (P1 P5)(P2 P6)(P3 P7)(P4 P8) |
| rot 270 | P7 | P8 | P1 | P2 | P3 | P4 | P5 | P6 | (P1 P7 P5 P3)(P2 P8 P6 P4) |
| mirror x = 250 | P3 | P2 | P1 | P8 | P7 | P6 | P5 | P4 | (P1 P3)(P4 P8)(P5 P7) |
| mirror y = 250 | P7 | P6 | P5 | P4 | P3 | P2 | P1 | P8 | (P1 P7)(P2 P6)(P3 P5) |
| mirror y = x | P1 | P8 | P7 | P6 | P5 | P4 | P3 | P2 | (P2 P8)(P3 P7)(P4 P6) |
| mirror anti-diagonal | P5 | P4 | P3 | P2 | P1 | P8 | P7 | P6 | (P1 P5)(P2 P4)(P6 P8) |

## 2. Mesh match (shared-mesh defect variant): PASS

**Defect vs healthy-shared** (the C-D/C-H D1 checks):
- Points, elements and flags are identical.
- 364 recess elements, all inside the cylinder. The removed volume equals πR²·depth to 2e-14 relative.
- Constraints differ only on the 44,805 inert nodes (134,415 DOFs).
- These hashes are equal: material, both sources, damping, PZT bodies, mesh nodes, all elements, recess elements and bond.
- The configs differ only in `variant` and `defect`.

**Shared mesh vs the symmetric healthy mesh**, outside the recess-patch square [162.5, 197.5] × [282.5, 317.5] mm:
- Nodes: all 11,110,440 match. The 11,107,360 strictly outside are bitwise identical. The 3,080 nodes on the square's edge differ by ≤ 6.2e-17 m (recess-patch arithmetic vs grid arithmetic).
- Elements: all 80,632 are identical.

| Mesh | Nodes | Elements | Plate DOFs | Body DOFs | Total DOFs |
|---|---|---|---|---|---|
| healthy (symmetric), full | 11,162,811 | 81,024 | 33,488,433 | 119,136 (8 × 14,892) | **33,607,569** |
| healthy-shared / defect, full | 11,270,611 | 81,808 (defect keeps 81,444) | 33,811,833 | 119,136 | 33,930,969 (defect: 134,415 fixed) |
| healthy, P2 half model | 5,587,351 | 40,512 | 16,762,053 | 59,732 | **16,821,785** (11,891 fixed on the mirror) |

## 3. Symmetry reduction: P2 half model works; P1 needs the full plate

The minimum set of transmitters is P1 (corner) and P2 (mid-edge). Every other transmitter is an image of one of them (permutation table above).

**Mirror x = 250 (for P2): works with the current mesh.**
- No element crosses x = 250, so it is an element-face plane.
- The half mesh is exactly the x ≤ 250 mm part of the full mesh: 5,587,351 nodes, bijective to 5.7e-17 m; 40,512 elements identical.
- Model frame: (x', y') = (y, 250 mm − x). The existing u_y' = 0 machinery applies (u_x = 0 on the mirror).
- P2 and P6 become half bodies (7,528 DOFs each); P1, P7 and P8 stay full.
- The half model carries only the symmetric part of the response. For the P2 transmitter that is the whole response, because the geometry and the load are symmetric.

**Diagonal mirror (for P1): does not work.**
- The mesh does map onto itself under y = x (symmetry check passed), but y = x is not an element-face plane.
- 400 elements cross it, 8 of them inside the P1 patch. The Cartesian background cells and the PZT core cells are cut.
- A diagonal half model would need a different mesh and a diagonally cut body, so P1 needs the full plate.

## 4. GPU build (no time step), memory and time

Setup: adopted defaults (lumped body mass, deterministic CG, constant geometry, FP32 plate on the 3060 Ti (CC 8.6), condensed potential, CUDA graphs 48, ME4 at 2·dt0). Run buffers were allocated as in `Engine.run` for 600 µs (65,050 ME4 steps); no step was taken.

| | Full plate, P1 transmitter | Half model, P2 transmitter |
|---|---|---|
| DOFs | 33,607,569 | 16,821,785 |
| Coupled CD stable step | 6.9254 ns | 6.9258 ns |
| Device memory, model + buffers | **5.03 GB** (peak 6.13 GB incl. 1.10 GB display) | 2.50 GB (peak 3.60 GB) |
| Device memory split | plate 1.15, state 1.61, body group 1.14, dense inverse 0.39 GB | plate 0.57, state 0.81, body group 0.57, dense inverse 0.17 GB |
| Peak RAM (process peak working set) | **9.24 GB** | 4.76 GB |
| Build time | 111 s (CPU 28 s, GPU 29 s, stable steps 53 s) | 55 s |

**RAM and paging.** The full-plate build started with 9.03 GB available (guard 7.5 GB, psutil). During the build:
- available RAM fell to 0.50 GB;
- the page file stayed at ≤ 18 MB;
- the 60 s mean of hard page-ins was ≤ 11 pages/s.

There was no memory error and no heavy paging, so no lower-memory build was needed. But the build's peak (9.24 GB) is above the 7.5 GB guard: it fitted only because about 9 GB was available.

**Check 3a: ME4 stability with SM412: PASS** (rule fixed before the build):
- ME4 limit = √3 × coupled CD stable step = 11.995 ns.
- Pass condition: ME4 dt = 2 × 4.6119 ns = 9.2237 ns ≤ 0.9 × limit = 10.80 ns.
- 9.2237 ns = 0.769 × the limit (half model: same).
- The solver's own guard (0.95·√3·CD = 11.40 ns) also passes.
- With the Q5 × Q3 body and lumped mass, the SM412 PZT does not set the step: 6.93 ns is the plate patch's own limit, as in Step 2.

**Run-time projection** at dt0 = 4.6119 ns (allowed by 3a). The model was fixed before the build and calibrated to the measured 6.678 ms per dt0 on the 2-PZT full plate (16.78M DOFs):
- ms/dt0 = 6.678 × (18.36 / 5.603) × [0.442 × N / 33.86M + 0.558 × body factor].
- Body factor: 1 for the full plate, 0.5 for the half model.
- Lower bound: pure DOF scaling.

| L (µs) | dt0 steps | Full plate (P1 or P2), min | Lower bound, min | P2 half model, min | Lower bound, min |
|---|---|---|---|---|---|
| 350 | 75,892 | 27.6 | 16.9 | 13.8 | 8.5 |
| 400 | 86,733 | 31.5 | 19.3 | 15.8 | 9.7 |
| **450** | 97,575 | **35.5** | 21.8 | **17.7** | 10.9 |
| 500 | 108,417 | 39.4 | 24.2 | 19.7 | 12.1 |
| 600 | 130,100 | 47.3 | 29.0 | 23.7 | 14.5 |

Per-step cost is 21.8 ms per dt0 for the full plate and 10.9 ms for the half model. Stage B (P1 full, P2 full, P2 half at 450 µs) is projected at about 89 min of compute in total (lower bound 54 min).

## 5. Check 3b: PZT body resolution with SM412: PASS

This repeats the Step 2 qualification (`examples/q5_step2_thickness.py`) with SM412-fitted v2:
- Slab and reference: the same C2 quarter slab, against a refined Q5 × Q5 body reference.
- Limit (same as Step 2): judged envelope < 1%, worst over 100–300 kHz outside the 270–285 kHz dip, pointwise, before the first frame reflection.

| | Q5 × Q5 reference | Q5 × Q3 (adopted) |
|---|---|---|
| Body DOFs (actuator quarter / receiver half) | 5,706 / 7,662 | 3,804 / 5,108 |
| Coupled stable step (SM412) | 3.126 ns | 6.116 ns |

| Metric (Q5 × Q3 vs Q5 × Q5) | SM412-fitted v2 | NCE51 (Step 2) |
|---|---|---|
| **Judged envelope, pre-reflection** | **0.56%** (receiver voltage, 300 kHz) | 0.31% |
| Judged phase | 0.04% | 0.03% |
| Judged peak-relative | 0.25% | 0.15% |
| Dip 270–285 kHz (envelope, full) | 0.60% | 0.36% |
| 50 kHz (frame-affected) | 0.34% | 0.19% |

**Time-step difference from Step 2.** Step 2 used 3.2517 ns, which is above the SM412 Q5 × Q5 reference's own stable step (3.126 ns). It would have been unstable. Step 2's setup rule was therefore applied: dt = 0.95 × the smallest coupled stable step = **2.969 ns**, with 30,309 steps over the same 90 µs, for both runs.

## 6. Record length: 350 µs is too short; the rule picks L = 400 µs; Stage B runs at 450 µs

Definitions and the rule were fixed in the `examples/q5_plate8_stage_a.py` docstring before any result:
- Group velocities: from `analytical-reference.csv`. The 270 and 285 kHz values come from its generator `traxis.dispersion.mode_velocity`, which reproduces the CSV exactly.
- Burst: 5-cycle Hann. A packet counts only when fully arrived.
- Direct arrival: t = (d + 2R_pzt) / c_g + 5/f.
- Single scattered:
  - Positions: 30 mm recess centres on a 2.5 mm grid, ≥ 20 mm clearance from the edges and from every PZT (27,037 positions).
  - Samples: 28 pairs × 8 frequencies × positions (6,056,288 samples).
  - A sample fits only if all four S0/A0 combinations fit.

**Direct, worst over pairs (µs):**

| f (kHz) | 50 | 100 | 150 | 200 | 250 | 270 | 285 | 300 |
|---|---|---|---|---|---|---|---|---|
| S0 | 212.4 | 162.8 | 146.8 | 139.4 | 135.8 | 135.0 | 134.6 | 134.4 |
| A0 | **384.0** | 279.3 | 243.1 | 225.6 | 215.9 | 213.2 | 211.6 | 210.1 |
| SH0 (reported only) | 294.0 | 244.0 | 227.4 | 219.0 | 214.0 | 212.5 | 211.6 | 210.7 |
| A0, slowest c_g in the −6 dB band | 407.9 | 293.5 | 252.7 | 232.3 | 220.5 | 217.2 | 215.1 | 213.2 |

**Single scattered, max over pairs (µs):**

| f (kHz) | 50 | 100 | 150 | 200 | 250 | 270 | 285 | 300 |
|---|---|---|---|---|---|---|---|---|
| Worst | 603.2 | 456.3 | 405.0 | 380.5 | 367.1 | 363.6 | 361.4 | 359.5 |
| p90 | 535.7 | 401.9 | 355.2 | 332.8 | 320.6 | 317.3 | 315.3 | 313.5 |
| p50 | 411.6 | 301.6 | 263.5 | 245.1 | 234.9 | 232.2 | 230.4 | 228.9 |

**Fraction of packets that fit (projected run times from §4):**

| L (µs) | Direct S0 + A0 | Scattered (all four S0/A0 combos) | Band-slowest sensitivity, direct | Full plate, min | Half model, min |
|---|---|---|---|---|---|
| 350 | 0.991 (misses P1–P5 and P3–P7 A0 at 50 kHz, 384.0 µs) | **0.892** | 0.991 | 27.6 | 13.8 |
| **400** | 1.000 | 0.945 | 0.991 (A0 50 kHz band edge, 407.9 µs) | 31.5 | 15.8 |
| 450 | 1.000 | 0.975 | 1.000 | 35.5 | 17.7 |
| 500 | 1.000 | 0.990 | 1.000 | 39.4 | 19.7 |
| 600 | 1.000 | 1.000 | 1.000 | 47.3 | 23.7 |

What decides L:
- 350 µs fails both parts of the rule: two direct A0 packets miss, and only 89.2% of scattered samples fit.
- The rule picks L = 400 µs: all direct S0 + A0 packets fit, and 94.5% of scattered samples fit.
- What still misses at 400 µs is A0–A0 scattering at low frequency. At 50 kHz only 59.6% of A0–A0 samples fit; at 100 kHz 96.7% do; from 150 kHz up, all fit.
- **Stage B plan (user, 2026-12-13):** record 450 µs and evaluate cuts at 350, 400 and 450 µs from the same runs. The bitwise cut test (Step 5 first) is extended to all three cuts. 400 µs stays the recommendation.

## RAM rules used

- CPU check jobs: start only if free RAM ≥ estimated peak + 1.5 GB.
  - Estimates were extrapolated from 150 and 250 mm copies: symmetry 2.83, match 4.54, half 2.52 GB.
  - Measured peaks: 3.57, 5.03 and 2.84 GB.
  - The estimates were 10–25% low; about 8 GB was free, so the margin held.
- GPU builds (user, 2026-12-14): psutil available ≥ 6.5 GB (half model) and ≥ 7.5 GB (full plate).
  - Pre-checks: page file on (system-managed, 10 GB on C:), C: 35.3 GB free.
- Paging watchdog (`outputs/q5-8pzt/paging_watch.ps1`):
  - Logs every 5 s to `paging.csv`.
  - Rule: stop the full-plate build if the 60 s mean of hard page-ins is > 1000 pages/s continuously for 10 min.
  - It never triggered.
  - Its per-process column logged the venv launcher instead of the worker in these runs. It is fixed now and tested on a dummy process: it logs the largest matching process and stops the whole tree.

## Differences from the original plan

1. **PZT material:** SM412-fitted v2, not the NCE51 used in C-D/C-H. Your prompt said "same as C-D/C-H"; you corrected this on 2026-12-13.
2. **`traxis/layout_slab.host_system`:** new keyword `symmetry_y0` (default True, so behaviour is unchanged). Full-plate meshes use False.
3. **Check 3b time step:** 2.969 ns by Step 2's own rule instead of Step 2's 3.2517 ns (see §5).
4. **Check 3a definition:** ME4 limit = √3 × CD limit, no margin; pass condition 0.9 × that limit. This is stricter than the solver's built-in 0.95 guard.
5. **Bug found in the first GPU-build attempt:** the run-buffer allocation in `stage_gpu` used `eng.g.it_c` before `set_damping_dt`. The half model stopped with an AttributeError, and I stopped the full-plate build before it reached the same line; neither produced a result.
   - Fixed to mirror `Engine.run`.
   - Added a small-plate test of `stage_gpu` for both frames.
   - Both builds were then rerun.
6. **Run-time projections:** these are projections (calibrated model), not measurements. Stage B will measure them.
