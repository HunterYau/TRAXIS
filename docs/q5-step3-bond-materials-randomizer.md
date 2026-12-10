# Q5 Step 3: bond, materials, randomizer, regression

## 1. Goal
- (a) Add a salol bond model: a zero-thickness spring bond for the conforming Q5×Q3 PZT. Perfect bond stays the default.
- (b) Make the PZT and aluminum materials selectable from config files. The current values stay the defaults.
- (c) Add a seeded randomizer for PZT position, radius and coupling, for the bond parameters, and for the recess
  tolerances.
- Extras requested with Step 3:
  - the recess floor must follow the sampled depth (`interface_z = depth`), with a unit test;
  - C2 patch quality at the extreme PZT offset and radius combinations;
  - (d) a perfect-bond regression against the current C2 results.

## 2. What was built or changed
**New config files**
- `configs/pzt/salol-bond.json`: your content exactly. A unit test checks every key and that G = 2e-7, K = 5e-8 and
  M = 2e-9 are consistent.
- `configs/materials/aluminum-plate.json`: E 68.9 GPa, ν 0.33, ρ 2700. These equal `traxis.config.Material()`.
- `configs/materials/pzt-selection.json`:
  - default `nce51` → `configs/pzt/nce51-noliac-ver1404.json`;
  - `sm412` → the STEMINC file.
- `configs/randomizer.json`: the ranges listed under (c).

**New modules**
- `traxis/material_config.py`
  - `plate_material(path=None)` and `pzt_material(name_or_path=None)` each return `(material, log)`.
  - `scale_coupling(material, factor)` scales d.
  - Profiles that are not 3D strain-charge (sm412 is planar-only) raise ValueError.
- `traxis/conforming_bond.py`
  - `load_bond(path=None, *, thickness_m, loss_factor, coverage, void_kind='edge', void_seed=0, damper=False,
    reference_frequency_hz=None)`: picks override > measured (if not null) > nominal, and logs which source each value
    came from.
  - `face_areas(bm)`: GLL area weights of the PZT bottom-face nodes.
  - `coverage_factors(..., kind='edge'|'patch'|'nodes', seed)`: per-node 0/1 bonded mask and the coverage it achieves.
- `traxis/randomizer.py`
  - `Randomizer(seed).sample(i)` uses `default_rng([seed, i])`.
  - Helpers: `pzt_patch`, `pzt_geometry`, `bond` and `recess`. `recess` returns `interface_z = sampled depth`.
  - `adaptive_n_out(patch, min_first_ring_m=0.45 mm)` sets the patch's outer ring count (see section 7).

**Modified research modules (new options are off by default; backups in `outputs/*.before.py`)**
- `traxis/sparse_pzt.py`: `build_body(..., bond=None)`.
  - `None` keeps the existing perfect tie, so the operators are bitwise identical (section 5).
  - With a bond, body face DOFs are free and connected to their host nodes by springs:
    - shear k = c·a·G/t, normal k = c·a·M/t, where c is the coverage factor and a the node area;
    - adhesive mass ρ·t·a, half lumped on the body node and half on the host node.
  - Optional dashpot `C = (η/2πf_ref)·K_bond`, integrated in centred form: (M + dt/2·C)ü = f − Ku − C(u − u⁻)/dt.
    This adds a third CG-solved mass operator `A_c` with its own CUDA graph, built only when a damper exists.
- `traxis/rim_patch.py`: `disk_offset=(dx, dy)` on a patch.
  - The rim circle and inner core move with the PZT; the patch square stays on the grid.
  - `conforming_disk` rejects an offset that breaks the model's symmetry: any offset for a quarter actuator, or a
    y offset for a half model.

**Scripts and tests**
- `examples/q5_step3_patch_extremes.py`
- `examples/q5_step3_regression.py`
- `tests/test_step3_bond_materials.py` (11 tests)

## 3. Exact configuration
**Bond defaults**
- Defaults come from the salol json nominal values: t = 30 µm, η = 0.02, coverage 1.0, damper off. All measured
  fields are null, and the log says so.
- Moduli: G = 1.228873 GPa, M = 8.909331 GPa, ρ = 1230 kg/m³, taken directly from the json `shear_modulus_pa` and
  `constrained_modulus_pa`. (Erratum, Step 4: this line first said "G = 1.0 GPa, M = 4.5 GPa (from E and ν)". That was a
  writing error in the report only; the code and all Step 3 results used the json values, confirmed from the built
  operator: Σk·t / bonded area = 1.228873e9 Pa in x and y, 8.909331e9 Pa in z.)

**Randomizer ranges**
- PZT offset ±0.5 mm in x and y (uniform).
- Radius scale 1 ± 10% and coupling scale 1 ± 10%.
- From the salol json: bond thickness 10–60 µm (log-uniform), loss factor 0.01–0.10 (log-uniform), coverage (uniform), void
  kind "patch".
- Recess: depth 1.5 ± 0.1 mm and diameter 30 ± 0.2 mm. **These two tolerances are placeholders; please supply the
  real values.**

**Patch-extremes criteria (fixed before any extreme was evaluated)**
- Every GLL Jacobian is positive and the body builds, so the face matches the host nodes.
- Minimum scaled Jacobian ≥ 0.5.
- Host stable dt ≥ 0.8 × the nominal C2 patch value (6.932 ns).

**Regression setup**
- The C2 quarter slab: 1,367,388 host DOFs plus 8,912 sparse-body DOFs (Q5×Q3).
- dt = 3.251658366518472 ns, 27,678 steps, impulse source.
- CG 50/64, `residual_check_every=1000`.

## 4. Every run
| run | DOFs | dt | wall | peak RAM | peak VRAM (device) |
|---|---|---|---|---|---|
| regression, old default path | 1,367,388 + 8,912 | 3.2517 ns | 176.9 s | 0.70 GB | 1.45 GB (pool 0.31) |
| regression, new config path | 1,367,388 + 8,912 | 3.2517 ns | 177.6 s | 0.73 GB | 1.45 GB (pool 0.31) |
| patch extremes, fixed P = 5 mm (17 meshes) | ~40–60 k each | power iteration only | 90 s | not sampled | not sampled |
| patch extremes, fixed P = 7.5 mm (17 meshes) | ~40–60 k each | power iteration only | 154 s | not sampled | not sampled |
| patch extremes, adaptive (17 meshes) | ~40–60 k each | power iteration only | 90 s | not sampled | not sampled |
| unit tests (21, including a GPU/CPU bonded run of 300 steps) | 20 × 20 mm slab | 0.9 × stable | 90 s | not sampled | not sampled |

- I printed estimates before running. Free RAM before the regression was 4.4 GB.
- The patch-extremes and test runs used tiny 20 × 20 mm meshes; I did not run PeakMonitor on them.

## 5. Results
**(d) Regression: perfect bond with current values vs current C2 results**

| check | result | verdict |
|---|---|---|
| Mesh (points and elements), new `rim_patch` vs pre-Step-3 copy | bitwise identical | PASS |
| Sparse bodies (K, M, B, D, g, gmap, tied, cap), new vs pre-Step-3 `build_body` | bitwise identical | PASS |
| New config path vs old default path, displacement | 1.6e-13 rel (3.3e-25 m abs) | PASS (roundoff) |
| New config path vs old default path, voltage | 2.9e-14 rel | PASS (roundoff) |
| New path vs stored C2-z3 (dense coupling), displacement / voltage | 2.8e-13 / 4.0e-14 | PASS |
| Old path vs stored C2-z3, displacement / voltage | 1.8e-13 / 3.7e-14 | PASS |
| Max CG residual during the runs | 6.6e-16 | — |

- The two GPU runs are not bitwise equal even though their operators are. The mapped kernel's atomicAdd order differs
  between runs (Step 1b), so the differences are at roundoff.

**Recess interface follows the sampled depth.** The unit test passes:
- sampled depths stay within the tolerance;
- for each sample, `interface_z` equals the depth;
- no element straddles z = depth;
- floor nodes exist at z = depth;
- the recess top equals the depth.

**PZT patch at the extremes.** Radius 3.15 / 3.85 mm × eight offsets: (±0.5, ±0.5) and the four axis directions. The
bonded face area is πR² to 1e-6 in every case.

| patch variant | R | min scaled Jacobian | smallest element edge | smallest GLL spacing | dt / C2 nominal | pass |
|---|---|---|---|---|---|---|
| nominal C2 (centred, R 3.5) | 3.5 | 0.707 | 0.600 mm | 70.5 µm | 1.000 | — |
| fixed, P = 5 mm | 3.15 | 0.570 (diagonal) | 0.540 mm | 63.4 µm | 0.902 | 8/8 PASS |
| fixed, P = 5 mm | 3.85 | 0.522 (diagonal) | **0.260 mm** | 30.5 µm | **0.720–0.728** | **0/8 FAIL (dt)** |
| grown, P = 7.5 mm | 3.15 | 0.637 | 0.472 mm | 55.5 µm | **0.667** | **0/8 FAIL (dt)** |
| grown, P = 7.5 mm | 3.85 | 0.630 | 0.577 mm | 67.8 µm | 0.813 | 8/8 PASS |
| **adaptive n_out, P = 5 mm** | 3.15 | 0.570 | 0.540 mm | 63.4 µm | 0.902 | 8/8 PASS |
| **adaptive n_out, P = 5 mm** | 3.85 | 0.522 | 0.650 mm | 76.4 µm | 1.098 | 8/8 PASS |

- Worst-case quality over all adopted extremes: minimum scaled Jacobian 0.522 at R 3.85 mm with a diagonal offset, and
  smallest edge 0.54 mm at R 3.15 mm with an axis offset.
- Every mesh was valid (all Jacobians > 0) and every body built.

**Bond model checks (unit tests)**
| check | result | verdict |
|---|---|---|
| Face GLL area vs πR² | 1e-6 rel | PASS |
| Adhesive mass ρ·t·πR² (nominal bond: 1.42e-6 kg, 1241 face nodes, 3723 spring DOFs) | exact | PASS |
| Rigid translation produces no force (bonded body + host) | < 1e-9 | PASS |
| Perfect bond default: `C=None`, `report['bond']='perfect'`, tied map unchanged | yes | PASS |
| GPU vs CPU voltage, bonded and damped | < 1e-10 rel | PASS |
| Undamped energy drift (perfect and spring bond, no frame) | < 1e-9 | PASS |
| Damped (η 0.1, 200 kHz): energy non-increasing | yes | PASS |
| Thin-bond limit: face slip / top displacement, host clamped | 60 µm 0.61 → 30 µm 0.43 → 10 µm 0.21 → 0.1 µm 5.4e-3 → 1 nm 5.7e-5 | PASS (→ 0) |
| Coverage 0.8 achieved: edge / patch / nodes (5 seeds) | 0.772 / 0.797–0.802 / 0.799–0.800 | PASS |

**Materials.** `plate_material()` equals `Material()`. The NCE51 arrays equal the example loader's exactly. sm412
raises a clear error.

**Randomizer.**
- Reproducible for the same seed and index; samples are independent across indices.
- All values stay in range.
- The log-uniform mean matches theory.

## 6. Checks and tests
- `tests.test_step3_bond_materials` (11), `test_sparse_pzt`, `test_pzt_aniso`, `test_recess_slab`, `test_strip_ends`
  and `test_plane_strain_sem`: **21/21 OK**.
- Regression build identity is checked bitwise against the pre-edit module copies.
- No "finer mesh smaller" comparisons occur in this step, so the tie rule was not exercised.

## 7. Problems, surprises, limits
1. **At R +10% the fixed C2 patch passes quality but fails the time-step criterion.**
   - With a 3.85 mm rim inside a 5 mm square, offset 0.5 mm, the gap is 0.65 mm. Two graded rings make the first
     ring 0.26 mm wide, and the stable dt drops to 0.72× nominal.
   - The scaled Jacobian was fine (≥ 0.52).
   - **Growing the patch as planned (P 7.5 mm) did not fix it.** It made the R −10% cases and even the centred
     nominal worse: 0.67× and 0.74×. The longer radial spokes thin the elements near the corners.
   - **What I did instead:** the outer ring count adapts to the gap (`randomizer.adaptive_n_out`).
     - If the first graded ring would be < 0.45 mm (75% of nominal C2's 0.6 mm), the patch uses a single outer ring
       across the whole gap. Otherwise it keeps n_out = 2.
     - The patch stays 5 mm and the rim moves with the PZT.
     - All 16 extremes then pass, with dt ≥ 0.90× nominal.
     - The rule leaves the nominal C2 mesh unchanged (n_out = 2), so the regression is unaffected.
   - **Limit:** I have not checked that the single-ring patch converges like C2 (the C1/C2/C3 study used two rings).
     It should be confirmed in Step 4 with one R = 3.85 mm offset case against a refined patch.
2. **Offsets need full models.** A quarter-symmetric actuator cannot be offset, and a half model can take only an x
   offset. Both are rejected with an error rather than silently symmetrized. Randomized runs must use full PZT bodies.
3. **An explicit dashpot gave NaN.**
   - My first bond damper used an explicit backward-difference velocity. The first bonded GPU test returned NaN, while
     the undamped bonded runs were stable at the same dt.
   - I switched to the centred form (M + dt/2·C), which is stable for any C. The damped test now decreases energy
     monotonically.
   - I did not isolate the original NaN further. The power-iteration count used for dt in the test also went from 60
     to 300.
4. **The STEMINC SM412 profile is planar-only.** It cannot drive the 3D body yet; it needs the full strain-charge
   tensors (Step 4 datasheet check).
5. **The recess tolerances (±0.1 mm depth, ±0.2 mm diameter) are placeholders.**
6. Peak memory was not sampled for the small patch-extremes and test runs.

## 8. Assumptions
- The bond moduli come from the salol json (E, ν → G, M). The dashpot uses stiffness-proportional damping at a single
  reference frequency.
- Coverage is a per-node on/off mask weighted by GLL area. "edge" removes an outer annulus, "patch" removes random
  disks, and "nodes" removes random nodes.
- Adhesive mass is split half to the PZT and half to the plate.
- Thickness and loss factor are sampled log-uniformly, since they span decades; coverage is sampled uniformly.
- The adaptive ring limit (0.45 mm) and the 0.8× dt criterion are engineering choices made for this step. The dt
  criterion was fixed before evaluation; the ring rule is the remedy, chosen after the failure, as you allowed
  ("let the patch grow or shift").

## 9. Commit
Step 3 commit: `7657243` (this hash is recorded in a follow-up commit).

## 10. Recommendation
- Accept Step 3. Perfect bond reproduces the current C2 results to roundoff: 1.6e-13 disp, 2.9e-14 volt, with
  bitwise-identical operators. The bond, materials and randomizer are in place and tested.
- Adopt the adaptive outer-ring rule for randomized PZT geometry. In Step 4, verify one extreme (R 3.85 mm, offset
  0.5 mm) against a refined patch before using it for data generation.
- Please supply the real recess depth and diameter tolerances.

STOP: awaiting approval for Step 4.
