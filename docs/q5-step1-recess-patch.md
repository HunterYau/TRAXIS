# Step 1 (of the Step 0–5 plan): 3-D recess patch test

## 1. Goal
Qualify the curved Q5 recess patch on a half-symmetry slab under pure S0 and pure A0 plane-wave incidence:
- defect − healthy on one shared mesh;
- mesh convergence (Q5 2.5 vs 2.0 mm, Q4 vs Q5);
- SH0 conversion;
- patch-filled vs plain-grid healthy plate;
- causality, linearity and symmetry checks.

## 2. What was built (new modules only; no protected files touched; nothing changes existing defaults)

**`traxis/recess_slab.py`**
- **`build_mesh(Lx, Ly, h, thickness, order, *, recess=None, full_width=False)`:** Q4/Q5 GLL hex slab.
  - In-plane: uniform h grid plus a disk-in-square O-grid patch (core, `n_in` rings to the circle, `n_out` rings to the
    square, `a_frac=.55`). Element edges lie on the recess circle.
  - Through the thickness: 2 elements. The interface is at T/2 outside the patch and at z = depth (recess floor; recess
    on the bottom) inside r ≤ R, blended by a smoothstep in r between R and P.
  - `recess_elements` marks the bottom-layer elements inside the circle.
- **`geometry`:** inverse Jacobians, GLL weights, minimum determinant, minimum edge, largest determinant ratio within an
  element.
- **`HostOperator(mesh, material, keep_elements=None)`:** the existing mapped-GLL CUDA kernel on an element subset,
  GLL lumped mass, inert nodes fixed, u_y = 0 on y = 0 unless full width, power-iteration stable step.
  - Defect run = `keep_elements=~recess_elements`, on the same node numbering.
- **`PointLocator`:** Newton inversion of the isoparametric map.
- **`line_source`:** consistent line traction at x = x_s; `S0` / `A0` / `top`.
- **`run`:** central difference with mass-proportional frame damping, impulse source, GPU probe kernel.

**`traxis/peak_monitor.py`:** background sampling every 0.05 s of RSS, CuPy pool bytes and device-wide used memory,
plus the process-lifetime peak working set.

**Scripts:**
- `examples/q5_recess_patch.py` (setup / run / analyze);
- `examples/q5_recess_patch_diag.py`;
- `examples/q5_recess_patch_consistency.py`.

**Tests:** `tests/test_recess_slab.py`.

No new settings exist outside these modules, so default behaviour is unchanged.

## 3. Configuration

**Plate and material**
- Aluminium: E = 68.9 GPa, ν = 0.33, ρ = 2700 kg/m³ (`traxis.config.Material` defaults, the same as Phase 3).
- c_L = 6149 m/s, c_T (SH0) = 3097 m/s.
- T = 3.175 mm.

**Domain**
- Half symmetry: x ∈ [0, 180] mm, y ∈ [0, 90] mm, with u_y = 0 on y = 0.
- Absorbing frame W = 50 mm on x < 50, x > 130 and y > 40 mm, with η = η_max s³ and η_max = 9·5400·4/W = 3.89e6 s⁻¹
  (as in the PZT studies).
- So the interior is 80 × 80 mm about the symmetry plane.

**Recess**
- Bottom face, centre (100, 0) mm, R = 15 mm (30 mm diameter), depth 1.5 mm.
- The floor (1.675 mm) is one element; the recess volume is its own elements.
- Healthy runs keep them as aluminium; defect runs drop them (182 / 306 / 306 elements). The removed mass equals
  ρπR²d/2 to 1e-15.

**Meshes**

| mesh | order | h | patch half-width P | n_in / n_out | DOFs | min edge | max det ratio | stable step (healthy / defect) |
|---|---|---|---|---|---|---|---|---|
| Q5-2.5 | 5 | 2.5 mm | 17.5 mm | 3 / 4 | 2,319,108 | 0.625 mm | 1.82 | 9.85 / 9.59 ns |
| Q5-2.0 | 5 | 2.0 mm | 18 mm | 4 / 5 | 3,632,343 | 0.60 mm | 1.63 | 8.22 / 8.24 ns |
| Q4-2.0 | 4 | 2.0 mm | 18 mm | 4 / 5 | 1,905,147 | 0.60 mm | 1.63 | 12.2 / 12.2 ns |
| Q5-2.5-plain | 5 | 2.5 mm | none | — | 2,156,253 | 1.59 mm | 1.00 | 21.5 ns |

**Excitation**
- Line traction along y at x = 60 mm over the full width, including the frame: x-direction tractions on the top and
  bottom faces, equal for S0 and opposite for A0.
- Unit impulse at step 0. Five-cycle Hann bursts at 50, 100, 150, 200, 250 and 300 kHz by exact convolution.

**Time stepping**
- Common dt 7.807 ns, 0.95 × the smallest limit (Q5-2.0 healthy, 8.22 ns).
- 19,213 steps = 150 µs; the linearity and symmetry runs use 8000 steps.

**Probes** (interpolated, top and bottom faces)
- Ring r = 25 mm around the recess at 0–180° in steps of 15° (0° = forward, +x).
  - S0 = symmetric radial, SH0 = symmetric tangential, A0 = symmetric normal displacement.
- Pre-recess points on y = 0 at x = 65, 70, 75 and 80 mm.

**Windows, all fixed before the runs**
- **Pre-recess check:** t_first = (85 − 60 mm)/c_g,inc(fc) + (85 mm − x)/c_max(fc), with c_max = max(c_g,S0, c_g,A0,
  c_T) from `analytical-reference.csv`.
- **Ring causality:** t = (x − 60 mm)/c_max(fc); also reported with c_L.
- **Ring scattered-field window end:** the earliest of the scattered field reflected by the frame boundaries
  (x = 50, x = 130, y = 40 mm treated as mirrors) and the incident wave reflected at x = 130 mm and re-scattered, with
  c_max(fc).
- **Roundoff level:** 1e-12 × the signal peak at that point.
- **Phase 2 thresholds:** arrival < 0.05 T, windowed envelope and phase < 2%.

## 4. Runs (each with sampled peak memory)

| run | DOFs | wall | peak RSS | peak CuPy pool | peak device used (incl. display) |
|---|---|---|---|---|---|
| Q5-2.5 healthy / defect × S0, A0 (4) | 2,319,108 | 47–48 s | 0.68–0.92 GB | 0.31–0.32 GB | 1.42–1.44 GB |
| Q5-2.0 healthy / defect × S0, A0 (4) | 3,632,343 | 75–76 s | 0.94–1.38 GB | 0.48–0.51 GB | 1.59–1.62 GB |
| Q4-2.0 healthy / defect × S0, A0 (4) | 1,905,147 | 38–40 s | 0.63–0.83 GB | 0.28–0.29 GB | 1.40–1.42 GB |
| Q5-2.5-plain healthy × S0, A0 (2) | 2,156,253 | 46–47 s | 0.67–0.89 GB | 0.28–0.30 GB | 1.41–1.43 GB |
| linearity (Q5-2.5 defect, 2 × top-only source, 8000 steps) | 2,319,108 | 20 s | 0.68 GB | 0.30 GB | 1.42 GB |
| symmetry (Q5-2.5 defect, full width, S0, 8000 steps) | 4,623,993 | 40 s | 1.09 GB | 0.60 GB | 1.72 GB |

- The monitor started after mesh building. The mesh build plus setup was measured separately: process-lifetime peak
  0.79 GB (Q5-2.0) and 1.08 GB (full width).
- All runs are within 10 min and 6 GB. Total GPU time is about 14 min.
- The sparse-PZT residual check is not applicable: there is no PZT in this step.

## 5. Results

**(a) Pre-recess, defect − healthy before the first recess-reflected arrival** (limit 1e-12 of the healthy peak)

| incident | 50 kHz* | 100 | 150 | 200 | 250 | 300 kHz |
|---|---|---|---|---|---|---|
| S0 | 4.3e-7 | 6.1e-6 | 3.7e-5 | 1.5e-4 | 4.9e-4 | 1.4e-3 |
| A0 | 4.6e-4 | 6.7e-4 | 5.7e-4 | 4.0e-4 | 5.3e-4 | 1.4e-3 |

Worst over 4 points and 3 meshes. *50 kHz is frame-affected. **FAIL** at every frequency.
- The values are identical across Q5-2.5, Q5-2.0 and Q4-2.0 to 2–3 digits, so this is not a mesh effect.
- It is the finite-bandwidth Hann burst: its faster spectral components (S0 at lower frequency, A0 at higher frequency),
  plus the fastest scattered mode, arrive before a time computed with c_g at fc.
- Before the strict bulk-P time ((path)/c_L), the difference is 1e-12 to 5e-8 and depends on the mesh (mostly falling
  with refinement). That is numerical precursor leakage of the burst's high-frequency tail.
- Impulse responses exceed 1e-12 at 1.9–3.7 µs, before the bulk-P bound of 4.9–7.3 µs: the discrete stencil carries
  roundoff-level precursors faster than any physical wave.

**(b) Ring scattered field, mesh comparisons.** Each cell gives the worst over ring angles of: full-record envelope
error % / peak-relative % / |arrival difference|, with the arrival-pass count.

Q5-2.5 vs Q5-2.0:

| incident | channel | 50 kHz* | 100 | 150 | 200 | 250 | 300 kHz |
|---|---|---|---|---|---|---|---|
| S0 | S0 | 0.01/0.01/0.000T (13/13) | 0.10/0.09/0.000T (13/13) | 0.08/0.04/0.001T | 0.17/0.09/0.002T | 0.18/0.15/0.000T | 0.20/0.14/0.003T |
| S0 | A0 | 0.05/0.04/0.001T | 0.17/0.25/0.002T | 0.11/0.13/0.002T | 0.14/0.13/0.002T | 0.23/0.35/0.001T | 0.22/0.36/0.002T |
| S0 | SH0 | 0.01/0.01/2.507T (10/11)† | 0.08/0.07/0.000T | 0.16/0.06/0.001T | 0.10/0.06/0.001T | 0.10/0.06/0.002T | 0.16/0.07/0.000T |
| A0 | S0 | 0.08/0.07/0.002T | 0.18/0.25/0.001T | 0.15/0.18/0.002T | 0.16/0.31/0.004T | 0.23/0.42/0.002T | 0.19/0.35/0.004T |
| A0 | A0 | 0.25/0.03/0.002T | 0.21/0.04/0.002T | 0.21/0.07/0.001T | 0.20/0.10/0.001T | 0.23/0.14/0.001T | 0.33/0.21/0.001T |
| A0 | SH0 | 0.08/0.06/0.002T | 0.20/0.28/0.001T | 0.24/0.21/0.002T | 0.11/0.20/0.001T | 0.13/0.20/0.001T | 0.26/0.21/0.001T |

Q4-2.0 vs Q5-2.0:

| incident | channel | 50 kHz* | 100 | 150 | 200 | 250 | 300 kHz |
|---|---|---|---|---|---|---|---|
| S0 | S0 | 0.08/0.08/0.002T | 0.77/0.72/0.005T | 0.64/0.38/0.007T | 1.23/0.64/0.012T | 1.28/1.18/0.004T | 1.38/1.18/0.008T |
| S0 | A0 | 0.35/0.32/0.007T | 1.16/1.72/0.010T | 0.82/0.98/0.016T | 0.88/0.86/0.014T | 1.41/2.15/3.756T (12/13)† | 1.51/2.37/0.013T |
| S0 | SH0 | 0.04/0.05/2.506T (10/11)† | 0.61/0.60/0.004T | 1.38/0.53/0.011T | 0.92/0.56/0.006T | 0.91/0.53/0.007T | 1.25/0.53/0.003T |
| A0 | S0 | 0.58/0.48/0.011T | 1.27/1.71/0.008T | 1.17/1.18/0.014T | 1.13/1.98/0.023T | 1.59/2.75/0.010T | 1.37/2.23/0.022T |
| A0 | A0 | 1.57/0.20/0.009T | 1.25/0.27/0.004T | 1.36/0.39/0.005T | 1.18/0.56/0.006T | 1.45/0.79/0.006T | 1.95/1.16/0.005T |
| A0 | SH0 | 0.62/0.45/0.012T | 1.42/1.89/0.006T | 1.74/1.50/0.004T | 0.78/1.41/0.004T | 0.84/1.36/0.009T | 1.76/1.42/0.008T |

How to read these tables:
- **Phase 2 windowed metric: not applicable (n/a) for every row** (0 of 888). No scattered packet ends before its
  frame-affected window end (8.8–17 µs at 300 kHz S0; longer packets at lower frequency). So the windowed pass/fail is
  **not demonstrated** by this domain.
- **Arrival:** 443/444 pass (Q5 2.5 vs 2.0) and 442/444 pass (Q4 vs Q5).
  - † The outliers are peak-selection flips, not timing differences.
  - At 250 kHz (A0 channel, 120°) the two largest packets are 1.000 vs 0.997 and swap rank between meshes; both sit at
    19.7 and 34.7 µs in both meshes.
  - At 50 kHz (SH0, 135°) the main envelope peak is at 48.1 µs in both meshes.
- **Full record:** this is the same domain and frame in both meshes, so it is a valid mesh comparison, but it is
  informational, not the Phase 2 criterion.
  - Q5 2.5 vs 2.0: ≤ 0.33% envelope and ≤ 0.42% peak-relative.
  - Q4 vs Q5: ≤ 1.95% and ≤ 2.75%.

**(c) SH0 conversion** (Q5-2.0; Q5-2.5 and Q4 agree to ≤ 0.007 absolute). Each cell is the SH0 scattered ring peak /
incident peak (SH0/S0 scattered, SH0/A0 scattered).

| incident | 50* | 100 | 150 | 200 | 250 | 300 kHz |
|---|---|---|---|---|---|---|
| S0 | 0.157 (0.41, 0.47) | 0.157 (0.68, 0.80) | 0.197 (0.65, 0.67) | 0.221 (0.80, 0.61) | 0.256 (0.93, 1.03) | 0.290 (0.90, 1.03) |
| A0 | 0.031 (0.29, 0.01) | 0.038 (0.47, 0.01) | 0.086 (0.60, 0.03) | 0.147 (1.28, 0.06) | 0.212 (2.11, 0.10) | 0.265 (2.30, 0.15) |

Scattered A0 at 25 mm for A0 incidence is 1.8–2.6× the incident amplitude. This is the forward "shadow": the A0
transmitted through the thinner floor is phase-shifted.

**(d) Healthy, patch-filled vs plain grid (Q5-2.5).** Worst at 100–300 kHz over angles:
- the difference is ≤ 1.0e-4 of the defect signal at the same point and channel;
- it is ≤ 5.9e-5 of the ring-maximum defect signal;
- by channel: S0 1.0e-4, SH0 5.5e-5, A0 3.4e-5 of the local defect signal.

**(e) Physics checks**

| check | result | limit | verdict |
|---|---|---|---|
| causality, ring points, healthy burst before t = (x − x_s)/c_max(fc) | 1e-8 (A0, 50 kHz) to 9.6e-3 (S0, 300 kHz) | 1e-12 | **FAIL** (physical burst bandwidth, as in (a)) |
| … before the bulk-P time (x − x_s)/c_L | 2e-11 to 6e-7; mesh-dependent, e.g. ring 180° at 300 kHz: 6.3e-7 / 8.2e-8 / 1.6e-7 (Q5-2.5 / Q5-2.0 / Q4) | 1e-12 | **FAIL** (numerical precursor of the burst's high-frequency tail; falls with h at Q5) |
| linearity: 2 × top-only source vs S0 run + A0 run (8000 steps, all probes) | **1.6e-14** | 1e-12 | PASS |
| symmetry: full-width model vs half model at the same points | 1.9e-12 | 1e-12 | **marginal FAIL** |
| symmetry: mirror points (u_x, u_z even, u_y odd) | 2.3e-12 | 1e-12 | **marginal FAIL** |
| symmetry: u_y on the y = 0 plane (full model, probes / all nodes at the last step) | 1.6e-12 / 2.7e-12 | 1e-12 | **marginal FAIL** |
| symmetry: half model u_y on y = 0 | exactly 0 (constrained) | | — |

The symmetry residual grows steadily with step count: 2.4e-13 by step 1000, 6.7e-13 by 4000, 1.65e-12 by 8000.
Contributions are summed with atomic adds in a non-deterministic order, so this is consistent with accumulated
roundoff from the undamped grid-scale content of the impulse. It is not a systematic asymmetry, but it is over the
1e-12 level fixed beforehand.

## 6. Checks and tests
`tests/test_recess_slab.py` (new, 2 tests). All 14 tests across the six PZT/patch/recess modules pass.
- **Geometry, Q4 and Q5:**
  - volume exact to 1e-12; recess volume within 1e-6 of πR²d/2;
  - nodes on the rim; flat floor nodes;
  - point location reproduces linear fields to 1e-12;
  - line-source sums correct.
- **Constant-strain patch test:** exact (< 1e-10) with a flat layer interface. With the warped interface: < 1e-3
  asserted; measured below.
- **Defect operator:** removed mass = ρπR²d/2; inert nodes fixed.

**Patch test on the production meshes** (`patch_test.json`): max interior residual / median top-surface nodal force.

| mesh | warped (production) | flat interface |
|---|---|---|
| Q5-2.5 | 5.2e-5 | 1.1e-12 |
| Q5-2.0 | 6.1e-5 | 1.2e-12 |
| Q4-2.0 | 9.2e-5 | 1.1e-12 |

The residual is located at r ≈ 18 mm, near the end of the smoothstep in the patch corners.

## 7. Problems, surprises, limits, skips
1. **The patch test is not exact with the warped floor interface.**
   - The cause: z depends on x and y, so the elements are curved in 3-D, and the existing kernel's nodal inverse-Jacobian
     metric terms then violate the discrete metric identities.
   - The residual (5–9e-5) does not fall with h, because the smoothstep end lies inside the corner elements.
   - Its measured effect on results is small: patch-vs-plain healthy is ≤ 1e-4 of the defect signal.
   - It is avoidable: a flat interface at z = 1.5 mm across the plate is exact, still 2 elements through the thickness
     and 1 through the floor, but the layers become 1.5 / 1.675 mm.
2. **The windowed Phase 2 metric does not apply in this domain.** All 888 ring rows are n/a. Mesh agreement rests on
   arrival (pass) and on the full-record comparisons (Q5 ≤ 0.42%). A larger interior is needed for a windowed verdict.
3. **The "roundoff before arrival" criteria, (a) and the causality check, fail as defined.**
   - With c_g at fc they fail for a physical reason: a finite-bandwidth burst has faster components. This part is
     mesh-independent.
   - With c_L, about 1e-7-level numerical precursors remain. These are a discretization effect, smaller on the finer
     Q5 mesh.
4. **Symmetry is 1.6–2.3e-12,** just over the 1e-12 roundoff level, and grows with step count.
5. **The incident wave is not an ideal plane wave.** The line source extends into the y-frame, which damps the wavefront
   there. The diffraction from that edge is identical in the defect and healthy runs.
6. **The frame reflects S0 9–17% at 100 kHz** (earlier proxy). That affects 50–100 kHz late times identically in both
   meshes.
7. **Patch-vs-plain was run at Q5-2.5 only.**

## 8. Assumptions
- Aluminium values are the code defaults (not a measured plate).
- Group velocities come from `analytical-reference.csv`; SH0 speed is c_T. The frame damping profile is reused from the
  PZT studies.
- The 1e-12 "roundoff level" and all window definitions were fixed before the runs.

## 9. Commit
`5bbbb5e` ("Step 1: 3-D recess patch test"); this line is added in a follow-up commit.

## 10. Recommendation (needs your decision before Step 2)
- **Interface (item 1):** I recommend switching to a flat interface at z = depth for all later 3-D meshes. It gives an
  exact patch test at no cost. Alternatively keep the warp and accept the ≈ 1e-4 consistency error.
- **Windowed verdict (item 2):** optionally run Q5-2.5 vs 2.0 on a larger interior (about 160 × 160 mm; ≈ 3.5× the
  DOFs, ≈ 4.5 min/run, within limits) so that the windowed Phase 2 metric applies at 150–300 kHz.
- **Criteria (item 3):** please confirm how "roundoff before arrival" should be defined for finite-band bursts. Options:
  the bulk-P bound with a numerical-precursor allowance, or using impulse responses.

Then proceed to Step 2 (2-D free-edge test). **Stopped; waiting for approval.**

---
**Follow-up:** see `docs/q5-step1b-recess-rerun.md`. It covers the large-domain windowed verdict, the redefined causality, pre-recess and symmetry checks, the cause tests, and the flat floor interface adopted for later 3-D meshes.
