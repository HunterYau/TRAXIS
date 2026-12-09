# Step 1: Q5 hex PZT adopted; tie and plate-grid check under the PZT

The linear-tet body is retired. All further work uses `pzt_slab.attach_spectral_disk`:
- Q5 GLL hexahedra, one core cell plus four annular cells, one layer through the 0.2 mm thickness;
- circle-exact boundary, consistent mass;
- the same surface-interpolation tie as before.

**Coupling checks with the Q5 PZT (`tests/test_pzt_slab.py`, both disk resolutions): 5/5 pass.**
- Affine host fields are reproduced at the body face to < 1e-12.
- Rigid motions give zero force and zero charge (< 1e-10).
- Operators are symmetric; the patch mass is positive definite.
- Boundary nodes lie on the circle; volume error is 1e-8 (side 1) and 1e-11 (side 2).
- Undamped CD with a Q5 actuator and a Q5 receiver: energy drift 9e-16 over 1,500 steps.

**Plate grid refined under the PZT** (`examples/q5_step1_plate_refine.py`).
- The tensor grid is uniform, so the whole slab is refined: h = 2.5 → 1.667 mm (×1.5).
- A ×2 refinement (h = 1.25 mm) would need about 4 GB of RAM for the dense coupled patch setup, against about 4.6 GB
  free, so it was not run.
- Everything else is identical to step (a): slab, frame, PZTs, probes. Common dt is 3.34 ns, with coupled limits of
  3.59 ns (2.5 mm) and 3.52 ns (1.667 mm).
- Runs took 136 s and 297 s; peak use was 2.0 GB VRAM and 2.3 GB RAM.

Change from 2.5 to 1.667 mm (Phase 2 burst envelope error; peak-relative in brackets):

| kHz | S0 launched | A0 launched | receiver voltage |
|---|---|---|---|
| 50 | 3.8% (1.7%) | 3.5% (3.5%) | 8.9% (4.5%) |
| 100 | 3.5% (2.1%) | 3.0% (2.6%) | 8.0% (7.0%) |
| 150 | 3.1% (2.2%) | 2.2% (1.6%) | 6.6% (6.7%) |
| 200 | 2.4% (2.0%) | 0.9% (0.6%) | 4.7% (4.4%) |
| 250 | 1.4% (1.3%) | 1.0% (0.7%) | 4.8% (3.8%) |
| 270 / 285 (dip) | 0.9 / 0.5% | 1.9 / 2.6% | 7.5 / 9.9% |
| 300 | 0.2% (0.9%) | 3.5% (1.6%) | 7.4% (3.9%) |

- Phase errors are ≤ 0.4% of a period (launched) and ≤ 1.2% (voltage).
- The change is almost entirely amplitude: the 2.5 mm grid gives 3–9% lower values below 200 kHz.

**Result: FAIL.** The pass criterion is under 1% outside the ~283 kHz dip; the worst value is 8.9% (receiver voltage,
50 kHz).

**Interpretation**
- Phase 3 found plate propagation at 2.5 vs 2.0 mm agreeing to ≤ 0.26%. The sensitivity here is therefore local to the
  PZT: a 2.5 mm Q5 host cell under a 7 mm disk under-resolves the surface traction concentrated at the PZT edge
  (shear lag).
- One refinement does not show whether 1.667 mm has converged.
- Consequences for the plate plan:
  - the full-plate grid needs local refinement under each PZT;
  - the uniform `TensorLayout` can't provide it, so it needs either a graded rectilinear grid, which needs a per-cell
    size kernel, or a refined PZT patch;
  - the PZT-region refinement must be part of the convergence pair.
