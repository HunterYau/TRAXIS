# Step 0: sparse PZT solver residual check

## 1. Goal
Confirm that the fixed CG iteration counts of the sparse PZT operator (50 potential, 64 mass) reach roundoff on FULL
C2 actuator and receiver disks. Add an optional in-run residual check.

## 2. What was built or changed
`traxis/sparse_pzt.py` (new module, no protected files touched):
- **`BodyGroup(bodies, host_mass, xp, iterations=None)`:** optional (potential, mass) CG counts.
  - Default `None`: counts are computed at setup, as before.
- **`BodyGroup.residuals()`:** returns ‖b − A x‖ / ‖b‖ of the latest potential and mass solves, on CPU or GPU.
- **`SparseCoupledSlab(..., iterations=None)`:** passes the counts through.
- **`SparseCoupledSlab.run(..., residual_check_every=0, residual_limit=1e-12, log=print)`:**
  - default 0 = off, so default results are unchanged;
  - when > 0, every that many steps it logs both residuals of that step's solves, keeps them in `residual_log`, and
    raises `ArithmeticError` if either exceeds the limit.

Also new:
- `examples/q5_step0_residuals.py`;
- one new test in `tests/test_sparse_pzt.py`;
- results in `docs/research-results/q5-rim-refinement/step0_residuals.json`.

## 3. Run configuration

**PZT bodies**
- 7 mm diameter (R = 3.5 mm) × 0.2 mm, Q5 in-plane × Q3 through the thickness.
- NCE51 from `examples.q5_pzt_refinement.material()`, as in all earlier steps.
- Conforming C2 patch: 10 × 10 mm, graded 1.5×, rim-aligned, 2 rings outside the rim.

**Full disks** (standalone, no time stepping)
- Actuator: 2 in-rim rings, voltage-driven.
- C2 receiver: 1 in-rim ring, open circuit.
- Candidate receiver for Step 5: 2 in-rim rings.
- Host mass at the bonded nodes: GLL mass of a 25 × 25 mm quarter mesh (2.5 mm grid with the C2 patch), mirrored, with
  symmetry-plane masses doubled to full-plate values.
- Right-hand sides:
  - potential solve: Bᵀu;
  - mass solve: two RHS per field, K u and u;
  - fields u: random normal, two smooth sines over the DOF numbering (1.3 and 3.9 cycles), and alternating sign.

**Slab run**
- C2 quarter slab: 100 × 100 × 3.175 mm aluminum (`traxis.config.Material` defaults), 2.5 mm Q5 grid, 2 elements
  through the thickness.
- Quarter actuator and half receiver as in Step 2; probes as in the refinement check.
- Unit impulse of 1 V at step 0; dt 6.585 ns (0.95 × the 6.93 ns coupled limit); 6000 steps, a 39.5 µs record.
- Check every 1000 steps at limit 1e-12, with the counts fixed at 50/64.

## 4. Runs
- **Slab:** 1,374,072 DOFs, dt 6.585 ns, 6000 steps.
  - Wall time 39 s.
  - At the end of the run: 0.31 GB device pool, 0.86 GB RSS. Setup builds the dense reference bodies too, and earlier
    runs of the same setup peaked at about 2.1 GB RSS.
- **Full disks:** setup and solves only, a few seconds each. Each body operator is ≤ 0.21 GB on the device; RSS was
  not separately logged.

## 5. Results (limit 1e-12)
Final relative residual, maximum over all RHS fields:

| full disk | body DOFs / interior potential | counts | potential | mass | pass |
|---|---|---|---|---|---|
| actuator, C2 (2 in-rim rings) | 14,892 / 2,482 | fixed 50/64 | 5.3e-16 | 6.1e-16 | ✔ |
| | | auto (50/62) | 5.6e-16 | 6.2e-16 | ✔ |
| receiver, C2 (1 in-rim ring) | 10,092 / 1,682 | fixed 50/64 | 5.6e-16 | 6.2e-16 | ✔ |
| | | auto (49/64) | 5.5e-16 | 7.1e-16 | ✔ |
| receiver, 2 in-rim rings | 14,892 / 2,482 | fixed 50/64 | 5.3e-16 | 6.2e-16 | ✔ |
| | | auto (50/62) | 5.4e-16 | 6.1e-16 | ✔ |

Slab run log at steps 1000–5000: potential 3.0–3.4e-16, mass 5.5–6.1e-16; it never stopped. ✔

Per-field rows are in the JSON. These values are at the floating-point floor, so the counts have a wide margin: the
auto counts already stop at 1e-15 on random RHS, and the fixed counts are 1.25× that plus 2.

## 6. Checks and tests
- `tests.test_sparse_pzt` (2 tests), plus `test_pzt_aniso`, `test_rim_patch`, `test_rim_coupling` and `test_pzt_slab`:
  12 tests, all OK.
- The new test covers:
  - CPU and GPU: auto counts give residual < 1e-12, and counts (2, 2) give > 1e-12;
  - the default run leaves `residual_log` empty (check off);
  - check every 10 steps over 30 steps logs 2 entries;
  - forced (2, 2) counts raise `ArithmeticError`.

## 7. Problems, surprises, limits, skips
- None of the residuals came close to the limit; no surprises.
- The full disks used a stand-in host mass (mirrored quarter mesh), not a full-plate mesh. The mass-solve conditioning
  depends on it only through the diagonal and is similar in magnitude.
- At about 6e-16 the residual estimate is limited by roundoff in computing b − A x itself.

## 8. Assumptions
- Host GLL mass at full-disk bonded nodes as described in §3; not taken from a full-plate mesh.
- Random and smooth test fields represent the time-loop right-hand sides. The slab run confirms this for real
  right-hand sides.

## 9. Commit
`c40a870` ("Step 0: sparse PZT CG residual check"); this line was added in a follow-up commit.

## 10. Recommendation
Keep the fixed 50/64 counts. Turn on `residual_check_every=1000` in all later validation and full-plate runs: it costs
about 1 extra matvec per solve every 1000 steps. Proceed to Step 1 (3D recess patch test) after approval.
