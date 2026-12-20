# Dataset step 2: scattering-table optimization, results

Protocol: `docs/dataset-step2-optimization-protocol.md` (addenda 1–2). Code:
- `examples/dataset_step2_localmesh.py` (mesh kinds `local_*`);
- `examples/dataset_step2_optim.py` (`v1`, `v2`);
- `examples/dataset_step2_fillet.py` (`run`, `cost`).

Machine-readable results: `docs/research-results/dataset-step2/optim/`, plus the fillet `cost_*.json`.

## O1. Local corner refinement

**Every variant tried**, in order. All are Q5 GLL with a 2-layer nominal base on the fillet r edges.
- **V1:** healthy fields against the nominal sharp mesh, worst over 8 orders × 10 frequencies × 7 load columns, at all nodes outside the span where the meshes differ. Limit 1e-6.
- **V2:** fit-annulus 1 far-field T against the converged L∞, using the check-1 mask. Limit 0.3 %.

| Mesh kind (zone, transition) | Level | V1 30 × 1.5 | V2 30 × 1.5 worst | Receivers worst | s/order (10 f, 4 × 3) |
|---|---|---|---|---|---|
| `local` (R − 2h … R + 2H, one 1.5 mm 3:1 column) | L1 | 1.72e-5 **FAIL** | not run | | |
| `local_z750_750_w187.5` (R ± 0.75 mm, 187.5 µm transitions) | L1 | 4.76e-7 PASS | 0.435 % **FAIL** | 0.088 % | 4.29 |
| `local_z1750_1750_w187.5` | L1 | 7.81e-7 PASS | 0.354 % **FAIL** | 0.071 % | 4.31 |
| **`local_z750_750_w187.5`** | **L2** | **5.59e-7 PASS** | **0.293 % PASS** | 0.056 % | 4.56 |
| `local_z1750_1750_w187.5` | L2 | 1.19e-6 **FAIL** | 0.247 % PASS | 0.050 % | 4.61 |
| `local_zaxis_750_w187.5` (axis … R + 0.75) | L1, L2 | INVALID | INVALID | | |
| *global fillet (reference)* | L1 | — | 0.177 % | | 12.67 |
| *global fillet (reference)* | L2 | — | < 0.3 % | | 23.89 |

The axis-zone runs are invalid for two reasons:
- the fine elements at the axis carried GLL nodes where the axis column needs GLJ nodes;
- `locate()` served inactive base elements.

Both are now guarded: a zone may not start at the axis, and `locate()` raises inside the refined region. The guard confirms that no other variant ever located a receiver or load inside the refined region.

**Generalization check** (added in addendum 2, not one of the user's criteria). The design was run on the two other check-3 shapes against their converged references:

| Mesh | Shape | V1 | V2 worst | s/order |
|---|---|---|---|---|
| `local_z750_750_w187.5` L2 | 20 × 0.75 | 1.34e-5 **FAIL** | 1.77 % **FAIL** (n = 1, 375 kHz S0↔A0, 1.3e-3 of the frequency maximum) | 4.71 (global L2 27.9) |
| `local_z750_750_w187.5` L2 | 40 × 2 | 2.19e-6 **FAIL** | 0.156 % PASS | 4.48 (global L2 30.7) |
| `local_zcol2_750_w187.5` L2 (fine layers over the floor from the 2nd r edge) | 20 × 0.75 | 3.17e-5 **FAIL** | 0.62 % **FAIL** | 4.90 |

**Why V1 cannot pass for every shape.** The healthy reflection is set by the nominal mesh's own error, not by the transition.
- The 2-layer nominal cell's A0 wavenumber error at 469 kHz, against a 16-layer cell, is 1.7e-6 for d = 0.75 mm, 2.7e-7 for d = 2 mm and 6.4e-8 for d = 1.5 mm. The cause is the thick 2.43 mm Q5 layer when d = 0.75.
- Any refined region is therefore an impedance step of this size. The V1 results rank the same way: 1.3–3e-5, 2.2e-6, 5e-7.
- Against this nominal mesh, the 1e-6 limit can be met only where the nominal cell is already accurate to about 1e-7 (d = 1.5 mm).
- In the tables, the transition reflection of the incident field appears in both the healthy and the defect solves and cancels in their difference. Only the scattered field's reflection off the transition remains (about 1e-6 × T). This is context; it does not relax the user's limit.

**Speedup** of the design that passes both user criteria (30 × 1.5, `local_z750_750_w187.5` L2; 78,078 active DOFs, nnz 4.04 M):

| Measure | Local L2 | Global fillet L1 | Global fillet L2 | Nominal sharp |
|---|---|---|---|---|
| 10-frequency study, s/order (4 × 3) | 4.56 | 12.67 (×2.8) | 23.89 (×5.2) | |
| 404-bin order n = 8 at 6 × 2, s | **59.2** | 282 (×4.8) | | ≈ 49 |

**Verdict for O1.**
- The user's stated criteria (30 × 1.5) **PASS** for `local_z750_750_w187.5` at level L2: V1 5.6e-7 ≤ 1e-6, and V2 0.293 % ≤ 0.3 % (2 % margin). The speedup is 4.8× against global L1 for a 404-bin order (2.8× in the 10-frequency study); a table order then costs about 1.2× the nominal sharp order.
- This passing design was selected after earlier variants failed V2, so its 2 % margin is not an independent confirmation.
- It does **not** generalize:
  - 20 × 0.75 fails both checks (V1 is physically unattainable against this nominal mesh; V2 fails 1.77 %, or 0.62 % with floor coverage);
  - 40 × 2 fails V1.
- **It is not adopted for table production** without a per-shape design and check. The projections below keep global meshes where the local design is not verified.
