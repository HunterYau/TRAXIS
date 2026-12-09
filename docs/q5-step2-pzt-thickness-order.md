# Step 2: PZT body order through the thickness (C2 setup)

Code:
- `traxis/pzt_aniso.py` (new): Q5 in-plane × Q_r through-thickness piezoelectric hexahedra, Gauss-integrated,
  consistent mass. With r = 5 it reproduces `spectral_piezoelectric` to 1e-12 (`tests/test_pzt_aniso.py`).
- `rim_patch.conforming_disk/body_blocks(z_order=...)`.
- `examples/q5_step2_thickness.py`.

**Setup.** C2 setup, unchanged:
- quarter-symmetry slab, 2.5 mm grid plus conforming rim-aligned Q5 patches;
- the PZT bonded directly to the patch nodes;
- dt 3.25 ns, the same windows, end taper and Phase 2 metrics as the refinement check.

Reference: the Q5 body (C2 run). "Judged" means worst over 100–300 kHz outside the 270–285 kHz dip, pointwise, before
the first frame reflection.

| PZT through thickness | body DOFs (actuator quarter / receiver half) | coupled stable step | judged envelope (peak-rel.) | phase | dip 270–285 kHz | 50 kHz (frame-affected) | run |
|---|---|---|---|---|---|---|---|
| Q5 (reference) | 5,706 / 7,662 | 3.77 ns | — | — | — | — | 162 s |
| **Q3** | 3,804 / 5,108 | **6.93 ns** | **0.31%** (0.15%) | 0.03% | 0.36% | 0.19% | 105 s |
| Q2 | 2,853 / 3,831 | 6.93 ns | 1.17% (0.54%) | 0.10% | 1.30% | 0.72% | 87 s |

- The largest Q3 errors are in the receiver voltage (0.31% at 300 kHz); launched S0/A0 change by ≤ 0.17%.
- The Q2 body fails the 1% criterion pointwise (receiver voltage 1.17% at 300 kHz), so it is not adopted.
- With r ≤ 3 the PZT no longer limits the step: 6.93 ns is the plate patch's own limit (6.95 ns).

**Decision: adopt the Q5 × Q3 PZT body.** Consequences for the full plate:
- **Time step:** 0.95 × 6.93 = 6.58 ns, so a 350 µs record takes ≈ 53 k steps (was ≈ 98 k).
- **Per run:** ≈ 53 k × 33.2 M DOFs × 1.35 ns ≈ 40 min on the 3060 Ti; ≈ 5.3 min on an H100 (7.5×, projected).
  This assumes the sparse body operator (next step), so that the PZT costs little.
- **Body size:** ≈ 15 k DOFs for a full actuator disk and ≈ 10 k for a receiver (one in-rim ring). That is still too
  large for dense blocks, so the sparse operator is still needed.
