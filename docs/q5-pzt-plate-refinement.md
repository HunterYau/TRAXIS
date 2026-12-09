# Plate refinement under the PZT (before Step 2)

Code:
- `traxis/rim_patch.py` (new): explicit Q5 slab meshes, rim-aligned O-grid patches, and conforming or
  interpolated Q5 PZT bodies. Coupling is exact, by Schur complement and Woodbury, with no dense host block.
- `tests/test_rim_patch.py`, `tests/test_rim_coupling.py`.
- `examples/q5_rim_refinement.py`. Results in `docs/research-results/q5-rim-refinement/`.

## Setup

**Slab**
- Quarter symmetry: 100 × 100 × 3.175 mm, symmetry planes x = 0 and y = 0.
- Absorbing frame from 50 mm, 50 mm wide.

**PZTs** (NCE51, 3.5 mm radius, 0.2 mm thick, one Q5 layer through the thickness)
- Quarter actuator at the origin, driven by a 1 V impulse.
- Half receiver at (20 mm, 0), open circuit.

**Probes and run**
- Launched S0 = (u_y top + u_y bottom)/2 and A0 = (u_z top + u_z bottom)/2 on the y axis at 15 and 25 mm.
- Common dt 3.25 ns, 27,678 steps.
- Each run: 66–199 s, ≤ 2.1 GB VRAM, ≤ 4.3 GB RAM.
- Each plate's elasticity runs with the existing mapped-GLL CUDA kernel.

**Checks before the study**
- The explicit uniform mesh reproduces the tensor kernel to < 1e-12.
- Patch meshes have exact volume and zero interior residual for linear fields (< 1e-10).
- The new coupling matches `couple_gpu_bodies` to < 1e-9 over 800 steps; energy drift is 5e-16.

**Meshes compared**
- (a) Uniform 2.5 / 1.667 / 1.25 mm, with the PZT tied by surface interpolation.
- (b) 2.5 mm grid plus rim-aligned O-grid patches (element edges on the rim circle, radial grading toward it), PZT
  tied by interpolation: R1–R3, patch half-width 5 / 7.5 / 10 mm.
- (c) Like (b), but the PZT is built on the patch's own in-rim nodes: a **conforming** tie, half-width 5 mm.
  - Actuator: 1 / 2 / 3 rings inside the rim and 1 / 2 / 3 graded rings outside it.
  - Receiver: 1 ring inside the rim at every level (memory), refined outside it like the actuator.

## Results

Phase 2 burst-envelope error. "Judged" means worst over 100–300 kHz outside the 270–285 kHz dip, pointwise, before
the first frame reflection (window end from geometry and analytical group velocity: 14–17 µs for S0, 24–32 µs for A0).
Peak-relative values are in brackets.

| pair | judged | full record | 50 kHz (frame-affected) |
|---|---|---|---|
| U2.5 → U1.667 | 6.58% (3.05%) | 6.15% | 4.9% |
| U1.667 → U1.25 | **0.65%** (0.35%) | 0.65% | 0.6% |
| R1 → R2 | 7.89% | 7.66% | 8.4% |
| R2 → R3 | 1.96% | 1.91% | 2.1% |
| C1 → C2 | **0.95%** (0.48%) | 0.92% | 0.7% |
| C2 → C3 | **0.21%** (0.11%) | 0.21% | 0.1% |
| U1.667 vs C3 | 0.91% (0.52%) | 0.91% | 0.9% |
| U1.25 vs C3 | 1.45% (0.87%) | 1.45% | 1.4% |
| R3 vs C3 | 10.2% | 9.95% | 10.8% |

Phase errors are ≤ 0.13% of a period for every C and U pair except U2.5 (0.5%).

The full-record column uses a 5 µs cosine end taper on every impulse response. Without it, truncated undamped MHz
PZT-body ringing leaked into the band at the record end and inflated full-record values to 8% (diagnosed; no run grows).

**Why the R series is wrong.** The interpolation tie is one-sided, so the PZT face nodes are slaves. When the host face
under the disk is much finer than the PZT face (R3: about 12× more nodes), the PZT is bonded only at its own nodes. The
plate surface between them is free, so the bond weakens as the host refines.
- Without a PZT, the plate meshes agree: R3 and U1.25 match to 0.24% at the probes.
- The gap only appears with the interpolated PZT: R3 differs from C3 by 10%.
- The uniform series shows the same effect, beginning at U1.25: it moves away from C3 (1.45%) once its face is finer
  than the PZT's.

## Conclusion

**Smallest configuration meeting the 1% limit: C2.**
- C2 is a 2.5 mm bulk grid plus a conforming rim-aligned Q5 patch around each PZT: 10 × 10 mm square, two rings inside
  the rim, two rings outside graded 1.5× toward the rim.
- It changes by 0.21% to C3, and C1 → C2 is 0.95%.
- U1.667 is also within 1% of C3 (0.91%), but only because it happens to sit where the interpolation tie's error is
  small. Not recommended.

**Cost of C2**
- Plate: the patches add < 1% of DOFs to the 2.5 mm grid (quarter slab 1.367 M vs 1.333 M), so the full plate is
  ≈ 33.2 M DOFs.
- Time step: plate limit 6.95 ns; coupled limit 3.77 ns (the PZT binds). Run at 3.58 ns: ≈ 98 k steps for 350 µs.
- The conforming PZT body is larger: about 22 k DOFs per full actuator disk, and about 15 k for a receiver with one
  in-rim ring.
  - Dense body blocks would need about 4 GB each, so the full plate needs a sparse body operator (missing).
  - With that, the plate stepping dominates: ≈ 98 k × 33.2 M × 1.35 ns ≈ 73 min per run on the 3060 Ti, and ≈ 10 min
    on an H100 (7.5×, projected).
- Limitation: receiver in-rim refinement was not varied, for memory. Its reception error is the reciprocal of the
  actuator's transmission error, which converged.
