# DSM Stage 3 protocol: shared mesh, mesh match, direct reference runs

Written 2026-12-20 before any Stage 3 run.

## Shared mesh
`traxis/dsm_plate.build_mesh` with the Stage 1 layout: 500 × 500 × 3.175 mm, the 8 PZTs, recess patches A (180,300) and
B (300,150) mm (40 × 2 mm, P 25 mm, n_in 4, n_out 6), and a flat layer interface at z = 2 mm. Every Stage 3 and Stage 6
run uses this one mesh:
- healthy: all elements kept;
- single: B's elements dropped;
- two: A's and B's elements dropped.

## Mesh-match check (pass needed before any run)
Three independent builds (healthy, single, two; transmitter P1), compared as in Stage A section 2:
1. Node coordinates and numbering, the element list and the per-recess flags are bitwise identical in all three.
2. Healthy drops no element. Single drops exactly B's flagged elements. Two drops exactly A's ∪ B's.
3. For each recess: the flagged set equals the geometric test (element centroid within R of the centre, below the floor);
   all flagged nodes lie inside the cylinder (r ≤ R(1+1e-9), z ≤ depth(1+1e-12)); removed volume = πR²·depth within 1e-6
   relative.
4. Constraints differ only on the inert nodes of the dropped elements. The healthy build has no inert node.
5. PZT bodies (K, M, B, D, C, g, gmap, tied, capacitance, electrical) and the bond are bitwise identical.
6. The configs differ only in `removed` / `defect`.
7. **For the symmetry rotation (Stage 4f, reported here):** shared healthy mesh vs the same plate without recess patches.
   Outside the two patch squares, nodes must match to ≤ 1e-12 m, and the number of such nodes is reported.

## Direct runs
- Dataset profile (CD, dt0 = 4.61186 ns), unit impulse of 1 V on the transmitter at step 0, 97,575 steps (450 µs).
- Every other PZT is open.
- Runs: transmitters P1 and P2 × {single (B), two (A+B)}, 4 runs, each in a fresh process.
- Projected 48 min each (Stage 1), so none exceeds 2 h.
- Before each run: RAM available ≥ 6.1 + 1.5 GB, swap < 4 GB, C: free ≥ 11 GB, GPU idle apart from the display.
- Saved per run in `outputs/dsm/stage3/<run>/records.npz`:
  - all 8 PZT voltages in P order;
  - dt, energy samples;
  - metadata: config, solver metadata, hashes, capacitances, git commit, resources.
- Manifest with SHA256 in `docs/research-results/dsm/stage3/manifest.json`.

## Run acceptance (records)
- Voltages finite.
- Max CG residual ≤ 1e-12.
- Energy criterion `stability_v2` (Decision 4: non-increasing energy samples every 960 steps, end below halfway) passes.
- If a run fails these, it is not used, and the cause is reported (STOP if it is a solver error).
