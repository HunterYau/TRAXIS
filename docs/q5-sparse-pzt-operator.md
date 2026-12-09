# Sparse conforming PZT body operator (Q5 × Q3)

Code: `traxis/sparse_pzt.py` (new), `tests/test_sparse_pzt.py`, `examples/q5_sparse_pzt_check.py`.
Results: `docs/research-results/q5-rim-refinement/sparse_pzt.json`.

## Method
- **Tie:** conforming, so it is an index map. The body's bonded-face DOFs are host DOFs, and symmetry DOFs are removed.
- **Stiffness:** f = K_uu u + B_ui D_ii⁻¹ B_uiᵀ u + Σ_open g (g·u)/C. This is the same electrode-condensed operator
  as `electrode_port`, applied without forming it. D_ii⁻¹ (interior potential) is applied by Jacobi CG.
- **Mass:** (D_host + M_body) a = r on the body DOFs only, by Jacobi CG. Host DOFs elsewhere stay diagonal.
- **CG iterations:** fixed at setup, to a 1e-15 relative residual on random right-hand sides, × 1.25 + 2. That gives
  50 potential and 64 mass iterations, and no host synchronisation inside the time loop.
- **GPU implementation:**
  - all bodies form one block-diagonal system;
  - CSR matrices use warp-per-row kernels with the dot product fused in, scalars stay on the device, and each
    operator is one CUDA graph (cuSPARSE and cuBLAS are unavailable here);
  - the CPU backend (scipy) runs the same algorithm.
- **Not stored:** dense per-disk blocks.

## Verification (C2 quarter slab, Q5 × Q3 bodies, 1.37 M host DOFs, dt 6.59 ns)

| check | result |
|---|---|
| sparse GPU vs current dense Schur/Woodbury coupling, 3000 steps (max diff / max signal) | disp **7.3e-14**, voltage **2.9e-14** (limit 1e-9) |
| stable step, sparse vs dense (power iteration) | 6.933 ns vs 6.933 ns |
| energy drift, 4000 steps, frame damping off | **1.1e-14** relative |
| CPU vs GPU, 300 steps (max diff / max signal) | disp 6.1e-15 (1.7e-27 m), voltage 1.1e-14 (7.6e-22 V) |
| unit test: sparse operators vs dense body (stiffness, mass solve, g, C, CPU and GPU) | ≤ 1e-10 |

Quarter slab per step:
- dense coupling: 3.8 ms;
- sparse GPU: 6.4 ms;
- sparse CPU bodies: 77 ms (validation only).

Peak use: 1.1 GB device, 2.1 GB RSS.

## Full disks (standalone, 3060 Ti)

| body | DOFs | sparse operator memory | equivalent dense blocks | operator step (stiffness + mass solve + voltage) |
|---|---|---|---|---|
| full actuator, C2 patch (2 in-rim rings) | 14,892 | 209 MB | ≈ 7.1 GB | 7.5 ms |
| full receiver, 1 in-rim ring | 10,092 | 140 MB | ≈ 3.3 GB | 5.4 ms |
| full receiver, 2 in-rim rings | 14,892 | 209 MB | ≈ 7.1 GB | 7.5–9.5 ms |
| actuator + receiver (2 rings), one group | 29,784 | **418 MB** | — | **14.2 ms** |

The operator is bound by memory bandwidth: each mass-CG iteration re-reads the consistent body mass, 34 MB per disk.

## Projected full plate (C2 patches, Q5 × Q3 PZTs, 2.5 mm, 33.2 M DOFs, dt 6.58 ns → 53.2 k steps per 350 µs)

| | 3060 Ti | H100 (7.5× bandwidth, projected) |
|---|---|---|
| device memory | ≈ 3.5 GB plate + 0.42 GB PZTs ≈ **3.9 GB** | same |
| per step | 44.8 ms plate + 14.2 ms PZTs = 59 ms | 6.0 + 1.9 = 7.9 ms |
| per run | **≈ 52 min** (PZTs +32%) | **≈ 7 min** |

Possible later speed-up (not built): a matrix-free sum-factorised body mass would avoid re-reading the 34 MB CSR
mass in every CG iteration.
