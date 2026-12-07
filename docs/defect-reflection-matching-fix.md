# Fine-defect symmetry matching correction

## Confirmed cause

The H100 job passed physical stability screening for both spatial meshes, then
stopped in `mass_preflight` when `reflection_blocks` grouped coordinates for
the fine defect patch. Neither plate propagation had begun. The pod was not
stopped or restarted by the agent.

The old code used `round(abs(x-center), 13)` as an exact dictionary key. On the
30-mm defect at (0.25, 0.25) m, valid mirrored points near a decimal half-bin
had differences of only 6.21e-17 m. They rounded into different bins, splitting
one four-node orbit into two incomplete pairs. This is a grouping error, not
a missing physical node or evidence of unstable integration.

The issue was independently reproduced locally with the actual Q2 defect
atlas, 1.50-mm recess depth and fine thickness planes. It also reproduces in
the exact full-layout geometry: 28 bad rounded groups occur at the fine defect
over its height levels; coarse and PZT contact geometries have none.
No RunPod access or full-plate transient was used for the correction.

## Correction

`defect_reflection_orbits.py` finds the nearest reflected node rather than
requiring decimal-bin equality. It requires:

- A unique match within 64 machine eps times the coordinate scale (1.42e-14 m
  for this geometry), with no second candidate within twice that tolerance.
- Complete, involutive X/Y permutations that commute.
- The expected orbit size and non-overlapping orbit membership.

Coordinates, mesh connectivity and mass coefficients are never modified.
All four symmetry sectors are retained. Only their coordinate labels change;
the existing block construction, FP64 inverse, orthogonality check and strict
1e-10 inverse-energy bound remain unchanged. Missing partners, duplicate
nodes, ambiguous geometry and materially asymmetric normalized mass operators
still fail closed. Legacy behavior remains explicitly selectable with
`reflection_blocks(..., orbit_matching='rounded-reference')`.

The same default function is used by the CPU preflight and GPU factor
constructors, including the fused projection adapter. CUDA kernels, time
updates, stability logic and scientific recording were not changed.

## Local verification

Independent 35-mm mass-only components were built at (0.0175, 0.0175),
(0.15, 0.25), (0.35, 0.25), plus the 30-mm recess at (0.25, 0.25) m.
All use the finalized fine subdivision/thickness grids. Twelve local factors
passed reconstruction against independent sparse LU inverses. The maximum
factor relative discrepancy was 5.67e-14. Their original inverse-energy
certificates remained below 1e-10, without changing a threshold.

Complete consistent-mass actions, after replacing all local factor solves:

| Component | Scalar DOFs | Relative mass-solve difference |
|---|---:|---:|
| Origin-offset PZT reference | 31,165 | 1.16e-15 |
| PZT at (0.15, 0.25) m | 31,165 | 1.06e-14 |
| PZT at (0.35, 0.25) m | 31,165 | 1.39e-14 |
| Defect at (0.25, 0.25) m | 13,779 | 2.38e-14 |

Raw measurements are archived under `docs/evidence/defect-reflection-fix`;
rounded table values should be read with those machine-readable receipts.
These are mass-operation discrepancies, not newly measured full-transient
voltage errors. No full-plate accuracy or H100 performance is newly claimed.

The full coarse/fine meshes were generated for **geometry-only** matching:
430,211 / 1,350,051 host nodes. Every PZT/defect contact-square node set passed
the corrected matching checks. No full plate K/M was assembled, no time state
was created, and no wave propagation was performed in that check.

Regression tests include the exact observed floating-point coordinates,
translated/permuted node order, missing/duplicate nodes and a genuinely
asymmetric normalized mass operator. The complete focused regression suite
and extracted-package results are recorded separately.

## Preservation and execution status

The old vram-001 package/commit 8ed3b4e remains the fallback archive. The new
package is separate and inactive. Only the coordinate-matching helper in the
existing reflection module changed; packaging/test instructions were updated.
All integrator, physical model, mesh configuration, stability and recording
source hashes remain unchanged. Their current hashes are recorded explicitly.

The two-simulation schedule remains coarse then fine, at 5.952380952 ns and
350 us, with all six reconstructed source frequencies. No remote job was
restarted. Future hardware preparation must use the corrected package in a
new output folder because its source fingerprint differs. Earlier stability
certificates remain mathematically valid when their unchanged geometry,
materials and physical-operator signatures match; no stability check is bypassed.
