# Deep launch-path integrity audit

Branch: `research/defect-vram-tradeoffs`. Reference commit: `eae62aa`.
This audit follows the separately documented reflection-matching correction.
All work was local. No RunPod operations or full-plate time steps were run.

## Confirmed defects and corrections

| Finding | Evidence / consequence | Correction |
| --- | --- | --- |
| Nonfinite stability bound or temporal-receipt step | NaN made an ordinary comparison false and could be accepted. Reproduced before correction. | Require positive finite values in both acceptance entry points. Original finite-data cutoff, inverse-error allowance and no-halving policy remain. |
| Preparation row count/order was not checked | `zip` silently truncates; a damaged one-row receipt could represent a two-run schedule. | Require the exact ordered coarse/fine rows and SHA-256 checksums of their preparation records before execution. |
| Saved time grid could contradict configuration | Execution used `N` and `H_s` from preparation. Configuration equality alone did not verify these separate fields. | Require the saved grid to equal the configured grid; complete-preparation reuse also checks material and temporal-receipt fingerprints. |
| Checkpoint buffers and metadata were incompletely validated | Damaged shapes, step counts, elapsed time or nonfinite states could be restored; an invalid new state could replace a good checkpoint. | Validate FP64, dimensions, finite values, identity and progress before restoring or atomically publishing. Preserve the previous checkpoint if validation fails. |
| HDF5 virtual sources could disagree with the index | A valid replacement block in the index hid a missing block actually referenced by the virtual dataset. HDF5 silently read zeros. Reproduced with arbitrary numeric data. | Check the actual virtual-source paths, dataset names, selections and extents against the index, then check block existence, shapes and FP64 precision. Preserve valid clipped-prefix resume and monolithic reference recordings. |
| Recorder failure could leave its writer thread alive | `close()` raised during `flush()` before sending the shutdown sentinel. | Shut down and join in `finally`; make close idempotent and reject writes after closure. Writer failures remain errors. |
| Interrupted preparation repeated completed work | A coarse checkpoint was written but never used by preparation. | Opt-in verified preparation recovery for the VRAM workflow. Reuse only the same code/configuration/material/grid, intact source archive and intact mesh archive. Never repeat completed coarse assembly/screening on a compatible resume. |
| Runtime stiffness memory forecast omitted scratch | The sum-factor implementation owns two 12-field buffers absent from its constructor's memory estimate. | Include all 24 FP64 scratch fields (192 bytes per auxiliary background node); retain existing budgets and actual-free-memory checks. Allocation and arithmetic are unchanged. |

The original rounded reflection implementation remains an optional reference.
The checked reflection fix from `eae62aa` remains active. Its reproduced failure,
actual-layout geometry checks and mass-equivalence evidence are in
[the earlier report](defect-reflection-matching-fix.md).

## Review scope and preservation

Inspected the active VRAM entry point and its regional scheduler; source archives;
stability acceptance and controlled inverse allowance; structured mechanical,
mass and electrical backend selection; checkpoint/restart; asynchronous HDF5
writer and virtual views; reconstruction/postprocessing dispatch; and device
memory forecasts. The changes above address confirmed failure/recovery defects.
No additional physical-equation or active GPU recurrence error was confirmed.
This is not a claim that the entire historical repository is error-free.

The audit deliberately does not change mesh resolution, physical parameters,
consistent mass, electrode equations, interface coupling, broadband sources,
integration coefficients, precision, scientific sample rates or thresholds.
The two meshes, two PZTs, six frequencies and 350-us duration remain configured.
The step remains `350e-6 / 58800 = 5.952380952... ns`, plain fourth order,
with the existing physical spectral bound and actual inverse-error allowance.
There is no automatic step halving, extra simulation, or pod action.

[Preservation evidence](evidence/defect-deep-launch-audit/preservation.json)
records SHA-256 comparisons of unchanged complete files against `eae62aa`, plus
syntax-tree hashes for the numerical portions of files requiring guard or I/O
changes. These include the fourth-order operator class and CUDA source, both
propagation loops and per-step methods, structured stiffness kernels/actions,
and stability-bound construction. Whole-file hashes are **not** asserted equal
for files whose validation or recording code was intentionally corrected.

Existing exact tensor mass inversion, local sparse PZT operations, fused
reflection projections, structured stiffness, resident dielectric calculations,
native graph execution and GPU reconstruction remain selected. No optimization
was disabled or replaced by a slower fallback during this audit.

## Local numerical evidence

- **94 regression tests passed**, including 12 new integrity/recovery tests.
- An independent 6-mm preparation test injects a failure before fine assembly,
  reuses completed coarse preparation, assembles fine, then reuses the complete
  preparation exactly. It advances **zero** time steps.
- The existing independent 6-mm, 512-step GPU recording test passed graph
  execution, interruption/restart, HDF5 recording and six-frequency field/charge
  reconstruction. Restart state, voltage and recorded fields agree **bitwise**
  with uninterrupted execution (reported relative errors all zero).
- On that component, GPU-versus-CPU reconstructed displacement error was at
  most `1.11e-15` relative, velocity `5.47e-14`, and electrode charge `2.86e-16`.
  The separate six-frequency direct charge check was at most `2.96e-16` relative.
  These are equivalence errors on a bounded component, not plate convergence.
- A purely numeric checkpoint-size test used 4,114,125 DOFs, 58,801 voltage
  samples and two ports: 66,766,892 bytes. Added finite/shape validation took
  a local median **5.58 ms** across five repetitions. At a 180-s checkpoint
  interval this is about **0.0031%** of elapsed time. No additional GPU transfer
  or operator application is introduced. This does not measure H100 runtime.

Raw receipts are in [the evidence directory](evidence/defect-deep-launch-audit).
The small GPU test outputs are not full-plate scientific results. Existing
recordings and previous packages are retained.

## Package and remaining limits

The new offline `vram-003` archive includes the corrections, tests and evidence.
The `vram-001` and `vram-002` archives remain fallbacks. See
[manual commands](../offline/defect-vram/README.md). The updated package is
inactive; it has not been uploaded or executed on RunPod.

Use a fresh production output directory for this changed source fingerprint.
Verified preparation/checkpoint recovery applies within a matching version;
these guards do not silently authorize mixing prior versions or repairing
damaged scientific data. Postprocessing remains separate from propagation.

Actual H100 complete-layout allocations, full-duration temporal qualification,
spatial convergence and plate runtime still require an authorized manual run.
The fixes do not establish those results or revise the earlier conditional
runtime forecasts. A local audit cannot guarantee that no further failure
will occur on a different CUDA environment or the complete model.
