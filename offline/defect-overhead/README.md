# Inactive overhead-optimized regional solver

This package continues `74ea31a`. Read
[the measurements and limitations](../../docs/defect-overhead-performance.md).
The physical configuration, 350-us record, six frequencies, two meshes,
two PZTs, exact regional GPU operators and fourth-order recurrence are unchanged.
No upload, infrastructure connection, pod control or automatic launch is included.

Manually transfer/extract the archive on the intended H100 PCIe (80 GB VRAM,
251 GB RAM). Check destination allocation and available memory. From TRAXIS:

```bash
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_overhead tests.test_defect_regional_performance tests.test_defect_compact_inverse tests.test_defect_capacitance_mass tests.test_defect_targeted_performance tests.test_defect_acceleration_v2 tests.test_defect_launch_package
python -m examples.defect_overhead_study --plan --output outputs/defect-overhead-study
python -u -m examples.defect_overhead_study --prepare --output outputs/defect-overhead-study
```

Preparation advances **zero time steps**. It checks both complete layouts,
unchanged stability criteria, mass and stiffness equivalence, contacts, memory,
sources and recording plans. A permissible time step is accepted unchanged.
Exceeding the threshold or missing temporal qualification stops the study;
no automatic temporal refinement or additional mesh runs are configured.

The ONLY command below that propagates the plates requires manual invocation:

```bash
python -u -m examples.defect_overhead_study --execute-full-plate --postprocess-workers 2 --output outputs/defect-overhead-study 2>&1 | tee -a outputs/defect-overhead-study/console.log
```

Exactly two sequential broadband propagations; all six frequency responses
are reconstructed afterward. Existing checkpoint/ETA/console/HDF5 journaling
and failure recovery remain active. Repeat the identical command to resume;
completed verified runs are skipped. This software never stops a pod.

Postprocessing without propagation, and actual cost collection:

```bash
python -u -m examples.defect_overhead_study --postprocess --postprocess-workers 2 --output outputs/defect-overhead-study
python -m examples.defect_overhead_costs --output outputs/defect-overhead-study
```

Two rendering workers are the measured default. `--postprocess-workers 1`
is the serial fallback; additional workers are selectable but not benchmarked.
Worker count is capped against actual available host RAM. BLAS threads and
worker processes are separate; avoid oversubscribing the destination CPU.

Exact setup caches are under `setup-cache/`: mesh, extrusion forms, assembled
CSR material matrices, local mass lifts and port correction arrays. They use
content/source hashes, atomic receipts and non-pickled FP64/integer arrays.
Corruption fails closed. Cache misses recompute the original formulation.
Local sparse LU factors are not deserialized. Residual, stability and device
equivalence checks are retained. Reuse requires identical numeric inputs and
source closure, not merely equal mesh names. Do not edit cached artifacts.

Allow **at least 100 GB free disk** for this study and exact setup caches;
approximately 2–4 GB coarse and 6–12 GB fine extra cache storage is a projection,
not a measured production size. CPU/RAM, cache I/O and full-layout factor fill
must pass the existing destination guards (68 GB VRAM / 210 GB host budgets).
The previous 4–9 / 8–16 GB peak VRAM projections are unchanged and unverified.

Preserve the entire output tree for scientific archival, including mesh, raw
FP64 journals/snapshots, checkpoint/source metadata, all-results JSON/TXT/CSV,
HDF5 reconstructed fields, PNG/PDF/SVG, MP4 and VTK/PVD. Cache arrays are
regenerable computational data; they are not substitute simulation results.
No automatic copying to a local computer is configured. Manually copy results
after completion; the package performs no remote operations.

The old `examples.defect_regional_study` entry point remains available with
its original preprocessing and postprocessing defaults. Use a separate output
directory for that fallback; do not mix receipts from different code closures.
The previous immutable transfer archive is preserved in the prior worktree.

No full-plate accuracy, stability margin beyond the existing certificate,
actual H100 performance or destination peak memory is established by the
included component tests. Production spatial/temporal qualification remains
a manually initiated future activity.
