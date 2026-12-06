# Inactive exact GPU throughput candidate

Based on `4b298e4`; old overhead and regional executors/packages are preserved.
Read [measurements, limitations and decisions](../../docs/defect-throughput-qualification.md).
This is an opt-in component-qualified candidate, not a claimed 20–30 minute
plate solver. It retains two meshes, two PZTs, six frequencies, 350 us, FP64,
physical geometry/materials, stability rules, checkpointing and all scientific
recording. No automatic remote execution or pod lifecycle actions exist.

Manual destination: NVIDIA H100 PCIe 80 GB VRAM / 251 GB RAM. From the extracted
TRAXIS directory, after manually transferring the archive:

```bash
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_throughput tests.test_defect_overhead tests.test_defect_regional_performance tests.test_defect_compact_inverse tests.test_defect_capacitance_mass tests.test_defect_targeted_performance tests.test_defect_acceleration_v2 tests.test_defect_launch_package tests.test_fourth_lts_research tests.test_structured_wave_research
```

Manual destination **component/static** qualifications (no plate propagation):

```bash
python -m examples.defect_tensor_layout_check --cuda-root . --output outputs/destination-tensor
python -m examples.defect_reflection_project_check --cuda-root . --output outputs/destination-sectors
python -m examples.defect_throughput_coupled_check --cuda-root . --output outputs/destination-coupled
python -m examples.defect_throughput_fine_check --cuda-root . --output outputs/destination-fine-contact
python -m examples.defect_sparse_lift_fine_check --cuda-root . --output outputs/destination-sparse-lift
python -m examples.defect_hybrid_lift_coupled_check --cuda-root . --output outputs/destination-hybrid-lift
python -m examples.defect_throughput_recording_check --cuda-root . --output outputs/destination-recording
```

The last three are bounded independent components, not shortened versions of
the production plate. Their memory guards must pass. Compare actual destination
stage costs and keep the original overhead profile if this candidate is slower.
Linux checks use the manually configured CUDA environment; Windows local
checks use the existing optional DLL helper. No dependency is installed by a
benchmark. Native cuBLAS/cuSPARSE must match CuPy's loaded CUDA-12 libraries.

Native FP64 GEMM already permits Tensor Core selection on eligible hardware.
If desired, use Nsight on a **component benchmark** to verify which kernels and
math pipelines actually execute. Do not assume FP64 Tensor Core utilization
from a library call name or peak specification. No TensorFloat, FP16, BF16,
fixed-point FP64 emulation or reduced-precision arithmetic is selected.

Inactive production configuration/assembly commands:

```bash
python -m examples.defect_throughput_study --plan --output outputs/defect-throughput-study
python -u -m examples.defect_throughput_study --prepare --output outputs/defect-throughput-study
```

These advance zero plate time steps. Both layouts, actual stability limits,
unchanged 5.952380952-ns step, source archive, mass/stiffness decomposition and
memory forecasts are checked. Acceptable steps are not automatically halved;
above-cutoff or invalid-receipt cases stop before propagation. Existing cache
reuse requires matching numeric/source signatures, not just matching names.

Only this explicit **manual** command advances the two production plates:

```bash
python -u -m examples.defect_throughput_study --execute-full-plate --postprocess-workers 2 --output outputs/defect-throughput-study 2>&1 | tee -a outputs/defect-throughput-study/console.log
```

This command is documented, not scheduled or executed. Exactly two broadband
propagations run sequentially, with the existing completion, checkpoint,
failure, ETA, reconstruction and result-collection behavior. Repeating it
resumes compatible interrupted runs and skips verified completed work. It
never stops/pauses/terminates a pod. Full-plate spatial/temporal accuracy and
H100 performance remain future manual qualifications.

Postprocessing without propagation:

```bash
python -u -m examples.defect_throughput_study --postprocess --postprocess-workers 2 --output outputs/defect-throughput-study
python -m examples.defect_overhead_costs --output outputs/defect-throughput-study
```

The selected candidate enables coalesced recovery for large backgrounds and
fused four-sector projection for eligible fine factors, plus sparse interface
lifts on patches with at least 25,000 scalar interior DOFs. Small patches keep
the dense reference lifts. The new inverse-error enclosure is checked and
used in stability acceptance. Temporary constructor allocations/CPU reference
lifts remain; the memory gain applies to live GPU propagation storage. Asynchronous state
snapshots are separately tested research and **disabled** in the launch config;
the existing HDF5 journal writer remains active. Padded batched GEMM is not
selected. LTS, IMEX, physical/model/mass reduction, mixed precision and alternate
time integration are not silently enabled.

Use the old `examples.defect_overhead_study` and its separate output folder as
the conservative fallback. Configuration alone does not change an executor:
use the intended entry point and inspect `actual_backend.throughput` in the
recorded operator metadata. Never mix output receipts across profiles.

The existing 68-GB VRAM / 210-GB host budgets remain authoritative. Check actual
destination memory, native workspaces and factor fill; production memory has
not been measured here. Reserve at least 100 GB disk as in the parent package.
Preserve the full output directory including raw journals/state snapshots,
source/config metadata, checkpoints, actual resource/runtime reports, HDF5,
NPZ/CSV/TXT/JSON, figures, movies and VTK/PVD. No result is automatically copied
to a local computer; manual transfer remains explicit.
