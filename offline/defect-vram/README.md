# Inactive resident electrical / GPU reconstruction candidate

Base `9b2d191`; original throughput/overhead/regional code and packages retained.
Read [measurements and limitations](../../docs/defect-vram-tradeoffs.md).
No networking, transfer, provisioning, scheduling or pod lifecycle operation
occurs automatically. Full plate propagation requires an explicit manual command.

Target H100 PCIe 80 GB VRAM / 251 GB RAM. On the **manually prepared destination**,
after manually transferring and extracting the candidate archive:

```bash
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-vram/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_deep_audit tests.test_defect_reflection_matching tests.test_defect_vram tests.test_defect_throughput tests.test_defect_overhead tests.test_defect_regional_performance tests.test_defect_compact_inverse tests.test_defect_capacitance_mass tests.test_defect_targeted_performance tests.test_defect_acceleration_v2 tests.test_defect_launch_package tests.test_fourth_lts_research tests.test_structured_wave_research
```

The requirements file also installs CUDA-12 cuFFT for GPU reconstruction and
cuSOLVER for the optional independent GPU-setup comparison. Native cuBLAS and
cuSPARSE must be from the same CUDA-12 family as CuPy. The existing ABI checks
remain active. The solver never installs dependencies implicitly.

Manual **component-only** destination qualification, executed sequentially:

```bash
python -m examples.defect_vram_electrical_check --cuda-root . --output outputs/destination-electrical
python -m examples.defect_vram_coupled_check --cuda-root . --output outputs/destination-coupled
python -m examples.defect_vram_fine_check --cuda-root . --output outputs/destination-fine-contact
python -m examples.defect_vram_recording_check --cuda-root . --output outputs/destination-recording
python -m examples.defect_vram_io_check --cuda-root . --count 58801 --nodes 826 --columns 64 --output outputs/destination-numeric-io
```

The last command uses arbitrary numeric test data, not simulated plate data.
The others are independent bounded components, not shortened full-plate runs.
Do not perform heavy benchmarks concurrently with other work. Inspect actual
H100 memory, native kernels, electrical/complete-action costs and errors.
The local RHS dispatch rule is not claimed optimal on H100. If it loses its
benefit, retain `examples.defect_throughput_study` with a separate output folder.

The corrected package uses checked reflection permutations instead of rounded
coordinate bins. See [the reproduced fine-defect failure and verification](../../docs/defect-reflection-matching-fix.md).
Its bounded CPU-only check is:

```bash
python -m examples.defect_reflection_matching_check --verify --output outputs/destination-reflection-matching
```

This runs mass-only patches and advances no physical time steps. Use a new
production output directory for the corrected source fingerprint.

The [deep launch-path audit](../../docs/defect-deep-launch-audit.md) adds finite
stability/receipt checks, verified two-case/time-grid receipts, checkpoint
validation, preparation recovery, and recording-view integrity checks. These
do not change physical operators, GPU arithmetic, integration or thresholds.
The separate CPU-only interrupted-preparation test is:

```bash
python -m examples.defect_deep_audit_check --output outputs/destination-preparation-recovery
```

This uses independent 6-mm models and advances zero time steps. Choose a fresh
test output directory. Production `--prepare` now resumes a verified completed
mesh after an interruption, for the same code, configuration and source archive.
It never accepts incomplete preparation as permission to propagate. Preserve
old packages and outputs; use a fresh production output folder for this version.

The aggregate writer also preserves NumPy numeric/boolean scalar types in JSON;
see [completed-run reporting recovery](../../docs/defect-json-reporting-fix.md).
This reporting-only correction can use `--postprocess` on a complete existing
study, without repeating either physical propagation or stability screening.

Optional static dense-axis experiment (disabled in all launch profiles):

```bash
python -m examples.defect_vram_axis_check --cuda-root . --output outputs/destination-dense-axis
```

Manual production planning and assembly-only preparation:

```bash
python -m examples.defect_vram_study --plan --output outputs/defect-vram-study
python -u -m examples.defect_vram_study --prepare --output outputs/defect-vram-study
```

Both advance **zero** plate time steps. The original assembly, exact mass
decomposition, stability checks, temporal receipt, source archive and caches
are reused. The new resident inverse storage is added to memory preflight.
The existing 68-GB device / 210-GB host budgets and actual free-memory checks
remain in force. No acceptable time step is automatically halved.
Unchanged H is 350 us / 58,800 = 5.952380952 ns, plain fourth order.

Only this explicit **manual** command launches the two production propagations:

```bash
python -u -m examples.defect_vram_study --execute-full-plate --postprocess-workers 2 --output outputs/defect-vram-study 2>&1 | tee -a outputs/defect-vram-study/console.log
```

It has not been executed. The two spatial meshes, two physical PZTs, six source
frequencies, 350-us duration, progress/ETA/stopwatch, stability acceptance,
checkpoints, scientific recording and result collection are retained. There
are no automatic extra convergence runs, phase/gain fits, or pod actions.
Interrupted compatible work resumes and verified completed work is skipped.
Full-layout temporal/spatial accuracy and H100 performance are not yet verified.

Postprocessing without propagation:

```bash
python -u -m examples.defect_vram_study --postprocess --postprocess-workers 2 --output outputs/defect-vram-study
python -m examples.defect_overhead_costs --output outputs/defect-vram-study
```

The new entry point selects the resident electrical adapter; adding config
keys to an old executor alone does not enable it. Inspect
`actual_backend.vram_profile`, the electrical backend report and inverse
certificates in operator metadata. Source/config fingerprints prevent mixing
old and new run receipts.

GPU field reconstruction defaults to 64 columns, 4 GiB scratch upper budget,
and a dynamic 40%-of-free-VRAM cap. Host staging is budgeted separately. The
same scientific quantities, derivative/FIR definitions, HDF5/NPZ/CSV/TXT/JSON,
figures, movies and ParaView outputs remain. Quantitative voltage metrics
retain their full sample rate. Preserve all source metadata and raw journals.
Incomplete derived files remain `.partial.h5` and are not accepted as results.

There is no automatic local download or remote execution. Transfer the complete
result directory manually afterward. Reserve the parent's 100 GB scientific
archive disk headroom and check actual assembly/factorization memory before
launch. Local component measurements do not establish a 20-30 minute H100 run.
