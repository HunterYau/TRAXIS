# Inactive manual regional-operator package

Read [the measured results and limitations](../../docs/defect-regional-performance.md).
This candidate adds exact regular stiffness sum factorization, shared-memory
tensor mass solves, and all-sector fine local mass inverses to `f000aa4`.
The previous structured, targeted and original solvers remain selectable.

No commands are automatically scheduled. Nothing in this workflow connects to,
starts, stops, pauses, resumes or terminates a pod. Manually transfer/extract
the archive on your intended H100 PCIe with 80 GB VRAM and 251 GB host RAM.
From `/workspace/TRAXIS`:

```bash
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_regional_performance tests.test_defect_compact_inverse tests.test_defect_capacitance_mass tests.test_defect_targeted_performance tests.test_defect_acceleration_v2 tests.test_defect_launch_package
python -m examples.defect_regional_study --plan --output outputs/defect-regional-study
python -u -m examples.defect_regional_study --prepare --output outputs/defect-regional-study
```

These commands run **zero plate time steps**. Preparation checks both complete
layouts, unchanged stability limits, actual mass factors, all-sector local
certificates, global mass/stiffness algebra and destination memory forecasts.
Existing valid stability/local inverse caches are reused. It does not halve an
acceptable step or schedule temporal refinement. GPU ABI, native workspaces,
available RAM/VRAM and static equivalence must pass on the destination.

Optional destination component recording/restart check:

```bash
python -m examples.defect_regional_recording_check --cuda-root . --output outputs/destination-regional-component
```

Only the following explicit, manually chosen command propagates the plate:

```bash
python -u -m examples.defect_regional_study --execute-full-plate --output outputs/defect-regional-study 2>&1 | tee -a outputs/defect-regional-study/console.log
```

Exactly two meshes run sequentially, one broadband propagation each, followed
by reconstruction at 50, 100, 150, 200, 250 and 300 kHz. The 350-us duration,
two physical PZTs, defect geometry, physical parameters, time step and
convergence metrics are unchanged. No additional intact, spatial or temporal
simulations are launched. Failure stops this study and records its cause;
it does not stop the pod.

Repeat the identical launch command to resume. Completed checksummed meshes
are skipped. Checkpoints and scientific journals retain finished steps.
Changing source/configuration/backend requires a separate output directory;
old interrupted runs must keep their original package and environment.

Postprocessing only:

```bash
python -m examples.defect_regional_study --postprocess --output outputs/defect-regional-study
```

PowerShell progress console, substituting the actual direct SSH endpoint:

```powershell
ssh -p <PORT> -i "$HOME\.ssh\id_ed25519" root@<HOST> "tail -F /workspace/TRAXIS/outputs/defect-regional-study/console.log"
```

Manual verified download without changing the pod's state:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\offline\defect-h100\download-results.ps1 -PodHost <HOST> -Port <PORT> -RemoteDirectory /workspace/TRAXIS/outputs/defect-regional-study -Destination "<EXTERNAL_DRIVE>\TRAXIS Outputs"
```

The scientific pipeline is unchanged: raw voltage/charge and source arrays,
buffered HDF5 journals, mechanical state snapshots, actual-node probes,
mesh/connectivity metadata, six-frequency field reconstruction, original
waveform/envelope/carrier/arrival metrics, VTK, plots, animations, runtime
breakdowns and resource telemetry. No extra propagation is required for these
figures. Unreliable arrivals keep their original reliability labels.

Selected configuration: `configs/research/defect-h100-regional-two-mesh.json`.
It uses FP64, consistent mass, plain fourth order, 5.9523809523809525 ns,
58,800 steps, shared-memory tensor PCR, exact regular stiffness with physical
patch corrections, coarse local hybrid factors, and fine all-sector factors.
LTS/IMEX experiments, reduced PZTs, reduced thickness and FP32 scratch are
**not enabled**. A local factor that fails its certificate is rejected, not
silently replaced by a different physical model.

The original `examples.defect_structured_study` is the `f000aa4` fallback.
Its configurations and old packages remain unchanged. Full-layout transient
convergence and actual H100 performance remain unverified; component tests
do not establish them. CPU full-layout initialization still requires the cloud
RAM allocation. The large study is not qualified for the local 16-GB computer.
