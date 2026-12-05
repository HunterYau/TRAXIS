# Manual structured-mass convergence package

This is a separate candidate from commit `8084d64`. Read
[the evidence report](../../docs/defect-mass-algorithms.md). The original
`examples.defect_targeted_study` and its archive remain the fallback. Nothing
connects to, starts, stops, uploads to, or otherwise controls a pod.

Manually transfer and extract the new archive, then from `/workspace/TRAXIS`
on the intended H100 PCIe 80-GB / 251-GB-RAM machine:

```bash
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_compact_inverse tests.test_defect_capacitance_mass tests.test_defect_targeted_performance tests.test_defect_acceleration_v2 tests.test_defect_launch_package
python -m examples.defect_structured_study --plan --output outputs/defect-structured-study
python -u -m examples.defect_structured_study --prepare --output outputs/defect-structured-study
```

These steps advance **zero plate time steps**. Preparation performs actual
assembly, original cached stability screening, global mass residual checks,
local mass-inverse certification, and memory forecasting on both meshes.
CPU reference factorizations remain and require substantial initialization RAM.
The old global GPU inverse-preconditioner preparation is bypassed deliberately.
The installed CUDA 12 libraries must be used consistently by CuPy and the
native cuSPARSE/cuBLAS bridges; a newer driver is compatible with that runtime.
Do not substitute a different CuPy/CUDA package without the environment check.

Optional destination-only component check before choosing to propagate:

```bash
python -m examples.defect_structured_recording_check --cuda-root . --output outputs/destination-structured-component
```

The **only** full-plate launch is this explicit manual command:

```bash
python -u -m examples.defect_structured_study --execute-full-plate --output outputs/defect-structured-study 2>&1 | tee -a outputs/defect-structured-study/console.log
```

Repeat exactly the same command to resume. Two spatial meshes run sequentially,
one broadband propagation each, then six frequencies are reconstructed.
Completed checksummed meshes are skipped; interrupted states and scientific
journals are retained. A failed stability or numerical check stops this study
with a saved error. No automatic step halving, extra mesh, intact propagation,
temporal refinement, or pod lifecycle action occurs.

Postprocessing-only recovery:

```bash
python -m examples.defect_structured_study --postprocess --output outputs/defect-structured-study
```

PowerShell debug console, replacing the endpoint placeholders:

```powershell
ssh -p <PORT> -i "$HOME\.ssh\id_ed25519" root@<HOST> "tail -F /workspace/TRAXIS/outputs/defect-structured-study/console.log"
```

Manual verified download to the external drive, without changing pod state:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\offline\defect-h100\download-results.ps1 -PodHost <HOST> -Port <PORT> -RemoteDirectory /workspace/TRAXIS/outputs/defect-structured-study -Destination "<EXTERNAL_DRIVE>\TRAXIS Outputs"
```

Default configuration is `configs/research/defect-h100-structured-two-mesh.json`.
`defect-h100-structured-exact-regional.json` selects bounded dense planar local
inversion instead of the fine local fixed-polynomial inverse. It is a reference
alternative, not an additional scheduled run. Use a different output directory
for a different configuration. Existing in-progress runs require their original
code, environment, configuration and output folder. Do not mix checkpoints.

The scientific pipeline is inherited unchanged: HDF5 journals, actual-node
probes, state snapshots, numerical meshes, raw voltages and electrode charges,
six-frequency reconstruction, waveform/envelope/carrier/arrival metrics,
VTK/ParaView, figures, animations and resource telemetry. No additional wave
propagation is needed to produce these outputs. Full-layout transient accuracy
and H100 speed have not been measured locally and are not asserted by this
package. Destination static equivalence, memory and ABI checks remain required.
