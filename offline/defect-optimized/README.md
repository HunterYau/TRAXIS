# Inactive optimized convergence package

Nothing here connects to RunPod, uploads files, starts compute or changes pod
state. The original workflow remains `examples.defect_h100_study`.
The new workflow is `examples.defect_optimized_study`. All launches are manual.
See [the measured report](../../docs/defect-acceleration-v2.md) before choosing
the component-qualified fourth-order candidate versus the LF2 reference.

After manually transferring/extracting the archive on the intended H100:

```bash
cd /workspace/TRAXIS
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_acceleration_v2 tests.test_defect_launch_package
python -m examples.defect_optimized_study --plan --output outputs/defect-optimized-study
python -u -m examples.defect_optimized_study --prepare --output outputs/defect-optimized-study
```

These commands perform **zero plate time steps**. Preparation constructs both
actual layouts, verifies the scalar mass identities, certifies/caches the fixed
mass inverses, checks each mesh's stability and checks memory budgets. It never
changes an unacceptable step. Linux ABI/workspaces and actual allocation must
pass on the destination; they have not been tested remotely during development.

Only when manually choosing to start both convergence runs:

```bash
python -u -m examples.defect_optimized_study --execute-full-plate --output outputs/defect-optimized-study 2>&1 | tee -a outputs/defect-optimized-study/console.log
```

Repeat the identical command to resume. Completed meshes are checksum-verified
and skipped; interrupted meshes resume committed states and HDF5 blocks. No
automatic third mesh, intact run or time-step refinement is scheduled. Results
and failed attempts remain in this study folder. Nothing stops/pauses the pod.

For an LF2 reference with the new mass/readout optimizations, use a **separate**
output folder and add this option to all plan/prepare/execute commands:

```bash
--config configs/research/defect-h100-optimized-lf2-reference.json
```

The packed-tensor and Chebyshev configs are explicitly experimental alternatives,
not additional scheduled runs. Do not append them to the two-run study.

Postprocessing-only recovery (no propagation):

```bash
python -m examples.defect_optimized_study --postprocess --output outputs/defect-optimized-study
```

PowerShell status console, substituting the current direct SSH endpoint:

```powershell
ssh -p <PORT> -i "$HOME\.ssh\id_ed25519" root@<HOST> "tail -F /workspace/TRAXIS/outputs/defect-optimized-study/console.log"
```

Manual verified download, preserving remote data and pod state:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\offline\defect-h100\download-results.ps1 -PodHost <HOST> -Port <PORT> -RemoteDirectory /workspace/TRAXIS/outputs/defect-optimized-study -Destination "<EXTERNAL_DRIVE>\TRAXIS Outputs"
```

Keep every `linear-kernel-blocks` directory beside its HDF5 virtual view. The
study records actual and numerical forcing arrays separately in
`source-signals.npz`; preserve that file for fourth-order reconstruction. Raw
state snapshots are impulse-response fields, not six physical tone bursts.
Only the recorded linear probes support frequency-specific field recovery.
