# Manual targeted convergence package

Read [the measured study](../../docs/defect-targeted-performance.md) first.
This package is inactive. It contains no cloud connection or pod lifecycle code.
The original `defect-h100-optimized-002` archive is the preserved fallback.

After manually transferring and extracting on the intended H100 PCIe 80-GB /
251-GB-RAM machine, from `/workspace/TRAXIS`:

```bash
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_optimized_environment
python -m unittest tests.test_defect_targeted_performance tests.test_defect_acceleration_v2 tests.test_defect_launch_package
python -m examples.defect_targeted_study --plan --output outputs/defect-targeted-study
python -u -m examples.defect_targeted_study --prepare --output outputs/defect-targeted-study
```

These commands perform **zero plate time steps**. Preparation reuses the
unchanged complete-layout assembly, stability/cache and mass certification.
It verifies the additional controlled-inverse stability allowance on both
meshes. Actual destination GPU ABI, native workspaces and memory must pass.
Local component qualification does not replace those hardware-dependent checks.

Only when manually choosing to launch the two production convergence runs:

```bash
python -u -m examples.defect_targeted_study --execute-full-plate --output outputs/defect-targeted-study 2>&1 | tee -a outputs/defect-targeted-study/console.log
```

Repeat exactly that command to resume. Completed meshes are checksum-verified
and skipped. Interrupted states and scientific journals are retained. No third
mesh, intact run or automatic temporal refinement is scheduled. Nothing starts,
stops, pauses or resumes any pod. Original 1% convergence and preferred 0.1%
optimization requirements remain; disagreement does not trigger another run.

Postprocessing-only recovery:

```bash
python -m examples.defect_targeted_study --postprocess --output outputs/defect-targeted-study
```

PowerShell status console, substituting your actual direct SSH endpoint:

```powershell
ssh -p <PORT> -i "$HOME\.ssh\id_ed25519" root@<HOST> "tail -F /workspace/TRAXIS/outputs/defect-targeted-study/console.log"
```

Manual verified result download without changing pod state:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\offline\defect-h100\download-results.ps1 -PodHost <HOST> -Port <PORT> -RemoteDirectory /workspace/TRAXIS/outputs/defect-targeted-study -Destination "<EXTERNAL_DRIVE>\TRAXIS Outputs"
```

Keep all journal blocks, source arrays, checkpoints and mesh metadata together.
Scientific output and postprocessing are the same as the finalized fallback:
six frequencies, raw voltage/envelopes/carrier/arrival metrics, field snapshots,
actual-node probes, HDF5 data, VTK/ParaView, figures, animations and telemetry.
No extra propagation is needed for these outputs.

Default inverse tolerance is 1e-10, FP64 throughout, no new row fusion, no
symmetry/PZT/thickness reduction and no physical mass lumping. The 1e-8 file is
an explicitly experimental alternative, **not another scheduled simulation**:

```bash
--config configs/research/defect-h100-targeted-experimental-1e8.json
```

Use a separate output directory if selecting any different backend. Old
in-progress checkpoints require their original code closure and original
archive. Do not mix them into this new study. Original finalized execution
remains available as `examples.defect_optimized_study`.
