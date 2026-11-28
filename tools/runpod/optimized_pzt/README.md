# Full-plate optimized PZT convergence on H100 PCIe

## Current requested default: two fixed-step runs with the theoretical cutoff

The user-requested schedule is now `outputs/simulation-runs/optimized-pzt-cutoff-001`, using `configs/optimized-pzt-theoretical-cutoff.json`:

1. Q2 PZT 6/64/1 at 9.4 ns coarse / 4.7 ns fine.
2. Q2 PZT 8/64/1 at the same 9.4 ns coarse / 4.7 ns fine.

There is one broadband propagation per mesh, all six frequencies, stability screening at **4.0**, no automatic step changes and no smaller-step verification passes. A detected score at/above 4, a negative mode, or an unresolved check halts the scheduler and reports the reason. Numerical acceptance is not mislabeled as a rigorous global certificate. Temporal accuracy remains unverified. See [the checker review](../../../docs/theoretical-stability-review.md).

The unchecked `configs/optimized-pzt-fixed-step.json` and its prepared outputs remain selectable references. The old 3.8 checker and verified-convergence configuration are also preserved.

`setup.sh`, `run.sh` and the launcher's default root now select this fixed-step queue. Preparing or packaging it does not run it. For a future explicit launch, after transferring the matching new package:

```bash
export TRAXIS_STUDY_ROOT=outputs/simulation-runs/optimized-pzt-cutoff-001
bash tools/runpod/optimized_pzt/run.sh
```

The sections below describe the retained **verified-convergence alternatives**, which require their explicitly selected settings/root.

This directory contains an actual full-size executor and prepared study queue, not the earlier component-only fourth-order package. Preparation is offline. Nothing here calls a pod start, stop, pause, terminate or release API.

Target: Linux x86_64, CPython 3.12, H100 PCIe with 80 GB VRAM and 251 GB allocated host RAM. Use the pinned CuPy 14.2.0/CUDA 12.9 stack in a separate virtual environment. A CUDA-13-capable driver can load the pinned CUDA-12 runtime; the preflight verifies the runtime, driver and native cuSPARSE library identity instead of mixing libraries from different environments.

The full report, measured component accuracy, limitations and conditional runtime table are in [docs/optimized-full-plate-pzt-convergence.md](../../../docs/optimized-full-plate-pzt-convergence.md).

## Offline preparation (already performed)

From this branch/worktree:

```powershell
python -m examples.optimized_pzt_convergence --prepare --settings configs/optimized-pzt-convergence.json --root outputs/simulation-runs/optimized-pzt-lts-002
python -m examples.optimized_pzt_convergence --prepare --settings configs/optimized-pzt-convergence.json --root outputs/simulation-runs/optimized-pzt-methods-002 --profiles exact-lts plain4 cheb4
python tools/runpod/optimized_pzt/preflight.py --root outputs/simulation-runs/optimized-pzt-methods-002
python tools/runpod/optimized_pzt/prepare.py --roots outputs/simulation-runs/optimized-pzt-lts-002 outputs/simulation-runs/optimized-pzt-methods-002 --destination outputs/runpod-transfer/optimized-pzt-full-001
```

The destination must be new; existing data is not overwritten. Source/config hashes are frozen into each plan. `SCHEDULE.txt` explicitly lists every mesh, profile, possible temporal level, step size and step count. The exact-only queue runs the 6-ring mesh then 8-ring mesh. The comparison queue runs exact LTS on both meshes first, plain fourth order on both, then Chebyshev fourth order on both. It automatically stops refining time once two successive comparisons pass; it skips failed stability choices without propagating them. All six frequencies are reconstructed from each single broadband propagation.

Use **one queue**, not both: exact-lts is already included in the methods queue. The exact-only queue is supplied as the conservative default option. No full-system validation is claimed by the metadata preflight.

## Transfer into an isolated directory (future explicit execution)

Replace HOST/PORT/KEY with the current pod's **direct TCP** SSH details. Establish and verify its SSH host fingerprint first. Do not disable host-key verification. Keep any existing checkout/results in their current location.

```powershell
scp -P PORT -i KEY "outputs/runpod-transfer/optimized-pzt-full-001/traxis-optimized-pzt-full.tar.gz" root@HOST:/workspace/
scp -P PORT -i KEY "outputs/runpod-transfer/optimized-pzt-full-001/SHA256SUMS" root@HOST:/workspace/
ssh -p PORT -i KEY root@HOST
```

Inside the already authorized pod:

```bash
cd /workspace
sha256sum -c SHA256SUMS
mkdir traxis-optimized-pzt-001
tar -xzf traxis-optimized-pzt-full.tar.gz -C traxis-optimized-pzt-001
cd traxis-optimized-pzt-001/TRAXIS
export TRAXIS_STUDY_ROOT=outputs/simulation-runs/optimized-pzt-lts-002
bash tools/runpod/optimized_pzt/setup.sh
```

`setup.sh` installs dependencies into `.venv-runpod` and performs tiny GPU ABI/graph and allocation checks. It does not launch the study. If Python 3.12 is unavailable, install/use an appropriate Python 3.12 pod environment rather than changing the version or using a different CuPy wheel silently. No full matrices are assembled by this preflight.

Optional small GPU wiring test, still not a production plate:

```bash
.venv-runpod/bin/python -m examples.optimized_pzt_integration_check --output outputs/optimized-pzt-pod-component-check-001
```

## Explicit full-study launch (not executed during preparation)

For the exact-only default:

```bash
export TRAXIS_STUDY_ROOT=outputs/simulation-runs/optimized-pzt-lts-002
bash tools/runpod/optimized_pzt/run.sh
```

Alternatively, to compare all three prepared methods:

```bash
export TRAXIS_STUDY_ROOT=outputs/simulation-runs/optimized-pzt-methods-002
bash tools/runpod/optimized_pzt/run.sh
```

The launcher detaches the scheduler, so closing SSH/Codex does not stop it. It refuses to start a duplicate live queue. No simulation is launched merely by unpacking or setting up the environment. Reissue the same launch command to recover a terminated queue from its verified completed stages/checkpoints. A finished queue returns using its recorded results. To reuse explicitly compatible older results, append:

```bash
bash tools/runpod/optimized_pzt/run.sh --reuse /workspace/OLDER/TRAXIS/outputs/simulation-runs/OLD_RUN
```

An older result is never accepted solely because its filename or ring count matches. Exact hashes, waveform/time-grid compatibility and physical settings are checked. Incompatible data stays historical. Reference execution is also selectable by preparing a new plan with `--profiles reference-lts`; its original step-count limit and restart limitations remain intact.

`plain4`/`cheb4` remain experimental. The prepared queue verifies their stability and time convergence and then compares each against the converged same-mesh exact-LTS trace. No experiment may certify spatial convergence using an unresolved temporal reference. The advanced `cheb4-large` profile is not in the supplied queue.

## Progress in PowerShell

This command does not require a locally signed `.ps1` script:

```powershell
ssh -t -p PORT -i KEY root@HOST "tail -n 40 -F /workspace/traxis-optimized-pzt-001/TRAXIS/outputs/simulation-runs/optimized-pzt-lts-002/scheduler.log"
```

For the comparison queue, replace `optimized-pzt-lts-002` with `optimized-pzt-methods-002`. The log prints profile, mesh, initialization/stability/propagation phase, step, percentage, elapsed simulation time, total stopwatch, ETA and sampled memory. It prints all frequency/channel comparison metrics as they become available. ETA is unavailable before measurable propagation throughput exists.

Status without continuous log output:

```bash
.venv-runpod/bin/python tools/runpod/optimized_pzt/remote.py status --root outputs/simulation-runs/optimized-pzt-lts-002
```

## Automatic download to this computer

Start this watcher locally after launch and leave it running. Replace the output directory with the desired external-drive folder and use a known-hosts file containing the verified pod host key. The watcher retries connection errors, waits for a terminal study status, downloads a consistent archive and verifies the archive and every extracted file. It leaves the pod running. It requires direct TCP SSH/SCP, not the restricted SSH gateway.

```powershell
python tools/runpod/optimized_pzt/remote.py watch --host HOST --port PORT --key "C:/Users/bobty/.ssh/id_ed25519" --known-hosts "C:/Users/bobty/.ssh/known_hosts" --remote-project /workspace/traxis-optimized-pzt-001/TRAXIS --remote-root outputs/simulation-runs/optimized-pzt-lts-002 --output "E:/TRAXIS outputs/optimized-pzt-convergence"
```

Use the methods root if that queue was selected. Export/download reuses the existing verified transport helper, so its archive/download subfolder names retain the `fourth-order` prefix; the contents are the complete selected full-plate study. This does not change result identities or overwrite older downloads.

Keep the PC awake and watcher alive for automatic transfer. If the process/pod is forcibly killed before it records a terminal status, relaunch the same queue to resume; the watcher does not infer that incomplete data is complete. No pod will be stopped automatically, including after successful download or failure.

## Saved outputs

- `plan.json`, `SCHEDULE.txt`, `execution-options.json`: exact prepared source/configuration and verification policy.
- `status.json`, `console.log`, `scheduler.log`: live progress, stopwatches and failures.
- `PROFILE/MESH/build.json`, `resources.json`: initialization cost, operator equivalence, stability bound and sampled host peak.
- `PROFILE/MESH/time-level-N`: checkpoint generations, kernel/direct term, per-frequency FP64 voltages, stability receipt, solver configuration, temporal comparisons and plots.
- `PROFILE/spatial-comparison`, `spatial-results.json`: all six frequencies, four channels, both convergence thresholds and arrival reliability.
- Root `all-comparisons.csv`, `spatial-results.csv`, `runtimes-and-memory.csv`, `mesh-resource-peaks.csv`, `all-results.json`, `COLLECTIVE-RESULTS.txt`: collective records, including unsuccessful stages. Completed stages with valid receipts are not rerun.

The workflow selects a temporally checked trace, not an optimal PZT mesh. No physical parameter fitting, phase alignment, gain fitting, mesh reduction or precision reduction is used to improve convergence scores.
