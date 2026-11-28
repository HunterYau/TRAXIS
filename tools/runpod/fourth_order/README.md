# Fourth-order research transfer: H100 PCIe 80 GB / 251 GB RAM

This is a **component validation and H100 cost-benchmark package**. It includes
the existing stabilized LF2/LTS reference, plain fourth order, published
ME-LTS4, and the new fourth-order Chebyshev filter. It preserves the original
FP64 mechanics, electrical equations, consistent mass and reference solvers.

It is **not a new full-plate propagation runner**. The component's 94 ns step
is not certified for the full plate. The full source tree and existing full-
plate runners are included for reference, but this queue does not launch them.
A full-plate comparison still needs a separate executor and an actual-operator
stability/accuracy check; source transfer alone does not establish that work.

No helper creates, starts, resumes, pauses, stops or terminates a pod. Setup
does not launch the queue. Deployment and execution require explicit commands.

## Compatibility and resources

- Target ceiling: **80,000,000,000 bytes VRAM and 251,000,000,000 bytes host RAM**.
  These are decimal GB; reported allocation may use GiB. The workspace planning
  ceilings are 64 GiB device and 200 GB host, leaving headroom.
- This bounded queue is much smaller: estimated additional peak below 1 GiB
  RAM/VRAM, with at least 2 GiB actual free memory required on each. Prior
  RTX 3060 Ti snapshots used about 68 MB in CuPy's pool, excluding some native
  allocations. Those numbers are not estimates for a full production plate.
- Actual device name, VRAM, cgroup-aware available host RAM, compute capability,
  CUDA driver/runtime, CuPy and the native cuSPARSE ABI are checked before work.
  Never infer host allocation from the GPU model alone.
- Linux x86_64, **CPython 3.12**, **CuPy 14.2.0**, pinned **CUDA 12.9** runtime,
  NVRTC, cuSPARSE, cuBLAS and nvJitLink. A sufficiently new CUDA 13 driver can
  host these CUDA 12 user-space libraries. This preserves the CUDA-12 native
  SpSM bridge. See [CuPy installation](https://docs.cupy.dev/en/stable/install.html).
- The original GPU driver uses a Windows DLL-discovery helper. `entry.py`
  replaces **only that path discovery** in its own child process on Linux.
  It does not replace matrices, quadrature, integration, precision or kernels.
- Two CPU threads are intentional for these small dense component checks.
  No H200 memory, NVLink, additional GPU or shared GPU memory is required.
- H100 runtime remains unmeasured. Expect a small research queue, not a nominal
  plate run; inspect recorded task durations rather than extrapolating H200 or
  RTX timings. No artificial completion-time claim is made.

## Exact execution order

1. Regional GPU single-update timings for the existing and new methods.
2. Separate one-time source-initialization timings.
3. Bounded bonded-component accuracy/stability grid and S0/A0 checks.
4. Accuracy-matched comparison grid.
5. Fourth-order Chebyshev filter grid and boundary checks.
6. Extended Chebyshev grid, including rejected candidates.
7. Six frequencies × S0/A0 checks for the promising candidate.
8. Source-lifting, shared-clock and independent filter-spectrum checks.
9. Small regression tests and collective JSON/CSV/TXT report.

The six frequencies are 50, 100, 150, 200, 250 and 300 kHz. All modes of the
bounded 3D electromechanical component are retained. GPU timing repeatedly
evaluates a fixed-input update; it does not propagate a production plate.

The queue stops its own child on failure, records the failure and leaves the
pod running. Completed tasks have source-identity and file-checksum receipts.
Relaunching skips verified completed tasks. An incomplete small task restarts;
there is no unverified partial-state full-plate resume. Rejected parameter
candidates remain in the results; they are not propagated when the preserved
3.8 acceptance margin fails. Formal instability and margin rejection are
reported separately.

## Upload to an already-running pod

Use a new isolated directory such as `/workspace/traxis-fourth-order-001` on
persistent storage. Upload `traxis-fourth-order-h100.tar.gz` and `SHA256SUMS`
from the prepared local bundle using the current direct TCP SSH endpoint.
Do not overwrite an earlier checkout or output folder.

```powershell
scp -i PATH_TO_KEY -P CURRENT_PORT PATH_TO_BUNDLE/traxis-fourth-order-h100.tar.gz PATH_TO_BUNDLE/SHA256SUMS root@CURRENT_IP:/workspace/traxis-fourth-order-001/
```

Create the destination directory first after verifying the pod's SSH host key.
Do not copy a Windows virtual environment or historical CUDA DLL directory.
The source package includes the needed configuration/material files; external
experimental datasets and old waveform outputs are not required for this queue.

```bash
cd /workspace/traxis-fourth-order-001
sha256sum -c SHA256SUMS
tar -xzf traxis-fourth-order-h100.tar.gz
cd TRAXIS
python3 tools/runpod/fourth_order/preflight.py
bash tools/runpod/fourth_order/setup.sh
```

Setup installs into `.venv-runpod` inside this isolated checkout, checks pinned
packages and the native library identity, and performs a tiny FP64 graph check.
It does not run the study. Use a Linux image with `python3.12` and a driver
supporting CUDA 12.9. A CUDA-13 base image does not change the pinned runtime.

## Explicit launch and text debug console

Only after approval to run the queue:

```bash
bash tools/runpod/fourth_order/run.sh
tail -f outputs/simulation-runs/fourth-order-h100-001/scheduler.log
```

The scheduler detaches from SSH and writes its PID, so closing Codex or the
terminal does not stop it. `console.log` contains structured progress; each
task also has `worker.log`, runtime and completion receipts. Percentage means
research-task progress, **not production plate timestep progress**. Elapsed
time and current task are printed and saved. `RESULTS.txt` holds collective
results; per-frequency/mode JSON and CSV records remain available.

PowerShell text console, with no unsigned `.ps1` script required:

```powershell
ssh -i PATH_TO_KEY -p CURRENT_PORT root@CURRENT_IP "tail -n 50 -f /workspace/traxis-fourth-order-001/TRAXIS/outputs/simulation-runs/fourth-order-h100-001/scheduler.log"
```

## Automatic download to this PC / external drive

Keep this PC awake and this watcher running. Use an existing verified SSH
known-hosts file and the current endpoint; no API key is needed. Replace the
output path with the actual mounted drive location.

```powershell
python tools/runpod/fourth_order/remote.py watch --host CURRENT_IP --port CURRENT_PORT --key PATH_TO_KEY --known-hosts PATH_TO_VERIFIED_KNOWN_HOSTS --remote-project /workspace/traxis-fourth-order-001/TRAXIS --output "E:\TRAXIS Project Outputs\Fourth Order H100"
```

On completion or a recorded failure, the watcher exports, downloads and checks
the archive and every result hash into a new timestamped folder. It does not
overwrite earlier downloads or stop the pod. A disconnected PC can run the
same watcher later. If a scheduler is killed without saving a terminal status,
inspect it before export; missing processes are not assumed to mean success.

## Local preparation checks

```powershell
python tools/runpod/fourth_order/preflight.py
python tools/runpod/fourth_order/study.py
python -m unittest discover -s tests -p test_fourth_runpod_preparation.py
python tools/runpod/fourth_order/prepare.py --destination outputs/runpod-transfer/fourth-order-h100-001
```

These commands validate/print the plan and package source. They do not start a
pod, connect to one, install dependencies locally, or run the queue.
