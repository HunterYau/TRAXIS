# Unified defect solver: inactive H100 convergence package

Prepared on `research/defect-unified-transient`, based on `12e6455`. This package is ready for **manual destination preflight and execution**, subject to the hardware-dependent checks below. No full-plate transient, shortened full-plate transient, network connection to RunPod, or pod operation was performed. Mesh construction and element stability screening of the actual two geometries were static, zero-step calculations.

## Scope and readiness

The conservative recommendation is the existing exact sparse, consistent-mass electromechanical solver with uniform LF2 stepping, native CUDA Graphs, cached triangular solves, and one broadband propagation per spatial mesh. Two defective-plate runs produce all six carrier responses. No extra intact, temporal-refinement, or automatically selected third mesh is scheduled.

This is a prepared convergence experiment, **not a claim that the new full plate already meets 1% accuracy**. Component tests, actual complete-layout contact checks, and sufficient stability certificates passed. Global matrix/factor allocation and SpSM workspace fit must still be checked on the destination. Full-layout temporal error and spatial convergence remain unmeasured. There is no hidden automatic step reduction, mesh reduction, precision change, CPU propagation fallback, or acceptance-threshold relaxation.

All prior implementations remain available. The original 18-by-12-mm scheduler is a component fixture with additional intact/temporal runs; it was not repurposed as a 500-mm production schedule. The new entry point is `examples.defect_h100_study`.

## Existing implementation audit and decisions

| Method | Existing state and evidence | Decision for this package |
|---|---|---|
| Complete coupled defect/PZT assembly | Existing `CompleteDefectivePlate` / `CompleteDefectSolver`; sparse mapped Q2 operators, consistent mass, all physical PZT backreaction | Reused unchanged; active |
| Exact mass inversion | Existing region/leaf factors and identical Cartesian mass batching | Reused unchanged; active; no diagonal lumping |
| Sparse PZT/electrical calculations | Existing dielectric elimination, sparse coupling, identical-body electrical batching | Reused unchanged; active |
| Thickness integration | Existing exact tensor/preintegrated host assembly with Gauss quadrature on mapped Q2 geometry | Reused unchanged; active; no thickness reduction |
| GPU execution | Existing persistent native cuSPARSE factors/descriptors/workspaces, pre-capture analysis, cached solves, memory reuse | Reused unchanged; active; ordinary GPU option retained |
| Broadband reconstruction | Existing discrete time-invariant reconstruction | Reused unchanged; active; one source kernel per mesh at ratio 1 |
| Mass-compatible aluminum LTS | Existing M-orthogonal partition, preserving consistent mass; original LF2(2) recurrence | Available, disabled in the selected schedule: measured component uniform execution was faster and needs half as many broadband phases |
| Degree-6 PZT reduction, 32 modes | Prior frozen 6-mm component passed: voltage bound 0.0638848%, driven charge 0.0927779%; measured step acceleration about 1.35–1.50x | Preserved, excluded from this layout: different 7-mm full-circle bodies and contact/forcing; scalar body sizes 4,005/12,439 exceed the existing guarded 4,000-node basis construction. No unsupported transfer of qualification or removal of guard |
| Narrow thickness reduction | Existing optional degree-7 basis | Preserved, excluded: this host has 5/7 thickness nodes; an 8-function basis cannot reduce it |
| Causal dynamic condensation | Existing transient-compatible rotation, exact in the tested state space | Tested with PZT32: 0.97944x, slightly slower. Preserved, disabled |
| Fused modal substeps | Existing component operator | Disabled: real electrode loading has nonzero host force. Modal-only fusion rejects this loading; nonlocal aluminum mass partition cannot be treated as a nodal modal projector |
| Plain fourth order / fourth-order Chebyshev | Existing experimental component integrators; previous matched-accuracy investigations showed roughly 0.88–1.02x, without a qualified large-layout benefit | Preserved, not silently substituted into the new conservative schedule |
| Earlier aligned/GLL aluminum stencils, specialized matrix-free PZT kernels | Available reference paths, with geometry/mass/operator contracts different from this curved mapped Q2 consistent-mass system | Preserved; not falsely reported as active. A new adapter would need equivalence and performance qualification |

The audit did not uncover a reason to overwrite the successful exact core. All task additions are separate files. `local_time.py`, the complete-layout solver, physical assembly, GPU execution core, existing stability methods, production configurations, and frozen references remain unchanged. See [preservation evidence](evidence/defect-launch-preparation/preservation.json): **1,189 pre-existing files and 64 frozen archives** checked. Git diff of pre-existing tracked files is empty.

The new scheduler explicitly rejects enabling unqualified reductions. Their original research entry points and configuration files remain in the source package. It does not pretend that all suggested methods can profitably be combined.

## Selected physical configuration and execution order

Aluminum: 500 x 500 x 3.175 mm, E=68.9 GPa, Poisson ratio 0.33, density 2700 kg/m3. Free plate boundaries. Central backside circular recess: diameter 30 mm, depth 1.50 mm, remaining floor thickness 1.675 mm. Both spatial meshes subdivide the same parent Q2 curved geometry, including its existing curved-circle approximation; they do not independently refit the circle.

Two 7-mm-diameter, 0.2-mm-thick fully coupled PZTs are the minimum layout: top actuator at (150,250) mm and top open-circuit receiver at (350,250) mm, with the recess on their direct path. The actuator uses the existing ideal voltage-drive boundary condition, 1-V peak parameter, five-cycle Hann-windowed bursts reconstructed at 50, 100, 150, 200, 250, and 300 kHz. No other six absent PZTs are modeled. The material is the existing **NCE51 numerical reference**, not a calibrated STEMINC/salol experiment. Losses, bond assumptions, and material equations are inherited from the exact reference; no unsupported damping or adhesive constants were added.

| Order | Mesh | Host elements / nodes | PZT elements / nodes, each | Joint mechanical DOFs |
|---:|---|---:|---:|---:|
| 1 | coarse, atlas subdivision 4 | 42,688 / 430,211 | 384 / 4,005 | 1,309,857 |
| 2 | fine, atlas subdivision 6 | 143,856 / 1,350,051 | 1,296 / 12,439 | 4,114,125 |

These counts were checked on actual meshes, not inferred from a memory multiplier. Full shared Q2 contact faces match exactly: 801/1,777 trace nodes and 192/432 faces per contact, coordinate mismatch zero, force/displacement work residual below 8e-18 relative. No interpolation tie was introduced.

Host layer boundaries: coarse [0,1.50,3.175] mm; fine [0,0.75,1.50,3.175] mm. PZT boundaries: coarse [0,0.10,0.20] mm; fine [0,0.0666667,0.1333333,0.20] mm. Each layer is Q2 and includes its mid-plane nodes. Nominal exterior element edges are at most 4.0/2.667 mm; patch square edges 4.375/2.917 mm. These are proposed spatial convergence levels, not asserted converged resolutions.

Both runs record **350 microseconds** using the same **1.9936204146730463-ns** step, 175,560 steps, LF2 ratio 1. The 2-ns request is aligned to a common multiple of burst endpoints for all six frequencies. It is not rounded back to a previous 4.7/9.4-ns pair. This smaller common step addresses temporal contamination without scheduling additional full-plate refinement runs.

See [machine-readable schedule](evidence/defect-launch-preparation/execution-schedule.csv) and [configuration](../configs/research/defect-h100-two-mesh.json).

## Stability and temporal accuracy

The original implementations and earlier accept-below-cutoff behavior were preserved. A separate screening adapter accelerates this geometry: complete 81-DOF element pencils use piezoelectric cD stiffness and consistent mass, then a global assembled-energy bound. Rounded shape keys are lookup buckets only. Every reused element is checked against its reference Jacobian, with an explicit perturbation enclosure; reuse is not based on unchecked coordinate rounding. The cache fingerprints actual mesh, materials, and relevant source and checks a payload checksum.

The acceptance rule is **H² lambda_upper < 4**, with eigensolve residual verification and 1e-10 relative numerical padding. Equality or exceedance fails before propagation and is printed/reported. No 0.95 margin, automatic halving, or “close to cutoff” rejection is applied. This sufficient bound need not equal the maximal assembled-system stability limit; it is not interval arithmetic. Stability and temporal accuracy are separate requirements.

| Static measured quantity, local CPU | Coarse | Fine |
|---|---:|---:|
| Sufficient uniform cutoff | 5.5253655 ns | 3.6651247 ns |
| Element contributions checked | 43,072 | 145,152 |
| Unique element pencils | 1,045 | 2,336 |
| Final uncached screen | 7.29 s | 19.75 s |
| Exact cache read | 0.022 s | 0.049 s |
| Largest relative cache enclosure inflation | 1.59e-11 | 2.40e-11 |

All calculations above were static, without global plate-factor assembly or time steps. Maximum local eigen residual was about 3e-15. Selected H is below both cutoffs. Destination checks repeat/reuse only matching certificates and recheck actual allocations.

Analytical discrete-versus-continuous evolution of **all eigenmodes of a physical 6-mm two-PZT component**, over the full 350 us, gave maximum conservative voltage norm estimates of 0.0073024%, 0.0284924%, and 0.0640335% for aligned requests of 1, 2, and 3 ns. Selected 2 ns also gives about 0.067% accumulated 360-kHz single-mode phase discrepancy over 350 us; the 3-ns version would be around 0.15%. The numerical norm bounds cover finite FP64 spectral series, not unbounded eigensystem uncertainty. See [temporal receipt](evidence/defect-launch-preparation/component-temporal.json).

**Limitation:** these checks do not establish a universal full-layout voltage bound near arbitrary charge cancellation. The receipt explicitly states `full_layout_temporal_qualified=false`. Spatial agreement alone must not be described as full temporal validation. The proposed study nevertheless uses the smaller common step, checks stability on both actual meshes, and never schedules hidden H/2 runs.

## Local verification and performance evidence

- **30 tests passed**, zero failures/errors: new package/geometry/cutoff/cache/HDF5/VTK tests, existing complete solver tests, and existing fine-PZT qualification tests. [Test evidence](evidence/defect-launch-preparation/tests.json).
- An extracted source bundle also passed all 11 package tests and its two-run plan independently of the development source directory. A deeply nested Windows extraction initially hit the Windows path-length limit; extraction into a short project-local output directory passed. Use a short destination when inspecting the tarball on Windows; the manual Linux destination is `/workspace/TRAXIS`.
- New component recorder, uninterrupted reference, graceful resume, and interruption immediately after GPU graph submission all produced **zero state and voltage difference**. Independent recorded electrical observation differed by 1.30e-16 relative. These were 512 steps of a 6-mm component, not a shortened full plate. [GPU evidence](evidence/defect-launch-preparation/gpu-recording-check.json).
- Persistent native FP64 SpSM captured and replayed correctly with changed inputs on the local CUDA stack. Ordinary/native existing component voltages agreed at roundoff; existing six-frequency reconstruction discrepancy was at most 2.93e-14 relative.
- Recorded component propagation was 0.4683 s versus 0.4555 s reference in the final run, about **2.8% overhead** with deliberately frequent recording/checkpoint flushes. This is not a production or H100 overhead measurement. Constructor/capture costs are recorded separately; GPU warm-up makes isolated setup comparisons misleading.
- Existing complete two-body component: CPU/native GPU 1.190/0.927 s, 1.28x; uniform GPU 0.857 s versus mass-compatible LTS 0.927 s. Accounting for one versus two broadband phases suggests about **2.16x less kernel-stage cost** for uniform in that component context. This is a conditional whole-bank estimate, not a measured plate gain.
- New combined reduction benchmark: PZT32 0.322004 ms/step; PZT32 plus causal rotation 0.328764 ms/step; **0.97944x**. Rotation action error 7.62e-15; basis setup 0.319 s, rotation setup 0.0038 s. Actual electrode host-force norm fraction 6.47e-5 prevents modal-only fused subcycling. [Combination evidence](evidence/defect-launch-preparation/combination-check.json).
- The entire new preparation path passed on two bounded component layouts (6,453/27,009 DOFs), zero propagation steps. All six derived recordings were rebuilt from saved component kernels without propagation. Independent `meshio` readback verified actual FP64 hex27 VTK fields. Figure/video smoke tests used two copies of the same genuine component record and are labeled **identity-format tests, not convergence evidence**.

There is no measured cumulative full-plate speedup: no allowed test provides it. Existing exact optimizations are already the baseline of this package, so their historical independent factors are not multiplied. The recommendation minimizes unsupported approximation and redundant source banks, rather than asserting a new large combined acceleration.

## Scientific recording and figures

All figures derive from actual recorded state, actual geometry, reconstructed linear outputs, or measured counters. Nothing generates a decorative wavefield. Full-plate figures are generated only after the user runs the two simulations.

### Recorded numerical archive

- Configuration, material/source fingerprints, actual mesh coordinates and hex27 connectivity in compressed NPZ; shared-face contact/stability metadata and DOF counts in JSON.
- Full-rate FP64 receiver voltages and actual nodal displacement probes: up to 25x25 targets in the 50-mm defect region plus 201 propagation-line targets. Targets map to deduplicated **actual mesh nodes**. Their coordinates are archived. This is spatial sampling, not invented sub-element interpolation.
- All electrode generalized charge contributions g.T u, capacitances and boundary-condition metadata. Reconstructed driven charge is C V minus g.T u. Ideal open-circuit receiver net charge is zero by boundary condition; it is not confused with internal piezoelectric charge cancellation.
- State and preceding state for the entire physical mechanical model every 5 simulated us. Constrained layouts archive the free-index map. These are impulse-kernel snapshots, **not automatically six burst snapshots**.
- Bounded 4096-step GPU recording buffers, bounded writer queue, immutable FP64 HDF5 blocks with lossless LZF/shuffle/Fletcher32. Atomic journal/index commits and relative-path HDF5 virtual datasets permit relocation and recovery. Missing block sources are explicitly rejected; HDF5 VDS fill values cannot silently become physical zero data.
- Checkpoints include true synchronized GPU step counters, state, prior state, recording commit position, voltage history, and source/configuration fingerprints. A graph submission interrupted before the CPU counter update was explicitly tested. Completed meshes are skipped only with matching checksums and source manifests.
- Measured initialization, partition, screening, capture, propagation/recording, reconstruction and postprocessing stopwatches. Resource CSV samples GPU name/utilization/memory/temperature/power and process RAM every 5 s. No hardware limits or pod lifecycle are modified.

### Automatic postprocessing

- Six-frequency voltages, coarse/fine overlays, envelopes, differences, FFT amplitude/phase, time-frequency STFT, charge/coupling plots, Pearson metrics, raw/envelope/wiggle relative L2, and arrival differences with reliability flags. No amplitude or timing fit is applied to convergence acceptance. Fine mesh is the numerical comparison reference, not experimental truth.
- Frequency-specific displacement/velocity maps and MP4 animations at the recorded ROI nodes. Linear broadband reconstruction occurs at the original step **before** antialias filtering/downsampling to 125 ns. Velocity is a disclosed finite difference at the original step. Color ranges are shared across meshes. Sparse node sampling and animation frame skipping are disclosed.
- Actual 3-D geometry and mesh detail plots, PZT/defect positions, thickness diagrams and complete ParaView VTK XML geometry. Selected impulse snapshots have unscaled displacement vectors, half-step velocity, Q2 cell-center strain/stress, host elastic/kinetic energy density, and cell-center scaled Jacobian. PVD supplies physical times. Cell-center quality is not advertised as worst-element quality.
- Convergence threshold charts (1% and 0.1%), CSV including arrival errors/reliability, measured resource traces, recorded stability cutoff plots and stage runtime charts. Figures use PNG at 300 dpi and vector PDF/SVG where supported; videos are MP4. NPZ/HDF5/CSV/JSON/VTU/PVD retain underlying machine-readable data.

Not produced without supporting data: pure S0/A0/SH field maps, experimentally measured signals, whole-volume frequency-specific stress fields, PZT electric-energy maps, exact global energy conservation, or a full temporal wavefield outside the sampled ROI. A top-face out-of-plane map is **not** labeled pure A0. Full kernel snapshots permit subsequent actual cross sections and deformation rendering in ParaView, with any Warp By Vector magnification disclosed. Exact global energy requires the assembled operator and is not inferred from sparse cell-center maps.

The pipeline follows professional practice: [VTK XML unstructured grids](https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html), [ParaView vector warping](https://docs.paraview.org/en/v5.10.1/UsersGuide/filteringData.html) and [physical-time animation](https://docs.paraview.org/en/latest/UsersGuide/animation.html), plus [HDF5 chunked lossless datasets](https://docs.h5py.org/en/stable/high/dataset.html) and [virtual dataset indexing](https://docs.h5py.org/en/stable/vds.html). Guided-wave research uses spatial/frequency filtering for mode extraction, which needs adequate sampling and explicit separation; see [Ultrasonics, DOI 10.1016/j.ultras.2010.11.011](https://www.sciencedirect.com/science/article/abs/pii/S0041624X10001812). This package does not infer a modal decomposition from a single voltage or sparse image.

## H100 PCIe estimates: scenarios, not measured destination performance

The target is 80-GB H100 PCIe and 251-GB host RAM, not an H100 SXM or 94-GB NVL. The PCIe variant has about 26 TFLOP/s conventional FP64 and 2 TB/s memory bandwidth ([OEM specification](https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu)). Sparse triangular dependency chains and indirect addressing do not attain peak dense FP64 or Tensor Core throughput. Local RTX 3060 Ti ratios are therefore not applied directly.

| Projection | Coarse | Fine | Two-run propagation |
|---|---:|---:|---:|
| Optimistic: 10/30 ms per step | 0.49 h | 1.46 h | 1.95 h |
| Planning: 35/105 ms per step | 1.71 h | 5.12 h | 6.83 h |
| Conservative: 120/360 ms per step | 5.85 h | 17.56 h | 23.41 h |

These are transparent workload scenarios, not fitted benchmark predictions or confidence intervals. Existing small-component and historical H100 plate timings do not have matching topology, mass factors, time steps, source-bank count or recording. They cannot justify a tight ETA. The fine step-cost multiplier of three approximates the 3.14x DOF growth; triangular fill and preprocessing can make it worse. Actual ETA updates from completed steps, not this table.

Allow roughly 5–30 min per mesh for preparation/initialization in the planning case, 10–40 min for reconstruction/figures, and projected 1–5% propagation recording overhead. Cold allocation or factorization could exceed this. Total study planning: **optimistic 2–3 h; realistic about 8 h; conservative 28–30 h or longer**. These broad estimates are conditional on hardware fit and reasonable factor fill. They are not reasons to schedule additional trials.

| Memory scenario, decimal GB | Coarse | Fine |
|---|---:|---:|
| GPU | 5.9–18.3 | 18.5–57.6 |
| Host RAM | 8.6–36.6 | 27.0–114.8 |

These ranges are accounting scenarios, not measured allocations. The destination preparation records actual sparse factor nonzeros, resident RAM and a conservative SpSM/workspace/reconstruction forecast. Execution checks actual free device memory and uses 68-GB device / 210-GB host budgets. Native workspace allocation must still succeed. No claim of fit follows solely from these estimates.

Uncompressed upper raw probe kernels total about **7.0 GB**; full-state pairs about **6.2 GB** across both meshes. Deduplication/lossless compression may reduce this. Derived ROI fields, voltage data and selected VTK exports add several GB; forecasts do not assume compression ratio. Require at least **50 GB free disk**, preferably a 100-GB persistent working area with headroom. Writer buffering is about 81 MB on device and bounded hundreds of MB on host, plus full-state staging. No full-state transfer occurs every time step. Recording overhead and postprocessing durations remain destination-dependent.

## Failure handling, convergence decisions and result collection

Progress text prints mesh, broadband phase, steps, percent, elapsed time and measured ETA. Errors/interruptions save timestamped failure reports; no failed run is called complete. Same-config relaunch resumes committed checkpoints. Complete checksummed meshes are not repeated. Postprocessing recovery rebuilds missing derived frequency signals/fields from completed kernels, with **zero propagation steps**. Source/config mismatches fail clearly and require a new output folder; old archives are preserved.

After the two meshes, raw waveform, envelope and normalized-wiggle differences are checked at 1% and 0.1%. Arrival values are retained even when unreliable and marked accordingly. Waveform agreement is distinct from fully resolved convergence. No failed/unresolved arrival is silently counted as verified. No third mesh or automatic temporal simulation is launched whether the comparison passes or fails.

Defect-induced voltage comparison reuses saved intact data only when mesh, physical/model configuration, ports, temporal grid and source compatibility match. No compatible new-geometry intact data is currently registered, so this quantity is explicitly unavailable; there is **no additional intact propagation**.

Final `all-results.txt`, `all-results.json`, CSV, figures, recordings and a streamed SHA-256 `results-manifest.json` are organized under one study folder. The supplied download script is **manual only**, preserves remote files, checks downloaded files, and never stops/pauses a pod. Keep every HDF5 block with its index/VDS; copying only the small VDS file loses the data. Automatic remote execution and automatic transfer are intentionally absent under the user's execution restriction.

## Manual launch commands — not executed during preparation

The offline tarball contains source, configurations, evidence, pinned Python 3.12/CUDA-12 dependencies and optional inactive Docker recipe. Linux dependency wheels were resolved in a dry run. Linux installation and actual H100 ABI/allocation checks remain destination-dependent; the 2x2 native SpSM changed-input graph check passed locally. CUDA 13-capable drivers can execute the pinned CUDA-12 user-space stack; do not mix incompatible cuSPARSE/cuBLAS wheel families. [NVIDIA SpSM documentation](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespsm) supports pre-analysis and CUDA Graph use; the existing native bridge is retained.

After the user manually transfers/extracts the archive to `/workspace/TRAXIS`:

```bash
cd /workspace/TRAXIS
python3.12 -m venv /workspace/traxis-env
source /workspace/traxis-env/bin/activate
python -m pip install -r offline/defect-h100/requirements.txt
source offline/defect-h100/env.sh
python -m examples.defect_h100_environment
python -m unittest tests.test_defect_launch_package
python -m examples.defect_h100_study --plan --output outputs/defect-h100-study
python -m examples.defect_h100_study --prepare --output outputs/defect-h100-study
```

The commands above perform no plate propagation. `--prepare` performs actual global assembly on the destination; it may take memory/time and fails safely if budgets are exceeded. Only after the user decides to start the two runs:

```bash
python -u -m examples.defect_h100_study --execute-full-plate --output outputs/defect-h100-study 2>&1 | tee -a outputs/defect-h100-study/console.log
```

Repeat that same manual command to resume. `--ordinary-gpu` selects the existing non-graph GPU path if graph compatibility fails; it does not authorize CPU propagation or alter physics. A derived-data-only retry is:

```bash
python -m examples.defect_h100_study --postprocess --output outputs/defect-h100-study
```

PowerShell debug console, with the user's current direct SSH address substituted:

```powershell
ssh -p <PORT> -i "$HOME\.ssh\id_ed25519" root@<HOST> "tail -F /workspace/TRAXIS/outputs/defect-h100-study/console.log"
```

Manual result copy, from this source folder and with an available Python environment:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\offline\defect-h100\download-results.ps1 -PodHost <HOST> -Port <PORT> -Destination "<EXTERNAL_DRIVE>\TRAXIS Outputs"
```

Execution-policy bypass applies only to that process, not system policy. The script uses direct SSH/SCP; the SSH gateway that does not support SCP is unsuitable. The pod remains running until the user explicitly stops it. No controller, startup hook or remote scheduler was configured.

## Final limitations and recommended interpretation

The package requires no further implementation for the conservative exact two-run experiment. Remaining checks are **destination hardware/library/global allocation verification and the actual scientific convergence results**, not claims already established by local tests. The full-layout temporal guarantee is component-supported but incomplete. If the future mesh comparison exceeds 1%, report it rather than treating the fine mesh as truth or activating another simulation. If reducing runtime further requires promoting component reduction to this different layout, that is a separate qualification task, not a hidden setting in this launch package.
