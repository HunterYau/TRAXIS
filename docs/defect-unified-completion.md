# Unified defective-plate integration completion

Continues `7100bcf` on `research/defect-unified-transient`. **No full-plate transient, shortened full-plate transient, RunPod operation or dependency installation was performed.** All prior solver implementations, production settings and frozen archives remain unchanged.

## Readiness

The integration blockers are resolved for the supported **conforming Q2, piecewise-extruded 3-D plate/PZT formulation**. `CompleteDefectSolver` joins scalable assembly, verified complete contacts, exact consistent-mass LTS, sparse electromechanics, GPU execution and the broadband/checkpoint/convergence workflow. It is ready to **begin** authorized full-plate spatial and temporal convergence tests. This is not a claim that a full plate has passed those tests, or that every future mesh fits a particular GPU.

The runnable supplied configurations are explicitly labeled **18-by-12-mm integration fixtures** with three physical bodies, not the user's unknown eight-STEMINC layout and not a reconstruction of Wandowski. A separate eight-body layout (six top, two bottom) passed complete assembly/GPU checks. The workflow accepts actual complete-domain Q2 mesh archives and explicit physical port layouts. User hardware positions, bond and loading must not be invented; [the existing hardware plan](../configs/pzt/user-hardware-plan.json) remains unchanged.

## Scalable exact assembly

The separate `ScalableExtrudedOperators` eliminates the original component adapter's fixed node/element cap without removing its guards. It replaces quadratic coordinate searches and the full XY-by-Z discovery table with sorted sparse coordinate keys, and bounds planar COO assembly in batches. Exact mapped Q2/Gauss-6 forms and tensor thickness integration are reused. Global stiffness is FP64 CSR; no dense global inverse or dense electrical Schur is constructed.

The assembly-only stress check had **44,541 scalar nodes, 5,000 elements and 133,623 mechanical DOFs**. The original adapter still rejects that size; the new path assembled it in **1.553 s**, with **0.955 GiB peak process memory** and 357.6 MiB stiffness/mass storage. Total mass agrees with geometry and density within 8.78e-16 relative; rigid translation residual is 1.07e-18. This is an assembly test, not a propagation-speed measurement.

The new rectangular atlas replaces complete background cells with conforming circular-contact/recess patches. It preserves the polynomial parent geometry under subdivision. An edge-incidence test verifies that the background/patch joins do not create hanging or disconnected interfaces. Arbitrary supported supplied meshes can bypass that convenience mesher.

## Complete contacts and physical bodies

Every supplied transducer contributes mass, stiffness, interior electric potentials and electrode feedback, including receivers. Contact verification requires complete matching **nine-node Q2 faces**, including their reference-square orientation. Coincident node subsets are insufficient. Coordinates, mechanical work and rigid motion are checked. Displacement uses T and force uses the exact transpose T.T; consistent inertia uses T.T M T. No penalty stiffness, force smoothing or fitted charge correction is added. This is consistent with the transpose/prolongation construction exposed by [MFEM's conforming operator interface](https://docs.mfem.org/4.8/classmfem_1_1ConformingProlongationOperator.html).

Top and bottom bodies use proper local-to-world rotations I and diag(1,-1,-1). Constitutive tensors and electrode signs remain in the declared local frame. The contact-side electrode is grounded; receiver outer electrodes are connected ideal open ports. These signs are explicit model definitions, not inferred experimental wiring. Sources are actual prescribed electrode voltages; all other physical bodies remain mechanically present.

Independent 3-D FEM comparisons on a two-body defective component cover 50–300 kHz. Worst receiver-voltage disagreement is **1.34e-10%**. The complete eight-body GPU action and mass projector agree with CPU by 5.86e-16 and 6.02e-17 relative. That layout received **zero propagation steps**.

Most importantly, direct reconstruction of the original frozen fine components also passed:

| Frozen case | Free mechanical DOFs | Mass error | Capacitance error | Voltage-row error |
|---|---:|---:|---:|---:|
| intact | 74,378 | 0 | 0 | 3.33e-15 |
| recessed | 66,738 | 0 | 0 | 1.04e-15 |

Stiffness-action differences are below 1.08e-17 relative. These checks use the original fine coordinates and constraints without rebuilding the archived harmonic or transient reference responses.

## Consistent-mass aluminum LTS

For physical coarse and fine coordinates, form D=Mcc^-1 Mcf and T=[[I,-D],[0,I]]. Then T.T M T=diag(Mcc,Mff-Mfc D), with every original state retained. The physical fine projector is

```
P = I - Ec Mcc^-1 Ec.T M
P u = [-Mcc^-1 Mcf u_f ; u_f]
```

Thus P²=P and P.T M=M P. Its nonlocal consistent-mass tails are solved exactly rather than discarded. Physical fine-supported forces satisfy P M^-1 f=M^-1 f. Coarse solves reuse the exact regional/leaf inverses and Cartesian batching; the dense lift D is never stored. Fine selection includes all contact/PZT coordinates, whole host columns, recessed columns with a halo, and optional boxes/edge strips. Physical coordinate constraints are regenerated per mesh rather than reusing possibly different nodal indices.

The unchanged [Grote–Mitkova LF2 recurrence](https://arxiv.org/pdf/1205.0654) is applied at ratios one or two. The paper uses essentially diagonal mass for efficient explicit execution; the new projector is our exact coordinate-congruence adaptation, not a claim that the paper supplies this implementation. The closed ratio-two formula is valid under that congruence. Higher ratios and fourth-order/Chebyshev paths are not silently transplanted into this non-nodal partition.

An independently materialized block-coordinate LF2 reference agrees in the **actual increment** to 1.22e-14 relative. Consistent mass inverse error is 7.17e-16; M-adjoint projection work residual is 1.21e-18. Source-free discrete energy drift over 256 small-model steps is 5.89e-16. GPU state/resume checks agree with CPU at roundoff. These are component checks, not full-domain energy measurements.

## Stability and temporal accuracy are separate

The sharper sufficient stability certificate solves complete **81-by-81 element** generalized eigenproblems. The pointwise open-circuit stiffness upper tensor is cD=cE+e.T eps^-1 e. The same positive quadrature gives Ke(cD) <= lambda_e Me. Summing the work-adjoint assembly congruences proves K_effective <= max(lambda_e) M, including all receiver electrical feedback. No full-system Ritz estimate is mislabeled an upper bound.

The local solve includes a 1e-10 relative numerical padding and checks its eigen-residual. This is a finite-precision numerical certificate, not interval arithmetic. It yields a sufficient uniform/LF2(2) coarse cutoff 2/sqrt(max(lambda_e)); it does not claim the largest possible LTS step. Below this bound the modified LF2(2) operator is positive semidefinite and its spectrum lies below four. Cached certificates require the same mesh bytes, profile, physical configuration and relevant source-file hashes.

On the small defect component, the first Gershgorin-based sufficient cutoff was 1.94 ns, while the complete-element certificate gives 10.06 ns. The actual small assembled pencil independently passes below the selected bound. No old 9.4/4.7-ns production setting was changed.

Stability alone is inadequate for waveform convergence. The following results retain **all** modes of a clamped, two-body 6-mm component over 350 us. They compare the continuous ODE against the analytically solved discrete recurrence, including Hann forcing/endpoints. A separate toy recurrence test verifies that analytic formula against direct steps. No time marching was used to produce this table.

| kHz | LTS H≈9.01 ns | LTS H≈4.50 ns | LTS H≈2.25 ns | LTS H≈1.13 ns | Uniform H≈0.563 ns |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.002420% | 0.000663% | 0.000182% | 0.000047% | 0.000028% |
| 100 | 0.020734% | 0.005759% | 0.001584% | 0.000405% | 0.000249% |
| 150 | 0.111152% | 0.031339% | 0.008501% | 0.002150% | 0.001414% |
| 200 | 0.182087% | 0.045988% | 0.011628% | 0.002917% | 0.001018% |
| 250 | 0.356307% | 0.089489% | 0.022509% | 0.005633% | 0.001794% |
| 300 | 0.496528% | 0.124463% | 0.031173% | 0.007798% | 0.002323% |

The supplied study therefore uses approximately **1/0.5 ns LTS**, or an exact **0.5-ns uniform reference**, and a half-step verification for every spatial mesh and both geometries. This is an experimental study setting, not a production change or a guarantee for another plate. Raw voltage, envelope and normalized wiggle errors of both total and **defect-induced** signals must meet 0.01% before spatial comparisons are interpreted. Failed temporal checks retain their data and mark spatial conclusions unqualified.

## The 0.745% bound

The old worst case is combined CMS+HP7, 200-kHz S0 defect voltage. Its retained-series discrepancy is **0.156522%**, while the numerical upper estimate including unresolved modal tails is **0.745444%**. It is incorrect to call 0.745% a measured full-waveform difference.

The resolved error norm is 9.6332e-09 V sqrt(s), against reference norm 6.15455e-06. The two unknown tail bounds sum to 3.61083e-08, adding about **0.5867 percentage points** before the denominator correction. Their correlation is unknown; cancelling those bounds by assumption would be unjustified. Retaining more measured eigenmodes could tighten the certificate but would not necessarily fix the actual approximation error.

![Resolved fine-component optional reduction difference](evidence/defect-unified-completion/retained-fine-component.png)

This plot uses the old retained finite series only; it excludes the separately bounded unknown tail. It is not a new simulation or an error of the new exact default. The complete solver retains every physical mechanical/electrical coordinate. The new frozen-mesh equivalence checks therefore remove that **model-reduction uncertainty** from its default, leaving floating-point and ordinary spatial/temporal errors to test. CMS, HP7, causal reduced ports, GLL/hybrid masses and other alternatives remain intact in their original optional research implementations; no unqualified full-layout basis is enabled.

A cheap enriched basis meeting the preferred 0.1% on the entire fine/full-layout transient has **not** been established. Exact full actions cost more than reduced actions; no claim of a free accuracy improvement is made. The useful compatible workload saving is instead the existing exact uniform/broadband option below.

## Combined performance and retained optimizations

The current integrated exact path actively uses curved planar/thickness tensor assembly, FP64 sparse PZT mechanics, implicit interior dielectric solves, identical-body electrical RHS batching, consistent region/leaf mass inversion, Cartesian batching, persistent GPU buffers, cached native SpSM analysis, CUDA graphs and the original broadband reconstruction. No matrix/analysis is rebuilt per time step. The reuse of persistent buffers/descriptors follows [NVIDIA's CUDA-12 cuSPARSE requirements](https://docs.nvidia.com/cuda/archive/12.2.2/cusparse/index.html#cusparsespsm). Ordinary CuPy GPU execution remains a fallback.

The unchanged old aligned Q5/GLL aluminum kernels have different geometry/mass assumptions and are not substituted for this mapped Q2/consistent-mass reference. Modal auxiliary-substep fusion remains useful only in its qualified closed modal region; it cannot be applied to the new nonlocal aluminum projector as if it were a nodal mask. Higher-order time schemes remain preserved and experimental. These are explicit compatibility decisions rather than removals.

Measured local results, including the complete enabled operator rather than isolated matrix products:

- Eight-body complete operator: 2.425 ms/action in native graphs versus 2.993 ms ordinary GPU execution; 40.8 MiB measured device-pool increment. This is a component/layout operator check, not full-plate throughput.
- Two-body 512-step component: CPU 1.190 s versus native GPU 0.927 s (1.28x). Physical receiver voltage differs by 9.35e-15 relative; charge by 5.11e-16. Ordinary/native voltage traces agree. All six frequency reconstruction checks pass, worst 2.93e-14 relative.
- For the same component duration, uniform fine stepping takes 0.857 s versus 0.927 s for LTS. The correct consistent-mass projector adds work; **LTS is not automatically faster**. Uniform-only setup omits unused projector factors.
- Uniform forcing is time invariant and requires one broadband kernel; source-symmetric LTS(2) requires two phases. With the measured small-model timings, roughly 2.2x lower kernel-stage cost is a **conditional projection**, not a measured full-plate speedup. It is not multiplied by earlier independent optimization factors.

Component timings were collected during incremental development; final released-layout static checks verify the final compatible operators. Preprocessing, cold/retained factors, graph capture, execution, memory and output time remain distinct records. Full-plate initialization or propagation performance on an H100 has not been measured.

## Prepared configurations and execution

The LTS fixture uses common coarse H=0.999200639 ns, fine H/2; the uniform reference uses 0.499600320 ns. Both profiles share exact nested fine nodes across meshes/geometries. Every burst boundary aligns to that common grid. These are distinct opt-in files and do not alter any existing configuration.

| Mesh | Geometry | Mechanical DOFs | Sufficient coarse cutoff | LTS GPU forecast, including finer recording |
|---|---|---:|---:|---:|
| shared-q2-h1 | intact | 6,261 | 10.058 ns | 142.4 MiB |
| shared-q2-h1 | defective | 6,015 | 10.058 ns | 149.0 MiB |
| shared-q2-h2 | intact | 23,817 | 4.558 ns | 378.3 MiB |
| shared-q2-h2 | defective | 22,755 | 4.558 ns | 419.4 MiB |

Forecasts include persistent factors, state/trace buffers and reconstruction staging; actual available RAM/VRAM is checked before allocation, including a conservative host FFT allowance. The native resource-budgeted adapters replace fixed component-only GPU caps with actual-memory checks, while retaining the old capped adapters. The 133,623-DOF and frozen-fine assembly checks used under about 1 GiB process memory. These results do not establish an arbitrary full-domain 80-GB H100/251-GB host fit.

All eight prepared mesh/profile static GPU checks passed below 6.58e-16 relative, **zero time steps**. Local hardware was NVIDIA GeForce RTX 3060 Ti, 8.0 GiB VRAM, CuPy 14.2.0, CUDA runtime 12090. The native bridge requires its verified CUDA-12 ABI; a newer driver does not mean the process uses a CUDA-13 runtime. No H100/H200 was accessed.

Schedules are explicit: [LTS: 16 broadband phase runs](evidence/defect-unified-completion/lts-schedule.csv), [uniform: 8 runs](evidence/defect-unified-completion/uniform-schedule.csv). Counts include two spatial meshes, intact/defective states and H/H2 temporal checks. Each completed kernel supplies all six 50–300-kHz recordings and every physical voltage channel. They are not 16 separate frequency experiments.

Assembly-only preparation on the destination, from repository root:

```powershell
python -m examples.defect_complete_study --prepare --config configs/research/defect-complete-convergence-uniform.json --output outputs/defect-complete-study
python -m examples.defect_complete_study --gpu-preflight-only --config configs/research/defect-complete-convergence-uniform.json --output outputs/defect-complete-study
```

Future execution command, **not run during this task**, only after explicit authorization:

```powershell
python -m examples.defect_complete_study --execute-full-plate --config configs/research/defect-complete-convergence-uniform.json --output outputs/defect-complete-study 2>&1 | Tee-Object outputs/defect-complete-study/terminal-progress.txt
```

Use the LTS configuration file instead for its comparison. `--ordinary-gpu` selects the retained non-graph GPU fallback. Repeating an execution resumes checkpoints; changing relevant code, tensors, source, mesh, constraints or electrodes rejects incompatible checkpoints. Reprepare on the target platform after checkout/line-ending changes. On the local isolated portable Python, use the existing `sys.path.insert(0,'.'); runpy.run_module(...)` launcher convention instead of assuming its module search path contains the repository.

External mesh NPZ inputs contain `host_points_m`, `host_cells`, `body_points_m`, `body_cells`. Complete Q2 contacts, dimensions, volumes and boundaries are rechecked. Matching interface refinement changes host contact and PZT trace resolution together; independent interior/thickness PZT refinement can keep that trace unchanged. Nonmatching traces, arbitrary hanging constraints and non-extruded/sloped geometry require a separately qualified retained reference rather than automatic interpolation. This is a feature boundary, not a hidden approximation.

## Recovery, recording and remaining qualifications

Native handles, factors, workspaces and stream analysis persist across phase runs. Atomic checkpoints store both states, complete voltage history, step count, elapsed time and an input/source fingerprint. A real interruption/resume component test matches the uninterrupted CPU state. Finished phases execute no additional steps on restart. Failure reports are uniquely named; the process halts and never changes pod state.

The text console identifies mesh, geometry, temporal level and broadband phase, with steps, percentage, elapsed time and ETA. GPU submissions are bounded to eight graph chunks so progress describes actual GPU work. Each kernel and reconstructed frequency saves its files. Results include per-port raw/envelope/wiggle relative L2, Pearson, absolute voltage differences, both S0/A0 packet candidates with reliability flags, pair/sum/difference proxies, runtimes and memory. Existing plotting is reused. JSON and collective TXT outputs distinguish temporal failure from spatial conclusions; driven source voltages are recorded but excluded from acceptance scoring. No gain, phase, delay or polarity is fitted.

**No confirmed integration blocker remains for the supported exact formulation within its checked resource budget.** Actual full-domain convergence, real-hardware calibration, arbitrary new interfaces/geometry, finite instrument loading/loss variants and larger time-step acceleration are not established by these tests. The recommended initial convergence reference is **unreduced consistent mass + sparse/batched electromechanics + native graphs + one-kernel uniform broadband**, with the exact mass-compatible LTS path selectable for direct comparison. Reductions and other time algorithms stay optional and unqualified for the complete layout.

All **85 selected tests pass**. SHA-256 verifies **1,224 pre-existing tracked files and 56 frozen archives unchanged**; the original LTS integration file is among them. [Machine-readable evidence](evidence/defect-unified-completion/measurements.json), [hash receipt](evidence/defect-unified-completion/preservation.json), and [component temporal CSV](evidence/defect-unified-completion/component-temporal-errors.csv) retain the numerical details. Raw records remain under `outputs/defect-unified-completion/`; previous output versions were preserved.
