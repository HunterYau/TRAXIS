# Targeted defect-solver performance study

Date: 4 December 2026. Branch `research/defect-targeted-performance`, forked
from `54a25d9`. All results below are LOCAL COMPONENT measurements unless
explicitly called forecasts. No full plate, shortened full plate, RunPod
connection, upload or remote execution was performed. Web research was read-only.

The useful additional optimization is reducing unnecessarily excessive fixed
mass-inverse corrections. The default candidate improves the largest static
component action **1.304x**, the 350-us defective component **1.203x**, and the
fine-contact 512-step component **1.151x**. Those differences matter: repeating
a static action is not a full transient performance measurement. The more
aggressive optional candidate gives 1.630x / 1.319x / 1.306x respectively.

**Forty minutes for BOTH mesh choices individually is not presently supported.**
The coarse run could approach that target under favorable hardware conditions;
the fine run is still projected well above it. No measured H100 result supports
turning the older eight-hour forecast into a guaranteed 80-minute study.

## Audit and preserved work

Reviewed the spectral optimization branch results, the frozen defect references,
the unified/transient audit, previous reduction qualification and the finalized
`defect-acceleration-v2` adapters. This study adds separate implementations.
SHA-256 checks verify **all 1,286 pre-existing files unchanged**, including all
original solvers, LTS logic, stability checks, configurations, recording and
postprocessing. All **64 frozen archives** match. See
[preservation.json](evidence/defect-targeted-performance/preservation.json).
Git diff contains additions only. The original branch remains at `54a25d9`.
The finalized `defect-h100-optimized-002` bundle remains the fallback; SHA-256
`ce050ce789e3f2b2cd05d8e3d3c7cc90bc0cf0a1d5f034a2bc74fa51e3fc20ec`.

Already active and unchanged: sparse 3-D PZT stiffness/coupling, implicit
interior dielectric elimination, compact electrode readout, identical-body
electrical batching, shared Cartesian mass factors, exact extrusion/thickness
forms, exact leaf mass condensation/reconstruction, persistent native library
plans, graph execution, fixed buffers, fused fourth-order recurrence, broadband
source/field reconstruction, asynchronous lossless scientific journaling,
checkpoint recovery, telemetry and all convergence metrics. No missing working
optimization was found requiring restoration.

Old aligned Q5/diagonal-mass rectangular operators are not algebraically
interchangeable with curved Q2/Gauss consistent mass. Previous GLL PZT mass,
FP32/FP16 preconditioner storage, higher-stage fourth-order Chebyshev, thickness
reduction, modal fusion and condensation remain available; none is silently
selected. Repeating their earlier unsuccessful formulations was avoided.

## Professional benchmarks and transferable techniques

| Source | What it demonstrates | Relevance and limitation |
|---|---|---|
| [Huthwaite, Pogo, JCP 2014](https://doi.org/10.1016/j.jcp.2013.10.017) | Explicit GPU elastodynamics, aligned node partitions and locality; memory bandwidth near the tested card's limit | Transfer node/row layout, reuse and resident execution. Its lumped mass and first-order examples do not establish the accuracy of replacing our coupled consistent-mass Q2 model. |
| [CIVA SHM official description](https://www.extende.com/civa-ndt-simulation-software/modules-available-in-civa/structural-health-monitoring-with-civa/) | High-order macro-element SFEM, parallel execution, sensor signals and VTK output | Useful precedents for structured operators and output. Its documented radial-rim/normal-area sensor loading does not establish equivalence to resolved 3-D electromechanical PZT bodies. The advertised speedup is not an H100 benchmark of TRAXIS. |
| [Schneck, Gregory, Leckey, NASA EFIT/JCP 2018](https://ntrs.nasa.gov/citations/20190026687), [manuscript, pp.12,19](https://ntrs.nasa.gov/api/citations/20190026687/downloads/20190026687.pdf?attachment=true) | Cache tiling/vectorization and multiple problem sizes; 2048x2048x16-cell, 793x793x6.20-mm aluminum example, 36.4-ns step, 8192 steps/298 us; example runtime 429 s | This is Intel KNL EFIT, **not an H100 result**. A compact staggered stencil avoids a global FEM mass inverse. Its loading and A0 dispersion validation do not certify six-frequency coupled PZT voltage errors below 0.1%. |

NASA's example takes about seven times fewer steps than our fourth-order
candidate and uses inexpensive local stencil equations. Its efficiency supports
reducing mathematical work and improving locality; it cannot be used as a
direct runtime conversion for our model. CIVA's greater-than-100 claim likewise
has a different comparator and sensor formulation.

Additional precedents: [factored sparse approximate inverses, Kolotilina and
Yeremin](https://doi.org/10.1137/0614004), [hypre FSAI](https://hypre.readthedocs.io/en/latest/solvers-fsai.html),
[stabilized LF-LTS](https://arxiv.org/abs/2005.13350),
[inhomogeneous LTS/mass-lumping assumptions](https://doi.org/10.1093/imanum/drag052),
and [thickness IMEX, Methenni et al.](https://doi.org/10.1002/nme.7393).
These justify investigating methods; they are not certificates of our adapters.

## What actually restricts the step

The old **1.9936204146730464 ns** is a retained LF2 reference setting, not the
maximum permissible step. The finalized accelerated profile already uses plain
fourth order at **5.9523809523809525 ns**, 58,800 updates over 350 us, with two
complete electromechanical actions per update: **117,600 actions per mesh**.
The three-stage Chebyshev alternative previously lost its advantage through
extra actions and is not scheduled.

New geometry-only checks evaluate the original complete 81-DOF local pencils
separately for host and PZT, on BOTH actual layouts. No global solver assembly
or propagation is needed for this diagnostic.

| Mesh | Aluminum LF2 sufficient cutoff, ns | PZT LF2 cutoff, ns | PZT plain-fourth cutoff, ns |
|---|---:|---:|---:|
| Coarse | 8.98837 | 5.52537 | 9.57021 |
| Fine | 5.70792 | 3.66512 | 6.34818 |

Thus the PZT elements control the sufficient global bound. These are numerical
upper-spectrum enclosures, not measured maximal assembled cutoffs. Raising
5.952 ns to the fine fourth-order bound offers only about 6.6% fewer steps,
before temporal error and source-grid alignment; it cannot deliver a fourfold
speedup. The common grid is retained to avoid adding unqualified temporal
differences to spatial convergence. No acceptable step is automatically halved.

The existing certificate/cache is unchanged. New inverse tolerances receive an
explicit additional eigenvalue inflation during prepare AND immediately before
propagation. Above-cutoff steps still halt; the original temporal receipt is
required. No stability bypass or automatic extra run was introduced.

## Profiling and dominant workload

Independent 150x50-mm components contain the actual 30-mm-diameter/1.50-mm
recess and 7x0.2-mm PZT bodies. The largest uses the finalized coarse body's
4,005 nodes. They are different domains from the production plate.

GPU timings use FP64, changing-input correctness checks and eight static actions
captured per graph submission. Five timing samples separate device and wall
time. Small-sample outliers are retained in the evidence, not deleted. A separate
350-us component propagates a real changing state and reconstructs all six
frequencies. No full-plate rate has been measured.

| Component DOFs | Original strict action, ms | New default action, ms | Optional 1e-8 action, ms |
|---:|---:|---:|---:|
| 9,657 | 0.805 | 0.611 | 0.554 |
| 36,849 | 2.578 | 1.989 | 1.711 |
| 143,937 | 10.062 | 7.714 | 6.172 |

At 143,937 DOFs the strict action spends **8.538 ms in mass inversion**,
0.741 ms in mechanical stiffness and 0.820 ms in electrical work, approximately
85%/7%/8%. Independent timings need not sum exactly because launch/cache order
differs. Default mass time is 6.135 ms; aggressive mass time is 4.618 ms.

For the three large mass factors, strict correction counts are 6/5/5; default
counts 4/4/4; aggressive counts 3/3/3. Their repeated sparse matrix/index streams
are 1.232/0.868/0.649 GB **per complete mass application**, excluding vector
gathers, condensation, dense small factors and other operators. Corresponding
counted multiply-add work is 0.704/0.504/0.376 GFLOP. Effective matrix-stream
throughput stays near **140-144 GB/s** across the choices. The local contiguous
FP64 triad measures 381/402/412 GB/s at 0.26/1.05/8.39 million doubles.

This supports a sparse-memory/locality bottleneck, with indirect gathers and
reduction/launch overhead, rather than a CPU fallback. It is not a hardware-counter
roofline proof: DRAM cache misses, register stalls and exact instruction traffic
were not measured by Nsight. Graph-captured actions make no CPU transfers or
per-iteration synchronization. Eigenanalysis and initialization legitimately use
CPU; the physical GPU actions are verified against independent CPU equations.

## New implementations and decisions

### Selected: controlled fixed consistent-mass inversion

`defect_controlled_mass.py` and `defect_targeted_gpu.py` are separate adapters.
Physical M, quadrature, FP64 storage/accumulation, contacts, electric equations
and integrator arithmetic are preserved. This is **not mass lumping**.

For S=D^-1/2 A D^-1/2 and the existing symmetric approximate inverse B, retain
x_k = B sum_(j=0)^(k-1) (I-SB)^j b. The existing padded numerical enclosure
q=||I-BS||inf gives a relative inverse-energy error at most q^k. Fixed k preserves
linearity and symmetry; there is no state-dependent tolerance, warm start or
changed excitation. Exact block congruences in the leaf factorization preserve
the maximum block relative-energy inequality. Dense-factor roundoff keeps its
separate FP64 allowance. The enclosure is numerically padded, not formal interval
arithmetic.

The conservative default requests 1e-10, with measured large-component maximum
block enclosure **9.12e-12**. The optional 1e-8 profile has enclosure **5.25e-9**.
The stability score is H^2 lambda_upper(1+epsilon+2e-12), compared with the same
connected fourth-order cutoff 12. This fixes the otherwise incorrect practice
of reusing the old 2e-12 allowance after changing inverse accuracy.

An all-mode phase-sensitivity scale epsilon*sqrt(lambda_upper)*350us/2 is
approximately 9.55e-6 rad at requested 1e-10 on the fine mesh, and 9.55e-4 rad at
1e-8. This is a perturbation scale, **not a voltage-error certificate** near
charge cancellation. Direct waveform checks remain necessary. The default
therefore keeps more margin than the optional faster setting.

### Implemented, not selected

| Method | Measured outcome | Decision |
|---|---|---|
| FSAI + fixed Chebyshev solve of G S G^T | Three graph sparsities, all three sizes, CPU/GPU equivalence ~1e-15; largest best complete action 9.482 versus paired 10.040 ms (1.059x); power-1 slower | Retained separately. Extra G/G^T actions and preprocessing erase most benefit; weaker than selected corrections. |
| Fuse row residual into S multiplication and correction into B multiplication | Same FP64 operation/reduction order; largest strict action 10.282 ms; default 7.819 ms versus unfused 7.714 | Correct, but no reliable acceleration. Disabled. It is not genuine multi-time-step temporal blocking. |
| Exact y-reflection sector | M/K/action/charge congruence residuals <=1.2e-15; BOTH actual layout node and element reflection verified | Smallest case faster, but 36,849-DOF aggressive full/half actions 1.711/2.049 ms. Odd u_y needs a separate mass group and loses three-RHS sharing. Not selected; no unsupported full-field mirroring in recording. Invalid for off-axis defects or randomized PZTs. |
| Current-body PZT basis enrichment | See below | Experimental, no launch selection. |

### Current PZT reduction qualification

The old 32-mode success concerned a different, smaller physical body. On the
current 7x0.2-mm body, the earlier mass-compatible degree-6/32 construction
already failed with about **0.2897%** 350-us error. This study keeps that basis
and all physical interface coordinates, adds cluster-complete fixed-interface
modes, and reorthogonalizes in the exact consistent mass metric.

| Requested modes | Resulting joint DOFs | Worst total/charge/S0/A0 bound | Joint LF2 cutoff |
|---:|---:|---:|---:|
| 64 | 1,060 | 0.25236% | 6.3658 ns |
| 128 | 1,123 | 0.07078% | 6.3612 ns |
| Exact component | 1,341 | reference | 6.3600 ns |

These are all-mode 350-us analytical component checks over all six frequencies,
including terminal and mechanical driven charge. Setup+verification took about
122/90 s. The 128 setting passes the component target but removes only 16% of
joint coordinates and does not materially relax CFL. It is a **9-mm clamped
component with coarse in-plane discretization**, not a qualification of the
finalized 4,005/12,439-node bodies or production interface layout. The 32-mode
production option remains disabled; no transferred certificate is asserted.

### Why other methods were not promoted

The retained mass-compatible LTS algorithm still uses global actions and a
nonlocal consistent-mass projector. Masking its tails would change inertia and
work transfer. Published inexpensive regional LTS commonly assumes diagonal or
block-local mass. A qualified coupled-mass regional adapter is still missing;
renaming the existing global calls cannot provide regional savings.

Thickness-IMEX offers the most credible remaining large step increase: treat
the stiff thin direction implicitly while keeping 3-D physics. However, curved
PZT/defect transitions, mixed-derivative elastic terms, contact mass, source
lifting and voltage phase require a new coupled stability/accuracy qualification.
It is not implemented or included in the package. Previous small variants did
not establish a faster current-layout adapter, so they were not simply rerun.

Bulk-only hybrid mass could differ from the earlier unsuccessful PZT lumping,
but has no current-interface six-frequency phase/voltage qualification. No
diagonal physical mass was substituted. Likewise, an infinite/periodic Fourier
or analytical plate propagator cannot simply replace the finite boundaries,
recess and resolved PZTs. Exact finite-boundary coupling would be a substantial
new formulation, not a qualified quick optimization. Real temporal blocking
across global inverse/coupling operations is not a local stencil transformation.
Mixed storage was previously accurate but slower; FP64 remains selected.

## Combined accuracy, initialization and recording

The actual selected adapter combines compact electromechanics, shared factor
groups, fixed inverse corrections, persistent CUDA graphs, sparse readout and
the existing fourth-order forcing/recurrence. No individual speedups were
multiplied to claim cumulative performance.

| Independent test | Default 1e-10 | Optional 1e-8 |
|---|---:|---:|
| Defective component 350-us runtime | 72.141 s | 65.773 s |
| Saved previous fourth-order component runtime | 86.750 s | same |
| Actual transient speedup | 1.203x | 1.319x |
| Worst added waveform/envelope/normalized-carrier/charge discrepancy, all six frequencies, intact/recessed/defect-induced | 2.98e-10% | 1.82e-8% |
| Fine-contact 512-step runtime | 5.391 s | 4.750 s |
| Saved same-test strict reference | 6.204 s | same |
| Fine-contact state difference | 7.30e-13 relative | 8.51e-10 relative |
| Fine-contact voltage difference | 3.61e-14 relative | 3.05e-10 relative |
| Fine-contact reference modified-energy drift | 3.44e-15 relative | 1.57e-13 relative |

The fine component is a 35x35-mm single-contact model with **12,439 PZT nodes**,
93,495 mechanical DOFs, actual final thickness layers, open receiver and random
zero-source initial conditions. It is neither driven-charge nor recess/full-layout
350-us qualification. Those limitations remain explicit.

Direct comparison of the conservative combined component to the original saved
LF2 1.99362-ns reference gives worst voltage/charge error **0.0306852%**. It uses
cubic spline sampling onto the old grid, no amplitude/phase/time fitting. The
added-inverse comparisons use identical grids and no interpolation. These are
discretized-component comparisons, not experimental validation or a proof of
full-plate temporal/spatial convergence.

Representative component assembly took about 1-10 s; large uncached inverse
construction tens of seconds, with the verified factor cache reused thereafter.
Long-component adapter setup was around 2.7 s. Full-layout preprocessing is not
claimed from those small costs. Previous full-layout element screening was
7.29/19.75 s, cache reads 0.022/0.049 s. The new diagnostic separates host/body
and additionally audits connectivity, so its approximately 20/51-s costs must
not be substituted for the unchanged cached production screening.

The 6-mm plumbing test verifies actual journal writing, interruption/restart,
raw snapshots and six-frequency corrected-charge reconstruction. Restart state,
voltage and probe differences are **zero**; charge checks are below 1e-16 relative.
The independent D2H transport test measures 8 MiB in 1.78 ms and 80 MiB in 22.2 ms
locally. Its zero arrays are clearly labeled synthetic, never scientific fields.
At approximately 15 buffer flushes/run, observed local copy cost would be well
below a second; compression, snapshot writing, reconstruction and plotting cost
extra and depend on the destination/storage. Buffering is already efficient;
changing the science sampling would not solve the propagation bottleneck.

All 22 selected numerical, scheduler, stability and archival unit tests pass.
A separate independent 6-mm two-mesh assembly-only fixture verifies the actual
new prepare path, controlled-inverse stability decisions and identical preparation
reuse, with zero time steps. This fixture's deliberately conservative test
receipt is labeled plumbing-only and is not packaged as a production temporal
qualification. Initial local HDF5 unit-test imports needed read access to the
already installed isolated dependency; no dependency was installed or changed.

## H100 PCIe predictions and limits

Target: one H100 **PCIe 80-GB**, 251-GB system RAM. Its approximately 2-TB/s HBM
bandwidth and 26-TFLOP/s FP64 specifications support a roofline analysis, not an
application speed guarantee; see [H100 PCIe specifications](https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu).
Do not substitute NVL pair or SXM figures. Existing 277-s historical runs used a
different mesh/operator architecture and do not calibrate this solver.

The machine-readable forecast includes all 117,600 actions, the measured
multi-size action rates, explicit repeated matrix traffic and larger-domain
penalties. Under reference-like sparsity, projected default **mass matrices
alone** stream about 7.9/24.8 GB per action for coarse/fine, giving 3.95/12.4-ms
peak-HBM traffic floors before vectors, stiffness, electrical work or overhead.
These are projected-fill diagnostics, not assembled full-layout byte counts.
Forty minutes leaves just 20.41 ms for a complete action, and less after overhead.

Forecast scenarios use local-to-H100 throughput improvements 4.5/3/1.5, with
additional domain penalties 1/1.15/1.35. The largest local component's static
speedup exceeds its measured transient/fine-contact gains; the size penalties
explicitly acknowledge that. Neither the ratios nor penalties have been measured
on H100. Exact sparse fill, row locality, GPU clocks and host allocation could
move these estimates materially. No statistical confidence interval is claimed.

| Predicted work, minutes | Optimistic | Realistic planning case | Conservative |
|---|---:|---:|---:|
| Coarse propagation | 31 | 53 | 124 |
| Fine propagation | 96 | 166 | 389 |
| Both initialization/assembly/screening | 12 | 30 | 65 |
| Both recording/reconstruction/figures | 14 | 26 | 53 |
| **Total study** | **2.54 h** | **4.57 h** | **10.51 h** |

Allocating overhead roughly 30%/70% to coarse/fine gives illustrative per-plate
totals approximately **39/123 min optimistic**, **70/205 min planning**, and
**159/472 min conservative**. Splitting overhead is an assumption, not measurement.
These replace the old unsupported eight-hour point forecast with explicit
scenarios. The modest savings do not achieve the requested target for the fine
plate. Large future gains likely require a qualified regional/thickness or
hybrid mass formulation; operations-only improvements are increasingly limited.

VRAM projections remain **2.6-8.5 GB coarse / 8.2-26.7 GB fine**, with host RAM
**24-59 / 74-185 GB**, before actual native workspaces and assembly peaks are
verified. Correction-count changes do not shrink factor storage. Working budgets
remain 68-GB VRAM /210-GB host. Preparation computes actual factor sizes plus
35% device allowance and execution checks actual free memory; no verified fit
is claimed from forecasts. Full global assembly is not attempted on the 16-GB PC.

Scientific storage remains approximately 1.17 GB uncompressed probe kernels per
mesh, 1.49/4.67 GB state snapshots, plus topology/caches/checkpoints/figures.
Keep at least 50 GB free, preferably 100 GB. Lossless HDF5 output, actual-node
coordinates, electrode charge, physical and numerical sources, FP64 states,
timestamps and telemetry remain intact. The existing VTK/ParaView, field,
signal/convergence figures and animation pipeline is reused without invented
quantities or additional simulations.

## Selected launch configuration and remaining checks

Same 500x500x3.175-mm free plate, backside diameter 30 mm/depth 1.50 mm recess,
two 7x0.2-mm bodies at (150,250)/(350,250) mm, one driven and one open receiver.
Coarse/fine subdivisions 4/6, respective 1,309,857/4,114,125 DOFs and
42,688/143,856 host elements; PZT elements per body 384/1,296. Physical parameters,
mesh layers, six frequencies, 350-us duration, thresholds and source normalization
are unchanged. One broadband propagation per mesh; no extra intact, temporal,
third-mesh or automatic refinement simulations.

Default: FP64 consistent mass, 1e-10 fixed inverse tolerance, unfused row kernels,
compact sparse electrical/readout, existing graphs, plain fourth order at
5.952380952 ns. PZT/thickness reduction, global LTS projector, symmetry, FSAI,
mixed storage and Chebyshev are not selected. Optional 1e-8 config is not appended
to the schedule and is explicitly experimental.

The improved package is prepared for **manual convergence testing**, with the
same unverified full-layout temporal-accuracy scope as the fallback, not declared
validated for training-data generation. Required hardware-dependent checks are
Linux CUDA/native ABI, actual memory allocation and full-layout assembly/static
GPU comparisons during manual preparation. No further automatic compute runs
are configured. See [manual commands](../offline/defect-targeted/README.md).
Old results remain scientifically usable; old in-progress checkpoints require
their original code closure and cannot be resumed under the new backend.

Raw local measurements and per-frequency component errors are archived in
[the evidence directory](evidence/defect-targeted-performance).
