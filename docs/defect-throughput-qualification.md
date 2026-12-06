# Exact GPU throughput qualification after 4b298e4

Worktree/branch: `research/defect-throughput-qualification`, based on `4b298e4`.
No other worktree was modified. No production plate, shortened production
plate, or RunPod operation was run. Public documentation was consulted;
physical testing was restricted to independent components and static arrays.

**Result:** the new exact changes are qualified component candidates, with
modest cumulative benefits. They do not establish the requested 20–30 minute
fine-plate target. The original finalized launch package remains the fallback.
The new inactive package is an opt-in candidate, not a silently promoted solver.

## Audit of the existing implementations

All local research refs were catalogued in `research-refs.txt`. Relevant
source, reports and receipts were reviewed through the spectral optimization,
defect physics, component reduction, unified transient, targeted, regional and
overhead lineages. Unrelated reconstruction/ML branches were not modified or
assumed to contain solver qualifications. Later commits on the old spectral
branch include workflow-specific disabled-screening policies; these are not
restored over the current verified defect stability policy.

| Method | Current status and decision |
|---|---|
| Tensor/consistent-mass inversion | Active reference; exact Q2 bubble elimination/PCR plus local patch/port corrections; new coalesced recovery tested |
| Structured aluminum stiffness / sum factorization | Active; retained without rewriting |
| Sparse PZT mechanics/electrical equations | Active, all physical body coordinates retained |
| Separated electrical solves / batching / sparse electrode readout | Active, retained |
| Native FP64 cuBLAS / cuSPARSE | Active persistent handles, buffers, descriptors and pre-capture analysis |
| CUDA Graphs / fused integration arithmetic | Active; physical update methods unchanged |
| Exact extrusion/thickness integration | Active; same quadrature and mass |
| Preprocessing caches / shared Cartesian factors | Active from 4b298e4, retained |
| Shared-FFT reconstruction / blocked HDF5 / parallel rendering | Active from 4b298e4, retained |
| Four-sector reflection mass factors | Active on fine mesh; new fused projection qualified; all four sectors preserved |
| Native FP64 Tensor Cores | Existing cuBLAS calls permit automatic selection; actual H100 Tensor Core execution is **not verified** locally |
| Tensor-compatible LTS | Experimental, prior static/short-component equivalence passed; Riesz projection/global mass dependencies remain costly; not selected |
| Thickness IMEX | Experimental exact separable bulk and bounded implicit coupon implementations exist; fine contact restriction is predominantly in-plane; not production-ready |
| Causal dynamic condensation | Implemented for earlier reduced component states; not qualified for the current unreduced 7-mm PZT/complete geometry |
| Fused modal substeps | Implemented for eligible modal states; no such qualified states in the current selected full-coordinate solver |
| PZT mode reduction | Older 32-mode success used a different body; current 7 x 0.2-mm body failed preferred transient accuracy (about 0.29%, enriched tests about 0.25%); remains disabled |
| Narrow thickness reduction | Earlier component candidates exist; current complete geometry/transient qualification and useful cumulative benefit remain missing |
| Selective mixed precision | Earlier FP32 stiffness scratch was slower; not repeated without a changed arithmetic architecture; all new methods remain FP64 |
| High-frequency deflation / selective mass scaling | Reconsidered through current literature; not implemented in production because spectrum/mass changes require new coupled voltage qualification |
| Dispersion-optimized spatial discretization | Not substituted into a fixed spatial-convergence comparison; would change the numerical reference and need its own study |
| Physical temporal blocking / persistent full solver | Not implemented; global consistent-mass/electrical dependencies and native-library calls remain cross-stage boundaries |
| Hybrid analytical–FEM | Research direction, not an equivalent replacement for the current finite-plate/near-field/defect/PZT formulation |
| Plain fourth-order integration | Active, rechecked as described below |
| Fourth-order Chebyshev | Retained experimental implementation; prior accuracy-matched operator-count/cost evidence gives no new reason to enable it |
| Asynchronous HDF5 journal writer | Already active in the reference |
| Asynchronous state snapshots | Newly implemented, ordering/restart/failure tests pass; optional and disabled because measured benefit is small |
| Concurrent plate setup/propagation/postprocessing | Not enabled; requires independent phase receipts and joint RAM/CPU qualification, not merely a background thread around the present completion checks |

Prior relevant evidence is in `docs/defect-targeted-performance.md`,
`defect-regional-performance.md`, `defect-overhead-performance.md`,
`defect-optimization-audit.md`, `defect-unified-transient.md`, and
`structured-time-workload-research.md`. These establish different component
geometries and scopes; their speedups and error percentages are not freely
transferable to the current plate.

## Newly implemented exact methods

### Coalesced mass recovery and final scaling fusion

`gpu_coalesced_tensor_mass.py` retains the original bubble coefficients, PCR
stages, consistent mass and FP64 arithmetic. Solved vertex values are loaded
coalescently into a padded shared-memory tile, transposed, then used for the
same even-node/odd-node recovery. Final short-axis inversion incorporates the
same density division, eliminating a separate full-array pass.

Static measurements, RTX 3060 Ti, three Cartesian RHS:

| Tensor shape | Reference | Layout + scale fusion | Speedup | Relative difference |
|---|---:|---:|---:|---:|
| 65 x 49 x 5 | 0.07232 ms | 0.07168 ms | 1.009x | zero |
| 305 x 273 x 5, actual coarse background size | 1.18029 ms | 0.97293 ms | 1.213x | zero |
| 457 x 409 x 7, actual fine background size | 3.32850 ms | 3.15525 ms | 1.055x | zero |

These are static arrays of actual background dimensions, not plate transients.
The independent CPU tensor inverse also passes the numerical gate. Density
fusion alone was not consistently faster; it is not counted as an independent
global speedup. The selected policy keeps the original layout below 100,000
background nodes. Tests can explicitly force the new path to verify interaction.

### Fused four-sector projection

`ProjectedReflectionFactor` in `gpu_batched_reflection.py` merges four sparse
projections into one kernel. It retains the four original native FP64 dense
products, inverse matrices, all-sector reconstruction and error enclosure.
This reduces nine factor-level launches to six, without adding a dense global
inverse or removing symmetry sectors. Measured factor speedups were **1.08–1.22x**
over 289, 1,089 and 2,401 planar DOFs and 3/21 RHS; relative differences were
below **1.8e-16**.

The independently implemented padded four-batch cuBLAS alternative is retained
as experimental. Its verified 18-argument `cublasDgemmStridedBatched` signature
uses persistent handles and FP64 buffers. It was fast for the smallest factors,
but slower for larger ones (about **0.28x** at 2,401 DOFs/3 RHS). Padding and a
different library dispatch did not solve the tall/skinny workload. It is
excluded from the selected configuration. No claim is made that batching is
universally faster or that these local kernels exercised FP64 Tensor Cores.

### Optional asynchronous state snapshots

`defect_async_snapshots.py` provides a bounded device-staging/pinned-host pool.
The compute stream stages the actual state, an event orders the copy stream,
and the CPU writer waits for D2H completion before atomic NPZ publication.
Slots are not reused until publication. Checkpoints drain outstanding snapshots.
Writer errors prevent a new checkpoint commit and propagate to the caller.
The old synchronous path is retained as the default.

Twelve arbitrary numeric snapshots at 524,288 coordinates took 0.675 s
synchronously and 0.631 s asynchronously (**1.07x**); at 8,192 coordinates
there was no useful benefit. Saved values were bitwise correct despite producer
overwrites. Failure propagation passed. A pooled pinned allocation may be
larger than requested; an initial length-handling error was corrected by using
an explicit NumPy element count, then retested successfully.

At the fine plate's DOF count, two slots add approximately **132 MB device and
132 MB pinned host storage**. Queue backpressure is intentional. This is not a
prediction of full-run acceleration. Given the small measured benefit and
additional I/O contention, asynchronous snapshots remain **off** in the new
manual study configuration. The existing asynchronous HDF5 writer remains on.

### Sparse interface lifts for large patches

A later profile identified another concrete cost: the fine-contact reference
streams a **163.93-MB dense T=A_II^-1 A_IB** twice per mass application. The new
`gpu_sparse_lift_mass.py` retains the same Schur complement and physical mass,
but evaluates the equivalent block inverse using sparse A_IB operations:

1. v=A_II^-1 b_I, e=b_E-A_IB.T v.
2. Solve the unchanged exterior Schur system for u_E.
3. u_I=A_II^-1(b_I-A_IB u_E).

No internal mechanical DOF, consistent-mass coupling, electrode term or
quadrature changes. Two local inverses replace one inverse and two dense lift
products. CPU dense lifts remain available for the independent reference and
port preprocessing. The separate original GPU dense-lift implementation is
retained. The new constructor temporarily constructs then releases GPU T;
therefore **steady live storage improves, not the initial allocation peak**.

With inexact local inverse B=A_II^-1/2(I+E)A_II^-1/2, this rearrangement needs a
new error allowance. Let R=A_II^-1/2 A_IB S^-1/2 and ||E||<=epsilon. In energy
coordinates its quadratic form is z.T(I+E)z+|w-R.T E z|^2. The implemented bound
is epsilon*(1+2||R||)+epsilon^2*||R||^2, with FP64 padding. The port identity
S_BB^-1=G-G H G and the interface Gram matrix bound ||R|| without a global
dense inverse. This is a **padded floating-point enclosure, not formal interval
arithmetic**. It is propagated into the existing stability decision; the
cutoff and no-halving policy do not change.

The actual fine-contact bound increased from 6.68e-13 to **7.45e-12**, with
coupling-norm upper bound 3.58. A separate randomized SPD block test checks the
rearrangement and enclosure against an independent dense inverse.

| Actual fine-contact comparison | Original | Layout + projection + sparse lifts |
|---|---:|---:|
| Mass action | 3.6396 ms | 3.1799 ms |
| Complete action | 5.9163 ms | 5.4341 ms |
| 512-step trajectory | 6.1603 s | 5.8772 s |
| Live GPU allocations | 484.98 MB | 321.77 MB |

This is **1.145x mass / 1.089x complete-action / 1.048x trajectory** acceleration
in one controlled component comparison. Voltage discrepancy is **1.28e-14**
relative, state discrepancy 2.50e-14, modified-energy drift 2.22e-16. No
individual speedups are multiplied to produce those cumulative values.

Independent small-component tests found sparse lifts slower: complete actions
were 0.74x/0.64x the reference speed at the two smaller sizes. These results
were retained rather than hidden. The selected policy therefore uses sparse
lifts only for patches with at least **25,000 interior scalar DOFs**, which
includes the tested actual fine PZT contact (30,493). Smaller patches retain
original dense lifts; this is an algorithm eligibility rule, not a mesh change
or a claim of globally optimal tuning. Mixed dense/sparse reconstruction was
verified independently on two-PZT/defect components.

The selected mixed formulation also passed the full 350-us intact/recessed
small-component comparison against the saved reference: worst total or
defect-induced voltage/envelope/wiggle/charge error **3.76e-10%** over all six
frequencies. The small tests deliberately lower the eligibility threshold to
exercise both paths; their slower runtimes are not production speed claims.
Fine full-layout/350-us qualification remains outstanding, as for the baseline.

## Individual and cumulative component verification

The new adapter inherits the original `apply`, `advance` and `_forces` methods
by identity. Only operator construction changes. Native graph replay, source
correction, voltage readout and physical integration arithmetic are retained.
Small optional factory hooks preserve the old default constructors. The
recording hook is observation-only; it does not alter `_one()`.

| Independent two-PZT component | Original complete action | Projection only | Layout + projection | Direct combined speedup |
|---|---:|---:|---:|---:|
| 9,657 DOFs | 1.17370 ms | 0.93017 ms | 0.96723 ms | 1.213x |
| 36,849 DOFs | 2.12984 ms | 1.93567 ms | 1.96838 ms | 1.082x |

These tests intentionally force reflection factors/layout to exercise the
combination. Small problems do not establish the best production layout policy.
The combined method was not always faster than projection alone; individual
speedups were **not multiplied**. Over 512 steps, voltage differences were
about 1.5–2.5e-15 relative, including the interface-coupled response and probes.

The independent **35-mm fine-contact component** uses the actual **12,439-node
PZT** and 93,495 mechanical DOFs. Initial execution stopped at the unchanged
RAM guard; it was retried only after free RAM recovered above 3.5 GiB.

| Actual fine-contact measurement | Reference | Combined |
|---|---:|---:|
| Mass application | 3.6927 ms | 3.5340 ms |
| Mechanical application | 0.5760 ms | 0.5772 ms |
| Electrical application | 1.6890 ms | 1.6760 ms |
| Complete application | 5.9603 ms | 5.7696 ms |
| 512-step trajectory | 6.2414 s | 6.0200 s |
| Initialization observed | 19.8516 s | 16.5104 s |
| Live device allocations | 484.98 MB | 485.36 MB |
| Host RSS observation | 2.193 GB | 2.207 GB |

Complete-action gain is **1.033x**, trajectory gain **1.037x**. Initialization
was measured in fixed order and benefits from warm caches; the observed
initialization ratio is **not** a controlled speedup claim. Stage timings are
separate measurements and need not sum to the complete action.

Fine-contact voltage discrepancy was **1.91e-14 relative**, state discrepancy
2.43e-14, and modified source-free discrete energy drift 3.33e-16. This energy
is the conserved fourth-order modified energy, not a claim that a finite-step
physical-energy estimate is exactly constant.

Full **350-us** small intact/recessed components were then checked at every
frequency using unchanged saved reference waveforms. Their geometry is
150 x 50 mm with 7 x 0.2-mm PZTs, at subdivision 1, not the production plate.
The worst total/defect-induced voltage, envelope, wiggle or driven-charge
metric was **2.04e-10%**. There was no gain, phase, time alignment or interpolation
fit. This verifies cumulative optimization discrepancy on those components;
it does not qualify the production spatial mesh or full-layout temporal error.
Their observed 106/111-s runtimes are not speedup comparisons with an old
run on different hardware conditions/backends.

The 6-mm recorder test combines both exact GPU changes with asynchronous
snapshots: restart voltage/state/probe arrays were bitwise identical;
six-frequency direct-charge checks were about 1e-16 relative. Pinned I/O,
static layouts, component trajectories and saved-reference comparisons were
run sequentially, not as simultaneous resource-intensive benchmarks.

## Fourth-order accuracy and stability audit

The selected step remains **350 us / 58,800 = 5.952380952 ns**. The homogeneous
recurrence uses b(q)=q-q²/12, q=H² lambda. Its connected nonnegative interval
ends at **q=12**; equality is rejected. The existing inverse-error inflation,
component receipt check and no-automatic-halving policy are unchanged.
Current coarse/fine sufficient cutoffs remain approximately 9.570/6.348 ns,
so the selected step is accepted without refinement when all other checks pass.

Actual electrode Hann voltage is not filtered to improve matching. The
factorized fourth-order numerical forcing and direct-charge correction are
retained. The 5/f endpoints align for all six frequencies.

All 1,341 modes of the independent 9 x 9-mm, 7 x 0.2-mm PZT coupon were
re-evaluated over 350 us for S0/A0 loading at all six frequencies:

| Step | Worst computed modal error | Conservative upper percentage |
|---|---:|---:|
| 5.95238 ns | 0.00007646% | 0.00014377% |
| 2.97619 ns | 0.00001226% | 0.00011920% |

The upper estimates include reference/norm bounds; halving does not make
that bound fall by an exact factor of 16. The existing manufactured-solution,
forcing and stability tests also pass. **The current full fine plate still
does not have temporal convergence qualification.** Neither a component
receipt nor static stability proves that. No larger step or Chebyshev
integrator was enabled as a shortcut around that limitation.

## Remaining bottlenecks and research decisions

The latest measured fine-contact component still spends most action time in
consistent-mass/local inverse calculations and electrical work. The production
background also has substantial structured stiffness and mass traffic. Graphs
are resident; there is no CPU fallback in these qualified GPU actions.

Native FP64 Tensor Core availability is not the same as utilization. cuBLAS
already may choose Tensor Cores for native double GEMM under its default math
mode. The RTX 3060 Ti cannot verify the H100 FP64 Tensor Core path. The larger
batched-factor slowdown is direct evidence against assuming more batching or
peak TFLOPS automatically accelerates this workload.

The H100 PCIe 80-GB specification is about **26 TFLOPS FP64**, **51 TFLOPS FP64
Tensor Core**, and **2 TB/s** memory bandwidth. Tall/skinny products, sparse
gathers, dependency barriers and CPU work do not reach those peaks. The model
retains stage-specific conditional H100 assumptions; it does not divide local
runtime by the FP64 throughput ratio.

Persistent full-step kernels would need legal global synchronization and a
replacement for separate native-library stages. The current global consistent
mass/dielectric actions prevent a free independent temporal tile. Graph capture
already removes much host launch overhead. Such a rewrite needs a new backend,
not a small equivalent fusion.

Tensor LTS still pays global mass/projector work; faster recovery changes only
a fraction of that cost. Thickness IMEX's previous fine-element tests found
vertical contributions about 0.035–0.204% of the restricting energy; treating
thickness implicitly does not remove the in-plane contact limit. Neither
failure mechanism is resolved by the new memory layout, so those expensive
experiments were not redundantly rerun.

The new mass-scaling review distinguishes exact high-mode evolution from
changing/damping/removing eigenmodes. High-frequency content is not presumed
unphysical merely because it restricts a step. Global deflation requires
coupled eigenvectors and reconstruction; local approximations need new charge,
interface and transient evidence. Selective scaling changes mass and possibly
low modes. No such change was made to the frozen reference.

Most consequential remaining opportunities are:

1. A scalable **matrix-free CPU assembly/reference oracle**, avoiding the
   full global 3-D CSR K/M and duplicate large preprocessing, while preserving
   independent verification and patch extraction. This requires interface/API
   work beyond another CUDA kernel.
2. Cross-PZT local-factor/RHS grouping, after proving equality or bounding
   differences between translated host-contact matrices and fixing solve
   ordering. It is not silently assumed because the bodies share a profile.
3. A genuinely region-restricted, sufficiently accurate time method with an
   affordable mass-compatible projector or scalable in-plane implicit solve.
4. Hardware qualification of current dense products and native H100 dispatch,
   using component benchmarks/Nsight rather than a production run as a test.

Earlier CMS, thickness, modal fusion and hybrid propagation successes on
different geometries remain available. Their speedups cannot simply be added
to this solver. A new response/port basis or finite-plate analytical coupling
requires fresh verification; it is not a completed optimization here.

## Conditional H100 PCIe runtime and memory

The parent 36-minute overhead was a broad allowance, not a measured H100 cost.
Production-sized local numeric journal/reconstruction work was about 1.80 min;
actual geometry generation was 1.33 s and cached screening about 0.05 s. These
do not measure the remaining full coupled assembly, sparse fill, rendering,
snapshots or destination CPU/disk behavior.

The new forecast changes only mass substage costs using the measured tensor
ratios and fine-contact sparse-lift mass ratio. It assumes two-thirds of fine
patch mass work is PZT-contact work eligible for sparse lifts; that fraction
is an explicit unmeasured workload assumption. Mechanical/electrical work is unchanged.
It does not multiply the independent or complete-component speedups.

| Planning minutes | Coarse | Fine | Study |
|---|---:|---:|---:|
| Propagation only | 6.25 | 19.59 | 25.84 |
| First study including inherited overhead allowances | 23.42 | 44.32 | 67.74 |
| Reusable setup | 20.35 | 40.22 | 60.57 |

The fine first-study breakdown is **19.59 + 13.72 setup/screening + 11.01
recording/postprocessing = 44.32 min**. The old 45.21-minute estimate therefore
improves only modestly in the conservative planning model. Faster GPU stages
do not eliminate CPU assembly or scientific postprocessing.

The archived forecast also retains the optimistic/conservative parent
scenarios. These are conditional scenarios, not probability bounds or H100
measurements. **20–30 minutes is not established.** Reaching 30 minutes with
the present approximately 20-minute propagation projection requires all
setup/recording/postprocessing below roughly 10 minutes; reaching 20 minutes
also requires a substantial additional propagation reduction.

Peak VRAM projections remain approximately **4–9 GB coarse / 8–16 GB fine**,
with a small projection-index overhead and reduced steady GPU lift storage
on selected large patches. The sparse fine-contact test saved 163 MB live
allocation; allocator reservations and constructor peaks are not subtracted.
Optional asynchronous snapshots add 0.132 GB device and 0.132 GB pinned host
for the fine layout; they are disabled by default. Host production RAM remains
an unverified **25–60 / 75–180 GB** forecast. Existing 68-GB device / 210-GB host
guards are preserved against the H100 PCIe 80-GB / 251-GB allocation.

Recording, 350-us duration, all six frequencies/channels, raw voltage kernels,
full-state snapshots, source metadata, telemetry, scientific figures, movies,
VTK and convergence metrics are retained. No scientific output was dropped
to improve these timings. Source-free static tests are not presented as plate
results. No production result was generated during this investigation.

## Inactive candidate and preservation

The new configuration adds only an explicit throughput selection to the
original two meshes, two PZTs and six-frequency 350-us physical configuration.
The old configs, solver implementations and fallback archives remain available.
The selected candidate uses exact coalesced mass recovery, fused sector
projection and sparse interface lifts on eligible large patches; padded batched GEMM and asynchronous snapshots are not defaults.

See [manual commands and hardware checks](../offline/defect-throughput/README.md).
The package requires no automatic remote action. Hardware-dependent component
checks and the already outstanding full-plate temporal/spatial qualification
remain explicit. Component verification is not full-system validation.

## Sources

- [cuBLAS 12.9](https://docs.nvidia.com/cuda/archive/12.9.0/cublas/index.html): native double GEMM, batched signatures and automatic Tensor Core selection under supported math modes.
- [NVIDIA asynchronous execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html): streams, events and pinned host transfer requirements.
- [NVIDIA SIMT kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html): synchronization and occupancy limitations.
- [H100 PCIe specifications, Lenovo](https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu), [NVIDIA Hopper whitepaper](https://resources.nvidia.com/en-us-hopper-architecture).
- [Olovsson et al., selective mass scaling](https://doi.org/10.1002/nme.1293); [theoretical analysis, 2025](https://doi.org/10.1007/s00466-025-02611-7): selective scaling/deflation tradeoffs, not an accuracy certificate for TRAXIS.
- [Outlier removal in isogeometric discretizations](https://www.oden.utexas.edu/media/reports/2021/2107.pdf): spectrum treatment in a different discretization; not justification to remove current PZT modes.
- The professional Pogo/CIVA/NASA comparisons in the parent targeted report
  remain relevant. Their simpler mass/excitation formulations do not certify
  replacing the current coupled consistent-mass three-dimensional model.

Focused regression verification: **73 tests passed**, including the existing
fourth-order manufactured-solution/stability tests and new block-inverse,
platform, configuration and scoped-factory checks. Source preservation and the
extracted package verification are archived separately.
