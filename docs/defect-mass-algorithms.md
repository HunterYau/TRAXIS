# Structured consistent-mass performance study

4 December 2026. Based on `8084d64`, isolated branch
`research/defect-targeted-performance-isolated`, worktree
`.worktrees/defect-targeted-performance`. No other worktree, branch or process
was modified. No plate transient, shortened production plate, or RunPod
operation was performed. All propagating models below are independent bounded
components. Static auxiliary algebra at the production background dimensions
has no stiffness, physical excitation or time integration.

The useful change is **eliminating the repeated global sparse mass inverse**.
The largest coupled coarse component action is **1.91x faster**, with relative
operator discrepancy **1.15e-15**. This is a measured combined result, not a
product of individual speedups. Forty minutes remains a target: it is plausible
for the coarse plate under the conditional forecast, but is not yet defensible
as the expected fine-plate runtime.

## Preserved work and selected architecture

All preexisting files are byte-identical to the start of this phase; see
[preservation.json](evidence/defect-mass-algorithms/preservation.json).
The SHA-256 audit covers **1,370 files**, including the original solvers.
Git changes contain additions only. Original LTS, fourth-order recurrence,
stability criteria, scientific recorder, physical parameters, frozen reference
registry, scheduler and previous packages remain available.

Already active and retained: sparse 3-D mechanical/electrical operators,
implicit dielectric elimination, compact PZT corrections/readout, identical
body electrical batching, shared Cartesian mass factors with three RHS,
exact extrusion quadrature, consistent mass, persistent native library plans,
CUDA Graphs, fixed buffers, fused recurrence, fourth-order source correction,
broadband reconstruction, buffered journals, checkpointing and telemetry.

The new `StructuredPlate` adapter replaces only mass setup/execution.
`StructuredPolynomial` inherits the original `apply`, `advance`, and `_forces`
methods, verified by method identity tests. The complete mechanical action and
electrical action remain the original implementation. No physical state,
wave mode, PZT, contact force, dielectric equation or mass term is removed.

## Mathematical reduction of repeated work

Partition the scalar mass into rectangular exterior E and local physical
patch interiors I. For each patch, retain its full principal mass Aii and
trace coupling Aib. Elimination gives T=Aii^-1 Aib and the exact patch Schur
contribution. The auxiliary Cartesian background M0 is the **same** Q2/Gauss-6
tensor mass on the original nonuniform axes; it is only an algebraic extension
inside the replaced windows, not a substitute physical plate.

Let B be all patch boundary nodes, delta the actual-minus-auxiliary Schur
correction, and G=(M0^-1)[B,B]. Precompute
H=(I+delta G)^-1 delta. Each solve uses two tensor background inverses,
boundary correction H, local lifts T, and complete local Aii inverses. Fake
background interiors are discarded. Physical interiors are reconstructed
exactly. All finite-domain boundaries and consistent-mass cross terms remain.

No global dense inverse is formed. Dense objects are bounded local
interior-to-port lifts and a 960/2016-dimensional port correction. Finalized
coarse/fine lifts occupy about 60.6/398.3 MB and H about 7.4/32.5 MB. The
background inverse eliminates independent Q2 midpoint bubbles, then uses
precomputed parallel cyclic reduction for vertex tridiagonals. All arithmetic,
factors, states and accumulation are FP64.

The global recess floor creates a redundant local thickness interface beneath
unaffected PZTs. Adjacent identical planar regions are coalesced. When
differences are only rounding, normalized inverse-energy perturbation must
be below 1e-11; measured allowances are about 1.02e-13. Genuine different
defect footprints are never merged. Independent local 3-D factors verify the
coalesced solve to about 7e-16. The allowance is included in stability screening.

Default coarse local factors are bounded planar FP64 dense inverses (maximum
4096 rows and 128 MiB each), reused for multiple RHS. Fine factors over 2048
rows use sparse compact approximate-inverse preconditioners with fixed
Chebyshev corrections to tolerance 1e-10. The **physical matrix is unchanged**;
the measured complete mass discrepancy is 2.34e-13 and its numerical
inverse-energy bound 1.31e-12. These floating-point certificates are not
interval-arithmetic proofs. The optional `regional` configuration retains
dense planar reference inverses.

Tall/skinny transposed lifts and H use a fixed-tree split-K FP64 kernel with
no atomics or per-call allocation. The backward lift retains native Dgemm.
Splitting every local inverse was slower and is disabled.

## Independent measurements

Hardware: RTX 3060 Ti, 8 GB, approximately 16 GB host RAM. Two CPU threads;
actual RAM/VRAM guards before larger tests. Timings use repeated captured
batches and device events, not CPU enqueue time. Each variant reports its
actual backend and rejects implicit fallback. JSON records include setup,
memory, residuals and sample timings.

| Independent static mass component | DOFs | Prior mass ms | New mass ms | Speedup |
|---|---:|---:|---:|---:|
| 150x50-mm coarse, subdivision 1 | 9,657 | 0.463 | 1.085 | 0.43x |
| Same, subdivision 2 | 36,849 | 1.689 | 1.111 | 1.52x |
| Same, subdivision 4, split top | 143,937 | 6.473 | 2.606 | 2.48x |
| Same, finalized fine local patches | 448,029 | 19.731 | 11.682 | 1.69x |

Mass-only CPU assembly was independently compared with the full coupled
component assembly; relative difference is below 2e-14. CPU tensor/patch
solves agree with independent sparse LU to 0.8–1.4e-15 across sizes.

| Complete coupled static action | Prior ms | New ms | Combined speedup |
|---|---:|---:|---:|
| 36,849-DOF component | 1.993 | 1.233 | 1.62x |
| 143,937-DOF component | 8.183 | 4.285 | 1.91x |

The latter combined run measured mass 6.586 → 3.108 ms, mechanical
0.793 → 0.793 ms, electrical 0.868 → 0.870 ms. Stage sums need not equal the
whole action because separate graphs, clocks and cache state differ. Coupled
initialization measured 55.27 → 5.01 s on that component, excluding the common
CPU model assembly. It bypasses the old global GPU inverse preconditioner.

Full 350-us intact and defective 150x50-mm subdivision-1 components were
compared against immutable prior arrays, including all six frequencies and
defect-induced receiver voltages. Worst raw/envelope/carrier/charge discrepancy
was **5.90e-10 percent**, with no phase fitting, amplitude fitting or time-grid
interpolation. This small model became **slower**: 79.15/82.07 s versus prior
52.82/72.14 s. The algorithm benefits larger regular exteriors; fixed patch and
launch costs dominate small components. It is not universally faster.

A separate 35-mm, actual fine 12,439-node PZT coupled component passed 512
random-initial-condition steps: voltage discrepancy 1.79e-11 relative, state
7.72e-11, modified-energy drift 4.31e-13. It too was slower, 7.16 versus 5.95 s.
This verifies fine local coupled algebra, not full-duration fine driven-charge
or whole-layout temporal convergence.

Recording/restart on a separate 6-mm fixture gave bit-identical resumed
states, voltages and fields. All six reconstructed driven-charge checks were
within 1.12e-16 relative. Two-mesh assembly-only preparation and receipt reuse
passed; a tuple/list serialization issue discovered in that fixture was fixed
in the new wrapper only. Thirty targeted CPU/recording regression tests pass.

## Why the fine mesh costs more

Production mechanical DOFs are 1,309,857 and 4,114,125: **3.14x**. PZT body
nodes increase 4,005 → 12,439, host thickness levels 5 → 7, and local patch
interiors 9,449 → 30,493. Port size increases 960 → 2,016; lift storage grows
6.57x. Old component mass cost grows 19.73/6.47 = 3.05x, approximately the DOF
ratio, not evidence of a new unexplained GPU fallback. The new formulation
makes the global exterior cheaper, exposing local patch and electrical costs.

Actual-size auxiliary tensor algebra was measured separately:

| Background shape | Scalar nodes | One inverse, RTX ms | Relative error |
|---|---:|---:|---:|
| 305x273x5 | 416,325 | 1.565 | 4.27e-16 |
| 457x409x7 | 1,308,391 | 4.826 | 5.40e-16 |

This required no plate propagation. Tensor operator storage was 40.1/125.8 MB.
It avoids forecasting solely from tiny component speedup ratios.

## Other methods tested and excluded

* Dropping tiny entries only from the old approximate-inverse preconditioner,
  followed by recertified fixed corrections, provides modest standalone gains.
  It is useful in bounded fine local factors, not the primary global remedy.
* Direct local 3-D sparse triangular solves: 3.36 ms versus 0.39 ms at the
  smallest component; rejected. Sparse launch/dependency overhead dominated.
* All four XY reflection sectors, with no modal truncation: exact, but only
  4.88 versus 4.94 ms before split-K; not selected due to negligible benefit.
* Split-K local inverse kernels: slower; retained optional, disabled.
* Actual 7-mm PZT Craig–Bampton with coupled mass and 32 internal modes:
  worst all-six-frequency, S0/A0, 350-us analytical voltage/charge upper error
  76.84%. A static charge vector reduced it to 9.01%; one/two inertial response
  enrichments gave 0.697%/0.663%, still above preferred 0.1%. These are genuine
  requalification attempts, not reuse of the old smaller geometry. No
  truncated PZT is selected. They retain all physical interface coordinates.
* A new cheap primary-coordinate LTS projector was tested algebraically.
  Although electrode force is supported in the fine region, its mass-inverse
  acceleration has exterior tails. Source closure error is 2.94%, versus
  1.92e-17 for the existing Riesz projector. Substituting it would invalidate
  the old LTS source contract. No integration change was made. Efficient
  source-consistent regional fourth-order LTS remains a distinct research
  problem, not a qualified optimization in this package.

## Conditional H100 forecasts and remaining bottlenecks

Exact numerical forecasts, phase costs and assumptions are in
[forecast.json](evidence/defect-mass-algorithms/forecast.json). They are **not
measured H100 or full-plate runtimes**. Bulk tensor cost uses actual-size static
algebra; patch cost uses actual finalized local geometries. CSR stiffness scales
by DOFs with explicit fill allowances; electrical work scales by actual bodies,
not by global plate DOFs. Initialization and postprocessing remain separate.

| Conditional H100 PCIe estimate, minutes | Optimistic | Planning estimate | Conservative |
|---|---:|---:|---:|
| Coarse propagation | 7.1 | 12.1 | 28.3 |
| Coarse including initialization/screening and recording/postprocessing | 21.1 | 37.1 | 83.3 |
| Fine propagation | 23.7 | 40.3 | 93.1 |
| Fine including initialization/screening and recording/postprocessing | 41.7 | 76.3 | 168.1 |
| Complete two-mesh study | 62.8 | 113.4 | 251.4 |

The planning estimate decreases from the preceding approximately **70/205
minutes** coarse/fine to **37/76 minutes**, or about **1.9 hours total** including
postprocessing. This projected improvement is not an H100 measurement. The
coarse 40-minute target is plausible; the fine target remains optimistic even
before adding initialization and scientific rendering. Initialization/screening
planning allowances are 15/20 minutes; recording/reconstruction/rendering
allowances are 10/16 minutes. Full-model CPU fill, destination clocks, native
library performance and output throughput could materially change them.

Planning per-action breakdown is coarse/fine: mass background 1.04/3.22 ms,
local mass patches 1.31/5.04 ms, mechanical CSR 3.32/10.43 ms, electrical
0.35/1.42 ms, integration/gather 0.15/0.47 ms. Mechanical CSR becomes the
largest projected fine-plate term. Mass remains consequential, but the old
global sparse inverse no longer dominates to the same extent. The fine CSR
projection has about 656 million nonzeros and is memory-bandwidth sensitive;
its fill is not measured by a production assembly in this phase.

The H100 scenarios use different gains for memory-sensitive tensor/CSR work,
bounded local dense work and electrical work. They do not scale the entire
workload by peak FP64 throughput. Two full actions are required per fourth-order
step, 58,800 steps / 117,600 actions per mesh, with unchanged 350-us duration.

Memory planning ranges are coarse **5–10 GB VRAM / 25–60 GB RAM** and fine
**14–30 GB VRAM / 75–180 GB RAM**, not measured full-assembly peaks. Preparation
uses actual factor dimensions plus 35% allowance and retains 68-GB device /
210-GB host budgets, within the user's 80/251-GB target. Native workspace and
actual destination free-memory checks are mandatory. Original CPU global mass
reference LU factors, including Cartesian duplicates, remain an initialization
and host-memory limitation. Local lifts and H are recomputed on execution;
only valid local inverse/stability caches are reused. Removing that duplicate
setup is a future improvement, not an implemented claim.

Raw probe data is about 1.17 GB per mesh; state snapshots about 1.49/4.67 GB,
plus derived frequency fields, meshes, figures and scratch. Existing buffered
copies/journals remain unchanged. Recording overhead is not measured on a
full plate; the forecast budgets include recording, FFT reconstruction,
scientific rendering and postprocessing separately. Reserve at least 50 GB
free and more for archival retention. No scientific output is dropped.

## Stability, launch status and limitations

Selected time step remains **5.9523809523809525 ns**, uniform plain fourth
order. It is below previously established sufficient cutoffs about 9.570 ns
coarse / 6.348 ns fine. Original spectral bounds/caches and temporal receipt
are reused; actual local mass error inflates the acceptance score. Acceptable
steps are not halved. Above-threshold or failed equivalence stops propagation
and records failure. There are exactly two sequential spatial configurations,
no automatic temporal, extra spatial or intact runs.

The new candidate is ready for **manual destination preparation and static
verification**, followed by manually authorized full-plate convergence testing.
Component verification does not establish full-system temporal, spatial or
defect-voltage convergence. The original profile and archive remain fallback.
The new package is inactive; commands are in the
[manual README](../offline/defect-structured-mass/README.md).

## Research basis

* [Buzbee, Golub and Nielson, direct separable methods](https://doi.org/10.1137/0707048)
  and [fast direct tensor solvers](https://doi.org/10.1137/S1064827597317016):
  separability and boundary/Schur correction motivate the algebraic extension.
* [Göddeke and Strzodka, cyclic reduction on GPUs](https://wwwold.mathematik.tu-dortmund.de/~goeddeke/pubs/pdf/Goeddeke_2011_CRT.pdf):
  parallel line solves. TRAXIS retains FP64; the paper's mixed-precision results
  are not used as accuracy evidence for this implementation.
* [Benzi, Cullum and Tůma, robust approximate inverses](https://www.cs.emory.edu/~benzi/Web_papers/bct.pdf):
  sparse inverse preconditioning. The contraction and fixed polynomial error
  bounds here are independently recomputed for each physical local matrix.
* Professional Pogo, CIVA SHM and NASA benchmark comparisons remain documented
  in [the previous audit](defect-targeted-performance.md). Their different
  mass and sensor formulations are not directly interchangeable with this
  resolved coupled consistent-mass model.

Machine-readable evidence, per-frequency errors and hashes are archived under
`docs/evidence/defect-mass-algorithms/`. Raw component arrays remain in this
worktree's `outputs/defect-mass-algorithms/run-001/`.
