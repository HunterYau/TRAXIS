# Further regional solver performance investigation

5 December 2026. Parent `f000aa4`; branch `research/defect-regional-performance`,
separate worktree `.worktrees/defect-regional-performance`. All previous
implementations, frozen references, production configurations and fallback
packages are preserved. No other worktree was written, and no full plate,
shortened full plate or RunPod operation was run. Tests/benchmarks were local
and sequential; other sessions/processes were neither controlled nor stopped.

The qualified additions reduce regular stiffness storage/work and global
tensor-mass memory traffic. The **40-minute fine-plate target is not established**.
The new conditional forecast is lower, but setup, local PZT work and scientific
postprocessing still matter. Exact numerical forecasts are in
[forecast.json](evidence/defect-regional-performance/forecast.json).

## Audit and active implementation

Reviewed the spectral research, defect workload/reduction/unified investigations,
the finalized two-mesh workflow, `926002c`, `8084d64` and `f000aa4`, their
benchmarks, and the preserved stability procedures before implementation.
The [preceding report](defect-mass-algorithms.md) documents the prior mass
architecture and unsuccessful current-geometry reduction attempts.

Already active and reused unchanged: full three-dimensional coupled PZTs,
consistent Gauss-6 mass/quadrature, exact extrusion and leaf condensation,
sparse mechanical/electrical coupling, separated dielectric inversion,
identical-body electrical batching, shared Cartesian mass RHS, compact
electrode readout, native cuSPARSE/cuBLAS plans, CUDA Graphs, fixed buffers,
fourth-order source correction, broadband reconstruction, checkpointing,
buffered scientific journals, telemetry and all convergence metrics.

New constructor adapters select the operators. They inherit the original
fourth-order `_forces`, `apply` and `advance` methods by identity. The LTS
research adapter likewise inherits the original LF2(2) update. SHA-256 checks
cover 1,421 preexisting source/config/test/doc/offline files, unchanged; Git
changes are additions. See [preservation.json](evidence/defect-regional-performance/preservation.json).

## Exact stiffness: regular tensor background and physical patches

The original weak elasticity matrix is decomposed as

```
K = R_E^T K_rectangle R_E + sum_j R_j^T delta_K_j R_j .
```

R_E embeds actual exterior coordinates into the auxiliary rectangle, with
virtual interior displacements zero. Each local correction retains the full
physical defect/PZT block and subtracts the auxiliary boundary block. Outside
the three windows the original mesh is Cartesian. Their conforming boundaries
have no omitted interior-to-exterior stiffness connection. The decomposition
is checked against the assembled physical K, not accepted from geometry alone.

For isotropic aluminum, M, C, C^T and S are the original one-dimensional weak
mass, derivative and stiffness forms. For i != j,

```
K_ij = lambda C_i^T C_j M_k + mu C_i C_j^T M_k .
K_ii = (lambda+2mu) S_i M_j M_k
       + mu M_i S_j M_k + mu M_i M_j S_k .
```

Separate z, y and x contractions evaluate these terms without a global 3-D
CSR matrix. All natural boundary terms remain. This is assembled 1-D sum
factorization, not substitution of a strong Navier stencil or mass lumping.
Curved defect/PZT regions retain their original sparse 3-D stiffness and
electromechanical equations. Local corrections are combined into one sparse
block diagonal action; their coordinates are disjoint, so no atomic scatter
or additional constraint is introduced.

An independent 3-D element assembly verifies the tensor identity, rigid motion
and nonzero natural boundary reaction under uniform strain. Global component
actions agree at approximately 1e-15–5.4e-15 relative. The destination preflight
also verifies the complete assembled layout before any propagation.

| Coarse 143,937-DOF component stiffness | GPU ms | Decision |
|---|---:|---|
| Original CSR | 0.942 | Retained reference |
| New FP64 sum factorization | 0.592 | 1.59x faster |
| FP32 intermediate scratch, FP64 accumulation | 0.739 | Slower; excluded |

The initial direct 125-point node stencil was correct but slow on the tiny
component: 0.806 ms thread / 0.221 ms warp versus 0.060 ms CSR. Replacing it
with directional contractions addressed that failure. Both versions remain.
FP32 scratch errors were only about 2.7e-8–3.4e-8 relative in static actions,
but it was also slower at actual background sizes. It was not promoted or
declared transient-qualified merely because its static error was small.

Actual-size static auxiliary elasticity, **without** PZTs, physical excitation
or time steps, measured 2.026 ms coarse and 5.508 ms fine, with CPU agreement
about 2.5e-16. Fine scratch is approximately 250 MB plus field/index arrays.
These measurements support the bulk projection rather than relying only on
small-component speedup ratios. They are not plate propagation benchmarks.

## Exact mass: shared-memory PCR and all local reflection sectors

The `f000aa4` tensor/patch Schur formulation is retained. The new line solver
uses the same Q2 bubble elimination and precomputed cyclic-reduction
coefficients. A tiled packing operation gives each block a contiguous line;
all PCR iterations execute in shared memory, followed by reconstruction.
Unused global ping-pong scratch is released. Every value remains FP64.
This blocks **linear-solver iterations**, not physical time steps.

| Static auxiliary mass inverse | Original ms | Blocked ms | Speedup |
|---|---:|---:|---:|
| Coarse 305x273x5 | 1.537 | 1.013 | 1.52x |
| Fine 457x409x7 | 4.622 | 3.248 | 1.42x |

Errors remained about 4.3e-16 / 5.4e-16. An early experiment exposed a genuine
construction-stream readiness issue: device `stack()` of immutable coefficients
could race a nonblocking replay stream. The new constructor completes that
preparation before exposing the owner; repeated tests and integrated execution
then passed. No failed candidate was selected before correction.

The previous all-sector planar mass implementation was revisited because the
fine local factors exceed the small dense-factor range. All four XY reflection
characters are retained and recombined for arbitrary RHS; **no physical wave
symmetry or mode is discarded**. The global field may be asymmetric. Invariant
local matrices are checked, and the numerical inverse-energy error allowance
is included in stability screening.

On the actual 12,439-node fine PZT contact, complete mass cost was
4.521 ms local hybrid / 4.415 ms dense / 3.642 ms all-sector. The fine
150x50-mm two-PZT/recess mass component measured 11.409 ms reference versus
9.510 ms all-sector plus blocked tensor, a directly measured 1.20x combination.
Error was 3.15e-15 relative. This is not the product of the 1.42x bulk and
1.24x contact ratios. Coarse local factors remain hybrid because small-sector
launch overhead can erase the advantage.

## Combined voltage, phase, energy and performance

| Independent component check | Reference | Combined | Interpretation |
|---|---:|---:|---|
| 36,849-DOF static complete action | 1.366 ms | 1.142 ms | 1.20x measured |
| 143,937-DOF static complete action | 4.039 ms | 3.900 ms | 1.04x; small gain, timing variation matters |
| Actual fine-contact 512 steps | 6.880 s | 6.325 s | 1.09x measured |
| 350-us coarse independent intact component | 79.146 s prior | 79.430 s | Essentially unchanged |
| 350-us coarse independent defective component | 82.071 s prior | 82.015 s | Essentially unchanged |

The small components devote much more work to local patches than the complete
plate. Fixed launch costs make gains nonuniform. No large whole-transient
component speedup is claimed from the isolated kernel ratios.

Fine-contact constructor/setup measured 24.01 s reference versus 18.43 s
combined, excluding the common physical-model assembly. Cache/context order
affects this component comparison; it is not used as a claimed whole-H100
initialization speedup. Preprocessing and memory rows are retained individually.

Across all six frequencies, total and defect-induced receiver voltage,
envelope, normalized carrier and driven charge, worst 350-us added discrepancy
was **3.33e-10 percent**. No amplitude fitting, time interpolation or phase
correction was used. Maximum significant-spectrum phase difference was
2.21e-9 degrees; envelope-peak sample indices were unchanged. The latter is
not a separate mode-resolved arrival-time qualification.

The actual fine-PZT 512-step coupled component had voltage discrepancy
1.79e-11 relative, state 7.78e-11, and modified-energy drift 2.22e-16. It uses
the actual fine body/layer discretization, but only a 35-mm independent contact
and approximately 3.05 us of random-IC evolution. It is **not** a full-record
fine-layout driven/defect-voltage convergence test. All-sector mass and new
stiffness are algebraically compared to independent reference factors/K.

Interface displacement/force maps are unchanged transposes of the original
conforming maps; electrical capacitance/loading and all charge terms remain.
The 6-mm recording test resumed bit-identical states, voltages and fields;
six-frequency direct-charge correction agreed within 1.1e-16 relative.
Both selected local-factor algorithms were exercised separately in these
restart fixtures, including the fine profile's all-sector native plans.
Thirty-seven relevant tests pass. Raw evidence and CSV per-frequency errors
are in [the evidence directory](evidence/defect-regional-performance/).

## Time integration and other research decisions

| Direction | Implementation/qualification in this phase | Final selection |
|---|---|---|
| Tensor mass + original mass-compatible LTS | New owner plumbing; original LF2(2) and Riesz projector, 24 component steps, recurrence error 9.51e-16 | Not selected: 2.983 ms/step, projector alone 1.294 ms; no reduction in global dependencies or full-record accuracy qualification |
| Thickness/PZT IMEX | New consistent-mass coupled CPU/GPU prototype; exact all-mode analytic charge comparison over 350 us, six frequencies | Experimental; no scalable full-plate implicit operator |
| Exact shifted thickness fast diagonalization | New all-mode generalized eigenbasis for regular bulk shifted mass; independent tensor/direct solve tests | Available prototype; does not solve coupled patch exceptions |
| Plain fourth order | Existing recurrence/source correction reused by identity | Selected at unchanged 5.952380952 ns |
| Fourth-order Chebyshev / larger steps | Prior extra-action and temporal evidence audited | Not repeated/promoted without a materially better qualified regional implementation |
| Causal dynamic condensation / fused modal substeps | Preserved implementations audited; dependent on a qualified actual-geometry reduced region | Disabled; exact mass/stiffness changes do not repair the previously failed reduced basis |
| 32-mode PZT reduction | Reuse `f000aa4` actual 7-mm qualification, not old smaller-body qualification | Disabled; 0.663% even after response enrichment exceeded preferred 0.1% |
| Narrow thickness / hybrid diagonal mass | Existing results retained; interface/mass approximation would need new current-geometry qualification | Not selected; no resolution, mass or physics reduction |
| Genuine multi-time-step GPU blocking | Dependency audit | Not implemented: global consistent inverse/electrical coupling invalidate a simple local stencil tile |
| Hybrid analytical–FEM | Prior finite-boundary/evanescent/contact formulation audit | Unimplemented: infinite/periodic propagation is not an equivalent replacement |

The IMEX experiment is independently derived, **not claimed as the full
Methenni et al. algorithm**. It uses Mbar=M+H^2 Kfast/4 with exact coupled
consistent M, full physical K, implicit host thickness and complete PZT terms.
At 5.95/9.92/19.84/37.88 ns its worst charge errors were respectively
0.0191/0.0525/0.209/0.751 percent. Modified energy drift was about 1e-15.
The bounded native GPU prototype measured 0.0731 ms/step at 9.92 ns versus
0.1417 ms plain-fourth at 5.95 ns (3.23x less work per simulated us in that
1341-DOF coupon). Its dense implicit inverse is explicitly limited to <=1800
DOFs and is not offered as a scalable plate solver.

Geometry-only diagnostics explain why it cannot simply replace the current
scheme: sampled critical fine-host elements have only 0.035–0.204% of their
highest-mode energy in the vertical derivative term. Thickness regularization
at 9.92 ns leaves local sufficient stability scores near 12, above cutoff 4.
This is a failure of the sampled sufficient certificate, **not a proof of
global instability**. The refined aluminum's in-plane scale remains. Larger steps
would require treating those regions implicitly or qualifying a tighter
assembled scheme, plus scalable coupled implicit solves. None is assumed.

The earlier cheap coordinate LTS projector remains rejected for its 2.94%
source-closure error. Exact reflection half-domain propagation is also not
silently enabled: it has different mass groups, recorded-field reconstruction
requirements, and restricted physical symmetry. Local all-sector mass solves
do not make that approximation. Current exact tensor solvers make a future
two-group parity adaptation worth investigating, but it is not implemented.

## H100 forecast, memory and outstanding work

See [forecast.json](evidence/defect-regional-performance/forecast.json) for every
phase, scenario assumption and total. The forecast uses actual-size static
background measurements, current-geometry local mass and coupled fine-contact
costs. Coarse patch stiffness subtracts an explicitly estimated background
component; fine patch stiffness uses two measured PZT contact costs plus a
20% defect allowance. Those patch projections need hardware verification.

The H100 model uses separate conditional gains for tensor memory traffic,
sparse patch work and electrical calculations, not the card's peak FP64 ratio
applied to the whole simulation. Individual speedups are not multiplied.
Initialization/screening and recording/postprocessing allowances are preserved
from `f000aa4`, rather than reduced to make the target appear achieved.

| Conditional H100 PCIe, minutes | Optimistic | Planning | Conservative |
|---|---:|---:|---:|
| Coarse propagation | 4.0 | 6.5 | 12.3 |
| Coarse including initialization/screening and recording/postprocessing | 18.0 | 31.5 | 67.3 |
| Fine propagation | 12.6 | 20.5 | 39.0 |
| Fine including initialization/screening and recording/postprocessing | 30.6 | 56.5 | 114.0 |
| Complete two-mesh study | 48.6 | 88.0 | 181.3 |

Compared with `f000aa4` planning estimates of 37.1/76.3 minutes, this projects
about 18% less coarse time and 26% less fine time, or a study reduction from
113.4 to 88.0 minutes. Those are **forecast improvements**, not measured H100
speedups. Forty minutes is possible in the optimistic fine scenario but is
not an established expected runtime. The unchanged initialization/screening
allowances are 15/20 minutes coarse/fine; recording/reconstruction/rendering
allowances are 10/16 minutes. Their uncertainty now materially limits the
usefulness of promising another small propagation-kernel speedup.

Fine planning cost per full action is 2.17 ms bulk mass, 4.09 ms local mass,
1.84 ms bulk stiffness, 0.55 ms local stiffness, 1.34 ms electrical, and
0.47 ms integration/gathers. At 117,600 actions this gives about 20.5 minutes
propagation. Local mass/electrical work now dominates more than bulk CSR
stiffness. Cold H100 initialization, CPU allocation/clock, effective bandwidth,
native workspaces and scientific I/O remain destination-dependent.

Steady VRAM planning ranges are **3–7 GB coarse / 6–12 GB fine**; full-layout
host-RAM ranges remain **25–60 / 75–180 GB**. These are projections, not measured
peaks. The destination prepares actual dimensions/factors with allowance and
retains **68-GB VRAM / 210-GB RAM budgets**, below the supplied 80/251-GB limits.
Native workspaces, actual free memory and complete assembly must pass there.
The local machine has 8 GB VRAM / about 16 GB RAM, so no full physical layout
assembly was attempted locally.
Allow approximately **4–9 / 8–16 GB peak VRAM** for initialization overlap,
allocator caches, library/graph workspaces and recording, pending destination
measurement. The unchanged 68-GB budget remains the authoritative guard.

Unchanged raw recording: about 1.17 GB probes per mesh plus 1.49/4.67 GB state
snapshots, and derived fields/figures/mesh/scratch. Reserve >=50 GB free.
Recording overhead on a plate has not been measured. Full CPU K/M assembly,
three reference Cartesian factorizations, repeated preparation/execution
assembly, local lifts and electrical solves remain costs. There is no claimed
new speedup in the unchanged scientific rendering pipeline.

Further useful work could include a source-consistent genuinely regional
scheme, region-implicit treatment of the **in-plane** contact restrictions,
exact initialization/factor reuse, actual-geometry qualified port reduction,
two-group exact parity specialization when physically eligible, and shared
kernel FFT reconstruction. Each needs its own evidence; no unimplemented
benefit is included in the forecast.

## Launch status and preserved scientific scope

The separate candidate is ready for **manual destination preparation and
static GPU verification**, followed by manually chosen full-plate convergence
testing. All original physical parameters, two PZTs, coarse/fine spatial
meshes, six frequencies and 350-us duration are unchanged. There are two
sequential broadband runs, no automatic temporal refinement, third mesh or
intact run. Compatible intact archives are used only through the existing
matching rules; none is supplied by default.

Original theoretical-cutoff acceptance, cache checks and numerical inverse
allowances remain. A valid step is accepted unchanged; a failed check stops
propagation and records the cause. Nothing controls the pod lifecycle.
The recording, quantitative comparisons, arrival reliability labels,
postprocessing, VTK and scientific visualization pipeline are unchanged.

Whole-layout spatial/temporal convergence, fine-layout 350-us voltage accuracy,
actual H100 performance and full-layout peak RAM remain unverified. Component
equivalence does not establish full-system validation. All new approximations
remain optional or excluded; the launch package selects exact FP64 algebra.
Commands are in [the manual README](../offline/defect-regional/README.md).

## Research basis

* [MFEM tensor assembly/partial assembly](https://mfem.org/tperformance/):
  tensor-product basis/quadrature contractions and separation of geometry,
  restrictions and operator action. Our implementation retains local assembled
  curved patches instead of calling them fully matrix-free.
* [Göddeke–Strzodka, GPU cyclic reduction](https://wwwold.mathematik.tu-dortmund.de/~goeddeke/pubs/pdf/Goeddeke_2011_CRT.pdf):
  line parallelism/shared memory. We retain FP64 throughout.
* [Methenni et al., thickness IMEX](https://doi.org/10.1002/nme.7393),
  [Inria project explanation](https://radar.inria.fr/report/2020/poems/uid0.html):
  motivate directional implicit treatment. The publisher abstract describes
  partial lumping; the full article algorithm was unavailable here. Our coupled
  full-consistent-mass prototype is independently derived and separately tested.
* [Diaz–Grote, energy-conserving LTS](https://doi.org/10.1137/070709414),
  [stabilized LF-LTS](https://doi.org/10.1090/mcom/3650):
  motivate regional work, not deleting consistent-mass tails or assuming an
  arbitrary forced projector is valid.
* [Prior professional benchmark comparison](defect-targeted-performance.md):
  Pogo/CIVA SHM/NASA methods differ in mass, discretization and sensor models;
  their published runtimes cannot be transferred directly to this problem.
