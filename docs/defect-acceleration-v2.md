# Unified defect solver: measured acceleration and inactive H100 package

Work continues from `12e6455` on `research/defect-unified-transient`. **No full
plate, shortened production-plate transient, RunPod connection, remote command,
upload, dependency installation or pod action was performed.** The 350-us runs
below are independent 150-by-50-mm local components (9,657 DOFs), not shortened
500-by-500-mm plates. Larger changing-state tests use 143,937 DOFs. A separate
35-mm contact model checks the actual fine PZT discretization.

## Decision and measured improvement

The selected new profile combines compact electrical corrections, sparse
electrode readout, shared Cartesian mass systems, fixed FP64 residual-corrected
mass inversion, persistent native GPU plans, fused uniform updates and **plain
fourth-order integration at exactly 5.9523809523809525 ns**. It uses 58,800
steps and two full operator actions per step. The existing LF2 solver and LTS
algorithm are preserved; an accelerated 1.9936204146730464-ns LF2 config remains
the conservative time-integration reference. Neither changes production defaults.

Directly measured combined improvements, without multiplying isolated factors:

| Local test | Original | New | Speedup | Numerical comparison |
|---|---:|---:|---:|---|
| 350-us intact component, same LF2 grid | 291.482 s | 85.578 s | 3.406x | Combined exact/roundoff-level changes |
| 350-us defective component, same LF2 grid | 530.574 s | 130.632 s | 4.062x | Worst voltage/charge difference across all cases 7.62e-10% |
| 350-us intact component, new fourth-order grid | 291.482 s | 56.408 s | 5.167x | Includes new temporal discretization |
| 350-us defective component, new fourth-order grid | 530.574 s | 86.750 s | 6.116x | Worst total/defect voltage or driven-charge difference 0.030686% |
| Current coarse PZT, larger component | 10.459 s / 512 LF2 steps | 3.432 s per simulated us, fourth order | about 2.99x at equal simulated duration | Static action error <8e-16; source-free discrete-energy check |

These are local RTX 3060 Ti measurements, not H100 or full-plate measurements.
The larger-model result is a more cautious extrapolation basis than the 6.12x
small-model result. Graph replay includes changing states and observations;
long-run propagation timings exclude assembly, final reconstruction and file
postprocessing. Recording/checkpoint costs are measured separately.

## Existing implementation and research-branch audit

The review includes the `be41183` spectral research, exact thickness mass work,
defect workload/reduction audits, unified completion at `12e6455`, independent
method qualification, frozen fine PZT qualification, and the previous inactive
launch package. Their implementations remain present.

| Earlier method | Current status / decision |
|---|---|
| Sparse 3-D PZT mechanics, implicit dielectric elimination, identical-body electrical batching | Already active; retained inside the new compact adapter. No dense global electrical Schur complement. |
| Exact extrusion/thickness integration and region/leaf consistent-mass condensation | Already active; reused, including condensation and state reconstruction. |
| Cached native SpSM analysis, persistent factors/buffers, CUDA graphs | Already active; retained. New bounded dense planar factors use a persistent native FP64 Dgemm bridge. |
| Broadband reconstruction | Already active. One propagation kernel reconstructs all six frequencies; new fourth-order forcing receives its own source-aware reconstruction. |
| Shared-node contact, work-adjoint force transfer and constrained consistent inertia | Already active; unchanged. No penalty, smoothing, adhesive change or fitted correction. |
| Mass-compatible aluminum LF2(2) | Preserved and independently established previously, but not selected. It still invokes global actions and a nonlocal mass projector; it does not provide inexpensive region-restricted execution. |
| Old aligned Q5/GLL bulk kernels | Preserved. Their geometry and diagonal-mass assumptions are incompatible with the current curved Q2/Gauss/consistent-mass reference. Substitution would change the numerical model. |
| Degree-6 PZT reduction / 32 modes | Frozen older geometry remains qualified. Current full-circle 7-mm coupon gives 0.2897% upper voltage discrepancy; added response shifts still give 0.2782%, failing the preferred 0.1%. Disabled here. |
| Narrow thickness reduction, causal reduced ports, fused modal substeps | Preserved. Earlier thickness/causal combinations did not show meaningful independent/combined acceleration; modal fusion requires a qualified reduced region. No new full-layout basis is assumed. |
| Earlier GLL/hybrid mass alternatives | Preserved experimental implementations. Not promoted over the full consistent-mass accuracy reference. |
| Previous screening and two-mesh scheduler | Original implementations retained. New scheduler reuses certificates, checkpoint/journal infrastructure, comparison and visualization routines. |

## Independent operator experiments

The 143,937-DOF component uses the current coarse 4,005-node PZT, actual 7-mm
diameter, 0.2-mm thickness, 3.175-mm aluminum and D30-by-1.50-mm recess.
All entries below are measured graph-replay times, not predictions.

| Implementation | Local cost | Result |
|---|---:|---|
| Reference complete action | 19.93–20.01 ms | Numerical oracle |
| Reference mass inverse | 17.94–18.06 ms | Dominant cost, about 90% of full action |
| Compact electrical corrections alone in complete action | 19.62 ms | About 1.016x; retained for eliminating empty global rows |
| Shared scalar factors / multiple RHS alone | 21.25 ms mass | Slower alone; useful in the successful replacement mass architecture |
| Fixed Chebyshev mass inversion | 29.97 ms mass | Accurate, but slower; retained optional |
| Exact bounded-block Schur mass, target 256 | 16.26 ms mass | Modest improvement; larger 512/1024 blocks were substantially slower |
| Native SpSV for single-RHS factors | 14.59 ms mass | About 1.23x; optional fallback choice, not fastest |
| Native SpSV for every RHS | 18.48 ms mass | Slower than single-RHS-only selection |
| Symmetric local inverse, halo 4 / target 16, fixed corrections | 8.87–8.99 ms mass | About 2.0x; selected. Relative mass residual 5.43e-16 |
| FP32 / FP16 preconditioner coefficients, FP64 state/residual | 9.46 / 10.55 ms mass | Accurate in tests, but slower. Optional code retained; selected storage stays FP64 |
| Fused planar/thickness tensor mechanical operator | 2.91 ms | Slower than CSR mechanical work |
| Packed planar/thickness operator | 1.397 ms | Exact partial assembly, no full 3-D GPU stiffness; useful memory alternative |
| Compact + selected mass + CSR stiffness | 10.492 ms full action | 1.907x against paired 20.013-ms reference; error 6.33e-16 |
| Same combination, packed tensor stiffness | 10.898 ms full action | Correct, slightly slower locally; experimental H100 alternative |

The packed operator exploits exact planar/thickness separation; it is not
claimed to be full elementwise matrix-free sum factorization. At Q2, gathering,
scattering and intermediate work can outweigh the saved stiffness storage.
The inherited exact leaf mass algorithm is reused, not reimplemented.

The original sparse observation and fused-update changes were also timed
independently in changing-state runs: 10.265 and 10.512 seconds versus 10.459
seconds reference. Their isolated benefit is small at this size. The selected
combined LF2 trajectory took 5.513 seconds, with receiver error 1.25e-14 relative.
Individual speedups do not multiply. Early operator-check `parts.initialization_s`
included its benchmark; those fields are excluded from initialization conclusions,
and the harness now separates construction time.

## Mass mathematics and reliability

For each retained consistent-mass system A, form S=D^-1/2 A D^-1/2. B consists
of local Cholesky-inverse rows, symmetrized as (B+B.T)/2. The code computes the
actual rounded sparse product and the numerical bound q=||I-BS||_infinity,
with a declared floating-point allowance. It requires q<0.8 and chooses a
**fixed** number k with q^k<=1e-14. No residual-dependent stopping, previous-step
warm start, dropped consistent-mass term or diagonal physical mass is used.

The inverse polynomial is X=sum(j=0..k-1)(I-BS)^j B. It is symmetric; because
S^(1/2) B S^(1/2) has eigenvalues in [1-q,1+q], X is positive and its relative
energy error is bounded by q^k in exact arithmetic. This is numerically
equivalent inversion to a strict tolerance, **not an exact symbolic inverse**
or a mass-lumping formulation. FP64 residuals always use the original S.
The computed certificate is not interval arithmetic; measured residuals,
transients and energy tests independently check finite precision.

At the larger component's core, q=0.001738 and k=6. The two large planar systems
need five applications. Bounded PZT planar inverses are at most 2,048 by 2,048;
no dense full-domain inverse is formed. Cartesian sharing requires exact factor,
permutation and map identities. All fixed factors/buffers/plans persist through
capture. Invalid contraction, index range, ABI, budget or sharing causes a clear
failure; there is no silent CPU or old-backend fallback.

Matrix/source/options fingerprints and SHA-256 checks guard disk caches,
including the certificate metadata. The cache avoids repeating local inverse
construction during restart/preparation. Sorted grouping replaces an O(number
of groups times number of rows) coordinate scan. The final larger test recorded
47.76 s cold construction versus 1.35 s for the cached fourth-order owner;
this includes cold library/JIT work, so it is not a pure factorization ratio.
Warm raw mass construction had previously taken 13.04 s. Allocated device-pool
storage was about 555 MB and sampled RSS 2.64 GB; these exclude display/context
VRAM and are not guaranteed peak system usage.

## Time integration and six-frequency accuracy

For A=M^-1 K, plain fourth order uses

`u_next=2u-u_old-H²Au+H⁴A²u/12+H²b_eff*s_corrected`,

where `b_eff=(I-H²A/12)b` and `s_corrected=s+H²s''/12`. This factorized forcing
matches the ordinary smooth-forcing fourth-order formula through H^4; its
difference is O(H^6) per update. It is independently derived and tested, not
represented as a published fourth-order regional-LTS theorem. The mechanical
operator and physical drive remain unchanged. The actual electrode voltage is
always s. The postprocessor restores the direct capacitive charge using s,
while mechanical fields convolve the numerical forcing source.

Actual and numerical source arrays are archived separately with checksums.
There is no fitted phase, time shift, gain, frequency correction or clipping.
The four-component temporal comparison uses cubic interpolation onto the saved
LF2 time grid solely for comparison, disclosed in its receipt.

| kHz | Defect-induced voltage difference | Defect-induced driven-charge difference |
|---:|---:|---:|
| 50 | 0.000113% | 0.000097% |
| 100 | 0.000778% | 0.001209% |
| 150 | 0.003371% | 0.002946% |
| 200 | 0.008996% | 0.008846% |
| 250 | 0.025136% | 0.023500% |
| 300 | 0.029577% | 0.030685% |

Across intact, defective and their difference, worst envelope L2 is 0.004607%,
normalized-wiggle difference 0.029578%, carrier amplitude difference 0.034138%,
carrier phase difference 0.025961 degree, and minimum raw Pearson 0.999999956.
These are component comparisons against saved LF2 results, not experiments or
continuous-time ground truth. All individual rows are in
[the CSV](evidence/defect-acceleration-v2/all-frequency-component-results.csv).

An independent 1,341-DOF all-mode continuous/discrete coupon calculation covers
S0/A0 standing-wave loading at all six frequencies for 350 us. Worst upper
differences are 0.03902% for about 2-ns LF2, 0.08772% for about 3 ns, and
0.11915% for about 3.5 ns. Factorized fourth order at 5.95238 ns gives 0.00014378%.
This coupon has the actual physical PZT dimensions but not the production fine
discretization; it is not a propagating full-plate Lamb-wave validation.

On the larger changing-state component, measured cost per simulated us is
5.220 s for accelerated LF2, 3.432 s for plain fourth and 3.871 s for three-stage
Chebyshev at 7.86164 ns. Thus plain fourth improves the accelerated LF2 cost by
1.52x; Chebyshev is about 13% slower than plain fourth. It remains selectable and
experimental. Eight-stage Chebyshev near 20 ns meets 0.1% only on the coarse
all-mode coupon and is not qualified for the complete fine geometry.

The 93,495-DOF fine contact test uses the actual **12,439-node PZT**, identical
fine host/PZT thickness layers and original contact equations. CPU/GPU action
error is 7.67e-16. LF2/fourth/Chebyshev source-free modified-energy drift over
512 steps is <=4.45e-16. This establishes component implementation equivalence
and short stability; it does not establish 350-us fine-mesh voltage accuracy.

## Stability, restrictions and remaining opportunities

The original complete 81-DOF element pencils, cD electrical upper tensor,
checked geometry-reuse perturbations and certificate cache are unchanged.
They include consistent mass and receiver feedback. An acceptable step is
never automatically halved. LF2 uses H² lambda_upper<4; plain fourth uses the
connected interval H² lambda_upper<12, with a 2e-12 mass-solve allowance.
Chebyshev uses its connected polynomial interval and a 1e-9 numerical endpoint
root allowance. A failed bound stops before propagation and prints the cause.

Existing complete-geometry LF2 cutoffs are 5.52537 ns and 3.66512 ns; plain fourth
therefore permits approximately 9.5702 and 6.3482 ns. The selected 5.95238 ns is
below both. Each actual prepared mesh is checked again, reusing a valid cache.
Stability is not a temporal accuracy proof. Full-layout/fine-mesh long-record
temporal accuracy remains a qualification limitation; spatial agreement alone
must not be called proof that temporal error is absent.

The main remaining bottleneck is repeated consistent-mass sparse work and
memory traffic, not tiny electrical readout. Four to six local inverse actions
per factor stream substantial data. Regular bulk stiffness is a minority cost.
Exact region restriction cannot just drop the nonlocal mass-projector tails.
Temporal blocking needs those global dependencies or a very large halo;
capturing multiple steps in a CUDA graph is not genuine temporal blocking.
The new adapter does not claim otherwise.

TF32/general mixed-precision propagation is not enabled. FP32/FP16 coefficient
storage was tested with FP64 residuals and gave no local speedup. FP64 Dgemm
can use the destination vendor implementation; no unmeasured Tensor Core gain
is assumed. New arbitrary-order hp changes, reduced thickness physics,
hybrid plate/bulk models, full-layout reduced ports and localized implicit
integration are not declared implemented or qualified. Current PZT reduction
would also need its coupled-mass basis and stability requalified. These remain
possible larger architectural savings, not hidden options in the selected run.

## Conditional H100 estimates, not measured performance

The old eight-hour estimate used assumed 35/105-ms step costs, not a controlled
H100 measurement. Earlier 277-s broadband runs used a different mesh/operator
architecture and cannot calibrate this 3-D defective consistent-mass system.
Historical H100 NVL/PCIe logs also mix GPUs and implementations.

The new transparent model extrapolates the measured 10.492-ms current-component
action linearly in DOFs, counts both fourth-order actions, then applies H100/
RTX3060Ti throughput scenarios 4.5/3/1.5. The H100 PCIe has approximately 2 TB/s
bandwidth and 26-TFLOP/s FP64; bandwidth-sensitive sparse mass work cannot be
scaled by its FP64 peak ratio. Larger-domain sparse fill, effective bandwidth,
GPU clocks and CPU allocation remain unknown. The estimates can be wrong.

| Predicted work | Optimistic | Realistic | Conservative |
|---|---:|---:|---:|
| Coarse propagation, 1,309,857 DOFs | 42 min | 62 min | 125 min |
| Fine propagation, 4,114,125 DOFs | 131 min | 196 min | 392 min |
| Combined initialization/certification/reassembly | 12 min | 30 min | 65 min |
| Combined recording + reconstruction/figures | 14 min | 26 min | 53 min |
| **Two-run study total** | **about 3.3 h** | **about 5.2 h** | **about 10.6 h** |

One defective plate is therefore projected around 1.35 h coarse or 3.9 h fine
under the realistic scenario including overhead. These are not promises or a
measured reduction from eight hours. Local combined acceleration is verified;
an H100 full-plate speedup remains unmeasured. The study plan records the model
and assumptions so actual rates can replace them on manual execution.

Projected VRAM ranges are 2.6–8.5 GB coarse and 8.2–26.7 GB fine before final
workspace verification. Projected host ranges are 24–59 GB / 74–185 GB, with
possible higher assembly peaks. Destination preparation calculates actual
replacement-factor sizes with a 35% device allowance, checks declared 68-GB
VRAM/210-GB host working budgets and actual free memory. **No claim of verified
80-GB/251-GB fit** is made solely from projections.

Uncached stability screening previously measured 7.29/19.75 s on actual layout
element checks; valid cache reads took 0.022/0.049 s. Full assembly and mass-cache
building take additional CPU time. The prepare/execute separation still rebuilds
CPU reference assembly on execute; replacement inverse caches are reused.
These initialization costs are included above, not hidden as free preprocessing.

Recording stores about 1.17 GB uncompressed probe kernels per mesh, plus
1.49/4.67 GB full-state snapshots and approximately 5.65 MB source arrays.
These volumes exclude mesh/factor caches, checkpoint backups, derived fields,
videos and resumed historical blocks; keep >=50 GB free, preferably 100 GB.
Compared with the old step grid, raw probe traffic falls by about 3x; snapshot
cadence remains 5 us. Recording/figure estimates above are extrapolations.

## Recording, recovery, preservation and launch readiness

The original asynchronous lossless FP64 HDF5 block journal, sampled linear
field probes, full-state snapshots, VTK/ParaView export, scientific figures,
animations, telemetry, timing, voltage/envelope/wiggle/Pearson/arrival metrics
and manual verified result download remain available. Fourth-order fields use
the correct archived forcing. Actual drive voltage and direct charge are
restored explicitly. Unsupported modal separation and unrecorded full-domain
frequency fields are not synthesized.

Restart tests restore voltage, state and fields **exactly**, including snapshots
whose cadence does not divide the recording buffer. Driven-charge source
reconstruction errors are <=1.09e-16 relative. Derived-file deletion/recovery
and PNG/PDF/SVG/VTK generation pass on genuine saved 6-mm records. These test
figures are labelled component identity fixtures, never plate convergence.

One preexisting postprocessing bug was corrected: the numeric snapshot glob
now excludes `state-layout.npz`. That was the only changed file among 1,266
preexisting files; **all existing solver, LTS, stability and physical-assembly
files remain SHA-256 identical**. The old transfer tarball preserves the original
postprocessor too. All 64 registered frozen archives are rechecked. The new
operators, time adapter, workflow, tests and configs are separate files.

Exactly two spatial configurations remain: subdivision 4 with the original two
host/PZT layers, followed by subdivision 6 with the original three layers.
Plate 500x500x3.175 mm, D30/depth1.50-mm backside recess, two top 7x0.2-mm NCE51
PZTs at (150,250)/(350,250) mm, free edges, 350-us record and six 50–300-kHz
sources are unchanged. No intact or temporal refinement run is added. Available
compatible intact archives can be compared; absent archives do not trigger runs.
Success or discrepancy stops the schedule after the second mesh.

The **offline package is prepared for manual convergence testing**, conditional
on destination Python/CUDA native graph checks, actual complete assembly/memory
certificates and the explicitly incomplete full-layout temporal qualification.
It is not fully validated for dataset generation. The exact execution and
PowerShell monitoring/download commands are in
[the manual instructions](../offline/defect-optimized/README.md).

## Professional and mathematical precedents

- [MFEM tensor operator documentation](https://mfem.org/tperformance/) explains
  tensor basis evaluation and partial assembly. Our packed planar/thickness
  implementation is a compatible exact separation, not a claim to reproduce
  every MFEM matrix-free kernel.
- [MFEM static condensation](https://docs.mfem.org/4.8/classmfem_1_1StaticCondensation.html)
  describes eliminating interior coordinates and reconstructing them. The exact
  substructured mass experiment applies that algebra without deleting states.
- [Benzi and Tuma, SIAM J. Scientific Computing 1998](https://www.cs.emory.edu/~benzi/Web_papers/ainv.pdf)
  supports sparse approximate-inverse preconditioning. Our symmetrized patch
  construction and fixed contraction-certified corrections are separately derived;
  the paper is not presented as a certificate of this code.
- [NVIDIA cuSPARSE 12.9 API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespsv)
  supplies persistent analyzed SpSV solves and graph support. The separate SpSV
  bridge uses the documented nine-argument solve signature.
- [NVIDIA cuBLAS API](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#cublas-t-gemm)
  defines the fourteen-argument Dgemm call used for bounded planar blocks. The
  bridge verifies the same loaded CUDA-12 library/version as CuPy.
- [Grote, Michel and Sauter, stabilized LF-LTS](https://arxiv.org/abs/2005.13350)
  motivates stable polynomial/LTS filters. We do not claim its regional theorem
  for an unproved consistent-mass nodal mask or our fourth-order forcing variant.
- [H100 PCIe specifications](https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu)
  support hardware bandwidth/FP64 accounting, not application runtime guarantees.

Measured evidence is archived in [the evidence directory](evidence/defect-acceleration-v2).
Scientific visualization conventions and original HDF5/VTK precedents remain
documented in [the unchanged launch report](defect-h100-launch-package.md).
