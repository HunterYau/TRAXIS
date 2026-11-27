# Spectral solver optimization research

Branch: `research/spectral-solver-optimization`, based on
`research/q2-plate-interface-audit` at
`5a0e5d7fcd498edef6bb20a30a41125bb6859535`.

The recommended result of this investigation is the **separate exact
consistent-mass adapter**, with mapped aluminum actions, grouped electrical
elimination, and exact thickness mass condensation. On the local RTX 3060 Ti,
its tested full/local operation pair took **23–24% less time than the existing
batched implementation**. This is a component measurement, not a full-simulation
speedup. The optional GLL approximation was faster but exceeded the provisional
1% threshold in the startup response; it is **not accepted as a general
replacement**.

No full plate, shortened full-plate benchmark, RunPod connection, upload, pod
action, or production scheduler change was performed. All original solver,
integration, material, mesh-generation, configuration and test files remain
unchanged. All task implementation files are additions.

## Architecture and decisions

The existing physical model is three-dimensional small-signal linear
piezoelectricity. Its mechanical operator includes elastic stiffness, exact
interior dielectric elimination, and the existing ideal-open electrode term:

`K_eff u = K_E u + B_i D_ii^-1 B_i^T u + g (g^T u)/C`.

The final term is included only for open ports; the voltage-driven source and
all existing signs, capacitances and interface maps are retained. Mechanical
displacements map through `T`; transferred forces use `T^T`. Mechanical mass is
`D_host + T^T M_body T`, including off-diagonal constrained interface terms.

Earlier implementations and the source review establish:

| Existing implementation | Confirmed behavior | Decision |
|---|---|---|
| Dense/precomputed spectral PZT | Large stored Schur/operator payload; retained as a reference | Do not return to dense spatial inverses |
| `spectral_partial.py`, `gpu_spectral_partial.py` | Existing Q2, six-point Gauss tensor partial assembly; geometry and basis cached | Reuse its formulation and kernels |
| `gpu_cached_lu.py`, `gpu_native_cusparse.py` | Persistent exact LU, cuSPARSE analysis and buffers; native bridge supports graph capture | Reuse; no dependency or ABI changes |
| `gpu_local_aluminum.py:52–92` | Expands hybrid vectors into parent grid, applies all parent elements, gathers, adds refined blocks and subtracts replaced parent blocks | Eliminate redundant parent actions and whole-grid expand/gather |
| `gpu_local_aluminum_batched.py` | Already batches five independent mass supports and three Cartesian RHS | This is the important performance comparator, not just the older sequential implementation |
| `gpu_spectral_matrixfree.py:80–102` | Three PZTs processed sequentially despite identical component dielectric factors | Process their tensor actions together and use three electrical RHS |
| `gpu_lts_optimized.py` | Reused vectors, fused updates and graph replay already present | Preserve bytecode, source sampling, fine projector and recurrence |

There is no new CPU fallback in the time-step action. CPU work remains in
initial geometry/matrix assembly and sparse factorization. Device transfers and
analysis for the added operators occur before capture; fixed device buffers
are reused. Periodic host-visible progress/energy checks remain as before.

The old H100 NVL log recorded about 5.57 coarse steps/s; a later H100 PCIe log
recorded about 13.34 with batched mass. Different GPUs, run histories and
incomplete runs prevent attributing that difference solely to the adapter.
Those historical rates were not used as a controlled benchmark here.

Tensor partial assembly is the same approach described by
[MFEM's tensor operator documentation](https://mfem.org/tperformance/).
Persistent analysis/solve ownership follows the
[NVIDIA cuSPARSE SpSM contract](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespsm).

## Equivalent changes, implemented separately

### Direct mapped aluminum actions

`traxis/gpu_spectral_solver_optimized.py:MappedHost` evaluates only retained
parent elements, directly gathering their nodes through the hybrid index map,
then adds positive refined-block actions. The element constitutive arithmetic,
quadrature, constraint projections and refined block kernels are unchanged.
Algebraically this replaces `K_parent + K_refined - K_replaced` with the same
assembled operator. FP64 accumulation order can change at roundoff level.

Initialization rejects a retained element referencing any removed node and
guards 32-bit device scalar indices. Retained-element topology is checked in
small chunks. All original host objects remain available for fallback.

### Grouped tensor and electrical actions

`GroupedPZT` groups only attachments sharing the **same component object**.
Three K/B-transpose tensor actions launch together; one unchanged dielectric LU
solves three RHS; the B correction launches together. Interface maps, poling,
port conditions and `g g^T/C` remain distinct for each body. Different component
objects form separate groups, with no assumption that equally sized matrices
are equal. The existing six-point Gauss kernel is reused with a batch index.

This changes scheduling and buffer layout, not equations or dielectric
quadrature. No dense electrical inverse or tolerance-based iterative solve is
introduced. Handles, descriptors, analysis and buffers persist through capture.

### Exact thickness mass condensation

`traxis/spectral_mass_research.py:CondensedMass` and
`traxis/gpu_condensed_spectral_mass.py:CondensedBatchedMass` exploit the current
extruded geometry. In coordinate-derived XY-by-Z ordering the scalar consistent
mass is `M_body = A_xy ⊗ Z`. The implementation reconstructs and compares this
identity against the original assembled mass, rejecting a relative discrepancy
over `2e-12`. This is an identity check, not a mass approximation. Top and bottom
contacts and multiple thickness layers are supported by the CPU formulation.

Let `c` be the tied thickness plane, `f` the free planes and `P` the original
host-to-contact interpolation. Define:

```
J = inverse(Z_ff)
k = J Z_fc
beta = Z_cc - Z_cf J Z_fc
S = D_host + beta P^T A_xy P
r_h = f_h - P^T sum_z(k_z f_f,z)
h = S^-1 r_h
u_f = (A_xy^-1 applied independently to f_f) J - (P h) k^T
```

Only the tiny thickness matrix is inverted densely. The XY and projected host
Schur factors are sparse direct LU. Their RHS are independent, so the GPU
combines these factors with the unchanged aluminum boundary mass factors into
one block-diagonal cuSPARSE solve. For one Q2 thickness layer there are six RHS
(two free planes times three Cartesian components); unused padded columns are
zero and remain isolated. The solve packs the original input before any
in-place overwrite. Overlapping mass supports are rejected.

This avoids factorizing the entire coupled three-dimensional mass support and
retains its exact algebra. It is different from diagonal lumping and from an
approximate Schur complement. CPU tiny tests show that smaller matrices do not
guarantee a speedup: the tiny CPU version was 0.34× the original solve speed.
The measured GPU result, rather than that CPU prototype, motivates retaining
the optimized path.

No LTS source file is changed. The separate adapter clones the original
executor's code object with only its operator factories replaced. The p=2
recurrence, coefficients, source samples, projection, diagnostics and checks
are retained. No full-system LTS stability certificate is asserted by this
research adapter; unsupported policies raise explicitly.

## GLL mass research option

`traxis/gpu_gll_spectral_mass.py` uses nodal GLL quadrature for **body mechanical
mass only**, leaving mechanical stiffness, piezoelectric coupling, dielectric
quadrature, electrodes, material, interface map and mesh unchanged. It is
explicitly opt-in via `gll_mass=True`; the default and recommended exact path
retain consistent mass.

A diagonal body mass is **not** a diagonal coupled mass. The contact block is
`D_host + P^T diag(m_contact) P`, retained and solved sparsely. Free body DOFs
are diagonal and independent. The original constrained aluminum boundary mass
is unchanged. An inexpensive batched solve handles those host blocks, with
pointwise division only on genuinely diagonal DOFs. The adapter also supplies
the matching mass diagonal and quadratic energy calculation; it does not
report consistent-mass energy while stepping with GLL mass.

[Teukolsky's GLL mass analysis](https://arxiv.org/abs/1412.2276) motivates exact
low-rank corrections in affine tensor settings. Its one-dimensional rank-one
inverse cannot simply be applied independently to each assembled curved disk
element and assumed to invert the globally constrained mass. This investigation
instead uses verified exact extrusion structure for the equivalent path.

On the nominal mapped meshes, numerical eigenvalues of
`M_GLL^-1/2 M_cons M_GLL^-1/2` ranged from 0.064 to 1.00433448 (six rings) and
1.00376001 (eight rings). Residuals were below `1e-10`. Thus **GLL mass dominance
must not be assumed** on this geometry. These eigenvalues are diagnostics, not
rigorous production certificates.

For the research adapter a conservative element row-sum bound is used:
`alpha >= max_e ||diag(m_e)^-1/2 M_e diag(m_e)^-1/2||_infinity` with a `1e-10`
roundoff cushion and `alpha >= 1`. Assembly and the unchanged interface
congruence preserve `M_cons <= alpha M_GLL`. Therefore an existing ordinary CFL
bound transfers conservatively by dividing its timestep by `sqrt(alpha)`.
Measured alpha was 1.77054205 and 1.76490757. This is deliberately conservative;
it does not certify the p=2 LTS effective operator. Production timesteps and
schedulers were not altered.

## Component validation and accuracy

The machine was the user's RTX 3060 Ti, 8 GiB VRAM, approximately 16 GiB RAM.
Available host RAM was about 5.6–5.8 GiB; one check found 6,169 MiB free GPU
memory. Existing local CuPy 14.2 and CUDA-12.9 libraries were loaded; no package
was installed. The CUDA driver/library distinction is unchanged.

The GPU fixture is **80 × 40 × 1 mm**, Q5 host elements (8 × 4 × 1), two local
12 mm refinement patches with target four subdivisions, and three NCE51 PZTs:
one top voltage actuator, top and bottom open receivers. Radius is 5 mm and
thickness 0.5 mm; Q2 has 64 polygon sides and one thickness layer. Six rings
give 7,875 PZT nodes and 90,108 regional mechanical DOFs; eight rings give
9,411 and 99,324. Aluminum uses the unchanged `Material()` values: 68.9 GPa,
Poisson ratio 0.33 and density 2700 kg/m³. The PZT uses the unchanged versioned
NCE51 profile, density 7850 kg/m³. The physical properties are not fitted.

The GPU fixture's host is deliberately much smaller and less refined than the
production host. It is a component test, **not** a shortened production plate.
Its performance and interpolation coverage cannot establish full plate speed
or full-system accuracy.

Validation included:

- 20 CPU tests: 19 passed, one existing native Elmer regression skipped because
  `TRAXIS_ELMER_HOME` is absent. Tests include exact mass inverse/roundtrip on
  both contact faces and one/two thickness layers, rejection of nonseparable
  mass, retained GLL contact off-diagonals, projected mass-bound inequality,
  original tensor reciprocity, electrode topology, host constraints and mass.
- Six- and eight-ring FP64 GPU random full/local actions, CPU-vs-GPU mass
  inversion, ordinary-vs-captured graph actions, and mass quadratic energies.
  Worst exact-path discrepancy was below `1.2e-15` relative. Native analysis
  occurs before capture; capture and replay both succeeded.
- Manufactured complex S0 and A0 Lamb displacement fields at 50, 100, 150,
  200, 250 and 300 kHz exercise real/imaginary stiffness/electrical actions
  and all three port maps. These are operator parity tests, not solved
  propagating waveforms. Original port coefficients are identical by reuse.
- Sixteen-step regional source-startup parity with a collocated nonzero probe,
  so the trace test is not based only on distant receivers still being zero.
  Exact condensed traces differed by about `4.3e-16` and `8.1e-16`. A trace
  match this early cannot prove arrival times or late-time phase accuracy.
- Independent CPU harmonic electromechanical saddle solves for nominal PZTs:
  prescribed analytical S0/A0 interface motion at 1 nm, no fitted amplitude
  or phase. Independent Gauss-point electrode-weighted charge contributions
  sum to the net charge and reproduce `Q/C` within `1e-9` (typically below
  `1e-12`). Complex voltages, residuals, absolute differences and cancellation
  are saved for every frequency/mode.
- Nominal free-body resonance clusters near 150 kHz, prescribed 1 pC free
  electrical port responses across all six frequencies, and a separate
  12 × 12 × 1 mm Q2 4 × 4 × 1 bonded host patch under rim displacement.
  The bounded patch is a controlled numerical comparator; earlier audit
  concerns about its reflections/resonances still apply.

For the **equivalent** adapter, mass, stiffness, electrode observation and
interface maps are algebraically the same. This preserves resonance, charge
cancellation and phase in exact arithmetic. Component roundoff checks support
the implementation, but do not establish accumulated full-run errors or a new
LTS stability certificate.

GLL harmonic complex voltage differences versus consistent mass are percentages:

| kHz | Isolated S0, 6 rings | Isolated A0, 6 | Bonded S0, 6 | Bonded A0, 6 | Isolated S0, 8 | Isolated A0, 8 | Bonded S0, 8 | Bonded A0, 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.000642 | 0.000312 | 0.013633 | 0.000250 | 0.000574 | 0.000290 | 0.011472 | 0.000213 |
| 100 | 0.002364 | 0.000884 | 0.002234 | 0.000291 | 0.002104 | 0.000738 | 0.002017 | 0.000148 |
| 150 | 0.004536 | 0.035757 | 0.004372 | 0.019801 | 0.004000 | 0.031589 | 0.003890 | 0.017365 |
| 200 | 0.006024 | 0.033385 | 0.002625 | 0.044292 | 0.005193 | 0.030934 | 0.002244 | 0.038743 |
| 250 | 0.005026 | 0.019181 | 0.003594 | 0.029123 | 0.003989 | 0.018520 | 0.002742 | 0.029723 |
| 300 | 0.001214 | 0.000827 | 0.017512 | 0.050488 | 0.002214 | 0.002949 | 0.017471 | 0.043524 |

The maximum free-port voltage difference was 0.005417% and 0.004403%.
Independent isolated-body cancellation changed by at most 0.005021 and
0.004710 percentage points. Nominal resonance cluster shifts near 150 kHz
were at most 0.024620% and 0.020710%. Modes occur in nearly degenerate pairs;
individual MAC values of 0.52–0.98 reflect arbitrary rotation within those
pairs, so individual eigenvector identities are not treated as certain.
Eigenpair residuals were checked separately.

Harmonic phase differences in these lossless symmetric models were near
roundoff (maximum bonded difference below `2.4e-11` degrees). That does **not**
demonstrate broadband transient phase fidelity: these tests often constrain
the response to a real transfer factor times the imposed spatial phase.

The final same-timestep startup comparison lasted only 1.206 ns (six rings)
and 1.096 ns (eight rings), sixteen steps each. GLL trace relative differences
were **1.2362% and 1.4848%**, above the 1% gate. The tiny interval emphasizes
initial acceleration/internal high-frequency content rather than a completed
50–300 kHz received pulse. It is sufficient to reject blanket equivalence,
not to claim complete pulse errors of those sizes. Earlier benchmark JSONs
used an incorrect hard-coded label “16 ns”; those labels are superseded by
the explicit `trace_time_span_s` in the final GLL evidence. No time or phase
shift was fitted to reduce the discrepancy.

On a deliberately very coarse one-ring, eight-sided free PZT, some well-tracked
GLL resonances shifted 11–12%; poor-MAC pairings were also present. This is
not the nominal six/eight-ring result, but rules out assuming GLL is uniformly
accurate across meshes. Both coarse mass models were positive with no detected
negative physical modes. Their ordinary central-difference limits differed;
neither provides a production stability certificate.

## Measured performance

GPU event timing, same device and fixture, warmed kernels/analysis, medians
of three batches of eight graph replays. Each replay applies the full
mass-inverted stiffness action and the projected local mass-inverted action,
the principal pair used by one p=2 LTS coarse step. It omits source updates,
recording, periodic diagnostics and full-plate memory traffic. All timing
samples are saved; differences of about 0.1 ms should not be overinterpreted.

| Cumulative implementation | 6 rings, ms/pair | Incremental speedup | 8 rings, ms/pair | Incremental speedup |
|---|---:|---:|---:|---:|
| Older sequential reference | 49.692 | 1.000× | 57.098 | 1.000× |
| Existing batched mass | 26.754 | 1.857× | 30.945 | 1.845× |
| Add mapped host | 26.646 | 1.004× | 30.813 | 1.004× |
| Add grouped PZT/electrical actions | 22.441 | 1.187× | 26.151 | 1.178× |
| Add exact condensed mass | **20.226** | **1.109×** | **23.796** | **1.099×** |
| Optional GLL instead of consistent mass | 9.689 | 2.088× | 11.221 | 2.121× |

The equivalent adapter is **2.457× / 2.399×** the older sequential speed, and
**1.323× / 1.300×** the already-batched speed. The latter corresponds to about
24.4% / 23.1% shorter operation-pair time. The GLL row is a different numerical
mass and failed the startup gate; do not include it in the claimed accepted
equivalent speedup.

Ordinary GPU mass-inverse timing (includes input reset and ordinary launches,
not graph replay): six rings 18.55 ms sequential, 6.84 batched, 5.76 condensed,
0.48 GLL; eight rings 21.18, 7.94, 6.63 and 0.46 ms. These separate event
measurements are useful for prioritization, but should not be subtracted as
exact graph-stage fractions.

Retained CuPy pool allocation, including fallback and harness buffers, was
316 → 238 MiB (six rings) and 378 → 284 MiB (eight), existing batched to exact
condensed. **These are not measured peak device-memory values.** The added
condensed payload was 33.3 / 39.4 MiB, versus 127.6 / 153.5 MiB for the existing
batched duplicate payload. Consistent factors remain allocated for fallback.
An isolated harmonic study recorded about 574 MiB process peak RAM. No claim
is made that the production host fits the local 8 GiB GPU.

The first eight-ring harness attempt rejected the old 512 MiB mass-LU
**forecast budget**, before factorization or time stepping. After checking
available RAM/VRAM, the component harness budget was explicitly increased to
1,024 MiB; the original available-memory and measured-factor guards were
retained. Another early attempt exposed a missing diagnostic adapter method;
delegation to the unchanged reference fixed it before successful runs. Review
also caught that the optional GLL path needed its projected mass action wired
into the original integrator's energy observation, as well as its standalone
quadratic diagnostic. Both were connected without editing the integrator and
then checked against CPU mass energies on six- and eight-ring components. These
were research harness/adapter failures, not discovered errors in the physical
formulation.

## Benefits projected for complete simulations

No complete-simulation runtime was measured. If the accelerated operation pair
occupies a fraction `f` of current batched-run time, a component speedup `s`
would give `S = 1 / ((1-f) + f/s)`, assuming it transfers to that hardware and
mesh. For `s=1.32`:

| Assumed accelerated fraction | Projected overall speedup | Projected runtime reduction |
|---:|---:|---:|
| 50% | 1.138× | 12.1% |
| 75% | 1.222× | 18.2% |
| 90% | 1.279× | 21.8% |

These are illustrative projections, not an H100/H200 ETA. Production's much
larger host and target sixteen-subdivision local aluminum patches change the
balance. Mapped host actions may matter more when whole-grid copies dominate,
or memory bandwidth and refined-block cost may limit the benefit. Startup,
stability screening, capture, I/O and diagnostics are additional costs.

## Remaining priorities and alternatives

1. **Mechanical mass remains important.** Exact condensation removes most
   three-dimensional factor fill, but sparse triangular dependency chains and
   the projected host Schur block remain. Test alternative sparse orderings,
   factor layout and thickness-RHS scheduling on components before choosing
   a replacement. Batching more RHS has a cost; it is not automatically faster.
2. **Tensor mechanical/electric work becomes more prominent.** The unchanged
   Gauss-6 kernel repeatedly contracts gradients for K, B-transpose and B.
   A specialized fused stress/correction implementation or better shared-memory
   schedule may help. Preserve quadrature and independently recheck symmetry,
   reciprocity, net charge and phase. No reduced quadrature was substituted.
3. **Refined aluminum blocks still gather/scatter temporary vectors.** The new
   mapping removes global expand/gather but reuses the original refined-block
   implementation. Persistent block workspaces and a merged exact transpose
   scatter are promising, especially on the larger production host. Atomic
   contention and changed reduction order need measurement.
4. **Initialization repeats some exact factor work.** The retained original
   factors are deliberately constructed for fallback. Future immutable caches
   can share the identical XY factors among equal bodies, keyed by actual
   geometry, mass, constraints, material and precision. Avoid stale cache reuse
   across different ties or input capacitances. This is setup/storage savings,
   not a demonstrated per-step gain here.
5. **Broader graphs are already used.** Native descriptors/analysis are reused;
   upgrading bindings alone is unlikely to remove sparse dependency costs.
   Eliminating periodic host checks would alter existing diagnostics and was
   not done. No CPU stepping or hidden host factor solves appear in the new
   hot path.
6. **GLL or iterative methods require a separate accuracy decision.** GLL
   could be useful for restricted low-frequency responses, but the current
   evidence fails a general 1% startup criterion. Approximate inverse mass,
   iterative tolerances, reduced quadrature, mixed precision, changed damping,
   MOR and coarser meshes were not substituted to manufacture a speedup.

## Usage, evidence and fallback

Construct the same `base`, `LocalMesh`, attachments and consistent reference
mass objects as before. The separate exact research adapter is:

```python
from traxis.gpu_spectral_solver_optimized import build_system
system = build_system(base, mesh, attachments, masses, native=True,
                      mapped_host=True, group_electrical=True,
                      condensed_mass=True, gll_mass=False)
```

The new `gpu_lts_simulate` adapter retains the original integration code object.
No production runner selects it automatically. Keep the system alive through
graph completion, serialize through its retained lock, and close afterward.
Each concurrent stream requires its own system instance. Unsupported cases
raise instead of silently changing physics or falling back mid-capture.

To use the historical solver, use the original
`traxis.gpu_local_aluminum.build_system` and original runner. The older batched
adapter is unchanged. Within research systems, `reference_stiffness` and
`reference_inverse_mass_inplace` retain their original implementations; the
GLL option additionally retains reference mass diagnostics and diagonal.
Selecting an ordinary cached CuPy fallback requires its existing non-captured
execution path; native handles must not change mode during capture.

Small checks only, from this worktree:

```powershell
$py = "C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.venv\portable-runtime\python.exe"
& $py -m unittest tests.test_spectral_solver_optimization tests.test_spectral_partial tests.test_spectral_piezoelectric tests.test_local_aluminum tests.test_quadratic_mass
& $py -m examples.spectral_solver_optimization_check --rings 6 --sectors 64 --include-gll --local-cuda-root "C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS" --output outputs/spectral-solver-optimization/new-component-check
& $py -m examples.spectral_mass_accuracy_study --rings 6 8 --output outputs/spectral-solver-optimization/new-harmonic-check
& $py -m examples.spectral_nominal_resonance_study --rings 6 8 --output outputs/spectral-solver-optimization/new-bonded-check
```

The CUDA-root argument only locates existing compatible local libraries. On a
machine with a correctly configured runtime, omit it. The tests check free
memory before allocating. Do not infer that these component commands provision
RunPod or launch a production plate; neither is included.

Saved evidence:

- [Per-stage timings and individual/cumulative speedups](evidence/spectral-solver-optimization/timings.csv).
- [Per-frequency/mode absolute voltage, relative voltage, phase and cancellation differences](evidence/spectral-solver-optimization/voltage-accuracy.csv).
- [Six-ring GPU actions](evidence/spectral-solver-optimization/gpu-six.json) and [eight-ring GPU actions](evidence/spectral-solver-optimization/gpu-eight.json).
- [Final six-ring GLL diagnostics](evidence/spectral-solver-optimization/gll-six.json) and [eight-ring GLL diagnostics](evidence/spectral-solver-optimization/gll-eight.json).
- [Isolated harmonic six-ring](evidence/spectral-solver-optimization/harmonic-six.json) and [eight-ring](evidence/spectral-solver-optimization/harmonic-eight.json) responses, raw complex voltage/charge and cancellation.
- [Nominal six-ring resonances/free-port/bonded responses](evidence/spectral-solver-optimization/nominal-six.json) and [eight-ring](evidence/spectral-solver-optimization/nominal-eight.json).
- [Coarse resonance and constraint checks](evidence/spectral-solver-optimization/small-resonance.json) and [nominal scalar mass eigenvalues](evidence/spectral-solver-optimization/mass-dominance.json).
- [Verification and evidence checksums](evidence/spectral-solver-optimization/verification.json), with the [443-file original SHA-256 manifest](evidence/spectral-solver-optimization/original-sha256.json).

Git comparison against the base branch and all 443 original-file hashes showed
no changes. The original audit branch remains at its starting commit. This
branch adds research code, tests and evidence; it does not overwrite an
existing solver. Component equivalence is established within the documented
scope. Full-system stability, long-time phase, completed six-frequency pulse
accuracy, arrival times, peak production memory and full-run speed remain
unvalidated by this work.
