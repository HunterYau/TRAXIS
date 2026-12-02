# Further defect workload reduction from 3d753a1

Research branch: `research/defect-component-reduction`. This is a component
research result, not a production solver change or full-system qualification.
The prior branch and commit are preserved. No full-plate, shortened full-plate,
or RunPod experiments were performed.

## Main finding

A local, response-enriched PZT component basis can remove internal mechanical
and electrical workload while retaining every physical contact coordinate.
Correctly handling the mass coupling is essential. Merely reducing the PZT and
factoring the resulting coupled mass gave no GPU benefit in the first prototype.
An exact change of reduced coordinates, with an interface inertial closure,
allows reuse of scalar structured consistent-mass inverses instead.

The final small-coupon implementation gives **1.50–1.59x GPU operator speedups**
over the applicable exact optimizations from `3d753a1`. Its largest additional
350-us defect-voltage L2 discrepancy is **0.01814%**, including the analytic
norm roundoff allowance. The total-voltage maximum is **0.003080%**.
These results support further investigation; they do not establish the 1%
requirement on the frozen fine mesh, arbitrary defect arrangements, or a plate.

## Architecture and mathematical justification

The retained reference uses sparse elastic operators, the full interior
electrical Schur complement, an open connected electrode, consistent host/PZT
mass, exact affine-thickness integration, separated electrical solves, leaf
endpoint mass elimination, native persistent FP64 triangular solves, and CUDA
Graphs. All remain present and selectable. No LTS recurrence, time step,
constitutive tensor, quadrature, contact interpolation, or production setting
was changed.

For the PZT, eliminate the original interior electric potential exactly:

```
Ksc = Ke + Bi Di^-1 Bi^T
Koc = Ksc + g g^T / C
V = g^T u / C
```

The same full electrical equations are used before and after restriction.
Mechanical coordinates use `u = T [ub; eta]`, with
`T = [I 0; Psi Phi]`, `Psi = -Ksc,ii^-1 Ksc,ib`. No contact coordinate is
truncated. The basis contains eight fixed-interface modes, electrical and
inertia residual vectors driven by degree-four analytic contact polynomials,
responses at local shifts 100/250 kHz, and initial-acceleration attachments.
It is a single real, frequency-independent Galerkin space; the shifts do not
fit measured voltages or train on plate simulations. Rank detection is performed
after mass-normalizing each candidate vector, avoiding dependence on whether
the input represents volts, meters, or an inertia residual.

This follows the fixed-interface CMS framework of
[Craig–Bampton](https://doi.org/10.2514/3.4741) and the load-dependent Ritz idea
of [Wilson, Yuan and Dickens](https://doi.org/10.1002/eqe.4290100606).
The precise residual selection and mass closure here are separately derived
and tested; these papers do not certify our configuration or tolerances.

### The coupled mass must be inverted after assembly

With trace map P and reduced PZT mass blocks, the joint mass is

```
[ Mh + P^T Mbb P    P^T Mbi ]
[ Mib P               Mii ] .
```

Independent aluminum/PZT inverses, deleting Mbi, or applying an unconstrained
inverse and masking the answer would solve a different problem. The first new
backend preserves the complete matrix and exactly eliminates host thickness
interiors into a Cartesian/interface/modal Schur core. It remains a fallback.

The successful backend enriches Phi with the range
`Mii,physical^-1 (Mib,physical + Mii,physical Psi)` for **all** contact inputs.
Then the reduced interface mass Schur equals the original body's Schur:

```
W = Mbb,r - Mbi,r Mii,r^-1 Mib,r
  = Mbb,physical - Mbi,physical Mii,physical^-1 Mib,physical .
```

This is a range-inclusion identity, not an assumption of negligible inertia.
The measured relative discrepancy is 2.11e-13. The separate implementation
rejects scalar reuse if the closure is absent or the algebraic check fails.

An invertible coordinate congruence

```
Q = [ I                   0       ]
    [ -Mii,r^-1 Mib,r     L^-T    ],  Mii,r = L L^T
```

changes the reduced mass to `diag(W,I)` while transforming stiffness, voltage
coupling, and field reconstruction with the same Q. It neither deletes a mass
term nor further approximates the reduced subspace. For the original consistent
Cartesian mass, W is separable by Cartesian component. Exact host tensor mass
elimination and protected leaf elimination therefore remain applicable; host
endplanes carrying surface mass cannot be eliminated as free leaves.

The complete electrical Schur is included in a **small local** dense reduced
stiffness block. No dense full-domain inverse is constructed. This differs from
replacing a large sparse PZT with a huge global dense matrix. The reduced block
in this experiment is 219 x 219, about 0.366 MiB in FP64.

## Measurements

All physical tests used finite 6 x 6 x 3.175-mm aluminum coupons, a centered
0.8-mm-radius/0.2-mm-thick NCE51 PZT, the existing Q2 geometry, Gauss-6
quadrature, original full electrical equations, and consistent mass. Intact and
0.49375-mm-deep recessed coupons were tested. Prescribed S0/A0 exterior motion,
mirror constraints, and voltage definitions are unchanged. The small mesh is
coarser than the frozen fine accuracy reference. It has reflective finite
boundaries and is not an infinite-plate scattering benchmark or experimental
ground truth.

### Complete GPU operator, not isolated local matvec

Local RTX 3060 Ti, CUDA 12 libraries already installed, FP64, one independent
RHS, persistent native solves and graph replay. Timings include host stiffness,
PZT/electrical feedback, interface maps and coupled mass inversion. They are
**fixed-input component actions, not time-marching simulations**.

| Coupon | Original free DOFs | Reduced free DOFs | Existing graph action | New graph action | Incremental speedup |
|---|---:|---:|---:|---:|---:|
| Intact | 1,250 | 952 | 0.9621 ms | 0.6391 ms | 1.505x |
| Recessed | 1,182 | 884 | 1.3138 ms | 0.8259 ms | 1.591x |

The active PZT alone changes from 517 physical mechanical DOFs to 219 reduced
coordinates, including all 47 allowed contact coordinates. The aluminum nodal
resolution is unchanged in these timings. CPU complete-action speedups in the
same final study were about 2.00x/1.62x; these are separate measurements and
must not be multiplied by the GPU speedups.

Candidate CPU preprocessing was 0.1036/0.1116 s and device setup 0.0192/0.0201 s
in the final matched GPU checks. Separate graph capture, first replay and stream
binding cost 0.00472/0.00636 s, versus 0.00827/0.01081 s for the reference.
Additional setup over the reference, including graph initialization, was
0.08294/0.08223 s, recovered after approximately 257/169 operator applications.
Lazy library/kernel startup was warmed separately and charged conservatively
to **both** cost projections:

| Fixed actions | Intact reference / candidate | Recessed reference / candidate |
|---:|---:|---:|
| 100 | 0.651 / 0.702 s | 0.730 / 0.764 s |
| 1,000 | 1.517 / 1.277 s | 1.913 / 1.507 s |
| 10,000 | 10.176 / 7.029 s | 13.737 / 8.940 s |

These are costs calculated from measured startup and repeated-action timings,
not simulations of those lengths. Shared first-use allowances were 0.510 and
0.543 s in separate processes. Sampled simultaneously owned CuPy buffers for
both implementations were below 6 MiB; process peaks were below 0.6 GiB.
These are **component** measurements, not fine-mesh/plate memory estimates.
They use the existing local compiled-kernel cache. Cold installation/JIT and
cloud setup costs are not inferred from these timings.

### Accuracy, phase, stability and broadband behavior

Harmonic comparisons cover S0/A0 at 50,100,150,200,250,300 kHz plus held-out
75,125,175,225,275,325 kHz. No gain, timing, or phase correction is fitted.
Maximum total harmonic voltage error was 5.45e-9%; defect-induced voltage error
was 1.18e-8%. The tiny harmonic errors alone were **not** the acceptance test.

Continuous-time transient checks retain every eigenmode of each small reference
and reduced coupon, using the existing analytic five-cycle Hann excitation and
350-us recording. This includes startup and undamped ring-down; it does not
use a sampling grid that could conceal high-frequency differences. The reduced
model is compared against the unreduced model, not against itself. Conservative
floating-point allowances from the analytic norm are included below.

| Frequency | S0 defect-voltage L2 error | A0 defect-voltage L2 error |
|---:|---:|---:|
| 50 kHz | 0.008460% | 0.012096% |
| 100 kHz | 0.008178% | 0.009690% |
| 150 kHz | 0.009911% | 0.002455% |
| 200 kHz | 0.018134% | 0.003515% |
| 250 kHz | 0.002574% | 0.000481% |
| 300 kHz | 0.001647% | 0.001328% |

Exact-algebra checks: projected stiffness errors below 9.9e-16 relative;
coupled inverse vs direct projected-mass solve below 4.2e-16, with residuals
below 2.4e-11 on differently scaled nodal/modal coordinates. GPU vs matching
CPU complete operators agreed below 5.1e-16. Changed-input CUDA Graph replay
passed. Tests check the physical contact trace, original essential conditions,
complex multi-RHS mass solves, mass Schur identity, coordinate equivalence,
and full-basis reference recovery. No cancellation terms are selectively
removed; the original electrode functional is evaluated on reconstructed fields.

The first six coupled resonance shifts were below 1.7e-9% in this small model.
Galerkin projection preserves positive consistent mass, reciprocal mechanical
and electrical work, and the constrained elastic energy. The reduced maximum
frequency gives a roughly 2.51x larger ordinary component CFL bound. **No time
step was increased**, and that bound is not a demonstrated LTS or phase-accuracy
gain. Recalculation for any actual mesh/integrator remains necessary.

### Composition with the existing HP7 restriction

A second small coupon with more host thickness planes tests the actual
composition of the existing HP7 host restriction and the new PZT basis.
The bulk restriction leaves the fine contact/floor bands and PZT trace unchanged.
The original/HP7/combined free DOFs were 1,490/1,430/1,132 intact and
1,422/1,362/1,064 recessed. Every original boundary condition was checked.
Across all six frequencies and both modes, the combined maximum total-voltage
waveform discrepancy was **0.008496%**, and the defect-voltage discrepancy
was **0.047520%** against the unreduced small model. Incremental CMS discrepancy
against HP7 alone was **0.017069%**. These are directly measured cumulative
numerical comparisons; neither errors nor speedups were multiplied.
This check verifies the composed subspace, not a combined GPU mass executor
or production-mesh performance.

### Driven electrode and an unresolved weak observable

An additional independent small-model check prescribes a unit electrode voltage
instead of exterior Lamb motion. It uses the original port convention
`Ksc u + g V = F`, `Q = g^T u - C V`, with the same exact electrical loading.
Mechanical charge `g^T u` is checked separately so the direct capacitance cannot
hide its error. Across 50–300 kHz and both coupons, 350-us total mechanical-charge
waveform discrepancies were at most **0.000366%**, and complete electrode-charge
discrepancies at most **0.000241%**, including norm allowances.

The very weak defect-only driving-point charge is **not certified** below 0.1%:
raw differences range up to 0.0511%, but analytic norm cancellation gives
roundoff-floor estimates up to 2.04% for mechanical charge and 4.62% for complete
charge at 50 kHz. Those large bounds are not demonstrated physical/model errors.
They are also not evidence of passing. This does not invalidate the better
resolved passive receiver-voltage comparisons, but it prevents claiming that
every electrical observable is qualified. The next targeted check would use
compensated spectral synthesis or higher-precision norm contractions on the
same small model; neither thresholds nor the physical excitation should be
changed to make this weak difference pass. Production adoption remains gated.

The selected regression set passed **23 tests**. Original source and data
preservation was separately verified by Git status/diff and byte SHA-256 hashes
for all **1,159** pre-existing tracked files and all **56** frozen archives.

### Unsuccessful and intermediate approaches

Early low-order/shifted bases had very small harmonic voltage errors but
0.44%/0.23% defect-waveform discrepancies in the long recording. They failed
the preferred 0.1% target and were not selected. A richer intermediate basis
gave 0.0534%. These development records used earlier vector rank scaling and
are **not a controlled one-variable comparison** against the final basis.
Repeating the richer unclosed basis with the final mass-normalized rank
detection gave 0.018220% long defect-waveform error. Adding inertial closure and
the coordinate transform preserved that accuracy (0.018134%) while enabling
the faster scalar mass path. The acceleration is not attributed to an
unverified change in contact physics.

The straightforward coupled modal-core GPU mass solve was also slower:
0.9526 -> 1.0265 ms, about 0.928x, on the intact coupon. This motivated the
mass-Schur closure and coordinate congruence. Its implementation remains as a
reference. A prototype GPU error was traced to an F-ordered index array being
read as C-ordered; explicit index layout fixed it before any performance claim.
CuPy's local cuBLAS capture restriction was avoided with a bounded, directly
verified FP64 warp matvec. No existing CUDA implementation or dependencies were
modified to resolve either issue.

## Other methods: investigation and ranking

| Direction | Finding and decision |
|---|---|
| Local response-enriched CMS + exact mass closure | Highest immediate promise. Implemented independently, with measured complete CPU/GPU component benefit and transient checks. Needs sparse basis construction and fine-reference qualification before production use. |
| Existing higher-order thickness subspace | Retain the successful HP7 bulk-only restriction; do not repeat failed overly aggressive near-contact restrictions. A separate composition test checks CMS plus HP7 numerically. Combined GPU execution has not been implemented or timed. |
| Dynamic stiffness condensation | Exact local Schur elimination verified at the six frequencies and six held-out frequencies. Physical boundary reactions agree within 1.94e-13 relative. Useful for constructing/checking local bases and harmonic analyses. Its frequency-dependent matrix cannot simply replace a time-domain PZT; a passive causal realization or convolution would be required. |
| Interface/port reduction | Not selected. Even a shared operator-SVD space retaining 32/47 contact DOFs leaves up to 11.79% force-operator and 0.889% voltage-functional error. Lower ranks are worse. Hard truncation also constrains the aluminum trace. Retain all physical contact coordinates. |
| Randomized local reduction | Credible for an oversampled transfer operator, but randomizing the small direct contact map offers little benefit and no acceptable error certificate here. Do not assume a handful of random contacts span defect-scattered or near-edge loads. Deferred, not declared unsuccessful in general. |
| Circular Fourier decomposition | Analytic incident-phase screen is promising: scalar angular orders 1–3 represent these S0/A0 incidences within 0.1% on the 0.8-mm circle. This is NOT a bound on scattering, stress, evanescence, or voltage. Requires polar vector components, a cylindrical local DtN/Schur map, converged radial/z resolution, and all needed harmonics. No production Fourier truncation selected. |
| Modal pencil finite-plate propagation | Strong architectural candidate for long homogeneous travel paths. The published method propagates modal ray pencils with edge reflection/conversion; it is not Prony fitting or just global mode truncation. Our inference: combining it with local 3-D PZT/defect regions needs a new energy-consistent near-/far-field coupling and error-controlled reflection summation. No equivalence or runtime claim for TRAXIS yet. |
| Adaptive frequency-domain evaluation | Not selected as a shortcut for the current broadband recording. Narrow poles in finite nearly undamped plates and antiresonance cancellation can evade interpolation. Six carrier frequencies are not six sufficient Fourier samples of a transient. A certified rational/Laplace strategy would need independent residue/phase and inverse-transform error controls. |
| Hierarchical direct solvers | Potential benefit for large frequency-domain Schur/boundary systems, not a replacement for the already exact cheap structured mass inverse. Oscillatory kernels need directional/butterfly treatment; conventional low-rank compression is not automatically efficient. Additional setup and frequency-dependent factorization make benefit uncertain for one simulation. |
| HDG | Legitimate static-condensation framework, but changing element fluxes, traces and time integration would be a separate discretization project. Not competitive with the narrow verified mass/CMS opportunity at this stage. |
| GPU temporal blocking | Existing graphs already reduce host launch costs. Keeping mass, electric and interface feedback live prevents freezing tiles independently. Multistep powers are nonlocal; no new mathematical reason overcomes the prior memory/work objections. Not repeated. |

The Fourier screen uses the Jacobi–Anger expansion of
`exp(i k a cos(theta))`; its exact scalar relative angular tail is
`sqrt(2 sum_{m>M} J_m(ka)^2)`. Here ka ranges from 0.047 to 0.660. Polar vector
displacement and strain introduce adjacent angular orders. A circular physical
recess does not make the square exterior, transducer layout, or polynomial
discrete interface rotationally invariant; global Fourier blocks cannot be
assumed decoupled. The local impedance SVD screen also measures force transfer,
rather than trusting only a scalar voltage near a cancellation minimum.

The port and randomized directions follow the more appropriate *oversampling
transfer* formulation of [Smetana–Patera](https://doi.org/10.1137/15M1009603)
and [Buhr–Smetana](https://arxiv.org/abs/1706.09179), not an assertion that direct
interface impedance is low-rank. Circular scattering treatments such as
[Grahn's partial-depth hole study](https://www.sciencedirect.com/science/article/pii/S0165212502000513)
support a cylindrical/modal local approach; they do not justify omitting SH,
evanescent or higher angular fields from the electromechanical model.

For finite-plate propagation see
[Barras et al., modal pencil method](https://doi.org/10.1016/j.ultras.2020.106078).
For alternative architectural choices see
[Nguyen et al., hybridized DG wave propagation](https://www.mit.edu/~cuongng/publication/pub59/),
[Chaillat et al., hierarchical elastodynamic kernels](https://arxiv.org/abs/1706.09384),
and [adaptive dynamic-condensation sampling](https://www.mdpi.com/2227-7390/11/12/2683).
Our compatibility rankings are engineering conclusions from these formulations
and the current code, not performance claims made by those papers for TRAXIS.

## Compatibility, limitations and next decision

The new implementation is isolated in `defect_coupled_cms_research.py` and
`gpu_defect_cms_research.py`. It reuses the existing exact region forms, original
electrode condensation, leaf-mass algebra, persistent native factors and CSR
kernels. Original implementations, optional GLL/hybrid research, reference
data, broadband reconstruction and LTS are unchanged. The generic coupled-mass
backend remains available when scalar decoupling is ineligible.

The local dense basis builder deliberately rejects more than 3,000 body DOFs.
The frozen fine PZT exceeds this bound. A sparse lifted electromechanical
fixed-interface solve, batched constraints, and matrix-free shift/eigenvector
construction are necessary before applying this idea there. There is no claim
that the present dense builder scales to production or fits just from an
H100/H200 memory estimate. Host-master contact and column-aligned essential
conditions are explicit eligibility requirements. General interfaces retain
their existing reference fallback.
The GPU prototype applies the open-circuit receiver operator. The same reduced
short-circuit stiffness and electrode port are retained for actuator testing;
a production multi-transducer driver is not integrated here. Actual plate PZT
dimensions, loading and material require their own basis and accuracy checks;
the 0.8-mm coupon basis must not simply be reused for a larger resonant disk.
The current component construction requires real lossless constitutive tensors;
complex dielectric/mechanical loss models are not qualified by these tests.

The strongest further opportunity is local reduction that preserves the same
subspace and interface inertia while using sparse preprocessing, followed by
fine-reference component verification. Port/Fourier or pencil hybrids could
eliminate much more propagation work, but entail new interface and evanescent
field certification. They are research opportunities, not ready replacements.

For a full simulation, if the accelerated work occupied a fraction alpha of
runtime, an illustrative bound is `1/(1-alpha+alpha/S)` before extra setup.
With these component S=1.50–1.59 and alpha=0.5, that is only about 1.20–1.23x;
alpha=0.8 gives about 1.36–1.42x. Alpha and S on the actual mesh are unknown.
Do not multiply this by earlier component gains, by the theoretical CFL gain,
or by the pencil method's potential. **Further substantial acceleration remains
feasible, but it has not been established on a full TRAXIS simulation.**

Reproduction from this worktree uses the portable interpreter, with the project
added explicitly to its module path. For example in PowerShell:

```powershell
$studyPython = 'C:/Users/bobty/PycharmProjects/HelloWorld/TRAXIS/.venv/portable-runtime/python.exe'
& $studyPython -c "import sys,runpy;sys.path.insert(0,'.');sys.argv=['study','--candidate','response-closed','--output','outputs/defect-cms-research/new-study'];runpy.run_module('examples.defect_coupled_cms_study',run_name='__main__')"
& $studyPython -c "import sys,runpy;sys.path.insert(0,'.');sys.argv=['gpu','--geometry','intact','--output','outputs/defect-cms-research/new-gpu','--local-cuda-root','C:/Users/bobty/PycharmProjects/HelloWorld/TRAXIS'];runpy.run_module('examples.defect_cms_gpu_check',run_name='__main__')"
```

The composition driver is `examples.defect_cms_thickness_check`, with a project
`--output` directory. Use a new output directory for a new study; raw outputs
are not versioned caches and should not be reused as a different configuration.

Each command is a small component check. None is a full-plate or RunPod launcher.
Raw results are under `outputs/defect-cms-research`; committed evidence includes
the numerical results, source hashes, preservation audit and individual metric
rows. The original frozen reference and all archived waveforms remain unchanged.
