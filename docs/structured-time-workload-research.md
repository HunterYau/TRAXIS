# Further mathematical-workload reduction research

Branch: `research/spectral-solver-optimization`; starting commit `7744d31`.

The exact aluminum experiments did **not** establish a large new whole-simulation speedup. An aligned six-stress element kernel reduced the tested host-only work by about 6%, but the paired complete component saving was only about 0.5–1%. Exact node-centered and derivative-jump variants were numerically equivalent and slower on the local GPU.

The strongest new mathematical candidate is **source-corrected fourth-order propagation with auxiliary adjoint receiver probes**. A separate component prototype preserves a single broadband propagation kernel, rather than requiring another propagation for the source correction. At a 24.8 ns step its worst raw voltage error against the exact small bonded model was **0.000204%** over 350 microseconds. This does **not** establish that 24.8 ns is stable or accurate for the production mesh. Conservative representative production bounds do not yet justify a large overall acceleration.

All work is separate and opt-in. Original implementations, physical parameters, FP64 precision, consistent PZT mass, meshes, production time steps and existing LTS integration were preserved. No full-plate simulation, shortened production run, RunPod operation, dependency installation, training dataset or preliminary full-system solve was used.

## Prior work and ranking

The [initial exact optimizations](spectral-solver-optimization.md), [mass remedies](gll-mass-remedies.md), [component reduction and LTS](component-reduction-and-lts-research.md), and [advanced wave research](advanced-wave-optimization.md) were reviewed first. Their mapped host actions, sparse PZT core, grouped electrical elimination, exact mass condensation, warp-assisted mass RHS, graph replay, optional GLL/hybrid mass, stabilized LTS prototype and component reduction were retained. Previously rejected mass and reduction experiments were not repeated as new work.

| Priority | Direction | Validity and benefit | Complexity / compatibility | Decision |
|---|---|---|---|---|
| 1, exact | Aligned six-stress element operators | Same weak stiffness; about 6% host-only saving in the paired regional fixture | Low; preserves PZT, constraints, mass and LTS | Separate implementation, modest gain |
| 1, exact investigation | Reusable node-centered 1D stiffness and low-rank derivative jumps | Exact algebra with boundary terms; slower GPU execution | Moderate; O(N) scratch and new memory access pattern | Retain references; do not select for speed |
| 2, approximation | Fourth-order modified-equation integration plus auxiliary probes | Very small component waveform errors; one propagation retained | Moderate; two full actions per step, new source/probe handling; not a drop-in LTS change | Most promising new component prototype |
| 3 | Thickness-direction IMEX | Published method is relevant; independent conservative prototype is stable but phase-inaccurate at tested steps | High around consistent-mass PZTs and constrained interfaces | No production adoption; exact article implementation not claimed |
| 3 | Anisotropic spectral order | Prior bulk degree-four thickness result remains promising | New nonconforming polynomial interfaces and mass blocks required | Reuse prior evidence, no duplicate sweep |
| 4 | Stabilized Chebyshev LTS | Already implemented separately; removes critical intervals, not dispersion | Compatible in principle only with correct source and whole-mass-block treatment | No duplicate implementation or default change |
| 4 | Multi-level LTS | Useful with a genuine third independent CFL scale | Nested projectors, source treatment and mass closure need derivation | Current hierarchy offers no clear third level |
| 5 | Layerwise / component modal methods | Can reduce DOFs approximately; exact condensation introduces dynamic memory | Prior nominal interface footprint remains a bottleneck | No repeated dense MOR attempt |
| 5 | Conservative lazy activation | Previous exact support planner is correct; support fills rapidly | Physical travel-time cuts are not exact discrete support | No new production mask |
| 6 | Temporal blocking / locality | Existing graph replay helps; coupled solves interrupt spatial tiles | High; halos and solve dependencies remain | Analysis only; no unsafe fused multi-step kernel |
| 6 | SBFEM / hybrid modal–FEM | Credible waveguide methods; not automatically equivalent for finite coupled plates | Major boundary/coupling architecture | Defer implementation |
| 6 | Fourier / k-space elasticity | Excellent homogeneous propagation potential | GLL phase classes, PZT interfaces, defects and free boundaries complicate equivalence | No unvalidated solver replacement |

Ranks reflect current TRAXIS evidence, not a general judgment of the methods.

## Exact structured aluminum stiffness

For aligned, constant-material GLL elements, assemble only one-dimensional operators. Let W be the diagonal geometric line quadrature weights, C the weak derivative integral and S the derivative stiffness. Assembly gives `C+C' = B`, with B containing the two exterior endpoint signs. Define

```
D = W^-1 C
L = W^-1 S
R = W^-1 B
E = (lambda+mu)(L+D*D) - lambda*D*R - mu*R*D.
```

With `d=sum_a D_a u_a`, `r=sum_a R_a u_a`, the original 3D weak elasticity action is

```
(K u)_c = Wxyz [mu sum_a L_a u_c + E_c u_c
                - D_c((lambda+mu)d-lambda*r) + mu*R_c*d].
```

Here `Wxyz` is a geometric volume-weight product; the actual mechanical mass remains the original density-weighted/projected mass. No global 3D sparse stiffness is assembled. The identity retains natural boundary traction terms. Replacing the operator by a naive strong Navier stencil would lose those terms and the inter-element derivative-jump correction.

There is also an exact low-rank identity. If F contains the jump of the two element derivative traces at each internal line interface, then

```
Jraw = S - C W^-1 C' = F' diag(beta) F
beta = m_left*m_right/(m_left+m_right)
E = (lambda+mu) W^-1 Jraw + mu(D R-R D).
```

For a uniform line, `beta=h*w_endpoint/4`. The GPU variant evaluates these interface jumps instead of the longer E stencils. This is a reorganization of the same stiffness, not an added penalty or altered interface physics.

Implementation:

- `structured_elastic_research.py`: independent CPU factorization and positive derivative covariance.
- `gpu_structured_elastic.py`: two-pass node-centered action, no atomic scatter.
- `gpu_jump_elastic.py`: exact low-rank interface-jump action.
- `gpu_aligned_elastic.py`: six symmetric stresses instead of nine flux arrays, plus separate mapped/refined-block adapters. The original parent and all original kernels remain available.

The aligned kernel retains tensor derivatives but eliminates general Jacobian/stress work that is unnecessary for diagonal geometry. Element shared arrays fall from 12 to 9, from 20,736 to 15,552 bytes for Q5. CPU random actions matched the reference at roughly 1e-15. Tests also verify nonzero free-boundary forces under uniform strain, rigid motion, covariance positivity and rejection of unaligned geometry. Per-frequency manufactured S0/A0 fields exercise every coupled port/interface at 50–300 kHz.

Curved, sheared, nonaffine or nonuniform-material cells must use the original appropriate operators. The new aligned specialization is not a general replacement for mapped defect elements.

## GPU performance: separating real gains from timing variation

Early separate-build timings suggested a much larger gain than the host-only work could explain. That estimate was rejected. The main comparison uses **one shared coupled system and the same PZT/mass factors**, precompiled captured graphs, 0.25 seconds of warmup and nine randomized alternating GPU-event samples. The full input vectors, projections and physical parameters are fixed. There is no time propagation in these benchmarks.

The small regional fixture is 160×80×1 mm aluminum with 16×8×1 Q5 parent elements, bounded local refinement and three two-ring/16-sided PZTs. It is not the production plate.

| Variant | Paired full/local pair | Host-only pair | Finding |
|---|---:|---:|---|
| Previous best exact sparse-PZT/warp-mass path | 2.4760 ms | 0.1990 ms | Reference |
| Aligned six-stress host | 2.4525 ms | 0.1866 ms | Small gain |
| Refined blocks only, original parent | 2.4728 ms | 0.1947 ms | Marginal |
| Node-centered rows | 2.5626 ms | 0.2713 ms | Slower |
| Node-centered derivative jumps | 2.5684 ms | 0.2788 ms | Slower |

The aligned median paired reduction was about 0.94%, with individual paired samples ranging from a 0.09% regression to a 2.27% saving. An earlier warmed paired pass showed about 0.5%. Host-only saving is about 6.2%; because this is only about 8% of the fixture's action pair, that alone predicts roughly 0.5% total saving. **A new 12% or larger whole-workload gain is not supported by these paired data.** Exploratory unpaired timings are retained and explicitly superseded for that conclusion.

Pure uniform Q5 component tests showed about 1.09–1.15× aligned speedups; the lower-order examples were roughly neutral. Node/jump variants were substantially slower despite their attractive factorization. Fewer algebraic operations did not compensate for global scratch traffic, coefficient access, extra passes and memory locality. These are likely architectural explanations; no instruction-level profiling was performed to assign exact percentages to them.

An initial aligned experiment disabled FMA while the original kernel used its default. The final fair comparison uses FP64 FMA, matching the original policy. FMA-off measurements remain saved. [NVIDIA documents the contraction option and its default](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html). No FP32, fast-math mode or constitutive approximation was introduced.

Random coupled full/local differences were around 1e-16 for the aligned kernel and about 2e-15 for the jump variant. Manufactured field differences were below about 3e-12 relative for all variants. The greater cancellation in the node factorizations is another reason to retain the direct tensor reference.

Node scratch uses two full parent scalar arrays (16N bytes), plus a mapping (4N bytes) and O(sum of line sizes) coefficients. The jump version adds interface-face scratch. For the 81×41×6-node parent fixture the two main fields occupy about 0.32 MB. Original fallback allocations are retained, so this is additional storage. The aligned specialization needs very small coefficient buffers. Local checks started with about 6.04 GiB available RAM and 6063 MiB free VRAM on an 8 GB RTX 3060 Ti. No H100/H200 performance is asserted.

## Fourth-order propagation: reducing the number of actions

For the existing lossless linear model `u''+A u=f`, `A=M^-1 K`, Taylor expansion gives the separate fourth-order method

```
r = f_n - A u_n
u_(n+1) = 2u_n-u_(n-1) + H^2 r + H^4/12 (f''_n-A r).
```

It requires two full stiffness/inverse-mass actions per step. The coefficients are fixed by the differential equation; there is no fitted phase, time shift or amplitude correction. This is the classical modified-equation strategy associated with [Dablain's high-order wave method](https://pubs.geoscienceworld.org/seg/geophysics/article-abstract/51/1/54/72102/The-application-of-high-order-differencing-to-the?redirectedFrom=fulltext), applied here to the unchanged component matrices and correct forcing derivatives.

For a mode with `x=H^2 lambda`, the update polynomial is `b=x-x^2/12`. Stability requires the complete spectrum inside `0<=b<4`, including positivity (`x<12`). The polynomial turns over at `x=6`; a stable but folded high-frequency branch can have poor phase accuracy. Modified discrete energy is conserved in the homogeneous component tests. Physical continuous energy is not claimed to be identical at finite H.

Source treatment is essential. Omitting `f''` or the `-A f` correction is not the same fourth-order forced method. Startup must match the actual initial conditions. In the prescribed-displacement component test, a Taylor-consistent startup was used; the burst endpoint regularity is also retained. Source derivatives are analytical derivatives of the same five-cycle Hann-squared excitation, not fitted waveforms or changed source bandwidth.

### One broadband propagation, with auxiliary observations

The corrected source appears to require responses to both the original acceleration load ell and `A ell`. A second propagation can be avoided. If `G_n` is the homogeneous discrete Green sequence, then it is a polynomial in A, so

```
G_n A = A G_n
p' G_n A ell = (A' p)' G_n ell
A' p = K M^-1 p.
```

Record the ordinary receiver trace v and an auxiliary trace w using `A' p`. The same one-kernel state propagation then gives

```
y = H^2 (v*s) + H^4/12 [v*s'' - w*s].
```

The star denotes discrete convolution. Preparing each auxiliary observation requires one exact mass inverse and stiffness action, not a reduced model, training data, preliminary full-system simulation or full-system eigendecomposition. The extra cost is receiver setup, extra projections and traces, plus analytical source differentiation and postprocessing.

`time_workload_research.py` implements the bounded recurrence, auxiliary probes and reconstruction. The small reference eigendecompositions are only for component verification. A production implementation would use the existing matrix-free/sparse actions. **This identity must not be copied into the current LTS recurrence unchanged**: its AP-dependent effective operators generally do not commute with A. The current LTS solver was not edited.

### Measured component accuracy

The 531-DOF bonded model retains 3D PZT electromechanics, consistent PZT mass, the original contact map and an ideal-open receiver. An external mechanical force proportional to the port coupling excites the model; it is not presented as a voltage-driven open port. All modes are retained and the recording is 350 microseconds. One kernel reconstructs all six source frequencies. The exact continuous modal solution of the same component is the independent reference.

| Fourth-order H | Worst raw voltage error | Comment |
|---|---:|---|
| 9.4 ns | 0.00000421% | Component passes |
| 18.8 ns | 0.0000674% | Component passes |
| 24.8 ns | 0.000204% | Component passes |
| 37.6 ns | 0.00108% | Component passes |
| 49.6 ns | 0.00326% | Highest component modes enter nonmonotone branch |
| 75.2 ns | Not evaluated | Rejected by complete component spectrum |

At 24.8 ns, raw errors by frequency are:

| kHz | Raw L2 error | Envelope L2 error |
|---|---:|---:|
| 50 | 4.61e-9% | 2.67e-9% |
| 100 | 2.15e-7% | 1.48e-7% |
| 150 | 0.00000671% | 9.20e-7% |
| 200 | 0.0000772% | 0.0000258% |
| 250 | 0.000157% | 0.0000380% |
| 300 | 0.000204% | 0.0000547% |

The auxiliary-probe result matches independent per-mode direct recurrences to at most about 2e-11 relative. The adjoint identity residual is 2.10e-15. The source, spatial matrices, capacitance, electrodes and observation units are identical across comparisons. No normalization, alignment or phase fit was applied.

The **current LTS method** was also reconstructed for the same component/source at H=9.4 ns. At exactly shared clock nodes, the new waveform differed from it by at most about 0.237% for the 18.8 ns candidate and 0.238% for 37.6 ns. The current LTS result differed from the exact continuous reference by about 0.237%; the fourth-order result was closer. Noncommensurate grids were not interpolated to manufacture a comparison.

A separate 513-mechanical-DOF PZT test covers S0/A0 boundary motion at all six frequencies, including consistent startup. Its raw error was below 0.000027% for the tested stable fourth-order candidates. This does not replace the coupled test or validate production high-frequency resonances.

## Why the component steps are not production recommendations

The small bonded model's ordinary CFL is about 33.94 ns; the fine production mesh is much more restrictive. Reusing the previous representative element bound of 7.786 ns only as an illustration:

- Formal fourth-order positivity gives about 13.486 ns.
- Keeping a 0.8 stability factor gives about 10.789 ns, but permits the folded high-frequency branch.
- Restricting to the monotone branch gives about 9.536 ns, or 7.629 ns with an additional 0.8 margin.

Actual transition geometry and coupled spectra remain unverified by that representative bound. These figures do not authorize any new production step. In particular, 24.8 ns cannot be inferred safe from the small component result.

The paired GPU cost of two full actions was 2.5228 ms versus 2.4760 ms for the current full/local pair, a ratio of about 1.019. Conditional ideal speedup is therefore

```
S = (H_fourth/H_current) / 1.019,
```

before additional source/probe, initialization and output costs. Doubling the step would ideally give about 1.96× if full-system stability and waveform accuracy permitted it. The present conservative nonfolded production proxy does **not** establish such an increase; it may provide no speedup at all. No substantial full-simulation acceleration is declared measured.

![Paired GPU performance and time accuracy](evidence/structured-wave-research/paired-performance-and-time-accuracy.png)

![Bonded component waveform comparison](evidence/structured-wave-research/broadband-waveform.png)

## Thickness-direction IMEX: separate from generic implicit stepping

[Methenni, Imperiale and Imperiale, nme.7393](https://onlinelibrary.wiley.com/doi/10.1002/nme.7393) specifically propose 3D plate propagation with a thickness-independent step restriction and efficient partially lumped systems on extruded meshes, including anisotropic/stratified material. This is a more relevant direction than simply applying a generic global implicit method.

Only the authors/publisher abstract and metadata were accessible; the full algorithm was not obtained. **The independent prototype below is not claimed to reproduce that paper, and its poor result does not invalidate their method.**

Split the strain operator into horizontal and vertical parts, giving `K=Kh+Kz+Kcross`. The Cauchy inequality gives `K<=2(Kh+Kz)`. The independently derived scheme uses

```
Mbar = M + H^2 Kz/2
Mbar delta_tt u + K u = f.
```

This has a sufficient horizontal-only condition `H^2 lambda_max(M^-1 Kh)<=2`. On an extruded GLL aluminum component the implicit vertical matrices are small column systems. It is consistent as H tends to zero, but the added numerical inertia can alter the delicate horizontal/vertical strain cancellation of A0 even when stability is excellent.

Uniform Q5 SAFE tests include both modes at all six frequencies and the complete thickness spectrum for each selected physical wavenumber. At H=9.4 ns, worst phase drift over 350 microseconds was about **6.64 degrees**; at 18.8 ns it was about **26.57 degrees**, despite stability. At 75.2 ns it exceeded 400 degrees. These are not full 3D mesh CFL certificates. The same SAFE diagnostic gives about 0.496 degrees for ordinary leapfrog at 9.4 ns and 0.00189 degrees for fourth order, including spatial error.

The real PZT/interface problem is harder: consistent PZT mass, electrical elimination and perfect-tie constraints invalidate a naive collection of independent aluminum column solves. A compatible assembled splitting and source/energy analysis is needed. Selectively implicit high-thickness modes could reduce low-mode contamination, but it loses the simple horizontal-only bound and requires complete component verification. No unproved hybrid of these integrators was added.

![Directional phase investigation](evidence/structured-wave-research/directional-phase.png)

## Remaining methods and compatibility

**Stabilized Chebyshev LTS.** [mcom/3650](https://doi.org/10.1090/mcom/3650), with the [corrected author version](https://arxiv.org/abs/2005.13350), and [drag052](https://doi.org/10.1093/imanum/drag052) support stabilized local stepping and improved source treatment. The separate existing implementation already tests the critical unstable bands. Stabilization does not make the integrator fourth order or remove phase error. The newer source treatment and weighted transition are not interchangeable with the current coarse-sampled split-LFC source. Published mass-lumped FE analysis is not automatically a certificate for constrained consistent-mass PZT blocks. The existing boolean mass-closed partition and source choice were preserved.

**Multi-level LTS.** [Diaz and Grote's method](https://doi.org/10.1016/j.cma.2015.03.027) addresses genuine nested refinement scales. Ideal work scales as `Tc/Hc + Tm/Hm + Tf/Hf`. However, the previous representative ordinary limits—about 15.9 ns coarse aluminum, 7.8 ns refined aluminum and 8.5–10 ns PZT—show roughly two scales, not three clearly separated ones. Coupled consistent-mass supports also cannot be split arbitrarily between levels. A three-tier schedule that makes the finest step smaller would increase work rather than establish acceleration. No such schedule was introduced.

**Anisotropic and layerwise discretization.** Previous SAFE results found thickness degree four promising (about 0.0925 degrees worst phase drift over 350 microseconds) and degree three inadequate (about 42.94 degrees). That sweep was not repeated. Bulk `5/5/4` has a theoretical 16.7% thickness-node saving, but PZT-near fields, defects, hanging polynomial interfaces and their constrained mass cost remain unresolved. Keeping every thickness state gives an exact layerwise reorganization, closely related to the structured factorization above; truncating states is an approximation. Exact internal dynamic condensation generally introduces frequency dependence/time memory, not a free disappearance of DOFs.

**Conservative lazy propagation.** The [lazy-wave paper](https://ethz.ch/content/dam/ethz/special-interest/erdw/geophysics/computational-seismology-dam/documents/Papers/Boehm_GJI_2018.pdf) and the existing strict support planner were reviewed. The practical physical-traveltime cutoff is not exact algebraic support for this discrete solver. Consistent-mass/electrical patch dependencies can spread support immediately, and numerical support moves faster than physical energy. The earlier exact test filled quickly; it offers little evidence for major savings over long recordings. No amplitude cutoff, ignored reflection path or source-dependent nonlinear mask was added.

**Temporal blocking and locality.** Existing graph replay and sparse multi-RHS reuse remain successful. Multi-step tiles must include halos and the intervening patch/electrical solves. Previous shared-memory lower-bound analysis still applies; this phase's node-centered experiments additionally show that fewer mathematical operations may lose to locality and synchronization costs. No multi-step kernel bypassing these dependencies was implemented.

**Component reduction.** Previous enriched Craig–Bampton tests preserved voltage and interface forces only after electrical, inertia and startup-moment attachments. Dense nominal interface storage and reduced mass handling remain major costs. There was no repeated generic MOR build, altered mass or claim that stiffness-only speedups equal complete runtime gains.

**SBFEM and hybrid modal–FEM.** [Published scaled-boundary plate dispersion work](https://www.sciencedirect.com/science/article/pii/S0022460X12000764/pdfft?md5=b4e6d163fcee9da1f21d34116262ef77&pid=1-s2.0-S0022460X12000764-main.pdf) supports its waveguide potential. It does not provide an immediate validated transient replacement for the finite plate, electromechanical patches, defects and boundary reflections. Modal interfaces require enough propagating and evanescent modes; dense boundary operators, convolution memory and initialization need accounting. No assumption that S0/A0 alone is complete was made.

**Fourier/k-space elasticity.** [Firouzi et al.'s elastic k-space work](https://users.cecs.anu.edu.au/~btreeby/papers/JOURN_19_2012_Firouzi_JASA_kspaceElastic.pdf) motivates accurate homogeneous propagation. Adopting a uniform Cartesian pseudospectral discretization would require different boundary and PZT/defect coupling treatment. Even an exact Fourier diagonalization of the current periodic Q5 cell lattice retains internal GLL phase classes: one horizontal cell with six thickness nodes has 450 vector unknowns, not three. Dense complex 450×450 blocks would cost about 3.24 MB per horizontal Fourier mode; a 128×128-mode illustration exceeds 50 GB before factors/states. Tensor/banded alternatives exist, but no unverified dense initialization or assumed free-boundary FFT was pursued.

## Verification, artifacts and stopping point

The code is separate under `structured_elastic_research.py`, `gpu_structured_elastic.py`, `gpu_jump_elastic.py`, `gpu_aligned_elastic.py`, and `time_workload_research.py`. Drivers and paired timing utilities are in `examples/structured_*`, `time_workload_component_check.py`, `fourth_order_broadband_component.py`, and `report_structured_wave_research.py`.

[Evidence](evidence/structured-wave-research/) records per-frequency/mode and whole-component results, raw/envelope/Pearson metrics, exact shared-clock comparisons, accepted/rejected spectral candidates, timings and all samples, memory formulas, conditional work estimates and plots. The old lossless LTS guard remains in place; the auxiliary identity is not asserted for future noncommuting damping or electrical network dynamics.

The regression suite checks weak/natural boundaries, rigid motion, exact jump covariance, manufactured fourth-order convergence, modified energy, noncommuting mass/stiffness adjoint ordering, one-kernel/direct-recursion equivalence, precision guards and existing solver regressions. Of 61 tests, 60 passed and one optional native Elmer quadrature regression was skipped because `TRAXIS_ELMER_HOME` was unavailable; none failed. Preservation hashes cover all 947 pre-existing tracked files; original solver files and the validated audit branch remain unchanged. The work stops at component-level verification. No full-system validation, optimal production timestep or automatic scheduler change is claimed.
