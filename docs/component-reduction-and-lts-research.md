# Component reduction and LTS efficiency research

Branch: `research/spectral-solver-optimization`. Reference before this work: `229d29d`.

The most defensible immediate improvements are tighter element stability bounds, removal of a redundant action for LTS ratios above two, and exact compression of extruded PZT geometry. Larger production time steps are **candidates, not validated settings**. Component reduction is promising only after adding electrical, interface-inertia, and initial-acceleration corrections; its nominal dense storage remains unsuitable for the local GPU.

All changes are separate research modules. Existing production solvers, LTS executors, configurations, exact optimizations, and optional GLL/hybrid implementations were preserved. No full-plate simulation, shortened full-plate benchmark, or RunPod operation was performed. The current production preparation settings remain 4.9/9.8 ns for six rings and 4.7/9.4 ns for eight rings.

## Scope, artifacts and implementation

New implementation:

- `traxis/lts_configuration_research.py`: element bound assembly, small complete spectra, cached Chebyshev coefficients, algebraically equivalent delta recurrence, optional stabilized recurrence.
- `traxis/pzt_component_research.py`: small consistent-mass electromechanical reference, separate Craig–Bampton and mechanical Q2-XY/Q1-Z experiments.
- `traxis/gpu_compact_pzt_geometry.py`: separate exact FP64 tensor geometry adapter, with the original device operator retained.

Drivers are `examples/component_timestep_bounds.py`, `component_lts_accuracy.py`, `component_lts_workload.py`, `pzt_component_reduction_study.py`, `component_reduction_startup.py`, `component_reduction_charge.py`, and `component_gpu_operators.py`. `summarize_component_lts_research.py` only processes saved evidence.

[Saved evidence](evidence/component-lts-research/) contains per-frequency/mode CSVs, all accepted and rejected step screens, GPU timing samples, resource forecasts, checksums and plots. Raw working outputs are in `outputs/component-lts-research/`. Dense research helpers impose component-size limits; they are not production alternatives for a large plate.

## Existing timestep restrictions

The aluminum bound uses a generalized element row norm. The coupled bound adds the aluminum and worst PZT bounds. The existing fine-step safety factor is 0.8; the effective LTS screen uses 3.8 rather than the formal upper endpoint 4. These margins were retained.

The old numerical screening adapters target older storage classes. Their cached certificates cannot simply be reused for the current refined-aluminum matrix-free adapter. A screen must match the actual mass, stiffness, partition and step. A fine region must contain whole coupled mass blocks: mass normalization and the fine projector must commute for the normalized polynomial analysis used here.

For exact assembly through arbitrary interface maps `Te`, if `Ke <= Ue Me` as quadratic forms, then

```
K = sum(Te' Ke Te) <= max(Ue) sum(Te' Me Te) = max(Ue) M.
```

Thus `max`, rather than the sum of independently bounded host/PZT forms, suffices for the **ordinary** global leapfrog bound when the actual mass and constraints are used. The piezoelectric pointwise stiffness bound uses `cD = cE + e' epsS^-1 e`, which bounds the condensed open electrical contribution. This argument does not justify a lumped replacement mass or certify an LTS effective operator.

Small complete element eigendecompositions sharpen the aluminum row bound. The implementation adds reconstruction and orthogonality norm enclosures and a roundoff cushion. These are floating-point enclosures, not directed-rounding interval certificates.

| Element | Row-bound ordinary step | Sharper element step |
|---|---:|---:|
| Q5 aluminum, 4 × 4 × 1 mm | 12.148 ns | 15.911 ns |
| Q5 aluminum, 0.75 × 0.75 × 1 mm | 6.415 ns | 8.582 ns |
| Q5 aluminum, 0.6667 × 0.6667 × 1 mm | 5.806 ns | 7.786 ns |
| Six-ring Q2 PZT, element bound | 9.994 ns | Not sharpened |
| Eight-ring Q2 PZT, element bound | 8.532 ns | Not sharpened |

For these representative shapes, the refined aluminum dominates the sharper assembled bound. Retaining 0.8 gives a hypothetical fine step of **6.229 ns**, coarse step **12.457 ns** at ratio two. This is 1.271×/1.325× the current six/eight-ring steps, projecting **21.3%/24.5% fewer steps** and approximately that runtime reduction if action costs remain unchanged. Actual production transition shapes, the assembled LTS effective spectrum, source treatment and voltage accuracy must still be checked. Do not apply these values automatically. Using only `max` with the old row bounds gives 4.645 ns after the margin, which by itself does not establish an increase over current settings.

The coarse ordinary 0.8-bound is about 12.729 ns versus 6.229 ns fine, a natural ratio near two. A higher LTS ratio is therefore not automatically useful for this geometry.

## Separate LTS recurrence and stability results

The unstabilized delta recurrence is algebraically identical to the existing split method. It evaluates one full action and `p-1` local actions per coarse step. The existing ratio-two specialization already does this. For larger ratios the old generic recurrence performs one redundant initial local action.

Measured random-snapshot CPU callback results, without evolving a plate:

| Ratio p | Old / new local actions | Relative step difference | CPU step speedup |
|---|---:|---:|---:|
| 2 | 1 / 1 | 5.84e-17 | 0.98× |
| 3 | 3 / 2 | 1.72e-16 | 1.34× |
| 4 | 4 / 3 | 2.51e-16 | 1.30× |
| 8 | 8 / 7 | 5.84e-16 | 1.19× |

These are small dense CPU timings, not GPU or full-simulation speedups. Coefficients depending only on ratio/stabilization are cached. The research helper still allocates vectors; it does not replace the production CUDA Graph workspace.

With fine step `h` and full/local costs `Cf, Cl`, ideal work per simulated time is `(Cf+(p-1)Cl)/(p*h)`. When `Cf` and `Cl` are similar, increasing the ratio saves little. Both current actions include PZT and coupled mass operations, so the fraction of fine DOFs is not the fraction of runtime. Partition reduction also requires closure over consistent-mass blocks and cannot be inferred from PZT footprint alone.

An optional published stabilized leapfrog-LTS recurrence uses

```
delta = 1 + nu/p^2
omega = 2 T_p'(delta) / T_p(delta)
P_p(x) = 2 [1 - T_p(delta - x/omega)/T_p(delta)].
```

`P_p(0)=0` and `P_p'(0)=1`. `nu=0` recovers the reference method; `nu=0.05` was tested separately. This is a different optional integrator, not an exact performance-only replacement. The mathematical basis and removal of critical unstable step intervals are described by [Grote, Michel and Sauter](https://arxiv.org/abs/2005.13350). Their subsequent [inhomogeneous-wave analysis](https://arxiv.org/abs/2409.18085) also addresses forcing across the coarse/fine interface; its weighted-transition treatment has not been silently added here.

Other integrators were considered analytically rather than added speculatively. Classical RK4 permits `omega*dt <= sqrt(8)` on the imaginary axis, derived from its fourth-degree stability polynomial, versus 2 for ordinary leapfrog. That is only 1.414 times the oscillator stability step for four derivative evaluations, with a different energy/dispersion error and no existing LTS graph executor. It offers no clear work reduction here. An unconditionally stable implicit method would require a coupled mass/stiffness solve each step; unconditional stability would still not guarantee accurate phase. Neither warrants replacing the existing explicit production algorithm on this evidence. Diffusion-oriented stabilized explicit schemes should not be assumed suitable for this nearly undamped wave spectrum.

A two-DOF coupled oscillator sweep found narrow unstable intervals despite satisfying the fine CFL condition: p=2 at H=0.1393–0.1435 s, p=4 at 0.1504–0.1558 s, p=8 at 0.15310–0.15895 s. Stabilization removed the sampled holes over H=0.01–0.19 s. These are toy-model seconds, not plate timestep recommendations. Small direct-recursion tests verify the spectral response formula and modified discrete energy conservation. Stabilization is not physical damping and does not eliminate temporal dispersion.

## Coupled component voltage and temporal accuracy

The bonded diagnostic has a 40 × 20 × 1 mm Q2 aluminum component, a one-ring/eight-sided Q2 PZT, 531 free DOFs and 477 fine DOFs. It retains full 3D electromechanics and consistent PZT mass, with the existing interpolation map. An imposed outer-rim S0/A0 displacement supplies the same stiffness and acceleration forcing to each candidate. This is a bounded component diagnostic, not a production plate or measured experiment.

Complete small effective spectra screen each candidate. Spectral discrete impulse responses, independently verified against direct small recurrence steps, are convolved with a five-cycle Hann-squared signal. Voltage records last 350 us. The reference is the exact continuous all-mode solution of the same small model. No amplitude scaling, time shift or phase fit is used. All six frequencies 50–300 kHz and both modes are included.

| H / h (ns) | Ratio | nu | Worst raw voltage L2 | Outcome |
|---|---:|---:|---:|---|
| 9.4 / 4.7 | 2 | 0 | 0.2433% | Component passes |
| 12.4 / 6.2 | 2 | 0 | 0.4234% | Component passes |
| 18.8 / 9.4 | 2 | 0 | 0.9733% | Little accuracy margin |
| 24.8 / 12.4 | 2 | 0 | 1.6939% | Stable; accuracy fails |
| 37.6 / 18.8 | 2 | 0 | 3.8943% | Stable; accuracy fails |
| 18.8 / 4.7 | 4 | 0 | 0.8100% | Component passes |
| 37.6 / 9.4 | 4 | 0 | 3.2404% | Stable; accuracy fails |
| 24.8 / 12.4 | 2 | 0.05 | 1.6635% | Stable; accuracy fails |
| 37.6 / 18.8 | 2 | 0.05 | 3.8244% | Stable; accuracy fails |

At H=12.4 ns, worst envelope error is 0.0903%, carrier phase difference 0.0475 degrees; at H=18.8 ns/p=2 these rise to 0.2074% and 0.1095 degrees. Small phase errors can accumulate into larger full-record waveform differences.

H=49.6 ns at p=2/4 (nu=0) has maximum scaled eigenvalues 3.9817/3.9776: formally stable, but rejected by the existing 3.8 margin. p=2/nu=0.05 gives 3.8844, also rejected. H=75.2 ns/p=4 has about 5.1489 with either stabilization setting and is unstable. No voltage result is claimed for rejected candidates. The component's ordinary CFL is 33.94 ns, much larger than the refined production element bound, so its absolute step limits cannot be transferred to production.

![Component temporal accuracy and instability](evidence/component-lts-research/lts-accuracy-stability.png)

## PZT component reduction

The separate dense prototype uses a two-ring/16-sided Q2 PZT, 1,881 mechanical DOFs, 627 retained physical contact DOFs and 1,254 interior DOFs. It preserves the original Gauss-6 quadrature, material, geometry, consistent mass and full electrical discretization. Electrical interior potentials are eliminated exactly before mechanical reduction:

```
Kshort = KE + Bi Dii^-1 Bi'
g = B psi,  C = psi' D psi
Kopen = Kshort + g g'/C.
```

The CB transformation keeps every interface displacement and includes static constraint modes `Psi=-Kii^-1 Kib`, fixed-interface eigenmodes, and optional attachment corrections. All reduced matrices and forces use congruence/projection (`T' K T`, `T' M T`, `T' g`), preserving symmetry, mass positivity and virtual work. This follows the component-mode framework described in [Craig and Chang's NASA review](https://ntrs.nasa.gov/api/citations/19770003325/downloads/19770003325.pdf); the exact enrichment choices below are this project's research, not a published guarantee for our PZT.

Plain modal truncation badly misses the electrical static direction. Adding `Kii^-1 gi` fixes most voltage error. Interface inertia directions `Kii^-1 (Mib + Mii Psi) B` improve contact forces, where B contains spatial Legendre polynomial patterns through degree four or eight, independent of the tested frequencies. One further mass attachment contains the residual of `M^-1 g` after the constraint lifting. Its inclusion preserves the port's initial/high-frequency moment `g' M^-1 g`.

Harmonic S0/A0 boundary motion and five-cycle transients were tested at all six frequencies and five intermediate frequencies, 75/125/175/225/275 kHz. No response fitting was used.

| Reduction | DOFs | Worst voltage error | Worst pulse error | Worst reconstructed physical contact-force error |
|---|---:|---:|---:|---:|
| Static constraints only | 627 | 57.78% | 58.31% | 141.55% |
| 24 modes + electrical attachment | 652 | 0.5554% | 0.7645% | 49.34% |
| 64 modes + electrical attachment | 692 | 0.0321% | 0.0423% | 46.50% |
| 24 + electrical + degree-4 inertia | 697 | 0.0823% | 0.1124% | 26.38% |
| 24 + electrical + degree-8 inertia | 787 | 0.000482% | 0.006061% | 0.8567% |
| Previous + initial-mass attachment | 788 | 0.000302% | 0.006061% | 0.8562% |

Generalized interface-force error for the final model is 0.02299%; virtual-work projection residual is below 2.5e-13 relative. Both generalized and reconstructed physical forces are recorded: generalized forces include the constraint lifting of interior residuals, so reporting only that smaller error would hide a failing reconstruction in several candidates.

The first fixed-interface resonance, 806.462 kHz, is retained to numerical precision. Near-zero harmonic phase differences here reflect a lossless symmetric component below that resonance, not general proof of production phase accuracy. Transient comparisons are more informative.

An explicit startup diagnostic exposed a limitation missed by band-limited pulses: the 787-DOF model had 4.327% initial port-acceleration error. The additional mass attachment reduced it to roundoff, with 0.0000237% waveform error through 20 ns and 0.4403% through 2 us for an externally applied port-shaped mechanical force. This does not validate every arbitrary broadband force or interface deformation. Its ordinary isolated-body CFL improvement is only 1.055× after this correction, and the host may still dominate the full system.

Independent electrical reconstruction verifies interior equilibrium and open electrode net charge to about 4e-15 relative. The final reduced net charge differs by at most 0.0003023%. The algebraic nodal cancellation fraction changes by at most 7.13e-6 absolute, including cases with 99.66% cancellation. This is a `g_i u_i` nodal decomposition, not a quadrature-local physical charge map. Capacitance remains 1.114771 nF; no electrical loading or voltage normalization was changed.

Mechanical Q2-XY/Q1-Z restriction, with full Q2 electrical condensation retained, failed: about 36.01% voltage and 35.86% transient error. It is retained as a rejected experiment; no production GPU implementation was pursued.

![Component reduction accuracy](evidence/component-lts-research/cms-accuracy.png)

## GPU, memory and full-system projections

Exact extruded-geometry compression reconstructs the original inverse Jacobians and quadrature weights to below 5e-15 relative. All mechanical, coupling, dielectric and mass action comparisons are below 1.6e-15. Geometry storage falls from 11.06 to 0.927 MB for six rings and 13.27 to 1.112 MB for eight rings. This saves about 10–12 MB per shared geometry, not an order of magnitude in total GPU memory. Median isolated tensor timings improved 1.02× and 1.19× in one run; samples fluctuate, so no fixed full-simulation gain is promised. Small full electromechanical stiffness improved 0.9824 to 0.9644 ms (about 1.02×) in the final run.

The compact adapter has a different geometry ABI. It rejects accidental use by the old expanded-geometry grouped kernel; a compact grouped kernel/adapter is still required before production integration. Holding both reference and compact device geometries during verification does not produce a net memory saving.

The final 788-DOF reduced stiffness action took 0.02206 ms versus 0.9824 ms for the small full matrix-free electromechanical stiffness (44.5×). **This excludes reduced mass inversion, interface maps, initialization and the aluminum. It is not a full-simulation speedup.** A captured CuPy cuBLAS matmul hit its stream-binding capture restriction; the benchmark instead uses the project's existing FP64 raw CUDA dense-matvec kernel. No dependencies were installed.

Dense component reduction is not yet a sensible nominal implementation on the local RTX 3060 Ti. Keeping all nominal physical interface DOFs gives 7,875/9,411 boundary DOFs for six/eight rings. Even a smaller illustrative 65-interior-coordinate reduction costs about 9.83/14.01 GiB for three PZTs' dense reduced matrices, mass factors and body bases alone, before host states, reference operators and workspaces. The more enriched basis costs slightly more. No such allocation was attempted. The local machine has 8 GB VRAM and about 16 GB RAM, with roughly 5.75 GiB RAM and 6.0 GiB VRAM available at the initial check.

Next production-oriented reduction research should build/project bases sparsely or implicitly and exploit the existing host interface map before storing dense body-interface matrices. Arbitrary interface truncation would require new work/force validation. The reduced mass mixes Cartesian components, so the existing scalar three-RHS mass solver is not a drop-in inverse. Component setup cost was about 0.46 s for the final small basis, excluding assembly and validation, but nominal setup has not been benchmarked.

Amdahl's law governs any cumulative gain: if a measured component occupies fraction f of runtime and is accelerated by s, total speedup is `1/(1-f+f/s)`. No trustworthy new full-system profile exists here; multiplying the 44.5× stiffness number by the timestep projection would be unjustified. The most credible conditional full-run estimate is the **21–25% runtime reduction from fewer steps** if the proposed bound candidates pass actual-operator and temporal validation. Higher ratios offer additional benefits only if full/local cost separation and accuracy permit them. No overall full-simulation speedup is declared measured.

## Verification and next decision

All numerical comparisons retain FP64 and the consistent-mass reference. Tests cover recurrence equivalence, operator counts, nonmatching-interface bound assembly, instability roots, spectral convolution versus direct recurrence, discrete energy, CB static/full-basis limits, mass-moment preservation, geometry rejection, and existing LTS/spectral regressions. The final suite ran 46 tests: 45 passed and the optional native Elmer test was skipped. Git diff and SHA-256 checks found all 828 protected existing files unchanged; the original audit branch still points to `5a0e5d7fcd498edef6bb20a30a41125bb6859535`. Counts and preservation hashes are recorded in the evidence directory.

Priority order: retain successful exact optimizations; validate/cache tighter bounds over actual transition shapes; retain ratio two unless profiling justifies a higher ratio; validate proposed larger steps against phase and voltage before using them; keep stabilized recurrence and enriched component reduction optional. Neither passing small component tests nor removing a toy instability interval establishes full-system validation. Existing GLL/hybrid mass experiments and reference fallbacks remain available and unchanged.
