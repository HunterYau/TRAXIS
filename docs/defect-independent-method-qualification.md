# Independent defect-method qualification

Work begins at `12e6455` on `research/defect-unified-transient`. All four methods are tested independently. No existing solver, physical parameter, frozen reference, production setting, or acceptance threshold is changed. No full-plate or shortened full-plate simulation, or RunPod operation, is performed.

## Scope and reference

These are 6-mm bonded intact/recessed components, using `refined_small`, original three-dimensional electromechanical equations, Gauss integration, consistent mass, original contact interpolation, full interior electrical equations and FP64. The free reference spaces contain 1,490 intact and 1,422 recessed coordinates. The in-plane mesh is **coarser than the frozen fine component**. This new experiment is not a replacement certificate for that fine mesh or for a complete plate.

Every mechanical eigenmode of these bounded reference and candidate models is retained in the analytic solution. Five-cycle Hann bursts and ringdown are compared over 350 microseconds at 50, 100, 150, 200, 250 and 300 kHz for S0 and A0. Intact voltage, recessed voltage, and their defect-induced difference must all pass. No gain, polarity, time shift or phase correction is fitted. The reported raw complex L2 compares both prescribed-motion quadratures together.

Very small terms can be omitted from **norm evaluation only**, with their complete contribution bounded by `sqrt(T) sum(|s|+|c|)`. Original modal archives retain every term. These tails and the finite-series floating-point norm allowance enter the upper estimate. This is conditional FP64 numerical verification, not interval arithmetic or a guarantee against physical measurement error. The saved CSV includes every tested frequency and mode, including unsuccessful candidates.

## Main result

Speed below is measured native CUDA-graph **changing-state stepping cost per simulated microsecond**, against the unreduced reference's fastest passing uniform LF2 step. It includes the selected method's extra operator evaluations and chosen step size. It excludes preprocessing, forcing callbacks, observations and file transfers; these exclusions prevent calling it a complete simulation timing. Initialization is reported separately. The speed range is intact/recessed, not a statistical confidence interval.

| Independent method | Selected component setting | Worst waveform error | Numerical upper estimate | Measured GPU stepping speed |
|---|---|---:|---:|---:|
| Plain fourth order | 0.468296338 ns, exact mass-based boundary-source lift | 0.000002214% | 0.000304217% | 0.876–0.879x |
| Fourth-order Chebyshev | 8 stages, nu=0.05, 2.139495079 ns, same lift, P=I | 0.000001640% | 0.000304197% | 0.996–1.017x |
| Local PZT mode reduction | Response-pattern degree 6, all static ports, eight fixed-interface modes and existing response shifts; LF2 0.530447698 ns | 0.062680% | 0.062730% | 3.179–3.851x |
| Narrow aluminum thickness reduction | Degree 7, original 0.740625–1.975 mm slab; LF2 0.270387194 ns | 0.044751% | 0.044802% | 0.996–1.006x |

The reference LF2 step is 0.270387194 ns; its worst full-record temporal error is 0.008006%, upper estimate 0.008094%. Absolute steps belong to this component's thin PZT layers and must **not** be copied to another mesh without recertification. The Chebyshev implementation is the existing independently derived fourth-order filter, not a claim of implementing a published fourth-order regional-LTS theorem.

Only PZT reduction shows substantial acceleration here. Plain fourth order costs about 14% more time. Chebyshev and narrow thickness reduction offer no convincing acceleration above timing variation on these components. They remain available as optional accuracy/research choices rather than being enabled on the premise of a speedup.

The Chebyshev search covers 3, 4, 6 and 8 stages; both integration methods cover 60%, 85% and 98% of the connected scalar stability limit. `P=I` deliberately avoids assuming a physical nodal mask commutes with consistent mass. This qualifies whole-component integration; it does **not** qualify fourth-order regional stepping through the new full-layout aluminum Riesz projector. The earlier regional harmonic/scalar-phase study remains separate evidence. No claim of a globally optimal method or a fastest configuration outside the tested family is made.

## Independent reduction search

The spatial tests use continuous all-mode solutions, so temporal error cannot improve or spoil their spatial scores.

| Configuration | Worst spatial-only voltage error | Upper estimate | Preferred 0.1% gate | Overall 1% gate |
|---|---:|---:|---|---|
| Aluminum degree 3 | 5.912396% | 5.912449% | fail | fail |
| Aluminum degree 5 | 0.252600% | 0.252650% | fail | pass |
| Aluminum degree 7 | 0.042692% | 0.042742% | pass | pass |
| PZT response degree 2 | 0.166627% | 0.166677% | fail | pass |
| PZT response degree 3 | 0.096774% | 0.096824% | pass | pass |
| PZT response degree 4 | 0.063533% | 0.063582% | pass | pass |
| PZT response degree 5 | 0.062452% | 0.062502% | pass | pass |
| PZT response degree 6 | 0.052948% | 0.052998% | pass | pass |

All physical contact coordinates, exact contact inertia and original dielectric equations are retained. The reduction is a Galerkin interior approximation after consistent-mass lifting, not independent mass inversion of the original coupled blocks. The selected PZT component has 1,151/1,086 free coordinates, versus 1,490/1,422. Its additional setup storage is not automatically smaller than the reference.

Each passing spatial candidate is separately retimed with LF2. Acceptance requires **both** the directly computed total error and a per-observable spatial-upper-plus-temporal-upper triangle bound, avoiding accidental cancellation between errors. The selected degree-6 PZT setting has a triangle upper estimate of **0.083794%**; the degree-7 aluminum setting has **0.050837%**. Degree 3 PZT requires a much smaller 0.153046-ns step to stay below 0.1%, making it less attractive despite its smaller basis.

For users willing to spend more of the overall 1% allowance, degree-2 PZT at 0.762776506 ns gives 0.190256% total waveform error, upper estimate 0.190306%. It is not the preferred accuracy configuration. Its timings remain in the evidence; it is not silently substituted for degree 6.

## Fourth-order source regularity improvement

The prescribed-motion component equations have the form

`q'' + A q = a0 s(t) + a2 s''(t)`.

For a Hann-sine burst, `s` is C2 at the endpoints, but `s''` has a first-derivative jump. Applying a fourth-order forced method to that unsmoothed acceleration source can give second-order endpoint error even when a harmonic transfer test looks excellent.

The optional exact change of variables `q = w + a2 s` gives

`w'' + A w = (a0 - A a2) s`,

and the observation becomes `V = observation @ w + (direct + observation @ a2) s`. Both accelerations must use the same consistent mass inverse. This is a coordinate/source lift, with one extra operator action during source setup, not a fitted waveform correction or an alteration of the integration method. The original displacement and voltage are reconstructed exactly. Runtime helper: `traxis/defect_boundary_source_qualification.py`.

An independent manufactured three-oscillator check gives these 350-us waveform errors:

| Method/source | approximately 80 ns | approximately 40 ns | approximately 20 ns |
|---|---:|---:|---:|
| Plain fourth, original acceleration source | 0.026239% | 0.006535% | 0.001633% |
| Plain fourth, exact source lift | 0.001474% | 0.00009208% | 0.000005813% |
| Chebyshev, original acceleration source | 0.026357% | 0.006544% | 0.001633% |
| Chebyshev, exact source lift | 0.0005495% | 0.00003431% | 0.000002331% |

Halving the step changes error by approximately 4x without lifting and 15–16x with lifting. Direct step-by-step execution of the original functions independently agrees with the closed discrete trajectories through startup and burst removal. This is a manufactured forcing-order check, not evidence of a new production-physics defect. Voltage-driven actuation with smooth forcing does not automatically have the same acceleration-source issue.

The runtime helper is also checked on the actual intact/recessed components at all six frequencies and both modes. The maximum normalized equation residual is 7.78e-12 and voltage reconstruction residual is 4.76e-16. Additional source-lift setup is 2.10–2.83 ms per complex source case (one complex operator action, evaluated through its two real quadratures), with approximately 45–47 KiB of persistent vectors. These costs are additional to the operator setup table below and do not occur every step.

## Stability, initialization and memory

Whole-component filters are polynomials of the full consistent-mass operator. Every actual component eigenvalue is checked against the effective recurrence interval `(0,4)`, with no ignored high modes. The chosen step also lies below the first boundary of the connected scalar stability interval. Reduction never increases the maximum Ritz frequency in exact arithmetic; actual reduced spectra are nevertheless recomputed.

Native GPU tests compare the actual **step increment** against CPU, rather than hiding an update discrepancy inside a large unchanged displacement. Projected forces are independently checked against the physical stiffness/electrical Schur equations. Source-free discrete energy is checked during changing-state replay. Selected maximum relative energy drifts are about 1.8e-15 for plain fourth, 1.6e-11 for eight-stage Chebyshev, 1.4e-15 for PZT reduction, and 3.6e-15 for thickness reduction. These are finite component checks, not indefinite-time or full-layout certificates.

| Setting | Cold CPU operator/basis setup | GPU setup and 16-step capture | Allocated device-pool increment |
|---|---:|---:|---:|
| Plain fourth | 0.131–0.133 s | 0.053–0.136 s | 3.27–3.37 MiB |
| Eight-stage Chebyshev | 0.131–0.133 s | 0.093–0.110 s | 3.27–3.37 MiB |
| Selected PZT reduction | 0.294–0.295 s | 0.025–0.034 s | 2.13–2.23 MiB |
| Selected thickness reduction | 0.120–0.123 s | 0.035–0.061 s | 3.88–3.98 MiB |

Common component assembly is recorded separately. Shared first-use GPU library/JIT warmup took 7.58 s and was performed before paired timings. The all-mode verification eigensystems cost approximately 0.26–0.50 s each; this is qualification overhead, not a mandatory production initialization step. Host RSS around cold operator construction ranged roughly 110–182 MiB; per-configuration samples and numerical-array storage estimates are saved. Device-pool increments exclude driver/display/context overhead and are **not** total VRAM requirements for a full simulation. GPU time uses native sparse operations and graphs on the local RTX 3060 Ti. No GPU/CPU fallback is silently mixed into the speed measurements.

Each native measurement contains five repeats of 256 changing-state steps, using persistent FP64 operators, factors and buffers; sixteen steps are captured per graph. Costs per simulated microsecond include all one/two/stage-count full actions. The backend is the same for reference and candidate. Cached and cold host setup are distinguished. The report's setup-inclusive 350-us costs are **projections from these measurements**, not recordings of a marched 350-us run or of a plate. Individual speedups are not multiplied.

## Frozen fine-mesh qualification remains distinct

Existing fine-mesh evidence still applies to the **unchanged** original degree-4/full-static PZT basis and degree-7 thickness reduction: resolved defect-voltage errors 0.141330% and 0.082008%, with upper estimates 0.735459% and 0.680462%. Those meet the conditional 1% component gate, not the preferred 0.1% gate in every case. The newly selected degree-6 basis has not been run through that larger frozen fine-mesh transient verifier. Its 0.0627% new small-component result must not replace the fine-mesh bound.

No new method is installed into the full-plate production workflow. Full-layout regional Chebyshev qualification, enriched-basis fine-mesh verification, spatial/temporal convergence, actual full-plate throughput and memory remain unestablished. The independent component recommendation is degree-6 PZT reduction; exact consistent-mass operators remain the conservative full-layout reference. Narrow thickness reduction remains optional because its speed benefit here is negligible. Neither time integrator is promoted on speed grounds.

## Evidence and reproduction

New code is isolated in the qualification modules and example scripts. The existing `local_time`, full-plate executors, exact mass/electrical solvers, CUDA backends, frozen evidence and production configurations remain untouched. Git diff and a before/after SHA-256 manifest verify **all 1,251 original tracked files unchanged**.

Machine-readable selected/candidate results, per-frequency CSV and preservation checks are in [the evidence directory](evidence/defect-independent-method-qualification/summary.json). Full modal coefficient archives, GPU repeats, failures/screens, checkpoints and initial abandoned analysis versions are preserved under `outputs/defect-independent-qualification`. The interrupted analysis attempts were norm-evaluation experiments, not full simulations; their completed component setup and modal archives were reused rather than rerun.

From this worktree, use the project interpreter with this import pattern:

```python
import sys, runpy
sys.path.insert(0, '.')
sys.argv = ['qualification', '--output', 'outputs/defect-independent-qualification/NEW-STUDY', '--phase', 'spatial']
runpy.run_module('examples.qualify_defect_methods', run_name='__main__')
```

Repeat with `--phase temporal`, then run `examples.qualify_defect_reduced_steps`, `examples.qualify_defect_gpu` (adding `--local-cuda-root` for the existing local libraries), and `examples.report_defect_method_qualification`. Use a new study folder for changed source or settings. Existing waveform archives are not overwritten. CPU/source-integrity tests are `tests/test_defect_method_qualification.py`.
