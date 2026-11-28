# Stability checker review and theoretical-cutoff implementation

This review changes the checker and scheduling policy, not the LTS integration, meshes, material model, mass, electromechanical equations, FP64 precision or GPU propagation kernels. It performs no production plate run, time propagation or RunPod operation. The old checker, unchecked fixed-step configuration and all results remain preserved.

## Decision rule

The current default is `configs/optimized-pzt-theoretical-cutoff.json`, prepared as `outputs/simulation-runs/optimized-pzt-cutoff-001`. It keeps exactly two simulations: 6/64/1 then 8/64/1, both at **9.4 ns coarse / 4.7 ns fine**. There are no automatic step changes or extra temporal verification runs.

- An analytic sufficient bound below **4.0**, with nonnegative effective stiffness, accepts without an eigenscreen.
- Otherwise the actual weighted effective operator is screened numerically with two independent starts. Resolved numerical estimates below **4.0** are accepted, including values between 3.8 and 4.0. There is no fixed percentage safety margin.
- As soon as a computed Rayleigh value reaches or exceeds **4.0**, the checker returns the violation without waiting for eigenpair convergence or the second start. A resolved negative eigenmode is also unstable.
- The scheduler saves the report, prints `STABILITY STOP` with the decision, observed score and cutoff, and halts before propagation or the next mesh. It does not silently select a smaller step. Completed prior data is retained; the pod is not stopped.
- If numerical uncertainty crosses the boundary, symmetry/partition checks fail, independent starts disagree, or iteration limits are exhausted, the outcome is explicitly **unresolved**. It halts with that label, without inventing an instability finding or a successful certificate.

The coefficient is constant for a fixed linear mesh/operator/time step. It is screened once per distinct stage and reused through the hashed stage receipt, rather than recalculated for every frequency or propagation step. An unchanged verified completed stage is not rerun. Results record stability screening separately from temporal accuracy.

## Mathematics independently checked

Write `A=M^-1 K` and let P select whole fine mass blocks. For the unchanged coarse-source two-level LTS recurrence,

```
B = H^2 A - H^4 A P A / 16
u_next = 2 u - u_previous - B u + discrete forcing.
```

When `MP=PM`, B is M-self-adjoint. In mass-normalized coordinates it is symmetric. Its modal amplification roots solve `r^2-(2-lambda)r+1=0`. For a positive deformational mode, `0<lambda<4` puts both roots on the unit circle. Above 4 or below 0, one root has magnitude greater than one. At exactly 4 the repeated root -1 generally permits linearly growing alternating solutions, so this implementation excludes equality. Physical zero modes are allowed; their rigid motion is distinct from a negative mode.

This is consistent with the symmetric effective-operator and discrete-energy treatment in [Grote and Mitkova, section 3.1](https://arxiv.org/abs/1205.0654). The pointwise source forcing does not change the homogeneous operator's eigenvalues. No theorem for a new integration algorithm is claimed.

The existing element bound is a sufficient full A-form bound, not the actual LTS spectrum. If `K_e <= U_e M_e` on every actual element, assembly and interface congruence give `K <= max(U_e) M`, including consistent tied mass. With `x=H^2 max(U_e)`, LTS2 positivity follows for x<16; `lambda_max(B)<=x` is a conservative upper. A conservative bound above 4 is **inconclusive**, not evidence of instability. The smaller host shapes and piezoelectric constitutive upper remain included. Floating-point reconstruction enclosures are not advertised as directed-rounding certificates.

The new checker validates whole-block mass closure before using that analytic argument. It also compares the actual local action against `A(Px)` on all output/interface rows. This prevents a wrong regional operator from receiving acceptance merely because its step bound appears small. M is used for the LTS2 inner product; the existing experimental fourth-order operators use K on deformational modes. K is semidefinite and excludes rigid modes, so those auxiliary tests do not certify arbitrary rigid-mode drift.

## Findings about the previous implementation

The LTS polynomial, weighted metric selection, local-element maximum assembly principle and theoretical boundary were consistent with the derivation. Small independent comparisons reproduce the existing forced LTS recurrence. The following issues were in convergence/decision policy and qualification:

1. **3.8 was an additional safety policy.** It was not the mathematical boundary, and it is removed only in the new selectable checker.
2. **Thirty iterations and a relative 1e-7 eigenpair target could be insufficient even far below 4.** Nonconvergence correctly meant no certificate, but the scheduler's automatic time-step reduction treated it too aggressively. The new fixed-step queue never does that.
3. **A fixed 1e-5 agreement test was disconnected from the actual eigenpair residuals.** The new two-start comparison uses their measured residuals and rounding scale.
4. **A Ritz value plus its residual is not a guaranteed upper bound on the largest eigenvalue of an unexplored subspace.** The old report already disclaimed a formal global certificate; the new report makes this qualification explicit and calls that quantity a *numerical residual envelope*. It must not be confused with the analytic assembled-form upper bound.
5. **Closure validation belonged before analytic acceptance.** Previously an inconsistent partition could be caught later in the executor, after the screen. It is now checked first. The actual local/full action comparison also verifies the required input projection and output coupling.

## Numerical implementation

The separate `traxis/convergence_cutoff.py` preserves `traxis/convergence_stability.py` as the 3.8 reference. It uses GPU-resident weighted restarted Arnoldi/Rayleigh-Ritz bases, with two passes of reorthogonalization and reapplication of the metric after each pass. The small projected problem uses both its projected operator T and Gram matrix G, rather than silently assuming perfectly orthonormal vectors. Weighted symmetry and orthogonality are checked.

Each candidate eigenpair's residual is recomputed with an actual operator application. [SLEPc's official accuracy discussion](https://slepc.upv.es/release/documentation/manual/eps.html#reliability-of-the-computed-solution) motivates true residual checks and distinguishes Hermitian residual error information from stronger claims about the full spectrum. Two independent starts and four retained upper Ritz vectors improve numerical robustness; they do not turn a finite-subspace estimate into a proof that no unobserved mode exists.

The largest-mode residual target is the smaller of `1e-4*max(1,abs(theta))` and `0.1*(4-theta)`. Acceptance also requires `theta+residual<4`. Thus the needed eigenpair accuracy tightens near the true boundary, without imposing a replacement 3.8 cutoff. A maximum of 120 restart cycles is allowed. The previous observed score near 3.1984467 with residual 2.55e-5 satisfies this new far-from-boundary tolerance; a complete numerical screen still needs the independent second start to agree. Near the FP64 rounding limit, an unresolved classification is retained instead of pretending to distinguish arbitrarily close values.

Analytic reports use `analytic_effective_upper` and `full_operator_scaled_bound`; numerical reports use `maximum_estimated_score` and `numerical_residual_envelope`. An upper bound that was too conservative for analytic acceptance is not printed as though it were an observed unstable mode.

## Lightweight verification

Tests include accepted eigenvalues 3.8, 3.9, 3.999 and 3.99999999; rejection at the boundary and above; immediate rejection before convergence; negative-mode rejection; non-diagonal weighted metrics; wrong-metric detection; actual local/full action checks; mass-block closure; true residuals; independent-start agreement; and unresolved-budget reporting. Scalar recurrence and discrete-energy tests independently demonstrate bounded subcritical behavior, linear growth at 4 and exponential growth above 4. A large conservative upper with an actual 3.95 maximum is accepted numerically rather than misclassified as unstable.

Mocked scheduler tests prove that a violation/unresolved screen invokes no propagation and never starts mesh two, while two accepted meshes run exactly once each and their completed results are reused. Debug output, unchanged step values, cache identity and unchecked/reference paths are exercised.

The local GPU validation uses four tiny matrices around the boundary and the independent **8,091-DOF** bonded aluminum/three-PZT component, on reference and exact backends for LTS2/plain4/Cheb4. All ten checks passed; actual local/full relative differences were below 1e-16. No time propagation or full plate was run. These tests validate the checker wiring and component mathematics, not complete production stability.

Detailed CPU/GPU evidence and reference hashes are retained under `outputs/theoretical-stability-validation`. The original LTS solver, optimized propagation module, physical operators and 3.8 reference checker are verified unchanged by Git diff and SHA-256 against the pre-change snapshots. No pod or simulation is restarted by preparing this implementation.
