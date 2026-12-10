# Phase 3: 2-D plane-strain Q4/Q5 GLL strip qualification of S0 and A0

**Solver.** `traxis/plane_strain_sem.py` is a new module; no existing solver is touched.
- Qp GLL quadrilaterals (p = 2–5) with GLL stiffness quadrature and a diagonal GLL mass.
- Aluminium: E = 68.9 GPa, ν = 0.33, ρ = 2700 kg/m³.
- Strip: 500 × 3.175 mm with absorbing layers 360 mm long at both ends (≥ 2 S0 wavelengths at 30 kHz). The layers use
  mass-proportional damping η = η_max s³.
- Central difference is the primary integrator: one fused CUDA CSR kernel per step. cuSPARSE could not load
  (missing nvJitLink DLL); the GPU result matches the CPU to 3e-15.
- Notch: 30 × 1.5 mm, bottom, centred at x = 250 mm.
- Excitation: equal (S0) or opposite (A0) tangential point tractions on the top and bottom surfaces at x = 150 mm.
- Signals: S0 = (u_x,top + u_x,bot)/2 and A0 = (u_x,top − u_x,bot)/2, recorded at x = 200, 300 and 350 mm.

**Meshes.**

| mesh | elements through intact thickness | elements through floor | notes |
|---|---|---|---|
| Q5 2.5 mm, Q5 2.0 mm, Q4 2.0 mm | 3 | 2 | the layers are conforming, so "f2" meshes have 3 intact elements |
| Q5 2.0 mm f1 | 2 | 1 | |
| Q2 4.0 mm / 2.667 mm | as in the archive | | archive-like, pure S0 only; diagonal GLL mass, unlike the archived Q2 |

**Broadband method.**
- Each mesh × plate × mode case is run once with a unit discrete impulse. Its spectrum is flat to Nyquist, so it has
  full energy from 30 to 450 kHz.
- The six 5-cycle Hann bursts follow by exact discrete convolution.
- The directly simulated A0 300 kHz Q5 2.0 notch burst matches the convolved one to **8.9e-13** (limit 1e-3) on all 16
  channels.

**Integrator checks.** Common time step 11.5 ns (90% of the smallest stable step).
- `me4_step` (ratio 1) and the production `fourth_order_step` agree with this module's ME4 update to < 1e-12 on a
  252-DOF strip (unit test). The originals are capped at 650/2000 DOFs, so the full-size ME4 run uses the verified copy.
- ME4 vs central difference, undamped, A0 300 kHz, notch: waveform difference ≤ 0.23% and arrival difference
  ≤ 0.0011 T at 350 mm. This is consistent with the central-difference phase error (ωΔt)²/24 ≈ 2e-5; no ME4 issue was
  found.

**Absorbing layer.** Reflection = (standard − double-length layer) / incident, measured at 450 and 350 mm.
- S0: 0.43% at 50 kHz, falling to 0.05% at 300 kHz.
- A0: ≤ 4e-7.
- **Under 1% at every frequency.**

**(a) Intact plate vs exact Lamb dispersion.** The E1 arrival at 350 mm is compared with the 200 mm signal propagated
150 mm using the exact Rayleigh–Lamb k(f).
- **All Q4/Q5 meshes pass at every frequency:** |error| ≤ 0.0088 T (S0) and ≤ 0.0036 T (A0).
- The Q4/Q5 curves are identical across meshes, so this small residual is the estimator/reference floor, not mesh error.
- Group velocities from 200→350 mm are within 0.1% (S0) and 0.7% (A0) of `analytical-reference.csv`.
- Q2 S0 also passes (worst 0.030 T, Q2 4.0 mm at 300 kHz).
- Leakage of the other mode is ≤ 5e-5 for Q4/Q5 and ≤ 1.8% for Q2.
- Figure: `docs/research-results/q5-phase3/arrival-error-vs-frequency.png`.

**(b) Convergence, Phase 2 metrics with unchanged thresholds** (x = 200/300/350 mm × 6 frequencies). Rows marked n/a are
those where the direct packet does not end before the geometric first-edge-reflection time; this covers mostly
50–100 kHz and A0.

| comparison | plate | arrival pass | windowed pass / n/a | max \|Δt\| (T) | max env / phase | max raw L2 |
|---|---|---|---|---|---|---|
| Q5 2.5 vs 2.0 | intact | 36/36 | 27 / 9 | < 1e-4 | < 1e-4 | < 1e-4 |
| Q5 2.5 vs 2.0 | notch | 36/36 | 24 / 12 | 0.0018 | 0.30% / 0.12% | 0.8% |
| Q4 vs Q5 at 2.0 | intact | 36/36 | 27 / 9 | 0.0002 | 0.03% / < 0.01% | < 0.1% |
| Q4 vs Q5 at 2.0 | notch | 36/36 | 24 / 12 | 0.0048 | 0.79% / 0.30% | 2.1% |
| Q2 archive-like 4.0 vs 2.667, S0 | notch | 18/18 | 3 / 4 (11 fail) | 0.026 | 21.8% / 4.9% | 37.8% |

- The defect-induced signal (notch − intact, same mesh) passes everywhere it applies for Q5/Q4: worst Q4-vs-Q5 A0 is
  env 1.8%, phase 0.43%, |Δt| 0.013 T.
- For Q2 S0 the defect-induced signal fails: 11/18 arrival passes, env up to 76%.

**(c) Floor elements, Q5 2.0, notch.** One vs two elements through the 1.675 mm floor differ by ≤ 0.0006 T in
arrival, ≤ 0.14% in envelope and ≤ 0.3% in raw L2 (defect-induced: ≤ 0.0019 T, ≤ 0.24%). **With Q5, one floor element
is already converged.** The floor resolution matters for Q2 (the earlier 3% A0 frequency error), not for Q5. The test
did not demonstrate a floor effect at Q5.

**Pure-S0 envelope check.** With pure S0 excitation, the archive-like Q2 pair still shows S0 envelope errors at 200 mm of
2.5 / 2.0 / 4.8 / 16% at 150 / 200 / 250 / 300 kHz (notch), and up to 2.6% intact. These are similar to Phase 2's
1.7–3.0%. **The difference persists, so the Phase 2 S0 envelope error is not explained by A0 leakage**; it is consistent
with Q2 discretization. For Q4/Q5 the S0 envelope differences are ≤ 0.25%.

**Cost** (RTX 3060 Ti, 21,739 steps for 250 µs, peak RAM well under 2 GB):

| mesh | DOFs | wall time per run |
|---|---|---|
| Q5 2.0 f2 | 97,632 | 32 s |
| Q5 2.5 f2 | 78,112 | 26 s |
| Q5 2.0 f1 | 67,122 | 21 s |
| Q4 2.0 f2 | 63,466 | 16 s |
| Q2 | 6–13 k | < 1 s |

- Throughput is about 15 ns of wall time per DOF-step for Q5 (32 s / (97,632 × 21,739)), i.e. 1.65e-10 s per stored nonzero per step.
- The double-length reference layer: 124,192 DOFs, 65 s. ME4 costs 2.1× central difference per step.
- 27 runs in total, the longest 65 s. Every run printed its estimates first and stayed within 10 min / 6 GB.

**Verdict.** Q4 and Q5 GLL with diagonal mass at h ≤ 2.5 mm qualify S0 and A0 from 50 to 300 kHz in 2-D under the
Phase 2 criteria, with the notch included. This is 2-D only: it does not include the circular recess, 3-D scattering or
the PZT coupling.

Outputs: `docs/research-results/q5-phase3/` (results.json, mesh-comparisons.csv, figure). Raw impulse responses are in
the ignored `outputs/q5-phase3/`. Reproduce with `python -m examples.q5_phase3_strip --stage run|analyze --output
outputs/q5-phase3`.

## Follow-ups (after Phase 3 review)

**1. Windowed metrics at 50–100 kHz with an extended window.** The absorbing ends reflect < 1%, so the window can run past
the geometric first-edge-reflection time.
- New end: the tail of the excited mode's direct packet leaves the recording span. That is
  (350 − 150 mm)/c_g,analytical(mode, fc) + 5/fc (burst) + 2/fc. It comes from the setup only, not the data.
- Ends: S0 177/108 µs and A0 235/146 µs at 50/100 kHz.
- **All 50/100 kHz windowed comparisons now apply and pass.**
  - Q5 2.5 vs 2.0, Q4 vs Q5, and floor 1 vs 2: worst envelope 0.26% and phase 0.11% (Q4 vs Q5, notch, A0).
  - The archive-like Q2 S0 pair also passes at 50/100 kHz (envelope ≤ 1.7%).
- Table: `docs/research-results/q5-phase3/mesh-comparisons-extended-window.csv`. The original geometric-window table is
  unchanged.

**2. Q2 pure-S0 check with consistent mass**, as in the archived Q2 study. Mass is exactly integrated and factorized once;
the step is the same 11.5 ns, below the consistent-mass limit of 21 ns.
- S0 envelope error at 200 mm (notch, geometric window): 3.3 / 2.3 / 8.3 / 17% at 150 / 200 / 250 / 300 kHz.
- Intact: up to 2.3%.
- **The error persists, so the conclusion stands:** the Phase 2 S0 envelope error is consistent with Q2 discretization,
  not A0 leakage.
- Consistent-mass Q2 at 4.0 mm also fails the exact-Lamb S0 arrival check at 250 and 300 kHz (−0.059 and −0.155 T).
  Lumped-mass Q2 passes it.

## Erratum (found in Step 2, `docs/q5-step2-free-edge.md`)

**The problem.** The intact strips were built without the notch breakpoints (235/265 mm). At h = 2.0 mm (Q5-2.0-f2, Q4-2.0-f2, Q5-2.0-f1), the intact mesh therefore differs from the notch mesh on 200–300 mm, so "notch − intact" was not a same-mesh difference. At 2.5 mm the element edges coincide.

**Its size.** Rerunning the intact strips on the notch mesh shows that the mismatch is ≤ 5.7e-5 of the defect-induced signal (≤ 1.3e-5 for Q5). **The Phase 3 verdicts are unaffected.**
