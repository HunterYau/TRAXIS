# Validation step (a): PZT coupling and PZT refinement

Small tests only (local RTX 3060 Ti). Code: `traxis/pzt_slab.py` (new), `tests/test_pzt_slab.py`,
`examples/q5_pzt_refinement.py`, `examples/q5_pzt_static_check.py`. Results: `docs/research-results/q5-pzt-refinement/`.

## How the PZT body is tied to the Q5 plate

The tie is **interpolation**: a one-sided collocation (master/slave) constraint, **not conforming and not a mortar**.
- Every body node on the bonded face is eliminated: u_body(x) = Σ_j N_j(x) u_host,j. The N_j are the plate's Q5 GLL
  basis functions of the host cell containing x, restricted to that cell's top-face nodes (exact, because the normal
  basis is Kronecker at a GLL face).
- Body stiffness, mass and electrode coupling are projected: TᵀKT, TᵀMT, Tᵀg.
- Consequences:
  - The method is symmetric and energy-consistent: a Galerkin restriction of the body space.
  - It reproduces rigid motions and every host field that is linear on the face.
  - Between body face nodes, a P1 face is linear while the plate trace is Q5. That mismatch is the tie's only
    approximation, and it vanishes as the body's face is refined.
- `attach_disk` (P1 tetrahedra) and the new `attach_spectral_disk` (Qp GLL hexahedra, circle-exact boundary,
  consistent mass) use the same map and the same `BodyAttachment`, so `couple_gpu_bodies` runs both unchanged.

**Coupling tests** (5/5 pass on a 20 × 20 mm Q5 coupon, PZT centre deliberately off-node):
- Affine host fields are reproduced at the body face to < 1e-12.
- Rigid translations and rotations give zero body force and zero charge (< 1e-10 relative).
- Projected operators are symmetric. Body mass is PSD; the coupled patch mass is positive definite.
- Undamped global CD (P1 actuator plus Q3 receiver) conserves the discrete energy to < 1e-9 over 1,500 steps after the
  pulse.

## Refinement study (3-D slab, global CD, common dt)

**Setup**
- Slab: 170 × 170 × 3.175 mm Q5 (h = 2.5 mm, 2 elements through the thickness), 3.84 M DOFs, with a 50 mm absorbing frame.
- PZTs: actuator (1 V impulse) and open-circuit receiver 20 mm apart, both NCE51, 3.5 mm radius, 0.2 mm thick.
- Launched S0 = (u_r top + u_r bottom)/2 and A0 = (u_z top + u_z bottom)/2, averaged over a 12 mm ring.
- Each run: 26,400 steps at 3.41 ns (0.95 × the binding Q5 limit), 2–2.5 min, ≤ 1.1 GB VRAM, ≤ 1.9 GB RAM.
- Burst responses are 5-cycle Hann, obtained by exact convolution.

Errors relative to the Q5 body (burst envelope error, Phase 2 metric; |transfer| at the centre frequency in brackets):

| kHz | S0 launched: P1 coarse / fine | A0 launched: P1 coarse / fine | receiver V: P1 coarse / fine |
|---|---|---|---|
| 50 | 4.4 / 6.8% | 1.3 / 5.1% | 6.7 / 14.6% |
| 100 | 4.2 / 6.5% | 0.3 / 4.1% | 5.3 / 13.1% |
| 150 | 3.9 / 5.8% | 1.1 / 2.7% | 3.6 / 10.9% |
| 200 | 3.7 / 5.0% | 3.0 / 0.8% | 3.6 / 8.3% |
| 250 | 3.8 / 3.7% | 5.8 / 1.9% | 14.5 / 11.1% (phase 14° / 9°) |
| 270 / 285 | 4.1 / 3.1%; 4.5 / 2.7% | 7.3 / 3.1%; 8.8 / 4.0% | 25 / 17%; 32 / 21% (\|H\| +121 / +75%) |
| 300 | 5.1 / 2.3% | 10.6 / 5.0% | 35 / 18% |

- Coarse = 24 sectors / 2 rings / 2 layers (the `attach_disk` default); fine = 48 / 4 / 4.
- Phase errors are ≤ 1.3° except in the receiver voltage near the notch (≤ 4.5% of a period).
- The receiver voltage has a deep notch at about 283 kHz with the Q5 body (the ~285 kHz radial resonance). The P1 bodies
  make it shallower and shift it lower, hence the large relative errors there.
- Checks:
  - band-limited tail energy ≤ 1.3e-4;
  - ring axisymmetry spread ≤ 2.1%, the same for all models;
  - the frame is a 2-D proxy with the same width and profile: A0 reflection ≤ 1.3% (≤ 0.05% above 50 kHz), but **S0
    reflects 33–63% at 50 kHz, 9–17% at 100 kHz, 2–3% at 150 kHz** and ≤ 0.5% from 200 kHz.
  - All models share the identical host and frame, so the S0 frame reflection affects every model's response the same
    way. The comparison isolates the PZT body, but low-frequency S0 runs in a reverberant slab.

**Which reference is right?** A quasi-static check on a coupon settles it: open-circuit voltage under host equibiaxial
strain, and blocked in-plane force moment for a 1 V drive.

| body | receive V | drive moment | bending drive |
|---|---|---|---|
| P1 24/2/2 | +10.7% | +4.8% | −19% |
| P1 48/4/4 | +7.8% | +4.2% | −6% |
| P1 48/6/6 | +6.0% | +3.2% | −3% |
| Q3 side 2 | +1.5% | +0.9% | +1% |
| Q5 side 2 | 3e-5 | 2e-5 | 2e-5 |

All values are relative to the Q5 side-1 slab reference. Capacitance agrees to 1e-8 between Q5 bodies.

- **Q5 has converged; P1 converges slowly, from the stiff side.**
- P1-coarse's smaller dynamic voltage error at 50–150 kHz comes from cancellation between its in-plane over-drive and
  bending under-drive.
- For P1-fine, receive × drive (+12%) matches the dynamic +12–15%.

## Conclusions

1. The tie is sound. It is exact for affine fields, force- and charge-free under rigid motion, and energy-conserving.
2. **Linear-tet PZT bodies cannot meet the 2% criteria.** Even 48/6/6 is 6% off quasi-statically, and the error rises
   near the radial resonance. The full-plate runs need the Q5 PZT body; its coupled limit at h = 2.5 mm is 3.59 ns, vs
   8.63 ns (P1-coarse) and 4.94 ns (P1-fine). The plan's costs are updated accordingly.
3. For the full-plate convergence pair, refine the PZT as Q5 side 1 → Q5 side 2. These agree to 3e-5 statically, so
   the pair then tests PZT error too.
