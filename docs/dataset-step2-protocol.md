# Dataset method, step 2: 3D recess scattering tables — protocol

Written 2026-12-15 and committed before any step-2 run. Branch `research/dataset-scattering-tables`.

## Decisions carried in (the user's)

- **The 2D proof is accepted as working**, based on the v3-style diagnostic (Case A 0.024%; Case B with the wall correction ≤ 0.016%; `docs/dataset-2d-proof-v2.md`). The official v3 re-analysis was **skipped by the user's decision**; this is recorded in `docs/dataset-2d-proof-v3-decision.md`.
- **The v3 processing rule applies to all work from now on:**
  - band-filter the **full** record first with W(f) (0 below 20 kHz, cosine 20–30 kHz, 1 on 30–450 kHz, cosine to 0 at 500 kHz; `examples/dataset_2d_proof_v2.band`);
  - then cut;
  - every comparison window ends **≥ 50 µs before the record end**.
- **Run profile:** the `dataset` profile (`examples.q5_plate8_protocol.dataset_config()`, central-difference (CD) time stepping) for every 3D run. The new axisymmetric code uses CD with the same update as `traxis.plane_strain_sem` (lumped GLL mass, mass-proportional layer damping).
- **Rules:**
  - Small runs only: ≤ 10 min each, RAM guard (estimate ≤ available − 1.5 GB), ≤ 6 GB VRAM.
  - New files only. Local commits, no push.
  - Back up to `E:\TRAXIS Project Outputs\dataset-scattering-tables\step2\` with a SHA256 manifest.
  - No approval is needed between sub-steps. Stop early only if a fixed check fails; otherwise stop once at the end.

## 2b. Round-recess harmonic model (new, off-by-default code: `traxis/axisym_harmonic.py`)

**Formulation.**
- The 3D elastodynamic problem with an axisymmetric geometry is solved as an (r, z) cross-section for each circumferential order n.
- Cos family: u_r = U_r cos nθ, u_θ = U_θ sin nθ, u_z = U_z cos nθ (n ≥ 0; U_θ absent at n = 0).
- Torsional family at n = 0 only: u_θ = U_θ, needed for SH0 at n = 0. For n ≥ 1 the sin family gives identical tables by symmetry, so it is not run.

**Elements and material.**
- Same Q5 elements as the 2D solver: order-5 tensor GLL nodes, GLL quadrature, diagonal GLL-lumped mass.
- Elements touching the axis use order-5 Gauss–Lobatto–Jacobi(0,1) nodes in r (as AxiSEM). The axis then carries a nonzero lumped mass, and 1/r terms at the axis are taken as their r-derivative limits under the regularity conditions:
  - n = 0: U_r = 0 (torsional: U_θ = 0);
  - n = 1: U_z = 0 and U_θ = −U_r;
  - n ≥ 2: all zero.
- Aluminium: E 68.9 GPa, ν 0.33, ρ 2700 kg/m³ (Diligent comparison: his E 70.75 GPa, same ν and ρ).

**Mesh.**
- z element edges [0, depth, T] (2 elements, the interface at the recess floor), as the 2D proof and the 3D slab.
- r elements ≤ 1.5 mm, with the recess radius and all fit/source radii as element edges.
- The recess (bottom face): elements with r < R and z < depth are removed.

**Outer boundary.** The existing cubic mass-proportional damping layer, **0.54 m** long (η_max = 9·5400·4/0.54), from the end of the plate region to a free edge. Measured reflection ≤ 4.5e-4 from 20 to 500 kHz, near-real, S0 and A0 (`docs/dataset-2d-proof-v2.md`).

**Time stepping.**
- CD with one dt per study (the 3D dt for the cross-check), ≤ 0.9 × the stable dt of every order used.
- For orders where the n²/r² terms near the axis would force a smaller dt, the DOFs at r < r_c(n) are clamped. r_c(n) is the smallest radius that keeps the stable dt ≥ the study dt.
- A clamp check (below) bounds its effect.

**Precision.** FP64 vectors; the GPU CSR kernel may store matrix values in FP32 (operator rounding 6e-8 relative, identical in healthy and defect runs outside the recess). It is used only if the FP32/FP64 table difference on one shape is ≤ 1e-6 relative (check C6).

### Check (a), fixed limits: healthy plate dispersion

- **Orders and modes:** n = 0, 1, 5, 20; modes S0, A0 and SH0.
- **Sources (plate region extended for this check):**
  - S0: in-plane gradient force ∇_h(φ(r) cos nθ), top + bottom equal;
  - A0: vertical force, top + bottom equal;
  - SH0: in-plane curl force ẑ × ∇_h(φ(r) sin nθ), top + bottom equal (n = 0: torsional family);
  - all on a ring at r_s = 0.36 m (k r_s > n at 50 kHz for n = 20 in S0).
- **Channels:** S0 = (U_r top + U_r bottom)/2; A0 = (U_z top + U_z bottom)/2; SH0 = (U_θ top + U_θ bottom)/2. Recorded at r₁ = 0.40 m and r₂ = 0.55 m.
- **Reference:** outside the source ring each mode is exactly ∝ Z(k r), with Z = H_n'(kr) (S0, SH0) or H_n(kr) (A0).
  - The r₁ signal is propagated to r₂ by the exact ratio Z(k r₂)/Z(k r₁) per frequency.
  - k(f) for S0/A0 from the exact Rayleigh–Lamb solver `traxis.dispersion` (it reproduces `analytical-reference.csv`, which is checked at its 50–300 kHz rows); SH0: k = ω/c_T, c_T = √(μ/ρ).
- **Bursts:** 5-cycle Hann at 50, 100, 150, 200, 250 and 300 kHz; v3 band filter on the full record.
- **Limits (Phase 3 / speedup-tests-2):**
  - **E1 envelope-arrival error < 0.05 T** (the group velocity);
  - **phase delay at the burst centre < 0.05 T** (the phase velocity);
  - for every order, mode and frequency.
  - Group- and phase-velocity errors in % are also reported, next to Phase 3's 2D values (c_g within 0.1% S0, 0.7% A0) for information.
- **Purity:** the other-mode leakage in each channel is reported.

### Check (b), fixed limits: cross-check against the 3D Cartesian solver

**3D model** (`dataset_config()`, `traxis.q5_force_source`, half model y ≥ 0 with symmetry):
- Plate: 3.175 mm, h = 1.5 mm.
- Recess: one round bottom recess, 30 mm diameter × 1.5 mm, as the conforming `layout_slab` recess patch (every patch cell ≤ h).
- Absorbing frame: the `layout_slab` cubic mass-proportional profile, 100 mm wide (≈ 2 S0 wavelengths at 100 kHz).
- Source (the incoming wave): the existing radial body-force disc (radius 4 mm, near-pure S0), centred 40 mm from the recess centre on y = 0.

**Harmonic model.** The 3D source's *nodal* forces are projected exactly onto each order (point forces at the 3D node positions, ×2 for the symmetric half), so both models carry the identical load. Same dt; same impulse signal.

**Receivers** (top surface, 3D node positions; recess centre at the origin):
- P1 (+25, 0) mm;
- P2 (0, +25) mm;
- P3 (−20, +20) mm;
- P4 (0, 0), above the recess centre;
- components u_x, u_y and u_z.
- A channel is judged if its band-filtered scattered energy is ≥ 1% of the largest channel at that receiver; otherwise it is reported only (e.g. u_y on y = 0 is identically zero).

**Signal compared:** defect − healthy (the scattered field), 3D vs the harmonic sum over orders. The total defect field is also reported.

**Bursts:** 5-cycle Hann at 100, 150, 200, 250, 300 and 400 kHz, v3 rule.
- Record: 250 µs. The window ends at 200 µs.
- 50 kHz is excluded because the 100 mm frame is under one S0 wavelength there.

**Orders:** n = 0 … N_x. N_x is the first order at which the contribution of orders > N_x to every judged channel is < 1e-4 of that channel (verified with 3 extra orders).

**Limits:**
- **Envelope ≤ 0.3% and phase ≤ 0.002 periods** (`traxis.mesh_pass_metrics.compare`, arrival=False, over the window), worst over receivers, judged components and bursts.
- The healthy (incident) field agreement is reported as information; it also shows any frame contamination.

## 2c. Scattering tables

**Definition.**
- For order n and frequency f, T_n(f) maps the amplitudes of the incoming regular waves (S0, A0, SH0; Bessel-J type, regular at the axis) to the outgoing scattered waves (S0, A0, SH0; Hankel-H⁽¹⁾ type).
- Rows and columns at n = 0: Lamb (S0, A0) and torsional (SH0) are decoupled.
- **Power normalisation:** each mode shape is normalised to unit plane-wave power flux, so entries of different modes are comparable and S = I + 2T is unitary for a lossless recess.
- Above the A1 and SH1 cut-offs (≈ 485–488 kHz) these modes are added as extra rows and columns. The S0/A0/SH0 block is the table.

**Frequencies:** 20–500 kHz in 1 kHz steps (the v3 band edges).

**How each order is computed** (healthy and defect run on the same mesh, CD, the `dataset` stepping):
- **Sources:** 6 independent source types on a ring at r_s: F_r, F_θ and F_z, each top + bottom and top − bottom, one batched run.
- **Excitation:** the third derivative of a Gaussian (τ = 0.6 µs). It has no DC response, so there is no rigid drift, and it covers 20–500 kHz in FP64.
- **Record:** 500 µs, band-filtered (v3) and DFT'd. The response must have decayed: |u(T)| ≤ 1e-6 of its peak in every recorded channel.
- **Field split:** at real frequency, by least squares on a fit annulus R + 15 mm ≤ r ≤ R + 30 mm (8 radii × all z nodes × 3 components).
  - The basis is the exact discrete Bloch waves of the CD-discretised healthy plate (Cartesian cell, same h, z edges and dt), mapped to cylindrical form with Hankel / Bessel functions of order n.
  - Regular (J) waves are fitted to the healthy field; outgoing (H⁽¹⁾) and incoming (H⁽²⁾) waves to the scattered (defect − healthy) field.
  - The incoming part of the scattered field is the layer's return. It is reported, not used.
- **The table:** T_n = B A⁺ over the 6 source types.
- **Source ring:** r_s = R + 60 mm; the plate region ends 20 mm outside it, where the 0.54 m layer starts.

**Fixed checks (C):**

| Check | What | Limit |
|---|---|---|
| C1 | **Order count N**, 40 mm × 2 mm recess (the largest; and 40 × 0.75 / 1.5 for the 40 mm table), at 500 kHz. N is the order beyond which every entry of every T_n (n > N, up to N + 3) is < 1e-4 of the largest entry over all n at 500 kHz. Each other shape uses the same rule at 500 kHz. | rule (report N) |
| C2 | **Mesh convergence**, shapes 20 × 0.75 and 40 × 2: coarse (r ≤ 1.5 mm, z [0, d, T]) vs refined (r ≤ 0.75 mm in the plate region, every z layer split in 2, including the thin floor), with orders 0 … N. Over all n ≤ N and f = 20–500 kHz where max\|T_n(f)\| ≥ 1e-4 of the global maximum: max_ij \|T^c − T^r\| / max_ij \|T^r\|. If the refined runs project to > 2 h, the fixed order subset {0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 32, N} is used, decided from the measured per-run time before any refined run. | **≤ 0.3%** |
| C3 | Record length: 40 × 2, orders {0, 1, 5, 15}, 500 µs vs 1000 µs, same measure as C2 | ≤ 1e-4 |
| C4 | Fit annulus: the same runs split on R + 15…30 mm vs R + 25…40 mm, same measure | ≤ 1e-3 |
| C5 | Axis clamp: 40 × 2, the two highest orders that use a clamp, r_c vs r_c/2 (smaller dt), same measure | ≤ 1e-3 |
| C6 | FP32 matrix storage vs FP64, 20 × 0.75, orders {0, 1, 5}, same measure (only if FP32 storage is used) | ≤ 1e-6 |
| C7 | Energy conservation: ‖SᴴS − I‖₂, S = I + 2T over propagating modes, 20–480 kHz, every table | report; > 1e-2 flags the table |
| C8 | Reciprocity: \|T_ij − T_ji\| / max\|T\| with the reciprocity-consistent normalisation, every table | report |

**Shapes.**
- **Nominal:** the 9 shapes of 20/30/40 mm diameter × 0.75/1.5/2 mm depth, in the 3.175 mm plate. N per shape by the C1 rule.
- **Tolerance grid** (diameter ± 0.1 mm × depth ± 0.1 mm, 3 × 3 per shape): run only if the nominal set's measured time projects the grid to ≤ 6 h of runs. Otherwise not run, and the projection is reported.
- Total time and storage are reported.

## 2d. Diligent check with the tables

**Geometry and material** (Stage 1 protocol 5d3a0db, unchanged; Diligent 2003 ch. 5, E 70.75 GPa, ν 0.33, ρ 2700):
- **Experiment:** 3 mm plate, flat-bottom holes D = 30, 40, 50 mm, 50% deep; emitter d_e = 140/130/125 mm before the hole's leading edge and receiver d_r = 250/300/300 mm further away on the same side (D30/D40/D50).
- **His FE:** 5 mm plate, D = 30, 36, 50, 57, 60, 66, 72 mm, 50% deep (2.5 mm); source 1020 mm from the leading edge, receiver 425 mm before the leading edge, between source and hole.
- **Depth sensitivity:** 45% and 55% for all three experiment holes.
- Tables are built per hole as in 2c, with N from the C1 rule at the highest frequency used: 340 kHz for the experiment and 200 kHz for the FE, S0→S0.

**Computation (table code, no time gating; exact frequency-domain separation).**
- Incident: a point S0 source, Φ_inc = H₀(k|x − x_s|) (outside a disc of any radius the radial EMAT/ring source radiates this field; Stage 1 §1). It is expanded at the hole by Graf's theorem into regular waves of every order.
- Scattered S0 = Σ_n T_n^{S0←S0} × (incident coefficient) × H_n, evaluated as the in-plane S0 displacement on the axis at the receiver.
- **R_raw(f)** = \|scattered S0\| / \|incident S0\| at the receiver.
- **Experiment normalisation (unchanged):** R_norm = R_raw × √(595/1020) / √(d_r/d_e), factors 0.4930 / 0.5028 / 0.5716 for D50 / D40 / D30.
- **FE geometry:** R(f) = \|scattered\| / \|incident\| at the receiver directly (his FE measured both in the same record).
- **D/λ:** λ = S0 phase velocity / f (Diligent's material, the plate's thickness).

**Limits.**
- **Against his experiment (Fig. 5.11 open circles; 15%, digitising rule unchanged):**
  - |R_sim − R_exp| / R_exp ≤ 15% → PASS;
  - R_exp < 0.023 → inconclusive (digitising);
  - the 18 points are judged at our curve with the same D/λ: PASS if within 15% of any covering hole curve (primary, as Stage 1), with a strict count (every covering curve) also reported;
  - curves over 120–340 kHz.
- **Against his FE (the LARGER of 5% or his FE's own scatter):**
  - His scatter, estimated from the digitised Fig. 5.11 *before* any table run (`docs/research-results/dataset-step2/diligent_fe_scatter.json`): at each FE point's D/λ, every FE series covering that D/λ is interpolated linearly between its markers, and scatter = (max − min) / (2 × mean) across those series (the ± half-range). It is 0 where only one series covers the point.
  - Distribution over the 74 points covered by ≥ 2 series: median 0.22, quartiles 0.11 / 0.29, maximum 0.62.
  - Tolerance per point: tol = max(0.05, scatter).
  - PASS if |R_sim − R_FE| / R_FE ≤ tol.
  - Digitising rule, the same form as Stage 1 (digitising error 0.0017 must not exceed half the tolerance): inconclusive if R_FE < 0.0034 / tol (= 0.068 at tol 5%).
  - Judged only where the point's frequency is in 20–500 kHz; otherwise "not judged (band)".
  - The deviation against a strict 5% is reported for every point.
- **Hole-depth sensitivity:** curves and verdict counts at 45 / 50 / 55% for the experiment comparison.
- **Plots:** Fig. 5.11-style overlays (experiment and FE) and the depth sensitivity.

## Report

- Protocol, check tables (a, b, C1–C8), N per shape, convergence, all 9 tables (and the tolerance grid if run).
- Diligent comparison with plots, run times, storage, and anything that did not work.
- Results: `docs/research-results/dataset-step2/`. Report: `docs/dataset-step2-tables.md`.
