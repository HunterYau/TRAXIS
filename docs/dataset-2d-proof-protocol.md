# Dataset method, step 1: 2D proof — protocol (fixed before any run, 2026-12-14)

**Solver:**
- 2D plane-strain spectral elements: `traxis.plane_strain_sem` / `traxis.strip_ends`; order 5, GLL-lumped mass, central difference.
- Aluminium (module constants): E 68.9 GPa, ν 0.33, ρ 2700.
- The 3D `dataset` profile (`examples/q5_plate8_protocol.dataset_config()`: a+b+c+d+i+g with CD) is for 3D runs. Its items are 3D-engine features with no 2D counterpart. The 2D proof uses the 2D solver with CD, as specified.

## Geometry (all positions are multiples of h)

**Plate and mesh:**
- Plate thickness T = 3.175 mm.
- z element edges 0, 1.5, 3.175 mm.
- h = 1.5 mm in x, uniform everywhere, so the healthy mesh is exactly periodic. h ≤ λ_A0(300 kHz)/3.04 holds.

**Recess:**
- Bottom face, 30 mm wide (20 elements), 1.5 mm deep (z < 1.5 mm removed).
- Centred at x_d.

**Source and receiver:**
- Source: unit normal force F_z on the top-surface node at x_s.
- Receiver: top-surface displacement at x_r, u_z (primary) and u_x.

**Positions:**
- Plate [0, 0.45 m].
- Order "between": x_s 0.090, x_d 0.225, x_r 0.360 m.
- Order "beside": x_s 0.090, x_r 0.180, x_d 0.330 m.

**End conditions:**
- (A) Absorbing layers 0.36 m at both ends, the module's default cubic mass-proportional profile.
- (B) Free (traction-free) ends at x = 0 and 0.45 m.

**Record and time step:**
- Record 500 µs for the main models; 1500 µs for the table and wall models.
- dt = 0.9 × the minimum stable dt of the healthy and recess strips, identical for every run.

## Direct reference

The direct reference is the defect run minus the healthy run, from x_s, at the receiver.

## Method (per frequency, complex frequency ω − iσ)

**Frequency domain:**
- Every record is windowed by e^(−σt), σ = 5/(500 µs), and transformed with an 8× zero-padded DFT.
- The assembled signal is transformed back and multiplied by e^(σt).
- Frequencies above 800 kHz are zeroed; this is below the S1 cut-off, so at most 3 table modes per direction.

**Waves.** Exact discrete Bloch waves of the periodic healthy mesh (wave finite elements):
- One element column is condensed onto its left and right sections at ω̃² = (2 − z − 1/z)/dt², with z = e^(iω dt). This is the exact frequency response of the CD scheme.
- The quadratic eigenproblem λ² D_LR q + λ(D_LL + D_RR) q + D_RL q = 0 gives 2N waves (N = 22 section DOFs).
- Right-going waves have |λ| < 1 (exact with σ > 0).

**Split at a section:**
- The displacements on two adjacent sections (x, x + h) are decomposed exactly into all 2N waves.
- **Table modes** are the waves with |ln|λ|| < 0.1 per element: S0, A0, and A1 near or above its cut-off (about 488 kHz). Their eigenpairs are refined by Newton iteration.
- All other waves are dropped from the table; the split separates them exactly at the section. The slowest of them is the evanescent bending near-field (0.24–0.57 per element below 450 kHz).
- From any source or receiver here (≥ 60 elements from the sections, ≥ 80 from the recess), the dropped waves reach the recess, or the receiver from the recess, attenuated by ≤ e^(−6).
- Table sources sit 40 elements from the sections.
- Amplitudes are referenced to the recess centre x_d by the exact discrete propagation factor λ^n.

**Sections:** x_a = x_d − 45 mm and x_b = x_d + 45 mm, each with its neighbour at +h.

**Scattering table S.**
- Model: recess-only strip with absorbing ends.
- Excitation: 3 source types from each side, at 60 mm from the section, each run healthy and with the recess:
  - S-type: F_x top + bottom;
  - A-type: F_z top + bottom;
  - shear-type: F_x top − bottom.
- Incoming waves come from the healthy runs; outgoing scattered waves from (recess − healthy).
- S = B·A⁺ by least squares over the 6 runs, per frequency; dimension mode × direction.

**Source map:** the healthy run from x_s gives the incoming wave vector a at x_d: right-going waves at x_a, left-going waves at x_b.

**Receiver map (reciprocity):**
- Healthy runs with a unit force at x_r, along u_z and along u_x, give the wave amplitudes β at x_d.
- β is the mean of the x_a and x_b decompositions; their difference is reported.

**Assembly:**
- u_sc(x_r) = Σ_i W_i (β_R,i b_L,i + β_L,i b_R,i), with b = S a.
- W_i = W(φ_L,i, φ_R,i) and W(φ_j, φ_k) = φ_jᵀ D_LR φ_k λ_k − φ_kᵀ D_LR φ_j λ_j. This is the discrete reciprocity (Wronskian) pairing of a mode with its counter-propagating partner.
- The formula follows from Hᵀ = H: e_rᵀ u_sc = vᵀ g, where v is the receiver map and g is the equivalent recess source. The healthy-waveguide Green identity over [x_a, x_b] gives φ_kᵀ g in terms of b.

**Wall correction (Case B):**
- Wall reflection matrices R_L and R_R are computed once, on free-end strips with 3 source types each, referenced at the wall.
- Round trips Γ_L and Γ_R are formed by exact propagation to x_d. Γ_L maps left-going waves to right-going ones; Γ_R maps right-going to left-going.
- Wave field of the scattered response at x_d: I_L = Γ_L(b_L + I_R), I_R = Γ_R(b_R + I_L).
- Multiple hits: b = (I − S·M)⁻¹ S a, where M maps b to the wall-returned incoming waves.
- The first-hit result is b = S a.

## Fixed limits

Bursts are 5-cycle Hann at 50, 100, 150, 200, 250 and 300 kHz. They are compared over the whole record with `traxis.mesh_pass_metrics.compare` (arrival=False).

| Case | Criterion |
|---|---|
| **A (absorbing ends)** | assembled vs direct defect − healthy: worst **envelope ≤ 0.5%**, worst **phase ≤ 0.005 periods**, over both orders, both receiver components and all 6 frequencies |
| **B (free ends)** | report the second-hit error (first-hit assembled vs direct) per frequency, with **no pass/fail**; then the error with the wall correction, and how much the correction reduces it |

## Run rules

- Small runs only.
- RAM guard: estimated peak ≤ available − 1.5 GB.
- Each run is under 2 min; a debug console is not needed.
- New files only. Back up to `E:\TRAXIS Project Outputs\dataset-scattering-tables\` with a SHA256 manifest. Commit locally; no push.

## Amendment (after the first analysis, same day; limits unchanged)

The first time-domain analysis failed Case A (worst envelope 15%), while the frequency-domain check of the same formulas (direct sparse solves) agreed to ≤ 4e-5. Two corrections to *how the records are used* were made. Neither changes a limit, a frequency, a geometry or the direct reference.

1. **Receiver-map waves are taken at the section where they are paired.**
   - Right-going waves are taken at x_a, where they pair with the reflected b_L. Left-going waves are taken at x_b, where they pair with b_R.
   - This replaces "mean of the x_a and x_b decompositions". Using a wave measured at one section as if at the other propagates measured data *backward* in time. That is exact per frequency only for untruncated records.
2. **The source and receiver maps are recorded for 1500 µs** (new runs `*-src-HL`, `*-rcv-zL`, `*-rcv-xL`); the evaluation window stays the 500 µs record.
   - A record that ends while the field is still large leaves an artifact of about u(T)·e^(−σ(T−t)) after the inverse transform. The field at 500 µs is still 57–92% of its peak, from the S0 step and rigid translation of an impulse on a free strip.
   - The Bloch split amplifies the artifact where forward and backward S0 become nearly parallel (near DC).
   - With 1500 µs maps the artifact inside the 500 µs window is ≤ e^(−10).

The first analysis is kept in the report as "what did not work".

## Diagnostics added after the verdict (do not enter it)

- 1500 µs defect runs (`*-src-DL`). They give a direct reference without a truncation step, so the time-domain error can be attributed to frequency bands (`diagnose`).
- Frequency-domain diagnostics (`fd-low`):
  - absorbing-layer reflection;
  - the table checked on runs it was not built from;
  - the far-side Wronskian split.
- `fdcheck` extended to 2, 10 and 30 kHz.
- Finding: the protocol's statement that dropped waves arrive attenuated by ≤ e^(−6) does not hold below about 20 kHz. The evanescent near-field decays only 0.08–0.17 per element there, and the 0.36 m layers reflect S0 by 0.4–25 %. See the report, `docs/dataset-2d-proof.md`.
