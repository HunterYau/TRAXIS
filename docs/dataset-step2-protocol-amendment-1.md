# Dataset step 2 — protocol amendment 1 (fixed before any run it governs)

User decisions of 2026-12-15, after the stopped-early report (`docs/dataset-step2-tables.md`, commit e25d103). Everything below is fixed before any table run and before any run of the check (b) investigation. Parts of `docs/dataset-step2-protocol.md` not changed here stay in force.

## 1. Tables: direct frequency-domain solves

**Reason.** The A1/SH1 cut-off near 488 kHz does not decay in any finite record. At cut-off the group velocity is zero, so that energy never reaches the damping layer. This is physics, not a fixable setting. The 1e-6 decay requirement can never be met, and a finite-record DFT carries truncation errors of 1e-3 and more (`decay_failure.json`).

**Method.** For each order n, frequency f and plate (healthy / defect), solve the steady state of the same CD scheme directly:

  A(ω) U = F,  A(ω) = K_n − (2 − 2 cos ωΔt)/Δt² · M + i sin(ωΔt)/Δt · diag(η) M.

This is the exact z-transform of the CD update at z = e^{iωΔt}. It keeps:
- the same matrices: K_n, lumped M, the axis constraints, and the clamp rule r_c(n, Δt);
- the same time-step correction: Δt = the shape's protocol Δt, 0.9 × the minimum stable step over n = 0, 1, healthy and defect;
- the same 0.54 m damping layer.

The load F is the 6 ring-source types with a unit spectrum. The excitation pulse, the 500 µs record and the decay requirement are removed. The split (fit annulus, CD-exact Bloch basis at the same Δt), T = B A⁺, and C1, C2, C4, C5, C7 and C8 are unchanged.

**Frequencies.** The bins of the 450 µs healthy wave-map record over the v3 band: f_k = k / 450 µs for k = 10 … 224, i.e. 22.22–497.78 kHz, 215 bins, every bin with W(f_k) > 0.
- C1 additionally solves at exactly 500 kHz, as in the protocol.
- C7 uses the bins in 20–480 kHz.

**C3 replaced (record length no longer exists) by C3′, FD ≡ CD time stepping.**
- Shape 40 × 2, orders {0, 1, 5, 15}, healthy and defect.
- A CD time-stepping run (500 µs, unit impulse in all 6 sources, fit-node records) is DFT'd with exponential weighting e^{−σt}, σ = ln(1e8)/500 µs. This is the z-transform on |z| = e^{σΔt}.
- It is compared with the direct solve at the complex frequency ω − iσ, at every bin.
- Limit: max |X_TD − X_FD| / max |X_FD| over fit nodes and sources ≤ **1e-6**.

**Parallel execution.**
- Worker processes, one sparse LU (SuperLU) each, BLAS threads = 1.
- The worker count W is set from a pilot (throughput and RAM: W × peak worker RSS ≤ available RAM − 1.5 GB).
- Reported: core count (i7-12700F: 12 physical cores, 8 performance + 4 efficiency, 20 threads), W, measured throughput, projected wall time.
- **If the 9 nominal shapes project to more than 8 h wall time:** stop and report options (GPU solves, frequency grid) before running them. The projection uses the measured throughput, and N from C1 at 40 × 2 (the largest N).

**C1 and C2 re-run with direct solves, same limits (1e-4 rule; 0.3%).**
- C2's refined mesh and the subset rule (refined projected > 2 h wall) are as in the protocol.

**Tolerance grid (±0.1 mm):** deferred. The report proposes a cheaper approach; nothing is run.

**Diligent (2d):** unchanged, except that its tables are also direct solves:
- at the 450 µs bins over 20–340 kHz (experiment curves) and 20–200 kHz (FE curves);
- plus a direct solve at the exact frequency of every judged point, so there is no interpolation.
- N is from the C1 rule at 340 / 200 kHz, S0 → S0.

## 2. Check (b): which model is less accurate

**3D slab mesh (stated):**
- Q5 GLL hexahedra, h = 1.5 mm in-plane, 2 Q5 layers through the 3.175 mm thickness (flat interface at z = 1.5 mm, the recess floor);
- conforming recess patch P 22.5 mm / n_in 5 / n_out 12, a_frac 0.55;
- absorbing frame 100 mm.

The qualified full-plate mesh (`docs/q5-fullplate-runs.md`, accepted 2026-12-11) is Q5 with h = 2.5 mm, recess patch 17.5 mm / 3 / 4, and the same 2 layers. **So the check (b) slab is not the qualified mesh: it is finer in-plane and identical through the thickness.**

**Signals.** Healthy (no recess) incoming wave at the check (b) receivers P1–P4 (u_x, u_y, u_z).
- Bursts 100–400 kHz, v3 rule (band on the full 250 µs record), window ≤ 200 µs.
- `mesh_pass_metrics.compare` (envelope, phase).
- Judged channels: energy ≥ 1% of the receiver's largest, in the reference signal of each comparison.

**(i) Refinement of each model.**

| model | base | refined variants |
|---|---|---|
| 3D, reduced healthy slab (full refined check (b) slab = 63 M DOFs, over local limits) | R0: h 1.5 mm, 2 layers | R1: h 0.75 mm (in-plane); R2: 4 layers, z edges 0 / 0.75 / 1.5 / 2.3375 / 3.175 mm (thickness) |
| round model, the check (b) configuration (recess-centred, layer at 60 mm, same 3D point forces) | A0: the check (b) mesh | A1: r ≤ 0.75 mm in the plate region; A2: z layers split; A3: both |

Reduced 3D slab:
- half model 135 × 60 mm;
- 25 mm `frame_eta` frame on x = 0, x = Lx and y = Ly;
- source = the same radial body-force disc (4 mm) at (35.0, 0) mm, at the same 0.5 mm offset inside its element as in check (b);
- receivers at the element corners nearest to the check (b) receiver offsets from the source: (+65, 0), (+40, +25), (+20, +20), (+40, 0) mm. These are nodes of R0, R1 and R2 alike, so the positions are identical.
- Common Δt = 0.9 × the minimum stable step of R0, R1 and R2; 250 µs; unit impulse.
- Each run is under the 10-minute and 6 GB VRAM limits; RAM guard as before.

**The round model uses the direct solves** at the check (b) Δt (4.7933 ns), at complex frequencies, with time records synthesised (below).
- Orders: contribution rule as in check (b), < 1e-4 of every judged channel for 3 consecutive orders, applied to the field being compared.

**Change on refinement**, per model: worst envelope (and phase) of base vs each refined variant.
- 3D: max over R1, R2.
- Round: max over A1, A2, A3.

**Decision (fixed).** The model with the larger worst-envelope change is the less accurate one. If the envelopes tie within 10%, phase decides.
- **If the 3D slab is the less accurate one: STOP and report.** Reasons: it shares the qualified mesh's element order and thickness discretisation, a refined check (b) slab does not fit locally, and the result bears on the main solver.
- **If the round model is the less accurate one:** re-run check (b) with the round model on A3 (refined), direct solves, synthesis, v3 processing, and the same 3D records. Same limits: envelope ≤ 0.3%, phase ≤ 0.002 periods, every judged scattered channel. A FAIL stops the work.

**(ii) Exact Lamb theory at the receivers (information alongside the decision).**
- Infinite plate (E 68.9 GPa, ν 0.33, ρ 2700, 3.175 mm), loaded by the same nodal forces as each model (the 3D source points ×2 for the symmetric half).
- Normal-mode expansion about the source centre: the exact Rayleigh–Lamb and SH modes at complex frequency ω − iσ.
  - Roots come from a high-order through-thickness eigenproblem, polished by Newton on the analytic Rayleigh–Lamb function.
  - Every root with Im k ≥ −2000 /m is kept (any other is attenuated by ≥ e^{−50} at the nearest receiver).
- The amplitude of each mode and order comes from the reciprocity theorem: a = Σ_p F_p · u_J(x_p) / I(H, J), where I is the reciprocity integral over a cylinder.
  - Self-checks, limit 1e-8: I is the same at two radii, and cross-mode integrals vanish.
- Continuous time, so no CD correction. The CD phase error at these Δt is < 1e-4 periods over the receiver distances.
- Compared, same processing:
  - the check (b) 3D healthy record vs exact;
  - A0 and A3 vs exact;
  - R0–R2 vs exact computed with their own source nodes.

**Time synthesis from frequency-domain solutions (round model and exact theory).**
- Exponential window: T_p = N_p Δt with N_p = next_fast_len(2 × record steps), σ = ln(1e6)/T_p.
- Samples at ω_m = 2πm/T_p − iσ, 0 ≤ f ≤ 800 kHz.
- Each burst's spectrum is the exact transform of its sampled waveform.
- y_j = e^{σ jΔt} · irfft(z·U·B)_j, giving the processed record on the same samples as the 3D record (slot j = u^{j+1}).
- The identical v3 processing follows.
- **Validation S1 (fixed, before use):** synthesised A0 vs the existing time-stepped round-model records (`b_axi_n{0,5,17}.npz`, healthy and defect, every channel with energy ≥ 1%, 6 bursts): envelope ≤ **1e-4**, phase ≤ **1e-5** periods. A FAIL stops the work.

## 3. Order of work and stops
1. Commit this amendment.
2. Tools and tests (direct solver, synthesis, exact theory); S1.
3. Check (b) investigation (i) and (ii), then the decision. Then the refined check (b) re-run, or a stop.
4. C3′, then the pilot and projection (stop if > 8 h), then C1 (40 mm shapes), C2, and the 9 nominal tables with C4, C5, C7 and C8.
5. Diligent 2d as in the protocol.
6. Report, E: backup with SHA256 manifest, local commit.

Stops happen on any failed fixed check (S1, check (b), C2, C3′, C4, C5) or at the end. No approval is needed between sub-steps. New files only; small runs (≤ 10 min each, RAM guard, ≤ 6 GB VRAM).
