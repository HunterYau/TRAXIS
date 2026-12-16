# Dataset step 2: protocol amendment 5 (fixed before the queue runs)

These are the user's decisions of 2026-12-16, made after the amendment 4 session (`docs/dataset-step2-amendment4-session.md`, commit bf6b5d6). The protocol and amendments 1–4 stay in force except where changed here.

## 1. Table bins at 900 µs spacing

**Bins (all table work):** f_k = k / 900 µs, **k = 19 … 422** (21.11–468.89 kHz, Δf = 1.111 kHz, 404 bins, W4 > 0 at every bin).
- **Reason:** the dataset assembly multiplies the spectra of 450 µs records. A linear (non-wrapping) product needs a period ≥ 450 + 450 µs.
- **Nominal tables, C1, C4, C5, C7, C8:** these bins. The order rule stays at 468.89 kHz (k = 422; the same frequency as amendment 4).
- **C2:** all 404 bins. The > 2 h order-subset rule is unchanged.
- **Tolerance grid:** all 404 bins. Amendment 4's every-4th-bin subset is withdrawn, because the user specified Δf ≈ 1.11 kHz for the grid. Shapes and the report are unchanged.
- **Diligent:** bins k / 900 µs over 20–340 kHz (experiment) and 20–200 kHz (FE), plus the exact judged frequencies (amendment 1). The rule frequencies 340 and 200 kHz are bins of this grid (k = 306, 180).
- **Unchanged:** check (b), which already uses a 900 µs real-frequency grid (amendment 4, V1).

**C9 (changed): 900 µs vs 1800 µs.**
- Shapes 20 × 1.5 and 40 × 2, orders {0, 1, 2, 5}, 6 ring sources, scattered fit-node fields.
- y₉₀₀ is built from the table bins. y₁₈₀₀ adds the odd bins k″ = 37, 39, …, 845 of the 1800 µs grid (405 bins, 20.56–469.44 kHz).
- Window [0, 850 µs], ending 50 µs before the shorter period's end.
- Measure as in amendment 4. **Limit 1e-4.** A FAIL halts the queue.

**Fit-node fields (changed from amendment 4).** They are stored only where C9 needs them: the C9 orders of 20 × 1.5 and 40 × 2 and their odd-bin runs. At 404 bins they take about 21 MB per order. Storing them for every order (about 1,100 orders) would need about 21 GB on C:, which leaves less than 10 GB free. Every other order cache keeps the tables and split diagnostics (about 0.4 MB per order).

## 2. Wandowski: truncated healthy plate, current solver (last queue task)

**Experiment.** Wandowski et al. (2025), `Alu_1_2FBG_2PZT.mat` (SHA256 128bf3c8…d158e6). It is copied read-only into `outputs/experimental-validation-20261116/sources/` after a hash check.
- Plate 1: 1000 × 1000 × 1 mm aluminium; E 71 GPa, ν 0.33, ρ 2700 (paper nominal).
- NCE51 actuator disc of 10 mm diameter at the centre.
- PZT receivers (top and bottom) at +250 mm; FBGs (top and bottom, 10 mm gauge along x) at −250 mm.
- 5-cycle Hann bursts; the recorded generator waveform (`nifgen_avg_waveform_ch1`) is the drive.
- Scope columns: FBG top 0, FBG bottom 1, PZT top 2, PZT bottom 3 (as in the earlier comparisons).
- **Frequencies judged:** 50, 100, 150, 200 and 250 kHz, the five of the earlier comparisons.

**Solver.** The `dataset` profile (`examples.q5_plate8_protocol.dataset_config()`, CD, FP32 plate kernel) through `traxis.q5_force_source.PlateForceSolver`. It is a bare plate with a prescribed nodal force and a unit impulse at step 0. The time step is Δt = 0.9 × the host stable step.

**Model.** A half model (symmetry plane y = 0 through the actuator and all sensors), Q5, with 2 equal layers through the thickness.

| Run | Frequencies | h | Domain (x × y) | Frame | Record |
|---|---|---|---|---|---|
| LF | 50, 100 kHz | 3.0 mm | 720 × 210 mm | 60 mm | 390 µs |
| HF | 150, 200, 250 kHz | 1.875 mm | 643.125 × 112.5 mm | 40 mm | 220 µs |

- Both runs meet the mesh standard (h ≤ λ_A0(f_max)/3.04; Stage-0 plan).
- The mass-proportional frame (`layout_slab.frame_eta`) lies on x = 0, x = Lx and y = Ly.
- The actuator sits at the x-centre.
- **Width (changed from the Stage-0 plan's 60 mm half-width).** The plate half-width is ≥ 1.5 × the first-Fresnel-zone half-width ½√(λ_S0 · 250 mm) of S0 at the lowest frequency of the run: 82 mm at 50 kHz and 47 mm at 150 kHz, giving 150 mm (LF) and 72.5 mm (HF). Otherwise the absorbing side frame would cut into the region that forms the first arrival.
- **Records:** the latest window end plus ≥ 50 µs (v3 rule).

**Actuator.** Ideal radial rim traction (1 N/m) on the top surface at r = 5 mm, as in the earlier FBG comparison (Giurgiutiu-type ideal bond).
- It is integrated over the half circle 0 ≤ θ ≤ π, split at element edges, with 24 Gauss points per segment.
- The forces enter through the element shape functions. Entries on fixed DOFs (u_y on y = 0) are dropped.
- PZT body, glue, electrical transfer and the instrument chain are not modelled.

**Sensors.** These are exact linear functionals of the displacement, recorded each step on the GPU (`examples/dataset_step2_wandowski.py`; the solver itself is unchanged):
- **PZT** (top, bottom): the area-integrated in-plane strain over the 10 mm disc, ∫(ε_xx + ε_yy) dA = ∮ u·n ds, over the half rim (symmetry), with the same quadrature as the actuator. It is proportional to the open-circuit charge of a thin one-way sensor.
- **FBG** (top, bottom): the mean axial strain over the gauge, [u_x(x + 5 mm) − u_x(x − 5 mm)] / 10 mm, at y = 0.

**Processing (v3 rule, dataset band W4).**
1. Model sensor records (slot k = u^(k+1)): W4 on the full record, then linear interpolation onto the 5 MHz grid of the measurement, then convolution with the recorded drive.
2. Measured signals: W4 on the full 2.4 ms record.
3. Mode channels, as in the earlier comparisons: S0 = (top + bottom)/2, A0 = (top − bottom)/2, for both the PZT and the FBG pair.

**Windows.** Fixed from theory, with c_g from `traxis.dispersion.mode_velocity` (1 mm, E 71 GPa):
- T_b = 5/f and t_c = 250 mm / c_g + T_b/2; the interval is [t_c − T_b, t_c + T_b].
- S0 intervals end no later than 750 mm / c_g(S0), the start of the measured plate's first S0 edge reflection. The truncated model has no plate edges. A0 is unaffected: its first edge reflection arrives after 560 µs.

**Arrival (judged, limit 3%).** Packet-based, with the detector of `traxis.packet_arrival`:
- Both signals: the E1 band limit (0.6–1.4 f) and the analytic envelope; interior packets via `modal_adaptive.packets`.
- The measured arrival is the earliest significant (≥ 0.10) interior packet in the interval.
- Its partner is the nearest simulated interior packet (≥ 0.05), which must be mutual-nearest and lie within ±0.15 × the measured flight time.
- Flight time = packet peak − T_b/2 (the paper's and the earlier comparisons' definition).
- Error = (t_sim − t_meas) / measured flight time.
- **PASS if |error| ≤ 3%**, FAIL otherwise. UNRESOLVED if there is no interior measured packet or no partner.

Notes on the rule:
- The ±0.15 flight-time match tolerance replaces the half-period tolerance of the coarse-vs-fine rule. Half a period would make any experimental difference above about 1–2% "unmatched" at ≥ 100 kHz, instead of reporting it.
- **Tallest-peak** (reported alongside): the envelope maximum in [250 mm/c_g, 250 mm/c_g + T_b], the earlier comparisons' window, for both signals.
- 20 judged rows: {PZT, FBG} × {S0, A0} × 5 frequencies.

**Waveform phase and shape (information only).** Per row, over the interval, on the W4 signals with a Tukey (0.2) taper:
- the phase difference at f, in periods: the cross-spectrum phase, wrapped to (−0.5, 0.5];
- the zero-lag normalised correlation;
- the maximum normalised cross-correlation within ±T_b/2 and its lag in periods.

Polarities are not calibrated (poling and wiring signs are unknown), so these values are reported signed.

**Alongside.** The earlier errors at the same frequencies:
- FBG A0 flight time (commit 1514732): +0.63 / −9.50 / −8.79 / +1.13 / +0.19%;
- PZT run-010 (resolved NCE51 bodies, restored ideal settings): S0 1.28 / 5.43 / 1.28 / 3.70 / 1.22%; A0 1.96 / 2.41% at 50 and 100 kHz, "candidate only" at 150–250 kHz.

**Outcome.** The task writes `docs/research-results/dataset-step2/wandowski_dataset_profile.json` and reports the verdicts. It is the last task, so a FAIL is recorded and reported, not halted on.

## 3. Queue order

1. check (b);
2. 40 mm tables, 20 × 0.75;
3. C2, C5;
4. the other nominal tables, C4/C7/C8;
5. C9;
6. Diligent;
7. tolerance grid;
8. **Wandowski (LF, HF, analysis)**.

The queue is launched by the user.
