# Q5 speedup round 2: build and test (nothing adopted)

Branch `research/q5-spectral-qualification`. Every new method is an **off-by-default option** in a new module
(`traxis/q5_engine.py`). No default, protected solver file or existing result changed. RunPod was not used.

**Outcome: STOPPED after Step 3.**
- Steps 1 and 2 pass every fixed limit.
- Step 3 passes 10 of 11 checks. **Check 5 (reciprocity) fails its fixed limit for the best stack:** 1.11e-6 vs 1e-6.
- Per your rule, Step 3B (full-plate runs) was **not started**. Step 4 is therefore projection only, with no Step 3B
  calibration.

Drivers:
- `examples/q5_speedup_tests2.py`: Steps 0–2, the 16-body benchmark and Step 4 projections.
- `examples/q5_speedup_physics2.py`: Step 3.
- `examples/q5_speedup_fullplate2.py`: Step 3B. Prepared, mesh-check code written, **not run**.

Tests: `tests/test_q5_engine.py`, 7 tests, all pass. Summaries are in `docs/research-results/q5-speedup-tests-2/`;
large files are in `outputs/q5-speedup-tests-2/`.

## Setup

- **Small model:** the Step 5 layout C-D / C-H. 2.63M DOFs, 110 µs, dt0 = 4.6124 ns, 23,849 steps, NCE51 PZTs,
  salol bond 30 µm with damper, recess.
- **Base for the new methods:** a+b+c+d from round 1 (lumped PZT mass, deterministic CG + fused step, constant-geometry
  plate kernel, FP32 plate kernel).
- **Original reference:** consistent mass, FP64, current default code (`outputs/q5-speedup-a/*-consistent.npz`).
- **Metrics:** every channel (5 probes × S0/A0 + receiver voltage). 8 frequencies, 50–300 kHz, 5-cycle Hann bursts.
  Defect, healthy and defect − healthy.
  - ME4 is compared on the common grid G = 2 dt0: bursts are formed at each run's own dt, then sub-sampled exactly.
- **Fixed limits** (per method and cumulative): envelope ≤ 0.3%, phase ≤ 0.002 periods, packet-matched
  arrival ≤ 0.005 periods. For exact methods, > 1e-9 relative is flagged for investigation.
- **Runs:** every run was a fresh process started by a detached launcher. A job started only with ≥ 7 GB free RAM
  (the measured free RAM at job start was 7.56–8.09 GB). The debug console
  (`pzt_terminal --debug --resources --queue …`) was open for every queue.
  - Each small run took ≤ 6.7 min and ≤ 2.7 GB of device memory.

## Step 0: profile of a+b+c+d on the layout (MEASURED, 3060 Ti)

| Phase | ms/step |
|---|---|
| Plate kernel (FP32 general + affine) | 0.286 |
| Plate gather (FP64 accumulation) | 0.263 |
| PZT potential CG (50 iterations) | **1.032** |
| PZT body products (K, B, B', G, G') | 0.366 |
| Damper | 0.032 |
| Damped PZT mass CG (15 iterations) | **0.777** |
| CD + body update | 0.364 |
| Voltages + records | 0.071 |
| Gathers / zeroing / scatter | 0.049 |
| **Device sum** | **3.240** |
| Wall | 3.368 |
| CPU launch / idle (wall − device sum) | 0.128 |

The PZT bodies (potential CG + damped mass CG + products) are 2.2 of the 3.24 ms. The plate is 0.55 ms.

A direct host-enqueue timer (`host_enqueue`) was also run. It is not a valid enqueue measure on this layout: device
work dominates, so the timer measures device time. It is kept in `profile.json` but not used.

## Step 1: per-method results (small models)

| Method | Base | Worst envelope D / H / D−H | Worst phase (periods) | Worst packet arrival (periods) | Exactness | Layout ms/step (MEASURED) | Verdict |
|---|---|---|---|---|---|---|---|
| (i) condensed PZT potential | a+b+c+d | 5.1e-6 / 5.0e-6 / 2.2e-5 | 3.5e-6 | 1.4e-5 | 3.2e-6 (FP32); **3.1e-13 on an FP64 plate** | 2.68 (eager engine) | **PASS** |
| (g) CUDA graphs (48-step blocks) | a+b+c+d+i | 0 / 0 / 0 | 2.8e-18 | 0 | **bitwise** | 2.565 | **PASS** |
| (h) batched transmitters | a+b+c+d+i+g | 0 / 0 / 0 | 2.9e-18 | 0 | **bitwise**, every member, B = 2, 4, 8 | per transmitter: 2.31 (B=2), 2.19 (B=4), 2.11 (B=8) | **PASS** |
| (j) running DFT of the surface | a+b+c+d+i+g | – | – | – | vs FFT of the saved history: **1.4e-14** | +0.58 ms (+23%), whole top surface | **PASS** |
| (e2) ME4 2× | a+b+c+d+i+g | 1.1e-4 / 1.3e-4 / 1.2e-4 | 7.8e-5 | 1.8e-4 | – | 4.40 per 2 dt0 = **2.21 per dt0** | **PASS** |
| (e2) ME4 3×, 4× | a+b+c+d+i+g | – | – | – | – | – | **unstable** (NaN), as predicted |

The worst ME4 rows are all the receiver voltage at 300 kHz. No packets were unpaired. Rule 2 (ambiguous split) applied
in 12–24 rows per table, as in round 1.

**(i) Static condensation of the PZT potential.**
- Each half body's interior-potential block D_ii (1282 × 1282) is inverted once by Cholesky. Each step does one dense
  block-diagonal GEMV instead of 50 CG iterations.
- Electrode conditions are unchanged:
  - driven electrode: g·V;
  - open electrode: rank-one g gᵀ/C (floating potential, zero net charge);
  - shorted (for reciprocity): no rank-one term.
- The potential residual stays at 5–6e-16.
- **Stable dt with condensation:** 6.9261 ns, identical to the CG slab.
- **Exact-method flag (investigated):**
  - with the FP32 plate kernel, i vs a+b+c+d differs by 3.2e-6 relative (C-D) and 2.7e-6 (C-H), above the 1e-9 flag;
  - the same pair on an FP64 plate (ab-eng vs ab-i) differs by **3.1e-13**;
  - so condensation is exact to roundoff. The 3e-6 is FP32 rounding amplified from a ~1e-13 input change over 23,849 steps;
  - the engine without condensation is bitwise identical to `run_fused` (eng vs abcd: 0.0).
- **Cost:** 0.227 ms/step for the dense matvec on the layout, vs 1.03 ms for the CG. Memory: 26.3 MB for 2 half bodies.

**(g) CUDA graphs.**
- Each 48-step block is captured once, including the condensed potential (no CG blocks remain) and the damped-mass CG
  with fixed iteration counts.
- The signal, records, voltages and DFT are driven by an on-device step counter.
- **Bitwise identical** to the same stack without graphs (ig vs i; g vs abcd: 0.0).
- **Gain:** 2.674 → 2.565 ms/step. On the 3060 Ti the launch overhead was already small (0.13 ms).

**(h) Batched transmitters.**
- One engine advances B independent transmitters. Member index = blockIdx.y. Each matrix (plate geometry, body CSR,
  dense inverse) is read once per step for all members.
- Every member is **bitwise identical** to that transmitter run alone. Checked: B = 2, 4 and 8, actuator A and actuator
  B, C-D and C-H, and with ME4.

| B | ms/step | ms/step per transmitter | Device memory |
|---|---|---|---|
| 1 | 2.560 | 2.560 | 1.60 GB |
| 2 | 4.628 | 2.314 | 1.81 GB |
| 4 | 8.764 | 2.191 | 2.05 GB |
| 8 | 16.845 | 2.106 | 2.69 GB |

- Linear fit: 0.55 ms fixed + 2.04 ms per member.
- Throughput gain at B = 8: ×1.22. The plate and the body work are bandwidth-bound per member on the 3060 Ti.

**(j) On-GPU running DFT of the surface wavefield.**
- X_f += u·e^{−2πi j k/N} at every step, for 237,888 top-surface DOFs (all 3 components) × 8 bins. The phase index is
  exact integer (j·k) mod N, then sincospi.
- **Agreement with an FFT of the saved history:** 1.4e-14 at the worst bin (limit 1e-6). Checked on a 412-node subset
  whose full history was saved.
- **Time overhead:** +0.58 ms/step (+23%).
- **Memory overhead:** 30.4 MB of accumulators.

**(e2) ME4 on the full layout** (PZTs, salol bond, damper, recess).
- Method:
  - the stiffness, plate and bodies, is applied to z = u − dt²/12 M⁻¹K u, using the undamped mass and an
    auto-sized CG;
  - the damping and frame terms stay second order.
- Stability limit = √3 × 6.926 = 11.996 ns.
  - **2× (9.225 ns): stable.**
  - **3× (13.84 ns) and 4× (18.45 ns): unstable.** The amplitude was NaN within 4000 steps.
- **Cost:** 4.40 ms per ME4 step = 2.21 ms per dt0 of simulated time, ×1.16 vs CD.
  - The plate costs twice per step.
  - The damped-mass CG, the largest body cost, runs once per step.

**(k) 3 mm mesh for 50–300 kHz: REPORT ONLY (not built, not run).**
- **Speed (PROJECTED):**
  - DOFs scale as h⁻²: the coarse/fine full-plate DOF ratio, 1.564 against (2.5/2)² = 1.5625, shows the patches scale
    too. So 3 mm has ×0.69 the DOFs.
  - The stable step scales about as h (6.816 ns at 2.5 mm, 5.125 ns at 2.0 mm), so about ×1.2 larger.
  - On the best stack the bodies stay fixed: about ×1.3 per step and ×1.5 per run on the full plate (3060 Ti), less on
    the 8-PZT model, where the bodies dominate.
- **Expected error (PROJECTED)**, from the full-plate 2.5 vs 2.0 mm pair:
  - measured differences: defect 0.10%, healthy 0.007%, D−H 0.18%;
  - assuming error ∝ h^q with q = 4–10, the 3 mm error vs the 2.0 mm reference is **0.5–1.2% (D−H)** and 0.01–0.04%
    (healthy);
  - this is above the 0.3% budget, although probably inside the Phase 2 2% windowed thresholds;
  - A0 at 300 kHz would have about 2.5 elements per wavelength (12.7 GLL points).
- **Qualification needed:**
  - 3 mm vs 2.0 mm on the strip (dispersion, free edge), the recess slab (windowed) and the Step 5 layout;
  - then one full-plate 3 mm pair against F-D/F-H with the Step 2 metrics, D4 and the D−H floor.

## Step 2: cumulative stacks vs the ORIGINAL reference (layout)

Errors are the worst over 56 rows (7 channels × 8 frequencies) per table.

| Stack | Envelope D / H / D−H | Phase | Packet arrival | Layout ms/step, MEASURED (speedup) | Full plate 3060 Ti | 8-PZT 3060 Ti | Full plate H100 | 8-PZT H100 |
|---|---|---|---|---|---|---|---|---|
| reference | – | – | – | 11.84 (×1) | **38.8 min (MEASURED)** | 129 min | 5.2 min | 16.2 min |
| a+b+c+d | 3.4e-6 / 2.2e-6 / 1.7e-5 | 2.8e-6 | 2.8e-4 | 3.29 (×3.60) | 9.1 min | 28.3 min | 2.5 min | 5.3 min |
| +i | 3.1e-6 / 5.2e-6 / 1.9e-5 | 2.4e-6 | 2.9e-4 | 2.68 (×4.42) | 8.4 min | 27.1 min | 2.1 min | 5.0 min |
| +i+g | 3.1e-6 / 5.2e-6 / 1.9e-5 | 2.4e-6 | 2.9e-4 | 2.565 (×4.62) | 8.2 min | 27.0 min | 2.1 min | 5.0 min |
| +i+g+h (B = 2, member A; bitwise = +i+g) | same as +i+g | same | same | 2.31 per tx (×5.12) | – | – | – | – |
| **+i+g+e2 (ME4 2×) (+h for throughput)** | **1.1e-4 / 1.3e-4 / 1.2e-4** | **7.8e-5** | **1.8e-4** | **2.21 per dt0 (×5.36)** | **7.1 min** | **23.2 min** | **1.8 min** | **4.3 min** |

- All stacks pass all three limits on all 3 × 56 rows.
- Every 3060 Ti full-plate, 8-PZT and H100 number is PROJECTED, except the reference full plate (MEASURED).
- **Best stack within the limits:** a+b+c+d+i+g+e2 (ME4 at 2×, the largest stable step), with h for throughput.
  Worst error 0.013% envelope; ×5.36 on the layout, measured.
- The batched + ME4 stack (+i+g+h+e2) was also measured: member A is bitwise equal to +i+g+e2; 3.94 ms per transmitter
  per 2 dt0.

## Step 3: physics regression (small models)

Reference = consistent mass, FP64, current code. Best = a+b+c+d+i+g+e2 (ME4 2×). Limits were fixed in the driver
before any Step 3 result.

| # | Check | Value last time (source) | Reference now | Best stack now | Fixed limit | PASS/FAIL |
|---|---|---|---|---|---|---|
| 1 | Lamb dispersion, S0/A0 50–300 kHz vs `analytical-reference.csv` (3-D plane-strain strip, 2.5 mm) | E1 arrival ≤ 0.0088 T (S0) / 0.0036 T (A0); c_g within 0.1% / 0.7% (Phase 3, `q5-phase3-plane-strain-strip.md`, 2-D strip) | arrival ≤ 0.0059 / 0.0017 T; c_g ≤ 0.10% / 0.82%; phase delay ≤ 0.033 / 0.0022 T | arrival ≤ 0.0059 / 0.0017 T; c_g ≤ 0.10% / 0.82%; phase delay ≤ 0.033 / 0.0021 T. **Change vs ref ≤ 1.3e-4 T** | arrival and phase delay < 0.05 T | **PASS** |
| 2 | Free-edge reflection energy balance | 0.211% (`q5-step2-free-edge.md`) | 0.210% | 0.210% (change 8.3e-6) | 1% | **PASS** |
| 3 | Recess slab, windowed coarse vs fine (Step 1b settings) | 270/270 applicable rows, envelope ≤ 0.334%, phase ≤ 0.083% (`q5-recess-large`) | stored records (code unchanged) | 269/269 applicable pass, envelope ≤ 0.333%, phase ≤ 0.083%; arrival 296/296, ≤ 0.0040 T | windowed < 2% | **PASS** |
| 4 | Energy drift, undamped layout | 2.6e-15 (2000 steps, Step 5) | 2.6e-14 (110 µs, FP64) | **9.1e-9 over 350 µs** (FP32 noise floor, ME4 invariant) | 1e-6 | **PASS** |
| 5 | Reciprocity (both electrodes shorted, B bond 60 µm, 70 µs, bursts) | 4.0e-14 (Step 5, raw records) | 1.1e-13 | **1.11e-6** (100 kHz) | 1e-6 | **FAIL** |
| 6 | Causality (healthy before the bulk-P time, all channels) | < 1e-6 (geometry rule) | 2.2e-8 | 1.7e-8 | 1e-6 | **PASS** |
| 7 | D4 on the layout (D−H before the first defect arrival at the pre-defect probe) | 7.5e-10 (full plate, coarse) | 3.3e-10 | 5.8e-8 (FP32 floor) | 1e-6 | **PASS** |
| 8 | PZT SM412-fitted v2, free disk | 296.9479 kHz, 3.152 nF, kp 0.675 (`q5-step4`) | 296.9478 kHz, 3.1519 nF, k_eff 0.5953, kp 0.675 | lumped mass: 296.9478 kHz (Δ 1e-8), 3.1519 nF, kp 0.675 | report | **PASS (unchanged)** |
| 9 | Salol bond effect vs ideal bond (receiver burst envelope) | 18–31% lower at 50–200 kHz (C2) | 30.8 / 28.5 / 24.5 / 15.8% lower at 50/100/150/200 kHz | identical; max relative change of the ratio 1.6e-5 | change ≤ 0.3% | **PASS** |
| 10 | D−H noise floor before the first defect arrival (all channels) | Step 5 raw same-mesh: FAIL (informational) | 3.3e-10 | 5.8e-8 | 1e-6 | **PASS** |
| 11 | Repeatability | bitwise (round 1) | – | **bitwise** (ME4 run twice; also +i+g twice) | bitwise | **PASS** |

**Check 5 attribution:** two extra small runs, same setup, 1–2 min each. Values are bursts, worst over 8 frequencies.

| Variant | Reciprocity |
|---|---|
| reference (FP64, CD) | 1.1e-13 |
| best (FP32 plate + ME4 2×) | **1.11e-6** |
| best, but FP64 plate kernel (ME4 kept) | **1.2e-13** |
| best, but CD at dt0 (FP32 kept) = a+b+c+d+i+g | **2.8e-7** |

- Condensation, lumped mass, deterministic CG, graphs and ME4 are reciprocal to FP64 roundoff.
- The violation is **FP32 plate-kernel rounding** (round 1's method d).
- **ME4 multiplies it by about 4:** z is formed from an FP32 K u, then K is applied again in FP32.
- Round 1 left exactly this open: "for FP32, your decision on the FP64-era roundoff checks (same-mesh noise floor,
  energy drift, reciprocity)".

**Notes on the checks:**
- **Check 1:**
  - this is a new 3-D strip (one element wide, u_y = 0 on both faces), because Phase 3 used the 2-D code, which none of
    these methods touch;
  - the phase velocity was never measured before. Its delay error is up to 0.033 periods for S0 at 100 kHz (well
    under one wavelength between the probes) on both ref and best.
- **Check 3:** one row became not applicable (S0 incident, 150 kHz, 105°). The direct-packet support end crossed the
  window end. The fine/ring peak ratio is unchanged (0.19010 vs 0.19010).
- **Check 4:** the reference was run for 110 µs, because a consistent-mass 350 µs run would exceed 10 min. The best
  energy is the ME4 discrete invariant (K replaced by K(I − dt²/12 M⁻¹K)).
- **Check 7:** the full-plate D4 needs Step 3B (not run). The host-only mirror check (Step 1b) is not affected by any
  method.
- **Check 8:** the reference now differs from the stored value by 4e-7 relative (296.94782 vs 296.94795 kHz,
  consistent mass). This comes from the eigensolver tolerance, not from code changes. The lumped mass is truly applied:
  diagonal, 14,892 nonzeros vs 2.8M, same total mass.

## Step 3B: NOT RUN (stopped by check 5)

- `examples/q5_speedup_fullplate2.py` is ready.
  - `verify` reruns the existing variant check (every C-D/C-H hash identical except the PZT body mass). It also checks
    node and element counts and the geometry hashes against both the D report and the reference records'
    metadata, and that defect and healthy share one mesh.
  - `run` uses the best stack (h off): ME4 at 9.225 ns, 37,946 steps = 350 µs.
  - `analyze` gives the Step 2 metrics on the common grid, D4, the D−H floor, causality, energy and timing.
- None of it was executed.
- C: has 14 GB free. Each pair would write about 0.2 GB.
- **Optional 8-PZT run:** no 8-PZT model builder exists in the code. Round 1 composed that model only for projection.
  It could not have been run without building a new model.

## Step 4: ETA projections

- **Model:** round 1's T_step = B_cfg (bodies, fixed) + p × plate DOFs, calibrated on the MEASURED 30.71 ms/step
  full-plate reference. Round 1 projected it within 2%: 30.1 vs 30.71 ms, and 24.0 vs 24.5 ms for (a).
- **Round 2 changes to the model:**
  - i and g reduce B by the MEASURED layout saving; p is unchanged.
  - **8-PZT bodies:** the round-1 a+b+c+d 16-half body cost × the MEASURED 16-half condensed/CG ratio (0.795), plus the
    extra bytes of 8 full-size dense blocks (+1.70 ms, MEASURED dense kernel), minus the layout graph saving.
  - **ME4:** the MEASURED layout ratio per unit simulated time (×0.861).
  - **H100:** round-1 roofline for the plate. Body bandwidth part scaled by streaming bandwidth (×0.50 for 2 half
    bodies, ×0.21 for 16); body latency unchanged. No CPU enqueue floor with graphs (round 1 had 0.95 ms).
- **No Step 3B calibration exists.** Every full-plate number except the reference is PROJECTED.

**Full plate (half model, coarse 2.5 mm, 350 µs = 75,892 dt0):**

| Stack | 3060 Ti ms/step | 3060 Ti min | H100 ms/step | H100 min |
|---|---|---|---|---|
| reference | 30.71 (MEASURED) | 38.8 (MEASURED) | 4.12 | 5.2 |
| a+b+c+d | 7.23 | 9.1 | 2.00 | 2.5 |
| best (a+b+c+d+i+g+e2) | 5.60 per dt0 (11.2 per ME4 step) | **7.1** | 1.41 per dt0 | **1.8** |
| best without e2 (+i+g) | 6.51 | 8.2 | 1.64 | 2.1 |

**8-PZT model, single transmitter (33.9M plate DOFs, round-1 composition):**

| Stack | 3060 Ti min | 3060 Ti VRAM | H100 min |
|---|---|---|---|
| reference | 129 | 7.30 GB (does not fit with the display) | 16.2 |
| a+b+c+d | 28.3 | 5.15 GB | 5.3 |
| best | **23.2** | **5.57 GB** (+ ~0.9 GB display; above the 6 GB small-test limit) | **4.3** |

**H100, B = 8, one set of healthy wave maps (8 transmitters, 8-PZT model, DFT of the whole top surface at 8
frequencies, PROJECTED):**
- **DFT:** 3.1M top-surface DOFs (estimated). Overhead 1.03 ms/step per member on the H100; 0.39 GB of accumulators per
  member. u_z-only maps would cost one third.
- **Bodies under batching:** marginal body cost per extra member β = 0.83, MEASURED on 16 half bodies (3060 Ti). On
  this hardware, batching barely shares the body work.

| Stack | One B = 8 run (= 1 plate variant) | Per transmitter | 8 sequential B = 1 runs |
|---|---|---|---|
| +i+g (CD) | 46.6 min | 5.8 min | 50.4 min |
| best (+e2) | **36.4 min** | **4.6 min** | – |

**H100 hours (one set of healthy wave maps per plate variant):**

| Plate variants | best, B = 8 | +i+g, B = 8 | +i+g, sequential |
|---|---|---|---|
| 1 | **0.61 h** | 0.78 h | 0.84 h |
| 3 | **1.82 h** | 2.33 h | 2.52 h |
| 5 | **3.03 h** | 3.89 h | 4.20 h |

H100 device memory for B = 8 on the 8-PZT model: about 20 GB (PROJECTED). That is 8 state sets + 8 DFT accumulators +
the plate and bodies.

**Assumptions and main uncertainty:**
- The full-plate effect of i/g/e2 is unverified (no Step 3B).
- The 8-PZT model is a composition estimate; no such mesh exists.
- **H100 numbers are roofline projections, not measurements.** The biggest uncertainties are:
  - the body latency floor on the H100, assumed equal to the 3060 Ti (it dominates the 8-PZT model);
  - the batched body scaling (β from the 3060 Ti);
  - the DFT cost at full-surface size.
- The 3060 Ti full-plate projections were within 2% for round 1's two measured points. The 8-PZT and H100 numbers could
  plausibly be off by ±30%.

## What went wrong or was done differently (v1 kept)

1. **Check 2 energy measure (v1 → v2, analysis only, no re-run).**
   - v1 used `traxis.record_time.burst_response`, whose 5 µs end taper acts on the S0 rigid-body drift that is still
     large at the record end (Step 2 §7.1). That gave 2.7% on the **reference** (S0, 50 kHz).
   - v2 uses Step 2's own convolution (`q5_step2_free_edge.conv`), i.e. the check as defined. With it, the new 3-D strip
     reproduces Step 2's ratios to 5 digits.
   - The v1 values are kept in `physics.json` (`energy_ratio_v1_end_taper`). The limit is unchanged.
2. **Recess re-run with ME4 (v1 → v2).**
   - v1 doubled the recess slab's own CD step (2 × 7.806 ns). The Q5-2.5 runs completed. The Q5-2.0 runs were refused by
     the stability guard: 15.6 ns > √3 × 8.217 ns.
   - The slab step is 0.95 of its stable step, while the production dt0 is 0.67 of the layout's.
   - v2 runs all 8 at the best stack's absolute production step, 9.225 ns. v1 is kept in
     `outputs/q5-speedup-tests-2/physics/recess-best-v1/`.
3. **Engine energy sampling.** Changed so that eager and graph runs sample the same steps, with a test added. This was
   done before any Step 3 result.
4. **8-PZT body projection formula.** Changed after the 16-body benchmark: scaling a layout-derived B by the 16/2 ratio
   double-counted the condensation gain. This is a projection model setting, not a limit.
5. **cusparse unavailable** (nvJitLink DLL missing): the engine's residual check uses its own CSR kernel.
6. **Host-enqueue timer invalid** on this layout (see Step 0). Launch overhead is reported as wall − device sum.
7. **Check 9** was redone on the Step 5 layout (ref vs best), not on the C2 quarter slab; the earlier values are quoted
   for context.

## Recommendation (for your decision; nothing adopted)

- **Decide on FP32 reciprocity first.** This is the round-1 open question, now with a number:
  - FP32 alone gives 2.8e-7, which passes;
  - FP32 + ME4 gives 1.1e-6, which fails 1e-6;
  - the D−H floor (5.8e-8) and energy drift (9.1e-9) are fine.
- **Options:**
  - **(A)** Treat reciprocity under FP32 as informational, like the Step 5 raw same-mesh check. Then run Step 3B with
    the best stack: one coarse pair, about 7–9 min per run projected.
  - **(B)** Drop e2 and keep **a+b+c+d+i+g**. It passes check 5 (2.8e-7) and loses ×1.16. Step 3 would need its own
    short ME4-free runs for checks 1–4 (strip, recess, energy; about 30 min of small runs) before Step 3B.
  - **(C)** Keep ME4 with an FP64 plate kernel. It is exact (1.2e-13) but loses round 1's FP32 gain, about ×1.4 on the
    plate part. Not timed in this round.
- **Biggest remaining cost** is the PZT bodies: the damped-mass CG (0.78 ms of 2.2 ms on the layout, and most of the
  8-PZT body cost). The next speedup would be condensing it the same way, or a row-per-thread SpMV.
- Batching (h) gives only ×1.2 on the 3060 Ti; its value is on the H100, which is untested.

**Still unverified at full scale:**
- everything in Step 3B: the mesh match, full-plate errors vs C-D/C-H, D4 (1e-6), energy, causality, D−H floor, timing;
- the 8-PZT model (does not exist);
- all H100 numbers;
- whether ME4 2× stays stable on the full plate (projected limit √3 × 6.816 = 11.8 ns > 9.225 ns).

## Commits
057d850 (engine and tests), 765a5a9 (drivers, results, this document). Local only, not pushed. Nothing adopted.
