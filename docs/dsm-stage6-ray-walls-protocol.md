# DSM Stage 6: ray wall correction for recess B and the A <-> B interaction fix: pre-registration

Written 2026-12-21. Sections are added and committed before each test runs; limits are never changed afterwards.

## Q1. Processing consistency (before any build)
- **Question:** do the method and the direct runs go through identical post-processing?
- **Method route:** the record spectrum at the 404 assembly bins (DFT of the record on its slots t = (j + 1) dt, zero
  beyond the record), then W4 in frequency, then synthesis on the 900 µs period at the record slots, then the 5-cycle
  Hann burst (`dsm_assemble.to_time`, `bursts_of`).
- **Direct route:** the burst on the impulse record, then `band_v4` (W4 on the full record zero-padded to 4n), then
  the window (`dsm_compare.direct_signals`).
- **Test signals** (the same transfer function through both routes):
  1. the single-B defect − healthy impulse record, P1 → P2;
  2. the same, P1 → P5;
  3. P1 → P7;
  4. a synthetic causal pulse: a 3-cycle Hann burst at 60 kHz starting at 30 µs, plus one at 250 kHz starting at
     200 µs, sampled on the record slots.
- **Burst frequencies:** all 8, 50–300 kHz.
- **Metrics:** the Stage 6 envelope and phase metrics for the cumulative windows 150–400 µs and the 50 µs slices (as the
  second-hits driver), plus the relative L2 difference in the window.
- **Limit:** every window and slice holding ≥ 2 % of the full-record energy must show an envelope difference < 1e-3
  and a relative L2 difference < 1e-3.
- **If it fails:** report the cause, and propose how to make the two routes identical before any comparison relies on
  them.

## Q2. PZT returns (defect -> PZT -> defect), estimate
- **Question:** are the defect -> PZT -> defect returns that the wall correction does not include larger than 0.1 % of
  the defect − healthy signal at the receivers?
- **Threshold:** if the estimate could exceed 0.1 %, report it and propose how to include them before relying on the
  wall comparison.

### Q1 result (original definition): FAIL (recorded in q1_processing.json)
- **Size:** in counted windows the routes differ by up to 2 % (50 kHz, 350–400 µs, P1 → P2), 0.6 % in the 0–400 µs
  window, and up to 3.7 % on the synthetic pulse.
- **Cause:**
  - The direct route cuts the burst output at the record end (450 µs) before the zero-phase W4 filter. That filter needs
    about 100 µs of future signal (its 20–30 kHz edge).
  - The method route filters a signal that continues past 450 µs.
  - So the two disagree within about one filter length of 450 µs, and near t = 0 at low frequency.

### Q1b (definition fix, registered before it runs): identical route for the method
- **New route:** synthesise the method's in-band signal with weight 1 at the 404 bins (no W4), on the record slots,
  truncated at the record length. Treat it exactly as a direct impulse record: burst, then `band_v4`, then the window.
- **What still differs:** only the direct record's content outside the 21.1–468.9 kHz bins.
- **Test:** apply both routes to the same direct records.
  - Route 1: the direct pipeline on the record.
  - Route 2: the direct pipeline on its in-band reconstruction (bin DFT of the record, weight 1, synthesised on the
    slots).
- **Signals and limit:** as Q1 (counted windows: envelope difference < 1e-3 and relative L2 < 1e-3).
- **If it passes:** all new comparisons in this protocol use the Q1b route for the method.
- **If it fails:** STOP and report.

### Q1b result: FAIL, 79 of 248 counted rows (q1b_processing.json)
- **Slices from 150 µs on:** the in-band reconstruction agrees with the full record to ≤ 3.6e-4 (50 kHz) and ≤ 3e-5
  (100–300 kHz).
- **Cumulative windows that start at 0:** they fail, up to 1.6e-2 (P1 → P2, 50 kHz, 0–250 µs) and 6.3e-3 at 0–400 µs.
  1.0–1.3e-3 at 100–300 kHz.
- **Cause:** the record's out-of-band content leaks through the 450 µs cut and appears as early-time error.

### Q1c (report only, added after Q1b; not a pass/fail test): how ambiguous are 450 µs records?
- **Test:** single B, transmitter P1, the 7 receivers, with the worst counted row reported.
- **Two effects measured:**
  - (b) the record's out-of-band leakage through its end;
  - (a) the method's own content after 450 µs, which the zero-phase W4 filter moves into the window.
- **Size in the 0–400 µs window:**

  | Effect | 50 kHz | 100 kHz | 150–300 kHz |
  |---|---|---|---|
  | (b) out-of-band leakage | 7.6e-3 | 1.3e-3 | 0.7–1.2e-3 |
  | (a) content after 450 µs | 7.5e-3 | 3.1e-3 | 1.9–2.6e-3 |

- **In the slices from 150 µs:** (b) ≤ 7e-4 and (a) ≤ 1.7e-3 at 50 kHz; both ≤ 1.3e-4 at 100–300 kHz.
- **Conclusion:** with the current Stage 6 routes, the processing alone can move the 0–400 µs envelope metric by up to
  about 0.75 % (50 kHz) and 0.1–0.3 % at other frequencies. That is a material share of the 1 % limit.

### Q2 method (registered before it runs; report-only estimate, threshold 0.1 %)
- **Data:** the Stage 5 absorbing-plate records, which have no walls.
- **PZT backscatter S_P(r), from the healthy run with transmitter T:**
  - receiver R: the A0 envelope peak in the window around the T → S → R path (149 + 131 mm; 127° at S), divided by
    the direct A0 peak at S;
  - receiver S: the window around T → R → S (125 + 131 mm; 109° at R), divided by the direct A0 peak at R.
- **Recess scattering S_D(r), from single − healthy (recess C):**
  - receiver R: the A0 peak around T → C → R (75 + 79 mm; 72°);
  - receiver S: the A0 peak around T → C → S (75 + 82 mm; 38°);
  - each divided by the incident at C, estimated as the direct A0 peak at R × √(125/75).
- **Scaling to 121 mm:** each factor by √(r/121).
- **Estimate:** the defect → P2 → defect return relative to defect − healthy is S_D(121) · S_P(121).
- **Window:** the expected peak (path / A0 group velocity + 2.5/fc) ± max(0.6 × 5/fc, 10 µs).
- **Bias:** any other arrival in the window raises the estimate, so it is an upper-bound-type estimate. Overlapping
  arrivals are listed with the result.

### Q1d (report only): how much the in-band-projection route changes the Stage 6 errors (single B, P1, no correction)
- **At 400 µs:** nothing changes (median 0.0840 → 0.0840; max |change| 1.5e-2).
- **Early windows:** much worse. The median at 150 µs goes from 0.010 to 0.034. Projecting a truncated record onto the
  band spreads its late-time mismatch to early times.
- **Conclusion:** rejected as a fix.

### Q1e (proposal check, registered before it runs; NOT adopted without the user's approval): causal band filter
- **Filter:** replace the zero-phase W4 by its minimum-phase counterpart h_mp.
  - Same magnitude: |H| = max(W4, 1e-12).
  - Computed by the real-cepstrum method on the record's grid (N = next_fast_len(8 n)).
  - Truncated to the record length n.
- **Direct route:** the burst on the record, then causal linear convolution with h_mp, then the window.
- **Method route:** the bin spectrum × H_mp(bins), using the DTFT of the same truncated h_mp, then synthesis on the
  slots, then the burst.
- **Why it should work:** a causal filter means no output before 450 µs depends on the record after 450 µs, and
  out-of-band content cannot leak through the record end.
- **Test:** the same signals, windows and limit as Q1 (counted rows: envelope < 1e-3 and relative L2 < 1e-3).
- **Also reported:** the energy of h_mp beyond n, and its energy-weighted group delay at each burst frequency.

### Q1e result: FAIL, 7 of 246 counted rows (q1e_causal_route.json)
- **Overall:** much closer than Q1/Q1b. 239 of 246 counted rows pass.
- **150–300 kHz:** worst L2 ≤ 3.3e-4.
- **100 kHz:** 1.17e-3, one row.
- **50 kHz:** up to 9.1e-3, in rows with F = 0.03–0.49.
- **h_mp:** 6.3e-4 of its energy lies beyond the record length (the long ringing of the 20–30 kHz edge). Group delay is
  37 µs at 50 kHz and 10–14 µs at 100–300 kHz.
- **Suspected cause:** truncating h_mp gives it out-of-band response below 20 kHz. The direct record has content there,
  but the method has no bins there.

### Q1f (proposal check, registered before it runs; not adopted): tapered minimum-phase filter
- **Filter:** h_t = h_mp × a cosine taper from 1 at 300 µs to 0 at 420 µs.
- **Routes:** as Q1e with h_t.
- **Also reported:** |H_t| at the out-of-band frequencies 1–20 kHz (as max over f ≤ 20 kHz) and the in-band deviation
  max ||H_t| − W4| over 21–469 kHz.
- **Signals, windows and limit:** as Q1.

### Q1f result: FAIL, 4 of 246 counted rows (q1f_tapered_causal_route.json)
- **100–300 kHz:** pass with a wide margin. Worst L2 2.5e-4 at 100 kHz and ≤ 5.3e-5 at 150–300 kHz.
- **50 kHz:** four rows fail, up to L2 2.0e-3 / envelope 1.5e-3. They are low-energy windows (F 0.03–0.11).
- **Filter cost:** the taper changes |H| by up to 0.096 against W4 (at the low edge). It leaks up to 3.5 % at 19–20 kHz
  (≤ 1e-3 below 9 kHz).

### STOP (2026-12-21) before any validation, per the registered Q1b rule
- **Q1 and Q1b fail.** With the current Stage 6 routes, processing alone moves the 0–400 µs metrics by up to about 0.6–1.2 %
  at 50 kHz and about 0.1–0.3 % at 100–300 kHz.
- **Causal-filter routes (Q1e, Q1f)** remove most of the mismatch, but they change the Stage 6 band filter.
- **Q2** estimates defect → PZT → defect returns at 0.15–0.2 % of defect − healthy (200–300 kHz), above the 0.1 % threshold.
- **Next step:** the user's decision.
- **Note:** after Q1b failed, Q1c–Q1f were run as report-only diagnostics and proposal checks. No validation was run.

---
## User decisions 2026-12-21 (after the STOP above)
- **Processing:** option (a), the tapered causal filter, for every new comparison.
- **PZT returns:** option (i) first: measure them with small absorbing-plate runs (2–4 runs, about 25–50 min, approved).
  Then build a PZT table (option ii) only if the returns could exceed 0.2 % of defect − healthy anywhere the dataset
  allows.
- **Part 1:** steps 1–3 start now.

## P0. Processing rule for all new comparisons (registered before any comparison)
This rule is mandatory from now on for the dataset, all validation and any future real-experiment processing. Results
already published keep their original scores.

**Filter `h_t`** (`examples/dsm_causal_band.py`; this is the Q1f filter):
1. Minimum-phase impulse response with |H| = max(W4, 1e-12), from the real cepstrum (the Q1e recipe).
2. Computed on the dt0 grid with n_ref = 97 575 samples (450 µs), N = next_fast_len(8 n_ref).
3. Multiplied by a cosine taper: 1 up to 300 µs, falling to 0 at 420 µs. Truncated to n_ref samples.
4. Delay: energy-weighted group delay of about 37 µs at 50 kHz and 10–14 µs at 100–300 kHz.

**Direct signals:** defect − healthy impulse record, then the 5-cycle Hann burst (`dataset_step2_axisym.bursts`), then
causal linear convolution with h_t, keeping the first n samples.

**Method signals:**
1. Assemble with W4 → 1, so the spectra carry no band weight.
2. Multiply every spectrum by H_t(bins), the DTFT of the same h_t on the dt0 lags. This applies to the main term and to
   the self term (cut at the record length, then convolved with V^h, as before).
3. Synthesise on the record slots, then apply the burst.

**Metrics:** windows, metrics and limits are unchanged. All 8 burst frequencies, 50 kHz included, count for pass/fail.
50 kHz carries a processing residual (Q1f: up to 2.0e-3 L2 and 1.5e-3 envelope in low-energy windows). It is reported
separately and never deducted from or added to the limits.

## PZT-return measurement (step 1, registered before the runs)

### Plate
- **Size and edges:** 420 × 300 mm, the Stage 5 absorbing frame (100 mm, cubic, all edges), so the interior is
  x 100–320, y 100–200 mm. Same mesh rules, PZT model, bond, recess model and dt0 as Stage 5.
- **Recess D:** 40 × 2 mm at (145, 150).
- **PZTs:** P (passive, open circuit) at (265, 150); transmitter T at (265, 175); receiver R at (265, 125).
- **Distances:** D–P = 120 mm (B–P2 is 120.8 mm). T and R are 25 mm from P and 122.6 mm from D.
- **Symmetry:** the plate is symmetric about y = 150 mm.
- **Mesh:** one mesh for all runs. P's mesh patch is present in every run; only its body is absent in runs 2 and 4.
- **Record length:** 280 µs.

### Runs (transmitter T in all four)
| Run | Recess D | Passive PZT P | Map |
|---|---|---|---|
| 1 `DP` | present | present | no |
| 2 `D` | present | absent | no |
| 3 `P` | removed | present | rings 25/30/35 mm around D, for the step 2 validation |
| 4 `none` | removed | absent | no |

### Quantities (causal processing P0, at R)
- **Interaction:** I = (1 − 2) − (3 − 4) contains only paths that involve both D and P.
- **Defect signal:** S = 1 − 3, defect − healthy with P present.
- **Path lengths:**
  - direct defect path 245 mm;
  - first-order cross paths T→D→P→R and T→P→D→R 268 mm (included in the method through the healthy maps);
  - P→D→P 290 mm;
  - the return T→D→P→D→R 485 mm.
- **Return window:** from (290 mm / c_A0(fc) + 5/fc + τ_g(fc)) to the record end.
- **Result:** ρ(fc) = the peak envelope of I in the return window ÷ the peak envelope of S over the record. Also reported:
  the I energy in that window and the time of I's envelope peak against the expected A0 return time.
- **Noise floor:** the peak envelope of I before 45 µs, before any D–P path can arrive. A frequency is inconclusive if
  the floor exceeds 30 % of the return peak, or if the window start lies after (record end − 5/fc).

### Scaling to the closest dataset range
- **Range:** rim 25 mm from the PZT edge, so a centre distance of 48.5 mm.
- **Factor:** κ(fc) = [S_D(48.5)/S_D(120)] · √(120/48.5).
  - S_D(r) is the A0 → A0 backscattered field magnitude of the recess table, Σ_n T_n(−1)^n H_n(k r), as a band-averaged
    magnitude over the burst band.
  - The PZT is treated as a far-field point scatterer (√r spreading).

### Decision (user rule)
- **Build the table (step 2)** if max over fc of ρ · κ > 0.2 % at any judged frequency (one that is not inconclusive), or
  if ρ alone > 0.2 %.
- **Otherwise:** report the size and carry it in the error budget.

## Part 1. Stable A ↔ B interaction (`examples/dsm_interact2.py`, interact2-1)

### Step 1 result: Codex's diagnostic reproduced (`part1_step1_codex_check.json`)
- **Relative chain norms (all bins):**

  | Chain | Norm |
  |---|---|
  | P T P G P x | 4.53e35 |
  | P T G P x | 8.80e8 |
  | P T P G x | 9.38e5 |
  | P T G x (no internal cut) | 0.175 |

- **Balancing:** the largest operator entry goes from 1.61e25 to 1.72. The largest spectral radius is 0.3204 at
  45.56 kHz, and balancing changes it by at most 7e-15 (relative).
- **Two-site solve at the six bins:**
  - The balanced solve has a residual ≤ 1.7e-15 and a condition number of 2.9–10.5.
  - The unbalanced condition number reaches 6.5e42, so the unbalanced solve differs by 1.05e-3 at 25.6 kHz.
  - The two agree to ≤ 2.4e-14 from 100 kHz up.
- **Conclusion:** use balanced coordinates and no internal cuts.

### Method (registered before steps 2–3 run)
- **Iteration, per bin, in balanced coordinates:**
  - Balancing: β = S b, with S = |H_n^(2)(k_i · 30 mm)|.
  - Start: b_s^0 = T a_s, for each incident part (early / late map fit) separately.
  - Rounds: b_s^{j+1} = T Σ_{r≠s} G_{r→s} b_r^j.
- **Pairing:** round j is paired with the receiver and transmitter maps exactly as the main term: (early inc × all) +
  (late inc × early). There is no time cut anywhere except on the final receiver signals.
- **Processing:** P0 causal processing (H_t applied to all spectra).
- **Number of rounds:** K = the largest j for which t_min(j) ≤ 400 µs + M.
  - t_min(j) = min over sites and receivers of [d(tx, rim) + j (d_AB − 40 mm) + d(rim, PZT edge)] / 5400 m/s.
  - Base M = 50 µs.

### Step 2 checks (A + B, transmitters P1 and P2, all 7 receivers each)
- **(a) Wraparound, causality and tails.**
  - For each round j = 0..K (j = 0 is the main term), compute y_j(t) = synth(H_t P_j) over the full 900 µs period
    (0.5 µs grid).
  - pre_j = ‖y_j on [0, t_min(j) − 10 µs]‖; tail_j = ‖y_j on [800, 900) µs‖. Both are relative to ‖Σ_j y_j on
    [0, 400 µs]‖.
  - **Pass** if Σ_j pre_j ≤ 1e-4 and Σ_j tail_j ≤ 1e-4 for every receiver and transmitter.
- **(b) Insensitivity.**
  - Compare the P0-processed receiver waveforms (8 bursts, 0–400 µs) of the base set against K + 2 rounds, and against
    M = 150 µs.
  - **Pass** if every receiver and frequency changes by ≤ 1e-3 relative L2 (relative to the base waveform in the window).
- **(c) Reported only:**
  - the size of the series increment at round K;
  - how far the K-round sum is from the direct balanced solve (I − L)^{-1} T a at the six bins (frequency domain only,
    so no timing).
- **(d) Reciprocity.**
  - At the six bins, for random outgoing u at A and v at B: |P(v, G_AB u) − P(u, G_BA v)| / |P(v, G_AB u)|, with P the
    CW pairing.
  - **Pass** if ≤ 1e-8. A failure is investigated (possibly a sign or orientation convention) before any use.

### Step 3: noise sensitivity
- **Perturbation:** every table entry with |T| < 1e-11 (the noise floor) becomes T + |T| ξ, with ξ ~ CN(0, 1). Three
  independent seeds (1, 2, 3).
- **Run:** the full A + B assembly (main term + rounds), both transmitters.
- **Pass** if the worst relative L2 difference against the unperturbed waveforms (0–400 µs, every receiver and frequency)
  is ≤ 1e-3. The worst case is reported.
- **If it fails:** fall back to per-wave order limits, registered before use.

### Step 2 result: FAIL (`part1_step2.json`)
- **Passed:**
  - Insensitivity: worst 7e-8 for K + 2 rounds and for M = 150 µs.
  - Convergence: the K-round sum matches the direct balanced solve to ≤ 1.1e-8.
  - Reciprocity: ≤ 3.2e-15.
- **(a) Wraparound fails:**
  - Σ pre reaches 8.8e-3 and Σ tail reaches 2.5e-2.
  - The main term (round 0) alone has pre 0.4–2.5e-3 and tail 2–8e-3.
- **Diagnosis:** the main-term content runs well past 450 µs. Relative to the window norm it is 0.07–0.13 at 600–700 µs,
  1.8e-2 at 700–750 µs and 2–3e-3 at 850–900 µs. The wrapped part shows up as 1.3e-3 in 0–50 µs.
  - The (early inc × all rx) and (late inc × early rx) products end at about 700 µs.
  - The causal filter's tail and the scattering response then spread that content past 900 µs.
  - The interaction rounds add similar relative amounts.

### Step 2b (registered before it runs): time-limited inputs, still bounded iteration with no intermediate cuts
- **Fits:** re-fit every map (incident and receiver) in 4 time parts.
  - Split points 112.5, 225 and 337.5 µs, with the same cos² ramps (half-width 25 µs) and the same 400 → 450 µs end taper.
  - The parts sum to the v2 window exactly.
- **Nominal part starts:** s = (0, 87.5, 200, 312.5) µs, each split point minus the ramp.
- **Pairs included:** an incident part p, carried through j rounds, is paired with receiver part q only if
  s_p + s_q + j (d_AB − 40 mm)/5400 m/s ≤ 400 µs + M, with M = 50 µs. Excluded pairs cannot reach a receiver before 450 µs.
- **Rounds:** K is as in step 2.
- **Rerun:** the step 2 checks (a)–(d) and step 3 run unchanged, with the same limits.

### Step 2 diagnostics (report-only, after the failure; step 2b was NOT run)
- **Per burst frequency:** the registered check used broadband signals. I redid it after the burst, with each round j
  synthesised on the 900 µs period, cut to the record and then burst. The worst Σ_j pre-arrival content, relative to the
  0–400 µs window:

  | Burst | All rounds | Main term alone |
  |---|---|---|
  | 50 kHz | 4.2e-2 (P1), 1.1e-1 (P2) | 8.5e-3 to 9.1e-3 |
  | 100 kHz | 0.9–1.4e-2 | 2–9e-4 |
  | 150–300 kHz | 1.8–3.5e-3 | 2–4e-4 |

- **At 50 kHz, higher rounds do not decay inside the window:** the rounds 1–3 norms are 0.029, 0.011 and 0.010 at
  P1 → P5. Their in-window content is dominated by wrapped content.
- **Not a noise-floor effect:** truncating the table orders at 1e-9 or 1e-7 leaves these numbers unchanged to the
  printed precision.
- **Cause:** at low frequency each A ↔ B hop adds 90–150 µs (A0). The map-fit products already reach about 700 µs. The
  causal filter's low-edge tail is long: 5 % of its rms amplitude lies beyond 200 µs and 1.6 % beyond 300 µs. So content
  passes 900 µs and wraps into the window.
- **Why step 2b would not fix it:** the registered 4-part refit (about 2.2 h of fits) still admits pairs that end near
  700 µs with M = 50 µs, and it does not shorten the 90–150 µs per-hop delays at 50 kHz.
- **Conclusion:** bounded iteration on the 900 µs bin grid cannot be made wrap-free at 50–100 kHz. The fix needs a longer
  period or complex frequency. That is a user decision (STOP).

---
## User addition 2026-12-21: Part 2, step 6 (applies when Part 2 starts)
- **Method:** the converting (S0 ↔ SH0) corner paths use the modal pencil method instead of a plain Snell ray. The pencil
  method is also the reference for all ray paths.
  - 2020, finite isotropic plates: doi 10.1016/j.ultras.2020.106078.
  - 2022, composite extension: doi 10.1016/j.ndteint.2021.102598.
- **How:** follow the papers' chaining of propagation and reflection matrices, so the pencil spreading is right through
  every reflection and mode conversion.
- **Compatibility checks against our cylindrical scattering matrices:** angular-order normalisation, phase conventions,
  geometric spreading and mode conversion.
- **No double counting:** exact Hankel (image-source) propagation already includes spreading. Pencil spreading applies
  only where no image source exists (the converting paths).
- **To record:** where our implementation differs from the papers and why; whether the papers treat corner diffraction;
  the accuracy they report.
- **Paths:** keep only paths that arrive inside the window.

### Step 3 result: FAIL (`part1_step3_noise.json`)
- **Scope:** 46 079 of 127 260 table entries were perturbed (those with |T| < 1e-11).
- **Result:** the worst extra waveform difference is 7.2e-3 (P1, seed 2). Every seed and both transmitters have their
  worst at receiver P8, 50 kHz (2.7–7.2e-3). The medians are 1.7–2.7e-6. The limit was 1e-3.
- **Interpretation:** the sensitivity sits where the step 2 wrap is largest: 50 kHz, many rounds. The registered fallback
  (per-wave order limits) was not tried. It would not touch the wrap, which is what step 2 found, and the user's decision
  on the period comes first.

### PZT-return step 1 result (`pzt_returns_step1.json`): BUILD TABLE (the registered rule triggers)
- **Runs:** all 4 completed, on one mesh (17.5 M DOFs, 580–705 s each). They are stable, with max residual ≤ 5.9e-16.
- **Registered ρ (window maximum):** 0.96–3.4 % at 100–300 kHz. 50 kHz is inconclusive (the window starts too late).
  These maxima sit at the window start, so they are the tails of the first-order cross terms. As registered, ρ is an
  upper bound.
- **κ (scaling to the closest dataset range, 48.5 mm):** 1.29–2.65.
- **Report-only look at the expected return time** (A0, 485 mm, plus the filter delay):
  - I is 0.2–0.4 % of the peak of defect − healthy: 100 kHz 0.24 %, 150 kHz 0.39–0.41 %, 200 kHz 0.28 %,
    250–300 kHz 0.2–0.44 %.
  - The noise floor is ≤ 0.04 % at 150–300 kHz and 0.11 % at 100 kHz.
  - So at 120 mm the return is about 0.2–0.4 %. At 48.5 mm it is about 0.4–0.9 %. Either way it is above 0.2 %.
- **First-order cross terms (D→P→R, T→P→D):** 1–7 % of defect − healthy. The method already includes these through the
  healthy maps.
- **Decision:** a PZT scattering table is needed (option ii). The build waits for the user's decision on the bin grid; see
  the STOP below.

## STOP (2026-12-21, second): Part 1 fails on the 900 µs grid
- **Failures:** step 2 (wrap, mainly at 50–100 kHz) and step 3 (noise sensitivity, 7.2e-3 at 50 kHz).
- **Parts not started:** Part 2 (walls), the PZT table and Part 4. Their round-trip paths (D ↔ wall, D ↔ PZT) last
  longer than A ↔ B, so they would wrap the same way.
- **Pencil papers:** they could not be fetched. The publisher, CORE and HAL pages all block automated access.

---
## User decisions 2026-12-21 (third round)
- **Bin grid:** keep the 900 µs grid for now, using existing results only (no new simulations).
  - Try the remedies one at a time, in this order, and stop at the first one that passes every check: (a) measure,
    (b) a linear causal filter after reconstruction, (c) causal exclusion of whole paths and rounds, (d) an exponential
    window without complex-frequency tables, (e) a longer grid, choosing 1200 µs or 1800 µs, costed before building.
  - Wraparound is checked over the whole 0–400 µs window.
- **Noise test:** re-run it after the wrap fix. If it still fails, use per-wave order limits based on the table's noise
  floor, and check the role of the < 40 kHz table entries.
- **Order of work:** finish Part 1 (steps 2–4), then Part 2, then the PZT question.
  - For PZT, first confirm that the returns are genuinely missing from the formulation and that the closest-range value
    holds up beyond extrapolation.
  - Also check, quickly, whether the axisymmetric solver can model the PZT disc.
- **Papers:** continue without them. Implement the converting paths from standard theory.

## Wrap remedies: checks a candidate must pass (registered before any remedy is evaluated)
A candidate passes only if every item below holds (P1 first; P2 once, when frozen):

- **R1. Causality per burst.**
  - Signal: the route's own final processed signals (each round, cut and filtered exactly as the route does, then burst).
  - Measure: the content before t_min(j) − 10 µs, summed over rounds.
  - Pass: ≤ 1e-3 of the 0–400 µs window norm at every burst frequency (50 kHz included), for every receiver and for the
    self term.
- **R2. Independent full-window check.**
  - Reference: the same A + B assembly on an 1800 µs period, in two bands:
    - 50 kHz burst band: bins 21.1–150 kHz, with fit and table mid-bins in that band only;
    - 150 kHz burst band: bins 60–260 kHz.
  - Both results get the same smooth band weight (raised cosine, flat over the burst's main lobe ± 1 sidelobe, zero at the
    band edges) and the same processing.
  - Pass: relative L2 difference < 1e-3 over 0–400 µs for every receiver (P1: all 7). The 1800 µs reference must itself
    pass R1.
- **R3. Processing consistency.**
  - Test: the Q1 test with the route's method processing (same records, signals, windows).
  - Pass: 100–300 kHz rows ≤ 1e-3. The 50 kHz residual is reported separately (P0 rule).
- **R4. Step 2 (b) insensitivity.**
  - Variants: K + 2 rounds; M = 150 µs. Any exclusion masks are recomputed for each variant (Codex).
  - Pass: ≤ 1e-3.
  - Report: the step 2 (c) convergence and (d) reciprocity values again, with reciprocity ≤ 1e-8.
- **R5. Step 3 noise test.**
  - Test: unchanged (three seeds, limit 1e-3, worst case reported).
  - If only R5 fails: per-wave order limits from the table noise floor (to be registered before use).

**Record kept:** the step 2 (a) broadband pre/tail limits (1e-4) stay recorded as failed for the H_t-periodic route. For
the remedies they are replaced by R1 and R2, per the user's new definition of the verification. The tail norm is report
only, because it can hold valid late echoes (Codex).

### Remedy (a) result: budget, report only (`wrap_a_budget.json`, plus diagnostics below)
- **R1 measure on the existing A + B spectra** (part1 step 2 npz, K_base rounds), for two processings:
  - V0: H_t applied to the bins before the synthesis (P0 as implemented).
  - V1: raw spectra, then synthesis, then the record cut, then the burst, then linear h_t. V1 is remedy (b).

  Worst over receivers and the self term:

  | | P1, 50 kHz | P1, 100 kHz | P1, 150–300 kHz | P2, 50 kHz |
  |---|---|---|---|---|
  | V0 | 4.2e-2 (main 1.1e-2) | 9.0e-3 | 1.7–2.7e-3 | 1.05e-1 |
  | V1 | 3.3e-2 (main 8.4e-3) | 9.6e-3 | 3.5–4.3e-3 | 4.5e-2 |

- **Pieces:**
  - **Map-fit products** (early inc ≤ 250 µs × all rx ≤ 450 µs; late inc × early rx): up to about 700 µs by construction.
    - The main term alone (existing method) already carries 0.7–1.1 % pre-arrival content at 50 kHz in V0.
    - Fit coefficients themselves, under a smooth band weight on an 1800 µs grid built from 116 mid-bin fits of
      existing records: low orders decay to 1e-4 by 400–500 µs. Order 15 has about 1e-3 at 700 µs and a 1e-2
      precursor before t = 0.
  - **Interaction hops:** an A0 hop of 192 mm takes 125/118/110/99/91/81/73 µs at 22/26/30/40/50/70/100 kHz.
    Recess dwell adds about 50 µs at the 1 % level at 50 kHz.
    - Rounds ≥ 3 at 50 kHz have in-window content that is entirely pre-arrival (wrapped). At P8, round 3 is larger than
      round 2.
  - **Filter tail** (burst ⊛ h_t envelope, 1e-2 / 1e-3 of the peak): 231 / 418 µs at 50 kHz, 76 / 215 µs at 100 kHz,
    ≤ 50 / ≤ 134 µs at 150–300 kHz.
    - Moving h_t after the reconstruction (V1) reduces 50 kHz from 4.2 to 3.3 % (P1) and from 10.5 to 4.5 % (P2).
    - It worsens 100–300 kHz: the main term goes from 2–4e-4 to 0.7–2e-3.
- **Diagnostic:** V1 is sensitive to the edges of the bin band (21.1 and 470 kHz), because the raw reconstruction has no
  smooth band weight.
  - Tapering both edges of the raw spectra (diagnostic only, not a processing change) cuts the P1 main-term V1
    pre-arrival content from 7.0e-3 to 1.8e-3 (P5, 50 kHz) and from 1.3e-3 to 5e-4 (P8, 100 kHz).
  - V0 is insensitive to the edge tapers.

### Remedy (b) as first defined (W4-based h_t moved after the reconstruction): FAILS R1
V1 above is exactly candidate (b), measured with the R1 definition registered in 9797470: it fails at every burst
frequency. The worst is 3.3e-2 (P1, 50 kHz), and 3.5–4.3e-3 at 150–300 kHz. R2–R5 were not run. Remedy (c) was not
started.

---
## SCOPE CHANGE (user, 2026-12-21, after seeing the 50 kHz wrap and noise results)
- **Bursts:** burst centres are now 100–300 kHz only, for the method, tests, dataset, AI and experiment. 50 kHz is dropped.
- **Record kept:** this change was made after seeing the 50 kHz results (step 2 wrap, step 3 noise, remedy (a)). Those
  results stay on record unchanged.
- **Limits:** unchanged.
- **Instructions:** wherever an instruction says 50 kHz, read 100 kHz. This includes R1, R2 and the full-window check.
- **No new simulations.** Reuse existing results.

### P1 processing rule (replaces P0 for all new comparisons; registered before any comparison)
**Band weight W5(f):**
- 0 below 25 kHz;
- raised cosine from 25 to 60 kHz: 0.5·(1 − cos(π (f − 25k)/35k));
- 1 on 60–440 kHz;
- cosine to 0 at 470 kHz (the upper edge is unchanged from W4).

**Why these edges:**
- 60 kHz keeps the 100 kHz burst's main lobe (60–140 kHz) at unit gain.
- 25 kHz is above the method's lowest bin (21.1 kHz), so the method has bins over the whole ramp. The ramp is 3.5 times
  wider than W4's (20–30 kHz), which shortens the filter tail.

**Filter h5:**
- Built with the same recipe as P0, with W5 in place of W4: minimum phase from the real cepstrum with |H| = max(W5, 1e-12);
  N = next_fast_len(8·97575); cosine taper from 1 at 300 µs to 0 at 420 µs; truncated to n_ref.
- **Direct route:** burst, then causal linear convolution with h5 (as P0).
- **Method route (remedy b):** raw bin spectra (no band weight), then the periodic synthesis on the record, then the
  burst, then causal linear convolution with h5 on the cut record (zero-padded, no wrap).
- **The same h5 is used for both routes.**
- **Burst centres:** 100, 150, 200, 250, 270, 285, 300 kHz.

### R1–R5 restated for the scope change (registered now; limits unchanged)
- **R1:** as registered, at 100–300 kHz.
- **R2:**
  - Low band: the 100 kHz burst band, bins 25–200 kHz. Higher band: the 200 kHz burst band, bins 100–320 kHz.
  - Both use a raised cosine with 15 % edges, zero at the band ends, and the same processing.
  - Limit: < 1e-3 over 0–400 µs.
  - It needs recess-table mid-bins. Those are new axisymmetric solves, which conflicts with "no new simulations". R2 is
    run only if R1 and R5 pass, and only with the user's approval of those solves.
- **R3:** Q1 consistency at 100–300 kHz, ≤ 1e-3, with P1 processing.
- **R4 and R5:** as registered, at 100–300 kHz.
- **Order:** R1 then R5 (wraparound and noise first, per the user), then R3 and R4.

### Candidate (b) with the P1 rule (h5): R1 FAILS (`wrap_b5_R1_P1.json`)
- **Worst:** 9.7e-3 at 100 kHz (P7); 3.5–4.3e-3 at 150–300 kHz (self term). Limit 1e-3.
- **h5 tail** (1e-2 / 1e-3 of the envelope peak): 93 / 136 µs at 100 kHz, ≤ 53 / ≤ 124 µs at 150–300 kHz. W4 gave
  76 / 215 µs at 100 kHz.
- **Diagnosis (report only):** the main term alone carries 1–3e-3, concentrated at 10–60 µs after the record start.
  - The raw reconstruction (no band weight, sharp bin-band edges) has an out-of-band floor of about 2 % of its peak
    before the arrivals.
  - Cutting it at t = 0 and filtering gives a start transient. Between the transient and the arrival, the in-band level
    is only 6–9e-5.
  - Tapering the raw spectra smoothly over 455–470 kHz and 21.1–25 kHz removes the transient: main-term pre-arrival
    content falls to 0.3–2.7e-4. The change in the 0–400 µs window equals the removed transient.
  - The low-edge taper alone does almost nothing; the upper edge is the cause.
- **Noise check R5** on this candidate is running, as instructed.

### Amendment P1b to the processing rule (registered before any run with it; disclosed: made after seeing the R1 failure above)
- **Why:**
  - The taper must change nothing in the final result. With W5 it would change the composite by up to 7 % of max in
    455–470 kHz.
  - So the upper edge of the band moves down by 15 kHz, making the filter exactly zero where the taper acts.
  - This targets a mechanism identified by the diagnostics. It does not tune the result to pass a limit.
  - R1 still probes the in-band pre-arrival region; nothing is muted in time.
- **Band W5b:**
  - 0 below 25 kHz;
  - raised cosine from 25 to 60 kHz;
  - 1 on 60–425 kHz;
  - cosine to 0 at 455 kHz;
  - 0 above 455 kHz.
  - The 300 kHz burst's main lobe (180–420 kHz) stays at unit gain.
- **Filter h5b:** the P0 recipe with W5b (cepstrum, eps 1e-12, taper 300–420 µs). The same h5b is used for the method and
  the direct runs.
- **Method reconstruction window R (spectra only):**
  - 0.5·(1 − cos(π (f − 20 kHz)/5 kHz)) on 21.1–25 kHz;
  - 1 on 25–455 kHz;
  - 0.5·(1 + cos(π (f − 455 kHz)/15 kHz)) on 455–470 kHz.
  - R·W5b = W5b exactly, so R is invisible in the final result except through the removed reconstruction artifacts.
  - **Check:** max |R·W5b − W5b| over the bins must be 0 (asserted in code).
- **Method route:** R × raw spectra, then the periodic synthesis on the record, then the burst, then linear h5b.
- **Direct route:** burst, then h5b.
- **Candidate (b-P1b):** checked with R1, then R5, then R3 and R4, all as registered. The limits are unchanged.

### Candidate (b-P1b): R1 FAILS (`wrap_V5b_R1_P1.json`); R5 on (b) with h5 PASSES (`wrap_b5_R5_P1.json`)
- **R1 (b-P1b):**
  - Worst 5.9e-3 at 100 kHz (P7); 1.6–2.8e-3 at 150–300 kHz (P8).
  - The main term now passes everywhere: ≤ 4.7e-4. The amendment removed the start transient.
  - All of the failure is in the interaction rounds. At P7 100 kHz, the in-window content of rounds 2–6 is entirely
    pre-arrival, i.e. wrapped.
- **R5 (b with h5):** worst 6.3e-4 (P8, 100 kHz), PASS. R5 for b-P1b is running.

### Remedy (c), causal exclusion: cannot pass R1 (evaluated on the b-P1b per-round data; no code change)
- **Valid round exclusion:**
  - The tightest valid exclusion of whole rounds is every round whose earliest possible arrival (S0 bound, rim to rim) is
    after 400 µs. K goes from 13 to 11, and R1 is unchanged: 5.9e-3 at 100 kHz.
  - At P7, rounds 2–11 have earliest arrivals of 142–393 µs, so they can't be excluded. The wrapped content is the late
    tail of rounds whose early content is genuinely in the window.
- **Path exclusion by wave type:** paths whose hops are all A0 or SH0 (≥ 48 µs per hop) are excludable only for j ≥ 7.
  Those rounds hold ≤ 1e-4.
- **Invalid comparison, for scale only:** keeping only rounds 0–2 still fails (1.3–1.4e-3). Rounds 0–1 alone give
  ≤ 1.0e-3.
- **Verdict:** (c) cannot pass. Next is (d).

### Remedy (d): exponential window on the interaction rounds (design registered before any code or run)
**Scope:**
- Rounds j ≥ 1 only. The main term and the self term's round 0 keep the b-P1b route, which passes R1 for the main term.
- No complex-frequency tables, no new simulations.
- Every factor is evaluated on the real bins, then damped through its own time response.

**Factorisation (per bin, per pairing part):**
- Round j = E_out · L^j · β0, where:
  - β0_s = S T a_s;
  - L_rs = S T G_rs S^-1 (balanced coordinates, step 1);
  - E_out = CW g / S.
- This factorisation is exact (S cancels). The self term uses the same with g_a.

**Per factor:**
1. Multiply by R (the reconstruction window). R^k · W5b = W5b, so this is exact for the final result.
2. Synthesise on the 900 µs grid (1800 points, 0.5 µs) over the time window [−150, 750) µs.
3. Multiply by e^(−σt).
4. Take the rfft back at the bins.
5. Guard: the factor's content in the first and last 50 µs of its window must be ≤ 1e-4 of its peak (every factor
   entry with a peak ≥ 1e-6 of the factor's largest entry). Otherwise the candidate is invalid as built.

**Round assembly and reconstruction:**
- Rounds are assembled per bin from the damped factors (the same iteration as assemble2).
- Their sum is synthesised on the record grid and multiplied by e^(+σt).
- It is then added to the b-P1b main-term reconstruction, followed by the burst and h5b.

**Damping:** σ = 5.0e3 /s (e^(−900σ) = 1.1e-2; the amplification at 400 µs is 7.4).

**Checks:**
- R1, then R5, then R4, then R3, as registered.
- **Extra registered check D1 (damping insensitivity):** σ = 4.0e3 /s against 5.0e3 /s must agree to ≤ 1e-3 relative L2
  over 0–400 µs for every receiver and burst.
- **R2** (1800 µs reference) needs new table mid-bin solves. It runs only with the user's approval.

### R5 on candidate b-P1b: PASS (`wrap_V5b_R5_P1.json`)
Worst 6.3e-4 (P8, 100 kHz), median about 1e-6. The 50 kHz noise failure (7.2e-3) does not recur at 100–300 kHz.

### Remedy (d): INVALID AS BUILT (registered guard fails); R1 not run
- **Implementation check:** σ = 0 reproduces the saved undamped rounds × R^(j+2) to 2e-15 (rounds 1–3). The assembly is
  correct.
- **Guard:** the registered limit is ≤ 1e-4. The result is 1.0, at L(A→B), the balanced hop operator.
  - Of the 34 283 entries with a peak ≥ 1e-6 of the largest, 77–100 % per magnitude class have guard > 1e-4.
  - Many entries spread over the whole 900 µs window.
- **Cause:** across neighbouring bins the balanced entries are not smooth.
  - For example, (out order 27, in order 0) has |L| = 1.9e-29, 9.6e-21, 1.2e-21, 1.4e-12, 2.8e-16, 4.2e-14, 5.2e-5,
    1.6e-7, … at every 40th bin.
  - This comes from the per-bin order truncation (N rule) and the table's noise floor, amplified by the balancing ratios
    |H_n|/|H_m|.
  - Such factors have no compact time response, so damping them factor by factor is not valid. Their physical products
    are smooth only because the large entries multiply small partners.
- **Possible fix:** smooth, fixed-order factors would need tables rebuilt with fixed orders and lower noise (new
  simulations), or a new smoothing method. Both are outside this remedy as registered.
- **Verdict:** (d) fails. Next is (e), a longer grid. It needs new recess-table solves at the new bins, which conflicts with
  "no new simulations". **STOP for a user decision.**

---
## User decisions 2026-12-21 (fourth round)
- **Approved:** the 1800 µs recess table over 25–320 kHz and the P1 fits for that band. "No new simulations" meant no
  new full-plate runs; recess-table solves are allowed. P1b is accepted as disclosed.
- **Cheap tests 1a and 1b on the 900 µs grid:** run them while the table builds.
- **R2:** uses the 1800 µs band and covers the 100–200 kHz bursts only. **250 and 300 kHz are not yet checked by R2**;
  they are checked after the full build.
- **Choosing the grid:**
  - Keep 900 µs if 1a or 1b passes R1, R2 and R5.
  - Otherwise measure the length needed, including the Part 2 wall paths, then choose 1200 or 1800 µs.
  - The full one-time build is approved if it takes under about 4 h.
- **PZT table:** not built. The PZT returns (0.2–0.9 %) are a known missing term in the error budget. The PZT
  confirmation is skipped for now.
- **Then Part 2:**
  - If the A–B rounds still miss 0.1 % but stay under 1 %, record a failed check and a known error, and continue.
  - The limit is not changed.
  - The wall terms need their own wraparound check.

### Started: table D40_d2_mid1800
266 mid-bins, 25.0–319.4 kHz, orders 0–34 (the same order set as D40_d2), PARDISO with 7 workers. Run by
`examples/dsm_grid1800.py`.

### Test 1a: per-round end tapers (registered before any code or run)
**Taper rule:**
- Only the two end terms of each round j (j = 0 … K_base, the main term included) are tapered: the incident-map fit
  coefficients a_s and the receiver-map fit coefficients g_m,s (the self term uses g_a).
- No cuts are made inside the chain (T, G, L untouched).
- **Causal limits** (S0 bound 5400 m/s, rim to rim, PZT edge):
  - X_inc(j) = 400 µs − j·(|c_A − c_B| − 40 mm)/5400 − min over s and over m ∈ (receivers + tx) of
    (|c_s − P_m| − 23.5 mm)/5400.
  - X_rx(j) = 400 µs − j·(|c_A − c_B| − 40 mm)/5400 − min over s of (|P_tx − c_s| − 23.5 mm)/5400.
- **Coefficient time response:** R × coefficients (R = the P1b reconstruction window), synthesised on the 900 µs grid
  (1800 points) over the window [−150, 750) µs.
- **Taper:** 1 for t ≤ X + M, then cos² to 0 over 20 µs, 0 after; then the rfft back at the bins. Both fit parts are
  tapered the same way. The safety margin M pushes the taper later than the causal limit.
- **Processing:** the b-P1b route.

**Checks:**
- **E1 (margin insensitivity):** M = 30 µs against M = 80 µs must agree to ≤ 1e-3 relative L2 over 0–400 µs for every
  receiver and burst (100–300 kHz).
- **Then:** R1 (M = 30 µs). If R1 passes, R5, then R2 (100–200 kHz), then R4.

### Test 1b: order limit that varies smoothly with frequency (registered before any code or run)
- **Finding (from the table, no run):** D40_d2 keeps all 35 orders at every bin (nT = 34 everywhere), so there is no
  per-bin truncation. The jumps come from the table's noise floor: max |T_n|/max |T| < 1e-10 from n = 13 (21 kHz) up to
  n = 34 (400 kHz). Balancing (|H_n|/|H_m|) amplifies it.
  - The order of the last entry ≥ 1e-6 relative follows n6 ≈ 1.21·k_A0·a + 4.9 (a = 20 mm), within one order.
- **Rule:** T_n(f) → w_n(f)·T_n(f), with:
  - w_n(f) = ½ erfc((n − n_c(f))/1.0);
  - n_c(f) = 1.21·k_A0(f)·0.020 + 6.4 (1.5 orders beyond n6).
  - The rule is applied to the main term and all rounds.
- **E2 (accuracy guard):** the main term (round 0) with w must agree with the main term without w to ≤ 1e-3 relative L2
  over 0–400 µs, every receiver and burst. Otherwise the rule changes the physics, and 1b is invalid.
- **Then:** R1. If R1 passes, R5, R2 and R4.

**Combination 1a + 1b:** run only if neither 1a nor 1b passes R1 alone, with the same checks.

### Table D40_d2_mid1800: done
- **Build:** 1210 s, 266 bins × 35 orders, max solver residual 2.8e-11, 2 fallbacks, no non-finite propagating entries.
- **Consistency:** a cubic-spline interpolation of D40_d2 to the mid-bins agrees with the solved values to 1e-5–2e-3 of
  max |T| (orders 0, 3, 8, 15; A0A0, S0S0, SH0←S0).
  - The exception is order 0 SH0←S0, which is zero by symmetry and noise in both tables.

### Test 1a: FAILS (`test1a_P1.json`)
- **E1 (margin insensitivity):** 2.57 (P6, 285 kHz). The limit was 1e-3.
- **R1 (M = 30 µs):** 6.3 at 100 kHz; 0.06–2.0 at 150–300 kHz.
- **Implementation check:** with the tapers moved beyond the window, the code reproduces the untapered main term × R² to
  2e-9, so the code is correct.
- **Cause:** in this normalisation the fit coefficients are not field-like time functions.
  - Above order 10 they are large (A at site A: 3.9 at n = 10 against 7e-5 at n = 0) and enter only through
    cancellations with tiny T_n.
  - The fit's order limit N(f) steps up with frequency (A0: 16 at 21 kHz up to 52 at 470 kHz), so they jump between
    bins.
  - 4–29 % of their peak lies beyond 500 µs.
  - Tapering them in time destroys those cancellations.
- **Valid alternative (not cheap):** taper the map records in time and refit for each round's limit. That is about 1 h of
  fitting per distinct limit, for about 14 limits per transmitter.

### Test 1b: E2 PASSES, R1 FAILS, unchanged (`test1b_P1.json`)
- **E2:** 2.9e-5 (P8, 100 kHz). The order weight does not change the physics.
- **R1:** 5.9e-3 (100 kHz), 1.6–2.8e-3 (150–300 kHz), identical to b-P1b to the printed digits. The main term is
  ≤ 4.7e-4.
- **Answer to the user's question:** the late tail of the A–B rounds is **real** content beyond 900 µs. It is not an
  artefact of bin-to-bin jumps.

### Combination 1a + 1b: run as registered (neither passed R1 alone)
- **Checks:** E1 (M = 30 against 80 µs) and R1.
- **E2:** compared against the untapered, unweighted main term (the saved b-P1b spectra). This is stricter than a tapered
  baseline and was fixed in code before the run.
- **Why it could work:** the order weight sets T_n to zero exactly in the high orders where the fit coefficients are not
  compact, which is the cause of the 1a failure.

### Combination 1a + 1b: FAILS (`test1ab_P1.json`)
- **Results:** E1 2.57, R1 6.3 (100 kHz), identical to 1a. E2 is 1.4e6: the tapered main term is wrong by orders of
  magnitude.
- **Cause:** the order weight cannot repair 1a. Coefficient-domain factors (a_n, g_n, normalised by J_n) are not
  time-limited fields at any order where the normalisation is large, so tapering them in time is invalid.
- **What a valid 1a would need:** tapers on field-like quantities, i.e. the map records, followed by refits.

**Outcome of 1a and 1b:** neither passes R1, so the 900 µs grid is not kept for the interaction. Next: measure the length
needed (A–B from the 1800 µs reference, plus a kinematic bound for the Part 2 wall paths), then choose 1200 or 1800 µs.

### Diagnostic (report only): which coefficients are time-compact (P1, recess B, 900 µs grid, R window)
Energy fraction beyond 550 µs (and before −20 µs), worst bin over families and waves.

| order n | incident a_n (fit) | scattered b_n = T a_n |
|---|---|---|
| 0 / 2 / 5 | 1e-6 / 3e-6 / 8e-6 | 3e-5 / 6e-5 / 2e-4 |
| 8 / 11 / 14 | 1.3e-2 / 3.1e-2 / 6.5e-2 | 9e-5 / 2e-5 / 5e-5 |
| 18 / 22 / 26 | 9.4e-2 / 5.1e-2 / 5.7e-2 | 7e-5 / 4e-4 / 2e-4 |
| 30 | 2.6e-2 | 0.21 (norm 1.4e-8 against 2e-4 at n = 0; negligible) |

- The incident coefficients are not field-like above n ≈ 8. They are normalised by J_n(kr), so their size and time
  spread grow with the order, which is why 1a failed.
- The scattered coefficients are compact at every order that matters. This is necessary for a time window on b (the
  existing wall method's Π, 'b_only') to be valid, but **not sufficient** (Codex). Compact tails before translation do
  not bound the error after the return operator and the receiver pairing. The earlier P1 A → B test with an outgoing
  cut alone gave a coefficient ratio of 8.8e8 against 0.18 without it.
- **Consequence:** any Π used in Part 2 is tested directly. Cut against uncut, after the actual wall operator, the
  rescattering and the receiver pairing, in the 0–400 µs window (registered with Part 2).

### R2 on the 1800 µs band: definition details (registered before it runs; Codex review after f232021)
- **Reference:** the A + B rounds (b-P1b spectra, K = 13 for P1) on the 1800 µs grid. These are the 900 µs bins plus
  the 266 mid-bins in 25–320 kHz, from mid-bin fits (stored with their frequency vector) and the D40_d2_mid1800 table.
  Synthesis is on the 1800 µs period.
- **Processing:** both grids use the same raised-cosine band weight (15 % edges) and the same processing, synthesis →
  5-cycle bursts → h5b.
  - Band 1: 25–200 kHz, bursts 100 and 150 kHz.
  - Band 2: 100–320 kHz, bursts 150 and 200 kHz.
- **Fold check (Codex):** raw synthesis per round, before any cropping, burst, filter or self-term convolution.
  - x900(t) = x1800(t) + x1800(t + 900 µs) must hold to round-off. Checked on the P7 main part and the self term.
  - The folded half x1800(t + 900 µs) after processing (P7 100 kHz and all others) is reported as the measured 900 µs
    fold.
- **R1 of the reference:** every receiver and the self term. Per round j, the content before t_min(j) − 10 µs, summed
  over rounds, relative to the 0–400 µs norm of the all-round signal. The self term is on ts with the tx → tx limits. The
  band weight replaces R, because the reference exists only in the band.
- **Pass:** R2 < 1e-3 for every receiver and burst, AND the reference passes R1 (≤ 1e-3, finite, complete).
  - A failed reference is reported as a failed reference, not as a disagreement.
  - 250–300 kHz are not covered by either band and are checked after the full build.
- **Reported, not registered:** the reference content in [1200, 1600] µs after processing, an estimate of what a
  1200 µs period would fold into the window. It assumes no content beyond 1800 µs and approximates the self-term
  convolution at the segment start.

### R2 on the 1800 µs band: FAILS, and the reference fails R1 (`grid1800_R2_P1.json`)
- **Fold check (Codex):** x900(t) = x1800(t) + x1800(t + 900 µs) holds to 1.9e-13 (band 1) and 4.3e-13 (band 2). The
  normalisation and synthesis are consistent.

| band | R2 worst | R1 of the reference, worst | folded half (900 µs), worst | estimate for 1200 µs, worst |
|---|---|---|---|---|
| 1 (25–200 kHz; 100, 150 kHz bursts) | 6.2e-2 (P5, 150) | 6.6e-2 (P5, 150) | 6.2e-2 | 5.9e-2 |
| 2 (100–320 kHz; 150, 200 kHz bursts) | 2.5e-3 | 3.0e-3 (P2, 200) | 2.5e-3 | 1.2e-3 |

- **P7 at 100 kHz (Codex):** folded half 4.6e-3, reference R1 7.5e-3.
- **Band 1 is confounded by its own registered band choice (disclosed; the limits are not changed).**
  - Its upper edge (174–200 kHz) lies inside the 150 kHz burst's main lobe (about 90–210 kHz).
  - Diagnostic on the 900 µs grid, same rounds, 150 kHz:

    | weight | P5 R1 | P7 R1 |
    |---|---|---|
    | flat R window | 1.5e-3 | 1.4e-3 |
    | band-1 weight | 8.7e-2 | 2.7e-2 |
    | 25–260 kHz weight | 7.3e-3 | 6.9e-3 |

  - Almost all of it is in round 0, the main term, which has no interaction. A zero-phase band edge inside the burst's
    main lobe smears content ahead of the arrival. This is an artifact of the test weight, not wrap.
  - Band 2's lower edge (100–133 kHz) also cuts the 150 kHz lobe, less strongly.
- **Clean rows** (200 kHz burst, main lobe inside band 2's flat part) still show real late A–B content:
  - P8: folded half 1.6e-3, content at 1200–1600 µs about 1.2e-3;
  - P5: 1.1e-3 and 0.8e-3;
  - P2: 1.2e-3 and 1.1e-3.

### Grid choice (user rule, fourth round, item 3)
- **900 µs is not kept:** neither 1a nor 1b passes R1.
- **Measured length needed:**
  - **A–B rounds:** content beyond 900 µs and beyond 1200 µs is at the 1e-3 level in the clean rows. A 1200 µs period
    would fold about 1.2e-3 into the window, above the 1e-3 limit.
  - **Wall paths of Part 2:**
    - The path set reaching the window is S0/SH0 with D ≤ 2.2 m (slowest leg SH0, about 3130 m/s: up to 703 µs) and A0
      with τ ≤ 464 µs.
    - With b windowed at 420 µs, wall output reaches about 420 + 20 + 703 ≈ 1145 µs, plus tails. That needs a period
      above about 1250 µs without splitting b into time parts.
    - Without Π, the late content grows by up to about 350–700 µs per round over K_w = 7 rounds, which no fixed
      period contains. Π is tested directly in W1.
- **Choice: 1800 µs.**
  - Build: 807 frequencies, 21.1–468.9 kHz = the 404 bins of 900 µs + 266 mid-bins (done) + 137 mid-bins (band b:
    21.7–23.9 kHz and 320.6–468.3 kHz).
  - Cost: table band b about 11 min; P1 fits band b about 32 min; P2 fits, both bands, about 1.5 h (needed only for the
    holdout); edge tables about 10 min.

    Total about 2.3 h, under the approved ~4 h.
  - The Part 2 wall build (about 2 h on 6 workers) is separate.
- **After the full build:**
  - **R1 on the 1800 µs grid with the flat R window**, all bursts 100–300 kHz, every receiver and the self term. It has
    no band-edge confound.
  - **R2 for all bursts**, 900 µs against 1800 µs with the same R window. This is the deferred check of 250 and
    300 kHz.
  - If the A–B rounds still miss 1e-3 but stay below 1 %, this is recorded as a failed check and a known error, and
    work continues (user decision).

## Part 2. Ray wall correction for recess B (registered before any Part 2 comparison runs)

**Case and data**
- Single recess B (D40, d 2, at (300, 150) mm) on the 500 mm plate.
- Transmitter P1 for all development and diagnostic decisions. P2 is the holdout, run once after the implementation
  is frozen.
- All 7 receivers per transmitter. Bursts 100, 150, 200, 250, 270, 285, 300 kHz.
- Direct reference: Stage 3 single_<tx> − healthy_<tx>_map impulse records, through the P1b direct route (burst → h5b).
- Method route: R × spectra → synthesis on the grid period → burst → h5b.

**Grid:** 1800 µs (grid choice above): 807 frequencies, 21.1–468.9 kHz.
- Wall parts are built at every frequency.
- Until the band-b inputs exist, no comparison is run. The six-frequency early check uses bins shared with the 900 µs
  grid.
- Disk: the wall parts are about 1–1.7 GB (complex128). C: is checked before the build; the ≥ 10 GB rule holds, or the
  build is not started.

**Method (examples/dsm_rw_walls.py, rw-walls-1; examples/dsm_rw_assemble.py, rw-assemble-1)**
- **Wall operator M = Σ parts**, built per frequency for B → B and cached by part.
  - **'one', straight edges:** one-axis image paths, the existing method (dsm_walls2 spectral integral with legs, guards
    G1/G2). Edge reflection tables tabulate2 at the frequency, as edge3.
  - **'cray', type-keeping corner chains:** exact image solution (Graf) × product of edge reflections at the ray
    (dsm_walls3).
  - **'cconv', converting S0 ↔ SH0 corner chains:** modal pencil (traxis/dsm_pencil.py, pencil-stationary-1), fully
    propagating chains only. Uniform Fresnel / endpoint treatment at order switches, as specified in the module.
- **Path selection (one part, no time split):**
  - S0/SH0 initial types: every image path with D ≤ D_s = 2.20 m (fixed set at all frequencies).
  - A0: weight w(τ), τ = D / c_g,A0(f), 1 for τ ≤ 404 µs, cos² to 0 at 464 µs.
- **Rounds:**
  - b⁰ = T a.
  - aʲ = M bʲ⁻¹, bʲ = T aʲ for j = 1 .. K_w.
  - K_w is the largest j whose earliest arrival (S0 bound, rim to rim, PZT radius: tx → B, j × (B → nearest edge → B),
    B → m) is ≤ 410 µs at some receiver. K_w = 7 for P1.
- **Received signal:** main term (early/late pairing, as before) + Σⱼ pair(bʲ, g_m), with g_m both fit parts. Self term
  likewise.
- **Π (time window on b⁰ and every bʲ; keep [−40, 420] µs with 20 µs cos² tapers):** used only if check W1 below passes.
  Otherwise rounds run uncut and the wrap checks decide.

**Pencil compatibility (development record, before registration; not pass/fail)**
- With R = identity, pencil against the exact image (Graf), all B → B one-axis and corner paths to 1.1 m, source orders
  ≤ 10:
  - one-axis: 1/(8 kD), i.e. 4e-4 to 2.6e-3 at 100 kHz and 1.5e-4 to 1.3e-3 at 300 kHz;
  - corners (stationary point on an order switch): ≤ 9e-3.

  Normalisation, phase convention and spreading are therefore consistent with the cylindrical matrices.
- With the real edge R, pencil against the exact one-axis spectral integral, single edge:
  - 1–7 % at 100 kHz and 0.7–2 % at 240 kHz, for converting and type-keeping chains alike. This is the angle
    dependence of R across the Fresnel zone, the same error as image × R(ray).
  - Double conversion at near-normal incidence (parallel edges): 10–98 % of a small term (≤ 0.1 of the single-edge
    size).
- At 240 kHz, 74 % of the converting-corner magnitude comes from stationary points within 2 widths of a critical-angle
  end. The dominant B → B corner rays meet the right edge at about 37°, against an SH0 → S0 critical angle of 35.5°.
  The leading-order pencil is not reliable there. This is a known limitation, quantified by the comparison below.
- Corner diffraction and edge waves around corners are not modelled. The papers were not available.

**Checks (in this order)**
1. **Six-frequency early check** (25.6, 35.6, 50, 100, 240, 400 kHz):
   - K1, guards: zero G1/G2 errors in every build;
   - finite parts;
   - per-part timing and memory;
   - the converting near-end fraction.

   Stop before the full build if K1 fails or any part is non-finite.
2. **Full build** at every frequency of the grid, with per-part timing.
3. **W1, Π test (Codex):**
   - First bounce (K_w = 1) and two bounces (K_w = 2), cut against uncut.
   - Compared after the wall operator, the rescattering and the receiver pairing, as processed receiver signals in
     0–400 µs.
   - Limit: relative L2 ≤ 1e-3 for every receiver and burst.
   - Pass → Π is used. Fail → rounds uncut.
4. **W2, wall wraparound check (own):**
   - Per wall round j and receiver, the content before wall_tmin(j) − 10 µs, summed over rounds, relative to the
     0–400 µs norm of the all-round wall signal. Limit ≤ 1e-3.
   - Also: the raw synthesized wall signal (all rounds) in the last 300 µs of the period, relative to its peak. Limit
     ≤ 1e-4 (nothing reaches the fold).
5. **K5 (amendment 2 criterion, adapted to bounded rounds):**
   - Report ‖bʲ‖ / ‖b⁰‖ per round.
   - Pass: the last round's received contribution ≤ 1e-3 of the all-round wall signal in 0–400 µs, for every receiver
     and burst.
6. **K6 (causality):**
   - Kernel = every entry of M (orders ≤ nT), × R, on the grid period.
   - Energy before t_min = 0.230 m / 5400 m/s − 10 µs, against the total.
   - Limit ≤ 1e-4, for the sum of parts and for each part.
7. **Cumulative comparison (P1, on the 1800 µs grid):**
   - a: no wall; b: + 'one'; c: + 'cray'; d: + 'cconv' (all with K_w rounds); e: d with the first bounce only, against
     d full.
   - Reported per cumulative window (150–400 µs), per 50 µs slice, per pair and frequency. Counting rule as second
     hits: F ≥ 0.10 (cumulative) / 0.02 (slice), and norm ≥ 1 % of the max per transmitter and burst.
   - **Pass (variant d):** every counted row at [0, 400 µs] has envelope ≤ 1e-2 and phase ≤ 5e-3 periods.
8. **Negative control:**
   - Variant d with the wall part built for B shifted +10 mm in x. The main term and maps are unchanged.
   - Must clearly fail: median envelope of the counted [0, 400 µs] rows > 1e-2, and worst ≥ 5e-2.
   - If it does not clearly fail, the comparison cannot separate a correct wall term from a wrong one, and is reported
     as inconclusive.
9. **P2 holdout:** after the implementation is frozen, P2 once, with the same pass rule. A P2 failure after a P1 pass
   is a STOP.

**Known missing terms (error budget):**
- PZT returns 0.2–0.9 % (user decision: not built);
- corner diffraction;
- pencil accuracy near critical angles;
- the A–B rounds (not in this single-B test).

**Part 2 addendum, before any Part 2 check has run (Codex review 22:01): pencil code risks fixed → pencil-stationary-2.**
- **Problem: a stationary point exactly on a sample, or on an order-switch end.**
  - The root search used a half-open bracket.
  - The Newton/bisection safeguard moved off a root that was exactly on a sample.
  - The endpoint term divided by Φ' = 0.
- **Test against exact Fresnel integrals.**
  - Setup: quadratic phase, a run split at a switch. Each half was compared with its exact half-line integral, and the
    sum with the full Gaussian.
  - Before the fix:
    - a root exactly on the switch gave NaN;
    - roots 1e-12 from the switch gave 1e-6 errors.
  - After the fix, every case agrees to ≤ 1e-13: exactly on the switch, on an interior sample, ±1e-12, ±0.3 widths
    and 3 widths away.
  - Rule now used: a root exactly on a switch end counts half (H(0) = 1/2) and its Tail is 0. Duplicate roots from
    adjacent monotone pieces are removed.
- **Regression.** The 48 pencil-vs-exact-image cases (R = identity, 100/300 kHz) are unchanged to every printed digit.
- **Guards.** The WallPaths2 guards G1/G2 now run on the pencil's chain propagation. Before, they were switched off
  there.
  - Full B → B wall parts at 240 kHz: G1 max 1.0000095, G2 max 0.99990, no violation.
  - The converting part changes by 3.4e-6 (relative); the other parts are unchanged to 3e-14.
- **Fit cache.**
  - All 18 P1 mid-band fits were checked: frequency vector = D40_d2_mid1800 table frequencies (difference 0.0), shape
    (266, 2, 65, 2, 3), finite.
  - The originals were re-saved in place with the added `_freqs` key; no copies were kept (disclosed).
  - Independent consistency: R2 in band 2 agrees with the 900 µs result to 2.5e-3. Fits assigned to the wrong
    frequencies would give O(1).

**Part 2 implementation details (fixed before W1/W2/K5/K6 run; the limits are unchanged)**
- **W1 normalisation:** ‖y_cut − y_uncut‖ / ‖y_uncut‖ in 0–400 µs.
  - y is the processed wall-round contribution only, summed over rounds and including its self-term subtraction.
  - This is stricter than normalising by the full received signal. The main term is identical in both.
- **K6 pre-arrival region:**
  - [0, t_min) with t_min = 0.230 m / 5400 m/s − 10 µs, plus, on the periodic grid, the negative times
    [P − 200 µs, P).
  - Judged on this stricter region. The literal [0, t_min) fraction is also reported.
  - Fraction = summed over all kernel entries; the worst significant entry (energy ≥ 1e-3 of the largest) is also
    reported.
- **W2 raw end check:** the R-weighted wall signal (all rounds, receiver main part) on the full period. The max |x| in
  the last 300 µs divided by the max |x| overall.

### Part 2 check 1, six-frequency early check: PASSES (`part2_six_bin_check.json`)
- Frequencies: 25.6, 35.6, 50, 100, 240 and 400 kHz on the 1800 µs grid, B → B, 16 one-axis + 42 corner paths.
- **Guards:** no G1/G2 violation (G1 max 1.000036, G2 max 0.99990). Every part is finite.
- **Time:** 34–85 s per frequency, one thread.
  - Converting corners (pencil) take 28–47 s.
  - One-axis paths take 4–31 s; this part grows with the order count nT (11 → 33).
- **Memory:** about 0.12 GB RSS.
- **Converting-corner magnitude near critical-angle ends** (stationary point < 2 widths from a non-switch end):
  0.84 / 0.83 / 0.81 / 0.78 / 0.74 / 0.68 of the low-order total. This is the registered known limitation; the
  cumulative comparison (variant d vs c) quantifies it.
- **Full build projection:** about 807 × 50 s ≈ 11 CPU-h, so about 2 h on 6 workers. Disk about 1 GB.

### State at pause (2026-12-22, user asked to stop after the band-b fits)
**Done**
- 1800 µs inputs for P1: table band b (137 mid-bins, 694 s, residual ≤ 9.9e-11, 1 fallback).
- P1 fits for band b: 18 files, frequency-stamped and checked.
- Edge tables at all 807 frequencies.
- Six-frequency wall check (passes).

**Not yet run, in order**
1. Band-b A–B assembly, then the full-grid A–B R1/R2 re-check, all bursts 100–300 kHz:

   `python -m examples.dsm_grid1800 assemble P1 --band b`, then `python -m examples.dsm_grid1800 full P1`

2. Full wall build, about 2 h on 6 workers. The six check frequencies are cached.

   `python -m examples.dsm_rw_walls build g1800 B B --workers 6`

3. W1 → W2/K5 → K6 → cumulative comparison a–e → negative control (B +10 mm: needs shifted wall parts and the shifted-B
   fits on the 1800 µs grid) → P2 mid-band fits (both bands) and the P2 holdout.

### Full 1800 µs grid, A–B rounds re-check (`grid1800_full_P1.json`; 807 bins, flat R window, K = 13)
- **R1 on the 1800 µs grid: PASSES.**
  - Worst 3.35e-4 (P8, 100 kHz; rounds 0/1/2 give 2e-4 / 9e-5 / 1e-5).
  - Per burst 100…300 kHz: 3.3e-4, 1.7e-4, 1.1e-4, 1.2e-4, 1.1e-4, 1.1e-4, 1.0e-4.
  - All receivers and the self term. The A–B interaction rounds now meet the 1e-3 limit on the chosen grid.
- **R2, 900 vs 1800 µs with the same R: FAILS.**
  - Worst 2.49e-3 at 100 kHz.
  - Per burst 100…300 kHz: 2.5e-3, 1.1e-3, 8.0e-4, 7.8e-4, 9.2e-4, 1.0e-3, 1.1e-3.
  - R2 equals the folded half to 12 digits: the whole difference is the 900 µs wrap. The 900 µs grid is not used.
- **250 and 300 kHz** are now checked; this was deferred earlier. R1 passes; R2 fails, as above.
- **Correction to the grid-choice note.**
  - The 1200 µs estimate with the flat window is ≤ 5.8e-4 (100 kHz), 3.3e-4 (150) and ≤ 1.8e-4 above that. The
    earlier 1.2e-3 came from the confounded band weight.
  - So the A–B hops alone would allow 1200 µs. The wall paths of Part 2 need more than about 1250 µs (single part,
    D_s 2.2 m), so the choice stays 1800 µs, as the user's rule requires ("including the wall paths").

### Part 2 results, P1 (registered checks; `part2_*.json`). STOP: the multi-round wall series is invalid
**Full build (check 2):**
- 807 frequencies in 8917 s on 6 workers, 14.9 CPU-h:
  - one 4.0 h;
  - cray 0.65 h;
  - cconv 9.7 h.
- G1 ≤ 1.00031, G2 ≤ 0.99990, all finite, 976 MB.
- Near-critical fraction of the converting corners: 0.64–0.84.

**W1, Π cut vs uncut: FAILS (worst 262; K1 P8 100 kHz 137).**
- Cause: Π mixes frequencies in each order. High-order content from high frequencies leaks into the 20–60 kHz bins,
  where the radiation weight of those orders is huge. Round-1 received spectrum at 20–30 kHz: 31 cut against 3.7e-4
  uncut.
- This is the same instability as Codex's earlier A → B outgoing-cut result. By the registration, the rounds run
  uncut.

**W2, wall wrap: FAILS.**
- Pre-arrival content summed over rounds is up to 8.3 × the in-window wall signal.
- Raw wall signal in the last 300 µs of the period: 0.54–0.95 of its peak.

**K5, last round: FAILS** (round 7 is up to 2.4 × the all-round wall signal).

**K6, kernel causality: FAILS.**

| part | pre-arrival energy fraction |
|---|---|
| one | 0.47 |
| cray | 2.7e-3 |
| cconv | 5.3e-3 |
| sum | 0.47 |

- The 'one' figure is dominated by 16 entries at the table's top S0 orders (n = 10–12) at 21–26 kHz, |M| up to 1.8e8:
  orders above kD, where the cylindrical basis grows like a Hankel function.
- Entries with max(m, n) ≥ 9 hold 1 − 3e-9 of the energy. This matches the Stage 5 amendment-3 finding (one-axis
  kernels non-causal at orders 9+).

**Round operator** (diagnostic): spectral radius of T·M per frequency, B → B.

| frequency (kHz) | 25 | 40 | 60 | 100 | 150 | 200 | 300 | 400 |
|---|---|---|---|---|---|---|---|---|
| spectral radius | 0.50 | 0.72 | 0.49 | 0.97 | 1.31 | 1.07 | 1.08 | 1.73 |

- Above 1 comes from orders ≥ 8. The straight-edge part alone already exceeds 1 (1.29 at 150 kHz, 1.74 at 400 kHz).
- The frequency-domain round series diverges, and the late tails of the rounds wrap into the window.

**Per-round causality** (diagnostic), pre-arrival content (< wall_tmin(j) − 10 µs) relative to ‖round 1‖ in 0–400 µs:

| round | median | worst |
|---|---|---|
| 1 | 4.8e-3 | 2.1e-2 |
| 2 | 0.13 | 0.44 |
| 3 | 0.83 | 5.9 |

Round 2's in-window content (median 0.16 of round 1) is mostly spurious; round 3's is entirely spurious.

**Cumulative comparison, P1, [0, 400 µs], 48 counted rows. Pass: envelope ≤ 1e-2 and phase ≤ 5e-3 periods.**

| variant | passed | worst env | median env | worst phase |
|---|---|---|---|---|
| a, no walls | 0 | 0.149 | 0.086 | 0.026 |
| b, + one (K_w = 7) | 0 | 0.709 | 0.169 | 0.116 |
| c, + cray (K_w = 7) | 0 | 0.936 | 0.197 | 0.127 |
| d, + cconv (K_w = 7) | 0 | 0.892 | 0.214 | 0.125 |
| **e, d with the first bounce only** | **20** | **0.022** | **0.011** | **0.0046** |

- **Variant e** by cumulative window:

  | window (µs) | passed / counted | worst env |
  |---|---|---|
  | 0–200 | 15/15 | 0.008 |
  | 0–250 | 24/24 | 0.005 |
  | 0–300 | 41/42 | 0.012 |
  | 0–350 | 34/44 | 0.019 |
  | 0–400 | 20/48 | 0.022 |

  - Worst per burst at 400 µs: 1.3–2.2 %.
  - Slices 300–350 and 350–400 µs: worst 4.5 % and 4.3 %.
- **Diagnostic, not registered.**
  - First bounce by part, worst / median at 400 µs:

    | first bounce with | worst | median | rows passed |
    |---|---|---|---|
    | one only | 5.7 % | 2.5 % | 6/48 |
    | one + cray | 4.6 % | 1.8 % | 9/48 |
    | one + cray + cconv (= e) | 2.2 % | 1.1 % | 20/48 |

  - Two rounds: worst 3.3 %; at 300 µs only 4/42 rows pass. Three rounds: worst 24 %.
- **Verdict: variant d FAILS.** Its numbers are also invalid by W2/K5/K6 (wrap and acausal content dominate).
  - Variant e is the useful result: the first-bounce wall correction removes most of the wall error (worst 14.9 % → 2.2 %).
  - But e does not meet 1 % after 300 µs, and its round 1 is not fully causal (W2 for round 1 alone: 2e-2).

**Not run:**
- **Negative control** (B + 10 mm, 807 more wall builds, about 1 GB).
  - C: is at 10 GB free, the minimum; the other system's files grew by about 3 GB during the build.
  - It is registered against variant d, which already fails.
- **P2 holdout:** P1 did not pass, and nothing is frozen.

**Stop reason:** user rules "a big new method is needed" and "anything could make results invalid".
- The round series needs a causal, wrap-free formulation of the wall rounds. Coefficient-domain windows (Π) are
  unstable, and the frequency-domain series diverges (spectral radius > 1).
- Candidate routes, not started:
  - (i) first bounce only, plus a separately tabulated second-bounce term built from paths arriving inside the window
    (the user's "keep only paths arriving inside the window", applied per round with a path-delay budget);
  - (ii) order-limited wall operator for rounds ≥ 2 (rho < 1 for n ≤ 5–8), which needs its own error budget;
  - (iii) time-domain round assembly by explicit path delays.

## Part 2b, user decision 2026-12-22: variant e (first wall bounce only). Registration (before any run)
- Later bounces are on hold. This decision overrides "P2 needs a pass on P1" and the 2 h rule for the control build.
- No new full-plate simulations. Previous implementations are kept. Variant e = all three wall parts, K_w = 1, no Π.

**A1, order masks (on the cached wall matrices M only; T, the fits and the main term are unchanged)**
- **Mask.** w_i(n; f) = 1 for n ≤ N0 = k_i(f)·a + margin. Then cos² to 0 over 3 orders: w = cos²(π/2·(n − N0)/3) for
  N0 < n < N0 + 3, and 0 beyond.
  - a = 0.020 m (the D40 recess radius); k_i is the real wavenumber of type i (S0, A0, SH0) at f.
  - Applied as M'[m,·,i; n,·,j] = w_i(m)·M·w_j(n), so both the output and input orders are masked.
- **Margins:** 0, 1, 2, 3, 4, 6, 8 and 10, plus the unmasked M. Roll-off sensitivity: 2 and 4 orders at the chosen
  margin.
- **Convergence metric.** y_M is the processed variant-e wall term (round 1, including its self-term subtraction) per
  receiver and burst, in 0–400 µs. Δ(M → M') = max over rows of ‖y_M − y_M'‖ / ‖y_M'‖.
- **Selection rule:** the smallest margin M with Δ ≤ 1e-2 against each of the next two larger margins.
  - The direct run is not used; causality is reported but not used on its own.
  - If no margin qualifies, or the table's cached orders cap the mask (N0 + 3 > nT(f)), this is reported as "cached
    orders too few", by type and frequency.
- **Acausal content versus filter pre-ringing**, per row:
  - Measured: content of round 1 before wall_tmin(1) − 10 µs, relative to ‖round 1‖ in 0–400 µs.
  - Pre-ringing floor: the same fraction for a unit delay at τ = wall_tmin(1) put through the identical chain (R →
    synthesis → burst → h5b). This is an upper bound for later arrivals.
  - Excess = measured − floor.
- **Freeze:** variant e with the selected mask. Then P1 is compared with the direct run under the A4 verdicts.

**A2, negative control (variant e, same masks and processing; wall part built for B at (310, 150) mm; main term and fits
unchanged).** It counts as clearly failing only if all three hold on P1, [0, 400 µs], counted rows:
1. ≥ 80 % of counted rows fail the 1 % / 0.005-period limit;
2. the control's median envelope error ≥ 3 × the frozen-e median;
3. the control's worst envelope error ≥ 2 × the frozen-e worst.

Otherwise the result is "control not clearly failing", which is a STOP.

**A3, P2 once** on the frozen version.
- Inputs: the 900 µs P2 fits (cached); the mid-bin receiver fits at B reused where they exist (P3–P8); only the missing
  recess-B mid-bin fits computed (tx P2 V/Q, receiver P1). Recess A is skipped.
- Wall parts are B → B, independent of the transmitter.

**A4, verdicts** (P1 and P2 separately; counted rows by the second-hits rule).
- **1 % test (unchanged):** every counted row at [0, 400 µs] has envelope ≤ 1e-2 and phase ≤ 5e-3 periods.
- **Training grade:** worst envelope ≤ 5e-2 and worst phase ≤ 1e-2 periods over the counted rows at [0, 400 µs].
  - Spot B only. It is not a pass of the 1 % test.
  - STOP if P2 is not training grade.
- **Also reported per row, [0, 400 µs], processed signals:**
  - raw waveform error ‖y − s‖/‖s‖;
  - amplitude error (max env y − max env s)/max env s;
  - arrival-time difference: cross-correlation lag within ±1/fc, parabolic sub-sample, in µs and in periods;
  - correlation coefficient.

### A1 result (`part2b_A1_sweep_P1.json`): margin 4 selected; variant e FROZEN
**Convergence** (processed first-bounce wall term, worst row; Δ to the next two margins / Δ to unmasked):

| margin | Δ to next two | Δ to unmasked |
|---|---|---|
| 0 | 0.34, 0.40 | 0.40 |
| 1 | 0.095, 0.11 | 0.11 |
| 2 | 0.032, 0.039 | 0.038 |
| 3 | 9.3e-3, 1.1e-2 | 1.1e-2 |
| 4 | 4.2e-3, 4.2e-3 | 4.2e-3 |
| 6 | 5.2e-4, 5.1e-4 | 5.1e-4 |
| 8 | 3.4e-5 | 4.4e-5 |
| 10 | — | 1.1e-5 |

- The rule selects **margin 4**.
- Roll-off sensitivity at margin 4: 2 orders 3.1e-3, 4 orders 1.5e-3.
- Real scattering is not removed: the unmasked result differs from margin 4 by 4.2e-3, and the margins converge
  smoothly to it.
- **Cached orders:** margin 4 is never capped by the table's nT. At margins 6, 8 and 10, A0 is capped at 10 %, 41 %
  and 96 % of frequencies (S0 0 / 1 / 8 %, SH0 0 / 3 / 13 %). So the evidence above margin 6 is partly order-limited.

**Acausal content vs filter pre-ringing** (round 1, before wall_tmin(1) − 10 µs, relative to the round-1 norm):
- Measured: worst 2.08e-2, median 6.65e-3, at margin 4. It is essentially unchanged by the mask (unmasked 2.08e-2;
  margin 0: 1.58e-2).
- Pre-ringing floor: worst 2.4e-3. Excess acausal content: worst 2.0e-2.

**Source** (diagnostics only, nothing chosen from them):
- **By part** (worst rows):
  - straight edges 'one': 0.95–2.0e-2;
  - converting corners: 4–12e-3;
  - type-keeping corners: ≤ 4e-4.
- **Not wraparound of the incident fit tail:** cutting b⁰ after 420 µs changes the result by 1.5e-3 and leaves the
  pre-arrival content unchanged.
- **K6 on the masked kernels** (`part2b_K6_masked_m4_diag.json`), energy before arrival:

  | part | unmasked | masked |
  |---|---|---|
  | one | 0.47 | 3.0e-3 |
  | cray | — | 1e-5 |
  | cconv | — | 1.8e-4 |
  | sum | — | 1.3e-3 |

- The remaining acausal content is in the existing one-axis straight-edge method at low orders. It is a known error of
  e and is not tuned away.

**FROZEN e:**
- margin 4, roll-off 3, all three parts, K_w = 1, no Π;
- code `examples/dsm_rw_e.py` (FROZEN, rw-e-1), walls rw-walls-1, pencil-stationary-2, 1800 µs grid.

**A2 control code fixed:** `dsm_rw_part2.control` now evaluates the frozen e, not d, with the same masks and processing
(change to an existing file, recorded here).

### Part A results: frozen variant e (first bounce, margin-4 masks)
Files: `part2b_e_P1.json`, `part2b_control_P1.json`, `part2b_e_P2.json`. Counted rows at [0, 400 µs].

| | no walls (a) | **frozen e** | control (B + 10 mm) |
|---|---|---|---|
| P1: rows passing 1 % / 0.005 | 0/48 | 20/48 | 0/48 |
| P1: worst / median envelope | 14.9 % / 8.6 % | **2.2 % / 1.1 %** | 17.9 % / 8.7 % |
| P1: worst phase (periods) | 0.026 | **0.0046** | 0.035 |
| P2 (holdout, once): rows passing | 0/49 | 10/49 | — |
| P2: worst / median envelope | 28.6 % / 10.8 % | **3.8 % / 1.5 %** | — |
| P2: worst phase (periods) | — | **0.0066** | — |

**Verdicts**

| | 1 % test | training grade |
|---|---|---|
| P1 | FAILS | MET |
| P2 | FAILS | MET |

- Training grade covers spot B only and is not a pass of the 1 % test.

**Negative control: CLEARLY FAILS**, as registered.
- 100 % of rows fail.
- Median 8.0 × and worst 8.1 × the correct-position result (thresholds 3 × and 2 ×).

**Per window, frozen e** (passed / counted, worst):

| window (µs) | P1 | P2 |
|---|---|---|
| 0–200 | 15/15, 0.8 % | 26/26, 0.5 % |
| 0–250 | 24/24, 0.5 % | 35/42, 1.5 % |
| 0–300 | 41/42, 1.1 % | 36/47, 1.6 % |
| 0–350 | 34/44, 1.9 % | 25/49, 2.3 % |
| 0–400 | 20/48, 2.2 % | 10/49, 3.8 % |

- P2's worst row grows with frequency, 1.4 % at 100 kHz to 3.8 % at 300 kHz.

**Waveform metrics** (counted rows, worst / median):

| metric | P1 | P2 |
|---|---|---|
| raw waveform error | 3.5 % / 1.6 % | 5.6 % / 2.2 % |
| amplitude error | 2.1 % / 0.27 % | 5.6 % / 0.46 % |
| arrival-time difference | 0.007 µs (0.0012 periods) | 0.019 µs (0.0019 periods) |
| correlation | ≥ 0.99939 | ≥ 0.99862 |

**Known errors in e:**
- later bounces left out (on hold; they matter after about 300 µs);
- first-bounce acausal content: 2.1e-2 of the wall term, from the one-axis kernel;
- converting-corner pencil near critical angles;
- PZT returns 0.2–0.9 %;
- corner diffraction.

**P2 inputs:**
- 900 µs fits from the cache.
- Mid-bin receiver fits at B reused: P3–P8. The P1 receiver fit is an identical computation to the cached P1 charge
  fit (same run, group B0, centre, split and bins), so it was copied.
- Computed: P2 transmitter fits at B, V/Q, in both bands (895 s).
- Shifted-B wall build: 10 682 s on 5 workers, no errors.

→ The conditions for Part B are met (e is training grade on P1 and P2, and the control fails clearly).

## Part B registration: speed-up of frozen e (written before any fast result)

**Reference.**
- The frozen slow version is e (rw-e-1).
- Its wall operator M' = w M w comes from the cached parts `outputs/dsm/rw_walls/g1800/B_B`, with margin 4 and roll-off 3.
- All decisions use P1. P2 is a later regression check, not a holdout.

**Profile at 240 kHz** (B→B, one frequency, single thread):

| part | time | breakdown |
|---|---|---|
| converting corners | 45 s | pencil 34 s, chains 11 s (ray tracing on 5000 angles × 84 path/type pairs) |
| the pencil's 5836 runs | — | 4.1 M stationary points, half the runs with none |
| straight edges, dense | 11.5 s | 159 unit columns |
| straight edges, 8 actual columns | 1.4 s | — |
| type-keeping corners | 1.9 s | either way |

Build log over the 807 frequencies: setup 2.1–2.5 s per frequency, 0.51 CPU-h in total.

**Changes, one at a time, biggest first.** "Exact" means the masked operator M' is unchanged up to rounding.

| change | what it does | exact? |
|---|---|---|
| F1 | Pencil: same equations, vectorised root bracketing, one spline, and Newton stops per root once converged (same safeguards) | exact |
| F2 | Only orders with mask weight > 0: the wall path order limit is N_max = the largest masked order; the pencil computes only the pairs \|mu\| ≤ N_out(t_j), \|nu\| ≤ N_in(i) | exact; zero-weight entries are never used |
| F3 | Actual coefficients: the first bounce is applied to w·b⁰ for the transmitters, as columns (8 per plate), instead of building M | exact by linearity |
| F4 | Position-independent setup (cells, edge reflection model, waves, table) computed once per frequency and reused | exact |
| F5 | Optional approximate changes, only if F1–F4 are not enough: fewer pencil angles; travel-phase-removed frequency interpolation; skipping late paths; ray straight edges | approximate |

**Limits** (fixed now):

- **Screening**, on representative bins near 30, 100, 175, 240, 320, 400 and 465 kHz, with P1's b⁰:
  - rel = ‖a_fast − M'_cached b⁰‖ / ‖M'_cached b⁰‖;
  - exact changes: rel ≤ 1e-9, otherwise it is a bug;
  - approximate changes: rel ≤ 1e-3 to go on to a full run.
- **Full-run acceptance** of the combined fast version against frozen e, on P1:
  - all 8 receivers × 7 bursts; processed method signals (P1b route, direct part + wall round), over t ≤ 400 µs;
  - worst ‖y_fast − y_frozen‖ / ‖y_frozen‖ ≤ 5e-3;
  - the wall-term-only relative difference is reported for information;
  - P2 then rerun as a regression check, with the same 5e-3 limit against frozen e on P2.
- **Timing:**
  - measured single-thread CPU seconds per frequency for each part, plus totals per defect position;
  - per plate, one defect and 8 transmitters: setup, wall term, assembly and signal reconstruction; incident-field fits
    reported separately as measured;
  - a two-defect plate is a projection (4 site-pair wall operators plus the defect-defect terms), labelled as such;
  - no H100 numbers are measured; any H100 figure is a labelled projection.

### Part B screening results (before any full run)
File: `partB_screen.json`. Rel is against the cached M' b0 at the 7 representative bins.

| change | rel (max) | time per bin (s, 30 → 465 kHz) | outcome |
|---|---|---|---|
| frozen slow build (log) | — | 42, 41, 53, 59, 75, 85, 92 | — |
| F1 | 1.1e-15 | 24, 28, 34, 39, 53, 57, 62 | exact |
| F2 | 1.1e-15 | — | exact |
| F3 | 1.3e-15 | — | exact |
| F4 | 1.3e-15 | 20, 21, 23, 28, 42, 44, 43 | exact |

- The straight-edge part is dominated by direct edge solves for A0 waves at real kt in the SH0 pole zone (k_SH0, 1.3 k_SH0]:
  - 3053 eigen-solves at 400 kHz, independent of the column count;
  - so F3 helps little there; my early 8-column timing had reused contours already cached by the dense run.

**Approximate changes** (`partB_screen5.json`):

- **F5a: A0 reflection in the SH0 pole zone from the table, not direct solves.**
  - A0 does not couple to S0 / SH0, and RBin2 sets those couplings to 0.
  - Real in-plane waves never reach kt > k_SH0, and the one-axis legs are complex.
  - |R11 direct − table| ≤ 1.3e-6 at 100–465 kHz.
  - Rel 6e-9 to 1.2e-7. Time 17, 18, 19, 20, 23, 26, 26 s per bin.
  - **Accepted** (≤ 1e-3).
- **F5b: fewer chain angles** (5000 → 2500 / 1250).
  - Rel 1.0–2.5e-2 / 1.9–4.5e-2. **Rejected** (> 1e-3).
- **Finding: the frozen converting-corner term is not converged in its angle sampling.**
  - At P1 b0, the first-bounce output a changes by 0.87 % / 0.93 % (100 kHz) and 1.0 % / 1.1 % (240 kHz) going from 5000
    to 10 000 / 20 000 angles.
  - 10 000 vs 20 000 still differ by 0.31 % / 0.93 %: no clean convergence.
  - The wall term is about 10–15 % of the receiver signal (no-walls worst 14.9 %), so this is about 0.1–0.2 % of the
    receiver waveforms. That is an estimate, not measured.
  - The A verdicts are measured against the direct runs and include it. **Frozen e is not changed.** Recorded as a known
    numerical error of e's converting-corner part.

**Combined fast version** = F1 + F2 + F3 + F4 + F5a (VERSION rw-fast-1+F5a). Full 807-bin run next. Acceptance as registered.

## Part E: four full-plate holdout runs. Registration (written before any holdout record is read)
User approval 2026-12-22: 4 full-plate runs, about 3 h GPU in total; stop if the total goes over about 3.5 h.

**Change C.** The small recess is now 20 × 2 mm (the 20 × 0.75 mm table was never started). All recesses share the 2 mm
depth.

**Setup.**
- 500 mm plate, 8 PZTs (SM412 config as Stage 3), sharp corners, CD, transmitter P1, all 8 channels saved.
- One shared mesh with patches at:
  - S1 (100, 60) mm: 40 × 2, the R40 patch (R 20 mm, P 25 mm, n_in 4, n_out 6);
  - S2 (170, 300) mm: 20 × 2;
  - S3 (145, 85) mm: 20 × 2;
  - S2 and S3 use the R20 patch: R 10 mm, P 12.5 mm, n_in 2, n_out 3.
- Module `examples/dsm_holdout4.py`. Outputs in `outputs/dsm/holdout4/`, results in
  `docs/research-results/dsm/holdout4/`, fit cache in `outputs/dsm/holdout4/fits`.
- Runs, in order:
  - (a) healthy, with map rings (25 / 30 / 35 mm, half-width 0.6 mm) at S1–S3 and their images for P3 (L−x, y), P5
    (L−x, L−y) and P7 (x, L−y);
  - (b) 40 × 2 at S1;
  - (c) 20 × 2 at S2;
  - (d) 40 × 2 at S1 plus 20 × 2 at S3. The rim gap is about 21.5 mm, a deliberate stress test below the 110 mm Stage 1
    gap.

**Preflight** (`smoke20.json`, `mesh_match.json`).
- **R20 patch stable step**, on a 100 mm test plate:
  - CD limit 6.92 ns, the same as R40, healthy and with the recess removed;
  - dt0 4.61 ns = 0.67 of the limit; finite.
- **Shared mesh**, all four variants:
  - identical points, elements, PZT bodies and configuration;
  - the dropped elements are exactly the removed recesses;
  - constraints differ only at inert nodes;
  - 34.48 M vector DOFs plus 119 136 body DOFs.
- **Removed volumes** equal the cylinders to about 1e-14 relative: S1 2.513e-6 m³ (720 elements); S2 and S3 6.283e-7 m³
  (180 elements each).
- **Map groups:** 5672 to 7972 nodes per group, 12 groups.
- **Resources** (user decision 2026-12-22): Windows and the user's open programs hold about 1.1 GB of the 8 GB GPU, so the
  7.5 GB-free guard could not be met.
  - The user approved GPU ≥ 6.8 GB free and RAM ≥ 6.3 + 1.0 GB available.
  - The Stage 3 runs of the same size used 7.55–7.74 GB device including the same baseline.
  - During GPU stepping, Part B runs on the CPU (3 workers); a supervisor pauses it during each plate's mesh build.

**Shortcut, frozen now.** No parameter is changed after any holdout record is read.
- Variant e with the A1 masks: margin 4, roll-off 3, parts one + cray + cconv, K_w = 1, no Π.
  - It uses the Part B fast first bounce if Part B acceptance passes, otherwise the frozen slow e.
- **Per recess:** its own table, radius and order limits.
  - S1 uses D40_d2: the 900 µs table plus the mid-bin tables.
  - S2 and S3 use D20_d2_g1800 (Part C).
  - The mask is N0 = k_i a + 4 with a = 20 mm (S1) or 10 mm (S2, S3).
  - The order limit nT comes from each recess's own table.
  - The hardcoded 20 mm radius is removed. For a cross pair s → r, the input orders use s's mask and the output orders
    use r's mask.
- **Inputs:** fits of run (a) at S1–S3, with the Part A fit settings (map v2, t_split 225 µs, NMAX, ring radii):
  - transmitter P1, V and Q;
  - receivers P3, P5 and P7 through the image groups (same symmetry operators as Stage 6);
  - pairing table W at r = 30 mm.
- **Free-plate multiple scattering for (d):** b = (I − T G)⁻¹ T inc, iterated to 1e-8.
  - G is the Graf translation S1 ↔ S3, with each side's own orders.
- **Wall round for (d)**, exactly one:
  - a_r = Σ_s M_{s→r} b_s over the self-returns S1→S1, S3→S3 and the cross-returns S1→S3, S3→S1;
  - then b^w = (I − T G)⁻¹ T a, i.e. the direct interaction also acts on the wall-returned field;
  - the S1→S1 wall term is reused from (b).
- **No-wall version:** the same without the wall round. Both are reported.

**Signals and rows.**
- **Direct:** (defect − healthy) impulse records → 7 bursts, 100–300 kHz → h5b, exactly as in Part A.
- **Shortcut:** the same route (spectra → synthesis → self-term subtraction → bursts → h5b).
- **Receivers:** P3, P5 and P7, 21 rows per case. The counted rows follow the second-hits signal rule (energy fraction and
  relative-norm rules within each burst).

**Cases:** (b), (c), (d), and (d) − (b) against shortcut (d) − shortcut (b), so that S1 cannot hide errors at S3.

**Verdicts** (per case, as in Part A, over the counted rows at [0, 400 µs]):
- **1 % test:** every counted row has envelope ≤ 1e-2 and phase ≤ 5e-3 periods.
- **Training grade:** worst envelope ≤ 5e-2 and worst phase ≤ 1e-2 periods.
- **Also reported:** raw waveform error, amplitude error, arrival difference and correlation per row.
- **Where an error starts:** the first cumulative window (150–400 µs) and the first 50 µs slice in which each failing row
  fails.

**Near field before reading (d).**
- From both tables (D40 and D20), estimate the non-propagating outgoing content of each recess at the other recess:
  - table columns beyond the three propagating types, at a rim-to-rim gap of 21.5 mm and centre-to-centre distance 51.5
    mm;
  - relative to the propagating scattered field, per burst band.
- This is written before (d) is compared.

**Holdout rule.**
- Nothing is tuned to these runs.
- If a case fails, report which one, when the error starts and the likely cause, then STOP before changing the method.

### Part E: near field at the S1–S3 gap (written before any holdout record is read; `nearfield_gap.json`)
**Method.** From the table solutions, the non-propagating outgoing fields are compared with the propagating outgoing
fields through the thickness at the other recess's near rim, per order, at 11 bins from 24 to 450 kHz.
- The table split already fits every wave of the order, both propagating and non-propagating.
- D40: stored fields of the 900 µs table, orders 0, 1, 2 and 5. The near rim of S3 is 41.5 mm from S1's centre.
- D20: a small run with the same orders and fields kept (`D20_d2_nf`, 35 s). The near rim of S1 is 31.5 mm from S3's
  centre.
- Both points lie inside the table fit radii, and the two fit sets agree to 2 digits.

**Results** (maximum over the four orders):

| kHz | 24 | 50 | 74 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D40 near field at S3 | 1.4e-2 | 5.3e-3 | 2.5e-3 | 3.9e-4 | 2.1e-4 | 3.0e-4 | 1.6e-4 | 1.9e-4 | 3.7e-4 | 2.0e-3 | 1.0e-2 |
| D20 near field at S1 | 2.8e-2 | 2.4e-3 | 1.2e-3 | 5.8e-4 | 1.4e-3 | 3.0e-4 | 2.2e-4 | 1.8e-4 | 4.6e-4 | 1.9e-3 | 9.4e-3 |

- At the far rim, the ratios are 1e-4 or less. The near field acts only on the S1–S3 interaction part, which is a fraction
  of the S3 / S1 incident field.
- **Expectation for (d):** the near field the shortcut leaves out contributes ≤ about 1e-3 of the interaction term at the
  burst centres. It is ≤ about 3e-2 only at the extreme band edges (24 and 450 kHz), where the bursts carry little
  energy. It is not expected to be visible at the 1 % level.
- If (d) fails, the near field is therefore not the first suspect. This is recorded before the comparison.

### Part B result: the combined fast version PASSES acceptance (`partB_accept.json`)
**Version** rw-fast-1+F5a, 807 bins. Columns: P1 b0, P2 b0 and 6 random columns.

| | worst rel (limit 5e-3) | median rel | wall-term worst rel | verdict |
|---|---|---|---|---|
| P1 (acceptance) | 1.4e-5 | 3.0e-7 | 3.7e-4 | PASS |
| P2 (regression) | 3.9e-6 | 2.1e-7 | 6.5e-5 | PASS |

Rel = ‖y_fast − y_frozen‖ / ‖y_frozen‖ over the processed receiver waveforms, t ≤ 400 µs, all 7 receivers × 7 bursts.

**Measured CPU time per defect position** (807 bins, 8 columns = 8 transmitters; single-threaded workers; measured under
the concurrent GPU plate run):

| | frozen slow e (dense M) | fast | per bin, 20–120 / 120–240 / 240–360 / 360–470 kHz |
|---|---|---|---|
| setup (position-independent, once per plate) | included | 0.45 CPU-h | 2.0 s |
| wall term | 14.9 CPU-h | 6.11 CPU-h | slow 43 / 56 / 73 / 91 s; fast 24 / 25 / 28 / 32 s |
| total | 14.9 CPU-h | 6.56 CPU-h | speed-up 2.27× |

- Assembly 0.3 s and signal reconstruction 16 s per transmitter (7 receivers × 7 bursts).
- The fast wall term splits into:
  - converting corners, 4.9 CPU-h: chains 2.9, pencil 2.1;
  - straight edges, 0.9 CPU-h;
  - type-keeping corners, 0.3 CPU-h.

**Per plate** (measured parts; the incident-field fits are measured separately in Part E):
- **One defect, 8 transmitters:** 0.45 setup + 6.11 wall term + 8 × 16.3 s signals ≈ 6.6 CPU-h. That is about 1.3 h on
  this PC with 5 workers.
- **Two defects (projection, not measured):** 0.45 + 4 site-pair wall terms × about 6.1 + the defect–defect interaction ≈
  25 CPU-h. Part E measures the actual S1/S3 pair costs.
- **H100:** nothing is measured. The method is CPU numpy, with no GPU port. On a pod with N vCPUs the projected wall time
  is about CPU-h / N, which is a projection only.

**Part B stops here (accepted).** Part E uses the fast version (registration 1aca5c1).

### Part E: user halt (2026-12-22, 23:2x)
- The user's instruction: finish (b), S1 40 × 2; do not run (c) S2 or (d) S1 + S3 for now; continue everything else.
- (c) and (d) are blocked by `outputs/dsm/holdout4/HALT`, which `run` checks at start.
- The comparison covers only completed runs, so the registered verdicts are evaluated for (b) only. The near-field
  estimate and the (d) registration stand for a later run.

## Part C result: table D20_d2_g1800 (20 × 2 mm, sharp corner, 807 bins on the 1800 µs grid)
- Built with `dsm_table_d20` and the C1 order rule:
  - N = 17, with 21 orders computed;
  - 1703 s wall, 6 workers;
  - one paused restart during a plate build (it resumes per order).
- **Integrity:**
  - max solver residual 8.7e-11;
  - 2 solver fallbacks;
  - no non-finite coefficient in the propagating block.
- **Order tail** (relative max entry at the rule frequency): order 17 4.8e-4, 18 7.1e-5, 19 9.3e-6, 20 1.1e-6.
- **Order limit vs the 10 mm masks (N0 + 3 = k a + 7):**
  - the table's own limit n_table (entries > 1e-9 of the maximum) is 8–20;
  - it falls below N0 + 3 only at 21–66 kHz, where the dropped orders are below 1e-9 of the largest entry;
  - so this is not a real cap.

## Part D results: real-world effects (all effects OFF in every shortcut-vs-simulator test)
**D1: requalification with the SM412 PZT** against small direct runs (`q5-effects-sm412/requalification.json`; limit 1e-3).
- **Electrical loading:** shortcut vs direct worst envelope 5.3e-4 (S0 4.9e-4, A0 5.3e-4; voltage 1.2e-4). PASS.
  - The loaded-vs-ideal effect itself is about 10 % of the envelope and 21 % of the peak.
- **Aluminium damping** (α at fc = 300 kHz): 8.4e-6. PASS.
  - The damped-vs-undamped effect is 0.9 %.
- The 4 runs took 200–220 s each, on 1.49 GB of device memory.

**D2: effects on the shortcut output** (`examples/dsm_effects.py`, `tests/test_dsm_effects.py`).
- The order of operations: damping on the impulse response, then burst and filter. Receiver loading Fr is always applied.
  Generator loading Fs is applied only when the input is the generator voltage. Fs and Fr come from D1's factors.npz.
- Tests:
  - OFF is bitwise identical to the shortcut route;
  - damping equals `damp_impulse` → `direct_b`;
  - unit factors are identities;
  - Fs acts only for generator input.
- All tests pass (run without pytest, which is not installed in the shared venv).

**D3: solder on a PZT** (`examples/q5_solder.py`, `q5-solder/solder.json`). Half plate 200 × 100 mm, 25 mm probe ring;
the solder is a hemisphere of 8400 kg/m³; the quarter slab checks receiving. The error measure is how well one complex
gain per frequency, least-squares over directions, predicts every direction (per-direction burst envelope error):

| solder | S0 error (100–300 kHz) | A0 error | gain at 300 kHz (S0 / A0) |
|---|---|---|---|
| 5 mg centred | 0.2–0.6 % | 0.03–0.17 % | 1.02 / 0.93, −2.9° |
| 20 mg centred | 0.1–0.3 % | 0.04–0.20 % | 1.11 / 0.68, −11.6° |
| 50 mg centred | 0.2–0.5 % | 0.04–0.32 % | 1.32 / 0.27 |
| 5 mg, 2.5 mm off centre | 2.3–10 % | 0.9–14 % | — |
| 20 mg off centre | 10–79 % | 3.9–63 % | — |
| 50 mg off centre | 23–186 % | 9–76 % | — |

- **Centred solder:** one complex gain per frequency is enough (≤ 0.6 %), but that gain is large for A0 above 200 kHz.
- **Off-centre solder:** this is directional; a single gain fails above about 100 kHz even at 5 mg.
- **Receiving:** the rule (receive gain = send gain × C_eff,0 / C_eff,s) was checked on the quarter slab: 0.45 / 0.44 /
  1.6 / 1.0 / 9.7 % at 100 / 150 / 200 / 250 / 300 kHz. It is good up to 250 kHz and poor at 300 kHz.

**D4: foam** (analytic modal energy; `examples/dsm_foam.py`, `q5-effects-sm412/foam_D4.json`). The foam is a dashpot c on
one face: γ = c |u_z,face|² / (2 ρ ∫|u|² dz).
- **Full coverage at c = 3e4:**
  - A0 γ = 1340–1500 /s (Kirchhoff c/2ρh = 1750), so A0 loses 41–45 % of its amplitude over 400 µs;
  - S0 loses 0.6–6 % (100–300 kHz);
  - SH0 is unaffected.
- **Full coverage at c = 3e3:** A0 loses about 5.5 %; S0 ≤ 0.6 %.
- **2 × 2 cm pad:**
  - A0 loses 0.86–1.1 % per crossing at c = 3e4, and 0.09–0.11 % at c = 3e3;
  - S0 ≤ 0.06 %;
  - pad reflection |R| ≤ 1.2e-3.

### Part E: the registered (d) shortcut cannot be computed (found while building the inputs; no (d) run exists)
**Finding** (`columns`: S1S3 not converged, NaN after 200 iterations).
- The free-plate multiple-scattering iteration b = T (inc + G b) diverges.
- The spectral radius of the S1 ↔ S3 operator, every 10th bin, exceeds 1 in 57 of 81 bins (21–310 kHz). It reaches 24
  at 21 kHz and 1.2e4 at 199 kHz.
- **Cause:** at d = 51.5 mm the Graf translation reaches |G| ≈ 1e16–1e23 in the high orders, while the unmasked tables
  keep high-order entries down to the 1e-9 order limit. Their product exceeds 1. This is the same truncation mechanism
  that made the multi-round wall series invalid (Part 2).
- **No effect on (b)**, which has a single site.
- **Diagnostic only, not applied** (`interaction_masked_diag.json`): with the variant-e order masks (k a + 4, roll-off
  3) also applied to T in the interaction, the spectral radius is ≤ 0.46 (median 0.31) at every sampled bin.
- **Per the holdout rule, the method is not changed.** A masked interaction would be a new registration for (d) and
  needs the user's decision; (d) is halted anyway.
- The wall step now uses only the columns of completed runs (S1), so the NaN (d) column is not propagated.

### Paused (user, 2026-12-23 01:15): resume point
- **S1 → S1 wall term:** 120 of 807 bins are cached in `outputs/dsm/holdout4/walls/S1_S1/`. Each bin is written
  atomically; there are no partial files.
- **Already complete:**
  - runs (a) and (b);
  - fits for S1–S3 (`outputs/dsm/holdout4/fits`);
  - columns (`outputs/dsm/holdout4/columns.npz`; the S1S3 column is NaN, see above);
  - tables D40 and D20.
- **Resume:**
  1. Wall term, about 1 h with 5 workers; cached bins are skipped:
     `OMP_NUM_THREADS=1 PYTHONPATH=. ../../.venv/Scripts/python.exe -W ignore -m examples.dsm_holdout4_cmp walls 5`.
  2. The (b) holdout comparison, verdicts on P3 / P5 / P7, with and without walls:
     `PYTHONPATH=. ../../.venv/Scripts/python.exe -W ignore -m examples.dsm_holdout4_cmp compare`.
- **Still halted:** (c) and (d) are blocked by `outputs/dsm/holdout4/HALT`. Delete it to allow them. (d) also needs a
  decision on the interaction (see the divergence finding).

### Resumed (user, 2026-12-23 12:19)
- Runs (c) and (d) are allowed again: HALT renamed to HALT.lifted. They are within the 4-run approval.
- The S1 wall term resumed from 120 / 807 cached bins.
- (d) is still not computable with the registered shortcut. The comparison reports it as such; no method change.

## Part E results: holdout verdicts (`holdout4_compare.json`; shortcut = frozen e, fast first bounce; P3 / P5 / P7, 21 rows)
**Runs.** All four were completed and accepted:
- 45.6 / 44.8 / 44.8 / 44.8 min, 3.0 h of GPU time in total;
- residual ≤ 6.3e-16, stability passed;
- peak device 7.58–7.87 GB, peak RSS 5.7–6.3 GB.

| case | counted | pass 1 % | 1 % test | training grade | worst env | median env | worst phase |
|---|---|---|---|---|---|---|---|
| (b) S1 40 × 2, walls | 21 | 0 | FAIL | **FAIL** | 8.2 % | 5.9 % | 0.0124 |
| (b) S1, no walls | 21 | 0 | FAIL | FAIL | 58 % | 18 % | 0.082 |
| (c) S2 20 × 2, walls | 21 | 19 | FAIL | **MET** | 1.39 % | 0.49 % | 0.0019 |
| (c) S2, no walls | 21 | 2 | FAIL | FAIL | 9.2 % | 4.8 % | 0.0123 |
| (d) S1 + S3 | — | — | not computable as registered (interaction diverges) | — | — | — | — |
| (d) − (b) | — | — | not computable (needs (d)) | — | — | — | — |

**(b) fails training grade. Where the error starts:**

| window, µs | 0–150 | 150–200 | 200–250 | 250–300 | 300–350 | 350–400 |
|---|---|---|---|---|---|---|
| worst envelope per slice | 1.2 % | 5.1 % | 4.4 % | 14.6 % | 19.9 % | 18.4 % |
| passed / counted | 5/6 | 7/14 | 8/20 | 3/21 | 1/18 | 0/20 |

- The cumulative worst envelope is 1.3 % at 200 µs, 3.9 % at 250 µs, 5.6 % at 300 µs and 8.2 % at 400 µs. Up to
  about 250 µs the result is within training grade.
- By receiver at 400 µs, worst: P3 8.2 %, P7 7.9 %, P5 3.6 %. Phase and arrival stay small (arrival ≤ 0.0015
  periods), so this is amplitude and shape, not timing.
- The walls reduce the error from 58 % to 8.2 %, so the wall content dominates the late window.

**Likely cause: the first-bounce truncation of variant e.**
- S1 is 40 mm (rim to edge) from y = 0. Part A's B and S2 are 130 mm and 160 mm from the nearest edge.
- Earliest arrivals of the 2nd and 3rd recess-edge bounces, which variant e leaves out:
  - S1: S0 99–147 µs, A0 185–274 µs at P3 / P5 / P7;
  - S2: A0 383–446 µs or later.
- The S1 error grows exactly from about 150–250 µs.
- S2's only two failing rows fail in the last slice (350–400 µs, 2.3 %), which matches its later A0 second bounce.
- Not the near field: the estimate was ≤ 1e-3 at the burst centres, and (b) has a single recess.
- Not the speed-up: the fast version equals frozen e to 1.4e-5.

**STOP (holdout rule).** The method is not changed. Two open decisions for the user:
1. Later wall bounces for recesses near an edge. They were put on hold in Part 2b; the masked multi-round series was
   never tested.
2. The S1–S3 interaction for (d). The masked version converges, spectral radius ≤ 0.46 (diagnostic only).

# Later wall bounces and speed (user message of 2026-12-23; replaces the open decisions above)

Names: "S1" is the near-edge 40 × 2 mm holdout spot (100, 60) mm, case (b). "Spot B" is the original recess B (300, 150) mm.
CPU only, no new simulations. Frozen e (first bounce only) stays unchanged as the fallback.

## Part A registration: cheap checks of the later bounces (written before any result)
**Method L (later bounces), masks placed once per crossing of the recess.** With M the wall operator, T the table, w the
frozen-e order weight (margin 4, roll 3) and s = √w (type by type, order by order):

    a¹ = M w b⁰,   a^(j+1) = M s T s a^j,   bounce j received through T w a^j.

- Bounce 1 is frozen e bit for bit. Each crossing of the recess carries the weight exactly once. The naive repeat of
  the frozen operator, w M w, would carry w² at every crossing between two bounces.
- Between bounces an optional time window Π (keep −40 to 420 µs, 20 µs tapers) acts on the regular coefficients s a^j,
  restricted to orders with w > 0. In Part 2 the window acted on unmasked outgoing coefficients, which was unstable.

**A1, spot B (cached dense matrices, P1 only; P2 is kept for the later regression).**
- Bounces 1, 2, 3 are compared with the direct run in the frozen processing and rows (48 counted rows).
- Verified if bounce 2 lowers both the worst and the median envelope error at 400 µs, and no counted row gets worse by
  more than 0.5 percentage points.
- These numbers only verify the method. They are not used to predict S1.

**A2, S1.**
- *Screen:* dense masked matrices at about 30, 100, 150, 200, 300, 400 and 460 kHz with margin 8, giving the spectral
  radius of the round operator at margins 4, 6 and 8, time per bin and memory.
- *Band:* the 150 kHz burst (the worst row of case (b)). All 1800 µs bins from 75 to 225 kHz, with a smooth window
  V = 1 on 85–215 kHz and cosine edges to 75 and 225 kHz. The burst's main lobe is 90–210 kHz.
- *Residual:* r = V × (direct (b) − healthy − frozen e). *Prediction:* Δ_J = V × (bounce 2 + … + bounce J).
- Both are processed identically, at P3, P5 and P7 over 0–400 µs.
- *Match* on each receiver, all of:
  - ‖r − Δ‖ ≤ 0.5 ‖r‖ (shape and size together);
  - correlation ≥ 0.85;
  - best lag ≤ 0.1 period (timing);
  - least-squares size of r on Δ within 0.8–1.2.
- J = 2 is judged first; J = 3 is reported as "needed" if it lowers ‖r − Δ‖ by more than 10 %.
- The band error of the total signal before and after is reported too.

**A3, masks.** Bounces 2 and 3, processed, as a fraction of the total defect signal in 0–400 µs, worst over the rows:
- Placement: once (method L) against repeated (w M w). Reported: this is the size of the double masking.
- Margins: 4 against 6 and 8 with single placement. Pass ≤ 5e-3 for each bounce.
- Hard cut (no roll-off) at the same last order. Pass ≤ 5e-3.
- **No masks at all, with the table's numerical floor removed.** Entries of T are set to 0 above the order at which
  their size has fallen below 1e-11, because physical entries keep falling and only rounding noise stays. If the
  stability is physical, this version is also stable and gives the same bounces. Pass: spectral radius within 5 % of
  method L, and bounces within 5e-3.
- Spectral radius per bin for all of these. A radius above 1 at a bin is reported; it does not by itself invalidate a
  finite number of bounces, which is why causality and wrap are tested per bounce.

**A4, wraparound and causality, per bounce.**
- Causality: content earlier than 10 µs before the bounce's earliest arrival, as a fraction of the total defect signal
  in 0–400 µs. Pass ≤ 5e-3. The same fraction of the bounce itself, minus the burst filter's own pre-ringing, is reported.
- Wraparound: the bounce with Π against without Π, same fraction. Pass ≤ 5e-3 without Π; if it fails, Π is part of
  method L and the check is repeated with Π against a wider window (Π to 520 µs).

**A5, cost of the full version.** Measured time and memory per bin, applying the operator bounce by bounce to the
transmitter columns against building the dense masked matrix once per position and reusing it.

**No tuning.** Margin, roll, window and thresholds are fixed here. A failure is reported, not adjusted away.

## Part B registration: second speed-up (written before any result of the new code)
**Reference.** The unoptimised chain: frozen e as used so far (`fit_positions` fits, `first_bounce` / `first_bounce_gen`, the
original signal synthesis).

**Acceptance, in total and not per change.** Received signals of the final version against the reference, 0–400 µs, every
receiver and burst, ‖y_new − y_ref‖ / ‖y_ref‖ ≤ 5e-3 worst. Cases: S1 and S2 from P1 (P3, P5, P7) and spot B from P1 (all
seven receivers). This compares method with method; no direct run is used. Each change is also measured alone.

**Profile of the current version (one bin at 240 kHz, near S1):**
- setup: 302 edge eigenvalue problems, position-independent;
- straight edges: 361 further ones on the complex legs, plus one propagation per path and wave-type sequence;
- converting corners: 6,369 chain runs, each on a 5,000-angle grid with its own spline and root search;
- fits: basis and least squares rebuilt per patch, though plain patches are identical relative to their centre.

**Changes:**
- **N1 material cache.** Everything that depends only on material, thickness and frequency is computed once and stored:
  waves, pairing weights, edge reflection on the real axis and on one fixed set of complex legs. Its one-off cost is
  reported separately and also spread over plates.
- **N2 straight edges.** The tangential wavenumber is conserved, so all paths that start at the same edge are one repeated
  3 × 3 reflection on one contour, instead of one integral per path and type sequence.
- **N3 type-keeping corners.** Vectorised image solution, applied to the coefficient columns.
- **N4 converting corners.** Closed-form phase and derivatives per chain (kx is conserved at y-edges, ky at x-edges).
  Each chain is integrated only around its ray, on a short Gauss rule cut at the angle where the edge order changes. All
  chains of a bin are evaluated together. Chain geometry is prepared once per position.
- **N5 no late chains.** Chains whose own travel time exceeds the 400 µs window plus a margin of 15 µs are dropped. They
  cannot arrive in the window.
- **N6 fits.** One factorisation per frequency for the plain patch, shared by all positions. Patches with a different mesh
  use a real, symmetry-split least-squares solve.
- **N7 signals.** Chirp-z synthesis and a single filter pass.
- **N8 fewer frequencies.** Per-chain amplitudes with the travel phase removed, on a coarser grid, then filled in.
  Adopted only if N1–N7 leave this part significant.
- Compiled kernels: no compiler is installed. Used only if vectorised NumPy misses the target.

**Target.** 0.15 CPU-h per one-defect plate with all eight transmitters, including fits, setup and preprocessing. Measured as
process CPU time on a full plate, not projected.

## Part A results: later wall bounces (`later_bounces/A_spotB.json`, `A2_screen_S1.json`, `A2_match_S1.json`)
**Main finding: the earlier "unstable" bounce series was wraparound, not physics.** Without a time window, late content of
the later bounces wraps round the 1800 µs period into 0–400 µs. As a fraction of the total defect signal:

| wrapped content | spot B | S1, 150 kHz band |
|---|---|---|
| bounce 2 | 3.2 % | 0.8 % |
| bounce 3 | 24 % | 22 % |

With the registered window Π between bounces, the wrap is gone: widening the window from 420 to 520 µs changes the bounces
by at most 8e-4 (spot B) and 1e-4 (S1). By the registration (A4 fails without Π), **Π is part of method L**.

**A1, spot B, P1: the registered check FAILS narrowly.**

| 48 rows, 400 µs | bounce 1 (frozen e) | + bounce 2 | + bounce 3 |
|---|---|---|---|
| rows passing 1 % | 20 | 25 | 25 |
| median envelope | 1.10 % | 0.98 % | 0.98 % |
| worst envelope | 2.21 % | 2.28 % | 2.25 % |

- The check needed the worst row to improve too. It got 0.07 points worse. 36 of 48 rows improve, and the largest worsening
  of any row is 0.17 points.
- Bounce 2 is small here (median 0.5 % of the signal, only after 350 µs), and it lowers the median residual in every slice.
  Spot B is therefore a weak test of the later bounces.

**A2, S1, 150 kHz band (269 bins). Registered match: FAILS at P5, met at P3 and P7.** Error of the band signal in 0–400 µs:

| receiver | first bounce only | + bounce 2 | + bounces 2 and 3 | correlation | lag (periods) | size |
|---|---|---|---|---|---|---|
| P3 | 10.2 % | 2.9 % | **1.9 %** | 0.983 | 0.000 | 1.04 |
| P7 | 7.4 % | 1.5 % | **1.0 %** | 0.991 | 0.005 | 0.98 |
| P5 | 4.0 % | 2.4 % | **2.6 %** | 0.76 (needs 0.85) | -0.017 | 0.95 |

- The third bounce is needed at P3 and P7 by the registered rule.
- At P3 and P7 the late error (250–400 µs) falls from 3–8 % per slice to 0.4–1.2 %.
- At P5 about 1.8 % is left after 300 µs, and the later bounces do not explain it. The cause is not known.
- This confirms the first-bounce truncation as the main cause of the (b) failure, but not as the only error at P5.

**A3, masks: pass.** All differences are fractions of the total signal; the limit is 5e-3.

| change | spot B, worst of bounces 1–3 | S1 band |
|---|---|---|
| margin 6 or 8 instead of 4 | 7.3e-4 | radius equal (below) |
| hard cut instead of roll-off | 7.3e-4 | 2.2e-4 |
| no masks, table rounding floor removed | 7.3e-4 | radius equal (below) |
| masks repeated (w M w) instead of once | 2.8e-4 | 5.2e-5 |

- The masks do not weaken real waves, and they do not create stability. The spectral radius is the same with and without
  them, to 0.3 % at every bin (S1: 0.1 % at seven bins).
- The radius is genuinely above 1 at many bins (spot B: 463 of 807; S1: up to 1.97). The full infinite series would
  diverge. A finite number of windowed bounces is well defined, because each bounce arrives later than the one before.

**A4, causality: pass with Π.** Content before a bounce's earliest arrival, as a fraction of the total signal: at most 3.4e-3
at spot B (bounce 1) and 2e-4 at S1.

**A5, cost with the code used here.** Dense matrix: 31 CPU-s and 0.18 MB per bin in the 150 kHz band, up to 51 CPU-s and 0.7 MB at
460 kHz; about 8 CPU-h and 0.35 GB for all 807 bins, after which every bounce and transmitter costs seconds. Bounce by
bounce: about 6–8 CPU-h for each bounce. So for this code the dense matrix is better as soon as there are two bounces.
Part B changes this comparison; see there.

## C1 registration: masked two-defect interaction S1–S3 (written before any result; case (d) is not opened)
**Method.** Free-plate multiple scattering in regular coefficients, with the masks of method L (once per crossing of a
recess; margin 4, roll 3; each recess with its own radius and table):

    a_S1 = inc_S1 + G(S3→S1) s T s a_S3,   a_S3 = inc_S3 + G(S1→S3) s T s a_S1,   received through T a.

The incident part itself is not masked, so with no interaction the result is single scattering exactly as before.
No walls in this step.

**Checks.** Signals from P1 to P3, P5, P7, all bursts, 0–400 µs, as a fraction of the total two-recess signal:
1. *Convergence:* spectral radius < 1 at every bin, last increment < 1e-8, and the iteration equals a direct linear solve
   to 1e-6.
2. *Larger margin:* margins 6 and 8 against 4, ≤ 5e-3.
3. *Accuracy against an unmasked solution:* no masks, table rounding floor removed (as in A3), solved directly, ≤ 5e-3.
4. *Accuracy of the translation:* the scattered field of one recess, summed directly from its outgoing waves at points on
   the rim of the other, against the translated regular series on the same points, at seven bins, both directions.
   Relative error ≤ 5e-3.
5. *Neglected near fields:* the earlier estimate (about 1e-4 at the burst centres, up to 3e-2 at 24 and 450 kHz) is
   carried as a known omission. It cannot be tested without case (d).

### C1 first run: all four checks fail; cause found; amendment C1b (written before the second run; case (d) not opened)
First run (`C1_interaction_first.json`), as registered:
- The iteration grows without limit and the interaction signals are garbage (interaction / total = 1.0).
- Margins 6 and 8 and the unmasked version differ from margin 4 by factors of 35–100.
- Translation error is up to 6.3e-3 (limit 5e-3), S3→S1 at 100 kHz.

**Cause: a mistake in the registered definition, not the physics.** The result was "received through T a", so the
interaction part kept its unmasked high orders. The translation makes these enormous (Hankel functions of high order at a
51.5 mm distance), and they multiply table entries that are only rounding noise. In variables scaled by the field at the
rim, the margin-4 spectral radius is 0.25–0.47 at five test bins. At margins 6–8 below about 60 kHz it exceeds 1 because
S0 table entries stop falling at about 1e-11 (rounding), above the 1e-11 clean-up threshold used in A3.

**Amendment C1b:**
1. The incident part is received through T as before. The interaction part a − inc is received through T w (once per
   crossing, as in method L).
2. All solves use rim-scaled variables J_n(k a) a_n.
3. The margin and unmasked comparisons use a table cleaned by its own decay: for each entry, beyond order k a + 1, it is
   set to zero from the first order at which it stops falling at least as fast as before (ratio to the previous order more
   than twice the previous ratio), or below 1e-11. Method L's own result (margin 4) uses the table as it is.
4. Limits unchanged. The translation check is unchanged, so its first result stands.

**C1b first pass, and a fix to the cleaning rule (C1c).** The spectral radius is the same (0.470) for margins 4, 6, 8 and for no
masks, and the iteration equals the direct solve to 3e-11. All cleaned versions differ from method L by the same 6.5e-3,
and so does margin 4 with the cleaned table. The difference is therefore the cleaning, not the masks: the decay rule also
cut real entries where the table dips (sizes in the result). C1c: the decay rule acts only once an entry has fallen below
1e-7. Nothing else changes. Method L (margin 4, table as it is) is the same in all passes.

### C1 results (final pass, C1c; case (d) not opened)
| check | result | limit | verdict |
|---|---|---|---|
| spectral radius, margin 4 | max 0.470 (423 kHz), median 0.310, never ≥ 1 | < 1 | pass |
| last increment | 5.7e-11 after 30 steps | < 1e-8 | pass |
| iteration against direct solve | 2.9e-11 | 1e-6 | pass |
| margin 6 / margin 8 against 4, signals | 7.1e-4 / 7.5e-4 | 5e-3 | pass |
| no masks (cleaned table) against margin 4 | 7.5e-4 | 5e-3 | pass |
| translated field on the other rim | ≤ 5.7e-3 (S3→S1, 300 kHz); the other 13 points ≤ 4.2e-3 | 5e-3 | **fails narrowly** |

- The translation miss is truncation by the masks, not an error in the formula. The same check gives 9e-4 at margin 6 and
  1.2e-4 at margin 8 at that point. The signals change by only 7e-4 between those margins. The limit is not changed, and the row stays a fail.
- C1 took three passes. The first definition was wrong (C1b) and the first cleaning rule cut real entries (C1c). Both
  amendments were written after seeing internal checks. No simulation was involved.
- Size: interaction as a fraction of the total signal is median 0.56, worst 1.003. This was checked because it looked large.
  At S3 the field arriving from S1 is 0.5–1.2 times the direct incident field (at S1 from S3 it is 0.11–0.32), so it is real.
- Added after the run, not registered: reciprocity of the interaction part between P1, P3, P5 and P7 holds to 1.3e-3 to 2.3e-3
- Not covered: near fields between the recesses (check 5), and walls.

## Part B results (2026-12-23)
**Target met: 0.123 CPU-h per one-defect plate, measured** (442 CPU-s, one thread, machine otherwise idle, 7.6 min on one core).
Spot B, all 8 transmitters, 392 signals, first bounce, from program start to signals: `examples.dsm_plate_run plate`.
Frozen fast version: 6.56 CPU-h of walls and set-up, timed with 8 input columns (2 real transmitters + 6 stand-ins), so it covered
8 transmitters' worth of wall work but not the fits (about 2 CPU-h, estimated).

| part of the new run | CPU-s |
|---|---|
| fits, 8 positions, voltage and charge | 234 (3 patches with their own mesh: 182; 4 plain patches: 52) |
| converting corners (set-up 6, 160 frequencies 155, fill 3) | 164 |
| straight edges | 34 |
| type-keeping corners | 4 |
| loading, scattering, assembly, synthesis | about 6 |

| change | alone |
|---|---|
| N1 material tables stored once | 302 edge solves per bin (about 2 s) removed |
| N2 straight edges on one shared contour | 1.81 → 0.026 s per bin, error ≤ 1.5e-6 |
| N3 type-keeping corners | 0.41 → 0.004 s per bin, ≤ 1.1e-5 |
| N4 all chains at once | 22–27 → 3–14 s per bin |
| N5 late chains dropped | about 6,300 → 1,900 chains |
| N5b weak chains dropped (0.1 % of the energy); added during B | 1,998 → 1,147 chains (S1); 449 → 227 CPU-s; worst error against the reference 5.00e-3 → 5.06e-3 |
| N6 fits with shared bases | about 1 s per bin → 13 s (plain) or 50 s (own mesh) per position for all bins; ≤ 6e-6 in the signals |
| N7 synthesis | 9.8 → 0.18 s per transmitter, 7e-10 |
| N8 160 instead of 807 frequencies | with N5b, 1.6e-3 worst against every bin computed directly (S1) |

One-off cost per plate material, not in the 0.123: material tables 0.73 CPU-h, plain-patch fit data 0.54 CPU-h, 1.5 GB of disk for
the latter; and the older edge tables (about 10 min on the worker pool; CPU time was not recorded).

**Registered acceptance (≤ 5e-3 worst, P1): fails narrowly.** Fits, walls and synthesis together against the old chain:

| case | rows within 0.5 % | worst | median |
|---|---|---|---|
| S1 | 20 / 21 | 5.06e-3 (P7, 300 kHz) | 1.5e-3 |
| S2 | 21 / 21 | 4.18e-3 | 0.8e-3 |
| spot B | 47 / 49 | 7.10e-3 (P6, 300 kHz) | 1.4e-3 |
| spot B, all 8 transmitters, wall term only (added check) | 381 / 392 | 1.22e-2 (P8 to P6, 300 kHz) | 1.5e-3 |

10 of the last 11 misses are in the 300 kHz burst, the other at 285 kHz.

**Where the misses come from.** At S1 the miss is there without any speed-up approximation: every bin computed directly differs from
the reference by 4.73e-3. The reference samples the angle ranges of the converting chains on 5,000 points, so every range ends up to
one step (3.1e-4 rad) short. Refining only that grid moves the reference towards the fast version (converting part, late chains left out):

| case, bin | 5,000 | 20,000 | 60,000 |
|---|---|---|---|
| S1, 277 kHz | 1.86e-2 | 4.4e-3 | 3.0e-3 |
| S1, 299 kHz | 2.24e-2 | 1.31e-2 | 3.4e-3 |
| spot B from P8, 288 kHz | 1.10e-2 | – | 5.1e-3 |
| spot B from P8, 299 kHz | 1.65e-2 | – | 3.4e-3 |

So the old reference carries most of the difference. This was shown at four bins, not on complete signals. The registered verdict stays
a fail against the reference as it was. An earlier attempt to imitate the short ranges inside the fast code did not reproduce the
difference (4.95e-3 left), and a brute-force integral was inconclusive because of its end tapers.

Reciprocity between transmitters, 0–400 µs: fast median 0.7 %, worst 1.6 %; reference 0.7 %, 1.7 %. It belongs to the method.

**A5 revised.** Bounce by bounce: one more bounce reuses the converting matrices and costs one application, 38 CPU-s
(0.011 CPU-h) per position for 8 transmitters, plus the window and table steps (not timed). Two or three extra bounces would give about
0.15–0.16 CPU-h per plate (estimated). Building a dense matrix per position is no longer worth it.

**What limits it now:** fits of patches with their own mesh (182 of 442 CPU-s) and the converting chains (155). If every defect patch used
the plain mesh, the plate would take about 0.09 CPU-h (estimated). An H100 port is not needed for the target.
Two-defect plate: about 0.35–0.4 CPU-h (estimated: four wall operators, twice the fits), first bounce, not measured.

# Full later-bounce build and final holdout (user approval of 2026-12-23)

**The four missed checks stay misses. Their limits are not changed.**
| check | limit | result | status |
|---|---|---|---|
| A1, spot B: every row improves or worsens ≤ 0.5 %, and worst and median fall with bounce 2 | worst must fall | worst 2.21 → 2.28 % | **miss** |
| A2, S1 150 kHz band: timing, size and shape match at P3, P5 and P7 | all three receivers | P5 correlation 0.76 (limit 0.85) | **miss** |
| B, fast version against its reference, P1 | ≤ 0.5 % in every row | S1 0.51 %, spot B 0.71 % | **miss** |
| C1, translated field on the other rim, margin 4 | ≤ 0.5 % at every point | 0.57 % at one of 14 | **miss** |

## C2 registration (written before any result of this step; case (d) not opened)
**Method L2** (module `examples/dsm_full_method.py`; engine: Part B fast version, 160 nodes, drop 1e-3, late chains cut at 415 µs).
For one recess it is method L exactly.

    dress(y):  solve a = y + G s6 T s6 a over the recesses;  return T y + T w6 (a − y)     (one recess: T y)
    b_0 = dress(inc);  a_1 = M w b_0
    a_(j+1) = M s dress(Π s a_j);  bounce j is received through dress(w a_j)

- w, s = √w: wall masks, margin 4, roll 3 (frozen e). w6, s6: interaction masks, **margin 6**, roll 3, with the table cleaned by rule
  C1c. Margin 6 was chosen from the internal check only (0.57 → 0.09 %).
- Direct parts are paired early / late as before. M connects every pair of recesses.
- Π: keep −40 … 420 µs, 20 µs tapers.

**Rule for the number of bounces (same at every position and case).** c_j = largest change that bounce j makes to any signal (all
receivers, bursts 100–300 kHz, 0–400 µs), as a fraction of the method's own total up to bounce j. Stop at the first j ≥ 2 with
c_(j−1) < 0.5 % and c_j < 0.5 %; all bounces up to j are kept. The rule never uses a direct run. The rest is bounded by travel time: a
bounce whose earliest arrival is after 400 µs cannot change the signals, so the series always ends.
*Early stop:* the agreed rule also allows stopping where fewer bounces already give training grade. That needs a direct run, so it can't be a rule for
new positions. The first J that meets training grade at S1 is reported, and the rule above is what gets frozen.

**Checks before the freeze**
1. Interaction, margin 6: spectral radius < 1 at every bin; iteration equals the direct solve to 1e-6; margin 8 against 6 ≤ 5e-3; translated
   field ≤ 5e-3 at all 14 points.
2. Reduction: `dress` for one recess and bounces 1–3 at S1 in the 150 kHz band against the dense matrices of Part A, ≤ 5e-3 of the total.
3. Cross pairs S1→S3 and S3→S1 of the fast walls were never checked. At seven bins against `first_bounce_gen` for unit-size random
   columns, scattered by the table, with all chains and no interpolation: A0 ≤ 1e-2 and total ≤ 5e-2 (the reference's own grid
   error was 1–2 % of the converting part).
4. Π at S1: each edge moved on its own (end 410, 440, 520 µs; start −20, −80 µs; tapers 10, 40 µs). The total signal changes by
   **< 0.2 %** in every row.
5. For each bounce: wraparound (with against without Π, and end 420 against 520 µs) and causality (content more than 10 µs before the earliest
   possible arrival ≤ 5e-3 of the total).

**P5.** Residual per slice and burst after the final bounce, against arrival times and sizes of possible causes. Nothing is tuned to it.

## C3 registration: the one-time comparison
- Everything is committed first; the commit id is written into the result file. The program refuses a second run.
- Method signals of all cases are computed and saved before any direct record is opened.
- Cases: **(d)** S1 + S3 from P1 and **(d) − (b)** (true holdouts), **(c)** S2 from P1 and **spot B from P2** (regressions; both were
  compared before with the first bounce only). (b) is repeated from step C2 for the difference.
- Verdicts as in Part E: 1 % test (envelope ≤ 1 %, phase ≤ 0.005 periods in every counted row) and training grade (envelope ≤ 5 %,
  phase ≤ 0.01 periods), 0–400 µs. Counted rows as before. For (d) − (b) each case uses its own number of bounces.
- Failures are reported, with where the error starts. No change follows from them.
- Known omissions: near fields between the recesses (estimate 1e-4 at the burst centres, up to 3e-2 at 24 and 450 kHz), recess → PZT → recess
  returns, corner diffraction.

## C2 results (before the freeze; (d) not opened)
**1. Interaction, margin 6: pass, frozen.** Spectral radius ≤ 0.470 (median 0.310). The iteration equals the direct solve to 6e-11. Margin 8 against
6 changes the signals by ≤ 1.0e-4. Translated field ≤ 8.9e-4 at all 14 points (limit 5e-3).

**2. Reduction: pass.** Bounces 1–3 at S1 (150 kHz band) against the dense matrices: ≤ 6.5e-4 of the total (limit 5e-3).

**3. Cross pairs S1 ↔ S3:** A0 arriving at the recess ≤ 5.1e-6, total ≤ 2.5e-2 (limit 5e-2). The registration says "scattered by the table" for A0.
Read that way, one of 14 points misses the 1e-2 limit (1.3e-2, S3→S1, 460 kHz), because the table mixes in converted waves. The
program's own pass mark used the arriving A0, a choice made before the result.

**4. Window Π at S1: pass.** Change of the total signal (limit 0.2 %): end 410 / 440 / 520 µs 0.018 / 0.024 / 0.043 %; start −20 / −80 µs
0.023 / 0.048 %; tapers 10 / 40 µs 0.012 / 0.018 %.

**5. Bounces at S1** (fractions of the total signal, worst row)

| bounce | size | wrap without Π | end 420 vs 520 µs | content before the earliest arrival |
|---|---|---|---|---|
| 1 | 84.6 % | 0 (no window before it) | 0 | 1.3e-3 |
| 2 | 11.7 % | 2.4 % | 4.2e-4 | 5.7e-4 |
| 3 | 2.9 % | 20 % | 3.3e-4 | 2.2e-4 |
| 4 | 0.69 % | 314 % | 2.0e-4 | 1.0e-4 |
| 5 | 0.12 % | 1,185 % | 9.6e-5 | 2.0e-5 |
| 6 | 0.026 % | 2,263 % | 4.7e-5 | 6.6e-6 |

Causality passes for every bounce (limit 5e-3). Without Π the wrapped content grows without limit, so Π is essential.

**Number of bounces from the rule:** S1 6, S1 + S3 6, S2 4, spot B from P2 4.

**S1 against case (b)** (21 rows; opened before, not a holdout)

| bounces | worst envelope | median | worst phase | pass 1 % | training grade |
|---|---|---|---|---|---|
| 1 | 8.19 % | 5.90 % | 0.0123 | 0 | fail |
| 2 | 2.86 % | 1.93 % | 0.0048 | 2 | **met** |
| 3 | 2.84 % | 1.97 % | 0.0047 | 3 | met |
| 6 (rule) | 2.77 % | 1.96 % | 0.0046 | 3 | met |

Training grade is first met with 2 bounces. The 1 % test still fails.

**P5 residual at S1** (total 0.8–3.5 % of the signal; it starts after 250 µs). Peaks at P5 in µs, with the arrival expected for A0 on four loops that
the method leaves out (straight paths; delay taken from the main arrival, so about ±10 µs):

| burst | residual peaks | S1–P1–S1 | S1–corner–S1 | S1–P2–S1 | S1–P8–S1 |
|---|---|---|---|---|---|
| 150 kHz | 330, 354, 388 | 299 | 336 | 360 | 394 |
| 200 kHz | 277, 313, 330, 342, 372 | 275 | 311 | 334 | 366 |
| 250 kHz | 279, 296, 326, 339, 351, 371 | 272 | 307 | 329 | 360 |
| 300 kHz | 282, 296, 307, 327, 339, 352, 371, 399 | 279 | 313 | 335 | 366 |

Likely causes, in order:
1. *PZT returns* (recess → PZT → recess). P1's rim is 40 mm from S1. An earlier measurement scales to about 0.4–0.9 % of the signal peak at close
   range and 0.2–0.4 % at 120 mm. The residual peaks at P5 are 2–3 %, so single returns look too small to explain all of it.
2. *Corner diffraction* at (0, 0), 117 mm from S1: timing fits at 150–300 kHz. Its size was never measured.
3. *Converting-corner approximation* near the ends of the angle ranges, largest at 300 kHz.
4. *Mesh and table error*, 0.5 % median at S2.
With this many candidates, matching times are not proof. Nothing was tuned.

## Freeze (2026-12-23)
Frozen by the commit that adds this section: method L2 with wall margin 4, interaction margin 6, Π −40 … 420 µs, 160 nodes, drop 1e-3, and the bounce rule. Next:
`python -m examples.dsm_final_holdout final`, once.

## C3 results: the one-time comparison (`full_method/C3_final_holdout.json`, method frozen at cf3a8c7)
**Training grade is met on every case. The 1 % test fails on every case.** One run, no change afterwards.

| case | type | bounces | counted | pass 1 % | 1 % test | training grade | worst env | median env | worst phase |
|---|---|---|---|---|---|---|---|---|---|
| (d) S1 + S3, P1 | holdout | 6 | 21 | 2 | FAIL | **MET** | 3.09 % | 2.24 % | 0.0050 |
| (d) − (b) | holdout | 6 / 6 | 21 | 1 | FAIL | **MET** | 4.62 % | 2.69 % | 0.0064 |
| (c) S2, P1 | regression | 4 | 21 | 19 | FAIL | **MET** | 1.13 % | 0.50 % | 0.0017 |
| spot B, P2 | regression | 4 | 49 | 15 | FAIL | **MET** | 3.86 % | 1.32 % | 0.0065 |

Before (first bounce only): (c) worst 1.39 %, median 0.49 %; spot B from P2 worst 3.8 %, median 1.5 %; (d) not computable.

**Where the error starts** (worst envelope per slice, µs)

| case | 0–150 | 150–200 | 200–250 | 250–300 | 300–350 | 350–400 |
|---|---|---|---|---|---|---|
| (d) | 0.9 % | 2.1 % | 3.5 % | 7.3 % | 6.1 % | 5.1 % |
| (d) − (b) | 1.2 % | 1.8 % | 2.7 % | 6.2 % | 9.2 % | 11.1 % |
| (c) | – | 0.2 % | 0.3 % | 0.8 % | 1.1 % | 1.8 % |
| spot B, P2 | 0.3 % | 0.8 % | 2.8 % | 2.5 % | 4.4 % | 7.0 % |

- The error grows with time and with frequency (worst at 270–300 kHz), as for S1 alone.
- (d) − (b) is the smaller added signal of S3, so its margin to the 5 % limit is thin: 4.62 % (P5, 300 kHz).
- Spot B from P2 did not improve in its worst row (P7, 300 kHz). Later bounces are not what limits it.
- Arrival differences stay ≤ 0.0019 periods.
- (d) is one pair of recesses at one gap (21.5 mm), one transmitter and three receivers.

Timing with later bounces (8 transmitters, one thread): one defect 550 CPU-s (one run); two defects 1,922 CPU-s (sum of parts timed separately;
the all-in-one run was stopped at low system memory). Plan: `docs/dsm-dataset-build-plan.md`.

# Dataset preparation, CPU part (registered 2026-12-23, before any result below)
Frozen method L2 stays unchanged and is the reference for steps 2-4. No GPU work until the user says so.

## P2. Thinner-map test: registration
**Pattern ("1 in 4").** Number the node lines of the plain plate mesh 0 ... 1000 along x and along y (2.5 mm elements, 5 node intervals each). Keep the
nodes whose x number AND y number are both even, on both faces, all three directions. Line positions repeat every 5 mm: 0, 0.894, 2.206, 2.794,
4.106 mm. The pattern has the symmetry of the square plate, so the symmetry images of a map see the same pattern. Largest gap between lines 1.312 mm.
Rings as in L2 (25, 30, 35 mm, +-0.6 mm): about 700 of 2,836 node pairs are used per defect.

**Fit.** Same least squares, wave set and order limits as L2, on the kept nodes only.

**Shifts.** u = position of the defect centre in the 5 mm pattern cell (mm), the same for every defect and transmitter of a case:

| # | u | note |
|---|---|---|
| 1-4 | (0,0), (2.5,0), (0,2.5), (2.5,2.5) | defect centre on an element corner: true recorded nodes on plain patches |
| 5 | (1.55,1.55) | **worst case**: centre as far as possible from the nearest kept nodes, 0.928 mm |
| 6-9 | (1.55,0), (3.45,1.55), (0.45,3.45), (4.5,0.7) | other off-corner positions |

**Values at shifted points.** No node was recorded there. Full-node fit (exact at any point) + the fit's residual, interpolated from the recorded nodes by a local
quadratic least squares. The error of a thin fit comes only from that residual, so it must be kept. Check: at recorded nodes left out of
their own interpolation, the interpolated residual must match to 30 % rms. If not, shifts 5-9 are reported as inconclusive.
A recorded node is used directly when the point coincides with it.

**Judged.** Whole method (first path, interaction, walls, bounces by the rule) with thin fits for incident and received waves, against L2 with full
fits: ||difference|| / ||L2 signal|| over 0-400 us, for every receiver and burst (100, 150, 200, 250, 270, 285, 300 kHz), on S1, S2, S1 + S3,
spot B from P1 and from P2, and (d) - (b) relative to the L2 (d) - (b) signal.
**Limit: < 0.2 % for the worst signal of the worst shift.** No average is used.

### P2 amendment (2026-12-23, before any judged result): a second fit from the same kept nodes
Quick look at a few frequencies of two patches (S2_P3, S1_P3; not the judged signals): L2's full fit leaves a smooth residual of 5-15 % of the field, because the time split
and the record end cut the waves. Fewer nodes average this residual differently: the registered plain thin fit (**V1**) is off by 0.5-0.7 % in the incoming field at
200-300 kHz. V1 is still judged as registered and reported.

**V2, "rebuild, then L2's own fit".** Same 1-in-4 pattern, same shifts, same judging, same limit (< 0.2 %, worst signal of the worst shift).
1. The values at the full set of ring nodes are rebuilt from the kept ring nodes by one real matrix G per defect position, the same for all frequencies and
   directions: minimum-norm interpolation with the band-limited kernel 2 J1(K r) / (K r), K = 1.1 x the largest wave number in use (A0 at 469 kHz),
   regularisation 1e-6.
2. L2's full-node fit is applied to the rebuilt values.
Fixed now; no setting is changed after judging. V2 decides whether step 7 may use thin maps, V1 is for the record.

### P2 repair (2026-12-23, after the first V1 run, before any V2 result)
The first V1 run gave differences up to 1e5 on spot B. Cause: the *test's* resampling, not the thin fit. On three healthy patches (S3 from P1; spot B as seen by P5
and by P8) part of the rings was not recorded (8-22, 8-10 and 119-154 of about 700 points per shift lie up to 5, 4 and 21 mm from the nearest recorded node). There the local
quadratic had weights of 1e2-1e13. On the 17 other patches no point is more than 1 mm from a node and the weights sum to at most 10.4: their data stay as they are.
The held-out check missed this because it only tests places where nodes exist; the distance check below is added.
- A pattern point more than 1 mm from every recorded node is left out of the thin fit. L2's full fit does not have nodes there either (same information, thinned).
- If the weights of a remaining point sum to more than 12, a truncated fit is used (relative cut 1e-2; degree 2, 1, 0: first one with sum <= 3).
- Same rule for all shifts, V1 and V2. V1 is judged again; the first run stays on file as `P2_thin_maps_V1_first_run_invalid_spot_B.json`. Limits unchanged.
- V1 already fails without spot B: 0.39 % on (d) - (b).

### P2 result (2026-12-23): both thin fits FAIL the 0.2 % limit
Worst signal over all receivers and bursts, difference to L2:

| case | V1 plain, 9 shifts | V1, shifts 1-4 (real nodes) | V2 rebuild, 9 shifts | V2, shifts 1-4 |
|---|---|---|---|---|
| S1 | 0.145 % | 0.040 % | 21.6 % | 0.61 % |
| S2 | 0.175 % | 0.026 % | 30.9 % | 0.25 % |
| S1 + S3 | 0.182 % | 0.042 % | 26.6 % | 0.63 % |
| (d) - (b) | 0.190 % | 0.044 % | 28.1 % | 0.43 % |
| spot B, P2 | **0.222 %** | 0.067 % | 19.3 % | 0.45 % |
| spot B, P1 | **0.563 %** | 0.096 % | 28.9 % | 0.46 % |

- **V1: failed**, by spot B at shifts 5-8 (defect centre not on an element corner). The two worst values, 0.54 and 0.56 %, are at P5, whose healthy patch lacks part of its ring;
  0.22 % at P7 is on a complete patch. How much of this is the test's own interpolation of the residual is not separated, so it is counted fully.
- **V2: failed** also on real nodes. The rebuild is close to singular and magnifies small inconsistencies. Dropped. The quick look that suggested it had only tested the sum
  of the early and late parts at four frequencies.
- Observation, not a verdict: with the defect centre on an element corner (2.5 mm grid) V1 stays below 0.1 % for all four possible positions in the pattern.
- No further variant is tried on these cases. Step 7 needs the user's decision.

## S4. Faster chain ("L2f"), setting fixed 2026-12-23 on differences to L2 only, before looking at the direct runs
Fixed: 160 coarse frequencies (L2's own), class drop 3e-3, no wall term above 440 kHz; everything else is the same arithmetic done faster
(stored wall matrices, 15-point interval search, single-precision products, quick full-ring fits, one stored interaction matrix per bin).
Tried and rejected against the 0.5 % limit (worst signal): 40 nodes 1.0-1.5 %; 60 nodes 0.61-1.24 %; cut at 420 kHz 1.05 %, at 400 kHz 1.34 %; reciprocity for the cross wall
0.9-2.7 %; leaving out any wall 21-76 %.
Finding: L2's own 160-node interpolation is not converged matrix by matrix (up to several % for the small S0 <-> SH0 part), so fewer nodes cannot be shown to be safe.

## S3. Memory of a complete two-defect plate: result
Old run, measured stage by stage (`S3_memory_before.json`; walls built coarsely, same stored size): peak **4.56 GB** in one process.
1. The fit tables of all frequencies stay loaded for the whole run: 1.33 GB. 2. Interaction operators in double precision: 0.52 GB.
3. The rest of the rise to 4.56 GB comes after the walls are ready (2.7 GB): the bounces, with full-length signals of 392 channels held several times (not split further).
With another program using memory there was not enough left, and the system stopped the run.
Fix: tables read one frequency at a time, fits solved in batches, one single-precision interaction matrix per bin, bounces summed as spectra, signals made one transmitter at a time.
New complete run (8 transmitters, 392 signals, all parts): peak **1.51 GB** cold, 1.45 GB warm. Same signals as L2 to 1.5e-7 with L2's walls.
Four complete warm plates side by side: lowest free memory 3.56 GB, starting from 8.25 GB.

## S4. Result of the faster chain (L2f)
| case | worst difference to L2 (limit 0.5 %) | worst envelope vs direct run | worst phase (periods) | training grade |
|---|---|---|---|---|
| S1 | 0.146 % | 2.78 % | .0046 | yes |
| S2 | 0.101 % | 1.13 % | .0017 | yes |
| S1 + S3 | 0.191 % | 3.09 % | .0050 | yes |
| (d) - (b) | 0.170 % | 4.60 % | .0064 | yes |
| spot B, P2 | 0.104 % | 3.86 % | .0065 | yes |

The direct runs had been opened before: this is a regression check, not a new holdout. The 1 % test still fails, as for L2.

One thread, nothing else running, complete runs (CPU s; clock time within 3 %):
| | L2 | L2f cold | L2f warm (walls of the same positions and diameters stored) |
|---|---|---|---|
| one defect (4 bounces) | 550 | **232** | **43** |
| two defects (6 bounces) | 1,922 (sum of parts) | **591** | **87** |

Two defects, cold: wall construction 503, fits 41, signals 25, interaction 8, rest 14. Wall use fell from 916 to 3 s. Fits are run on plain mesh patches (what a whole-plate map gives).
Four at a time each plate takes 1.39 x longer (measured, warm).

# Dataset preparation, GPU part (user go-ahead 2026-12-24)

## G0. Decisions of the user, 2026-12-24
- **Healthy maps: thin maps ("1 in 4", fit V1), defect centres on the 2.5 mm mesh grid only.** They FAILED the full 0.2 % test of P2 (worst 0.56 %, off-grid shifts)
  and are accepted for grid positions only (worst 0.10 % over the four possible grid positions). Off-grid centres are rejected in code.
- Dataset limits: rims at least 40 mm from PZTs and plate edges, at least 20 mm from each other.
- At least 3 GB RAM stays free for other programs; checked before every job.
- Order: 30 x 0.75 mm simulation, thin P1 and P2 maps, the 6 remaining tables if the simulation is training grade, then a pilot of 10 plates.

## G1. Registration: 30 x 0.75 mm against a direct simulation (written before any run)
**Spot Z = (82.5, 182.5) mm**, 30 x 0.75 mm sharp-corner recess, transmitter P1, receivers P3, P5, P7, bursts 100-300 kHz (21 signals, as (b), (c), (d)).
82.5 mm from the nearest edge; on no symmetry line; 38 mm or more from every spot used before and from their mirror images.
**Runs.** Own healthy run (the mesh has a new layer split, 0.75 + 2.425 mm, and a new patch), with ring maps at Z and its images for P3, P5, P7; then the defect run.
Patch: R 15, half side 20 mm, 3 inner and 4 outer rings. 500 mm plate, 8 PZTs, same step DT0, 97,575 steps, same recorder as the earlier runs.
**Checks before the runs.** Stable step on a 100 mm plate: limit 6.711 ns with and without the recess, DT0 / limit 0.687: passed. Low-memory set-up: signals
bit-identical to the old set-up on a 250 mm plate. In the runs: same points and elements in both, dropped elements exactly the recess, constraints differ only at unused nodes,
removed volume equal to the cylinder to 1e-6, residual <= 1e-12, stability test passed.
**Method.** L2f as committed (S4), table D30_d0.75_g1800, fits from the new healthy run. The prediction is computed, saved and committed BEFORE the defect record is compared.
**Verdicts, once:** training grade (envelope <= 5 %, phase <= 0.01 periods) and the 1 % test (envelope <= 1 %, phase <= 0.005), 0-400 us, same code as before.
If training grade fails: stop, no further tables, no pilot.

## G2. Registration: thin whole-plate maps, P1 and P2 (written before the runs)
Plain healthy mesh, "1 in 4" pattern, all kept surface nodes of both faces, same step, recorder and record length. Checks before any use:
1. Run accepted (residual, stability); its healthy voltages against the stored healthy runs of 2026-12-20: reported.
2. Fits at spot B (300, 150), all 8 transmitters, against the stored full-ring fits of B, as signals of the full method (392 signals): **<= 0.2 %** each. B is a grid position.
3. Signals of columns P1 and P2 at B against the stored L2 signals: **<= 0.5 %** (the budget of the faster chain).
4. Spot Z from the thin P1 map against the prediction of G1 (full rings, other mesh): reported.
If 1, 2 or 3 fails: stop.

## G3. Registration: pilot of 10 plates (written before any pilot signal exists)
Positions in mm; all on the grid, all within the limits (checked by code). The pilot shows that generation works. It does NOT show accuracy at untested positions.

| plate | defects | why |
|---|---|---|
| A1 | 20 x 0.75 at (80, 422.5) | hard spot: near a corner and its PZT |
| A2 | 30 x 1.5 at (135, 55) | hard spot: rim 40 mm from the edge |
| A3 | 40 x 0.75 at (397.5, 262.5) | hard spot: rim 40 mm from PZT P4 |
| A4 | 20 x 1.5 at (217.5, 312.5) | interior |
| T1 | 30 x 0.75 at (152.5, 330) + 20 x 2 at (340, 187.5) | reused positions, two depths |
| T2 | 30 x 2 + 20 x 0.75, same positions | reused, stored walls |
| T3 | 30 x 1.5 + 20 x 1.5, same positions | reused, stored walls |
| T4 | 40 x 1.5 at (235, 180) + 20 x 1.5 at (265, 220) | rims 20 mm apart, the minimum |
| T5 | 40 x 2 at (125, 205) + 30 x 2 at (355, 375) | far apart |
| T6 | 40 x 0.75 at (305, 110) + 40 x 2 at (115, 360) | two depths |

**A plate is rejected, logged and not saved** if: the bounce rule is not met; the interaction does not converge; any value is not finite or a signal is empty; or more than 5e-3 of a signal
lies earlier than 10 us before the first possible arrival (5400 m/s, rim to rim). Limits are not changed after seeing results.
**Stored walls.** They are built with the largest order limits of the three depths, so they depend on positions and diameters only. T2 and T3 are repeated with walls built from nothing in an empty
folder: the signals must be identical bit by bit. Walls with a plate's own (smaller) order limits, as in the frozen method: signals within **0.01 %** (T2 and T3).
**Labels.** Every file is read back: labels equal the plan, limits hold again, file hash. Blind check: the first arrivals of each file are compared with the arrival times of all ten sets of
labelled positions; the best match must be the file's own positions. Depths: the plate is recomputed from the labels read from the file (T2, T3) and must match it; T1, T2, T3 must differ from each other.
**Timing.** All ten plates with 4 workers if memory allows (3 GB stay free); otherwise with as many as fit, and that is reported.

## G1 result (2026-12-24): PASS, training grade and the 1 % test
- Table D30_d0.75_g1800: N 23, 27 orders, largest residual 9.0e-11, 10 fallbacks.
- Runs: healthy 2,478 s, defect 2,452 s of stepping; largest residual 6.4e-16, stable; 34.0 M unknowns; peak RAM 3.9 GB; never less than 4.0 GB of RAM free. All mesh checks passed.
- Prediction committed at 6f53ef2, before the defect record existed. Bounce rule met after 4 bounces.
- **Worst envelope error 0.62 %, median 0.21 %; worst phase 0.0008 periods; 20 of 20 counted signals pass both tests.** By receiver: P3 0.22 %, P5 0.22 %, P7 0.62 %.
- Not counted: P3 at 100 kHz (5 % of its energy lies before 400 us; existing rule). It would also pass (0.59 %).
- This is one position and the shallowest depth. The 2 mm deep recesses were 1.1-4.6 % at their spots, so 1 % is not claimed for the other sizes.

## G2 result (2026-12-24): PASS
- Runs P1 and P2: 2,662 and 2,644 s of stepping; residual <= 6.3e-16; stable; 500,722 nodes, 11.8 GB each on E:. Re-cut by node and checked. One re-cut wrote through a memory map and pulled free RAM
  down to 0.6 GB for under a minute (rule: 3 GB); replaced by plain file writes.
- Healthy voltages against the runs of 2026-12-20: 1.5e-6 and 1.4e-6.
- Spot B, 8 transmitters, 392 signals, thin against full rings: **worst 0.14 %**, median 0.02 % (limit 0.2 %). Columns P1 and P2 against L2: **0.13 % and 0.14 %** (limit 0.5 %).
- Path a -> b against b -> a at B, 0-400 us: median 0.7 %, worst 1.6 %. The raw spectra disagree by about 20 % because they also hold content after 400 us, which the method does not claim.
- Correction: `dsm_plate_lean.plate` used the healthy record of P1 for all columns. That only affected the earlier timing plates (their signals were never used for a verdict on other transmitters);
  the dataset code now passes the right record for each transmitter, taken by symmetry from the P1 and P2 runs.
- The 0.2 % failure of thin maps off the grid stands: they are used for grid positions only.

## G4. Registration: wall reuse (user, 2026-12-24; to run after the pilot, before any dataset generation)
1. **Across diameters.** Walls stored at the 40 mm order limits (largest of its depths); each recess applies its own order masks. Tested for 20, 30 and 40 mm.
2. **One hole to two holes.** The stored A -> A and B -> B walls are reused; only A -> B and B -> A are built.
Each against a run from scratch (walls built for that case with its own limits, same method L2f) on S2 (20 mm), S1 + S3 (40 and 20 mm) and (d) - (b); 30 mm at spot Z. All bursts 100-300 kHz,
0-400 us. **Limit 0.1 % waveform difference in every signal.** Reported: pass or fail and the time saved for each. If one fails, that case keeps the walls built from scratch. No full dataset.

### G3 blind label check: first run FAILED, cause in the check; correction written before the second run (2026-12-24)
First run (`G3_labels_first_run_failed.json`): T1's positions were the best match for every plate, so 7 of 10 plates failed, and T1-T3 matched only by accident.
Cause: the envelope (Hilbert transform) treats the record as periodic. Signal still present at 450 us therefore appeared at t = 0 (0.5-1.0 of the peak), and the first arrival was read as 0.2 us for most pairs.
The data are quiet there: raw samples before 20 us are <= 0.31 % of the peak. Correction: cos^2 taper from 400 us to the record end and zero padding to 4 x the length, only inside `onset`.
Threshold (2 %), score and pass rule (best match = the file's own positions) are unchanged.

### G3 blind label check, second run: FAILS on 4 of 10 plates (A3, A4, T2, T6); no further change to it
Own positions are the best match for A1, A2, T1, T3, T4, T5. T2 has the same positions as T1 and T3. The result stays a fail.

### G3 extra blind test (added after that failure, written before its first run; it does not replace the failed check)
**Question:** do the signals themselves point to the labelled positions? `python -m examples.dsm_pilot locate`.
- Delay-and-sum image at 200 kHz from all 56 pairs: envelope (corrected as above), each pair divided by its largest value in 0-400 us, read at (|x - a| + |x - r|) / 3.13 mm/us + 25 us
  (A0 group speed; half the 25 us burst + about 12 us filter delay), averaged over pairs. Grid 2.5 mm, 60 to 440 mm in x and y, no use of the labels.
- **Pass, one recess:** the highest point lies within 30 mm of the labelled centre. **Two recesses:** the highest point lies within 30 mm of one centre, and the highest point more than 50 mm
  from it lies within 30 mm of the other centre (T4, whose centres are 50 mm apart: only the first condition, within 30 mm of either centre).
- Also reported (diagnosis of the failed check): measured first arrivals against the labelled S0 and A0 travel times.

### G3 extra blind image test: FAILS on 10 of 10 plates (run once, 82aeb7d); it has no shown power
Highest points lie 50-360 mm from the nearest labelled centre (`G3_locate.json`). Control run afterwards (`examples/dsm_pilot_locate_control.py`): on the direct simulations, whose positions are certain,
the same image misses by 276 mm (S1), 141 mm (S2) and 228-274 mm (S1+S3). It therefore cannot find a recess there either, and says nothing for or against the labels. Weakness of the control: 3 pairs
(one transmitter), not 56. Neither blind check is counted as passed.

**Exploratory, found after both failures, so not a registered pass:** earliest measured onset minus the S0 travel time of a position set, over the 56 pairs. With its own labels every plate gives +17.1 to +20.6 us
(burst onset and filter delay), and this is the largest value of its row in 10 of 10 plates. Most wrong sets need echoes before their S0 time (down to -105 us), but not all: A1 against T6 gives +17.9, A4 against T5 +16.4 us.

### G3 recompute check (written before its first run)
`python -m examples.dsm_pilot recompute`: for each saved file read **only its labels**, compute the plate again from them with the stored walls, and compare with the saved signals.
**Pass:** all 56 x 7 float32 signals identical, in all 10 files. This shows that labels and signals belong together; it cannot find an error that the generator makes both times. The link from
label to true position rests on the direct simulations only (S1, S2, S1+S3, B, Z; transmitter P1, and P2 for B).

### G3 stored walls against a run from nothing: PASS, identical (T2, T3; 2026-12-24)
All signals of T2 and T3 are bit-identical with stored walls and with walls built from nothing (`G3_cold_T2.json`, `G3_cold_T3.json`); 37 instead of 581 CPU-s per plate (16 times less).
The third run ("own order limits", difference 0.0) adds **no** evidence: the order limits do not depend on depth at 20, 30 or 40 mm (0 of 2421 entries differ), so it built the same walls again.
Memory: a plate needs up to 2.33 GB, not the 1.55 GB assumed; the requirement is now 2.35 GB.

### G3 recompute check: PASS, 10 of 10 files identical (`G3_recompute.json`)
Each plate computed again from only the labels in its file: all 392 float32 signals identical, 15-46 CPU-s per plate. Labels and signals belong together; an error made both times would not be seen.

### G3 pilot result (2026-12-24, `G3_pilot.json`)
10 of 10 plates accepted, none rejected: all converged (3-5 bounces), finite, pre-arrival signal at most 0.34 % (limit 0.5 %), reciprocity at most 3.5 %. All 9 sizes are included.
2042 s with 2 workers, 3934 CPU-s, lowest free RAM 3.75 GB. **The time for 4 workers could not be measured:** at 2.3 GB per plate only 2 fit beside the 3 GB reserve.
From nothing: one recess 143-238 CPU-s, two recesses 651-937 CPU-s. With stored walls: two recesses 34-38 CPU-s.
Failed and kept as failed: blind arrival check (4 of 10 plates), extra image test (10 of 10, no shown power).
**The pilot shows that generation works, not that untested positions are accurate.**

### G4 result: wall reuse PASSES in both kinds (judged once, 1519d94, `G4_wall_reuse.json`)
Worst waveform difference to the run from scratch; limit 0.1 %; transmitter P1; 21 signals per case (3 receivers x 7 bursts), 49 at Z; same number of bounces everywhere.
| Case | across diameters | one hole -> two holes | both |
|---|---|---|---|
| S2, 20 mm | 0.0055 % | | |
| Z, 30 mm | 0.0074 % | | |
| S1, 40 mm | 0 (own limits = 40 mm limits: no evidence) | | |
| S1 + S3 | 0.0085 % | 0 | 0.0084 % |
| (d) - (b) | 0.0156 % | 0 | 0.0155 % |

The zeros of one hole -> two holes are expected: a self wall depends on its own position, order limits and radius only.
**Time (CPU-s for walls).** One hole -> two holes: S1 + S3 needs 304 instead of 598, saves 294 (49 %) when both one-hole walls are already stored.
Across diameters: one self wall at the 40 mm limits costs 185-206, against 112-117 (20 mm), 153 (30 mm), 181 (40 mm) with own limits. All three diameters at one position: about 196 instead of 449, saves 56 %.
For a position used with **one** diameter it is slower: +76 % at 20 mm, +27 % at 30 mm, and the file is 76 instead of 31 or 51 MB. It pays only where a position is used with several diameters.
Not tested: transmitters other than P1, and other positions.

## H. Label tests before the dataset (user, 2026-12-24). Registered before any of these plates was generated
**Generator used:** the final one, with walls stored at the 40 mm order limits for every recess (H0). CPU only. No full dataset.

### H0. Changes to the generator (made before the tests)
- One wall per pair of centres, at the 40 mm order limits. These limits do not depend on any table (0 differences with and without the table limits), and they cover every diameter up to 40 mm at any depth.
  A recess above 40 mm, or one that needs higher orders, is refused.
- Memory: the fits no longer hold their spectra twice (1.99 -> 1.29 GB); a plate with stored walls needs 1.42 GB. Both bit-identical to before (A2 fits, T6 signals). Walls are built in processes of their own: 0.46 GB each.
- `dsm_dataset_run`: stages walls, fits, plates; 3 GB of RAM stays free at all times.

### H1. Decisive test: true and wrong labels against the direct simulations
Plates are made **from labels only** by the plate generator and read back from their files (every 54th sample). On the saved L2 signals, thinning did not change any frozen verdict (5 cases).
- Direct runs: B from P1 and from P2 (7 receivers), S1, S2, S1+S3 and Z from P1 (3 receivers): 6 comparisons, 7 bursts, 0-400 us, frozen judging code and limits.
- **Known beforehand:** the same method was compared with these runs before, so agreement with true labels is expected. New here: the whole generator from label to file, and the wrong labels.
- Wrong labels, one at a time: x and y swapped; mirrored (500 - x); wrong diameter (40 -> 30, 20 -> 30, 30 -> 40; for S1+S3 only S1, otherwise the 20 mm gap is broken); wrong depth (2 -> 1.5, 0.75 -> 1.5 mm; both recesses);
  sensors renumbered (every signal labelled P_k is taken from P_(k+1)).
- **Pass per comparison:** the true label meets training grade (envelope <= 5 %, phase <= 0.01 periods in every counted signal), and **each** of the five wrong labels fails training grade **and** has a median envelope error at least
  3 times that of the true label. H1 passes only if all 6 comparisons pass. The 1 % test is reported.
- Known weakness: some signals cannot change under a wrong label. Swapping x and y leaves P1 -> P5 unchanged, and mirroring turns P1 -> P3 into P3 -> P1, which is the same by reciprocity. The median over all signals still has to move.
- Reported without a limit: only S3's depth wrong in S1+S3.
- S1 is 39.75 mm from P1, under the dataset limit of 40 mm. These test plates use 39.5 mm; the dataset limit stays 40 mm.

### H2. Symmetry copies
Copies: S1+S3 mirrored left-right and rotated by 90 degrees, S2 mirrored on the diagonal, Z rotated by 180 degrees, B mirrored top-bottom. Each against a plate generated at the copied position (its own walls and fits).
**Pass:** worst waveform difference <= 0.5 % over all 392 signals, 0-400 us; copied labels equal the planned ones; all 56 pairs present once. Control: the same comparison without renumbering the sensors must differ by more than 5 %.
Known weakness: the generator itself uses this symmetry for the healthy plate, so the copies test the walls, the labels and the numbering, not the symmetry of a real plate.

### H3. The pilot's failed blind check
The unchanged arrival check (200 kHz, 2 % onset, spread about the median offset) on the direct simulations, with the pairs these have (14 for B, 3 otherwise). Candidates: the 10 pilot position sets and the 5 true cases.
**Rule:** if the own positions are not the best match on every one of the 6 direct runs, the check is retired as unreliable; its pilot failure stays on record. If they are, the 4 failed plates are examined further.
The generated plates are run through the same pairs for comparison only. Limit of the control: few pairs.

### H1a. Amendment (2026-12-24, written after generation and BEFORE any comparison with a direct run)
**Result of the generation:** 18 of 31 plates accepted. The generator **refused** 13, all with a recess at S1 (100, 60) or an image of it, among them the true plates S1 and S1+S3: 0.53-0.82 % of a signal
before the first possible arrival (limit 0.5 %), in 1-3 of 392 signals. The limit is not changed, and none of these plates is data.
- H1 cannot be judged for S1 and S1+S3 from generated files, as registered. Their signals are therefore saved separately (`refused/`, marked in the file) and compared under the same rules, for this test only.
- The result states for each comparison whether the generator had refused the true plate. B (2 runs), S2 and Z stand as registered; S1 and S1+S3 count only under this amendment.
- H2 uses the refused files of S1+S3 and of its images in the same way.

### H results (2026-12-25, judged once, commit 65fc1ee)
**H1: all 6 comparisons PASS** (`H1_labels.json`). True labels at training grade in all six; the 1 % test is met only at Z. Median envelope error, true label against the best wrong label:
| Direct run | true: worst / median | best wrong label (median) | ratio |
|---|---|---|---|
| B from P1 | 2.29 / 0.96 % | depth 49 % | 51 |
| B from P2 | 3.86 / 1.32 % | depth 49 % | 37 |
| S1 (refused, H1a) | 2.78 / 1.97 % | diameter 54 % | 27 |
| S2 | 1.13 / 0.50 % | depth 63 % | 127 |
| S1+S3 (refused, H1a) | 3.09 / 2.23 % | diameter 49 % | 22 |
| Z | 0.66 / 0.28 % | diameter 59 % | 213 |

Only S3's depth wrong in S1+S3 (reported only): 38 %, ratio 17. **S1 and S1+S3 count only under amendment H1a: the generator refused these true plates.**
**H2: PASS**, 5 of 5 copies, worst difference 0.0034 % (limit 0.5 %); labels and numbering correct; without renumbering the difference is 529 % or more (`H2_copies.json`).
**H3: the blind arrival check FAILS on 4 of 6 direct runs** (B from P1, S1, S1+S3, Z; `H3_blind_on_direct.json`) and is **retired as unreliable**, by the rule. Direct and generated signals behave alike in it.
Its failures in the pilot stay on record. Control: 7 pairs for each B run, 3 otherwise (the registration said 14 for B; the two transmitters were judged separately).
**Mirrored walls** (`dsm_symmetry.wall_image`, not yet used by the generator): 20 pairs against independently built walls: 18 within 3e-6, 2 at 1.3e-3 and 1.6e-3. The first version had the sign of the wrong wave type.

### Open: why the generator refuses S1 (halted by the user, 2026-12-25; diagnosis unfinished)
`python -m examples.dsm_pre_arrival_check` (stopped after S1 and A3; B not run). S1, P7 -> P5, 100 kHz: 0.61 % before the arrival with walls, 0.02 % without walls; almost all of it lies more than 100 us before the
arrival. The direct run has none (P1 pairs, 1e-14 or less), the generator 0.01-0.06 % there. **Likely, not proven:** late wall echoes wrapping round the 1800 us period to the start of the record.
The limit (0.5 %) stays. It matters for the 500 plates: positions near a corner PZT may be refused.

### HOW TO RESUME (state of 2026-12-25)
Done: items 1, 2, 3 of the user's list, and item 4 (40 mm walls in the generator; memory 0.5 GB per wall, 1.3 GB per fit, 0.7 GB per one-recess plate, 1.35 GB per two-recess plate). Nothing is running.
1. Finish the diagnosis above; then estimate how many of the 500 planned plates would be refused.
2. Use `wall_image` in `Bench.wall` (build one wall per symmetry class), and test it at signal level (limit 0.1 %) before use.
3. In `dsm_dataset_run.NEED`, split plates into one recess (0.75 GB) and two recesses (1.4 GB). Free RAM fell to 2.88 GB once during the fits; the guard ended one own job.
4. Item 5: refresh the backup bundle on E: (last one ends at e414e2e). NOT done yet.
5. Item 6: final plan and time. Draft: `python -m examples.dsm_first500 plan` -> `F500_plan.json` (plan only). Walls and fits need about 60 GB: use E:, C: had 13.7 GB free.
   Measured: 21 walls in 1201 s with 8 workers (391 CPU-s each; about 230 alone), 17 fits in 141 s with 3 workers, 31 plates in 583 s with 1-3 workers.
6. Science log: add H0-H3. Not done yet. The full dataset and the first 500 are not started.

### Early signal at S1: the wrap-round explanation is WRONG (2026-12-25)
The blip sits at 20-60 us and comes almost only from bounce 1. With the input of bounce 1 passed through the time window (`dsm_first_bounce_window`, diagnosis only), S1 keeps 0.614 % (was 0.616 %) and the same 3 signals
over the limit; B is unchanged too. So late waves wrapping round are not the cause. Cleaning the fits in time was tried as well; that test is invalid (high orders blow up). The cause stays open. Method and limit are unchanged.

### H4. Mirrored and rotated walls in the generator (registered before the run)
The generator now stores one wall per symmetry class (first centre between P1, P2 and the plate centre) and mirrors or rotates it (`wall_class`, `wall_image`). Test: B, B_swapped, Z, Z_op4, S2, S2_mirrored, S1S3_swapped,
S1S3_op5 against their label-test signals, whose walls were built at their own positions. **Pass:** worst difference <= 0.1 % in all 392 signals, 0-400 us, for every plate. If it fails, walls are built at every position.

**H4 result: PASS** (2026-12-25, a9acf7f), 8 of 8 plates, worst 0.0033 % (S1S3_swapped), median below 0.001 % (`H4_wall_image_*.json`). The generator keeps one wall per symmetry class.

### Sample of the first 500 (registered before the run; not dataset plates unless the user approves the 500)
28 plates of `F500_plan.json`: the 10 one-recess plates whose rim is nearest to P1, 12 random other one-recess plates, 3 pairs in both uses. Measured: time per stage, memory, refused plates. No limit changes; refused plates are logged.

### Sample result (2026-12-25, `F500_sample.json`)
27 of 28 plates accepted. Refused: F413 (30 x 2 mm at (90, 87.5)), 0.55 % early signal in 1 of 392 signals (limit 0.5 %). Near P1: 1 of 10 refused; all others: 0 of 18. RAM stayed at or above 3.8 GB free; no job was ended.
Time: 33 walls in 1655 s with up to 8 workers (50 s per wall), 28 fits in 189 s with 3, 22 one-recess plates in 212 s and 6 two-recess plates in 90 s with 4.

## Final plan of the first 500 (`F500_plan.json`; NOT started, needs the user's go-ahead)
- 250 one-recess positions in one eighth of the plate, 7.1 to 10.6 mm from their nearest neighbour, on the 2.5 mm grid, off the symmetry lines. 50 repeats at 50 of them with another size. 100 pairs, each used twice with
  other sizes; the second recess is moved to a random one of its 8 mirror positions, so pairs reach over the whole plate (rim gaps 33 to 311 mm, median 162).
- Sizes: 32-34 of each of the 9 sizes in the 300 one-recess plates, 43-46 in the 400 pair recesses. 33 positions near the edge hold only 20 or 30 mm recesses (40 mm rim limit).
- Split by position: train 400 plates (200 positions), validation 40 (20), test 60 (30). No position, repeat, pair or mirror copy may cross the split. Test positions are 7.1-10.0 mm from the nearest training position: they test interpolation, not new regions.
- Work: 450 walls (one per symmetry class), 344 fits, 500 plates. **Estimated 8.5 h** (walls 6.3, fits 0.6, plates 1.6) with up to 8 / 3 / 4 workers; 8.0 h if the sample is kept. Slower if the other program takes RAM or CPU.
- Disk: about 65 GB on E: (walls 34, fits 29, plates 1.4). C: does not have the room.
- Refusals: 16 plates have a recess within about 50 mm (rim to rim) of a corner PZT, where 1 of 10 was refused. Expect a few refusals. Proposal: log each, then try the next least used size at the same place (walls and fits exist, about 35 s).
- Copies: 8 per plate by symmetry, 4000 in all, seconds of work; they stay in the split of their source and are not new positions.
- Not covered: accuracy at untested positions (five spots were compared with direct runs), rim gaps under 33 mm, real plates.

## I. Frequency responses in the plate files, 510 plates, one start command (user, 2026-12-25). Registered before the test
**File format 2.** The fields of format 1 (`y, t, transmitter, receiver, burst_hz, meta`) keep their names, order, type and values. New per plate, on the 807 bins of the method (21.1-468.9 kHz, step 1/1800 us):
- `response` (56, 807): complete defect response (defect minus healthy voltage per unit drive sample), drive correction included. This alone rebuilds the bursts.
- `response_direct` (56, 807) and `response_drive` (8, 807): its two parts before the band window: the path a -> r, and the change of the transmitter's own drive.
`shared/healthy_response.npz`, once for all plates: healthy `response` (56, 807) and healthy bursts `y`, the spectra of the 7 bursts with the band filter, the filter alone, and the scale. y(t) = scale * Re sum_f response * burst_filter * exp(2 pi i f t).
**I1.** 5 sample plates (F442, F190, F123, F383, F296; stored walls and fits): the bursts rebuilt from the saved file against the signals stored on 2026-12-25 in `sample/`. **Pass:** relative difference <= 1e-5 in every one of
the 392 signals per plate, whole record (450 us), for the defect part alone and for healthy + defect (healthy reference: bursts of the recorded voltages). The same check runs on every plate of the dataset.
**I2.** Runner on a test folder: an interrupted run resumes without redoing or changing finished plates; a refused plate lands in `refused/` with labels and the failed check, not in `plates/`; the run stops when too many are refused, and when a
stored wall has a wrong checksum.
**Stop rule of the run:** more than 5 % of all 510 plates refused (the 26th refusal), or at once when a plate does not converge or has bad values, a rebuilt burst is off by more than 1e-5, labels differ from the plan, a checksum is wrong, or a job
fails. The 0.5 % limit stays.
**Bond:** in this model the 30 um salol layer is the bond under the PZTs, not part of the defect. Walls do not depend on it. Fits do: they come from the healthy maps, which were simulated with 30 um.

### I results (2026-12-25)
**I1: PASS**, 5 of 5 plates (`I1_*.json`). Worst difference of the rebuilt bursts: 1.1e-7 for the defect part alone, 1.2e-7 for healthy + defect (limit 1e-5). `y, t, transmitter, receiver, burst_hz` are bit-identical to the sample
files. A copy rotated by 90 degrees rebuilds equally well. The two parts (`response_direct`, `response_drive`) with the plain formula reach only 0.06-0.3 % in the three plates checked first (the record is cut at t = 0): for study only; bursts
are rebuilt from `response`.
**Size:** 3.63 MB per plate (2.85 before); 510 plates 1.85 GB, healthy file 6.5 MB, walls about 35 GB, fits about 28 GB.
**I2: PASS**, 5 of 5 (`I2_*.json`): refusal, killed process tree, damaged fit and damaged plate, low memory, wall and fit built from an empty store (bit-identical to the stored ones). The first version of the refusal test failed
because of the test: 6 plates were too few, all had started before the refused one ended; repeated with 10 plates.
**Plan, now 510 plates:** F501-F510, one recess, 12.5-23.7 mm from the plate centre, every size once and 20 x 1.5 twice, training only, at least 7 mm from every validation and test position (one test position is 5.6 mm from the centre, so none is
closer to it). F001-F500 are unchanged. Split 410 / 40 / 60. 460 walls (33 exist), 354 fits (28 exist). Refused plates are not replaced.
**Run:** `python -m examples.dsm_first500_run` (start and continue), `status`, `verify`. Estimate from the sample: 7-9 h with 8 workers. NOT started.
**The AI program** (`reconstruction_ai/large/store.py`, other worktree, not changed) reads the old fields and ignores new ones, but makes its own split: it does not read `split` from the plate files.

The converter of the AI program read all 5 files of I1 in format 2 without a problem (scratch folder, its own code unchanged).

## J. The 510 plates on another computer (user, 2026-12-25). Registered before the comparison
One data folder (`examples/dsm_data.py`), set by `plates510.py setup --data`; no other fixed path. Input files: manifest `dataset510/manifest.json` (sizes, SHA256). Method, limits, plan and file format do not change.
**J1.** New clone from GitHub on another drive, copy of the data package in another folder whose name has spaces: `setup`, `check`, `test`. **Pass:** F123 (wall and fit built there), F442 and F296 (stored walls and fits): every one of the 392 signals
within 1e-5 (relative, whole record) of the stored sample signals; and no file outside the two folders is read, except Windows, the Python 3.12 installation and its packages in `dataset510/venv`.
**J2.** The full run refuses to start when setup, check or test is missing, or was passed with another data folder, computer or code; `check` finds a changed byte, a missing file and too little RAM.
**J3 (another processor, emulated here).** The same test with the arithmetic libraries limited to older processor types (OpenBLAS `Haswell`, `Sandybridge`; numpy without AVX2/FMA). Same limit 1e-5. If it fails, `test` would refuse computers of that type, and that is reported.
**J4.** I2 (killed run, refusal, damaged files, low memory) repeated with the changed runner in the clone.

### J results (2026-12-25)
**J1: PASS.** Clone of bb799e1 from GitHub and a copy of the package, in two folders with spaces on another drive (hard disk). Setup 1 min, check 230 s (241 files, 33.4 GB), test 193 s. F123, F442, F296: bit-identical to the stored signals (limit 1e-5),
F123 with wall and fit built there. Every file opened, listed, removed or loaded by Python was recorded in all 12 processes of setup (after the packages were in place), check and test: outside the two folders only Windows (with its virus scanner) and
the Python 3.12 installation. No other program was started. The package download itself was not recorded. File existence checks are not recorded by this method.
**J2: PASS.** The run refused before setup, before check and before test, and after a change of data folder, computer, packages, manifest or code. `check` found a missing file, one changed byte, and too little RAM (5.0 GB free, 5.2 needed).
**J3: PASS.** With OpenBLAS `Sandybridge` and numpy without its AVX2 level: worst difference 9.2e-7 (F123, wall and fit rebuilt), 9.7e-11 for the two plates from stored walls and fits. `Haswell` is the type used here anyway. Processors with AVX-512 could not be emulated:
`test` decides on the new computer.
**Found on the way:** the healthy records were read with their node list only if the unsorted map (11.8 GB each) existed; the package leaves that file out, so the condition was changed. `check` first read all files and then found too little RAM; quick checks now come first.
**Speed against workers** (part of a wall, this computer, 8 + 4 cores): 1 worker 108 per hour, 4: 323, 8: 410, 12: 419. Memory speed is the limit, not the number of cores.
**J4: PASS** in the clone: killed run, low memory, damaged fit and plate, refusal. The refusal test failed at first by its own condition "stopped with plates still to do": the wall of F413 is not in the package (accepted plates only), was built first, and F413
ended last. Refusal, stop and continuing were right. Repeated unchanged with that wall present: pass.
**Time of the full run** (estimate from the sample and the speed measurement; other processors differ): 4 cores 10-14 h, 8 cores 8-10 h, 16 cores 5-8 h. The run has NOT been started.
