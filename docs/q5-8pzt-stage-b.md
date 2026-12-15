# 8-PZT full plate, Stage B: three healthy runs at 450 µs, cuts at 350 / 400 / 450 µs

Branch `research/q5-spectral-qualification`. Before Stage B, commits 057d850..246e9eb were pushed to origin (user approval
2026-12-14); nothing was merged.

| | |
|---|---|
| Code | `examples/q5_plate8_stage_b.py`; the definitions and limits are in its docstring, written before any Stage B result |
| Results | `docs/research-results/q5-8pzt/stage_b_cut_test.json`, `stage_b_analysis.json` |
| Records and logs | `outputs/q5-8pzt/stage-b/`, `outputs/q5-8pzt/queue.log`, `outputs/q5-8pzt/paging_stage_b.csv` (summary: `paging_stage_b_summary.json`) |
| Model | Stage A model (`traxis.q5_plate8`), healthy only, SM412-fitted v2 |
| Solver | adopted defaults (a+b+c+d+i+g+e2; h and j off) |
| Time step | dt0 = 4.61186 ns, ME4 2× → dt = 9.2237 ns |
| Source | 1 V impulse on the transmitter; all other PZTs open circuit |
| Record | 450 µs = 48,788 ME4 steps |
| Cuts | the first 37,946 / 43,367 / 48,788 slots = 350 / 400 / 450 µs |

## Summary

| Check (fixed limits) | 350 µs | 400 µs | 450 µs |
|---|---|---|---|
| Bitwise cut test (Step 5) | **PASS** | **PASS** | (reference) |
| Half vs full, P2: envelope ≤ 0.3%, phase ≤ 0.002 periods, packet arrival ≤ 0.005 periods | **PASS**: 3.3e-6 / 6.1e-7 / 1.0e-5 | **PASS**: 3.5e-6 / 5.6e-7 / 2.0e-5 | **PASS**: 3.0e-6 / 5.3e-7 / 9.3e-6 |
| Symmetry inside P1-full (P2/P8, P3/P7, P4/P6) | **PASS**: env 2.7e-6 | **PASS**: 4.5e-6 | **PASS**: 5.0e-6 |
| Symmetry inside P2-full (P1/P3, P8/P4, P7/P5) | **PASS**: env 2.3e-6 | **PASS**: 2.5e-6 | **PASS**: 2.0e-6 |
| Reciprocity V(c→m) vs V(m→c), ≤ 1e-5 (v1, check misdefined: see §4 and docs/q5-reciprocity-open.md) | **FAIL**: 5.5e-3 | **FAIL**: 5.5e-3 | **FAIL**: 5.5e-3 |
| Causality, ≤ 1e-6 of peak | **PASS**: ≤ 1.6e-9 | **PASS** | **PASS** |
| Noise floor (mirror pairs, reported only) | ≤ 3.6e-6 | ≤ 6.4e-6 | ≤ 6.4e-6 |
| Energy never increases (full 450 µs) | **PASS** for all 3 runs | | |
| ME4 2× stability, v1 criterion | **FAIL** (see §5) | **FAIL** | **FAIL** |

- In the half-vs-full and symmetry rows, the three values are the worst envelope / phase / packet arrival.
- Every packet-matched comparison matched all its packets (0 unmatched).
- The two FAILs are explained in §4 and §5. Neither shows a solver error, but both are reported as FAIL against the fixed limits.

## 1. Bitwise cut test (Step 5 coarse healthy layout): PASS

`examples.q5_step5_layout` case C-H (its own dt0 4.6124 ns, ME4 2×, adopted defaults; NCE51, as in Step 5) was run three times, each in a fresh process:

| Record | ME4 steps | Run time |
|---|---|---|
| 450 µs | 48,782 | 213 s |
| 350 µs | 37,941 | 167 s |
| 400 µs | 43,361 | 192 s |

Cutting the 450 µs record at 350 and at 400 µs gives records **bitwise identical** (`np.array_equal`) to the true 350 and 400 µs runs. This holds for:
- the receiver voltage and every probe displacement;
- the 5-cycle Hann bursts (`burst_response`) at all 8 frequencies.

The CUDA-graph / eager step split differs between the three lengths and does not change any value.

Informational: the 450 µs *burst* truncated at L is not the L burst (up to 5.9e-2 of peak at the 350 µs cut and 0.16 at the 400 µs cut; 50 kHz, probe u_z), because the 5 µs record-end taper sits at a different place and the burst tail beyond L is cut. **A cut must therefore be taken on the impulse record, then convolved.** That is what the analysis does.

## 2. Runs

| Run | DOFs | Propagation (MEASURED) | Total incl. build | Peak RAM (process) | Peak GPU (incl. ~1.1 GB display) | Max CG residual | Hash check vs Stage A |
|---|---|---|---|---|---|---|---|
| P2-half | 16,821,785 | **17.9 min** (projected 17.7) | 18.9 min | 4.59 GB | 4.47 GB | 5.6e-16 | all equal (gpu-half) |
| P1-full | 33,607,569 | **36.2 min** (projected 35.5) | 38.0 min | 8.92 GB | **7.95 GB** | 5.8e-16 | all equal (gpu) |
| P2-full | 33,607,569 | **36.2 min** | 38.0 min | 8.91 GB | **7.95 GB** | 5.9e-16 | the 8 transmitter-independent hashes equal; PZT bodies, source and config differ as expected |

RAM and paging, from the watchdog every ~7 s:

| Run | Peak working set | Lowest available | Page file | Worst 60 s page-in mean | Longest heavy-paging stretch |
|---|---|---|---|---|---|
| P2-half | 3.81 GB | 5.75 GB | 21 MB | 228/s | none |
| P1-full | 8.30 GB | 2.64 GB | 75 MB | 1,171/s | 57 s |
| P2-full | 8.64 GB | 2.58 GB | 75 MB | 7,390/s | 57 s |

- The full-plate runs started with 9.69 and 9.98 GB available (guard 8.0 GB).
- The watchdog's stop rule (heavy paging, i.e. a 60 s mean > 1000 pages/s, for 10 min) never came close; there was no memory error.
- **GPU memory during the full-plate runs peaked at 7.95 of 8.19 GB, including the display.** That is 1.8 GB above the Stage A build-plus-buffers figure (6.13 GB). The extra comes from the run itself (CUDA-graph capture, energy and residual work, ME4 buffers). There is little headroom left on the 3060 Ti.

## 3. Half model and symmetry

- **Half vs full (P2):** every half-model channel (P1, P2, P6, P7, P8) agrees with the full plate to ≤ 3.5e-6 envelope, ≤ 7.7e-7 periods phase and ≤ 2.0e-5 periods packet arrival. These are FP32 / CG noise-level differences, 100–1000× inside the limits.
- **Symmetry inside each run:** the mirror-image receivers agree to the same level (≤ 5.0e-6 envelope). The half model and the symmetry reduction are exact to solver precision, so **P2 can be run as a half model in production** (17.9 vs 36.2 min).

## 4. Reciprocity: FAIL (5.5e-3 vs the 1e-5 limit; v1, check misdefined)

The check as fixed compares the bursts of V(c→m) from P1-full with V(m→c) from P2-full:
- coverage: all 16 corner/mid-edge pairs, mapped with the Stage A permutation tables;
- worst result: 5.5e-3 (P1–P2 at 250 kHz).
- By frequency (450 µs cut): 50 kHz 7.9e-4, 100 kHz 3.4e-3, 150 kHz 4.3e-3, 200 kHz 4.5e-3, 250–300 kHz 5.3–5.5e-3.
- The value is almost the same for every pair, and does not change with the cut.

**Why I believe this is physics, not a solver error.** This interpretation was tested on the small-plate trial before the real runs, and again on the runs; it is not a pass criterion.
- In run 2 the transmitter P1 is voltage-driven: after the impulse it is a shorted electrode, while P2 is open. In run 3 it is the other way round.
- The two runs therefore have different electrical boundary conditions at the two PZTs. Swapping source and receiver this way is not an exactly reciprocal pair of experiments: the open-circuit stiffening of the receiving PZT differs from the shorted transmitter.
- The exact statement is reciprocity of the open-circuit impedance, Z_cm = Z_mc. Using the transmitter's recorded charge channel, Q = C (V − G u / C), the identity v_m(c) ∗ (δ − w_m) = v_c(m) ∗ (δ − w_c) cuts the mismatch from **5.5e-3 to 1.0e-4** (`reciprocity_charge_diagnostic`).
- The remaining 1e-4 is not explained. It may be the discrete-time form of the convolution identity under ME4 rather than a solver error, but that is not proven, and it is still above 1e-5.

Options, if you want a reciprocity check that can meet 1e-5:
- (a) A pair of runs where both PZTs are voltage-controlled (short-circuit charge), as in Step 5's reciprocity pair, which used limit 1e-6.
- (b) An exact discrete Z-reciprocity derivation for the ME4 scheme.

Neither was run.

## 5. Energy, causality, noise floor, stability

- **Energy (all 3 runs): PASS.**
  - Total energy was sampled every 960 steps (50 samples).
  - It decreases at every sample: max relative increase −1.1e-3, i.e. every sample is at least 0.11% lower.
  - It falls by 43–44% over 450 µs, through the bond dashpot.
  - All values are finite and the CG residuals stay ≤ 5.9e-16.
- **Causality: PASS.** Before the bulk-P time from transmitter rim to receiver rim, the burst stays ≤ 1.6e-9 of its peak, on every receiver and frequency.
- **Noise floor** (report only, the mirror pairs): ≤ 6.4e-6 of the pair's peak.
- **ME4 2× stability, v1 criterion: FAIL by construction.** The criterion I fixed before the runs was: everything finite, energy non-increasing, and on every channel and frequency the burst maximum in the last quarter must be ≤ the maximum in the first half.
  - The third part fails on far receivers whose first arrival is late. For example, the 50 kHz direct A0 reaches P5, 594 mm away, at about 384 µs. Their "first half" holds almost no signal, so the ratio reaches 4.1 at 450 µs (30.6 at the 350 µs cut).
  - Even pooled over all receivers, the free-edge plate's reverberation (only 44% energy loss in 450 µs) gives late/early ratios up to 1.6 at 50 kHz (informational, `stability_run_level_informational`).
  - This is a flawed criterion for a reverberant plate, not instability. The energy history, the finite records and the residuals show no growth. I have kept the v1 result as FAIL rather than redefine it.

## 6. Record length

**Packets present by 450 µs but cut off at 350 or 400 µs.** Definition: band-limited bursts, packets ≥ 5% of the record's largest, with their 10% support inside 450 µs; listed if the support ends after the cut. The full list is in `stage_b_analysis.json` → `record_packets`, per pair × frequency, with peak time, support, relative size and nearest ray path.

| Pair class (example) | Largest packet cut at 350 µs (relative size, peak, frequency) | Largest packet cut at 400 µs |
|---|---|---|
| corner → adjacent mid (P1→P2, P2→P1) | 1.00 (358 µs, 200 kHz); 0.83 (403 µs, 300 kHz) | 0.83 (403 µs, 300 kHz) |
| corner → adjacent corner (P1→P3) | 1.00 (395 µs, 150 kHz); 0.91 (389 µs, 200 kHz) | 1.00 (395 µs, 150 kHz, partial) |
| corner → far mid (P1→P4, P2→P5) | 1.00 (248 µs peak, support past 350, 100 kHz) | 0.88 (390 µs, 100 kHz) |
| corner → opposite corner (P1→P5) | 1.00 (393 µs, 50 kHz, A0) | 1.00 (393 µs, 50 kHz, partial) |
| mid → adjacent mid (P2→P4) | 0.85 (332 µs, 100 kHz) | 0.76 (414 µs, 250 kHz) |
| mid → opposite mid (P2→P6) | 1.00 (388 µs, 50 kHz, A0) | 1.00 (388 µs, 50 kHz, partial) |

- Every pair class at every frequency has packets cut at 350 µs: 281 listed for the 8 symmetry-distinct pairs. 210 are still cut at 400 µs.
- **The largest packet of a record often arrives after 350 µs.** At 400 µs, 50–200 kHz still lose packets as large as the largest one in the record.
- **Direct packets:** none is cut at 400 µs. At 350 µs one is listed, P2→P6 A0 at 100 kHz, whose 10% support runs into the following reflections.
- Most late packets are overlapping multiple reflections: 239 of the 281 at 350 µs are labelled "multiple / unassigned"; 41 match a single edge reflection.
- This confirms the Stage A ray analysis, and shows that after about two transits the free plate is reverberant: no record length captures "all" packets.

**Measured run time (3060 Ti) and H100 projection, one set of healthy wave maps = P1 full + P2 half:**

| L | P1-full propagation to the mark | P2-half to the mark | Set, 3060 Ti (MEASURED) | Set, H100 (PROJECTED) | + wave-map DFT on H100 (PROJECTED) |
|---|---|---|---|---|---|
| 350 µs | 28.1 min | 13.9 min | **42.0 min** + 2.8 min build | 7.8 min | +1.0 min |
| 400 µs | 32.1 min | 15.9 min | **48.0 min** + 2.8 min build | 8.9 min | +1.1 min |
| 450 µs | 35.9 min | 17.8 min | **53.7 min** + 2.8 min build | 9.9 min | +1.3 min |

- Times to the 350 and 400 µs marks were measured inside the 450 µs runs, at 480-step resolution.
- **H100 projection:**
  - basis: the measured 3060 Ti times × 0.185, the round-2 8-PZT H100/3060 Ti ratio (row +i+g+e2);
  - DFT overhead: the round-2 running-DFT estimate (j is off by default), with the half model counted as half a surface;
  - the H100 has full-rate FP64, so `plate_precision='auto'` would choose FP64 there; the round-2 ratio was derived under that assumption.
  - Every H100 number is PROJECTED: nothing was run on RunPod.
- **Projection vs measurement on the 3060 Ti:** the Stage A model was within 2% (35.5 vs 36.2 min full plate, 17.7 vs 17.9 min half).

**Recommendation going forward:**
- **Record 450 µs, and keep L = 400 µs as the default analysis cut** (the Stage A rule's choice).
- The cut is bitwise exact, so a 450 µs record contains the exact 350 and 400 µs records.
- 450 µs also captures:
  - the band-edge direct A0 at 50 kHz (407.9 µs);
  - 97.5% of single-scattered packets (vs 94.5%).
- The cost is +12% over 400 µs: 53.7 vs 48.0 min per set on the 3060 Ti, 9.9 vs 8.9 min projected on the H100.
- Going to 500–600 µs would keep adding reverberant late packets without a natural stopping point.

## Differences and notes

1. **Cut-test layout:** the Step 5 layout as it is (NCE51, its own dt0 4.6124 ns), not SM412 at the 8-PZT dt0. The test checks the solver path (step counter, CUDA graphs, buffers), which is the same.
2. **Small-plate trial before the runs:** the Stage B driver and analysis were first run on the 150 mm copy (short record), as a code test only. That trial showed the reciprocity issue. The charge-based diagnostic (§4) was then added as **informational only**; the fixed check is unchanged.
3. **Stability (§5):** the v1 per-channel late-amplitude criterion is kept as FAIL. The run-level ratio was added afterwards as informational.
4. **Watchdog fixes:**
   - It is now parametrized for Stage B (run pattern, CSV name); it kills the whole process tree.
   - Its CSV wrote page-in rates ≥ 1000 with a thousands separator, which split the columns. The paging table above was re-parsed with the exact field formats, and the format is fixed for future runs. The stop logic was not affected.
5. **Launcher:** stops the queue on any non-zero exit (cut test FAIL, memory error, watchdog stop).
6. **GPU memory:** full-plate run peak 7.95 GB including the display (§2), above the Stage A build estimate.

## Decisions after Stage B (user, 2026-12-14)

Recorded results above are unchanged.
1. 99f988e pushed to origin research/q5-spectral-qualification (not merged).
2. Record length for 8-PZT runs: record 450 µs, analyse at 400 µs by default; the 350 / 400 / 450 µs cuts stay available. Run parameters only (`examples/q5_plate8_protocol.py`); no library default changed.
3. Reciprocity: the 5.5e-3 stays as **v1, check misdefined**. The plain V–V swap compared electrically non-reciprocal experiments (the prompt did not fix the electrode conditions). The exact relation for our electrode conditions, its Step 5 verification against ≤ 1e-5 and the explanation of the remaining 1e-4: `docs/q5-reciprocity-open.md`.
4. Stability: the v1 FAIL stays. For future runs: total energy must not increase at any sample, and the energy at the end must be below its value at the halfway point (`stability_v2` in `examples/q5_plate8_protocol.py`). For information only (not a re-judgement of Stage B): on the stored Stage B energy samples it gives PASS for all three runs (largest step-to-step change −1.3e-15 J, a decrease; end / halfway 0.946–0.951).
