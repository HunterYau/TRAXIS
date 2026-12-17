# Dataset step 2: amendment 6 run (2026-12-16, 15:36–16:26): results at STOP

The queue ran: check (b) → trimmed Diligent → Wandowski → STOP. All 12 tasks are done. There were no errors; swap peaked at 0.5 GB and commit memory at 25.3 of 28.3 GB (briefly).

Table work is NOT started. It is gated, and the gate would fail on two counts: the check (b) comparison and the Diligent FE comparison.

## Check (b) comparison: FAIL

The comparison uses the unrefined round model A0 against the same 3D records (`check_b_compare_v6.json`). The decision step passed below the amendment 6 floor (`check_b_decision_v6.json`).

| Field | Worst envelope | Worst phase (periods) | Fails / judged |
|---|---|---|---|
| **Scattered (judged)** | **0.647%** (limit 0.3%) | **0.00247** (limit 0.002) | **7 / 60** |
| Incident (information) | 0.850% | 0.00096 | 4 / 60 |
| Total (information) | 0.811% | 0.00149 | 5 / 60 |

- The failing scattered channels are at 100 kHz (P2x, P4z), 250 kHz (P1x, P1z) and 400 kHz (P1x, P1z, P4x).
- Only P4x at 400 kHz fails on phase. The rest fail on envelope (0.33–0.56%).
- The incident field itself differs by up to 0.85%. The difference is therefore already present before any scattering (source representation or incident wave), not only in the scattered field.
- This is not yet diagnosed.

## Diligent (trimmed): experiment and FE

Results are in `diligent_fd_trimmed_v6.json`; N = 11, 14 and 16 (experiment D30, D40, D50) and 14 (FE D72).

| Comparison | PASS | FAIL | Inconclusive (digitising) |
|---|---|---|---|
| Experiment, 50% depth, 18 points (15% limit; report only) | 2 | 13 | 3 |
| Stage 1 time-domain solver, same points (for comparison) | 3 | 12 | 3 |
| **FE, 72 mm hole, 13 points (gate)** | **2** | **9** | 2 |

- **Experiment.** The table method reproduces the Stage 1 result with an independent method: 13 FAILs here against 12 in Stage 1, a one-point difference. The disagreement with the experiment is not new; Stage 1 already found it ("NOT validated").
- **FE.** This is the first judged comparison with his FE; Stage 1 could not judge any point because its domain was contaminated. It FAILS.
  - At D/λ ≈ 1.0–1.15 (74–86 kHz) the simulated R is 52–72% below his.
  - At 98 kHz it is +255%, where his R_FE is small (0.025).
  - Deviations are mixed in sign elsewhere; the 2 passes are at 110 and 146 kHz.
  - Not yet diagnosed: candidates include the definition or normalisation of his R(f), and the 5 mm plate / receiver geometry.

## Wandowski (truncated healthy plate, dataset profile): 9 PASS / 9 FAIL / 2 UNRESOLVED (3% limit)

Results are in `wandowski_dataset_profile.json`. Error = flight-time error (packet rule); the tallest-peak value agrees in every resolved row.

| f (kHz) | PZT S0 | PZT A0 | FBG S0 | FBG A0 | Old FBG A0 (1514732) | Old PZT run-010 S0 / A0 |
|---|---|---|---|---|---|---|
| 50 | +0.22% PASS | +4.20% FAIL | UNRESOLVED (tallest −13.2%) | +0.29% PASS | +0.63% | 1.28 / 1.96% |
| 100 | −0.50% PASS | +3.24% FAIL | −3.28% FAIL | −8.81% FAIL | −9.50% | 5.43 / 2.41% |
| 150 | +2.63% PASS | −10.90% FAIL | +0.06% PASS | UNRESOLVED (tallest −9.25%) | −8.79% | 1.28% / candidate |
| 200 | −5.57% FAIL | +1.13% PASS | −3.56% FAIL | +1.42% PASS | +1.13% | 3.70% / candidate |
| 250 | −6.24% FAIL | +0.26% PASS | −4.32% FAIL | +0.34% PASS | +0.19% | 1.22% / candidate |

- **FBG A0 matches the old FBG run closely**: +0.29 / −8.81 / — / +1.42 / +0.34%, against +0.63 / −9.50 / −8.79 / +1.13 / +0.19%. The same −9% outliers appear at 100 kHz (and, through the tallest peak, at 150 kHz).
- **S0 is early in the model at 200–250 kHz** (−3.6% to −6.2%, both sensors). This is consistent across PZT and FBG.
- **PZT A0 at 150 kHz** (−10.9%): the maximum cross-correlation is only 0.21, so the matched packet is probably not the same wave. It needs a look before being read as a timing error.
- **Waveform information** (not judged):
  - S0 shapes correlate well (maximum normalised cross-correlation 0.84–0.98).
  - A0 shapes correlate less well (0.21–0.94).
  - Phase differences are 0.05–0.48 periods. Polarity is not calibrated, so they are reported signed.

## Pending (not run; the user decides first)

- the gate and the 9 nominal tables;
- C2, C5, C4/C7/C8 and C9;
- the other 6 FE holes and the 45 / 55% depths;
- the tolerance grid.
