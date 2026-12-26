# Glue (salol) thickness per PZT: table, interpolation, full-plate test

Requested by the user on 2026-12-25. Written and committed before any result. Limits do not change afterwards.
All existing plates have 30 um under every PZT. Question: can each PZT get its own thickness (10-60 um) afterwards, from a small table?

## 0. What is already known
- `sparse_pzt.build_body` takes one bond per PZT body. Only `dsm_plate.build_cpu` gave all of them the same one. New option `bond_m` = {PZT: thickness}; without it nothing changes.
- Bond model (unchanged): coincident springs G/t and M/t, adhesive mass, loss factor 0.02 at 175 kHz. Thickness is not a geometric layer, and salol properties are literature values. The table is as good as this model.
- 10, 20 and 60 um were run on 2026-12 (Q5 step 4) with another PZT material (NCE51), and only against a perfect bond. They are not used here.
- 30 um direct runs from P1 on ONE mesh: `sim30/Z_healthy`, `sim30/Z_defect` (recess 30 x 0.75 mm at (82.5, 182.5) mm).

## 1. Checks (step 1)
- **1a identity, small plate:** `bond_m` = 30 um everywhere against no option: PZT matrices equal by hash and recorded voltages bit-identical.
- **1b identity, full plate:** run R30 (below) uses `bond_m` = 30 um everywhere and must give the stored voltages of `Z_healthy`: bit-identical, or at most 1e-9 relative.
- **1c time step:** the stable step of the coupled model with 10 um must be above the step in use (4.612 ns). Half the step must change the table values of 10 um by at most 0.5 % in strength and 0.01 periods.
- **1d mesh:** rings under and around the PZT 2+2 (in use) against 3+3 for 10, 30 and 60 um: table values change by at most 0.5 % and 0.01 periods.
- 1c and 1d are judged at 100-300 kHz, S0 and A0. Failure = the table is not valid for this thickness: stop.

## 2. Table (step 2)
Small model: plate 200 x 200 x 3.175 mm, one PZT in the middle, absorbing frame 60 mm, same PZT mesh, solver and time step as the full plate, 150 us, 1 V impulse.
Surface motion on rings of 12-32 mm radius on both faces. **S0** = mean of the radial motion of both faces, **A0** = mean of the vertical motion of both faces, averaged around the PZT (exact by symmetry below 490 kHz).
- **Sending** s_m(t, f) = field(t) / field(30 um), least squares over all rings, m = S0 or A0, on the 807 frequencies of the plate files (21-469 kHz).
- **Receiving** (open circuit voltage) by reciprocity: r_m(t, f) = s_m(t, f) C(30 um, f) / C(t, f), with C the electrical charge per volt of the glued PZT from the same run.
- Thicknesses 10, 20, 30, 45, 60 um.

Checks:
- **2a** larger plate (260 mm) for 30 and 60 um: table values change by at most 0.5 % and 0.01 periods (no influence of the frame).
- **2b reciprocity**, two PZTs 60 mm apart, B with 10 um: voltage at B per charge on A = voltage at A per charge on B, within 0.5 % (100-300 kHz bursts, waveform norm).
- **2c receiving, direct:** voltage at B with 10 and 60 um against the 30 um voltage corrected with r_S0 and r_A0; the share of S0 and A0 at B from the rings around B (section 4). Limit: envelope 1 %, phase 0.01 periods, 5 bursts.

## 3. Interpolation (step 3)
Complex logarithm of s_m and of C, cubic spline in thickness through the table points, per frequency. Tested at 15 and 52 um against runs that are not in the table.
**Limits:** 0.5 % in strength and 0.01 periods at every frequency of 60-420 kHz (100-300 kHz and the bandwidth of 5-cycle bursts), sending and receiving, S0 and A0. If it fails: add the thickness where the error is largest, test with new values in between.

## 4. Full plate (step 4)
Glue (um): P1 15, P2 52, P3 35, P4 22, P5 58, P6 41, P7 12, P8 47. New direct runs from P1 on the mesh of `Z_healthy`: **G_healthy** and **G_defect** (recess Z). One more healthy run **R30** with 30 um everywhere
(check 1b) records the rings around P2-P8: it gives the split below. It contains no information about the glue test.
Corrections use the table only (interpolated; the 15 and 52 um test runs are not used). All are applied to the DIRECT 30 um signals. s = sending value of P1, r = receiving value of the receiver.
- **M0:** 30 um signals unchanged.
- **M1:** one complex factor per PZT and frequency: c = weighted mean of the S0 and A0 values, weight = the size of the voltage that this mode gives at equal distance (|s_m amplitude|^2 x P_m / k_m^1.5, P_m = power of the mode for unit surface motion).
  Signal x c_send(P1) x c_receive(receiver). Reported besides, not a method: the best possible single factor per pair and burst, fitted to the answer. It shows whether any M1 could pass.
- **M2:** S0 and A0 corrected separately.
  - *Physics used:* the plate and its edges are symmetric about the middle plane. Edges turn S0 into S0/SH0 and A0 into A0, never S0 into A0. Only one-sided things do that: the recess and, weakly, the PZTs.
    So "symmetric or antisymmetric" survives all edge reflections, although "S0 or SH0" does not. No separation in time is needed.
  - *Healthy:* V = V_SS + V_AA. Rings around each receiver in R30: symmetric and antisymmetric motion, order 0 of the incoming wave (Bessel J) separated from the wave scattered by the PZT (Hankel H), times the receiving strength of the 30 um PZT
    (small model, reciprocity). Corrected = V + sum over m of (s_m r_m - 1) V_mm.
  - *Defect:* D = sum of D_mn, m = class that leaves P1, n = class that reaches the receiver. The four parts come from the plate calculation (L2f) with stored fits, wall and table, by keeping only the symmetric or antisymmetric part of the
    wave sent and received. Corrected = D + sum over m, n of (s_m r_n - 1) D_mn, with the small drive term of the transmitter treated the same way. The healthy signals and D itself stay the direct ones; the calculation only provides the shares.
  - *Approximate:* conversion between classes at other PZTs; the change of the echo that a PZT itself scatters; the plate calculation's own error in the shares.
- **Judged:** healthy and defect (defect run minus healthy run) separately, 7 receivers x 5 bursts (100, 150, 200, 250, 300 kHz) = 35 signals each, 0-400 us, no signal left out. Band filter h5b, metrics of the earlier accuracy tests
  (`mesh_pass_metrics.windowed_errors`: envelope relative norm error, energy-weighted phase in periods). Also reported: arrival shift by cross-correlation, raw waveform error.
- **Limits for training use, per method:** worst signal at most 5 % envelope error and 0.01 periods. Healthy and defect must both pass. Median, worst cases and the errors per receiver and frequency are reported.
- Predictions of M1 and M2 are computed, saved and hashed before the glue runs are read.

## 5. Tool, only if M1 or M2 passes (step 5)
Finished plate file + 8 thicknesses -> adjusted healthy and defect signals (56 pairs), thicknesses saved in the result, plate files never changed. A PZT has one thickness in every signal it sends or receives.
Tests: 30 um everywhere returns the original signals (at most 1e-6 relative); the P1 signals of step 4 reproduced through the tool's functions; time per plate.
If both fail: cause of the error, and cost of applying glue earlier (runs, GPU time, disk), including whether two or three maps that differ only in the sender's glue can be combined for any thickness.

## 6. Rules for the runs
One GPU job at a time and only with no other compute job on the GPU; at least 3 GB RAM free; at most 6 h GPU in total; nothing existing is overwritten (`outputs/dsm/glue`, new). The external drive E: is not connected (it is with the other computer):
no large files are made, only ring records (below 0.5 GB per run). No push, no cloud.

## 7. Notes during the work (2026-12-25)
- The first small build with 30 um was not identical: `30*1e-6` is not the same number as `30e-6`. Thickness is now um/1e6. Afterwards identical (check 1a).
- The first start of R30 stopped at its mesh check, before any GPU step: the PZT matrices differed in the last digit from those of `Z_healthy`. Cause: one arithmetic thread instead of the default. With the default setting they are equal, with and without
  the glue option. The three full runs use the default setting; all small runs used one thread, so they agree among each other.
- Checks 1a, 1c, 1d, 2a, 2b, 2c and the interpolation test (15 and 52 um) passed; numbers in `docs/research-results/dsm/glue`.
- Parts of the recess signal (S0/A0 sent and received) for all 56 pairs: about 5 s per plate with stored fits and walls; same result as four separate masked calculations (4e-16).

## 8. Results (2026-12-25)
**Step 4** (one comparison, d5a6a1d; 35 healthy and 35 recess signals from P1, 0-400 us; limits 5 % and 0.01 periods). Worst (median):

| Method | Healthy envelope | Recess envelope | Worst timing, healthy / recess (periods) | |
|---|---|---|---|---|
| M0 none | 15.5 % (5.1 %) | 15.9 % (5.3 %) | 0.0083 / 0.0083 | fail |
| M1 one factor per PZT | 4.1 % (0.5 %) | 3.3 % (0.5 %) | 0.0036 / 0.0035 | pass |
| M2 S0 and A0 separate | 0.7 % (0.3 %) | 1.1 % (0.3 %) | 0.0012 / 0.0019 | pass |

M1 is worst at 300 kHz. The best possible single factor (fitted to the answer) reaches 3.9 % / 4.3 %: the rest cannot be removed with one factor.
**M1 over the whole range** (against M2, not against a simulation; recess Z, 56 pairs): 12 random plates of 10-60 um up to 3.8 % healthy, 5.1 % recess (0.06 % of the recess signals above the limit); all PZTs 10 um: 5.3 % / 6.8 %, 11-12 % of the signals above the limit; all 60 um: 3.4 % / 4.4 %.
So M1 passes the registered test but does not keep the limit for every thickness from 10 to 60 um. M2 is the method to use.

**Step 5, tool** `examples/dsm_glue_tool.py`, tests `examples/dsm_glue_tool_test.py`, `tool_tests.json`:
- 30 um everywhere: healthy 2.6e-8, recess 0 (limit 1e-6). Thicknesses are saved with the result. Plate files unchanged (SHA256). Existing output is refused.
- Step 4 through the tool, with the recess signals of the plate calculation instead of the direct ones: healthy 0.7 %, recess 1.2 %, timing 0.002: within the limits.
- Time, one thread: parts once per plate 5.5 s (one recess), 32 s (two recesses), 1.7 MB per plate; then 0.02 s per set of thicknesses and 0.4 s for the bursts.
- M2 needs the fits and walls of the plate once. The healthy split comes from R30 and R30_P2 and serves all plates.
- Test copies: made here in format 2, equal to the official calculation of today within 6e-8. The first try compared with the signals stored in the label test and stopped at 1.7e-5 (own limit 1e-5). The official calculation of today differs from those files by the same 1.7e-5 (3.0e-5 for the
  two-recess plate). Not caused by the mirrored wall (same with the original wall), nor by the scattering table or CW (identical). Cause not found; 0.003 % at most, far below every accuracy limit.

**GPU:** 19 small runs 58 min, R30 43, G_healthy 46, G_defect 46, R30_P2 43 min: 3.9 h.
**Not tested directly:** other transmitters than P1, other recesses, two or more recesses with glue differences, other sets of thicknesses. The bond model itself (uniform salol layer, stiffness and loss) is assumed.
