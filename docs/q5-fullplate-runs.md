# Q5 full-plate convergence runs: results (C-D, C-H, F-D, F-H), G and D4

**Status: ACCEPTED (user, 2026-12-11).** The coarse 2.5 mm Q5 mesh is converged against the fine 2.0 mm mesh on the
full plate. All 4 runs are complete, and D4 passes on both meshes.

**G (coarse vs fine, Phase 2 metrics on bursts, fixed criteria):**
- defect: PASS in both windows;
- healthy: PASS in both windows;
- defect − healthy: 1 of 55 judged rows is recorded as **FAIL (informational)** in both windows. The row is the E1
  arrival of A0 at the far probe (250, 120) mm at 250 kHz: 13.6 periods against the 0.05 limit.

**Cause of the failing row:**
- The tallest-peak pick switches between two packets of near-equal height, less than 0.07% apart (251.75 µs and
  306.10 µs).
- Packet-matched timing agrees to ≤ 0.0022 periods (height ≤ 0.11%).
- The same row's envelope (0.17%) and phase (0.00035 periods) errors pass.

The packet-matched numbers are kept in `analysis.json` (`G_diagnostic_far_A0_250k`); the verdict is recorded there
under `verdict_record`. Thresholds are unchanged.

## Goal

Complete the 4 half-model convergence runs on the 3060 Ti, then:
- run G: Phase 2 coarse-vs-fine comparison on bursts for defect, healthy and defect − healthy;
- run the D4 physical check on both meshes.

## What was built / changed (this step)

- **`examples/q5_fullplate_runs.py`:**
  - source-hash split, approved: physical part compared across all 4 runs; discrete electrode vector compared
    defect vs healthy only;
  - capacitance and electrode-area cross-mesh rows;
  - 0.05 s peak sampling in the tests;
  - final-step CG residual readout;
  - informational pre-echo D4 ratio;
  - `no_signal_in_window` guard in G;
  - ETA computed over propagation only.
- **`examples/pzt_terminal.py`:** minimal `--queue` adapter plus display of the log's `detail` text.
  `tests.test_pzt_terminal`: 12/12 pass.
- **`configs/pzt/steminc-smd07t02r412wl.json`:** provisional B4 training ranges.
- **Fine-pair launcher** `outputs/q5-fullplate/launch_fine.ps1` (not committed; `outputs/` is ignored):
  - one fresh Python process per run, in a separate window;
  - starts a run only if ≥ 7 GB RAM is free.
- **Diagnostic** `G_diagnostic_far_A0_250k` added to `analysis.json`: per-packet matched peaks with parabolic
  interpolation. Informational only.

## Configuration

**Model:**
- Half model 500 × 250 mm × 3.175 mm aluminium, all edges free, symmetry u_y = 0 on y = 0.
- PZT A at 150 mm: drive, 1 V impulse at t = 0.
- PZT B at 350 mm: open circuit, receiver.
- NCE51, nominal 30 µm salol bond.
- Recess R 15 mm, depth 1.5 mm, bottom face, at 250 mm. Flat interface at 1.5 mm.

**Meshes:**
- coarse: h 2.5 mm, PZT patch P 5 / 2 / 2;
- fine: h 2.0 mm, PZT patch P 6 / 2 / 3.

**Solver and record:**
- Deterministic host kernel, CG 50 / 64, FP64.
- dt = 4.611860 ns common to all 4 runs; 75,892 steps; 350 µs.
- Residual check every 1000 steps.
- Record slot k at t = (k+1)·dt.

**Outputs:** `outputs/q5-fullplate/<run>/` holds `records.npz` (probe displacements, voltages, metadata), `config.json`
(config and component hashes), `progress.log` and `result.json`. The D report and plan are copied to
`docs/research-results/q5-fullplate/`.

**G channels (11):**
- S0 = mean of the top and bottom u_x, and A0 = mean of the top and bottom u_z, at 5 probes:
  - pre x = 200;
  - post x = 300;
  - side (250, 20);
  - far (250, 120);
  - beyond x = 420 mm.
- The receiver voltage.

**G bursts:** 5-cycle Hann at 50, 100, 150, 200, 250, 270, 285 and 300 kHz.
- Judged: 100–300 kHz, excluding the 270 and 285 kHz receiver dip. That gives 11 × 5 = 55 judged rows per tag and
  window.
- 50 kHz and the dip frequencies are reported only.

**G windows:**
- early: up to the first free-edge reflection at the channel (bulk-P, image sources, from the PZT A rim);
- whole: the 350 µs record.

**G limits:** windowed envelope < 2%, phase < 0.02 periods, E1 arrival < 0.05 periods.

## Every run

| Run | DOFs | dt | Steps | Free RAM at start | Wall | Time/step | Peak RAM | Peak GPU (incl. display) | Max CG residual |
|---|---|---|---|---|---|---|---|---|---|
| D verify (CPU) | 16.8M / 26.2M | – | – | 8.0 GB | 51 s | – | 2.75 GB | none | – |
| C-D test | 16,781,564 | 4.6119 ns | 1000 | 7.5 GB | 68 s | 31.1 ms | 3.64 GB | 3.82 GB | 3.3e-16 |
| F-D test | 26,238,729 | 4.6119 ns | 1000 | 7.4 GB | 109 s | 51.4 ms | 4.91 GB | 5.33 GB | 3.6e-16 |
| **C-D** | 16,781,564 | 4.6119 ns | 75,892 | ~7.5 GB | 39.5 min | 30.71 ms | 3.64 GB | 3.82 GB | 6.6e-16 |
| **C-H** | 16,781,564 | 4.6119 ns | 75,892 | (same process) | 39.4 min | 30.69 ms | 4.02 GB | 3.83 GB | 6.8e-16 |
| F-D, 1st attempt | 26,238,729 | – | 0 | (same process) | killed in build by the Claude Code memory guard | – | – | – | – |
| **F-D** (fresh process) | 26,238,729 | 4.6119 ns | 75,892 | 7.44 GB | 63.0 min | 49.05 ms | 4.90 GB | 5.35 GB | 7.7e-16 |
| **F-H** (fresh process) | 26,238,729 | 4.6119 ns | 75,892 | 7.80 GB | 63.1 min | 49.10 ms | 4.91 GB | 5.36 GB | 7.8e-16 |
| Analyze (G + D4, CPU) | 4 records | – | – | 7.9 GB | 70 s | – | ~1–2 GB | none | – |

- Every run passed its own coupled time-step check (policy `raise`): coarse limit 6.134 ns, fine limit 4.612 ns.
- Every run's component hashes matched the D report before it started.
- All CG residuals stayed ≤ 7.8e-16.
- GPU peaks are whole-device used memory, including the display (about 1 GB).
- The waiter script I used to detect the end of the fine pair was also stopped by the memory guard during F-H's
  build. The runs themselves were not affected.

## Results

### D1–D3: PASS

See the setup and interim sections in git history (`d50f6b5`). Recess elements: 182 coarse, 306 fine. All physical
items match across the 4 runs. Hashes are in `D_report.json`.

### D4: physical check on band-limited bursts: PASS (both meshes)

- **Check:** at the pre-recess probe (x = 200 mm, top and bottom, components x and z — y is zero on the symmetry
  line), for all 8 burst frequencies (32 rows per mesh): band-limited |defect − healthy| for t < 18.946 µs, the
  earliest bulk-P recess echo, relative to the healthy burst peak.
- **Limit:** 1e-6.

| Mesh | Max (limit 1e-6) | Worst row | Informational: relative to the healthy pre-echo peak |
|---|---|---|---|
| coarse | **7.5e-10** | top u_z, 300 kHz | 5.2e-9 |
| fine | **2.8e-10** | top u_z, 300 kHz | 1.4e-9 |

### G: coarse vs fine (judged rows: 100–300 kHz, excluding 270 and 285 kHz)

| Comparison | Window | Rows inside window / judged | Worst envelope | Worst phase (periods) | Worst E1 arrival (periods) | Verdict |
|---|---|---|---|---|---|---|
| Defect | early | 21 / 55 | 0.088% (A0 post, 300 kHz) | 2.6e-4 | 3.7e-4 | **PASS** |
| Defect | whole | 55 / 55 | 0.100% (A0 side, 300 kHz) | 2.1e-4 | 3.7e-4 | **PASS** |
| Healthy | early | 23 / 55 | 0.0028% (S0 post, 300 kHz) | 4.5e-6 | 1.9e-5 | **PASS** |
| Healthy | whole | 55 / 55 | 0.0068% (receiver, 300 kHz) | 1.3e-5 | 1.9e-5 | **PASS** |
| Defect − healthy | early | 3 / 55 | 0.143% (S0 post, 300 kHz) | 1.8e-4 | **13.59** (A0 far, 250 kHz) | **FAIL** (1 row) |
| Defect − healthy | whole | 55 / 55 | 0.180% (S0 side, 250 kHz) | 4.1e-4 | **13.59** (A0 far, 250 kHz) | **FAIL** (1 row) |

- **Without the A0 far 250 kHz row,** the worst defect − healthy arrival is 0.0041 periods (A0 far, 300 kHz).
- **Reported-only rows** (50 kHz, 270 and 285 kHz), worst values:
  - defect: envelope 0.098%, arrival 3.5e-4;
  - healthy: envelope 0.0065%;
  - defect − healthy: envelope 0.175%, phase 4.1e-4, arrival 0.0072 periods.
- **Early-window coverage:** in the early windows the Phase 2 rule judges the envelope only for rows whose whole
  direct packet ends before the first edge reflection (21, 23 and 3 of 55 rows). The arrival is judged on all 55.
- **No row** had an exactly-zero burst in its window (`no_signal_in_window` = 0).

**Receiver voltage, whole window** (envelope / phase / arrival):

| Frequency | Defect | Defect − healthy |
|---|---|---|
| 50 kHz | 0.017% / 3.7e-5 / 2e-5 | 0.012% / 4.6e-5 / 3e-5 |
| 100 kHz | 0.030% / 5.5e-5 / 1e-5 | 0.018% / 7.6e-5 / 2e-5 |
| 150 kHz | 0.053% / 6.5e-5 / 9e-5 | 0.045% / 8.4e-5 / 4e-5 |
| 200 kHz | 0.059% / 7.7e-5 / 1.4e-4 | 0.069% / 9.0e-5 / 3e-5 |
| 250 kHz | 0.061% / 9.1e-5 / 1.0e-4 | 0.087% / 9.7e-5 / 0 |
| 270 kHz | 0.067% / 9.7e-5 / 1.9e-4 | 0.104% / 1.07e-4 / 3e-5 |
| 285 kHz | 0.071% / 1.02e-4 / 8e-5 | 0.114% / 1.28e-4 / 1e-5 |
| 300 kHz | 0.073% / 1.03e-4 / 5e-5 | 0.123% / 1.46e-4 / 8e-5 |

**The failing row** (A0 far (250, 120) mm, 250 kHz, defect − healthy):
- strongest-peak E1 arrival: coarse 306.095 µs, fine 251.751 µs, a difference of 13.586 periods;
- the same row's windowed envelope error is 0.170% and its phase error 3.5e-4 periods, both passing;
- matched packets (informational):

| Packet (coarse / fine) | Timing difference (periods) | Height difference |
|---|---|---|
| 220.447 / 220.456 µs | −0.0022 | −0.039% |
| 251.751 / 251.751 µs | −0.0001 | −0.058% |
| 306.095 / 306.102 µs | −0.0019 | +0.011% |
| 348.478 / 348.479 µs | −0.0004 | −0.110% |

The two tallest packets differ in height by 0.005% (coarse) and 0.064% (fine), in opposite order.

### Comparison with Step 5 (same meshes, layout slab)

| Coarse vs fine, whole window | Step 5 layout | Full plate |
|---|---|---|
| Defect, worst envelope | 0.142% | 0.100% |
| Healthy, worst envelope | 0.0059% | 0.0068% |
| Defect − healthy, worst envelope | 0.195% | 0.180% |
| Defect − healthy, worst arrival | 0.0011 periods | 0.0041 periods (excluding the failing row) |

## Tests

- `tests.test_pzt_terminal`: 12/12 pass.
- `tests.test_record_time`: 3/3 pass.
- `tests.test_packet_arrival` (new arrival metric): 4/4 pass.

## Problems

1. **D−H arrival metric on the A0 far 250 kHz channel.** Strongest-peak picking is ill-conditioned when two packets
   are equally tall; this causes the one FAIL above. Not changed.
2. **Claude Code's memory guard** killed the first queue process during the F-D build, and later my waiter script.
   Resolved by running each fine run in its own detached process. No simulation result was affected.
3. **Early windows** judge envelope and phase on few rows (3 of 55 for defect − healthy). That is how the Phase 2
   rule works for long packets, but early-window coverage of defect − healthy is thin.

## Assumptions

- Bond loss 0.02 and the 175 kHz damper reference are ASSUMED (as in Step 5).
- c_L comes from the plate material json.
- GB = 1e9 bytes.

## Commit

c68fd0a (this step). Hash recorded in the following commit.

## Decision and arrival metric from now on

**Decision (user, 2026-12-11):**
- Convergence results accepted.
- The defect − healthy arrival row above is recorded as FAIL (informational), for the cause stated at the top.

**Arrival metric from now on.** Defined 2026-12-11, before any result it will judge. Implemented in
`traxis/packet_arrival.py`; `tests/test_packet_arrival.py` passes 4/4.
1. Band-limit both signals and find envelope packets exactly as for E1.
2. Significant packets: interior, ≥ 10% of that signal's maximum. Partner candidates: interior, ≥ 5% of the other
   signal's maximum.
3. Pair packets by time proximity: mutual nearest, |Δt| ≤ 0.5 period.
4. Compare the matched pairs. The row passes iff every significant packet of both signals is matched and
   max |Δt|·fc < 0.05 periods (threshold unchanged). An unmatched significant packet fails the row.
5. Applied to every row.

The tallest-peak E1 difference is reported alongside for continuity (`arrival_row` returns both). The results in
this document were judged before this definition and are not re-evaluated with it.

Decision and metric committed in 5f8b841 (hash recorded in the following commit).

## Informational re-check: packet-matched arrival on all G rows (2026-12-11)

**Recorded verdicts are unchanged.**

- **Script:** `examples/q5_fullplate_packet_recheck.py`.
- **Output:** `docs/research-results/q5-fullplate/packet_recheck.json`, a separate file; `analysis.json` is
  untouched.
- **Cut-offs (confirmed by the user):** significance 10%, partner floor 5%, mutual nearest within half a period.
  Limit 0.05 periods.
- **Bursts and channels:** the same as G.
- **Interval:** the whole burst record, as for the official G arrival. The result is therefore the same for the early
  and whole windows.
- **Continuity check:** the recomputed tallest-peak differences equal the official ones exactly in all 264 rows.

| Comparison | Judged rows: packet pass | Worst matched pair (judged) | Pairs / unpaired (judged) | Official tallest-peak FAILs (judged) | Reported-only rows: packet pass |
|---|---|---|---|---|---|
| Defect | **55 / 55** | 0.0043 periods (A0 side, 250 kHz) | 494 / 0 | 0 | 33 / 33 (worst 0.0093) |
| Healthy | **55 / 55** | 0.0025 periods (A0 post, 300 kHz) | 475 / 0 | 0 | 33 / 33 (worst 0.00011) |
| Defect − healthy | **55 / 55** | 0.0113 periods (A0 far, 250 kHz) | 489 / 0 | 1 (FAIL informational) | **32 / 33** |

**The officially failed row** (defect − healthy, A0 far (250, 120) mm, 250 kHz) passes the packet-matched metric:
- 12 matched packets, none unpaired;
- worst pair 0.0113 periods, a 10.7% packet at 141.1 µs (height difference 0.075%);
- the 0.0022 in the diagnostic above covered only the 4 largest packets.

**The one reported-only failure** (defect − healthy, S0 post x = 300 mm, 285 kHz, a receiver-dip frequency, not
judged):
- One unpaired coarse packet at 324.40 µs, 45% of the maximum.
- The envelopes on the two meshes are practically identical there (0.4491 vs 0.4489 of the maximum, at 324.40 vs
  324.39 µs).
- The dip after it, at 340.9 µs, sits exactly at the detector's separation rule ("below half the smaller peak"):
  ratio 0.4997 on coarse (separate packet) and 0.501 on fine (merged into the 350.55 µs packet).
- The other 25 packets on this row pair within 0.00093 periods.
- This is a packet-separation knife-edge, the same class as the tallest-peak switch. It is reported as found; no
  cut-off was changed.

## Backup (2026-12-11)

- `outputs/q5-fullplate/` was copied in full to `E:\TRAXIS Project Outputs\q5-fullplate\` (robocopy /E).
- Verification: 33 / 33 files, 80,986,337 bytes on both sides, SHA-256 identical for all 33 files, no missing or
  extra files.
- Manifest: `E:\TRAXIS Project Outputs\q5-fullplate-SHA256-manifest.csv`, beside the copy so the copy stays an exact
  mirror.

| File | Bytes | SHA-256 (first 16) |
|---|---|---|
| C-D/records.npz | 20,054,712 | FB955311A870DA00 |
| C-H/records.npz | 20,054,704 | E791D45CC6736CC1 |
| F-D/records.npz | 20,054,820 | B1441140CF1DAA02 |
| F-H/records.npz | 20,054,804 | EA3EC33256386C0D |

Re-check and backup committed in the commit that adds this section (hash recorded in the following commit).
