# Q5 full-plate convergence runs: interim (coarse pair done, fine pair interrupted)

**Status: INTERRUPTED.**
- C-D and C-H completed.
- F-D was killed during its build. Claude Code's background-task memory guard stopped the queue process because the
  system was critically low on memory.
- F-H never started.
- Per that guard's instruction, nothing has been restarted. G (coarse vs fine) needs the fine pair.

## Goal

Run D1–D3 again with the approved source-hash split, then E (1000-step tests, then the 4 local runs if coarse
≤ 6.5 GB and fine ≤ 7.2 GB), then F (light console) and G.

## What was built / changed

- **`examples/q5_fullplate_runs.py`:**
  - Source hash split:
    - `source_physical`: actuator, electrical conditions, signal, PZT A position/radius/thickness/face. Compared across
      all 4 runs.
    - `source_discrete`: PZT A electrode vector g. Compared defect vs healthy only.
  - New D2 rows: PZT capacitance and electrode (bonded face) area, compared across meshes at rel. 1e-3. This is the
    tolerance already stated in the D report.
  - Test monitor sampling changed to 0.05 s.
  - Each run now reads out the final-step CG residuals.
  - D4 also reports, for information only, the difference relative to the healthy peak *before* the echo.
  - In G, a row whose fine burst is exactly zero inside its window is marked `no_signal_in_window` and is not judged
    for envelope/phase. This was found in a dry run on the 1000-step test records.
- **`examples/pzt_terminal.py`:** minimal adapter.
  - `--queue PATH` watches a list of {label, log, result, total} in order.
  - The optional `detail` text of a log line (simulated time, ETA, CG residuals, peak RAM/GPU) is appended.
  - The "setup check" closing note is suppressed in queue mode.
  - Existing `tests/test_pzt_terminal.py`: 12/12 pass.
- **`configs/pzt/steminc-smd07t02r412wl.json`:** `training_randomization` block, marked **PROVISIONAL** until the
  real discs are measured.

  | Parameter | Range | Covers |
  |---|---|---|
  | Base profile | SM412-fitted v2 | f_r 296.95 kHz, C 3151.9 pF, kp 0.675 |
  | In-plane compliance scale (s11, s12, s66) | 0.8887–1.0856 | f_r 285–315 kHz |
  | ε33T scale | 0.8090–1.0946 | C 2550–3450 pF |
  | kp | 0.55–0.70 | spec minimum and above |

  - d31 = −kp·√((s11+s12)·ε33T/2); d33 and d15 are scaled with d31.
  - Per-sample time-step check; the stiffest draw is about 6% smaller.
  - Recorded only: `traxis/randomizer.py` does not use these ranges yet.

## Configuration

As in `docs/q5-fullplate-setup.md`: dt = 4.611860 ns, 75,892 steps, 350 µs, NCE51, nominal 30 µm bond, deterministic
host kernel, CG 50/64, residual check every 1000 steps.

## Every run

| Run | DOFs | dt | Steps | Wall | Time/step | Peak RAM | Peak GPU (incl. display) | Max CG residual |
|---|---|---|---|---|---|---|---|---|
| D verify (CPU, 4 models) | 16.8M / 26.2M | – | – | 51 s | – | 2.75 GB | none | – |
| C-D test (sampled every 1 s) | 16,781,564 | 4.6119 ns | 1000 | 67 s | 30.9 ms | 3.65 GB | 3.82 GB | (no check at 1000) |
| C-D test (sampled every 0.05 s, 1049 samples) | 16,781,564 | 4.6119 ns | 1000 | 68 s | 31.1 ms | 3.64 GB | **3.82 GB** (≤ 6.5) | 3.3e-16 |
| F-D test (0.05 s, 1697 samples) | 26,238,729 | 4.6119 ns | 1000 | 109 s | 51.4 ms | 4.91 GB | **5.33 GB** (≤ 7.2) | 3.6e-16 |
| **C-D full** | 16,781,564 | 4.6119 ns | 75,892 | 39.5 min | 30.71 ms | 3.64 GB | 3.82 GB | 6.6e-16 |
| **C-H full** | 16,781,564 | 4.6119 ns | 75,892 | 39.4 min | 30.69 ms | 4.02 GB (process lifetime) | 3.83 GB | 6.8e-16 |
| F-D full | 26,238,729 | – | 0 | killed during build | – | – | – | – |
| F-H full | – | – | – | not started | – | – | – | – |
| Analyze (coarse D4 only, CPU) | records | – | – | < 2 min | – | ~1 GB | none | – |

**Projections from the tests:**
- coarse full run: 31.1 ms × 75,892 = 39.4 min (actual 39.5 min);
- fine full run: 51.4 ms × 75,892 = 65.1 min.

GPU "peak" is whole-device used memory (`memGetInfo`), which includes the display (about 0.94–1.02 GB at idle).

## Results

**D1–D3 (re-run): PASS.**
- **D1:** coarse drops 182 recess elements, fine 306. Everything else is identical, including both source hashes.
- **D2:** all physical items are the same:
  - source_physical hash 8c925c41…;
  - PZT capacitance 700.66759 pF (Δ 1e-14);
  - electrode area 1.9242255e-5 m² (= πR²/2, Δ 1e-14).

  Only h and the patch parameters differ (allowed).
- **D3:** hashes for all 4 runs are in `docs/research-results/q5-fullplate/D_report.json`.

**E gates: PASS.** Coarse 3.82 GB ≤ 6.5 GB; fine 5.33 GB ≤ 7.2 GB.

**D4 (coarse pair): PASS.**
- Earliest bulk-P recess echo at the pre-recess probe: 18.946 µs (c_L from the plate material).
- Over all faces, non-zero components and the 8 burst frequencies, the maximum band-limited |defect − healthy| before
  the echo is **7.5e-10** of the healthy burst peak (limit 1e-6). The worst row is top u_z at 300 kHz.
- Relative to the healthy peak before the echo (informational): 5.2e-9.

**D4 (fine pair) and G:** not available; the fine runs are missing.

## Tests

- `tests.test_pzt_terminal`: 12/12 pass.
- `tests.test_record_time`: 3/3 (previous step).

## Problems

1. **The queue process was stopped by Claude Code's memory guard while F-D was building.** The queue ran all four
   runs in one Python process:
   - that process had a lifetime peak of 4.0 GB after the coarse runs;
   - the fine build needs about 4.9 GB in a fresh process (F-D test);
   - free RAM is about 6.8 GB of 16 GB.
2. The progress-log ETA counts the build time in the rate, so it reads high early in a run (85 min at step 1000 for
   a 39-min run). It is correct by the end. Cosmetic; **fixed** (the rate now counts propagation only).
3. The test with exactly 1000 steps triggers no periodic residual check; a final-step readout was added.

## Assumptions

As in the setup doc. GB = 1e9 bytes.

## Commit

See the commit that adds this file (hash recorded in the following commit).

## Recommendation

Restart only the fine pair (F-D, then F-H) on the 3060 Ti:
- **One fresh Python process per run.** This avoids the carried-over memory of earlier runs.
- **Launched detached from Claude Code** (a separate window via `Start-Process`), so the background-task memory
  guard does not stop it. Alternatively, start Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`.
- **Close memory-heavy applications** before the start.

Expected: about 66 min per run, peak about 4.9 GB RAM and 5.3 GB GPU. Then run G and D4 (fine) and report.
