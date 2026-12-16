# Dataset step 2: amendment 5 session (2026-12-16)

**Amendment.** `docs/dataset-step2-protocol-amendment-5.md` was committed first (ac56382), before any code change, Wandowski run or queue run.

**The queue was NOT launched.** No judged result exists yet: no nominal table, C9 or Wandowski comparison. The only GPU runs were two 3,000-step Wandowski timing pilots, which are not judged and write only to `outputs/dataset-step2/wandowski/pilot_*`.

## 1. Changes

**900 µs bins.**
- `examples/dataset_step2_fdtables.py`: `BINS = k/900 µs`, k = 19…422 (404 bins, 21.11–468.89 kHz). The order rule stays at 468.89 kHz.
- `examples/dataset_step2_fd_diligent.py`: `BIN = 1/900 µs`. The experiment grid is 289 bins at 20–340 kHz plus 12–15 exact judged frequencies; the FE grid is 163 bins at 20–200 kHz plus 5–14 exact.
- The tolerance grid uses all 404 bins (`dataset_step2_queue.py` `t_tolerance` and `t_tolerance_report`). Amendment 4's every-4th-bin subset is withdrawn.
- No nominal table had been run, so nothing cached is invalidated. The pilot caches carry their own labels.

**C9: 900 vs 1800 µs.**
- `ODD1800 = k″/1800 µs`, k″ = 37, 39, …, 845 (405 bins).
- `C9_P = (900 µs, 1800 µs)`, window [0, 850 µs], limit 1e-4. Shapes, orders and sources are unchanged.
- Code check on a synthetic delay (not a C9 result): the peaks land at the delay on both grids. A 300 µs delay gives 1.6e-5. An undamped 800 µs delay gives 9e-4: its band-limit tail crosses the 900 µs period, which is what C9 detects.

**Fit-node fields** are stored only for the C9 orders {0, 1, 2, 5} of the nominal 20 × 1.5 and 40 × 2 tables and their odd-bin runs (16 files, 0.33 GB). Other order files are 0.38 MB each.

**Wandowski** (new `examples/dataset_step2_wandowski.py`; queue tasks `wandowski_LF`, `wandowski_HF`, `wandowski_analyse`, after `tolerance_report`).
- The measured `.mat` was copied read-only, hash-verified (SHA256 128bf3c8…d158e6), to `outputs/experimental-validation-20261116/sources/`.
- The model, sensors and processing are exactly as in amendment 5 §2.
- Sensors are recorded each step by a deterministic block-reduction kernel in a `PlateForceSolver` subclass. The `traxis` solver modules are unchanged.

## 2. Checks run (all PASS)

| Check | Result |
|---|---|
| Wandowski unit checks (`wandowski_unit_checks.json`), LF and HF | Source: Σ F_x = 0 (≤ 1e-18); xx moment = πr²/2 to 1e-15 relative. PZT functional on u = (x − x_p, y, 0) = πr² to 1e-15. FBG functional on u_x = x = 1 to 5e-14. |
| Wandowski GPU pilots, 3,000 steps, not judged | LF: 13.9 M DOFs, dt 7.173 ns, 5.23 ms/step, peak device 2.46 GB, peak RSS 3.11 GB, FP32 plate. HF: 17.0 M DOFs, dt 7.070 ns, 6.23 ms/step, 2.76 GB, 4.28 GB. |
| `analyse()` end-to-end smoke test | Synthetic pure-delay records, written to the scratchpad only. All 20 rows were produced. The 50 kHz PZT S0 delay lands 0.06% from the measured packet, which confirms the time origin of the drive convolution. Verdicts on synthetic data mean nothing and were not kept. |
| Queue selftest | PASS: stop mid-run → `stopped`; resume → `done`; re-run skips. |
| Unit tests (packet arrival, force source, modal arrival, axisym harmonic) | 24/24 OK |

**Time step.** The Stage-0 plan's 2.15 ns step assumed resolved PZT bodies. The bare 2-layer plate's stable step is 3.3× larger, so the Wandowski runs are about 5 + 4 min instead of 7 + 7 min.

## 3. Final queue order and projected times (`fd_pilot_v5.json`; `plan` prints it)

| # | Task(s) | Projected |
|---|---|---|
| 0–4 | check (b): incident A0, A1, A2; decide; re-run A3 (unchanged, 900 µs real-frequency grid) | 1.86 h |
| 5–8 | tables 40 × 2, 40 × 0.75, 40 × 1.5, 20 × 0.75 | 2.03 h |
| 9–10 | C2 20 × 0.75, C2 40 × 2 (all orders; 40 × 2 projects to 1.3 h, under the 2 h subset rule) | 2.07 h |
| 11 | C5 40 × 2 | 0.03 h |
| 12–16 | tables 20 × 1.5, 20 × 2, 30 × 0.75, 30 × 1.5, 30 × 2 | 1.99 h |
| 17 | tables C4 / C7 / C8 | 0.33 h |
| 18 | C9 wrap (900 vs 1800 µs) | 0.12 h |
| 19–21 | Diligent experiment, FE, analysis | 4.48 h |
| 22–41 | tolerance grid (19 shapes, 404 bins) + report | 10.09 h |
| 42–44 | Wandowski LF, HF, analysis | 0.16 h |
| | **Total** | **23.2 h** (amendment 4: 8.7 h) |

These are estimates: the amendment 4 PARDISO pilot times scaled by bin count (tables, C2, C4/C5/C7/C8 and Diligent × 2; C9 × 405/202; tolerance × 404/51). The Wandowski times come from the measured pilots.

**Tolerance grid.** It is 10.1 h of the 23.2 h. At every 4th 900 µs bin (Δf = 4.44 kHz) it would be about 1.3 h, for a total of about 14.4 h. That would need a further amendment before the queue reaches task 22.

## 4. Disk (C:)

| Item | Estimate |
|---|---|
| Order files | about 1,120 orders × 0.38 MB ≈ 0.43 GB |
| C9 fields | 0.33 GB |
| Check (b) and Wandowski | 0.02 GB |
| **Queue cache total** | **≈ 0.8 GB** |

- C: is 28.1 GB free now, so about 27.3 GB stays free after the queue.
- If the pagefile also grew by the 4 GB swap limit, about 23 GB would stay free. That meets the ≥ 10 GB requirement.

## 5. Commands (the user launches)

From cmd.exe, in the worktree:

```
cd /d C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.worktrees\dataset-scattering-tables
set PYTHONPATH=.
..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue run --workers 10
```

In PowerShell, use `$env:PYTHONPATH = '.'` instead of `set`. Then, in a second window with the same `cd` and `PYTHONPATH`:

| Command | Action |
|---|---|
| `..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue console` | Live status + log tail. Ctrl+C leaves the console; the queue keeps running. |
| `..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue stop` | Safe stop before the next solve batch (≤ about 2 min; ≤ about 5 min during a Wandowski GPU run). |
| `..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue status` | One status print. |
| `..\..\.venv\Scripts\python.exe -m examples.dataset_step2_queue plan` | Task list and projection. |

- **Resume:** the same `run` command continues from the first unfinished task, and cached orders are reused.
- **Fixed-check failure** (check (b), C2, C4/C5/C7/C8, C9, Diligent): the queue writes `outputs/dataset-step2/queue/HALT.json` and stops. It refuses to start while that file exists. Delete it only after deciding how to proceed.
- **Wandowski FAIL:** recorded in `wandowski_dataset_profile.json`, not halted on, because it is the last task.
- **Swap guard:** swap above 4 GB stops the queue.
