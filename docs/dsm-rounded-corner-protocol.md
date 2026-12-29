# Rounded inside corners: tables and test plates (plan, 2026-12-28)

Written and committed before any result. Asked for by Hunter on 2026-12-28.

## What
- Scattering tables for 20 x 0.75, 30 x 1.5 and 40 x 2.0 mm holes with a **0.25 mm radius at the inside corner between wall and floor only**. The rim at the surface stays sharp; width and depth stay the same.
- Meshes, not studied again: 20 x 0.75 global level 2; 30 x 1.5 `local_z750_750_w187.5` level 2; 40 x 2.0 global level 1 (`docs/dataset-step2-fillet-results.md`, `docs/dataset-step2-optimization-results.md`).
- Then the test plates P02, P03, P04, P05 and P06 with these tables, and sharp against rounded.

## The same as for the sharp tables
807 frequencies of the 1,800 us grid; time step of the stored sharp table of the size (it only enters as the small time-step correction); clamp radii from the sharp mesh with the sharp rule; ring sources, fit radii, power normalization, mode order S0, A0, SH0, A1, SH1; order rule C1 (3 further orders below 1e-4 at 468.9 kHz). The solver is the one of the earlier rounded-corner study: PARDISO with iterative refinement, limit 1e-10; a solve that stays above it is accepted only with a backward error of at most 1e-13, and is printed as `FLAG`. The extra check column of that study is left out.

## Checks and limits
| Check | Limit |
|---|---|
| Orders 2 and 9 of all three stored **sharp** tables again, against the stored tables, largest difference / largest entry | 1e-5 (the earlier proof limit) |
| Mode signs: displacement of S0, A0, SH0 at both surfaces after the sign rule (in-plane displacement at the top surface positive), rounded meshes against the modes used for the stored position data, all 807 frequencies | 1 % |
| Entries between A0 and S0/SH0: difference to the sharp table less than half of that with A0 turned round, at every frequency | must hold |
| Residual; C4 (two fit rings); C4 absolute; C7 (energy) | 1e-9; 1e-3; 1e-4; 1e-2 |
| P05 again from the **sharp** tables with this code, plate and glue parts, against the stored files | 1e-5 |
| Every plate: rounded tables used, their hash and the corner radius in the file, same holes, healthy signals, pairs, times and bursts, every one of the 392 signals differs from the sharp plate by more than 1e-4, glue parts add up to 1e-5 and belong to this plate | must hold |

A failed check stops the run. No limit is changed afterwards without saying so.

## Never mixed with sharp tables
Own folder `outputs/rounded`, names such as `D30_d1.5_rho0.25_local_z750_750_w187.5_L2_g1800`. The rounded table is loaded only by `dsm_rounded.load`, which checks hash, radius, mesh and size. Walls, position data and healthy signals do not depend on the corner and are read, never built. New plates: `~/real_plate_rounded_corners`, file names with `rho0.25`, label "testing only, never for training".

## Sharp against rounded (fixed now)
Per plate, at 100, 150, 200, 250 and 300 kHz, for all 56 pairs and per receiver, 0-400 us:
- total change: |rounded - sharp| / |sharp| (energy norm), in %;
- strength: |rounded| / |sharp| - 1, in %;
- timing: highest point of the cross-correlation within half a period, in periods; positive = rounded is later;
- weak signals (below 10 % of the strongest pair of the same plate and frequency): the absolute difference in volts and in % of the strongest pair. Percentages of weak signals alone say little, so timing and strength summaries leave them out.

## Sharing the computer
`tools/rounded_run.py`, in its own tmux session: no graphics card; at most 12 threads (workers x library threads), only on the 16 slow cores (8-23), so the 8 fast cores stay free; nice 19; fewer workers if less than 12 GB of RAM would stay free; below 8 GB the running order is ended, its memory given back, and it waits; more than 200 MB written to swap during a step counts as too little RAM (the step is ended and repeated with fewer workers). A finished order is never lost.

AI training (only looked at): its reports give the time per step only every few thousand steps. Every 10 steps it checks its own limits, always the same 3 short reads, seen from outside in `/proc`: the time between two checks / 10 is the time per step. Before / after 10 minutes / every 30 minutes it is measured with my work running and with my work paused, 1.5 minutes each. More than 10 % slower: half the threads, and again after 10 minutes. While no long training runs, there is nothing to compare; its first measurement is made with my work paused.

## Order and time
Sharp orders again, mode signs, P05 again, then order 8 of each mesh, timed and kept. Under 12 hours in all: go on without asking (20 x 0.75, 30 x 1.5, 40 x 2.0, plates). Otherwise stop and ask.

Note: the first `git commit` of this plan failed (no git name set), and the runner started without it. One check number was printed before I stopped it (sharp 20 x 0.75, order 2 again: 1.2e-11). That result was deleted and is made again after this commit; the checks and limits above were not changed, only the swap rule was made stricter.

Change, 22:00: the AI's speed was first measured by its reading rate. That turned out to come in random bursts (2.5 +- 1.6 MB/s) and was replaced by the measure above; the 10 % limit is the same.

Changes, 22:10 (before any rounded order was calculated):
- The mode check stopped on the 20 x 0.75 mesh: at the 4 lowest frequencies (21.1-22.8 kHz) the S0 wave of the healthy plate was not found. The eigenvalue problem held 1 next to 1e11. For the rounded meshes, stiffness and mass are now both multiplied by 2^-37 before it (the same waves mathematically) and the unit power is restored. S0 is found at all four; where the old calculation found the waves, both agree to 1e-12 (S0 at 26.7 kHz: 2e-6, the old one was less exact). Limits unchanged. The sharp repeat used the old, unchanged calculation.
- My diagnosis of this (8 processes of 3.3 GB each, started outside the runner) pushed about 2.8 GB of the AI training's memory into swap. The training went on. Since then nothing runs outside the runner except single small tests, and the runner plans 4 GB for the main process and measures the need per worker from every order.

Changes, 22:25 (before any rounded order was finished):
- Asked for by Hunter: before the full run the AI's time per step is compared over at least 10 minutes (11 minutes with my work running, then 4 minutes with it paused). It counts against both: my work paused, and before my start (0.313 s per step), the latter only while the same training goes on. More than 10 % slower: half the threads and the same comparison again. Then every 30 minutes, 2 minutes each. The AI goes first, also if the tables then take more than 12 hours; I ask only if they would need 12 hours or more with all 12 threads.
- Memory: both matrices of an order are built once in the main process and shared by the workers (before: 4 GB kept in the main process and a copy in every worker). The numbers do not change.

Changes, 22:40 (before any rounded order was finished; no limit, check or setting changed):
- A failure now stops only its own part: if a table fails a check, that table and the plates that need it are left out and the rest goes on. PROOF.json then lists the missing plates under `not_made` and has `complete: false`.
- `examples/dsm_rounded_rehearsal.py` runs the later steps (table checks, plates, glue parts, proof, comparison) once with made-up tables in a folder of its own, which it removes, so that programming faults show up early. None of its numbers is a result.

Changes, 22:50, decided by Hunter (no limit of a check changed):
- All three tables and the plates may be made without asking again, up to 24 hours in total (counted from the first rounded order, 22:13:39). This replaces the question at 12 hours. If the whole work would take longer, 20 x 0.75 and 30 x 1.5 are finished and 40 x 2.0 is left for Hunter.
- After each checked table the plates that are then possible are made, with glue parts, proof and comparison: P03 after 20 x 0.75, P02 and P06 after 30 x 1.5, P04 and P05 after 40 x 2.0. Plates made before are not written again.

Change, 23:15 (no limit changed): the AI's next programs are called `reconstruction_ai.large.honest`; the speed check knew only `retrain` and would never have measured them. It now knows both and reads both state files. At 23:09 the AI's plan stopped itself by its own rule ("the short check says no"), so no AI training was running when the full run started. The long comparison is made as soon as the next one runs.

Change, 00:15 on 29 Dec (the 10 % limit is the same): at 00:12 the check reported the AI 27 % slower and halved the threads to 6. The value with my work paused was wrong: the AI's test at step 3000 (until 00:09:34) fell into that window, 109 checks x 2.77 s = 301 s in a window of 240 s. A window now counts only if checks x median time between them is 85 to 110 % of its length; a comparison with a window that does not count neither halves the threads nor passes, it is repeated (after 3 tries every 10 minutes). The two valid windows of this training without a test in them give 0.3519 s per step with my work (23:57 to 00:08, 12 threads) and 0.346 s with it paused (23:53 to 23:57): 2 % slower. The threads stay at 6 all the same, because the AI goes first.

Change, 03:35 on 29 Dec: no AI program has run since 00:34 (its plan stopped by its own rule) and the graphics card is idle. While no AI program runs, my work uses the 12 threads allowed; as soon as one runs, the running step is ended and repeated with the number the speed check has left (now 6), and the long comparison is made. With 6 threads the AI needed 0.3536 s per step (valid window until 00:24), with 12 threads 0.3519 s.

Exception, 29 Dec, 11:40, accepted by Hunter AFTER seeing the result: the 40 x 2.0 table misses C4 (1e-3) at 6 of 100,244 values: order 4, A0 to S0, 23.33 to 26.11 kHz, up to 1.62e-3 (0.16 % instead of 0.1 %). It is accepted with this one exception. The limit stays the same for everything else: the code accepts exactly these 6 values, not larger than seen, and refuses the table if any other value is over the limit. The exception is written in the table, in P04 and P05, in PROOF.json, in the README and in the results.

Noise fix, 29 Dec, 12:15, accepted by Hunter AFTER seeing the result: in the rounded 40 x 2.0 table only, values below 1e-9 of the largest value at the same frequency are set to zero. Why, effect and tests: `dsm-rounded-corner-results.md`. All checks and limits are unchanged. The original table and the first P04 are kept in `~/real_plate_rounded_corners_before_noise_fix`. If P05 still fails a check, the work stops and Hunter is told; there are no further fixes.
