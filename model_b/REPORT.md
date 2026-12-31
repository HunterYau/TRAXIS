# Model B side project: report (night of 2026-12-30 to 31, simulated plates only)

**Result: Model A is better.** Main number, fixed before (average map score, small differences, 10, 35 and 70 recordings, 105 checking plates):

| | A | B | B minus A | 95% range |
|---|---|---|---|---|
| both seeds | 0.739 | 0.570 | -0.169 | -0.193 to -0.146 |
| seed 0 | 0.748 | 0.550 | -0.197 | |
| seed 1 | 0.730 | 0.590 | -0.141 | |

The range doesn't include zero and both seeds agree, so the rule says: A is better. The 239 final-test plates, run once after freezing, show the same: A 0.740, B 0.555, difference -0.185 (-0.199 to -0.170). The verdict comes from the checking plates.

Checking plates, small differences (all other numbers: RESULTS.md):

| | A, 35 rec. | B, 35 rec. | main AI, 35 rec. | A, 70 rec. | B, 70 rec. | main AI, 70 rec. |
|---|---|---|---|---|---|---|
| holes found, % | 92.0 | 68.1 | 92.9 | 96.1 | 75.5 | 97.2 |
| false holes per 100 scans | 9.0 | 12.6 | 6.7 | 2.1 | 7.1 | 1.0 |
| position error, mm | 6.2 | 8.8 | 4.9 | 4.5 | 7.6 | 3.7 |
| width error, mm | 4.6 | 8.6 | 3.2 | 3.8 | 7.4 | 2.7 |
| depth error, mm | 0.088 | 0.092 | 0.058 | 0.079 | 0.083 | 0.052 |
| strict targets met, % | 10.2 | 2.4 | 19.0 | 20.7 | 5.5 | 33.3 |
| both holes of two found, % | 70.8 | 10.4 | 76.4 | 84.7 | 20.8 | 88.9 |
| 20x0.75 holes found, % | 58.3 | 5.6 | 55.6 | 77.8 | 16.7 | 66.7 |

The main AI is only a reference line: it had 60,000 steps, A and B 12,000. The 20x0.75 line is only 9 holes, each seen in 2 scans per seed, so it is rough.

- **Healthy plates** (500 scans per case): almost no false holes for all three (at most 0.4 per 100 scans, always with only 10 recordings).
- **Where B loses:** mostly on plates with two holes. With one hole it finds 92.4% with 35 recordings (A: 99.6%).
- **Probable reason, not tested:** the DAS picture is blurred and melts two holes into one spot (P06 shows it). A learns by itself what to read at the arrival times.
- **Time for one map** on the graphics card, 35 recordings: A 4.4 ms, B 6.4 ms, both plus about 64 ms for the corrections before. Extra memory: A 98 MiB (193 with 70 recordings), B 34 MiB. On the processor with 70 recordings B is faster (23 against 78 ms).

## What this result doesn't say
- It is about THIS Model B, with 12,000 steps and two seeds. It doesn't prove that every U-Net with DAS is worse. Both were still improving a little at the end.
- **Tuning:** B had two short trials tonight, A none. But A's design and settings were tuned for weeks earlier, so A had more tuning in total. The learning plan (learning rate and so on) was also chosen for A earlier.
- B had one small advantage: its DAS tables were made from 483 plates that A doesn't get. 48 of these plates gave the learning curves and the choice between the two trials.
- "Model A" already uses the calculated arrival times. So this compares a learned look-up with a fixed DAS picture, not "physics against no physics".

## Decisions during the night
1. A and B of one seed were trained side by side on the same batches: exactly equal examples, and faster.
2. DAS was rewritten for the graphics card (needed for training); largest difference to the old program 0.0002% of the highest value.
3. Trials of B, 1,500 steps: plain DAS picture 0.309, with 5 frequency pictures 0.270. The plain one was chosen by the rule.
4. The small test before the night scored 20-step test models and the main AI on 8 of the 105 checking plates, only to try the program. Nothing was chosen from it.
5. One error in the small test (a missing import) was fixed before the real start. In the night nothing broke.
6. After the results only pictures (layout, one lost label), times in the plan and this report were changed. Models and test programs are the frozen ones.
7. The main AI was not run on the final-test plates again; its saved results were used.
8. Test leftovers of this project (small-test models and pictures) were removed.

Graphics card: 4.1 of 8 hours. All 67,829 files of the finished work have the same checksums as before, the other branches are unchanged, nothing was pushed.

## What is where
models/ (A0, A1, B0, B1), pictures/ (6, PNG and PDF), results/, RESULTS.md, PLAN.md, model-b.bundle (code, branch research/model-b), checksums/, SHA256SUMS.
