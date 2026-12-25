# Paused on request, 2026-12-25 00:05

Task: the main program for 1,000-2,000 physics-simulated plates (`reconstruction_ai/large`). Nothing is running. Delete this file when the task is finished.

## Done

- All 8 items are built. The 15 new tests passed; afterwards `adaptive.py`, `settings.json` (`line_up_again_until`) and one rule in `store.py` changed, and only the 5 dataset tests were run again.
- Checks with saved results in `reconstruction_ai/large/results`: same maps, lining up, shares of the examples, bad readings, cached against normal maps, speed with 300 and 2,000 plates, 7 short stability trainings (`stability/`), the whole chain (`chain/`).
- Test datasets are complete on E: in `two-ai-rehearsal/large/test-datasets` (5 plates, 10 pilot plates, 300 and 2,000 made-up plates).

## Left to do

1. **Longer stability training, all options on (3,000 steps, roughly 15 minutes).** Stopped after about 1 minute, before its first saved point, so it starts from the beginning. Once it has passed step 500, the same command continues it:

   ```bash
   L="E:/TRAXIS Project Outputs/two-ai-rehearsal/large"; NEED_MB=4000 bash rehearsal/when_free.sh reconstruction_ai.large train "$L/test-datasets/made-up-2000" --on ABCDE --name long_all --folder "$L/stability" --results reconstruction_ai/large/results/stability --set training.steps=3000 training.check_every=500
   ```

   Watch its RAM: the speed test reached 2.25 GB of the allowed 2.5 GB.
2. **Tests, one file at a time:** `reconstruction_ai.large.tests.test_large`, then all in `reconstruction_ai/tests` (not run since `model.py`, `arrivals.py` and `train.py` changed; three are known to pass only when run alone), `rehearsal/tests`, `adaptive_ai/tests`, `plate_recordings/tests`.
3. **Report:** `REPORT_DRAFT_later_work_4.md` goes into `REPORT.md` after Later work 3. Fill in `LONGRUN` and `TIMES`, check its numbers against the result files, then delete the draft. Also update the summary, Resources, the changed-files table, and "Nothing has been moved" in Later work 2.
4. **`GUIDE.md`:** it mentions a time table in step 10 that doesn't exist yet. Add it from the measured speeds.
5. Update `rehearsal/README.md` with the new commands, commit, push, short report, stop.

## GPU time

The ledgers show 0.62 of 8 hours. Not in them: stopped runs and making the first 1,595 of the 2,000 made-up plates, together roughly 15 minutes.
