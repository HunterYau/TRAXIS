# Version 2: which selector goes to the final test (written before the new test plates were used)

Choice: `plates4x_avg`, the average of three seeds trained with 640 plates and two DAgger rounds. Reverses stay allowed.

Data used: 120 damaged validation plates only (`followup_validation.json`). Neither the old 36 test plates nor the new test plates were used.

Reasons:
- On the main number (average score for 1-30) the best two families are tied: 4x plates 0.4434 and no DAgger with the same number of points 0.4444 (mean of 3 seeds; difference -0.001, 95% interval -0.007 to 0.006).
- Of the averaged selectors, 4x plates has the highest main number (0.4438). At 50 measurements it has 0.5515, the best of those that were not blocked from reverses.
- The average of the seeds is used, not the best single seed, because the best of many seeds is partly luck.
- Blocking reverses made no clear difference, and "4x plates with reverses blocked" was not tested, so it is not used.

This tie-break was decided after seeing the validation results, not before. The expected gain over the original selector is small: about 0.008 on 1-30 (95% interval of the averaged selectors -0.001 to 0.018).
