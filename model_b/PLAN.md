# Model B: plan and rules, written before any training or result (2026-12-30, committed at 23:15; the addition at the end at 23:28)

Side project, own limit 8 GPU hours. The frozen main AI, the adaptive AI and all earlier results never change, whatever comes out.

## Protection
Own branch `research/model-b`, own worktree, own folder `TRAXIS-model-b`. The programs can only write in that folder (`safe.py`, enforced by Linux) and use copies of the main AI, the settings and the DAS tables. Checksums of all finished work before and after. No push.

## The two models
- **A**: exactly the design of today's reconstruction AI, fresh weights. It reads every recording at the calculated arrival times with learned filters.
- **B**: the improved DAS of the final test makes a picture (calculated on the graphics card, checked against `das.py`). A U-Net with a ResNet encoder reads it. A wave encoder like that of A turns every recording into a list of numbers, and attention joins them in the middle of the U-Net. Same five output maps as A. About as many weights as A (difference below 3%).
- Known difference in advance: the DAS tables (average curves) were made from the 483 adaptive training plates. A doesn't get them.

## Same for both
Reconstruction training plates (1,716), corrections of the signals, mix of small, medium and strong differences, plates shown more often, 1 to 70 recordings, loss, AdamW, learning rate 0.001 with warm-up and slow decrease (the plan of the first training of the main AI), clipping, number of steps, seeds 0 and 1. A and B of one seed are trained side by side in one program on exactly the same batches. The last step is used, nothing is picked from the curves.
Steps: 12,000 each, or fewer, equal for all four, if the small test of the speed shows that it doesn't fit. The number is fixed before the first training.

## Trials
At most two for B, 1,500 steps, trained on the 1,716 plates, judged on 48 of the 483 adaptive training plates (small differences, 10, 35 and 70 recordings, map score):
1. `picture`: the DAS picture as in the final test (combined picture, strength, coverage).
2. `frequencies`: the same, plus one unsmoothed picture for each of the 5 frequencies.
The higher map score wins. No trials for A tonight; but its design and settings were tuned for weeks, so A had more tuning in total. The learning curves use the same 48 plates. The 105 checking plates are not looked at before the test.

## Test
105 checking plates; none, small and medium differences; 10, 35 and 70 recordings; 2 draws; every scan has its own differences; the same recordings for all. 500 healthy scans for every condition. Also calculation time and memory. The main AI is shown as a reference line; it had much more training.

## Rule
Main number: average map score, small differences, over 10, 35 and 70 recordings. Difference B minus A plate by plate (mean of both seeds and both draws); 95% range by drawing whole plates again (10,000 times). One model is better only if the range doesn't include zero AND the difference has the same sign with both seeds. Otherwise: no proven difference. Everything else is only described.

## Final-test plates
Only if everything before worked and there is time (start before 6:10). Both models are frozen (checksums) first. One run, 239 plates, same conditions, no healthy scans. The main AI is not run again, its saved results are used. Nothing changes afterwards, and the verdict comes from the checking plates.

## If time is short
First the final test is left out, then the pictures. Everything is finished by 7:00.

## Fixed after the small test, before the first training (23:28)
- DAS picture on the graphics card = `das.py` (largest difference 0.0002% of the highest value).
- Weights: A 1,801,070, B 1,784,697 (0.9% fewer; with frequencies 1,793,517).
- Speed: 0.27 s for a batch, 0.09 s for a step of A, 0.06 s for a step of B. So 12,000 steps for all four fit: about 1.5 hours per seed.
- A stopped training continues as before (differences only as large as between two uninterrupted runs).
- Typical plate in the pictures: the checking plate whose score (35 recordings, small differences, average of A and B) is closest to the average of all plates.
