# Side test: is reinforcement learning (RL) better than our adaptive AI?

Written and committed on 2026-12-30, before any RL result and before any training code. Limit: 4 GPU hours of its own. The frozen AIs and the verdict of the final test never change because of it.

## What is protected
- All code is on the branch `research/rl-side-test` in the folder `TRAXIS-rl`. Everything the programs make goes to `TRAXIS-rl-results`. Linux itself forbids the RL programs to write anywhere else (Landlock, `safe.py`).
- Only copies of the frozen reconstruction AI, adaptive AI, tables and settings are used. Plates are only read. Checksums of 48,201 finished files are compared after the tiny test and at the end.
- The final-test plates are never opened.

## Old RL code
`traxis/policies.py` holds only random and fixed selection. The old RL code is `traxis/policy_training.py`: one scan at a time on the processor, another plate format, another score. It saves no time and is not used.

## Same conditions as our adaptive AI
- The 483 adaptive training plates, the frozen reconstruction AI, the same inputs, the same 280 options, the same network (`adaptive_ai.selector.Net`). RL also needs a second network that guesses the score still to come; it is used in training only.
- The same mix of practice scans: 60% with full real-life effects, 15% without a healthy scan, senders 55% all, 15% P1, 15% P1 and P2, 15% one to five by chance; the differences between plates of the frozen settings; a new random version every time a plate is used. Practice plates are turned and mirrored, as before.
- Our adaptive AI used 2,261,781 map calculations (2,069,557 "what if" maps and 192,224 maps of its practice scans). That is the target for every RL training. If it doesn't fit, all trainings get the same smaller number, and the report says so.
- No hidden values: the RL AI sees only what our adaptive AI sees. The truth is used only for the reward.

What is not the same, and whom it helps:
- The 52 checking plates chose the best version of our adaptive AI. Small advantage for our adaptive AI.
- Our adaptive AI practised with the reconstruction AI of 45,000 steps and without the differences between two plates (varied.py). RL practises with the final one and with these differences. Small advantage for RL.
- RL sets 48 of the 483 plates aside, so it practises on 435.

## Reward
After every recording: how much the map score improved. Scan of 30 recordings. The plain sum of all improvements is only the LAST score, whatever happens before. Our comparison uses the AVERAGE score over 30 recordings. So every improvement counts for all recordings that still have it: recording t gets improvement x (31 - t) / 30. The sum is then exactly the average score minus the score at the start. The map score is the one of the comparison, not the smooth one.

## Method: PPO
PPO learns from whole scans and changes the choices only in small steps, so a good start (version b) isn't destroyed, and it handles 280 options where the best one is uncertain. DQN would have to guess the value of all 280 options although only one of them is tried at each step.

Two versions, two seeds each (0, 1):
- a) from zero: the network starts with random numbers and equal chances for all options. The simple uncertainty rule is only one of the inputs, not a starting point.
- b) from our adaptive AI: starts from a copy, with its scores turned into chances. The width is set so that on practice scans about 8 options are really in play (perplexity 8). First only the second network learns, for 5% of the training.

Tuning: at most two short trials per version (seed 100, never used again), at most 10% of a training each, judged on the 48 plates set aside. The settings of trial 1 are the usual ones. Trial 2 changes the learning rate. The better one is used.

The best version of each training: every 5% of the training it is tested on the 48 plates set aside (balanced in hole sizes, one and two holes; two draws, small differences, all senders, always the most likely option); the highest average score over 30 recordings is kept. The 52 checking plates are not used for that.

## Time
Tiny test first, then the expected hours. If the plan doesn't fit into 4 GPU hours: one seed for a). If it still doesn't fit: shorter trainings, the same for a) and b).

## Comparison
52 checking plates, 5 draws, full real-life effects, small differences, all senders, 30 recordings: both RL versions, our adaptive AI, my pattern, both fixed lists, random (and the uncertainty rule in the tables). The others were already played on exactly these scans; their saved scans are used, and our adaptive AI is played again as a check.

Reported: average score over 30 recordings, lead over our adaptive AI with the 95% range plate by plate, recordings needed for goal 1 (80% of the plates) and goal 2 (50%), one-hole and two-hole plates, false holes.

## Rule, fixed now
For each version: average of its two seeds for every plate, minus our adaptive AI, 95% range over the 52 plates.
- RL is better if the whole range is above our adaptive AI.
- RL is worse if the whole range is below.
- Otherwise there is no proven difference.

## Learning curve
Score on the 48 plates set aside against the number of map calculations. The learning rate stays constant, so the curve doesn't become flat by itself. "Still improving when the time ran out": the average of the last quarter of the tests is at least 0.005 higher than that of the quarter before (average of the seeds). Then the report says that longer training could change the result.

## Pictures
As the user asked, whatever the result is. Example plate P05 with the typical draw 4, chosen before by a rule for the earlier pictures: of 41 draws the one whose scores lie closest to the middle, without looking at RL.

## Fixed after the tiny test, before any trial or training (2026-12-30)
The tiny test showed speed and checks only, no score of an RL AI.
- Checksums of all 48,201 files are the same, and writing outside `TRAXIS-rl-results` was refused in all 10 places tried.
- Our adaptive AI, played again with the copies on 20 checking plates: average score differs by less than 0.001. Not every choice is the same. Two runs of the same program differ in the same way: the graphics card adds in a changing order, and a near tie then turns.
- Speed: about 209 map calculations per second. One training with 2.26 million would need 3 hours, four would need 12. This doesn't fit, also not with one seed for a).
- So, as agreed: **one seed for a), two seeds for b), and every training gets 720,000 practice maps (24,000 scans, 300 rounds of 80 scans). That is 32% of what our adaptive AI had.** Expected: trials 0.45 h, trainings 3.2 h, comparison 0.1 h, together with the tests so far about 3.8 of 4 hours.
- For a) the rule is then used with its only seed.
- Trials: 72,000 maps each, seed 100, the higher score at the end of the trial is chosen. Learning rates: a) 0.0003 and 0.001. b) 0.00003 and 0.00001, because in the tiny test 0.0003 changed the chances of b) far too fast.
- The width of b) is 78.3 (8 options in play).
- 68 of 80 scans in every round have a healthy scan (85%).
- If the time limit comes before the last training is finished, its best version up to then is used and the report says so.

## Added by the user while the trials were running (2026-12-30, before any training or comparison was finished)
- Every training can be continued later with the same settings: `longer.py` starts from a copy of the last state and keeps the old files. It is never started without the user's yes.
- Report and captions say that every RL training had 720,000 map calculations, 32% of what our adaptive AI had, and that RL from zero has only one seed.
- If the learning curve of RL from zero was still rising at the end (rule above), the report estimates the GPU hours to reach 2.26 million. This is only an estimate; nothing is started.
