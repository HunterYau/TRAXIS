# RL side test: result (2026-12-30)

**RL is not better than our adaptive AI. By the rule fixed before the test, both RL versions are slightly worse.** Everything is simulated. The frozen AIs and the final-test verdict don't change.

52 checking plates, 5 scans each, small differences, 30 recordings per scan. Lead: RL minus our adaptive AI, plate by plate.

| Method | Average score over 30 recordings | Lead (95% range) | Goal 1 after | Goal 2 after | One hole | Two holes | Holes found, 10 recordings | Holes found, 30 recordings | False holes per 100 scans, 30 recordings |
|---|---|---|---|---|---|---|---|---|---|
| Our adaptive AI | **0.770** | | 8 | 15 | 0.813 | 0.625 | 89.7% | 97.2% | 1.9 |
| RL from our adaptive AI (2 seeds) | 0.760 | -0.010 (-0.018 to -0.001) **worse** | 8 | 17 | 0.807 | 0.604 | 87.2% | 97.3% | 1.0 |
| RL from zero (1 seed) | 0.755 | -0.015 (-0.028 to -0.003) **worse** | 11 | 16 | 0.814 | 0.556 | 85.3% | 96.2% | 2.7 |
| Old fixed list | 0.709 | -0.061 | 10 | 26 | 0.770 | 0.507 | 83.1% | 92.8% | 7.3 |
| New fixed list | 0.706 | -0.064 | 12 | 22 | 0.762 | 0.518 | 81.6% | 90.9% | 8.8 |
| My pattern | 0.694 | -0.076 | 12 | 22 | 0.739 | 0.543 | 81.9% | 97.5% | 1.9 |
| Random | 0.641 | -0.129 | 17 | more than 30 | 0.696 | 0.456 | 71.6% | 92.5% | 5.4 |

Goals 1 and 2: number of recordings from which the goals of the adaptive AI are met three times in a row (goal 1: 80% of the plates have all holes found and no false hole).

## What to know before believing it
- **The difference is small.** For RL from our adaptive AI the range ends just below zero (-0.0012). Its two seeds disagree: seed 0 had 0.776 (+0.006, not proven better), seed 1 had 0.744 (-0.025).
- **Our adaptive AI has a small advantage:** these 52 plates helped to choose it. RL never saw them.
- **RL had less training:** each RL version had 720,000 map calculations, 32% of what our adaptive AI had (2.26 million). RL from zero has only one seed.
- **Was RL still improving at the end? By our rule, no.** On the 48 training plates set aside, RL from zero was best early (0.764 after 108,000 maps) and ended lower (0.725). RL from our adaptive AI changed by +0.002 in the last quarter (the rule asks for 0.005); seed 0 had its best score at the very end, but it goes up and down by about that much. So no estimate for longer training is given. More training or other settings could still change the result.
- RL from zero is proven better after 1 and 2 recordings, and worse from 7 to 27. It almost only uses 200 and 300 kHz.
- What RL shows: starting from nothing it reached almost the same level as our adaptive AI, and it is proven better than the old fixed list (+0.045, 95% range +0.023 to +0.068), the new list, my pattern (+0.061) and random (+0.114).

## Checks
- Added after the result was known, not used for the verdict: our adaptive AI was played again on the same 260 scans. The graphics card rounds a little differently every time, and nearly equal choices then turn. 80 scans changed a little, the average by only 0.0001. Against these repeated scans both RL versions stay below zero as well.
- The scan of P05 in the pictures was played again too. Its fourth recording was P6 to P1 instead of P1 to P6, the same path in the other direction: the two values were 0.594683 and 0.594693. The score after exactly 4 recordings was therefore 0.12 instead of 0.33, later the same again. The pictures here show the repeated scan.
- All trainings can be continued with the same settings (`python -m rl_side_test.longer check`). Nothing is started without a yes.
- Graphics card: 3.6 of 4 hours.

Method: PPO. It fits because the reward comes after every recording and because it can start from an existing AI. Reward and rules are in PLAN.md.
