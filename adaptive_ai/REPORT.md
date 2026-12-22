# Adaptive measurement AI, version 1: report

> **Everything here comes from a simple practice world with made-up signals. It is not TRAXIS data and does not show how well this works on real plates.**

## Main result

On 36 damaged practice plates that nothing had seen before, the learned selector made better maps than every other method except the oracle, which cheats.

Average map score over measurements 1-30 (1 = perfect, about 0.08 = found nothing):

| Method | Score | Selector's lead (95% interval) | Plates where the selector wins |
|---|---|---|---|
| Oracle (cheats) | 0.633 | | |
| **Selector** | **0.443** | | |
| Fixed list | 0.380 | +0.063 (0.035 to 0.092) | 27 of 36 |
| Uncertainty rule | 0.364 | +0.080 (0.053 to 0.109) | 31 of 36 |
| Same start, then random | 0.324 | +0.119 (0.084 to 0.156) | 32 of 36 |
| Random | 0.319 | not calculated | |
| Random without reverses | 0.311 | **+0.133 (0.099 to 0.169)** | 33 of 36 |

The comparison with random without reverses was fixed as the main result before the test.

**Fewer measurements:** the selector's average score passes 0.40 after 8 measurements. Random without reverses needs 20, the uncertainty rule 15 and the fixed list 13. (I added this comparison after the test, to explain the result.)

**The targets are still out of reach.** The selector met all targets at some point in only 15% of scans.

![Score by count](results/plots/score_by_count.png)

## What was built

- **Practice world.** Each measurement gives 6 numbers: loss of the direct wave and scattering in 5 arrival windows. The reconstructor weighs 4 million fixed layouts with 0-3 defects. They come from their own seed, never from the plates, and every method uses the same ones.
- **Selector.** 66,177 weights. A small CNN reads 64x64 maps and collects features in a narrow and a wide zone around each path. Its score is the uncertainty rule's score plus a learned correction that starts at zero.
- **Uncertainty rule, random methods, fixed list, oracle.** The rule and the selector share the same first 2 measurements and backups.
- **Map score** in a strict version (reports) and a smooth version (training).
- **Adapter for the real models**, tested with small untrained models of both types.
- **55 tests.** Among other things, they check that hidden signals and the truth cannot change a choice, that fast option testing equals the slow version, and that erasing a found defect never improves the score.

## How it learns

1. Practice scans on 160 training plates stop at different points.
2. At each point, all remaining options are tried, using the truth. This happens only offline.
3. The selector learns how much each option improves the map, including when it makes it worse, and how the options rank.
4. It then practises on scans it chose itself (DAgger, 2 rounds) and is trained again. In total: 5,120 sample points.

## Full test results

### Score at each count, damaged plates

| Method | 1 | 2 | 3 | 5 | 8 | 12 | 20 | 30 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| Oracle | 0.087 | 0.212 | 0.433 | 0.634 | 0.671 | 0.683 | 0.688 | 0.687 | not run |
| **Selector** | 0.082 | 0.100 | 0.168 | 0.263 | 0.407 | 0.483 | 0.520 | 0.548 | **0.507** |
| Fixed list | 0.082 | 0.100 | 0.158 | 0.182 | 0.260 | 0.388 | 0.478 | 0.531 | **0.544** |
| Uncertainty rule | 0.082 | 0.100 | 0.105 | 0.164 | 0.279 | 0.394 | 0.451 | 0.494 | 0.496 |
| Same start, then random | 0.082 | 0.100 | 0.111 | 0.144 | 0.205 | 0.299 | 0.411 | 0.487 | 0.530 |
| Random | 0.082 | 0.084 | 0.092 | 0.118 | 0.200 | 0.300 | 0.418 | 0.475 | 0.521 |
| Random without reverses | 0.082 | 0.083 | 0.087 | 0.112 | 0.185 | 0.285 | 0.404 | 0.481 | 0.529 |

**The selector helps early, not late.** At 50 measurements it is behind the fixed list and all the random methods. Its score also drops from 30 to 50. A likely reason is that it repeats itself: 30% of its choices are reverses of something already measured. This was not tested further.

### By number of defects (average over 1-30)

| Method | One | Two | Three | Healthy plates |
|---|---|---|---|---|
| Oracle | 0.797 | 0.609 | 0.492 | 0.997 |
| Selector | 0.594 | 0.425 | 0.311 | 0.979 |
| Fixed list | 0.461 | 0.385 | 0.296 | 0.963 |
| Uncertainty rule | 0.458 | 0.373 | 0.260 | 0.977 |
| Random without reverses | 0.352 | 0.334 | 0.246 | 0.969 |

There are 12 plates per damaged group and 8 healthy plates. With three defects, the selector is barely ahead of the fixed list.

![By defect count and targets](results/plots/by_defect_count_and_targets.png)

### Second result: reaching the targets within 30 measurements

| Method | Scans that ever meet them | Typical first count, only scans that meet them | Of those, stay met up to 30 | Success at 12 / 20 / 30 |
|---|---|---|---|---|
| Oracle | 22% | 6 | 19% | 10% / 10% / 11% |
| Selector | 15% | 11 | 27% | 8% / 11% / 10% |
| Fixed list | 11% | 13.5 | 25% | 3% / 6% / 4% |
| Uncertainty rule | 11% | 15.5 | 13% | 1% / 6% / 6% |
| Random without reverses | 7% | 21 | 43% | 0.4% / 2% / 4% |

All other scans count as failures. Even the oracle rarely gets there, so this mostly shows the limit of the practice reconstructor. The selector's 15% is 11 of 72 scans, too few for firm conclusions. The success rate at every count is in `results/final_test.json`.

### Each error on its own (average over 1-30, lower is better)

| Method | Depth | Outline | Size | Location | Misses | False alarms | Plate loss |
|---|---|---|---|---|---|---|---|
| Selector | 0.631 | 0.627 | 0.690 | 0.615 | 0.428 | 0.198 | 0.617 |
| Uncertainty rule | 0.714 | 0.702 | 0.771 | 0.704 | 0.547 | 0.212 | 0.660 |
| Fixed list | 0.685 | 0.696 | 0.753 | 0.689 | 0.525 | 0.190 | 0.661 |
| Random without reverses | 0.752 | 0.769 | 0.807 | 0.779 | 0.627 | **0.181** | 0.717 |

The selector is better on everything except false alarms, where the fixed list and random without reverses are slightly better.

![Differences and errors](results/plots/differences_and_errors.png)

### Harder conditions

| Test | Selector | Uncertainty rule | Random without reverses |
|---|---|---|---|
| Different physics: speed, strength, noise (12 plates) | 0.294 | 0.226 | 0.167 |
| Overconfident maps shown to the selector and rule (36 plates) | 0.425 | 0.368 | 0.311 |
| Two missing sensors (30 **validation** plates) | 0.335 | 0.284 | 0.252 |

The selector still helps in all three. With different physics its lead over random is +0.126 (0.083 to 0.174), but every score is much lower and no method except the oracle ever met the targets. With overconfident maps its lead over the rule is +0.058 (0.034 to 0.081).

### What it picks

- **Frequencies:** mostly 200-300 kHz, and 100 kHz almost never (0.3%).
- **Pairs:** spread out; no pair gets more than 7% of its choices.
- **Reverses:** 30% of its choices, against 18% for the rule and 5% for random.
- **Fallback to the rule for strange inputs:** never used in the final test, not even with different physics. So the fallback did not notice that mismatch.

![Choices](results/plots/choices.png)

Step-by-step scans (the first test plate with 1, 2 and 3 defects, not picked for looks): [one](results/plots/example_test-0008.png), [two](results/plots/example_test-0020.png), [three](results/plots/example_test-0032.png).

## Scoring rules, fixed before the test

Depth 20%, misses 20%, outline 15%, location 15%, whole-plate loss 12%, size 10%, false alarms 8%. Too-shallow depth costs 1.5 times as much. A missed defect also gets the worst depth, size and location error. A found defect must overlap the true one and be within 25 mm. Healthy plates use false alarms and plate loss, half each.

Five other sets of weights were tried on validation plates. The order selector, rule, fixed list, random without reverses stayed the same every time.

## How the plates were split

| Used for | Healthy | Damaged |
|---|---|---|
| Setting up the reconstructor | 2 | 14 |
| Training | 16 | 144 |
| Validation: tuning, early stopping, choosing the model | 6 | 30 |
| Final test | 8 | 36 |
| Different-physics test | 0 | 12 |

The code refuses to freeze if a test plate ID was used earlier. Random methods ran 20 times per plate and the others once for each of 2 noise conditions. Results were averaged within each plate first, and intervals are across plates.

## Computer use

| | Used | Limit |
|---|---|---|
| GPU time, everything | 69 minutes (28 for the final test) | 120 minutes |
| Highest RAM | 2.4 GB (aim was 2.2) | 2.5 GB |
| Highest GPU memory | 3.6 GiB | 4 GiB |
| Waiting for the GPU | none | 6 hours |

## What failed, changed or wasn't run

- **The first uncertainty rule was no better than random** (0.286 against 0.287 on validation). It was tuned with 13 settings on validation plates and reached 0.371. Without that, the selector's lead would have looked bigger than it is.
- **One data-collection run crashed** when missing sensors used up the fixed list. It was fixed, tested and resumed. The run is still in `gpu_ledger.jsonl`.
- **4 noise draws instead of 2** for training labels, because rankings with 2 were not stable enough.
- **The first training round used an older setup** (untuned rule, 3 start measurements). Its rule scores were recalculated.
- **Selector versions were too close to separate.** Three seeds of the final setup scored 0.430, 0.409 and 0.421 on validation. The best one was used, and averaging them did not help (0.420). **Only one trained selector took the final test, so the result could change with another seed.**
- **Not run:** removing one training method at a time, and training with miscalibrated uncertainty (the switch exists and is off).
- **Not built, as agreed:** the blurred or shifted map option, and combining the defect signals of two plates (README says where it would go).

## What this does NOT prove

- That it works on TRAXIS simulations or real plates. The signals are invented and much simpler.
- That it works with the real reconstruction AI. The adapter has only been tested with untrained models.
- That measurements can be cut by a certain amount on real plates.
- That your targets can be met. **The practice reconstructor has a ceiling:** in an early check, damaged plates averaged only about 0.57 even with all 280 measurements, because no layout in a fixed list is close enough with 2-3 defects.
- That the oracle is the best possible. It looks only one step ahead, but it knows the truth and the exact noise, so its lead cannot all be won.

Practice maps are 128x128. The main real configuration uses 256x256. The adapter works with the model's own size, and nothing was lowered during the work.

## Connecting the real reconstruction AI

1. **Train the reconstruction models to work with very few measurements.** Include scans with 1-4 measurements (and ideally 0), not only 5 or more. The selector makes its most important choices there, and maps the model never practised will mislead it.
2. **Keep plates apart.** Train 3 models. For selector training, use cross-fitting: `CrossFit` gives each plate a model that never saw it. Keep final test plates away from both AIs, including for tuning and calibration. Checkpoints don't list calibration plates, so add them as `calibration_groups` before calling `check_unseen`.
3. **Wrap the models:** `RealReconstructor(models, opt, sample, dt_s, t0_s, rms)`. With one model, use `passes=8` for dropout uncertainty.
4. **Use the model's map size:** set `map_size` in a copy of the config (256 for the main configuration).
5. **Replace the practice sensitivity table:** pass your own signal-to-noise per path and frequency to `Geometry(..., sensitivity=...)`.
6. **Make labels:** `subset_for_real_models` picks 32 random + 16 promising options, and `option_gains` scores them, encoding each recording only once. If the model uses physics maps, encodings can't be reused yet and the adapter stops with a message.
7. **Write the training loop for real maps.** `train.py collect` only drives the practice world. The network, losses and `fit` settings can be reused.
8. **Retrain the selector and its scales.** Don't use the practice weights directly: real maps and signal sizes are different. Starting from them is optional.
9. **Compare again** with random without reverses, the uncertainty rule and the fixed list, on new plates.

## Suggestions for version 2

- Discourage reverses late in a scan, and check whether that fixes the drop at 50 measurements.
- Make the "strange input" check more sensitive, since it missed the different-physics test.
