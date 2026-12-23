# Adaptive measurement AI: report

> **Everything here comes from a simple practice world with made-up signals. It is not TRAXIS data and does not show how well this works on real plates.**

This report has two parts: the version 2 follow-up first, then version 1 as it was written, with notes where version 2 changed a conclusion.

# Part 1: version 2

## Main result

The final selector clearly beats every earlier method except the original selector and the oracle, which cheats. **Its lead over the original selector is too small to be sure of.**

New final test: 120 damaged practice plates that nothing had used before, run once. Average map score over measurements 1-30 (1 = perfect):

| Method | Score, 1-30 | At 50 | Final selector's lead, 1-30 (95% interval) | Plates where it wins |
|---|---|---|---|---|
| Oracle (cheats) | 0.635 | not run | | |
| **Final selector** | **0.448** | **0.554** | | |
| Original selector | 0.442 | 0.537 | +0.0065 (-0.003 to 0.016) | 61 of 120 |
| Uncertainty rule | 0.378 | 0.522 | +0.070 (0.053 to 0.087) | 99 of 120 |
| Fixed list | 0.367 | 0.515 | +0.082 (0.062 to 0.102) | 97 of 120 |
| Same start, then random | 0.322 | 0.503 | +0.127 (0.109 to 0.144) | 111 of 120 |
| Random without reverses | 0.311 | 0.496 | **+0.137 (0.119 to 0.155)** | 111 of 120 |
| Random | 0.309 | 0.503 | not calculated | |

- **At 50 measurements** the final selector leads the original by 0.017 (0.001 to 0.033). This was not a planned main comparison and only just clears zero, so treat it as a hint.
- **Fewer measurements:** both selectors pass an average of 0.40 after 8 measurements. The rule needs 12, the fixed list 14 and random without reverses 20.
- **Healthy plates (12):** 0.978 for both selectors, 0.970 for the fixed list.
- **All five other sets of score weights** put the final selector first among the methods that don't cheat.

![New final test](results/plots/v2_final_test.png)

| Average over 1-30 | One defect | Two | Three |
|---|---|---|---|
| Oracle | 0.775 | 0.652 | 0.478 |
| Final selector | 0.569 | 0.456 | 0.320 |
| Original selector | 0.568 | 0.447 | 0.310 |
| Uncertainty rule | 0.486 | 0.380 | 0.269 |
| Fixed list | 0.422 | 0.402 | 0.276 |
| Random without reverses | 0.362 | 0.343 | 0.229 |

**Targets are still rarely met.** All other scans are failures.

| Method | Ever met within 30 | Met at 30 |
|---|---|---|
| Oracle | 24% | 14% |
| Final selector | 12% | 7% |
| Original selector | 12% | 4% |
| Uncertainty rule | 8% | 3% |
| Fixed list | 6% | 3% |
| Random without reverses | 5% | 2% |

## How the experiments were done

Steps 1-5 used only training plates and 120 damaged validation plates (the old 30 plus 90 new ones, because 30 were too few to separate close versions). Every version was trained with 3 seeds. "Averaged" means one selector that averages the three seeds' corrections.

Part of version 1's training data came from older settings. So a **clean recipe** was trained again from the start (160 plates, two DAgger rounds), and each removed part is compared with that.

Score = average over 1-30:

| Version | Seeds | Mean | Averaged | Mean at 50 |
|---|---|---|---|---|
| Original (version 1) | 0.439, 0.429, 0.439 | 0.436 | 0.436 | 0.536 |
| Original, reverses blocked | 0.440, 0.427, 0.439 | 0.435 | 0.433 | 0.536 |
| Clean recipe | 0.440, 0.434, 0.423 | 0.432 | 0.438 | 0.535 |
| Clean recipe, reverses blocked | 0.437, 0.429, 0.425 | 0.430 | 0.437 | 0.544 |
| Retrained without reverses | 0.424, 0.433, 0.431 | 0.430 | 0.431 | 0.541 |
| One DAgger round | 0.440, 0.440, 0.438 | 0.439 | 0.440 | 0.537 |
| No DAgger | 0.437, 0.430, 0.445 | 0.438 | 0.440 | 0.551 |
| No DAgger, same number of points | 0.445, 0.438, 0.450 | 0.444 | 0.441 | 0.546 |
| No symmetry | 0.436, 0.439, 0.435 | 0.437 | 0.429 | 0.535 |
| No fixed start | 0.436, 0.436, 0.438 | 0.437 | 0.440 | 0.544 |
| 2x plates | 0.441, 0.438, 0.444 | 0.441 | 0.440 | 0.547 |
| **4x plates** (averaged version chosen) | 0.444, 0.442, 0.444 | 0.443 | **0.444** | 0.551 |
| Uncertainty rule (no learned correction) | no seeds | 0.384 | | 0.537 |

For comparison: fixed list 0.357, same start then random 0.321, random without reverses 0.309, random 0.308, oracle 0.631.

![Selector versions](results/plots/v2_selector_versions.png)

The intervals below are across plates. They do not cover luck in data collection, because each recipe collected its practice scans only once. About 25 comparisons were made, so one or two could clear zero by chance.

## 1. Reverses: they make almost no difference

- **Blocking them:** -0.0004 (-0.004 to 0.003) for the original and -0.002 (-0.006 to 0.002) for the clean recipe over 1-30. At 50: -0.0003 and +0.010, both with intervals that include zero.
- **Retraining without them:** -0.003 (-0.009 to 0.004) over 1-30, and +0.006 (-0.008 to 0.019) at 50.
- **Did reverses ever help?** Yes, slightly. When the selector picked one, it improved the map about half the time, which was as good as its own best other choice (difference -0.0005 for the original and +0.0001 for the clean recipe).
- **Was a reverse ever the best choice?** Sometimes: in 4-33% of cases, depending on the count. On average the best reverse was worse than the best other option at every count checked. The gap was largest early (-0.06 after 5 measurements) and small later (-0.004 to -0.008 from 30 on).

**Version 1's explanation was wrong.** It suggested that reverses cause a weak score at 50 measurements. Blocking them did not clearly fix that. The weakness itself did not come back either: on the 120 new plates the original selector scores 0.537 at 50, against 0.515 for the fixed list. With 36 plates it was probably chance.

## 2. Seeds: small differences

Seeds of one version differ by 0.001 to 0.016, as much as most versions differ from each other. Averaging three seeds into one selector gave no reliable gain. It does remove the risk of picking one lucky seed.

## 3. Removing one part at a time

| Removed | Change over 1-30 (95% interval) | At 50 | Verdict |
|---|---|---|---|
| Learned correction | -0.048 (-0.061 to -0.035) | +0.002 (-0.018 to 0.021) | **Matters most, early in the scan** |
| DAgger, same number of points | +0.012 (0.006 to 0.019) | +0.011 (-0.001 to 0.024) | Did not help; slightly worse with it |
| DAgger, fewer points | +0.005 (-0.002 to 0.012) | +0.017 (0.004 to 0.030) | Did not help |
| Symmetry | +0.004 (-0.002 to 0.011) | +0.001 (-0.013 to 0.014) | No clear effect |
| Fixed start | +0.004 (-0.004 to 0.012) | +0.009 (0.002 to 0.017) | Not needed |

Plus means better without that part. Without the learned correction the selector is exactly the uncertainty rule, so seeds make no difference there. "Same number of points" collects extra practice scans in place of the DAgger scans, so that only the kind of scan changes.

## 4. Second DAgger round and more plates

- **Second DAgger round:** version 1 already had one. Measured again: the first round changed the score by +0.002 (-0.004 to 0.008) and the second by -0.007 (-0.014 to -0.0001). **Neither helped.**
- **2x plates (320):** +0.009 (0.001 to 0.017) over the clean recipe.
- **4x plates (640):** another +0.002 (-0.003 to 0.008), not clear.
- **Do more plates still help?** Up to 2x, a little. After that, no clear gain. Runs with more plates also had 2 and 4 times as many sample points. No DAgger with only 160 plates did equally well (4x minus that: -0.001, -0.007 to 0.006), so the gain may not come from the plates themselves.

## 5. Why the targets are rarely met

Parts were replaced by ideal ones, one at a time. This cheats on purpose and is only a diagnosis. The targets were not changed. Measurements were in random order. The numbers are the share of 120 damaged validation plates meeting all targets:

| Reconstructor | Signals | 12 | 30 | 50 | All 280 |
|---|---|---|---|---|---|
| Normal | normal | 0% | 1% | 3% | 6% |
| Normal | perfect | 0% | 5% | 7% | 10% |
| True layouts added to its list | normal | 26% | 55% | 67% | 79% |
| No list, free fit starting at the truth | normal | 1% | 5% | 4% | 19% |
| Same free fit | no random noise | 24% | 28% | 30% | 53% |
| Same free fit | no plate differences | 1% | 4% | 5% | 27% |

![Why the targets are missed](results/plots/v2_why_targets_are_missed.png)

There are two separate limits, and either one alone is enough to miss the targets:

1. **The practice reconstructor (its fixed list).** With two or three defects it met the targets on **none of the 80 plates**, at any count, even with perfect signals. None of its layouts is close enough on every defect at once. For 36% of all defects, no single listed defect is within the targets. With one defect, 27 of 40 plates have a match in the list.
2. **Noise.** Without the list, normal signals still allow only 5% at 30 measurements. Removing random noise raises that to 28%; removing plate differences (sensor strength, defect strength) does nothing on its own at 30. With both removed the free fit is always right, but that is only a check of the method, because it starts at the truth.

**The number of measurements** helps far less within 50: the normal reconstructor goes from 1% at 30 to 3% at 50 and 6% with all 280. The free fit needs far more than 50 measurements before it improves (4% at 50, 19% at 280).

**Which targets fail?** At 30 measurements, the free fit with normal signals finds everything without false alarms on 75% of plates. It meets the location target on 28%, depth on 23% and diameter on 15%. So detecting defects is much easier than measuring them this exactly.

**How to read this:**
- The 55-79% with true layouts added is too flattering. For two or three defects, the true layout is almost the only close one in the list, so finding it is like an easy multiple-choice question. With one defect, where the list has many similar layouts, it is only 5% at 30.
- The free fit is not the best possible method. It uses no knowledge about which defects are likely, but it is told how many there are.
- These limits belong to the practice world. The real reconstruction AI has no fixed list, and real noise is different.

## The choice

`plates4x_avg` was chosen on validation results and written down in [choice_v2.md](results/choice_v2.md) before the new test. The best two families were tied: 4x plates 0.4434 and no DAgger with the same number of points 0.4444. The tie was settled by the averaged selector's score over 1-30 and at 50. That rule was made after seeing the validation results. The choice, code and settings were frozen and committed before the test ran.

Validation predicted a lead of 0.008 over the original. The test gave 0.0065.

## What did not help

Blocking reverses, retraining without them, DAgger (first or second round), the symmetry training, the fixed start, averaging seeds, and going from 2x to 4x plates. Only the learned correction itself gives a large gain. **The simplest version (no DAgger, 160 plates) would probably do as well as the final one**, but it was not in the final test.

## Computer use, version 2

| | Used | Limit |
|---|---|---|
| GPU time | 6.8 hours: comparisons 2.1, collecting 1.7, final test 1.1, training 1.0, reverses 0.5, targets 0.4 | none |
| Highest RAM | 2.0 GB | 2.5 GB |
| Highest GPU memory | 4.2 GB | 6.5 GB |

The final test paused once, when another program left only 2.3 GB of system RAM free. It continued 1 minute later from its saved parts, with the same frozen code, settings and models. Only oracle runs were left.

## Not done in version 2

- The different-physics, overconfident-map and missing-sensor tests were not repeated, so the final selector's results there are unknown.
- 4x plates with reverses blocked, and 4x plates without DAgger, were not trained or tested.
- No new architectures and no further tuning, as agreed.

---

# Part 2: version 1

*Written after the first final test and kept as it was, except for the notes in italics. Its test set was 36 damaged plates.*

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

**The selector helps early, not late.** At 50 measurements it is behind the fixed list and all the random methods. Its score also drops from 30 to 50. A likely reason is that it repeats itself: 30% of its choices are reverses of something already measured. This was not tested further. *Version 2 tested it: reverses are not the reason, and the weakness did not appear on 120 new plates.*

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

All other scans count as failures. Even the oracle rarely gets there, so this mostly shows the limit of the practice reconstructor. *Version 2 found that noise is a second limit.* The selector's 15% is 11 of 72 scans, too few for firm conclusions. The success rate at every count is in `results/final_test.json`.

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
- **Not run** *(done in version 2, except the miscalibrated training)*: removing one training method at a time, and training with miscalibrated uncertainty (the switch exists and is off).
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

*The first one was tested in version 2 and did not clearly help. The second was not done.*

- Discourage reverses late in a scan, and check whether that fixes the drop at 50 measurements.
- Make the "strange input" check more sensitive, since it missed the different-physics test.
