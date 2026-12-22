# Fixes report, Part 1

Date: 2026-12-21. Branch: `research/ai-reconstruction-v2`, starting from `b4965ab`.
Commits: `5645f17` (Commit B, fixes 4-7), `d736fdc` (Commit C, fixes 8-9), `aee4dab` (first version of this report), `9ad5d0b` (accuracy-model outline option), and a final commit with the GPU setup.

## 1. Summary

Fixes 4-9 are in place and tested. The original behavior is still the default: with default settings, six test configurations gave exactly the same weights and losses as `b4965ab`. Your four main configs now turn the new behavior on, except the accuracy model's outline option, which stays off.

**Most important thing to know:** these results show that the code does what it should. They do not show that the AI can find real defects. No simulated plate or real scan was used, only tiny made-up fixtures with random signals.

The GPU is also ready. The full learning test should take **about 1 hour** on your RTX 3060 Ti, inside the 2-hour limit (section 9).

Two findings affect Part 2:

1. **The new outline loss starts slower.** On the random fixture it found no defects after 60 updates, when the old loss had already found most of them. By 900 updates it found all of them. Do not judge it on a very short run.
2. **The accuracy model still draws outlines about 8% too wide when size is uncertain, with your main configs.** An option now fixes this. It is off until the learning test compares both settings (see section 7).

## 2. The fixes

Terms used here:

- **Loss**: the number training tries to make small.
- **Head**: one output of the network, such as the center map or the outline map.
- **Dice**: overlap between predicted and true outline, from 0 (none) to 1 (perfect).
- **Conditional physical depth**: how deep the hole is if there is a hole. Multiplying it by the probability of a hole makes uncertain defects look too shallow.

### Fix 4: center head (`5645f17`)

- **Wrong:** the target was a single pixel, and that pixel got the same total weight as the entire background. When the location was uncertain, the best answer was a large blob of high scores.
- **Changed:** the target is now a smooth bump, 4 mm wide (sigma) and never narrower than one pixel. The loss is a focal loss, which mostly ignores easy background. Missing labels are still ignored. New models start with low center scores.
- **Files:** `objectives.py`, `targets.py`, `model.py`, `pipeline.py`, `train.py`, configs.

Size of the area scoring above 0.5 for the best possible map (calculated, not a trained network):

| Location uncertainty | Before | After | Highest score after |
|---|---|---|---|
| 2 mm | 17.2 mm | 6.6 mm | 0.71 |
| 4 mm | 32.2 mm | none | 0.35 |
| 8 mm | 57.2 mm | none | 0.18 |

**Side effect:** uncertain centers now score below 0.5. Choose the center threshold on validation plates. Defect counting uses connected areas of the outline map, so it does not depend on this threshold. The optional zoom-in step (ROI) uses 0.3 but also has a fallback based on the outline.

The separate `surrogate_center` head, used only for magnet-style pretraining, keeps its old loss.

### Fix 5: baseline outline (`5645f17`)

- **Wrong:** defect and background got equal total weight, although a defect covers well under 1% of the plate. Drawing too large was cheap.
- **Changed:** `footprint_loss: "unbalanced"` counts every pixel equally and adds a Dice term so small defects still matter. The material-loss map had the same 50/50 problem and also widened outlines, so this option fixes it too. A depth term that uses only defect pixels keeps depth training strong.
- **Accuracy model option (added later, at your request):** the same setting, `footprint_loss: "unbalanced"`, now also works for the accuracy model. It changes only the material-loss map term, in its main and global copies. It is **off** in all three accuracy configs, and a test checks that.
- **Files:** `model.py`, `accuracy_loss.py`, `objectives.py`, `train.py`, `configs/future-target.json`.

Best outline when the true diameter is uncertain (24 to 36 mm, middle 30 mm):

| Loss | Outline |
|---|---|
| Baseline, old | 36.1 mm |
| Baseline, new | 30.2 mm |
| Accuracy model, option off (your configs) | 32.4 mm |
| Accuracy model, option on | 30.2 mm |

A full 500 mm plate map gave the same numbers as the smaller window.

Learning speed, tiny baseline memorizing two random fixture plates (3 defects, two random seeds):

| Updates | Old loss: missed | Old: false alarms | Old: Dice | New loss: missed | New: false alarms | New: Dice |
|---|---|---|---|---|---|---|
| 60 | 0 and 2 | 0 and 1 | 0.11-0.42 | 3 and 3 | 0 and 0 | 0 |
| 300 | 0 and 0 | 0 and 0 | 0.42-1.0 | 0 and 1 | 0 and 0 | 0.67-1.0 |
| 900 | 0 and 0 | 0 and 1 | 0.31-1.0 | 0 and 0 | 0 and 0 | 0.76-1.0 |

This is a small check with two seeds, so treat it as a hint. Fixture defects cover 1.6% of the map per defect. A real 30 mm defect covers about 0.3%, so the slow start could last longer.

### Fix 6: separation head (`5645f17`)

- **Wrong:** this head separates touching defects, but your defects never touch, and converted data has no labels for it. An untrained map could still influence results.
- **Changed:** `separation_training: false` in your configs. The head stays, so old checkpoints load. Evaluation ignores its map unless it was really trained, and records the reason. Checkpoints made before this change keep their original processing.
- Connected components (each connected area is one defect) stays the default. A prediction covering at least 10% of two or more true defects is now reported as merged.
- **Files:** `accuracy_loss.py`, `evaluate.py`, `metrics.py`, configs.

### Fix 7: metrics (`5645f17`)

- **Wrong:** summaries used only average error over the whole plate. Predicting nothing for a 30 mm wide, 1.5 mm deep hole scores 0.0043 mm, which looks excellent.
- **Changed:** each evaluation now reports, per defect:
  - depth error from conditional physical depth
  - signed bias (predicted minus true, so negative means too shallow)
  - whether it is more than 0.1 mm too shallow
  - worst underestimate, as both the defect average and the worst pixel
  - diameter and location error
- Misses, false alarms and merges are always listed separately. Errors exist only for defects that were found, so "not measurable" is left empty and never shown as zero.
- New files `defect-summary.json`, `.csv` and `.png` show results by measurement count. Repeats are averaged within a plate first, then across plates. Healthy plates are left out of Dice, because an empty map there scores a perfect 1.
- **Files:** `metrics.py`, `defect_summary.py`, `evaluate.py`, `aggregate.py`.

### Fix 8: planned limits (`d736fdc`)

- **Wrong:** reaching the time or memory limit stopped the run without writing `last.pt`, so work since the last periodic or best checkpoint was lost.
- **Changed:** training saves the last completed update, including random-number, sampler, optimizer and schedule state, and gives the reason in `summary.json`. If the limit hits during the validation check, the update is saved and the check is redone after resume.
- After a real out-of-memory error nothing is saved, as you asked. If no update finished, the original error is shown.
- **Files:** `runtime.py`, `train.py`, `pipeline.py`.
- **Result:** in five interruption cases (mid-update, during validation, on the last update, self-supervised pretraining, and the accuracy model with loader threads), the resumed run matched an uninterrupted run exactly. When I removed the random-state restore on purpose, three tests failed, so the tests do check it.

### Fix 9: memorization mode (`d736fdc`)

- **Changed:** `mode: "memorization"` takes exactly two plates that are already training plates. Every update uses both plates and every valid record. The new `memorize-check` command scores them, and all results are labeled as a diagnostic.
- **Protection:** the train/test split rules are unchanged. Validation and test plates are refused. Normal evaluation, transfer, resume and ranking all refuse these checkpoints.
- **Files:** `memorize.py`, `train.py`, `evaluate.py`, `__main__.py`.
- **Result:** tests confirm the exact plates and records used. One record was marked invalid on purpose and was correctly skipped.

## 3. Tests

| | Count |
|---|---|
| Total | 149 (110 earlier, 39 new) |
| Passed on the CPU | 144 |
| Skipped on the CPU | 5, because they need the GPU |
| Those 5 on the GPU | all passed |
| Failed | 0 |

- The first full run had one failure, and it was my mistake: a new check stopped a minimal old-format checkpoint from loading. I fixed it and reran every test file.
- Two new tests also failed at first because of a wrong fixture size in the tests.
- Two old checkpoints evaluated with the new code gave the same values for every earlier metric.
- The protected-file check passed: nothing outside `reconstruction_ai/` changed.

## 4. What ran

Everything in this table ran on the CPU during the evening of 2026-12-21. There were no heavy jobs, so the 3-minute idle check was not needed. GPU work is listed in section 9. Before the largest batch, 6.9 GB of RAM was free, CPU was at 22% and GPU at 11%.

| Work | Time |
|---|---|
| Full tests, two parts at once | about 30 s |
| Before/after loss numbers | 16 s |
| Full-plate outline comparison | about 95 s |
| Learning-speed comparison | about 60 s per run, four at once |

No simulation or cloud job was run. The simulation worktree was not accessed.

## 5. What this does not prove

- That either model can learn from real or simulated waves, or how accurate it would be.
- That the new losses give better results after full training. The center and outline tables show the best possible answer for each loss, not a trained network.
- Exact resume on the GPU for long runs. It was exact in short tests of 4 updates.
- Speed or memory use with full-length (65,537-sample) signals. GPU costs were measured with 1,750 samples.

Also note: a run started with older code cannot be resumed exactly with this code, because the existing rule requires identical source files. Old checkpoints still work for evaluation and transfer.

## 6. Where I disagree or am unsure

- **Accuracy model outlines.** The balanced material-loss term alone explains the extra 2.4 mm. I expect the option to help, but only the learning test can show whether it also slows learning.
- **4 mm center width** is your starting value. It has not been tuned.
- **Merge limit of 10%** is my choice. It is recorded with every result.

## 7. Left for Part 2

Part 2 starts only when you say the simulator is finished.

1. Step 1: choose two simulated plates, copy and verify them, and report their details.
2. Fix 1: reduce the sampling rate to about 4-5 MHz and retune the network's time and frequency settings.
3. Fix 2: frozen training-set scales per channel and frequency.
4. Fix 3: calibration tool for real signals.
5. Signal check with before/after numbers.
6. Step 3: memorization test on the two plates, with your pass/fail targets.

### Rules for the learning test

- **Do not judge the new outline loss on a short run.** The short check asks only one thing: is the loss falling? Missed defects in a short run are expected and are not a failure.
- **Find and locate defects from the predicted footprints, not from a center-score cutoff.** `memorize-check` already works this way.
- **Report center scores separately.** `memorize-check` now lists the highest center score inside each true defect and the highest score far from any defect, without a cutoff. Choose the final cutoff later, on validation plates.

### How many updates the full test needs

I measured this on the random fixture, where each defect covers 0.39% of the map. A real 30 mm defect covers about 0.3%. "Passed" means every defect found, no false alarms and Dice of at least 0.80.

| Tiny model, new outline loss | Learning rate | Not passed at | Passed by |
|---|---|---|---|
| Accuracy model | 0.001 | 110 | 200 |
| Accuracy model | 0.0002 (your config) | 100 | 200 |
| Baseline | 0.001 (your config) | 600 | 800 |

A second baseline seed had not passed at 379 updates. It was stopped because free RAM fell below 3 GB, so its answer is unknown.

**Planning estimate: about 1,000 updates for the accuracy model and 3,000 for the baseline.** That is 4 to 5 times what the tiny models needed, to allow for real waves and a finer map. The margin is my judgment, not a measurement. If the loss is still falling at the end, continue from the saved checkpoint before deciding that a model failed.

### Prepared on/off comparison for the outline option

Nothing has been run yet, because it needs the two real plates. These commands make two configs that differ only in this option, with physics maps and ROI off, and then compare the results:

```powershell
python -B -m reconstruction_ai outline-pair --config reconstruction_ai/configs/learning-test-gpu-accuracy.json --samples PLATE_A PLATE_B --updates 1000 --output reconstruction_ai/runs/outline-pair
# Train each config, then run memorize-check on each last.pt. Then:
python -B -m reconstruction_ai outline-compare --off reconstruction_ai/runs/check-off/memorization-results.json --on reconstruction_ai/runs/check-on/memorization-results.json --output reconstruction_ai/runs/outline-comparison
```

The table shows diameter error, Dice, misses and too-shallow defects, plus false alarms, merges, location and center scores. It refuses to compare runs with different plates, settings, seeds or numbers of updates.

## 8. Next steps

1. Tell me when the simulator is finished, so Part 2 can start.
2. Run the learning test under the rules above, with the outline option on and off.
3. If the option gives better outlines without more misses, turn it on in the accuracy configs.
4. Choose the center threshold on validation plates once a model is trained.
5. Tune the 4 mm center width only if center errors turn out to matter.

## 9. GPU setup and cost

**Card:** RTX 3060 Ti, 8 GB. GPU work ran from 9:07 to 9:16 PM on 2026-12-21. I waited from about 8:50 to 9:06 PM because a simulator job was using the GPU. A watchdog checked every few seconds and could stop only my own process.

### Installation

- PyTorch 2.15.0 for CUDA 13.2 is in its own folder, `reconstruction_ai/.env-gpu` (3 GB, not committed). The download's checksum matched the official one.
- The CPU version in `.env` still works. The simulator's environment, shared packages and drivers were not changed.
- The disk is nearly full: about 11 GB is left. Three learning runs could write about 1.5 GB of checkpoints.

### Save and resume on the GPU

- Both models were stopped mid-run by the time limit, saved and resumed. The final weights matched an uninterrupted run exactly (difference 0).
- A model saved on the GPU also loads and scores on the CPU.
- "Strict" repeatability cannot be used for either model on the GPU, because one or more operations have no strictly repeatable version. Training now refuses it with a clear message. The configs use `determinism: "warn"`.

### Cost of one forward and backward pass

Random signals, 1,750 samples, normal precision (float32), 256-pixel labels. This measures cost only, not accuracy.

| Records | Baseline: time | Baseline: VRAM | Accuracy: time | Accuracy: VRAM |
|---|---|---|---|---|
| 10 | 0.02 s | 0.05 GB | 0.14 s | 0.6 GB |
| 50 | 0.02 s | 0.05 GB | 0.27 s | 0.8 GB |
| 100 | 0.05 s | 0.07 GB | 0.47 s | 1.0 GB |
| 280 | 0.10 s | 0.14 GB | 1.24 s | 2.0 GB |

- Peak RAM was about 1.8 GB for the baseline and 2.0 GB for the accuracy model. Your 15% limit is about 2.4 GB.
- At least 5 GB of VRAM stayed free in this table, so nothing had to be stopped for memory.
- The accuracy model was measured with physics maps and ROI off, as in the learning test.

Speed settings for the accuracy model at 280 records:

| Setting | Time | VRAM | Peak RAM |
|---|---|---|---|
| Groups of 4 records (main configs) | 1.24 s | 2.0 GB | 2.0 GB |
| **Groups of 28 records (chosen)** | **0.42 s** | **2.0 GB** | **2.0 GB** |
| Groups of 28, mixed precision | 0.35 s | 1.5 GB | 2.2 GB |
| Groups of 28, ROI on | 0.72 s | 3.4 GB | 2.0 GB |

Do not use mixed precision for now. In a training test it went just over the 15% RAM limit, and it saves little time.

### Time for the full learning test

I ran the two new configs for 4 updates on two random plates with 280 records each. This was only to confirm that they fit.

| Run | Time per update | Updates | Estimated time | Peak RAM |
|---|---|---|---|---|
| Baseline | 0.29 s | 3,000 | 15 min | 1.9 GB |
| Accuracy, outline option off | 1.24 s | 1,000 | 21 min | 2.2 GB |
| Accuracy, outline option on | 1.24 s (assumed the same) | 1,000 | 21 min | 2.2 GB |
| **Total** | | | **about 57 min, plus a few minutes for checks** | |

- The configs are `configs/learning-test-gpu-baseline.json` and `configs/learning-test-gpu-accuracy.json`. Replace `PLATE_A` and `PLATE_B` with the real plate names. They refuse to run until you do.
- Each run stops and saves itself after 40 minutes, so three runs cannot pass 2 hours.
- There is room to roughly double the updates if the loss is still falling.
- **What could change this:** the number of updates is the weakest part of the estimate. Fix 1 may also change the network's frequency settings or the signal length, so measure again after it. Other programs on the GPU would slow it down.

Raw numbers: `evidence/gpu-costs-2026-12-21.json`. Tool: `gpu_costs.py`.
