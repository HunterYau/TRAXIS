# Guide: training both AIs on 1,000-2,000 physics-simulated plates

**The training runs on the Linux computer: commands, files and times are in [LINUX.md](LINUX.md).** This page explains how the program works, and how to use it on the Windows computer.

Every command can be stopped with Ctrl+C and started again; it continues where it stopped. All sizes and switches are in [settings.json](settings.json).

**Before you start**

- Work in this folder: `.worktrees/two-ai-rehearsal`. In PowerShell, set these once:

```powershell
$env:OMP_NUM_THREADS = 1; $env:PYTHONUNBUFFERED = 1
$py = "..\ai-reconstruction-v2\reconstruction_ai\.env-gpu\Scripts\python.exe"
$data = "E:\TRAXIS Project Outputs\two-ai-rehearsal\large\plates"
```

- Every command begins with `& $py -B -m reconstruction_ai.large`.
- The settings are for the RTX 5090. On this computer (8 GB GPU) add `--set training.batch=48 training.recordings_per_step=1200 training.plates_on_gpu=400` to every command, from the first one on.
- Datasets without glue parts need `--no-glue` with `convert` and `--set glue.on=false` with every command.
- A command that needs the GPU does not start while another heavy GPU job runs, and pauses with "PAUSED" when memory gets low. Start it again later.
- `limits.gpu_hours` in `settings.json` is the total for all commands together. It is 14 now, and about 0.9 hours are counted. Everything below together needs about 12 hours more.

## The commands in order

| | Command (after `& $py -B -m reconstruction_ai.large`) | What it does |
|---|---|---|
| 1 | `convert $data --plates FOLDER --tag first` | Adds the simulator's finished plate files with their split label. Stops if a plate has no label. The simulator's folder is only read. |
| 2 | `check $data` | Checks every plate. Plates with problems are listed and never used. |
| 3 | `split $data --preview`, then `split $data` | Shows how the plates are divided into the five parts by the simulator's labels, then does it. **Look at `uneven` in the preview first:** parts are given once. |
| 3b | `compare-healthy $data` | Healthy scan of another plate, none, or of the same plate. **Prints only a proposal with the GPU time.** After you agree: add `--approved` (at least 100 plates). |
| 3c | `compare-position $data` | PZT positions from the signals or not, with a fixed rule. **Prints only the plan.** After you agree: add `--approved`. It never changes the setting. |
| 4 | `trial $data` | Once 100-200 plates are there: up to 8 short trainings, then the settings are frozen. |
| 4b | `compare-c $data` | After the trial: its choice with and without group C, two seeds each, with a fixed rule (`group_c.py`). Then it freezes the choice. **Prints only the plan.** After you agree: add `--approved`. |
| 5 | `convert`, `check`, `split` again | For all later plates, with a new `--tag`. Old plates keep their part. |
| 6 | `train $data` | The one long training of the reconstruction AI. |
| 7 | `adaptive $data prepare` | Tunes the simple uncertainty rule and chooses the fixed list, both on 102 balanced adaptive **training** plates. |
| 7b | `adaptive $data speed` | Optional: times a small part of `labels`, one scan and one training step, on adaptive training plates only. |
| 8 | `adaptive $data labels` | Tests on the adaptive training plates how much each next measurement would help. |
| 9 | `adaptive $data train` (also with `--seed 1` and `--seed 2`), then `adaptive $data compare` | Trains the adaptive AI and compares it with random, the fixed list and the rule on the checking plates. |
| 10 | `final-test $data` | Both AIs on the final test plates. **Works only once.** |

**Expected GPU time** on this computer, when nothing else uses the GPU:

| Step | Time |
|---|---|
| 2-3 check and split 2,000 plates | 2 minutes, no GPU |
| 3b compare-healthy | about 1.4 hours |
| 4 trial | about 4.3 hours |
| 6 train | about 4 hours |
| 7-9 adaptive AI | about 2.5 hours (rough estimate) |
| 10 final test | a few minutes |

Every step uses up to 2.5 GB RAM and about 5 GB GPU memory.

Models and labels go to `$data-work`, small result files to `reconstruction_ai/large/results`.

## Good to know

**Convert**
- The simulator's plate files hold only the defect part of the signal. The healthy signals come from the simulator's `healthy_response.npz` (`--healthy FILE`). Every plate file names the healthy file it was made with, and the program compares them. Without glue, the folders of the two healthy runs (P1 and P2 sending) also work.
- A plate in the folder `train`, `validation` or `test` must have the same label.
- Healthy signals get the same burst and the same band filter ("h5b") as the plate files. Older plates without this filter can't go into the same dataset.
- Plates may have 1 to 8 senders. Missing recordings are marked as missing, never filled up.

**Split: the simulator decides**
- Every plate file says `train`, `validation` or `test`. The program follows it:

| Label | Part | Share inside the label |
|---|---|---|
| train | reconstruction training, adaptive training | 84% and 16% |
| validation | reconstruction checking, adaptive checking | 64% and 36% |
| test | final test | all |

- Train and validation are divided by hole position. A two-hole plate links its two positions, so linked plates stay together.
- **The program stops** if a label and its part disagree, a position is in two parts, a final-test shape is in another part, or a training hole is less than 7 mm (`split.apart_mm`, between hole centres) from a validation or test hole. Mirrored and turned copies count. This check runs at `split` and again whenever a command uses the plates.
- `uneven` in the output names everything that is not evenly divided.
- **If two-hole plates link nearly all plates into one group,** that group stays whole and another part gets too few plates. `uneven` then says how many plates would have to be left out to break it up. `split.most_left_out` (0 now) allows this, for example `--set split.most_left_out=0.1`.
- **Better split once, with all plates.** Plates that arrive later and link two old parts are left out (`left_out`).
- **Shapes only for the final test** (`split.new_shapes.shapes`): 25x1.0, 25x1.75, 35x1.0 and 35x1.75. The simulator must label these plates `test`. Other widths such as 22.5 and 37.5 mm are used as they are, without rounding.
- **The trial and `compare-healthy`** never train on validation plates. All reconstruction checking plates check, and training plates at least 7 mm away from all others fill them up to about 25%.
- Do not run `split` for the first time with only a handful of plates: parts are given once and stay.

**Holes of the real test plates** (`split.real_test_plates`)
- Training plates with a hole within 3 mm of (160, 180), (315, 325), (180, 172.5) or (307.5, 190) mm are left out of all training, for both AIs. Turned and mirrored copies count. `split` and `ready` report how many.
- Validation and test plates near these places stay, and are counted.

**Old datasets without labels**
- They keep the old method, and every output says `OLD METHOD`. It divides by position only, and nothing keeps a distance of 7 mm. Everything below is about them.
- Plates that share **any** defect position (within 2 mm, also when turned or mirrored) always go to the same part, whatever their number of defects and sizes. Chains count: a plate with two defects joins the plates at both positions.
- **New shapes for the final test only** (`split.new_shapes`): plates with a shape in `shapes` go to the final test only; one that shares a position with a training plate is set aside. Shapes can be added after the first split, as long as no plate in another part has them. For old artificial datasets use `--set split.new_shapes.shapes=[]`.
- If later plates join two old groups from different parts, the new plates are left out (`left_out`).
- 70% reconstruction training, 7% reconstruction checking, 13% adaptive training, 4% adaptive checking, 6% final test.

**Trial**
- Trainings: nothing switched on; the same again with other random numbers (this shows what is chance); A; B; C; D; all that are kept together; the best one with E.
- **Temperature and trigger differences are on in every training**, so C tests only the other real-life effects. C stays on unless it clearly hurts (normal plates get clearly worse, or the average of the five checks falls by 2 points and by more than chance).
- A, B, D and E are kept if they improve the average of five checks by more than chance and don't clearly hurt normal plates (2 points of map score). The five checks: normal plates, small or shallow defects, real-life effects, one broken recording, one missing PZT.
- The adaptive and final test plates stay closed.
- Every training also reports how often a defect is drawn on 50 healthy scans. This does not decide what is kept.
- The result is `frozen_settings.json`. To repeat a trial, use another `--folder`.

**Glue under the PZTs** (`glue`)
- All plates were simulated with 30 um. Each time a plate is shown in training, all 8 PZTs get new thicknesses between 10 and 60 um. The healthy scan gets 8 others, like a different plate. Method M2 of the glue tool, calculated on the GPU.
- Validation and test plates and the healthy scans for false alarms have thicknesses and position errors that `split` chose once (`glue_fixed.json`), each from its own seed.
- Because glue changes the strength too, the random strength differences are smaller with glue: between two plates +-15% instead of +-20%, per frequency 1.5% instead of 3%, and 2% instead of 5% in every example. The rest stands for PZT, solder and cable. With `glue.on=false` the old values return.

**PZTs beside their place** (`position_errors`)
- `exact` (normal) is the simulator session's method, calculated on the GPU. The tested plate and the plate of the healthy scan each get their own random errors of up to 0.1 mm in x and in y (`exact_mm`) for every PZT, the same for all recordings of a scan, together with their own glue. `ready` compares it with the simulator's tool.
- The hole signal gets the glue, but stays at the planned positions. The AI is never told the errors; it only knows the planned positions.
- **Two extra checks**, never used in training or in a decision: `no position errors`, and `larger position errors` with up to 0.2 mm per plate (`check_mm`). All other random numbers stay the same, so they show what the position errors cost. The report says that the change of the hole signal is left out in the second one, about 9% at 0.2 mm.
- `imitation` shifts finished recordings in time. It is only used for plates without glue parts and for the stress test (1.5 mm).
- `C.between_two_plates.position_mm` stays 0.2: it is the largest *difference* between two plates.

**The groups**

| | What changes |
|---|---|
| **Always on** | Temperature (wave speeds up to 1.2% different), trigger up to 0.1 us for the whole scan, and a random shift of about 0.02 us for every single recording, separately in both scans. In all examples and checks. Sizes: `always_on` in `settings.json` |
| **A** Overfitting | Dropout in the arrival-time lookup, stronger weight decay |
| **B** Mixed arrivals | The lookup also reads S0 going there and A0 coming back, and the other way round |
| **C** Real life | **All real plates share** (simulation against reality, the same in both scans): time stretch up to 3% with speeds that are up to 1% wrong, fading between half and double at 400 us, cable and scope. **Between two real plates:** PZT position +-0.2 mm in x and y, time stretch +-0.5%, strength +-15% (+-20% without glue), delay +-0.1 us, small frequency curves per PZT. Between two scans: 0.5% sensor drift. Without C everything is a quarter as large (`size_without_C`) |
| **D** Robustness | 1-2 blocked sections of 10-40 us in 30% of the recordings, one PZT missing, one frequency missing and 1-2 broken recordings in 10% of the examples each |
| **E** During training | Starts mostly normal and reaches full difficulty at 40% of the training; shows defect types it misses up to 3 times as often |

At least a third of the examples never get anything from C or D. New noise is in every example.

All of this is applied to the recordings before lining up and subtracting. Hidden sections are removed from the new and the healthy recording.

**Healthy scans (false alarms)**
- 50 scans for checking and 50 for the final test, made from the existing healthy signals with their own random numbers. Reported three times: noise only; with temperature, trigger and timing; with all real-life effects.
- They are all the same simulated plate. They show false alarms from noise and measuring errors, not from differences between real plates.
- With 0 false alarms in 50 scans, the true rate can still be up to 6% (`at_most`).

**Which healthy scan?** (`healthy_scan.mode`)

| Mode | Meaning |
|---|---|
| `other plate` (normal) | The healthy scan comes from another plate with its own PZTs. The program estimates strength, delay and frequency curves of every PZT, and one wave speed per plate, from the direct S0 and A0 arrivals of all paths together. 15% of the examples have no healthy scan. |
| `none` | A model of its own that never gets a healthy scan. |
| `same plate` | Best case for comparison only. Not possible in the experiment. |

- A model only works in the mode it was trained for. Models from before this change were trained for the same plate.
- **The ranges are estimates.** `C.all_real_plates`, `C.between_two_plates` and `C.stress_test` in `settings.json` hold them. The correction takes its expectations from `between_two_plates`. Change them before the first training; after that, a trained model belongs to its ranges.
- "Between two plates" means the difference between the two plates, not the error of each one. If each plate may be 0.1 mm off, write 0.2.
- **The stress test** (1.5 mm, 3%, two plates that share nothing) is an extra check in `compare-healthy` and `final-test`. No training and no decision uses it. The correction can't handle it, and the program warns.
- **PZT position is the weak point,** so place the PZTs as exactly as you can.
- **Correction of the positions** (`other_plate.position`): `off` or `signals` (now, since 2026-12-26). With `signals`, the x and y difference of every PZT is estimated from the direct waves together with the glue, and the calculated change of the whole healthy recording is taken out. It was off because it missed the limits in the test (`rehearsal/REPORT.md`, Later work 10). The missed limits stay recorded. `compare-position` compared both settings with four short trainings before the trial (`LINUX.md`): scores 0.5616 and 0.5454 with `off`, 0.5679 and 0.5659 with `signals`. The difference (+0.0134) is within chance (0.0162), so the fixed rule chose `signals` by default. **It was not proven better.** The user confirmed the choice. `signals` makes a training step about 20% slower.
- **Positions measured by hand:** a file per plate, `{"P1": [40.1, 39.9], "P2": [250.0, 40.2]}`, in mm from the lower left corner; PZTs may be missing. `sensors.read_places` reads it, and `maps_of`, `Prepare` and the adaptive AI's `Bench` take `places=[new plate, healthy plate]`. `other_plate.measured_error_mm` says how exact the ruler is (0.05 mm). Measured positions are always used, also with `off`. They help when they are right to about 0.02 mm; with 0.05 mm they hardly do. There is no command for real recordings yet, so this is only for programs.
- With fewer than 10 recordings the correction is unreliable.
- When a defect sits on a straight line between two PZTs, no moment before its echo exists there. The estimate therefore uses all paths and gives less weight to those that don't fit.

**Warning: too much is left after subtracting**
- The limit is measured on the training plates: 99% of their scans stay below it. It is saved with the model and appears as `warned` in the tables and as a warning in the adaptive AI.
- It finds mixed-up recordings and the stress test (90-100%). It often **misses** PZTs that are numbered wrongly by one (15-45%) and differences that are twice as large as expected (5-10%). No warning does not mean that the healthy scan fits.

**The report per hole** (`holes` in the result files) shows holes found, false holes per scan, and the errors of position, width and depth. It has four lines: all holes, 20x0.75, all 0.75 mm deep holes, and all deeper ones, each also without position errors and with larger ones. Errors count only holes that were found. False alarms on healthy scans have their own table.

**Warnings about bad recordings**
- Flat, silent at the end, cut-off and far too noisy recordings are reported and skipped before the AI. They still count as a measurement.
- The check never looks at how much a recording differs from the healthy one, because that is the defect.
- Swapped wires, a loose contact or a wrong strength are not always found. Group D trains the AI for these.

**Benchmarks of the adaptive AI** (`benchmarks.py`, rules fixed on 2026-12-27, before any adaptive training or result)
- `adaptive compare` and `final-test` compare random, fixed list, uncertainty rule and adaptive AI on the same plates and use exactly the same rules.
- **Main number:** average map score over the first 30 recordings, adaptive AI minus fixed list, plate by plate, with a 95% interval.
- **Goal 1, holes found:** all holes found and no false hole. **Goal 2, good map:** goal 1, and every hole within 5 mm in position, 5 mm in width and 0.2 mm in depth.
- A plate reaches a goal at the first recording from which it holds for 3 recordings in a row. A method's number is the recording at which 80% of the plates have reached goal 1, or 50% goal 2; otherwise "more than 30".
- **Verdict against the fixed list, with all senders:** clear success (interval above 0 and at least 20% fewer recordings for goal 1), small gain (interval above 0, but less than 20% fewer), or no proven benefit.
- **Two fixed lists** (decided on 2026-12-28, before the final test; reason: `rehearsal/REPORT.md`, Later work 20): the old list of the first round is the **main opponent** ("fixed list", `adaptive.main_opponent`), because it is the stronger one. The verdict uses only this one. The new list is the second opponent ("second fixed list") and gets its own line, without influence on the verdict. `adaptive.version` says which adaptive AI is compared: `seed 0`, or `combined` (the average of the predictions of all three seeds).
- A scan ends after 30 recordings, so 28 is the last recording at which "3 in a row" can be seen. If the fixed list needs "more than 30", the verdict counts it as 29, the least it can be. If the adaptive AI needs "more than 30", it can't be a clear success.
- The original strict targets (3 mm, 10%, 0.2 mm, Dice 0.80) are reported too, and everything also for one hole, two holes, 20x0.75 and 0.75 mm deep.
- **Graphs** (`graphs.py`): made automatically in `RESULTS/<part>_graphs`, as PNG and PDF, with one CSV. Again from the saved scans: `python -B -m reconstruction_ai.large.graphs RESULTS/<part>_scans.json FOLDER`.

**Choosing the fixed list and the uncertainty rule** (changed on 2026-12-27, before any adaptive result)
- Both are chosen on 102 adaptive training plates: 68 with one hole and 34 with two, every hole size equally often in each group, places all over the plate. Before, 40 and 20 of the 52 checking plates chose them. That made a weak opponent and mixed choosing with checking.
- `prepare`, `speed` and `labels` never open the checking plates. `train` still uses them to decide when to stop and how strong the correction is, so the result of `compare` on them is not the final verdict.
- `compare` also reports an interval for every method, and the adaptive AI minus the uncertainty rule: what the training adds. Neither changes the verdict.

**Conditions of the adaptive AI** (changed on 2026-12-28, after seeing the first results; reason: `rehearsal/REPORT.md`, Later work 16)
- `prepare`, choosing the best version in `train`, and the main result of `compare` and `final-test` use **full real-life effects** (`adaptive.conditions`). "Normal" has most of them at a quarter of their size; `compare` shows it too.
- Practice scans in `labels` get full effects with a chance of 60%, and 15% of the label files have no healthy scan, as for the reconstruction AI. A plate gets new random differences every time (24 versions for 8 passes x 3 behaviours).
- `compare` uses 5 random draws per plate, the same for all methods, averaged inside each plate first. Glue and position errors of a checking or test plate were fixed once and don't change between draws.
- `train --seed 1` and `--seed 2` only show how much is luck. Seed 0 is always the main result.
- The first round (normal conditions) is in `$data-work/adaptive` and directly in `RESULTS`; the second in `adaptive_real_life` in both places. No program part has default conditions any more.

**Up to 70 recordings** (`longer.py`): extra graphs, not part of the benchmarks or the verdict. The adaptive AI practised with up to 30 only.

**Simulated copies of real plates:** `real-plates $data --plates FOLDER --parts FOLDER` (`real_plates.py`). They get a dataset folder of their own (`$data-real`) that can never be split, so they can't reach any training or choice.

**The adaptive AI** accepts only plates that the reconstruction AI never saw, by name and by defect places. If you train the reconstruction AI again, use a new `--folder` and repeat steps 7-9.

## If something goes wrong

| Message | What to do |
|---|---|
| `PAUSED: ...` | Wait until RAM or GPU is free, then start the same command again. |
| `GPU-time budget` | Raise `limits.gpu_hours` in `settings.json` if you agree with more time. |
| `no frozen settings` | Run the trial first. |
| `was made with other settings or plates` | A training was started before plates or settings changed. Use a new `--name`, or go back to the old state. |
| `was split with these shapes for the final test only` | `split.new_shapes` was changed after the split. Shapes can be added in `shapes`, but not removed. If nothing was trained yet, you can delete `split.json` and split again. |
| `temperature and trigger must be on` | Set them in `always_on`, or repeat an old trial. |
| `plates with these shapes are already in a part` | A shape in `new_shapes.shapes` is already used for training. Choose other shapes. |
| `have no valid split label` | The simulator's plate files are older than the labels. Ask for files with labels. Nothing was converted. |
| `holds plates without split labels` | The dataset is old. Convert into a new folder. |
| `WRONG SPLIT, stopped` | The message names the plates. Don't change the split by hand; the plan or the label is wrong. |
| `check the dataset first` | Run `check` after every `convert`. |
