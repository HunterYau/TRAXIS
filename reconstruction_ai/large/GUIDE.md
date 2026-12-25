# Guide: training both AIs on 1,000-2,000 physics-simulated plates

Every command can be stopped with Ctrl+C and started again; it continues where it stopped. All sizes and switches are in [settings.json](settings.json).

**Before you start**

- Work in this folder: `.worktrees/two-ai-rehearsal`. In PowerShell, set these once:

```powershell
$env:OMP_NUM_THREADS = 1; $env:PYTHONUNBUFFERED = 1
$py = "..\ai-reconstruction-v2\reconstruction_ai\.env-gpu\Scripts\python.exe"
$data = "E:\TRAXIS Project Outputs\two-ai-rehearsal\large\plates"
```

- Every command begins with `& $py -B -m reconstruction_ai.large`.
- A command that needs the GPU does not start while another heavy GPU job runs, and pauses with "PAUSED" when memory gets low. Start it again later.
- `limits.gpu_hours` in `settings.json` is the total for all commands together. It is 12 now, and about 0.5 hours are counted. The trial and both trainings need about 9 hours (see the times below).

## The commands in order

| | Command (after `& $py -B -m reconstruction_ai.large`) | What it does |
|---|---|---|
| 1 | `convert $data --plates FOLDER --tag first` | Adds the simulator's finished plate files. The simulator's folder is only read. |
| 2 | `check $data` | Checks every plate. Plates with problems are listed and never used. |
| 3 | `split $data --preview`, then `split $data` | Shows how the plates would be divided into the five parts, then does it. **Look at the preview first:** parts are given once. |
| 4 | `trial $data` | Once 100-200 plates are there: up to 8 short trainings, then the settings are frozen. |
| 5 | `convert`, `check`, `split` again | For all later plates, with a new `--tag`. Old plates keep their part. |
| 6 | `train $data` | The one long training of the reconstruction AI. |
| 7 | `adaptive $data prepare` | Tunes the simple uncertainty rule and chooses the fixed list. |
| 8 | `adaptive $data labels` | Tests on the adaptive training plates how much each next measurement would help. |
| 9 | `adaptive $data train`, then `adaptive $data compare` | Trains the adaptive AI and compares it with random, the fixed list and the rule on the checking plates. |
| 10 | `final-test $data` | Both AIs on the final test plates. **Works only once.** |

**Expected GPU time** on this computer, when nothing else uses the GPU:

| Step | Time |
|---|---|
| 2-3 check and split 2,000 plates | 2 minutes, no GPU |
| 4 trial | about 3.5 hours |
| 6 train | about 3.5 hours |
| 7-9 adaptive AI | about 2 hours (rough estimate) |
| 10 final test | a few minutes |

Every step uses up to 2.5 GB RAM and about 5 GB GPU memory.

Models and labels go to `$data-work`, small result files to `reconstruction_ai/large/results`.

## Good to know

**Convert**
- The simulator's plate files hold only the defect part of the signal. The healthy signals come from two healthy runs (P1 and P2 sending); the square plate gives the other six senders. The default folders are `E:\TRAXIS Project Outputs\dsm-thin-maps\thin_P1` and `thin_P2`. **Keep these two folders.** Use `--healthy` for others.
- Healthy signals get the same burst and the same band filter ("h5b") as the plate files. Older plates without this filter can't go into the same dataset.
- Plates may have 1 to 8 senders. Missing recordings are marked as missing, never filled up.

**Split**
- Plates that share **any** defect position (within 2 mm, also when turned or mirrored) always go to the same part, whatever their number of defects and sizes. Chains count: a plate with two defects joins the plates at both positions.
- **New shapes for the final test only** (`split.new_shapes`): the program picks `count` shapes (diameter + depth, now 3; 0 = off), or you name them in `shapes`. Every diameter and depth stays in the training with other partners. Plates with such a shape go to the final test, or are set aside when their neighbours at the same position are needed for training. The final test reports known and new shapes separately.
- **This costs many training plates.** With the planned 500 plates: 356 for the reconstruction training without new shapes, 197 with 3, 157 with 4. Cheaper: simulate 30-50 extra plates with shapes that are not among the 9, at their own positions, and name those shapes in `shapes`.
- If later plates join two old groups from different parts, the new plates are left out (`left_out`).
- 70% reconstruction training, 7% reconstruction checking, 13% adaptive training, 4% adaptive checking, 6% final test.
- Do not run `split` for the first time with only a handful of plates: parts are given once and stay.

**Trial**
- Trainings: nothing switched on; the same again with other random numbers (this shows what is chance); A; B; C; D; all that are kept together; the best one with E.
- **Temperature and trigger differences are on in every training**, so C tests only the other real-life effects. C stays on unless it clearly hurts (normal plates get clearly worse, or the average of the five checks falls by 2 points and by more than chance).
- A, B, D and E are kept if they improve the average of five checks by more than chance and don't clearly hurt normal plates (2 points of map score). The five checks: normal plates, small or shallow defects, real-life effects, one broken recording, one missing PZT.
- The adaptive and final test plates stay closed.
- Every training also reports how often a defect is drawn on 50 healthy scans. This does not decide what is kept.
- The result is `frozen_settings.json`. To repeat a trial, use another `--folder`.

**The groups**

| | What changes |
|---|---|
| **Always on** | Temperature (wave speeds up to 1.2% different), trigger up to 0.1 us for the whole scan, and a random shift of about 0.02 us for every single recording, separately in both scans. In all examples and checks. Sizes: `always_on` in `settings.json` |
| **A** Overfitting | Dropout in the arrival-time lookup, stronger weight decay |
| **B** Mixed arrivals | The lookup also reads S0 going there and A0 coming back, and the other way round |
| **C** Real life | Same in both scans: time stretch up to 3% with speeds that are up to 1% wrong, fading between half and double at 400 us, sensor strength up to 20%, sensor position (0.5 us), solder, cable and scope by frequency. Different between the scans: 0.5% sensor drift |
| **D** Robustness | 1-2 blocked sections of 10-40 us in 30% of the recordings, one PZT missing, one frequency missing and 1-2 broken recordings in 10% of the examples each |
| **E** During training | Starts mostly normal and reaches full difficulty at 40% of the training; shows defect types it misses up to 3 times as often |

At least a third of the examples never get anything from C or D. New noise is in every example.

All of this is applied to the recordings before lining up and subtracting. Hidden sections are removed from the new and the healthy recording.

**Healthy scans (false alarms)**
- 50 scans for checking and 50 for the final test, made from the existing healthy signals with their own random numbers. Reported three times: noise only; with temperature, trigger and timing; with all real-life effects.
- They are all the same simulated plate. They show false alarms from noise and measuring errors, not from differences between real plates.
- With 0 false alarms in 50 scans, the true rate can still be up to 6% (`at_most`).

**The healthy scan must come from the same plate with the same glued PZTs.** Without one, or with one from another plate, the maps are not usable today. The program gives **no warning** when the healthy scan is from another plate.

**Warnings about bad recordings**
- Flat, silent at the end, cut-off and far too noisy recordings are reported and skipped before the AI. They still count as a measurement.
- The check never looks at how much a recording differs from the healthy one, because that is the defect.
- Swapped wires, a loose contact or a wrong strength are not always found. Group D trains the AI for these.

**The adaptive AI** accepts only plates that the reconstruction AI never saw, by name and by defect places. If you train the reconstruction AI again, use a new `--folder` and repeat steps 7-9.

## If something goes wrong

| Message | What to do |
|---|---|
| `PAUSED: ...` | Wait until RAM or GPU is free, then start the same command again. |
| `GPU-time budget` | Raise `limits.gpu_hours` in `settings.json` if you agree with more time. |
| `no frozen settings` | Run the trial first. |
| `was made with other settings or plates` | A training was started before plates or settings changed. Use a new `--name`, or go back to the old state. |
| `was split with these shapes for the final test only` | `split.new_shapes` was changed after the split. Go back to the old value. If nothing was trained yet, you can delete `split.json` and split again. |
| `temperature and trigger must be on` | Set them in `always_on`, or repeat an old trial. |
| `check the dataset first` | Run `check` after every `convert`. |
