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
- `limits.gpu_hours` in `settings.json` is the total for all commands together. It is 8 now, and about 1 hour is used. **The real run needs about 9 hours, so decide on a higher limit first** (see the times below).

## The commands in order

| | Command (after `& $py -B -m reconstruction_ai.large`) | What it does |
|---|---|---|
| 1 | `convert $data --plates FOLDER --tag first` | Adds the simulator's finished plate files. The simulator's folder is only read. |
| 2 | `check $data` | Checks every plate. Plates with problems are listed and never used. |
| 3 | `split $data` | Divides the plates into the five parts. |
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
- Two plates whose defects are at the same places (within 2 mm, also when turned or mirrored) always go to the same part, even with other sizes.
- 70% reconstruction training, 7% reconstruction checking, 13% adaptive training, 4% adaptive checking, 6% final test.
- Do not run `split` for the first time with only a handful of plates: parts are given once and stay.

**Trial**
- Trainings: nothing switched on; the same again with other random numbers (this shows what is chance); A; B; C; D; all that helped together; the best one with E.
- A group is kept if it improves the average of five checks by more than chance and doesn't clearly hurt normal plates (2 points of map score). The five checks: normal plates, small or shallow defects, real-life effects, one broken recording, one missing PZT.
- The adaptive and final test plates stay closed.
- The result is `frozen_settings.json`. To repeat a trial, use another `--folder`.

**The groups**

| | What changes |
|---|---|
| **A** Overfitting | Dropout in the arrival-time lookup, stronger weight decay |
| **B** Mixed arrivals | The lookup also reads S0 going there and A0 coming back, and the other way round |
| **C** Real life | Same in both scans: time stretch up to 3% with speeds that are up to 1% wrong, fading between half and double at 400 us, sensor strength up to 20%, sensor position (0.5 us), solder, cable and scope by frequency. Different between the scans: temperature, trigger up to 0.1 us, 0.5% sensor drift |
| **D** Robustness | 1-2 blocked sections of 10-40 us in 30% of the recordings, one PZT missing, one frequency missing and 1-2 broken recordings in 10% of the examples each |
| **E** During training | Starts mostly normal and reaches full difficulty at 40% of the training; shows defect types it misses up to 3 times as often |

At least a third of the examples never get anything from C or D. New noise is in every example.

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
| `check the dataset first` | Run `check` after every `convert`. |
