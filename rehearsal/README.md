# Two-AI rehearsal

Tests whether the reconstruction AI and the adaptive AI can learn and work together, before the full dataset exists. Results are in [REPORT.md](REPORT.md).

- **Physics-simulated plates:** the 5 existing TRAXIS simulations.
- **Artificial plates:** made by the simple signal maker in `signals.py`. NOT REALISTIC.
- **Experimental plates:** real metal, later. None are used here.

## Before you run anything

- Run from the worktree root, in Git Bash. `when_free.sh` uses the GPU Python of the `ai-reconstruction-v2` worktree and does not change it.
- `bash rehearsal/when_free.sh MODULE ...` waits until 4.5 GB of RAM is free and no other heavy GPU job runs. If a simulation needs the memory later, the step saves, exits, waits and continues.
- Data and models go to `E:\TRAXIS Project Outputs\two-ai-rehearsal`. Small result files go to `rehearsal/results`.
- Every step skips parts that are already finished, so running a command again continues it.
- The final tests refuse to run twice. To repeat everything from the start, change `OUT` and `RESULTS` in `common.py` to empty folders.

## Repeat everything

`W` stands for `bash rehearsal/when_free.sh`.

```bash
W="bash rehearsal/when_free.sh"

# Step 0: dataset of the 5 physics-simulated plates, and all tests
$W plate_recordings.save copy && $W plate_recordings.save build    # reads finished simulations, writes only to E:\...\two-ai-rehearsal
for t in scales signals connect pick; do $W unittest rehearsal.tests.test_$t; done
$W rehearsal.resolution                            # what a 128 x 128 map can reach at best

# Artificial plates
$W rehearsal.signals                               # adjusts the signal maker to one-defect and two-defects
$W rehearsal.plates                                # makes all artificial plates
$W rehearsal.recon profile

# Test 1
$W rehearsal.test1 run --name t1

# Test 2
for s in 0 1 2; do $W rehearsal.recon train --name m$s --seed $s; done     # about 1 hour each
$W rehearsal.test2 plan
$W rehearsal.test2 check --split validation
$W rehearsal.test2 final                           # once

# Test 3
$W rehearsal.pick rule
$W rehearsal.pick lists
$W rehearsal.pick time
$W rehearsal.pick labels
$W rehearsal.pick fit --name s0 --seed 0
$W rehearsal.pick compare --split pick_validation --name val --selector s0

# Test 4: settle everything first, then open the sealed plates
$W rehearsal.test4 choose
$W rehearsal.test4 adapt
$W rehearsal.test4 plan --selector s0
$W rehearsal.test4 freeze
$W rehearsal.test4 pick                            # Test 3's one planned run, and the cheating oracle
$W rehearsal.test4 final                           # S1, S2, S1S3, once
$W rehearsal.test4 stress

$W rehearsal.plots
```

## Files

| File | What it does |
|---|---|
| `common.py` | paths, limits, GPU-time ledger, the lock on S1, S2 and S1S3 |
| `signals.py` | the artificial signal maker and its assumptions |
| `plates.py` | artificial plates, noise, sensor differences, signal scales |
| `recon.py` | trains the reconstruction model, using its own model, loss and prediction code |
| `connect.py` | connects both AIs (`Linked` extends `RealReconstructor`) |
| `pick.py` | rule tuning, labels, training and comparison of the adaptive AI on real maps |
| `test1.py`, `test2.py`, `test4.py` | the tests. `test4.py` also holds the freeze, Test 3's final run and the stress tests |
| `plots.py` | all plots |

## Swapping in the real dataset

1. Convert the finished simulations with the plate saver: add them to `plate_recordings/config.json`, with training, validation and test splits. Keep plates that share a layout in the same split.
2. Fit new signal scales on the new training plates: `Dataset(manifest).fit_scales("per_frequency")`. Don't reuse the artificial ones.
3. Replace the class `Plates` in `plates.py` with one that reads the new dataset. The rest of the code needs these four things from it: `ids`, `defects` (x, y, diameter, depth in mm), `fixed(i, draw)` (all recordings of a plate and their healthy recordings, in volts) and `record(...)` (random training examples).
4. If a plate doesn't have all 280 recordings, pass `available` so the missing ones can't be chosen, as `physics_scans` in `test4.py` does. Never fill them with zeros and treat them as measured.
5. Make a new starting map (`start_map`), sensitivity table, tuned rule and labels. The code refuses old labels when the models, signals or rule changed.
6. Write new plans and a new freeze before any final test.

`plate_recordings.check numbers` expects a dataset with P1 and P2 plates and a healthy plate, so it can't check the five-plate dataset used here. The checksums and the list of plates were checked directly.

## Wave speeds and the new dataset version

CPU only, one after the other:

```
python -B -m plate_recordings.speeds table      # speeds, compared with traxis/dispersion.py
python -B -m plate_recordings.speeds arrivals   # compared with the healthy recordings
python -B -m plate_recordings.speeds mode       # S0 or A0 for the physics maps
python -B -m plate_recordings.save build        # new dataset version; choose a new `bundle` name in config.json first
python -B -m plate_recordings.speeds verify     # signals unchanged, physics maps load
```

A new thickness or material goes into `wave_speeds` in `plate_recordings/config.json`. To train with physics maps, use the model settings in `reconstruction_ai/configs/traxis-physics-maps.json`.

## File names of Test 4

In the version used for the final tests, `final` and `stress` in `test4.py` used the variable `name` twice, so they saved under `adaptive AI` instead of `test4` and `stress`. The files were renamed by hand. This is fixed now: the inner variable is called `method`. Because the code changed after the freeze, `test4.py` refuses to repeat the final tests, which is intended.
