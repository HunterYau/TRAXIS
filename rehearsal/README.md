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
| `plots.py` | all plots of Tests 1 to 4 |
| `improve.py` | later work 2: the four designs, training, checks, freeze and final test |
| `feed.py` | lines up the healthy recording and calculates arrival times |
| `imperfect.py` | the four imperfections, each with its own switch |
| `improve_plots.py` | which defects are still missed, and the plots of later work 2 |
| `physics.py` | later work 3: the new version on the 5 physics-simulated plates |
| `MOVE_TO_MAIN.md` | what must move into the main training program before the real dataset |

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

## Improving the reconstruction AI (later work 2)

This has its own limit of 8 GPU hours. The order matters.

```bash
export NEED_MB=4000
I="bash rehearsal/when_free.sh rehearsal.improve"

$I plates; $I why; $I probe; $I lineup; $I profile
$I fit --name small_current  --design current  --steps 14000 --speeds --train validate_every=2800
$I fit --name small_arrivals --design arrivals --steps 8000 --speeds --train validate_every=1600
$I fit --name small_maps     --design maps     --steps 11000 --speeds --train validate_every=2200
$I fit --name small_accuracy --design accuracy --steps 3900 --speeds --train validate_every=780
$I check   --names m0 small_current small_arrivals small_maps small_accuracy
$I timing  --names small_current small_arrivals small_maps small_accuracy
$I compare --names small_current small_arrivals small_maps small_accuracy

# imperfections: 3,000 extra steps without (more_none), with one kind, and with all four
more() { n=$1; shift; $I fit --name $n --design arrivals --steps 3000 --speeds --init small_arrivals --train validate_every=3000 lr=3e-4 "$@"; }
more more_none; for k in positions speeds glue scope; do more more_$k --imperfect $k; done; more more_all --imperfect positions speeds glue scope
$I imperfect --names more_none more_positions more_speeds more_glue more_scope more_all
$I helps     --names more_none more_positions more_speeds more_glue more_scope more_all

$I fit --name best_arrivals --design arrivals --steps 45000 --speeds --imperfect speeds --train validate_every=4500     # 2.5 hours
$I check --names best_arrivals; $I imperfect --names best_arrivals; $I timing --names best_arrivals
$I final --dry best_arrivals                       # tries the final test's code on 4 validation plates
$I freeze --names best_arrivals
$I final                                           # once
bash rehearsal/when_free.sh rehearsal.improve_plots missed && bash rehearsal/when_free.sh rehearsal.improve_plots plots
```

The saved settings of every run are in `results/improve/train_*.json`.

## The new version on physics-simulated plates (later work 3)

```bash
for s in plan show echoes lone matched practice summary tables plots; do bash rehearsal/when_free.sh rehearsal.physics $s; done     # about 35 minutes
```

`matched` is the echo-time test that counts. `echoes` and `lone` are the two earlier methods that were too rough. Per-plate results are in `results/physics/*.csv`, and those of the 60-plate final test are in `results/improve/final_per_plate.csv`.

## The main program for the large dataset (later work 4)

The program and its guide are in `reconstruction_ai/large`. These are the checks on artificial plates:

```bash
export NEED_MB=4000; W="bash rehearsal/when_free.sh"; L="E:/TRAXIS Project Outputs/two-ai-rehearsal/large"; D="$L/test-datasets"
$W unittest reconstruction_ai.large.tests.test_large
$W rehearsal.large_checks same_maps; $W rehearsal.large_checks lineup          # against the rehearsal code; lining up

# test datasets: 300 and 2,000 made-up plates, your 5 plates, the simulator's pilot plates (its files are only read)
$W rehearsal.made_up "$D/made-up-300" --plates 300 --seed 2; $W rehearsal.made_up "$D/made-up-2000" --plates 2000 --seed 1
$W reconstruction_ai.large convert "$D/five-plates" --manifest "E:/TRAXIS Project Outputs/two-ai-rehearsal/physics-simulated/five-plates-v2/manifest.json"
$W reconstruction_ai.large convert "$D/pilot" --plates ../dataset-scattering-tables/outputs/dsm/dataset/pilot --tag pilot

for s in examples bad gaps link speed "speed 2000"; do $W rehearsal.large_options $s; done
$W rehearsal.large_checks kept                                               # Later work 5
for s in "left pilot" "left unseen" "left artificial" "needed ai" "needed ideal" "needed now" warning maps; do $W rehearsal.other_plate $s; done             # Later work 6 and 7: healthy scan of another plate
$W reconstruction_ai.large compare-healthy "$D/made-up-2000"                   # only prints the proposal
$W reconstruction_ai.large convert "$D/first500-sample" --plates "E:/TRAXIS Project Outputs/dataset-scattering-tables/first500/sample" --tag sample          # only read; the plates called unseen. Refused since Later work 8: these files have no split label
$W rehearsal.made_up "$D/made-up-nine-shapes" --plates 300 --seed 3 --nine-shapes
$W rehearsal.planned_split PLAN.json "where the plan is from"                   # old method, without labels
$W rehearsal.label_split PLAN.json "where the plan is from"                     # Later work 8: the simulator's own split
$W rehearsal.large_chain stable 240                                            # a short training per option
bash rehearsal/large_chain.sh                                                  # the whole chain, about 12 minutes
$W reconstruction_ai.large train "$D/made-up-2000" --on ABCDE --name long_all --folder "$L/stability" --results reconstruction_ai/large/results/stability --set training.steps=3000 training.check_every=500
```

## File names of Test 4

In the version used for the final tests, `final` and `stress` in `test4.py` used the variable `name` twice, so they saved under `adaptive AI` instead of `test4` and `stress`. The files were renamed by hand. This is fixed now: the inner variable is called `method`. Because the code changed after the freeze, `test4.py` refuses to repeat the final tests, which is intended.
