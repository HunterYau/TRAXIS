# TRAXIS adaptive measurement AI, version 2

Picks the next measurement (sender, receiver, frequency) so that defects are reconstructed well with few measurements.

**Everything trained and tested here uses a simple practice world with made-up signals. It is not TRAXIS data, not a wave simulation, and says nothing yet about real plates.** Results are in [REPORT.md](REPORT.md).

## What is in this folder

| File | What it does |
|---|---|
| `configs/default.json` | Plate, sensors, frequencies, defects, targets, score weights, practice world, computer limits |
| `setup.py` | The 280 options, reverses, missing sensors, rotations and flips |
| `world.py` | Practice plates and signals; the reconstructor that weighs 4 million fixed layouts |
| `score.py` | Strict map score (reports) and smooth map score (training) |
| `options.py` | Offline: tests all 280 next measurements; includes the slow reference |
| `engine.py` | Runs scans. `SelectorView` is all a selector can see; `Scans` keeps the hidden recordings |
| `rule.py`, `methods.py` | Uncertainty rule, random, fixed list, oracle |
| `selector.py` | The learned selector |
| `train.py` | Collect sample points, train, average |
| `compare.py` | Fair comparison, statistics, freezing, final test |
| `followup.sh`, `followup.py` | Version 2: trains and compares all selector versions; reverse check and summary |
| `targets.py` | Version 2: why the targets are rarely met |
| `adapter.py` | Connects the real reconstruction models; refuses plates they already used |
| `guard.py` | RAM, GPU memory, GPU time and "someone else is using the GPU" checks |
| `results/` | Small machine-readable results. `runs/` (large files, models) is not committed |

## Set up

Run from the root of this worktree with the existing GPU Python. Nothing needs installing.

```powershell
Set-Location C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.worktrees\adaptive-measurement-v1
$py = "..\ai-reconstruction-v2\reconstruction_ai\.env-gpu\Scripts\python.exe"
& $py -B -c "import reconstruction_ai; print(reconstruction_ai.__file__)"   # must show adaptive-measurement-v1
```

Run one command at a time. If a command prints `STOPPED`, what was finished is saved; run it again later to continue. `results/gpu_ledger.jsonl` records the GPU time of every command, and `limits.gpu_seconds` can limit the total (version 1: 2 hours; version 2: no limit).

## Repeat version 2

It needs version 1's three selectors (`d2_s0`, `d2_s1`, `d2_s2`), their average and `results/design.json`. In Git Bash:

```bash
PY=../ai-reconstruction-v2/reconstruction_ai/.env-gpu/Scripts/python.exe
bash adaptive_ai/followup.sh train                       # about 2 h 45 min; skips finished steps
bash adaptive_ai/followup.sh compare                     # about 2 hours; validation plates only
$PY -B -m adaptive_ai.followup reverses
$PY -B -m adaptive_ai.targets
$PY -B -m adaptive_ai.followup summary
$PY -B -m adaptive_ai.compare freeze2 --model plates4x_avg   # once
$PY -B -m adaptive_ai.compare final2                         # once; about 1 hour
$PY -B -m adaptive_ai.report plots_v2
```

The final selector is `runs/models/plates4x_avg.pt` (fingerprint in `results/freeze_v2.json`). It exists only on this computer.

## Repeat version 1

Use commit `9a70677` for this. The code and settings changed afterwards, so version 1's `freeze.json` no longer matches the current files and `compare final` will refuse to run.

```powershell
& $py -B -m unittest discover -s adaptive_ai/tests -t .          # CPU only
& $py -B -m adaptive_ai.profile_gpu                               # speed and memory
& $py -B -m adaptive_ai.sanity                                    # practice world, calibration plates only
& $py -B -m adaptive_ai.calibrate
& $py -B -m adaptive_ai.oracle_check                              # is there anything to gain by choosing?
& $py -B -m adaptive_ai.design                                    # fixed list and shared start
& $py -B -m adaptive_ai.tune_rule '{\"start\":2}'                 # one or more settings to try
& $py -B -m adaptive_ai.train collect --round 0
& $py -B -m adaptive_ai.train fit --rounds 0 --seed 0 --name first
& $py -B -m adaptive_ai.train collect --round 1 --model first     # DAgger
& $py -B -m adaptive_ai.train fit --rounds 0 1 --seed 0 --name dagger   # also --seed 1 --name dagger_s1 and --seed 2 --name dagger_s2
& $py -B -m adaptive_ai.train average --of dagger dagger_s1 dagger_s2 --name dagger_avg
& $py -B -m adaptive_ai.train collect --round 2 --model dagger_avg
& $py -B -m adaptive_ai.train fit --rounds 0 1 2 --seed 0 --name d2_s0   # also seeds 1 and 2
& $py -B -m adaptive_ai.train average --of d2_s0 d2_s1 d2_s2 --name d2_avg
& $py -B -m adaptive_ai.compare validation --name selectors --models first dagger dagger_avg d2_s0 d2_avg --repeats 6 --draws 2 --no-oracle
& $py -B -m adaptive_ai.compare validation --name missing_two_sensors --models d2_s0 --repeats 4 --draws 1 --no-oracle --missing-sensors 2 5
& $py -B -m adaptive_ai.compare freeze --model d2_s0              # once
& $py -B -m adaptive_ai.compare final                             # once
& $py -B -m adaptive_ai.report plots
& $py -B -m adaptive_ai.report examples
```

Version 1's selector is `runs/models/d2_s0.pt`. It exists only on this computer, because models are not committed. Its fingerprint is in `results/freeze.json`. Repeating the commands gives a similar selector, not an identical one: the first training round was collected before the rule was tuned (see REPORT.md).

A frozen test cannot be frozen again. For a new version, choose a new `splits.seed` so the test plates are new, and move the old results away.

## Use a trained selector

```python
from adaptive_ai.setup import load_config, build_options
from adaptive_ai.rule import Geometry
from adaptive_ai.train import DESIGN
from adaptive_ai.methods import load_design
from adaptive_ai.selector import load

cfg = load_config(); opt = build_options(cfg); geo = Geometry(cfg, opt, "cuda")
selector, about = load("adaptive_ai/runs/models/plates4x_avg.pt", geo, load_design(opt, DESIGN, 2))
option = selector(view)[0]                 # view: a SelectorView, from Scans.view() or RealReconstructor.view()
print(opt.name(option))                    # for example P4>P5@200
```

## Switches

`TRAIN` in `train.py`: `use_rotations`, `use_missing_sensors`, `behaviours`, `miscalibrated_uncertainty` (off). Noise and signal strength vary per plate (`world.noise_range`, `world.strength_range`; set both ends to 1 to switch off). `Selector(..., fallback=False)` switches off the fallback to the rule.

Combining the defect signals of two plates is not built. It would belong in `world.make_plate`: add the baseline-subtracted signals of two plates of the same split, join their defect lists, refuse touching defects, and give the result the IDs of both parents so all versions stay in one split.

## Tests

`tests/` covers signals and layouts, fast against slow option testing, score rules, leaks, the rule, the selector, losses, and the adapter with small untrained models. `reconstruction_ai.audit check` reports this folder as an unexpected addition; that is known and the audit was not changed.
