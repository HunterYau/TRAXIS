# Where to resume: improving the reconstruction AI

Paused on 2026-12-23 at 23:35 on the user's request. Nothing is running. GPU time used: 0.51 of 8 hours (`results/improve/gpu_ledger.jsonl`).
Only artificial plates are used. Do not use S1, S2 or S1S3, and do not retrain the adaptive AI.

## Done
- Speed variants of the training and validation plates (on E:).
- Why only about 65% of the training defects are found: `results/improve/why.json`, `probe.json`.
- Lining up the healthy recordings: `feed.py`, `results/improve/lineup.json`.
- Memory and time of all four designs: `results/improve/profile.json`.

## Small comparison (step 2), not finished
- `small_current`: saved at step 7,500 of 18,000. No result yet; do not report its partial scores as final.
- `small_fine`, `small_maps`, `small_accuracy`: not started.

The system stopped the first run because the computer was short of memory. Programs now return unused memory and pause earlier; how much this helps is not measured yet.

Run these from this worktree, one after the other. The first continues from its checkpoint.

    export NEED_MB=5500
    bash rehearsal/when_free.sh rehearsal.improve fit --name small_current --design current --steps 18000
    bash rehearsal/when_free.sh rehearsal.improve fit --name small_fine --design fine --steps 18000
    bash rehearsal/when_free.sh rehearsal.improve fit --name small_maps --design maps --steps 13500
    bash rehearsal/when_free.sh rehearsal.improve fit --name small_accuracy --design accuracy --steps 4600 --train validate_every=575
    bash rehearsal/when_free.sh rehearsal.improve check --names small_current small_fine small_maps small_accuracy

## After that
1. Speed changes of 0.1, 0.2, 0.5 and 1% on validation plates: `check --names m0` first, to see what lining up does without new training.
2. Fully train only the best design, with `--speeds`.
3. `freeze --names ...`, then `final` once on 60 new artificial plates, beside the current model.
4. Only if GPU time is left: train that version with 50 and 100 plates (needs a small code addition) and compare on validation plates.
5. Report ("Later work 2"), plots, README commands, changed-files table (add `reconstruction_ai/model.py`), commit, push, stop.
