# Training on the Linux computer (RTX 5090, Python 3.12, no sudo)

All data lies in one folder, `data_folder` in [settings.json](settings.json): `/mnt/nvme/hunter`. How the program works is in [GUIDE.md](GUIDE.md).

## Files

| What | Where | In the dataset or on GitHub? |
|---|---|---|
| 2,114 plates and `index.csv` | `TRAXIS-dataset/train`, `validation`, `test` | in the dataset |
| **`healthy_response.npz`** (6.5 MB): healthy signals the plates were made with | `TRAXIS-extras/shared/healthy_response.npz` (also found in `TRAXIS-extras/`, `TRAXIS-dataset/` and `TRAXIS-dataset/shared/`) | no; already on the computer |
| **Glue parts**, one file of 1.7 MB per plate, about 3.5 GB | `TRAXIS-extras/glue_parts/train`, `validation`, `test`, named `PLATE.parts.npz` | no; already made for all 2,114 plates |
| **39 plates with unseen hole sizes**, only for the final test | `TRAXIS-extras/final_test_unseen_sizes` (`unseen_sizes` in `settings.json`) | no; already on the computer |
| Their glue parts | **you name the folder** in the commands | no; already made |
| Program, glue tables, glue tool for the comparison | this branch and `research/glue-table` | on GitHub |

The first command below that needs a missing file names it. The dataset and the extras are only read. The program writes only to `TRAXIS-ai` in the same folder.

## Set up and check

The program gets its own folder, `~/TRAXIS-ai-code`. **`~/TRAXIS` is something else: don't touch it.**

```bash
git clone --branch research/two-ai-rehearsal https://github.com/HunterYau/TRAXIS.git ~/TRAXIS-ai-code && cd ~/TRAXIS-ai-code
python3.12 reconstruction_ai/large/setup_linux.py                    # once; may be repeated
PY=/mnt/nvme/hunter/TRAXIS-ai/env/bin/python
UNSEEN_PARTS=FOLDER                                                  # the folder with the glue parts of the 39 plates
$PY -m reconstruction_ai.large ready --unseen-parts $UNSEEN_PARTS    # GPU, files, labels, healthy data, glue
```

`ready` trains nothing. It must end with `READY`. It also says how many training plates lie near your real test holes.

## In this order

Each command starts with `$PY -m reconstruction_ai.large`. No folder is needed; the data folder is known. After Ctrl+C or `PAUSED`, start the same command again.

| | Command | GPU time on the RTX 3060 Ti | Guess for the RTX 5090 |
|---|---|---|---|
| 1 | `convert`, then `check`, then `split --preview`, then `split` | none, some minutes | the same |
| 2 | `speed` | 2 minutes | 2 minutes, **replaces the guesses below** |
| 3 | `compare-position` (prints the plan), **ask**, then `compare-position --approved`: 4 short trainings of 6,000 steps. **The user confirms the result** (below) | 4.9 h | 1.8 h |
| 4 | **ask**, then `trial`: 8 short trainings of 6,000 steps, then the settings are frozen | 9.1 h | 3.4 h |
| 4b | `compare-c` (prints the plan), **ask**, then `compare-c --approved`: the trial's choice with and without group C, two seeds each, then the choice is frozen | - | 0.8 h or less |
| 5 | `more-plates` (prints the proposal), **ask**, then `more-plates --approved`: 25%, 50% and 100% of the training plates, 12,000 steps each | 6.2 h | 1.9 h |
| 6 | **ask**, then `train`: the long training, 45,000 steps | 7.8 h | 2.5 h |
| 7 | `adaptive prepare`, `labels`, `train`, `compare`; all of it with the checks around it: `python -B -u -m reconstruction_ai.large.adaptive_night` in tmux | not measured with this batch | at most 5.5 h (`adaptive_night.py` chooses the number of passes); it took 1.0 h. Second round with full real-life effects: `adaptive_again.py`, at most 2.5 h |
| 8 | the 39 plates with unseen sizes (below), then **ask**, then `final-test` | works only once | - |

The 3060 Ti times come from a measured 0.589 s per step (with exact PZT position errors). The 5090 guess assumes 0.165 s per step; nothing was measured there. The times now also count the judging on all checking plates (at most 385 in steps 3 and 4), which was too short before.

**Do they fit in the limit?** All commands together stop at 14 GPU hours (`limits.gpu_hours`). On the RTX 5090, steps 3 to 6 need about 9.6 hours, or 10.8 with positions from the signals (steps 4 to 6 then take about 15% longer). That leaves at least 3.2 hours for steps 7 and 8, which was not measured. `compare-position` works this out again with the times that `speed` measured, and does not start if the plan is too long. On the RTX 3060 Ti the plan does not fit.

**`compare-position`: PZT positions from the signals, yes or no?**
- Four trainings: `other_plate.position` `off` and `signals`, each with the same two seeds. Everything else is identical, with the trial's own training and checking plates and real-life effects. The final test stays closed.
- **Rule, fixed before any result:** if the average score with real-life effects differs by more than the two seeds do (the larger of the two seed differences), the better one wins. If not, `signals`.
- **It says `ASK`** if `signals` is worse with both seeds and, on average, finds at least 3 of 100 holes fewer or draws at least 5 more false holes per 100 healthy scans.
- It reports 20x0.75, all 0.75 mm deep holes, deeper holes, two-hole plates and healthy scans separately, in `position_comparison.json`.
- **It never changes the setting.** After the user has confirmed the choice, set `other_plate.position` in `settings.json`, then start the trial. The trial freezes it.

**Size of the model and the batch**
- **Model: 1.8 million weights, as tested so far** (`width` 32, `embedding` 256). With about 1,440 plates for training the reconstruction AI, a larger one learns plates by heart more easily.
- **Batch: 96 examples and up to 2,400 recordings per step**, twice as many as before. It needs 5.8 GB of GPU memory, so the 5090 has much room.
- `speed` also tries a model with `width` 48 and one with 64. A larger one is worth a try only if the maps of the training plates are also poor. Change `model` before the trial, not after it.

**More plates:** the smaller sets are part of the larger ones. All three trainings have the same steps, settings and checking plates. If 100% is clearly better than 50%, still more plates would help.

**The plates with unseen sizes** (39; one was refused): `split` first gives all other plates their part. Later, add these; they must be labelled `test`:

```bash
$PY -m reconstruction_ai.large convert --unseen-sizes --parts $UNSEEN_PARTS
$PY -m reconstruction_ai.large check
$PY -m reconstruction_ai.large split
```

`final-test` starts only if all 39 are in it. Otherwise it names the missing ones and opens nothing.

## If something goes wrong

| Message | What to do |
|---|---|
| `nvidia-smi does not work` or `driver ... is too old` | An administrator must install a driver of version 580 or newer. With 570 to 579 the setup takes an older PyTorch (2.11, CUDA 12.8), which was not tested with this program. |
| `plates have no glue parts` | Make the missing files with the glue tool. To train without glue: `convert --no-glue`, and `--set glue.on=false` with every command. |
| `glue parts belong to another plate file` | The plate was changed after its parts were made. Make the parts again. |
| `healthy_response.npz is missing` | See the table of files. |
| `made with another healthy file` | Name all healthy files: `convert --healthy FILE1 FILE2`. |

`compare-healthy` still shows times measured on the 3060 Ti with the smaller batch.
