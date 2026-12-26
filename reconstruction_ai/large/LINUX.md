# Training on the Linux computer (RTX 5090, Python 3.12, no sudo)

All data lies in one folder, `data_folder` in [settings.json](settings.json): `/mnt/nvme/hunter`. How the program works is in [GUIDE.md](GUIDE.md).

## Files

| What | Where | In the dataset or on GitHub? |
|---|---|---|
| 2,114 plates and `index.csv` | `TRAXIS-dataset/train`, `validation`, `test` | in the dataset |
| **`healthy_response.npz`** (6.5 MB): healthy signals the plates were made with | `TRAXIS-extras/healthy_response.npz` (also found in `TRAXIS-dataset/shared/`) | **check**; if missing, copy it from the simulator's dataset package, folder `shared` |
| **Glue parts**, one file of 1.7 MB per plate, about 3.5 GB | `TRAXIS-extras/glue_parts/train`, `validation`, `test`, named `PLATE.parts.npz` | **no**; made with the glue tool (`dataset510/GLUE.md` on `research/glue-table`) |
| **40 plates with the special shapes** and their glue parts | for example `TRAXIS-extras/special_plates` and `TRAXIS-extras/special_glue_parts` | **no**; needed only for the final test |
| Program, glue tables, glue tool for the comparison | this branch and `research/glue-table` | on GitHub |

The first command below that needs a missing file names it. The dataset and the extras are only read. The program writes only to `TRAXIS-ai` in the same folder.

## Set up and check

```bash
git clone --branch research/two-ai-rehearsal https://github.com/HunterYau/TRAXIS.git && cd TRAXIS
python3.12 reconstruction_ai/large/setup_linux.py                    # once; may be repeated
PY=/mnt/nvme/hunter/TRAXIS-ai/env/bin/python
$PY -m reconstruction_ai.large ready                                 # GPU, files, labels, healthy data, glue
```

`ready` trains nothing. It must end with `READY`. It also says how many training plates lie near your real test holes.

## In this order

Each command starts with `$PY -m reconstruction_ai.large`. No folder is needed; the data folder is known. After Ctrl+C or `PAUSED`, start the same command again.

| | Command | GPU time on the RTX 3060 Ti | Guess for the RTX 5090 |
|---|---|---|---|
| 1 | `convert`, then `check`, then `split --preview`, then `split` | none, some minutes | the same |
| 2 | `speed` | 2 minutes | 2 minutes, **replaces the guesses below** |
| 3 | **ask**, then `trial`: 8 short trainings of 6,000 steps, then the settings are frozen | 7.5 h | 2 h |
| 4 | `more-plates` (prints the proposal), **ask**, then `more-plates --approved`: 25%, 50% and 100% of the training plates, 12,000 steps each | 5.5 h | 1.5 h |
| 5 | **ask**, then `train`: the long training, 45,000 steps | 7 h | 2 h |
| 6 | `adaptive prepare`, `labels`, `train`, `compare` | not measured with this batch | - |
| 7 | the 40 special plates (below), then **ask**, then `final-test` | works only once | - |

The 3060 Ti times come from a measured 0.541 s per step. The 5090 guess assumes 0.15 s per step; nothing was measured there. All commands together stop at 14 GPU hours (`limits.gpu_hours`).

**Size of the model and the batch**
- **Model: 1.8 million weights, as tested so far** (`width` 32, `embedding` 256). With about 1,440 plates for training the reconstruction AI, a larger one learns plates by heart more easily.
- **Batch: 96 examples and up to 2,400 recordings per step**, twice as many as before. It needs 5.8 GB of GPU memory, so the 5090 has much room.
- `speed` also tries a model with `width` 48 and one with 64. A larger one is worth a try only if the maps of the training plates are also poor. Change `model` before the trial, not after it.

**More plates:** the smaller sets are part of the larger ones. All three trainings have the same steps, settings and checking plates. If 100% is clearly better than 50%, still more plates would help.

**The special plates:** `split` first gives all plates their part. Later, add the 40 plates; they must be labelled `test`:

```bash
$PY -m reconstruction_ai.large convert --plates /mnt/nvme/hunter/TRAXIS-extras/special_plates --parts /mnt/nvme/hunter/TRAXIS-extras/special_glue_parts --tag special
$PY -m reconstruction_ai.large check
$PY -m reconstruction_ai.large split
```

`final-test` refuses to start while they are missing.

## If something goes wrong

| Message | What to do |
|---|---|
| `nvidia-smi does not work` or `driver ... is too old` | An administrator must install a driver of version 580 or newer. With 570 to 579 the setup takes an older PyTorch (2.11, CUDA 12.8), which was not tested with this program. |
| `plates have no glue parts` | Make the missing files with the glue tool. To train without glue: `convert --no-glue`, and `--set glue.on=false` with every command. |
| `glue parts belong to another plate file` | The plate was changed after its parts were made. Make the parts again. |
| `healthy_response.npz is missing` | See the table of files. |
| `made with another healthy file` | Name all healthy files: `convert --healthy FILE1 FILE2`. |

`compare-healthy` still shows times measured on the 3060 Ti with the smaller batch.
