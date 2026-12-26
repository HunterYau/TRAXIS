# The 510 dataset plates on another computer

Windows 10 or 11 (64 bit), CPU only. Everything is read from and written to two places: this repository folder and **one data folder**. Claude Code is not needed.

**Before you start**
- Install [Git](https://git-scm.com/download/win) and [Python 3.12, 64 bit](https://www.python.org/downloads/release/python-31210/) (keep "py launcher" ticked).
- Copy the data package (`dataset-510-package`, 33 GB) from the external drive to a fast internal disk with **110 GB** free (SSD, NTFS). It also runs from the external drive if that has the space, but slower.
- RAM: at least **5.2 GB must be free**. A computer with 8 GB is usually too small; 16 GB is enough for 8 workers if other programs are closed (8.1 GB free), 16 workers need 12.5 GB free (24 GB or more).
- Clone into a short path such as `C:\TRAXIS`. Spaces are fine.

## Commands, in this order (PowerShell)
Replace the data folder by yours. Use quotes if it contains spaces, and no `\` at the end.

```powershell
git clone --branch research/dataset-scattering-tables --single-branch https://github.com/HunterYau/TRAXIS.git C:\TRAXIS
cd C:\TRAXIS
py -3.12 plates510.py setup --data "D:\my data\dataset-510-package"
py -3.12 plates510.py check
py -3.12 plates510.py test
py -3.12 plates510.py run
```

| Command | What it does | Time |
|---|---|---|
| `setup` | own Python environment with the exact package versions; stores the data folder; needs internet | 1-3 min |
| `check` | disk, RAM, cores, safe number of workers, SHA256 of all files | 1-5 min |
| `test` | makes 3 sample plates again; every signal within 1e-5 of the stored ones | 3-10 min |
| `run` | the 510 plates; refuses to start until the three above have passed | see below |

**Expected time of `run`** (estimate, not measured on your computer): 4 cores 10-14 h, 8 cores 8-10 h, 16 cores 5-8 h. Memory speed is the limit: on the first computer
(i7-12700F) 12 workers were only 2 % faster than 8. If `test` needs much more than 170 s for its one wall (last lines of its output), expect proportionally longer.

The number of workers is chosen at every start: one per core, as many as fit into the free RAM. `run --workers 4` uses fewer. `--data "<folder>"` works with every command if the folder or drive letter changes; repeat `check` and `test` then.

## While it runs
Open a second PowerShell in the same folder:

```powershell
py -3.12 plates510.py status      # plates finished, refused, last messages
py -3.12 plates510.py stop        # ends after the running jobs (or press Ctrl+C in the first window)
```

**Resume** after a stop, crash, restart or power cut with the same command. Finished plates, walls and fits are kept:

```powershell
py -3.12 plates510.py run
```

- Leave the window open. The run blocks automatic sleep, but not closing the lid, shutting down or a Windows update: pause updates first.
- It keeps 3 GB of RAM free: new jobs wait, and the newest job is ended and repeated later if memory gets short.
- It stops by itself at the 52nd refused plate (more than 10 %; 5 % until amendment 1), and at once if a plate does not converge or any check, file or job fails. The reason is in the last line and in `run\run.log`.
- Do not change files of the repository (no `git pull`) during the run: it then refuses to continue, so that the plates are not a mix of two versions.

## When it is finished
`status` shows `510 of 510 plates`. Then:

```powershell
py -3.12 plates510.py verify      # checksums of all plates, walls and fits
```

**Bring back from the data folder:**

| Folder | Content | Size |
|---|---|---|
| `plates` | accepted plates | about 1.9 GB |
| `refused` | refused plates with labels and the failed check | small |
| `run` | log, records with checksums, inputs | small |
| `walls`, `fits` | needed only to remake plates (other depths and diameters) without days of work | about 63 GB |

`maps`, `tables`, `shared` and `reference` are copies; the originals stay on the first computer.

## If something fails
- `wrong checksum` or `missing` in `check`: copy that file from the external drive again.
- `RAM` in `check`: close other programs and repeat `check`.
- `test FAILED`: do not use the computer for the dataset; send the output and the folder `test`.
- `Filename too long` while cloning: use a shorter folder.

Passing these checks shows that the plates are made as on the first computer. It does not prove the accuracy at untested defect positions.
