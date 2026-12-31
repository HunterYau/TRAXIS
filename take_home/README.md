# TRAXIS at home

Everything here runs without Wemby. All commands are typed in **PowerShell**, inside the folder `TRAXIS-takehome\program`.

| Folder | What it is |
|---|---|
| `ai` | The frozen reconstruction AI, the frozen adaptive AI, their settings, the simulated healthy signals, my pattern and both fixed lists. **Never change these files.** `ai\originals` holds the untouched files with the checksums of the final test |
| `program` | The program. `reconstruction_ai\large\glue_tables` holds the glue and position tables |
| `example_scans` | Simulated scans in the CSV format, to practise |
| `selftest` | Inputs and the maps that came out on Wemby |
| `finetune` | Practice plates and a plan for later fine-tuning with P02 and P06 |
| `code` | All code with its whole history, as git bundles |
| `results` | Reports, tables, graphs, pictures, the final test and the RL side test |

## 1. Set up Windows (once)

1. Copy the whole folder to your PC, for example `E:\TRAXIS Project Outputs\TRAXIS-takehome`.
2. Install Python 3.12 from python.org if `py -3.12 --version` does not answer.
3. Type (about 3 GB are downloaded):

```powershell
cd "E:\TRAXIS Project Outputs\TRAXIS-takehome\program"
py -3.12 -m venv ..\env
..\env\Scripts\python.exe -m pip install --upgrade pip
..\env\Scripts\python.exe -m pip install -r requirements-windows-gpu.txt
```

Without a graphics card use `requirements-windows-cpu.txt` in the last line. Both files name the exact version of every package. The versions of PyTorch, NumPy and SciPy are the same as on Wemby.

4. Is the graphics card found? It must say `True`:

```powershell
..\env\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

**No graphics card is found:** install the newest NVIDIA driver and restart. This PyTorch needs a driver for CUDA 13. If it still says `False`, everything except training works on the processor with `--device cpu`.

## 2. Self-test (always first)

```powershell
..\env\Scripts\python.exe -B -m take_home selftest
..\env\Scripts\python.exe -B -m take_home selftest --device cpu --quick
```

The second line repeats it without the graphics card. It checks the files, calculates 30 maps from the same inputs as on Wemby, and compares them. At the end it must say `SELF-TEST PASSED`. Small differences in the last digits are normal: on Wemby the processor gave the same holes within 0.4 mm. If not, don't trust any result of this computer.

## 3. Practise with the simulated examples

```powershell
..\env\Scripts\python.exe -B -m take_home next ..\example_scans\P02_12_recordings
..\env\Scripts\python.exe -B -m take_home replay ..\example_scans\P05_all_recordings
```

The maps are saved in the folder `result` inside the scan folder.

**A game for visitors:** you against the adaptive AI, on a simulated plate with hidden holes. Click a sender, then a receiver. After 10 recordings both maps and the true holes are shown.

```powershell
..\env\Scripts\python.exe -B -m take_home game
..\env\Scripts\python.exe -B -m take_home game --recordings 15 --plate P05 --device cpu
```

It needs the window package tcl/tk, which the Python installer from python.org puts in by default. The clicks and the rules were tested on Wemby, but Wemby has no screen, so **the window itself was not tested**. Try it before the presentation. One game proves nothing: with luck a visitor can beat the AI.

## 4. A real scan

Make one folder per scan:

```
my_scan
  scan.json              a few facts (optional)
  healthy                recordings of the healthy plate
     P1_P2_100.csv
     P1_P2_150.csv  ...
  new                    recordings of the plate with the unknown holes
     P1_P5_200.csv  ...
```

1. Measure the **healthy plate** first: best all 280 recordings (56 ways x 5 frequencies). The AI can only choose recordings that the healthy scan has.
2. Look for mistakes: `... -m take_home check my_scan`
3. Leave `new` empty and type `... -m take_home watch my_scan`. The program names the first recording. Measure it, save the CSV file in `new`, and the program draws the map and names the next one. `next` instead of `watch` does this once.
4. **Trust the map only from 25 good recordings on.** Before, the picture says "not enough recordings".

For a plate that is measured completely, `replay` lets a method choose step by step. `--method` can be `adaptive`, `pattern`, `"old list"`, `"new list"` or `random`.

### The CSV format

**The file name says what was measured:** `P1_P4_200.csv` = sender P1, receiver P4, 200 kHz.

```
time_us,volt
0.0,0.000012
0.2,0.000019
...
```

- First line: the names of the columns. Time: `time_us`, `time_ms`, `time_s` or `time_ns`. Volts: `volt` or `millivolt`. Lines that begin with `#` are skipped, so lines the oscilloscope writes on top must be deleted or get a `#`.
- **Time 0 is the start of the burst** at the sender. The recording starts at 0 or earlier and goes on until **at least 400 us**.
- At least 2.5 million points per second. 5 million or more are better.
- Several receivers at once: `P1_200.csv` = sender P1, 200 kHz, with the columns `time_us,P2,P3,P4` (volts) or `time_us,P2_mv,P3_mv` (millivolts).
- `;` between the columns and a comma in the numbers also work.
- Frequencies: 100, 150, 200, 250 and 300 kHz. The burst has **5 periods with a Hann window**, as in the simulation.
- Average many shots (for example 64 or more) if the oscilloscope can.
- PZT places in mm, seen from the PZT side, from the lower left corner: P1 (40, 40), P2 (250, 40), P3 (460, 40), P4 (460, 250), P5 (460, 460), P6 (250, 460), P7 (40, 460), P8 (40, 250).

### scan.json (everything is optional)

| Entry | Meaning |
|---|---|
| `"scan": "P02, first try"` | Title of the picture |
| `"what": "real scan"` | Small text at the bottom of the picture |
| `"burst_starts_at_us": 12.5` | If the burst does not start at time 0 of the file |
| `"turned_round_new": ["P5"]`, `"turned_round_healthy": [...]` | PZTs with plus and minus swapped. `["all"]`: every recording is upside down |
| `"thickness_new_mm": 3.17`, `"thickness_healthy_mm": 3.18`, `"thickness_error_mm": 0.01` | Measured thickness of both plates. This helps the correction |
| `"new_volts_times": 2.0` | If the new scan was made with other settings of generator or amplifier |
| `"one_gain": true` | One volt factor for all frequencies instead of one per frequency |
| `"filter_needed": false` | Only for the simulated examples, which are filtered already |

`places_new.json` and `places_healthy.json` may hold PZT places measured by hand: `{"P1": [40.1, 39.9]}`. They only help if they are right to about 0.02 mm.

### What the program does with your volts

1. It subtracts the zero line and uses the same band filter (25 to 455 kHz) as the simulation.
2. **Volts:** your generator, PZTs and amplifier give other volts than the simulation. For every frequency it compares your healthy scan with the simulated healthy plate and takes the middle ratio of all recordings. Both scans are multiplied by it. A hole can't change this number, because only the healthy scan is used.
3. **Bad recordings** are named and skipped: hardly any signal, cut off, stops early, far too noisy. Measure them again under the same file name.
4. It warns about swapped wires, a wrong time 0, a weak PZT, other volts in the new scan, and a healthy scan that does not fit. **No warning does not prove that everything is right:** in tests with swapped wires, 46 of 50 were named correctly and 4 were not noticed.
5. It says how much of the signal is left after subtracting the healthy scan. In the simulation 16 to 47% is normal (most with two large holes). With PZTs numbered wrong it was 81% or more. From 65% on the program says clearly: don't trust this map.

**Honest limits.** The AIs have only seen simulated plates. How well they work on real plates is not known yet. Try them on P02 to P06, where you know the holes, before you trust any map. The plates must be 500 x 500 x 3.175 mm aluminium with the PZTs at the places above.

## 5. Fine-tuning later with P02 and P06

Only if the AI works worse on real plates than in the simulation. The frozen AI is never changed; a new file is made.

1. Measure the healthy plate, P02 and P06 completely (280 recordings each). Every scan folder holds the healthy scan too.
2. **Also measure P03, P04 and P05, and never train with them.** They show whether the new AI is really better. Decide before the training when you will use the new AI, and write it down. A fair rule: it finds more holes on P03, P04 and P05 together, draws no more false holes, and loses at most 2 points on the 105 simulated checking plates.
3. Put the scan folders into a new folder `TRAXIS-takehome\real_scans` (`P02`, `P03`, ...), or write other folders into `finetune\plan.json`. Folders in the plan are counted from the folder of the plan. The holes are `[x, y, width, depth]` in mm; the plan already holds those of P02 to P06.
4. Then:

```powershell
..\env\Scripts\python.exe -B -m take_home.finetune plan ..\finetune\plan.json
..\env\Scripts\python.exe -B -m take_home.finetune train ..\finetune\plan.json
..\env\Scripts\python.exe -B -m take_home.finetune compare ..\finetune\plan.json
```

This was tried on Wemby with simulated scans and the memory limited to 7 GB: the training used 6.3 GB, 60 steps took 15 seconds there, stopping and continuing worked. Your card is slower, so expect a few hours for 3,000 steps.

A quarter of the steps uses the real scans, the rest simulated plates, so the AI does not forget them. Ctrl+C stops the training; the same command continues it. If the memory of the card is too small, set `batch` to 12, `recordings_per_step` to 300 and `plates_on_gpu` to 150 in the plan **before** the first start.

To use the new AI for a scan: `... -m take_home next my_scan --reconstruction ..\finetune\results\real_1.pt`

Two plates are very few. The new AI may learn these two plates by heart, so only P03 to P05 can tell if it helped. The adaptive AI stays as it is; it was made with an older reconstruction AI and still worked with the present one.

## 6. The code

`code\*.bundle` are complete git repositories:

```powershell
git clone "..\code\TRAXIS-ai-code.bundle" E:\TRAXIS-code
cd E:\TRAXIS-code
git branch -a
```

`code\README.txt` says which bundle holds what. To upload a branch to GitHub: add GitHub as `origin`, then push only this one branch.
