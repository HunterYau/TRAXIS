# Plate saver: report (2026-12-23, dataset version 2)

**Voltage: all signals are normalized to 1 V peak.** This is a reference value, not the real drive voltage.

Turns finished simulator runs into recordings the reconstruction AI can read. No simulation and no GPU was used.

**Words used here**
- **PZT**: small disc that sends or receives sound waves in the plate. There are 8, P1 to P8.
- **Pulse run**: one simulator run. One PZT gets a very short 1 V pulse, and all 8 voltages are saved.
- **Normalized to 1 V peak**: calculated as if the burst had a height of 1 V, so it can be multiplied later by the real voltage.
- **Burst**: the short single-frequency tone the real sender will play.
- **Recording**: one sender, one receiver, one frequency, 400 µs. A full plate has 8 × 7 × 5 = 280.
- **Healthy signal**: the same recording on the same plate without defects. The AI also gets the difference between the two.
- **RMS**: average strength of a signal over the whole 400 µs.
- **Mesh**: the grid of small blocks the simulator divides the plate into.

## 1. Short summary

**It works.** Each pulse run is split into 5 single-frequency recordings per receiver. The result matches a saved run that was really driven by a burst to 9 parts in 10 trillion. The AI's own reader opens all three plates.

**Most important:**
1. **Each plate is only one quarter complete: 70 of 280 recordings.** Only senders P1 and P2 have been simulated.
2. **The voltage is a reference, not the real one.** You confirmed the shape (Hann window) and 5 cycles. The signals are normalized to 1 V peak. Real measurements must be put on the same scale before they are compared (section 3).

## 2. The 3 plates

![plates](plots/plates.png)

| | Healthy | 1 defect | 2 defects |
|---|---|---|---|
| Simulator runs (`outputs/dsm/stage3/`) | `healthy_P1_map`, `healthy_P2_map` | `single_P1`, `single_P2` | `two_P1`, `two_P2` |
| Finished senders | P1, P2 | P1, P2 | P1, P2 |
| Length of each run | 450.002 µs | 450.002 µs | 450.002 µs |
| Units | volts at the receiver, for a 1 V pulse | same | same |
| Defects: centre (x, y) | none | (300, 150) mm | (180, 300) and (300, 150) mm |
| Defect size and depth | none | 40 mm wide, 2 mm deep | both 40 mm wide, 2 mm deep |
| Healthy plate used | itself | `healthy_P1_map`, `healthy_P2_map` | `healthy_P1_map`, `healthy_P2_map` |
| Recordings present | **70 of 280** | **70 of 280** | **70 of 280** |

- **No run is shorter than 400 µs.** Nothing was padded. The last 50 µs are not used, and removing them changes nothing.
- Defects are round, flat-bottomed holes in the bottom face. The plate is 500 × 500 × 3.175 mm aluminium, so 1.175 mm of metal is left under a defect.
- **Same mesh:** all six runs have identical fingerprints for mesh, glue, material and damping. The saver refuses a healthy partner that differs.
- The copies match the originals, the simulator's own checksums, and the checksums committed on its branch.
- The simulator repository had uncommitted files during most of these runs. The files that were modified belong to other tools (scattering tables). The engine and plate-model code is the same in the commits behind all six runs.

**Other finished runs, not converted:**
- `outputs/dsm/holdout4/`: one healthy plate and three defect plates, only sender P1 (35 of 280 each). They use a different mesh with its own healthy run. One plate has a 20 mm defect. They can be added in `config.json`.
- `q5-8pzt/stage-b`: healthy plates only, on another mesh, with no defect partner.

## 3. The burst

| Setting | Value used | Where it came from |
|---|---|---|
| Shape | sine under a Hann window (swells smoothly from zero and back) | `examples/q5_phase3_strip.py`, `traxis/fem.py`, used by `traxis/record_time.py` |
| Cycles | 5 | default in the same files, and `configs/scenarios-study.json` |
| Voltage | **normalized to 1 V peak** | reference value chosen by you. The real drive voltage is still unknown (`configs/pzt/user-hardware-plan.json`) |
| Frequencies | 100, 150, 200, 250, 300 kHz | your instructions |

Burst length is 5 divided by the frequency: 50 µs at 100 kHz, 16.7 µs at 300 kHz.

**Confirmed by you on 2026-12-23:** Hann window, 5 cycles at every frequency, and 1 V peak as a reference only.

**What "1 V peak" means exactly:** the Hann window is 1 V high. The sine inside it is zero at the very middle, so the highest voltage actually reached is 0.976 V. If you read the real peak from an oscilloscope, divide it by 0.976 to get the window height.

**How to change the voltage later.** All signals grow in exact proportion to it, so there are two ways:
- Multiply both the signal and the healthy signal by the new voltage.
- Or build a new dataset, for example for a real 10 V: `python -B -m plate_recordings.save build --volts 10 --real --name dataset-10V`. This takes about 7 seconds and changes every label too. Without `--real` it is labelled "normalized to 10 V peak".

I tested the second way with a temporary 10 V dataset: every signal was 10 times larger (worst rounding error 5.2e-15). I removed that test dataset.

## 4. How the splitting works

1. Take the receiver's answer to the 1 V pulse.
2. Think of the burst as a row of tiny pulses, one every 4.6 nanoseconds, each with its own height.
3. Each tiny pulse gives the same answer, only shifted in time and scaled by its height.
4. Add all those answers. That is the signal the burst would give. This is exact because the simulated plate is linear: double the input gives double the output.
5. Do this for each frequency, and save one value every 0.2 µs from 0 to 399.8 µs (2,000 values).

The burst formula is calculated at the exact times needed, so nothing is interpolated.

**How I know it is correct** (error relative to the highest point of the signal):

| Check | Worst error |
|---|---|
| Saved run really driven by a 300 kHz burst (16 channels) | 9 × 10⁻¹³ |
| The simulator project's own function (35 signals, all 5 frequencies) | 5 × 10⁻¹⁴ |
| Known signal: a pure delay must give the same burst, later | below 10⁻¹² |
| Known signal: a small vibrating system driven by a pulse and by the burst | below 10⁻¹¹ |
| Signal before any wave could arrive (should be 0) | 2 × 10⁻⁹ |
| Signal energy too fast for the 0.2 µs step | 6 × 10⁻¹³ of the total |

**Limit of the first check:** that saved run is a smaller 2-D model of a plate strip with a notch, not one of these plates, and only at 300 kHz. **No burst-driven run of the 8-PZT plate exists.** The method is the same, so I expect the same accuracy.

## 5. Plots at each frequency

Each panel shows the healthy signal, the signal with defects, and the difference, all at the same scale. The black bar is 1 mV. P1→P5 has the smallest change on the 1-defect plate. P2→P5 has the largest in most cases.

![100 kHz](plots/signals_100kHz.png)
![150 kHz](plots/signals_150kHz.png)
![200 kHz](plots/signals_200kHz.png)
![250 kHz](plots/signals_250kHz.png)
![300 kHz](plots/signals_300kHz.png)

Normalized to 1 V peak, the highest point of the healthy signals is between 1.1 and 6.9 mV.

## 6. How big is the defect's change?

RMS of the difference divided by RMS of the healthy signal, over the 14 finished sender-receiver pairs:

| Frequency | 1 defect: smallest | middle | largest | 2 defects: smallest | middle | largest |
|---|---|---|---|---|---|---|
| 100 kHz | 9.3% | 31% | 71% | 21% | 43% | 81% |
| 150 kHz | 11.5% | 28% | 68% | 22% | 51% | 81% |
| 200 kHz | 11.9% | 30% | 55% | 26% | 45% | 64% |
| 250 kHz | 13.7% | 29% | 48% | 26% | 40% | 58% |
| 300 kHz | 15.7% | 28% | 43% | 25% | 41% | 51% |

![change](plots/defect_change.png)

These changes are large because the defects are large and deep: 40 mm wide, 63% of the thickness. Do not expect the same from smaller defects.

## 7. How well does 1→2 match 2→1?

| Frequency | Healthy | 1 defect | 2 defects |
|---|---|---|---|
| 100 kHz | 0.38% | 0.42% | 0.43% |
| 150 kHz | 0.42% | 0.43% | 0.49% |
| 200 kHz | 0.45% | 0.44% | 0.55% |
| 250 kHz | 0.59% | 0.64% | 0.72% |
| 300 kHz | 0.63% | 0.72% | 0.76% |

(RMS of the difference divided by RMS of the signal.)

**They match to better than 1%, but not exactly, and that is expected.** The sender is connected to a voltage source while the receiver is left open, so the two directions are not electrically equal. After correcting for this, the worst mismatch drops to 1 × 10⁻⁶ of the signal's highest point. The saved files contain the plain, uncorrected voltages, as a real measurement would.

The smallest defect change (9.3%) is about 22 times the swap mismatch on the same plate and frequency (0.42%).

## 8. Proof that the AI's own reader opens the files

I ran the reader from `origin/research/ai-reconstruction-v2` (commit `c138d52`) on a temporary copy, so its folder was not touched.

- It found 280 recordings per plate, 70 usable. Its checksum test passed for every file it read.
- What it hands to the AI differs from a fresh calculation by at most 1 × 10⁻⁷ (normal rounding when saving).
- It refuses a missing recording: "cannot reveal an unavailable record".
- Maps are 512 × 512. The defect area on the map is within 0.2% of the true area.
- An untrained small AI model accepted a batch of all three plates.
- The strict training rules now accept the dataset. They refused version 1, because the burst was not confirmed then.

I did **not** train anything or test the large "accuracy" model.

| What | Where | Size |
|---|---|---|
| **Dataset, version 2 (use this)** | `E:\TRAXIS Project Outputs\plate_recordings\dataset-v2\manifest.json` | 17.0 MB, 226 files |
| Version 1 (kept, unchanged; same signals, old labels) | `E:\TRAXIS Project Outputs\plate_recordings\dataset-v1\` | 17.0 MB, 226 files |
| Copies of the runs | `E:\TRAXIS Project Outputs\plate_recordings\source-copies\` | 37.7 MB |
| Code, plots, results | `plate_recordings/` on branch `research/plate-recordings` | under 2 MB |

## 9. Missing, uncertain or wrong

- **Missing:** 210 of 280 recordings per plate. Each is listed as not available, with the reason.
- **Unknown:** the real drive voltage. The signals are normalized to 1 V peak.
- **Uncertain:** material values are the simulator's defaults for an unidentified aluminium alloy, not measured on your plate.
- **Too clean:** no noise, perfect positions, no cable or oscilloscope attached to the receivers.
- **Healthy plate:** its signal and its healthy signal are the same file, so the difference is exactly zero. A real plate never gives that. An AI could learn "exactly zero means healthy", which is useless in reality.
- **Too few plates:** three plates that share one healthy plate and one defect position. All are marked `train`, so none can be used as a fair test.

**This does NOT prove** that the simulator matches a real plate, that the AI can find defects, that smaller defects are visible, or that real measurements will look like this.

## 10. Simulator runs still needed

| Plate | Senders still needed | Runs | Estimated time |
|---|---|---|---|
| Healthy | P3, P4, P5, P6, P7, P8 | 6 | about 4.6 hours |
| 1 defect | P3, P4, P5, P6, P7, P8 | 6 | about 4.6 hours |
| 2 defects | P3, P4, P5, P6, P7, P8 | 6 | about 4.6 hours |
| **All** | | **18** | **about 14 hours** |

Each run takes about 46 minutes (the six finished ones took 45 to 48), one at a time on the RTX 3060 Ti. They must use the same mesh as the finished runs.

**Possible saving, your decision:** the healthy plate is symmetric, so its other senders could be made by mirroring P1 and P2. Mirrored receivers already agree to 3 × 10⁻⁶. That would save the 6 healthy runs. I did not do it, because those recordings would be derived, not simulated. It does not work for the defect plates.

## 11. Instructions for the reconstruction AI session

1. Use `dataset-v2`. The burst is confirmed and the training rules accept it. All voltages are normalized to 1 V peak. **Before mixing with real measurements,** divide the real signals by the real burst's window height in volts (section 3).
2. Open it:
   ```python
   from reconstruction_ai.data import Dataset
   data = Dataset(r"E:\TRAXIS Project Outputs\plate_recordings\dataset-v2\manifest.json")
   scales = data.fit_scales()
   ```
3. Plate names: `traxis-dsm-stage3:healthy`, `traxis-dsm-stage3:one-defect`, `traxis-dsm-stage3:two-defects`.
4. Senders and receivers are numbered from 0, so P1 is 0 and P8 is 7. Time step 0.2 µs, 2,000 values, time zero is the start of the burst. Signals are in volts (normalized to 1 V peak), depth in mm, positions in metres. Map row 0 is y = 0.
5. Use only recordings with `valid: true`. Never fill the missing ones with zeros.
6. **Good use:** the "can it memorise two plates" test, with the one-defect and two-defects plates in `memorize_samples`. **Not a good use:** any accuracy claim.
7. Use `physics_mode: "none"`. The files contain no wave speeds, so `accuracy-target.json` (which needs them) will stop with an error.
8. When new runs finish, add them to `runs` and `healthy_runs` in `config.json` (for example `"P3": "single_P3"`), change `bundle` to a new name such as `dataset-v3`, then run `python -B -m plate_recordings.save copy` and `python -B -m plate_recordings.save build`. Existing datasets are never overwritten.

**To repeat the checks:** `python -B -m unittest plate_recordings.tests.test_core`, `python -B -m plate_recordings.check numbers`, `python -B -m plate_recordings.plots`. All numbers are in `results/checks.json`.
