# What must move into the main training program before training on the real dataset

**Status: done.** Everything on this list is now in [`reconstruction_ai/large`](../reconstruction_ai/large). The commands are in its [guide](../reconstruction_ai/large/GUIDE.md). The table says where each point went; the original list follows below for the record.

The old commands `reconstruction_ai/train.py` and `evaluate.py` still work for the old models. For the improved design they now stop with a pointer to the new commands, because they have no lining up and no arrival times.

| Point | Now in `reconstruction_ai/large` |
|---|---|
| Line up the healthy recording | `prepare.py`: `LineUp`. New method that keeps 95-98% of the defect signal; the rehearsal's method is still there as `two_waves`. Also estimates a trigger offset. |
| Arrival times, use of the measured speed change | `prepare.py`: `Prepare` |
| Settings for the new design | `settings.json`, frozen by the trial |
| Prediction and evaluation | `prepare.py`: `maps_of`; `score.py`: `judge` |
| Link to the adaptive AI | `adaptive.py`: `Link`, `Scans` |
| Training settings (section 2) | `fit.py` and `settings.json` |
| Speed changes, wrong assumed speeds, noise, sensor strength and drift (section 3) | `examples.py`: `Effects` (group C and `every_example`). It changes finished recordings, so no new simulations are needed. |
| PZT positions, glue, scope rounding (section 3) | `examples.py`, group C, off until the trial says that it helps. A position error is a small time shift, not a real move. |
| Checks (section 4) | `large/tests/test_large.py`, `rehearsal/large_checks.py`, `rehearsal/large_options.py` |
| Wave speeds per plate (section 5) | `store.py` saves them with every plate |

Not done, because it needs real metal: the points marked **(metal)**.

"Real dataset" here means the coming physics-simulated plates. Points marked **(metal)** matter only for experimental plates.

---

# The original list

## 1. Needed, or the improved model can't be trained or gives wrong maps

| What | Where it is now | What the main program does today | What to do |
|---|---|---|---|
| **Line up the healthy recording before subtracting** | `feed.py`: `estimate`, `line_up` | `data.py`, `scale_channels` subtracts directly (`raw - base`) | Estimate one speed change per scan, line up, then subtract. `Dataset.observe` sees one recording at a time, so this has to happen where the whole scan is known. |
| **Arrival times for the lookup** | `feed.py`: `echo_table`, `Feed.observe` | Not calculated. The model needs `echo_samples` and stops without it. | Calculate the S0 and A0 arrival times from the saved `wave_speeds` entry. The `physics` entry holds only one wave type, so it isn't enough. |
| **Use the measured speed change everywhere** | `feed.py`: `Feed.observe` | Nothing | Multiply the arrival times by (1 + change). The physics maps and the accuracy model need the same correction if they are used. |
| **Settings for the new design** | `improve.py`: `DESIGNS['arrivals']`, `recon.py`: `MODEL` | `ModelConfig` already knows `arrival_lookup`, but no settings file uses it | Add a settings file: `arrival_lookup` on, 63 time blocks, and the other values from `recon.MODEL`. |
| **Prediction and evaluation** | `feed.py`: `maps_for`, `judge` | `evaluate.py` uses the reader above | Same lining up and arrival times as in training. Otherwise a correctly trained model gets wrong inputs. |
| **Link to the adaptive AI** | Not written | `connect.py`, `Linked` stores one list of 256 numbers per recording. The new design also needs each recording's time steps. | Store the looked-up features per recording, or calculate them again. Needed before the adaptive AI is retrained. |

## 2. Training settings that the results depend on

| What | Rehearsal | Main program |
|---|---|---|
| **Examples per step** | Up to 48 plates and 1,200 recordings, made on the GPU | One plate at a time by default, read from disk on the CPU |
| **Learning rate** | 0.001, short warm-up, then slowly down to almost 0 | Fixed, or lowered in steps (`StepLR`) |
| **Weight decay** | 0.01 | 0.0001 |
| **Number of recordings** | 1 to 70, small numbers as likely as large ones (logarithmic) | Evenly between a minimum and a maximum |
| **Senders** | 40% all, 20% a few, 20% P1 only, 20% P1 and P2 | No such mix |
| **Hidden healthy recordings** | 15% of the examples | Not available |
| **Turned and mirrored plates** | All 8 positions | Available (`symmetry`), but every plate must be marked as allowed |
| **Which checkpoint is kept** | Best map score on validation plates, also with speed changes and imperfect plates | Lowest validation loss |
| **Signal scales** | Separate per frequency, for the full signal and for the change | Available (`per_frequency`), off by default |
| **Loss** | See `recon.py`: `MODEL` and `loss_of` | Available, but the defaults differ |

## 3. Extra training examples

| What | Keep? | Note |
|---|---|---|
| **Speed changes up to 1.2%** between the healthy and the new recording | Yes | The rehearsal makes these with the artificial signal maker. For physics-simulated plates, stretch the finished recordings in time, or simulate a few plates at another temperature. |
| **Thickness and wave speed slightly different from the assumed values** | Yes, the only imperfection that helped | Same limitation. The simplest version for finished simulations: give the model arrival times that are slightly wrong. |
| **PZT positions off by up to 1.5 mm, glue, scope rounding** | No, they didn't help in the small comparison | Keep the switches in `imperfect.py` and test again on the real dataset. |
| **Noise, sensor strength and drift, new for every example** | Yes | `augmentation.py` has a part of this. Compare the sizes with `plates.WORLD`. |

## 4. Checks to move along with the code

- With no speed change, lining up must leave the healthy recording almost unchanged (`tests/test_feed.py`).
- Arrival times must be right for off-center defects, for every sender and receiver, and for turned plates.
- The same recordings must give the same maps in training, evaluation and the adaptive AI.
- Repeat the timing test after training on the real dataset.

## 5. Facts needed for each plate

- **Wave speeds** for S0 and A0 at every frequency, the thickness, and the PZT positions. The new dataset version already stores these for simulated plates.
- **(metal)** Measured wave speeds, thickness and PZT positions. The current values are the simulator's defaults.
- **(metal)** The oscilloscope's bits and range. The hardware plan doesn't name one yet.
