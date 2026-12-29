# Using real recordings: what is still needed

A list only, written on 2026-12-28. **Nothing of this is built.** Today the program can only read simulated plates.

## 1. Scaling the volts with the healthy scan

The AI expects the size of the simulated signals: 0.60 to 0.68 mV on average (rms) at the five frequencies, for a drive of 1 V. Real signals depend on the drive voltage, the amplifier, the oscilloscope, the glue and the PZTs.

- **Plan:** from the healthy scan, one factor per frequency = the usual (median) strength of the simulated healthy recordings divided by that of the real ones, over the same sender, receiver and frequency pairs. The same five factors are then used for the healthy scan **and** for the scan of the plate with holes. Never scale the two scans separately: that could hide a hole or invent one.
- First divide every recording by its own amplifier gain and drive voltage, if these were not the same all the time.
- Compute the factors from the first direct waves only. Damping and edge echoes differ more between simulation and reality.
- Differences between single PZTs are left to the correction, which already estimates them.
- **Check to add:** refuse the scan if a factor differs by more than an agreed amount between the PZTs, or if fewer than an agreed number of recordings are good.
- **Without a healthy scan** there is no factor. Then the scale must come from another healthy plate with the same equipment.

## 2. File format

To be fixed before the first real recording. Proposal: one folder per scan, with one table file and one signal file.

| Needed | Why |
|---|---|
| sender, receiver, frequency (100, 150, 200, 250, 300 kHz) of every recording | tells which path it is; 280 are possible |
| voltage against time in volts, not normalised, with the vertical range of the oscilloscope | strength and clipping |
| time between two samples, and the time of the **start of the drive burst** | the program needs time 0 = start of the burst |
| at least 400 us after the start of the burst, and 20 to 50 us before it | the AI uses 400 us; the part before shows noise and hum |
| the measured drive signal at the PZT, for every frequency | real start time, burst shape and drive voltage |
| number of averages, amplifier gain, filter settings of the oscilloscope | noise and delays |
| temperature of the plate, date, plate number, healthy or tested | wave speeds change with temperature |
| measured PZT positions, if they were measured | optional; the program can already read them (`sensors.read_places`) |

The drive must be the same as in the simulation: 5 cycles of a sine under a Hann window. Any other pulse needs another step. Recordings without a value stay empty; they are never filled with zeros.

## 3. Missing steps, in this order

1. **Reader** for the files of the oscilloscope, with checks: units, time step, order of the PZTs (P1 to P8), missing recordings.
2. **Time 0:** shift every recording by the measured start of the burst. Delays of the amplifier must be removed or be the same in both scans.
3. **Remove** the constant voltage and mains hum, using the part before the burst.
4. **Same filter as the training data** ("h5b": 60 to 425 kHz pass unchanged). It must be the same function (`store.band_filter`), because it also moves the signal a little in time.
5. **New time steps:** 2000 samples, 0.2 us apart, with proper filtering before leaving samples out.
6. **Volts:** the factors of section 1.
7. **Check for broken recordings:** exists (`bad.py`), but its limits were only tried on simulated signals.
8. **Wave speeds, thickness, direction** from the healthy scan: exists (without hidden values), but was only tried on simulated signals.
9. **Command** "look at a real scan": reads both scans, runs steps 1 to 8, shows the map, the holes with their uncertainty, and all warnings.
10. **Link to the adaptive AI:** shows which recording to make next, waits for its file, continues.

## 4. Checks before believing a result on a real plate

- **Two healthy scans of the same plate,** the second one after taking off and connecting everything again: no hole may be found. This also shows how large the real noise is.
- **Healthy scan of plate A against plate B:** no hole may be found. This is the real test of the thickness and direction correction.
- **Real healthy scan against the simulated healthy scan,** path by path: arrival times, strength, shape. What the correction cannot explain should be about as small as in the simulated test. If it is much larger, the AI must not be used yet.
- Only then a plate with a known hole.
- Real plates are used only for testing, never for training or for choosing settings.

## 5. Known weak points

- The correction and the simulated plates use the same calculated waves. Real plates differ in ways it does not know: damping, curved PZTs, uneven glue, cables, temperature differences during a scan.
- The healthy and tested plates should come from the same sheet, cut in the same direction, and be measured at the same temperature.
