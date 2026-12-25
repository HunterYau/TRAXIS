## Later work 4: ready for 1,000-2,000 physics-simulated plates

**Everything is built and tested, so each AI needs only one long training later.** The new program is in [`reconstruction_ai/large`](../reconstruction_ai/large), and the commands are in its [guide](../reconstruction_ai/large/GUIDE.md). All training here used artificial plates (NOT REALISTIC) and was far too short to say how good the AIs will be. It shows only that everything runs and stays stable.

### What was built and how it was checked

| Item | Check | Result |
|---|---|---|
| 1. Main program | Same maps as the rehearsal code, 8 artificial plates, 9 sets of recordings, with and without healthy scan and speed change | Largest difference anywhere 0.007. The rehearsal code against itself, in other groupings: 0.019 (rounding). |
| 2. Options A to E | Share of examples per effect; short training of each option | Shares as you asked. All trainings stable. |
| 3. Lining up | Metal 0.2% and 1% slower, trigger 0.1 us late | Keeps 95-98% of the defect signal |
| 4. Bad-reading check | 47,740 normal recordings, all kinds of broken ones | 0 wrong warnings, finds 99-100% of flat, cut-off and noisy recordings |
| 5. Adaptive AI | Cached against normal maps; whole chain | Match. The chain ran once from the check to the final test. |
| 6. Dataset | Your 5 plates, the simulator's 10 pilot plates, 2,000 made-up plates | All converted, checked and split |
| 7. and 8. Trial and final commands | Part of the chain, with very short trainings | Work. A training stopped halfway continues with exactly the same examples. |

### Longer training with everything on

LONGRUN

### Lining up

The old method assumed that S0 and A0 change by the same share. That is not quite right for metal that gets slower. It removed 27-45% of the defect signal at changes of 0.2% to 1%. **The new method stretches the whole recording and repairs the burst**, which is exact when all wave speeds change together.

| Artificial plates, 35 recordings | Defect signal kept |
|---|---|
| Old method | 55-73% |
| New method, also estimating the trigger offset | 97% (worst plate 92%) |

- **Trigger offset:** estimated to within 0.02-0.03 us when it is really 0.1 us.
- **With only one recording** the worst plate keeps 59%, with or without the trigger estimate. One recording is not enough to separate the two effects reliably.
- **Without lining up,** the wrong signal is 2 to 5 times as strong as the defect signal.

### Bad-reading check

| Kind | Found (physics-simulated, 15 plates) |
|---|---|
| Flat, clipped, very noisy, stops early | 100% |
| Loose contact | 21-24% |
| Swapped wires, wrong strength | 0% |

The last three look like normal signals. Finding them would mean comparing with the healthy recording, and that could also remove real defects. Group D trains the AI for them instead. With real-life effects, 0.03% of the recordings of physics-simulated plates get a wrong warning (4 of 12,180), and 0.4% on artificial plates.

### Speed with 2,000 plates

| | |
|---|---|
| Convert a plate file of the simulator | 0.3 s |
| Check with checksums / split | 97 s / 5 s |
| Training step | 0.21-0.24 s, up to 0.35 s when the computer is busy |
| Disk space | 1.6 GB for 2,000 made-up plates, about 2.2 GB if all have 8 senders |

TIMES

### How I read some of your points

- **3% time stretch, "slightly wrong assumed speeds":** the recordings are stretched by up to 3%. The AI is told the stretched speeds, but up to 1% wrong.
- **Fading "from half to double":** the strength at 400 us is between half and double, growing smoothly from the start.
- **Sensor position 0.5 us:** a time shift per PZT. A real move would change every path differently and needs new simulations.
- **Temperature** belongs to group C, up to 1.2%.
- **Trial:** 8 trainings are: nothing, nothing again with other random numbers, A, B, C, D, the helpful ones together, and the best with E. The second one shows what is only chance.
- **The new version is trained from the start**, not from the rehearsal's model.

### Bugs found and fixed

1. The rehearsal's lining up removed part of the defect signal (above).
2. The bad-reading check called healthy recordings "silent" when their quiet end was below one step of the oscilloscope.
3. It also called a healthy recording "silent" because the defect's echo was still visible in the new one. Now only a healthy recording that breaks off in the middle of a wave counts.
4. The fast calculation for the adaptive AI ignored that an early recording also improves the lining up. For the first 8 recordings it now calculates everything completely.
5. The old commands `train.py` and `evaluate.py` would have accepted the improved design without lining up. They now stop with a pointer to the new commands.

### What I noticed in the simulator's finished files (nothing was changed)

- **The plate files hold no healthy signals.** They must come from the two healthy runs `thin_P1` and `thin_P2` in `E:\TRAXIS Project Outputs\dsm-thin-maps`. **Don't delete those.** Suggestion: save the healthy signals once next to the plates.
- **New plates use a band filter ("h5b"), your older 5 plates don't.** The converter filters the healthy signals the same way and refuses to mix both kinds. The filter matches the simulator's own code, and the healthy signals agree with older healthy runs on another mesh to 0.07%.
- **Only 9 defect shapes so far:** 20, 30 or 40 mm wide and 0.75, 1.5 or 2.0 mm deep, with centres on a 2.5 mm grid. The AI could learn these few sizes instead of measuring. Suggestion: draw diameter and depth from continuous ranges, also below 20 mm.
- **The files' own notes** say that the blind label check failed on 4 of 10 pilot plates and that the accuracy at untested positions is not verified. The other session seems to be working on this. I would wait for that before making 1,000 plates.

### Skipped, and why

- **No training on physics-simulated plates,** as you asked. Only converting, checking and the bad-reading check used them.
- **The trial's decision means nothing yet.** With 120 steps per training, no group could help. It "chose" nothing, as it should.
- **No repeat with other random numbers** for the longer training.

