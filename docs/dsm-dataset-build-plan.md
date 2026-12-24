# Dataset build with method L2: plan only (2026-12-23)

**Update 2026-12-24:** the thin-map test (option B) failed its 0.2 % limit, and the times and memory in section 4 are replaced by a faster chain; see "Dataset preparation, CPU part" in
`docs/dsm-stage6-ray-walls-protocol.md`.

Nothing here has been built or started. "Measured" means timed on this computer (i7-12700F, 16 GB RAM, RTX 3060 Ti 8 GB). Everything else is an estimate.

## 1. Whole-plate healthy maps
**What:** the healthy plate motion on both faces, so that a recess can go almost anywhere. Today's maps cover only patches around chosen positions.

- **Two transmitters are enough: P1 and P2.** The square's symmetry gives the other six, as already done for spot B.
- **Run time:** one patch-map run took 46 min on the RTX 3060 Ti (measured: 97,575 steps, 2,734 s).
- **Size of a full map:** 2.0 M surface nodes × 3 directions × 1,967 samples = 47 GB per transmitter, 95 GB for both.
- **GPU memory is the obstacle.** The patch run already peaked at 7.84 GB in use on the 8 GB card. A full-plate recorder needs 2.2 GB more (1.0 GB with a shorter buffer).

| option | GPU runs | disk | risk |
|---|---|---|---|
| A. Local, full map in strips of ~1 M channels | 6 per transmitter, 12 in all, about 9 h | 95 GB | low: same method, more runs |
| B. Local, about 1 in 4 nodes | about 2 per transmitter, 4 in all, about 3 h | about 24 GB | fits may lose accuracy; an earlier node subset lost up to 1.5 % |
| C. H200 pod, full map | 1 per transmitter | 95 GB plus download | needs your approval; speed there not measured for this run |

**Recommendation:** first test B's thinner node set on the saved maps (CPU only). Use B if the fits change the signals by < 0.1 %, otherwise A.

**Where recesses can go**
- Centres on the 2.5 mm mesh grid. The fast fits rely on every patch having the same nodes.
- Centres at least about 36 mm from the plate edges and about 39 mm from PZT centres, because the map rings reach 35.6 mm.
- Two recesses: tested at one gap only, 21.5 mm. Closer pairs need a check first.

## 2. Remaining recess tables
The nominal set is 20, 30 and 40 mm × 0.75, 1.5 and 2.0 mm. On the 1800 µs grid, 20 × 2 and 40 × 2 exist; **seven remain**.

| tables | time each, 6–7 workers | basis |
|---|---|---|
| 20 × 0.75, 20 × 1.5 | about 0.5 h | measured on 20 × 2: 1,703 s |
| 30 × 0.75, 30 × 1.5, 30 × 2 | about 0.9 h | scaled from 36 s per order (30 × 1.5, 404 bins, 11 workers) |
| 40 × 0.75, 40 × 1.5 | about 1.0 h | scaled from 40 × 2: 1,203 s for 266 of 807 bins |

Total about 6 h of CPU, about 4 GB RAM, 15–100 MB of disk per table. No table for another depth or for 30 mm has been compared with a direct simulation.

## 3. Disk space
| item | size | place |
|---|---|---|
| whole-plate maps | 24–95 GB | E: (USB, 367 GB free) |
| the same maps re-cut by position, so one patch reads quickly | 24–95 GB, until the originals can go | E: |
| fits per position (reusable for any recess there) | 77 MB per position for 8 transmitters (measured, spot B) | E: beyond ~100 positions |
| tables, fit data, wall data | about 2.5 GB, of which 1.5 GB exists | C: |
| signals, 392 per plate | about 3 MB per plate at 1,967 samples | C: or E: |

C: has 30 GB free, so the maps cannot go there. The read speed of E: has not been measured.

## 4. Time per plate, 8 transmitters, one CPU thread
Measured, with later bounces by the frozen rule (392 signals per plate):

| part (CPU seconds) | one defect (spot B, 4 bounces) | two defects (S1 + S3, 6 bounces) |
|---|---|---|
| fits of the maps | 227 | 345 |
| wall operators, set-up | 160 | 619 |
| wall operators, use | 148 | 916 |
| interaction, window, signals, loading | 15 | 42 |
| **total** | **550 s = 0.153 CPU-h** | **1,922 s = 0.534 CPU-h** |

- **One defect:** one complete run, 9.6 min on the clock.
- **Two defects:** timed in parts and added up, not one complete run. The complete run was stopped by the system at low memory. Each part ran on real
  S1 + S3 inputs. The fits are twice those of 4 transmitters, because maps exist for only 4. The wall part is one timed use × 6 bounces. Three of the four wall operators were timed side by side.
- This replaces the earlier estimate of 0.35–0.4 CPU-h for two defects, which was too low.
- **Peak memory:** 2.9 GB for the fits, 0.6–0.8 GB per wall operator.

**1,000 plates, no reuse:** about 153 CPU-h with one defect, about 534 CPU-h with two. With 3 processes that is about 2 days and 7.5 days, if the speed holds with 3 at once (not measured).

**Savings available without changing the method (estimates)**
- Whole-plate maps give the fast kind of fit wherever the rings avoid special mesh: 6 s against 22 s per fit. The fits then take about 98 s and 196 s.
- Fits depend only on the position. Wall operators depend only on the positions and diameters. A second depth at the same place skips both set-ups: about 163 s for one defect and about 960 s for two.

## 5. Order of work, each step needing your go-ahead
1. Thin-node test on saved maps (CPU).
2. One direct simulation of a depth never checked, for example 30 × 0.75 mm, plus its table. Compare once before building the rest.
3. The other six tables.
4. Whole-plate maps (option A or B), then re-cut by position.
5. A 20-plate pilot: check timing, disk and the bounce rule. Then the full set.

## 6. Known limits to carry into the dataset
- Training grade is met; the 1 % test is not. Worst errors are 1.1–4.6 % of the added signal, largest at 270–300 kHz and after 250 µs.
- The two-defect difference (d) − (b) reached 4.62 % against a 5 % limit.
- PZT returns and corner diffraction are left out. Positions near a PZT or a corner may be worse than those tested.
- Checked against direct runs: 2 mm depth only, 20 and 40 mm only, three single positions and one pair.
