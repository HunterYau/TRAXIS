# Rounded inside corners (0.25 mm): tables, plates and comparison (29 Dec 2026)

Plan, limits and every change on the way: `dsm-rounded-corner-protocol.md`. Plates: `~/real_plate_rounded_corners` (testing only, never training).

## Status

| Table | Mesh | Orders | Residual (<= 1e-9) | C4 (<= 1e-3) | C7 (<= 1e-2) | Result | Plates |
|---|---|---|---|---|---|---|---|
| 20 x 0.75 | global, level 2 | 21 | 1.9e-10 | 1.8e-4 | 5.0e-4 | passed | P03 |
| 30 x 1.5 | local_z750_750_w187.5, level 2 | 28 | 1.3e-11 | 3.6e-5 | 1.2e-3 | passed | P02, P06 |
| 40 x 2.0 | global, level 1 | 35 | 7.9e-11 | **1.6e-3** | 8.7e-4 | **C4 not passed** | P04, P05 not made |

191 solves had a residual between 1e-10 and 1.9e-10 and were accepted by the existing second test (backward error at most 5.2e-18, allowed 1e-13).

## 40 x 2.0: what did not pass

C4 compares the table from two fit rings. 6 of 100,244 judged values are over 1e-3: order 4, A0 to S0, at 23.33, 23.89, 24.44, 25.00, 25.56 and 26.11 kHz (1.62e-3 down to 1.01e-3). These values are 1.05e-3 to 1.49e-3 of the largest value at their frequency; below 1e-3 they would not be judged. Against the largest value the two rings differ by at most 1.7e-6 there, and by at most 5.2e-6 anywhere (limit 1e-4, passed). All other checks passed, the sign of A0 too. The stored sharp 40 x 2.0 table has C4 = 8.8e-4 on record, for 50,155 values (half of the frequencies).

The limit was not changed, no table file was written and no plate made. All 35 raw orders are kept in `outputs/rounded/orders`. Hunter decides.

## Sharp against rounded: hole signal, 0-400 us, everything else identical

Largest change: pairs with at least 10 % of the strength of the strongest pair. Weak: the pairs below that, largest difference in % of the strongest pair. Timing in periods; "all" = the plates made so far. Every receiver: `per_receiver.csv`, every pair: `every_pair.csv`, both in `research-results/dsm/rounded` and in the plates' folder (absolute differences in volt too).

| Plate | kHz | Typical change % | Largest change % | Strength %, typical (range) | Timing, range | Weak pairs | Weak: difference % |
|---|---|---|---|---|---|---|---|
| P02 | 100 | 3.0 | 5.9 | 0.0 (-3.1 to 1.3) | -0.0059 to -0.0015 | 12 | 0.62 |
| P02 | 150 | 4.0 | 7.1 | 0.5 (-1.5 to 4.0) | -0.0082 to 0.0011 | 2 | 0.43 |
| P02 | 200 | 5.2 | 9.1 | 0.9 (-1.9 to 3.7) | -0.0090 to 0.0002 | 0 | - |
| P02 | 250 | 6.6 | 10.3 | 0.9 (-2.5 to 4.9) | -0.0100 to 0.0007 | 0 | - |
| P02 | 300 | 7.4 | 9.9 | -0.2 (-3.7 to 3.0) | -0.0102 to 0.0029 | 0 | - |
| P03 | 100 | 2.6 | 5.3 | -1.8 (-2.2 to -1.4) | -0.0021 to -0.0004 | 16 | 0.67 |
| P03 | 150 | 2.8 | 6.3 | -1.8 (-3.7 to -0.9) | -0.0036 to -0.0006 | 8 | 0.90 |
| P03 | 200 | 3.0 | 7.7 | -2.1 (-3.3 to -1.0) | -0.0050 to -0.0011 | 4 | 0.75 |
| P03 | 250 | 3.3 | 8.5 | -2.0 (-3.9 to -0.8) | -0.0047 to -0.0014 | 2 | 0.54 |
| P03 | 300 | 4.1 | 8.7 | -2.0 (-5.1 to 0.1) | -0.0057 to -0.0019 | 0 | - |
| P06 | 100 | 3.5 | 7.8 | -0.0 (-3.9 to 1.4) | -0.0062 to 0.0008 | 2 | 0.64 |
| P06 | 150 | 3.4 | 6.5 | 0.5 (-2.5 to 1.8) | -0.0066 to -0.0005 | 0 | - |
| P06 | 200 | 4.8 | 11.5 | 0.9 (-3.9 to 3.9) | -0.0089 to -0.0023 | 0 | - |
| P06 | 250 | 6.0 | 9.1 | 0.7 (-1.9 to 4.5) | -0.0090 to -0.0015 | 0 | - |
| P06 | 300 | 7.2 | 10.7 | -0.1 (-2.8 to 3.0) | -0.0089 to -0.0003 | 0 | - |
| all | 100 | 2.9 | 7.8 | -0.5 (-3.9 to 1.4) | -0.0062 to 0.0008 | 30 | 0.67 |
| all | 150 | 3.4 | 7.1 | -0.2 (-3.7 to 4.0) | -0.0082 to 0.0011 | 10 | 0.90 |
| all | 200 | 4.2 | 11.5 | -0.0 (-3.9 to 3.9) | -0.0090 to 0.0002 | 4 | 0.75 |
| all | 250 | 5.7 | 10.3 | -0.3 (-3.9 to 4.9) | -0.0100 to 0.0007 | 2 | 0.54 |
| all | 300 | 6.8 | 10.7 | -0.9 (-5.1 to 3.0) | -0.0102 to 0.0029 | 0 | - |

Earlier study (30 x 1.5, largest entry change of the table at 100 / 150 / 200 / 250 / 300 kHz): 7.0 / 5.3 / 8.8 / 10.5 / 12.0 %. Now: 5.4 / 4.1 / 6.7 / 8.0 / 9.1 %. Same pattern over frequency, about a quarter smaller. The study used other meshes, and the sharp ones are not fully converged there; this is a likely reason, not a tested one.

## Computer

Processor only, at most 12 threads. Lowest free RAM in the full run 13.0 GB, no step ended because of swap. AI time per step in valid windows of one training: 0.346 s with my work paused, 0.352 s with 12 threads, 0.354 s with 6. No comparison was valid in both halves at once, because tests of the AI fell into them.
