# Rounded inside corners (0.25 mm): tables, plates and comparison (29 Dec 2026)

Plan, limits and every change on the way: `dsm-rounded-corner-protocol.md`. Plates: `~/real_plate_rounded_corners` (testing only, never training).

## Status

| Table | Mesh | Orders | Residual (<= 1e-9) | C4 (<= 1e-3) | C7 (<= 1e-2) | Result | Plates |
|---|---|---|---|---|---|---|---|
| 20 x 0.75 | global, level 2 | 21 | 1.9e-10 | 1.8e-4 | 5.0e-4 | passed | P03 |
| 30 x 1.5 | local_z750_750_w187.5, level 2 | 28 | 1.3e-11 | 3.6e-5 | 1.2e-3 | passed | P02, P06 |
| 40 x 2.0 | global, level 1 | 35 | 7.9e-11 | **1.6e-3** | 8.7e-4 | accepted by Hunter with one written exception (below) | P04, P05 (after the noise fix below) |

191 solves had a residual between 1e-10 and 1.9e-10 and were accepted by the existing second test (backward error at most 5.2e-18, allowed 1e-13).

## 40 x 2.0: what did not pass

C4 compares the table from two fit rings. 6 of 100,244 judged values are over 1e-3: order 4, A0 to S0, at 23.33, 23.89, 24.44, 25.00, 25.56 and 26.11 kHz (1.62e-3 down to 1.01e-3). These values are 1.05e-3 to 1.49e-3 of the largest value at their frequency; below 1e-3 they would not be judged. Against the largest value the two rings differ by at most 1.7e-6 there, and by at most 5.2e-6 anywhere (limit 1e-4, passed). All other checks passed, the sign of A0 too. The stored sharp 40 x 2.0 table has C4 = 8.8e-4 on record, for 50,155 values (half of the frequencies).

**Exception, accepted by Hunter on 29 Dec 2026 AFTER seeing the result:** these 6 values (order 4, A0 to S0, 23-26 kHz, up to 0.16 % instead of 0.1 %). The limit stays the same for everything else; the code accepts exactly these 6 values and no other. The exception is in the table, in P04, in PROOF.json and in the README of the plates.

## Noise fix in the 40 x 2.0 table (P04, P05), accepted by Hunter AFTER seeing the result

What: in this table only, values below 1e-9 of the largest value at the same frequency are zero (106,748 of 254,205 values; every other value is identical). Checks and limits are unchanged. Result: **P05 passes with 0.19 % before the first arrival, P04 with 0.16 %.** Written in the table, both plates, PROOF.json and the README. The original table and the first P04 are in `~/real_plate_rounded_corners_before_noise_fix`. Why, and how it was found:

The existing check of the plates allows at most 0.5 % of a signal before the first possible arrival. Before the fix P05 had 0.69 % (P7 to P5, 100 kHz; 4 signals over the limit), its sharp version 0.22 %. P04 passed with 0.29 % (sharp 0.16 %). The plates without this hole did not get worse.

Tests (P05 built again with parts of the table exchanged, nothing kept):

| Rounded part, the rest sharp | Before the first arrival |
|---|---|
| only 30 x 1.5 | 0.21 % |
| only 40 x 2.0 | 0.69 % |
| of 40 x 2.0 only orders 4-5 (with the accepted 6 values) | 0.22 % |
| of 40 x 2.0 only order 15 | 0.69 % |
| of 40 x 2.0 only orders 12-15, S0-S0, S0-SH0, SH0-SH0 | 0.69 % |
| of 40 x 2.0 every other group of orders | 0.22-0.25 % |

Cause: values of S0 at high orders that are almost zero. At 85-130 kHz, orders 12-15, S0 to S0 is about 1e-12 of the largest value (sharp 1e-13) and jumps from frequency to frequency, so it is rounding noise of the calculation. The plate calculation multiplies high orders of S0 at low frequencies by very large factors.

Test of a remedy: values of the 40 x 2.0 table below a floor (times the largest value at that frequency) set to zero.

| Floor | P05 | P04 |
|---|---|---|
| none | 0.69 %, refused | 0.29 % |
| 1e-11, 1e-10, 1e-9, 1e-8 | 0.19 % each, passes | 0.16 % (1e-10, 1e-9) |

With 1e-9 (the size below which the present method already leaves out whole orders) the final signals change at 100 kHz by 0.7 % typically and 2.0 % at most in P05, 0.2 % and 0.6 % in P04; from 150 kHz on by less than 0.07 %. This is a processing step found after seeing the result; Hunter accepted it on 29 Dec 2026 with exactly the floor 1e-9. The refused P05 is kept in `outputs/rounded/refused`, not with the plates.

## Do the sharp dataset tables have this noise, and did it cause refused plates? (only looked at)

The sharp tables have the same kind of noise, but where it matters here (S0 to S0, orders 12-15, 85-130 kHz) it is about ten times smaller in the three sharp tables looked at (4e-14 to 8e-14; rounded 40 x 2.0: 1e-12). It is not the reason in the plates tested: 6 of the 69 refused plates of the groups A to D, spread over the list, were calculated again in memory with the same floor. All 6 stay above 0.5 %.

| Plate | On record | With noise removed |
|---|---|---|
| A E0129 | 0.543 % | 0.546 % |
| A E0426 | 0.728 % | 0.721 % |
| B E0539 | 0.553 % | 0.553 % |
| C E0766 | 0.598 % | 0.609 % |
| D E1525 | 0.509 % | 0.517 % |
| D E1603 | 0.825 % | 0.826 % |

The first two were also calculated without the floor and gave the values on record. No dataset file was written. The cause of these refusals was not looked for.

## Sharp against rounded: hole signal, 0-400 us, everything else identical

Largest change: pairs with at least 10 % of the strength of the strongest pair. Weak: the pairs below that, largest difference in % of the strongest pair. Timing in periods; "all" = the five plates. Every receiver: `per_receiver.csv`, every pair: `every_pair.csv`, both in `research-results/dsm/rounded` and in the plates' folder (absolute differences in volt too).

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
| P04 | 100 | 6.5 | 11.2 | -0.3 (-4.0 to 3.8) | -0.0120 to 0.0012 | 0 | - |
| P04 | 150 | 6.5 | 12.2 | 0.3 (-3.5 to 1.9) | -0.0124 to -0.0015 | 0 | - |
| P04 | 200 | 7.8 | 13.8 | 0.8 (-2.0 to 3.5) | -0.0153 to 0.0015 | 0 | - |
| P04 | 250 | 8.6 | 14.1 | -0.1 (-3.3 to 1.6) | -0.0143 to 0.0058 | 0 | - |
| P04 | 300 | 10.3 | 16.1 | -1.0 (-3.2 to 1.2) | -0.0139 to 0.0009 | 0 | - |
| P05 | 100 | 6.3 | 12.1 | -0.7 (-4.9 to 2.1) | -0.0115 to -0.0005 | 2 | 0.79 |
| P05 | 150 | 4.6 | 12.2 | 0.8 (-1.8 to 2.7) | -0.0108 to -0.0017 | 0 | - |
| P05 | 200 | 6.4 | 12.5 | 1.4 (-3.9 to 3.1) | -0.0128 to 0.0011 | 0 | - |
| P05 | 250 | 7.5 | 15.5 | 1.1 (-5.0 to 3.3) | -0.0172 to 0.0021 | 0 | - |
| P05 | 300 | 9.4 | 15.5 | -0.5 (-3.5 to 3.5) | -0.0113 to 0.0015 | 0 | - |
| P06 | 100 | 3.5 | 7.8 | -0.0 (-3.9 to 1.4) | -0.0062 to 0.0008 | 2 | 0.64 |
| P06 | 150 | 3.4 | 6.5 | 0.5 (-2.5 to 1.8) | -0.0066 to -0.0005 | 0 | - |
| P06 | 200 | 4.8 | 11.5 | 0.9 (-3.9 to 3.9) | -0.0089 to -0.0023 | 0 | - |
| P06 | 250 | 6.0 | 9.1 | 0.7 (-1.9 to 4.5) | -0.0090 to -0.0015 | 0 | - |
| P06 | 300 | 7.2 | 10.7 | -0.1 (-2.8 to 3.0) | -0.0089 to -0.0003 | 0 | - |
| all | 100 | 3.9 | 12.1 | -0.5 (-4.9 to 3.8) | -0.0120 to 0.0012 | 32 | 0.79 |
| all | 150 | 4.1 | 12.2 | 0.2 (-3.7 to 4.0) | -0.0124 to 0.0011 | 10 | 0.90 |
| all | 200 | 5.2 | 13.8 | 0.7 (-3.9 to 3.9) | -0.0153 to 0.0015 | 4 | 0.75 |
| all | 250 | 6.8 | 15.5 | -0.1 (-5.0 to 4.9) | -0.0172 to 0.0058 | 2 | 0.54 |
| all | 300 | 7.7 | 16.1 | -0.9 (-5.1 to 3.5) | -0.0139 to 0.0029 | 0 | - |

Earlier study (30 x 1.5, largest entry change of the table at 100 / 150 / 200 / 250 / 300 kHz): 7.0 / 5.3 / 8.8 / 10.5 / 12.0 %. Now: 5.4 / 4.1 / 6.7 / 8.0 / 9.1 %. Same pattern over frequency, about a quarter smaller. The study used other meshes, and the sharp ones are not fully converged there; this is a likely reason, not a tested one.

## Computer

Processor only, at most 12 threads. Lowest free RAM in the full run 13.0 GB, no step ended because of swap. AI time per step in valid windows of one training: 0.346 s with my work paused, 0.352 s with 12 threads, 0.354 s with 6. No comparison was valid in both halves at once, because tests of the AI fell into them.
