# DSM Stage 6: "second hits" on the 500 mm plate (no wall correction): results

Protocol: docs/dsm-stage6-second-hits-protocol.md (pre-registered in 5cab73c). Driver: examples/dsm_stage6_second_hits.py.
Report-only diagnostics, added after the first results: examples/dsm_stage6_second_hits_diag.py. Raw results:
docs/research-results/dsm/stage6/second_hits/. All runs were local; no new direct simulations; no wall builds.

## Data and checks
- **Stage 3 files:** all match the SHA256 manifest.
- **Slice-metric self-test:** passes. The slice metric equals windowed_errors exactly at a = 0, and the slices sum to
  the 400 µs window.
- **Run cost:** the v2 map fits on the 500 mm plate take 6–10 min each, 22 fits plus 10 shifted, all cached in
  outputs/dsm/fits. Once the fits are cached, an assembly takes about 30 s per transmitter.

## Single recess B, P1 and P2 (pre-registered) — no window passes
| window | counted / 112 | passed | worst envelope | worst phase (periods) | median envelope |
|---|---|---|---|---|---|
| [0, 150 µs] | 0 | – | – | – | – |
| [0, 200 µs] | 43 | 12 | 0.099 | 0.014 | 0.022 |
| [0, 250 µs] | 71 | 6 | 0.101 | 0.013 | 0.037 |
| [0, 300 µs] | 97 | 8 | 0.185 | 0.038 | 0.047 |
| [0, 350 µs] | 106 | 3 | 0.277 | 0.074 | 0.069 |
| [0, 400 µs] | 112 | 2 | 0.274 | 0.070 | 0.091 |

| slice | counted | passed | worst envelope | median envelope |
|---|---|---|---|---|
| 0–150 | 34 | 11 | 0.057 | 0.016 |
| 150–200 | 67 | 18 | 0.163 | 0.021 |
| 200–250 | 94 | 14 | 0.149 | 0.041 |
| 250–300 | 106 | 8 | 0.310 | 0.062 |
| 300–350 | 106 | 3 | 0.444 | 0.104 |
| 350–400 | 110 | 1 | 0.763 | 0.135 |

- **Longest clean window: none.**
- The 50 kHz rows count only from 250 µs onwards. Their worst envelope is 0.013 at 250 µs, 0.014 at 300 µs and 0.056 at
  400 µs.
- P1 → P2 and P2 → P1 agree with each other to < 1e-3. Both are built from the transmitters' own maps, with no
  symmetry, so the D4 receiver symmetry is not the cause.

## Timing guard
**Pre-registered guard [0, t2]: vacuous.**
- t2 is 98–168 µs depending on the pair.
- Before t2 the signal holds ≤ 5 % of the full-record energy for every pair, so no row reaches F ≥ 0.10. The guard
  cannot pass or fail; it is recorded as inconclusive.
- The guard rows that were not counted have envelope errors of 0.04–2.5 %, at F ≤ 0.05.

**Residual onset (report only, added after the results):**
- **Measure:** the envelope of the residual (assembled − direct), against the envelope of the signal and against t2.
- **Single:** 51 of the 112 rows have a signal envelope before t2 of at least 10 % of their peak. In those rows the
  residual before t2 is **≤ 0.29 % of the signal envelope**.
- **Onset:** the residual first exceeds 1 % of the signal peak **between 12 and 250 µs after t2 (median 72 µs). It
  never does so before t2.**
- **Examples (300 kHz):**
  - P2 → P6: residual/signal 0.001–0.003 over 80–125 µs; it rises from 130 µs (t2 = 121 µs).
  - P1 → P2: 0.001–0.005 up to 115 µs; it rises from 120 µs (t2 = 115 µs).
- **Conclusion:** the method matches the direct run to 0.1–0.3 % wherever there is signal before the earliest
  possible second hit. The error starts when the second hits can arrive.

**Diagnostic guard [0, t2'] (report only):**
- **Definition:** t2' = PZT legs at the fastest A0/SH0 speed (3132 m/s) + the round trip at the S0 speed.
- **Result:** 22 counted; 9 pass at 0.3–0.4 % (P1 → P4, P2 → P5); 13 fail at 1.2–10 % (P1 ↔ P2, P2 → P6, P1 → P7).
- **Why it fails:** this window does not exclude second hits with an S0 leg. For P2 → P6, the path P2 –S0→ B, round
  trip, B –A0→ P6 arrives at 160 µs, before t2' = 172 µs. The residual onset above settles the question; this
  guard does not.

**Slice-onset flag (pre-registered, weak):** all first failing slices end after t2. As Codex noted, this is nearly
automatic because the first slice ends at 150 µs and t2 < 150 µs for most pairs. The residual onset is the stronger
evidence.

## Negative controls (single B; pre-registered; both clearly fail)
- **Table × 1.1:** 429 counted rows, 0 pass; median 11.0× the limit, minimum 6.1×.
- **B shifted +10 mm in x:** 429 counted rows, 0 pass; median 57×, minimum 6.4×.

## A + B (P1, P2)
**Pre-registered (with the open-plate A ↔ B interaction): invalid.** The interaction series diverges in its first
iteration (increment 4.5e35, then Inf and NaN after 3 iterations), giving NaN signals (two.json).
- **Cause:** the table holds orders up to 34 at every frequency. Above about order 12 at low frequency the entries are
  the table's numerical floor (1e-12 to 1e-13). The Graf translation multiplies them by Hankel functions of order up to
  68 at small kd.
- **Tried (variant `truncate_table`):** zero the orders after the first one below ε × max.
  - With ε = 1e-9 (the same orders nT as the wall work: 11, 13, 14, 18, 26, 33 at the test bins), the series diverges
    after 5 iterations: increments 0.17, 0.03, 0.04, 0.11, 0.35, 0.97.
  - With ε = 1e-7 it converges, but the windowed errors are 15× to 870× the signal.
  - The single-B case is unchanged by the truncation (≤ 3.6e-4 in envelope).
- **Conclusion:** the existing open-plate interaction (G with the table orders) is not usable. It needs proper per-wave
  order limits and a test of its own; Stage 5 test 5.9 was never run. **Not fixed here; that needs your decision.**

**Superposition A + B (report only): no A ↔ B interaction.** Its timing guard also counts the earliest open-plate
A → B path as missing.

| window | counted | passed | worst envelope | median envelope |
|---|---|---|---|---|
| [0, 200 µs] | 43 | 18 | 0.210 | 0.027 |
| [0, 250 µs] | 75 | 6 | 0.527 | 0.055 |
| [0, 300 µs] | 103 | 5 | 0.383 | 0.088 |
| [0, 350 µs] | 111 | 0 | 0.446 | 0.123 |
| [0, 400 µs] | 112 | 0 | 0.581 | 0.151 |

- Before t2 the residual is ≤ 0.38 % of the signal (34 rows with enough signal there).
- The onset is 13–228 µs after t2, never before.

## What a cutoff removes (single B)
**Fraction of the full 450 µs defect − healthy energy after the cutoff:** median [min, max] over the 14 pairs.

| fc | 150 µs | 200 µs | 250 µs | 300 µs | 350 µs | 400 µs |
|---|---|---|---|---|---|---|
| 50 kHz | 1.00 [0.99, 1.00] | 1.00 [0.94, 1.00] | 0.96 [0.80, 1.00] | 0.80 [0.45, 1.00] | 0.65 [0.20, 0.95] | 0.43 [0.03, 0.62] |
| 100 kHz | 1.00 [0.99, 1.00] | 0.98 [0.90, 1.00] | 0.89 [0.18, 1.00] | 0.68 [0.04, 0.97] | 0.44 [0.04, 0.95] | 0.22 [0.03, 0.84] |
| 200 kHz | 1.00 [0.92, 1.00] | 0.93 [0.33, 1.00] | 0.80 [0.12, 0.99] | 0.56 [0.10, 0.96] | 0.45 [0.08, 0.90] | 0.21 [0.05, 0.37] |
| 300 kHz | 0.96 [0.91, 1.00] | 0.88 [0.39, 0.99] | 0.81 [0.25, 0.92] | 0.54 [0.22, 0.77] | 0.40 [0.14, 0.67] | 0.23 [0.09, 0.34] |

**Echo arrivals, rim to rim** (single_*.json → rows[].echoes):
- The first A0 echo, which carries most of the energy, arrives at 100–244 µs at 100 kHz and 85–206 µs at 300 kHz.
- The first A0 echo with one edge bounce arrives 12–30 µs later.
- **The earliest second hit (t2, 98–168 µs) arrives before, or within a burst length of, the first A0 echo for every
  pair.** So no cutoff can keep the main defect echo and exclude the second hits.
- A 150 µs cutoff keeps no pair with enough signal. 200 µs keeps the first echo only for the nearest pairs.

## Other defect positions (estimate, not measured)
- **Delay:** the round trip defect → edge → defect at the fastest S0 speed is Δ = 2 (e − 20 mm) / 5350 m/s, after the
  matching first-echo component. Through A0 at 300 kHz (3106 m/s) it is 2 (e − 20 mm) / 3106 m/s.
- **Strength:** the measured second-hit residual at B (e = 150 mm) peaks at a median 14 % (90th percentile 21 %, max
  39 %) of the signal peak. A rough 2D-spreading scaling from the image source is × √(150 / e).
  - Near a corner (two edges) roughly double this.
  - At e = 45 mm the near field and repeated defect ↔ edge bounces make it larger still; that is not estimated.

| centre → nearest edge e | Δ (S0) | Δ (A0, 300 kHz) | strength vs B | residual peak / signal peak (median, max) |
|---|---|---|---|---|
| 45 mm (Stage 1 rule: rim ≥ 25 mm) | 9 µs | 16 µs | × 1.8 | ~ 26 %, ~ 71 % |
| 50 mm | 11 µs | 19 µs | × 1.7 | ~ 24 %, ~ 68 % |
| 80 mm | 22 µs | 39 µs | × 1.4 | ~ 19 %, ~ 53 % |
| 120 mm | 37 µs | 64 µs | × 1.1 | ~ 16 %, ~ 44 % |
| 150 mm (B, measured) | 49 µs | 84 µs | 1 | 14 %, 39 % |

All of these delays are shorter than a 5-cycle burst at 50 kHz (100 µs), and comparable to it at 300 kHz (17 µs). The
second hits overlap the first echo itself for any defect position on this plate.
