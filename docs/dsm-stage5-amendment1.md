# DSM Stage 5, amendment 1: method v2 (smooth map time windows)

Written 2026-12-20 about 18:25 (an earlier version of this line said 18:40 by mistake), after the v1 abs-plate results (commit 0c5dfe5) and before any v2 computation. No limit changes.

## What v1 showed
| test | v1 result | limit | verdict |
|---|---|---|---|
| 5.3 decomposition residual | 3.4 % (35 kHz), median 0.85 % | 1 % | FAIL |
| 5.4b assembled reciprocity | 1.29 % (R↔S, 300 kHz) | 1 % | FAIL |
| 5.7 absorbing edges | 0.487 % / 1.1e-3 periods | 0.5 % / 0.005 | PASS (close to the limit) |
| 5.10 negative controls on 5.7 | all clearly fail | — | PASS |

Diagnosis of 5.3 (`docs/research-results/dsm/stage5/t53_diagnosis.json`): the residual comes from the sharp time cuts of the maps.
- A field cut sharply in time is not a sum of frequency-domain wave solutions, so the fit cannot represent the leaked part.
- Residuals at 21 / 36 / 111 / 333 kHz:

| map record | 21 kHz | 36 kHz | 111 kHz | 333 kHz |
|---|---|---|---|---|
| sharp end (250 µs) | 2.5 % | 3.4 % | 1.5 % | 0.7 % |
| cos² end taper 150–250 µs | 0.4 % | 0.6 % | 0.26 % | 0.12 % |
| early part alone, sharp split at 125 µs | 7.6 % | 4.6 % | 2.5 % | 1.3 % |

- The early and late parts each carry this projection error. The errors cancel only in their sum, but the pairing rule
  (early × all + late × early) does not use the plain sum.

## v2 changes (method only)
1. **Smooth split.**
   - w_E(t) = 1 up to t_s − Δ, then cos² down to 0 at t_s + Δ; w_L = 1 − w_E; Δ = 25 µs.
   - The pairing is still early × all + late × early. What is left out has weight w_L(t1)·w_L(t3), which is non-zero only
     for t1 + t3 > 2(t_s − Δ). So t_s is set to window/2 + Δ:

     | plate | window | t_s |
     |---|---|---|
     | abs | 200 µs | 125 µs |
     | free | 250 µs | 150 µs |
     | Stage 6 | 400 µs | 225 µs |

2. **End taper.**
   - Every map (incident and charge-driven receiver maps) is multiplied by a cos² taper from the window end to the record
     end before its spectrum is taken.
   - This is safe because map content at t > window end can reach a receiver only after the window: the scattered path
     adds the table and the recess → receiver time.
3. **No other change:** same table, order rule, pairing and synthesis route.

## Tests and reporting
- 5.3 v2: the fit residual of the maps as the method uses them (end-tapered, whole record), with the same limit (1 %)
  and the same bin selection.
  - The v1 definition (sharp record) is kept and reported alongside.
- 5.4b, 5.7 and 5.10 are re-run with v2 under the same limits and rules.
- 5.8–5.9 (free plate) and Stage 6 use v2; their v1 numbers are reported too where they are cheap to get.
- Both v1 and v2 results are kept and reported. The v1 verdicts above stand as the record of the pre-registered method.
