# DSM Stage 5 results (method tests)

Protocol: `docs/dsm-stage5-protocol.md` (limits fixed before any run). Amendment 1 (method v2, before any v2 run):
`docs/dsm-stage5-amendment1.md`. Raw results: `docs/research-results/dsm/stage5/` (`*_v2.json` = method v2).

## Runs (local RTX 3060 Ti, dataset profile)
| run | DOFs | steps | wall | peak RSS / GPU | max residual | stable |
|---|---|---|---|---|---|---|
| abs healthy T, R, S (maps) | 18.0 M | 54,208 (250 µs) | 10.6–10.7 min each | 3.0–3.3 GB / 4.0 GB | ≤ 5.9e-16 | yes |
| abs single T (recess C) | | | 12.2 min (queue) | | | |
| free healthy T, R, S (maps) | 15.6 M | 65,050 (300 µs) | 11.8–11.9 min each | 2.5–2.8 GB | ≤ 6.3e-16 | yes |
| free single T (B), two T (A + B) | | | 13.3 / 13.1 min (queue) | | | |

## Results
| # | test | limit | v1 (pre-registered method) | v2 (amendment 1) |
|---|---|---|---|---|
| 5.1a | wavenumbers vs Rayleigh–Lamb / SH | 1e-3 | 8.7e-6 PASS | (method-independent) |
| 5.1b | pairing constant | 1e-3 | 2.3e-4 PASS | — |
| 5.2 | synthetic decomposition (coefficients / field) | 1e-3 | 2.0e-5 / 4.2e-5 PASS (after recorded fixes: run 1 6.5e6 FAIL, run 2 1.2e-2 FAIL) | — |
| 5.3 | decomposition vs map, residual | 1e-2 | **3.4e-2 FAIL** (35 kHz; median 8.5e-3) | 9.7e-3 PASS (21 kHz; median 9e-5) |
| 5.4a | healthy reciprocity, direct runs | 1e-3 / 1e-3 | 1.4e-6 / 2.5e-7 PASS | — |
| 5.4b | assembled reciprocity, protocol quantity V^sc_m(a) q_m | 1e-2 / 0.005 | **1.29e-2 FAIL** | **1.29e-2 FAIL** |
| 5.4b-fix | assembled reciprocity, pure scattered transfer P(b, g_m) q_m (definition fix, below) | 1e-2 / 0.005 | 4.5e-4 / 6.0e-5 PASS | 3.4e-5 / 4.8e-6 PASS |
| 5.5 | zero table | bitwise | PASS | PASS |
| 5.6a | synthesis round trip | 1e-12 | 6.1e-16 PASS | — |
| 5.6b | assembled route vs direct v3 route, same record (report) | — | 1.3e-2 (50 kHz), 6.2e-3 (100), ≤ 6.6e-4 (150–300) | — |
| 5.6c | 2D-proof reproduction | 1e-6 | 0.0 PASS (first run 0.587 FAIL: DC doubled in synth, fixed) | — |
| 5.7 | absorbing edges, single recess, 100–300 kHz | 5e-3 / 0.005 | 4.87e-3 / 1.1e-3 PASS | 4.87e-3 / 1.1e-3 PASS |
| 5.10 (abs) | negative controls on 5.7 | clearly fail | all 4 clearly fail | all 4 clearly fail |
| 5.11 | independence audit | clean | PASS | — |

### 5.7 per row (v2; envelope / phase in periods)
| rx | 50* | 100 | 150 | 200 | 250 | 270 | 285 | 300 kHz |
|---|---|---|---|---|---|---|---|---|
| R | 8.4e-4 / 3.0e-4 | 4.3e-3 / 6.8e-4 | 2.7e-3 / 4.9e-4 | 4.9e-3 / 1.0e-3 | 4.2e-3 / 1.0e-3 | 3.7e-3 / 9.9e-4 | 4.0e-3 / 1.0e-3 | 4.6e-3 / 1.1e-3 |
| S | 7.8e-4 / 2.0e-4 | 1.5e-3 / 4.1e-4 | 3.4e-3 / 6.9e-4 | 3.7e-3 / 6.6e-4 | 3.4e-3 / 7.0e-4 | 3.0e-3 / 7.0e-4 | 2.9e-3 / 6.8e-4 | 3.1e-3 / 7.3e-4 |

\* reported, not judged (pre-registered: absorber reflection).

The envelope error is 0.3–0.5 % in every judged row. That level is about the table-vs-3D corner-meshing difference expected
from check (b) (≈ 0.6 %). The two directions of the same assembly agree to 3e-5 (5.4b-fix), so the error is shared by both
directions, not noise.

### 5.10 negative controls (abs, v2)
| control | worst envelope | worst phase | median row / limit | verdict |
|---|---|---|---|---|
| table × 1.1 | 0.101 | 1.1e-3 | 19.9 | clearly fails |
| table × (−1) | 4.9e-3 | 0.4997 | 99.9 | clearly fails |
| shifted 10 mm (Cs) | 0.723 | 0.412 | 116.7 | clearly fails |
| wrong transmitter | 1.96 | 0.382 | 168.3 | clearly fails |

### Problems and fixes
- **5.3 (v1 FAIL).** The sharp end of the map record leaks spectrum that no frequency-domain wave field can represent
  (diagnosis: `t53_diagnosis.json`). Method v2 tapers the maps after the window end and splits early/late smoothly.
  Pre-registered in amendment 1 before any v2 run. 5.7 is unchanged by v2 (the leaked parts cancel in the pairing),
  while 5.4b-fix improves 13×.
- **5.4b (FAIL in both).** The protocol quantity V^sc_m(a)·q_m is not reciprocal in exact physics.
  - V^sc contains −V_m^h(a) ⊛ P(b^(a), g_a). That term is set by the scattered charge of the voltage-driven transmitter a
    in its own run, and becoming the transmitter swaps it for P(b^(m), g_m).
  - Only the charge-to-open-voltage transfer H^sc_ma = H^sc_am is symmetric. It is the pure scattered transfer
    P(b^(a), g_m) ⊛ q_a^{-1}, so P(b^(a), g_m) ⊛ q_m is the symmetric product.
  - The fixed definition passes at 4.5e-4 (v1) and 3.4e-5 (v2). The original FAIL results are kept (`t54b.json`,
    `t54b_v2.json`).
- **5.6b** (test script): the first run had a DFT scaling bug (results kept in `t56b_run1_scalebug.json`).

(free-plate results 5.8a, 5.8b, 5.9, 5.10: below, when run)

## Free plate (v2)
- 5.8a (no wall correction, report only): worst envelope 0.198, phase 0.053 periods (`t58a_v2.json`).
- 5.8b (wall correction): **FAIL. The coupled wall iteration diverges.**
  - STOPPED and reported to the user; diagnosis in `docs/research-results/dsm/stage5/t58b_diag/README.md`.
  - Causes:
    1. corner S0/SH0 wall paths are wrong below about 35 kHz;
    2. the pre-registered time truncation on a = M b is unstable.
  - The four runs are kept (run 1 is pre-registered; runs 2-4 are debug variants, reverted).
- 5.9 and 5.10 (free): not run (they depend on 5.8b).
