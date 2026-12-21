# 5.8b (free plate, recess B, wall correction): the coupled wall iteration diverges. Diagnosis (2026-12-20, ~22:00)

Status: **STOPPED and reported to the user** (rule: solver error / method disagrees with direct simulation).
No limits were changed. All failed outputs are kept.

## Runs (all with method v2, t0 = 300 us, wall tables free_B_B complete: 404 / 404 bins)
| file | Pi (time truncation) placement | result |
|---|---|---|
| `../t58b_v2_run1_preregistered_Pi_on_a_and_b.json` | pre-registered: Pi after every operator (on a = M b and on b) | increments 4e5, 6e13 ... inf; FAIL (inf) |
| `../t58b_v2_run2_Pi_on_b_only.json` | debug: Pi on b only | grows x~60 / iteration to 1e52; FAIL |
| `../t58b_v2_run3_plus_order_mask.json` | debug: + zero orders T never produces after Pi | grows x~60 / iteration; FAIL |
| `../t58b_v2_run4_plus_ringfield_Pi.json` | debug: + Pi on ring-field harmonics H_n(k rho) b_n | grows x~60 / iteration; FAIL |

The debug code changes (runs 2-4) are in `debug_attempts_runs2-4.patch`. They were reverted, so
`examples/dsm_assemble_walls.py` is back to the committed, pre-registered form.

Sanity checks that pass:
- With coupling off, the coupled solver reproduces `dsm_assemble.assemble` exactly (difference 0.0).
- 5.8a (no walls, report only): worst envelope 0.198, phase 0.053 (`../t58a_v2.json`).

## Cause 1: corner wall paths are wrong for S0 / SH0 below about 35 kHz
Spectral radius of T M per bin (B -> walls -> B), by wave block (`wall_lowf_diag.py`):

| bin | f (kHz) | all | A0 only | S0/SH0 only |
|---|---|---|---|---|
| 0 | 21.1 | 72.8 | 0.74 | 72.7 |
| 3 | 24.4 | 113 | 0.74 | 113 |
| 8 | 30.0 | 12.7 | 0.90 | 12.7 |
| 20 | 43.3 | 0.87 | 0.81 | 0.87 |
| 50 | 76.7 | 1.44 | 1.37 | 0.70 |
| 100 | 132 | 1.58 | 1.58 | 0.89 |
| 200 | 243 | 1.28 | 1.25 | 1.12 |
| 380 | 443 | 2.49 | 2.39 | 2.46 |

At 24.4 kHz, bin 3 split by path type (rebuilt):

| paths | rho(T M), S0/SH0 | max abs(T M) | rho(T M), A0 |
|---|---|---|---|
| 18 one-axis | 0.21 | 286 | 0.67 |
| 48 corner | 113 | 4.4e7 | 0.28 |

- A single corner path gives low-order S0/SH0 entries of 277. Example: R + TBTBT, D = 1.42 m.
- All one-axis paths together give at most 1.3.
- The physical size of one path is about |R|^6 sqrt(2/(pi k D)), roughly 0.1.
- The bad values come from the real-angle part of the contour (`wall_path_diag.py`):
  - the integrand reaches 2.3e3 at order 0;
  - plane-wave amplitudes after the 6-edge words reach 1e13 (evanescent mode-converted legs).
- This is the documented corner-path approximation (per-plane-wave edge order, R does not commute). It was checked
  only near bin 200 (0.5-4 % per path). Below about 35 kHz it is not an approximation error; it is garbage.

## Cause 2: the pre-registered Pi on a = M b is unstable
- M b has huge but physically harmless high-order entries at low f, because T removes them.
- A time window on a mixes bins, so those entries leak into bins where T keeps them.

Test (`diverge_mask.py`): ratio of successive increment norms over 12 iterations.

| M used | Pi on a and b (pre-registered) | Pi on b only |
|---|---|---|
| all bins | 4e5, 1.5e8, ... (diverges) | 6, 38, 59, ... (diverges) |
| zeroed below 36 kHz | 97, 5e4, ... (diverges) | 0.49, 0.72, 0.35, ... 0.83 |
| zeroed below 43 kHz | 0.5, 60, ... (diverges) | 0.49 ... 0.83 |
| A0 initial type only | 0.39, 0.40, 0.28, ... 0.59 | n/a |

With the low bins removed and Pi on b only, the increments shrink. But the ratio creeps up towards 0.8 and does not
vanish after the about 7 bounces that fit in 300 us. So the operator is not causal enough to be nilpotent, and a
residual leak is amplified by rho(T M) > 1 at a single frequency. That rho > 1 is expected in a lossless closed plate:
a time-truncated lattice sum is large near resonances.

## Affected work
- 5.8b and 5.9 (free plate) cannot be run until this is fixed.
- 5.10 controls on 5.8b also wait.
- Stage 6 uses the same wall machinery and would be affected the same way.
- Earlier results are not affected: Stage 5 abs has no walls, and the 5.3-5.7 and 5.10 abs results stand.
