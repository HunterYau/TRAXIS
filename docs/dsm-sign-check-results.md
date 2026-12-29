# Signs of S0 and A0 in the 21 stored sharp tables (2026-12-28)

All 21 tables match the stored position data at all 807 frequencies. Only tables were read, no plates and no test results. Method and limits: `examples/dsm_sign_check.py`.

| Size (mm) | Used for | Raw A0 sign reversed at | Raw S0 sign reversed at | Right after the correction |
|---|---|---|---|---|
| 20 x 0.75 | training | 807 of 807 | 0 | yes |
| 20 x 1.1 | training | 807 of 807 | 0 | yes |
| 20 x 1.5 | training | 807 of 807 | 0 | yes |
| 20 x 2 | training | 0 of 807 | 0 | yes |
| 22.5 x 1.75 | training | 0 of 807 | 0 | yes |
| 25 x 1.4 | training | 807 of 807 | 0 | yes |
| 30 x 0.75 | training | 807 of 807 | 0 | yes |
| 30 x 1.1 | training | 807 of 807 | 0 | yes |
| 30 x 1.5 | training | 807 of 807 | 0 | yes |
| 30 x 1.75 | training | 0 of 807 | 0 | yes |
| 30 x 2 | training | 0 of 807 | 0 | yes |
| 35 x 1.4 | training | 807 of 807 | 0 | yes |
| 37.5 x 1.75 | training | 0 of 807 | 0 | yes |
| 40 x 0.75 | training | 807 of 807 | 0 | yes |
| 40 x 1.1 | training | 807 of 807 | 0 | yes |
| 40 x 1.5 | training | 807 of 807 | 0 | yes |
| 40 x 2 | training | 0 of 807 | 0 | yes |
| 25 x 1 | unseen sizes | 807 of 807 | 0 | yes |
| 25 x 1.75 | unseen sizes | 0 of 807 | 0 | yes |
| 35 x 1 | unseen sizes | 807 of 807 | 0 | yes |
| 35 x 1.75 | unseen sizes | 0 of 807 | 0 | yes |

Stored position tables (4 grid positions): right (no sign change between neighbouring frequencies; stored rows times fresh waves = +1 at 21.1, 245.0 and 468.9 kHz).

The raw count is that of the mode calculation on this computer. For 20 x 0.75, 20 x 1.5, 30 x 0.75, 30 x 1.5, 30 x 2.0, 40 x 0.75, 40 x 1.5 and 40 x 2.0 the raw orders of the old computer are not here; their stored (corrected) tables were tested directly.

Limit changed after the first result: table against raw orders from 1e-9 to the project's 1e-5, because 20 x 2.0 (stored: old computer, raw orders: made again here) differs by 3.5e-9. No sign test was changed.

## Rule of Hunter for this check (28 Dec 2026, 22:52), committed before anything was judged with it

The table above was finished before this rule was written; all 21 sizes are judged again with it, value by value.

Each stored table, after the correction, is compared with the recalculated one and with the convention of the position data. Only values that are at least 0.1 % of the largest value at that frequency count.

- Same sign, relative difference up to 1e-5: OK.
- Same sign, 1e-5 to 1 %: OK, continue, listed in the report.
- Same sign, more than 1 %: not a sign error. Checked a second way. If it stays: `SIGN_PROBLEM.txt`, which says clearly that it is a size difference and not a sign.
- Opposite sign: checked a second way. If it stays: `SIGN_PROBLEM.txt` with the size, the frequencies and how many values are affected.
- Only opposite signs or confirmed differences over 1 % may cause `SIGN_PROBLEM.txt`. A programming error or a missing file is not a sign problem: it is fixed and the check is repeated.
- `SIGN_OK.txt` when all 21 sizes and the position data are OK, with the largest difference of each size.
- A wrong sign does not stop the calculation of the rounded tables (the sign is corrected afterwards, the raw results are kept). Only the comparison and the plates wait until it is solved. The AI training is never stopped.

How it is applied (fixed at the same time): values are complex, so "same sign" means that the real part of new/stored is positive; relative difference is |new - stored| / |stored|. Recalculated means: 13 sizes whose raw orders are here: raw orders times the sign factors calculated now, all orders, all 807 frequencies. The other 8 sizes: a fresh calculation of order 1, split and corrected now, all 807 frequencies (a wrong mode sign turns the same entries in every order). Convention: the surface displacements of the corrected modes of the table mesh against the modes of the position data, all 807 frequencies, same limits.
