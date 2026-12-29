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

### Result with this rule (28 Dec 2026, 23:04): all 21 sizes and the position data OK

```
All 21 sizes and the stored position data have the right signs of S0 and A0 at all 807 frequencies. No opposite sign, no difference over 1 %.
Only values of at least 0.1 % of the largest one at the same frequency count. "listed" means: same sign, largest difference between 1e-5 and 1 %, which is OK.

size mm      used for   raw A0 reversed  values      recalculated: largest diff.   convention: largest diff.   compared with
20 x 0.75    training   807 of 807       7249        5.2e-10                       2.7e-04 (listed)            fresh calculation of order 1, split and corrected now
20 x 1.1     training   807 of 807       61800       1.4e-16                       2.8e-04 (listed)            raw orders times factors calculated now, all orders
20 x 1.5     training   807 of 807       7263        1.5e-10                       3.0e-04 (listed)            fresh calculation of order 1, split and corrected now
20 x 2       training   0 of 807         63439       1.6e-09                       2.8e-04 (listed)            raw orders times factors calculated now, all orders
22.5 x 1.75  training   0 of 807         67949       1.4e-16                       3.0e-04 (listed)            raw orders times factors calculated now, all orders
25 x 1.4     training   807 of 807       71601       1.4e-16                       2.9e-04 (listed)            raw orders times factors calculated now, all orders
30 x 0.75    training   807 of 807       7227        1.6e-10                       2.7e-04 (listed)            fresh calculation of order 1, split and corrected now
30 x 1.1     training   807 of 807       79648       1.4e-16                       2.8e-04 (listed)            raw orders times factors calculated now, all orders
30 x 1.5     training   807 of 807       7257        5.2e-11                       3.0e-04 (listed)            fresh calculation of order 1, split and corrected now
30 x 1.75    training   0 of 807         82104       1.4e-16                       3.0e-04 (listed)            raw orders times factors calculated now, all orders
30 x 2       training   0 of 807         7257        1.5e-10                       2.8e-04 (listed)            fresh calculation of order 1, split and corrected now
35 x 1.4     training   807 of 807       89536       1.4e-16                       2.9e-04 (listed)            raw orders times factors calculated now, all orders
37.5 x 1.75  training   0 of 807         95510       1.4e-16                       3.0e-04 (listed)            raw orders times factors calculated now, all orders
40 x 0.75    training   807 of 807       7228        1.5e-10                       2.7e-04 (listed)            fresh calculation of order 1, split and corrected now
40 x 1.1     training   807 of 807       97165       1.4e-16                       2.8e-04 (listed)            raw orders times factors calculated now, all orders
40 x 1.5     training   807 of 807       7253        1.1e-09                       3.0e-04 (listed)            fresh calculation of order 1, split and corrected now
40 x 2       training   0 of 807         7261        9.0e-11                       2.8e-04 (listed)            fresh calculation of order 1, split and corrected now
25 x 1       unseen     807 of 807       70604       1.4e-16                       2.7e-04 (listed)            raw orders times factors calculated now, all orders
25 x 1.75    unseen     0 of 807         72531       1.4e-16                       3.0e-04 (listed)            raw orders times factors calculated now, all orders
35 x 1       unseen     807 of 807       87963       1.4e-16                       2.7e-04 (listed)            raw orders times factors calculated now, all orders
35 x 1.75    unseen     0 of 807         91173       1.4e-16                       3.0e-04 (listed)            raw orders times factors calculated now, all orders

Stored position data (4 grid positions): no sign turned between neighbouring frequencies, all 807; stored rows times freshly calculated waves = +1 at 21.1, 245.0 and 468.9 kHz, largest difference 1.1e-06.
"convention" compares the surface displacements of the waves in the mesh of each table, after the correction, with those of the position data.
Only tables were read, no plates and no test results. Rule and details: TRAXIS-rounded/docs/dsm-sign-check-results.md
```
