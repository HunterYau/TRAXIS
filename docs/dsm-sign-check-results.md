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
