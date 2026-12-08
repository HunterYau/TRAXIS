# Saved-waveform arrival analysis across 50–300 kHz

This is postprocessing of the completed `sab0pq25ygqezk` coarse/fine study.
No simulation, remote operation, source rescaling, fitted delay or fitted phase
was performed. The original result archive remains unchanged.

The original arrival helper rejected the 200–300 kHz calculations because the
five-cycle burst bandwidth extends beyond its deliberately restricted
`f * thickness / cT <= 0.25` analytical reference. The saved signals themselves
are complete. The existing `research_lamb_profile` reference supports the
required range below 0.49 and checks free-surface tractions, the potential
nullspace and the Navier equations. It was reused, not reimplemented.

The analytical basis is the standard isotropic Rayleigh–Lamb reference, e.g.
[Galán-Pinilla et al., 2023](https://doi.org/10.3390/app13031706).
This predicts timing in an infinite, unloaded plate; it does not establish mode
purity in a defective finite plate with bonded PZTs.

`examples/recalculate_defect_arrivals.py` temporarily supplies this reference
to the **unchanged** adaptive packet picker in a standalone analysis process.
The original production dispersion restriction remains intact. The same
0.2-us analysis grid, 25% theoretical timing allowance, reflection gate,
10%-envelope boundaries, noise tests and ambiguity flags remain. No window is
adjusted to improve agreement between the pair of signals.

Across the complete eleven-point bandwidths of all six frequencies and both
modes, the maximum group-velocity change on halving the derivative increment
was `1.545e-7` relative; maximum normalized surface traction residual was
`4.452e-13`; Navier residual was `6.623e-14`. The 50–150 kHz saved percentages
and reliability flags reproduce the original results. Eleven existing
dispersion/arrival tests passed after analysis, checking restoration of the
original helper and its range guard.

| kHz | S0 arrival difference, absolute us | S0 error % | S0 picker localized in both | A0 arrival difference, absolute us | A0 error % | A0 picker localized in both |
| ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 50 | 0.0 | 0.000 | No | 0.8 | 0.816 | Yes |
| 100 | 0.0 | 0.000 | No | 0.6 | 0.759 | Yes |
| 150 | 0.0 | 0.000 | No | 1.4 | 1.968 | Yes |
| 200 | 22.4 | 57.881 | No | 0.8 | 1.182 | No |
| 250 | 0.6 | 1.538 | No | 31.8 | 48.624 | No |
| 300 | 0.0 | 0.000 | Yes | 0.0 | 0.000 | No |

Percentages use the fine mesh's estimated flight time as denominator, as in the
original comparison. They are **not** errors against experimental ground truth.
Unresolved/ambiguous numbers remain estimates, not acceptance passes.

At 50 and 100 kHz, both S0 picks are the 93.4-us search boundary; at 150 kHz,
both are the 81.0-us boundary. Their zeros are misleading equality of clipped
picks. At 300 kHz the localized S0 peaks instead both occupy the 48.0-us sample;
zero at this analysis resolution does not establish exact timing or waveform
equality. The A0 300-kHz zero is unreliable: both selected the early 48.0-us gate
boundary, while the predicted A0 packet peak is approximately 72.72 us. This
does not constitute verified separation of the two modes.

The full JSON retains both picks, gates, flags, theoretical times and waveform
SHA-256 fingerprints. The CSV and text table are stored beside the original
archive, in the separate external-drive folder
`analysis/arrival-range-extension-001`; the reproducible script is copied there.
The existing full-waveform 1% convergence failure is unchanged.

Manual example (choose an unused output folder):

```powershell
python -m examples.recalculate_defect_arrivals --run "E:/TRAXIS Project Outputs/runpod-results/defect-2026-12-07-sab0pq25ygqezk/results" --output outputs/result-analyses/arrival-range-extension-new
```
