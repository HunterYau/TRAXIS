# User-requested fixed-step PZT comparison

The stopped run and its artifacts remain unchanged. The replacement is a separate prepared folder, `outputs/simulation-runs/optimized-pzt-fixed-step-001`, based on `configs/optimized-pzt-fixed-step.json`.

| Order | PZT radial/angular/thickness mesh | Coarse step | Fine step | Coarse steps |
|---|---|---|---|---:|
| 1 | 6/64/1 | 9.4 ns | 4.7 ns | 37,234 |
| 2 | 8/64/1 | 9.4 ns | 4.7 ns | 37,234 |

Each row is one broadband propagation, reconstructed at 50, 100, 150, 200, 250 and 300 kHz. Both physical receiver voltages and their S0-related/A0-related combinations retain the existing waveform, envelope, wiggle, Pearson and arrival metrics/plots. Geometry, materials, attachment, locally refined aluminum, Q2 PZTs, consistent mass, interface transfer, FP64 arithmetic, excitation and the LTS recurrence are unchanged. The constants are the original stored 9.4e-9 and 4.7e-9 seconds, not a newly rounded or automatically chosen pair.

Full-system stability screening and temporal verification are explicitly disabled at the user's request. No assembled stability bound or iterative full-system eigenscreen is requested, and no smaller-step simulation is scheduled. Existing operator/component initialization still computes its descriptive local element metadata; it cannot change these requested steps or gate them on a stability result. Memory/resource guards, array/precision checks, finite-data error detection, checkpointing and result hashes are retained.

The completion receipt is `fixed-step.json`, not `converged.json`. `stability.json` records `checked: false` and `accepted: null`; no successful stability result is fabricated. Output status and spatial summaries state that stability and temporal accuracy are unverified. Reported percentages are mesh differences at this time-step pair; a small difference alone does not establish spatial convergence independently of temporal error.

The verified-convergence workflow remains selectable with `--settings configs/optimized-pzt-convergence.json`. Its stability criteria and temporal checks are unchanged. The new fixed-step mode permits only the existing LTS2 profiles and rejects extra temporal levels, inconsistent step pairs or experimental fourth-order methods. Those methods still require the separate verified workflow.

The changed scheduler was checked with small mocked integrations: exactly one propagation for each mesh, no call to the stability screener or temporal-acceptance routine, the exact requested step pair, all six frequencies/four comparison channels, correct unchecked labels and reuse of completed results. Tests also retain the checked workflow's refusal to propagate an unverified step.

The prepared source snapshot and stopped run are not interchangeable. A future upload must use the new isolated package/plan; the old plan is not edited to resume with different settings. This change does not restart a simulation, upload code, change a pod or interrupt the download watcher for the old run.
