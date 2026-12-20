# Diligent benchmark: decision

**Decision: INCONCLUSIVE.** Diligent is not a usable precision reference for TRAXIS. **This is not a pass.** No Diligent comparison enters the accuracy validation of the scattering tables as a pass/fail criterion.

## Reasons

1. **His FE is not converged at the precision we need.**
   - It used a **staircase hole**: cubic elements removed on 1.5 mm in-plane bricks.
   - It had **2 elements through the 5 mm thickness**: eight-node bricks, one element remaining at the 50 % floor.
   - TRAXIS's own corner studies show that a sharp recess converges only at h^1.1. A fillet changes the scattering by several percent. Recess geometry near the D72 cancellation shifts the ratio by tens of percent. A low-order staircase model therefore cannot resolve differences at the 0.3 % level, nor even at the 5 % marker tolerance near minima.
2. **His experiment is under-specified:**
   - the actual recess depth of the machined specimens is unknown;
   - the beam-spreading **normalization** is not given as a reproducible per-point procedure, and the EMAT transfer and calibration are unknown;
   - the **corner radius** of the machined recess is unknown.
3. **No raw data.** No raw FE or EMAT amplitude/phase data or per-hole marker mapping is available. The frequency labels of Figure 5.11 had to be reconstructed.

## Status of earlier comparisons

The earlier Diligent results stay archived as recorded. They are not verdicts on TRAXIS accuracy:
- Stage 1;
- the Figure 5.11 audit (`docs/diligent-figure-511-audit.md`);
- the frequency grid study (`docs/diligent-frequency-grid.md`);
- the D72 sharp refinement (`docs/diligent-d72-sharp-refinement.md`).

The mixed pass/fail counts there reflect the unknowns above as much as the solver.

## What would change the decision

Diligent becomes usable only with documented geometry and processing:
- the original FE or experimental data;
- the specimen depth and corner radius;
- the normalization procedure.

With those, a matched study (same mask, same source and receiver functional) could separate geometry from discretisation.
