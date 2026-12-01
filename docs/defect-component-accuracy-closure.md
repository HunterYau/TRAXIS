# Component accuracy closure for receiver-voltage measurements

**The localized 2.42% PZT strain change is not consequential for the verified
voltage measurements at the existing 1% requirement. Close the component-level,
measurement-focused accuracy investigation and use the frozen configuration
below for subsequent computational optimization.**

The finer edge control changes complex defect-induced voltage by at most
**0.12672%** across 50–300 kHz and both S0/A0 incident profiles. A stricter
charge-weighted diagnostic, which removes reliance on cancellation between
spatial regions or strain components, is at most **0.17040%**. No additional
mesh refinement is justified by these intended observables.

This closes the measurement-relevance question left open in
[the preceding investigation](defect-resolution-transfer.md). Its numerical
results and historical open-status records are preserved. Local peak strain
and stress are **not** certified to 1%; they are different observables.

## Evidence used

Only existing saved fields and scalar results were analyzed. There were no new
mechanical solves, full-plate simulations, shortened full-plate simulations,
or RunPod operations. The analysis used about 151 MiB peak process memory.

The direct control is the exact control responsible for the reported strain
discrepancy:

- Coarser: `quarter-edge3-angular3-deep4`.
- Finer: `quarter-edge4-angular3-deep4`.
- Fixed material tensors, prescribed incident profiles, physical geometry,
  electrode conditions, consistent mass and FP64 precision.
- The refinement changes radial rim grading and near-interface aluminum/PZT
  thickness resolution. Both intact and recessed responses were previously
  solved with full electromechanical feedback, at all six frequencies.

The 2.42% figure is a volume-L2 change in the voltage-producing even strain
projection, not a measured peak-point strain error.

The intended defect measurement is the **complex difference**
`DeltaV = V_recessed - V_intact`. Its relative error is divided by its own
reference magnitude, not the larger intact voltage. Neither gain fitting nor
phase adjustment is used.

## Measured effect of the edge refinement

| Frequency | S0 defect-voltage change | A0 defect-voltage change | Worst componentwise unsigned diagnostic |
|---:|---:|---:|---:|
| 50 kHz | 0.07874% | 0.07746% | 0.11940% |
| 100 kHz | 0.08027% | 0.07854% | 0.12172% |
| 150 kHz | 0.08311% | 0.08047% | 0.12603% |
| 200 kHz | 0.08782% | 0.08327% | 0.13323% |
| 250 kHz | 0.09547% | 0.08696% | 0.14529% |
| 300 kHz | 0.10229% | 0.12672% | 0.17040% |

Intact and recessed total voltages change by at most **0.09985%** and
**0.25279%**, respectively. The largest absolute defect-voltage change is
**22.840 microvolts**; its relative error is 0.10229% for 300-kHz S0.
For the most sensitive relative case, 300-kHz A0, the absolute change is
1.235 microvolts. The complex phase difference is zero in this symmetric,
lossless fixture. That is not a claim about phase in a different experiment.

These controls retain all contributions from the contact edge. The refined
results are complete coupled solutions, so the assessment includes changes
to mechanical feedback, not merely an electrical calculation on an unchanged
displacement field.

## Why a 2.42% strain change has such a small measurement effect

The strain norm measures all deformation components locally. The electrode
voltage is a different, weighted integral. For this homogeneous extruded PZT,
with diagonal permittivity and z-directed poling, its electrode influence
potential is `psi=z/t`. The exact observation identity is

```
V = Q_mechanical / C
Q_mechanical = integral sum_j (e_3j/t) strain_j dVolume
C = eps_33 Volume / t^2.
```

`psi` is an influence function, not an assumption that the actual potential
has no internal variation. The coupled solves retain that variation. The
mechanical source charge is balanced by `C V`; net free charge on the connected
open electrode is zero.

For the actual two-grid refinement difference, define
`deltaDeltaStrain = (strain_defect - strain_intact)_coarse
                  - (strain_defect - strain_intact)_fine`. Then

```
deltaDeltaV = integral sum_j (e_3j/t) deltaDeltaStrain_j dVolume / C

abs(deltaDeltaV)
  <= integral sum_j abs((e_3j/t) deltaDeltaStrain_j) dVolume / C.
```

The computed right-hand side is the unsigned diagnostic in the table. It
does not need cancellation across different strain components or different
spatial regions to remain below 1%. Its maximum changes by only **0.000195
percentage points** between four- and six-point diagnostic Gauss integration.
This quadrature-estimated inequality concerns the **saved refinement change**;
it is not a certified continuum-error bound on unknown, arbitrary changes.

Independent volume integration reconstructs the saved coupled voltages within
**9.22e-10%**, confirming the influence weighting, units and normalization.
The full capacitance is 73.155632 pF and is unchanged by refinement. Geometry
and electrical sensitivity were not tuned to obtain agreement.

The earlier localization showed that 99.57% of the **squared strain
discrepancy** at 300-kHz A0 lies in a rim/base region occupying 0.120% of the
PZT volume. In the voltage observation, the actual signed contribution of
that region to the defect-voltage discrepancy is at most **0.00752%** across
the band. Even its unsigned spatial-density diagnostic stays below **0.03553%**.
The small volume alone was not used as evidence of harmlessness; the charge
projection and measured coupled voltages were evaluated explicitly.

Several shear-strain errors do not couple directly to the normal electrode
observation for this material. They can still matter mechanically; that
feedback is already included in the saved coupled solutions. Much of the
remaining error is also common to intact and recessed states. Its cancellation
in their difference is part of the intended measurement, not a fitted
correction or a removed piece of the model.

## Decision and frozen optimization reference

No consequential numerical or physical deficiency is identified **within this
fixed component model and these intended voltage observables**. The prior
broader reference checks remain below 1%: at most **0.303%** total voltage and
**0.505%** defect-induced voltage. The dedicated edge check passes with a
substantial margin. No further edge refinement is required for this goal.

The canonical reference is
[component-optimization-reference.json](../configs/research/component-optimization-reference.json):

| Item | Frozen value |
|---|---|
| Case | `defect-floor2p5um-deep16-angular4` |
| Configuration | `configs/research/defect-component-accuracy.json`, unchanged |
| Spatial basis | Three-dimensional Q2 mechanics and PZT electrical potential |
| Circumference/core | 32 circumferential cells; each original core patch 4 x 4 |
| Radial resolution | Six graded annular intervals, with matching graded aluminum |
| PZT thickness, mm | `[0,0.0025,0.01,0.04,0.1,0.2]` |
| Aluminum | Existing near-interface grading, 16 bulk intervals, floor +/-2.5 micrometers |
| Mass/quadrature/precision | Full consistent mass; six-point Gauss; FP64/complex128 |
| Measurements | Raw complex intact, recessed and defect-difference voltage at all six frequencies and S0/A0 |

The registry freezes the configuration hash, all 12 complex measurement pairs,
and hashes for 56 field/scalar/mesh/configuration archives, including both
symmetry parities. The data are the pre-optimization reference; future code
must not silently replace them with its own outputs. Raw archives remain in
`outputs/defect-resolution-transfer/run-001/` and must be transferred separately
when field-level benchmarking on another computer requires them.

Subsequent component optimization should preserve the entire edge region,
coupling, physical coefficients, input/receiver definitions and precision.
Exact methods retain the existing FP64 numerical-equivalence checks.
Approximations require their own justified optimization error budget rather
than spending the full 1% spatial allowance a second time. Always compare
`DeltaV` as well as the larger total voltages.

## Scope retained after closure

This is a measurement-specific engineering convergence decision. The edge
control uses angular-three/bulk-four backgrounds; the separate primary
reference tests examine the higher angular/bulk meshes. These checks are not
a uniform bound on all mesh interactions, continuously varying frequencies,
or arbitrary geometries.

Local peak strain/stress and bond-failure predictions remain outside the
verified observable set. A future task targeting them would reopen the
appropriate refinement/physical-geometry investigation. No edge clipping,
stress cap, softened bond, altered material, or phase/gain correction has been
introduced here.

Production non-nested mapping, actual mesh transitions, transient stability
and temporal accuracy retain their separate transfer gates. The fixture is
one symmetric PZT and one concentric recess on a 6-mm component, with the
existing ideal bond and electrical conditions. This closure does not certify
an arbitrary full plate or the user's experimental hardware. Production
settings and every existing implementation are unchanged.

## Evidence and reproduction

[Machine-readable evidence](evidence/defect-edge-voltage-impact.json) preserves
the full per-frequency results, regional charge contributions, input hashes,
quadrature confirmation and hashes of all 1,124 pre-existing tracked files.
The raw new analysis is in `outputs/defect-edge-measurement-impact/run-001/`.

`examples.defect_edge_voltage_impact` performs saved-field postprocessing.
`--quadrature 4` and `--quadrature 6` provide the diagnostic confirmation.
`--establish-reference` freezes a new reference only after the original
requirement passes, and refuses to overwrite an existing frozen registry.

Four new analytical observation tests passed: uniform normal-strain voltage
and its bound, common-mode cancellation, direct shear insensitivity, and
rejection of complex coefficients rather than silently discarding losses.
They do not replace the existing coupled mechanical verification tests.
