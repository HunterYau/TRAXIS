# Why the contact-region voltages keep changing

Continuation on `research/defect-physics-accuracy` from `446c5f8`.

The investigation separates **unresolved three-dimensional contact and bulk
deformation** from **limitations of a nonmatching node-to-surface bond**. They
interact. Changing the interface formula alone does not resolve the original
voltage sensitivity. A correctly assembled, perfectly continuous shared-node
model also needs adequate radial, angular, exterior and thickness resolution.

All work is in separate research files. Existing solver implementations,
production settings and acceptance thresholds are preserved. Only bounded,
frequency-domain components were used. There were no full-plate simulations,
shortened full-plate simulations, LTS transient runs, or RunPod operations.

## Controlled physical and numerical references

The original comparisons reuse the completed 16 x 12 x 3.175 mm outgoing-port,
y-periodic component from [the preceding study](defect-contact-resolution.md).
All eight PZT bodies remain present; port 0 is driven at 1 V and seven receivers
are open circuit. The original nodal data were reused, without rerunning them.
New controls change only selected contact maps, with every mechanical/electrical
component, mass, geometry and port condition otherwise unchanged.

An additional **6 x 6 x 3.175 mm aluminum coupon** carries one central circular
PZT. The exterior sides receive analytical S0, A0 or SH0 displacement profiles
of 1 nm nominal modal amplitude; top and bottom are otherwise traction free.
S0/A0/SH0 labels identify the incident profile. Receiver voltage includes the
coupled response and mode conversions, rather than an isolated outgoing mode.
This is a bounded verification fixture, with boundary reflections. It is **not**
an infinite-plate propagation experiment or a shortened production simulation.
Its absolute voltages should not be compared with those of the 16 mm fixture.

The circular geometry, elastic/piezoelectric coefficients, and excitation are
fixed during each numerical comparison. Aluminum remains E=68.9 GPa, nu=0.33,
rho=2700 kg/m3. The PZT uses the existing NCE51 profile, radius 0.8 mm, thickness
0.2 mm, ground on the lower electrode, one equipotential open upper electrode,
and insulated lateral electrical boundaries. This is the same synthetic
verification component as before, not the user's STEMINC hardware or an
identified salol bond. No adhesive, damping, gain, loss or electrical loading
parameter was changed to improve a score.

All operators use FP64/complex128, three-dimensional elasticity, full
electrostatics and consistent mass. S0/A0/SH0 and local evanescent deformation
are consequences of those equations, rather than added signal components.

## Independent formulation and coupling controls

`traxis/pzt_contact_coupon_research.py` builds a conforming curved aluminum disk
region beneath the PZT, surrounded by aluminum to the square exterior. PZT and
aluminum interface nodes coincide in the shared-node reference. Refinement
subdivides the same polynomial geometry; it does not progressively change the
contact area or circle approximation.

Four coupling choices are retained:

| Choice | Condition enforced | Important limitation |
|---|---|---|
| Existing nodal tie | PZT lower nodal values equal the sampled aluminum displacement | Does not enforce equality between those points when traces differ |
| Segmented L2 mortar | `Mss u_PZT = Bsm u_Al`, integrated across both element partitions | Weak continuity; multiplier/trace resolution still matters |
| Shared nodes | A single displacement field on the matching interface | Requires matching geometry and resolved fields |
| Reversed nested tie | Every fine aluminum trace node follows the PZT polynomial trace | Exact continuous trace only for the explicitly nested reference meshes; not a drop-in map for a cut Cartesian contact |

Both stiffness and consistent mass use the same full transpose/congruence
mapping, and forces are work adjoints of displacement transfer. No penalty
stiffness is fitted. For nested meshes the reversed tie imposes additional
continuous-trace restrictions relative to the nodal tie. Their static admissible
spaces differ, explaining how point attachment can be effectively more compliant
despite exact discrete work conservation. Dynamic voltage changes do not have a
general stiffness-ordering theorem.

The new voltage solve retains interior electrical potentials explicitly:

```
[ K - omega^2 M    B ] [u  ] = mechanical boundary forcing
[ B.T            -D ] [phi] = zero free electrode/internal charge
```

The electrical block is symmetrically scaled in SI units. This is independently
compared with the original interior-potential-condensed implementation at the
same quadrature. Matching nodal, mortar and shared-node matrices agree to
roundoff, and the reversed matching reference returns the same physical field.

Independent **NGSolve** weak-form/basis checks on new aluminum elements and the
curved PZT give maximum relative matrix discrepancies of approximately
2.45e-15 and 8.14e-15 respectively. These verify element assembly; they are not
independent experimental validation or a proof of continuum convergence.

Professional formulations support investigating both interface enforcement and
resolution. Abaqus distinguishes node-to-surface from surface-to-surface tying,
reports better interface stress behavior for the latter, and discusses mesh
density and secondary-side selection. COMSOL offers pointwise, weak multiplier,
and Nitsche continuity conditions. These are alternatives with different
discrete behavior, not guarantees that changing a menu option fixes an
under-resolved bonded region.
[Abaqus mesh tie documentation](https://docs.software.vt.edu/abaqusv2026/English/SIMACAECSTRefMap/simacst-c-tiedconstraint.htm),
[COMSOL continuity](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_solid.07.138.html),
[COMSOL weak and Nitsche formulation](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.082.html).

Nitsche and mixed stress/displacement elements were researched but not inserted
into production. A new stabilization parameter or mixed space would require
its own verification. A directly shared-node reference is the less ambiguous
first test of whether a perfect-bond response converges.

## What causes the sensitivity

### Continuous bonding does not remove the need for local resolution

With shared nodes and no hanging transition constraints, uniform Q2 refinement
from two to three subdivisions still changes S0 voltage about 3.6--4.5% and
A0 about 1.5--4.8% over the six frequencies. Increasing field order from Q3
to Q4 alone also fails to settle the answer. Thus neither nonmatching contact
nor the original hanging projection is necessary for a few-percent discrepancy.

Sampling the physical fields provides a mechanical explanation. In the
edge-resolved 50 kHz S0 reference, aluminum normal stress immediately beneath
the bond increases from about **207 Pa at 200 micrometers from the rim to
7,097 Pa at 2 micrometers** (nominal sampling offsets; actual distances about
182 and 1.82 micrometers). For A0 the corresponding values are about 263 Pa
and 13,308 Pa. These are results for the specified 1 nm boundary drive, not
experimental stress measurements. The samples are inside a curved arc, away
from its tangential joins. Such local gradients cannot be judged from the
far-field Lamb wavelength alone.

Perfectly bonded dissimilar piezoelectric/elastic solids can have bond-edge
stress singularities. That literature supports resolving the edge carefully;
we have **not** derived a singular exponent for this particular geometry or
claimed that every recovered stress peak is physically accurate.
[Li, Sato and Watanabe, 2002](https://doi.org/10.1299/jsmea.45.363),
[finite-element edge-singularity analysis](https://www.sciencedirect.com/science/article/abs/pii/S0020768301001615).

In the original Q2 0.6-to-0.4 mm comparison, a complex charge-change partition
shows that thickness-normal PZT strain contributes approximately 55--57% of the
receiver-1 net change at 50, 150 and 300 kHz. The remaining in-plane components
can partially oppose one another. This is a partition of the observed change,
not a causal percentage attributable solely to the thickness mesh.

### Both thickness discretizations matter

At fixed in-plane shared meshes, changing the aluminum from two uniform layers
to a well-resolved graded stack changes voltage by roughly 11--13% through
250 kHz. Refining an already resolved five-layer graded stack to eight layers
changes S0/A0 voltage by less than approximately 0.06%. Thickness refinement
should therefore target the near-contact gradient, rather than divide the
entire plate uniformly without regard to scale.
That early result applied to its particular graded stack; it did not certify
the different, larger deepest layer used in the later edge hierarchy.

Independently changing only the PZT from one to two Q2 thickness layers changes
voltage by approximately **2.0--2.7%**. A thin wafer can still have unresolved
thickness deformation near the bond. This is
a spatial effect in a harmonic model, not a time-step error or a change in
electrode capacitance.

### Node ties introduce an additional interface limitation

A finer aluminum surface can deform between fixed PZT attachment nodes. The
coupon's nodal tie shows displacement jumps at independently sampled surface
points, whereas matching shared nodes and the properly nested reverse tie
have zero jumps to roundoff. Mortar reduces the weak mismatch but need not
make the pointwise gap zero.

At 50 kHz with the two-subdivision host and fixed coarse PZT, the nodal S0
voltage is about -5.302 mV, compared with -7.136 mV for mortar and -7.662 mV
for the reversed continuous-trace reference. These are different discrete
coupled problems; none of these coarse results is certified ground truth.
Refining aluminum alone indefinitely, with the same finite PZT attachment
points, is not a sufficient demonstration of a converged continuous bond.

The same intervention in the original 16 mm fixture is decisive: replacing
the receiver-only Q3 tie with mortar makes its last receiver-voltage refinement
difference **7.70--8.44%**, versus **5.28--5.96%** for the nodal reference.
Replacing both selected ties in the Q2 fixture modestly reduces the last
differences but does not establish sub-1% convergence across every receiver
and frequency. Therefore mortar is **not a validated standalone fix**.

The exact Q2 0.6-to-0.4 mm comparison is:

| kHz | Nodal: all seven receivers (%) | Nodal: receiver 1 (%) | Mortar: all seven receivers (%) | Mortar: receiver 1 (%) |
|---:|---:|---:|---:|---:|
| 50 | 1.2845 | 3.0022 | 0.9803 | 2.4606 |
| 100 | 1.2858 | 3.0999 | 1.0001 | 2.5374 |
| 150 | 1.5976 | 3.2483 | 1.3192 | 2.7622 |
| 200 | 2.2178 | 3.4079 | 1.8409 | 2.8453 |
| 250 | 2.5215 | 3.6532 | 2.0843 | 3.0410 |
| 300 | 2.8799 | 3.9929 | 2.3918 | 3.3346 |

Percentages use the second mesh as reference and compare raw complex voltages,
without including the prescribed source in the receiver norm. The complete
per-channel, intact/defective, and defect-induced comparisons are saved.

Interface quadrature refinement from eight to ten Gauss points, on subdivided
PZT faces, changes the 300 kHz selected voltage by less than **0.000083%** in
both original-fixture controls. That is far smaller than the unresolved
mesh differences, although this is a targeted check rather than an exhaustive
quadrature proof at every frequency.

### Smooth incident-wave interpolation and charge arithmetic are not the main cause

On the already refined contact regions, one-way analytical Lamb-field
interpolation changes receiver voltage by at most about **0.064% for Q2**
and **0.0051% for Q3**. Unrefined regions can be much worse: an unchanged coarse
actuator region gives about 19.5% A0 interpolation error at 300 kHz. These
partial-refinement fixtures are not globally validated plate discretizations.

Independent charge reconstruction integrates physical strain contributions,
without nodal averaging or phase adjustment. Clamped capacitance and physical
volume remain invariant under refinement of the fixed geometry; half-domain
values are exactly half by symmetry. Charge cancellation changes as the
resolved strain changes, but no inconsistent charge sum, units change,
electrode normalization, or sign error was found.

Representative aluminum stiffness quadrature comparisons against 12-point
Gauss integration have a maximum relative difference about **4.98e-7**;
consistent mass differs by at most about **1.55e-13**. These sampled element
checks do not bound every possible resonance-amplified voltage error, but
do not support a multi-percent bulk assembly error.

## Targeted remedy and convergence interpretation

A separate shared-node hierarchy grades elements **toward the PZT rim and
toward both sides of the bonded surface**, while leaving geometry and physical
coefficients fixed. Radial element widths near the rim decrease by a factor
of four per final level. The smallest near-interface thickness intervals are
40, 10, 2.5 and 0.625 micrometers. These very fine reference cells are for
continuum-model verification, not proposed production settings or a physical
description of ceramic grains or bond roughness.

The first targeted change gives about 1.2--1.7% voltage differences over much
of the band, the next about 0.2--0.4%, and the last about 0.05--0.10%. This
orderly reduction is much more useful than interpreting arbitrary coarse
mesh agreement as validation. It is not a rigorous Richardson error bound.

Angular and exterior resolution must also be checked. A separate angular/core
refinement reveals a 21.5% A0 difference at 300 kHz on the coarsest angular
layout, despite settled radial/thickness results. This is explicitly retained
as a failed directional check. The square coupon contains boundary reflections;
angular/exterior propagation and interpolated exterior data affect its response.
It is not valid to interpret that 21.5% as a production PZT or defect error.

To fit finer conforming references in local RAM, the final angular controls use
**exact y-mirror symmetry**, retaining the same three-dimensional constitutive
equations. S0/A0 have even ux/uz/potential and odd uy under this reflection.
The symmetry plane sets uy=0, with the corresponding natural conditions on
other fields. Both PZT and aluminum are included. Full- and half-domain voltage
and physical displacement agree to roundoff on matching tests. SH0 has the
opposite parity and is not silently run with these conditions; its full-domain
null-voltage controls are retained.

The final angular reference also exposes insufficient resolution of the
**deepest aluminum layer**: splitting its original 1.975 mm span into two
changes the 300 kHz voltage by 7.94% for S0 and 9.15% for A0. This is retained
as a failed normal-direction check. Settled contact-edge metrics alone would
have hidden that remaining bulk propagation/discretization error.

Additional deep-layer checks use an exact x-reflection decomposition to fit
the numerical reference in RAM. For the voltage-producing parity,
`ux = i Ux(z) sin(kx)` and `uz = Uz(z) cos(kx)` on the prescribed boundary.
The other x-parity has odd electric potential and identically zero connected,
equipotential electrode voltage. Thus the quarter-domain solve retains the
**complete electrode voltage**, verified against full and half references,
but its saved displacement is only the x-even-electric parity component.
It is not used to report complete-wave strain or internal charge cancellation.
This is an exact linear symmetry decomposition, with no fitted signal shift.

The numerical tables and figures accompanying this report distinguish radial/
normal, angular/exterior, and combined refinements. A sub-1% difference is an
observed difference between specified reference meshes, not proof that the
absolute continuum or experimental error is below 1%.

### Final common-base directional checks

After the initially failed bulk check, the deepest 1.975 mm span was divided
into 2, 4 and 8 intervals. At 300 kHz the successive differences fall from
7.94/9.15% (S0/A0) to 1.83/1.63%, then **0.257/0.184%**. The last pair passes
1%; the earlier failed pairs remain in the record.

The final angular and contact-edge checks were repeated at the **same finer
bulk reference**, rather than combining apparent passes obtained with different
under-resolved bases. Every entry below is a complex voltage difference in
percent, using the second mesh in that comparison as denominator.

| kHz | Edge/near-interface S0 | Edge/near-interface A0 | Angular/exterior S0 | Angular/exterior A0 | Bulk thickness S0 | Bulk thickness A0 |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.082283 | 0.086555 | 0.000379 | 0.000314 | 0.000453 | 0.000338 |
| 100 | 0.081231 | 0.089867 | 0.000345 | 0.001401 | 0.000509 | 0.000013 |
| 150 | 0.079392 | 0.093226 | 0.000285 | 0.003603 | 0.000649 | 0.000805 |
| 200 | 0.076557 | 0.096613 | 0.000199 | 0.008710 | 0.001073 | 0.002597 |
| 250 | 0.071964 | 0.099853 | 0.000115 | 0.024309 | 0.003337 | 0.008267 |
| 300 | 0.046051 | 0.097526 | 0.005631 | 0.194375 | 0.256696 | 0.183296 |

The common base is `quarter-edge3-angular3-deep4`; independent comparisons
increase angular/core subdivisions to 4, contact-edge/near-interface grading
to level 4, or deepest-layer subdivisions to 8. Thus **all final directional
voltage checks pass 1% across all six frequencies and both incident modes**.
The stricter **0.1% target is not established**. This is not a rigorous combined
continuum error bound, a certification of sharp-edge stresses, or full-plate
transient validation. The original 16 mm workflow still has the unresolved
differences listed above; its production coupling was not replaced.

## Remaining limits and appropriate next step

The strongest supported explanation is insufficient resolution of the local
three-dimensional bonded-region deformation, with an additional sensitivity
to how a nonmatching interface is constrained. Changing the PZT force law,
fitting a phase shift, changing material coefficients, or suppressing charge
cancellation is not justified by this evidence.

For accuracy-first production development, the promising route is a properly
resolved conforming contact region, or a verified surface-integrated coupling
with appropriate trace and multiplier resolution, followed by joint aluminum
and PZT directional convergence. A production implementation would also need
new stability/time-accuracy checks for its actual mesh and all physically
present transducers. The small-cell settings are not a selected production mesh.

Consequential limitations remain: fixed piecewise-quadratic circle geometry;
unverified true bond/electronics properties; sharp-edge point-stress accuracy;
isolated-defect angular scattering; and complete-plate transient accuracy.
At 2 micrometers from the rim, recovered one-sided normal tractions can still
differ substantially even when an integrated voltage is settling. Global
voltage convergence does not certify a pointwise corner stress.

The original LTS solver, optimized GPU operators, all previous coupling choices,
and production defaults remain available and unchanged. No production coupling
replacement has been made on the strength of these component results.

## Reproduction and saved evidence

The component-only studies, with per-frequency checkpoints, are implemented in
`examples/defect_interface_mechanism.py`. Its `--group` options separate matching,
mismatched, thickness, polynomial, edge, and angular tests. `--resume` preserves
completed frequencies. `examples/defect_refined_mortar_check.py` contains the
original-fixture coupling controls. Neither entry point launches production
time integration or RunPod.

From this worktree, an existing compatible Python environment can resume the
small coupon study with:

```
python -m examples.defect_interface_mechanism --output outputs/defect-interface-mechanism/coupons-001 --group all --resume
```

Collection and plotting, with no new mechanical solve:

```
python -m examples.defect_interface_fields --input outputs/defect-interface-mechanism/coupons-001
python -m examples.defect_interface_stress_profiles
python -m examples.defect_interface_mechanism_report --output outputs/defect-interface-mechanism
```

Raw complex displacements, potentials, meshes, voltages, per-frequency runtimes,
factor-storage metadata, cumulative process peak RAM, and recovery records are
in `outputs/defect-interface-mechanism/`. Peak RAM is a measured per-invocation
high-water mark, not an isolated measurement for each case. Earlier factor byte
counts measured materialized sparse L/U storage; later counts are explicitly
marked estimates from SuperLU nonzeros. Neither represents total process RAM.

A large reference initially failed while the diagnostic code copied sparse
L/U factors. Storage telemetry was changed to a non-copying estimate and the
study resumed from completed frequencies. The equations, precision, factorization
and criteria were unchanged. The recovery record is retained. An earlier input
profile range guard was handled by the existing analytically checked research
Lamb profile; the production root finder was not changed.

Independent numerical results, configuration details, every comparison, and
the preservation manifest are versioned in
[defect-interface-mechanism.json](evidence/defect-interface-mechanism.json).
The figures separately show [edge/thickness convergence](evidence/defect-interface-convergence.png)
and [directional convergence](evidence/defect-interface-directional.png).
The [stress profiles](evidence/defect-interface-stress.png) show why resolving
the far-field wavelength alone is insufficient.

The completed coupon study contains **29 configurations, 174 frequency
factorizations and 462 incident-mode responses**. Separate original-fixture
controls add 48 frequency solves and two quadrature checks. Completed coupon
solve/write intervals sum to **57.9 minutes on the local CPU**, excluding coding,
initialization, postprocessing and unsuccessful attempts. Peak process RSS
reached **4.64 GiB**. These are measured research-study costs, not forecasts
for a full-plate simulation. The original 34k allocation default remains for
the new coupon helper; one explicitly budgeted 35,241-host-DOF reference uses
its separate 36k allowance. No production guard or numerical threshold changed.

All **34 focused verification checks passed**, including full/half/quarter
voltage equivalence, complete half-domain physical fields, independent matrix
checks, raw-versus-condensed electrostatics, consistent mass, virtual work and
graded geometry preservation. SHA-256 checks cover all **1,098 files tracked
at the start** and confirm they are unchanged. Git changes contain additions
only. Earlier validation branches also retain their original commits.
