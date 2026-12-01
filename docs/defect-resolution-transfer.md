# Transferring shared-node accuracy to coupled defect components

**Result:** a separate, reference-compatible component configuration passes the
receiver-voltage target across 50–300 kHz: at most **0.303%** for total voltage
and **0.505%** for defect-induced voltage. **The overall accuracy investigation
remains open:** a finer contact-edge control still changes the PZT strain
projection by **2.42%**. Production code and settings are unchanged.

This continues `d4df29f` on `research/defect-physics-accuracy`. The original
implementations, production settings, physical parameters, and acceptance
thresholds are retained. New files are separate research implementations.

Only frequency-domain **6 x 6 x 3.175 mm components** were solved. There were
no full-plate runs, shortened full-plate runs, LTS transient runs, or RunPod
operations. The existing intact reference fields were reused without repeating
their mechanical solves.

## What is being verified

The fixture and fixed polynomial contact geometry are described in
[the preceding investigation](defect-interface-mechanism.md). Aluminum remains
E=68.9 GPa, nu=0.33, rho=2700 kg/m3. One NCE51 disk has radius 0.8 mm and
thickness 0.2 mm. Both bodies use three-dimensional Q2 displacement fields;
the PZT also has Q2 electrical potential. The lower electrode is grounded,
the upper electrode is equipotential and open circuit. Consistent mass and
six-point Gauss integration on each element axis are retained in FP64.

The exterior sides receive the same analytical S0/A0 incident displacement
profiles at 50, 100, 150, 200, 250 and 300 kHz. This bounded reflective fixture
includes the PZT's mechanical back-action and local mode conversion. It is not
an infinite-plate scattering experiment or a reconstruction of laboratory data.

The discrete accuracy envelope comprises four previously completed shared-node
models: `quarter-edge3-angular3-deep4`, `quarter-edge4-angular3-deep4`,
`quarter-edge3-angular4-deep4`, and `quarter-edge3-angular3-deep8`. These refine
the contact rim, angular/core/exterior mesh, and bulk aluminum thickness
independently. Their agreement is evidence of directional convergence, not a
rigorous bound on continuum error. Candidate voltages are compared with **all
four**, without phase alignment, gain fitting, or normalization.

A paired defect removes a concentric radius-0.8-mm backside recess of depth
0.49375 mm, whose floor coincides with an existing mesh plane. Only actual
material is removed; orphan nodes are pruned. Its walls and floor have the
natural traction-free condition. Intact and recessed meshes otherwise retain
the same geometry, excitation and numerical formulation. Defect-induced voltage
means `V_recessed - V_intact`; it has its own relative error, separately from
the total receiver voltage.

## Mathematically justified improvements

### Exact sparse representation of the existing defect port equations

The original component retains a dense condensed stiffness
`Ksc = KE + Bi Di^-1 Bi.T`. The separate audit adapter retains the interior
electric fluctuation `eta` instead:

```
phi = psi V + eta,   Di psi_i = -Di,top 1

[ K - omega^2 M    g     Bi ] [ u   ]
[ g.T            -C      0 ] [ V   ] = prescribed mechanical forcing
[ Bi.T            0    -Di ] [ eta ]

g = B psi,    C = psi.T D psi.
```

Eliminating `eta` recovers the original condensed equations exactly. Both
directions of mechanical/electrical coupling, electrode charge conservation,
interior potential variation, and full mass remain. This is a sparse
implementation of existing mathematics, not a changed material model or LTS
algorithm. It makes resolved component verification possible within local RAM.
The governing weak equations match the displacement/potential formulation in
[Abaqus' piezoelectric theory](https://docs.software.vt.edu/abaqusv2026/English/SIMACAETHERefMap/simathe-c-piezoelectric.htm).

### Continuous coupling for nested, unequal interface traces

The original PZT-slave nodal formula is retained as a selectable control.
It is continuously compatible if the aluminum trace space is contained in the
PZT trace space. If aluminum is refined beneath a fixed coarse PZT, matching
only the PZT nodes can leave displacement differences between attachment
points. A work-adjoint force map alone does not remove that gap.

The new `nested` option checks the actual patch partitions. When necessary it
constrains **all fine aluminum trace nodes** to the coarse PZT trace, rather
than sampling only the latter. The same transformation is applied by
congruence to both stiffness and consistent mass; forces use its transpose.
Nested Q2 spaces then share one polynomial trace everywhere on the interface.
There is no penalty stiffness, adhesive parameter, or fitted correction.
Non-nested meshes are rejected: this option is not an unverified general mortar
method for arbitrary Cartesian contacts.

This distinction is consistent with professional FEM's treatment of node- and
surface-based ties, including stress noise on mismatched interfaces; it does
not establish equivalence to Abaqus' surface-to-surface implementation.
See [Abaqus mesh tie documentation](https://docs.software.vt.edu/abaqusv2026/English/SIMACAECSTRefMap/simacst-c-tiedconstraint.htm).
Mass must retain the off-diagonal terms generated by constraints; the issue is
also discussed in [deal.II step 48](https://dealii.org/9.4.0/doxygen/deal.II/step_48.html).

### Complete local fields and independent charge reconstruction

An x-even electric symmetry projection gives the exact connected-electrode
voltage in this symmetric fixture, but alone omits displacement components
whose net charge cancels. A separate x-odd electric subproblem now reconstructs
the complete incident field. Its connected-electrode voltage is zero by
symmetry; its local strains and charges are not zero. Both parity fields are
retained when assessing strain and unsigned charge.

For homogeneous diagonal permittivity in this extruded disk, the electrode
influence potential is `psi=z/t`. The independent physical-volume integral is

```
q_j = integral (e_3j/t) strain_j dV,
Q_mechanical = sum_j q_j,    C = eps_33 volume/t^2,
V = Q_mechanical/C.
```

This is an electrode-weighted volume identity, not a claim that local electric
potential is uniform through thickness. Interior electrical fluctuations remain
in the solve. Full unsigned charge includes both symmetry parities. Comparing
strains uses common physical quadrature partitioned at **both meshes'**
element boundaries; engineering shear gets the correct one-half norm weight.
Sharp-edge point stresses are not treated as converged merely because their
integrated voltage is converged.

Here `Q_mechanical` is the **mechanical source term** balanced by `C V`.
It is not the net free charge on an open electrode, which is zero. Its unsigned
volume integral and cancellation ratio describe opposing strain contributions
to the measured voltage, not a map of actual free surface-charge density.

## Reproduction and evidence

Research entry points:

- `examples.defect_resolution_transfer`: serial, checkpointed component cases;
  saved-reference residual checks do not solve the mechanical system again.
- `examples.defect_transfer_summary`: voltage tables and independent field/charge
  diagnostics from the saved arrays; no new mechanical solve.
- `traxis.defect_component_transfer_research`: separate sparse port and nested
  trace implementation, retaining the original nodal option.
- `traxis.defect_transfer_fields_research`: common-physical-quadrature diagnostics.

Raw arrays, mesh descriptions, complex voltages, timings, residuals and reference
hashes are in `outputs/defect-resolution-transfer/run-001/`. Large factorizations
run serially. Sparse factor storage is estimated from `lu.nnz`, without copying
the factors just for telemetry. The process memory high-water mark is recorded;
it is not an independently isolated per-frequency allocation measurement.

## Why voltage agreement alone was insufficient

The balanced 10-micrometer model agrees with every intact voltage reference
within **0.507%**, whereas the 40-micrometer alternative reaches **2.173%**.
Independent aluminum/PZT coarsening gives maxima of 0.331% and 0.342%.
The angular-two alternative gives 0.958%; this is an empirical passing voltage
configuration, not proof that 24 angular cells are a universal minimum.

However, the balanced model's **complete PZT strain field differs by 5.085%**
for the intact component and 5.086% with the recess. Aluminum strain under
the contact differs by 0.554% and 0.593%. Consequently the cheaper PZT is
not accepted as a general sub-1% deformation model merely because its net
charge/voltage happens to agree. Coarsening only the PZT thickness produces
up to 4.058% difference in the voltage-producing even strain projection;
coarsening only the aluminum thickness gives 0.742%. This supports retaining
the finer PZT thickness discretization.

The continuous nested tie leaves displacement gap at roundoff. With the same
unequal meshes, the original nodal tie has up to 0.0566% weighted displacement
gap in the voltage-producing even projection. Its voltage error (0.291%) is
actually slightly lower than the continuous tie's 0.342% in this control:
enforcing the correct kinematic space does not guarantee monotonically better
voltage on an under-resolved mesh. The source of the original several-percent
sensitivity was not simply a missing penalty or an incorrect charge sign.

## The defect needs its own reference convergence

The intact bulk-four and bulk-eight references differ by at most 0.257%.
After adding the recess, their **300-kHz S0 total voltage differs by 7.388%**,
and the largest defect-difference discrepancy is **5.774% for A0**. Thus an
intact reference cannot certify the defect calculation automatically.

At 300 kHz, adding floor grading and halving it from 10 to 5 micrometers
changes S0/A0 total voltage by 0.2573% / 0.00976%. With 10-micrometer floor
grading held fixed, bulk-four versus bulk-eight still changes S0 by 5.867%.
The remaining effect therefore requires resolving the **bulk thickness
deformation**, not only the floor edge or the PZT contact.

With floor grading retained, bulk-12 versus bulk-16 changes total recessed
voltage by at most 0.2583%, and the paired defect-induced voltage by at most
0.3903%. Additional floor-2.5-micrometer and angular-four controls are recorded
separately in the final tables.

These are spatial comparisons of harmonic solutions; there is **no time step**
in them. Temporal/LTS errors cannot explain these differences. Conversely,
these tests do not establish the accuracy of production transient time steps.

## Provisional 24-cell component configuration

`aluminum-thickness10um-defect-floor5um-deep16` retains:

| Direction / region | Discretization |
|---|---|
| Fields | Three-dimensional Q2 mechanics and PZT electrical potential |
| Circumference | 24 Q2 cells around the disk; 3 subdivisions per original 45-degree arc |
| Core | Each original core patch split 3 x 3 |
| PZT annular radial coordinate | `[-1,0,0.5,0.8,0.95,0.9875,1]` |
| Exterior aluminum radial coordinate | `[-1,-0.9975,-0.99,-0.96,-0.8,0,1]` |
| Near-rim physical radial spacing | Approximately 2.75 micrometers at the radial patch centerline; varies around the curved patch |
| PZT layer boundaries from its bottom, mm | `[0,0.0025,0.01,0.04,0.1,0.2]` |
| Aluminum depths below its top, mm | `[0,0.01,0.04,0.12,0.4,1.2]`, then 16 equal intervals from 1.2 to 3.175 |
| Bulk interval in the latter region | 0.1234375 mm |
| Recess-floor local planes | Floor +/- 0.005 mm, also present in the paired intact mesh |
| Interface | Shared polynomial trace, full work-adjoint stiffness AND mass congruence |

These are graded physical elements, not uniform production ring counts.
The fine comparison retains a 2.5-micrometer aluminum top layer; the tested
configuration omits that one layer. Production defaults were not changed.

Against the bulk-16 / floor-5 reference, complete PZT strain differs by at most
**0.7715%**, and aluminum strain in the column beneath the contact by at most
**0.4191%**, across both states, modes, and all six frequencies. These are
volume L2 strain norms, not maximum pointwise stress errors or traction-jump
bounds. Fixed physical through-thickness profiles are also saved.

The common-quadrature strain errors change by at most 2.95e-10 percentage
points when increasing diagnostic quadrature from four to six points per
axis. Independent charge integration reconstructs the solved voltage within
7.52e-10%. These checks rule out diagnostic quadrature and a net-charge
implementation mistake as explanations of the observed percent-level shifts.

At 300-kHz S0 the bulk-16 / floor-5 reference gives electrode-weighted normal
strain contributions, in pC:

| State | xx | yy | zz | Sum |
|---|---:|---:|---:|---:|
| Intact | 1.42630 | -0.74092 | 1.25094 | 1.93632 |
| Recessed | 0.99157 | -1.15467 | 0.44261 | 0.27950 |

The recessed response has strong opposing contributions. A small change to
their strain distributions has a much larger relative effect on their sum.
This is physically permitted by the coupled equations; it is not evidence
that opposing contributions should be removed or rescaled.

## Local resource and formulation checks

Larger thickness-reference components are assembled by joining bounded Q2
slabs, restoring the same patch/i/j/z ordering and merging identical physical
nodes. Through angular level four they use the unchanged mesher. A separate
angular-five constructor continues the same Q2 parent geometry and basis;
node coordinates/connectivity agree with the original constructor at a common
resolution. A component test also verifies stacked versus unsplit element
geometry and voltages. The old constructor and its limits are preserved.

For the largest controls, stiffness and consistent mass are accumulated in
192-element blocks through the unchanged element assembler. No entries are
dropped. Only floating-point accumulation order differs; the component test
agrees with unbatched stiffness, mass and volume within 1e-14 relative.

The separate adapter factors the real lossless FP64 operator once and solves
the real and imaginary parts of each RHS independently. Linearity makes this
exactly equivalent to complex factorization; fields remain complex128. It
rejects non-real operator coefficients rather than discarding material losses.
This is only for these lossless reference fixtures. Original implementations
remain available. Their default resource guards were not changed.

New stacked research components are restricted to the same 6-mm physical
fixture, at most 28 layers, 94k host DOFs, 3,600 host elements and 104k joint
mechanical DOFs. Original assembly checks apply to each streamed block;
the new component bounds and RAM preflight apply to the complete model.
Before extending
the reference, real-factor tests used about 0.92 GiB peak process memory;
approximately 2 GiB was budgeted for the larger controls against over 4 GiB
available local RAM. The largest angular control subsequently measured about
1.65 GiB, and the combined angular/bulk reference was budgeted at 3.6 GiB
against at least 4 GiB available. Its first completed factorization measured
about **3.07 GiB** peak process memory. No cloud hardware was assumed.

One subsequent factorization failed with `SUPERLU_MALLOC` in a process that
had executed multiple large groups. The identical frequency succeeded in a
fresh process. The optional `--isolate-frequencies` launcher now releases native
allocations after each case/frequency. It deliberately repeats initialization,
records those attempts, and reuses completed frequency results. The mesh,
equations, precision and acceptance thresholds are unchanged. The failure and
recovery are retained in the output inventory.

## Remaining edge-strain limitation

The finest provided edge reference also refines PZT thickness from five to six
graded layers, inserting a **0.625-micrometer** layer, and adds a finer radial
rim interval. Those reference changes produce up to **2.423%** difference in
the intact PZT's voltage-producing strain projection, and **2.420%** with the
recess. These are **even-projection** strain norms; complete odd fields were not
stored for that frozen control. Its net voltage differences are much smaller.
Thus “converged shared-node reference” must be qualified by the observable:
agreement of integrated voltage does not certify all local strains.

For 300-kHz A0, **99.57% of the squared strain discrepancy** lies in the
bottom/rim band (`z < 10 micrometers`, annular `u > 0.95`) occupying only
**0.120% of the PZT volume**. Both intact and recessed controls give essentially
the same localization. Across the band, about 35% of the squared PZT strain
error is xz engineering shear, 19% zz normal strain, and 19–20% xx normal
strain. This supports an unresolved local contact-edge deformation mechanism,
not a widespread charge or mass assembly error. The combined radial/thickness
control does not uniquely isolate either refinement direction or prove a
singularity exponent.

The receiver voltage includes this region; it is never clipped or discarded.
No artificial compliance, gain, phase correction, stress cap, or adhesive
parameter was added to suppress it. The present evidence does **not** establish
sub-1% convergence of this local edge-strain field. For that stronger goal the
six-layer/finer-rim reference needs its own further refinement controls, or an
experimentally specified finite bond/corner geometry. Production physics is
not changed to invent such a geometry.

## Final component result

**Receiver-voltage reference agreement passes 1% across all six frequencies and
both incident modes. The overall accuracy investigation is not closed.**
The intact shared-node reference package was useful for voltage; it was not
already converged for the new defect response or for every local strain.
In particular, no single result can agree within 1% with mutually inconsistent
defect references differing by more than 7%. Those older defect controls are
retained as evidence of insufficient resolution rather than treated as truth.

The conservative passing component configuration is
`defect-floor2p5um-deep16-angular4`:

- **32 circumferential Q2 cells**, with each original core patch split 4 x 4.
- Six graded annular radial intervals and the corresponding graded exterior
  intervals listed above; approximately 2.75-micrometer near-rim spacing.
- **Five PZT thickness layers**, at `[0,0.0025,0.01,0.04,0.1,0.2]` mm.
- Aluminum top depths `[0,0.0025,0.01,0.04,0.12,0.4,1.2]` mm, followed by
  **16 bulk intervals** to 3.175 mm; the recess-floor planes are +/- 2.5
  micrometers from the floor.
- Full consistent mass, six-point Gauss integration, unchanged material
  tensors, and a continuous shared interface trace.

The main finer-angular reference has **40 circumferential cells and the same
bulk-16, radial and PZT-thickness grading**. The bulk-12/angular-four control
also remains in the voltage reference envelope. This is a tested sufficient
configuration for these observables, not a proof of a globally minimal mesh
or a transferable production ring count.

Worst complex-voltage differences over the stated reference envelope, without
gain fitting or phase adjustment:

| kHz | S0 intact | A0 intact | S0 recessed | A0 recessed | S0 defect difference | A0 defect difference |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.00012% | 0.00007% | 0.00284% | 0.00201% | 0.04663% | 0.04949% |
| 100 | 0.00011% | 0.00037% | 0.00274% | 0.00184% | 0.04174% | 0.04765% |
| 150 | 0.00009% | 0.00097% | 0.00252% | 0.00158% | 0.03327% | 0.04252% |
| 200 | 0.00007% | 0.00237% | 0.00199% | 0.00243% | 0.02051% | 0.03177% |
| 250 | 0.00006% | 0.00665% | 0.00031% | 0.00660% | 0.00161% | 0.00591% |
| 300 | 0.00452% | 0.05342% | 0.30221% | 0.04676% | 0.04586% | 0.50416% |

Complete-field comparisons against the angular-five/bulk-16 reference include
both symmetry parities and every sampled frequency/mode:

| State | PZT complete strain L2 | Aluminum under contact |
|---|---:|---:|
| intact | 0.15752% | 0.09653% |
| recessed | 0.15632% | 0.09674% |

These small matched-field errors do **not** supersede the separate 2.42%
finer radial/thickness edge-strain control. They test different refinement
directions. It would be incorrect to describe all PZT strain as converged.

The direct angular-five bulk-12/bulk-16 field comparison isolates the earlier
1.29% aluminum discrepancy to bulk thickness resolution. A further
bulk-16/bulk-20 control was tested at **50 and 300 kHz only**, for both S0/A0
and both intact/recessed states. Its maximum complete strain differences are:

| State | PZT | Aluminum under contact |
|---|---:|---:|
| intact | 0.00089% | 0.05865% |
| recessed | 0.01411% | 0.94010% |

Intermediate frequencies were compared against the combined angular-five /
bulk-16 reference, not bulk20. The endpoint control is not a rigorous
continuum error bound over a continuous frequency band.

The independent charge-to-voltage reconstruction differs by at most
4.24e-10%.
Four- versus six-point diagnostic quadrature changes the reported strain
errors by at most 4.32e-08 percentage points. The selected-element
stiffness/mass/piezoelectric/dielectric operator comparison at six versus eight
Gauss points differs by at most 4.44e-07%. No solver quadrature change was
needed to explain the percent-level mesh effects.

![Reference agreement and the separate unresolved edge control](evidence/defect-resolution-transfer.png)

The red strain curve is a different, finer radial/thickness control of the
voltage-producing even projection. It intentionally shows the unresolved edge
strain beside the passing receiver-voltage comparisons.

## What remains consequential

1. **PZT contact-edge strain is not yet converged to 1%.** The supplied
   six-layer/finer-rim control changes it by 2.42%. Receiver voltage is much
   less affected, but this does not justify certifying local stress or all
   defect configurations. No artificial correction was applied.
2. **Production transfer is unverified.** The new nested adapter proves
   continuous coupling only for nested reference traces. Arbitrary production
   Cartesian/curved nonmatching contacts and actual mesh transitions need
   their own component verification. The tested Q2 patch counts are not a
   drop-in prescription for a different polynomial order or a 7-mm PZT.
3. **Transient verification remains necessary.** Harmonic calculations have
   no time step. The finer grading can introduce higher numerical frequencies;
   coupled stability limits and temporal accuracy must be recomputed before
   using any old LTS time-step pair. LTS code and production time steps were
   not changed.
4. **Physical scope is limited.** This finite reflective, mirror-symmetric
   one-PZT/one-recess fixture does not certify arbitrary defect locations,
   multiple-defect scattering, every production receiver, or experimental
   accuracy. Actual bond compliance/losses and electrical loading remain
   physical identification issues, not values fitted in this study.

No new algebraic error was found in the original charge, mass or stiffness
formulations. The confirmed corrections concern resolved three-dimensional
deformation and the admissible displacement space of mismatched ties. The
remaining edge result is an unresolved part of existing physics, not evidence
that opposing charge contributions should be removed.

## Validation and preservation

- **11 focused tests passed**, including original dense-condensed versus
  sparse-port equivalence, independent raw-potential comparisons across the
  band, intact/recessed full-versus-quarter reconstruction, nested trace
  continuity, consistent mass/volume, material-mirror checks, identical stacked
  geometry, and exact streamed assembly.
- **1112 original tracked files
  retain their original SHA-256 hashes.** All Git changes are additions.
- **24 reused baseline field
  archives retain their hashes.** Their mechanical solves were not repeated.
- The collected inventory contains 317 completed frequency factorizations
  (each produces S0/A0 responses), plus algebraic checks/reused results. This
  count covers small harmonic components, not plate transients.
- Measured maximum process RSS in the final inventory is approximately
  **3.60 GiB**. Frequency timings, initialization attempts, DOFs and
  failures/recovery are recorded individually. Reported sums do not include
  every interpreter startup or orchestration delay; no full-plate runtime is
  inferred from these CPU reference timings.
- There were **zero full-plate simulations, zero shortened full-plate
  simulations, and zero RunPod operations**. All existing implementations and
  production settings are preserved.

The machine-readable evidence contains all scalar frequency records, mesh
descriptions, reference comparisons, failure recovery, source/array hashes,
operator checks and archive manifests:
[evidence JSON](evidence/defect-resolution-transfer.json).
Raw nodal fields remain in `outputs/defect-resolution-transfer/run-001/`.
The optional component configuration is
`configs/research/defect-component-accuracy.json`; it is explicitly not a
production default or a prepared RunPod workload.

To reproduce components from this worktree with the configured project Python,
use `examples.defect_resolution_transfer` with the named cases and the
appropriate `--group`, `--resume`, and **`--isolate-frequencies`** flags.
`examples.defect_transfer_summary` and `examples.defect_resolution_acceptance`
collect saved data without another mechanical solve.

Resume checks compare mesh/geometry, coupling, parity, material fingerprints
and the frozen legacy baseline before accepting cached results. Completed
records must retain their field archives. PZT z coordinates in those archives
are local coordinates measured from the PZT bottom; the interface map places
that bottom on the aluminum top. This translation does not alter the linear
strain operators.
