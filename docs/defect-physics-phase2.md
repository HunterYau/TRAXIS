# Coupled PZT–defect accuracy investigation: continuation

Branch: `research/defect-physics-accuracy`, continuing from `81cc5c2`.
All work is in new research files. The 1,071 files already tracked at the start,
including the original LTS and coupled reference implementations, are unchanged.
Production settings and acceptance thresholds are unchanged.

**Consequential accuracy deficiencies remain. The coupled reference is not yet
spatially validated, and accuracy work should precede production speed tuning.**
Correct assembly, reciprocity and conserved power are necessary checks; they
do not establish that a spatial discretization is accurate.

The largest local component calculation used about 1.47 GiB peak process RAM.
The main small study and the resumed higher-order study took about 461 s and
472 s respectively; the latter excludes its already completed Q3 invocation.
These are measured local reference-study times, not production runtime forecasts.

No full-plate simulations, shortened full-plate simulations, or RunPod operations
were performed. The new numerical experiments are frequency-domain component
and small waveguide problems. There was no production-sized transient run.

## Scope and physical problem

The principal specimen is a **16 × 12 × 3.175 mm component cell**, with a circular
backside recess of radius 1.2 mm and depth 1.2 mm. It is periodic in y and has
semi-infinite, uniform discrete waveguides in ±x. It therefore represents a
periodic defect/transducer array, **not one isolated defect in an infinite plate**.
An additional two-recess test joins two such cells into a 32 mm component.

All eight physically specified PZT bodies are present in the principal study.
They have nominal NCE51 coefficients from the existing traceable profile, radius
0.8 mm and thickness 0.2 mm. These are explicitly synthetic verification fixtures,
not the user's STEMINC hardware, production 6/8-ring mesh, or a fitted experiment.
The PZT field is Q2, with eight curved quadratic boundary arcs, full consistent
mass and condensed 3D electrostatics. Aluminum properties remain E=68.9 GPa,
nu=0.33, rho=2700 kg/m³. All arithmetic remains FP64/complex128.

There are two physically specified excitations:

- An ideal 1 V PZT electrode drive; the seven other electrode ports are open.
- A specified incident S0, A0 or SH0 wave, with a maximum displacement of 1 nm
  on the input trace; all eight electrode ports are open. Incident power is
  recorded, and scattering powers are normalized by it.

Eigenvector normalization defines the input wave, not a fitted receiver gain or
phase. Receiver voltages and complex defect-minus-intact voltages are saved
without amplitude fitting, timing alignment or phase correction. The driven
electrode is excluded from receiver-voltage error norms.

## Confirmed findings and remedies

| Finding | Evidence and classification | Implemented response |
|---|---|---|
| Reflecting local boxes cannot establish open-domain scattering | A boundary-condition limitation of the first reference, not an absent elastic mode. | Added a discrete outgoing-waveguide boundary with all discrete evanescent modes retained. The original reflecting reference remains available. |
| Coarse mesh transitions scatter waves in a physically intact medium | At 300 kHz, the empty coarse component reflects 14.57% of A0 power and 10.74% of SH0 power. No defect or PZT bodies are present in this control. | Added exact-geometry h-refinement controls and fixed-geometry Q3/Q4 references. In-plane refinement reduces the corresponding reflected powers to 0.03461% and 0.00904%. |
| Displacement agreement can hide strain/readout disagreement | At 50 kHz, Q3→Q4 changes one identical receiver body's displacement by 4.87%, strain by 62.31%, and voltage by 59.60%. The PZT mesh, material, quadrature and recess geometry are unchanged. | Added receiver strain and generated-charge reconstruction on the same PZT integration points, separating this from body-displacement and charge-roundoff errors. |
| Nodal tying is not pointwise contact continuity between nodes | Analytical contact-wave tests show off-node trace discrepancies up to 1.64% on the coarse host. Discrete nodal work conservation still passes. | Added a separate consistent L2 trace projection, with both stiffness and full mass transformed by the same map and adjoint forces. It is experimental, not an automatic replacement. |
| Coarse polynomial circle arcs have tangent discontinuities | One Q2 arc per quadrant gives a 10.721° tangent jump, despite continuous position. This can create artificial local stress concentrations. | Added an analytic smoothness audit and fixed-Q4 geometry-degree comparisons. Raising geometry degree to four reduces the jump to 0.247° and greatly reduces radius/area error. Production's existing g=3, 12-arcs/quadrant geometry already has only a 0.00214° jump. |
| The earlier elastic-energy label was incomplete | `u* Ksc u / 4` includes condensed internal electric-field energy and omits the terminal capacitor term. It is not pure mechanical elastic energy. | Added direct potential reconstruction and separate mechanical, dielectric and total stored energies. The legacy implementation/field is preserved. |
| Finite adhesive compliance can materially alter voltage | Synthetic 5–80 µm elastic layers change the two-body fixture's receiver response substantially. These are sensitivities, not identified salol properties. | Added an explicit 3D Q2 adhesive volume with consistent mass, rather than a fitted coupling gain. Verified mass, affine normal energy and the zero-thickness limit. |
| Multiple-defect scattering is not the sum of single-defect signals | The two-recess component's interaction term is 0.49–10.79% of its double-defect voltage signal across the six frequencies. | Added conforming serial assembly retaining both recesses and all repeated interactions. No Born/single-scattering approximation is used. |

The vector elastic equations already contain S0, A0, SH, local deformation,
mode conversion, interference and near fields. No mode-specific correction,
forced traction cancellation or artificial phase adjustment was introduced.
Missing resolution is not repaired by inventing an extra physical term.

## Outgoing modes, phase, evanescent fields and power

`defect_ports_research.py` first condenses a uniform 3D FE cell's internal
mechanical DOFs at frequency omega. The retained end blocks obey

\[
S_{RL}u_{j-1}+(S_{LL}+S_{RR})u_j+S_{LR}u_{j+1}=0.
\]

An ordered generalized Schur decomposition selects the complete outgoing
invariant subspace of this quadratic Bloch problem. The polynomial is scaled
to dimensionless stiffness units before introducing identity blocks; this is
exact row equilibration, not a physical correction. Analysis gives the
propagator F and end impedance `Z = S_LL + S_LR F`. Traction signs are reversed
properly at the opposite end. With `exp(+i omega t)`, outward mean power is

\[
P=\frac{\omega}{2}\operatorname{Im}(u^*Zu).
\]

This follows the wave/finite-element architecture of
[Duhamel, Mace and Brennan](https://doi.org/10.1016/j.jsv.2005.11.014).
Outgoing boundary conditions remove end-wall reflections from the **discrete
problem**. They do not remove spatial dispersion or turn the periodic specimen
into an isolated infinite plate.

Measured checks:

| Check | Result |
|---|---:|
| Empty uniform chain, maximum reflected power fraction over six frequencies, three modes and both directions | 9.98e-17 |
| Coupled principal cases, maximum relative incoming/source versus outgoing power imbalance | 6.70e-9 |
| Reversed-direction fundamental mode-to-mode power reciprocity discrepancy | 3.76e-14 absolute power fraction |
| Open-domain electrical admittance reciprocity discrepancy | 1.29e-16 relative |
| Added 2/4-cell outgoing buffer, maximum receiver-voltage change | 5.65e-7% |
| Added-buffer trace versus known discrete propagation F^N | 2.49e-8 relative |
| Changing limiting absorption from 1e-8 to 1e-10, maximum receiver-voltage change | 1.51e-6% |

The tiny limiting absorption selects the outgoing branch and is not an assumed
material damping law. Evanescent modes are retained in the impedance and full
trace decomposition. Complete physical boundary displacements are saved;
future exports also save explicit port traces, since coefficients without their
eigenbasis are ambiguous under degenerate-mode rotations.

The angular diagnostic projects the transmitted trace onto periodic transverse
Fourier orders. At 250/300 kHz additional diffraction orders can propagate.
Their presence is not missing energy or a failure of the S0/A0/SH equations.
These records are **not** isolated-hole far-field angular scattering amplitudes.
The full port-flux power balance includes every discrete channel, whereas the
named fundamental-mode reciprocity table covers only the three identified
zero-transverse-order modes.

Voltage alone is not a completeness test for SH0: a through-thickness-poled
wafer can have little direct sensitivity to a symmetric pure shear-horizontal
field. The mechanical modal field and power must also be examined; transducer
and defect mode conversion can still generate a measurable receiver voltage.

[Grahn's circular part-depth-hole solution](https://doi.org/10.1016/S0165-2125(02)00051-3)
retains propagating and evanescent Lamb/SH fields. The
[3D scattering-matrix literature](https://doi.org/10.1080/10589759.2022.2162050)
provides the appropriate eventual isolated-defect amplitude/angular benchmark.
Neither was numerically reproduced in full here; this remains a meaningful
validation gap, not something implied by conserved discrete energy.

## Spatial accuracy and defect-induced voltages

Analytical traction-free Rayleigh–Lamb profiles independently identify the
fundamental modes. At 300 kHz, the original Q2 lead with two thickness
partitions has wavenumber errors of 0.00915% S0, 0.45597% A0 and 0.00934% SH0.
Doubling thickness subdivisions reduces the A0 error to 0.08386%; also halving
the axial cell reduces it to 0.03786%. Q3 on the original partitions gives
0.01223%. These are spatial dispersion results, not time-step errors.

The following are complex relative L2 differences over the **seven receiving
electrodes**, using Q4 on the same coarse quadratic geometry as a comparison
reference. **Q4 is not certified continuum truth.** No phase or gain is fitted.

| kHz | Q3 vs Q4 complete receiver voltages | Q3 vs Q4 defect-induced voltages |
|---:|---:|---:|
| 50 | 38.55% | 10.74% |
| 100 | 22.39% | 7.03% |
| 150 | 5.55% | 8.53% |
| 200 | 11.64% | 6.54% |
| 250 | 17.55% | 18.04% |
| 300 | 25.88% | 30.93% |

The half-in-plane-spacing Q2 comparison is also not close to Q4: complete
receiver differences range from 12.43% to 34.09%, and defect-signal differences
from 10.56% to 34.98%. Refining only radial cells or only thickness does not
resolve the in-plane/contact problem. These observations do not identify an
optimal mesh or justify accepting any configuration.

The main cause demonstrated here is **spatial sensitivity of the coupled
deformation/readout**, rather than charge arithmetic or quadrature roundoff.
At 50 kHz receiver 1, the Q3/Q4 strain difference reaches 62.31% while the
quadrature-point phasor cancellation fraction is only about 0.24. Cancellation
can amplify sensitivity, but it is not extreme enough in that example to
explain away the underlying strain change. Charge reconstruction itself agrees
to about 5e-15 relative. Other receivers/frequencies have different balances;
no single cause is asserted for every trace.

Both source radiation and receiver deformation can change. The saved actuator
radiation and incident-mode receiving tests provide separate diagnostics;
identical total radiated power alone would not establish identical modal phases,
angular content, near fields or receiver strain.

All per-frequency/channel comparisons—including S0/A0/SH incidence, absolute
voltage differences, complex phase differences, and near-zero flags—are saved
in `per-channel-convergence.csv`. A 1e-12 V numeric denominator floor prevents
meaningless near-zero percentages. It is not an instrument noise specification
or a changed acceptance threshold. These are frequency-response comparisons;
they must not be mislabeled as transient wiggle/envelope convergence.

## Quadrature, interface transfer and electrical reconstruction

Changing host/PZT quadrature from (10,8) to (12,10), without changing the mesh,
changes aggregate receiver voltages by at most **6.58e-7%** and defect-induced
voltages by at most **8.49e-6%**. PZT quadrature alone contributes still less.
Thus quadrature does not explain the much larger spatial differences in these
specific tests. This is not a universal prescription for other curved meshes.
The existing GLL implementation is preserved and was not declared invalid.

The optional L2 transfer solves `M_ss T = B_sm`, where both operators are
integrated over the same physical PZT footprint. Force transfer is T.T and
both mechanical matrices use congruence transforms. Constant/linear patch tests,
weak orthogonality and work conservation pass. Affine top-face evaluations are
batched only after checking every geometry control point; a generic curved-face
inverse-map fallback is retained. This is mathematically the same trace
evaluation, not an altered interface law.

[Consistent mesh-tying literature](https://www.sciencedirect.com/science/article/abs/pii/S0045782507001399)
and [work-conservation analysis](https://doi.org/10.1007/s10013-022-00560-9)
support variational/adjoint transfer. Quadrature across nonmatching element
boundaries still needs convergence: uniform subcell refinement is used in the
coarse comparison, rather than claiming exact polygon clipping.

For the two-receiver coarse crossing-interface fixture, nodal versus converged
weak-projection receiver voltages differ by 0.066–0.218%, and subcell levels
2→4 differ by up to 0.00390%. That comparison alone does not explain the much
larger host-order sensitivity. A separate targeted Q3/Q4, eight-body comparison
is recorded in `highorder-contact-001`; it remains an experimental interface
reference, not a silently selected production fix.

The targeted high-order check is especially useful: at 50 kHz the Q3→Q4
receiver difference is 38.55% with nodal tying and 38.71% with weak projection;
at 300 kHz it is 25.88% and 25.91%. Nodal/weak differences on an individual
Q3/Q4 configuration are at most 0.14% in this check. The projection therefore
does **not** remove the dominant spatial sensitivity. Changing the interface
method solely to improve the score would be unsupported.

Potential is reconstructed as
`phi_i = psi_i V + D_ii^-1 B_i.T u`. Terminal electrode charge independently
checks `Q = C V - g.T u`. The six strain-component contributions and quadrature
density contributions are retained. Mechanical and dielectric mean energies
are separately evaluated from KE and D; their sum agrees with
`u* Ksc u / 4 + C |V|² / 4` to 9.75e-14 relative.
This follows the constitutive/weak formulation in
[Abaqus theory](https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-piezoelectric.htm)
and [COMSOL piezoelectricity](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.043.html).
No voltage gain or phenomenological phase shift is introduced.

## Defect geometry, free tractions and local behavior

The geometry audit separates radius/area accuracy from tangent smoothness.
For one arc per quadrant, increasing geometry degree from 2→4 reduces maximum
radius error from 1.078%→0.00909% and area error from 1.178%→0.000174%.
At fixed Q4 displacement degree, that geometry change alters total receiver
voltages by only 0.027–0.278%, but defect-induced voltages by **0.99–1.78%**.
A nearly unchanged total signal can therefore conceal a consequential geometry
error in the small defect signal.

Production's existing finer circle representation is substantially more accurate
than this intentionally coarse fixture. These percentages must not be assigned
to the production plate. Actual wall taper, tool radius, floor flatness and
machining tolerances remain different issues from polynomial shape error.

Traction-free recess walls/floors are imposed as **natural weak boundary
conditions** by the elastic variational form. Independent element assembly
finds no missing surface load or incorrect traction sign. Recovered pointwise
stress need not satisfy zero traction exactly on a coarse FE mesh.

Using a fixed 120 µm physical exclusion around the mouth/floor corner, at 300 kHz
the recovered wall traction norm is 26.5%, 16.3%, 10.0% of the local stress norm
for Q2/Q3/Q4; the floor figures are 7.84%, 8.52%, 5.90%. These are **stress
residual indicators**, not voltage errors or relative errors against a zero
traction denominator. The integration mask has sampling error, and artificial
arc-seam corners remain in the coarse geometry. Strong local traction/stress
convergence is not established. Forcing those stresses to zero after solving
would be an unjustified correction.

Saved remaining-ligament deformation records contain stress RMS, six strain
components, mean elastic/kinetic energies and strain coherence for every
frequency/excitation at Q2/Q3/Q4. Selected detailed Q4 stress/strain maps are
retained. Sharp re-entrant point-stress maxima are not used as acceptance
metrics. Local energy or voltage peaks alone do not prove a resonance pole.

The clamped-base fixture PZT's lowest resonance is about 2.00 MHz without a
bond, and 1.38/0.847/0.445 MHz with the specified synthetic 5/20/80 µm bonds.
This does not establish the full radiating defect system's resonances.
Six center frequencies and small increments are insufficient for an exhaustive
complex-pole/resonance analysis.

## Adhesive and parameter sensitivity

The new bond is an explicit linear elastic Q2 volume, joined conformingly to
the PZT, with its own full consistent mass. No dielectric DOFs are assigned to
the mechanical adhesive below the grounded wafer electrode. The synthetic
properties E=3 GPa, nu=0.35, rho=1200 kg/m³ are recorded test inputs and
**are not identified salol properties**. No source-specific loss factor was fitted.

The two-body fixture's receiver voltage differs from perfect bonding by about
58–99% for these 5–80 µm layers. This demonstrates sensitivity, not a prediction
of the user's experiment. In a purely numerical h→0 test, the discrepancy
falls to about 0.36–0.40% at an unrealistically thin 0.01 µm. Mass and affine
normal-energy tests also pass. The
[resolved-transducer/adhesive literature](https://doi.org/10.1016/j.ijsolstr.2017.06.031)
supports treating stress transfer as a genuine modeling input, rather than an
arbitrary receiver gain.

Thin resolved layers introduce high frequencies. For example, the 5 µm
clamped component's plain central-difference limit is about 1.57 ns. This is
not the full LTS limit; it shows why a resolved bond cannot be dropped into
the old 4–5 ns configuration without new regional stability and temporal checks.
No production time step or LTS integration formula was changed.

Matched intact/defective controls also examine diameter/depth ±1%, position
±20 µm and frequency ±0.5% around all six carriers. Complete voltages and
defect differences are retained. Their absolute physical sensitivities remain
uncertain because the underlying coarse spatial problem is not converged.
These variations must not be used to randomize away numerical errors.

The two-recess test evaluates `V12 - V1 - V2 + V0`, with identical source,
receivers and boundary conditions. This interaction contribution grows from
0.49% at 50 kHz to 10.79% at 300 kHz relative to the double-defect signal.
The serial join is a conforming assembly, not addition of two isolated
waveforms. It remains a periodic-cell example; general overlapping defects,
crack contact and production multi-defect meshing were not implemented.

## Independent verification and remaining gates

- New curved-Q2 PZT stiffness, consistent mass, coupling and dielectric blocks
  agree with independently assembled NGSolve forms to **3.20e-15** relative.
- Independent curved Q4/G4 aluminum element checks agree to **6.33e-14**.
- Analytical SH0 and Rayleigh–Lamb comparisons separate continuum dispersion
  from discrete assembly correctness.
- Regression tests cover old/new references, power/reciprocity, geometry
  refinement, bond mass/energy, potential/charge reconstruction, trace transfer
  and the separate bounded assembly path. No solver implementation was replaced.
- All **19** focused regression tests pass: ten previous tests and nine new
  tests. These are component/algebra tests, not a physical convergence pass.
- The initial Q4 preparation hit the original 7,000-DOF reference allocation
  guard before solving. The separate bounded assembler supports these small
  10,755-DOF cases after resource screening. The original guard is unchanged.
  Completed Q3 results were preserved and not rerun. The failure note is retained.

Before physical acceptance or production speed tuning:

1. Establish coupled voltage and defect-difference spatial convergence, with
   adequate aluminum resolution at **each PZT contact** as well as the recess.
   Compare interface methods on converged meshes; do not select one solely
   because it changes a score favorably.
2. Qualify geometry smoothness and stress/traction convergence separately from
   total-signal convergence. Use actual corner/tool geometry where relevant.
3. Compare against an isolated-defect analytical/independent FEM scattering
   reference with controlled angular modal extraction, not just this periodic
   waveguide. All discrete modes retained here do not imply a complete
   continuum near-field basis.
4. Identify actual bond, damping/dielectric loss, instrument loading and source
   properties before predicting measured voltage amplitudes. Causal broadband
   loss and actual supports remain unvalidated.
5. Requalify the coupled transient method, mass-compatible fine partition and
   mesh-specific LTS stability/time accuracy before adopting resolved adhesive
   or other new component choices. Frequency-domain conservation is not a
   transient or full-system validation.

The prior production optimizations may remain algebraically valid. They do not
resolve these physical/numerical accuracy gaps. No full-system accuracy,
training-data acceptance, optimal mesh or production runtime benefit is claimed.

## Files and reproduction

New operators are `defect_ports_research.py`, `defect_bond_research.py`,
`defect_contact_research.py`, `defect_electrical_fields.py` and
`defect_scattering_diagnostics.py`. The earlier implementations remain intact.
The machine-readable evidence is
[defect-physics-phase2.json](evidence/defect-physics-phase2.json).

All raw results are under this worktree's `outputs/defect-physics-phase2/`:
`run-001`, `order-001`, `supplement-001`, `limits-001`, `geometry-001`,
`highorder-contact-001`, `local-fields`, plus receiver/charge/radiation and
limiting-absorption reports. `per-channel-convergence.csv` contains individual
results; `voltage-convergence.png` plots the measured complex differences.
NPZ files preserve physical displacements and voltages, not only summaries.

Example commands, each with a **new** output directory:

```powershell
python -m unittest discover -s tests -p "test_defect*research.py" -v
python -m examples.defect_physics_phase2 --output outputs/defect-physics-phase2/new-main
python -m examples.defect_phase2_order --output outputs/defect-physics-phase2/new-order
python -m examples.defect_phase2_supplement --input outputs/defect-physics-phase2/new-main --output outputs/defect-physics-phase2/new-supplement
python -m examples.defect_phase2_limits --output outputs/defect-physics-phase2/new-limits
python -m examples.defect_phase2_geometry --output outputs/defect-physics-phase2/new-geometry
python -m examples.defect_phase2_highorder_contact --output outputs/defect-physics-phase2/new-contact
```

The project's isolated portable Python needs the same `sys.path.insert(0,'.')`
bootstrap documented in the [first report](defect-physics-accuracy.md).
Collection scripts default to the completed named study folders; their folder
bindings should be updated explicitly for a differently named study rather than
silently mixing runs. No command here launches RunPod or a full plate.
