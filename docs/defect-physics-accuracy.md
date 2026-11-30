# Defect physics accuracy investigation

Research branch: `research/defect-physics-accuracy`, starting at `a2b6c8f`.
This investigation adds separate component references and diagnostics. **No
existing tracked file, production setting, physical parameter, or LTS solver was
changed.** SHA-256 verification covers all 1,060 original tracked files; selected
solver hashes and numerical evidence are in
[the evidence record](evidence/defect-physics-accuracy.json).

## Main conclusions

1. The mapped defect solver already solves **three-dimensional vector linear
   elasticity**. S0, A0, SH, evanescent fields, local deformation, interference,
   and mode conversion are not absent terms that need artificial corrections.
   Their accuracy depends on geometry, spatial resolution, quadrature, time
   resolution, boundary conditions, and the transducers actually modeled.
2. The established embedded-recess workflow uses mechanical force patches and
   area-average **displacement** probes. It does not contain the complete
   electromechanical bodies and electrode circuits from the newer intact-plate
   spectral-PZT workflow. Calling its displacement traces measured PZT voltage
   would be incorrect. A separate bounded coupled-defect reference is now
   implemented and independently checked; it is **not** a production replacement.
3. Same-quadrature agreement with another FEM library verifies implementation,
   not quadrature or continuum accuracy. Curved stiffness integrands contain
   inverse Jacobians and generally need an actual integration-convergence check.
4. The small tests identify significant spatial/interpolation and resonance
   sensitivities. They do **not** establish a wrong governing elastic equation
   or certify the production defect mesh. The deliberately coarse finite test
   fixtures must not be treated as measurements of production error.
5. A confirmed diagnostic defect exists in some older research scripts:
   `sum(abs(g_i*u_i))` is not an origin-independent measure of internal charge
   cancellation. The new diagnostic sums element strain-charge contributions.

## Source review and classification

| Concern | What exists | Classification and necessary action |
|---|---|---|
| Aluminum elasticity | `mapped_tensor.py:local_action` evaluates all symmetric-strain components and isotropic Lamé stress in physical coordinates. Natural exposed-face tractions are zero. | Present. Independent strain-matrix and NGSolve checks found no Jacobian, shear-factor, or assembly error in the tested elements. |
| Defect geometry | `recess_hex.py`, `compact_recess.py`, `embedded_recess.py` remove material for a conforming circular backside flat-bottom recess. | Present for this geometry family. Not a general crack/contact/plasticity model; the mapped family supports one recess. |
| Coupled PZT excitation and reception | `spectral_piezoelectric.py`, `spectral_pzt_sparse.py`, and `piezoelectric.py` contain full 3D constitutive/electrode building blocks. Optimized full-plate adapters target the rectangular/local-aluminum layout. `mapped_patches.py:102,182` explicitly describes mechanical loads/probes, not voltage. | Missing connection in the established defect workflow, not missing throughout TRAXIS. Added a research connection with consistent host/body mass and reciprocal interface forces. |
| Secondary scattering from passive PZTs | A PZT affects mechanics only when its mass, stiffness, coupling and electrical condition enter the operator. An observation-only receiver does not do that. | All eight bodies are included in the principal new fixture. Removing seven changes actuator charge, particularly near fixture resonances. No claim that the same percentages apply to a full plate. |
| S0/A0/SH and near fields | Three displacement components, full 3D stresses and actual traction-free walls/floor permit these fields. | Inherent but not independently converged for every production defect. Top/bottom voltage sum/difference is not a universally pure modal decomposition with one-sided damage or transducers. |
| Resonance and local stress | Geometry and the elastic/electrical matrices naturally produce them. | Inherent. Sharp re-entrant corners can have singular point stress; use spatially averaged stress, energy and voltages, or a measured fillet, rather than accepting a divergent corner maximum. |
| GLL integration/mass | `mapped_tensor.py:87` builds GLL stiffness and positive diagonal GLL host mass. Other FEM backends retain consistent mass. | A legitimate SEM approximation, not automatically an implementation error. Added independent over-integrated Gauss/consistent-mass references and separate integration sweeps. |
| Mesh transitions | Embedded patch/exterior topology shares nodal displacement traces; it does not introduce a material impedance jump by design. | No missing continuity condition found. Discrete dispersion and resolution changes can still scatter waves. The refined exterior test changes actual element counts; an earlier no-op refinement trial is retained as superseded evidence. |
| Adhesive stress transfer | `pzt_bond.py:8` already supplies a coincident thin elastic spring layer with area/endpoint-lumped mass, used by the older body adapter. | Existing approximation, not a resolved adhesive volume and not connected to the new curved reference. It excludes adhesive viscoelasticity, finite geometric offset, failure and debonding. Do not invent salol properties or fit them to hide numerical errors. |
| Losses | `damping.py` explicitly describes a nominal narrowband, whole-assembly mass-proportional model. The current exact spectral component is lossless. | Separate broadband mechanical, dielectric and coupling losses remain uncalibrated/unconnected to this defect reference. A single frequency-specific damping coefficient cannot establish correct broadband attenuation. |
| Electrical boundary conditions | Existing electrode formulation supports equipotential electrodes, electrostatic condensation, capacitance and parallel RC loads at component level. | Verified in the new coupled reference. Actual source impedance, cable capacitance and instrument loads remain specimen-specific inputs. No instrument was guessed. |
| Supports and external boundaries | Free outer surfaces reflect waves physically; clamped/prescribed boundaries alter the problem. | Must reproduce the experiment. The new modal patch tests have reflecting driven outer edges and therefore are not unbounded scattering matrices. |
| Stability and temporal accuracy | LTS requires a valid fine projector, mass closure and stability of the actual effective operator, not just an isolated element CFL estimate. | Added paired small defect/intact tests that call the unchanged `local_time.lf2_step`. Production mesh-specific limits remain unverified by these tests. |
| Material and manufacturing variation | Homogeneous isotropic aluminum and ideal machined recess are explicit assumptions. | Elastic constants, thickness, residual ligament, wall taper, floor flatness, tool radius, roughness, residual stress, PZT placement/bond and temperature need measured tolerances. No artificial mode gains or phase shifts were added. |

`traxis/fem.py` also retains the older linear-tetrahedral elastic reference;
`highorder.py:89` supplies independent high-order H1 forms with consistent mass.
Their existence does not mean their mesh/geometry or outputs are converged or
electrically coupled. None of these reference implementations was overwritten.

## Governing equations and professional comparisons

The small coupled reference uses

\[
\rho\ddot u=\nabla\cdot\sigma,\quad
\epsilon=\operatorname{sym}\nabla u,\quad
\sigma=C^E\epsilon-e^TE,\quad
D=e\epsilon+\varepsilon^S E,\quad
E=-\nabla\phi,\quad \nabla\cdot D=0.
\]

Engineering shear uses the existing `xx, yy, zz, yz, xz, xy` convention.
The electrostatic approximation has no electrical inertia. The existing
conversion from compliance, strain coefficients and free permittivity to
`C^E`, `e` and clamped `epsilon^S` is retained.

| Reference | Relevant comparison and scope |
|---|---|
| [Abaqus/Standard piezoelectric theory](https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-piezoelectric.htm) | Its coupled displacement/potential weak equations provide the constitutive and sign-convention reference. Our block matrices were also independently assembled in NGSolve. No licensed Abaqus run was performed. |
| [COMSOL Piezoelectricity, Time Explicit](https://doc.comsol.com/6.4/doc/com.comsol.help.aco/aco_ug_multiphysics_couplings.14.27.html) | Couples elastic waves and electrostatics. This supports retaining full electrical/mechanical feedback rather than treating a displacement patch as a voltage sensor. It does not require copying COMSOL's discretization. |
| [COMSOL piezoelectric losses](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_modeling.05.109.html) | Distinguishes loss mechanisms. Constant complex harmonic coefficients are not automatically a causal transient material model. Loss settings were not fitted or silently added. |
| [CIVA guided-wave formulation, Chapuis et al.](https://www.extende.com/files/extende/publications/2012_WCNDT_Chapuis_GuidedWaves_EN.pdf) | This historical formulation combines modal propagation, transducer coupling and a local defect problem with transparent interfaces. Its equivalent-stress transducer approximation should not be described as an explicitly meshed PZT body. It demonstrates why local reflecting-box results cannot be called infinite-plate reflection/transmission coefficients. Current CIVA capabilities can differ from this 2012 paper. |
| [Pogo, Huthwaite 2014](https://doi.org/10.1016/j.jcp.2013.10.017) | Establishes GPU explicit elastodynamic FEM and comparison with Abaqus. It supports the full vector-elastic approach; this source alone does not establish Pogo's electrode-circuit capability or validate TRAXIS voltages. |

For mode-converting circular recess scattering, [Grahn 2003](https://doi.org/10.1016/S0165-2125(02)00051-3)
uses Lamb and SH expansions including propagating **and evanescent** modes.
This supports retaining near fields around the recess rather than filtering
them out. [The 3D scattering-matrix study](https://doi.org/10.1080/10589759.2022.2162050)
also separates angular far-field modal amplitudes; displacement components
on a nearby circle are insufficient substitutes. An appropriate independent
unbounded S-matrix comparison remains outstanding.

GLL mass is a standard SEM choice, as described by
[Komatitsch and Tromp](https://doi.org/10.1046/j.1365-246x.1999.00967.x).
[Li, Appelö and Zhang](https://arxiv.org/abs/2103.00400) establish high-order
accuracy under their stated regularity/mapping assumptions. Neither result
licenses ignoring sharp-corner resolution, nor implies that full consistent
mass always gives a better phase error on every coarse mesh.

## Implemented research improvements

All are new files, independently selectable through the commands below:

- `traxis/defect_accuracy.py`: FP64 curved strain-matrix elasticity with
  independent directional Gauss rules and full consistent mass; the original
  GLL rule can be reproduced. Strict 12,000-DOF / 512 MiB assembly forecasts
  prevent accidental production assembly. Includes exposed-surface inverse
  mapping, analytical S0/A0/SH0 fields, strain/stress/energy extraction and
  near-zero-safe difference metrics.
- `traxis/defect_piezo_research.py`: bounded frequency-domain coupling of curved
  defect hosts to complete Q2 PZT bodies. Both host and body mass are retained;
  no voltage scaling, timing shift or mode correction is fitted. Contact
  displacement uses `T`, force uses `T.T`; tied-body matrices use `T.T K T` and
  `T.T M T`. Passive bodies remain in the system. Only explicitly supported
  top-mounted, +z-poled orientation is accepted.
- Exact interior-potential elimination gives
  `Ksc = KE + Bi Dii^-1 Bi.T`, `g = B psi`, `C = psi.T D psi`.
  For `exp(+i omega t)`, mechanical forcing from a specified voltage is `-g V`
  and `Q = C V - g.T u`. An unknown loaded port has block
  `-(C+Cin) + i/(omega R)`. Electrode scaling improves conditioning without
  changing units or solutions.
- Element charge is reconstructed as `q_e = u_e.T B_e psi_e`; its sum is
  checked against `g.T u`. Open-circuit **free electrode charge** is zero;
  strain-generated charge need not be zero. Element cancellation still
  depends on partition resolution and is not itself a mesh-invariant physical
  observable; net charge and voltage must converge.
- The separate analytical Lamb reference extends the existing deliberately
  restricted search to `f*t/cT < 0.49`, checking free-face traction and Navier
  residuals. Production `dispersion.py` is untouched. The original `0.25`
  guard otherwise excludes 250/300 kHz on the nominal 3.175 mm plate.

A general consistent host mass must **not** be dropped into a diagonal-mass
LTS adapter. The fine projector must be mass self-adjoint/closed; otherwise
the time integration proof no longer applies. The new coupled harmonic
reference is therefore not advertised as a drop-in production LTS solver.

## Numerical evidence

The main fixture is **24 × 20 × 3.175 mm**, with a 6 mm diameter, 1.2 mm deep
backside recess and eight PZTs. Nominal aluminum: E=68.9 GPa, nu=0.33,
rho=2700 kg/m³. PZT coefficients come from the existing traceable
[Noliac NCE51 datasheet](https://www.mmech.com/images/stories/Technologies/Piezo%20Ceramics/Noliac_CEramics_NCE_datasheet_1404.pdf).
The fixture bodies are deliberately tiny/coarse: radius 1.2 mm, thickness
0.2 mm, **four-sided polygon**, Q2, one radial and one thickness subdivision.
Their 36.34% polygon area deficit makes them suitable for verification and
sensitivity tests, **not** actual transducer predictions. They are not the
user's STEMINC hardware or production 6/8-ring meshes.

The lossless fixture is driven by 1 V at port 0; seven other ports are open.
The main defective model has 2,313 mechanical DOFs. `run-003` completed in
97.73 s with peak process RAM 435 MiB, locally on CPU. It includes all six
frequencies, independent radial/circumferential/thickness/exterior variations,
18 finite-patch incident-mode tests, and nine diameter/depth pairs with
matched intact controls. The wavelength tests and field postprocessing are
also local, small-model operations. No GPU/full-plate run or RunPod action ran.

### Implementation verification

| Check | Measured discrepancy |
|---|---:|
| Independent NGSolve curved elastic stiffness | 2.08e-15 relative |
| Independent NGSolve consistent mass | 2.94e-15 relative |
| Independent native PZT stiffness/coupling/dielectric blocks | 1.62e-15 relative maximum |
| Uncondensed vs condensed loaded voltage, six frequencies and three RC cases | 2.53e-15 relative maximum |
| Loaded electrical/mechanical power balance | 1.37e-13 relative maximum |
| Electrical reciprocity | 1.10e-14 relative maximum |
| Rigid elastic action / affine energy | 2.30e-17 / 3.34e-15 relative |

Ten additional regression tests pass, including all columns of selected
original GLL elements, strain/stress energy consistency, electrode open/short
limits, charge reconstruction, refusal to tie a PZT to a nonexistent bottom
surface above the recess, and unsupported-orientation rejection.

These results verify finite-dimensional assembly and algebra. They do not
prove that the chosen small spatial mesh resolves a real wave experiment.

### Quadrature accuracy of coupled voltages

Maximum across the seven receiver channels, compared at the **same mesh** to
12-point Gauss integration per direction. PZT quadrature stays at six points.
No waveform shifts, polarity changes or amplitude fits were used.

| kHz | Gauss6 voltage difference | Gauss6 defect-minus-intact difference | Gauss10 defect-minus-intact difference |
|---:|---:|---:|---:|
| 50 | 0.01439% | 0.02060% | 0.0000200% |
| 100 | 0.03871% | 0.00886% | 0.0000070% |
| 150 | 0.02651% | 0.02700% | 0.0000236% |
| 200 | 2.35487% | 0.17412% | 0.0001005% |
| 250 | 0.06294% | 2.90255% | 0.0014231% |
| 300 | 0.06876% | 1.73313% | 0.0014399% |

The Gauss10/Gauss12 pair passes a **component-only 0.01% integration check**
for both total and defect-induced voltages. This is a successive-reference
check, not a rigorous bound to infinite quadrature. Independently varying PZT
quadrature from six to ten points changes fixture voltages by at most
9.53e-9%. Here, host integration dominates that particular quadrature error.

Large GLL/consistent-mass and spatial-refinement differences occur on this
coarse reflecting fixture. They mix different mass discretizations and shifts
of finite-box resonances; they cannot be interpreted as the production solver's
error percentage. Even a large element matrix norm difference is not the same
as a comparable waveform error. Spatial cases use Gauss6 and are diagnostic,
not certified spatial convergence. CSV/JSON retain every channel, including
large/unsuccessful comparisons and absolute voltage differences.

### Temporal defect-induced voltage accuracy

A separate **12 × 12 mm** clamped small fixture, Q1/GLL faceted aluminum and two
Q2 bodies, runs for 2 microseconds. A complete generalized eigenbasis supplies
an independent analytical sinusoidal-startup solution. The first coarse-step
state is initialized exactly to isolate subsequent recurrence error. The
existing LTS function runs unmodified; the fine region contains 156 DOFs out
of 372 intact / 360 defective DOFs, with zero measured mass-closure error.

| kHz | H=9.3897 ns, h=4.6948 ns | H=4.6948 ns, h=2.3474 ns | H=2.3474 ns, h=1.1737 ns |
|---:|---:|---:|---:|
| 50 | 0.19143% | 0.04735% | 0.01179% |
| 100 | 0.19588% | 0.04845% | 0.01206% |
| 150 | 0.20350% | 0.05034% | 0.01253% |
| 200 | 0.21459% | 0.05309% | 0.01322% |
| 250 | 0.22959% | 0.05681% | 0.01414% |
| 300 | 0.24904% | 0.06164% | 0.01535% |

Entries are raw relative L2 errors of **defect voltage minus intact voltage**,
compared with the exact finite-system solution. Steps are adjusted down
slightly to end on the same 2 microsecond time; printed values above are rounded.
The actual p=2 effective operator has spectrum `0 < H² lambda_eff < 1.597`
on the largest tested step, below the theoretical cutoff 4. This test exhibits
approximately second-order error reduction. It does not establish long-record
phase accuracy or stability on another mesh. [Grote and Mitkova](https://arxiv.org/abs/1205.0654)
provide the LTS basis; an isolated `2/sqrt(lambda_max)` estimate is insufficient
for a general regional split.

### Physical length scales and geometry

Analytical infinite-plate wavelengths for the actual nominal aluminum/thickness:

| kHz | S0 mm | A0 mm | SH0 mm |
|---:|---:|---:|---:|
| 50 | 106.990 | 23.461 | 61.947 |
| 100 | 53.437 | 15.744 | 30.973 |
| 150 | 35.560 | 12.244 | 20.649 |
| 200 | 26.598 | 10.132 | 15.487 |
| 250 | 21.200 | 8.683 | 12.389 |
| 300 | 17.581 | 7.613 | 10.324 |

The diagnostic host has GLL gaps up to 6 mm in-plane. At 300 kHz, sampling an
exact contact wave on it gives up to 4.30% S0 and 40.66% A0 surface-displacement
differences; the corresponding forced-contact voltage differences reach
15.0% and 68.4%. These are **coarse-fixture interpolation sensitivities**, not
production wave errors or a coupled propagating-wave experiment. Symmetric
SH0 receiver voltages are essentially zero; absolute differences are retained
and relative voltage percentages are withheld.

Polynomial circle geometry is separately measurable. For a 15 mm recess
radius, geometry degree 2 with one arc per quadrant has 1.078% maximum radial
error. Geometry degree 3 with **12 arcs per quadrant**, the established full
embedded-grid default, has only 0.0000153% maximum radial error. Thus coarse
fixture geometry errors must not be attributed to that production default.
Actual tool radius, corner fillet, taper, floor thickness and tolerances remain
different questions from polynomial approximation error.

### Charge cancellation and passive-body sensitivity

Adding a rigid millimeter-scale translation to the same nanometer-scale
strain field changes the **unsigned nodal** `g_i*u_i` sum by a factor of
3.54 million, although the net/element-generated charge changes only about
5e-9 relative because of floating-point cancellation. This confirms that a
nodal cancellation score can misdiagnose a physically unchanged field.
The new element diagnostic avoids that interpretation; converging the net
voltage remains necessary.

Retaining all eight fixture bodies instead of only the actuator changes its
generated charge by approximately 0.0012%, 0.0015%, 0.277%, 0.215%, 18.65%,
and 75.39% at increasing frequencies. The large high-frequency values are
sensitive to lossless finite-fixture resonances and coarse meshes. They show
that passive bodies can matter, not that these are the corrections required
for the user's full plate. Illustrative 1 Mohm/100 pF loads and damping used
in power checks are explicitly labeled test inputs, not identified equipment.

## Remaining accuracy work and adoption criteria

- The new reference has not been integrated into a production transient defect
  workflow. That requires a correct general mapped-host mass/interface adapter
  and its own unchanged-algorithm LTS qualification.
- Independent NGSolve agreement validates assembly, not experimental agreement.
  No COMSOL, CIVA, Abaqus or Pogo executable comparison was run.
- The finite modal fixture records angular radial/tangential/normal fields for
  S0, A0 and SH0 incidence. It does not extract power-normalized modal R/T
  coefficients or separate evanescent fields. A transparent/PML or analytical
  modal exterior, checked for convergence, is needed for an unbounded-scattering
  benchmark. Physical full-plate edges instead need their real supports.
- Separate h/p refinement in radius, angle, exterior and remaining ligament is
  needed with quadrature and temporal error comfortably below the spatial
  target. Pulse bandwidth, conversion-generated short scales and evanescent
  decay lengths matter as well as the center-frequency wavelengths above.
- The geometry sensitivity sweep covers radii 2/3/4 mm and depths
  0.6/1.2/2.5 mm, six frequencies, all seven receivers, and matched controls.
  It is not spatial/time convergence at each geometry. No optimal mesh is
  selected or claimed here.
- For small defect signals, report absolute voltage error and a declared
  near-zero floor together with relative error. Convergence of a large intact
  trace alone can conceal substantial error in its defect-induced difference.
- Full 3D adhesive geometry/loss, actual source/readout electronics, measured
  PZT tensor data and material tolerances remain physical inputs to obtain.
  [PWAS tuning literature](https://doi.org/10.1177/1045389X05050106) supports
  sensitivity to size, wavelength and bonding; it does not identify this user's
  missing bond properties.
- Peak corner stress, all-frequency phase, broadband loss, boundary reflection
  and scattered-mode energy balance remain unvalidated for the production
  model. No training-data or full-system accuracy acceptance is implied.

## Reproduction and saved evidence

From this worktree, with normal Python import behavior:

```powershell
python -m unittest discover -s tests -p test_defect_accuracy_research.py -v
python -m examples.defect_physics_audit --output outputs/defect-physics-audit/new-audit --extended
python -m examples.defect_temporal_checks --output outputs/defect-physics-audit/new-time
python -m examples.defect_field_diagnostics --input outputs/defect-physics-audit/new-audit --output outputs/defect-physics-audit/new-fields
python -m examples.defect_audit_summary --input outputs/defect-physics-audit/new-audit --output outputs/defect-physics-audit/new-summary
```

The project's isolated portable runtime needs its import-path bootstrap:

```powershell
& "C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.venv\portable-runtime\python.exe" -c "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('examples.defect_physics_audit',run_name='__main__')" --output outputs/defect-physics-audit/new-audit --extended
```

Raw saved evidence is in this worktree's `outputs/defect-physics-audit/`:
`run-003` is the completed main study; `temporal-001`, `fields-001` and
`summary-001` contain independent timing, stress/contact and Gauss12-reference
analysis. NPZ files retain displacement/voltage/charge and stress fields;
JSON/CSV retain per-frequency/channel metrics, configuration, time, memory,
residuals and limitations; PNG retains the voltage sensitivity plot.
`run-001` and `run-002` are earlier diagnostic passes, preserved rather than
overwritten. The unrefined exterior comparison in `run-002` is superseded by
the actual exterior refinement in `run-003`.
