# Coupled defect accuracy: local aluminum contact resolution

Branch: `research/defect-physics-accuracy`, continuing from `30d552a`.

**Contact-region spatial resolution is a confirmed source of substantial voltage
sensitivity in this small reference model. The latest refinements reduce the
differences but do not establish 1% convergence. Consequential accuracy questions
remain; this is not a production validation or a reason to resume speed tuning.**

All 1,090 previously tracked files remain byte-for-byte unchanged, verified with
SHA-256. All new implementation and diagnostic files are separate. The original
LTS algorithm, production physics, mesh settings, time steps, reference solvers,
and acceptance thresholds are unchanged.

No full-plate simulations, shortened full-plate simulations, or RunPod operations
were performed. These are local CPU FP64/complex128 frequency-domain components.

## Controlled experiment

The specimen and ports are those of [the preceding investigation](defect-physics-phase2.md):
16 x 12 x 3.175 mm, a radius-1.2 mm/depth-1.2 mm circular recess, y-periodic
boundaries, and discrete outgoing waveguide ports in x. It is a periodic array
component, not an isolated defect in an infinite plate. All eight PZT bodies are
retained, with the same curved Q2 PZT mesh, NCE51 material profile, radius 0.8 mm,
thickness 0.2 mm, full consistent mass, electrostatics and electrode conditions.
An ideal 1 V source drives port 0; ports 1--7 are open circuit. These are synthetic
verification conditions, not identification of the user's hardware or adhesive.

Only selected exterior aluminum parent columns are enriched in x and y. The
curved recess, through-thickness layers, unselected columns, and outer port
traces remain unchanged. The 2.4 mm-wide fine intervals enclose either the
actuator, receiver 1, or both. Preserved coarse parent cuts are included in the
fine grid. Actual element widths can therefore be smaller than the target width.
The finest Q2 target width is 0.4 mm; no production resolution was increased.

| Configuration | Aluminum field | Refined contact region | Target spacing (mm) | Defective / intact joint DOFs |
|---|---|---|---:|---:|
| q2-both-2 | Q2 | Actuator and receiver 1 | 1.2 | 5,379 / 5,481 |
| q2-both-4 | Q2 | Actuator and receiver 1 | 0.6 | 7,599 / 7,701 |
| q2-both-6 | Q2 | Actuator and receiver 1 | 0.4 | 10,779 / 10,881 |
| q3-source-2 | Q3 | Actuator | 1.2 | 8,445 / 8,805 |
| q3-source-4 | Q3 | Actuator | 0.6 | 11,973 / 12,333 |
| q3-receiver-2 | Q3 | Receiver 1 | 1.2 | 8,445 / 8,805 |
| q3-receiver-4 | Q3 | Receiver 1 | 0.6 | 11,973 / 12,333 |
| q3-both-2 | Q3 | Actuator and receiver 1 | 1.2 | 11,091 / 11,451 |

Eight configurations, intact and defective, at 50, 100, 150, 200, 250 and 300 kHz
give **96 new harmonic solves**. The 24 completed coarse reference responses
were reused with recorded file hashes; no coarse baseline was rerun.

## Separate variational enrichment

`traxis/defect_local_refinement_research.py` replaces whole Cartesian exterior
parent columns. It rejects intersections with the curved recess. Side hanging
nodes follow the original coarse trace polynomials. With expanded displacement
`u_expanded = P u_free`, both matrices use the same congruence:

```
K_free = P.T K_expanded P
M_free = P.T M_expanded P
```

The consistent mass remains fully populated where required by constraints.
For a coarse-to-fine embedding R, every enriched host reproduces the original
coarse variational problem: `R.T K_free R = K_coarse`, and likewise for mass.
Across the tested configurations the maximum relative discrepancies are
**5.91e-16 for stiffness and 8.44e-16 for mass**. These identities validate the
assembly; they do not imply that the enriched solution equals the coarse solution.
Each mesh contains the original coarse space, but successive 0.6/0.4 mm grids
need not be nested in one another.

This is standard constrained Galerkin assembly. deal.II documents both hanging
node elimination and why constraint projection can create off-diagonal mass
entries even from element-diagonal mass. Here the starting mass is already
consistent. [Constraint documentation](https://dealii.org/9.3.3/doxygen/deal.II/group__constraints.html),
[wave-equation mass discussion](https://dealii.org/9.4.0/doxygen/deal.II/step_48.html).

Unchanged elements use the preceding over-integrated Gauss assembly. New affine
elements use exact tensor-product stiffness and consistent mass, independently
checked against Gauss strain-matrix integration. Cached matrices are keyed by
their actual dimensions, without approximate geometry or modified coefficients.
The PZT contact and transpose force transfer remain those of the nodal reference.

## Voltage resolution results

These are **complex harmonic voltage differences**, not transient waveform,
arrival-time, or real-experiment errors. Every percentage uses the second,
finer configuration as denominator. The seven passive receivers are combined
by relative L2 norm; the prescribed 1 V source is excluded. No gain, phase,
delay, or material fitting is applied. Defect-induced voltage is the matched
`V_defective - V_intact` difference for each configuration.

| kHz | Q2 1.2 to 0.6 mm: complete V (%) | Q2 0.6 to 0.4 mm: complete V (%) | Q2 0.6 to 0.4 mm: defect-induced V (%) | Q2 0.6 to 0.4 mm: receiver 1 V (%) |
|---:|---:|---:|---:|---:|
| 50 | 3.147 | 1.284 | 1.287 | 3.002 |
| 100 | 2.915 | 1.286 | 1.469 | 3.100 |
| 150 | 2.839 | 1.598 | 2.384 | 3.248 |
| 200 | 3.557 | 2.218 | 1.960 | 3.408 |
| 250 | 3.536 | 2.522 | 2.123 | 3.653 |
| 300 | 3.283 | 2.880 | 2.389 | 3.993 |

The smaller change at the last refinement is encouraging, especially at lower
frequencies. Every final aggregate complete-voltage difference still exceeds
1%, and the selected receiver is farther away. **Neither 1% nor 0.1% convergence
is established.** These level differences do not bound the remaining error.

At Q3, refining the actuator and receiver independently also changes the
response. Keeping other contacts fixed isolates which enriched region matters;
it does not split global physics into independent actuation/measurement errors.
A changed passive body can scatter waves and affect the entire solution.

| kHz | Actuator 1.2 to 0.6 mm: all receivers V (%) | Same: defect-induced V (%) | Receiver 1 region 1.2 to 0.6 mm: all receivers V (%) | Same: selected receiver V (%) |
|---:|---:|---:|---:|---:|
| 50 | 4.197 | 4.112 | 1.390 | 5.960 |
| 100 | 4.189 | 4.134 | 0.888 | 5.908 |
| 150 | 4.137 | 4.118 | 2.271 | 5.277 |
| 200 | 4.306 | 4.264 | 2.833 | 5.536 |
| 250 | 4.311 | 4.282 | 3.111 | 5.534 |
| 300 | 4.280 | 4.310 | 3.260 | 5.518 |

The 0.888% aggregate at 100 kHz does not establish convergence: its selected
receiver still changes 5.908%. Other six receiver contact regions, the defect
neighborhood and the far field are not refined in these comparisons.

## What the saved strain and charge show

Reconstructed 120 actuator/receiver PZT fields from saved solutions, without
another propagation solve. Electrical potentials, six strain contributions to
generated charge, electrode balance, and energies use the unchanged PZT
operators. Full per-frequency values are in the evidence JSON.

- For the final Q2 0.6 to 0.4 mm change, selected receiver amplitude ratios are
  **1.0300--1.0399**, with phase differences only **-0.0963 to +0.0212 degrees**.
  All seven receiver phase differences remain within 0.325 degrees. These
  particular residual differences are predominantly amplitude changes, rather
  than a common timing or phase shift.
- With Q3 receiver-only refinement, receiver displacement differences are
  **0.23--0.64%**, while its strain differences are **7.84--10.66%** and voltage
  differences **5.28--5.96%**. A nearly unchanged displacement magnitude does
  not imply accurate gradients or integrated charge.
- With Q3 source-only refinement, actuator strain changes **5.65--5.77%** and
  the seven receiver voltages change about **4.14--4.31%**. Local actuation
  deformation matters even when the far-field Lamb wavelength is long.
- Charge cancellation remains present, rather than being deleted or corrected.
  For final Q2 receiver refinement, cancellation fractions change by only
  about **0.0026--0.0087**, while strain and net voltage still change. Cancellation
  alone is not an explanation for all of these discrepancies.
- Independent reconstructed strain-charge sums agree with the existing
  electrical operator to **1.76e-14 relative**, electrode balances to
  **7.43e-15**, and separated internal-energy identities to **5.48e-13**.
  No charge arithmetic error was found by these tests.

PZT excitation and sensing depend on distributed electromechanical coupling,
not merely the displacement at one point or the far-field wavelength. That
physical basis is consistent with the literature; the numerical magnitudes
above are our measurements, not published experimental validation.
[Giurgiutiu, tuned PWAS excitation/detection](https://doi.org/10.1177/1045389X05050106),
[fully coupled electromechanical model](https://arxiv.org/abs/1302.6503).

## Conservation, stability scope, cost and preservation

Maximum harmonic linear residual: **1.87e-14**. Maximum relative radiated/source
power imbalance: **1.06e-13**. Maximum open receiver electrode residual charge:
**2.45e-26 C**. These establish algebraic and conservation consistency for the
discrete model, not mesh accuracy. The outgoing ports use the unchanged discrete
waveguide method, including evanescent branches. [Duhamel, Mace and Brennan](https://doi.org/10.1016/j.jsv.2005.11.014).

An element-Rayleigh calculation for the **aluminum host only**, including the
constraint congruence, gives sufficient uniform central-difference steps of
13.328 ns (Q2 both-6) and 8.559 ns (Q3 source-4). These are numerical element
bounds with a roundoff margin, not interval certificates. They exclude all PZT
bodies/electrical condensation and are **not coupled-system or LTS stability
limits**. The present solves are harmonic and have no integration time step.
No production time-step recommendation follows from these numbers.

Measured local study wall time was **427.7 s**, including 397.5 s of solve/write
intervals and 23.8 s initialization. Peak process RSS was **0.938 GiB**. Available
memory and bounded DOF/assembly forecasts were checked before assembly. The new
reference has its own explicit 13,000-joint-DOF allocation budget; it does not
remove any existing guard or alter an accuracy threshold.

All **25 focused research tests passed in 7.1 s**, including original reference
tests, rigid motion, full mass, hanging continuity between nodes, complete
electromechanical coarse-space recovery, and independent fine-element integrals.
An initial preflight metadata error (duplicate dictionary key) occurred before
any solve, was fixed, and remains recorded in `failure.json`. The completed
invocation reports success in `summary.json`; no failed solve was hidden.

The raw snapshots, all 96 solution fields, full seven-receiver comparison CSV,
configuration/timing/DOF metadata, figures and artifact hashes remain under
`outputs/defect-contact-resolution/run-001/`. Compact numerical evidence is
versioned in [defect-contact-resolution.json](evidence/defect-contact-resolution.json).
The [convergence figure](evidence/defect-contact-convergence.png) is also versioned.
The source manifest verifies all 1,090 pre-existing tracked files unchanged.

## Consequential limitations and next accuracy gates

The experiment confirms sensitivity to aluminum resolution at the contact and
rules out a large matrix/charge-assembly inconsistency in the tested reference.
It **does not yet prove** how much of the refinement trend is legitimate local
flexibility versus the spatial limitations of nodal perfect tying. In particular,
its transpose force transfer is exactly work-conserving, but finite PZT contact
nodes can act as localized loads as the host is enriched. The preceding
coarse-host mortar comparisons were small; that is not proof for a finer host.
A matched nodal-versus-mortar check on the refined contact, with independent
interface quadrature refinement, is a useful next targeted test.

Further gates remain: converged source and receiver neighborhoods together;
contact/through-thickness resolution; defect geometry and stress recovery;
isolated-defect angular scattering and independently resolved S0/A0/SH channels;
actual bond/loss/loading properties; and coupled transient temporal convergence.
The voltage-actuated tests here contain all supported modes together and do not
separately certify each modal scattering amplitude. The unresolved phase-2
deficiencies are not superseded by good energy balance or this local enrichment.

No artificial gain, phase, cancellation, or traction correction was introduced.
No production mesh was selected, and no full-system accuracy claim is made.
