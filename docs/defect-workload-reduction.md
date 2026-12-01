# Reducing coupled-defect computational workload

Branch: `research/defect-workload-reduction`, starting from **`da2a85c`**.
The successful exact optimizations, original branches, frozen accuracy
reference, FP64 precision, physical parameters, and production settings are
preserved. All changes are separate research implementations.

## Findings and recommendation

1. **Use the new exact endpoint-plane mass elimination for eligible component
   operators.** It reduces the remaining mass-system factorization from
   1,263 to 489 scalar coordinates intact and 1,484 to 978 recessed.
   Complete GPU component actions are **1.35x/1.24x faster than da2a85c**.
   It spends no approximation budget and reconstructs every physical state.
2. **A degree-seven smooth-region thickness restriction is a useful optional
   approximation.** Combined with the exact reduction, complete GPU actions
   are **1.49x/1.32x faster than da2a85c**. Its frozen harmonic defect-voltage
   discrepancy is at most **0.00007691%**. Independent small all-mode transient
   comparisons give **0.0430%** worst defect-voltage L2 discrepancy, including
   a conservative floating-point error estimate. This remains experimental:
   a complete frozen-mesh transient and a production LTS partition have not
   been validated.
3. **Exact observable symmetry is substantially faster when applicable.**
   Paired CPU harmonic solves are **5.78x/6.26x faster**, with frozen
   defect-voltage discrepancy below **0.000000063%**. This is only for an
   invariant electrode voltage in a reflection-compatible configuration.
   It does not preserve the complete local fields or accelerate arbitrary
   asymmetric defect/transducer arrangements.
4. **More LTS regions did not help at matched accuracy in the tested model.**
   A coarse time grid initially favored fourth order; refining the grid near
   the accuracy/stability boundaries reversed that ranking. No time-step or
   integration change was selected.
5. **Local PZT CMS is promising but not yet combined with the fast mass path.**
   A small curved PZT can be reduced from 513 to 218 coordinates with
   0.0000194% voltage and 0.04371% physical contact-force error. It needs
   different coupled mass handling and transient verification before adoption.

[Evidence JSON](evidence/defect-workload-reduction.json) contains every tested
configuration, unsuccessful screens, raw measurements, timing samples,
resources, source hashes, and preservation receipts. The
[frequency CSV](evidence/defect-workload-reduction.csv) contains all accepted
harmonic comparisons. Raw results and modal coefficient caches are in
`outputs/defect-workload-study/`.

## What was reviewed and why these directions were prioritized

The previous [exact optimization](defect-solver-optimization.md),
[component reduction/LTS](component-reduction-and-lts-research.md),
[fourth-order](fourth-order-lts-research.md),
[advanced-wave](advanced-wave-optimization.md), and
[structured-workload](structured-time-workload-research.md) investigations
were reviewed first. Existing sparse PZT actions, exact consistent-region
mass inversion, electrical separation/batching, native cuSPARSE analysis,
FP64 buffers, and CUDA graphs were reused.

The earlier GPU timings identify mass inversion as a dominant operation in
these components. Reducing its matrix dimension and factor dependencies was
therefore preferable to another launch/kernel optimization. Fewer mechanical
coordinates were investigated next, while retaining the contact and defect
edge layers that the accuracy study found important. No source-fitted or
training-data basis was built.

## Exact elimination of leaf endpoint planes

The previous exact method eliminates interior thickness planes. Its remaining
Schur matrix contains endpoint-plane contributions

```
[ beta_ll A      beta_lc A R ]
[ beta_cl R' A   other terms ] .
```

When an entire endpoint plane belongs only to this one region and has an
independent nodal map, its diagonal is a scalar times the same planar matrix
`A` that already has a sparse factor. Eliminate that plane exactly:

```
b_core <- b_core - (beta_cl/beta_ll) R' b_leaf
S_core <- S_core - (beta_cl beta_lc/beta_ll) R' A R
u_leaf = A^-1 b_leaf/beta_ll - (beta_lc/beta_ll) R u_core.
```

The leaf RHS is appended to the existing batched planar solve. Interior and
endpoint accelerations are reconstructed afterward. This is elimination
inside **the instantaneous mass solve**, not a quasistatic mechanical model,
mass lumping, neglected coupling, or removal of dynamical modes.

`defect_mass_leaf_research.py` implements the CPU reference;
`gpu_defect_mass_leaf_research.py` supplies the separate device adapter.
The latter reuses the original reconstruction kernels and cached/native
factor interface. Original device mass factors remain available as fallback.

| Exact mass reduction | Intact | Recessed |
|---|---:|---:|
| Old/core Schur coordinates | 1,263 / 489 | 1,484 / 978 |
| Old/core Schur LU nonzero allocation | 118,078 / 16,282 | 140,018 / 63,478 |
| CPU leaf preprocessing | 0.00196 s | 0.00343 s |
| Additional GPU setup | about 0.088 s | see individual receipt |
| Complete action, da2a85c / exact reduction | 3.749 / 2.781 ms | 4.114 / 3.307 ms |
| Speedup against da2a85c | 1.35x | 1.24x |

An identity-coordinate control distinguishes permutation/locality effects
from actual elimination: leaf elimination alone gives 1.33x intact and 1.21x
recessed relative to that control. The cumulative numbers above are directly
measured, not products of separate speedups.

Complex CPU mass tests, projected-mass residuals, complete GPU action checks,
and graph replay after changing the input agree within approximately
1e-14 relative or better. The exact K/M operator and its stability spectrum
are unchanged. No larger time step follows from this optimization.

## Trace-preserving anisotropic thickness reduction

The approximate basis retains every in-plane DOF, every PZT DOF and electric
DOF, and all aluminum layers outside the smooth interval
**z = 0.740625–1.975 mm**. The defect-floor layers and the aluminum/PZT contact
layers remain resolved. Endpoints of the interval stay physical nodal
coordinates. Interior trial functions are endpoint-vanishing hierarchical
Legendre bubbles evaluated at the original Q2 nodes.

The new coordinates are a conforming subspace of the **original discrete
three-dimensional space**. They are not a new plane-stress, uniform-strain,
thin-plate, or assumed-linear-potential model:

```
K_r = R' K R,  M_r = R' M R,  B_r = R' B,  g_r = R' g.
```

Full electrical interior fields and all electromechanical feedback remain.
Prescribed Lamb-wave boundary values are applied with an exact original
nodal lift, rather than being fitted to the polynomial basis. Spatial
quadrature and physical geometry are unchanged.

Thickness expansions are motivated by the hierarchical layerwise approach
in [Robaldo, Carrera and Benjeddou](https://doi.org/10.1016/j.compstruc.2006.01.029)
and [node-dependent electromechanical kinematics](https://doi.org/10.1080/19475411.2017.1376722).
This implementation is a separately derived discrete Galerkin restriction;
it is not a claim to reproduce those particular elements or their accuracy
guarantees. The original fully coupled electric formulation is preserved.

The exact tensor mass inverse is retained through
`A_xy tensor (R_z' Z R_z)` with the unchanged contact congruences.
`gpu_defect_workload_research.py` reuses da2a85c's sparse operators, electrical
solves, graph methods, and the exact leaf mass adapter.

### Measured cumulative performance

RTX 3060 Ti, FP64. Times are complete fixed-input component acceleration
actions, not full trajectories. Both implementations were present in the
same worker. Captures and changed-input replay passed.

| Method | Intact GPU action | Recessed GPU action |
|---|---:|---:|
| da2a85c reference, same worker | 3.752 ms | 3.990 ms |
| Degree-seven restriction + exact leaf reduction | 2.524 ms | 3.028 ms |
| Direct measured speedup | **1.486x** | **1.318x** |
| Runtime reduction | **32.7%** | **24.1%** |
| Original / reduced dynamical coordinates | 80,433 / 61,362 | 72,393 / 53,322 |
| Original / reduced K nonzeros | 13,683,015 / 12,751,892 | 12,256,587 / 11,325,464 |

Coordinate count is not an operation-count estimate: the polynomial basis
densifies thickness coupling, so K nonzeros fall only about 7%, despite a
24–26% state reduction. This explains why the extra gain beyond exact leaf
elimination is modest. The improvement principally reduces mass RHS work,
state traffic, and the remaining mass-system solve.

Projection plus exact CPU mass preparation measured about 2.06/1.88 s.
Device setup measured about 0.80/0.72 s, compared with about 0.69 s for the
reference; leaf setup adds roughly another tenth of a second. Short jobs may
not amortize this setup. The inherited harmonic frequency-domain solve is
not accelerated by the same factors: projected harmonic runs take about
20–32 s/frequency, and some are slower than the original because of fill.

Peak process RAM for these GPU workers was about 1.2 GiB. Sampled device pool
usage with comparison implementations retained was about 0.35/0.32 GiB before
the extra fallback/leaf allocation. These are sampled allocations, not
certified GPU peaks. Harmonic workers record larger individual peak RSS and
run in fresh processes. No H100/H200 allocation or fit was tested.

### Accuracy, phase, resonance and temporal behavior

All six frequencies and S0/A0 incident profiles were checked against the
unchanged frozen results. No gain, phase, delay or waveform alignment was
fitted. Defect voltage is normalized by its own complex difference.

| Degree-seven comparison | Maximum error |
|---|---:|
| Frozen intact harmonic voltage | 0.000001261% |
| Frozen recessed harmonic voltage | 0.00002769% |
| Frozen defect-induced harmonic voltage | 0.00007691% |
| Defect harmonic voltage versus existing finer angular control | 0.36794% |
| Small continuous-time total voltage, 350 us | 0.00759% |
| Small continuous-time defect voltage, including roundoff estimate | 0.04300% |

The existing finer-control harmonic comparison remains below the overall
1% requirement. This is a discrete component comparison, not a continuum or
experimental certificate. Errors from different fixtures are not simply
added to manufacture an overall bound.

The transient check uses separate small coarse-in-plane bonded coupons,
with 1,396/1,328 free reference DOFs. Every reference and candidate eigenmode
is retained. Five-cycle Hann-sine prescribed motion and its exact acceleration
are expanded analytically; continuous waveform L2 integrals are evaluated
with streamed sine/cosine Gram matrices. There is no recording-grid aliasing
or time-step error in this comparison. Independent quadrature and an
adaptive ODE solver verify these formulas. Near-exact carrier resonance is
guarded rather than evaluated with a singular formula.

Degree seven reduces these small analogs to 1,336/1,268 free DOFs. Their first
six resonance shifts are below about 0.0000017%. The maximum-frequency CFL
changes by less than one part per million: the retained fine regions still
control it. No time-step increase is selected.

Continuous-norm cancellation has a reported floating-point error floor;
the worst weak-defect floor is approximately 0.0134%. The reported 0.0430%
includes that estimate. It is not a formal interval-arithmetic bound.

**A full frozen-mesh transient and production LTS projection remain transfer
gates.** The small transient result does not certify long trajectories on
all geometries. The approximation stays selectable and experimental.

### Unsuccessful spatial candidates

- Extending a degree-seven polynomial to within 40 um of the contact gave
  about 0.54–0.58% intact voltage errors in the endpoint screens.
- Compressing closer to the recess floor gave up to 0.482% recessed voltage
  error. A wider smooth-region attempt still gave about 0.22–0.28%.
- Degree three in the safer interval gave 0.325% recessed error at 300 kHz.
- Degree five passed all frozen harmonic comparisons, but its independent
  defect-transient difference reached **0.253%**. It was not accepted at the
  preferred 0.1% gate, despite a 1.37–1.50x cumulative GPU speedup.

These failures distinguish resolved local deformation and long-time phase
sensitivity from mere coordinate count. Screened failures used only 50 and
300 kHz; the final degree-five/seven candidates and symmetry variant were
checked at all six frequencies. No basis was fitted to saved responses.

## Multi-region LTS and higher order

The new 420-DOF clamped coupon analysis uses exact consistent mass and full
electrical condensation. A naive physical fine-node mask has a mass
commutator norm of **3.24%**. It is not an admissible independent mass-closed
projector. Exact mass-normalization/QR constructs nested orthogonal regional
subspaces for the small verifier; the fine/medium fractions are 56%/70%.

The retained LF-LTS, nested prototype, plain fourth-order and Chebyshev
implementations are called unchanged. Every candidate has complete
effective-spectrum checks, appropriate symmetry/weighted-symmetry checks,
and the unchanged 3.8 stability margin. See the
[published LF-LTS formulation](https://doi.org/10.1137/070709414) and
[stabilized formulation](https://arxiv.org/abs/2005.13350).

Accuracy gates combine all six coupled harmonic transfer tests with a
350-us analytic coarse-mode phase calculation. A stable large step can still
fail accumulated waveform accuracy. A coarse initial grid incorrectly
favored Chebyshev; refining the grid near the admissible step sizes was
necessary for a fair matched-accuracy comparison.

| Best tested method at 0.1% gates | H | Measured CPU step cost / simulated us |
|---|---:|---:|
| Uniform LF2 | 3.953 ns | 5.80 ms/us |
| Plain fourth order | 6.777 ns | 6.23 ms/us |
| Regional Chebyshev fourth order | 10.165 ns | 6.33 ms/us |
| Two-region LF2, ratio two | 3.953 ns | 11.83 ms/us |
| Three-region, nested 2x2 | 3.953 ns | 32.53 ms/us |

The costs divide measured single-step CPU microbenchmarks by H; these are not
measured complete trajectory runtimes or GPU forecasts. Large regional
ratios add stages while the strict coarse-mode phase gate limits H. A real
consistent-mass regional projector additionally needs nonlocal work; the
small dense normalized projector is not a production implementation.
No multi-region configuration was promoted, and no existing integrator,
fine mask, stability threshold or production step was changed.

## Local PZT component mode synthesis

The retained Craig–Bampton implementation was reused on a new small curved
PZT matching the current 0.8-mm radius, 0.2-mm thickness and material family.
It keeps all 171 physical contact coordinates, exact electric condensation,
electrical/inertia attachments and the initial mass moment. The coarse
component has 513 mechanical DOFs; it is not the full frozen PZT mesh.

| Fixed-interface modes | Reduced DOFs | Worst voltage error | Worst physical contact-force error |
|---:|---:|---:|---:|
| 0 plus attachments | 218 | 0.0000194% | 0.04371% |
| 8 plus attachments | 226 | 0.00000524% | 0.01217% |
| 24 plus attachments | 242 | 0.00000524% | 0.01012% |
| 64 plus attachments | 282 | 0.000000230% | 0.00236% |

All six frequencies and both analytical contact-motion profiles were tested.
Physical reconstructed forces are reported separately from generalized
forces, which can hide interior residuals. CPU basis setup took about
0.018–0.028 s. The initial port-acceleration moment agrees to roundoff.
Isolated-body CFL gains are only 1.07–1.15x. Isolated precomputed dense
state-action speedups of roughly 4.8–7.1x exclude interface reconstruction,
host work and reduced coupled mass handling; they are not simulation gains.

The [Sierra/SD theory manual](https://www.sandia.gov/app/uploads/sites/315/2025/07/SD_Theory_5_20.pdf#page=54)
describes fixed-interface modes, static constraints and congruence; the
[NASA reduction guidance](https://ntrs.nasa.gov/citations/20240008223)
also emphasizes residual/static corrections for truncated modes.

This is promising further work, but it mixes Cartesian coordinates and
creates dense interface mass. It cannot be inserted into the existing scalar
extruded-mass adapter. A separately verified block inverse and transient tests
for arbitrary defect-induced contact deformation are needed. No full-system
CMS, dense nominal basis, or multiplication of its isolated speedup with the
measured leaf/HP gains is claimed.

## Fourier ideas, exact observable symmetry and temporal blocking

Continuous independent circular harmonics do not diagonalize the square
exterior, square-core atlas and arbitrary transducers. However, a verified
**discrete diagonal reflection** does commute with the frozen centered
coupon's K, M, B and D, and leaves its scalar electrode voltage invariant.
The new guarded `DiagonalVoltageSubspace` implements that exact observable
restriction. This is distinct from assuming an axisymmetric wave.

The omitted sector is decoupled and invisible to this voltage; it is not
invisible to local stress or complete fields. Geometry topology, operators,
boundary sets and the observation vector are all checked. Broken symmetry
raises an error. Orthonormal-coordinate weights are consistently applied
to operators and forces; they are not an amplitude correction.

| Symmetry-only harmonic result | Intact | Recessed |
|---|---:|---:|
| Original / restricted mechanical DOFs | 80,433 / 41,130 | 72,393 / 37,010 |
| Paired reference / restricted 50-kHz CPU solve | 25.078 / 4.340 s | 20.884 / 3.338 s |
| Direct paired speedup | 5.78x | 6.26x |
| All-frequency restricted solve range | about 4.3–4.4 s | about 3.37–3.41 s |

Maximum frozen defect-voltage difference is **6.24e-8%**; the existing finer
control comparison remains about 0.368%. Operator symmetry residuals are at
most about 5.1e-14. The invariant sector inherits the reference spectrum and
energy structure. Complete fields require the omitted sector too, which
removes this saving if all fields are needed. Arbitrary multi-sensor layouts,
off-symmetry defects, loading circuits or material orientations generally
invalidate it. It was not wired into the GPU/LTS production executor.
These CPU numbers must not be multiplied by the unrelated GPU action gains.

[COMSOL's symmetry guidance](https://www.comsol.com/support/learning-center/article/using-symmetry-to-reduce-model-size-35541)
warns that symmetric structures can have antisymmetric modes. The restriction
here is justified by an invariant **observable**, not by assuming all modes
or the original incident wave are symmetric.

Temporal graph batching is already retained, but does not reduce mathematical
operator evaluations. Exact multi-step powers become nonlocal under
consistent mass/electrical inversion. A straightforward dense two-state block
map for the 80,433-DOF coupon alone would require roughly **193 GiB FP64**,
before workspace: beyond an 80-GB H100. No such allocation was attempted.
Localized blocking would need each intermediate interface/electric/mass
dependency; freezing them would change phase and scattering. No unverified
blocking approximation or amplitude cutoff was introduced.

## Preservation, limitations and reproduction

**47 tests pass**, covering the retained exact operations, contact/charge
references, existing LTS/broadband tests, new mass elimination, Galerkin/trace
tests, rejected symmetry, analytic integrals, and an independent ODE oracle.
Preservation receipts verify all 1,141 pre-existing files and 56 frozen
archives by SHA-256. The original optimization branch remains at `da2a85c`;
the accuracy branch remains at `f1cb82a`. All Git changes are additions.

There were **zero full-plate simulations, zero shortened full-plate
simulations and zero RunPod operations**. No dependency installation,
training data or preliminary full-system run was used.

Further benefits are meaningful but bounded: the exact GPU improvement is
roughly 20–26% runtime reduction in the tested component, and the richer
approximation gives about 24–33%. Its increment beyond the exact method is
small and does not justify weakening accuracy gates. Symmetry can be much
more valuable when eligible. CMS is the most promising unresolved reduction
direction, but its coupled-mass/interface cost remains unmeasured. No general
full-plate ETA, global 1% certificate or H100 speedup follows from these tests.

Separate entry points:

```powershell
python -m unittest tests.test_defect_workload_research tests.test_defect_modal_validation -v
python -m examples.defect_workload_study --candidate core-p7 --geometry intact --output outputs/new-workload/core7-intact
python -m examples.defect_workload_study --candidate core-p7 --geometry recessed --output outputs/new-workload/core7-recessed
python -m examples.defect_workload_gpu_check --candidate core-p7 --geometry intact --leaf --output outputs/new-workload/gpu
python -m examples.defect_workload_transient --degree 7 --output outputs/new-workload/transient
python -m examples.defect_region_time_research --fine-grid --output outputs/new-workload/regions
python -m examples.defect_local_cms_check --output outputs/new-workload/cms
python -m examples.defect_workload_study --candidate diagonal-voltage --geometry intact --output outputs/new-workload/symmetry
```

Use new output folders. Completed harmonic frequency records are reused only
for matching configurations. Run large coupon geometries in fresh processes.
The portable interpreter needs the previously documented `sys.path`/`runpy`
bootstrap; Windows GPU probes accept the existing `--local-cuda-root` option.
These are component checks, not production or RunPod launch commands.
