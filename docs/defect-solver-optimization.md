# Exact acceleration of the frozen coupled-defect components

Branch: `research/defect-solver-optimization`, created from frozen accuracy
commit `f1cb82a`. The accuracy branch remains at that commit. No existing
implementation, production configuration, physical parameter, reference
archive, or time integrator was modified.

**Measured complete GPU component-action speedups are 29.33x intact and
18.66x recessed. Maximum defect-induced voltage discrepancy against the
frozen reference is 0.0000000557%. These are component results on the local
RTX 3060 Ti, not full-plate or H100 speedups.**

The [machine-readable evidence](evidence/defect-solver-optimization.json) and
[per-frequency CSV](evidence/defect-solver-optimization.csv) contain raw
complex voltages, timings, memory measurements, native-library identity,
capture results, preservation hashes, and unsuccessful small-CPU timings.
Working records remain under `outputs/defect-optimization-study/`.

## Audit against the previous optimization branch

Compared `research/spectral-solver-optimization` (`a2b6c8f`) with the frozen
defect branch. **All 1,060 earlier tracked files have identical Git blobs;
none was removed or altered.** The final preservation receipt also checks
SHA-256 for all 1,130 files present before this task and all 56 frozen data
archives. No old source or production-setting file was edited in this task.

Retention and use are different. The accuracy investigation deliberately
added independent CPU harmonic references with curved Q2 elements and full
consistent aluminum mass. It did not connect the rectangular full-plate GPU
PZT runner to the mapped recess solver. The pre-existing embedded-recess
production workflow still uses mechanical loads/displacement probes; it
must not be described as a validated coupled-voltage production solver.
See [the original accuracy audit](defect-physics-accuracy.md).

| Earlier optimization | Audit and compatibility outcome |
|---|---|
| Sparse PZT stiffness/coupling, implicit interior electric elimination | Retained. The new GPU component adapter directly reuses the unchanged `gpu_sparse_pzt_core.KERNEL` for sparse coupled actions. No dense electric Schur matrix is formed. |
| Exact PZT thickness mass inversion and warp RHS | Retained. Its old diagonal-host assumption cannot be applied to the frozen consistent-mass host. Added a separate exact piecewise-extrusion Schur inverse that retains both host and PZT mass and contact congruences. |
| Persistent cached/native SpSM and electrical batching | Retained. Both new GPU inverses use the original `CachedLU`/`NativeCachedLU` implementations. Separated electric factors are combined into one batched block-diagonal solve. |
| Mapped/aligned aluminum and structured operators | Retained. The old aligned Q5/GLL rectangular host is not interchangeable with the curved Q2/Gauss consistent-mass reference. New planar/thickness assembly evaluates the reference forms instead. |
| Exact 6x6x3 PZT quadrature | Retained. New separation uses the original six-point rule on all axes but computes thickness forms only once. It avoids repeated 3-D quadrature without needing to change the frozen rule. |
| Memory reuse, arithmetic fusion, CUDA graphs | Retained. New inverse adapters allocate and analyze before capture, keep persistent FP64 buffers and descriptors, and use native graph-compatible solves. No per-action CPU transfers or synchronization. |
| Grouping identical physical PZTs | Retained. The frozen fixture has one PZT, so multi-body grouping is not demonstrated here. RHS batching in this study must not be mistaken for adding physical transducers. |
| Broadband reconstruction | Retained unchanged. Existing discrete superposition tests pass; the exact operator changes preserve linearity. No full-plate broadband run was performed. |
| LTS2, plain fourth order, Chebyshev and other time options | Retained unchanged. No new time scheme, rate, projector, or production step was selected. |
| Optional GLL/hybrid mass and component reduction | Retained as experiments. Neither approximation was enabled. |

Thus no deleted optimization needed restoration. The confirmed integration
gap was intentional separation of the accuracy references. Compatible sparse
GPU operations, native solves and graph execution are now available for
these components through a new adapter; incompatible mass assumptions were
resolved mathematically rather than copied into the accuracy formulation.

## Architecture and mathematical justification

New implementations:

- `traxis/defect_extruded_optimization.py`: geometry eligibility checks,
  piecewise tensor assembly/actions, consistent-region mass inversion, and
  exact separated dielectric inversion.
- `traxis/defect_component_optimized.py`: opt-in harmonic adapter. It inherits
  the existing solve, exterior loading, boundary conditions and residual
  criteria. Only initialization/assembly is replaced.
- `traxis/gpu_defect_extruded_optimization.py`: persistent inverse adapters and
  complete coupled `M^-1 K_effective` operator. No time-stepping algorithm.

### Exact geometry-specific assembly

The frozen curved geometry is extruded in thickness. Split at changes of
planar footprint: one aluminum region intact; two aluminum regions for the
stepped backside recess; one PZT extrusion. Keep the original node numbering,
polynomial geometry, graded layer knots and quadrature. The recess wall and
floor remain exposed natural boundaries.

For a tensor basis `N_xy N_z`, full elasticity has the structure

```
K = P00 tensor Zmass + P01 tensor Zcross
  + P10 tensor Zcross.T + P11 tensor Zstiff.
```

The four planar matrices contain every constitutive/shear term. Coupling and
dielectric forms have corresponding four-term expansions. No isotropic PZT,
plane-stress, thin-plate, uniform-strain, or linear-potential approximation is
introduced. Constant general constitutive tensors are tested, including
cross-axis electrical terms in assembly.

This follows the tensor-factorization/operator-decomposition approach
documented by [MFEM](https://mfem.org/tperformance/); its
[assembly-level documentation](https://mfem.org/howto/assembly_levels/)
distinguishes matrix-free, partial and full sparse representations. Here the
GPU repeated stiffness path deliberately keeps sparse Q2 operators, reusing
the earlier successful warp kernel. The new tensor contractions principally
reduce assembly and inverse workload. A CPU matrix-free action is also
available; a faster new matrix-free GPU stiffness kernel is not claimed.

The eligibility guard rejects non-extruded, non-affine-thickness, mismatched
field/geometry, duplicated or incomplete topology. Such geometries require
the retained general formulation. There is no approximate geometry fallback.

### Exact consistent mass inversion including the recess and contact

Within region `r`, scalar mass is `Ar tensor Zr`, with density included in
`Ar`. Partition thickness into endpoint planes `c` and interior planes `f`:

```
W = Zff^-1 Zfc
beta = Zcc - Zcf W
S = sum_r Rr.T (Ar tensor beta_r) Rr
b = f_retained - sum_r Rr.T contract_thickness(Wr, f_free_r)
u_retained = S^-1 b
u_free_r = (Ar^-1 tensor Zff^-1) f_free_r - W_r u_endpoints_r.
```

`Rr` contains the unchanged contact constraints. All interior displacement
DOFs are reconstructed on every application. This is **not mechanical mode
truncation or quasistatic dynamic condensation**. Full consistent mass,
off-diagonal interface terms, inertia, FP64 and mechanical work are retained.
No dense spatial inverse is formed; only small 1-D thickness inverses are
dense. The small retained Schur and planar matrices are sparse.

Both nested contact directions and intact/recessed geometry pass independent
3-D mass comparisons. Interior constraints or overlapping elimination
supports that would invalidate the derivation are rejected.

### Exact electrical separation

For this homogeneous extruded PZT with block-diagonal-in-z real permittivity,

```
Di = Kxy tensor Zmass + eps_zz Axy tensor Zstiff
Zstiff V = Zmass V Lambda; V.T Zmass V = I.
```

Transform all interior electric thickness coordinates by `V`. Solve every
shifted sparse planar system `Kxy + eps_zz lambda_j Axy`, then transform back.
No electric mode is discarded. Lateral insulation and equipotential
electrodes remain the reference conditions; the actual internal potential
can vary in all three dimensions.

The generalized-eigenvector separation follows the fast-diagonalization
principle described in the [Fischer and collaborators tensor-product
Schwarz/multigrid paper](https://www.mcs.anl.gov/~fischer/pubhtml/hsemg.pdf#page=7).
Only thickness is diagonalized here; curved planar operators are solved
sparsely, not approximated as Cartesian operators. Cross-z permittivity or
ineligible geometry requires the retained full dielectric LU, available by
`separated_electrical=False`.

Persistent analysis and graph replay follow NVIDIA's
[SpSM interface](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespsm).
The existing bridge checks the actual loaded CUDA/cuSPARSE versions and
native signature. Local tests used CUDA runtime 12.9 and cuSPARSE 12.5.10,
with the existing archived libraries. No dependencies were installed. This
bridge still explicitly targets CUDA major 12; CUDA 13 was not requalified.

## Measured performance

Local hardware: RTX 3060 Ti, 8 GiB dedicated GPU memory; approximately 16 GB
system RAM. Small bounded 6-mm coupons only. Frozen meshes have 80,433 intact
and 72,393 recessed mechanical DOFs and 2,565 interior electric DOFs.

GPU times below are medians of three CUDA-event samples, with graph replay.
The retained reference already uses FP64 cached native SpSM and Cartesian
RHS batching. The combined comparison measures a complete coupled operator,
not a product of separately measured speedups.

| GPU operation | Intact reference / optimized | Intact speedup | Recessed reference / optimized | Recessed speedup |
|---|---:|---:|---:|---:|
| Consistent mass inverse, three Cartesian RHS | 104.206 / 2.632 ms | 39.59x | 69.871 / 2.989 ms | 23.38x |
| Electric inverse, three RHS | 4.960 / 0.434 ms | 11.42x | 4.975 / 0.450 ms | 11.05x |
| Complete coupled acceleration, one mechanical field | 108.188 / 3.689 ms | 29.33x | 74.340 / 3.983 ms | 18.66x |

Graph capture succeeded for each reference/new inverse and complete action.
The final tiny-coupon check also changed the input after capture and restored
it, verifying replay consumes current data rather than a warmed-up result.
For the complete optimized action, ordinary GPU execution took 3.759 ms
intact versus 3.689 ms captured. Graphs preserve compatibility and avoid host
launch work, but they are not the main new acceleration: smaller exact sparse
inverse problems are.

Combining the new mass inverse with the old electrical solve gives 6.885 ms
intact; adding electrical separation reduces that to 3.703 ms in a separate
measurement. Recessed and all individual samples are retained in the JSON.
Independent measurements vary slightly; they are not combined arithmetically
to manufacture a cumulative speedup.

| CPU operation | Intact | Recessed |
|---|---:|---:|
| Consistent mass solve speedup | 6.36x | 5.47x |
| Electric solve speedup | 1.84x | 1.80x |
| Reference/new mass setup | 1.226 / 0.0198 s | 0.781 / 0.0236 s |
| Reference/new electrical setup | 0.0147 / 0.00508 s | 0.0154 / 0.00524 s |
| New coupled initialization, excluding mesh generation | 1.813 s | 1.668 s |
| Mesh generation | 0.697 s | 0.693 s |

Paired warm constructors on a separate 3,717-DOF coupon measured **3.84x**
faster initialization (0.352 versus 0.0915 s). Historical frozen-reference
initialization was about 7.3 s but included different setup work and was not
rerun; it is not a controlled paired speedup. The inherited harmonic sparse
factorization remains dominant: approximately 21–25 s per frozen frequency.
The new inverse speedups do not accelerate that unchanged augmented
frequency-domain LU by the same factors.

Complete GPU-adapter setup, excluding CPU component construction, measured
3.612 / 0.447 s reference/new intact and 2.504 / 0.447 s recessed. Initialization
is included separately rather than hidden in repeated-action timings.

### Memory

| CPU consistent-mass factor storage | Intact | Recessed |
|---|---:|---:|
| Original scalar factor | 227.71 MiB | 174.96 MiB |
| Exact planar/interface factors | 1.44 MiB | 1.81 MiB |
| Retained scalar Schur dimension | 1,263 of 26,811 | 1,484 of 24,131 |

Electrical CPU factors decrease from 6.96 MiB to 0.852 MiB. GPU factors have
additional solve/analysis buffers; their exact byte counts are recorded.
Simultaneously holding both complete GPU implementations measured 1.044 GiB
additional pool usage intact and 0.856 GiB recessed. The GPU operator workers'
sampled post-check pool usage was around 0.38 GiB, not a certified peak. Peak
process RAM for the paired combined GPU tests was approximately 1.35/1.24 GiB;
individual harmonic tests record their own peak RSS. These measurements fit
the local component budget; they do not establish full-plate fit on this GPU
or H100.

The frozen harmonic workers reached 2.38 GiB intact and 2.10 GiB recessed
peak process RAM. They were run sequentially, with at least 4 GiB available
before launch, rather than alongside other large component factorizations.

## Accuracy and stability

All comparisons use raw complex voltage, with no fitted gain, delay, phase,
or altered excitation. `DeltaV = V_recessed - V_intact`; error is normalized
by its own reference magnitude. The unchanged saved baseline was reused,
not regenerated. Twelve new bounded harmonic solves cover the two geometries
and six frequencies, each returning both S0/A0 profiles.

| Frequency | S0 defect-voltage error | A0 defect-voltage error |
|---:|---:|---:|
| 50 kHz | 2.49e-10% | 2.45e-9% |
| 100 kHz | 3.26e-10% | 4.12e-9% |
| 150 kHz | 4.38e-10% | 1.29e-10% |
| 200 kHz | 2.45e-10% | 1.47e-9% |
| 250 kHz | 6.97e-10% | 7.46e-10% |
| 300 kHz | 4.00e-9% | 5.57e-8% |

Maximum total-voltage discrepancies are 4.56e-9% intact and 3.80e-8%
recessed. Thus the optimization discrepancy is far below both 0.1% and 1%.
Complex phase is unchanged in this symmetric lossless fixture. This does
not certify phase in arbitrary asymmetric experiments.

Other checks:

- Full K, M, B and D matrices agree with independent original 3-D assembly in
  the small component tests. Random full constitutive tensors also agree.
- Frozen mass solves agree to about 7.2e-16 relative on CPU. Separated
  electrical solutions agree within 2.0e-14 relative; effective stiffness
  feedback remains within roundoff. Mechanical reciprocity residual is
  about 2.2e-16.
- Complete new GPU acceleration agrees with the retained GPU action within
  4.7e-16 relative, and with independent CPU operations within 6.6e-16.
- GPU voltage observations and force actions were also tested on all saved
  S0/A0 reference fields at all six frequencies. These are operator checks
  on saved fields, not new GPU propagated trajectories.
- Maximum generalized eigenvalues on 837/753-DOF coupons agree within
  4.8e-16 relative. No stability cutoff is enlarged. Exact K/M/electrical
  algebra preserves the spectrum; roundoff is the remaining difference.
- Two 384-step tiny-coupon transients use the unchanged `split_lf2_step`,
  with two substeps and full mass closure. Six simultaneous synthetic
  mechanical forcings check accumulated discrepancies; raw voltage L2
  error is at most 1.83e-13%, envelope error is similarly negligible, and
  Pearson correlation is essentially one. They cover about 1.2 microseconds,
  not an entire burst/recording. A shared 3-ns coarse test clock permits direct
  defect-transient subtraction as well; its maximum discrepancy is
  6.74e-10%. Positive coupled-energy comparisons differ by at most 4.47e-14
  relative. These synthetic
  mechanical forcings are operator checks, not experimental source calibration.
- The connected consistent-mass coupon is wholly fine in that transient
  test. This does not establish stability of a production multi-region
  projector or replace the mesh-specific LTS check.
- The regression suite passes **37 tests**, including prior reference,
  contact, charge-observation, LTS energy and broadband-superposition tests.

The frozen component spatial/measurement reference remains closed under its
existing acceptance rules. Exact operator equivalence does not reopen that
study or certify continuum peak stress/full-plate/transient accuracy.

## Methods not selected and remaining limits

| Direction | Decision |
|---|---|
| Small CPU structured solves | On a 1,239-scalar-DOF coupon, new mass/electric solves achieved only 0.70x/0.48x the direct-factor speed. The initial 837/753-DOF transient was also slower (about 0.61/0.64 s versus 0.42/0.38 s). Keep the direct CPU reference for such tiny work; do not advertise a universal gain. |
| Approximate mass, hp changes, higher thickness expansions | Not enabled. Exact inverses already give substantial gains without spending the voltage error budget or changing the frozen spatial model. Prior GLL/hybrid accuracy limitations remain documented. |
| Circular Fourier decomposition | Not an exact diagonalization of this square exterior, square-core curved atlas, contact and non-axisymmetric incident field. Reject using independent circular modes as a drop-in replacement without a separate coupling/accuracy study. |
| Dynamic stiffness / component mode synthesis | Previous enriched reduction work showed large interface storage and dense reduced mass costs. Dynamic interior elimination would introduce frequency dependence/memory for time propagation. No new truncation is justified ahead of the successful exact methods. |
| Temporal blocking / lazy activation | Electrical elimination and consistent-mass inversion retain nonlocal dependencies. Prior blocking/support studies remain applicable; no time tile, amplitude cutoff or activation mask bypasses those dependencies. |
| Multi-region LTS or larger steps | Inversion is faster but mass is still consistent and connected. Exact condensation does not make arbitrary nodal projectors mass-orthogonal. Preserve the original integrators, projectors and steps pending their own qualification. |
| General geometry/materials | Current structure requires Q2 affine-thickness extrusions and regionwise constant real tensors. A curved/tapered floor, variable material or cross-z dielectric tensor needs the retained general path or a new verified decomposition. |
| Full production integration | The new complete GPU operator is single-port and component-bounded, with explicit memory guards. Arbitrary multiple transducers, mapped full-plate regional assembly, production graph/state/checkpoint wiring and transient qualification remain separate work. No full-plate-ready claim is made. |

## Conditional full-simulation benefit

No full-plate or shortened full-plate test was performed, and RunPod was not
accessed. There is no measured full-system bottleneck fraction or H100 ETA.
Applying Amdahl's law to the measured **complete** component gain gives:

| Fraction of old runtime replaced by this eligible component work | Conditional total speedup |
|---:|---:|
| 25% | 1.31–1.32x |
| 50% | 1.90–1.93x |
| 75% | 3.45–3.63x |
| 90% | 6.75–7.65x |

These scenarios exclude setup and require successful production transfer.
They are not predictions of the actual fraction and must not be multiplied
by prior optimizations' already-counted gains.

## Selection and reproduction

The old harmonic reference remains available via
`build_component(..., backend='reference')`. The new separate constructor is
`build_component(..., backend='structured')`. GPU `DeviceDefectComponent`
selects exact structured mass and separated electrical solves by default;
`mass_backend='reference'` and `separated_electrical=False` preserve full
factors for comparison/fallback. `native=False` uses the old cached CuPy
solve and explicitly lacks native graph-capture support.

All commands below are component checks; none launches a full-plate run:

```powershell
python -m unittest tests.test_defect_extruded_optimization -v
python -m examples.defect_optimization_check --case small --operators --output outputs/defect-optimization-new/small
python -m examples.defect_optimization_check --case frozen --geometry intact --operators --output outputs/defect-optimization-new/intact
python -m examples.defect_optimization_check --case frozen --geometry recessed --operators --output outputs/defect-optimization-new/recessed
python -m examples.defect_optimization_gpu_check --case frozen --geometry intact --output outputs/defect-optimization-new/gpu-intact
python -m examples.defect_optimization_gpu_check --case frozen --geometry recessed --output outputs/defect-optimization-new/gpu-recessed
python -m examples.defect_optimization_component_dynamics --output outputs/defect-optimization-new/dynamics
```

Use a new output folder. The harmonic worker reuses completed per-frequency
records; each geometry should run in a fresh process to release native LU
memory. CPU/GPU operator measurements are initialization-only comparisons,
not resumable time marches. Local Windows GPU checks accept
`--local-cuda-root C:/Users/bobty/PycharmProjects/HelloWorld/TRAXIS` for the
existing archived dependency paths; no global environment or dependency
installation is required. The isolated portable interpreter needs the same
`sys.path.insert(0,'.')`/`runpy` bootstrap used in prior reports.
