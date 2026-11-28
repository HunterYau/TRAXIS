# Advanced wave-solver optimization research

Branch: `research/spectral-solver-optimization`. Starting point: `b288dbd`.

The strongest new result is an **exact sparse PZT core with implicit electrical elimination**, combined with the existing mapped aluminum, grouped electrical solves and warp-assisted exact mass inverse. On the local RTX 3060 Ti, eligible PZT kernels improved about 4–5×. A complete full/local operator pair on a small regional component improved **11.7% beyond the previous best**, or **2.86× versus the older batched implementation**. These are component measurements, not measured full-plate runtime gains.

The separate exact 6×6×3 tensor implementation is a useful lower-memory alternative. A proposed mass scheduling improvement reduced factor storage but ran slower and was not selected. Directional thickness order four merits further component research; order three accumulated excessive phase error. Strict algebraic domain activation was correct but offered little potential for long recordings at these small timesteps.

No full-plate simulation, shortened production benchmark, RunPod action, dependency installation, production configuration change or original solver edit was performed. Existing implementations, consistent mass, FP64 precision, physical parameters, mesh and time steps remain intact. GLL, hybrid mass and component-reduction options remain experimental.

## Review of completed work

The previous reports were reviewed before implementation: [initial exact optimization](spectral-solver-optimization.md), [GLL/mass remedies](gll-mass-remedies.md), and [component reduction/LTS research](component-reduction-and-lts-research.md).

Already completed: sum-factorized PZT operators; persistent native cuSPARSE electrical and mass solves; CUDA Graphs; mapped host actions; grouped identical PZTs; exact thickness mass condensation; warp-assisted interface RHS formation; compressed geometry; optional stabilized LTS; and enriched Craig–Bampton prototypes. None was reintroduced as a new discovery. Previously unsuccessful GLL startup behavior, Q1 PZT thickness reduction, and dense nominal component reduction were not repeated.

This phase identified two remaining costs: repeated quadrature contractions at fixed Q2 order, and padded/duplicated RHS work in the condensed mass solve. It also investigated the suggested architectural alternatives without assuming they would outperform the existing solver.

## Professional software and literature

| Source | Relevant published approach | TRAXIS decision |
|---|---|---|
| [CIVA SHM official documentation](https://www.extende.com/civa-ndt-simulation-software/modules-available-in-civa/structural-health-monitoring-with-civa/) | High-order spectral FE on parametric macro-elements; SAFE mode calculations | Supports spectral/structured research. Its documented simplified sensor loadings are not a reference for the cost or accuracy of our full 3D PZT. No vendor speedup is transferred to TRAXIS. |
| [COMSOL elastic waves, time explicit](https://doc.comsol.com/6.3/doc/com.comsol.help.aco/aco_ug_elastic_waves.06.58.html) | DG, shortest-wavelength mesh requirements, fastest-speed stability limit and optional local Adams–Bashforth stepping | Confirms spatial accuracy and stable steps are separate. Switching formulations would require new flux/interface and dispersion validation. |
| [Salvus mesh guidance](https://www.mondaic.com/docs/knowledge_base/mesh_generation/) and [interpolation-order documentation](https://www.mondaic.com/docs/2026.8.0/examples/tutorials/models_and_topo/model_order/tutorial/) | Spectral-element resolution driven by frequency; geometry/material representation distinguished from wavefield interpolation | Motivates a direction-specific thickness investigation. This is not a claim that Salvus implements this particular mixed-order TRAXIS scheme. |
| [SeisSol GPU guide](https://seissol.readthedocs.io/en/latest/gpus.html), [time stepping and graphs](https://seissol.readthedocs.io/en/latest/gpu-time-stepping.html), [SeisSol overview](https://seissol.org/) | ADER-DG, LTS clusters, launch/fill-aware cost models, persistent superstep graphs | TRAXIS already has graph replay. Small clusters and additional solves can lose GPU efficiency; lower operation counts alone do not establish a speedup. |
| [Pogo developer page](https://www.imperial.ac.uk/non-destructive-evaluation/publications-products-and-services/pogo/) and [Huthwaite's GPU FE paper](https://www.sciencedirect.com/science/article/pii/S0021999113006931) | GPU elastodynamics and partition-aware memory arrangement | Motivates sparse data reuse and shared matrix values across multiple PZTs. Our kernel is independent; Pogo was not installed or used as ground truth. |
| [MFEM assembly levels](https://mfem.org/howto/assembly_levels/) and [tensor evaluation](https://mfem.org/tperformance/) | Fully assembled sparse, element, partial and matrix-free choices; sum factorization | Benchmark representation choices at the actual polynomial order. MFEM's general partial-assembly benefits do not establish which choice wins for our fixed Q2 PZT. |
| [Devito performance documentation](https://www.devitoproject.org/examples/performance/00_overview.html) and [temporal-blocking study](https://www.devitoproject.org/presentations/dsl_bisbas2020.pdf) | Generated stencil kernels, blocking, sparse source handling | Useful principles, but a stencil tile cannot simply skip TRAXIS's interleaved global patch solves. No Devito speedup is claimed for this solver. |

## 1. Exact anisotropic quadrature and tensor kernel

The PZT mesh is Q2 in all three directions. Its geometry is a verified extrusion, with inverse Jacobian and planar quadrature factors independent of the affine thickness coordinate. Constitutive matrices are constant within the existing component. Each shape function is degree two in thickness; stiffness, coupling, dielectric and mass integrands therefore have thickness degree at most four. Three-point Gauss integrates through degree five. Replacing six thickness quadrature points by three gives the **same bilinear forms**, retaining the six-point XY rule and all displacement/electrical DOFs.

`traxis/spectral_extruded_quadrature.py` supplies an independent CPU reference and checks every element's metric and quadrature-weight reconstruction. Nonextruded geometry is rejected. `traxis/gpu_extruded_pzt.py` supplies the separate FP64 6×6×3 CUDA kernel, grouped adapter, shared-factor warp-mass view and opt-in builder. It uses 128 rather than 256 threads per element and approximately halves quadrature scratch storage. It is not diagonal mass, reduced quadrature below exactness, a changed constitutive law or a new time integrator.

Measured assembled small-component relative differences versus the original Gauss-6 matrices:

| Quantity | Relative difference |
|---|---:|
| Elastic stiffness | 1.32e-15 |
| Piezoelectric coupling | 1.31e-15 |
| Dielectric matrix | 1.51e-15 |
| Consistent mechanical mass | 8.38e-16 |
| Open-circuit effective stiffness | 1.29e-15 |
| Electrode coupling vector | 1.50e-15 |
| Capacitance | 1.11e-15 |
| Fixed-interface resonance vector | 4.23e-16 |
| Largest isolated-body eigenvalue | 2.22e-16 |

Independent continuous modal solutions of the same small PZT, with prescribed S0/A0 interface motion and five-cycle pulses, were compared at 50, 100, 150, 200, 250 and 300 kHz. Eight cycles were recorded at each frequency. Worst raw waveform difference was **1.71e-11%**, envelope difference **1.70e-11%** and harmonic phase difference **5.21e-13 degrees**. No time shift, amplitude scaling or phase correction was applied. These are complete component pulses, not full-plate arrivals. All frequency/mode rows are saved.

Nominal six/eight-ring GPU tensor tests, including three simultaneous bodies, gave roughly **1.50–1.59×** stiffness/coupling speedups and 1.32–1.35× consistent-mass action speedups. Existing factors and interface maps were unchanged. A two-thickness-layer CPU test also passed.

![Exact small-component pulse comparison](evidence/advanced-wave-optimization/exact-pulse-comparison.png)

## 2. Exact sparse PZT core: the better measured choice

At Q2 the element basis has only 27 scalar nodes. Recomputing tensor gradients, stress and transpose contractions can cost more than reading an assembled sparse operator, especially for three identical PZTs sharing matrix values. This was treated as a hypothesis and measured, rather than assumed from general high-order FE guidance.

`traxis/gpu_sparse_pzt_core.py` assembles the **original Gauss-6** sparse `KE`, `B` and `B'`. It uses a warp-cooperative CSR multi-RHS kernel: a matrix value is loaded once and applied to each body's independent FP64 input. It does not store a dense mechanical operator, dielectric inverse or electrical Schur complement. The existing persistent dielectric LU still performs

```
KE*u + Bi*(Dii^-1*(Bi'*u)) + g*(g'*u)/C.
```

The original `T`/`T'` interface maps, capacitance, poling, drive/open electrodes and input loading remain unchanged. The separate grouped builder reuses the original operator factories and exact LTS executor. Setup-only CPU sparse matrices are released after transfer. Production-style use stores only `KE/B/B'`; optional `D/M` matrices exist solely for component diagnostics. The cache requires the identical mesh and material objects.

| Nominal PZT, three bodies | Six rings | Eight rings |
|---|---:|---:|
| `KE*u` plus `B'*u` speedup | 4.31× | 4.28× |
| `B*phi` speedup | 5.40× | 5.36× |
| Combined eligible kernel speedup | 4.64× | 4.59× |
| Extra CPU assembly | 1.40 s | 1.63 s |
| GPU CSR payload including diagnostic D/M | 75.8 MB | 90.9 MB |

Maximum nominal random GPU action discrepancy remained around rounding level (less than 1e-12 relative acceptance tolerance; individual recorded values are much smaller). No tolerance-based dropping of small matrix entries was used. The CSR payload is shared across bodies, rather than tripled for three RHS. Additional grouped input/output buffers and existing fallback allocations still consume memory; these payload figures are not total GPU requirements.

The builder keeps the exact tensor path available and falls back to it on a sparse memory-budget rejection. A controlled injected setup `MemoryError` verified that the fallback returns the same full action to **3.04e-16 relative**. It does not silently change precision, mesh, physics or time steps. Native handle analysis remains before graph capture, with persistent buffers and factors.

## 3. Cumulative component performance and accuracy

The fixed regional operator fixture is 80×40×1 mm aluminum with bounded local refinement and three two-ring/16-sided PZT attachments. This is a small component support, not the production plate. Benchmarks apply independent random vectors or manufactured Lamb fields. No time integration or shortened full-plate simulation was run. Timings are medians of five warmed GPU-event samples, each containing eight captured action pairs.

| Variant | Full + local pair | Relative to previous best |
|---|---:|---:|
| Older sequential reference | 13.6908 ms | Reference only |
| Older batched implementation | 6.9019 ms | Reference only |
| Previous exact optimizations with warp mass | 2.7336 ms | 1.000× |
| New exact 6×6×3 tensor + warp mass | 2.5829 ms | 1.058× |
| **New sparse core + warp mass** | **2.4128 ms** | **1.133×** |
| Sparse core + experimental ragged mass | 2.8481 ms | 0.960×; slower |

The selected separate option is 11.7% shorter than the previous best and 65.0% shorter than the older batched path (2.86× speedup). Against the oldest sequential reference it is 5.67×; that larger figure includes previously completed optimizations and should not be presented as this phase's gain.

Random full/local action discrepancies are below 4e-16 relative. Manufactured complex S0/A0 fields across all six frequencies give worst sparse-path acceleration discrepancy **4.51e-14 relative**. CUDA Graph capture/replay and ordinary execution agree. The fixture's reported CuPy allocation pool was about 51.4 MB for the sparse combination versus 46.3 MB for the previous exact option, excluding driver/context allocations. Nominal larger PZT CSR payloads are listed separately above.

The changes are algebraic representation/scheduling changes. Consistent mass and the integrator are the same; unchanged operators preserve their dispersion, physical resonances and stability limits in exact arithmetic. Small matrix/spectrum, pulse and GPU checks support numerical equivalence. They do not establish accumulated full-plate phase/voltage errors or provide a new global stability certificate. No new defect-scattering or lateral-reflection validation is claimed. Their operators were not changed.

## 4. Exact mass scheduling experiment: memory wins, speed loses

The existing condensed mass factor batches host/interface blocks with three useful RHS alongside XY free-plane factors requiring six RHS. Padding can perform unnecessary solves. Identical XY factors were also repeated once per PZT.

`traxis/gpu_ragged_spectral_mass.py` implements a separate exact schedule: host blocks use three RHS; one verified-identical XY factor uses all body/free-plane/Cartesian RHS, eighteen here. It retains every mass entry and original Schur identity. Mixed or nonidentical XY factors are rejected rather than approximately shared. Native triangular analysis and workspaces persist through capture.

| Isolated regional mass inverse | Six rings | Eight rings |
|---|---:|---:|
| Previous warp schedule | 2.0246 ms | 2.3977 ms |
| Ragged schedule | 2.5876 ms | 3.0254 ms |
| Factor/workspace payload, previous | 27.88 MB | 32.91 MB |
| Factor/workspace payload, ragged | 15.95 MB | 18.07 MB |

The ragged schedule is about 26–28% slower despite saving about 43–45% of its own factor/workspace payload. Additional sequential solve groups and the smaller shared XY factor with more RHS changed GPU execution efficiency. The benchmark establishes the slowdown; it does not separately attribute time to each library-internal mechanism. Retaining the old fallback at the same time also means total experimental memory is not reduced by that percentage.

CPU/GPU random inverse differences were approximately 1e-15. Manufactured inertia forces at every frequency/mode preserved acceleration to 2.14e-15 and voltage curvature to 8.22e-14 relative. Those are acceleration/curvature checks, not propagated voltage waveforms. The first eight-ring attempt hit the existing 512 MiB factor forecast; a component-only retry with a 1024 MiB budget succeeded with about 6.3 GiB available RAM and the original available-memory guards retained. No guard was removed.

This method remains an explicit experimental option. The recommended new sparse combination continues to use the successful warp mass schedule.

## 5. Conservative activation and lazy propagation

[Boehm and Fichtner's lazy propagation paper](https://ethz.ch/content/dam/ethz/special-interest/erdw/geophysics/computational-seismology-dam/documents/Papers/Boehm_GJI_2018.pdf) intersects source influence and receiver dependence domains. Its practical discrete version uses physical traveltimes rather than the faster numerical grid velocity and evaluates the resulting errors experimentally. Therefore it is not automatically an exact replacement for our discrete solver.

`traxis/wave_activation_research.py` instead implements a strict algebraic support planner. Each stiffness dependency is included, electrically condensed PZT supports are treated as complete blocks, and activation closes over connected consistent-mass inverse blocks. LTS polynomial dependencies are propagated too. No amplitude cutoff or S0/A0-only velocity estimate is used. With a nonlocal mass inverse, support can spread throughout a patch immediately; outside it the explicit numerical support can move much faster than physical wave energy.

A 129-node spring component with a defect, consistent-mass patch and reflecting free ends matched the full reference exactly, including the receiver trace. All nodes became potentially active after 52 coarse steps; over 400 steps the theoretical row-work saving was 5.53%, excluding planning overhead. This is not a 3D/GPU speedup. If a long recording lasts 35,000 steps and algebraic support saturates after an assumed 100/200/400 steps, even skipping all work before saturation saves at most 0.29/0.57/1.14%. These are counting scenarios, not measured production saturation times.

No production activation was added. Physical-traveltime activation could be more profitable but would require error bounds or new near-front component tests covering numerical precursors, electromechanical nonlocality, scattered paths and late boundary reflections. Receiver-based early deactivation also changes what field/energy outputs remain valid. Tiny tails cannot simply be declared irrelevant to voltage cancellation.

## 6. Direction-dependent order and dispersion

`traxis/directional_spectral_research.py` solves a small, traction-free aluminum SAFE thickness pencil with exact in-plane wavenumber from the existing analytical Lamb solution. It varies the GLL thickness degree while holding material and thickness fixed. There is no 3D mesh generation, plate propagation, PZT coupling or production change.

| Thickness degree | Worst frequency error, 50–300 kHz | Largest phase drift over 350 us |
|---|---:|---:|
| 2 | 1.6755% | 633.35 degrees |
| 3 | 0.11359% | 42.94 degrees |
| **4** | **0.0002447%** | **0.09251 degrees** |
| Existing 5 | 0.00000500% | 0.001891 degrees |
| Analytical reference check, degree 8 | 7.12e-9% | 4.48e-7 degrees |

These are fixed-wavenumber frequency/phase diagnostics, not voltage waveform errors. They show why a sub-1% dispersion number can still produce unacceptable wiggles over a long record. Degree three was not accepted. Degree four has encouraging uniform-plate behavior, but interfaces, local PZT strain/charge cancellation, evanescent modes, defects and boundaries remain untested.

Changing bulk-only `5/5/5` to `5/5/4` would reduce thickness nodes by 16.7% and idealized derivative work by roughly 21%. These are operation-count projections. Keeping degree five near PZTs/defects requires nonconforming polynomial interfaces and potentially new constrained-mass blocks, whose cost could erase the saving. No production mixed-order implementation or acceptance is claimed.

![Measured component performance and directional dispersion](evidence/advanced-wave-optimization/performance-and-dispersion.png)

## 7. Other directions and why they were not implemented

- **Temporal blocking:** existing graph replay already reduces host launch overhead. True multi-step spatial tiling needs dependency halos and must respect the interleaved electrical and coupled mass solves. A 2×2-cell Q5 tile needs at least 52,272 bytes for three displacement states alone; 4×4 needs 190,512 bytes, before fluxes, halos or PZTs. This is a poor straightforward shared-memory fit on the local GPU. H100 resources differ, but no H100 claim was measured. No unsafe multi-step tile bypassing patch synchronization was added.
- **Locally implicit/IMEX:** [Faßbender et al.](https://arxiv.org/abs/2310.14712) demonstrate a credible Newmark IMEX treatment for small cut cells. TRAXIS is not that cut-cell model. A local implicit solve can remove a stability restriction while retaining phase error and adding interface coupling solves. Saved scalar oscillator calculations compare `2 asin(omega H/2)/H` for leapfrog with `2 atan(omega H/2)/H` for trapezoidal Newmark. Neither formula certifies an electromechanical IMEX implementation. This was not prioritized over measured exact gains.
- **Localized DG/ADER:** COMSOL and SeisSol illustrate its benefits. However, aluminum already has a diagonal bulk mass; DG would duplicate face DOFs and introduce numerical fluxes. A conforming-PZT/DG-host coupling is a new formulation, with traction, energy and spurious-reflection tests required. It does not automatically eliminate the electrical or constrained PZT mass costs.
- **Hybrid modal–FEM propagation:** CIVA's SAFE/hybrid concepts are relevant, but full 3D near-fields require higher and evanescent modes, interface matching, scattering and reflected paths. The earlier component-reduction study already found that voltage agreement can conceal poor interface forces and startup response. It also identified an excessive dense nominal interface footprint. No repeated generic MOR attempt, training dataset or preliminary full-system solve was introduced.
- **Further exact structured mass inversion:** the existing Kronecker thickness condensation is retained. The ragged experiment above directly tests remaining RHS padding/factor reuse. Replacing constrained patch mass by a diagonal or using elementwise inverses as a global inverse would not be an exact optimization.

## Full-system projections and limitations

For the measured eligible sparse-core speedup of approximately 4.6×, Amdahl scenarios give:

| Assumed fraction of original runtime in eligible tensor kernels | Conditional whole-run speedup | Runtime reduction |
|---|---:|---:|
| 20% | 1.19× | 15.6–15.7% |
| 40% | 1.46× | 31.3–31.4% |
| 60% | 1.88–1.89× | 46.9–47.1% |

The fractions are assumptions, not a measured full-plate profile. The measured small regional saving was 11.7%. Electrical LU, exact mass inversion and aluminum remain. Initialization must be included for short jobs; nominal extra CPU sparse assembly was 1.4–1.6 s and is reused across matching PZTs. The measured grouped eligible-kernel savings imply a rough setup break-even after hundreds to low thousands of repeated action pairs, depending on geometry and allocation/compilation costs. No RunPod/H100 or full-system speedup is declared measured, and larger-step, mixed-order and sparse-kernel projections were not multiplied together.

## Validation, preservation and use

Evidence in [this directory](evidence/advanced-wave-optimization/) includes every frequency/mode result, raw/envelope pulse differences, resonance and matrix checks, graph and ordinary GPU comparisons, timings with individual samples, allocation payloads, rejected directions, analytical calculations, plots and portable checksums. Drivers are under `examples/advanced_*` and `examples/report_advanced_wave_research.py`.

The new builder is explicitly opt-in:

```python
from traxis.gpu_extruded_pzt import build_system, gpu_lts_simulate
system = build_system(base, mesh, attachments, masses, native=True,
                      condensed_mass=True, warp_mass=True,
                      pzt_backend="sparse", mass_backend="warp")
```

This illustrates adapter selection only; it does not launch a simulation. The original scheduler remains unchanged. The exact extruded tensor alternative is `pzt_backend="extruded"`; ragged mass requires an explicit experimental selection. Existing original builders remain available as references/fallbacks. Follow the existing runner's native-factor binding, screen and close policies; this phase does not add a new full-system stability certificate.

The final regression suite ran 52 tests: 51 passed and the optional native Elmer test was skipped. SHA-256 and Git checks cover all 910 pre-existing tracked files and confirm that the previous solvers, LTS implementation and production settings remain unchanged. The original audit branch is also unchanged. Component equivalence supports further use of the separate exact optimizations; it does not constitute full-system validation.
