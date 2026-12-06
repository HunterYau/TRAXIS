# Defect solver setup and postprocessing optimization

Continues `74ea31a` in the isolated worktree/branch
`research/defect-overhead-performance`. Other worktrees were not modified.
The earlier regional package remains the fallback. No plate transient,
shortened plate transient, new component transient, or RunPod operation was
performed in this phase. GPU qualification used static operator applications.

## Main finding

The quoted fine-mesh **36 minutes of overhead was an allowance, not an H100
measurement**: 20 minutes initialization/screening and 16 minutes recording,
reconstruction and visualization. It cannot be treated as a measured bottleneck
or assigned to individual functions after the fact. The 20.49-minute propagation
estimate is also a conditional hardware model, not an H100 timing.

Actual production-geometry-only checks found:

| Quantity | Coarse | Fine |
|---|---:|---:|
| Host nodes | 430,211 | 1,350,051 |
| PZT nodes per body | 4,005 | 12,439 |
| Mechanical DOFs | 1,309,857 | 4,114,125 |
| Host elements | 42,688 | 143,856 |
| Elements per PZT | 384 | 1,296 |
| Local geometry generation | 0.716 s | 1.334 s |
| Exact-signature cached element screening | 0.020 s | 0.048 s |
| Historical cold-screen timer in existing certificate | 7.291 s | 19.746 s |
| Unique element eigenproblems in certificate | 1,045 | 2,336 |

The historical cold timers are existing receipt measurements, not new H100
measurements. No redundant eigenproblems were recomputed. Geometry and the
element-screen certificate were inspected without assembling a full plate K/M,
constructing plate time states or integrating. These measurements rule out
mesh generation and an exact cache hit as explanations for tens of minutes.
They do **not** measure large coupled sparse assembly/factorization.

The original LF2 certificate numbers are not the selected fourth-order cutoff.
For plain fourth order the connected scalar interval is H² lambda < 12, with
the existing actual inverse-error allowance. The old permissible values remain
about 9.570 ns coarse / 6.348 ns fine before that small allowance. The selected
H = 350 us / 58,800 = 5.952380952 ns is unchanged. No step-halving rule was added.

## Audit and selected changes

Already active and preserved: exact regular aluminum sum factorization,
blocked tensor mass inversion, full physical patch corrections, all four fine
reflection-factor sectors, sparse PZT mechanics/electrical coupling, fast
dielectric solves, sparse electrode readout, multiple-RHS execution, native
GPU graph plans, broadband source correction, checkpoint/journal recovery,
progress/ETA, scientific recording and quantitative convergence metrics.

Previously repeated work:

1. Preparation and execution independently generated the same geometry,
   extrusion forms and full material matrices.
2. Three byte-identical scalar Cartesian mass problems were factored before
   sharing them. The CPU reference then constructed triplicated block factors.
3. Local mass lifts and port corrections were recomputed in preparation and GPU
   construction. Existing local GPU inverse caches did not cover those arrays.
4. Every source frequency recomputed the same probe-kernel forward FFT.
   Derivatives and compressed HDF5 writes were then handled one column at a time.
5. Frequency figures and movies were produced sequentially.

New opt-in implementations:

| Method | Implementation | Retained reference |
|---|---|---|
| Batched exact Q2 planar quadrature | `traxis/defect_vectorized_forms.py` | original element loop |
| Checked mesh/forms/material-CSR caching | `traxis/defect_cached_forms.py`, `defect_setup_reuse.py` | original constructors/assembly |
| Exact scalar factor sharing before factorization | `SharedMassFactory` | original three scalar factors |
| Shared CPU multiple-RHS mass action | `SharedGroupedMass` | original grouped block factors, built lazily on demand |
| Checked local lift/port array caching | `ArrayCache`, optional capacitance hook | original LU/solve, all residual checks |
| Shared FFT / vector derivative / blocked HDF5 output | `traxis/defect_shared_fft_post.py` | original column-wise reconstruction |
| Independent frequency rendering | `traxis/defect_parallel_figures.py` | one-worker mode and original renderer |
| Inactive orchestration / actual cost collector | `examples/defect_overhead_study.py`, `defect_overhead_costs.py` | original regional scheduler |

Small optional constructor/callback hooks were added to eight existing files;
their default behavior remains the original implementation. There is no
replacement time integrator, GPU mechanical action, material model, interface
map, electrode equation, spatial resolution or acceptance threshold.

## Mathematical preservation

For matching Cartesian supports the exact mass is a permutation of
diag(A,A,A). Factoring A once and solving three sets of right-hand sides is
the same inverse. Reuse requires matching density, dimensions, regional grids,
quadrature forms and complete sparse maps by numeric content hashes. Distinct
supports use the original grouping. Older adapters requesting block-factor
attributes still obtain the original exact block representation lazily.

Batched quadrature uses the same Q2 shapes, Gauss points/weights, Jacobian,
inverse Jacobian, determinant and condition checks, and local matrix products.
No quadrature order or mass treatment changes. Curved-element checks at
Gauss-3, 6 and 8 compare to the original independent element loop.

The cached condensation values remain T = A_II^-1 A_IB and
H = (I + Delta G)^-1 Delta, followed by the existing symmetry and residual
checks. Sparse LU is still generated where required by the independent CPU
reference; native factors are not pickled or restored without validation.

Setup cache keys include the source closure and complete numeric inputs.
Arrays and CSR blocks are non-pickled FP64/integer data with checksums and
atomic receipts. Corruption fails before use. There is no approximate cache
match, changed interface, reduced mass, mode truncation or altered precision.

Uniform-grid reconstruction uses the same linear convolution as the reference,
with real FFT padding to at least 2*N-2 for N kernel samples and N-1 source
samples. One kernel FFT is reused across six sources; inverse FFTs remain
separate. The source-corrected forcing, actual direct-electrode voltage term,
Kaiser-5 antialias filter, full-rate quantitative voltages, gradient definition,
time stamps, charge convention and LZF compression are preserved. Temporary
derived files are renamed only after successful completion.

Frequency rendering uses the original plotting function with disjoint output
names. Shared comparison scales are still evaluated across both meshes for
each frequency. Charge plots/metadata are written once by the parent process.
No field, figure, frame, output format, sample or scientific mode was removed.

## Measured local results

RTX 3060 Ti 8 GB / approximately 16 GB host machine. Sequential benchmark jobs;
two BLAS/OpenMP threads. Available memory was checked before launch. CPU/disk
timings vary; the following are individual observations, not confidence bounds.

### Complete component initialization

Current 7-mm PZTs and 30-mm recess in a **150 x 50 mm component**, two physical
PZTs. This is not the production plate and no time integration was performed.

| Subdivision | DOFs | Reference build | New cold build | New warm build | Warm speedup |
|---|---:|---:|---:|---:|---:|
| 1 | 9,657 | 0.798 s | 0.822 s | 0.256 s | 3.11x |
| 2 | 36,849 | 3.322 s | 2.919 s | 0.820 s | 4.05x |
| 3 | 81,609 | 5.912 s | 5.050 s | 1.822 s | 3.25x |

Stiffness/mass matrices, capacitance, electrode coupling, scalar and grouped
mass inverses, electromechanical stiffness action and voltage comparisons
were **identical in these tests**. Local lift and port-cache comparisons were
also identical. This does not imply that all future hardware execution is
bitwise identical; mathematical equivalence is the intended guarantee.

At subdivision 3, first/repeated full capacitance setup was 1.291/0.756 s
(1.71x). A 10.2-MB lift took about 0.24 s to compute/write in an intermediate
measurement and about 0.014 s to read/verify later. The remaining sparse factor,
regional construction and residual checks are deliberately retained.

The final instrumented initialization profile was 4.554 s reference,
5.118 s cold and 1.997 s warm. The difference from the uninstrumented table
shows why cold cache writing is **not guaranteed to accelerate preparation**.
Benefits primarily accrue when execution reuses preparation work or a later
identical run reuses its cache. Inclusive function timings overlap and must
not be added. In the final warm profile, cached material assembly was about
0.435 s; the full inherited initialization was about 1.74 s. Contact maps,
sparse congruences, scalar factor construction and copying remain costs.
The old approximately 0.55-s triplicated grouping stage was eliminated from
the new path; its legacy representation is still available on request.

Observed assembly peak working set was about 1.51 GB. This is a local component
measurement, not production RAM qualification.

### Reconstruction and rendering

| Test | Reference | Optimized | Speedup | Data discrepancy |
|---|---:|---:|---:|---:|
| Numeric I/O: 8,193 samples, 33 nodes, six sources | 0.926 s | 0.315 s | 2.94x | zero |
| Numeric I/O: actual 58,801 samples, 33 nodes, six sources | 5.823 s | 3.938 s | 1.48x | zero |
| Saved 6-mm component figures, two labels, six frequencies, no movies | 28.099 s | 15.903 s | 1.77x | all 20 PNGs byte-identical |

I/O fixture values are explicitly arbitrary numbers, not simulated or
experimental waves. They test convolution, derivatives, both charge channels,
resampling, dataset layout and storage. Full-length scratch forecast was
363 MB and measured process peak about 278 MB. The two independent output
files differed in HDF5 chunking/storage size, not dataset values.

Full-length 33-node optimized stage timings: kernel reads 0.065 s, shared
kernel FFTs 0.171 s, inverse FFTs 1.499 s, derivative/filter work 1.941 s,
HDF5 writes 0.237 s. Filtering/inverse FFTs remain dominant within that test.

The renderer test used existing genuine recorded component data. Two labels
intentionally copied the same component solely to check renderer identity;
it is not presented as spatial convergence. PDF/SVG formats and labels were
retained. Movie output remains the original renderer but its two-worker
speedup was not measured by this test.

A separate production-sized streamed journal I/O fixture records the complete
58,801 x 2,480 numeric kernel layout using the actual 4,096-row journal and
compression scheme. Its measurements are archived separately in
`docs/evidence/defect-overhead-performance/recording-production-layout.json`.
It is an I/O measurement only, not a plate simulation. Writing took **5.995 s**,
including **5.825 s** writer work and overlapping **3.025 s** backpressure.
Complete six-frequency reconstruction took **101.800 s**: reads 2.928 s, kernel
FFTs 5.324 s, inverse FFTs 40.851 s, derivatives/filtering 47.977 s and writes
4.442 s. Thus the complete numeric journal/reconstruction workload measured
about **1.80 minutes** locally. This excludes full-state snapshots, plotting,
video and metrics, and does not measure interference during propagation.
Stored fixture size was 1.80 GB; it is retained only as labelled test data.

### Static GPU and scheduler integration

Both 6-mm assembly layouts passed the original mass/stiffness/stability
preflights and exact prepared-receipt reuse. Static native graph applications
agreed with the independent assembled CPU reference at roughly 10^-15 relative
error (worst below 5e-15 in the final check). No time steps were run. The final
GPU fixture measured its constructor, native graph action and device memory;
these values are component results, not H100/full-plate timings.

All 43 focused regression tests passed, including old cache, stability,
electrical, missing-journal-source, restart/storage and regional operator
tests. The extracted final package is checked independently before delivery.
Source/hash preservation is recorded in `preservation.json`.

## H100 PCIe forecast and its limits

The model deliberately does not multiply initialization, FFT and renderer
speedups together. Propagation remains the earlier conditional projection.
For planning, 25% of setup cost receives no cache discount. The remaining
75% uses the measured **combined cold-plus-warm build** gain (about 1.72x),
or the 3.25x warm gain for reusable setup. Twenty percent of postprocessing
receives no discount; the affected share is assumed 40% reconstruction and
60% independent frequency rendering. Those fractions are **assumptions**,
not measurements of a production plate. The conservative case assumes no
setup-cache benefit. These are scenarios, not confidence intervals.

| Conditional minutes | Coarse | Fine | Two-run study |
|---|---:|---:|---:|
| Optimistic, first study | 13.0 | 24.2 | 37.3 |
| Planning, first study | 23.7 | 45.2 | 68.9 |
| Planning, reusable setup | 20.6 | 41.1 | 61.7 |
| Conservative | 64.6 | 109.9 | 174.4 |

Planning fine breakdown: **20.49 min propagation + 13.72 min setup/screening
+ 11.01 min recording/reconstruction/visualization = 45.21 min**.
Reusable setup lowers the middle allowance to 9.62 minutes.

The direct geometry/screening and production-sized I/O measurements constrain
some stages much better than these old broad allowances. They indicate that
the inherited 36-minute figure is poorly justified, rather than proving that
the solver actually spends that long. Keeping explicit unmeasured allowances
is preferable to advertising a newly measured H100 runtime that does not exist.

Using the measured 1.80-minute journal/reconstruction workload instead of the
broad postprocessing allowance, the planning setup and propagation estimates
leave about **4.0 minutes** for all remaining rendering, snapshots, metrics
and unmodeled overhead to meet 40 minutes on a first study; warm setup leaves
about **8.1 minutes**. This is a conditional budget, not a measurement or a
new guaranteed forecast. The 101.8-second I/O timing is local CPU/disk work,
not an H100 benchmark.

Under 40 minutes is plausible in the favorable cases, but **not established**.
Destination host CPU allocation, sparse fill, OS/file-cache behavior, SSD
bandwidth, graph workspaces, GPU allocation/clock and recording interference
remain important. H100 FP64 throughput does not directly accelerate SciPy LU,
Python assembly or matplotlib. Current CUDA operators were not changed, so
there is no new H100 propagation-speedup claim in this phase.

Steady/peak VRAM projections are unchanged: approximately 3–7 / 4–9 GB coarse
and 6–12 / 8–16 GB fine. Existing guards remain 68 GB VRAM and 210 GB host RAM.
Host RAM remains an unverified 25–60 / 75–180 GB forecast; sharing CPU factors
may lower it, but no production reduction is claimed. Allow about 2–4 GB
coarse / 6–12 GB fine extra setup-cache disk space, estimated from measured
component CSR storage and actual DOF counts. Reserve at least 100 GB total
free disk, including original scientific snapshots and derived artifacts.

## Remaining methods and decisions

- Genuine regional LTS still has the previously measured exact Riesz-projector
  cost/global consistent-mass dependence. The cheap coordinate projection
  failed source closure. No incompatible shortcut was enabled.
- Thickness IMEX still does not remove the fine contact's **in-plane** limit;
  its small exact implicit inverse is not a scalable production patch solver.
  Static algebra success is not sufficient to activate it for this plate.
- Narrow thickness, causal dynamic condensation, fused modal substeps and
  geometry-specific PZT reduction remain optional/unqualified for the current
  full geometry. Exact setup caching does not repair their accuracy issues.
- Additional CUDA kernels, mixed precision, temporal blocking and hybrid
  analytical propagation were not reimplemented: this phase's bottlenecks are
  CPU/IO duplication and postprocessing. No new evidence overcomes the prior
  global-mass/electrical-dependence limitations.
- Parallel host/body assembly was not enabled: the body is small relative to
  the host, while simultaneous large sparse initialization increases peak
  memory. Independent rendering has a measured benefit and bounded workers.
- GPU preprocessing was not introduced merely to move CPU work to the GPU:
  persistent exact reuse removes repeated work and avoids new transfers and
  factorization architectures. Large global CPU assembly/factorization remains
  the most consequential unmeasured setup opportunity.

## Scientific archive and manual execution

The unchanged recording keeps full-rate voltage/charge kernels, buffered
FP64 field probes, full-state snapshots, geometry/connectivity, timestamps,
configuration/source metadata, telemetry and checkpoints. Postprocessing still
generates all six voltage overlays/envelopes/residuals/spectra/spectrograms,
arrival metrics, sampled wavefields, movies, charge plots, geometry/thickness
views, mesh quality/strain/stress/energy snapshots and ParaView VTK/PVD outputs.
Unsupported modal separation or experimental amplitude calibration is not
invented. Existing transformations/units/captions remain documented.

`performance-breakdown.json/.csv` collect actual saved initialization,
screening, mass construction, graph, copying, writer/backpressure, snapshot,
reconstruction and rendering timers. Missing measurements remain absent;
overlapping writer/GPU timers are not added as if disjoint phases.

See [the exact inactive commands](../offline/defect-overhead/README.md).
The package retains dependencies, original configuration, two-run schedule,
stability acceptance, checkpoints and all fallback implementations. It is
ready for **manual destination setup and preflight**, subject to the already
reported full-layout temporal/spatial qualification and hardware-dependent
memory/native-library checks. No full-plate validation is claimed here.

## References

- [SciPy real FFT padding](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.next_fast_len.html): fast padding length at least the linear convolution length.
- [SciPy sparse LU](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html): reusable CSC factorization/solve interface.
- [h5py dataset chunking and slicing](https://docs.h5py.org/en/stable/high/dataset.html): hyperslab I/O and chunk-aware access; different chunks preserve dataset values.
- [Python process pools](https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor): independent worker processes, not concurrent access to one matplotlib state.
- The physical/numerical references, GPU qualifications and failed LTS/IMEX
  investigations in [the parent report](defect-regional-performance.md) remain
  applicable. This phase changes exact computation/storage organization.
