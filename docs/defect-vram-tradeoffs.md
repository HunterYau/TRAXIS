# GPU memory/work tradeoffs after 9b2d191

All changes are separate additions on `research/defect-vram-tradeoffs` in its
own worktree. No other worktree was modified. No plate transient, shortened
plate transient, remote connection, or RunPod operation was performed.

The target is H100 PCIe, 80 GB VRAM and 251 GB RAM. All measurements here are
local RTX 3060 Ti component/static/I/O measurements. H100 times are conditional
estimates, not verified performance. The 20-30 minute target is not established.

## Audit: low occupancy is not an allocation cap

The previous 8-16 GB fine-mesh number was a footprint estimate, not a GPU limit.
The configured device budget is already 68 GB, and the host budget is 210 GB.
Allocation checks also consult actual free memory. No limit was raised to 80 GB;
leaving room for contexts, library workspaces, caches and unexpected factor fill
is intentional. There is no benefit to reserving unused memory without work to
reuse in it, and GPU utilization is not the fraction of VRAM occupied.

The following are already resident during propagation: stiffness/patch CSR
coefficients, regular operators, mass axis coefficients and corrections,
electrical coupling, dielectric factors, native plans/workspaces, sources,
states, readout and recording buffers. Native graph actions contain no CPU
assembly, host factor solve or repeated operator upload. Only the scheduled
observations, checkpoints, journal flushes and progress/resource queries leave
the GPU. More VRAM cannot directly accelerate Python/SciPy assembly or plotting.

The successful tensor mass, sparse large-patch lifts, all-sector projection,
electrical batching, source correction, graph execution and preprocessing caches
were reused. The previous references and fallback packages remain intact.

## Newly selected resident planar electrical inverse

The existing exact thickness separation is retained. For every electrical
thickness mode j, the reference solves A_j eta_j = b_j with native sparse LU.
`gpu_resident_dielectric.py` instead precomputes A_j^-1 by solving blocked
identity columns with the same reference LU, and stores these **small planar**
blocks on the GPU. There is no full three-dimensional PZT inverse, mechanical
condensation, potential truncation or dense global Schur matrix. Every
electrical mode, contact, electrode condition and FP64 coefficient is retained.

The stored inverse is checked against A reconstructed with the actual LU row
and column permutations. Blockwise one-norm residual and symmetry checks reject
an inaccurate inverse; it is not silently symmetrized. Independent full
electromechanical action, voltage and transient comparisons additionally check
the complete coupled formulation. These are floating-point checks, not formal
interval certificates. Original sparse electrical owners remain selectable.

Persistent native cuBLAS handles/buffers are created and bound before graph
capture. The new adapter reports its active implementation; no silent sparse
fallback is used in the benchmark. The physical time-update methods are
inherited by identity. The original forcing polynomial is recomputed using the
selected operator. No time step, stability threshold or acceptance policy changes.

Actual finalized PZT diameter 7 mm, thickness 0.2 mm, all potentials:

| Two independent PZT RHS | Coarse | Fine |
|---|---:|---:|
| Body nodes | 4,005 | 12,439 |
| Planar unknowns x thickness modes | 801 x 3 | 1,777 x 5 |
| Native sparse electrical solve | 0.64592 ms | 1.32333 ms |
| Selected resident electrical solve | 0.12242 ms | 0.46832 ms |
| Measured isolated speedup | 5.28x | 2.83x |
| Complete resident electrical storage | 15.49 MB | 126.63 MB |
| Relative electrical difference | 5.93e-16 | 6.69e-16 |
| Observed additional constructor time scale | about 0.12 s | about 1.08 s |

There is one shared set of blocks for both PZTs, with independent RHS. The
selected local policy uses separate RHS products for the smaller coarse blocks
and one multi-RHS product per mode for fine blocks. This is measured local
dispatch tuning, not a universal H100 optimum; destination component tests
remain necessary. Native FP64 Tensor Core execution is not claimed locally.

### Independent and combined qualification

| Bounded component | Latest throughput baseline | Combined resident method | Direct speedup |
|---|---:|---:|---:|
| 9,657 DOF complete action | 0.92211 ms | 0.81421 ms | 1.13x |
| 36,849 DOF complete action | 1.99725 ms | 1.69856 ms | 1.18x |
| Actual fine-contact, 93,495 DOF complete action | 5.54630 ms | 4.51589 ms | 1.23x |
| Same fine-contact 512-step trajectory | 5.73687 s | 4.90073 s | 1.17x |

The fine-contact test retains the actual 12,439-node body, full coupled mass,
host contact and all mechanical/electrical coordinates. Voltage difference was
1.73e-14 relative; state difference 2.67e-14; modified discrete energy drift
2.22e-16. Live CuPy allocations rose from 321.77 to 429.21 MB; observed host RSS
rose from 2.200 to 2.271 GB. Constructor timings were 21.82/19.21 s in fixed
order with warm caches, and are **not** a controlled initialization speedup.

Over the complete 350 us, independent 150 x 50 mm intact/recessed components
were compared against immutable saved exact-reference data, for all six source
frequencies. Worst total/defect-induced voltage, envelope, wiggle or charge
discrepancy: **2.88e-10%**. Worst driven-charge error: 2.40e-10%. Worst weighted
spectral phase RMS: 7.97e-11 degrees; envelope-peak time differences: zero.
No amplitude fit, phase correction, time shift or interpolation was used.
These components use current 7-mm bodies but not the full fine spatial layout.
They do not establish full-plate temporal/spatial accuracy or H100 performance.

## GPU reconstruction and bounded larger batches

`defect_gpu_fft_post.py` preserves linear convolution padding, all six sources,
FP64, the same second-order-endpoint gradient, Kaiser-5 polyphase antialias
filter, actual-voltage direct-charge correction, timestamps, datasets, units,
compression and atomic publication. Kernel FFTs are shared across sources;
intermediates remain GPU resident until final sampled arrays are copied out.
Full-rate voltage/convergence metrics are not downsampled or changed.

Measured arbitrary numeric I/O fixture, **not physical waveforms**:

| 58,801 samples, 826 probes, six sources | Time |
|---|---:|
| Existing shared-FFT CPU reconstruction | 95.642 s |
| GPU, 64 columns | 17.232 s |
| GPU, actual 128 columns, CPU timing reused | 16.765 s |

The controlled 64-column comparison is **5.55x** faster, with worst numerical
difference 4.53e-15 relative. It saves about 78 seconds on this numeric workload,
not fivefold acceleration of plotting, propagation or the whole study.
The cold small 8,193-sample fixture was slower (5.78 s GPU vs 0.34 s CPU) because
FFT/filter initialization dominated. GPU postprocessing is useful for large
recordings, not all files. Its first-call initialization is included above.

128 columns raised sampled live storage to 611 MB, reserved pool to 1.283 GB
and added device allocation to 1.298 GB; native transient workspace peaks may
be higher than these samples. Host RSS was 609 MB. A preceding approximately
60-column test sampled 329 MB live / 652 MB pool / 682 MB added device storage.
The small 128-column timing benefit is not enough to establish a robust extra
gain; **64 columns remains the default**, with a 4-GiB scratch budget.

An initially overconservative *new experimental* batching guard tied GPU
scratch to host free memory and reduced requested 128 columns to 60. It was
corrected to budget GPU scratch and host input staging separately, then actual
128-column execution passed. The unchanged original solver did not have this
new guard. Both device and host headroom are still checked. There is no request
to fill all available VRAM.

The missing CUDA-12 FFT library was installed only under this worktree's
ignored outputs directory; the shared environment was not changed. Manual
Linux requirements include cuFFT explicitly. CuPy FFT plan workspaces and
allocator caches are included in headroom considerations, not confused with
live arrays. No dependency is automatically installed by the solver.

The genuine recorded 6-mm component also passes GPU-vs-CPU field reconstruction:
worst relative field difference 5.47e-14, including velocity and charge.
Interrupted/resumed state, voltage and probe arrays are bitwise identical.
This directly tests the combined solver/recording/postprocessing path, not just
separate formulas. It remains a plumbing/component test, not a plate result.

## Methods tested or excluded

| Method | Evidence / decision |
|---|---|
| Resident separated electrical blocks | Newly implemented, independently tested, combined and selected |
| GPU FFT/gradient/FIR reconstruction | Newly implemented, numeric scaling and genuine recorded fields pass; selected for large production journal |
| Larger electrical batch | Tested 1/2/8 RHS; fine 8-RHS speedup falls to 1.49x; extra independent simulations are not added just to fill a batch |
| One strided-batched inverse call | Coarse two-RHS 1.014 ms, fine 4.478 ms: slower than reference; retained optional, excluded |
| GPU inverse construction | Tested: coarse 0.448 s vs CPU 0.123 s; fine 0.937 vs 1.077 s. Small order-dependent saving does not justify selecting it; CPU setup retained |
| Dense axis GEMM mass inverse | Newly implemented exactly; static coarse/fine 8.117/32.902 ms vs structured 1.111/3.149 ms, about 7.3x/10.4x slower locally; excluded |
| Fully dense local 3-D inverse | Not allocated: fine contact 30,493 scalar DOFs requires 7.44 GB per patch; reading both PZT inverses once per action already costs 14.9 GB, even with perfect reuse across the three RHS. At 117,600 actions that is about 1.75 PB, or 14.6 minutes at an ideal sustained 2 TB/s before any other work. Capacity is not the principal problem |
| Full dense electromechanical Schur | Not allocated: roughly 37,317 mechanical PZT coordinates imply about 11.14 GB per body, large setup and repeated traffic, versus 126 MB separated electrical cache |
| Precomputed global mass lift from every boundary | Not allocated: fine background 1,308,391 nodes times thousands of ports would consume tens of GB and stream it each action; exact tensor/port method avoids that traffic |
| Larger journal/checkpoint pools | Existing measured journal write about 6 s and overlapping wait about 3 s for full numeric layout, with checkpoints minutes apart. More buffering does not remove compression/disk work; previous async snapshot gain only 1.07x. No default memory increase justified |
| Concurrent setup/propagation/rendering | Not enabled: raises combined host working sets/CPU contention and distorts timings; no qualified independent speed benefit |
| GPU global assembly | Not substituted: CPU independent sparse/reference matrices are still required by current verification and partition APIs; a GPU duplicate would add transfer and assembly work. The measured GPU setup trial is reported above; a scalable matrix-free reference redesign remains future work |

Dense-axis GEMM has only a few MB of coefficients but many more FLOPs than PCR;
H100 FP64 hardware differs from RTX. It remains an optional destination static
test, not a claimed H100 regression or shortcut promoted without evidence.

## Conditional H100 forecast and memory

Only the electrical substage is discounted: assumed H100 gains 3x coarse / 2x
fine in the planning case, below local isolated gains. Mass/stiffness times are
unchanged. The measured numeric I/O saving (1.307 min) is subtracted once from
the old postprocessing allowance; no speedup is applied to the entire allowance.
About 0.12/1.08 seconds inverse construction is added. Previous setup/render
allowances remain unmeasured full-layout/H100 assumptions. Complete-component
speedups are **not multiplied** with the isolated solve or I/O ratios.

| Conditional planning minutes | Coarse | Fine | Study |
|---|---:|---:|---:|
| Propagation only | 5.82 | 18.28 | 24.09 |
| First study, including allowances | 21.68 | 41.72 | 63.40 |
| Reusable setup | 18.61 | 37.62 | 56.23 |
| Optimistic first study | 11.25 | 21.37 | 32.62 |
| Conservative first study, no H100 benefit | 64.13 | 108.24 | 172.37 |

The optimistic fine scenario is compatible with 20-30 minutes, but **does not
establish that runtime**; a similarly favorable scenario already existed in
the parent forecast. The planning fine estimate improves from 44.32 to 41.72
minutes, or 40.22 to 37.62 warm. The remaining mass substage is about 11.36 min
of the fine propagation projection, versus about 1.31 min electrical. Setup
13.74 min and recording/rendering 9.70 min still dominate the non-propagation
allowance. These are conditional stage costs, not a measured H100 profile.

The resident electrical cache adds at most about 16/127 MB before releasing
the old factors; the actual fine component's net live increase was 107 MB.
Propagation estimates therefore remain about **4-10 GB coarse / 8-17 GB fine**.
Conservative whole-workflow planning, including overlap with retained engine
arrays, the 4-GiB reconstruction budget and workspace margin, is approximately
**4-16 / 8-23 GB VRAM**. These are unverified production forecasts, not claims
that every byte will be allocated. The unchanged 68-GB guard and actual free
memory checks remain authoritative on an 80-GB device.

Production host RAM forecast remains **25-60 GB coarse / 75-180 GB fine**; the
small planar inverse scratch is bounded, and GPU reconstruction uses streamed
host staging rather than a complete field copy. The 210-GB budget leaves
41 GB relative to the stated 251-GB allocation. Full assembly/factor fill and
native workspaces must still be checked on destination hardware. Scientific
disk storage/output content is unchanged; retain the parent 100-GB free-disk
recommendation for real execution. Numeric test fixtures are clearly labelled
and are not included in the transfer archive.

## Preservation, qualification limits and manual use

All pre-existing files remain unchanged; changes are separate modules, tests,
config, evidence and entry point. SHA-256 preservation is recorded alongside
the raw metrics. The two meshes, two transducers, six frequencies, 350 us,
5.952380952 ns fourth-order step, actual stability decision, no-halving policy,
checkpoint/ETA/journal behavior and scientific figures/VTK remain available.

The memory preflight reuses the existing exact stability/assembly checks and
adds the resident-cache dimensions conservatively to the device forecast.
The actual inverse residual and static coupled check are performed before a
manual production propagation. Invalid cache/memory/native-library/stability
checks fail closed. No new automatic runs or infrastructure lifecycle action
exists. Full fine-layout temporal/spatial qualification and H100 dispatch/fit
are still unresolved; component tests do not replace them.

See [inactive commands and dependencies](../offline/defect-vram/README.md).
Use the earlier throughput entry point/output folder as the conservative
fallback. Never mix run receipts between profiles.

All **78** focused regression tests passed, including the previous stability,
fourth-order forcing, mass, cache, storage and scheduler checks plus the new
LU-permutation, memory-preflight and inherited-update checks. The extracted
archive is separately verified before delivery.

## Supporting sources

- [NVIDIA cuBLAS](https://docs.nvidia.com/cuda/archive/12.9.0/cublas/index.html): FP64 GEMM, batched layouts and persistent native handles. Dense replacement is used only for bounded precomputed planar blocks, not as a general recommendation to invert a sparse system.
- [CuPy FFT guide](https://docs.cupy.dev/en/v13.4.0/user_guide/fft.html): FFT plans and workspace caches; cached memory is not free headroom.
- [CuPy FFT plan cache](https://docs.cupy.dev/en/stable/reference/generated/cupy.fft._cache.PlanCache.html): explicit plan-workspace accounting.
- Existing physical/formulation and scientific visualization references remain
  in the parent reports. This phase changes evaluation/storage, not physics.
