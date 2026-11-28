# Optimized full-plate PZT convergence preparation

Prepared on `research/spectral-solver-optimization`, based on `3352499` and the research through `be41183`. No production plate, shortened production benchmark, or RunPod operation was executed during this work. The full-size implementation is present; full-system accuracy, stability and resource consumption have **not** been validated by a full run.

## Implementation and preserved references

The separate entry point is `examples/optimized_pzt_convergence.py`. It uses the existing locally refined aluminum mesh and Q2 spectral PZT formulation. The new `traxis/convergence_*.py` modules do not overwrite previous integrators or operators.

| Method | Integration and use |
|---|---|
| `exact-lts` | Default. Algebraically equivalent coarse-source two-level LTS2, with exact optimized operators and persistent graph execution. |
| `reference-lts` | Selectable original `gpu_local_aluminum.gpu_lts_simulate`, original operators and forcing. Its original 500,000-step cap and lack of within-stage checkpoint recovery are retained. |
| `plain4` | Separate full-size modified-equation fourth-order recurrence; experimental. |
| `cheb4` | Separate full-size degree-three fourth-moment Chebyshev local filter; experimental. Degree is not a literal three-to-one substep ratio. |
| `cheb4-large` | Advanced opt-in, doubled starting coarse step. Never enabled by default. A step without an analytic positivity bound additionally requires explicit numerical-screen permission; otherwise it is skipped. |

Integrated exact optimizations:

- Sparse mechanical stiffness, piezoelectric coupling and dielectric operations; implicit electrical Schur action rather than a large dense effective stiffness.
- Grouped dielectric solves for three physical PZTs, using persistent native cuSPARSE descriptors, factors, buffers and pre-capture analysis. Existing reference/native fallback implementations remain available.
- Exact consistent-mass inversion using XY/thickness condensation and shared warp-level triangular-solve RHS; consistent mass is retained, including interface support and hanging-node mass blocks.
- Exact 6-by-6-by-3 extruded PZT quadrature instead of 6-by-6-by-6. It is accepted only through the existing extrusion verification; six-point XY integration is unchanged. Sparse assembly has a tensor-product fallback if its workspace guard fails.
- Mapped/aligned aluminum tensor operations, reusable FP64 buffers, fused recurrence arithmetic and CUDA graphs. At most two graph chunks are queued before synchronization. Progress/checkpoint boundaries synchronize; no full state is transferred to the CPU at each step.
- A single impulse propagation per mesh/time level, followed by unchanged five-cycle Hann-burst reconstruction at all six frequencies. Fourth-order source lifting retains the direct term.

Excluded from the default: GLL or hybrid PZT mass, precision reduction, changed material/bond/loading parameters, mesh coarsening, component reduction, approximate electrical condensation, higher LTS ratios, a new regional integration scheme, and speculative full-system speedups. Earlier GLL/hybrid implementations are retained as research references.

## Physical configuration

The existing resolved ideal-restored experiment configuration is used: 1 m by 1 m by 1 mm aluminum; E=71 GPa, Poisson ratio 0.33, density 2700 kg/m3; Q5 aluminum on 250-by-250-by-1 parent cells; existing 12 mm local patches with 16 target cuts; NCE51 disks, 5 mm radius and 0.5 mm thickness. There are three modeled physical PZTs: voltage-driven actuator, top receiver and bottom receiver. Perfect surface ties and the existing open receiver electrical conditions are unchanged. This preparation does not change the user's eventual hardware design or assume that all aluminum is 6061-T6.

Both PZT meshes retain 64 angular sectors and one thickness layer. Only radial rings change, from 6 to 8. Measured voltage channels are top and bottom; their sum and difference are retained as S0-related and A0-related proxies, not asserted to be pure Lamb modes.

## Stability and temporal isolation

Every mesh has a separately reconstructed bound for its actual PZT and refined/transition aluminum geometry. A local inequality `Ke <= Ue Me` survives congruence and assembly; the assembled upper uses the **maximum**, rather than the sum, of element bounds. The PZT constitutive upper includes the dielectric contribution. These are floating-point enclosures, not formal interval-arithmetic proofs.

If a conservative analytic effective-spectrum bound suffices, no iterative screen is needed. Otherwise a GPU-resident, twice-reorthogonalized weighted Ritz screen uses two independent starts, residual checks and the existing 3.8 spectral margin. LTS2 uses the M inner product; the fourth-order methods use the K seminorm on deformational modes. The Ritz estimates are numerical evidence, **not rigorous global eigenvalue enclosures**. Rigid-mode drift is not certified by a K-seminorm check. A failed or unresolved screen is saved, never propagated, and the scheduler tries the next smaller configured step. Failure of all prepared choices stops that study without acting on the pod.

Start at a common coarse step of **9.4 ns** for both meshes; LTS2 has a fine step of **4.7 ns**. Check nested levels:

| Level | Coarse step (ns) | LTS2 fine step (ns) | Steps |
|---|---:|---:|---:|
| 0 | 9.4 | 4.7 | 37,234 |
| 1 | 4.7 | 2.35 | 74,468 |
| 2 | 2.35 | 1.175 | 148,936 |
| 3 | 1.175 | 0.5875 | 297,872 |
| 4 | 0.5875 | 0.29375 | 595,744 |

The recording is 349.9996 microseconds, even and exactly nested at every level. Plain fourth order is global; the fine-step column does not describe its algorithm. Chebyshev degree-three is a local polynomial filter and likewise has no literal fine-step value. Its large-step variant starts at 18.8 ns with half as many coarse steps.

Two successive comparisons must each be below **0.005%** for raw voltage, envelope and normalized wiggles, across every frequency and every channel. Thus at least three *stable* levels are needed per mesh. Stop at the first such confirmation and select its finest trace; no optimal spatial mesh is selected. If no confirmation occurs by level 4, retain all data and make no spatial convergence claim. A fourth-order candidate must also match the independently time-checked, same-mesh `exact-lts` trace within that target. This is a measured temporal screening policy, not a mathematical bound on absolute transient error.

Spatial metrics use exact shared recording nodes, with no fitted phase shift, gain or time delay: raw/envelope/wiggle relative L2, raw/wiggle/envelope Pearson correlation, voltage RMSE, maximum absolute voltage difference and S0/A0 arrival candidates. Arrival reliability labels are retained. The existing arrival locator's 0.2 microsecond internal grid limits its timing discrimination; arrival metrics are reported but do not substitute for the stricter waveform temporal gate. Both 1% and 0.1% spatial thresholds remain recorded.

## Mathematical checks

Writing A=M^-1 K and P for the mass-compatible fine projector, the LTS2 effective recurrence uses `B=H^2 A-H^4 A P A/16`. Its forced polynomial agrees with the original p=2 coarse-source method. The fine partition may not split a consistent-mass support.

For fourth order, `B=H^2 A-D2 A^2`. Plain fourth order has `D2=H^4 I/12`; the Chebyshev filter uses the independently derived polynomial in `H^2 A P` from the prior fourth-order investigation. Operator ordering is retained. With `ell=M^-1 load`, define `D0=H^2 I-D2 A`, `d=D2 ell/H^2` and `q=D0 ell-Bd`. One homogeneous Green recurrence with `G0=0,G1=q`, convolved with the sampled burst and supplemented by `d*source`, reproduces the discrete forced recurrence. The centered source second difference is an approximation to continuous source curvature, accounted for by the temporal comparisons rather than advertised as exact continuous forcing.

The Chebyshev extension is this project's derived experimental filter; it is not presented as a published coupled electromechanical stability theorem. Mathematical derivations and literature provenance remain in [fourth-order-lts-research.md](fourth-order-lts-research.md), [structured-time-workload-research.md](structured-time-workload-research.md), and [advanced-wave-optimization.md](advanced-wave-optimization.md). In particular, second-order stabilized LTS results do not automatically establish fourth-order accuracy or forced-system stability.

## Lightweight measured validation

Final component fixture: independent 160-by-80-by-1 mm Q2 aluminum, small local patches, one-ring/eight-sector PZTs, **8,091 mechanical DOFs**, 256 steps at 4.7 ns. It is not the production geometry or a shortened full-plate benchmark. All six burst frequencies were reconstructed. This short fixture checks operator/integration wiring; it does not establish long-propagation dispersion, arrival accuracy, or full-system spatial convergence.

| Check | Measured relative difference |
|---|---:|
| Full optimized acceleration vs reference | 1.211e-15 |
| Consistent inverse mass vs reference | 4.940e-16 |
| Local optimized acceleration vs reference | 1.374e-15 |
| Largest reconstructed-voltage difference, all three methods/six frequencies | 1.514e-13 |
| Largest final displacement-state difference | 2.458e-14 |
| Interrupt at step 32 then resume, vs uninterrupted trace | 7.026e-15 |
| New LTS recurrence vs actual original GPU executor, independent earlier check | 8.507e-15 |

The exact optimizations' discrepancies are substantially below the spatial and temporal thresholds in these tests. This is not a full-trajectory error bound. CPU tests independently verify the original forced LTS recurrence, fourth-order operator ordering/source lifting, weighted stability metrics, quadrature equivalence, receipt/checkpoint validation, temporal gates, unsuccessful-step handling and completed-stage reuse.

On the RTX 3060 Ti fixture, measured propagation wall times for reference/new-exact backends were: LTS2 1.154/0.290 s, plain4 1.056/0.285 s, Cheb4 1.569/0.414 s. These include capture/reporting and deliberately frequent test checkpoints; runs were sequential and not a controlled steady-state benchmark. The apparent roughly 3.7–4.0x component gain must not be extrapolated to the aluminum-dominated full plate or H100. No full-system speedup has been measured.

The final regression and preservation receipts, component evidence and prepared memory estimates are stored under `outputs/optimized-pzt-validation`. Earlier failed diagnostic attempts are retained; the final GPU evidence is `outputs/optimized-pzt-final-gpu-check-002/integration.json`.

## Resources and conditional runtime

| Mesh | Mechanical DOFs | PZT nodes per disk | PZT elements per disk | Estimated GPU peak | Host planning allowance |
|---|---:|---:|---:|---:|---:|
| 6/64/1 | 28,540,998 | 7,875 | 640 | 30.24 GiB | 32 GiB |
| 8/64/1 | 28,550,214 | 9,411 | 768 | 30.24 GiB | 32 GiB |

The estimates include retained reference operators, propagation buffers, a three-basis 16-vector weighted stability workspace and reserve. They are planning estimates, not measured peaks or guaranteed upper bounds. The configured budgets are 64 GiB VRAM and 200 GB host RAM, below the requested 80 GB and 251 GB capacities. The hardware preflight checks actual allocation/free memory and the pinned native CUDA ABI. Per-run guards check available memory before building and allocating. Full fit remains unproven without execution; initialization and propagation memory peaks are sampled and saved. These full meshes are not intended for the local 8 GB GPU.

Without a production-kernel timing measurement, a narrow ETA would be unsupported. The plan records these throughput scenarios **for either mesh**, excluding initialization, stability, plots, checkpoint I/O differences and transfer:

| Assumed coarse-step cost | Primary 37,234-step kernel | Minimum three-level temporal work per mesh (7x primary) |
|---|---:|---:|
| 5 ms | 3.10 minutes | 21.72 minutes |
| 25 ms | 15.51 minutes | 1.81 hours |
| 100 ms | 62.06 minutes | 7.24 hours |
| 250 ms | 2.59 hours | 18.10 hours |

These are conditional projections, not claimed H100 speeds. At the 25 ms scenario, two meshes require about 3.62 hours minimum propagation; extra temporal levels or methods add work. Each method has a different cost per step. All six frequencies share each propagation, so there is no sixfold multiplier. The live ETA uses actual throughput once running. Larger steps/fourth order should be judged at accepted waveform accuracy and total recorded runtime, not at equal step count.

## Results, restart and historical reuse

One run folder contains profiles, then mesh folders, then time levels, then six frequency folders. Each stage stores its Green kernel, direct term, waveform arrays, source/config identity, checksums, runtime and stability receipt. Temporal and spatial comparisons store existing waveform/envelope plots and all per-channel metrics. Root CSV/JSON/text collections include temporal/cross-method/spatial metrics, runtime/setup, sampled resource peaks and unsuccessful stages. JSON retains complete solver settings and detailed arrival candidates.

The new executors write atomic uncompressed two-state checkpoints with a previous complete generation. The default interval is 180 seconds. Periodic state copies therefore have an explicit I/O cost and approximately 436 MiB per generation for these meshes. Identical completed checksum-verified stages and temporally verified mesh results are reused, without repropagation. A changed physics/source identity is rejected rather than silently reused. A killed process may be relaunched with the same plan; no pod lifecycle action is involved. The original reference executor can reuse completed stages but cannot resume its internal propagation state.

`--reuse` accepts prior study folders. Strict legacy compatibility requires matching physical settings, mesh, partition, integrator/physics hashes, exact H and recording nodes, finite FP64 arrays and a valid trace checksum. The old impulse convention is converted by an explicitly tested one-node kernel shift, not by fitting or interpolation. Unavailable final legacy-kernel information multiplies the zero initial burst sample and does not enter reconstruction. A previous 6-ring 9.8 ns trace is not a valid 9.4 ns temporal reference; it is preserved as historical evidence. Compatible new stages require the complete source/config identity. No old results are deleted or silently relabeled.

The original audit branch and every pre-existing tracked file are checked separately by Git diff and SHA-256. Detailed execution, transfer and automatic-PC-download commands are in [the RunPod README](../tools/runpod/optimized_pzt/README.md). Preparation never launches a pod or simulation. Downloading requires the PC watcher to remain running; it does not stop the pod.
