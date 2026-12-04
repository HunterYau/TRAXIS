# Frozen fine-mesh PZT mode qualification

Status: **passed** at the preferred 0.1% additional-error gate. This is the original frozen 6-mm centered intact/recessed component, not a plate. No full-plate, shortened full-plate, or RunPod operation occurred. Existing source, references, acceptance thresholds and production defaults remain unchanged.

## Selected PZT-only configuration

Degree 6 refers to the analytic contact-response patterns used to construct the reduction basis. The physical PZT elements remain the original Q2 spectral mesh. The correction retains 32 fixed-interface internal vibration directions instead of 8, keeping original response shifts 0/100/250 kHz, tolerance 1e-9 and every static physical contact port. The complete reduced interior basis contains 942 coordinates, versus 932 initially; it is not a 32-coordinate simulation. No aluminum/thickness reduction, fourth-order/Chebyshev method, causal-condensation adapter, or additional approximate method is combined.

The original degree-6/eight-mode setting failed qualification: its retained-series 200-kHz S0 defect error was 0.110826%, with a 0.704408% upper estimate. The upper estimate was too wide to prove an actual >0.1% full-waveform error. Independent local body tests nevertheless show essentially exact harmonic voltage/contact response. Saved-series diagnosis attributes approximately 0.109974 percentage points of the resolved error to the 3–6 MHz natural ringdown band, versus negligible discrepancy below 1 MHz. The enriched basis restores those dynamics; no high-frequency filter, fitted phase, time shift, gain, damping or artificial correction is used.

## 350-microsecond receiver-voltage qualification

Five-cycle original theoretical S0/A0 boundary motions at all six frequencies are followed through ringdown to 350 microseconds. Raw complex voltage errors use the original physical source amplitude. Both intact and recessed voltages and their difference are tested. The largest full-record upper estimate is 0.063885%.

| kHz | S0 total, worst geometry | S0 defect difference | A0 total, worst geometry | A0 defect difference |
|---:|---:|---:|---:|---:|
| 50 | 0.000037% | 0.000936% | 0.000050% | 0.001743% |
| 100 | 0.000465% | 0.010859% | 0.000287% | 0.004743% |
| 150 | 0.001808% | 0.035954% | 0.000869% | 0.004715% |
| 200 | 0.004824% | 0.063885% | 0.001454% | 0.002566% |
| 250 | 0.010067% | 0.010444% | 0.000401% | 0.000378% |
| 300 | 0.013433% | 0.007346% | 0.001445% | 0.001252% |

These are numerical upper estimates including unknown high-mode contributions, not just the resolved low-mode errors. Verification computes overlapping spectral windows beyond 2,048 coupled modes and uses numerical LDL inertia counts to check that no eigenvalues were skipped. Only the accurately resolved prefix is used explicitly; the adjusted-model retained counts are 1754 intact and 2156 recessed. Computed modes that are insufficiently accurate for this tighter verification are preserved on disk and included in the remainder bound instead. This does not remove any physical modes from either reference or reduced model. Positive static inverse moments bound every omitted forced/natural response. The numerical certificate is conditional on checked FP64 eigenpairs, inertia and static solves, not interval arithmetic. It is not a statement of agreement with real experiments.

The original archived 512-mode reference had insufficiently tight tails for this gate. The new verification uses exactly the same frozen physical matrices and discretization, with a tighter spectral analysis. All 24 carrier checks agree with the independently archived harmonic FEM; the maximum carrier discrepancy is 8.33e-08%. Original reference files were not replaced. Exact observable symmetry is used only where its eligibility checks pass. GPU timings use the complete active component space, not that reduced voltage-observable verification sector.

## Interface and electrical checks

Original saved frozen-FEM interface displacements drive independent local fine-PZT solves. Across both geometries, S0/A0 and all six frequencies, worst interface reaction error is 3.76818e-07%, and local voltage error is 9.14426e-10%. Local reconstruction agrees with the archived body displacement within 6.3927e-12%. Physical force reactions, generalized reduced reactions, consistent mass/stiffness congruence and transpose force transfer are checked separately; the largest work/matrix residual is 1.38e-14 relative. No contact degrees of freedom are removed. Electrode charge is independently reconstructed from the full dielectric/coupling residual; its maximum algebraic mismatch is 6.17e-13 relative.

The clamped-PZT drive diagnostic is preserved separately and is not used as a substitute for the compliant-component charge result below.

## Driven charge

The entire original compliant aluminum/PZT component is driven by a unit five-cycle electrode voltage. Lower electrode is grounded. Its mechanical operator is Ksc, without the open-receiver g*g.T/C feedback. Both the mechanical charge g.T*u and the complete top charge C*V-g.T*u are tested, so direct capacitance cannot hide mechanical error. All six bursts and complete 350-us ringdown are retained. The largest charge upper estimate is 0.092778%.

The first 512-mode verification had sufficiently tight bounds for total charge, but not for the small 100/150/200-kHz defect differences. Those three carrier cases alone receive the separate 1,536-mode-target verification; the original passing 50/250/300-kHz coefficients remain in use. This tightens verification of the same matrices rather than enlarging the physical PZT basis or changing the source. Reference and candidate use matching verification targets at each frequency. Both the original charge comparisons and the tightened archives are preserved.

| Charge observable | Total, worst intact/recessed | Defect-induced difference |
|---|---:|---:|
| mechanical_charge | 0.001431% | 0.092778% |
| full_electrode_charge | 0.000684% | 0.092778% |

Absolute archived charges and capacitance refer to the original quarter-symmetry numerical sector. Multiply each by four for the complete symmetric component; voltages and every percentage error are unchanged. This known symmetry factor is not a fitted normalization. Electrode loading, capacitance, units and sign are retained explicitly. Native GPU prescribed-voltage actions are independently checked against the same short-circuit CPU equations and changed-input graph replay.

## Stability and measured performance

Positive consistent mass and stiffness are preserved by the full-rank Galerkin projection. A positive-quadrature geometry/energy inequality bounds the COMPLETE unreduced electromechanical spectrum using cD, full Q2 consistent reference mass, sampled Jacobian extrema and an engineering-strain norm inequality. Assembly through the unchanged interpolation maps preserves that bound. Thus it also bounds the reduced spectrum; no low-mode Ritz estimate is called an upper bound. The same unchanged uniform LF2 step, below the sufficient H²*lambda<4 cutoff, is used for the exact and reduced GPU benchmarks. This bound is conservative, not the largest admissible step or a proposed production setting.

| Geometry | Exact / reduced stepping | Same-step speedup | Cached CPU setup exact / reduced | Reduced allocated GPU buffers |
|---|---:|---:|---:|---:|
| intact | 2.623 / 1.743 ms | 1.505x | 4.342 / 6.276 s | 177.2 MiB |
| recessed | 3.376 / 2.500 ms | 1.351x | 3.915 / 5.657 s | 169.9 MiB |

These are measured local RTX 3060 Ti native CUDA-graph changing-state stepping costs, including all mechanical/electrical/mass work in each step. Forcing callbacks, observations and transfers are excluded. Each measurement has five repeats of 256 changing-state steps. No larger-time-step speedup is assumed. They are not full-plate speedups or complete 350-us marched-run times. The component waveform qualification uses closed-form continuous dynamics plus explicit tails, independently of finite time-step error. Actual production temporal convergence and arbitrary layouts remain separate tasks.

Changed-input graph replay, CPU/GPU step increments and physical electrode readout checks all pass. The source-free discrete energy is conserved within FP64 roundoff over these short GPU probes. The sufficient geometry bound is deliberately conservative: its benchmark steps are 0.016730 ns intact and 0.016730 ns recessed. These are not recommended production steps and do not establish 350-us marched stability at a production LTS setting. The waveform qualification itself has no marching discretization error. The unchanged positive-mass/stiffness Galerkin system has no continuous exponential growth.

Cold degree-6/32-mode body basis generation took 12.685 s, versus 12.186 s for eight modes; additional interior size is 10 coordinates. Cached operator, device setup/capture, shared first-use warmup, host peak RSS and allocated device memory are saved separately in the JSON. Pool allocation excludes driver/display/context overhead. Verification preprocessing/eigenanalysis is separately recorded and is not charged as mandatory simulation initialization. Sparse CPU factors are released between jobs, verification vectors are FP64 disk-backed, and spectra/individual frequency coefficients are checkpointed.

## Scope and preservation

This qualifies only the frozen centered component and its tested loading/observables, not a full plate, off-center defect, arbitrary PZT layout, production LTS partition or RunPod configuration. No compatibility/combination study is performed. The other three independent methods remain aside. Existing exact implementations and the original eight-mode implementation remain available, and no production default is switched.

All 1270 pre-existing tracked/untracked source/evidence files match their before-study SHA-256 hashes; Git diff of existing tracked files is empty. All 64 frozen reference archives checked retain their original hashes. Complete per-frequency voltage and charge CSVs, reaction/electrical checks, GPU repeats, initialization costs, memory and preservation evidence are in [the evidence directory](evidence/fine-pzt-mode-qualification/summary.json). Full checkpoints and failed initial attempts remain under `outputs/fine-pzt-degree6-qualification/run-001`.
