# Defect optimization verification audit

All results are component results, measured locally on the RTX 3060 Ti using FP64/complex128. No full plate, shortened full plate, or RunPod operation was performed. Existing solver files, production defaults, LTS algorithms, branches and frozen results were preserved. Work starts at `d617c4d` on `research/defect-optimization-verification`.

## Decision

Keep the exact consistent-mass, sparse electromechanical formulation with separated electrical solves, exact region/leaf mass inverses, persistent native GPU factors, Cartesian batching and CUDA graphs as the conservative reference. The strongest accelerated **component candidate** is the new sparse, full-static-contact PZT reduction combined with the existing HP7 host thickness subspace. It is not enabled in production and is not certified for a full fine-XY transient or full plate.

The combined candidate's worst harmonic defect-voltage difference from the frozen reference is **7.6927275e-05%**. Its 350-us component waveform proxy upper estimate is **0.073945%**. Direct complete GPU action speedup is **1.358x intact / 1.409x recessed** against the restored, already batched exact reference. These are measured combined results, not multiplied individual speedups.

The wider HP9 restriction passes harmonics (0.002361%) but reaches **0.248808%** transient defect-voltage error. It fails the preferred 0.1% target, though below 1%; do not select it just for its slightly faster intact action.

## Reference and validation scope

The unchanged registry is `configs/research/component-optimization-reference.json`, reference `03d712d`, frozen by `f1cb82a`. The component is a 6 x 6 x 3.175 mm aluminum coupon, 0.8-mm-radius, 0.2-mm-thick NCE51 PZT, full consistent host and PZT inertia, original Gauss-6 quadrature, ideal shared contact trace and equipotential electrodes. The backside recess is 0.8 mm in radius and 0.49375 mm deep. S0 and A0 are checked at 50, 100, 150, 200, 250 and 300 kHz. This is not the user's 7-mm STEMINC fixture; its reduction basis must not be reused for another body or electrical loading.

The fine harmonic comparisons reuse saved intact/recessed waveforms and voltages; the baseline was not rerun. Eligible diagonal symmetry is applied only to the observable voltage sector and verified by K/M/voltage commutators. Field comparisons use the corresponding symmetrized reference. This is not a general asymmetric-field reduction.

The transient proxy preserves the frozen fine thickness grids, all component eigenmodes and consistent mass, but uses a coarser in-plane mesh to permit independent all-mode verification locally. It includes the acceleration lift for prescribed motion, Hann excitation and the complete 350-us record. It complements, rather than replaces, fine-XY harmonic evidence. No fine-XY transient certificate or global production stability certificate is claimed.

Direct comparison of the HP7 candidate to the already archived finer angular-5 control gives maximum defect-voltage difference **0.367937%**, preserving the established component 1% voltage requirement. That comparison and the optimization error have different denominators; they are not added as independent random errors.

## Complete frequency results for the combined candidate

Percent error; lower is better. Harmonics compare complex defect-induced voltage, retaining amplitude and phase. Proxy columns report the conservative numerical-series upper estimate, not a mesh or physical-model error bound.

| kHz | Harmonic S0 % | Harmonic A0 % | Proxy S0 % | Proxy A0 % |
|---:|---:|---:|---:|---:|
| 50 | 6.933072e-06 | 7.5635314e-06 | 0.00092696321 | 0.0026124572 |
| 100 | 6.4567754e-06 | 8.1153888e-06 | 0.010226584 | 0.0097392347 |
| 150 | 5.7140856e-06 | 8.6459395e-06 | 0.03859829 | 0.0048005333 |
| 200 | 4.7766163e-06 | 9.383703e-06 | 0.073945123 | 0.007566899 |
| 250 | 3.7558978e-06 | 1.1182768e-05 | 0.011665502 | 0.00063169527 |
| 300 | 4.0126364e-06 | 7.6927275e-05 | 0.0066143994 | 0.0026228764 |

All individual intact/recessed results, absolute voltage differences, phase differences, controls and alternative candidates are in [voltage-errors.csv](evidence/defect-optimization-audit/voltage-errors.csv). No amplitude fitting or phase correction was applied.

## PZT reduction and coupled mass

The earlier bounded dense CMS builder remains unchanged; it deliberately rejects the frozen fine body. The new `SparseMassLiftBasis` uses sparse lifted mechanical/electrical solves, exact tensor mass whitening, every physical contact DOF, fixed-interface modes and equation-derived response vectors. Its change of variables uses the inertia-orthogonal lift `T0=[I; -Mii^-1 Mib]`. Thus the physical contact inertia becomes the exact Schur complement `W=Mbb-Mbi Mii^-1 Mib`; retained internal modes have identity mass and zero interface cross mass. The original consistent mass is projected by congruence, not replaced with diagonal quadrature. The full contact force and electrical equations remain observable.

A small response-only basis was rejected: frozen coupled voltage errors were around 0.16-0.17%, and a seemingly excellent local voltage fit concealed contact force errors of hundreds of percent. Adding the full static response to **every** contact unit displacement corrected this: the worst saved-contact force discrepancy is 0.00055946%. The resulting 813-contact + 894-interior coordinates reduce 8,943 active local mechanical DOFs to 1,707. The local dense reduced stiffness occupies 23.31 MB; the original 280-GiB-style dense body condensation is not recreated.

Independent fresh K/M/charge projection checks agree at approximately 2.14e-15 / 1.31e-14 / zero relative error. The all-port mixed mechanical/electrical dynamic map discrepancy is at most 8.39e-8 relative (0.00000839% after diagonal scaling); prescribed-voltage charge response agrees to 2.78e-14 relative. The initial acceleration-charge moment agrees exactly in the fine-body test.

The first eight fixed-interface resonance shifts are at most 0.00003265%. These frequencies are about 2.05-3.20 MHz. Modes 9-12, which were not explicitly retained, include a **2.42963%** shift near 3.72 MHz. This is a real reduction error and is disclosed despite being outside the 50-300 kHz carrier range. Broadband startup can excite high modes; the independent 350-us proxy, not carrier-frequency reasoning alone, supports the present limited acceptance. Reduced K/M remain symmetric positive definite, preserving conservative component energy and reciprocity. No stable step increase is inferred from modal truncation.

CMS alone has worst fine harmonic defect error 1.2900358e-08% and proxy error 0.069768%. HP7 is a polynomial restriction only in the eligible homogeneous host bulk; all frozen contact, defect, surface and graded near-interface degrees remain. It does not replace the host with a plate theory. Wider/higher-order bulk alternatives are retained independently.

The historical exact defect adapter measured 29.33x intact / 18.66x recessed complete-action speedups over its original general sparse reference, while retaining frozen defect voltage to 0.0000000557%. That result is preserved in [the exact optimization audit](defect-solver-optimization.md). Its baseline and constraints differ from the matched free-coordinate benchmark here. It must not be multiplied by this audit's gains or described as a new full-simulation measurement.

## Cumulative GPU performance and preprocessing

Each action includes mechanical stiffness, implicit electric feedback, open-electrode response and consistent mass inverse on the complete component. Fixed-input replay tests compare the same mathematical operation; they are not time-marching benchmarks. CPU/GPU and changed-input graph replay errors remain at FP64 roundoff. Graph capture, ordinary CuPy and native fallbacks passed small tests.

| Geometry | Complete action | Replay ms | Speedup vs batched exact | Cold setup s | Device-owned MiB |
|---|---|---:|---:|---:|---:|
| intact | exact-sequential-free-reference | 5.1155 | 0.509 | 7.98 | 168.3 |
| intact | exact-grouped-free-reference | 2.6013 | 1.000 | 7.82 | 178.8 |
| intact | hp7-exact-grouped | 2.6984 | 0.964 | 7.22 | 165.4 |
| intact | cms-static-grouped | 1.9728 | 1.319 | 20.60 | 170.8 |
| intact | cms-static-hp7-grouped | 1.9159 | 1.358 | 19.88 | 157.0 |
| intact | cms-static-wide9-grouped | 1.8327 | 1.419 | 19.85 | 170.4 |
| recessed | exact-sequential-free-reference | 6.9506 | 0.481 | 7.54 | 157.2 |
| recessed | exact-grouped-free-reference | 3.3416 | 1.000 | 7.42 | 172.2 |
| recessed | hp7-exact-grouped | 3.1990 | 1.045 | 6.75 | 158.8 |
| recessed | cms-static-grouped | 2.8512 | 1.172 | 20.06 | 164.0 |
| recessed | cms-static-hp7-grouped | 2.3722 | 1.409 | 19.26 | 150.2 |
| recessed | cms-static-wide9-grouped | 2.3771 | 1.406 | 19.28 | 163.6 |

The cold costs include common model/library startup, CPU preprocessing, GPU initialization, graph capture and the measured 11.21-s basis construction cost, even when a cache is used. They are estimates assembled from separately measured setup stages; action timings are direct measurements. One identical PZT basis can be reused across intact/recessed cases, but per-case cold totals conservatively charge it again. No unmeasured setup amortization is hidden.

For 100,000 fixed actions, measured-stage totals are about 267.95 -> 211.48 s intact and 341.58 -> 256.48 s recessed: approximately **1.27x / 1.33x including cold setup**. Break-even is about 17,601 / 12,212 actions. At only 1,000 actions the reduction is slower overall. These counts are examples of amortization, not full-plate ETAs. Measured GPU component storage is under 200 MiB per candidate; host peaks reach about 2 GiB during these GPU audits and about 4.1 GiB during the largest fine harmonic factorization. These figures do not size a full plate or a RunPod workload.

HP7 alone is slower intact and only slightly faster recessed; the selected combination is justified by direct combined timing, not by multiplying its supposed gain with CMS. Older component gains (leaf elimination 1.35x/1.24x and earlier bulk restriction 1.49x/1.32x against da2a85c, small dense CMS 1.50-1.59x) use other scopes/baselines and must not be multiplied into these numbers.

## Functionality restored and retained

The audit found no deleted historical solver file. It did find that a newer free-coordinate adapter serialized the three Cartesian mass solves, bypassing compatible batching present in older implementations. The separate `grouped_component_mass_research` adapter restores exact direct-sum batching even with different Cartesian supports. It reduces this adapter's action from 5.12 -> 2.60 ms intact and 6.95 -> 3.34 ms recessed. This is not a new gain over the already batched older rectangular/full solver.

A protected-leaf object's auxiliary reference factor could be stale after adding contact mass. The selected leaf solve itself was correct. The new grouped adapter rebuilds that intermediate factor, restoring a valid reference/fallback without editing the old implementation. Tests compare both paths.

The prototype reduction-cache fingerprint omitted density and some electrode/quadrature inputs. The new version includes geometry, constraints, material tensors, density, capacitance, quadrature and electrode data, dependencies and archive checksum. The old basis was adopted into v2 only after independent fresh K/M/g checks; its NPZ bytes remain identical. Old implementations, basis archives, solvers, graph fallbacks, broadband reconstruction and time integrators remain available. New component transformations retain linear time invariance; this is a mathematical compatibility statement, not a new full-plate broadband test.

The audit does **not** claim that the original production full-plate defect runner already supports every new coupled voltage operator, modal mass projector or reduced LTS partition. Existing defect component physics and the production full-plate runner remain distinct. No unresolved integration is silently described as working production code.

## Driven-charge uncertainty

The previous large conservative error floor came from subtracting large, nearly equal modal Gram terms. It was not evidence of a 2-4% physical charge error. The separate stable norm groups exactly common frequency terms algebraically and integrates the remaining finite series using positive composite Gauss weights. It bounds the verification-series tail and quadrature remainder and reports floating-point estimates. No modes are removed from the physical component and no waveform is scaled.

Across all six frequencies, the old component driven defect-charge comparison has worst upper estimate **0.05106790% at 200 kHz**, below 0.1%. Mechanical-only and full electrode charge give the same defect difference after their common capacitor term cancels. This resolves the earlier small-component measurement uncertainty. The bounds cover the given FP64 modal series, **not** eigensystem error or a formal interval-arithmetic certificate. Independent analytic Gram and 60-digit trigonometric tests check the evaluator; the independent order-12 result at 200 kHz agrees with order-16 to better than 1e-10 percentage points. Fine-body mixed-port charge is checked independently as described above; full fine-XY driven transients remain unverified.

## Other requested methods

**Response-dependent shared interface reduction:** an equation-derived intact boundary-to-port transfer space is projected on both host and PZT sides, preserving work. Tests include held-out 75/175/275 kHz and the recessed geometry. Rank 32 of 47 contact coordinates gives worst total voltage 0.03918%, defect difference 0.003135%, and omitted reaction/source 0.09791%. Ranks 8/16/24 fail one or more preferred gates. Only 15 of roughly 1,250 total component DOFs disappear; a mixed-Cartesian optimized GPU mass adapter and fine qualification are absent. It remains experimental, with no demonstrated substantial cumulative speed gain. Rank 40 is not uniformly better in voltage, so rank alone is not an acceptance criterion.

**Dynamic stiffness condensation:** the full 813-port frequency-dependent sparse Schur complement is verified against independent lifted solves and the reduced mixed mechanical/electrical map. It gives about 11.6-12.6x local force/voltage evaluation speedup after setup for four RHS, at 3.65-3.75 s setup per frequency; break-even is about 117-124 RHS groups. This does not include a host solve and cannot be substituted into a transient integrator as a constant stiffness. A passive causal realization/convolution is not implemented; this remains a frequency-domain tool.

**Circular Fourier decomposition:** regular polar vector traces (correct axis powers, linked radial/tangential branches) were tested, retaining 70 trace coordinates. The discrete cross-harmonic energy-scaled stiffness is about 1.20-1.36%, and reconstructed physical contact forces differ by 4.86-6.20%. Therefore independent uncoupled angular blocks are not justified for the present discrete formulation. The material's in-plane TI coefficient defect is about 0.0192%; geometry/interpolation also matter. This is a partial trace screen, not an implemented circular-defect solver. An earlier nonregular development basis is preserved but excluded from final conclusions.

**GPU temporal blocking:** two dependent actions in one graph give variable per-action ratios, about 0.846 intact and 0.986 recessed, with the same operator evaluations. This is launch/pipeline reuse, not fewer time steps or spatial tiling. A tiny consistent-mass test finds inverse support at every one of 374 nodes; restricting it to the 70-node direct support causes 9.33% diagnostic charge error. Exact electrical feedback is also nonlocal. A naive 80,433-DOF two-state dense propagator would require about 193 GiB (estimate, not allocated). No truncated halo or dense propagator was enabled. True temporal tiling is unimplemented and unlikely to offer a simple safe win here.

**Higher-order bulk expansions:** the narrow HP7 subspace is the successful current option. Wider HP9 fails the preferred transient target despite passing harmonics. Aggressive low thickness orders and Q1 PZT thickness had already failed; the latter produced errors around 36%. None are silently enabled. Global layerwise/SAFE, modal-pencil, HDG, hierarchical direct, randomized local and k-space replacements require a different coupling/accuracy study and remain unimplemented. Existing fourth-order/Chebyshev and multi-region LTS prototypes remain selectable research references; this audit changes no step, cutoff, projector or integration algorithm. Earlier matched-accuracy multi-region tests were slower, so they were not repeated without a new mathematical reason.

## Complete method classification

“Verified” below means component verification within the stated scope, never full-system acceptance. Historical verified methods retain their documented limitations and are covered by the selected component regression checks. “Unsuccessful” means the tested form failed an accuracy or cost gate; its implementation remains preserved.

| Method | Classification | Scope / limitation |
|---|---|---|
| mapped-aluminum | verified | Original rectangular/local-refinement operators; frozen curved defect uses its separate exact extrusion forms |
| exact-extruded-assembly | verified | Frozen curved Q2 host/PZT, same quadrature and geometry |
| sparse-pzt-actions | verified | Full 3D mechanics and implicit electrical feedback; unchanged CSR kernels |
| exact-thickness-quadrature | verified | Eligible affine extrusions; original Gauss-6 reference retained |
| consistent-region-mass | verified | Full consistent host/body and contact inertia |
| leaf-mass-elimination | verified | Exact endpoint elimination, no dropped states |
| parallel-interface-mass | verified | Original eligible host mass assumptions; consistent-host equivalent uses exact region Schur |
| electrical-fast-diagonalization | verified | All interior electric modes retained; full LU fallback for ineligible permittivity |
| identical-body-electrical-grouping | verified | Original multi-PZT implementations; frozen fixture has one physical PZT |
| persistent-native-spsm | verified | Local CUDA 12 ABI, analysis before capture, ordinary CuPy fallback retained |
| memory-reuse-arithmetic-fusion-graphs | verified | Existing unchanged implementations and new fixed-input component graph tests |
| free-cartesian-direct-sum | verified | Restores exact batching despite different free Cartesian supports |
| broadband-reconstruction | verified | Prior linear discrete reconstruction; new constant Galerkin operators preserve LTI structure, no new plate propagation |
| gll-diagonal-pzt-mass | unsuccessful | Changes reference inertia; startup discrepancy above 1% |
| selective-hybrid-mass | experimental | Some limited component gates passed; not equivalent to frozen consistent mass; disabled |
| ragged-mass-scheduling | unsuccessful | Exact memory optimization was slower on tested GPU |
| aligned-six-stress-host | verified | Small gain on original aligned geometry; not interchangeable with curved defect host |
| node-centered-stiffness-jumps | unsuccessful | Equivalent algebra but slower tested GPU execution |
| exact-lazy-support-planner | unsuccessful | Implemented exact planner; support expands too quickly for useful gain |
| approximate-travel-front-masks | unimplemented | No certified treatment of nonlocal mass/electrical tails |
| bulk-hp7 | verified | Frozen fine harmonic reference and separate long component/proxy transients; production not enabled |
| bulk-wide-hp9 | experimental | Fine harmonic accuracy passes, but 350-us fine-z proxy reaches 0.249% defect-voltage error and misses preferred 0.1%; disabled |
| aggressive-low-thickness-orders | unsuccessful | Earlier p3/p5 or near-contact restrictions failed voltage/transient gates |
| q1-pzt-thickness | unsuccessful | About 36% errors in previous component tests |
| static-only-cms | unsuccessful | Omitted dynamic/force content; voltage alone hid errors |
| dense-coupled-cms-d617 | partially implemented | Coarse components verified; dense builder deliberately rejects frozen fine PZT |
| response-only-small-interior-basis | unsuccessful | Fine local voltage looked excellent but physical contact forces failed badly |
| sparse-full-static-mass-lift-cms | verified | Frozen fine all-port harmonic and coupled voltage verification; fine-z/coarse-XY transient proxy; full fine-XY transient not certified |
| generic-cartesian-modal-mass-core | unsuccessful | Correct retained fallback; first GPU version slower than existing optimized path |
| response-dependent-shared-port | experimental | Equation-derived oversampled transfer space; rank32 small test passes, fine/GPU benefit not established |
| circular-fourier-trace-screen | partially implemented | Regular vector harmonics and true discrete port tested; compact radial basis loses contact forces |
| full-cylindrical-defect-fourier-solver | unimplemented | Requires axis regularity, radial/z convergence and energy-consistent noncircular exterior coupling |
| observable-diagonal-symmetry | verified | Eligible centered scalar voltage only; not a general field or asymmetric-layout reduction |
| exact-dynamic-pzt-port | verified | Frozen fine frequency-domain mixed mechanical/electrical port; not transient replacement |
| causal-transient-dynamic-condensation | unimplemented | Needs a verified passive realization or convolution |
| stable-modal-charge-norm | verified | Given FP64 modal series; independent positive quadrature resolves old cancellation floor |
| fourth-order-chebyshev-integration | experimental | Separate implementations retained; no frozen-defect temporal certificate or default change |
| larger-step-higher-lts-ratio | experimental | Actual operator/mass/projector certificate needed; old step gains cannot transfer automatically |
| multi-region-lts | unsuccessful | Tested coupled component cost at matched accuracy was worse |
| thickness-imex-prototype | unsuccessful | Tested conservative prototype had unacceptable phase errors; exact published method not reproduced |
| global-anisotropic-hp | partially implemented | SAFE dispersion diagnostics and local bulk restrictions exist; general nonconforming hp solver not implemented |
| dependent-action-macro-graphs | verified | Fixed dependent operator pipeline, same mathematical work; not spatial temporal tiling |
| gpu-spatial-temporal-blocking | unimplemented | Exact mass/electrical feedback is nonlocal; no frozen tiles or artificial truncation added |
| randomized-local-reduction | unimplemented | Literature reviewed; proper transfer estimator and fine electromechanical qualification absent |
| adaptive-frequency-evaluation | unimplemented | Finite-plate poles and inverse-transform errors require certification |
| hierarchical-direct-solvers | unimplemented | Potential frequency-domain architecture; no measured advantage over present structured mass path |
| hdg-local-dg-ader | unimplemented | Would be a new spatial/flux formulation and accuracy study |
| modal-pencil-hybrid-fem-sbfem | unimplemented | Credible literature; near-field/port/scattering coupling not implemented |
| fourier-kspace-bulk-propagation | unimplemented | Finite boundaries, defects and full PZT feedback not qualified |

## Validation, evidence and reproduction

61 selected unit/component regression tests passed, including the new ten tests, prior coupled CMS, mass, electrical, workload, modal, exact spectral, partial assembly and fourth-order oscillator checks. GPU fallback checks separately exercise ordinary/native paths and changed-input graph capture. The preservation check hashes all 1,172 pre-existing tracked files and all 56 frozen archives; no mismatch is permitted. The original branch heads are checked separately. These are not full-plate tests.

Machine-readable results and source-file SHA-256 hashes: [measurements.json](evidence/defect-optimization-audit/measurements.json). The complete method registry and opt-in component selection are in `configs/research/defect-optimization-audit.json`. Raw numerical archives and checkpoints remain under `outputs/defect-optimization-audit/`; no prior results were removed. Hashes authenticate local artifacts but do not make ignored output arrays part of Git.

Rebuild this report without any model solve:

```powershell
python -m examples.defect_optimization_audit_report
```

The separate drivers `defect_fine_reduction_audit`, `defect_fine_local_port_check`, `defect_fine_gpu_audit`, `defect_frozen_z_transient_audit`, `defect_charge_norm_audit`, `defect_dynamic_port_audit` and `defect_response_port_audit` expose explicit component-only phases and output checkpoints. They are not production simulation launchers. Long norm phases reuse saved coefficients; completed frequencies are not recomputed.

The practical recommendation is the exact batched reference for conservative use, with full-static sparse CMS + narrow HP7 as the next accelerated component candidate. Before any production adoption it still needs the permitted future fine-XY transient and coupled LTS/stability qualification. Further large gains are possible only conditionally; this audit does not establish another low-risk order-of-magnitude speedup or an H100 runtime estimate.

## Mathematical sources

- Craig–Bampton fixed-interface/constraint modes: [original paper](https://doi.org/10.2514/3.4741), [Sandia formulation](https://www.sandia.gov/app/uploads/sites/315/2025/07/SD_Theory_5_20.pdf#page=54). The new basis uses exact coupled-mass lifting and additional response vectors; it is not claimed to be classical CMS unchanged.
- Load-dependent Ritz vectors: [Wilson et al.](https://doi.org/10.1002/eqe.4290100606). Supports equation-driven response spaces, not arbitrary tuning to saved voltages.
- Port spaces: [optimal port reduction](https://doi.org/10.1137/15M1009603), [localized randomized construction](https://arxiv.org/abs/1706.09179). The small transfer-space experiment does not claim their general estimator/certification.
- Quadrature remainder: [NIST DLMF](https://dlmf.nist.gov/3.5). The implementation adds finite-series tail and FP estimates; DLMF alone does not certify computed eigensystems.
- GPU capture/triangular solves: [NVIDIA cuSPARSE SpSM](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespsm), [SeisSol GPU stepping](https://seissol.readthedocs.io/en/latest/gpu-time-stepping.html). Graph support does not imply spatial locality of this consistent-mass operator.
- Circular Lamb scattering: [partial-depth circular hole analysis](https://www.sciencedirect.com/science/article/pii/S0165212502000513). It supports cylindrical-mode investigation, not dropping discrete cross-harmonic blocks.
- Alternatives reviewed, not implemented: [finite-plate modal pencil](https://doi.org/10.1016/j.ultras.2020.106078), [HDG elastodynamics](https://www.mit.edu/~cuongng/publication/pub59/), [hierarchical elastodynamic solves](https://arxiv.org/abs/1706.09384).
