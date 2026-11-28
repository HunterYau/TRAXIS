# Fourth-order integration, Chebyshev local filters, and accuracy-matched cost

Branch: `research/spectral-solver-optimization`. Starting commit: `c93091e`.

## Findings and decision

Fourth order can be combined with local integration, but adding more local stages is usually expensive here. The best new candidate is a **separate fourth-moment Chebyshev local filter of degree three**, derived and tested in this investigation. It requires two full and one local action per step, rather than two full and two local actions for the cheapest nontrivial published modified-equation LTS4 variant.

In the 531-DOF bonded component, the new filter at 94 ns gave a worst raw voltage error of **0.02664%** for the fixed port-shaped load and **0.02908%** across the twelve prescribed S0/A0 frequency cases. All six frequencies and all component modes were retained for 350 microseconds. Its estimated work at a 0.1% target was **39.60 GPU ms per simulated microsecond**, versus **44.63** for plain fourth order: about **11.3% less work**, or 1.127× speedup. These costs combine measured fixed-input GPU step timings with accuracy measurements from a different, smaller component. They are **not measured complete-simulation runtimes**.

At tighter targets, plain fourth order wins. At 0.01%, its best tested work was 44.63 versus 56.57 ms/us; at 0.001%, 89.25 versus 99.00. Increasing published LTS4 ratios to four/eight added expensive PZT actions without a useful acceptance advantage under the preserved spectral margin. A general symmetric composition can make stabilized Chebyshev LTS fourth order, including a multilevel variant, but its stage count and negative internal steps make it unattractive compared with the direct filters tested here.

**No production timestep change follows from 94 ns.** The component's ordinary CFL is about 33.94 ns. Production fine elements have much smaller limits. Regional scalar illustrations suggest only a conditional 10% gain over plain fourth order from the degree-three filter, and even that disappears under a strict all-mode monotone-dispersion restriction. The coupled production operator still needs a separate certificate and accuracy investigation before adoption.

All old implementations, physical parameters, FP64 precision, production settings, and existing LTS were preserved. The new code is bounded, opt-in component research. No full plate, shortened production simulation, RunPod operation, dependency installation, training dataset, or preliminary full-system simulation was used.

## What was reviewed and what was new

The [previous fourth-order investigation](structured-time-workload-research.md), [earlier LTS/component reduction](component-reduction-and-lts-research.md), and [advanced wave research](advanced-wave-optimization.md) were reviewed first. Their exact sparse PZT actions, consistent-mass inverses, mapped/aligned aluminum, persistent workspaces, graph replay, geometry compression, source-corrected global fourth order, and optional GLL/hybrid implementations remain intact.

The main primary references were:

1. [Diaz and Grote, 2009, Algorithm 4.1 and energy analysis](https://doi.org/10.1137/070709414); the [author paper's accessible full text](https://www.academia.edu/59329527/Energy_Conserving_Explicit_Local_Time_Stepping_for_Second_Order_Wave_Equations) was inspected. It supplies the homogeneous modified-equation LTS4 reference, which is not generally symmetric in ordinary Euclidean coordinates.
2. [Grote, Michel and Sauter, stabilized LF-LTS](https://arxiv.org/abs/2005.13350), [published DOI](https://doi.org/10.1090/mcom/3650): second-order stabilization is valuable, but is not a fourth-order or arbitrary-source theorem.
3. [Grote et al., inhomogeneous LTS, 2026](https://doi.org/10.1093/imanum/drag052): intermediate source evaluations and transition treatment matter. The current split-LFC forcing was retained as the comparison baseline, not silently replaced.
4. [Yoshida, 1990](https://tlakoba.w3.uvm.edu/math6737/for_final_topics/SSM_1990_Yoshida.pdf): symmetric composition raises order using positive and negative stages. Applying it to an even-step LTS Verlet map here is an independent construction, not a claimed published Chebyshev-LTS4 implementation.
5. [Diaz and Grote, multilevel LTS](https://doi.org/10.1016/j.cma.2015.03.027): a hierarchy can be beneficial when it matches genuine, separated regional scales.
6. [Carle and Hochbruck, general local filter framework](https://www.waves.kit.edu/downloads/CRC1173_Preprint_2023-2.pdf): supports studying operator filters. Its analysis does not certify this investigation's new fourth-order filter or consistent-mass constrained PZT system.

The new Chebyshev moment matching, forced extension, Horner simplification and source lifting below are explicitly this investigation's derivations. They are not attributed as algorithms or guarantees from those papers.

## Mathematical setup and the incorrect shortcut

Use the unchanged linear lossless component equations `M u''+K u=F`. A Cholesky transformation gives `z''+A z=f`, with symmetric positive A. The fine projector P must commute with M before normalization: no consistent-mass block may be split. The existing component builder checks that requirement.

The existing second-order stabilized LTS effective matrix expands as

```
B2(H) = H^2 A + alpha H^4 A P A + O(H^6).
```

Consequently, `B2-B2^2/12` still contains `alpha H^4 A P A`. It is generally **second order**, despite looking like a fourth-order correction. Stabilization does not eliminate this term. The small noncommuting tests record the defect explicitly.

## Published ME-LTS4, with an exact lower-work implementation

The homogeneous published algorithm was independently implemented in cancellation-safe even-displacement variables. For forcing, expand the even source through its second derivative. With `r=f-Az`, the local auxiliary equation is

```
v'' = r - A P v + tau^2 [ -A(I-P)r + f'' ]/2,
v(0)=v'(0)=0.
```

The initial local Taylor value is `h^2 r/2+h^4(f''-Ar)/24`. Fourth-order local modified-equation steps advance it through H; the next main state is `2z-z_previous+2v(H)`. It reduces exactly to the published unforced algorithm and to plain fourth order at ratio one. The direct delta implementation needs two full and `2p-1` local actions for p>1.

An exact scalar recurrence removes one local action. Let X=`(H/p)^2 A P`, and define

```
F0=0, F1=1/24,
F_(j+1) = (2-X+X^2/12)F_j - F_(j-1)
          + j^2/2 + 1/12 - j^2 X/24.
D2 = 2(H/p)^4 F_p(X).
z_next = 2z-z_previous + H^2 r + D2(f''-A r).
```

Horner evaluation uses **two full and 2(p-1) local actions**. This is algebraically equivalent, not a new numerical approximation. Ratios 1/2/4/8 were tested against the independent delta algorithm. Complete component differences were below about 2e-15 relative; GPU snapshots agreed to about 1e-16.

Important: the effective B is generally nonsymmetric, while **A B is symmetric**. We form `C=A^(1/2) B A^(-1/2)`, verify its symmetry residual, and use the complete spectrum of C. Applying symmetric `eigh` directly to B would be incorrect. Test cases specifically detect this mistake. Candidate acceptance retains the existing **3.8** upper spectral margin and requires positive minimum eigenvalue. Modified discrete energy conservation is checked separately; equality to continuous physical energy at finite H is not asserted.

## A leaner fourth-order Chebyshev local filter

Let T_s be the degree-s Chebyshev polynomial, with `delta=1+nu/s^2`. Choose

```
omega = 6 T_s''(delta)/T_s'(delta)
a     = omega T_s(delta)/T_s'(delta)
b(x)  = a [1 - T_s(delta-x/omega)/T_s(delta)].
```

Direct differentiation gives `b(0)=0`, `b'(0)=1`, and `b''(0)=-1/6`, so `b=x-x^2/12+O(x^3)`. If `b(x)=x+sum_(k=2)^s c_k x^k`, define the local extension

```
B = H^2 A + sum_(k=2)^s c_k H^(2k) (A P)^(k-2) A^2
  = H^2 A - D2 A^2,
D2 = -sum_(k=2)^s c_k H^(2k) (A P)^(k-2).
```

This retains the correct fourth-order coefficient for **every P**. For P=0 it is plain fourth order; for P=I it is the scalar Chebyshev polynomial applied to A. It again satisfies weighted symmetry A B, so each complete component spectrum gives the relevant energy/stability test. Both limiting cases and manufactured forcing convergence were verified.

The forced step is the same `H^2 r+D2(f''-Ar)` form. Horner evaluation costs **two full and s-2 local actions**: degree three saves one local action relative to ratio-two published ME-LTS4. Degree is a polynomial/work parameter; it is **not a claim that the physical fine step is H/s**.

We tested nu=0/.05, degrees 3/4/6, and H from 18.8 to 112.8 ns. There is no general coupled stability theorem claimed for this new filter. All waveform results use candidate-specific complete spectra. An independent construction through the symmetric matrix `U=A^(1/2)P A^(1/2)` checks the polynomial assembly and confirms a rejected higher-degree case's failure is not a nonsymmetric eigensolver artifact.

## One broadband propagation without a second source simulation

For these fourth-order methods, define `D0=H^2 I-D2 A`. The forced recurrence is

```
Delta2 u + B u = D0 ell s + D2 ell s''.
```

Replace s'' by its centered source difference. Since D2 is O(H^4), the change is O(H^6) per recurrence and retains fourth-order consistency for the smooth burst and consistent startup. This is a finite-step approximation and is reported as such.

An exact discrete lifting then gives

```
d = D2 ell/H^2
q = D0 ell-B d
u_n = w_n+d s_n
Delta2 w + B w = q s_n.
```

Thus one impulse propagation with load q reconstructs all six bursts for the **same spatial actuator load**. It needs no static inverse, trained model, extra propagation, fitted phase or assumed commutation between A and B. The direct receiver term `p' d s_n` is retained. Matrix order is essential: D2 A cannot be replaced by A D2.

Independent direct recurrences and reconstruction agreed to **1.55e-11 relative**. The largest difference from the analytical-source-derivative variant was **0.001184%**, already included in the reported total waveform discrepancies. It must not be added to them again. At 56.4 ns, plain fourth order's corresponding difference was 0.0000807%.

Initialization uses three full and three times the local polynomial degree actions, plus vectors. For one source on the regional GPU fixture it measured **8.99 ms** for degree three and **13.12 ms** for degree four, excluding physical assembly/graph creation. Two extra source vectors suffice. Spatially different boundary motion patterns require their own input kernels; the S0/A0 diagnostic is not misrepresented as one common actuator input.

A final initialization-only comparison measured 3.18 ms for the optimized plain-fourth-order source preparation (two full actions), 8.70 ms for degree three, and 13.00 ms for degree four. Amortized over 350 us, the plain/degree-three additions are 0.00910/0.02486 GPU ms per simulated microsecond. Thus their step-plus-source costs become **44.636/39.626 ms/us**, scarcely changing the ranking. These are additional measurements; all earlier timing samples are retained.

## Tests, costs, and accuracy matching

Accuracy uses the original 40×20×1 mm bonded component, 531 mechanical DOFs, fixed exterior rim, consistent PZT mass, full electrical elimination, unchanged tie and ideal-open receiver. All modes are retained. References are exact continuous solutions of the **same discrete 3D component**, not real-world measurements. Main sweeps use one port-shaped external mechanical force; additional prescribed S0/A0 motion tests cover all six frequencies.

Five-cycle Hann-squared bursts last 16.7–100 us; recordings last 350 us. No waveform normalization, alignment, time shift or phase fit was applied. Some fine-step accuracy cases use exact discrete modal evaluation at every fifth native node to keep observations near 9.4 ns spacing; the integration step is not changed. An all-node check changed the 300 kHz relative error from 0.0093160408% to 0.0093161266%, an absolute difference of 8.6e-8 percentage points.

GPU timing uses an independently small 160×80×1 mm regional action fixture, 90,900 DOFs, three two-ring PZTs, and the latest exact sparse/warp/aligned implementation. It repeatedly evaluates a **single fixed-input update**, not a time trajectory. Persistent buffers and captured graphs include vector arithmetic, projection, full/local stiffness and mass/electrical solves. Nine alternating randomized GPU-event samples follow warmup. Every GPU update family is checked against an independent implementation.

| Method | Full/local actions per step | Measured median step cost |
|---|---:|---:|
| Stabilized LF2, ratio 2 | 1 / 1 | 2.494 ms |
| Stabilized LF2, ratio 4 | 1 / 3 | 4.930 ms |
| Stabilized LF2, ratio 8 | 1 / 7 | 9.904 ms |
| Plain ME4 | 2 / 0 | 2.517 ms |
| Published ME-LTS4, ratio 2, Horner | 2 / 2 | 4.969 ms |
| Published ME-LTS4, ratio 4, Horner | 2 / 6 | 9.872 ms |
| Published ME-LTS4, ratio 8, Horner | 2 / 14 | 19.723 ms |
| New Chebyshev4, degree 3 | 2 / 1 | 3.722 ms |
| New Chebyshev4, degree 4 | 2 / 2 | 4.938 ms |
| New Chebyshev4, degree 6 | 2 / 4 | 7.451 ms |

One full action measured 1.243 ms and a projected local action 1.219 ms. The PZT work dominates both in this fixture, so local stages are not cheap. A production plate can have a different aluminum/PZT balance; the measured 0.98 local/full ratio is not a production profile. For example, the degree-three filter's sum of action costs is about 3.705 ms versus 3.722 ms measured with vector traffic: approximately 0.017 ms additional work. This is an empirical decomposition, not instruction-level bandwidth profiling.

The common persistent snapshot workspace uses 6.64 MB, including the boolean mask; input/previous states and the physical system are additional. CuPy's total used pool was about 68 MB in this fixture; native-library allocations are not all represented by that figure. Physical fixture assembly plus update verification took roughly one second locally, excluding the separately timed graph/timing procedure. Dense 531-DOF spectral initialization is a verification expense, **not a proposed production initialization**. A production certificate would need matrix-free/bound-based analysis.

The full accounting is `Tassembly+Tfactor+Tcertificate+Tgraph+Tsource+N*Cstep+Tpostprocess`. Original assembly and factors are reusable, but the new weighted stability certificate and graph setup are not included in the step table. Their nominal costs were not measured. A new certificate involves extra operator work and could erase the integration saving for an individual run unless analytically bounded or safely cached. No end-to-end speedup is claimed by dropping these terms. One input propagation with the unchanged six-frequency reconstruction count is retained; the extra direct receiver/source product is inexpensive but not separately timed on a production recording.

The local machine had approximately 6.2 GiB free RAM and 6146 MiB free VRAM at the initial check. Tests were bounded below 1 GiB predicted additional storage; no nominal full-system allocation was attempted. No H100/H200 timing is inferred from the RTX 3060 Ti measurements.

### Cheapest tested member at each accuracy threshold

Cost per simulated microsecond is measured step ms divided by H in microseconds. The table is a **conditional work comparison using separate accuracy and timing fixtures**, not a stopwatch measurement of propagation. Choices come from a declared grid, not a continuous optimum. Values above an earlier margin rejection are excluded rather than cherry-picked from disconnected acceptance intervals.

| Raw-error limit | Stabilized LF2: cost / achieved error | Plain ME4: cost / achieved error | Chebyshev4: cost / achieved error |
|---|---:|---:|---:|
| 1% | 132.65 ms/us / 0.932% | 44.63 / 0.00546% | **39.60 / 0.02664%** |
| 0.1% | 415.64 / 0.09489% | 44.63 / 0.00546% | **39.60 / 0.02664%** |
| 0.01% | 1326.52 / 0.009316% | **44.63 / 0.00546%** | 56.57 / 0.006381% |
| 0.001% | No tested passing member | **89.25 / 0.000341%** | 99.00 / 0.000679% |

The large LF2/fourth-order ratios apply to the component's accuracy-limited regime. They cannot be transferred to the production fine-mesh CFL regime. Increasing LF2 ratio from two to eight reduces error modestly at a given H but almost quadruples cost. Higher ME-LTS4 ratios were worse here. At H=47 ns the ratio-two/four/eight ME-LTS4 cases fail the **3.8 margin**, while remaining below the formal stability limit of four; some higher-ratio 75.2 ns cases pass the margin again but were excluded from selection. Likewise the degree-six filter at 47 ns has maximum 3.80152: a margin rejection, not demonstrated growing instability. The original `stable` field is an acceptance alias; explicit `theoretically_stable` and `passes_existing_3p8_margin` fields distinguish these cases. Plain ME4 at 75.2 ns and degree three at 112.8 ns are actually unstable. Sampling does not certify every timestep between accepted candidates.

![Accuracy versus conditional work](evidence/fourth-lts-research/accuracy-cost.png)

### S0/A0 verification of the degree-three filter at 94 ns

| kHz | S0 raw L2 | A0 raw L2 | S0 envelope L2 | A0 envelope L2 |
|---|---:|---:|---:|---:|
| 50 | 0.00000115% | 0.00000436% | 0.000000904% | 0.00000302% |
| 100 | 0.000284% | 0.000140% | 0.000121% | 0.0000910% |
| 150 | 0.001240% | 0.000820% | 0.000532% | 0.000124% |
| 200 | 0.01104% | 0.004002% | 0.004821% | 0.002294% |
| 250 | 0.02551% | 0.008900% | 0.005457% | 0.004102% |
| 300 | 0.02908% | 0.01703% | 0.01022% | 0.01108% |

Per-frequency Pearson, absolute RMS volts, source-window carrier phase and cumulative time-window errors are in the evidence. For the common port load at 300 kHz, cumulative raw error grows from **0.00310% at 50 us**, to **0.00698% at 100 us**, **0.01501% at 200 us**, and **0.02664% at 350 us**. Small phase errors accumulate; longer recordings are not automatically covered by these results.

On exactly shared native nodes, differences from the old 9.4 ns, ratio-two unstabilized LTS waveform were at most **0.24227%** for plain ME4 at 56.4 ns and **0.26325%** for the new filter at 94 ns. These are differences from the older numerical result, not errors against physical truth. The continuous component reference is the independent accuracy criterion.

![Accumulated waveform discrepancy](evidence/fourth-lts-research/cumulative-error.png)

## Stabilized composition and multilevel investigation

A symmetric Verlet map based on the second-order stabilized effective operator is even in its internal step. Composing it with weights `a, 1-2a, a`, `a=1/(2-2^(1/3))`, cancels the cubic modified-flow error and gives fourth order. The middle stage is negative. The implementation includes analytically evaluable forcing and is checked for fourth-order convergence, reversibility and symplecticity on noncommuting components.

Six filtered residual evaluations are used by the straightforward implementation. Ideal boundary reuse could reduce this toward three distinct full/local residual constructions, but does not make it a two-action scheme. A two-DOF test at H=0.1 had base stabilized spectral radius about one while its ratio-two composition had radius **1.499**. At H=0.1414 it grew to about **40.6**. Higher ratios stabilized some of these examples at substantially greater work; neither the base theorem nor stable internal stages is an automatic composition certificate. We did not pursue a GPU executor for this dominated candidate.

A nested second-order even-ODE component implementation was also added, with P2 contained in P1. Its useful nonzero action count is

```
1 full + (p1-1) level-one + p1(p2-1) level-two actions.
```

The simple reference may issue zero-input calls during initialization; those are algebraically removable, not counted as useful work. A three-scale toy verified symmetry and stable examples; symmetric composition of the nested map verified fourth-order convergence with forcing. This does not claim a new production multilevel energy theorem or prove its optimum CFL.

The current regional limits are not a three-scale hierarchy: earlier representative values were roughly 15.9 ns coarse aluminum, 7.8 ns refined aluminum and 8.5–10 ns PZT. Splitting the expensive PZT solves into yet another nearly equal fine tier is unlikely to save work. Multilevel integration becomes interesting if a future geometry has a genuinely smaller isolated subregion and its mass-closed support remains inexpensive. No arbitrary split of the consistent-mass interface block was introduced.

## Conditional full-system benefit and remaining work

Using the previous **representative** 7.786 ns ordinary fine-element bound only as a scalar illustration:

- Plain fourth order's formal scalar ceiling is 13.486 ns; the degree-three filter's conservative Chebyshev interval gives about **21.951 ns**. With measured step costs this is roughly **1.10×** potential improvement over plain fourth order.
- Compared with the existing 9.4 ns coarse step, the latter would imply about **1.56×** ideal work speedup; applying an additional 0.8 step factor reduces it to about **1.25×**. This excludes initialization, output, actual transition geometry, and coupled stability/accuracy limitations. It is a scenario, not a recommended schedule.
- Keeping every mode on a monotone scalar phase branch is much stricter: about **9.536 ns** for plain fourth order and **11.021 ns** for degree three. The modest step increase does not pay for the extra local action; the new filter is then roughly **28% slower** in work per simulated time.
- Degree four has a larger fine-region scalar interval, but can run into the coarse-region restriction and doubles the expensive local work. Degree six exceeds the existing 3.8 margin within part of its scalar interval and has observed disconnected component acceptance. Neither was selected as a general improvement.

These are regional scalar guides. They are not sufficient bounds for constrained interfaces, transition shapes, or the full electromechanical operator. Folded high numerical branches can be stable while badly representing high resonances or defect-scattered content. A small source-band voltage error does not establish accuracy for arbitrary defects, sources, durations or energy norms. The new filter needs an actual-operator certificate and matched voltage/phase verification before a production executor is appropriate. No current production runner imports the new modules.

## Remaining optimization priorities

1. **Retain the exact optimizations and investigate the degree-three filter further.** It has the strongest new component evidence and retains one broadband input kernel. Plain fourth order remains the preferred tight-accuracy reference. Neither should replace production LTS yet.
2. **Fourth-order locally implicit integration is a plausible alternative for a true CFL bottleneck.** [Chabassier and Imperiale's energy-preserving method](https://researchportal.ip-paris.fr/fr/publications/fourth-order-energy-preserving-locally-implicit-time-discretizati/) uses a derived interface coupling and fourth-order regional schemes. It is materially different from the rejected second-order added-inertia thickness prototype. Potentially larger steps must pay for factorization/fill, interface constraints and per-step solves; no evidence yet establishes a lower cost than the new explicit filter. It was reviewed, not implemented or asserted to reproduce the article.
3. **Selective thickness order remains promising but is not a free speedup.** Previous degree-four SAFE evidence is encouraging and could save about one sixth of bulk thickness nodes. Nonconforming interfaces, constrained mass, defects and PZT-near fields still need verification. Repeating the already failing degree-three restriction or GLL mass approximation has no new justification, so neither was rerun.
4. **Exact PZT solve/work reduction remains more valuable than further aluminum-only tuning.** The measured local/full cost ratio is about 0.98, so a successful exact reduction in patch/electrical/mass work would benefit nearly every stage. Existing exact condensation and sparse grouped solves were preserved. Repeating nominal dense Craig–Bampton reduction would restore its large interface-memory problem; it is not a superior ready replacement.
5. **Temporal blocking, lazy activation, Fourier/layerwise/SBFEM hybrids remain lower priority.** Previous exact-support filling, coupled solve barriers, interface/boundary treatment and modal initialization costs still apply. No new evidence removes those obstacles. No duplicate unsuccessful sweep, physical cutoff or altered mesh was introduced.

No remaining alternative is demonstrated here to offer a larger, equally accurate full-system gain. That conclusion is about available TRAXIS evidence, not a general limitation of the research methods.

## Reproduction and preservation

New implementations are `traxis/fourth_lts_research.py`, `traxis/discrete_wave_reference.py`, and the bounded snapshot adapter `traxis/gpu_fourth_lts_research.py`. New drivers are `examples/fourth_lts_component_study.py`, `fourth_lts_matched_study.py`, `fourth_chebyshev_component.py`, `fourth_lts_accuracy_checks.py`, `fourth_lts_gpu_cost.py`, and `report_fourth_lts_research.py`.

All driver outputs are under `outputs/fourth-lts-research`; portable JSON/CSV summaries, every rejected candidate, timing samples and plots are copied to [the evidence directory](evidence/fourth-lts-research/). These commands run only bounded component research:

```powershell
python examples/fourth_lts_component_study.py --output outputs/fourth-lts-research/component
python examples/fourth_lts_matched_study.py --output outputs/fourth-lts-research/matched
python examples/fourth_chebyshev_component.py --output outputs/fourth-lts-research/cheb4
python examples/fourth_chebyshev_component.py --extended-grid --output outputs/fourth-lts-research/cheb4-extended
python examples/fourth_chebyshev_component.py --boundary-only --output outputs/fourth-lts-research/cheb4-boundary
python examples/fourth_lts_accuracy_checks.py --output outputs/fourth-lts-research/checks
python examples/fourth_lts_gpu_cost.py --output outputs/fourth-lts-research/gpu --local-cuda-root C:/Users/bobty/PycharmProjects/HelloWorld/TRAXIS
```

The final suite ran **75 tests: 74 passed, one optional native Elmer quadrature test was skipped, none failed**. It includes previous solver tests and the new operator-count, published-reference equivalence, fourth-order forcing, energy, source lifting, noncommutation, scalar-limit, multilevel, margin-classification and discrete-trace checks. SHA-256 comparisons protect all **984 pre-existing tracked files** from the starting commit. Git diff, hashes, test counts and the unchanged validated audit-branch reference are recorded in the evidence. All production/default settings remain at their pre-investigation state.
