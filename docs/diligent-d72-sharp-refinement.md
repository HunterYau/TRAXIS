# Diligent D72 sharp-recess refinement

December 19, 2026. Follow-up to the Figure 5.11 audit at `a11460a`.

## Scope

This study isolates spatial discretization for the **72 mm diameter, 2.5 mm deep, sharp circular recess in a 5 mm aluminum plate**. It covers the five previously failing frequencies and three passing controls under the inferred 0.5–3 horizontal calibration. These frequencies describe the spectral samples of Figure 5.11, not separate assumptions about its excitation center. The inferred calibration, digitized amplitudes and original per-point tolerances come from the [Figure 5.11 audit](diligent-figure-511-audit.md). This is a sample of eight rows, with every failing row retained. It is separate from the prior 13-row FE comparison and from the EMAT data for a 3 mm plate.

All new solves are small, local, real-frequency linear systems for one circumferential order at a time. The study uses the existing Q5 harmonic FEM, PARDISO, cylindrical-wave projection, and specialized sparse operators. All 18 existing orders are retained, including the three originally added as tail checks. There is no time simulation, full-plate run, cloud operation, or edit to any production solver, old cache, original benchmark output or acceptance threshold.

## What was held fixed

- Hole diameter, depth, aluminum elastic constants and density, active boundary conditions, no fillet, and the source/receiver distances in the prior FE audit. The source is 1020 mm and receiver 425 mm from the leading edge, both on the source side. These distances are inherited assumptions for isolation. The thesis quotes different source-distance references in its bandwidth comparison and source scaling example. [Diligent thesis, pp. 89–99 and 102–103](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=118)
- Primary-study radial refinement is confined to the original cells within a 6 mm band on each side of the recess wall. The fit annuli, source ring, outside radial cell size and 540 mm damping layer are unchanged. The floor is aligned with a thickness breakpoint. No element is partially removed to approximate the circular wall.
- All meshes use the old 19.2990615536 ns central-difference frequency correction and the old **physical** clamp radius for each order. The common dt parameter isolates spatial changes in the frequency-domain dynamic stiffness. These direct solves do not advance an explicit state and do not qualify that step for a time simulation on the refined geometry.
- Both healthy and defective systems are solved on each mesh. The six independent radial/tangential/normal ring loads and the sampled fit annuli generate the propagating scattering matrix. The thickness basis is rebuilt for each new section mesh, including its numerical mode shapes and direction convention. The S0-to-S0 element of the resulting matrix is used to reconstruct a coherent receiver ratio. The complex contributions are summed before taking the magnitude. No time shift, fitting of frequency/geometry, or amplitude rescaling to Diligent is applied.

| Mesh | Radial width next to wall | Floor-adjacent thickness spacing | Total thickness layers |
|---|---:|---:|---:|
| Nominal | 1.5 mm | 2.5 mm | 2 |
| Radial only | 0.75 mm | 2.5 mm | 2 |
| Thickness only | 1.5 mm | 1.25 mm | 4 |
| Combined | 0.75 mm | 1.25 mm | 4 |
| Finer | 0.375 mm | 0.625 mm | 6 |

The finer case halves the combined case's two thickness intervals adjacent to the corner, keeping the most distant intervals unchanged. A rate estimated from these levels is a local apparent rate for the stated refinement sequence. It is not a proven uniform-grid order. The study uses the ordinate uncertainty and acceptance rule from the original cached FE audit, including the original per-row scatter tolerance and digitization floor.

## Main result

**Local radial and thickness discretization do affect the sharp circular solution, particularly near its 188 kHz cancellation. They do not explain the remaining difference with the published benchmark.** The largest mesh effect moves the result away from the published value, and refinement leaves every pass and fail unchanged. Across the eight selected rows, the nominal RMSE is 0.02914 and the finest RMSE is 0.02957. The change is small relative to the discrepancies. The nominal result here is evaluated at the eight target frequencies directly. Its largest change from the previous audit's interpolated values is 0.000232 in R, with unchanged verdicts.

| Inferred kHz | Diligent FE R | Nominal | Radial only | Thickness only | Combined | Finer | Finest relative error | Verdict throughout |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 99.20 | 0.12227 | 0.095090 | 0.095122 | 0.095347 | 0.095423 | 0.095571 | −21.84% | PASS |
| 119.04 | 0.02548 | 0.030060 | 0.030136 | 0.030747 | 0.030936 | 0.031329 | +22.95% | PASS |
| 138.70 | 0.10557 | 0.064824 | 0.064813 | 0.064699 | 0.064672 | 0.064609 | −38.80% | FAIL |
| 148.64 | 0.07486 | 0.051963 | 0.051983 | 0.052131 | 0.052181 | 0.052275 | −30.17% | FAIL |
| 158.48 | 0.04312 | 0.041047 | 0.041020 | 0.040888 | 0.040824 | 0.040724 | −5.56% | PASS |
| 168.21 | 0.10127 | 0.081744 | 0.081891 | 0.082716 | 0.083059 | 0.083660 | −17.39% | FAIL |
| 178.10 | 0.11952 | 0.103324 | 0.103299 | 0.103130 | 0.103070 | 0.102949 | −13.86% | FAIL |
| 187.86 | 0.07654 | 0.019945 | 0.019774 | 0.018770 | 0.018369 | 0.017646 | −76.95% | FAIL |

| Mesh | Pass / fail | RMSE in R | MAE in R | Median absolute relative error | DOFs | Order wall-time sum | Process peak RSS observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 3 / 5 | 0.02914 | 0.02372 | 20.76% | 72,303 | 72.1 s | 1.28 GB |
| Radial only | 3 / 5 | 0.02917 | 0.02374 | 20.67% | 73,623 | 74.7 s | 1.30 GB |
| Thickness only | 3 / 5 | 0.02936 | 0.02384 | 21.35% | 138,033 | 153.8 s | 2.42 GB |
| Combined | 3 / 5 | 0.02943 | 0.02388 | 21.68% | 140,553 | 151.8 s | 2.46 GB |
| Finer | 3 / 5 | 0.02957 | 0.02395 | 22.40% | 214,923 | 256.4 s | 3.76 GB |

Timing is measured local CPU time elapsed across the 18 order batches, including their system and fitting work, and excluding interpreter startup and final plots. The orders were completed in a pilot and continuation. Memory is the observed per-process working-set high-water mark, so a prior order in the same process can contribute to a later reported peak. The five mesh stages used about **11.8 minutes** of measured per-order wall time in total. All primary solver residuals are below 5.8 × 10⁻¹². The radial-only relative effect is small, with maximum absolute ΔR **0.000171**. The thickness-only maximum is **0.001174**. The combined maximum is **0.001576**, and adding the finest level takes the largest nominal-to-fine change to **0.002299**. These are physical amplitude-ratio units, not percentage points of relative error.

![Original and refined 72 mm circular reflections and per-marker tolerances](research-results/diligent-d72-refinement/reflection-refinement.png)

### Convergence and the 187.86 kHz cancellation

The rate is `log2(|C_combined − C_nominal| / |C_finer − C_combined|)`, where C is the complex reflection normalized by the incident wave. Using complex differences avoids treating amplitude cancellation itself as a convergence rate. Rates were **1.107–1.158** (median about **1.136**) across the eight frequencies, with the cosine between increments at least 0.997. These are consistent with sharp-corner convergence around first order from the earlier TRAXIS study. They are measured along this particular graded sequence.

At 187.86 kHz, the complex differences shrink from **0.001685** to **0.000771**. The finer amplitude is **0.017646**, and a three-level complex Richardson projection is **0.017041**. The estimated residual complex change from the finer mesh is about **0.000650**, around 1.1% of the remaining 0.058894 amplitude-ratio gap. The projection is a numerical estimate rather than a rigorous bound. The largest predicted gain at any of the five failed points is small compared with the discrepancy and cannot change its verdict within the observed refinement trend.

At this frequency the nominal magnitudes of the 18 individual orders sum to **0.17183** but their coherent sum has magnitude **0.01994**, a cancellation ratio of about 8.6 to one. The finest model reinforces this cancellation. The biggest mesh change is about **4.1% of the original gap**, and it increases the gap. At 168.21 kHz the finer mesh reduces the original gap from 0.01953 to 0.01761, about **9.8%** of the gap, the clearest favorable change among the failed points. At 148.64 kHz it closes about **1.4%** of the gap. At 138.70 and 178.10 kHz the changes are small and adverse. The mixed radial/thickness term is observable rather than a pure sum of single-direction changes. Its largest complex magnitude is about 0.000247, at 187.86 kHz.

![Convergence and coherent angular contributions near 187.86 kHz](research-results/diligent-d72-refinement/187khz-cancellation.png)

The nominal cached circular curve has a local minimum near **189.10 kHz**, at R ≈ **0.00810**, using complex interpolation. The published ratio is still 0.07654 at 187.86 kHz and has a low plotted point at 193.80 kHz. The latter lies below the benchmark judging floor, so it indicates the shape of the digitized curve but does not establish the published minimum frequency or receive a verdict.

![Archived circular spectrum and published points near cancellation](research-results/diligent-d72-refinement/trough-near-188khz.png)

## Code audit

- [Mesh generation and reduced systems](../traxis/axisym_harmonic.py) use a Fourier order in the circumferential direction and a Q5 r–z cross-section. The angular derivatives give the expected `+n U_theta/r` hoop-strain term and `−n U_r/r` and `−n U_z/r` shear terms. Free cavity wall and floor are natural traction conditions after deleting the aligned recess elements. The axis regularity constraints and artificial high-order clamp are separate. Computing volumes directly from the ring areas and layer heights checks deletion of exactly πR²d and positive retained cell volumes for each mesh.
- An independent 3D Cartesian strain-energy calculation integrates the displacement gradient around a 64-point angular ring on a representative element near the wall. It reproduces the assembled GLL stiffness and mass quadratic forms to about 1.4 × 10⁻¹⁵ relative for orders 0, 1, 5 and 12. For a separate smooth trial field, 12-point Gauss and GLL integration on that element also agree to roundoff. That smooth-field check does not bound quadrature or approximation error for the singular corner. The actual corner discrepancy is measured with the refined solves.
- [The frequency solver](../traxis/axisym_fd.py) uses the exact CD shift `−4 sin²(ωdt/2) M/dt² + i sin(ωdt) ηM/dt`, written in code with the equivalent cosine expression. The test retains the original residual check of 1e-10 and its fallbacks. The operator is complex symmetric, as required for the PARDISO primary factorization. No transient stability bound is waived by evaluating this frequency-domain matrix.
- [The cylindrical-wave fit](../traxis/axisym_waves.py) uses modes of the discrete uniform plate. It fits regular incident, outgoing scattered and returning terms at two annuli. Within one angular order the physical change is tracked with a fixed pole and incident amplitude convention. For the diagonal S0-to-S0 coefficient, a common basis sign cancels between incoming and outgoing factors. A gauge change is significant when comparing cross-mode entries but does not explain this diagonal benchmark. The prior audit independently reproduced the incident Hankel expression using the angular expansion. This study additionally compares continuum versus cached-fit Bloch radial propagation.
- Diligent's comparison quantity is the spectral magnitude of the **full reflected S0 signal** divided by the incident S0 signal. The adjacent leading-edge Hilbert-envelope method is a different measure. This check retains the spectral ratio. The earlier time-domain replay's frame contamination and gate sensitivity remain relevant to that archive. A longer-layer case here tests whether the circular cache has a similar problem. [Diligent and Lowe, Fig. 16 and associated text](https://doi.org/10.1121/1.2074947)

## Other diagnostics and their interpretation

**Axial sensor versus modal S0.** Diligent sampled mid-thickness in-plane displacement. By parity this suppresses A0 axial displacement in a uniform section. A cylindrical SH0 mode can still have a small radial component along the source axis. Its nominal cached amplitude can be evaluated from the S0-to-SH0 coefficients, the angular derivative of its cylindrical potential and the ratio of the power-normalized modal profiles. This is a check on a possible contribution to the measured quantity, not a reconstruction of Diligent's original gate. The largest coherent change in the eight calculated ratios is 0.00168. At 187.86 kHz it adds 0.000885 to the ratio in the nominal cache, roughly 1.6% of the original gap. The magnitude of the SH radial contribution itself is 0.000936 there, so no phase choice for this modeled component would close the gap.

**Published FE floor resolution.** The thesis describes eight-node FINEL bricks with 1.5 mm in-plane cells and two cells through the 5 mm plate, one remaining at the floor at 50% depth. Its earlier FINEL description uses a diagonal mass matrix and explicit time marching. The Chapter 5 raw matrices, exact integration details, effective historical wavelength and time step are unavailable. A separately assembled conventional Q1 plane-strain strip with fully integrated stiffness and two common mass choices provides a sensitivity estimate. It uses the published spacings and continuum frequency, isolating spatial dispersion without calibrating to the amplitude data. [Diligent thesis, §§2.5.1 and 5.2.2](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=107)

| At 187.86 kHz | S0 wavenumber error, consistent / row-lumped | A0 wavenumber error, consistent / row-lumped |
|---|---:|---:|
| Two cells in the 5 mm bulk | −0.79% / +0.95% | −6.78% / −2.17% |
| One cell in the 2.5 mm floor | −0.69% / +0.85% | −12.08% / −4.81% |

Using the one-floor-cell proxy over a 144 mm round trip gives about **−12° / +15°** in S0 and **−638° / −254°** in A0, unwrapped. These are straight propagation phase changes in two illustrative idealized discretizations. They are not phase measurements of a reflected signal, and neither proxy establishes the settings or error of the published historical run. The significance is that the amount of error in a low-order floor can differ greatly between S0 and converted A0, and a change in relative phase can move a scattering minimum even when the reported quantity is S0. The source figure does not contain complex mode amplitudes to isolate that contribution.

**Staircase geometry.** The paper itself attributes some spread to removing cubic elements to approximate the hole. A center-in-circle deletion on 1.5 mm squares at six offsets gives area-equivalent diameters **71.590–72.088 mm** and modeled central chord **70.5–72.0 mm**. The nominal analytical model is circular and has no angular coupling between circumferential orders; a true stair mask does. Rescaling only the phase-length product by the area-equivalent diameter, using local S0 group/phase speed and the original cache, gives R about 0.017–0.035 near the 187.86 kHz marker. Using the smallest grid-centered chord produces a much larger phase-only change, but the actual mask and alignment are unknown. A separate circular calculation with the 70.5 mm diameter independently selected by that grid chord tests whether a geometry perturbation of that magnitude matters in the transfer. It has no role in the D72 pass/fail decision and cannot reproduce the stair faces.

The circular chord test gives **0.07169 at 187.86 kHz**, about 6.34% below Diligent. The change of **+0.05174** accounts for about 91% of the nominal gap at that one frequency. Applying the same geometry to the full eight-point set loses all three passing controls and fails all eight rows under the inherited rule. In particular, it lowers the 168.21 kHz ratio from 0.08174 to 0.04747, while Diligent's is 0.10127. This confirms strong geometry sensitivity near the cancellation and rejects substituting the smaller circular diameter as a general correction. The result combines the smaller circular wall position and the corresponding 0.75 mm change in the center-relative source and receiver distances, preserving their distances to the near edge. The actual stair mask would introduce non-axisymmetric scattering that neither circular model captures. [Diligent thesis, §5.2.2 and Fig. 5.11](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=107)

### Measured numerical and processing sensitivities

Each change below is relative to the nominal circular replay. Effects expressed as a fraction of the original 187.86 kHz gap are approximate and should not be added together.

| Check | Largest absolute ΔR across the eight points | Signed ΔR at 187.86 kHz | Fraction of original gap at 187.86 kHz |
|---|---:|---:|---:|
| Archived complex interpolation → exact target solve | 0.000232 | +0.00000481 | 0.0085% |
| Radial-only mesh refinement | 0.000171 | −0.000171 | 0.30% |
| Thickness-only mesh refinement | 0.001174 | −0.001174 | 2.08% |
| Nominal → finest mesh | 0.002299 | −0.002299 | 4.06% |
| Remove high-order axis clamp | 0.00000100 | −0.00000100 | 0.0018% |
| Extend outer layer from 540 to 675 mm with the same integrated cubic damping | 0.0000209 | +0.0000209 | 0.037% |
| Halve the central-difference frequency correction parameter | 0.0000410 | −0.0000410 | 0.072% |
| Add the modeled mid-plane SH0 radial signal coherently | 0.00168 | +0.000885 | 1.56% |
| Substitute the 70.5 mm circular chord sensitivity | 0.05174 | +0.05174 | 91.4% |

Changing the fit annulus alters the ratio by at most **9.2 × 10⁻⁹** over the five refinement runs. The largest coherent contribution of the last three retained orders is about **8.6 × 10⁻⁷**. In orders contributing at least 1% of the largest individual contribution at each frequency, the largest relative healthy and scattered fit residuals are about 1.3 × 10⁻⁵ and 9.9 × 10⁻⁸. The largest fitted incoming return is 7.6 × 10⁻⁵ and the largest incident-fit condition number is 1.414. Using discrete Bloch wavenumbers instead of the independent continuum wavenumbers for the nominal Hankel propagation changes R by at most about **1.1 × 10⁻⁶**. These results constrain fit truncation, outgoing boundary sensitivity and uniform-section dispersion in the circular solver. They provide no estimate of residual reflections in FINEL's finite historical frame.

The earlier Cartesian time-record reprocessing yields **0.02825–0.03068** at 187.86 kHz under one-period gate shifts and about **0.0051** from the healthy-frame contamination diagnostic. That check uses a different discretization and extraction path, and it also shows a low reflection relative to the published marker. Its gate and boundary contamination prevent treating it as a clean independent reference. The historical source layout, gate and taper remain possible comparison uncertainties. Changes in the three circular-solver convergence axes share the harmonic formulation, source idealization and elastic assumptions, so that convergence alone cannot exclude a common modeling discrepancy. The independent Cartesian element check and the low sensitivity to alternative extraction and boundaries narrow the possibilities.

## Conclusions, costs and next steps

1. **Confirmed in the tested model.** The sharp floor corner reduces the local observed convergence rate to roughly 1.1. Thickness refinement matters more than radial refinement in this range. The finest mesh increases the largest benchmark discrepancy, every tested mesh gives three passes and five failures, and the estimated remaining refinement change at 187.86 kHz is about 0.00065. At 168.21 kHz refinement explains roughly a tenth of the original amplitude-ratio gap. No consequential algebra, mesh removal, boundary-treatment or extraction bug was found in the audited paths. This scope does not establish general solver correctness.
2. **Leading unresolved explanations.** Diligent's square-brick geometry and coarse floor resolution differ materially from the circular Q5 benchmark. Geometry sensitivity demonstrates the right magnitude at the 187.86 kHz cancellation, and independent Q1 dispersion shows a credible phase mechanism involving waves crossing the recess floor. Neither test can assign a historical error to those mechanisms individually. The exact frequency coordinates, brick mask, cut geometry, time step, source, boundary returns and processing are still incompletely known. Agreement with this plot alone cannot establish which physical prediction is better.
3. **Refine further only for a precise circular reference.** The finest run cost 4.27 minutes measured on the local CPU. A further graded radial and thickness refinement would likely take roughly **6–10 minutes** for eight frequencies, with a fresh RAM and commit check. If the current trend holds, its next change near 187.86 kHz would be about 0.00035 in complex amplitude, too small to change the benchmark decision. This is a projection from the three tested levels.
4. **Use the original FE setup to discriminate the causes.** Obtain the original frequency/amplitude data, center placement relative to the brick grid, through-thickness assembly, finite-frame conditions, source layout and exact incident/reflected signal window. The smallest useful numerical follow-up is a matched 3D scattering submodel at 187.86 kHz and a passing control. Start with one circular and one stair geometry at comparable resolution and the same incident field and receiver functional. Separately replace the historical brick/floor discretization with a finer representation of the *same mask*. Compare complex S0 and converted branches before applying the same gate. This breaks the geometry/dispersion ambiguity. The present 2D harmonic timing does not predict that 3D cost. A **30–45 minute** planning allowance for comparable GPU jobs is provisional and would need a DOF/RAM preflight and approval before substantial computation.

Four sensitivity solves used another **5.1 minutes** of measured order wall time, about 1.2–1.4 minutes per case on a local i7-12700F using four PARDISO threads. No expensive follow-up is queued.

## Reproduce and inspect

Run from the dataset worktree in the existing TRAXIS Python environment with NumPy, SciPy, psutil, Matplotlib and MKL/PARDISO. The original `T5_D72_d2.5_diligent` order cache is required at the path resolved by `ScatteringCache` in `examples/audit_diligent_fig511.py`. The input Figure 5.11 audit file's SHA-256 is recorded in the new JSON. These commands write only to the new study paths. Completed order files are reused, and no case with fewer than 18 orders is scored.

```powershell
python -m examples.audit_diligent_d72_refinement nominal radial thickness combined finer
python -m examples.audit_diligent_d72_refinement half-dt unclamped long-layer chord-proxy
python -m examples.audit_diligent_d72_refinement
```

The final command collects results and redraws the graphs from existing caches. Add `--orders 0,7,14` for a three-order pilot or supply `--out` and `--report` for separate destinations. The `role` field identifies benchmark refinements and separate sensitivity diagnostics even when both use the inherited acceptance rule. All 162 order records were verified, and the reconstructed complex sums agree with the saved magnitudes.

| Location | Contents |
|---|---|
| [examples/audit_diligent_d72_refinement.py](../examples/audit_diligent_d72_refinement.py) | Resumable study runner, independent diagnostics and aggregation |
| `docs/diligent-d72-sharp-refinement.md` | This report |
| [refinement.json](research-results/diligent-d72-refinement/refinement.json) | Full precision rows, original cache ratios, complex angular contributions, refinements, diagnostics, runtime and fit data |
| [reflection-ratios.csv](research-results/diligent-d72-refinement/reflection-ratios.csv) | All eight frequencies per case, including cached predictions, errors and tolerances |
| [reflection-refinement.png](research-results/diligent-d72-refinement/reflection-refinement.png) | Five meshes and benchmark tolerances |
| [187khz-cancellation.png](research-results/diligent-d72-refinement/187khz-cancellation.png) | Focal mesh convergence and coherent complex sum |
| [trough-near-188khz.png](research-results/diligent-d72-refinement/trough-near-188khz.png) | Cached trough and independently chosen chord sensitivity |
| `outputs/dataset-step2/diligent-d72-refinement/<case>/order-00.npz` through `order-17.npz` | Local, Git-ignored reproducible raw scattering and timing records, about 1.61 MB across nine cases |
