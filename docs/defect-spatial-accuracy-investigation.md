# Failed study 0928501: spatial accuracy investigation

The saved recordings and independent dispersion calculations identify **accumulated spatial phase error as a major cause of the failed convergence**. This is not merely a wrong arrival window or one constant PZT phase offset. The analytical arrival-range limitation is corrected. A separate consistent-mass Q4/Q5 component implementation is available and verified against independent element formulations. **No corrected full-plate launch package is released yet.** Contact/scattering/transient qualification and a scalable higher-order full-plate adapter are still required.

Branch: `research/defect-spatial-accuracy`, isolated worktree, based on `988b78c` (includes the original study and subsequent postprocessing fixes). All previous implementations, original simulation results, launch packages, production settings, stability policies and integration code remain preserved. This investigation advanced **zero full-plate time steps**, ran no shortened full-plate transients, and performed **zero RunPod operations**.

Machine-readable evidence, plots, numerical tables and preservation hashes are in [research-results/defect-spatial-accuracy](research-results/defect-spatial-accuracy). The original 23.9 GB downloaded archive remains on the external drive. Large derived probe arrays remain in the isolated worktree's ignored `outputs/spatial-accuracy/recordings-002`; they are not copied into Git.

## 1. What the old run actually computed

The two meshes represented the same 500 × 500 × 3.175 mm free aluminum plate, a bottom recess of diameter 30 mm and depth 1.50 mm, and two fully coupled 7 × 0.2 mm PZTs at x = 150 and 350 mm, y = 250 mm. The recess was centered at (250,250) mm. The aluminum properties used here and in the archive are E = 68.9 GPa, ν = 0.33, ρ = 2700 kg/m³. The PZT profile is the archived NCE51 profile, not an inferred substitute.

The propagation was **uniform plain fourth-order stepping**, 58,800 steps over 350 µs, H = 5.9523809523809525 ns, ratio 1. Calling it regional LTS would be incorrect. Both runs completed propagation; their original postprocessing failure was a NumPy scalar serialization issue, subsequently fixed without rerunning propagation.

| Quantity | Coarse | Fine |
|---|---:|---:|
| Host scalar nodes | 430,211 | 1,350,051 |
| Host hexahedra | 42,688 | 143,856 |
| Displacement degree | Q2 | Q2 |
| Requested bulk width | 4.000 mm | 2.667 mm |
| Actual largest axis-aligned width | **4.375 mm** | **2.917 mm** |
| Direct pre-defect beam-region width | 2.7083 mm | 1.8056 mm |
| Through-thickness layer sizes | 1.500, 1.675 mm | 0.750, 0.750, 1.675 mm |
| Elements across remaining defect floor | **1 Q2** | **1 Q2** |

The maximum-width discrepancy comes from `defect_launch_geometry.make_mesh`: an axis interval intersecting a patch square uses one parent interval, then the global subdivisions. A 35 mm square produces globally extended strips wider than the nominal bulk limit. These are measured physical edge lengths, not nominal spacing estimates. Signed edge orientation in the first audit's *minimum-width* field was corrected independently; maximum widths and phase results were unaffected.

The intact thickness discretization is asymmetric about the mid-plane. Imposing symmetric/antisymmetric eigenvector parity on that discrete mesh would hide discretization error. The Bloch pencil therefore retains all Cartesian components and does not impose thickness parity on candidate meshes.

Original whole-voltage waveform errors remain failures:

| kHz | Raw waveform L2 % | Envelope L2 % | Wiggle L2 % |
|---:|---:|---:|---:|
| 50 | 14.346 | 6.625 | 12.778 |
| 100 | 67.535 | 16.033 | 64.339 |
| 150 | 140.581 | 28.328 | 140.594 |
| 200 | 156.390 | 56.237 | 158.517 |
| 250 | 121.812 | 39.916 | 125.820 |
| 300 | 111.823 | 58.919 | 110.721 |

These are complete receiver signals, not isolated S0/A0 waveforms. No phase, delay, gain or amplitude correction was applied to improve these comparisons.

## 2. Where differences arise in the actual recordings

The analysis matches **147 exactly coincident physical coordinates**, including **71 points along y = 250 mm**. Maximum matching distance is zero. There is no nearest-index pairing, nearest-node substitution or spatial interpolation. At each frequency, both meshes use the same theoretical Gaussian packet window, not windows shifted to fit the observed signals.

The u_z component in the A0-timed window develops phase differences before the recess. At 300 kHz the coarse-minus-fine phase difference is about **51° at x = 200 mm**, **68° at x = 229.8 mm**, and **118° at x = 300 mm**. The corresponding amplitude ratios are approximately 0.84, 0.70 and 0.50. At 50 kHz the phase difference is only about 0.91°, 1.47° and 2.95° at those locations.

| kHz | Independent Q2 predicted phase slope, rad/m | Recorded pre-defect u_z slope, rad/m |
|---:|---:|---:|
| 50 | 0.193 | 0.203 |
| 100 | 0.819 | 0.716 |
| 150 | 2.143 | 2.150 |
| 200 | 4.481 | 4.999 |
| 250 | 8.160 | 8.157 |
| 300 | 13.461 | 10.320 |

The independent calculation reproduces the magnitude and strong frequency dependence without fitting receiver phase. The correspondence is not exact: the field component also contains source near fields, scattered and reflected waves, and possible mode mixtures. It is **not pure A0 modal separation**, and the fitted slope is only a diagnostic. Nothing is subtracted from or added to the convergence signals.

![Actual matched-point phase and amplitude measurements](research-results/defect-spatial-accuracy/phase-amplitude-A0.png)

The gray region is the defect footprint. The apparent late behavior cannot all be attributed to the defect because the discrepancy is already growing upstream.

## 3. Independent reconstruction and recording checks

An independent SciPy linear convolution reproduces the archived GPU reconstruction to:

- Maximum probe-displacement relative discrepancy: **5.90 × 10⁻¹⁶**.
- Maximum voltage relative discrepancy: **4.48 × 10⁻¹⁶**.

The Green kernel's prescribed unit input is at fine-grid index 1, so the independently reconstructed convolution uses `forcing[1:]`, as required by the existing polyphase definition. An earlier *audit prototype* used the wrong source origin; that prototype was corrected. This was not a propagation or reconstruction defect. No fitted time shift was used.

Reconstructed field probes are recorded at 125 ns intervals. Full-state impulse-kernel snapshots at approximately 5 µs intervals must not be interpreted as frequency-specific carrier wavefields or interpolated into high-rate histories. Their sampling is insufficient for that use.

Raw FFT tails were also checked for finite-record edge leakage. A Tukey taper was used **only as a spectral diagnostic**, never on the reported convergence signals. At 300 kHz, tapered receiver energy above 420 kHz is approximately 0.028–0.040%; above 600 kHz it is approximately 0.00068–0.00085%. Small energy is not automatically a negligible waveform-error budget: 0.04% energy corresponds to about 2% RMS amplitude. No hard low-pass cutoff or removal of higher modes is justified by these numbers alone.

## 4. Dispersion qualification method

`spatial_dispersion_reference.py` constructs independent full-consistent-mass Galerkin pencils. In-plane propagation uses exact periodic Bloch constraints; thickness uses over-integrated continuous elements. A separate Fourier-in-plane SAFE pencil removes in-plane spatial error to isolate thickness error.

Mechanical blocks are checked against independent full 3-D strain-matrix integration. Modes are identified by mass-weighted overlap with physical profiles, **not by choosing the eigenvalue nearest the requested frequency**. A strict majority-overlap certificate permits a partial eigenspectrum; otherwise the full spectrum is computed. Ambiguous branches are reported as unqualified. The normwise eigenpair residual and omitted modal-overlap bound are recorded.

At prescribed physical frequency, solve ω_h(k_h) = ω, then measure Δk = k_h − k. The unit-phasor difference is `2|sin(L Δk/2)|` and is bounded by `L|Δk|`. This directly tests accumulated phase over distance. Intact-plate checks use the mode's travel distance over 350 µs; reduced-thickness checks use the 30 mm recess diameter. These are necessary propagation checks, **not a proof of receiver-voltage convergence near resonances or charge cancellation**.

Completed local studies:

- 1,014 axis screening cases, including Q2, Q4 and Q5 at independently varied widths.
- 1,152 exact-in-plane thickness cases: degrees 2–8, 1/2/4/8 layers, two physical thicknesses, S0/A0/SH0, all six center frequencies and upper-band points.
- 459 fixed-frequency angular comparisons for Q5 widths 2.5 and 2.0 mm. Independent square-grid directions 0°,15°,30°,45° and an additional 60° control; isotropic square-grid symmetry relates the remaining octants. Discrete angular/frequency samples do not constitute an interval-arithmetic bound between samples.
- Fixed-frequency comparisons using the actual archived beam-region widths and asymmetric z layers.
- Supplemental 600 kHz checks for S0, A0, SH0, A1 and SH1. First higher-mode cutoff in the intact plate is approximately **487.77 kHz**; higher modes above it are not mislabeled as S0/A0.

The independently refined consistent SAFE reference agrees with the analytical fundamentals below the cutoff. Independent parity-restricted and unrestricted SAFE implementations also agree through 600 kHz. A1 wavenumber changes by about 5.05 × 10⁻¹¹ relatively when the SAFE thickness reference is refined from four to eight degree-5 layers.

### Thickness findings

With in-plane error removed, a **single Q2 element** across the 1.675 mm floor produces about **3.013% A0 frequency error at 475 kHz**. A single Q5 element reduces that to about **0.0001056%**. A single Q2 across the full 3.175 mm thickness produces about 4.072% at the same frequency. These are frequency errors, not voltage errors; they can accumulate into larger propagation-phase errors.

### Bulk accuracy versus approximate cost

| Investigated spatial representation | Worst phase indicator through 475 kHz | Flat-plate mechanical DOF estimate |
|---|---:|---:|
| Q2, 1.0 mm, heavily refined thickness | 219%* | 99.2 million |
| Q2, 0.5 mm, same thickness | 14.95%* | 396.4 million |
| Q2, 0.25 mm, same thickness | 1.268%* | 1.585 billion |
| Q4, 2.0 mm, two intact thickness elements | 3.175%* | 27.1 million |
| Q4, 1.5 mm, two intact thickness elements | 0.647%* | 48.0 million |
| Q5, 3.0 mm, two intact thickness elements | 1.981%* | 23.1 million |
| Q5, 2.5 mm, two intact thickness elements | **0.3547%** | 33.1 million |
| Q5, 2.0 mm, two intact thickness elements | **0.04465%** | 51.6 million |

`*` First-order phase screening estimate, not fixed-frequency qualification. Q5 final values use fixed-frequency roots. DOFs are simple flat-background estimates, not final defect/contact mesh counts or measured memory requirements.

At 600 kHz, using the more conservative cL × 350 µs distance for every mode, Q5 A0 phase bounds are about **5.04% at 2.5 mm** and **0.636% at 2.0 mm**. This prevents declaring the 2.5 mm configuration fully qualified solely from its 475 kHz result. Spectrally weighted errors, higher-mode content, defect scattering and receiver cancellation still need a combined budget. The table lists investigated resolutions, **not approved production meshes**.

## 5. Higher-order electromechanical adaptation and checks

`defect_high_order_reference.py` is a separate, bounded component backend. It generalizes field basis, extrusion discovery, consistent planar/thickness forms and complete shared-face contact to Q4/Q5. It reuses the existing constitutive contractions, sparse electrical equations, separated dielectric solve, exact regional/leaf mass inverse and coupled initialization. All three mechanical components and every electrical interior DOF remain. Geometry elevation reproduces the original Q2 map exactly; it does not silently fix the circle shape.

Checks passed:

- Q2 adaptation agrees with the retained Q2 implementation after physical-coordinate permutation.
- Q4/Q5 mechanical K/M and electrical coupling/dielectric blocks agree with independent 3-D Gauss assembly below 3 × 10⁻¹² relatively in the tests.
- Matrix-free tensor actions agree with assembled operators; rigid translations/rotations are retained.
- Top/bottom complete shared faces and transpose force transfer conserve mechanical work to roundoff.
- Coupled consistent-mass inverses and electrical solves agree with independent sparse factors.
- Independent **NGSolve** curved-sector elastic comparisons: stiffness discrepancies approximately **6.79 × 10⁻¹⁵ (Q4)** and **8.92 × 10⁻¹⁵ (Q5)**. This checks implementation at the same geometry/quadrature, not continuum accuracy.

### Actual-size PZT coupon results

The coupon uses the actual 3.5 mm PZT radius, 0.2 mm PZT thickness, 3.175 mm aluminum, archived NCE51 material, full interior electric potentials and an ideal open electrode. A finite, reflecting coupon is driven by prescribed Lamb displacements. Quarter symmetry extracts its voltage-producing field component; it is **not an outgoing-wave scattering model or a 350 µs transient proof**. SH conversion and nonsymmetric defect scattering cannot be qualified by this quarter coupon.

A 35 mm coupon with only one subdivision was badly unresolved/resonance-sensitive; its large discrepancies are retained as unsuccessful component evidence. It is not used to infer real full-plate voltage accuracy. A 12 mm coupon and independent h/p refinement give:

| kHz | Finest Q4 vs Q5 S0 voltage difference % | Finest Q4 vs Q5 A0 voltage difference % |
|---:|---:|---:|
| 50 | 0.7824 | 0.7242 |
| 100 | 0.7828 | 0.5700 |
| 150 | 0.7812 | 0.5303 |
| 200 | 0.6872 | 0.3218 |
| 250 | 0.6204 | 0.02769 |
| 300 | 0.7464 | 0.5812 |

The finest compared models have 12,135 and 22,818 mechanical DOFs. Q5 subdivision-1 versus subdivision-2 differences reach 0.8663%; therefore the finest model is **not an independently established 0.1% voltage reference**. These results support further higher-order qualification but do not close the overall voltage-error budget. Absolute differences, phases, charges, factor-storage estimates, initialization and solve times are archived.

### Curved quadrature is consequential

Using the old six-point Gauss rule indiscriminately for Q5 is unsafe. On one actual curved PZT sector, Q5 Gauss-6 versus Gauss-10 produces about **0.281% consistent-mass matrix difference** and **0.194% change in the first tested nonrigid natural frequencies**. Polynomial degree plus curved-map Jacobian degree must be considered; p+1 Gauss points need not integrate a curved consistent mass exactly.

Q5 Gauss-8 reduces the sector matrix discrepancies to about 8 × 10⁻⁷ relatively and the tested frequency discrepancy to about 1.64 × 10⁻⁶. On the **subdivided actual-size Q5 coupon**, Gauss-8 versus Gauss-10 voltage differences are at most about **1.54 × 10⁻¹⁰%**. The separate adapter uses adequate over-integration, not diagonal GLL mass. Production Q2/Gauss-6 remains unchanged.

## 6. Defect shape, transitions and unresolved scattering

The original eight quadratic circular arcs have a maximum radius error of about **10.87 µm** for the 15 mm defect radius, and a circular-area error of −0.07783%. The PZT's corresponding radius error is about 2.54 µm. Subdividing the same quadratic map does not remove that common geometry error. A separately sampled quartic circle reduces defect radial error to about 0.0226 µm; a quintic circle to about 0.00362 µm. These are analytical geometry comparisons, not silently substituted simulation geometries.

The shape approximation is a real shared limitation but does not explain the large measured pre-defect phase slope by itself. Local wall/floor singularities, thickness resolution, transition scattering and modal conversion can still add errors. The original atlas has conforming shared traces, but conformity and local matrix equality do not bound artificial scattering from an under-resolved transition.

No new isolated circular-defect scattering or long-distance finite-domain transient is claimed. Before approving a new mesh pair, require independent outgoing-wave/component references with the actual 30 mm / 1.50 mm recess, adequate remaining-thickness resolution, actual PZT contacts, and matched physical probes. Both total and defect-induced responses must be checked when valid paired intact references exist. A matched pair of inaccurate solutions is not an accuracy reference.

## 7. Temporal accuracy and corrected arrivals

For the archived homogeneous fourth-order recurrence, the frequency-domain update has B = (ωH)² − (ωH)⁴/12 and numerical phase θ = 2 asin(√B/2). High-precision evaluation over 58,800 steps gives accumulated phase errors approximately:

| Frequency | Scalar accumulated phase error, rad | Unit-phasor error bound % |
|---:|---:|---:|
| 300 kHz | 1.45 × 10⁻⁸ | 1.45 × 10⁻⁶ |
| 420 kHz | 7.81 × 10⁻⁸ | 7.81 × 10⁻⁶ |
| 600 kHz | 4.65 × 10⁻⁷ | 4.65 × 10⁻⁵ |

This is compelling evidence against **low-band scalar temporal dispersion** as the main explanation for tens of degrees of phase mismatch. It does not certify source startup, every high-frequency PZT mode or a redesigned mesh's stability. New mesh fingerprints require fresh valid stability limits. No acceptable time step is automatically halved; the previous theoretical-cutoff policy is unchanged.

`dispersion.py` previously rejected f·d/cT > 0.25. The arrival search requests 0.6–1.4 times the carrier, so 200 kHz and higher could fail even though their center frequencies were otherwise supported. The validated fundamental range is now through **0.49**, below the first higher-mode cutoff. Pole-free traction determinants, root-uniqueness checks and safe edge derivatives remain. Independent consistent SAFE wavenumber and group-speed checks cover the extension.

All existing recordings were reprocessed without changing their signals or picker rules. The corrected default helper agrees with the independent research-profile timing reference. A0 timing errors remain 0.816%, 0.759%, 1.968%, 1.182%, 48.624%, 0% from 50 to 300 kHz; only the first three are localized reliably. Full S0/A0 values and reliability flags are in the CSV.

The old S0 0% entries at 50/100/150 kHz came from identical **unreliable boundary picks**, not demonstrated exact physical arrivals. At 300 kHz the S0 picks both land at 48 µs on the 0.2 µs grid; that localized 0% is limited by sampling and unverified mode identity. The A0 0% there is unreliable. No uncertain result becomes a convergence pass because the analytical range was extended.

## 8. Compatibility, cost and release gate

The historical 0.10–0.12% Q4/Q5 intact-plate results used a different thickness, mechanical source/readout, narrower excitation and GLL diagonal mass. They are useful evidence for higher-order propagation, **not interchangeable references for this coupled consistent-mass voltage experiment**.

The present optimized full-plate path is explicitly Q2-specific in mesh discovery, contact face layout, auxiliary tensor mass axes, regular stencils and some resource contracts. A Q5 flag cannot be passed through it safely. Generic consistent tensor actions and electrical solves transfer algebraically; Q2-specific GPU stencils and mass-background assumptions require separately tested high-order adapters. No existing optimization was disabled or overwritten to conceal this incompatibility.

The higher-order flat-grid DOF estimates in section 4 also invalidate the old Q2 timing forecasts. For orientation, an assembled 3-D Q5 elastic CSR model with approximately 1,029 scalar entries per vector row and 12 bytes per stored entry would require roughly **408 GB at 33.1 million DOFs** or **638 GB at 51.6 million DOFs**, before factors and staging. This is a rough structured-support estimate, not measured allocation; it demonstrates why unrestricted full sparse assembly is unsuitable for the 251 GB host. A scalable matrix-free/partially assembled backend retaining exact consistent mass is needed. No H100 runtime or final memory-fit claim is defensible from the current component timings.

Required release gates:

1. Qualify actual widths, degree, thickness and geometry over the measured signal spectrum using fixed-frequency phase accumulation over realistic paths.
2. Establish an independent sufficiently accurate actual-geometry contact/voltage reference, including charge cancellation and total/defect-induced responses.
3. Complete representative circular-recess scattering and transition checks, including SH and higher/evanescent content where relevant.
4. Adapt and independently verify scalable Q4/Q5 coupled GPU stiffness/mass/contact operators without reverting to GLL diagonal mass or disabling existing exact optimizations.
5. Perform per-mesh assembly-only resource and stability preflight; do not reuse Q2 certificates for new polynomial spaces.
6. Only then select exactly two fixed-physics mesh configurations and seal an inactive manual-launch package. Retain 350 µs, all six frequencies, original metrics and 1% acceptance; no automatic extra plate runs.

**Current status: gates are not all satisfied. No approved new production meshes, no corrected RunPod launch package, and no plate run has been started.**

## 9. Verification, reproducibility and preservation

The final targeted local suite passed **53 tests** (see test receipt). Native NGSolve comparisons, small harmonic coupons, periodic eigenproblems and analytical calculations are the only numerical experiments added. Tests did not run full-plate or shortened full-plate simulations.

`reference-preservation-sha256.json` records raw SHA-256 and LF-normalized SHA-256 against base `988b78c` for **702 pre-existing files** in `traxis`, `examples` and `configs`, excluding the intentionally corrected `traxis/dispersion.py`. All 702 raw file contents are identical. Git diff shows the intentional analytical helper/test correction and added separate research files; integration, physical model, scheduler, stability screening, GPU reference code and original configurations are unchanged.

Component-only commands, from this worktree with the project's Python environment:

```powershell
python -m examples.defect_spatial_dispersion_study --mode screen --output outputs/spatial-accuracy/new-axis-screen
python -m examples.defect_spatial_dispersion_study --mode thickness --output outputs/spatial-accuracy/new-thickness-screen
python -m examples.defect_spatial_dispersion_study --mode angles --cases Q5-2.5mm-z5 Q5-2mm-z5 --output outputs/spatial-accuracy/new-angular-study
python -m examples.defect_high_order_component_audit --halfwidth-mm 6 --orders 4 5 --subdivisions 2 --output outputs/spatial-accuracy/new-coupon
```

These deliberately build component/reference models only. Existing output directories are protected; angular study resumption is explicit. The actual archived waveform reprocessing uses `examples.defect_spatial_arrival_audit --run <original-results> --output <fresh-analysis-folder>`. The scientific evidence archive is generated by `examples.defect_spatial_summary`. No command here launches a plate or connects to a remote host.

## Research basis

- [Willberg et al., CMAME (2012), doi:10.1016/j.cma.2012.06.011](https://www.sciencedirect.com/science/article/abs/pii/S0045782512001995): higher-order Lamb-wave elements, separate in-plane/thickness resolution and numerical dispersion. The paper supports the investigation method; it does not certify these meshes.
- [Ainsworth, Discrete dispersion relation for hp finite elements](https://api.newton.ac.uk/website/v0/events/preprints/NI03005): phase error and high-order wave discretization. Qualification here uses accumulated phase rather than a generic elements-per-wavelength rule.
- [Galán-Pinilla et al., Applied Sciences (2023), doi:10.3390/app13031706](https://www.mdpi.com/2076-3417/13/3/1706): independent analytical and numerical Lamb-wave dispersion comparisons.
- [COMSOL official wave-resolution guidance](https://doc.comsol.com/6.4/doc/com.comsol.help.aco/aco_ug_pressure.05.137.html): phase-resolving requirements differ from amplitude-only resolution. Its acoustic rules are contextual guidance, not substituted elastodynamic acceptance thresholds.

All figures use archived simulation measurements or explicitly identified component calculations. No experimental validation, full-plate accuracy pass, fitted phase repair or H100 performance measurement is implied.
