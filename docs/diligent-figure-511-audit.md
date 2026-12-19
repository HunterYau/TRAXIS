# Diligent Figure 5.11 audit

December 18, 2026 · TRAXIS dataset scattering research · comparison checkpoint based on `293c31ac5f2ad576986b892882d0e15253953915`

The printed horizontal axis says **0 to 3**. The FE data positions strongly support an underlying **0.5 to 3** plot scale. Applying that inferred scale cuts the 72 mm cached FE comparison's absolute RMSE from **0.05086 to 0.02716** in reflection amplitude ratio. Passes rise from **2 to 6 of 11 judged points**. The single-EMAT comparison also improves, from **2 to 4 of 15 judged points**, when the same scale is applied to the circles and the original geometry and normalization are held fixed. Both benchmarks still fail. The FE reconstruction is supported by common frequencies across diameters, independently of TRAXIS amplitudes. The individual experimental marker assignments remain unresolved.

This audit used existing caches and output records. It did not solve any new plate or scattering systems, replace the old digitization or reports, change the solver, or alter acceptance criteria. The numbers under the inferred scale are interpolated diagnostics. They do not replace the original results or pass the dataset table gate.

## 1. What the PDF actually shows

The source is printed p. 99, PDF page 118. Inspect the two bottom endpoint labels, the caption, and the preceding bandwidth statement on p. 98. The label at the left is a genuine **0** placed under the frame, distinct from the 0 at the bottom of the vertical axis. It is visible in a 230 dpi render and independently extractable as a text glyph. The lower label centers are at x = 232.646 and 424.372 PDF points. The rectangle spans x = 232.716 to 425.089 and y = 404.661 to 564.132 PDF points. The vertical endpoints are 0 and 0.22. Replacing the horizontal zero with 0.5 is a reconstruction of the likely plotting scale, not a transcription correction to a printed 0.5. [Diligent thesis, pp. 98–99](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=118)

An independent PDF vector read used pdfplumber rather than the original PyMuPDF marker classifier. It re-extracted all 18 experimental circle centers. The largest coordinate difference from the saved table was 0.000049 in printed D/λ and 0.0000048 in reflection ratio. It also traced the seven connected FE polylines directly from filled PDF paths. All 82 previously extracted FE markers matched nearby vertices within 0.0032 in D/λ and 0.00027 in ratio. These bounds compare two extraction procedures. They do not replace the original conservative digitization allowances used for judging.

The 66 mm series has only five saved visible markers, but its connecting trace contains 15 vertices. The boxed-plus series has 14 trace vertices versus 13 saved markers. A line vertex need not be a sampled frequency or a separately drawn marker. The extra vertices are retained as geometry evidence and excluded from the counts. The upper boxed-plus legend entry says 72 mm, as does the down-triangle entry. The thesis caption and later journal caption both identify boxed-plus as **57 mm** and the down triangle as **72 mm**. The existing digitization already used those identities. This audit found no reason to change them. [Later article, Fig. 16](https://doi.org/10.1121/1.2074947)

## 2. Inferring the horizontal scale without matching amplitudes

The thesis gives an FE spectral comparison bandwidth of 500–1000 kHz·mm, which is 100–200 kHz for its 5 mm FE plate. The 150 kHz FE burst in section 5.2 is the **excitation center**, not the only spectral frequency analyzed. The FE plot uses hole diameter divided by **S0 phase wavelength**, `x = D k_S0/(2π)`. At fixed frequency that quantity is proportional to D, with zero intercept. The six full visible series' leading line vertices regress to `x_printed ≈ 0.021982 D_mm − 0.59886`. The scale `x_inferred = 0.5 + (5/6) x_printed` removes the inferred leading intercept, giving about 0.00095, while keeping the right endpoint at 3. This uses only horizontal positions and diameters. Neither simulated nor published amplitudes were used to select the transform.

| FE diameter | Literal labels, frequency span (kHz) | Inferred scale, frequency span (kHz) |
|---:|---:|---:|
| 30 mm | 10.95–131.31 | 99.16–197.45 |
| 36 mm | 29.11–149.12 | 99.24–197.56 |
| 50 mm | 54.38–173.76 | 99.24–197.64 |
| 57 mm | 62.25–181.34 | 99.17–197.55 |
| 60 mm | 65.12–184.22 | 99.19–197.67 |
| 66 mm | 81.99–181.77 | 109.10–191.73, five recovered markers |
| 72 mm | 74.12–192.98 | 99.20–197.77 |

The six well-recovered series also align repeatedly near 109, 119, 129, 139, 149, 158, 168, 178 and 188 kHz. The narrow spread across diameters is the strongest evidence for the inferred scale. The exact original sample grid is still unknown. The thesis describes ten FE frequency measurements, whereas the digitized points and polyline vertices include additional off-grid positions and show about eleven recurring bands. The 99 and 198 kHz endpoints are close to, but not exactly at, 100 and 200 kHz. Rounded bandwidth descriptions, historical wavenumbers, displayed/interpolated vertices or source-figure construction could contribute. None of the points was snapped to a preferred frequency.

![FE frequencies reconstructed under the two horizontal calibrations](research-results/diligent-figure-audit/frequency-mapping.png)

## 3. Wavelength, geometry and reflection quantity

- **Wavelength verified.** An independent pole-free S0 Rayleigh–Lamb calculation, with a full plate thickness of 5 mm for FE or 3 mm for the EMAT tests, agrees with the existing wavenumber solver to at most `2.72e-13` relative at the checked frequencies. Material inputs were the thesis values used by TRAXIS, E = 70.75 GPa, ν = 0.33 and ρ = 2700 kg/m³. In the 5 mm plate, phase wavelengths at 100/150/200 kHz are 54.037/35.854/26.690 mm. At 200 kHz the phase speed is 5338 m/s and the group speed is 5150 m/s. Using group speed would shorten the wavelength by about 3.5% there. The existing spectral comparison correctly uses phase wavelength. Group speed is appropriate for constructing the historical time gates. [Thesis, Table 2.1 and chapter 5](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=107)
- **Reflection quantity verified.** Figure 5.11 compares the magnitude of the spectrum of the full reflected S0 signal divided by the input S0 spectrum. That ratio is linear amplitude, not squared power, the peak Hilbert-envelope ratio, leading-edge-only reflection, or PZT voltage. The peak-envelope method is used in the nearby time-trace and distance illustrations. Leading/trailing and secondary echoes interfere coherently in the spectral quantity. The cached `T_{n,S0←S0}` entries were coherently summed before taking the absolute value. The cylindrical source expansion and its radial derivative were checked independently against the direct incident Hankel expression, with worst relative difference `1.83e-12` at the checked frequencies. [Thesis, pp. 97–99](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=116)
- **FE geometry has genuine ambiguities.** Section 5.2 uses a radially prescribed circular source, 5 mm plate, two thickness elements, nominal 1.5 mm in-plane bricks, removed-element staircase holes, symmetry, and axial mid-thickness displacement to reject A0. Figure 5.11's discussion gives a 900 mm incident FE leg and 425 mm receiver-to-hole distance. The later source-scaling example gives a 120 mm source circle with 960 mm from its rim to the defect edge. The archived comparison used 1020 mm from source center to defect edge, based on adding the 60 mm radius, with receiver 425 mm from the leading edge. The 350 mm location in Fig. 5.8(a) is an example trace for the 50 mm hole, not proof of the Figure 5.11 receiver location. The audit keeps 1020/425 for the isolated axis change, then reports the text-supported 900 or 960 mm leg as sensitivities. Holding the edge/center reference explicit matters to the cylindrical spreading calculation. [Thesis, pp. 89–91, 97–99, 102–103](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=108)
- **Experimental geometry is not the FE geometry.** The 3 mm plate was 1 m square and used single EMATs. For D30/D40/D50 respectively, the written source-to-leading-edge distances are 140/130/125 mm and source-to-receiver spacings are 250/300/300 mm on the source side of the hole. The receiver-to-leading-edge distances are therefore 390/430/425 mm. These setups and the separate five excitation frequencies in section 5.3.1 are distinct from the phased-array experiment and the FE source geometry. The Figure 5.11 paragraph's generic 125/425 statement describes the 50 mm setup more closely than all three experiments. [Thesis, pp. 94–95](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=113)
- **Experimental normalization remains partly undocumented.** The paper and thesis describe adjusting experimental incident beam spreading to the FE reference using the decay curve. No reproducible per-point equation, EMAT receive transfer calibration or raw trace is supplied in Figure 5.11. The historic TRAXIS amplitude factor is `sqrt((1.020−0.425)/1.020) sqrt(d_e/d_r)` with `d_r` the source-to-experimental-receiver distance. It approximates both incident spreading ratios referenced to the monitor. The literal one-leg `sqrt(d_e/0.900)` and a two-leg Hankel correction using 900/425 mm were tested independently as alternative interpretations, not fitted parameters. The latter uses actual hole-center radii and the direct source-to-receiver leg. Neither is declared the authors' exact procedure. [Diligent and Lowe (2005), Fig. 16 discussion](https://doi.org/10.1121/1.2074947)
- **The experimental marker identity is unverified.** The thesis lists 450/570/660/810/1020 kHz·mm for the 3 mm plate, i.e. 150/190/220/270/340 kHz, and three diameters. That gives 15 nominal combinations, yet the plot has 18 unlabelled circles. A one-to-one comparison of horizontal positions against those 15 combinations found median absolute D/λ offsets 0.0446 on the printed scale and 0.0958 on the inferred scale. Even the closer result is much larger than digitizer precision. This is a reason for more caution interpreting the EMAT remap than the FE remap. The historical any-covering-diameter rule remains in place and the best-match amplitude is only a descriptive statistic, not a verified assignment.

## 4. Cached original versus inferred-scale results

The replay used the existing D30/D40/D50 experiment scattering caches and D72 FE cache, with 301/303/304 and 176 frequencies respectively. The archived FE cache holds orders 0–17 and covers 20–200 kHz. Additional pre-existing exact frequencies reproduce the archived scores: worst absolute replay difference in R was `1.12e-10` FE and `9.16e-11` experiment. Corrected frequencies were evaluated by interpolating the real and imaginary components of the complex scattering coefficients and evaluating the Hankel factors at the target frequency. There was no extrapolation. The historical FE digitization floor and per-point `max(5%, published FE scatter)` tolerance apply unchanged to each original marker; the scatter estimate at corresponding points is invariant to a common affine x transform. The experimental limit remains 15%, with 0.023 digitizing floor and the historical any-covering-diameter rule.

| Comparison | Pass / fail / inconclusive | RMSE in R | MAE in R | Median absolute relative error |
|---|---:|---:|---:|---:|
| FE D72, printed-axis replay | 2 / 9 / 2 | 0.05086 | 0.04144 | 43.98% |
| FE D72, inferred axis | 6 / 5 / 2 | 0.02716 | 0.02282 | 20.98% |
| EMAT experiment, printed-axis replay | 2 / 13 / 3 | 0.03785 | 0.03104 | 44.99% |
| EMAT experiment, inferred axis | 4 / 11 / 3 | 0.02863 | 0.02318 | 32.55% |
| Earlier time-domain experiment, printed-axis replay | 3 / 12 / 3 | 0.03749 | 0.03085 | 46.10% |
| Earlier time-domain experiment, inferred axis | 5 / 10 / 3 | 0.02878 | 0.02308 | 33.05% |

RMSE, MAE and relative medians use judged points only. For the EMAT comparison they use the closest amplitude among the *already permitted* covering diameter curves. The all-candidate rows remain available, and the closest value can correspond to a different candidate when the horizontal scale changes. It is not a fitted geometry choice. In the independent archive reprocessing of Stage 1 FE, the original 38 digitizing-inconclusive, 37 domain-inconclusive and seven out-of-band results become 44 digitizing-inconclusive and 38 domain-inconclusive. No Stage 1 FE point becomes judgeable under the original 5% and domain checks.

![Diligent D72 FE values against the same TRAXIS cache with the two frequency mappings](research-results/diligent-figure-audit/fe-d72-comparison.png)

![EMAT markers and TRAXIS curves, with no fixed diameter assignment for the circles](research-results/diligent-figure-audit/experiment-comparison.png)

### The 72 mm FE points

| Printed-map kHz | Inferred kHz | Diligent R | TRAXIS old R | TRAXIS inferred R | Old → inferred |
|---:|---:|---:|---:|---:|---|
| 74.12 | 99.20 | 0.12227 | 0.03781 | 0.09486 | FAIL → PASS |
| 76.56 | 101.22 | 0.12321 | 0.03408 | 0.09736 | FAIL → PASS |
| 86.10 | 109.13 | 0.09586 | 0.04643 | 0.08187 | FAIL → PASS |
| 98.05 | 119.04 | 0.02548 | 0.09049 | 0.02998 | FAIL → PASS |
| 109.88 | 128.85 | 0.07887 | 0.07827 | 0.09969 | PASS → PASS |
| 121.77 | 138.70 | 0.10557 | 0.05914 | 0.06482 | FAIL → FAIL |
| 133.77 | 148.64 | 0.07486 | 0.08927 | 0.05191 | FAIL → FAIL |
| 145.63 | 158.48 | 0.04312 | 0.04961 | 0.04098 | PASS → PASS |
| 157.37 | 168.21 | 0.10127 | 0.04355 | 0.08158 | FAIL → FAIL |
| 169.29 | 178.10 | 0.11952 | 0.09220 | 0.10323 | FAIL → FAIL |
| 181.06 | 187.86 | 0.07654 | 0.09141 | 0.01994 | FAIL → FAIL |
| 188.21 | 193.80 | 0.02026 | 0.01541 | 0.06750 | Inconclusive in both |
| 192.98 | 197.77 | 0.03426 | 0.05796 | 0.10081 | Inconclusive in both |

The five remapped judged failures have signed errors −38.60%, −30.65%, −19.44%, −13.63% and −73.95%. With a ±1 kHz sensitivity interval around 187.86 kHz the cache yields R = 0.00884–0.03396, still far below the digitized 0.07654. The difference at this destructive-interference trough is not removed by a small positioning uncertainty. This interval is a sensitivity test and does not broaden the acceptance criterion.

### Individual effects, each relative to the axis-only result

| Change | Effect |
|---|---|
| FE linear → shape-preserving cubic complex interpolation | Max absolute ΔR 0.000245. Identical 6/5/2 verdicts. Withholding legacy exact bins gave max absolute ΔR 0.000324 for linear and 0.000074 for cubic. |
| FE first → second fitting annulus | Max absolute ΔR 0.000000046. Identical verdicts. |
| FE drop the final three angular orders | Max absolute ΔR 0.00000056. Identical verdicts. |
| FE source leg 1020 → 900 mm, same receiver | Max absolute ΔR 0.00522 (up to about 6.3% relative). RMSE 0.02944. Identical verdicts. |
| FE source leg 1020 → 960 mm, same receiver | Max absolute ΔR 0.00242 (about 2.9% relative). RMSE 0.02818. Identical verdicts. |
| FE receiver leg 425 → 350 mm, same source | Max absolute ΔR 0.01666. RMSE 0.02296 and 7/4/2. Kept as an illustrative sensitivity because the shorter distance belongs to a different figure/example. |
| EMAT nominal normalization → 900/425 mm exact Hankel two-leg | RMSE 0.02801 and 4/11/3, using the same marker locations and acceptance thresholds. |
| EMAT nominal normalization → text-motivated incident-only square-root scale | RMSE 0.04018 and 2/13/3. The text does not fully specify the denominator reference change, so this is a sensitivity. |

## 5. What the saved time traces add

The archived Stage 1 Cartesian D72 calculation supplies a complete signal but has reflections from its truncated domain. Reconstructing the original five-cycle Hann bursts from the stored impulse records and moving the reflection-gate end by one carrier period either way changes R materially at some frequencies. At 119.04 kHz, for example, the defect record gives R = 0.113–0.134 across this gate test and the *healthy* record contributes a reflection-window spectrum of about 0.054 relative to its incident spectrum. At 109.13 kHz that healthy background reaches 0.150. The healthy probe was selected at the closest saved offset, 0.600 m versus approximately 0.595 m in the defect record, so this is a contamination diagnostic rather than a matched subtraction. Different healthy and defect time steps also preclude treating those raw traces as same-mesh, same-step D−H.

At 187.86 kHz, the archived Cartesian R is 0.0283–0.0307 for the gate variation, the circular result is 0.01994, and the published FE digitization is 0.07654. Two different TRAXIS approaches predict a low response there. The Cartesian variant has a healthy reflection-gate background of 0.0051 and retains its domain caveat. Its low value remains useful qualitative evidence that changing the gate by one cycle does not account for the full discrepancy. At 168 and 178 kHz the gated Cartesian results happen to be closer to Diligent than the circular solution; background is present and this cannot certify those rows.

For the 43 corrected experimental candidate combinations using the same archived meshes, the largest change when moving the reflection gate end by one period in either direction was about 0.00303 in normalized R across the three windows. Switching between the top-surface and top/bottom-average axial channels changed normalized R by at most 0.000172. The time-domain versus frequency-domain normalized predictions differ by up to 0.01097. That difference combines domain, local mesh, source/monitoring and time-processing effects. It cannot be assigned to just one of those factors. The envelope values are saved for comparison of definitions only.

![Archived FE-like run, gate sensitivity, and healthy contamination](research-results/diligent-figure-audit/archived-gate-check.png)

## 6. Attribution and next checks

**Confirmed comparison problem.** Treating the printed labels literally gives a frequency assignment that is incompatible with both the stated FE bandwidth and the cross-diameter patterns. The inferred 0.5–3 scale explains the largest demonstrable systematic contribution identified here. It roughly halves the FE RMSE and removes the spectacular +255% point. Because no original figure file or author table is available, it remains inferred and should be recorded as such. On the experiment side the same transformation is much less independently constrained. The original qualifications stand.

**Confirmed differences in model and measurement.** Diligent's FE uses a staircase recess in a low-order, two-through-thickness mesh and a prescribed source circle with an opening. TRAXIS's frequency cache uses a smooth ideal circle, a Q5 harmonic mesh and a point-source representation outside the source region. Under a pure single outgoing S0 branch the exterior Hankel amplitude scale cancels in the reflection ratio, but finite source boundary returns, residual modes and the exact measurement window need not cancel. The EMAT has an unknown frequency-dependent effective aperture, directionality and calibration and cannot be treated as a scalar PZT readout. The published experiment plots beam-spread-normalized spectral amplitudes affected by machining and measurement details. No reliable experimental per-hole marker mapping or raw FE/EMAT amplitude/phase record was found in the thesis or later article.

**Plausible residual sources.** Sharp-recess spatial errors are already demonstrated elsewhere in TRAXIS, but the available corner refinements are for different shapes and cannot supply a quantitative correction to this D72 benchmark. Diligent explicitly reports staircase-mesh scatter. A shift in effective shape or phase delay through the locally thinned floor can move a cancellation minimum substantially. The old time-domain frames are demonstrably contaminated. The circular frequency cache passes the small annulus/truncation sensitivity checks, which constrains those specific explanations but does not certify local corner convergence or the old model geometry. The present evidence does not assign the remaining errors primarily to either solver.

**Next work, in order.**

1. Obtain the original Figure 5.11/16 tabulation or figure-generation data if possible. Ask for wavelength convention, point metadata, beam-spreading normalization, actual FE source/receiver geometry, and spectral gate lengths. This has the highest information gain and requires zero new solves. The journal text provides corroboration for the spectral ratio and geometry ambiguity. An independently rendered copy of the journal figure was unavailable in this audit, so the visual-axis finding is from the original thesis.
2. If exact original frequencies are confirmed and exact sampling is needed, solve only the D72 missing target frequencies using the existing order set and same geometry in a separate cache. The measured original D72 workload was 387 s wall for 176 bins, 18 orders and both fields, at 72,303 DOFs. Scaling 13 bins alone gives about 29 seconds of the old workload; with repeated order assembly, factor analysis and setup, plan **1–3 minutes local CPU**. This is a projection. Interpolation is already too small to explain the discrepancy, so do this only if exact samples are needed for a formal benchmark.
3. To distinguish corner resolution from benchmark geometry, a targeted **three-to-five frequency** D72 converged-sharp component check near 139, 149, 168, 178 and 188 kHz could compare the nominal cache with an independently refined radial/thickness corner mesh, with coherent coefficients and the same far receiver. Existing refined order pilots took about 68 seconds for 202 bins on smaller problems. Because the larger geometry and fill-in are unmeasured, budget **3–10 minutes local CPU for a staged first refinement**, check memory and a single-order pilot before the rest, and re-estimate for any second level. Tests against a staircase geometry would require reconstructing the historical element retention mask and receiver and should come after the source metadata. Neither is required to finish this audit.

## 7. Reproduce and locate the evidence

From the dataset worktree, using a Python environment with the packages in the script docstring:

```powershell
python -m examples.audit_diligent_fig511 --thesis 'E:/TRAXIS Project Outputs/validation-literature/sources/diligent_thesis.pdf' --stage1-raw 'E:/TRAXIS Project Outputs/validation-literature/diligent' --out 'outputs/diligent-figure-audit-replay'
```

- [Audit driver](../examples/audit_diligent_fig511.py)
- [Audit JSON](research-results/diligent-figure-audit/audit.json), retaining the thesis hash, vector extraction, all rates and candidates, interpolation and sensitivity checks, cache metadata and archived waveform diagnostics.
- [Comparison CSV](research-results/diligent-figure-audit/comparisons.csv). An experimental marker's verdict is repeated for its candidate rows and applies to the marker, not every candidate independently.
- Four graphs in `docs/research-results/diligent-figure-audit/`, embedded above.
- Original evidence remains in [Phase 1 report](validation-literature-stage1-diligent.md), [FE follow-up](validation-literature-stage1-diligent-fe.md), [old digitization](research-results/validation-literature/digitised/diligent2003_fig5_11.json), and [amendment 6 results](dataset-step2-amendment6-run.md).

This commit is an isolated audit checkpoint. The inferred plot scale and alternative normalization assumptions merit review before downstream adoption. The pre-audit state is the parent commit, `293c31a`.
