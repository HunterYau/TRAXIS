# Diligent Figure 5.11 — reconstructing the sampling grid

Local research checkpoint based on `9df354e` • TRAXIS • December 2026

**The most likely intended FE labels are 100 through 200 kHz in 10 kHz increments, with additional points near turning points on an approximately 2 kHz grid.** For the 72 mm hole the two extras map to 102 and 196 kHz. The exact FFT sampling clock remains unknown. No tested frequency interpretation resolves the disagreement. The proposed nominal labels exchange a failure near 170 kHz for one near 120 kHz. They give six passes, five failures and two inconclusive points. The reflection-ratio RMSE increases from 0.02716 to 0.02883.

The largest remaining discrepancy is a difference in the frequency dependence of destructive interference. The TRAXIS circular model has a deep minimum near 189.1 kHz. Diligent’s curve is still high at the point most likely labeled 190 kHz, and reaches its next plotted low near 196 kHz. Differences in recess shape, relative phase through the remaining floor and secondary reflections deserve priority over another change to the frequency axis. The published plot does not establish which implementation better represents a physical hole.

## 1. What the sources establish

The 2003 thesis describes a 5 mm aluminum FE plate, 50% recess depth, a circular radial excitation and five cycles centered on 150 kHz. The frequency-thickness band 500–1000 kHz·mm corresponds to 100–200 kHz for this plate. The paper specifies a Hann window for the FE pulse. This gives a 33.333 µs input duration. Both texts refer to ten FE measurements. Neither source supplies a bin-by-bin list for this figure, the acquisition sampling interval, the FFT size, the amount of zero padding or the exact gate endpoints. The 450 µs horizontal extent in thesis Fig. 5.8(a) belongs to an example 50 mm record. [Diligent, thesis, pp. 88–91](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=107) · [Thesis, pp. 97–99](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=116) · [Diligent & Lowe, JASA 118, 2869–2879, sections II.B and V, Fig. 16](https://doi.org/10.1121/1.2074947)

The plotted quantity is a linear displacement amplitude ratio, R = |spectrum of the complete reflected S0 packet| / |incident spectrum at the same frequency|. This includes interference between echoes. The nearby leading-edge envelope measurement, plane-wave benchmark and EMAT experiment answer different questions. The thesis describes a mid-plane axial FE readout. The paper refers back to adding the two surface displacement signals to remove A0. These agree in symmetry selection for ideal S0 and A0, while residual modes and processing can differ. The stated monitor sequence begins 150 mm from the hole with 12 mm spacing. The closest position on that sequence to the text's 425 mm is 426 mm. That small inconsistency is tested below. [Thesis, chapter 5](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=110) · [Journal article, pp. 2871–2872 and 2876–2877](https://doi.org/10.1121/1.2074947)

### Prior evidence retained

| Previous work | What it established for this investigation |
|---|---|
| [Stage 1](validation-literature-stage1-diligent.md) and [domain follow-up](validation-literature-stage1-diligent-fe.md) | The Cartesian model supplied impulse histories. Its FE geometry had appreciable frame returns, so none of its 82 FE markers qualified for a verdict. The separate experiment had 3 passes, 12 failures, 3 inconclusive. The half-model symmetry check passed. |
| [Trimmed table comparison](dataset-step2-amendment6-run.md) | Only the 72 mm case has a matching 5 mm plate frequency-domain cache among the seven FE diameters. The printed-axis comparison gave 2/9/2. The experimental caches have a different thickness. The separate solver comparison and dataset gate remain unresolved. |
| [Axis audit at a11460a](diligent-figure-511-audit.md) | The PDF actually prints 0–3. The inferred 0.5–3 scale produced 6/5/2 against FE and 4/11/3 against the experiment. The previous raw time check changed the burst center with the measurement frequency. |
| [Sharp-corner study at 9df354e](diligent-d72-sharp-refinement.md) | All five meshes retained 3 passes and 5 failures on the selected eight rows. At 187.86 kHz the exact nominal and fine results were 0.019945 and 0.017646. Axis clamp, radial fitting, dispersion correction and outer layer effects were small there. A 70.5 mm circular sensitivity raised R to 0.07169 but lost all passing controls. |

The present analysis reads archived data only. The sharp-corner study covered a selected subset. All main comparisons here use the 13 original D72 markers. No result from a different diameter, a depth variant or a rounded hole enters the scores.

## 2. Reconstructing the horizontal axis independently

I re-read the thick vector segments from thesis PDF page 118, taking each cap’s horizontal midpoint and averaging adjoining endpoints. The extraction uses the horizontal coordinates only. Each diameter’s trace was matched to the earlier digitization by x. The caption identifies the boxed-plus series as 57 mm even though the in-figure legend repeats 72 mm. The journal caption corroborates this assignment. The 93 trace vertices include 82 separately digitized FE markers. Ten extra trace-only vertices belong to 66 mm and one to 57 mm. Treating every vertex as a separately verified measurement would overstate the evidence. [Thesis, Fig. 5.11](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=118) · [Published figure caption](https://doi.org/10.1121/1.2074947)

1. Normalize each series from its first to last plotted position. For each candidate count from 8 to 14, measure the horizontal distance from each ideal equally spaced position to the nearest observed vertex. Eleven gives an RMS distance of **0.227% of the span** across seven diameters, versus **2.443%** for ten including both endpoints. The worst distance for eleven is 0.512%. Smaller in-between steps account for the extra vertices.
2. For each common position, fit frame fraction u against diameter D in mm, using u = aD + b. At fixed frequency, D/λ must vanish at D = 0. The average intercept is about −0.200. With right edge 3, the inferred left edge is −3b/(1−b) = **0.499746**. Leaving out any one diameter gives approximately 0.49969–0.49979. This recovers the same scale as the earlier audit independently of R. It cannot establish absolute scale without the right-end anchor.
3. Between each pair of common positions, express extra x values as fractions of that local gap. The coarsest subdivision locating every extra point to within 3% of the gap has **five parts**. Worst residual is 1.323% of a gap, about 0.132 kHz on a 10 kHz interval. The RMS is about 0.071 kHz. Two, three and four subdivisions have worst residuals of 20.7%, 14.0% and 11.0%. Finer multiples remain possible.
4. Anchor the shared endpoints to the reported bandwidth. Only after assigning all positions did I examine the ordinate sequence. **All 16 extras are local extrema of the connected PDF traces**, eight highs and eight lows. Thirteen extras have separate markers. Some changes, including the small 102 kHz peak, are within digitization uncertainty. Their presence as drawn vertices is stronger evidence than their physical significance.

| Diameter, mm | Trace vertices | Separate markers | Additional nominal kHz and drawn turning points |
|---:|---:|---:|---|
| 30 | 12 | 12 | 106 low |
| 36 | 12 | 12 | 166 low |
| 50 | 13 | 13 | 114 low, 156 high |
| 57 | 14 | 13 | 106 low†, 156 low, 176 high |
| 60 | 14 | 14 | 126 high, 146 low, 166 high |
| 66 | 15 | 5 | 116 high†, 132 low†, 146 high, 194 high |
| 72 | 13 | 13 | 102 high, 196 low |

A dagger denotes a trace-only extra. The eleven common positions give ten **intervals**. Selecting additional extrema from a more finely sampled spectrum would explain the varying counts. Whether the authors counted intervals, summarized the procedure loosely, or used plotting software to add points remains unknown.

![Frequency assignments and the independent Figure 4.9 control](research-results/diligent-frequency-grid/position-evidence.png)

### External check within the thesis

Figure 4.9 explicitly gives 90, 95, 100, 105 and 110 kHz for a separate plane-wave study. Both its panels have a 0–3 axis. I read 80 x positions from eight diameters per panel, using the listed thicknesses of 7.5 and 5 mm. Only the relation between frequency and plotted wavelength transfers to Fig. 5.11. The reflection amplitudes and source geometry do not enter this check. [Thesis, p. 78, Fig. 4.9](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=97)

| Stated kHz | Mean kHz recovered from Fig. 4.9(a), 7.5 mm | Mean kHz recovered from Fig. 4.9(b), 5 mm |
|---:|---:|---:|
| 90 | 89.198 | 89.305 |
| 95 | 94.155 | 94.251 |
| 100 | 99.065 | 99.203 |
| 105 | 104.119 | 104.149 |
| 110 | 108.960 | 109.146 |

The Rayleigh–Lamb inversion uses the earlier independent solver with 70.75 GPa, Poisson ratio 0.33 and density 2700 kg/m³. The 5 mm 100 kHz position reads **99.203 kHz** in Fig. 4.9 and **99.231 kHz** across Fig. 5.11. The 7.5 mm 100 kHz label is equivalent to 150 kHz on 5 mm by frequency-thickness scaling. Its inversion gives **148.60 kHz**, matching **148.61 kHz** across Fig. 5.11. Interpolating the Fig. 4.9 relation in frequency-thickness over its coverage recovers the seven shared 100–160 kHz labels to within **0.066 kHz** on average across diameters at each position. Above 165 kHz equivalent there is no such independent anchor. These comparisons strongly favor round nominal labels. A shared velocity or axis convention and rounding of actual FFT frequencies could both generate the offset.

The experimental circles provide a separate caution. In PDF drawing order there are three groups of six. If assigned to 30, 40 and 50 mm respectively, the inverted frequencies in all groups fall near 198, 218, 247.5, 267, 287 and 297 kHz. The close grouping supports the horizontal scaling. It does not identify those circles with the five stated EMAT excitation frequencies of 150, 190, 220, 270 and 340 kHz. The three groups are unlabeled and I leave the prior experimental verdicts intact. [Thesis, p. 94](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=113)

## 3. Frequency grids and unchanged benchmark decisions

A DFT interval of 500 µs gives 2 kHz bins, with every fifth bin spaced by 10 kHz. The D72 indices would be **50, 51, 55, 60, 65, 70, 75, 80, 85, 90, 95, 98 and 100**. This can arise with padding or a finer native grid. The frequency spacing alone does not determine the input sampling rate, the raw record duration or the number of FFT samples. Padding samples the same finite-record transform more densely. [NumPy frequency bins](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfftfreq.html) · [SciPy spectral analysis](https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis)

Under a literal continuum inversion of the reconstructed x values, fitting f = n Δf to all 93 vertices gives **1.980330 kHz** per index, equivalent to 504.97 µs, and 0.198 kHz RMS residual. Marker centers alone yield 1.979716 kHz. Omitting D72 gives 1.980396 kHz and a held-out D72 RMS of 0.186 kHz. Allowing an intercept gives f in kHz ≈ 0.86069 + 1.96927 n, RMS 0.087 kHz. The latter is an empirical position model. An ordinary unshifted FFT requires zero intercept. The round-label grid has 1.510 kHz RMS under this uncorrected conversion, consistent with the separate Fig. 4.9 label bias. These are horizontal residuals, independent of the amplitudes.

All comparisons below use the existing digitized ordinates and marker-specific tolerance τ = max(5%, historical FE scatter). A row with reference R below 0.0034/τ is inconclusive. Signed error means 100 × (TRAXIS / Diligent − 1). RMSE and MAE use differences in linear amplitude ratio across the eleven judged rows only. The old scatter allowance stays attached to the same marker for every sensitivity. No improvement changes an official historical verdict.

| Mapping | Pass / fail / inconclusive | RMSE | MAE | Median absolute error % | R at point 11 |
|---|---:|---:|---:|---:|---:|
| Printed 0–3 | 2 / 9 / 2 | 0.05086 | 0.04144 | 43.98 | 0.09141 |
| Prior 0.5–3 marker inversion | 6 / 5 / 2 | 0.02716 | 0.02282 | 20.98 | 0.01994 |
| Independent line vertex inversion | 6 / 5 / 2 | 0.02717 | 0.02281 | 20.98 | 0.01990 |
| **Nominal 10 kHz plus extras** | **6 / 5 / 2** | **0.02883** | **0.02418** | **21.24** | **0.01614** |
| Position-only zero-intercept bin fit | 6 / 5 / 2 | 0.02771 | 0.02273 | 21.00 | 0.01640 |
| Position-only affine fit | 6 / 5 / 2 | 0.02734 | 0.02286 | 20.91 | 0.01889 |
| Nearest 450 µs bins, ties up | 5 / 6 / 2 | 0.02650 | 0.02318 | 25.82 | 0.03206 |
| Nearest 450 µs bins, ties down | 5 / 6 / 2 | 0.03030 | 0.02524 | 21.32 | 0.00871 |
| Nearest 512 µs bins | 7 / 4 / 2 | 0.02979 | 0.02368 | 21.64 | 0.00980 |

The 450 and 512 µs grids illustrate nearest-bin sampling. Neither is documented as Diligent’s FFT duration. The 512 µs choice yields more passes with higher RMSE. The 450 µs upper-tie choice lowers RMSE while adding a failure. Choosing either by score would introduce selection bias.

The regular eleven labels alone give **5/5/1**, RMSE 0.02908. Ten labels from 100–190 give **5/5/0**, RMSE 0.02908. Ten from 110–200 give **4/5/1**, RMSE 0.02945. These are subset sensitivities. Dropping endpoints or extra markers changes the comparison population. The complete 13-point table remains the basis of assessment.

### Check against the published time-step rule

Combining the nominal labels with the measured horizontal coordinate gives an implied phase velocity fD/x. At 100 kHz its mean across the seven diameters is 5,445.9 m/s (standard deviation 4.4 m/s), compared with the stated-material S0 prediction of 5,403.7 m/s. At 200 kHz the two speeds are 5,403.3 and 5,338.0 m/s. The discrepancy grows from 0.78% to 1.22%. The horizontal placement is quite repeatable between curves. Its conversion to exact physical frequency is systematically uncertain. I kept the material constants fixed. [Aluminum properties in thesis Table 2.1](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=35)

The journal paper gives a time-step rule of 0.8 times the shortest side length divided by wave speed. Using 1.5 mm and the bulk longitudinal speed of 6,230.94 m/s gives 192.587 ns. Assuming one saved sample per step, I checked the nearest spectral bins for four power-of-two FFT lengths. None of the four lengths is specified by Diligent. The shortest record could hold the isolated packets but could not include an entire 450 µs trace. Decimation, a different speed in the rule or a rounded time step would change the bins. [Diligent & Lowe, Eq. 2 and section II.B](https://doi.org/10.1121/1.2074947)

| FFT samples | Duration, µs | Bin spacing, kHz | Pass / fail / inconclusive / outside cache | RMSE |
|---:|---:|---:|---:|---:|
| 2,048 | 394.42 | 2.53538 | 7 / 4 / 1 / 1 | 0.02780 |
| 4,096 | 788.84 | 1.26769 | 6 / 5 / 1 / 1 | 0.02852 |
| 8,192 | 1,577.68 | 0.63384 | 6 / 5 / 1 / 1 | 0.02850 |
| 16,384 | 3,155.35 | 0.31692 | 6 / 5 / 2 / 0 | 0.02856 |

For all four, point 11 lands at 190.153 kHz with **R = 0.018153**, an error of −76.28%. For the first three, the nearest final frequency is 200.295 kHz. I left that row uncovered because the cache ends at 200 kHz. The same eleven judged rows contribute to every RMSE.

## 4. The 72 mm comparison, point by point

The prior column below uses the prior corrected-axis inverse frequencies. The proposed column uses the common nominal frequencies and two extra positions. P means pass, F means fail, I means below the scoring floor. A positive sign means TRAXIS predicts a larger reflection than Diligent’s digitized FE value. Digits are retained for reproducibility. They exceed the precision of the drawing.

| Point | Prior kHz | Nominal kHz | Diligent R | Prior R | Prior error | Nominal R | Nominal error | Tolerance | Prior to nominal |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 99.199 | 100 | 0.12227 | 0.094857 | -22.42% | 0.096713 | -20.90% | 31.41% | P to P |
| 2 | 101.223 | 102 | 0.12321 | 0.097357 | -20.98% | 0.097034 | -21.24% | 25.53% | P to P |
| 3 | 109.130 | 110 | 0.09586 | 0.081872 | -14.59% | 0.077603 | -19.05% | 26.65% | P to P |
| 4 | 119.036 | 120 | 0.02548 | 0.029975 | +17.64% | 0.041222 | +61.78% | 40.41% | P to F |
| 5 | 128.846 | 130 | 0.07887 | 0.099691 | +26.40% | 0.100493 | +27.42% | 27.71% | P to P |
| 6 | 138.700 | 140 | 0.10557 | 0.064823 | -38.60% | 0.059973 | -43.19% | 6.54% | F to F |
| 7 | 148.642 | 150 | 0.07486 | 0.051913 | -30.65% | 0.053378 | -28.70% | 12.67% | F to F |
| 8 | 158.479 | 160 | 0.04312 | 0.040979 | -4.97% | 0.038581 | -10.53% | 17.41% | P to P |
| 9 | 168.214 | 170 | 0.10127 | 0.081584 | -19.44% | 0.097783 | -3.44% | 6.79% | F to P |
| 10 | 178.097 | 180 | 0.11952 | 0.103233 | -13.63% | 0.096430 | -19.32% | 5.00% | F to F |
| 11 | 187.863 | 190 | 0.07654 | 0.019940 | -73.95% | 0.016136 | -78.92% | 5.00% | F to F |
| 12 | 193.803 | 196 | 0.02026 | 0.067498 | +233.16% | 0.088491 | +336.78% | 5.00% | I to I |
| 13 | 197.765 | 200 | 0.03426 | 0.100813 | +194.26% | 0.111821 | +226.39% | 5.00% | I to I |

The RMSE increases by **6.13%**. At point 9 the frequency change increases R by 0.01620 and clears the 6.79% tolerance. At point 4 it increases R by 0.01125 and exceeds the 40.41% tolerance. Point 5 passes by just 0.29 percentage points. At point 11 the adjustment decreases R by 0.003804 and **widens** the gap. At points 12 and 13, both benchmark heights are below the 0.068 scoring floor for 5% tolerance. Their large percentages do not count as failures.

The D72 table contains 176 frequencies from 20 to 200 kHz and complex outgoing S0 coefficients for angular orders 0 through 17. I used the archived first extraction annulus and summed the complex cylindrical contributions, counting positive orders twice for the mirror partners. All eleven regular nominal frequencies are present exactly. Only 102 and 196 kHz use linear interpolation of the complex coefficients on this grid. Shape-preserving cubic interpolation of their real and imaginary parts changes R by +0.000037 and +0.000201 respectively without changing their classifications. The largest difference from the eight separately solved nominal-mesh values at the prior inverse frequencies is 0.0002324. This is a check at eight points, not a global interpolation bound.

![The published 72 mm markers, cached TRAXIS curve and signed errors](research-results/diligent-frequency-grid/grid-comparison.png)

### Can the choice of frequency rescue the failed points?

For each marker I sampled 301 frequencies across the range spanned by the eight non-printed mappings in the main grid comparison. The literal printed 0–3 reading is shown for historical context only. Its implied low frequencies contradict the stated band. The separate four time-step rule checks above give the same four persistent failures. These are sampled ranges on the cached curve, not rigorous extrema over every conceivable historical mapping.

| Point | Frequency scan, kHz | Range of R | Accepted R | Finding |
|---:|---:|---:|---:|---|
| 4 | 118.820–120.000 | 0.02738–0.04122 | 0.01518–0.03578 | Can change |
| 6 | 138.623–140.625 | 0.05791–0.06514 | 0.09866–0.11248 | Always too low |
| 7 | 148.525–151.111 | 0.05176–0.05391 | 0.06538–0.08434 | Always too low |
| 9 | 168.214–171.111 | 0.08158–0.10401 | 0.09439–0.10815 | Can change |
| 10 | 178.095–180.000 | 0.09643–0.10324 | 0.11354–0.12550 | Always too low |
| 11 | 187.863–191.111 | 0.00810–0.03206 | 0.07271–0.08037 | Always too low |

Even the highest value found at point 11 falls about 58% below the digitized value. Reassigning isolated points to distant bins because the amplitudes fit would violate the independent horizontal evidence.

## 5. Reflection peaks, minima and destructive interference

The published points are sparse. A drawn minimum is the lowest plotted sample between its two neighbors. It cannot establish the continuous minimum, its exact frequency, or how narrow it is. The continuous TRAXIS extrema below come from the complex interpolant, initially sampled every 25 Hz. A 2 kHz sampling of that same model provides a coarser comparison.

| Feature | Published prior / nominal kHz | Published R | TRAXIS interpolated kHz | TRAXIS R | TRAXIS 2 kHz sample, kHz / R |
|---|---:|---:|---:|---:|---:|
| Initial high | 101.22 / 102 | 0.12321 | 101.11 | 0.09740 | 102 / 0.09703 |
| First dip | 119.04 / 120 | 0.02548 | 116.81 | 0.00354 | 116 / 0.01193 |
| Middle high | 138.70 / 140 | 0.10557 | 130.00 | 0.10049 | 130 / 0.10049 |
| Small dip | No separate sample | — | 145.71 | 0.04961 | 146 / 0.04964 |
| Small shoulder | No separate sample | — | 151.11 | 0.05391 | 152 / 0.05365 |
| Middle dip | 158.48 / 160 | 0.04312 | 160.96 | 0.03794 | 162 / 0.03841 |
| Last high | 178.10 / 180 | 0.11952 | 174.44 | 0.10946 | 174 / 0.10938 |
| Last dip | 193.80 / 196 | 0.02026 | 189.10 | 0.00810 | 190 / 0.01614 |

The TRAXIS trough is at **189.096 kHz** with linear coefficient interpolation and **189.082 kHz** with cubic interpolation. The separation from the published low sample is about 4.7 kHz on the prior axis or 6.9 kHz on the nominal axis. These are offsets from a sampled low, not measured displacements of two precisely known minima. The published low sample at 196 kHz is below the scoring floor, but the rise from 190 to 196 in TRAXIS and the fall in the drawing are conspicuous. The middle dip and the middle peak have offsets of different signs. A single rigid translation does not align the visible features.

## 6. One 150 kHz excitation, several Fourier measurements

The earlier diagnostic convolved a new burst at each evaluation frequency. Replaying it matches the archived D72 ratios to 2.8 × 10⁻¹⁷. This time I kept the drive fixed, with v(t) proportional to sin²(πt/T) sin(2πf₀t) within five cycles, f₀ = 150 kHz and T = 33.333 µs. Frequencies of interest enter only when reading the two spectra. I retained the previous aperture distances, source convention, measured impulse channels and attenuation settings.

**Circular frequency-domain archive.** I reconstructed the incident and reflected packets separately. With positive-frequency time synthesis exp(+iωt), the incident displacement factor is H₁⁽²⁾(k·0.595). The scattered response uses the existing S0 angular sum at source and receiver distances of 1.020 and 0.425 m from the near edge, adding the 36 mm radius to each for the cylindrical translation. Each spectrum is multiplied by the same input transform divided by H₁⁽²⁾(k·0.060), modeling a prescribed radial S0 displacement at a 60 mm rim. The radius comes from a 120 mm source in a separate 50 mm defect example. No exact historical phase at the source aperture is available. The calculation omits finite-frame returns and non-S0 incident content. [Thesis, p. 101, source dimensions](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=120)

With both complete packets, the common nonzero spectrum cancels in the magnitude ratio. The inverse–forward Fourier check recovered the original ratio within **1.53 × 10⁻¹⁶** at the 13 nominal frequencies. Gating a packet mixes neighboring frequencies so this cancellation need not hold exactly. I used a 2 MHz synthesis rate over 2 ms (4,000 samples), zeroing everything outside the 20–200 kHz cache. The omitted band contains about 0.073% of the sampled burst’s spectral energy. That percentage does **not** bound the error of a gated ratio near the band edge.

**Cartesian impulse records.** I averaged the top and bottom axial displacements and convolved once per saved record. I retained the existing 5 µs end taper and the actual source-to-probe distances of 595.191 mm in the defective record and 599.910 mm in the healthy control. The healthy window measures return contamination where a defect echo would be. Different offsets, sampling and returns preclude treating it as a direct correction to the defective trace. These records are diagnostic only.

### Time windows and normalization

All six time windows were specified by geometry and the S0 group speed at the carrier. The direct and near-edge centerline travel times start at the source rim in the circular reconstruction. The nominal rectangular gate extends from one period before the direct arrival to six periods after it. The echo gate includes the same margins, plus the earlier analysis’s extra path allowance [2 + (π − 2)/2]D for later returns, divided by the carrier group speed. The circular windows are 94.60–141.26 µs and 255.48–337.19 µs. I also tested one period shorter or longer at the echo end, wider margins of 4/9 and 7/12 periods, and tapered padding on the 4/9 window. The authors’ exact window boundaries are unknown.

| Data source | R range at 187.863 kHz | R range at 190 kHz | Standard gate at 190 kHz |
|---|---:|---:|---:|
| Circular S0 synthesis | 0.01440–0.02391 | 0.00696–0.01637 | 0.01145 |
| Cartesian D72 impulse | 0.02453–0.04419 | 0.00628–0.03194 | 0.02234 |
| Cartesian healthy control | 0.00661–0.01105 | 0.00669–0.01365 | 0.00739 |

At the same 187.863 kHz measurement frequency, the earlier moving-carrier Cartesian estimate of 0.03012 falls to 0.02536 with the fixed 150 kHz pulse and its standard gate. This 0.00477 change includes both the pulse and its carrier-based gate. All of these D72 estimates stay below 0.07271. With nominal labels, the standard circular gate gives 4/7/2 and RMSE 0.02944. Across the six gates there are 4–6 passes, 5–7 failures and two inconclusive rows, with RMSE 0.02890–0.03111. The archive contains no signed Fourier phase for Diligent’s own records.

- Doubling the synthesis record duration to 4 ms, doubling the sampling rate to 4 MHz and substituting cubic coefficient interpolation changed the nominal circular gated ratios by at most 0.001104, 0.000992 and 0.000284 respectively over all windows. These are alternative numerical reconstructions of the same inputs.
- A 5 kHz taper at each archive edge produced a larger maximum change of 0.04065 on the nominal grid. At 190 kHz the tapered range was 0.00825–0.01817. Interpret gated values near 196–200 kHz cautiously. The directly evaluated, ungated ratios need no artificial band truncation at the measurement frequency.
- I divided by the incident spectrum at **the same frequency** with a common Fourier scale and sample interval. Two negative controls used the carrier denominator at every frequency or divided each window by its own length. At 190 kHz they gave 0.00292 and 0.00649, with RMSE 0.06423 and 0.05335 over the nominal judged points. There is no evidence Diligent did either.
- For the ungated circular ratio at 190 kHz, alternate 900 and 960 mm source conventions gave 0.01536 and 0.01578. Moving the receiver from 425 to 426 mm gave 0.01610 versus 0.01614. These specific distance ambiguities are too small to close the gap.
- Keeping exactly the same wide-gated samples and using 450, 500 and 512 µs FFT lengths moves the nearest bin for 190 kHz to 191.111, 190.000 and 189.453 kHz (ties upward). R becomes 0.02893, 0.01310 and 0.00567. The FFT and a direct sum at the **same** selected frequencies agree within 5.3 × 10⁻¹⁵. Bin choice matters near a minimum. Padding itself contributes no change at a fixed frequency.

### Where the amplitude goes

I split the reconstructed wide-gated echo at 292.17 µs, halfway between the geometrical centers of the near and far returns. The estimated S0 round trip across the 72 mm remaining floor is 26.71 µs. Each part was divided by the same complex direct spectrum. The two complex parts sum to the complete gated echo within 10⁻¹². This is a split in time. Multiple physical paths can contribute to either half.

| kHz | Early magnitude | Late magnitude | Absolute phase difference | Coherent R | Fraction of magnitude sum left |
|---:|---:|---:|---:|---:|---:|
| 180 | 0.05725 | 0.06214 | 69.55° | 0.09811 | 82.2% |
| 187.863 | 0.06055 | 0.06500 | 164.61° | 0.01739 | 13.8% |
| 189.1 | 0.06172 | 0.06436 | 179.71° | 0.00267 | 2.1% |
| 190 | 0.06273 | 0.06365 | 168.13° | 0.01310 | 10.4% |
| 196 | 0.07504 | 0.05035 | 87.18° | 0.09240 | 73.7% |

At 190 kHz, moving the split by half a carrier cycle in either direction gives phase differences of 168.1–169.7°. At 189.1 kHz the two portions almost cancel. The 0.00267 value here is **wide-gated**, whereas 0.00810 above is the **ungated** interpolated minimum. A 4.7–6.9 kHz change would correspond to roughly 45–66° of phase change for two ideal echoes separated by 26.71 µs. That is an order-of-magnitude illustration. It does not establish an actual delay or phase shift in Diligent’s model. No phase adjustment was applied.

![Reconstructed circular packets, cancellation and window sensitivity](research-results/diligent-frequency-grid/window-sensitivity.png)

## 7. Assessment and next decision

| Confidence | Finding | Consequence |
|---|---|---|
| Confirmed from the PDF and cached data | Eleven positions recur across seven holes. Extra vertices cluster at fifths of a gap and coincide with drawn turning points. The old moving-carrier check used a different source for each reading. | The repeated count of ten is insufficient to label the plotted points. Use the fixed carrier to study windowing. |
| Strong inference | The round 10 kHz labels and extra ≈2 kHz subdivisions best explain the stated band, repeated positions and Fig. 4.9 control together. | Record the nominal mapping alongside the prior axis inversion. Preserve both. Neither gives the actual historical FFT settings. |
| Verified in TRAXIS only | Frequency selection changes individual verdicts. A large coherent cancellation persists around 189 kHz across interpolation methods. Four old failures remain under every credible mapping tested. | The frequency-axis uncertainty cannot by itself explain the residual disagreement. |
| Unresolved | The source model, exact monitor positions, apertures, historical brick mask, relative phase, remaining-floor dispersion, finite-frame echoes and selected time windows may differ. | Do not attribute the entire effect to either solver or infer physical validation from the drawing. |

The most likely remaining issue is a **difference in the timing and strength of interfering echoes** between the two numerical models. This explains the shape of the high-frequency disagreement better than a uniformly wrong frequency scale. The shared peak and dip pattern is only approximate. Near 140–150 kHz there is also a substantial shape difference. The prior refined sharp-corner model moved the 187.86 kHz prediction farther from Diligent. The earlier geometry sensitivity shows that a small change in effective shape can matter, but it spoiled passing controls. It is not a correction. Diligent explicitly discusses variation of the nominal circles on his brick grid. The paper also reports a separate six-element thickness check without the numerical values, so its effect here cannot be inferred. [Thesis, p. 99](https://www.imperial.ac.uk/media/imperial-college/research-centres-and-groups/non-destructive-evaluation/50535697.PDF#page=118) · [Diligent & Lowe, section II](https://doi.org/10.1121/1.2074947)

**No new simulation is needed to answer the frequency question.** The most informative next evidence would be the original Fig. 5.11 x and y export, time stamps, source and monitor traces, gate endpoints, Fourier length and mesh mask. Even perfect agreement with a chosen FFT length would not establish which settings were used.

If those data cannot be recovered and the goal becomes separating geometry from numerical dispersion, the next discriminating test would use the same 3D incident field and receiver for an exact circle and a documented stair-shaped mask. Refine the *same mask* independently of the shape, compare complex S0 components near 190 kHz, include a passing control around 160 kHz and check the separate 140 kHz peak. Keep the processing identical. The previous checkpoint’s 30–45 minute GPU allowance for a small matched study is a planning estimate only. A defensible cost requires specifying the mesh, estimating degrees of freedom and memory, and checking available hardware before asking for approval. No simulation was run, queued or authorized here.

## 8. Reproduce the analysis and inspect the files

Run from the root of the dataset worktree. This study requires the existing project modules, Python with NumPy, SciPy, Matplotlib and pdfplumber. The local run used Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2 and pdfplumber 0.11.9. The local environment’s interpreter launcher was unavailable, so I used the managed Python interpreter with the project’s installed packages. I changed no dependencies.

The default command reads the committed compact archive and prior reports. It writes to `outputs/diligent-frequency-grid-replay`. Choose a fresh `--out` directory to keep replays separate.

```powershell
python -m examples.audit_diligent_frequency_grid
```

To rebuild the archive from the original thesis, the stage 1 impulse records and the local 18-order table at `outputs/dataset-step2/fdtables/T5_D72_d2.5_diligent`, use the following command with a fresh output path.

```powershell
python -m examples.audit_diligent_frequency_grid --thesis "E:/TRAXIS Project Outputs/validation-literature/sources/diligent_thesis.pdf" --stage1 "E:/TRAXIS Project Outputs/validation-literature/diligent" --out "outputs/diligent-frequency-grid-new-extract"
```

The 16 evidence files in the checkpoint matched the fresh full extraction byte for byte on this computer. All 117 primary comparison values and 49 covered time-step rule values agreed with the previous cache reader to a maximum absolute difference of 2.78 × 10⁻¹⁷. The three unsupported rows remained blank. The compact replay also reproduced the 15 derived files byte for byte. I independently recomputed the judged RMSE and checked the verdicts and counts. The analysis also checks the PDF hash, the relationship between the preceding reports, the reproduced earlier predictions, the agreement of angular-sum and full-record ratios, and the coherent reconstruction of split packets. These checks establish reproducible postprocessing. They cannot validate the historical source or the physical scattering model.

| New file or files | Contents |
|---|---|
| [examples/audit_diligent_frequency_grid.py](../examples/audit_diligent_frequency_grid.py) | Position extraction, bin hypotheses, transfer replay, pulse reconstruction, checks and figures |
| `docs/diligent-frequency-grid.md` | This report |
| [inputs.npz](research-results/diligent-frequency-grid/inputs.npz) | Compact numerical extract, including horizontal coordinates, complex S0 coefficients, two axial histories, recorded time steps, offsets and file hashes. Load with `allow_pickle=False`. |
| [analysis.json](research-results/diligent-frequency-grid/analysis.json) | Source hashes, common counts and spacing, withheld-diameter checks, all main summaries, extrema, candidate intervals and signal diagnostics |
| [positions.csv](research-results/diligent-frequency-grid/positions.csv) · [extra-points.csv](research-results/diligent-frequency-grid/extra-points.csv) | 93 individual frequency assignments with 82 marker matches, plus 16 extra-point checks |
| [figure49.csv](research-results/diligent-frequency-grid/figure49.csv) · [cross-check.csv](research-results/diligent-frequency-grid/cross-check.csv) · [phase-labels.csv](research-results/diligent-frequency-grid/phase-labels.csv) | 80 independent control positions, transferred nominal labels and implied phase speeds |
| [emats.csv](research-results/diligent-frequency-grid/emats.csv) | Conditional grouping of the 18 experimental symbols |
| [grid-results.csv](research-results/diligent-frequency-grid/grid-results.csv) · [fft-clocks.csv](research-results/diligent-frequency-grid/fft-clocks.csv) | 117 principal and 52 conditional time-step rule assignments, ratios, signed errors, tolerances and decisions |
| [windows.csv](research-results/diligent-frequency-grid/windows.csv) · [processing.csv](research-results/diligent-frequency-grid/processing.csv) · [cancellation.csv](research-results/diligent-frequency-grid/cancellation.csv) | 1,092 gated measurements, 14 geometry/normalization cases and 45 time-split checks |
| [position-evidence.png](research-results/diligent-frequency-grid/position-evidence.png) · [grid-comparison.png](research-results/diligent-frequency-grid/grid-comparison.png) · [window-sensitivity.png](research-results/diligent-frequency-grid/window-sensitivity.png) | The three graphs in this report |

All linked data and figures are under `docs/research-results/diligent-frequency-grid/`. Local working copies of the replay outputs are under `outputs/diligent-frequency-grid-replay/`, `outputs/diligent-frequency-replay-9df354e/` and `outputs/diligent-frequency-clock-replay-9df354e/`. Temporary inspection renders of the two relevant thesis pages were written under the system temporary directory as `traxis-diligent-q-116.png` and `traxis-diligent-q-118.png`. No thesis PDF, full external archive, production code, prior benchmark file or revised acceptance policy is included in the change.
