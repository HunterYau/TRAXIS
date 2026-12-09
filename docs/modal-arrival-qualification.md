# S0/A0 separation and arrival qualification

> **Superseded (2026-12-08)** by [`modal-arrival-adaptive.md`](modal-arrival-adaptive.md). This document is preserved unchanged
> below as the earlier result. Two defects affect it: (1) stale warm starts produced degenerate coincident-k fits in 558 of
> 6468 archived bins (residual about 0.93); (2) the Hilbert envelope was computed circularly, so late energy wrapped to early
> times. Both are fixed in the new analysis; the archived results here are not regenerated.

This optional analysis is saved on `research/modal-arrival-qualification`, based on `9bc4726`, in its own worktree. No new plate propagation, shortened plate run, or RunPod operation was performed. It does **not** repair the failed coarse/fine spatial convergence or change its scores.

The defensible result is conditional mechanical timing in parts of the recorded uniform regions, with explicit unresolved cases. The archived scalar receiver voltages do not provide an independently calibrated, uniquely identifiable two-mode voltage decomposition. Reporting two reliable modal voltage arrivals from these data would overstate the evidence.

## Data and preservation

The input is the archived `defect-2026-12-07-sab0pq25ygqezk/results` study: 500 × 500 × 3.175 mm aluminum, a bottom 30 mm diameter/1.50 mm deep recess at (250,250) mm, a top transmitter at (150,250) mm and receiver at (350,250) mm. Material: E=68.9 GPa, ν=0.33, ρ=2700 kg/m³. The actual ports use the archived 3.5 mm radius, 0.2 mm thick NCE51 PZT configuration; no assumed modal voltage transfer function was substituted.

Full-rate voltage and linear scientific kernels have 58,801 samples, Δt=350 µs/58,800=5.952380952 ns. Reconstructed mechanical fields have 2,801 samples at 125 ns after the existing antialias FIR. Velocity was already calculated by differentiating displacement before downsampling: it is not an independent momentum measurement. Impulse-state images at 5 µs intervals are not burst wavefields and were not used as high-frequency movies.

The source-index-1 discrete convolution was independently reconstructed at the **exact physical** recorded (200,250,3.175) and (300,250,3.175) mm anchors. Maximum relative disagreement with the archived FIR-downsampled displacement is **4.78×10⁻¹⁶**. The source-index convention is recorded, and no inferred shift was fitted. Sampling resolution is not timing uncertainty.

There were 826 requested ROI/line locations per mesh. These selected 759 unique coarse nodes and 801 fine nodes: 67 and 25 requests were duplicates. Maximum request-to-actual distances were 1.042 and 0.848 mm. **No selected unique node was missing.** All analysis uses actual coordinates and unique histories; duplicate requests are not extra independent measurements. No uniform spatial grid was fabricated.

[SHA-256 preservation audit](research-results/modal-arrival-qualification/preservation-sha256.json): 709 of 711 pre-existing files under `traxis`, `examples`, and `configs` are byte-identical to the base. The only two changed old files are the opt-in observation/reconstruction hooks described below. Solver, integrators, LTS, stability, analytical dispersion, primary arrival/convergence metrics, and production settings are unchanged. All 12 original voltage NPZ hashes match the previous frozen analysis. Original archive files are opened read-only; all new arrays are elsewhere.

## Mathematical approach and independent comparisons

NumPy's positive-frequency reconstruction uses exp(+iωt), hence forward propagation exp(−ikx). The analytical displacement profiles are conjugated accordingly. Polarization is gauged in the local longitudinal/normal frame before rotation; 90° propagation does not incorrectly produce a zero normalization anchor. S0 is primarily in-plane and A0 primarily normal in this band, but the full complex frequency-dependent surface vector is used, not a binary ux/uz rule.

The principal estimator fits two free numerical wavenumbers and independent complex vector coefficients for each forward/backward branch on the **actual nonuniform line**. Voronoi-length spatial quadrature weights avoid treating densely sampled regions as extra aperture. Variable projection eliminates complex amplitudes during wavenumber minimization. The starting scans, bounds, and objective contain no analytical dispersion wavenumber. Analytical polarization modal assurance is used afterward to propose S0/A0 labels, with ambiguity and leakage checks. Thus a measured numerical branch is permitted to disagree with continuum dispersion.

Plane and cylindrical H1/H0 models, full and narrower apertures, and early 80/120 µs Tukey windows are retained as separate diagnostic variants. The cylindrical model is a conditional approximation to local radial spreading, not a complete free-plate Green function. Upstream x=170–231 mm and downstream x=269–330 mm are analyzed separately. Each full aperture is about 60 mm (Rayleigh Δk about 105 rad/m), with 45 coarse and 62 fine line points; the narrow aperture is 40 mm. The nonuniform 2D directional scan uses the recorded off-axis points and helps reveal obliquity. A line alone cannot exclude symmetric oblique pairs.

Every fitted FFT bin, including failures, is retained. A candidate requires BIC improvement >10, displacement-norm fraction >10⁻³, polarization MAC >0.90, spectral design condition ≤30, relative model residual ≤0.20, held-out residual ≤0.25, and no detected alias/search-boundary ambiguity. An absent branch is explicitly removed and a nested one-branch model refitted; an unidentifiable absent-mode Hessian cannot veto a genuine single mode. These are qualification gates, not proof of a complete modal expansion. SH, evanescence, multiple directions, PZT near fields, and defect-converted paths can defeat the assumed model and must remain unresolved.

Local band reconstruction uses the actual FFT bins over 0.6–1.4 times the carrier, with a disclosed 0.2 Tukey frequency-edge taper. No frequency interpolation or fitted delay, gain, or phase alignment is used. An accepted packet requires ≥90% of its reconstructed component spectral norm in qualified bins, an interior envelope maximum, unclipped 10% support, and no comparable separated peak. A packet is the **component envelope maximum**, not a wavefront or necessarily one direct/converted path. Numerical group velocity uses a local derivative of the measured k(f), not an analytical k prior.

Methods are deliberately compared rather than conflated:

| Method | Implemented role | Qualification outcome |
|---|---|---|
| Directional polarization | Complex frequency-dependent S0/A0/SH0 vectors; forward-only proxy and leakage controls | Inexpensive supporting evidence. Reflected/oblique waves leak; alone it is not a modal detector. |
| Adaptive f–k | Direct weighted NUDFT peak discovery and joint finite-aperture inverse | No grid interpolation or theoretical k mask. Median present-mode component error 1.63%; absent-mode leakage 95th percentile 1.83% of mixture norm in the tested controls. Not the preferred quantitative separator. |
| Nonuniform forward/back fit | Free k and free vector polarization, nested model selection, held-out spatial checks | Best-supported primary mechanical estimator, subject to finite-aperture/model limitations. |
| Packet tracking | Theil–Sen slope of local envelope maxima on a forward-polarization proxy | Useful independent consistency check; reflected-packet switching and proxy leakage prevent standalone mode identification. Per-frequency speeds and intervals are archived. |
| Continuous wavelet ridges | Zero-mean complex Morlet transform, cone of influence, smooth multi-scale ridge paths | Reports unlabelled candidates. It cannot make a scalar voltage ridge uniquely S0 or A0. |
| Matched filtering/pursuit | Analytic complex correlation and OMP with explicit dispersion-capable mechanical templates | Subsample lag supported; template/gain/carrier-phase allowances are analysis-only. No unverified PZT voltage template is imposed. |
| Frequency-domain group delay | Weighted source-relative unwrapped phase slope and local measured k derivative | Finite-band conditional delay, not necessarily packet flight time. Multipath can give negative composite delay; these values are not clipped into plausible arrivals. |
| Subsample timing/UQ | Log-envelope parabola, full-nuisance HC3 k covariance, caller-supplied block-noise bootstrap, model/window sensitivity | Separates sampling, conditional noise intervals, and deterministic model error. No universal total-error 95% claim. |

The analysis of the entire 350 µs field at each carrier failed the two-branch model checks in **all 24 mesh/frequency/region fits**. Early windows are therefore used only for conditional local packet analysis, with alternate windows retained to expose sensitivity. At 50 kHz, the long burst/limited aperture makes clipping and mode separation especially problematic. No different window is chosen merely to improve agreement between the meshes.

## Analytical, synthetic and independent component evidence

All benchmarks are local analytical/synthetic or small periodic components, **not full-plate or experimental validation**. Seeded inputs, individual errors, timing costs, flags and metadata are archived in [the result folder](research-results/modal-arrival-qualification).

- **316 profile checks:** both fundamental modes, both intact 3.175 mm and remaining 1.675 mm thicknesses, every 5 kHz from 30–420 kHz. Maximum dimensionless traction residual 4.24×10⁻¹³, Navier residual 2.53×10⁻¹³. Independent consistent-mass SAFE frequency discrepancy ≤2.33×10⁻¹⁰. The significant 300 kHz burst bandwidth is covered; the former narrow analytical cutoff is not reintroduced.
- **288 trials per spatial method, final held-out seed offset 200:** nonuniform positions, deliberately nonanalytical k, weak/absent S0, forward/backward waves, two noise levels. Strong-mode median |k error|: fixed-profile fit 0.0162 rad/m, free numerical-vector fit 0.0779 rad/m, NUDFT peak 2.946 rad/m. Median local CPU costs 46.2, 75.2 and 1.30 ms respectively. The free-vector estimator identified 92/96 strong S0 modes, with zero false S0 identifications in absent-mode trials; conservative rejection costs four misses. The standalone NUDFT has no qualified identification rule; its lack of output labels must not be advertised as a zero false-positive detector.
- **HC3 coverage:** 92/96=95.83% of nominal conditional 95% k intervals covered the known strong-mode k in the final held-out synthetic set; a separate earlier seed set gave 90/96=93.75%. Spatial weights are not assumed inverse noise variance, the full real nuisance-amplitude Jacobian is included, and a unit-rescaling test verifies covariance does not collapse when metres replace micrometres. Coverage is empirical for those independent-noise controls only.
- **96 additional absence controls:** each S0 and A0 independently absent, forward/backward content and two noise levels. Zero false modal identifications; the genuinely present mode was identified in 92/96 cases (4 conservative misses). Zero observed errors does not imply a zero population false-positive rate (one-sided 95% binomial upper bound is about 3.1%).
- **36 adversarial controls:** SH-only, evanescent-only, noise-only, oblique A0, S0+SH contamination and 10× shorter apertures across all six frequencies. No false S0/A0 labels in these cases. Many real modes were intentionally rejected under model mismatch. A 45° A0 at 50 kHz can still be accepted as A0 on a line: the fitted axial k is not its full propagation k. Direction must not be inferred from that acceptance. Strong SH contamination was rejected rather than interpreted as a good two-mode decomposition.
- **12 independently assembled 30-DOF elastic Bloch cells:** six frequencies × two modes, consistent mass, eigenvectors from the elastic pencil. All actual numerical single branches were identified; maximum fitted k error 1.39×10⁻⁵ rad/m. These test actual numerical polarization/dispersion rather than just resampling the analysis dictionary, but are not a heterogeneous plate-scattering qualification.
- **Combined separation/timing:** 12 synthetic physical-polarization, artificially dispersed, overlapping packet cases, with/without reflected packets. The final conservative packet policy accepted 8 and rejected the four long 50 kHz cases. Maximum accepted peak error **5.31 ns**, at 125 ns sampled histories. This demonstrates interpolation on these smooth known signals, not nanosecond certainty on the real plate. Unaligned component waveform differences against untapered exact signals were 0.624–0.954%; the disclosed analysis band taper contributes to this difference. No gain/phase shift was fitted to lower it.
- Pure linear/quadratic phase group-delay controls recover the known centre delay within 1.1×10⁻¹⁹ s (algebraic check). This does not validate phase unwrapping through multipath spectral zeros. In 48 additional tracking/multi-scale CWT controls, clean isolated packets gave median tracking-speed error 0.842% and median ridge timing error 0.0285 µs. Adding an overlapping packet raised median speed error to 79.9% among 20 returned tracks (four rejected) and median ridge timing error to 2.874 µs. Correct-looking packet tracks are therefore not independent proof of mode identity. All controls, including reflections, are archived in `qualification-adversarial.json`.

Scalar timing methods fail much more severely when modes overlap. On 96 cases per method with known offsets, chirp, overlap and reflections:

| Method | Median absolute error [µs] | Mean bias [µs] | 95th-percentile absolute error [µs] | Noise-only interval coverage |
|---|---:|---:|---:|---:|
| Raw envelope | 2.364 | +4.142 | 59.533 | 8/24 |
| CWT carrier ridge | 2.340 | +12.099 | 89.993 | 4/24 |
| Dispersion-template matched filter | 0.842 | −3.175 | 16.446 | 4/24 |
| Dispersion-template pursuit | 1.235 | −5.848 | 21.306 | unavailable; 4/96 estimates missing |

Known templates make the matching benchmark optimistic. Narrow conditional noise intervals demonstrably **do not cover deterministic overlapping-packet bias**. Therefore these methods are supporting diagnostics, not a way to force modal voltage arrivals.

## Existing plate results

[All six frequencies, both meshes, both regions and both modes](research-results/modal-arrival-qualification/arrival-table.md) are listed explicitly. [Mechanical CSV](research-results/modal-arrival-qualification/mechanical-arrivals.csv) includes peak ranges, group delays, reliability and event definitions; [variant CSV](research-results/modal-arrival-qualification/mechanical-variants.csv) includes even rejected peaks and conditional phase-slope intervals. [12,936 branch rows](research-results/modal-arrival-qualification/numerical-branches.csv) retain fitted k, uncertainties, condition numbers, MAC, residuals, BIC and flags.

Of 48 mechanical mode/region/mesh/frequency combinations: **20 have conditional agreement across analysis variants, 6 are single-variant tentative, and 22 are unresolved**. “Agreement” is not independent replication: variants share the same recording. A spread is a model/window/aperture sensitivity range, **not a calibrated confidence interval**. Subnanosecond-looking narrow ranges can still share substantial common model bias.

For the fine mesh upstream, at x=200 mm (50 mm from the actuator centre):

| kHz | S0 envelope peak [µs] | A0 envelope peak [µs] | Source-relative S0 group-delay range [µs] | Source-relative A0 group-delay range [µs] |
|---:|---:|---:|---:|---:|
| 50 | unresolved | 73.287, tentative | unresolved | 23.020, tentative |
| 100 | 34.194 [34.187–34.457] | 44.113 [44.109–44.116] | 9.087–9.259 | 19.008–19.017 |
| 150 | 26.058 [26.053–26.161] | 34.094 [34.093–34.094] | 9.535–9.617 | 17.350–17.355 |
| 200 | 22.029 [22.020–22.037] | 29.067 [29.065–29.069] | 9.456–9.469 | 16.524–16.529 |
| 250 | 19.711 [19.701–19.780] | 26.079 [26.066–26.082] | 9.701–9.741 | 16.021–16.042 |
| 300 | 18.248 [18.239–18.253] | 24.115 [24.102–24.116] | 9.872–9.889 | 15.712–15.724 |

Peak time includes the burst-envelope centre. Group delay removes the actual source-spectrum phase over a finite band and need not equal peak time or local 40 mm segment delay. Changing carrier changes burst length; a smaller high-frequency peak time is not by itself a faster propagation speed.

Downstream evidence is substantially weaker. Most combinations remain unresolved. Fine 200 kHz gives tentative S0 41.428 µs/A0 63.660 µs; fine 300 kHz gives tentative S0 38.006 µs and conditionally repeated A0 about 56.670 µs, at **x=300 mm**, not at the PZT. The two 300 kHz A0 variants differ mainly in assumed radial origin and are highly correlated. Converted/unconverted paths cannot be uniquely disentangled here.

At 300 kHz upstream the coarse A0 peak is about 22.247 µs versus fine 24.115 µs. The numerical-branch figure independently shows stronger high-frequency coarse A0 dispersion deviation. These differences remain in the diagnostic report and original convergence scores. They are not corrected away by aligning signals to theory or to each other.

**Voltage S0 and A0 arrivals are unresolved at all six frequencies in both meshes.** [Voltage diagnostics](research-results/modal-arrival-qualification/voltage-diagnostics.csv) and [full CWT/ridge/phase-slope details](research-results/modal-arrival-qualification/voltage-details.json) retain unlabelled composite candidates. Late packet maxima, a fine 50 kHz boundary maximum at 350 µs, and negative composite group delays are explicitly flagged rather than called direct arrivals. One scalar receiver transfer function with unknown mode-dependent loading cannot uniquely determine two unknown modal voltage transfer functions. The six reconstructed bursts share the same underlying input impulse response, so they do not supply independent illuminations at a given frequency. Mechanical timings at x=200/300 mm cannot simply be relabelled as voltage timings at x=350 mm.

![Numerical dispersion evidence](research-results/modal-arrival-qualification/numerical-branches.png)

This plot shows accepted **individual bins**, not necessarily an accepted broadband packet. Dashed curves are analytical references, not constraints. Isolated spurious-looking bins are retained for transparency. Downstream lack of a qualified band is evidence of model insufficiency, not absence of all physical motion.

![Conditional mechanical packet histories](research-results/modal-arrival-qualification/mechanical-packets.png)

Actual fitted physical components are shown in nanometres; ux for S0 and uz for A0, no amplitude normalization or fitted alignment. Qualification is labelled for each trace; an unresolved fitted component is retained as a diagnostic, not presented as an identified mode. Coarse/fine ranges match within each frequency column. The fixed 80 µs window/band taper are analysis transformations. These are mechanical simulated fields, not experimental voltage or measured modal energy.

![Directional evidence](research-results/modal-arrival-qualification/directional-evidence.png)

Each directional panel is normalized to its own maximum (dB), from actual nonuniform positions. It is a polarization-weighted finite-aperture scan, not an exact angular scattering cross section; panel heights cannot compare absolute amplitudes.

## Optional future observations

`configs/research/modal-history-recording.example.json` is **disabled**. When deliberately enabled, it appends observations without moving any original displacement/charge columns:

- Matched actual top/global-bottom nodes at six upstream/downstream XY requests. Missing pairs/tolerance violations raise explicit errors. Recess-floor/global-bottom mismatch is not silently treated as a symmetry pair.
- Actual through-thickness nodal histories at two columns.
- Collocated FEM displacement and stress at p+2 Gauss points in each actual thickness element of a selected nearby column; actual coordinates, element/reference coordinates, constitutive/Voigt units, and physical line quadrature weights are saved. No invented nodal stress averaging or pretending a selected column equals the requested XY.
- FP64 sparse linear observation rows, existing buffered journal/checkpoint storage, and the existing exact discrete broadband reconstruction. Extra fields have their own documented dataset and cannot be misinterpreted as additional electrodes.

World-coordinate parity uses S=(ux even, uy even, uz odd), A opposite. It is useful only where paired free-plate symmetry is physically applicable. SH0 is also symmetric and is not automatically S0. Loaded PZT and recessed regions are not pure mirror-symmetric free plates. A rigorous reciprocal stress/displacement flux projection can use future collocated observations, but was **not retroactively claimed for unavailable archived bottom/thickness data**.

Observation-only assembly on the actual archived coarse/fine connectivity took 0.237/0.880 s. Added columns: 198/282; observer nonzeros: 2,358/3,522. Raw full-rate extra kernel storage is 93.1/132.7 MB (decimal); extra configured GPU ring buffer 6.49/9.24 MB. Six downsampled reconstructed extra-field sets add approximately 26.6/37.9 MB before compression. These are numerical byte counts, not a measured full-solver overhead; incremental GPU/transfer costs remain hardware-dependent. No large K/M assembly or propagation was performed for this forecast. The example has an explicit 2,048-column budget.

## Reproduction and software verification

Use a separate Python environment with `requirements-modal-analysis.txt`; Python 3.12, NumPy/SciPy, Matplotlib and h5py were used. The validation machine used an isolated h5py 3.15.1 installation inside this worktree's ignored outputs; the shared project environment was not changed. Available local RAM was checked before observation-only assembly, and BLAS threads were restricted to two. No GPU or cloud runtime is claimed for these CPU analyses.

From this worktree, after setting `$archive` to the existing immutable results folder:

```powershell
$env:OPENBLAS_NUM_THREADS='2'; $env:OMP_NUM_THREADS='2'
python -m unittest tests.test_modal_arrival tests.test_modal_spatial tests.test_modal_recording tests.test_modal_recording_post
python -m examples.qualify_modal_arrivals --output outputs/modal-arrival/fresh-benchmark --seeds 8 --seed-offset 200
python -m examples.qualify_modal_controls --output outputs/modal-arrival/fresh-controls
python -m examples.qualify_modal_adversarial --output outputs/modal-arrival/fresh-adversarial
python -m examples.reprocess_modal_arrivals --run "$archive" --output outputs/modal-arrival/fresh-recordings
python -m examples.audit_modal_recordings --run "$archive" --output outputs/modal-arrival/fresh-audit
python -m examples.summarize_modal_arrivals --recordings outputs/modal-arrival/fresh-recordings --benchmark outputs/modal-arrival/fresh-benchmark --controls outputs/modal-arrival/fresh-controls --adversarial outputs/modal-arrival/fresh-adversarial --audit outputs/modal-arrival/fresh-audit --output outputs/modal-arrival/fresh-summary
python -m examples.verify_modal_preservation --run "$archive" --recordings outputs/modal-arrival/fresh-recordings --output outputs/modal-arrival/fresh-preservation.json
```

Fresh output folders are required to preserve previous analyses. `--reuse-report path/to/results.json` can reuse prior fits only after original waveform hashes, coefficients and residuals are revalidated against current fields. Invalid cache entries are recomputed, not accepted with relaxed checks. Analysis has no execution path that launches a plate simulation or pod.

Measured cold exploratory full-record postprocessing was 340.89 s. The final updated analysis reused 6,259 revalidated fits, refitted 209 bins and rejected/recomputed one inconsistent cache entry; it took 69.12 s. These are **different workloads**, not an algorithmic 4.9× speedup claim. The final 288-case benchmark took 55.82 s; latest profile/absence/combined/component controls took 23.73 s. Raw multi-variant NPZ/JSON products stay in ignored local outputs; compact tables, original hashes, qualification evidence, metadata and PNG/SVG figures are committed here.

**49 tests passed**, including new modal/recorder/summary tests plus analytical dispersion, independent periodic pencil, original adaptive-arrival, recording recovery, stability-policy and inactive-scheduler regression tests. All use tiny components or synthetic fixtures; the optional recorder was assembled against actual archived connectivity without state evolution.

The system is ready as an opt-in diagnostic postprocessor and future observer, with **conditional mechanical qualification only**. It is not a fully validated universal S0/A0 voltage-arrival estimator. Remaining requirements for stronger identification are matched surface/thickness data, sufficient spatial aperture/directional evidence, and a qualified mode-specific PZT voltage transfer or independently separated mechanical input. No extra simulations have been added to obtain them.

## Research precedents

- Ambroziński & Stepinski, [Robust polarization filter for separation of Lamb wave modes acquired using a 3D laser vibrometer](https://doi.org/10.1016/j.ymssp.2017.02.002), MSSP 93 (2017), 368–378: vector polarization supports mode discrimination; it does not justify assuming scalar voltage is a vector measurement.
- Shahrim et al., [Adaptive Mode Filter for Lamb Wavefield in Wavenumber–Time Domain Based on Wavenumber Response Function](https://doi.org/10.3390/aerospace10040347), Aerospace 10 (2023), 347: adaptive wavenumber filtering precedent. The bounded NUDFT implementation here is independently tested, not presented as an exact reproduction of their WRF algorithm.
- Adams et al., [A Phase Velocity Filter for the Measurement of Lamb Wave Dispersion](https://eprints.whiterose.ac.uk/id/eprint/110219/1/A%20Phase%20Velocity%20Filter%20for%20the%20Measurement%20of%20Lamb%20Wave%20Dispersion.pdf), IEEE IUS (2016), doi:10.1109/ULTSYM.2016.7728797: measured phase/wavenumber filtering motivates identifying numerical branches rather than imposing continuum k.
- [Waveform inversion for wavenumber extraction and waveguide characterization using ultrasonic Lamb waves](https://www.sciencedirect.com/science/article/pii/S0263224122015561), Measurement (2023): mode overlap/noise limitations and waveform-based branch extraction. This implementation does not claim the paper's full inversion procedure.
- Torrence & Compo, [A Practical Guide to Wavelet Analysis](https://warwick.ac.uk/fac/sci/physics/archive/teach16_17/sandralecs/torrence_compo_wavelets_1998.pdf), BAMS (1998): Morlet time–frequency analysis and finite-record edge effects. Ridge smoothness and noise intervals in this project are explicitly conditional.
- [Dispersion Compensation Based on Measured Wavenumber](https://onlinelibrary.wiley.com/doi/10.1155/2020/6704642) (2020): measured-dispersion processing is an analysis tool. No compensation or signal alignment was applied to TRAXIS's primary convergence scores.
