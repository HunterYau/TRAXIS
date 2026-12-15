# Validation against published experiments: Stage 0 (extract, plan) — 2026-12-14

Status: **Stage 0 only.** Nothing has been simulated. Stage 1 waits for approval and for the decisions in §7.

Thresholds are as fixed in the request. §6 lists the places where I had to decide how to apply them.

## 1. Sources

| # | Source | Obtained | File (not committed; outputs/validation-literature/sources/) |
|---|---|---|---|
| 1 | Santoni, Yu, Xu, Giurgiutiu (2007), J. Vib. Acoust. 129(6) 752–762 | **yes**: author copy linked from the LAMSS page (the typeset.io link returned an empty 202) | `santoni_2007.pdf` |
| 2 | Diligent (2003) PhD thesis, Imperial College | **yes** | `diligent_thesis.pdf` |
| 3a | Fromme, UCL 2019 SHM A0 scattering (deposit PDF) | **NO**: discovery-pp.ucl.ac.uk returns HTTP 403 (Cloudflare "you have been blocked") | — |
| 3b | Fromme, directionality of A0 (UCL deposit PDF) | **NO**: same 403 | — |
| 3c | Fromme & Sayir (2002), JASA 111, 1165 (optional) | not attempted (paywalled) | — |
| 4 | Wandowski et al. (2025) data `Alu_1_2FBG_2PZT.mat` | **yes**, in the main checkout (SHA256 matches); missing only in this worktree | see §5.3 |

**Fromme is stopped here.** I did not retry the blocked UCL URLs another way. Please put the two PDFs (3a, 3b; 3c if available) in `E:\TRAXIS Project Outputs\references\`.

No "dataset" run profile exists in the code (`traxis/q5_solver.py` has only `SolverConfig()` and `.legacy()`). Stage 1 will therefore use the stack explicitly:
- `SolverConfig(time_scheme='cd')`;
- with its other defaults, this is a + b + c + d + i + g: lumped body mass, deterministic CG, constant geometry, FP32 plate kernel ('auto' on the 3060 Ti), condensed potential and CUDA graphs.

## 2. Extracted setups

Every value carries a page, figure or table reference in:
- `configs/validation-literature/santoni2007-fig6.json`
- `configs/validation-literature/diligent2003-fig5_11.json`
- `configs/validation-literature/wandowski2025.json` (summary only; the earlier setup in `configs/pzt/wandowski-2025-plate1.json` is unchanged)

**Santoni Fig. 6**
- Plate: 2024-T3, 1.07 mm, 1222 × 1063 mm.
- Transducers: two 7 mm square, 0.2 mm APC-850 PWAS, 250 mm apart, near the plate centre.
- Excitation: 3-count Hann burst, 10–700 kHz in 20 kHz steps.
- Measured quantity: receiver PWAS voltage, the "wave amplitude" of each mode in mV.
- Paper's prediction (Fig. 6b): a 1-D ideal-bond surface-strain formula (Eq. 3) with a 6.4 mm effective length fitted to this experiment. The quantity is strain in arbitrary units for the transmitter only, not a voltage.

**Diligent**
- Chapter 4 (part-depth hole) has no experiments ("no experimental results are attempted in this chapter", p. 68).
- The flat-bottom-hole experiment is Fig. 5.11 (chapter 5):
  - Plates: 3 mm aluminium, E 70.75 GPa, ν 0.33, ρ 2700 (Table 2.1).
  - Holes: 30, 40 and 50 mm diameter, 50% deep.
  - Transducers: single EMATs, with the emitter 125–140 mm in front of the hole and the receiver 425 mm (390 mm for the 30 mm hole) from it.
  - Excitation: 5-cycle bursts at f·d = 450, 570, 660, 810 and 1020 kHz·mm, i.e. 150, 190, 220, 270 and 340 kHz.
- Measured quantity: the spectrum of the whole hole reflection divided by the input spectrum, then corrected for beam spreading "taken from Figure 5.10 and normalized to that of the FE" (p. 98–99).
- The FE series in the same figure is a different model: a 5 mm plate excited by a 120 mm ring source 960 mm away, built from staircase hexahedral elements.

**Wandowski.** Taken from the earlier comparison; details in §5.3.

## 3. Figures chosen and digitised

Digitiser: `examples/validation_literature_digitise.py`.
- It needs PyMuPDF, which is not a project dependency; I ran it in a separate tool environment (PyMuPDF 2.2 / MuPDF 1.28.6).
- Data are in `docs/research-results/validation-literature/digitised/`. The overlay PNGs there redraw every digitised point on the original figure; I checked each one by eye.

| Figure | Content | How it was read | Digitising error |
|---|---|---|---|
| Santoni Fig. 6(a) | experiment, S0 and A0 in mV, 36 points each | raster markers found by colour; axes from straight-line fits to 15 x and 11 y ticks | voltage ±0.023 mV (tick fit 0.021 max, centroid 0.009); frequencies taken on the stated 20 kHz grid (read positions within 1.3 kHz of it) |
| Santoni Fig. 6(b) | the paper's prediction, S0 and A0 strain curves | raster curves found by colour, column by column | frequency ±0.7 kHz (tick fit); strain ±0.0008 (one pixel) |
| Diligent Fig. 5.11 | experiment (18 open circles) and FE (7 diameters) | **vector paths**: exact marker centres; axes from the frame and end labels | reflection ratio ±0.0017 (end-label alignment); D/λ ±0.001 |

Notes on the digitised data:
- **Santoni:** the two A0 markers at 690 and 700 kHz touch, so they were split into two points with the same value (1.77 mV).
- **Diligent:** the in-figure legend labels the boxed-plus series "72 mm"; the caption says 57 mm, and I used the caption.
  - The 66 mm open-square series yielded only 5 markers; the others are probably hidden under overlapping markers.

**Tuning extrema and their digitising uncertainty.** Half the tolerance is 2.5% against the experiment and 1% against the prediction. Experimental extrema are the vertex of a parabola through the three grid points around the extremum; the spread is the worst case when each point moves by ±0.023 mV. A prediction maximum is uncertain over the range of frequencies within one pixel of the peak, because the peaks are flat.

| Feature | Experiment (Fig. 6a) | Uncertainty, conclusive? | Prediction (Fig. 6b) | Uncertainty, conclusive? |
|---|---|---|---|---|
| A0 1st max | 68.9 kHz | 67.0–70.3 kHz (−2.8%): **inconclusive (digitising)** | 57–62 kHz | 56–64 kHz: **inconclusive** |
| A0 1st min | 211.2 kHz | 210.6–211.7: conclusive | 215.4 kHz | ±0.7 kHz: conclusive |
| A0 2nd max | 400.0 kHz | 397–404: conclusive | 417–424 kHz | 414–426: **inconclusive** |
| S0 max | 379.9 kHz | 378–383: conclusive | 403–415 kHz | 393–439: **inconclusive** |
| A0 2nd min | none in the data | — | 659 kHz | ±0.7: conclusive |

For comparison, the paper's text gives an A0 maximum "around 60" kHz, an A0 minimum "around 210" kHz and an S0 maximum at 425 kHz.

**Diligent amplitudes:** with ±0.0017, any point whose reflection ratio is below 0.023 is "inconclusive (digitising)" against the 15% tolerance. That is 5 of the 18 experimental points.

## 4. Missing parameters and proposed assumptions

| Case | Parameter | Proposed value | Plausible range | Could change the verdict? |
|---|---|---|---|---|
| Santoni | 2024-T3 E, ν, ρ | 73.1 GPa, 0.33, 2780 kg/m³ (handbook) | E 72–74.5 GPa, ν 0.32–0.34 | weakly (shifts frequencies by about √E) |
| Santoni | APC-850 tensor | published PZT-5A (Berlincourt 1964, `configs/pzt/pzt5a-berlincourt1964.json`, a candidate), the closest public tensor (d31 −171 vs −175 pC/N) | NCE51 tensor as the alternative | moderately (radial resonance and coupling) |
| Santoni | bond | new bond file: 20 µm, G 2 GPa (the paper's Fig. 2 value), loss 0.02 | 5–50 µm | **yes**: sets the effective length (the paper needed 6.4 of 7 mm) |
| Santoni | PWAS orientation | edges aligned with the line between the two PWAS | — | yes for a square |
| Santoni | drive voltage, gain, receiver load | normalise (one common factor, §6); receiver open circuit (oscilloscope ~1 MΩ, RC ≫ period) | cable capacitance only scales the response | no (normalised) |
| Santoni | "amplitude" definition and windows | envelope peak in packet-matched S0 and A0 windows (memory rule: packet-matched arrival) | peak-to-peak/2 | weakly |
| Santoni | plate damping | none | η 0–0.001 | no at 250 mm |
| Diligent | EMAT emitter | stand-in (§7c) | — | weakly on axis (directivity cancels; A0 is removed at mid-thickness) |
| Diligent | EMAT receiver aperture | point probe; also averaged over a disc (post-processing, no extra runs) | 0–20 mm diameter | possibly at 340 kHz (λ_S0 15.7 mm) |
| Diligent | hole depth and edge | exactly 50%, sharp edge, true circle (our recess patch) | 45–55% | yes near maxima |
| Diligent | beam-spreading compensation | the paper's stated idea applied identically to our signals: R × (incident amplitude at the receiver / incident amplitude at the hole) with the 1/√(r + r0) decay of Fig. 5.10 | the method is only described in words | **yes**: it is a scale factor on every point |
| Diligent | which hole and frequency each of the 18 points is | §7d | — | yes |
| Diligent | window and processing | spectral ratio at the centre frequency, gates from group velocities | — | weakly |
| Wandowski | bond, loads, gains | as in the earlier "restored ideal" setup (run-010) | run-009's realistic values | not for arrival times (earlier result) |

## 5. Planned small models

Projections come from `examples/validation_literature_plan.py`, written to `docs/research-results/validation-literature/plan.json`. They are **PROJECTED** with ±30% uncertainty:
- Cost model: ms/step = 0.36e-6 × DOFs + 0.55 + 0.55 × bodies.
- It is calibrated on the Step 5 CD FP32 run (2.60 ms/step at 2.63 M DOFs) and the full-plate ME4 run.

Mesh standard:
- The qualified mesh has 3.04 elements per A0 wavelength at its highest frequency (2.5 mm cells, 3.175 mm plate, 300 kHz).
- Every model below uses h ≤ λ_A0(f_max)/3.04, two Q5 layers through the thickness, and a 40 mm absorbing frame.
- Half models use the symmetry plane y = 0.

| Model | Plate | h | Elements per λ_A0 | DOFs | dt | Record | Steps | Time | GPU memory |
|---|---|---|---|---|---|---|---|---|---|
| Santoni LF, 50–250 kHz | 1.07 mm | 1.5 mm | 3.95 | 6.4 M | 2.30 ns | 272 µs | 118,507 | 7.8 min | 2.0 GB |
| Santoni HF, 200–700 kHz | 1.07 mm | 1.0 mm | 3.08 | 14.5 M | 2.30 ns | 151 µs | 65,630 | 7.5 min | 3.9 GB |
| Diligent D30/D40/D50, defect and healthy (6 runs) | 3 mm | 2.0 mm | 3.45 | 12.4 M | 4.61 ns | 186 µs | 40,289 | 3.7 min each | 3.1 GB |
| Wandowski LF, 50–100 kHz | 1 mm | 3.0 mm | 3.19 | 3.5 M | 2.15 ns | 318 µs | 148,050 | 7.2 min | 1.4 GB |
| Wandowski HF, 150–250 kHz | 1 mm | 1.875 mm | 3.07 | 8.9 M | 2.15 ns | 183 µs | 85,115 | 6.9 min | 2.6 GB |
| **Total, 11 runs** | | | | | | | | **51.6 min** | |

- **One impulse run covers every frequency.**
  - Bursts are formed afterwards by convolution (`traxis.record_time.burst_response`), as in Step 5. This follows the band-limited rule: no raw impulse response is analysed.
  - For Wandowski, the response is convolved with the recorded drive.
- **Santoni:**
  - Half model 360 × 48 mm (LF) / 350 × 50 mm (HF), with the transmitter and an open receiver 250 mm apart.
  - Bands: below 50 kHz is excluded because the frame is qualified only from 50 kHz, so the 10 and 30 kHz points are not judged. The 50 kHz point is judged, although a 3-count burst there has energy down to about 15 kHz; I'll report the frame's reflection at that point.
  - Comparison: A0 and S0 envelope peaks per frequency, then extrema frequencies and normalised amplitudes.
- **Diligent:**
  - Geometry: the experiment's geometry, 600 × 100 mm half model, with the defect and healthy runs on the same mesh. Defect − healthy is then the pure hole reflection.
  - Probes: in-plane u_x at mid-thickness (S0 only, as their FE) and at the top surface (as the EMAT).
  - Processing: their ratio and compensation (§4) at the 5 frequencies.
- **Wandowski:**
  - Model: actuator at the centre, with PZT receivers at +250 mm and FBG gauges (top and bottom, 10 mm, from displacement probes) at −250 mm.
  - Only the first arrivals are compared, as in the earlier comparison. Top/bottom separation removes the symmetric edge reflections from the A0 channel, so an absorbing frame replaces the 1 m plate.
  - **Full plate, NOT RUN:**
    - At the standard, the free 1 × 1 m plate needs 264 M DOFs as a half model at h = 1.25 mm, which is the coarsest h that divides the plate; at h = 1.89 mm it would be about 115 M.
    - That is about 60 GB of device memory and roughly 4.4 h: cloud only.
    - The earlier full-plate model (28 M DOFs) used 4 mm cells, which is 1.44 elements per λ_A0 at 250 kHz and below today's standard.
- **Resources:**
  - Largest build: 14.5 M DOFs. The 2-PZT full plate with 16.8 M DOFs peaked at 4.76 GB of RAM, so the guard is about 6.3 GB free RAM at the start.
  - Each run gets a fresh process and the debug console (all runs are over 2 minutes).
- **Sensitivity runs (Stage 1, after the base runs):**
  - Santoni: bond 5 / 50 µm and PZT tensor NCE51, both bands, about 45 min.
  - Diligent: hole depth 45% / 55% for the 50 mm hole, about 15 min.
  - Receiver aperture and the compensation variants are post-processing only.

### 5.3 Wandowski: what was compared before

The earlier work used the same experiment and five frequencies.

| Comparison (commit, doc) | Solver | Result |
|---|---|---|
| FBG A0 flight time (1514732, `docs/experimental-five-results-20261116.md`) | full plate, Q5, 250×250×1 cells, FP64, ideal rim traction, about 43 min per frequency | +0.63 / −9.50 / −8.79 / +1.13 / +0.19% at 50–250 kHz; no threshold was set |
| PZT, simplified one-way disc (2d8fa4f, `docs/pzt-measured-comparison-20261117.md`) | same plate | S0 1.3–5.7%; A0 0.7–6.8% at 50/100 kHz, unresolved at 150 kHz and on the bottom channel at 200/250 kHz |
| PZT, resolved NCE51 bodies, restored ideal settings (run-010, `all-results.txt` in the main checkout) | same plate, 3-D bodies | S0 arrival 1.28 / 5.43 / 1.28 / 3.70 / 1.22%; A0 1.96 / 2.41%, with 150–250 kHz "candidate only" |
| Same, realistic bond, loads and damping (run-009) | same | S0 1.71 / 0.45 / 7.70%, rest unresolved; raw voltages 77–139% off |

Under the new 3% arrival limit, the earlier run-010 would fail S0 at 100 kHz (5.43%) and 200 kHz (3.70%).

The 7 pre-existing test failures recorded in `docs/q5-solver-defaults.md:153` include two tests that read the .mat file:
- `tests/test_wandowski_pzt_queue.py`
- `tests/test_restored_ideal_experiment.py`

Both expect it under this worktree's `outputs/experimental-validation-20261116/sources/`.

## 6. How I propose to apply the fixed criteria (needs your OK)

1. **Amplitude normalisation (Santoni).**
   - The paper's drive voltage, gain and amplitude definition are unknown.
   - Proposal: scale our voltages by one common factor so that our S0 maximum equals the experimental S0 maximum. Both modes share the factor, so the A0/S0 ratio is kept.
   - "Within 15%" is then judged per experimental point, relative to the paper's value at that point. Points below 20% of the S0 maximum are not judged for amplitude, because their relative error is meaningless near a tuning zero; they count through the extrema frequencies instead.
2. **Comparisons with the paper's predictions that are not like-for-like.**
   - Santoni Fig. 6(b) is a fitted 1-D ideal-bond strain for the transmitter only, while we model 3-D pitch-catch voltage. Proposal: compare extrema frequencies only (2%) and mark the amplitude comparison "not applicable".
   - The Diligent FE uses a 120 mm ring source in a 5 mm plate, which we cannot excite without new code (§7c). Proposal: "not run" unless you approve that code.
3. **Paper-stated FE-vs-experiment discrepancy:** neither paper gives a number, so the amplitude limit is 15%.
4. **Diligent experiment:** see §7d.

## 7. Decisions needed before Stage 1

- **a. Fromme:** please supply the PDFs (§1). The A0-scattering case is not planned until then.
- **b. Santoni square PWAS.**
  - The Q5 PZT body (`sparse_pzt.build_body` → `rim_patch.conforming_disk`) builds disks only.
  - A disk substitute would move the tuning frequencies by about 20%: the zeros of a square follow sin(ka), a disk's follow J1(ka), giving ka = π vs 3.83. So a disk cannot fairly test Fig. 6.
  - Options:
    1. Add a square-body option (new code, off by default, with its own test) and run Fig. 6.
    2. Drop Santoni Fig. 6, and with it this PZT-coupling check against experiment.
- **c. Diligent source.** EMATs (radial Lorentz forces) cannot be represented: the engine excites only through PZT bodies. Options:
  1. A small NCE51 disk as a stand-in emitter. On the axis, the source directivity cancels in the reflected/incident ratio, and the mid-thickness probe removes A0.
  2. Add an off-by-default prescribed-nodal-force source (new code). This would also allow the paper's ring source (like-for-like with its FE) and the plane-wave figures 4.9 and 4.16.
- **d. Diligent experimental points.**
  - 18 points are drawn, but the text gives 15 (3 holes × 5 frequencies). Their D/λ values do not fall on the 15 values computed from Table 2.1, so they cannot be assigned to hole and frequency.
  - Proposal: simulate all 15 (D, f) cases. Judge each experimental point against our simulated reflection ratio interpolated at that point's D/λ, separately per hole size, and pass a point if it agrees with any hole's curve.
  - The alternative is to report Diligent as "inconclusive (point mapping)".
- **e. Wandowski bottom-surface PZTs.** Bodies attach only to the top surface. Options:
  1. Use area-averaged surface-strain proxies for both receivers, as in the earlier run-000. Arrival times are only weakly affected.
  2. Add bottom-surface bodies (new code).
  - In either case the .mat file would be copied, read-only and hash-checked, into this worktree's outputs.
- **f.** Approve the §6 interpretations and the run list in §5 (11 runs, about 52 min projected, plus about 60 min of sensitivity runs).

Backup: `E:\TRAXIS Project Outputs\validation-literature\` with `SHA256-manifest.csv` (sources, digitised data, overlays, plan).
