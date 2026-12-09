# Adaptive S0/A0 arrival times before and after the defect

Branch `research/defect-spatial-accuracy`. This is postprocessing only: it reads the archived coarse and fine recordings of
`defect-2026-12-07-sab0pq25ygqezk` read-only.
- No plate propagation (full or shortened) and no RunPod operation was run. The analysis log records `new_plate_steps = 0` and
  `RunPod_operations = 0`.
- The input SHA-256 hashes before and after the run are identical (`inputs_unchanged = true`).
- Solver, integrators, LTS, stability, analytical dispersion, primary arrival and convergence metrics are untouched.
- The only edits to existing tracked files are the two opt-in `modal_histories` recording hooks in
  `traxis/defect_scientific_recording.py` and `traxis/defect_scientific_post.py`. They are disabled by default.
- No alignment, window or estimator in this work feeds back into a primary convergence score.

This analysis supersedes `docs/modal-arrival-qualification.md`, which is kept unchanged as the earlier result. The section
"Defects found in the earlier analysis" below explains what changed.

Evidence is in `docs/research-results/modal-arrival-adaptive/`:
- `arrivals.csv`, `discrepancies.csv`, `paths.csv`, `voltage.csv` and the full `results.json`;
- `calibration.json`;
- `benchmark/` (calibration seeds, held-out seeds and a superseded run);
- `overfit-investigation.json`;
- `figures/`.

Large per-task modal histories (`products/*.npz`, `cache/`, `state.json`) stay in the ignored `outputs/modal-arrival/` folder
and can be regenerated with the commands at the end.

## Geometry and analysis regions

- Plate: 500 × 500 × 3.175 mm aluminium (E = 68.9 GPa, ν = 0.33, ρ = 2700 kg/m³).
- Defect: bottom recess, 30 mm diameter and 1.5 mm deep, at (250, 250) mm. The floor left under it is 1.675 mm.
- Transducers: actuator at x = 150 mm and receiver at x = 350 mm (both at y = 250 mm). PZT radius is 3.5 mm.
- Recording: top-surface line y = 250 mm, 150–350 mm, at its actual nonuniform node positions. Duplicate requests are removed
  and nothing is regridded.

The two regions are analysed independently, bounded by the edges of the scatterers (PZT radius and recess radius):

| region | raw extent | reference point | spreading origins (primary model) |
|---|---|---|---|
| upstream (actuator → defect) | 153.5–235 mm, less near-field margin | x = 200 mm | forward: cylindrical from actuator; backward: cylindrical from defect |
| downstream (defect → receiver) | 265–346.5 mm, less near-field margin | x = 300 mm | forward: cylindrical from defect; backward: cylindrical from receiver |

## Method

1. **Free-wavenumber, free-polarisation branch fit.** In every frequency bin, the actual nonuniform (x, u_x, u_z) histories
   are fitted by variable projection with a forward and a backward wave of each branch from its declared origin.
   - Wavenumbers are free unknowns. Analytical k never enters the fit, the bounds or the starting values.
   - Labels come only from the polarisation MAC (≥ 0.90) against the measured u_x/u_z character.
   - Models are nested by BIC, checked by held-out cross-validation and HC3 covariance, and gated on condition number.
   - Two branches closer than the Rayleigh resolution 2π/aperture are merged into one branch, because the aperture cannot
     resolve them.
   - A failed warm start falls back to a global search.
2. **Analysis window from the data, not from an analytical arrival.** The window ends at the first quiet gap in the aperture
   envelope energy, followed by a one-sided cos² taper of 2/fc.
   - Three variants are run: *independent* (per mesh), *common* (the later of the two mesh ends, so both meshes see the same
     physical window) and *quietest*.
   - The Hilbert envelope is zero-padded to at least 2× the next fast FFT length. This removes the circular wrap that
     contaminated the earlier analysis.
3. **Near-field margins from computed decay lengths.**
   - A SAFE quadratic eigenproblem K0 + kK1 + k²K2 gives the slowest evanescent decay length L in the 3.175 mm plate
     (3.2–5.8 mm) and in the 1.675 mm floor (1.4–2.5 mm). Every root satisfies the Rayleigh–Lamb equation to about 1e-9.
   - Margins of 0–4 L are swept. The selected margin is the smallest n that both meshes share and beyond which the E1 arrival
     moves by less than 0.05/fc (figure `nearfield-margin-sensitivity.png`).
   - Selected margins (upstream / downstream): 50 kHz 1 / 2 (downstream did not converge, so the default 2 L is used and
     flagged); 100 kHz 0 / 1; 150 kHz 0 / 2; 200 kHz 1 / 3; 250 kHz 1 / 3; 300 kHz 2 / 3.
4. **Four arrival estimators.**
   - E1: envelope peak of the band-limited (0.6–1.4 fc) separated forward history at the reference point. This is the primary
     estimator.
   - E2: source envelope peak plus the source-relative group delay.
   - E3: Theil–Sen track of the packet peak across all retained points.
   - E4: envelope peak of the point-retaining history at the recorded reference node.
   - Group velocity comes from a weighted quadratic fit of the measured k(f). It is checked against the bulk longitudinal
     speed and against the independent E3 packet-track speed.
5. **Path attribution.** Packets are matched to hypotheses built from *measured* upstream velocities and anchors: direct,
   transmitted through the floor, S0↔A0 converted, defect-reflected, edge-reflected and receiver-reflected.
   - Floor velocities are analytical for 1.675 mm with a declared 5% σ.
   - Two hypotheses inside one packet's FWHM give `overlapping_paths`; a second hypothesis inside 10% support gives an
     `*_overlap_risk` flag.
   - Floor-mode variants that enter and leave the defect in the same mode (for example A0→A0(floor)→A0 and A0→S0(floor)→A0)
     are reported as one **transmitted** arrival. A 5-cycle burst cannot separate them.
   - An S0↔A0 change inside the packet still blocks attribution.
6. **Receiver voltage** (x = 350 mm, a PZT electrical signal, not a displacement). Voltage envelope packets are attributed
   only when exactly one mechanically timed hypothesis lies within max(3σ, 0.25/fc + R_PZT/cg). This is timing attribution,
   not a modal decomposition of the voltage.

### Uncertainty and reliability

The uncertainty half-width u is the largest of:
- a 2 ns floor;
- a ground-truth-calibrated method floor (per-frequency p95 of the E1 error);
- the shift seen in each variant: common window, quietest window, 0.5–1.5 fc band;
- the half-range of the margin plateau;
- the shift from alternative spreading models that still identify the mode.

u is not a guaranteed confidence interval. On held-out synthetic data it covers the truth in 94% of cases (below).

Reliability classes (T = 1/fc):

| class | conditions |
|---|---|
| **qualified** | all of: u ≤ 0.1 T; identified in every window and band variant; E3 and E4 within 0.25 T of E1; not a weak mode (median power fraction ≥ 0.1); strongest packet uniquely attributed as **direct** or **transmitted** |
| **conditional** | u ≤ 0.25 T, no lost variant, and an allowed path status |
| **tentative** | anything else that is identified. Any class drops to tentative when the k(f)-slope group velocity exceeds the bulk longitudinal speed (6149 m/s) or differs by more than 15% from the packet-track speed |
| **unresolved** | no arrival is reported |

## Ground-truth validation (synthetic, labelled simulated)

`examples/modal_adaptive_benchmark.py` builds synthetic recordings from:
- the archived drive bursts on the real nonuniform point sets;
- deliberately non-analytical wavenumbers;
- cylindrical spreading, backward reflections and noise;
- weak, absent and converted modes, and a spreading-model mismatch.

There are 9 scenarios × 6 frequencies. Calibration used seeds 0–1. **Held-out validation used seeds 2–3**, with independently
perturbed parameters, and the calibration script refuses overlapping seeds.

| held-out metric (108 cases) | value |
|---|---|
| present modes / missed | 192 / 5 (all weak-S0 or merged converted packets) |
| false detections on absent modes | 0 / 24 (95% upper bound 0.12) |
| E1 error, median / p95 | 0.0029 T / 0.018 T |
| E2, E3, E4 error, median | 0.012 T, 0.0088 T, 0.0086 T (E1 is the most accurate, so it is primary) |
| coverage of u, with calibrated floor | **176 / 187 (94%)** |
| coverage, sensitivity terms only | 53 / 187 (28%): sensitivities alone understate the error |
| misses by scenario | weak_S0 16/19, converted_S0_to_A0 17/24; all other scenarios ≥ 23/24 |
| separation-only E1 error (vs identically band-limited truth) | median 4e-5 T, p95 1.8e-3 T |
| median cost per case | 3.5 s (local CPU) |

Calibrated floors, in carrier periods: 50 kHz 0.0096, 100 kHz 0.063, 150 kHz 0.0097, 200 kHz 0.0098, 250 kHz 0.010,
300 kHz 0.018. The 100 kHz floor is about 6× larger: there, the 5-cycle bandwidth over the 81 mm aperture leaves S0 and A0
only marginally resolvable.

At 300 kHz the synthetic converted S0→A0 packet is separately attributable; it is flagged as an overlap risk at 250 kHz and
merges with the direct packet at ≤ 200 kHz. With strong backward energy at 250–300 kHz no quiet window exists, and the method
correctly reports no window rather than an arrival.

## Results: mechanical arrivals (E1, from drive start)

Upstream reference x = 200 mm; downstream reference x = 300 mm. "±" is the u half-width. Power is the median modal power
fraction near fc. cg is the k(f)-slope group velocity. Full columns, including all four estimators, sensitivities, residuals
and modal purity, are in `arrivals.csv`.

| f kHz | region | mode | coarse µs | fine µs | ± ns | class (coarse / fine) | path (fine) | MAC | resid (fine) | power | cg fine m/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | up | S0 | 59.33 | 59.78 | 1628 / 1569 | tentative / tentative | direct | 0.99 | 0.030 | 0.02 | 8473 ✗ |
| 50 | up | A0 | 73.64 | 73.75 | 192 | qualified / qualified | direct | 1.00 | 0.030 | 1.00 | 2123 |
| 50 | down | S0, A0 | — | — | — | unresolved | (no quiet window: A0 tail reaches the edge reflection) | | 0.054 | | |
| 100 | up | S0 | 34.19 | 34.23 | 626 | tentative / tentative | direct | 0.97 | 0.119 | 0.07 | 5924 |
| 100 | up | A0 | 43.90 | 44.14 | 626 | tentative / tentative | direct | 1.00 | 0.119 | 0.93 | 2643 |
| 100 | down | S0 | 53.47 | 53.49 | 626 | tentative / tentative | transmitted | 0.95 | 0.105 | 0.02 | 2607 ✗ |
| 100 | down | A0 | 84.28 | 84.89 | 626 | qualified / qualified | transmitted | 1.00 | 0.105 | 0.97 | 2728 |
| 150 | up | S0 | 25.98 | 26.02 | 64 | qualified / qualified | direct | 0.99 | 0.136 | 0.12 | 5918 |
| 150 | up | A0 | 33.73 | 34.12 | 64 | qualified / qualified | direct | 1.00 | 0.136 | 0.89 | 2889 |
| 150 | down | S0 | 44.51 | 44.54 | 64 | conditional / conditional | transmitted | 0.98 | 0.121 | 0.03 | 4891 |
| 150 | down | A0 | 69.86 | 70.86 | 64 | qualified / qualified | transmitted | 1.00 | 0.121 | 0.95 | 2932 |
| 200 | up | S0 | 22.06 | 22.05 | 49 | qualified / qualified | direct | 1.00 | 0.038 | 0.14 | 5304 |
| 200 | up | A0 | 28.73 | 29.07 | 49 | qualified / qualified | direct | 1.00 | 0.038 | 0.89 | 3026 |
| 200 | down | S0 | — | 41.41 | 49 | unresolved / conditional | transmitted | 0.99 | 0.158 | 0.06 | 5088 |
| 200 | down | A0 | — | 63.85 | 49 | unresolved / qualified | transmitted | 1.00 | 0.158 | 0.91 | 3006 |
| 250 | up | S0 | 19.70 | 19.73 | 40 | qualified / qualified | direct | 1.00 | 0.050 | 0.22 | 5132 |
| 250 | up | A0 | 25.21 | 26.08 | 40 | qualified / qualified | direct | 1.00 | 0.050 | 0.79 | 3133 |
| 250 | down | S0 | — | 39.05 | 40 | unresolved / conditional | transmitted (overlap risk) | 0.99 | 0.161 | 0.06 | 5154 |
| 250 | down | A0 | — | 59.47 | 40 | unresolved / qualified | transmitted | 1.00 | 0.161 | 0.92 | 3211 |
| 300 | up | S0 | 18.18 | 18.26 | 61 | tentative / qualified | direct | 1.00 | 0.038 | 0.35 | 5133 |
| 300 | up | A0 | 22.23 | 24.12 | 61 | qualified / qualified | direct | 1.00 | 0.038 | 0.65 | 3192 |
| 300 | down | S0 | — | 38.01 | 61 | unresolved / conditional | transmitted | 1.00 | 0.129 | 0.09 | 5256 |
| 300 | down | A0 | — | 56.68 | 61 | unresolved / qualified | transmitted | 1.00 | 0.129 | 0.89 | 3186 |

✗ = failed the velocity consistency check, so the arrival is capped at tentative. The 50 kHz upstream S0 packet moves faster
than the bulk longitudinal speed on both the k(f) slope and the packet track: at 50 mm from the actuator (half an S0
wavelength) it is not yet a clean propagating packet. At 100 kHz the downstream S0 slope is A0-like because S0 carries only 2%
of the power there.

Totals for the 48 mesh × frequency × region × mode cases: upstream 17 qualified and 7 tentative; downstream 7 qualified,
5 conditional, 2 tentative and 10 unresolved.
- All downstream A0 arrivals that are resolved are qualified as transmitted.
- Downstream S0 is never qualified, because it is a weak mode (2–9% of the power) and leakage from A0 cannot be excluded.
- The coarse mesh is unresolved downstream at 200–300 kHz. Its residual is 0.20–0.28 and only 3–60% of the band qualifies,
  against ≥ 98% on the fine mesh. The method reports these cases as unresolved rather than forcing an arrival.
- The other reasons for the tentative and conditional rows are listed per row in `arrivals.csv` (`lost_in_variants`,
  `weak_mode_leakage_risk`, `group_velocity.physically_consistent`).

### Coarse − fine discrepancies (`discrepancies.csv`)

| f kHz | region | S0 Δ µs (periods) | A0 Δ µs (periods) | A0 resolved? |
|---|---|---|---|---|
| 50 | up | −0.45 (−0.023) | −0.10 (−0.005) | no |
| 100 | up / down | −0.04 / −0.03 | −0.24 / −0.61 (−0.06) | no |
| 150 | up / down | −0.04 / −0.03 | **−0.39 / −1.00 (−0.06 / −0.15)** | yes |
| 200 | up | +0.02 | **−0.33 (−0.07)** | yes |
| 250 | up | −0.03 | **−0.87 (−0.22)** | yes |
| 300 | up | −0.08 | **−1.89 (−0.57)** | yes |

- **S0 agrees between meshes within its uncertainty at every frequency.**
- **A0 arrives earlier on the coarse mesh by a resolved amount that grows with frequency.** The common-window variant gives
  the same Δ to within 0.01 µs, so this is not caused by the adaptive windows.
- The measured wavenumbers point to the same cause (figure `numerical-dispersion.png`). The coarse upstream A0 k(f) falls
  progressively below the fine mesh, by up to about 1.8% at 250–300 kHz. A lower k means a faster numerical A0 on the coarse
  mesh. This is coarse-mesh numerical dispersion; the timing method did not create it.
- The downstream A0 k is 3–4% below analytical on *both* meshes. This offset is not mesh-specific. It is reported and not
  explained; candidates are bias from the cylindrical-origin model over the finite aperture and residual scattering from the
  recess. Analytical curves were not used to correct it.

### Direct, transmitted, converted and reflected (`paths.csv`)

- Upstream forward packets are all uniquely **direct**. Upstream backward packets are **defect reflections**, and several of
  them overlap far-wall floor paths (`overlapping_paths`). Edge reflections from x = 0 are attributed separately.
- Downstream forward main packets are **transmitted** (same mode in and out). The S0↔A0-converted hypotheses lie 4–13 µs
  away and are not matched to the main packets. Receiver-PZT reflections (for example S0→receiver→A0 at 150 kHz) and
  x = 500 mm edge reflections are attributed in the backward field.
- A *separately* detected converted packet appears only where the benchmark says it can (300 kHz). Converted energy
  hidden inside a direct packet at ≤ 200 kHz is not resolvable with 5-cycle bursts; this is the main remaining coverage loss.

### Receiver voltage (PZT electrical signal at x = 350 mm, `voltage.csv`)

| f kHz | S0 voltage peak, coarse / fine µs | A0 voltage peak, coarse / fine µs |
|---|---|---|
| 50 | — / — | 147.36 / 147.90 |
| 100 | — / — | 103.37 / 103.99 |
| 150 | 52.94 / 53.39 | 86.48 / 87.88 |
| 200 | — / 51.13 | 79.30 / 80.26 |
| 250 | 48.49 / 48.91 | 75.40 / 75.42 |
| 300 | 48.02 / 47.96 | — / 72.46 |

These are envelope peaks of the **electrical voltage**. They include the PZT's finite aperture and electromechanical response,
so they are a different quantity from the mechanical arrivals above. A packet is listed only when exactly one mechanically
timed hypothesis explains it. Later packets stay `no_mechanical_hypothesis` instead of being forced (figure
`voltage-attribution-fine.png`).

## Rejected alternatives (preserved, not used)

- **Mixed-spreading model downstream.** It gives the lowest residual (down to about 0.01), but S0 MAC falls to 0.55–0.80 and
  the condition number reaches about 17–19. That is identification failure, so it was rejected (figure
  `spreading-model-identification.png`).
- **Plane-wave and source-origin models.** They put both branches on A0 and are rejected on identification. The
  defect-origin cylindrical model has a residual of 0.05–0.28 with S0 MAC 0.95–1.00.
- **Amplitude-modulated spreading (Legendre degree 1–2).** It lowers the residual 2–7×, but S0 k(f) roughness grows 3–15× and
  monotonicity breaks: a classic overfit (`overfit-investigation.json`).
- **Fixed 80 µs window used earlier.** It cut off the downstream A0 at low frequency; the adaptive 100 kHz downstream window
  ends at about 143 µs.
- **Uncapped synthetic band** (`benchmark/superseded-002-uncapped-band.json`). It exceeded the dispersion guard and was
  replaced by a band capped at 470 kHz.
- **Sensitivity-only uncertainty.** Held-out coverage was 28%, which is why the calibrated floor was added.

## Defects found in the earlier analysis (`docs/modal-arrival-qualification.md`)

- **Stale warm starts.** A warm start chained from a degenerate earlier bin produced coincident-k fits. 558 of 6468 archived
  bins are affected (residual of about 0.93). Fixed in `traxis/modal_pipeline.py` and in the new code. The archived earlier
  results are kept as they were and are not regenerated.
- **Circular Hilbert envelope wrap.** Fixed with zero padding (`padded_analytic`) and validated to < 2 ns subsample timing on
  synthetic bursts. An apparent "early-time energy" that was seen while developing this analysis came from that wrap, not
  from the physics.

## Limitations

- Downstream S0 is weak (2–9% of the power) and remains conditional or tentative. The weak_S0 benchmark shows the coverage
  loss for such a mode (16/19).
- The 50 kHz downstream region has no quiet window inside the record, so it is unresolved.
- Coarse-mesh downstream fits above 150 kHz do not qualify.
- Calibrated coverage applies to the synthetic scenarios only. It does not bound real-plate model error beyond what those
  scenarios represent.
- Only top-surface u_x/u_z on one line was available. `configs/research/modal-history-recording.example.json` and the opt-in
  `modal_histories` hooks provide optional top/bottom and through-thickness recording for future runs. Recording only; it was
  not run here.
- The figures use the project blue/orange pair (S0 or fine = #257de0, A0 or coarse = #f47230), and identity is also encoded by
  marker and line style. Node.js is not installed here, so the palette validator script was **not** run.

## Reproduction (local; about 2.5 min analysis, about 7 min per benchmark seed pair, peak RAM < 3 GB)

```bash
export PYTHONPATH="outputs/modal-arrival/python-libs;."   # h5py for the archive reader
RUN="E:/TRAXIS Project Outputs/runpod-results/defect-2026-12-07-sab0pq25ygqezk/results"
python -m examples.modal_adaptive_benchmark --run "$RUN" --seeds 2 --seed-offset 0 --output outputs/modal-arrival/adaptive-benchmark-003
python -m examples.modal_adaptive_benchmark --run "$RUN" --seeds 2 --seed-offset 2 --output outputs/modal-arrival/adaptive-benchmark-heldout-001
python -m examples.modal_adaptive_calibrate --calibration outputs/modal-arrival/adaptive-benchmark-003 \
       --heldout outputs/modal-arrival/adaptive-benchmark-heldout-001 --output outputs/modal-arrival/adaptive-calibration-001
python -m examples.modal_adaptive_reprocess --run "$RUN" --output outputs/modal-arrival/adaptive-recordings-001
python -m examples.modal_adaptive_assemble --run "$RUN" --output outputs/modal-arrival/adaptive-recordings-001 \
       --calibration outputs/modal-arrival/adaptive-calibration-001/calibration.json
python -m examples.modal_adaptive_figures --analysis outputs/modal-arrival/adaptive-recordings-001 --run "$RUN" \
       --benchmark outputs/modal-arrival/adaptive-benchmark-heldout-001 --output outputs/modal-arrival/adaptive-figures-001
python -m unittest tests.test_modal_adaptive tests.test_modal_adaptive_assembly
```
