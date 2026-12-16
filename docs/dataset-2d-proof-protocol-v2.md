# Dataset method, step 1: 2D proof — protocol v2 (band-limited dataset signals)

Written 2026-12-15 and committed before any v2 analysis.

v1 is `docs/dataset-2d-proof-protocol.md` with its amendment. Its result stays on record unchanged as **v1: Case A FAIL** (worst envelope 15.0%, phase 0.0069 periods; `docs/dataset-2d-proof.md`, commit c8b32b8).

## Decision (made after seeing the v1 result)

The user decided this after seeing the v1 result and its diagnosis. The diagnosis found that the v1 error lives below about 20 kHz: there the 0.36 m absorbing layers reflect S0 and the evanescent bending near-field decays slowly. So v2 is **not** a blind test of the band choice. It tests whether the method meets the unchanged limits on band-limited dataset signals.

**One fixed band filter W(f) is applied to every dataset signal, simulated and real:**

| f | W(f) |
|---|---|
| < 20 kHz | 0 |
| 20–30 kHz | ½(1 − cos(π (f − 20 kHz)/10 kHz)) |
| 30–450 kHz | 1 |
| 450–500 kHz | ½(1 + cos(π (f − 450 kHz)/50 kHz)) |
| > 500 kHz | 0 |

W is real and non-negative (zero phase). The same W, with no per-signal tuning, is used for every simulated and every measured signal in the dataset.

**Justification:**
- The 5-cycle Hann bursts at 50–300 kHz carry negligible energy below 20 kHz. The fraction of burst energy below 20 kHz is 4.1e-5 at 50 kHz and ≤ 1.1e-5 at 100–300 kHz. The amplitude spectrum at 20 kHz is ≤ 2.3e-5 of the peak at 50 kHz, and ≤ 5.7e-3 at 100–300 kHz.
- Applied to the burst itself, W removes ≤ 1.8e-4 of its energy (relative L2 change ≤ 0.95% at 50 kHz, ≤ 0.6% at 100–300 kHz). It changes the signal the dataset sees only marginally, and identically for simulation and measurement.
- Real PZT/electronics measurements suppress the range below about 20 kHz (the transducer is far below resonance, and AC coupling and high-pass filtering are used) and don't trust it (drift, structure-borne and electrical low-frequency noise). A dataset that kept this band would train on content that measurements cannot reproduce.
- The upper ramp, 450–500 kHz, sits above the 300 kHz top burst. It keeps the A1 cut-off (about 485 kHz) out of the flat band.

## How the filter is applied

The **dataset signal** is the 5-cycle burst response, made exactly as in v1:
1. Take the impulse-response record (0–500 µs) with v1's 5 µs end taper.
2. Convolve it with the burst (`traxis.record_time.burst_response`).
3. Filter it: y_f = IDFT(W(f_k) · DFT(y zero-padded to N_f))[0 : len(y)], with N_f = next_fast_len(4·len(y)) and f_k = k/(N_f dt).

The direct reference and the assembled signal get the identical operation. The comparison is then `traxis.mesh_pass_metrics.compare(..., arrival=False)` over the whole burst-response window, as in v1.

Because the burst response ends smoothly (the tapered record is convolved with a smooth burst), the filter sees no record-end step.

## Unchanged from v1 (with its amendment)

All of these are unchanged:
- geometry, mesh, dt, σ, runs, direct reference (500 µs `src-D` − `src-H`);
- Bloch split, table, section-local receiver map, 1500 µs maps, wall correction;
- burst frequencies (50, 100, 150, 200, 250, 300 kHz) and metric.

**No new time-domain runs.** The assembled spectra are reused from the v1 analysis: `outputs/dataset-2d-proof/spectra.npz`, written by `analyze` at c8b32b8 and listed in the v1 SHA256 manifest. Both the first-hit spectra and, for Case B, the wall-corrected spectra are reused.

## Fixed limits (unchanged)

| Case | Criterion |
|---|---|
| **A (absorbing ends)** | assembled vs direct, both band-filtered: worst **envelope ≤ 0.5%** and worst **phase ≤ 0.005 periods** over both orders, both receiver components (u_z, u_x) and all 6 frequencies |
| **B (free ends)** | report per frequency the error without (first hit) and with the wall correction, and the reduction. **No pass/fail.** |

## Checks (a failure stops the work)

1. **Input integrity:** the SHA256 of `spectra.npz` and of every record used matches the v1 manifest.
2. **Reproduction:** with W ≡ 1, the v2 code reproduces every v1 envelope and phase number in `docs/research-results/dataset-2d-proof/results.json` to ≤ 1e-9 relative (or 1e-12 absolute).
3. **Filter sanity:** W applied to a lone 5-cycle burst changes it by the relative L2 amounts stated above, to within 1e-3 absolute.

## Report-only items (no limits)

**Absorber requirement for the recess tables.**
- Requirement: reflection ≤ 0.002 for S0 and A0 from 20 to 500 kHz. That covers every entry of the S0/A0 block of the reflection matrix, including S0↔A0 conversion.
- Method: frequency-domain direct solves on the v1 wall strip (free left end, absorbing right end), using the v1 split and fit.
- Absorber: the module's cubic mass-proportional profile at several layer lengths, with η_max at the default ∝ 1/L and scaled ×0.5 and ×2.
- Complex frequency: σ = 1e3 /s (near-real). Spot checks at σ = 3e2 and 1e4 give the sensitivity to σ.
- Output: the layer length that meets the requirement, with any frequency where it does not, and an estimate, from theory and literature only, of whether a PML-type absorber would need less length. Nothing new is built.

**Why Case B with the wall correction still reaches 9% in v1, and what it implies for 3D.**
- Sources: v1 `diagnose` (bins below a cut replaced with the exact long-record spectrum), the v2 band-filtered Case B numbers, and a per-bin comparison of the wall-corrected spectrum with the exact spectrum from the 1500 µs defect runs.
- No new runs, unless a short frequency-domain solve is needed to separate the 2D no-spreading effect from low-frequency content.

## Outputs

- Code: `examples/dataset_2d_proof_v2.py` (new).
- Results: `docs/research-results/dataset-2d-proof-v2/`.
- Report: `docs/dataset-2d-proof-v2.md`.
- New files only. Back up to `E:\TRAXIS Project Outputs\dataset-scattering-tables\v2\` with a SHA256 manifest. Commit locally; no push.
