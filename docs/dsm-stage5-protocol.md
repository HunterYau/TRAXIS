# DSM Stage 5 protocol: method tests (limits fixed before any Stage 5 run or comparison)

Written 2026-12-20, before any Stage 5 simulation and before any method-vs-direct comparison. No limit is looser than
1 %. Each simulation is ≤ 15 min of time stepping. If a definition turns out to be wrong, the original result and the
fix are both kept.

## Test plates (`examples/dsm_stage5.py`)
Same PZTs, bond, mesh rules (h = 2.5 mm Q5, two layers with the interface at the recess floor), 40 × 2 mm recess patch
and dataset profile as the validation plate.

| plate | size | edges | recesses | PZTs | map groups | record |
|---|---|---|---|---|---|---|
| abs | 360 × 360 mm | 100 mm absorbing frame, all four edges (cubic mass-proportional, η_max = 9·5400·4/0.1 s⁻¹) | C (180, 180) | T (180, 105), R (255, 205), S (130, 245) | C, Cs = C + (10, 0) mm | 250 µs, window 0–200 µs |
| free | 380 × 280 mm | free | A (115, 140), B (265, 140) (edge gap 110 mm = the Stage 1 safe gap) | T (180, 70), R (220, 212.5), S (100, 215) | A, B, Bs = B + (10, 0) mm | 300 µs, window 0–250 µs |

- Every map ring node and every recess (to 65 mm) has η = 0. The PZT patches touch the frame onset, where η ≤ 1.4 s⁻¹.
- Runs per plate:
  - healthy T, R, S with maps (incident maps and receiver maps);
  - single defect, transmitter T (abs: C; free: B);
  - free plate only: two defects, transmitter T.
- Pairs: T→R and T→S.
- Bursts: 50, 100, 150, 200, 250, 270, 285, 300 kHz.
- Processing as Stage 6: the direct signal is the v3 rule (burst, then `band_v4`, then the window). The assembled V^sc
  is synthesised on the 900 µs grid with W4, then the burst and the window.
- Signal compared: s = V^defect − V^healthy (the 2D-proof convention).
- Metric: `traxis.mesh_pass_metrics.windowed_errors` (envelope, phase in periods).
- Judged rows: ‖s_dir‖ ≥ 1 % of the larger of the two receivers' ‖s_dir‖ (same transmitter and burst).

## Tests and limits

| # | Test | Limit |
|---|---|---|
| 5.1a | Wavenumbers of S0, A0, SH0 from the discrete plate cells vs exact Rayleigh–Lamb / SH theory (`traxis.lamb_exact`), all 404 bins | \|Δk/k\| ≤ 1e-3 |
| 5.1b | Pairing constant: \|W_{n,i}·ω/(2i) − 1\| for every wave and order 0..N_inc at r = 25, 30, 35 mm, all bins | ≤ 1e-3 |
| 5.2 | Decomposition, synthetic: S0, A0, SH0 plane waves (3 directions, 5 bins 50–450 kHz) sampled at the real ring nodes of group C and fitted with the k·r rule (N = ⌈k_max r_max⌉ + 10). (i) Fitted Lamb coefficients vs Jacobi–Anger; (ii) field reconstructed at 500 independent points inside r ≤ 35 mm | (i) and (ii) each ≤ 1e-3 relative to the largest |coefficient| / the field RMS |
| 5.3 | Decomposition vs map: relative fit residual of the abs-plate healthy maps (T, R, S) at C, every bin with W4 > 0 and group spectral energy ≥ 1e-3 × its maximum | ≤ 1e-2 |
| 5.4a | Healthy reciprocity, direct runs: V_R^{(T)} Q_R^{(R)} vs V_T^{(R)} Q_T^{(T)} (and T↔S), as bursts on the window (abs plate) | envelope ≤ 1e-3, phase ≤ 1e-3 periods |
| 5.4b | Assembled reciprocity: the scattered charge products from the assembly, T→R vs R→T (and T↔S), abs plate | envelope ≤ 1e-2, phase ≤ 0.005 periods |
| 5.5 | Zero table: the assembly with T ≡ 0 | V^sc ≡ 0 bitwise, prediction ≡ healthy direct bitwise |
| 5.6a | Synthesis: synth(DFT₉₀₀(x)) = x for 450 µs records | ≤ 1e-12 relative |
| 5.6b | The assembled route (W4 on the 900 µs grid, then burst) vs the direct v3 route (burst, then band_v4) on the same record, window 0–400 µs | report only: this is the record-end ("cut") artifact |
| 5.6c | Reproduce the 2D proof: the Stage 4 band / burst / metric code applied to the 2D-proof v2 inputs (`outputs/dataset-2d-proof`, SHA256 checked against the v1 manifest) with the v2 band W, Case A, both orders and components, 6 bursts | every envelope and phase within 1e-6 relative of `results_v2.json` |
| 5.7 | **Absorbing edges, single recess** (abs plate, C), T→R and T→S, bursts 100–300 kHz judged | **envelope ≤ 0.5 %, phase ≤ 0.005 periods** |
| 5.8a | Free edges, single recess (free plate, B), no wall correction | report only |
| 5.8b | Free edges, single recess, with the wall correction | envelope ≤ 1 %, phase ≤ 0.005 periods |
| 5.9 | Free edges, two recesses (A + B), wall correction plus all orders of defect–defect interaction | envelope ≤ 1 %, phase ≤ 0.005 periods |
| 5.10 | **Negative controls** on 5.7 and on 5.8b: (i) table × 1.1; (ii) table × (−1); (iii) defect shifted 10 mm (assembled at Cs / Bs); (iv) wrong transmitter (R's incident map with T's direct record) | each must **clearly fail**: worst judged envelope or phase ≥ 3 × its limit, AND the median judged row over the limit. **If any control does not clearly fail: STOP.** |
| 5.11 | Independence: the direct reference's code path (records → bursts → band_v4 → metric) imports no module of the assembly (`traxis.dsm_method`, `examples.dsm_assemble`, table and map modules), checked by an import audit in a fresh process. The only direct data the assembly uses are the healthy records V_m^{h,(a)} (self term) and the transmitter's w (charge Q); this is listed | audit clean |

### Pre-registered notes
- **5.7, 50 kHz burst: reported, not judged.** The 2D-proof absorber scan (`docs/dataset-2d-proof-v2.md`) measured the
  same cubic profile. Its reflection scales with frequency × layer length: about 1.2e-2 at 7.2 kHz·m. For the 0.1 m frame,
  S0 reflection is therefore at the percent level below about 70 kHz, which is inside the 50 kHz burst's band (30–70 kHz).
  A recess → frame → recess round trip (not in the method without a wall model) then adds about |T|·R·spreading ≈ 0.3 ·
  1e-2 · 0.5, which is about the 0.5 % limit. At 100 kHz and above, R ≲ 5e-4.
- **5.8a** is expected to fail: the recess → wall → recess paths are missing.
- **5.8b / 5.9 / the wall correction.** If the wall correction is not finished when the free-plate runs are analysed,
  5.8b and 5.9 are reported as "not run", not as passes.
- **5.10 clear fail.** "Clearly" is defined above so that a control near the limit counts as a STOP, not a pass.
- **Negative-control expectations (for the report):**
  - × 1.1: about 10 % envelope;
  - × (−1): about 200 %;
  - 10 mm shift: phase k·10 mm (≥ 0.09 periods at 50 kHz S0, more for A0);
  - wrong transmitter: unrelated signal.

## Resources
- Before each run: RAM available ≥ 5.0 + 1.5 GB, swap < 4 GB, C: ≥ 11 GB free, GPU < 1500 MiB in use (`guarded`).
- abs: 17.97 M plate DOFs, 54,208 steps. free: 15.57 M, 65,050 steps. Expected 13–14 min of stepping each, at the
  measured 0.81 ns per DOF-step of the 500 mm plate.

## Records
- Results: `docs/research-results/dsm/stage5/`.
- Runs: `outputs/dsm/stage5/<edges>_<variant>_<tx>[_map]/` with result.json and SHA256.
- Commit before any run (this file) and after each test group. Tag `dsm-stage5-done` when the stage is complete.
