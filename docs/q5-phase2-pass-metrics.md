# Phase 2: realistic two-mesh pass test (post-processing only)

**Module.** `traxis/mesh_pass_metrics.py` computes four checks per frequency and mode. Nothing is aligned, shifted or
rescaled.
1. **E1 arrival difference.** E1 is the dd828e8 estimator: the band-limited 0.6–1.4 fc, zero-padded envelope peak.
   Pass if |Δ| < 0.05 carrier periods.
2. **Windowed envelope and phase error** over [0, first edge reflection).
   - The window end is set by geometry alone. The observer is mirrored in all four plate edges, the actuator PZT radius
     is subtracted, and the distance is divided by the analytical S0 group velocity from `analytical-reference.csv`.
     It is not tuned to the data.
   - Envelope error = ‖|a_c|−|a_f|‖/‖a_f‖.
   - Phase error = energy-weighted RMS of the analytic-signal phase difference, in carrier periods (2% = 7.2°).
   - Pass if both are < 2%. The check is not applicable when the mode's direct packet (10% envelope support) does not end
     inside the window.
3. **Defect-induced signal** (defect run − healthy run), through the same metrics. It is reported as `unavailable`
   because the archived study has no healthy companion run.
4. **Whole-record raw L2.** Reported only, never a pass criterion.

**Unit tests.** `tests/test_mesh_pass_metrics.py` has 6 tests, all passing. Synthetic Hann bursts with known delays of
0, 10 and 100 ns give:
- arrival difference within 2 ns;
- phase error equal to delay × fc;
- a 1% amplitude change shows up as envelope error 1.000% and phase error 0;
- a late reflection is excluded from the windowed metrics but dominates raw L2;
- the window-end geometry is correct.

**Archive.** `examples/q5_phase2_archive_pass.py`, read-only. Inputs:
- the E: archive's receiver voltages;
- the dd828e8 separated S0/A0 forward histories at x = 200 mm (upstream) and x = 300 mm (downstream), using the
  common-window products so both meshes share one analysis window.

Full table: `docs/research-results/q5-phase2/archive-pass-metrics.csv`. Windows end at 65–68 µs at 200 mm, 84–88 µs at
300 mm and 93–97 µs at the receiver.

| kHz | S0 Δ up / down (T) | A0 Δ up / down (T) | S0 window env/phase up | A0 window env/phase up | receiver voltage env/phase | raw L2 (V) |
|---|---|---|---|---|---|---|
| 50 | −0.023 / −0.002 ✓ | −0.005 / −0.016 ✓ | n/a (packet past window) | n/a | 2.3% / 0.3% ✗ | 14% |
| 100 | −0.003 / −0.002 ✓ | −0.024 ✓ / −0.061 ✗ | 2.6% / 0.1% ✗ | 2.3% / 1.0% ✗ | 14.7% / 4.6% ✗ | 68% |
| 150 | −0.004 / −0.005 ✓ | −0.058 / −0.150 ✗ | 2.4% / 0.2% ✗ | 4.6% / 2.4% ✗ | 11.8% / 10.1% ✗ | 141% |
| 200 | +0.004 / −0.023 ✓ | −0.066 / −0.236* ✗ | 3.0% / 0.2% ✗ | 9.2% / 4.6% ✗ | 15.7% / 15.3% ✗ | 156% |
| 250 | −0.005 / −0.005 ✓ | −0.218 / −0.434* ✗ | 2.2% / 0.3% ✗ | 13.6% / 6.4% ✗ | 20.6% / 15.4% ✗ | 122% |
| 300 | −0.023 / +0.005 ✓ | −0.565 / −0.944* ✗ | 1.7% / 0.3% ✓ | 40.4% / 13.0% ✗ | 38.7% / 13.9% ✗ | 112% |

\* At 200–300 kHz the coarse downstream separation was *unresolved* in dd828e8 (fit residual 0.20–0.28). Those
downstream A0 Δ values use unqualified fits and are indicative only.

**Reading.**
- **S0 passes the arrival test at every frequency and location** (|Δ| ≤ 0.023 T). Its windowed phase error is ≤ 0.3%
  upstream.
- The upstream S0 envelope error of 1.7–3.0% fails the 2% limit narrowly with near-zero phase error. That is an
  amplitude difference between the meshes, not a timing difference.
- **A0 fails from 100–150 kHz upward**, and its error grows with frequency and distance. This is the Q2 A0 phase-speed
  error. The pre-reflection receiver voltage fails at every frequency (env 2–39%).
- Phase error under the realistic window is still 5–15% at ≥ 100 kHz, against raw L2 of 68–156%. So even the realistic
  window shows these Q2 meshes do not converge for A0. That is consistent with the Q5 motivation and is not an artifact
  of the old L2 test.

No propagation and no RunPod operations were run.
