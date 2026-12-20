# DSM Stage 6 protocol: healthy runs and validation limits (fixed before any comparison)

Written 2026-12-20, before any healthy run and before any method-vs-direct comparison.

## Healthy runs
- Transmitters P1 and P2 on the shared mesh (`examples/dsm_stage3.py`, variant healthy, `--map`).
- Dataset profile, 450 µs.
- Map output at the 16 symmetry-image positions (Stage 1).
- Records: 8 voltages (including the transmitter's w for its charge) and the map file with SHA256.

## Signals compared
- Per transmitter a ∈ {P1, P2} and receiver m ≠ a (7 receivers each, 14 pairs), and burst fc ∈ {50, 100, 150, 200, 250,
  270, 285, 300} kHz.
- Signal: s = V_m^defect − V_m^healthy.
- Direct: the two direct runs on the shared mesh, both processed by the v3 rule:
  - 5-cycle Hann burst convolution on the 450 µs impulse records (`dataset_step2_axisym.bursts`);
  - then the W4 band on the full record (`band_v4`, 20/30/440/470 kHz);
  - then the window 0–400 µs.
- Assembled: the method's V_m^sc (frequency domain on the 900 µs grid, Stage 4) taken to a 450 µs record, then the same
  burst / band / window.

## Metrics and limits
- `traxis.mesh_pass_metrics.windowed_errors` on [0, 400 µs] (end taper one period). These are the 2D-proof and check-(b)
  metrics:
  - envelope = ‖ |A_asm| − |A_dir| ‖₂ / ‖A_dir‖₂ (analytic signals);
  - phase = energy-weighted RMS phase difference in periods.
- **Limits per pair and burst frequency: envelope ≤ 1 %, phase ≤ 0.005 periods.**
- Judged: ‖s_dir‖₂ over the window ≥ 1 % of the largest ‖s_dir‖₂ over the 7 receivers of the same transmitter and burst
  (the check-(b) rule). Unjudged rows are reported, not gated.
- Cases (each reported pass/fail by pair and frequency):
  1. single defect (B), no wall correction (open-plate table only);
  2. single defect, with the wall correction;
  3. two defects (A+B), wall correction plus defect–defect interaction.
- The healthy part is reported separately, not gated:
  - the healthy voltages from the symmetry-rotated maps vs the direct healthy runs where both exist;
  - the transmitter-charge spectra Q^(m) used for receivers P3..P8 (symmetry images of P1, P2) vs the direct ones.
- The expected table-vs-3D corner-meshing difference (check (b): about 0.6 %) is measured and reported.
