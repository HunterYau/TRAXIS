# DSM Stage 6: "second hits" measurement on the 500 mm plate (no wall correction): pre-registration

Written 2026-12-21, before any Stage 6 assembly or comparison was run. No Stage 6 comparison has been run before this
(docs/research-results/dsm/stage6/ does not exist yet). Driver: `examples/dsm_stage6_second_hits.py` (new file).

## Question
Every edge bounce between a PZT and a defect is in the method already: the healthy maps include the edges, and the
receiver maps are used through reciprocity. Only defect → edge(s) → defect paths are missing. These are the "second
hits": back to the same defect, or for A + B to the other defect. This measures how large they are, and when they arrive.

## Data (existing only)
- **Direct runs:** Stage 3, `outputs/dsm/stage3`: healthy_P1_map, healthy_P2_map, single_P1, single_P2 (recess B),
  two_P1, two_P2 (A + B).
  - Every file used is checked against the SHA256 manifest `docs/research-results/dsm/stage3/manifest.json` before use.
  - On a mismatch: STOP.
- **Recess table:** 40 × 2 mm, `dsm_assemble.load_table()`.
- **Geometry:** plate 500 × 500 mm, free edges, 3.175 mm aluminium; A (180, 300) mm and B (300, 150) mm, both
  Ø 40 mm × 2 mm. PZTs at `dsm_stage1.PZT8`, R = 3.5 mm.

## Method assembled (no second hits)
- **Shared settings:** method v2 maps (amendment 1: split 225 µs, ramp 25 µs, map taper from 400 µs), as
  `dsm_stage6 --v2`.
- **Receiver maps:** P3..P8 by the D4 symmetry of the P1 / P2 maps (`dsm_stage6.site_fit`).
- **Single (B):** healthy incident field at B, then b = T a, then pairing with the receiver charge maps and the
  transmitter self term. No wall terms.
- **A + B:** the same for both sites, plus the open-plate A ↔ B interaction to all orders. This is the free-space Graf
  translation G in the Neumann series of `dsm_assemble_walls.assemble_walls` (walls = False, interact = True, Π at
  t0 = 420 µs, as the Stage 6 driver). There are no A → edge → B paths.

## Processing (Stage 6 protocol, unchanged)
- **Direct:** 5-cycle Hann burst on the 450 µs impulse records, then the W4 band on the full record (zero-padded to
  4n, the v3 rule), then the window.
- **Assembled:** spectra on the 900 µs period with W4 in the frequency domain, synthesised to the 450 µs record slots,
  then the same burst.
- **Signal:** s = V_m^defect − V_m^healthy.
- **Pairs and frequencies:** transmitters P1 and P2 × the 7 other PZTs, at fc = 50, 100, 150, 200, 250, 270, 285 and
  300 kHz.

## Windows
- **Cumulative:** [0, W] with W = 150, 200, 250, 300, 350, 400 µs. Metrics as `mesh_pass_metrics.windowed_errors`
  (end taper of one period inside the window), identical to the Stage 6 comparison.
- **Slices:** [0, 150], [150, 200], [200, 250], [250, 300], [300, 350], [350, 400] µs.
  - The weight of slice [a, b] is end_window(b) − end_window(a): a sin² rise over [a − 1/fc, a] and a cos² fall over
    [b − 1/fc, b]. The slices sum to the 400 µs cumulative window.
  - Metrics are as windowed_errors, on the analytic signals of the weighted records, over the support of the weight.
- **Per-pair guard window:** [0, t2(pair)] with the earliest second-hit arrival t2 defined below (same end taper).

## Limits (per transmitter, receiver, burst frequency and window)
- **Pass:** envelope ≤ 1 % and phase ≤ 0.005 periods on s.
- **Signal rule** (otherwise the row is "not enough signal yet", never a pass):
  - E_full = Σ s_dir² over the full 450 µs record of the pair at that burst frequency.
  - F = Σ (w · s_dir)² / E_full, with w the window weight.
  - **Cumulative and guard windows count if F ≥ 0.10. Slices count if F ≥ 0.02.**
  - Also, in every window, the Stage 6 receiver rule applies: ‖s_dir‖ in the window ≥ 1 % of the largest over the 7
    receivers of that transmitter and burst frequency.
- **Longest clean window:** the largest W in the list for which every counted row passes, both transmitters, all
  receivers and frequencies. Reported separately for single and A + B.

## Timing (guard against a false pass or a hidden error)
- **Assumptions:**
  - Fastest speed c = 5350 m/s, the largest S0 group velocity over the W4 band (computed from the plate's S0 k(f) on
    the assembly bins).
  - Distances run from the PZT rim (R = 3.5 mm) and the recess rim (R = 20 mm).
  - Bursts start at their arrival (causal); content before the arrival is only the leakage of the zero-phase band.
- **First echo:** t1 = [(|tx − d| − 3.5 − 20) + (|d − rx| − 20 − 3.5)] mm / c.
- **Same-defect second hit:** t2_self = t1 + 2 (e_min(d) − 20 mm) / c, with e_min the distance from the centre to the
  nearest edge (B: 150 mm, A: 180 mm).
- **Cross second hit (A + B):**
  t2_AB = [(|tx − A| − 23.5) + (min over edges |A' − B| − 40) + (|B − rx| − 23.5)] mm / c, with A' the mirror image
  of A in the edge. Likewise B → edge → A.
- **Earliest second hit of a pair:** single: t2 = t2_self(B). A + B: the minimum over t2_self(A), t2_self(B), t2_AB
  and t2_BA (each with its own first leg).
- **Guard (STOP rule):** every counted row of the guard window [0, t2], and of any cumulative window with W ≤ t2,
  must pass the limits. If one doesn't, the error is not from second hits: STOP and report. The number of counted
  guard rows is reported. If none counts, the guard is reported as vacuous, not as a pass.
- **Onset (report):** per pair and frequency, the first counted slice above the limits, compared with t2.

## Negative controls (single B, P1 and P2)
- **Controls:**
  1. table × 1.1;
  2. B shifted +10 mm in x: the fields are fitted at (310, 150) mm. These fits are not cached under the unshifted
     names.
- **Rule:** each control must clearly fail. In every cumulative window, every row counted for the real comparison must
  exceed at least one limit. If any such row passes: STOP and report. The median of max(env / 1e-2, phase / 5e-3)
  over counted rows is also reported.

## Reported (no further limits)
- Errors per window and per slice, per pair and frequency, with F.
- The fraction of E_full after each cutoff.
- Arrival times of the echo families per pair, so it is clear which echoes a cutoff removes: first echo, and echoes
  with one edge bounce on either leg. Each is given for S0 (c_g at fc) and A0 (c_g at fc).
- **Other positions (estimate):** earliest second hit and rough strength for defect centres 45 mm from the nearest edge
  (the Stage 1 rule: recess rim ≥ 25 mm from the plate edges and PZT patches), and for 50, 80 and 120 mm.

## Changes after the first results (recorded; no limit changed)
- **Pre-registered guard:** vacuous (no counted row before t2). Recorded as inconclusive.
- **Report-only diagnostics added:** residual onset, and the [0, t2'] window (examples/dsm_stage6_second_hits_diag.py).
- **Pre-registered A + B:** the interaction diverged; the original result is kept (two.json).
  - Variants: table-order truncation (two_teps*.json), and superposition without the A ↔ B interaction
    (two_super*.json).
  - The superposition variant's timing also counts the open-plate A → B path as missing.
- **Codex review (driver only, after the runs):**
  - the CLI exits on a failed self-test or on failed guard rows;
  - the interaction series is flagged when nonfinite or unconverged.

  Neither change affects any result.
