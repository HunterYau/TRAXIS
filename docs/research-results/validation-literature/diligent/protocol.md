# Diligent (2003) Fig. 5.11: Stage 1 protocol, fixed before any Diligent run (2026-12-14)

Thresholds are the user's (fixed in the Stage 0 request); this file fixes how they are applied.

## Solver and source
- Stack: `SolverConfig(time_scheme='cd')` (no "dataset" profile exists), bare plate through the new, off-by-default
  `traxis/q5_force_source.py` (test: `tests/test_q5_force_source.py`). Items a, b and i act on PZT bodies; there are none here.
- Source: radial body force, uniform through the thickness, on a 4 mm radius disc (EMAT stand-in: near-pure S0, no A0, no SH0).
  For Diligent's own FE (a 120 mm ring source), the same disc is placed at the ring centre.
- Material: `configs/validation-literature/materials/diligent2003-aluminium.json` (Table 2.1).
- Receiver: S0 channel = (u_x top + u_x bottom)/2 at the receiver node on the axis. Variants: u_x top only (EMAT-like
  surface), and u_x top averaged over ±9 mm along the axis (aperture).
- Band-limited only: every quantity comes from 5-cycle Hann bursts convolved with the impulse response.

## Frame-width check (done before the main runs; WIDTH-041 / WIDTH-161)
- The absorbing frame reflects waves that graze along it. With 41 mm of free half-width, the amplitude at 700 mm is
  2× the Hankel law. With 161 mm and a gated direct packet, the error is ≤ 1.4% to 390 mm at 150 kHz, but 3.7% at 435 mm.
- Domain: limited by RAM (7.2 GB free). Experiment geometry has a free half-width of 162.5 mm; FE geometry 230 mm.

## Geometry
- Experiment (p. 94): emitter d_e = 125/130/140 mm before the leading edge of the hole, receiver d_r = 300/300/250 mm
  further away (D50/D40/D30). Plate 3 mm, holes 50% deep. Each hole is run healthy and defect on the same mesh.
- FE (p. 90, 98, 101): 5 mm plate, source centre 1020 mm from the leading edge of the hole, receiver 425 mm before the
  hole, D = 30/36/50/57/60/66/72 mm. Defect runs only, with incident and reflection gated in the same record (as
  Diligent's FE). One healthy plain run (FE-H) gives the background and the spreading check.

## Ratio
- Gates (c_g = S0 group velocity at the burst centre f):
  - incident: [t_i - 1/f, t_i + 6/f], with t_i = (source-to-receiver distance)/c_g;
  - reflection: [t_n - 1/f, t_f + 6/f], with t_n = (source to leading edge + leading edge to receiver)/c_g and
    t_f = t_n + (2D + (pi - 2)D/2)/c_g (far edge plus creeping).
- R(f) = |spectrum of the gated reflection at f| / |spectrum of the gated incident at f|.
  - Experiment geometry: reflection = defect - healthy, incident from the healthy run.
  - FE geometry: both from the defect run.
- Time-domain envelope-peak ratio (Fig. 5.9 method): reported, not judged.

## Normalisation of experiment-geometry ratios to Diligent's FE geometry (p. 98-99, Eq. 3.5)
- Nominal: R_norm = R_raw × sqrt(595/1020) / sqrt(d_r/d_e). Amplitude decays as 1/sqrt(distance from the source
  centre); the incident is taken at the leading edge of the hole. Factors: D50 0.4930, D40 0.5028, D30 0.5716.
- Sensitivity variants (post-processing only; low/high = the extremes over the variants):
  - FE path 900 mm instead of 960 mm (p. 98 vs p. 101);
  - incident taken at the hole centre instead of the leading edge;
  - D30 receiver at 390 mm rescaled to 425 mm (reflected spreading, Eq. 3.5).

## Judging
- Experiment points (18), at our curve with the same D/lambda (lambda = S0 phase velocity / f, Table 2.1, 3 mm):
  - Each hole's curve is evaluated over burst centres of 120-340 kHz.
  - |R_sim - R_exp| / R_exp ≤ 15% → PASS.
  - R_exp < 0.023 → "inconclusive (digitising)".
  - The 18 points are not attributed to hole and frequency (Stage 0 §7d), so the primary verdict passes a point if it
    agrees with any covering hole curve. A strict count (agrees with every covering hole curve) and the per-hole
    deviations are also reported.
- Diligent's FE points (79), at our FE-geometry curve for the marker's diameter at the f giving the point's D/lambda (5 mm):
  - Judged only for 50 ≤ f ≤ 200 kHz (frame-qualified and mesh-resolved band); otherwise "not judged (band)".
  - ≤ 5% → PASS.
  - R_FE < 0.068 (digitising error 0.0017 > half of 5%) → "inconclusive (digitising)".
- Domain rule:
  - The spreading error is |gated amplitude / Hankel law - 1|, normalised at r = 123 mm, at each leg distance used.
    Legs: experiment (WIDTH-161): d_r, d_e, and receiver-to-hole from the near to the far edge; FE (FE-H): 595 mm,
    1020-1092 mm and 425-497 mm.
  - If the error exceeds half the tolerance (7.5% experiment, 2.5% FE), the point is "inconclusive (domain)".
- The 15 nominal (D, f) cases (f = 150/190/220/270/340 kHz) are tabulated with R_norm and D/lambda.

## Sensitivity
- Hole depth 45% / 55% (D50, healthy and defect each).
- Normalisation variants, receiver variants (top surface, ±9 mm aperture).
- Report whether any verdict changes.
