# Q5 speedup (a): GLL-lumped PZT body mass, plus packet-split rule 2

**Status: layout verification PASS. Full-plate lumped pair NOT STARTED.** Free RAM was 5.8–6.0 GB, below the 7 GB
start condition; Windows Update (`wuauserv`) was holding 2.6 GB. Everything is prepared to start as soon as RAM
allows.

## Goal

1. Push 1926446 and 90b9de9. **Done:** `16a00c6..90b9de9`, fast-forward, no merges.
2. Packet-split rule for future comparisons, with tests.
3. Speedup (a): GLL-lumped diagonal mass for the Q5×Q3 PZT body, as an off-by-default option.
   - Verify on the Step 5 layout first.
   - If that passes, run one coarse full-plate pair against the reference C-D/C-H.

## What was built

| File | Change |
|---|---|
| `traxis/packet_arrival.py` | Rule 2 (ambiguous splits) as the default for future comparisons; `ambiguous_split=False` reproduces rule 1; new `limit_periods` argument |
| `tests/test_packet_arrival.py` | 4 new tests: knife-edge split, ambiguous but shifted, clear split unchanged, tighter limit. 8/8 pass |
| `examples/q5_fullplate_packet_recheck.py` | Pinned to rule 1 (`ambiguous_split=False`). Re-running it reproduces the recorded `packet_recheck.json` exactly; the only change is a new per-pair `individual_peaks` flag, False in all 2303 pairs. The recorded file was restored and is unchanged |
| `traxis/pzt_lumped.py` (new) | GLL-lumped diagonal body mass: M_ii = ρ Σ_el w_i^GLL det J(x_i), same node ordering as `pzt_aniso` |
| `traxis/sparse_pzt.py` | `build_body(..., body_mass='consistent')`. Default unchanged (bitwise, tested); `'lumped'` uses `pzt_lumped` |
| `tests/test_pzt_lumped.py` (new) | 2 tests, both pass (see Tests) |
| `examples/q5_speedup_lumped.py` (new) | Layout runs (consistent / lumped / repeats), layout comparison, full-plate comparison. Criteria fixed in the docstring before any result |
| `examples/q5_fullplate_runs.py` | Off-by-default `VARIANTS` (C-D-lumped, C-H-lumped) and the `verify-variant` stage. The four reference configs still hash exactly as in the D report |
| `outputs/q5-fullplate/launch_lumped.ps1`, `queue_lumped.json` | Launcher (fresh process per run, ≥ 7 GB gate) and console queue. Not committed (`outputs/` is ignored) |

**Solver path unchanged.** The body group's fixed-count CG machinery is reused:
- the undamped lumped mass system is diagonal;
- the damped system A_c = M + dt/2·C, which adds the bond-dashpot couplings, now needs 15 CG iterations to 1e-15
  (measured at setup as before) on 26,348 nonzeros, instead of 66 iterations on 2,761,756;
- the potential CG (50 iterations) is unchanged.

## Packet-split rule 2 (for the next comparisons)

The two rules that apply to the next comparisons (`traxis.packet_arrival.arrival_row`):

1. **Packet matching (confirmed cut-offs):**
   - band-limit both signals and find envelope packets exactly as for E1;
   - significant packets are interior and ≥ 10% of the largest envelope peak; partner candidates ≥ 5%;
   - pair packets by time proximity: mutual nearest, |Δt| ≤ ½ period;
   - an unpaired significant packet fails the row; otherwise the row passes iff max |Δt|·fc < limit (0.05 periods
     for convergence, 0.005 for speedups).
2. **Ambiguous splits (new):**
   - the detector merges a peak into a stronger one when the envelope dip between them is above 0.5 of the smaller
     peak;
   - if that deciding dip ratio is in 0.475–0.525 on *either* signal, the split is ambiguous;
   - inside the time span of each ambiguous pair (union over both signals, widened by ½ period), whole packets are
     replaced by the individual envelope peaks (significant ≥ 10% with the detector's prominence; partners ≥ 5%);
   - these are matched by position with the same mutual-nearest, half-period rule. Outside those spans rule 1 is
     unchanged.

The tallest-peak E1 difference is reported alongside. No recorded result was re-judged.

## Configuration (layout verification)

- **Layout:** Step 5 main cases (`examples.q5_step5_layout`): 300 × 60 mm half model, 30 mm absorbing frame,
  PZT A at 50 mm (1 V impulse), recess at 150 mm, PZT B at 250 mm (open), NCE51, nominal 30 µm bond with damper.
- **Mesh and stepping:** coarse mesh (h 2.5 mm), 2,616,768 DOFs; dt 4.612447 ns (Step 5 common), 23,849 steps
  (110 µs); CG (50, 64); residual check every 1000 steps.
- **One difference from Step 5:** the deterministic host kernel (the full-plate setting). A fresh consistent
  reference was therefore run rather than reusing the Step 5 records.

**Criteria (fixed before any result):**
- lumped vs consistent on 5-cycle Hann bursts, (k+1)·dt labels, whole-record window;
- defect, healthy and defect − healthy, 7 channels;
- judged 100–300 kHz outside the 270/285 kHz dip;
- limits: envelope < 0.1%, phase < 0.002 periods, packet-matched arrival < 0.005 periods.

## Every run

| Run | DOFs | dt | Steps | Build | Wall | Time/step | Own stable dt (0.9 limit) | Damped-mass CG its | Max CG residual | Peak RAM | Peak GPU (incl. display) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C-D consistent | 2,616,768 | 4.6124 ns | 23,849 | 6.4 s | 282.0 s | 11.82 ms | 6.8160 ns (6.1344) | 66 | 6.3e-16 | 1.05 GB | 1.79 GB |
| C-H consistent | 2,616,768 | 4.6124 ns | 23,849 | 7.1 s | 282.6 s | 11.85 ms | 6.8160 ns (6.1344) | 66 | 5.9e-16 | 1.03 GB | 1.79 GB |
| C-D lumped | 2,616,768 | 4.6124 ns | 23,849 | 8.1 s | 133.8 s | **5.61 ms** | **6.9261 ns** (6.2335) | 15 | 6.2e-16 | 0.99 GB | 1.70 GB |
| C-H lumped | 2,616,768 | 4.6124 ns | 23,849 | 6.2 s | 139.1 s | **5.83 ms** | 6.9261 ns (6.2335) | 15 | 6.0e-16 | 0.96 GB | 1.70 GB |
| C-D lumped, repeat | 2,616,768 | 4.6124 ns | 23,849 | 4.7 s | 137.7 s | 5.77 ms | 6.9261 ns | 15 | 6.8e-16 | 0.99 GB | 1.70 GB |
| C-D consistent, repeat | 2,616,768 | 4.6124 ns | 23,849 | 4.8 s | 283.3 s | 11.88 ms | 6.8160 ns | 66 | 6.4e-16 | 1.01 GB | 1.79 GB |
| Full-plate variant check (CPU, 4 coarse builds) | 16.8M | – | – | – | ~1 min | – | – | – | – | ~2.7 GB | none |

Free RAM before the layout runs was 4.0–4.3 GB. These small tests need about 1 GB, well inside the small-test limits.

## Results

### Layout verification, lumped vs consistent: PASS

Worst value over the judged rows (35 per comparison):

| Comparison | Envelope (limit 0.1%) | Phase (limit 0.002 periods) | Packet-matched arrival (limit 0.005 periods) | Tallest-peak arrival (informational) | Unpaired packets | Verdict |
|---|---|---|---|---|---|---|
| Defect | 9.6e-7 (0.0001%) | 1.5e-7 | 5.4e-8 | 2.2e-8 | 0 | **PASS** |
| Healthy | 2.2e-6 (0.0002%) | 1.9e-7 | 4.8e-8 | 2.8e-8 | 0 | **PASS** |
| Defect − healthy | 7.7e-6 (0.0008%) | 9.7e-7 | 6.4e-7 | 2.5e-7 | 0 | **PASS** |

- **Reported-only rows** (50 kHz, 270 and 285 kHz): worst envelope 4.1e-6, phase 6.3e-7 and packet arrival
  1.5e-6 periods. All within the limits.
- **Ambiguous splits:** rule 2 was triggered in 16 / 10 / 18 rows (defect / healthy / defect − healthy). All packets
  paired.

**Stable time step.** The lumped body's coupled stable step is 6.9261 ns, against 6.8160 ns consistent, +1.6%. That
is effectively the plate-only limit (host dt 6.93 ns), so the body no longer limits the coarse step. The comparison
used the common 4.6124 ns for both.

**Time per step:** 11.82–11.88 ms consistent vs 5.61–5.83 ms lumped, **2.0–2.1× faster** on the layout.

**Run-to-run bit reproducibility: NO, unchanged.** Repeated runs differ from each other by the same tiny amount
with either body mass:

| Body | Max displacement difference (of peak) | Max voltage difference (of peak) |
|---|---|---|
| Lumped | 1.1e-13 | 2.7e-16 |
| Consistent | 2.5e-13 | 2.4e-16 |

The remaining source is the atomic dot-product reductions in the body CG solves: the 50-iteration potential CG and
the 15-iteration damped-mass CG. Lumping removes the large mass CG but not these. Bitwise reproducibility belongs to
item (b).

### Full-plate variant check: PASS (C-D-lumped vs C-D, C-H-lumped vs C-H)

- All component hashes (mesh, elements, recess, constraints, bond, material, source physical/discrete, probes,
  damping, time) equal the reference's recorded D-report hashes.
- In the bodies, K, B, D, C, g, gmap, tied, capacitance and electrical condition are bitwise identical.
- M differs and is diagonal: 9,410 nonzeros vs 1,377,114 per body.
- The configs differ only in `run`, `reference_run` and `pzt_body_mass`.
- The reference rebuilds match their recorded hashes.

### Full-plate pair: NOT STARTED (free RAM 5.8–6.0 GB < 7 GB)

Largest consumer: `svchost` PID 3316 = **Windows Update (`wuauserv`), 2.6 GB working set.** Other processes are
small: explorer 0.47 GB, Defender (MsMpEng) 0.43 GB, Edge about 0.15 GB.

**Projection (estimate, not measured):**
- the layout saving is about 6.1 ms/step;
- on the full plate (reference 30.7 ms/step), that gives about 24.6 ms/step, i.e. about 31 min per run instead of
  39.4;
- the body costs about the same in the full plate as on the layout.

**Cumulative error after adopting (a):** equal to (a) alone. Layout: 0.0008% envelope against the 0.3% combined
budget. Full-plate values are pending.

## Tests

| Test | Result |
|---|---|
| `tests.test_packet_arrival` | 8/8 pass (4 new) |
| `tests.test_pzt_lumped` | 2/2 pass (new) |
| `tests.test_sparse_pzt`, `tests.test_layout_slab` | 5/5 pass; default body path unchanged |

The `test_pzt_lumped` tests check:
- affine element: lumped == row sums of the consistent mass to 1e-12, total = ρV;
- default `build_body` bitwise unchanged; lumped M diagonal and positive; K, B, D, C, g and the maps identical;
- full-matrix totals equal to 1e-12, per node within 1e-5 of the row sums (curved rim elements).

## Problems

1. A first version of the lumped test compared mass totals after the symmetry DOFs were removed. That is invalid,
   because removing DOFs drops off-diagonal consistent entries (3.45e-4 apparent difference). Corrected to full
   matrices, where the totals agree to 8.7e-15.
2. Free RAM is below the 7 GB start condition because Windows Update holds 2.6 GB.

## Assumptions

- The judged frequency set (100–300 kHz outside the dip) and the whole-record window follow the convergence
  practice. 50 kHz and the dip are reported only.
- The full-plate time projection assumes the same body cost as the layout.

## Commit

See the commit that adds this file (hash recorded in the following commit). Not pushed.

## Recommendation

- **Adopt (a) provisionally:** a 2× speedup on the layout, errors 100–1000× below the budget, and the stable step is
  no longer limited by the body.
- **Run the full-plate lumped pair** once ≥ 7 GB RAM is free: let Windows Update finish (or restart Windows after it
  installs), then start the launcher (`outputs/q5-fullplate/launch_lumped.ps1`). After that, compare against C-D/C-H
  and run D4.
