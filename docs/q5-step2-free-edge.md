# Step 2 — 2-D free-edge reflection test

## 1. Goal

Rerun the Phase 3 plane-strain strip (intact, Q4/Q5, pure S0 and pure A0, 50–300 kHz) with the far absorbing end replaced by a traction-free edge.

| check | criterion |
|---|---|
| reflected energy vs incident, per mode | within **1%** (all frequencies are below the ~488 kHz A1 cutoff) |
| reflected packet, between meshes | Phase 2 thresholds, unchanged: arrival < 0.05 T; windowed envelope and phase < 2% |
| backward wave at x = 200 mm | separated from the existing Phase 3 notch runs and compared between meshes |
| causality and "finer mesh smaller" | 5-cycle sin⁴ reference burst, as decided before these results; limit 1e-6 of the signal's peak before the bulk-P time |

## 2. What was built or changed

New modules only. `traxis/plane_strain_sem.py` and the Phase 3 scripts are untouched.

- `traxis/strip_ends.py`, `build_strip_ends(...)`:
  - the same strip as `plane_strain_sem.build_strip`, with independent left/right layer lengths and η_max;
  - `right_layer_m=0` makes a traction-free edge at x = 500 mm;
  - default 0.36 m on both ends, which reproduces `build_strip` exactly (unit-tested: bitwise K, mass, η, points).
- `examples/q5_step2_free_edge.py`, stages `run | intact | analyze`.
- `tests/test_strip_ends.py`:
  - equivalence with `build_strip`, with and without the notch;
  - the free-edge and reference strips share the plate mesh node for node, with identical K, mass and η on x < 500 mm.

**Reflected-wave separation**

reflected = (free-edge run) − (reference run with a 1.08 m right layer)

The two strips are identical node for node on x ≤ 500 mm, so before anything reaches x = 500 mm the difference is exactly the free-edge response. The reference-layer residual is bounded by a 2.16 m layer run (Q5-2.5-f2).

**Energy measure:** Σ(reflected²) / Σ(incident²) of the burst signal on the excited mode's channel, at the same probe.
- By Parseval this is the band-weighted mean of |R(f)|² (the probe signal carries one propagating mode, lossless between edge and probe). It must be 1 for a free edge below cutoff.
- Also reported: |R| at f_c from the spectra, the same ratio with the record cut at 500 µs (completeness), and leakage into the other mode.

## 3. Exact configuration

- **Material:** aluminium E 68.9 GPa, ν 0.33, ρ 2700 kg/m³ (`plane_strain_sem` constants, code defaults); c_L = 6149 m/s (plane strain).
- **Strip:** T = 3.175 mm; plate 0–500 mm. The left absorbing layer is 360 mm, η = η_max s³, with η_max = 9·5400·4/0.36 as in Phase 3.
- **Right end:**
  - **free edge at 500 mm** (test runs);
  - 1.08 m layer, η_max = 9·5400·4/1.08 (reference runs);
  - 2.16 m layer (residual check).
- **Source:** S0 = equal, A0 = opposite tangential point impulses on top and bottom at x = 150 mm.
- **Probes:** x = 200, 300, 350, 450 mm, top and bottom. S0 channel = (u_x,top + u_x,bot)/2; A0 channel = (u_x,top − u_x,bot)/2.
- **Meshes** (z edges in mm):

| mesh | order, h | z edges |
|---|---|---|
| Q5-2.5-f2 | Q5, 2.5 mm | 0, 1.5, 2.3375, 3.175 |
| Q5-2.0-f2 | Q5, 2.0 mm | 0, 1.5, 2.3375, 3.175 |
| Q4-2.0-f2 | Q4, 2.0 mm | 0, 1.5, 2.3375, 3.175 |
| Q5-2.0-f1 | Q5, 2.0 mm | 0, 1.5, 3.175 |
| Q5-2.5-f1 (new; same two-layer layering as the adopted 3-D mesh) | Q5, 2.5 mm | 0, 1.5, 3.175 |

- **Time stepping:** central difference, common dt 11.5 ns (0.9 × the smallest stable step, on a 0.5 ns grid, the Phase 3 rule), 52,174 steps (600 µs).
- **Signals:** unit impulse; 5-cycle Hann bursts at 50–300 kHz by exact convolution. The sin⁴ burst is used for causality only.
- **Windows:**
  - reflected-packet comparison: end = ((500 − 150) + (500 − x)) mm / c_g,analytical(mode, f_c) + 7/f_c (the Phase 3 extended-window rule applied to the reflected path);
  - backward wave at 200 mm: end = (265 − 150) mm / c_g(incident) + (265 − 200) mm / min(c_g,S0, c_g,A0) + 7/f_c;
  - bulk-P times:
    - reflected: (350 + 500 − x) mm / c_L;
    - backward: (85 + 35) mm / c_L.

## 4. Every run

Each run printed its DOF, memory and time estimates first. Peaks were sampled every 0.05 s during each run (`PeakMonitor`). The 22 free-edge/reference runs ran in one process, so their "lifetime" peak (2.17 GB) includes building all 11 strips and their stable-step power iterations up front.

| run | DOFs | steps | wall | peak RSS | lifetime | CuPy pool | device used |
|---|---|---|---|---|---|---|---|
| Q5-2.5-f2 free × S0, A0 | 55,072 | 52,174 | 41–42 s | 1.52 GB | 2.17 GB | 0.07 GB | 1.18 GB |
| Q5-2.5-f2 ref 1.08 × 2 | 124,192 | 52,174 | 98 s | 1.66 GB | 2.17 GB | 0.21 GB | 1.32 GB |
| Q5-2.0-f2 free × 2 | 68,832 | 52,174 | 53–54 s | 1.66 GB | 2.17 GB | 0.21 GB | 1.32 GB |
| Q5-2.0-f2 ref × 2 | 155,232 | 52,174 | 122–123 s | 1.67 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q4-2.0-f2 free × 2 | 44,746 | 52,174 | 24 s | 1.69 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q4-2.0-f2 ref × 2 | 100,906 | 52,174 | 62–63 s | 1.69 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q5-2.0-f1 free × 2 | 47,322 | 52,174 | 32 s | 1.69 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q5-2.0-f1 ref × 2 | 106,722 | 52,174 | 79 s | 1.69 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q5-2.5-f1 free × 2 | 37,862 | 52,174 | 23–24 s | 1.69 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q5-2.5-f1 ref × 2 | 85,382 | 52,174 | 63–64 s | 1.69 GB | 2.17 GB | 0.33 GB | 1.44 GB |
| Q5-2.5-f2 ref 2.16 × 2 | 193,312 | 52,174 | 152–154 s | 1.96 GB | 2.17 GB | 0.47 GB | 1.58 GB |
| intact on notch mesh, Q5-2.0-f2 × 2 | 97,792 | 21,739 | 32 s | 0.68 GB | 0.79 GB | 0.12 GB | 1.23 GB |
| intact on notch mesh, Q4-2.0-f2 × 2 | 63,570 | 21,739 | 16 s | 0.60 GB | 0.96 GB | 0.12 GB | 1.23 GB |
| intact on notch mesh, Q5-2.0-f1 × 2 | 67,232 | 21,739 | 21 s | 0.64 GB | 1.00 GB | 0.12 GB | 1.23 GB |

- 28 runs, all at dt 11.5 ns, the longest 154 s. Total GPU time was about 30 min.
- Every run was under 10 min, 6 GB RAM and 6 GB VRAM. "Device used" includes the display.

## 5. Results

### 5a. Free-edge energy balance

Values are the maximum |energy ratio − 1| over the 5 meshes × 4 probes. 240 rows in total.

| mode | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz | verdict |
|---|---|---|---|---|---|---|---|
| S0 | 0.188% | 0.134% | 0.102% | 0.083% | 0.072% | 0.066% | PASS |
| A0 | 0.015% | 0.012% | 0.008% | 0.007% | 0.022% | 0.211% | PASS |

- **240/240 PASS**; the worst deviation is 0.21%, against the 1% limit.
- \|R(f_c)\| from the spectra lies within 0.13% of 1.
- Record completeness: the ratio changes by ≤ 4e-4 when the record is cut at 500 µs.
- Mode purity: leakage into the other mode is ≤ 5.1e-5 of the reflected signal (Q4) and ≤ 6e-6 (Q5); a free edge conserves symmetry.
- **The ratio is identical on all five meshes:** the spread is ≤ 4e-9 (S0) and ≤ 1.3e-6 (A0). The residual deviation is therefore not discretization error; its sources are in section 7.
- Band-limited diagnostic (0.6–1.4 f_c, E1 filter): the deviation drops to ≤ 0.034% (S0, 50 kHz) and ≤ 0.014% (A0).

### 5b. Reflected packet, mesh comparisons (Phase 2, Hann; 4 probes × 6 frequencies × 2 modes = 48 rows per pair)

| pair | arrival pass (max \|Δt\|) | windowed applicable | windowed pass | max envelope | max phase |
|---|---|---|---|---|---|
| Q5 2.5 vs 2.0 (f2) | 48/48 (< 1e-4 T) | 48/48 | 48/48 | 0.004% | 0.001% |
| Q5 2.5 vs 2.0 (f1, the 3-D mesh's layering) | 48/48 (< 1e-4 T) | 48/48 | 48/48 | 0.004% | 0.001% |
| Q4 vs Q5 at 2.0 (f2) | 48/48 (0.0006 T) | 48/48 | 48/48 | 0.044% | 0.012% |
| f1 vs f2 (Q5 2.0) | 48/48 (< 1e-4 T) | 48/48 | 48/48 | 0.001% | < 0.001% |

**PASS** for every pair. The windowed metric applies in every row, including 50 and 100 kHz: the free edge is 50–300 mm from the probes, and no other reflector is present before the window end.

### 5c. Causality of the reflected signal (sin⁴ burst, bulk-P time via the free edge; h pairs, 96 rows)

| check | result | verdict |
|---|---|---|
| below 1e-6 | 96/96, max 2.0e-11 | **PASS** |
| finer < coarser | 81/96 | **FAIL (sub-check)** |

- All 15 failing rows have both values at or below 2e-13, i.e. at the roundoff floor of the FFT convolution (coarse 2e-16 to 1.6e-13, fine 2.6e-16 to 2.0e-13).
- There is no measurable precursor to rank. I have not changed the rule.

### 5d. Backward wave at x = 200 mm (notch − intact; only backward-going waves exist between the source and the notch)

**Issue found.** Phase 3 built its intact strips *without* the notch breakpoints (235/265 mm).
- At h = 2.0 mm the intact and notch meshes therefore differ on 200–300 mm: [200, 235] has 18 elements of 1.944 mm in the notch mesh but 2.0 mm elements in the intact mesh.
- At 2.5 mm the element edges coincide, so Q5-2.5 is unaffected.
- So for Q5-2.0-f2, Q4-2.0-f2 and Q5-2.0-f1, Phase 3's "notch − intact" was not a same-mesh difference.
- I reran those three intact strips on the notch mesh (6 runs, section 4) and report both versions.

**Size of the mismatch.** The difference between the Phase 3 intact run and the same-mesh intact run, relative to the defect signal, at x = 200/300/350 mm and 50–300 kHz:
- Q5-2.0-f2: ≤ 1.3e-5;
- Q4-2.0-f2: ≤ 5.7e-5;
- Q5-2.0-f1: ≤ 1.3e-5.

This is negligible against the 2% thresholds. **The Phase 3 conclusions are unaffected**, and an erratum note was added to `docs/q5-phase3-plane-strain-strip.md`.

**Mesh comparisons of the backward wave** (Hann, 6 frequencies per row). The same-mesh and Phase 3 versions agree to 3 digits.

| pair | incident → channel | arrival pass (max \|Δt\|) | windowed pass | max envelope | max phase |
|---|---|---|---|---|---|
| Q5 2.5 vs 2.0 (f2) | S0→S0 / S0→A0 / A0→S0 / A0→A0 | 6/6 each (0.0021 / 0.0045 / 0.0052 / 0.0034 T) | 6/6 each | 0.16 / 0.25 / 0.26 / 0.41% | 0.07 / 0.14 / 0.15 / 0.20% |
| Q4 vs Q5 at 2.0 (f2) | same | 6/6 each (0.0062 / 0.0133 / 0.0154 / 0.0092 T) | 6/6 each | 0.44 / 0.74 / 0.74 / 1.10% | 0.19 / 0.38 / 0.40 / 0.50% |
| f1 vs f2 (Q5 2.0) | same | 6/6 each (0.0010 / 0.0029 / 0.0031 / 0.0013 T) | 6/6 each | 0.08 / 0.14 / 0.14 / 0.17% | 0.04 / 0.06 / 0.07 / 0.07% |

**PASS** for all 72 rows. The windowed metric applies everywhere.

**Causality of the backward wave** (sin⁴, Q5 2.5 vs 2.0 f2, 24 rows):

| version | below 1e-6 | finer < coarser | max coarse / fine | verdict |
|---|---|---|---|---|
| Phase 3 intact runs (as asked, no new runs) | 24/24 | **0/24** | 4.9e-11 / 4.1e-7 | FAIL (sub-check); cause: the mesh mismatch |
| same-mesh intact | 24/24 | **24/24** | 4.9e-11 / 1.9e-11 | **PASS** |

**Backward amplitude** (peak / incident peak, Q5-2.0-f2, for the record):

| incident | channel | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz |
|---|---|---|---|---|---|---|---|
| S0 | S0 | 0.51 | 0.30 | 0.36 | 0.35 | 0.36 | 0.37 |
| S0 | A0 | 0.06 | 0.13 | 0.13 | 0.15 | 0.16 | 0.18 |
| A0 | S0 | 0.19 | 0.30 | 0.26 | 0.26 | 0.27 | 0.28 |
| A0 | A0 | 0.27 | 0.24 | 0.32 | 0.25 | 0.26 | 0.35 |

## 6. Checks and tests

- Unit tests: `tests.test_strip_ends` (new, 2), `tests.test_plane_strain_sem` (2), `tests.test_recess_slab`, `tests.test_sparse_pzt` and `tests.test_pzt_aniso`. All 11 pass.
- The same-mesh intact strips are checked at build time to share the notch mesh's x-node set.
- Every reference/free pair shares the plate mesh node for node; this holds by construction and is unit-tested.

## 7. Problems, surprises, limits

**1. Sources of the 0.07–0.21% energy deviation** (it is identical on all meshes):

- **S0: low-frequency rigid-body drift.**
  - The S0 source has a net axial force, so the impulse gives the strip net momentum. The absorbing layers damp that drift at a rate that depends on their length, so the low-frequency drift differs between runs.
  - Evidence:
    - the 1.08 vs 2.16 m reference difference is 2.4% (S0, 50 kHz, 450 mm) over the full record but grows steadily to the record end (its peak is at 560 µs);
    - in band it is only 1.5e-3, and for A0 (no net force) it is 3e-9;
    - band-limiting the energy ratio reduces the S0 deviation from 0.19% to 0.034%.
  - The remaining in-band deviation (≤ 0.034%) is consistent with the reference layer's in-band residual (≤ 1.5e-3 amplitude).
- **A0 at 300 kHz (0.21%): spectrum above the A1 cutoff.**
  - The Hann spectrum reaches above the A1 cutoff (~488 kHz), where energy can leave in the A1 mode.
  - Band-limited, the deviation is 0.002%.
- Both are properties of the setup and the broadband burst, not of the free-edge discretization. Both are well inside 1%.

**2. Reference-layer residual bound.** My bound 2‖ref₁.₀₈ − ref₂.₁₆‖ / ‖reflected‖ is loose over the full record (up to 4.4% for S0, because of the drift). In band, the residual is ≤ 1.5e-3 (S0) and ≤ 8e-8 (A0).

**3. Phase 3 mesh mismatch** (5d). The 2.0 mm intact strips did not share the notch mesh.
- The effect is ≤ 5.7e-5 of the defect signal; the Phase 3 verdicts stand.
- It is corrected here with 6 new short runs, a deviation from "no new runs needed" made because the existing runs could not give a same-mesh separation.

**4. Reflected-signal causality finer < coarser** (5c). 15/96 rows fail, all at the roundoff floor (≤ 2e-13). Under the rule as decided these count as FAIL; the comparison carries no information at that level.

**5. Q5-2.5-f1 added.** This mesh was not part of Phase 3. I added it because the adopted 3-D mesh uses this two-layer layering (interface at 1.5 mm).

## 8. Assumptions

- Material values are code defaults; c_L is from them.
- One propagating mode per probe channel, lossless propagation between the edge and the probe (the plate region is undamped), and the incident taken from the reference run. Together these make the Σu² ratio an energy ratio (Parseval).
- The 1.08 m layer is treated as the absorbing reference; its residual is quantified with a 2.16 m layer.
- The bulk-P paths are along x (a lower bound for top/bottom source–probe pairs).

## 9. Commit

`74ea868` (Step 2 code, results and this report).

## 10. Recommendation

**Accept Step 2.**
- Free-edge energy is conserved to ≤ 0.21% (240/240 rows).
- The reflected packets agree between meshes to ≤ 0.044% envelope and ≤ 0.0006 T arrival.
- The backward wave passes all Phase 2 comparisons.
- With the same-mesh fix, backward causality passes 24/24.

**Suggestion for future steps (your decision):** treat "finer < coarser" as a tie when both values are below 1e-12, the roundoff floor. Otherwise this sub-check produces FAILs that carry no information.

**Lesson recorded:** a healthy companion must always be built with the defect mesh's breakpoints. Step 1's design already does this (one mesh, elements removed).

STOP — waiting for approval before Step 3.

---

## Decisions after review (user, approved Step 2)

- **"Finer mesh smaller" tie rule.** When both values are below 1e-12 relative, the row counts as a **tie**. This applies from Step 3 on. Ties are labelled "tie" in reports and are not counted as PASS.
- **Kept:** the Phase 3 erratum, and the same-mesh lesson (a healthy companion always uses the defect mesh's breakpoints).
