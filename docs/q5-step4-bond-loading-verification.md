# Q5 Step 4: bond sensitivity, electrical loading, damping, verification

## 1. Goal
- Resolve the four Step 3 approval items before the bond sweep:
  1. which bond moduli the code actually uses;
  2. whether the centred damper is stable at the original test time step;
  3. the required check of the adaptive outer-ring rule;
  4. the recess tolerances.
- Then Step 4 as specified, on the C2 quarter slab:
  - (a) bond sensitivity and C1→C2→C3 with the nominal bond;
  - (b) electrical loading (post-processing);
  - (c) aluminum damping (post-processing);
  - (d) optional PZT damper;
  - (e) direct-run verification of (b) and (c);
  - (f) known-answer unit tests;
  - (g) datasheet check.

## 2. What was built or changed
**New modules (off unless called):**
- `traxis/electrical_loading.py`:
  - `load_config()` reads `configs/electrical-loading.json`; C_L = cable + scope.
  - `charge_response`, `admittance` (Y = jω·s·Q(f)), `source_factor` = Z/(Z+R_s), `load_impedance`,
    `receiver_factor` = Z_L/(Z_L+Z_pzt).
  - `apply` multiplies by the factor in the frequency domain with 4× zero padding.
- `traxis/aluminum_damping.py`:
  - `loss_factor()` reads η from `configs/pzt/aluminum-damping-ono2022.json`;
  - `alpha` = 2πη·f_c;
  - `decay` and `damp_impulse` apply exp(−π·η·f_c·t).
- `configs/electrical-loading.json`: R_s 50 Ω, cable 100 pF/m × 1 m, scope 15 pF ∥ 1 MΩ. All values are configurable
  and marked as assumed defaults.

**Research module `traxis/sparse_pzt.py`, two off-by-default options:**
- `build_body(..., body_damping=None)`: optional PZT damper, stiffness-proportional, β = 1/(Q·2πf_ref). It is added to
  the centred bond dashpot.
- `run(..., circuit=None)`: optional in-loop circuit, used only to verify (b).
  - Generator: trapezoidal, (V+V⁻)/2 = (Vg+Vg⁻)/2 − R_s·s·(Q−Q⁻)/dt.
  - Load: s·Q + C_L·V + ∫V/R_L = 0.
  - s is the symmetry scale: 4 for the quarter actuator, 2 for the half receiver.
- With both options None, the code path is unchanged. Section 6 checks this against the stored result.

**New scripts:**
- `examples/q5_step4_bond.py`: 16 slab cases plus analysis.
- `examples/q5_step4_ring_check.py`: item 3.
- `examples/q5_step4_datasheet.py`: (g).
- `tests/test_step4_known_answers.py`: (f).

**Fixed:** the Step 3 report text for the bond moduli (erratum, item 1).

## 3. Exact configuration
**Slab cases (all 16):** C2 quarter slab, as in the C2-z3 qualification.
- Grid: 2.5 mm Q5; plate 3.175 mm; absorbing frame η_max s³.
- Bodies: quarter actuator at the origin and half receiver at 20 mm, both sparse Q5×Q3, NCE51 (Noliac).
- Time stepping: dt = 3.251658 ns, 27,678 steps (90 µs).
- CG: fixed 50/64. With a bond dashpot or PZT damper, the damped mass operator M + dt/2·C uses the CG count computed
  at setup (64–69), as in Step 3.
- Residual check every 1000 steps; PeakMonitor on.
- Excitation: 1 V impulse; bursts by exact convolution.
- Metrics: as in `q5_rim_refinement.compare`, on launched S0/A0 at 15/25 mm and the receiver voltage.
  - Phase 2 envelope and phase, pointwise ("env") and peak-relative ("pk").
  - "Judged" = worst over 100–300 kHz, excluding the 270/285 kHz dip, before the first frame reflection.

**Nominal bond (assumed, not measured salol):** `T30` = 30 µm, coverage 1, loss factor 0.02.
- The loss factor is applied as a centred stiffness-proportional dashpot matched at f_ref = 175 kHz.
- Moduli from `salol-bond.json`: G = 1.228873 GPa, M = 8.909331 GPa, ρ = 1230 kg/m³.
- The bond is on both PZTs.

**Cases:**

| case | change from T30 |
|---|---|
| P | perfect bond (no springs) |
| T10, T20, T60 | thickness 10, 20, 60 µm |
| T30-undamped | no dashpot |
| ETA01, ETA10 | loss factor 0.01, 0.10 |
| COV80 | coverage 0.8, edge voids (achieved 0.772 at node resolution) |
| C1-T30, C3-T30 | C1 / C3 patch |
| PZTQ | PZT damper Q = 100 at 300 kHz (β = 5.31e-9 s) |
| RXDRIVE | receiver driven, actuator shorted (gives Z of the receiver) |
| E1-LOAD | in-loop circuit: R_s 50 Ω; receiver C_L 115 pF ∥ 1 MΩ |
| E2-AL300, E3-AL100 | C = αM on the whole assembly, α = 2πη·f_c, f_c = 300 / 100 kHz |

**Ring check (item 3):** full model, 160 × 160 mm.
- Actuator: R = 3.85 mm, offset (+0.5, +0.5) mm, patch 5 mm, perfect bond.
- Receiver: nominal C2 patch at +20 mm.
- Variants:
  - "adaptive" = the rule's output: n_in 2, n_out 1;
  - "refined": n_in 3, n_out 3, grade 1.
- Common dt = 0.95 × the smaller stable step = 3.3221 ns; 18,061 steps (60 µs).
- Probes at 15/25 mm in the +y, −y and −x directions.

**Datasheet (g):** free full disk on the NCE51 body, with 3-2-1 support.
- C_T = C_S + gᵀK⁻¹g.
- Resonance and antiresonance by shift-invert on the electrically augmented system; modes matched by MAC.
- Mesh variants: (n_in, z order) = (2,3), (3,3), (2,5).

## 4. Every run
I printed an estimate before each run. Free RAM was 5.9 GB before the slab batch and 5.2 GB before the ring check.
Every run is far below the limits: ≤ 10 min, ≤ 6 GB RAM, ≤ 6 GB VRAM. "Device" is the total GPU memory in use,
sampled by PeakMonitor.

| run | DOFs (host + bodies) | dt / stable dt (ns) | wall | peak RAM | peak device | max CG residual |
|---|---|---|---|---|---|---|
| P | 1,367,388 + 8,912 | 3.2517 / 6.933 | 175 s | 0.70 GB | 1.45 GB | 6.4e-16 |
| T10 | 1,367,388 + 11,140 | 3.2517 / 6.474 | 202 s | 0.72 GB | 1.49 GB | 5.1e-16 |
| T20 | 1,367,388 + 11,140 | 3.2517 / 6.714 | 197 s | 0.69 GB | 1.49 GB | 5.0e-16 |
| T30 | 1,367,388 + 11,140 | 3.2517 / 6.816 | 198 s | 0.73 GB | 1.49 GB | 5.0e-16 |
| T60 | 1,367,388 + 11,140 | 3.2517 / 6.933 | 196 s | 0.73 GB | 1.49 GB | 4.7e-16 |
| T30-undamped | 1,367,388 + 11,140 | 3.2517 / 6.816 | 186 s | 0.73 GB | 1.45 GB | 7.2e-16 |
| ETA01 | 1,367,388 + 11,140 | 3.2517 / 6.816 | 199 s | 0.73 GB | 1.49 GB | 5.1e-16 |
| ETA10 | 1,367,388 + 11,140 | 3.2517 / 6.816 | 200 s | 0.70 GB | 1.49 GB | 4.7e-16 |
| COV80 | 1,367,388 + 10,715 | 3.2517 / 6.606 | 200 s | 0.69 GB | 1.49 GB | 1.1e-15 |
| C1-T30 | 1,353,693 + 9,615 | 3.2517 / 7.015 | 178 s | 0.68 GB | 1.48 GB | 5.2e-16 |
| C3-T30 | 1,381,083 + 12,665 | 3.2517 / 5.990 | 216 s | 0.73 GB | 1.51 GB | 6.0e-16 |
| PZTQ | 1,367,388 + 11,140 | 3.2517 / 6.816 | 364 s | 0.81 GB | 1.59 GB | 7.5e-16 |
| RXDRIVE | 1,367,388 + 11,140 | 3.2517 / 6.816 | 198 s | 0.73 GB | 1.49 GB | 5.0e-16 |
| E1-LOAD | 1,367,388 + 11,140 | 3.2517 / 6.816 | 207 s | 0.72 GB | 1.49 GB | 5.7e-16 |
| E2-AL300 | 1,367,388 + 11,140 | 3.2517 / 6.816 | 198 s | 0.72 GB | 1.49 GB | 5.1e-16 |
| E3-AL100 | 1,367,388 + 11,140 | 3.2517 / 6.816 | 198 s | 0.73 GB | 1.49 GB | 5.2e-16 |
| ring-adaptive | 3,479,553 (bodies 14,892 + 10,092) | 3.3221 / 7.485 | 294 s | 1.67 GB | 1.98 GB | 6.3e-16 |
| ring-refined | 3,519,153 (bodies 19,692 + 10,092) | 3.3221 / 3.497 | 334 s | 1.92 GB | 2.03 GB | 6.5e-16 |
| datasheet (2,3), CPU eigen | 14,892 (free disk) | — | 45 s | 1.74 GB | 1.10 GB (baseline; no GPU use) | — |
| datasheet (3,3), CPU eigen | 19,692 | — | 68 s | 2.45 GB | 1.10 GB (baseline) | — |
| datasheet (2,5), CPU eigen | 22,338 | — | 135 s | 4.02 GB | 1.10 GB (baseline) | — |
| item 2: damper at the original dt (6 runs, 20 × 20 mm, GPU + CPU) | small | 6.15–6.25 ns | < 1 min | not sampled | not sampled | — |
| item 1: moduli read-back from the built operator | — | — | seconds | not sampled | not sampled | — |
| unit tests (26, 7 modules; GPU slabs up to 40 × 40 mm) | small | 0.9 × stable | 982 s total (no single run > 3 min) | not sampled | not sampled | — |

## 5. Results

### Item 1: bond moduli: the code uses the json values
- Read from the built operator, Σk·t / bonded area is:
  - G = **1.228873 GPa** in x and y;
  - M = **8.909331 GPa** in z.
- These equal `salol-bond.json` exactly. The 1.0 and 4.5 GPa in the Step 3 report were a writing error in the
  report only, now corrected there as an erratum.
- The operator and all Step 3 numbers (unit tests and the slip-vs-thickness table) already used the json values, so
  nothing needed rerunning.

### Item 2: damper stability at the original test time step
- Configuration: the Step 3 test slab at the original dt, 6.15 ns (0.90 × stable), with the step-tightening reverted.

| case | GPU | CPU | energy |
|---|---|---|---|
| perfect bond | finite | finite | conserved: 7.6460e-11 → 7.6460e-11 |
| bond, no dashpot | finite | finite | conserved: 1.0628e-10 → 1.0628e-10 |
| bond + centred dashpot (η 0.1) | finite | finite | non-increasing: 2.28e-11 → 3.55e-12 |

- **PASS: the centred damper is stable at the original step.**
- The explicit backward-difference dashpot used first is stable only if 4M − 2·dt·C − dt²·K ⪰ 0. At the test settings
  (η = 0.1, f_ref = 200 kHz, so β = 7.96e-8 s), this limits dt to 2.52 ns.
- The original dt of 6.15 ns is 2.4× that limit, so the explicit form grew to 1e143 and then NaN. That explains the
  Step 3 NaN. The centred form is unconditionally stable for any C ⪰ 0, and only the centred form is used.

### Item 3: adaptive outer-ring rule (required check): PASS
- Worst extreme: R = 3.85 mm, offset (+0.5, +0.5) mm, one outer ring ("adaptive"), compared with a refined patch
  (n_in 3, n_out 3). Same metrics, same dt. Pass: judged envelope < 1%.

| quantity | judged env (pre-reflection) | peak-rel | env (full window) |
|---|---|---|---|
| S0 (15/25 mm, +y/−y/−x) | 0.19% | 0.09% | 0.17% |
| A0 | **0.43%** | 0.14% | 0.43% |
| receiver voltage | 0.12% | 0.10% | 0.27% |
| worst (judged) | **0.43%** | 0.14% | 0.43% |
| 270/285 kHz dip (not judged) | 0.35% | | |
| 50 kHz full window (frame-affected, not judged) | 0.18% | | |

- **PASS (0.43% < 1%).** The adaptive rule may be used for data generation.
- The adaptive patch's stable dt (7.48 ns) is 2.1× the refined patch's (3.50 ns). That is the reason for the rule.

### Item 4: recess tolerances
- Your message contained the placeholders "<DEPTH TOL>" and "<DIAM TOL>" instead of numbers.
- `configs/randomizer.json` still holds the placeholders: ±0.1 mm depth, ±0.2 mm diameter.
- **I need the real values.**

### (a) Bond sensitivity (C2 slab, vs perfect bond P)
- "Voltage" contains the bond at both the actuator and the receiver; S0/A0 contain only the launch.
- Judged values are the worst over 100–300 kHz (excluding the dip), before reflections.
- These are sensitivity results; no pass threshold applies.

| case | S0 env / pk | A0 env / pk | voltage env / phase / pk | dip (kHz) | dip shift | stable dt (ns) |
|---|---|---|---|---|---|---|
| P (perfect) | — | — | — | 282.6 | — | 6.933 |
| T10 | 6.6% / 3.9% | 7.8% / 4.4% | 15.4% / 1.5% / 7.7% | 286.8 | +4.2 kHz | 6.474 |
| T20 | 10.5% / 6.1% | 12.2% / 7.3% | 22.7% / 2.4% / 12.1% | 288.2 | +5.6 kHz | 6.714 |
| **T30 (nominal)** | 13.8% / 7.8% | 15.7% / 9.7% | 29.2% / 3.4% / 15.7% | 289.6 | +6.9 kHz | 6.816 |
| T60 | 21.4% / 11.9% | 24.8% / 15.8% | 43.2% / 5.8% / 23.9% | 290.3 | +7.6 kHz | 6.933 |
| T30, η 0.01 | 13.8% / 7.8% | 15.8% / 9.7% | 29.3% / 3.4% / 15.7% | 289.6 | +6.9 kHz | 6.816 |
| T30, η 0.10 | 13.6% / 7.8% | 15.5% / 9.7% | 28.8% / 3.3% / 15.4% | 288.9 | +6.3 kHz | 6.816 |
| T30, no dashpot | 13.8% / 7.8% | 15.8% / 9.7% | 29.3% / 3.4% / 15.7% | 289.6 | +6.9 kHz | 6.816 |
| T30, coverage 80% (edge) | 33.4% / 21.0% | 32.3% / 26.1% | 60.8% / 8.4% / 31.5% | 252.8* | −29.9* | 6.606 |
| T30 + PZT Q 100 | 13.8% / 7.8% | 15.6% / 9.8% | 29.3% / 3.3% / 15.7% | 289.6 | +6.9 kHz | 6.816 |

\* COV80 has no single dip. Its receiver spectrum has several minima from 154 to 253 kHz; the 252.8 kHz value is
only the deepest within the 250–340 kHz search window. It is not a shift of the same feature.

**Loss factor, coverage, dashpot and PZT damper, measured against nominal T30 (judged):**

| case | S0 env / pk | A0 env / pk | voltage env / pk |
|---|---|---|---|
| η 0.01 | 0.10% / 0.08% | 0.12% / 0.09% | 0.41% / 0.19% |
| η 0.10 | 0.79% / 0.65% | 0.97% / 0.68% | 2.64% / 1.41% |
| no dashpot | 0.19% / 0.17% | 0.25% / 0.17% | 0.84% / 0.37% |
| coverage 80% | 22.7% / 14.3% | 22.9% / 19.0% | 44.6% / 22.8% |
| PZT Q 100 (d) | 0.14% / 0.32% | 0.12% / 0.12% | 0.27% / 0.23% |

**Receiver-voltage spectrum, |H_bond| / |H_perfect|:**

| case | 50 kHz | 100 kHz | 150 kHz | 200 kHz | 250 kHz | 300 kHz |
|---|---|---|---|---|---|---|
| T10 | 0.847 | 0.859 | 0.881 | 0.919 | 1.008 | 0.671 |
| T20 | 0.759 | 0.775 | 0.808 | 0.864 | 0.999 | 0.581 |
| T30 | 0.692 | 0.711 | 0.749 | 0.818 | 0.985 | 0.554 |
| T60 | 0.548 | 0.570 | 0.617 | 0.705 | 0.929 | 0.603 |
| COV80 | 0.369 | 0.385 | 0.401 | 0.456 | 0.864 | 0.805 |

**Receiver-voltage burst change, per frequency (env pointwise / peak-relative, before reflections):**

| case | 50 | 100 | 150 | 200 | 250 | 270 | 285 | 300 kHz |
|---|---|---|---|---|---|---|---|---|
| T10 | 15.0/0.5 | 14.4/3.0 | 13.3/7.0 | 12.2/7.5 | 13.0/6.7 | 15.2/7.1 | 17.2/7.4 | 15.4/7.7 |
| T20 | 23.7/0.7 | 22.7/4.8 | 21.0/11.3 | 19.2/12.1 | 19.8/10.0 | 22.6/10.3 | 25.0/10.7 | 20.7/11.3 |
| T30 | 30.4/0.9 | 29.2/6.2 | 27.1/14.6 | 24.7/15.7 | 25.0/12.4 | 27.9/12.5 | 30.1/12.8 | 22.7/13.8 |
| T60 | 44.9/1.3 | 43.2/9.2 | 40.3/22.0 | 36.7/23.9 | 35.8/17.1 | 37.9/16.4 | 37.2/16.6 | 19.6/19.6 |
| COV80 | 63.1/1.9 | 60.8/13.2 | 57.0/31.5 | 52.4/31.5 | 51.6/24.8 | 55.5/24.1 | 58.8/24.0 | 43.9/24.2 |

All values are %. The 50 kHz peak-relative values are small because the 50 kHz window is short.

**What the sweep shows:**
- The bond is a first-order effect. A 30 µm salol layer lowers the received voltage by 18–31% at 50–200 kHz, about
  half of that from the launch.
- The bond shifts the ~283 kHz dip upward by 4–8 kHz.
- Thickness dominates: 20 → 60 µm moves the voltage by about ±10–15% around nominal.
- The loss factor (0.01–0.10) changes the result by ≤ 2.6% and the dashpot by ≤ 0.84%.
- 80% edge coverage is very large: −45% versus nominal. The unbonded rim removes the edge zone, where the shear lag
  transfers most of the load (shear-lag length about 0.6 mm at 30 µm).
- The stable dt falls with thinner bonds: −6.6% at 10 µm. All runs use the stored C2 step (ratio ≤ 0.50), so none
  was limited.

**C1 → C2 → C3 with the nominal 30 µm bond (pass < 1%, judged envelope):**

| pair | judged env | peak-rel | dip env | verdict |
|---|---|---|---|---|
| C1 vs C2 | 0.18% | 0.17% | 0.26% | **PASS** |
| C2 vs C3 | 0.03% | 0.02% | — | **PASS** |
| C1 vs C3 | 0.21% | 0.19% | — | **PASS** |

- The finer mesh is smaller in both pairs (0.03% < 0.18%), and these are not ties (above 1e-12).
- C2 stays qualified with the bond.

**Nominal bond (ASSUMED, not measured salol):**
- thickness 30 µm, full coverage;
- G = 1.228873 GPa, M = 8.909331 GPa, ρ = 1230 kg/m³;
- loss factor 0.02 as a centred stiffness-proportional dashpot at 175 kHz.

### (b) Electrical loading (post-processing)
- Impedances from the driven-electrode charge: actuator from T30, receiver from RXDRIVE.
- Full-device values (symmetry scale applied), 30 µm bond, bonded to the plate.

| f | Z_act | C_eff act | Z_rx | C_eff rx | V_pzt/V_gen (R_s 50 Ω) | V_meas/V_oc (115 pF ∥ 1 MΩ) |
|---|---|---|---|---|---|---|
| 50 kHz | 1376 Ω ∠−89.4° | 2.313 nF | 1375 Ω ∠−89.5° | 2.315 nF | 0.999 ∠−2.1° | 0.953 ∠+0.05° |
| 100 kHz | 689 Ω ∠−88.9° | 2.310 nF | 690 Ω ∠−89.1° | 2.307 nF | 0.996 ∠−4.1° | 0.953 ∠0.00° |
| 150 kHz | 459 Ω ∠−88.5° | 2.309 nF | 461 Ω ∠−88.3° | 2.299 nF | 0.991 ∠−6.2° | 0.952 ∠−0.06° |
| 200 kHz | 345 Ω ∠−88.1° | 2.308 nF | 344 Ω ∠−88.0° | 2.313 nF | 0.985 ∠−8.2° | 0.953 ∠−0.08° |
| 250 kHz | 275 Ω ∠−87.8° | 2.315 nF | 274 Ω ∠−88.0° | 2.321 nF | 0.977 ∠−10.2° | 0.953 ∠−0.08° |
| 283 kHz | 242 Ω ∠−87.5° | 2.322 nF | 242 Ω ∠−87.1° | 2.321 nF | 0.971 ∠−11.6° | 0.953 ∠−0.12° |
| 300 kHz | 228 Ω ∠−87.4° | 2.327 nF | 229 Ω ∠−87.2° | 2.309 nF | 0.967 ∠−12.3° | 0.953 ∠−0.12° |

- The bonded PZT is close to a capacitor of about 2.31 nF, partly clamped by the plate. The free disk is 3.24 nF
  (see (g)).
- The 50 Ω source reduces the drive by ≤ 3.3% and delays it by up to 12° at 300 kHz.
- The cable and scope reduce the received voltage by a flat 4.7%.
- Combined effect vs ideal (judged):
  - voltage: 9.8% env, 11.4% peak-relative;
  - S0: 5.8% env, 21.6% peak-relative; the 12° phase dominates the peak-relative value;
  - A0: 3.9% env, 10.8% peak-relative.

### (c) Aluminum damping (post-processing)
- η = **1.173e-3**: the Ono bulk attenuation, converted by weak-loss conversion, averaged over L and T.
- α = 2πη·f_c = 737 s⁻¹ at 100 kHz and 2211 s⁻¹ at 300 kHz.
- Decay exp(−π·η·f_c·t), with f_c per burst.
- Effect on the nominal T30 signal:
  - 300 kHz: voltage −0.56% before reflections, −0.80% over the 90 µs window;
  - 100 kHz: −0.19% and −0.27%.
- Small on this 20 mm path, growing linearly with distance and time.

### (d) Optional PZT damper (Q 100 at 300 kHz)
- Off by default.
- Effect vs nominal: ≤ 0.32% (S0 peak-relative), voltage 0.27%. The dip is unchanged and the stable dt is unchanged.
- Cost: wall time 364 s vs 198 s (1.84×), since the damped body operator needs a non-trivial mass solve every step.
- **Recommendation: leave it off.** Its effect is well below the bond uncertainty.

### (e) Verification by direct runs (3 runs; pass < 1% at 50–300 kHz)

| run | compares | worst difference | verdict |
|---|---|---|---|
| E1-LOAD | in-loop circuit (50 Ω source, 115 pF ∥ 1 MΩ load) vs post-processed T30 | 0.026% (S0 0.006%, A0 0.026%, voltage 0.009%; full window ≤ 0.047%) | **PASS** |
| E2-AL300 | direct C = αM at f_c 300 kHz vs exp(−πηf_c t) on T30 | 1.7e-4% (full window 8.6e-4%) | **PASS** |
| E3-AL100 | same, f_c 100 kHz | 1.4e-4% (full window 3.9e-3%) | **PASS** |

### (g) Datasheet check: STEMINC SMD07T02S412 (no tuning)

| quantity | model, (n_in, z) = (2,3) | (3,3) | (2,5) | datasheet | verdict |
|---|---|---|---|---|---|
| free capacitance C_T | 3.237 nF | 3.237 nF | 3.237 nF | 3 nF ± 15% (2.55–3.45) | **PASS** (+7.9%) |
| radial resonance f_r | 269.88 kHz | 269.88 kHz | 269.88 kHz | 300 ± 10 kHz | **FAIL** (−30.1 kHz, −10%) |
| antiresonance f_a | 333.17 kHz (MAC 0.99) | 333.17 kHz | 333.17 kHz | — | — |
| clamped capacitance C_S | 1.401 nF | | | — | — |
| k_eff | 0.586 | | | — | — |

- The mesh does not change the result (5 digits), so the failure comes from the material, not the discretization.
- The material is NCE51 (Noliac data), not STEMINC SM412. The SM412 profile in the repo is planar-only.

## 6. Checks and tests
- `test_step4_known_answers` (5), `test_step3_bond_materials`, `test_sparse_pzt`, `test_pzt_aniso`, `test_recess_slab`,
  `test_strip_ends`, `test_plane_strain_sem`: **26/26 OK**. The datasheet rerun (with peak memory added)
  reproduced the earlier values to 6 digits.
- **The default path is unchanged.** P (bond None, circuit None, body_damping None) reproduces the stored
  `outputs/q5-rim/C2-z3.npz`: max relative difference 1.9e-13 (disp) and 4.4e-14 (voltage), roundoff.
- **Known-answer tests (f)** in `tests/test_step4_known_answers.py`:

| test | requirement | result |
|---|---|---|
| R_s = 0, 0 pF cable | results unchanged | post-processing factor exactly 1; in-loop circuit vs open circuit < 1e-10 — PASS |
| large load capacitance | V → 0 | post-processing 1 mF: < 1e-4; in-loop 1 µF: < 2e-3 of open circuit; in-loop R_s = 1e9 Ω: < 1e-3 — PASS |
| zero damping | results unchanged | exactly identical — PASS |
| more damping | lower amplitudes, more at later times | \|h(4η)\| ≤ \|h(η)\| ≤ \|h(0)\| pointwise; loss in the last 10% of the record > loss in the first 10% — PASS |
| bond thickness → 0 | approaches the perfect bond | 5.5% at 10 µm, 1.18% at 1 µm, 0.14% at 0.1 µm (common dt, 300 kHz 3-cycle) — PASS |
| PZT damper | off by default; only removes energy | PASS |

- Tie rule: in C1/C2/C3 the finer pair is smaller and above 1e-12, so the tie rule was not triggered.

## 7. Problems, surprises, limits
1. **The radial resonance fails the datasheet check (270 vs 300 ± 10 kHz).**
   - This needs SM412 strain-charge data or a measured free-disk impedance.
   - The capacitance passes.
   - The modelled ~283 kHz dip lies near this resonance. If the real disk resonates near 300 kHz, the measured dip
     may sit higher. This is a hypothesis, not tested.
2. **The bond is not a small correction.**
   - The nominal 30 µm salol layer changes the voltage by about 30% pointwise and 16% peak-relative. Thickness and
     coverage are the main unknowns.
   - The defaults are assumed, not measured; the absolute amplitude cannot be trusted to better than about ±15–20%
     until the bond is characterized.
3. **Coverage is applied per node.** The requested 80% gives 77.2% on the C2 face nodes.
4. **Thin bonds lower the stable dt.**
   - 1 µm: 0.39× the perfect bond; 0.1 µm: 0.13×. This comes from the known-answer test slab.
   - Data generation must compute the stable dt per sample whenever the bond is thin; the randomizer does not do
     this yet. No limit is reached for ≥ 10 µm at the C2 step.
5. **PZT damper cost:** 1.84× wall time.
6. **The aluminum damping is a single rate per burst** (η·f_c). Within a burst's bandwidth the true rate varies with f;
   that error is small for narrow bursts and is not tested here.
7. **The impedance is extracted with the actuator driven and the receiver open** (and vice versa). Coupling through
   the plate at 20 mm is negligible in the extraction window, given the 50 Ω verification at 0.026%.
8. Peak memory was not sampled for the item 1/2 checks and the small unit-test slabs.
9. The full test suite takes 16 min in total. Each test is small, but together the suite exceeds the 10 min per-run
   guideline; I treated it as many short runs.

## 8. Assumptions
- Bond: salol moduli from the json. The loss factor is applied only through the dashpot, matched at 175 kHz
  (stiffness-proportional). Coverage voids are "edge" for the sensitivity case.
- Nominal bond 30 µm, coverage 1, η 0.02: **assumed, not measured salol**.
- Electrical: R_s 50 Ω, cable 100 pF/m × 1 m, scope 15 pF ∥ 1 MΩ. These are assumed defaults, not the user's
  instruments, and are configurable.
- Aluminum η from Ono (2022) bulk attenuation, by weak-loss conversion, averaged over L/T, frequency-independent.
- PZT damper: stiffness-proportional, Q 100 at 300 kHz.
- The impulse-response post-processing is exact for linear operations: convolution, the circuit factor in the
  frequency domain, and the exponential window, given a uniform α.

## 9. Commit
Step 4 commit: `29e914e` (this hash is recorded in a follow-up commit). Not pushed or merged.

## 10. Recommendation
- **Accept Step 4.**
  - The items 1–3 resolutions are complete.
  - C2 is re-qualified with the nominal bond (≤ 0.21%).
  - Electrical loading and aluminum damping are post-processing operations verified to ≤ 0.026%.
  - The adaptive ring rule passes (0.43%) and may be used for data generation.
- **Use the nominal bond in Step 5:** 30 µm, full coverage, η 0.02 centred dashpot, json moduli, labelled
  **assumed**.
- For data generation, randomize the bond thickness (e.g. 10–60 µm) and coverage (e.g. 0.8–1). They dominate the
  amplitude uncertainty (±15–45%).
- Apply electrical loading and aluminum damping by post-processing (configurable). Leave the PZT damper off.
- The datasheet resonance fails: either obtain SM412 elastic/piezo data or measure the free-disk impedance. No tuning
  has been done.
- Please send the recess depth and diameter tolerances; the placeholders ±0.1 and ±0.2 mm are still in place.

STOP: awaiting approval for Step 5.
