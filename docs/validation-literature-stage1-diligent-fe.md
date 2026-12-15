# Diligent FE comparison follow-up: setup facts, symmetry check, domain-contamination study — 2026-12-14

Follow-up to `docs/validation-literature-stage1-diligent.md` (unchanged).
- Code: `examples/validation_literature_diligent_width.py` (new).
- Results: `docs/research-results/validation-literature/diligent/width_study.json`.
- Rules unchanged from protocol 5d3a0db: 5% limit against his FE, digitising floor R_FE ≥ 0.068.
- New, fixed before any run: a point is judgeable only where the healthy-plate content in the reflection gate is below **0.005 of the incident**.

**Outcome: STOPPED at step 4.**
- Contamination blocks the comparison at 2×, 3× and 4× the original width: at most 1 of the 9 points falls below 0.005.
- The two D72 runs (with and without the hole) were **not** run.
- The cause is the 40 mm absorbing frame, not only the width. Section 4 gives the geometry and two options.

## 1. Setup facts from the thesis (quoted)

**Hole depth and plate thickness:**

| | Plate | Hole depth | Source |
|---|---|---|---|
| Experiment (single EMAT, Fig. 5.11) | "3 mm thick aluminium plates were used. The plates were 1 m by 1 m wide and a 30, 40 or 50 mm diameter flat bottom circular defect was machined in each of them" | "For the 50 mm diameter and 50 % of the plate-thickness defect, …"; caption of Fig. 5.11: "when hole depth is 50 % of plate thickness … experimental data for 30 mm, 40 mm and 50 mm (◦)" | p. 94, 99 |
| Diligent's FE | "it was decided to study a plate of 5 mm thickness"; "just two elements through the thickness"; "The two other dimensions of the element (X and Y axes) were of 1.5 mm" | "A hole of 50% of the plate thickness whose diameter varied between one and 2.5 wavelengths of S0 at 150 kHz … was introduced in the mesh by removing elements." | p. 88–89 |

- Depth is given only as a percentage. For the experiment it is stated explicitly only for the 50 mm hole; for 30 and 40 mm it follows from the figure caption.
- There is **no measured depth, no measured thickness, and no tolerance** anywhere in chapter 5. The words "tolerance", "nominal" and "±" do not occur.
- In his FE the 50% depth is exact: one of the two 2.5 mm element layers is removed. The hole outline is a staircase of 1.5 mm bricks.

**Other FE facts that bear on the comparison:**
- "only half of the plate was modelled, applying symmetry boundary conditions at the symmetric edge" (p. 89).
- Source: "A five cycle S0 wave input was excited at 150 kHz centre frequency by prescribing in-plane displacement radially to the edge of the source circle all through the thickness" (p. 90). It is a narrow-band source, not broadband.
- The FE plate size and edge treatment are not stated.

**Statements of FE-vs-experiment agreement (all qualitative; no number is given anywhere):**
- Fig. 5.11 (p. 99): "The results for 50 % deep holes are presented in Figure 5.11 and good agreement is found between the different techniques."
- Same page, on his own FE: "There is still scatter in the data despite the finer mesh, i.e. different results are obtained from the same diameter to wavelength ratio with the different models. One reason for these discontinuities is the mesh details of the holes which change from one mesh to another. As the hole is modelled with cubic elements, its shape is not exactly a circle and the "definition" of one hole may differ from another."
- Incident decay, Fig. 5.10 (p. 98): "Excellent agreement is found between all three."
- Conclusion of chapter 5 (p. 106): "Very good agreement was found between FE and experimental results using a single EMAT and the prototype plate tester instrument."
- Conclusions (p. 111): "Very good agreement was found between FE and experimental results."

## 2. Symmetry half model

**Finding: every Stage 1 Diligent run was already a half model.**
- `layout_slab.build_mesh` keeps only y > 0.
- `host_system` defaults to `symmetry_y0=True` (u_y = 0 on y = 0, the P2 kind).
- `frame_eta` does not damp the symmetry plane.
- The stated Ly = 0.27 m is a half-width (full plate 0.54 m). The symmetry plane therefore frees no memory, and doubling the width at h 3.75 mm is not possible locally: about 39 M DOFs, 10 GB host RAM and 8.3 GB device memory, against 7.2 GB free RAM and the 6 GB VRAM rule.

**Validation of the half model with the force source and a hole** (not done in Stage 1):
- Case: 5 mm plate, h 3.75 mm, 30 mm hole 50% deep, the same dt.
- Half: 1.74 M DOFs, 7 s. Full: the mirrored mesh, no symmetry condition, frame on both sides; 3.47 M DOFs, 15 s.
- 7 channels × 7 frequencies, 50–200 kHz:
  - S0 at the receiver and behind the hole;
  - u_z behind the hole;
  - u_x, u_y and u_z off-axis.

| Check | Worst envelope | Worst phase (periods) | Worst packet arrival (periods) | Limit | Verdict |
|---|---|---|---|---|---|
| Half vs full (49 rows) | 3.1e-6 | 5.9e-7 | 1.3e-6 | 0.3% / 0.002 / 0.005 | **PASS** |
| Mirror symmetry inside the full model (14 rows) | 4.2e-7 | 6.3e-8 | 6.2e-7 | same | **PASS** |

The half model is exact to FP32 precision for this source and hole, so Stage 1's FE-geometry results stand as half-model results.

## 3. Hole choice and contamination study

**Hole (fixed rule: most FE points with R_FE ≥ 0.068; tie → larger):**

| Hole (mm) | 30 | 36 | 50 | 57 | 60 | 66 | 72 |
|---|---|---|---|---|---|---|---|
| Points ≥ 0.068 | 2 | 5 | 6 | 6 | 7 | 3 | **9** |

The rule selects **72 mm**: 9 points, at 74, 77, 86, 110, 122, 134, 157, 169 and 181 kHz.

**Method:**
- Contamination(f) = |gated reflection-window spectrum| / |gated incident spectrum| at the receiver of a **healthy** plate, using the D72 gates.
- This is the same measure as Stage 1's `fe_background_ratio`. With no hole, anything in the reflection gate is domain contamination.
- Healthy S0-only runs need only resolve S0, so the width study used coarse meshes: h 6 mm (≥ 4.4 cells per S0 wavelength at 200 kHz) and h 7.5 mm (≥ 3.6).
- **Coarse vs fine check** (FE-H at h 3.75 vs CW-6-270, same 0.600 m receiver): differences ≤ 0.023 absolute, about 10% of the value, at 60–134 kHz, and ≤ 0.001 at ≥ 150 kHz. That is ample for screening against 0.005.

**Contamination at the 9 D72 frequencies** (bold where < 0.005):
- Columns: name, half-width Ly (m), length Lx (m).
- The receiver is 0.595 m from the source (0.600 m for FE-H).

| f (kHz) | FE-H 0.27/1.23 (h 3.75) | CW-6-270 | CW-6-540 (2×) | CW-6-270L (Lx 1.47) | CW-7.5-540 (2×) | CW-7.5-810 (3×) | CW-7.5-1080 (4×) |
|---|---|---|---|---|---|---|---|
| 74 | 0.352 | 0.365 | 0.685 | 0.405 | 0.737 | 0.034 | 0.144 |
| 77 | 0.312 | 0.307 | 0.542 | 0.326 | 0.569 | 0.049 | 0.136 |
| 86 | 0.095 | 0.188 | 0.382 | 0.129 | 0.387 | 0.064 | 0.109 |
| 110 | 0.147 | 0.118 | 0.071 | 0.040 | 0.081 | 0.043 | 0.064 |
| 122 | 0.064 | 0.100 | 0.119 | 0.030 | 0.129 | 0.035 | 0.049 |
| 134 | 0.039 | 0.028 | 0.104 | 0.023 | 0.108 | 0.025 | 0.034 |
| 157 | **0.0048** | 0.017 | 0.017 | 0.008 | 0.016 | 0.010 | 0.015 |
| 169 | 0.009 | **0.0028** | 0.011 | **0.0047** | 0.012 | 0.0055 | 0.010 |
| 181 | 0.008 | 0.006 | 0.015 | **0.0026** | 0.015 | **0.0029** | 0.006 |
| **< 0.005** | 1 / 9 | 1 / 9 | **0 / 9** | 2 / 9 | 0 / 9 | 1 / 9 | 0 / 9 |

`width_study.json` also lists 50–200 kHz in 10 kHz steps.

**Where the contamination comes from** (healthy-plate envelope peaks, identified by travel path):
- **Side frame:** single-bounce arrival at about 0.75 m path. It is the largest term in the original layout (0.30 of the incident at 100 kHz). It leaves the gate as the plate widens.
- **End frame:** at x = Lx, only 40 mm behind the hole. Its reflection travels about 1.69 m, **inside** the reflection gate:
  - 0.17 of the incident at 100 kHz in the 2× model;
  - it vanishes when the plate is lengthened (CW-6-270L).
  - This is why 2× width is *worse* than 1× below 140 kHz: the side term moves out and the end term is exposed.
- **Back frame:** at x = 0, 30 mm behind the source. About 0.72 m path; 3.5% at 150 kHz, inside the **incident** gate.
- **Width effect is not monotonic:** 3× is cleaner than 4× at every D72 frequency. Side-bounce paths move into and out of the frequency-dependent gate as the width changes; I did not resolve each bounce, so this is a description, not a mechanism.
- **Root cause:** the 40 mm mass-proportional frame is thinner than one S0 wavelength (73 mm at 74 kHz, 53 mm at 100 kHz). It reflects several percent to tens of percent at these frequencies; it was qualified at higher frequency.

## 4. What it would take (estimates; nothing started)

**Geometry that keeps every frame reflection out of both gates at the lowest D72 frequency (74 kHz):**
- S0 c_g = 5392 m/s; the reflection gate spans paths 1.372–2.067 m, ending at 383 µs.
- Free half-width ≥ 0.99 m.
- Source to end frame ≥ 1.33 m.
- Source to back frame ≥ 0.35 m: this keeps the back-frame copy of the incident and its hole echo out of the gates.

**Cost basis:**
- 255 B/DOF host and 0.21 GB/M DOFs device, as measured in Stage 1 (FP32).
- dt 12.5 ns, 440 µs record, 0.35 ns per DOF-step measured on the 3060 Ti.
- H100 = 0.185 × the 3060 Ti time: Stage B's projection ratio, using FP64 on the H100. **Projected, never measured.**

| Option | Domain (Lx × half-width) | DOFs | Host RAM | Device | 3060 Ti-equivalent | H100 (projected) | Fits locally? |
|---|---|---|---|---|---|---|---|
| Original layout | 1.23 × 0.27 m | 19.8 M | 5.1 GB | 4.2 GB | 4.1 min/run | 0.8 min | yes (run) |
| 2× width (asked) | 1.23 × 0.54 m | 39.3 M | 10.0 GB | 8.3 GB | 8.1 min | 1.5 min | **no**; also still contaminated (0/9) |
| **(a) better absorber**, ~75 mm (about 1 λ at 74 kHz), compact | 1.32 × 0.305 m | 24.0 M | 6.1 GB | 5.0 GB | 4.9 min | 0.9 min | yes, if the absorber reaches the reflection target |
| (a) with a 150 mm absorber (about 2 λ) | 1.47 × 0.38 m | 33.1 M | 8.4 GB | 6.9 GB | 6.8 min | 1.3 min | **no** |
| **(b) time-gated clean domain** (one big run pair) | 1.76 × 1.03 m | 106.5 M | ~27 GB | ~22 GB FP32 (~45 GB FP64) | 21.9 min | **~4 min/run, ~8 min for the pair** plus mesh build (unmeasured, minutes) | **no**: cloud only |

**(a) Better side absorber (new, off-by-default code).**
- Needed: frame reflection ≤ about 0.002 per bounce from 74 to 200 kHz in about 1 λ, so that several bounces stay below 0.005. Candidates are a graded damping profile with a stiffness-proportional term, or an absorbing-layer formulation.
- Work: design plus a reflection-coefficient qualification on small local strips (each about a minute), then the two D72 runs locally (about 5 min each).
- Risk: whether ≤ 0.002 is reachable in about 1 λ with a simple graded layer is **unknown**. If it needs about 2 λ, the model no longer fits locally (33 M DOFs).

**(b) One H100 run pair of the full-size clean domain.**
- No new physics code is needed: the existing frame stays and the geometry keeps its reflections out of the gates.
- About 107 M DOFs; about 27 GB host and 22–45 GB device memory; about 4 min per run projected.
- The existing pod is an H200 NVL (`hetsv718t16liy`, previously 141 GiB GPU and 283 GB RAM). Its state, allocation and price must be rechecked first.
- Cheap local pre-check (not run): the same clean geometry with a healthy plate at h 9 mm (about 19 M DOFs, about 1.5 min) would confirm the contamination is < 0.005 before any cloud spend.

## Runs (all local, 3060 Ti; `SolverConfig(time_scheme='cd')`, FP32 plate, RAM guard passed)

| Run | DOFs | dt (ns) | Steps | Wall | RSS | Device |
|---|---|---|---|---|---|---|
| HF-HALF | 1.74 M | 11.780 | 12,734 | 7 s | 0.54 GB | 1.38 GB |
| HF-FULL | 3.47 M | 11.780 | 12,734 | 15 s | 0.88 GB | 1.64 GB |
| CW-6-270 | 7.65 M | 33.436 | 13,160 | 34 s | 2.00 GB | 2.27 GB |
| CW-6-540 | 15.27 M | 33.440 | 13,158 | 69 s | 3.81 GB | 3.40 GB |
| CW-6-270L | 9.14 M | 33.439 | 13,159 | 42 s | 2.34 GB | 2.48 GB |
| CW-7.5-540 | 9.78 M | 34.575 | 12,727 | 43 s | 2.43 GB | 2.58 GB |
| CW-7.5-810 | 14.66 M | 34.611 | 12,713 | 64 s | 3.73 GB | 3.30 GB |
| CW-7.5-1080 | 19.53 M | 34.667 | 12,693 | 86 s | 4.60 GB | 4.03 GB |

**Total:** about 6 min of GPU time. Outputs are in `outputs/validation-literature/diligent/` (gitignored); the backup is at `E:\TRAXIS Project Outputs\validation-literature\` with `SHA256-manifest-stage1-diligent-fe.csv`.
