# Dataset method on a test plate (DSM), Stage 1 protocol: plate size, layout, recess shape

Written 2026-12-20 before any Stage 1 run. Branch `research/dataset-scattering-tables`.
Model fixed by the user: SM412 PZTs bonded with salol (30 µm), aluminium plate 3.175 mm thick, free edges, nominal recess
sizes, no temperature modelling; `dataset` profile (CD) for every simulation; processing band 20/30/440/470 kHz (see note),
v3 rule, 450 µs records analysed over 0–400 µs, 900 µs zero-padded period for frequency-domain work.

Band: the dataset band v4 of amendment 4 (`examples/dataset_step2_axisym.band_weight_v4`, V4 = 20/30/440/470 kHz): W = 0
below 20 kHz, cosine 20–30 kHz, 1 on 30–440 kHz, cosine to 0 at 470 kHz. It matches the prompt and lies inside the table
bins (21.1–468.9 kHz). (The 2D proof's band was 20/30/450/500 kHz; amendment 4 replaced it for 3D.)

## 1. Safe two-defect distance (Lamb theory, before the table exists)

**Assumption of the method.** Each recess is represented by its table, which maps incoming propagating waves to
outgoing propagating waves on a circle around it. The two-defect arithmetic translates one recess's outgoing waves to the
other recess (Graf's theorem, open plate). This is exact only if (i) the two recess circles do not overlap and (ii) the
evanescent near field of each recess has died out before it reaches the other. Following the prompt literally, each
recess's circle *including* its near-field zone must not overlap the other's: edge-to-edge gap g ≥ 2 r_nf.

**Near-field radius r_nf.** The slowest-decaying non-propagating wave of the plate (exact discrete Bloch waves of a fine
healthy cell, h = 0.5 mm, z edges [0, 2 mm, 3.175 mm], order 5; Lamb and SH families) has decay rate κ(f) = min |Im k|.
r_nf(f) = ln(1/ε) / κ(f) with **ε = 1e-3** (10× below the 1% limit). Reported for 20–470 kHz; the design value is the
maximum over **f ≥ 40 kHz** (the user's reliable lower limit; Stage 2 checks the burst energy below 40 kHz).
**Safe gap:** g_safe = 2 r_nf(design) rounded up to the next 5 mm, plus a 10 mm margin. Confirmed in Stage 2 from the table runs.

## 2. Recess shape

40 × 2 mm (diameter × depth) unless two of them at g_safe plus the clearances do not fit on the chosen plate; then
30 × 1.5 mm.

## 3. Plate size: fixed requirements (every simulation of Stages 3 and 6)

Simulations: healthy with map output, single defect, two defects; each on the full plate (no symmetry reduction with
asymmetric recess positions).
- **RAM:** available RAM at launch ≥ estimated peak process RAM + 1.5 GB.
- **GPU:** peak device memory used (including the display) ≤ 7.5 GB, measured with map output on.
- **Run time:** each simulation ≤ 2 h (450 µs record).
- **Disk:** C: keeps ≥ 10 GB free after all records of Stages 3 and 6 (move old outputs to E: if needed, hash-verified).
- **Measurement:** short runs (300 steps, map output on, the production channel count), peaks from `traxis.peak_monitor`,
  time per step after graph capture; extrapolated linearly in DOFs where a size cannot be run under the RAM guard.
- 500 × 500 mm with the real 8-PZT layout first; otherwise the largest smaller square that meets every requirement
  (5 mm steps), with 3–4 PZTs placed asymmetrically.

**Meaningful-plate requirements:** clearance ≥ 25 mm from every recess rim to the plate edges and to every PZT patch;
transmitter–recess and recess–receiver centre distances ≥ 100 mm for the compared pairs. If these leave no meaningful
single-defect test, stop and report.

## 4. Layout

Two identical recesses at centre distance ≥ 2R + g_safe; the single-defect position is one of them. Two transmitters:
one near the recesses, one far. On the 500 mm plate the transmitters are P1 (corner) and P2 (mid-edge), so that their
healthy maps also give every receiver map by the symmetry rotation (Stage 4f).

## Records

Code: `examples/dsm_stage1.py`, `traxis/dsm_plate.py`, `traxis/dsm_maps.py` (new). Results:
`docs/research-results/dsm/stage1/`. Large data: `outputs/dsm/`.
