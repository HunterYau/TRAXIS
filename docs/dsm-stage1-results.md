# DSM Stage 1 results: plate size, layout, recess shape

Protocol: `docs/dsm-stage1-protocol.md` (commit bfa383e). Data: `docs/research-results/dsm/stage1/`.

## Safe two-defect gap (`gap.json`)
- Slowest evanescent decay of the healthy plate (exact discrete Bloch waves, h = 0.5 mm Q5 cell, fine z; a 1 mm cell
  agrees to 4e-7). r_nf = ln(1000)/κ.
- r_nf: 44.2 mm at 20 kHz (A0 companion, k = iκ; Kirchhoff check 160 vs 156 1/m); 18–21 mm over 100–350 kHz;
  31.1 mm at 440 kHz; **49.5 mm at 470 kHz** (the A1/SH1 cut-off is at 487.8 kHz, so decay is slowest at the band top).
- Pre-written rule (maximum over f ≥ 40 kHz): g = 2 × 49.5 = 99 mm. **g_safe = 110 mm** (edge to edge).
- The rule is conservative. At 470 kHz W4 = 0, and the bursts carry little energy above 400 kHz. Stage 2 checks the
  actual near field from the table run.

## Recess shape
- **40 × 2 mm.** Two of them at the 110 mm gap fit on 500 mm with large clearances, so 30 × 1.5 is not needed.
- Patch: P 25 mm, n_in 4, n_out 6, a_frac 0.55, on the bottom face. The flat layer interface is at the 2 mm floor
  (identical recesses).

## Plate size
**500 × 500 mm qualifies**, with the real 8-PZT layout.

Short runs: 483 CD steps at dt0 = 4.61186 ns, dataset profile, transmitter P1, fresh process each. 450 µs = 97,575 steps.

| variant | DOFs | peak RSS | drop in available RAM | peak GPU (whole card, display 0.62 GB incl.) | s/step | projected 450 µs run |
|---|---|---|---|---|---|---|
| healthy + map (16 positions, 265,710 channels) | 34,927,569 | 6.05 GB | 5.99 GB | 6.05 GB | 28.2 ms | 48.4 min |
| single (B) | 34,927,569 | 5.76 GB | 5.66 GB | 6.04 GB | 28.1 ms | 47.7 min |
| two (A+B) | 34,927,569 | 5.99 GB | 5.70 GB | 6.03 GB | 28.2 ms | 47.8 min |

- **Requirements:** GPU ≤ 7.5 GB ✓; ≤ 2 h ✓; RAM guard (available about 10.3 GB ≥ 6.1 + 1.5) ✓.
- **Disk:** the map record is 2.09 GB per healthy run (4.2 GB for two). C: has 18.8 GB free ✓.
- The map recorder costs +0.4% time and +0.1 GB device memory.

**Memory fix (host RAM only).**
- The first 500 mm probes peaked at 9.13 GB RSS. That failed the guard against about 10.3 GB available.
- Cause: CuPy's pinned host staging pool. It keeps pinned blocks as large as the largest host-to-device copy. A test
  showed a 2 GB `cp.asarray` leaves 2 GB resident.
- Fix: `traxis/dsm_plate.host_and_solver` disables the pool (`cp.cuda.set_pinned_memory_allocator(None)`). Copies stay
  bitwise identical: the residuals are unchanged, and the smoke test still gives bitwise-equal voltages.
- Result: peak RSS 9.13 → 6.05 GB.
- The first probe records are overwritten in `probes/`. Their numbers are: healthymap 9.13 GB, single 9.11, two 9.07,
  device and s/step the same.

**Map writing.** The map file is now written sequentially, not memory-mapped, so dirty mapped pages cannot accumulate in
RAM. The smoke test is unchanged: map spectrum vs per-step probe DFT 2.6e-8 / 1.4e-8 (FP32 storage), and the voltages
are bitwise equal with and without the map.

## Layout (`layout.json`, `layout.png`)
- **PZTs:** P1 (40,40), P2 (250,40), P3 (460,40), P4 (460,250), P5 (460,460), P6 (250,460), P7 (40,460), P8 (40,250).
- **Recesses** (bottom face): A (180,300) and **B (300,150) = the single-defect position**.
  - Centre distance 192.1 mm; edge gap 152.1 mm ≥ 110 ✓.
  - Rim to plate edge ≥ 130 mm. Rim to PZT patch ≥ 85 mm.
  - PZT–recess centre distance ≥ 120.8 mm (P2–B), so every pair is ≥ 100 mm.
- **Transmitters:** P2 is near (121 mm to B), P1 is far (270 mm to B, 295 mm to A). They are the corner and mid-edge PZTs,
  so the square symmetry turns their healthy maps into all 8 receiver maps (Stage 4f).
- **Map rings:** the 8 square-symmetry images of A and of B (16 centres). Nodes within ±0.6 mm of r = 25, 30, 35 mm,
  on the top and bottom faces, 3 components. Recorded at 0.249 µs (D = 54 steps) through a 12th-order Butterworth at
  650 kHz (FP64 state).
