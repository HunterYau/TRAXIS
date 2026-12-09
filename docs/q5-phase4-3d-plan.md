# Phase 4: plan for a 3-D Q5 GLL full-plate model (plan only, no full-plate runs)

The numbers below come from small local measurements (`examples/q5_phase4_measure.py`, results in
`docs/research-results/q5-phase4/measurements.json`; each run took seconds, < 300 MB VRAM) and from the Phase 3 2-D
results. H100 figures are **projections**, not measurements.

## 1. Mesh

| item | choice | why |
|---|---|---|
| plate element | Q5 GLL hexahedra, diagonal mass, h = 2.0 or 2.5 mm in-plane | Phase 3: both pass S0/A0 at 50–300 kHz |
| through thickness | 2 Q5 elements of 1.5875 mm each in the bulk | |
| recess floor | **1 Q5 element** | Phase 3: 1 vs 2 floor elements differ by ≤ 0.0006 T and ≤ 0.14% envelope. Two floor elements would add a third layer to the whole plate (+50% DOFs), so not cheap; keep one |
| bulk | one uniform full-plate `TensorLayout`: 250 × 250 × 2 cells (2.0 mm) or 200 × 200 × 2 (2.5 mm) | straight-sided and axis-aligned everywhere except the recess patch |
| recess patch | square [232, 268]² mm (2.0 mm) or [232.5, 267.5]² mm (2.5 mm): 18 or 14 bulk cells per side, replaced by a conforming O-grid of mapped Q5 elements | patch side is a whole number of bulk cells |
| recess geometry | quintic circle (geometry order 5) | |
| floor interface | the z-interface inside the patch warps from 1.5875 mm at the patch boundary to 1.5 mm at the recess wall | recess floor stays an element face; the patch boundary keeps the bulk's GLL nodes |
| transitions | patch elements have the same edge length as the bulk on the shared boundary; the O-grid grades radially with neighbour size ratio ≤ 1.25 | There are **no PZT patches**, so no strip artifacts of the Phase 1 kind. Check Jacobian ratio and the CD step of every patch element before any run |

**DOFs** (3 per node):
- h = 2.0 mm: 1251² × 11 nodes = **51.6 M DOFs**.
- h = 2.5 mm: 1001² × 11 nodes = **33.1 M DOFs**.
- The recess patch and the PZT bodies add < 1%.

## 2. PZT coupling: `attach_disk` can be reused unchanged

`attach_disk` and `couple_gpu_bodies` (`gpu_pzt_body.py`, device-resident) touch the host only through:
- `_point_weights(layout, xy)`, the surface interpolation of a uniform aligned `TensorLayout`;
- the layout counts;
- component-blocked host numbering, with body DOFs allowed after any `first_dof ≥ host_dofs`.

The PZTs at x = 150 and 350 mm are 85 mm from the recess edge and 82 mm from the patch. They sit entirely on uniform
straight-sided cells, so these conditions hold if:
- (i) the host vector keeps the full `TensorLayout` numbering, with the masked patch-interior nodes inert;
- (ii) the patch-interior DOFs are appended after 3·n_scalar;
- (iii) the PZTs use `first_dof` after the patch.

**No new PZT-coupling code is needed for the PZT bodies.** A mirror PZT (`surface='bottom'`) is already supported.

Caveat: the body is linear tetrahedra with consistent mass. In the 7 mm disk the radial resonance is about 285 kHz, inside
the band, and stiff P1 tets may shift it. The source-isolation test (§5) measures that. If it matters, the existing
`spectral_piezoelectric.py` (all-hexahedral Qp PZT) is the upgrade path; that changes the time step (below).

## 3. Time step and stepping scheme

| region | stable CD step (measured or estimated) |
|---|---|
| Q5 plate, 2.0 mm (2.5 mm) slab | 19.5 (21.5) ns by power iteration; the kernel's Gershgorin bound is 14.1 (15.3) ns |
| recess patch (curved, smaller elements near the wall) | not built; assume ≥ 15 ns, to be confirmed by power iteration on the patch |
| PZT, `attach_disk` P1 body, 2 / 3 layers | ≤ 10.8 / ≤ 7.0 ns (upper bound: body modes with the bond held) |
| PZT as Q5 GLL, 1 / 2 elements through 0.2 mm | ≈ 3.4 / 1.7 ns (stiffened NCE51 speed 4442 m/s; calibrated on the measured slab) |

For 350 µs of record:
- **Global CD at the PZT limit:**
  - P1 PZT: 0.9 × 10.8 ns → about 36 k steps.
  - Q5 PZT: 3.06 ns → about 114 k steps.
- **LTS, ME4 with ratio p** (Diaz/Grote; ME4 allows √3 × the CD step):
  - Coarse H ≈ 0.9·√3·15 ns ≈ 23 ns → about 15.2 k steps.
  - Each coarse step costs 2 full actions plus (2p − 1) local actions on the PZT region (< 0.1% of DOFs).
  - p = 2 for the P1 PZT and p = 5 for a Q5 PZT.
  - ME4 needs the source's second derivative; the burst's analytic f'' is available (Phase 3).

**Recommendation.** ME4-LTS for the production runs: fourth order in time, and its cost does not change if the PZT becomes
Q5. Global CD with the P1 PZT costs about the same and is the simpler first implementation. The existing ME4 code is
verified only for components (≤ 650 DOFs; Phase 3 verified the p = 1 algebra), so p > 1 needs a validated GPU scheduler.

## 4. Cost

Measured on the 3060 Ti, 3-D Q5 slab with 2.08 M DOFs (FP64):
- action 1.80 ms, CD update 0.61 ms → **1.16 ns per DOF-step** for CD and about 2.2 ns for ME4;
- device memory about 104 B/DOF (5 vectors) for CD, about 120 B/DOF for ME4.

| | Q5 2.5 mm (33.1 M DOFs) | Q5 2.0 mm (51.6 M DOFs) |
|---|---|---|
| device memory, CD / ME4 | 3.4 / 4.0 GB | 5.4 / 6.2 GB |
| 3060 Ti (8 GB), global CD, P1 PZT (36 k steps) | ≈ 23 min | ≈ 36 min (tight: 6.8 GB free) |
| 3060 Ti, ME4-LTS (15.2 k steps) | ≈ 18 min | ≈ 29 min (6.2 GB, at the limit) |
| 3060 Ti, global CD, Q5 PZT (114 k steps) | ≈ 1.2 h | ≈ 1.9 h |
| H100 80 GB (projected), ME4-LTS | ≈ 0.6–1.2 min | ≈ 1–2 min |
| H100 (projected), global CD, P1 PZT | ≈ 0.7–1.4 min | ≈ 1.1–2.2 min |

- The H100 projection assumes the kernel is bandwidth-bound: about 70 B/DOF-step for CD and 140 for ME4, at 50–100% of
  2–3.35 TB/s. The 3060 Ti result is FP64-compute-bound (about 150 GFLOP/s), so the speedup is about 30×, not the 130×
  FP64 peak ratio.
- Add CPU setup (patch, PZT condensation, certificates): minutes.
- Before relying on these numbers, run one 20-step H100 timing of the real kernel.

## 5. Run matrix (6 bursts from one broadband run each, by convolution as in Phase 3)

| # | meshes | plate | source | runs | purpose |
|---|---|---|---|---|---|
| A | 2.0, 2.5 | defect + healthy | top PZT actuator (as in the archive) | 4 | coarse/fine qualification; defect-induced metric |
| B | 2.0, 2.5 | defect + healthy | top + bottom mirror PZT, in phase / anti-phase | 8 | mode-pure S0 and A0 (optional) |
| C | 2.0, 2.5 | defect | surface tractions on the PZT footprint, S0 / A0 pattern, no PZT body | 4 | **source isolation** |

For the electrical voltage drive, linearity holds for a fixed electrical state; the drive is a voltage impulse.

**Source-isolation test.**
- Compare the coarse/fine Phase 2 metrics for C (traction) against A/B (PZT).
- Record the receiver's surface displacement under the PZT footprint *and* its voltage.
- The share of coarse/fine disagreement in A/B that is absent in C comes from the PZT region (body discretization, tie,
  P1 resonance).
- Disagreement present in C comes from the plate and recess.
- Pass criteria: Phase 2's, unchanged.

**Total:** 16 runs, about 20–40 H100-minutes of stepping. Locally, the 2.5 mm meshes fit the 3060 Ti at about 20 min per
run; the 2.0 mm meshes are at the 8 GB limit. All of this needs explicit approval and, for RunPod, the AGENTS.md pod
checks.

## 6. Missing pieces (to build and component-test first)

1. **Masked `TensorLayout` kernel.** Skip the patch cells and make their interior nodes inert. This is a copy of the
   `gpu_tensor` kernel with a cell mask, in a new module.
2. **Q5 recess patch generator.** It must conform exactly to the bulk GLL boundary nodes, use a quintic circle and a
   warped floor interface, and run element-quality and CD-step checks. Its operator is `gpu_mapped_tensor` on explicit
   connectivity, scattering into global ids.
3. **ME4-LTS GPU scheduler with p > 1**, a fine region of PZT bodies plus host cells, and a stability certificate.
   Alternatively, global CD as the first version.
4. **Traction-footprint source** (run C) and the mirror-PZT drive pattern (B; `attach_disk` already supports
   `surface='bottom'`).
5. **Healthy-plate companion** on the *same* mesh. Keep the patch topology with the recess cells filled, so that
   defect − healthy isolates the recess, as in Phase 3.
6. **Validation before any full plate:**
   - a small 3-D slab with a recess patch (≤ 10 min, ≤ 6 GB): a Lamb arrival check like Phase 3 (a), patch-vs-uniform
     agreement;
   - an `attach_disk` + masked host test on a coupon;
   - a P1-vs-Q5 PZT component comparison.
EOF
