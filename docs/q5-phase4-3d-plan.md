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

**Update after validation step (a):** the P1 bodies are 3–35% off (`docs/q5-validation-a-pzt.md`).
- The production body is the curved Q5 GLL PZT, `pzt_slab.attach_spectral_disk`. It uses the same tie and the same
  `BodyAttachment`, and `couple_gpu_bodies` runs it unchanged.
- Coupled CD limit at h = 2.5 mm: 3.59 ns.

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

**Decision (accepted plan): global central difference first**, with the existing PZT body, at the coupled step
certified by `couple_gpu_bodies`. ME4 local time stepping is deferred until a GPU scheduler with p > 1 is validated on its
own. The existing ME4 code is verified only for components (≤ 650 DOFs; Phase 3 verified the p = 1 algebra).

## 4. Cost (updated after validation step (a))

**Inputs.**
- Step (a) showed that P1 PZT bodies miss the 2% criteria by 3–35%, so the production body is the Q5 PZT.
- Its coupled CD limit is 3.59 ns, so the run step is 3.41 ns. A 350 µs record takes **103 k steps**.
- Measured throughput in the step (a) slab (3.84 M DOFs, Q5 PZT patches, probes): 137 s for 26.4 k steps, i.e.
  **1.35 ns per DOF-step** on the 3060 Ti.
- H100: **memory-bandwidth scaling, 7.5× the 3060 Ti** (the requested 7–8×). This is not measured.

| per run | Q5 2.5 mm (33.1 M DOFs) | Q5 2.0 mm (51.6 M DOFs) |
|---|---|---|
| device memory (CD + two Q5 PZT patches) | ≈ 3.5 GB | ≈ 5.5 GB (8 GB card: tight) |
| 3060 Ti, global CD | **≈ 77 min** | **≈ 2.0 h** |
| H100 (7.5×, projected) | ≈ 10 min | ≈ 16 min |

**Whole run matrix (§5), 8 runs per mesh:**

| | 3060 Ti | H100 (projected) |
|---|---|---|
| 2.5 mm | **≈ 10.3 h** (A + C only: 4 runs, ≈ 5.1 h) | ≈ 1.4 h |
| 2.0 mm | ≈ 16 h | ≈ 2.1 h |
| both meshes, 16 runs | ≈ 26 h | ≈ 3.5 h |

- The fine run's refined PZT (Q5 side 2) may lower the coupled step slightly. Its limit is not yet measured.
- CPU setup (PZT condensation, patch mass inverse, step bound) takes minutes.
- ME4 local time stepping, deferred, would cut these roughly 3–6×.
- Before relying on H100 numbers, run one 20-step timing on the H100 (needs approval).

## 5. Run matrix (6 bursts from one broadband run each, by convolution as in Phase 3)

| # | meshes | plate | source | runs | purpose |
|---|---|---|---|---|---|
| A | 2.0, 2.5 | defect + healthy | top PZT actuator (as in the archive) | 4 | coarse/fine qualification; defect-induced metric |
| B | 2.0, 2.5 | defect + healthy | top + bottom mirror PZT, in phase / anti-phase | 8 | mode-pure S0 and A0 (optional) |
| C | 2.0, 2.5 | defect | surface tractions on the PZT footprint, S0 / A0 pattern, no PZT body | 4 | **source isolation** |

**The PZT body is refined together with the plate** between the coarse and fine runs of every pair. If the same PZT mesh
were used in both runs, the pair would not test PZT discretization error, and the report must say so.

For the electrical voltage drive, linearity holds for a fixed electrical state; the drive is a voltage impulse.

**Source-isolation test.**
- Compare the coarse/fine Phase 2 metrics for C (traction) against A/B (PZT).
- Record the receiver's surface displacement under the PZT footprint *and* its voltage.
- The share of coarse/fine disagreement in A/B that is absent in C comes from the PZT region (body discretization, tie,
  P1 resonance).
- Disagreement present in C comes from the plate and recess.
- Pass criteria: Phase 2's, unchanged.

**Total:** 16 runs; see §4 for cost. All of this needs explicit approval and, for RunPod, the AGENTS.md pod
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
5. **Healthy-plate companion: same nodes and elements as the defect mesh.** The recess cells are filled with
   aluminium, not regenerated as a separate mesh. The defect plate drops those cells' contributions (their interior nodes
   become inert), so defect − healthy isolates the recess, as in Phase 3.
6. **Validation before any full plate:**
   - a small 3-D slab with a recess patch (≤ 10 min, ≤ 6 GB): a Lamb arrival check like Phase 3 (a), patch-vs-uniform
     agreement;
   - an `attach_disk` + masked host test on a coupon;
   - a P1-vs-Q5 PZT component comparison.
