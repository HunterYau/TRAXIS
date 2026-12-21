# DSM Stage 4: assembly method (maps × table × maps, walls, two defects)

Written 2026-12-20 during Stage 4/5. Code: `traxis/dsm_method.py`, `traxis/dsm_edge.py`, `traxis/dsm_walls.py`,
`examples/dsm_assemble.py`, `examples/dsm_assemble_walls.py`, `examples/dsm_wall_tables.py`.

## 4a–4c. Single defect, open plate

- **Healthy maps.** The healthy 3D runs record the displacement on the ring nodes around every recess position (r = 25,
  30, 35 mm, top and bottom surface). The map is decimated in time.
- **Decomposition (4b).** At every 900 µs bin (21.1–469.9 kHz), the map spectrum is fitted by least squares with the
  regular waves J_n(k_i r)·{cos, sin}(nθ)·(through-thickness profile) of S0, A0 and SH0.
  - Order rule per wave: N_i = ⌈k_i r_max⌉ + 10 (`n_incident_waves`).
  - The incident field is split at t_split into an early and a late part. This avoids the wrap on the 900 µs period
    (pairing rule: early × all + late × early).
- **Scattering.** The outgoing coefficients are b = T a, with T the 40 × 2 mm table (Stage 2), propagating 3 × 3 block,
  top-surface convention.
- **Assembly (4c).** Electrode reciprocity with the charge kernel:
  - V_m^sc = P(b, g_m) − V_m^{h,(a)} ⊛ P(b, g_a).
  - g_x is PZT x's healthy map driven by a unit charge. It is the voltage-driven map convolved with the band-limited
    inverse of the charge sequence q = C(δ − w) of x's own run.
  - P(1, 2) = Σ c_n W_{n,i} b g is the closed-contour reciprocity pairing (|W·ω/2i − 1| ≤ 2.3e-4, test 5.1b).
- **Synthesis.** W4 on the 900 µs bins, then synthesis on the record slots, then the 5-cycle burst, then the window.
  - Test 5.6b measured this route against the direct v3 route (burst → `band_v4` on the full record) on the same record:
    1.3 % at 50 kHz, 0.6 % at 100 kHz, ≤ 0.07 % at 150–300 kHz (450 µs record, 0–400 µs window).
  - A flat-weight alternative followed by the v3 rule was worse above 150 kHz (≈ 0.25 %), because of the content outside
    the bins. The pre-registered route is kept.

## 4d. Wall correction

The healthy maps already contain all healthy edge reflections, and so do the receiver maps g_m. What is missing is the
scattered field coming back to a recess after the walls. The outgoing waves therefore satisfy

  b_s = T (a_s + Σ_r [M_{r→s} + G_{r→s}] b_r),

with M the wall operator (r = s: the self term) and G the free-space translation between two recesses (Graf's addition
theorem: `direct_translation`, exact to 8e-15).

### Edge reflection (`traxis/dsm_edge.py`)
- The free edge of the plate is modelled with the same through-thickness cells as the table (2.5D WFE). R(kt) is the
  matrix of reflected S0/A0/SH0 for a plane wave with trace wavenumber kt along the edge.
  - Includes S0 ↔ SH0 conversion; A0 is decoupled (cross terms ~1e-7).
  - Checks: power balance ~1e-5 to 2e-5; reciprocity R_S0,SH0·kx_S0 = −R_SH0,S0·kx_SH0; mirror R(−kt) = S R(kt) S.
- Evaluation by type of kt:
  - real kt: tables at all 404 bins (`outputs/dsm/edge/R_*.npz`);
  - imaginary kt: Chebyshev table (spline error ≤ 2.7e-5);
  - general complex kt: direct evaluation, cached.
- Edge-wave poles on the real kt axis:
  - flexural (Konenkov) at kt ≈ 1.002–1.006 k_A0;
  - extensional at kt ≈ 1.088 k_SH0.
  - They are located per bin; their residue gives the size of the edge waves.

### Wall operator (`traxis/dsm_walls.py`)
- **Paths.** Every image-lattice image of the source up to the distance limit is one path, i.e. one x-word and one y-word
  of edge hits.
- **Plane-wave form.** The outgoing order-n wave is written as plane waves (Sommerfeld/Weyl):
  - a half-space contour for one-axis paths;
  - a quadrant contour for corner paths.
  - Both include the evanescent legs (s = sinh η on geometric panels).
- **Reflection and expansion.** Each plane wave is reflected exactly at each edge, with phase −(k_n + k_n')X. It is then
  translated to the receiver and expanded with Jacobi–Anger.
- **Edge waves.**
  - One-axis paths shift their legs by δ = min(0.2, gap/3) to the causal side of the poles, so edge waves are included.
  - Corner paths keep vertical legs, with the poles subtracted (±5 % window); edge waves are not modelled in corner paths.
- **Quadrature.** Composite Gauss–Legendre with nalpha_per = 2. The real segment is split and graded (α = lo + Δ(3s² − 2s³))
  at the branch points, where a reflected type grazes an edge.
  - The branch-point split was found by the reciprocity check: without it, SH0 → S0 converged like h^1.5.

### Verification
| check | result |
|---|---|
| R = identity vs exact image solutions, all 30 paths up to 1 m, corners included, orders 0–12 | ≤ 2.7e-8 (`docs/research-results/dsm/stage4/walls_images.json`) |
| reciprocity M_AB[m,n]/ε_m vs M_BA[n,m]/ε_n, single-edge and one-axis paths, real R, 3 bins | ≤ 2.2e-4 (`walls_reciprocity.json`) |
| reciprocity, corner paths | S0/A0 diagonal blocks 1e-12 (self); S0↔SH0 blocks 0.1–0.3; cross pair A→B S0←S0 0.1 |
| quadrature convergence (nalpha_per 2 → 8), single-edge and one-axis paths | 1e-8 |
| quadrature convergence, corner paths, S0/SH0 | 0.5–4 % of each path's own size (A0 block 3e-8) |

**Corner paths are an approximation.** Each plane wave's edge order is decided by its ray (which edge it reaches
first). With S0 ↔ SH0 conversion the two edge matrices do not commute, so the integrand jumps where the order changes:
1. the quadrature converges slowly (O(h));
2. the operator is not exactly reciprocal.

Both are symptoms of the missing corner diffraction. The A0 block (no conversion, commuting reflections) is exact. The
effect on the signals is measured by tests 5.8b and 5.9 against direct simulation.

### Time limits (wrap on the 900 µs period; `examples/dsm_assemble_walls.py`, `examples/dsm_wall_tables.py`)
- **W4 first.** The coupled terms start from W4·a, so every intermediate is smooth in frequency.
- **Truncation Π.** After every operator, keep t ∈ [−40 µs, t0] with 20 µs cos² tapers, and zero elsewhere.
- **Free plate settings.** t0 = 300 µs (= the record length; window end 250 µs). Content cut at t0 reaches a receiver
  after the window.
- **Paths.**
  - S0/SH0 initial types: all paths with D ≤ 1.52 m (= c_S0 · 280 µs).
  - A0: weight cos²-tapered in τ = D/c_g,A0(f), from 280 to 340 µs.
  - The longest included delay is 1.52 m / c_SH0 = 490 µs, so content stays ≤ 810 µs < 860 µs: no wrap.
- **Solver.** Neumann series: Σ_k (Π T Π (M + G))^k b⁰. It stops at an increment < 1e-8 (at most 30 iterations).
- **Test of Π.** For a W4 pulse, Π (t0 = 300 µs) changes a pulse at 100 µs by 6e-4 and one at 250 µs by 9e-3. These are
  its W4 tails beyond t0, which reach the receivers after the window.

## 4e. Two defects
The same series runs with both recesses: M_AA, M_BB, M_AB + G_AB, M_BA + G_BA, all orders of interaction. Test 5.9
also reports interaction without walls, and plain superposition.

## Not modelled / approximations
- Corner diffraction.
- Edge waves on corner paths.
- Wall paths beyond the time limits above (they arrive after the window).
