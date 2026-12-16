# Dataset step 2: protocol amendment 3 (axis clamp rule; fixed before any table run)

Found on 2026-12-15 while preparing C3′, before any table, C3′ or pilot result. The C3′ attempt was stopped before it produced a result. Amendments 1 and 2 stay in force except as changed here.

## Defect in the clamp rule

**Protocol rule (C5: "axis clamp").** The shape's dt is 0.9 × the minimum stable step of orders 0 and 1. For order n ≥ 2, r_c(n, dt) is the smallest node radius such that dt ≤ **0.9** × the stable step of the order-n system with r < r_c fixed (`axisym_harmonic.clamp_radius`, default safety 0.9).

**The 10% margin is applied twice.** The condition becomes stable(n, clamped) ≥ min stable(0, 1). But the n² stiffness raises λ_max slightly everywhere, not only at the axis. Measured on 40 × 2:

| Order | Stable step vs orders 0/1 | Highest mode located at |
|---|---|---|
| 2 | −4.7e-9 relative | r = 640 mm |
| 5, 15, 30 | lower | the axis (r = 0.25 mm) |

After the axis is clamped, the remaining λ_max still exceeds the order-0 value by about 1e-9. No axis clamp can satisfy the rule, so the search clamps outward until almost the whole model is fixed: order 15 kept 0.02 M of 3.6 M nonzeros. That is not an axis clamp, and the tables would have been wrong for every n ≥ 2.

The check (b) round model and S1 are not affected. Their dt (4.79 ns, from the 3D slab) lies well inside the round model's own stable step, and the clamps found there were genuine axis clamps (order 17: 0.63 mm).

## Fix (tables, C1–C5, C3′, Diligent, tolerance grid)

r_c(n, dt) is the smallest node radius such that **dt ≤ 1.0 × stable(n, clamped)**. The shape's dt already carries the 10% margin, and `stable_dt` carries its own 2% margin on λ_max.

Measured: r_c = 0 / 0.60 / 1.28 / 1.94 / 3.03 mm for n = 2 / 5 / 15 / 30 / 45 on 40 × 2, and 0 / 0.60 / 0.98 / 1.60 / 2.35 mm on 20 × 0.75. Every clamped system is stable at least 3% above the shape's dt. The search takes about 1 s.

C5 is unchanged in form: r_c vs r_c/2, with the smaller dt = 0.9 × min stable(n, r_c/2), healthy and defect.

## Check (b) decision: a confound found in the 3D refinement (for the user; the fixed rule is not changed here)

The 3D in-plane refinement R0 → R1 changes the incoming wave by up to 0.611% envelope. Exact Lamb theory driven by R0's and by R1's own source nodes differs by 0.596%. So that change is almost entirely the **re-discretisation of the 4 mm disc source** on the finer mesh. With the source change removed, the mesh-only change is about 0.091%.

The round-model variants all reuse the same check (b) point forces, so their change is mesh only. The fixed decision rule compares raw changes. It therefore compares 3D "mesh + source" against round "mesh only", and is likely to call the 3D slab less accurate, which halts the queue (`checkb_decide`). This is reported to the user to decide before the queue is launched. The queue implements the rule as fixed.
