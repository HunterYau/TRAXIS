# Open-receiver reciprocity: exact relation and Step 5 check (2026-12-14)

User decision 3 (after Stage B). Report only, small Step 5 layout runs only.
The plan, the limit and the predictions were committed in f2190a3, before any run (`examples/q5_reciprocity_open.py`).
Results: `docs/research-results/q5-reciprocity-open/analysis.json` (`analyze`) and `channels.json` (`channels`, §3, added after the runs, report only). Raw records: `outputs/q5-reciprocity-open/` (not committed).

**Fixed check (adopted default solver, ME4 2×, plate FP32): FAIL. The worst frequency gives 1.77e-3 against the ≤ 1e-5 limit.**
The relation itself holds exactly under central differences: 1.1e-13 in FP64 and 4.7e-7 in FP32. The failure is a property of the ME4 time scheme (§3–4).

## 1. Electrode conditions and the exact relation (a)

These are the conditions of every 8-PZT run:
- Transmitter x is voltage-driven: 1 V impulse at step 0, then 0 V (shorted).
- Every other PZT is open.

Notation:
- K0 is the stiffness with all electrodes shorted.
- PZT y open adds the rank-one term g_y g_yᵀ / C_y. The engine applies this in `_body_stiffness`.
- The drive force is −g_x V_x.
- V_y^(x) = g_yᵀu / C_y is the open-circuit voltage of y when x transmits.
- w_x = g_xᵀu / C_x is the transmitter's own recorded channel.
- Q_x^(x) = C_x (V_x − w_x) is the charge on the driven electrode.

**Exact relation.** For two PZTs a and b, with ∗ the discrete convolution of the recorded sequences:

    V_b^(a) ∗ Q_b^(b) = V_a^(b) ∗ Q_a^(a)

Equivalently, V_b^(a)/Q_a^(a) = V_a^(b)/Q_b^(b) in the z-domain. This is the symmetry of the open-circuit transfer per unit transmitter charge, the mutual elastance.

The plain swap V_b^(a) = V_a^(b) holds only if Q_a^(a) = Q_b^(b), meaning identical PZTs, bonds and surroundings. That is not true for Step 5, where the bonds are 30 µm and 60 µm, nor in general for the plate.

**Proof for the CD update.** In the z-domain the CD step is A(z) U = dt² F with

    A(z) = M(z − 2 + z⁻¹) + (dt/2) C_d (z − z⁻¹) + dt² K,

which is symmetric for symmetric M, C_d and K.
- Experiment a: K^(a) = K0 + g_b g_bᵀ/C_b, and F^(a) = −g_a V_a.
- Experiment b: K^(b) = K0 + g_a g_aᵀ/C_a, and F^(b) = −g_b V_b.

From U^(b)ᵀ A^(a) U^(a) − U^(a)ᵀ A^(b) U^(b) = dt² U^(a)ᵀ(K^(a) − K^(b)) U^(b), substitute the forces and the two rank-one terms. Every term then reduces to the four recorded channels, giving

    C_a V_a^(b) (V_a − w_a^(a)) = C_b V_b^(a) (V_b − w_b^(b)),

which is the relation above. It is an algebraic identity of the update, so the only error is roundoff.
- `tests/test_port_reciprocity.py` checks this on a 30-DOF model that steps exactly like the engine: 6.7e-13. The plain swap on the same model is off by about 4.
- The relation is implemented in `examples/q5_plate8_protocol.py` (`port_reciprocity_sides`).

**ME4.** The engine applies K to z = u − (dt²/12) M⁻¹K u, where K includes the open term, and the drive force is not corrected. The two experiments' operators then differ by

    −(dt⁴/12) [K^(a) M⁻¹ K^(a) − K^(b) M⁻¹ K^(b)].

This term contains products of the open terms with K0 and is not rank-one in the recorded channels. The identity therefore has a defect of relative order dt². On the test model the defect falls by 4.0× per halving of dt.

An exact ME4 relation would need extra recorded channels:
- h_xᵀu with h_x = K0 M⁻¹ g_x / √C_x;
- the constants g_xᵀ M⁻¹ g_x.

This is derived, not implemented.

## 2. Step 5 runs (b)

**Model:** the Step 5 reciprocity pair (coarse defect mesh, absorbing frame, bond dashpots, A bond 30 µm, B bond 60 µm, NCE51). The only change is the receiver, which is open instead of shorted.

**Run settings:**
- Both capacitances: 7.0067e-10 F.
- dt0 = 4.6124 ns.
- Record 450 µs, whole record.
- Bursts: 5-cycle Hann at 50, 100, 150, 200, 250, 270, 285 and 300 kHz.
- Measure: max|lhs − rhs| / max|rhs|.
- One fresh process per run.
- CG residuals ≤ 5.5e-16 in all 10 runs.

| Run | Scheme, plate precision | dt | Exact relation, worst over 8 frequencies | Plain V–V swap | Wall time A / B |
|---|---|---|---|---|---|
| **default (fixed check)** | ME4 2×, FP32 | 9.22 ns | **1.77e-3, FAIL** (50 kHz: 1.27e-3) | 8.1e-2 | 211 / 213 s |
| me4x2-fp64 | ME4 2×, FP64 | 9.22 ns | 1.77e-3 | 8.1e-2 | 346 / 347 s |
| me4x1-fp64 | ME4 1×, FP64 | 4.61 ns | 3.59e-4 | 8.1e-2 | 683 / 681 s |
| cd-fp64 | CD, FP64 | 4.61 ns | **1.1e-13** | 8.1e-2 | 384 / 386 s |
| cd-fp32 | CD, FP32 | 4.61 ns | **4.7e-7** | 8.1e-2 | 254 / 254 s |

The worst frequency is 300 kHz in every run. The mismatch rises steadily from 50 kHz (ME4 2×: 1.27e-3 → 1.77e-3).

**Predictions, written before the runs, against the results:**
- cd-fp64 at roundoff (≤ 1e-10): yes, 1.1e-13.
- ME4 2× / 1× about 4: 4.9 at the worst frequency, and 4.9–5.1 across the frequencies. That is second order with a visible higher-order part at this dt.
- FP32 adds its own floor: under CD, 4.7e-7, which is 20× below the limit. Under ME4 it cannot be seen: default and me4x2-fp64 agree to 3 digits.

## 3. Where the ME4 defect is

Each recorded channel was compared with cd-fp64 on bursts (max-norm relative difference):

| Channel | ME4 1× (100 / 300 kHz) | ME4 2× (100 / 300 kHz) |
|---|---|---|
| Receiver open-circuit voltage V_B^(A), V_A^(B) | 2.4e-5 / 4.6e-4 | 4.8e-5 / 5.5e-4 |
| Transmitter channel w_A, w_B (driven charge) | 6–7e-3 / 5–7e-3 | 2.8–3.3e-2 / 2.5–3.2e-2 |
| Relation sides lhs, rhs | 2.5–2.8e-3 | 1.1–1.3e-2 |

- **Received voltages are accurate under ME4.** Their difference from CD is mostly CD's own dispersion error, which grows with frequency. Against ME4 1× as the reference, the receiver voltage on bursts differs by:
  - up to 1.0e-4 for ME4 2×;
  - up to 4.6e-4 for CD (300 kHz).
- **The error is in the driven electrode's charge.** Under ME4, w is off by 0.6–0.7% at 1× and 2.5–3.3% at 2×, in band. This scales about 4.6× per halving of dt.
- This fits the operators:
  - CD's static limit is exact: A(1) = dt² K.
  - ME4's static stiffness is K − (dt²/12) K M⁻¹ K.
  - The quasi-static near-field deformation of the driven PZT is built from stiff local modes, where (ω dt)²/12 is not small. So that response is off by percent, even though in-band wave propagation is accurate.

The 8% plain-swap mismatch is the same for every scheme, to 3 digits. It is physical: the two PZTs draw different charge (Q_A ≠ Q_B), so it is not a numerical error.

## 4. The remaining 1e-4 in Stage B (c)

Stage B: the plain swap gave 5.5e-3 and the charge-corrected diagnostic gave 1.0e-4, with the default solver (ME4 2×, FP32).
- **Not a capacitance mismatch or the wrong formula.** All eight Stage B PZTs have the same C (1.3662e-9 F). The Stage B diagnostic v_m(c) ∗ (δ − w_m) = v_c(m) ∗ (δ − w_c) is therefore exactly the relation in §1, which holds to 1e-13 under CD.
- **It is the ME4 scheme's O(dt²) defect** in the driven-electrode charge (§1, §3). On Step 5 the same relation goes from 1.8e-3 (ME4 2×) to 3.6e-4 (ME4 1×) to 1.1e-13 (CD). FP32 contributes nothing visible under ME4 and 4.7e-7 under CD.
- **Size.** The defect depends on the layout. It is 1.8e-3 on Step 5 and 1.0e-4 on the 8-PZT plate, which has a different PZT material (SM412), bonds and mesh. In both cases it is about 2% of the plain-swap mismatch. I did not re-run Stage B to measure the plate value directly; this round was limited to small runs.
- **Consequence.** With ME4 at the adopted step, the relation cannot reach 1e-5 on either model. ME4 1× does not reach it either (3.6e-4). Extrapolating the dt² scaling, ME4 would need about dt0/6 on Step 5. This is an estimate, not measured.

## 5. What this means for the dataset method (options, nothing decided)

The method relies on reciprocity, and with ME4 the transmitter's charge is the weak quantity.

1. **CD for runs where reciprocity matters.**
   - The relation holds to 4.7e-7 in FP32.
   - Measured cost on Step 5: 1.20× the default wall time in FP32 (254 vs 211 s), and 1.11× in FP64 (384 vs 346 s).
   - CD has more in-band dispersion: receiver bursts are up to 4.6e-4 from ME4 1× at 300 kHz, against 1.0e-4 for ME4 2×. This has not been judged against the speedup error budget. It would need that check, and the full-plate cost would need re-measuring.
2. **Keep ME4 and implement the exact ME4 relation.** This needs the extra recorded channels in §1 per PZT. The derivation still needs a test like `test_port_reciprocity`. No added solve cost is expected, but this is not measured.
3. **Keep ME4 and accept the defect.** About 1e-4 on the plate and 1.8e-3 on Step 5, so 1e-5 is not met.

The received voltages are accurate under ME4 (about 1e-4 between ME4 2× and 1×). A method that needs only receiver voltages, and not transmitter charges, is not affected by this defect.
