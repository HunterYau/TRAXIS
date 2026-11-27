# GLL PZT mass discrepancy: diagnosis and remedies

This study adds separate research code on `research/spectral-solver-optimization`
after `c75e422`. The previous consistent-mass, GLL, sparse, tensor, native CUDA
Graph, exact condensed-mass and LTS implementations are unchanged. SHA-256
verification covers **797 existing tracked files**, with no differences.
There were no full-plate runs, shortened full-plate benchmarks, RunPod actions
or production configuration changes.

The main result is that the original 1.24–1.48% discrepancy is a **real mass
quadrature effect on initial acceleration**, not evidence that every received
wave has that error. Both in-plane and thickness lumping contribute. A
directionally blended mass can meet the provisional 1% gate in the tested
signal windows, but a new **equivalent parallel interface reduction** preserves
consistent mass and recovers about 69–70% of the GLL mass-operation time saving.
That exact improvement is the preferred next path.

## What the previous percentage actually measured

The previous GPU fixture observed the first 1.1–1.2 ns of a driven, collocated
PZT's mechanical charge readout. Its probe is `g^T u/C`. On a voltage-driven
actuator this is a **mechanical equivalent voltage**, not the imposed terminal
voltage. The distant open receiver signals had not become meaningful S0/A0
received pulses. The source was a sine starting at zero, without a gradual
amplitude window.

For zero initial state and `F(t) = F0 sin(omega t)`, the continuous system gives

```
u(t) = omega*t^3/6 * M^-1 F0 + higher powers of t
V_mechanical(t) = omega*t^3/6 * g^T M^-1 F0/C + higher powers of t
```

The relative discrepancy in that leading term is independent of the carrier
frequency. It is also independent of a time integrator as its timestep tends
to zero. Replacing the timestep cannot restore the omitted consistent mass.

Independent CPU sparse solves of `g^T M^-1(-g)/C` reproduce **1.2360078% and
1.4850349%** for the same six/eight-ring supports. The previous GPU short-time
values were 1.2361681% and 1.4848304%. This agreement isolates the cause without
running the LTS integrator again. The full GLL GPU inverse also matches its
own independently assembled CPU mass to about `1e-16`; a CPU fallback, FP32
arithmetic, incorrect capacitance or incorrect voltage units is not needed to
explain the difference.

## Mathematical cause

Q2 displacement shape functions have degree two. Their mass products have
degree four, while three-node GLL quadrature is exact only through degree
three. In the thickness direction, with nodes `[-1,0,1]`,

```
M_GLL - M_consistent = (1/15) * [1,-2,1] [1,-2,1]^T
```

after factoring out density and the geometry scale. The identity was verified
to `2.9e-16`. The constant and linear polynomial mass ratios are one, but the
quadratic ratio `M_consistent/M_GLL` is **0.4**. GLL assigns 2.5 times the
consistent inertia to that highest local pattern. Tensor products give ratios
down to `0.4^3 = 0.064`; correct total mass does not imply correct inertia for
every deformation pattern. This is the rank-one structure described by
[Teukolsky](https://arxiv.org/abs/1412.2276).

The current extruded disk has bilinear in-plane geometry and affine thickness:
`M_consistent = A_xy ⊗ Z`. Both `A_xy` and `Z` are affected by full GLL
lumping. The mapped Jacobian also means GLL mass does not dominate consistent
mass in every direction. Original interface constraints must remain
`T^T M T`; they are not diagonal just because the unconstrained body is lumped.
No second lumping of that projected mass was performed.

The force/electrode readout is mostly sensitive to the low-order through-depth
patterns. An explicit Legendre decomposition of the eight-ring initial
curvature found:

| Through-depth part of the voltage curvature | Consistent, V/s² per unit drive | GLL | Share of the total curvature discrepancy |
|---|---:|---:|---:|
| P0, depth-averaged in-plane response | -6.5118e12 | -4.3485e12 | about 1.049 percentage points |
| P1, linear thickness extension | -1.99727e14 | -1.98827e14 | about 0.436 percentage points |
| P2, quadratic depth variation, direct charge contribution | below 0.01 | below 0.01 | negligible directly |

The P2 acceleration itself changes substantially, but under full flat
electrodes it has almost no direct charge observation here. Constraints and
inertial coupling alter the lower-order response. Thus the explanation is
**not simply that the electrode directly measures a large quadratic thickness
resonance**. Most of the eight-ring initial voltage error is the smaller
in-plane contribution changing by roughly one third; thickness lumping also
matters. The three thickness-plane charge contributions have the same sign
in this startup test. Excessive cancellation is not its main amplifier.

A separate one-dimensional rod illustration gives a high quadratic-mode
frequency ratio `sqrt(0.4)`, about 36.8% lower with GLL. For the recorded NCE51
moduli and 0.5 mm thickness, the short-circuit rod's high mode is 9.645 MHz
consistent versus 6.100 MHz GLL. Those are **illustrative rod modes, not claimed
3D PZT resonance predictions**. In the actual small 3D receiver, the lowest
clamped mode moved from 806.462 to 800.827 kHz (about -0.699%), while the maximum
mode moved from 8.434 to 6.370 MHz. Large changes in less-observed high modes
can coexist with small 50–300 kHz voltage errors.

## Remedies tested

All retain FP64, the same mesh, material, stiffness, electrical equations,
electrodes and interface mapping. `C` denotes consistent and `G` GLL mass.

| Option | Body mass | Purpose |
|---|---|---|
| Full reference | `A_C ⊗ Z_C` | Numerical reference |
| Full GLL | `A_G ⊗ Z_G` | Original diagonal-body approximation |
| Directional thickness correction | `A_G ⊗ Z_C` | Restore exact thickness inertia cheaply |
| In-plane correction only | `A_C ⊗ Z_G` | Isolate thickness lumping |
| Half thickness blend | `A_G ⊗ (0.5 Z_C + 0.5 Z_G)` | Check whether partial depth correction suffices |
| 25% in-plane consistency | `(0.25 A_C + 0.75 A_G) ⊗ Z_C` | Increase in-plane accuracy |
| 50% in-plane consistency | `(0.5 A_C + 0.5 A_G) ⊗ Z_C` | Larger accuracy margin |

These are convex positive mass forms. No material parameter or phase was
adjusted to obtain agreement. Blended mass/quadrature is a published approach,
but its optimal coefficient depends on discretization and objectives:
[Ainsworth and Wajid's original abstract](https://lahore.comsats.edu.pk/Papers/Abstracts/163-8589012595522384558.pdf).
The 50/50 choice here is an investigated numerical approximation, not a
universal literature prescription or a measured material property.

### Improving quadrature while staying diagonal

Independent tests on core and mapped annular cells found Gauss-3, Gauss-4 and
Gauss-6 mass integrals agreeing with Gauss-8 to about `4.2e-15`. Gauss-3 already
integrates this Q2 bilinear/affine mass exactly. The existing reference is not
underintegrated. Using Gauss-3 could reduce mass setup cost, but the consistent
matrix is still non-diagonal and its inverse still needs work.

Exact row sums and the existing GLL diagonal agree to `4.8e-15` on the tested
elements. More accurate quadrature followed by ordinary row-sum lumping gives
the same diagonal and does not fix this error. Reweighting the same three
nodes cannot integrate all the required moments: exact constant and quadratic
moments fix the GLL weights, which then give `2/3` for the fourth moment instead
of `2/5`. Extra quadrature points require non-diagonal mass or additional DOFs.
Neither changing production mesh order nor changing stiffness quadrature was
done. Methods which balance modified stiffness and mass errors, such as
[Hasegawa et al.](https://arxiv.org/abs/1801.02829), need a separate analysis;
they were not applied to the unchanged electromechanical stiffness.

## Startup sensitivity and contact mesh

The same **80 × 40 × 1 mm regional support** was used for this algebraic check,
with the same NCE51 5 mm radius/0.5 mm thickness PZT. No plate propagation
occurred. The aluminum local refinement target was independently varied from
4 to 16, while holding the PZT at six/eight rings and 64 sides. This checks
whether a remedy merely passes on the coarser contact.

Relative curvature differences, percent:

| Body mass option | 6 rings, host target 4 | 8 rings, host 4 | 6 rings, host 16 | 8 rings, host 16 |
|---|---:|---:|---:|---:|
| Full GLL | 1.2360 | 1.4850 | 1.2436 | 1.4655 |
| Consistent thickness, GLL XY | 0.7203 | 0.9396 | 0.8859 | **1.0798** |
| Consistent XY, GLL thickness | 0.5591 | 0.6035 | 0.3779 | 0.4094 |
| Half thickness blend, GLL XY | 1.0739 | 1.3115 | 1.1355 | 1.3484 |
| 25% consistent XY + consistent thickness | 0.6214 | 0.8105 | 0.7617 | 0.9276 |
| 50% consistent XY + consistent thickness | **0.4885** | **0.6371** | **0.5962** | **0.7253** |

Thickness correction alone is a useful improvement but is not a robust
sub-1% remedy across these contacts. A half thickness blend underperforms the
fully consistent thickness option without a compelling kernel-cost saving.
The 50% in-plane option gives more margin than 25%.

## Frequency dependence: nominal meshes

For six and eight rings/64 sides/one Q2 thickness layer, isolated open-receiver
harmonic solves prescribed analytical S0/A0 bottom motion at 1 nm and 50, 100,
150, 200, 250 and 300 kHz. These match the earlier isolated receiver setup,
not the production propagating plate. No amplitude scaling or phase alignment
was applied. Matrices other than mechanical mass are identical across options.

Maximum complex voltage difference over the six frequencies and both modes:

| Option | 6 rings | 8 rings |
|---|---:|---:|
| Full GLL | 0.035757% | 0.031589% |
| Consistent thickness, GLL XY | 0.005075% | 0.002241% |
| Consistent XY, GLL thickness | 0.028231% | 0.028203% |
| Half thickness blend | 0.020404% | 0.016903% |
| 25% consistent XY + consistent thickness | 0.003806% | 0.001681% |
| 50% consistent XY + consistent thickness | **0.002537%** | **0.001120%** |

The largest full-GLL relative error is A0 at 150 kHz, rather than simply the
highest carrier. Relative errors are affected by electromechanical response
and cancellation as well as inertia. Independently summed Gauss-point charge
contributions reproduce net charge and `C*V` within `1e-9`. Maximum cancellation
changes were 0.005021 percentage points for GLL and 0.000524 for the 50/50 XY
option. Harmonic phase differences were near roundoff in these lossless
symmetric tests; that is not proof of transient phase accuracy near a pole.

[Every frequency, mode, voltage, phase and cancellation metric is recorded](evidence/gll-mass-remedies/harmonic.csv).
These six samples do not exclude larger errors very close to an undamped
resonance between them.

## Temporal behavior: complete small-component pulses

A separate **two-ring/16-sided Q2 PZT** (627 nodes, 1,254 free mechanical DOFs)
was driven by prescribed S0/A0 bottom motion with a five-cycle Hann-squared
window. All generalized modes were retained. The response was calculated
analytically from its mass/stiffness/electrical matrices, including free decay
after the prescribed motion ends. There is no temporal integration error in
that matrix response. An independent `solve_ivp` check on a small manufactured
system verified the analytic calculation.

The analytic outputs were sampled at at least 12 points per period of the
highest consistent-mass component mode, with at least 4,097 points per record.
Halving the output sampling density changed the reported whole-record errors
by less than 0.000003 percentage points. This is a check of metric sampling,
not an LTS convergence test.

Raw whole-record waveform relative L2 errors, percent:

| kHz | Full GLL S0 | Full GLL A0 | 50/50 XY + consistent thickness S0 | Same, A0 |
|---:|---:|---:|---:|---:|
| 50 | 0.002744 | 0.000818 | 0.000939 | 0.000201 |
| 100 | 0.010580 | 0.003614 | 0.003694 | 0.002699 |
| 150 | 0.022245 | 0.006839 | 0.008060 | 0.028961 |
| 200 | 0.035383 | 0.024586 | 0.013628 | 0.014841 |
| 250 | 0.046502 | 0.041326 | 0.019669 | 0.007547 |
| 300 | 0.050692 | 0.075906 | 0.024892 | 0.041316 |

The blend is not monotonically better at every individual frequency/mode;
A0 at 150 kHz illustrates that. It reduces the worst errors and improves the
startup margin in this study.

| Window/metric, worst over frequencies and modes | Full GLL | Consistent thickness/GLL XY | 25% consistent XY | 50% consistent XY |
|---|---:|---:|---:|---:|
| Whole-record relative L2 | 0.07591% | 0.08258% | 0.06195% | 0.04132% |
| First quarter-cycle relative L2 | **2.34695%** | **1.76544%** | **1.31249%** | **0.86385%** |
| First whole cycle relative L2 | 0.18884% | 0.18134% | see CSV | 0.08977% |
| Maximum absolute RMS voltage difference | 31.40 microvolts | 31.17 microvolts | 23.25 microvolts | 15.42 microvolts |

The early-window worst case is A0 at 300 kHz. The first-quarter signal is weak;
its relative discrepancy should be read alongside absolute errors and the
complete pulse result. A long carrier wavelength does not guarantee accurate
initial acceleration for every local finite-element deformation pattern.

![Small-component voltage and unscaled waveform differences](evidence/gll-mass-remedies/receiver-waveforms.png)

After the smooth source ends, the reference ringing is extremely small:
roughly `6e-17` to `5.5e-9` of the voltage record's squared norm. Relative
tail-only errors can therefore be very large: up to about 1,720% for GLL and
185% for the 50/50 option, although absolute differences are small. **The
50/50 option does not satisfy a universal 1% relative error on every tiny
tail or every internal mode.** It passes the tested startup-curvature,
whole-record and early-cycle gates with useful signal, not all conceivable
relative-error definitions. No noise floor was invented to hide those tails.

Free-tail modal mechanical energy was constant to `4.5e-16` relative for each
chosen mass. There was no artificial growth in this analytic component
solution. Different modal frequencies cause different undamped ringing;
energy conservation does not guarantee the same waveform. Charge sums at
common reference-peak times agreed with the independent electrode readout to
`2.5e-14`. Current LTS energy/stability was not retested or certified here.

[All temporal metrics and subwindows](evidence/gll-mass-remedies/temporal.csv)
include envelope errors, Pearson correlation, peak amplitude, carrier phase,
absolute RMS, weak-tail metrics, energy and charge reconstruction. Full sampled
waveforms remain in
`outputs/gll-mass-remedies/temporal-final/temporal-waveforms.npz` (about 4 MB).

## Computational performance and the better exact remedy

All new GPU tests were **pure mass actions**, not plate propagation. The local
RTX 3060 Ti used the existing compatible CUDA libraries, with at least 2 GiB
available host/GPU headroom required before setup. Materials, geometry,
consistent reference factors and all previous implementations were retained.

The first directional-mass implementation was disappointing. Profiling showed
each of three serial interface RHS kernels taking about 1.23–1.26 ms, while
the host triangular solve took about 0.50 ms. That source kernel recomputed
the weighted free-plane force sum inside every transpose-interpolation entry.
The overhead was architectural, separate from the GLL accuracy issue.

The new helper first computes the free-plane contraction once per contact
node, then uses a warp-cooperative `P^T` reduction. This is the same sum in a
different FP64 order. `WarpCondensedMass` applies that optimization to the
**original exact consistent-mass factors**. The old condensed implementation
is untouched and remains the fallback/reference.

Median GPU event times, three batches of 24 mass actions, eight actions per
graph to avoid host-submission gaps:

| Mass inverse | 6 rings | 8 rings |
|---|---:|---:|
| Previous exact condensed LU | 5.685 ms | 6.697 ms |
| **Exact condensed LU + parallel interface RHS** | **2.034 ms** | **2.388 ms** |
| Full GLL | 0.446 ms | 0.446 ms |
| GLL XY + consistent thickness | 0.565 ms | 0.576 ms |
| 25% consistent XY + consistent thickness | 1.254 ms | 1.346 ms |
| 50% consistent XY + consistent thickness | 1.848 ms | 1.628 ms |
| Consistent mass, polynomial XY inverse | 2.458 ms | 2.773 ms |

All timing samples and a second validation pass are saved. The latter measured
the 50/50 option at 2.210/2.323 ms, while exact parallel RHS was 2.025/2.413 ms.
Thus the hybrid's incremental advantage over the faster exact method is
**small and variable**, not a reliable large extra gain. These local numbers
must not be treated as H100/H200 performance estimates.

The exact parallel reduction is about **2.8× faster**, or **64% less mass-solve
time**, than the previous condensed helper. It preserves about **69–70% of the
mass-operation time reduction available from full GLL**, without changing the
mass formulation. Random GPU inverse differences against independent CPU
direct solves were below `6e-16`. Manufactured S0/A0 inertia fields at all six
frequencies also passed; their electrode-observed curvature roundoff was below
`4e-14` relative for the new exact helper. Successful CUDA Graph capture and
replay were verified.

The polynomial experiment retains `A_C`, `Z_C` and the exact host Schur solve,
using a fixed Chebyshev approximation for the scaled XY inverse. Bounds come
from positive element mass comparisons, retained by assembly; the uniform
inverse residual bound is below `1e-13`. The full consistent XY case required
degree 38, the 25% blend degree 10 and the 50% blend degree 15. Independent GPU
comparisons were around `1e-14` or better. It is a tightly converged numerical
solve of the consistent mass, not mass lumping, but was slower than the new
LU/parallel-RHS method on this hardware. It is retained as an experiment.

![Pure mass component runtimes](evidence/gll-mass-remedies/mass-runtime.png)

These are not measured full-simulation speedups. If old mass solves occupy
fraction `f` of runtime, a 2.8× mass acceleration would imply
`1 / ((1-f) + f/2.8)` overall speedup: about 1.47× at `f=0.5`, or 1.93× at
`f=0.75`. The actual production fraction, host refinement cost, diagnostics,
device memory use and remote GPU behavior remain unmeasured.

## Recommendation

**Use the exact parallel interface reduction as the preferred next optimization
to integrate and validate.** It recovers most of the tested mass acceleration
with no mass approximation. It is presently a separate component adapter;
the production runner and existing LTS implementation were not rewired.

GLL remains worth pursuing as an **optional, bandwidth-specific approximation**,
not a universal default. Full GLL can be very accurate for the complete smooth
50–300 kHz pulses tested here, but weak startup windows, constrained inertia,
resonances and tiny tails show why a blanket 1% claim is unjustified. Merely
adding consistent thickness is not enough for all contacts.

The most promising approximate remedy tested is **consistent thickness with a
50/50 consistent–GLL in-plane mass**. It meets the documented 1% startup and
signal-window gates and gives much smaller nominal harmonic errors. However,
its additional acceleration over the exact improvement is modest/variable;
that tradeoff currently favors the exact method. No mesh or formulation was
automatically selected for production or training data.

## Files, reproduction and verification

- `traxis/spectral_mass_remedies.py`: separate directional masses, original
  attachment proxies, positive spectral bounds and polynomial plans.
- `traxis/gpu_spectral_mass_remedies.py`: separate pure mass helpers, exact
  parallel interface reduction and diagonal/polynomial alternatives.
- `examples/gll_mass_startup_diagnosis.py`: independent initial curvature and
  charge/depth decomposition, optional `--host-cells 16`.
- `examples/gll_mass_analytical_checks.py`: moment identity, Gauss quadrature,
  row sums and illustrative rod modes.
- `examples/gll_mass_harmonic_remedies.py`: nominal six/eight-ring receivers.
- `examples/gll_mass_temporal_remedies.py`: all-mode analytic small receiver.
- `examples/gll_mass_gpu_remedies.py`: pure mass GPU equivalence, profiling and
  graph benchmarks; `--mode-checks` adds six-frequency S0/A0 inertia tests.
- `examples/report_gll_mass_remedies.py`: collects existing results, CSVs,
  plots and original-file hashes without running a solver.
- `tests/test_spectral_mass_remedies.py`: mass/bound checks and an independent
  ODE comparison for the analytic transient calculation.

Example small checks from this worktree:

```powershell
$py = "C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.venv\portable-runtime\python.exe"
& $py -m unittest tests.test_spectral_mass_remedies
& $py -m examples.gll_mass_startup_diagnosis --host-cells 16 --output outputs/gll-mass-remedies/new-check
& $py -m examples.gll_mass_gpu_remedies --only condensed_lu condensed_warp --mode-checks --local-cuda-root "C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS" --output outputs/gll-mass-remedies/new-gpu-check
```

Final CPU regression run: **21 passed, one existing native Elmer test skipped**
because `TRAXIS_ELMER_HOME` is unavailable. GPU component checks ran separately
and passed. [Evidence checksums and verification](evidence/gll-mass-remedies/verification.json)
record the unchanged 797-file manifest. [Startup](evidence/gll-mass-remedies/startup.csv),
[harmonic](evidence/gll-mass-remedies/harmonic.csv),
[temporal](evidence/gll-mass-remedies/temporal.csv), and
[timing](evidence/gll-mass-remedies/timings.csv) tables retain individual results,
including borderline or unsuccessful approximations. Full-system long-time
phase, complete plate voltages, production LTS stability, production memory and
full-simulation speed remain outside the validation scope.
