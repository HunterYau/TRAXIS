"""Collect saved evidence and plots only; no model assembly or simulation."""
import os
import csv,json,hashlib,subprocess
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/defect-unified-transient'
DEST=ROOT/'docs/evidence/defect-unified-transient'


def read(path):return json.loads(path.read_bytes())


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    fine=read(OUT/'fine-compare-v3/summary.json');assert fine['complete'] and len(fine['rows'])==108
    cumulative=read(OUT/'cumulative/summary.json');final=read(OUT/'cumulative-final/summary.json')
    gpu={g:read(OUT/f'gpu-fine-{g}/gpu.json') for g in ('intact','recessed')}
    fused={g:read(OUT/f'fused-selected-reference-{g}/gpu.json') for g in gpu}
    small_fused={g:read(OUT/f'fused-selected-small-{g}/gpu.json') for g in gpu}
    setup={g:read(OUT/f'setup-final-{g}/summary.json') for g in gpu}
    blocks={g:read(OUT/f'cumulative/{g}-shared-block.json') for g in gpu}
    multi=read(OUT/'multi-pzt/summary.json');energy=read(OUT/'energy-fallback/summary.json')
    broadband=read(OUT/'broadband-final/summary.json');preservation=read(OUT/'preservation/preservation.json')
    validation=read(OUT/'validation.json')
    assert validation['tests_run']==74 and not validation['failures'] and not validation['errors']
    assert not preservation['byte_sha256_mismatches'] and all(r['matches'] for r in preservation['archive_hashes'])
    registry=read(ROOT/'configs/research/component-optimization-reference.json');carrier=[]
    for geom in gpu:
        with np.load(OUT/f'fine-transient-v3/{geom}-reference-512.npz',allow_pickle=False) as z:
            for r in registry['reference_responses']:
                actual=2*z[f"{r['frequency_hz']}_{r['mode']}_sine"][-3];v=r[geom+'_voltage_v'];expected=complex(v['real'],v['imag'])
                carrier.append(dict(geometry=geom,frequency_hz=r['frequency_hz'],mode=r['mode'],error_percent=100*abs(actual-expected)/abs(expected)))
    assert max(r['error_percent'] for r in carrier)<1e-5
    methods=read(ROOT/'configs/research/defect-optimization-audit.json')['methods']
    updates={
        'bulk-hp7':('experimental','Fine 350-us component bound below 1%; preferred 0.1% not certified; disabled by default'),
        'sparse-full-static-mass-lift-cms':('experimental','Fine 350-us component bound below 1%; preferred 0.1% not certified; disabled by default'),
        'causal-transient-dynamic-condensation':('partially implemented','History-preserving state realization integrated for supplied component bases; full unreduced/multi-body modal assembly not qualified'),
        'gpu-spatial-temporal-blocking':('unsuccessful','Whole-component single-block implementation is slower; full-plate spatial time tiles remain unimplemented')}
    for r in methods:
        r['previous_status']=r['status']
        if r['id'] in updates:r['status'],r['current_scope']=updates[r['id']]
    raw=[p for p in OUT.rglob('*.json') if 'norm-cache' not in p.parts and 'cupy-cache' not in p.parts and p.name!='before-sha256.json']
    evidence=dict(fine=fine,cumulative=cumulative,final_setup_inclusive_run=final,gpu_operators=gpu,
        selected_region_fused=fused,selected_region_small_traces=small_fused,current_setup=setup,whole_state_blocking=blocks,
        multi_pzt=multi,energy_and_fallback=energy,broadband=broadband,validation=validation,independent_carrier_check=carrier,
        previous_method_audit=methods,reference_registry=registry,
        source_output_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in raw},
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    (DEST/'measurements.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    (DEST/'preservation.json').write_text(json.dumps(preservation,indent=2)+'\n',encoding='utf-8')
    (DEST/'validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf-8')
    with (DEST/'fine-voltage-errors.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['variant','frequency_hz','mode','observable','finite_series_error_percent','full_mesh_lower_percent','full_mesh_upper_percent','preferred_pass','overall_pass']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(fine['rows'])
    # Raw voltage plots: no fitted gain, time shift, phase or polarity change.
    os.environ['MPLCONFIGDIR']=str(OUT/'plot-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(OUT/'cumulative/intact-traces.npz') as a,np.load(OUT/'cumulative/recessed-traces.npz') as b:
        fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
        for ax,f in zip(axes.flat,range(50000,300001,50000)):
            t=np.arange(len(a[f'{f}_reference']))*float(a['dt_s'])*1e6
            ax.plot(t,b[f'{f}_reference']-a[f'{f}_reference'],label='Exact reference',lw=1)
            ax.plot(t,b[f'{f}_combined']-a[f'{f}_combined'],'--',label='Combined',lw=1)
            ax.set(title=f'{f//1000} kHz',xlabel='Time (µs)',ylabel='Defect voltage (V)');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        axes.flat[0].legend(fontsize=8);fig.suptitle('6-mm component pressure benchmark: raw defect-induced voltage')
        fig.savefig(DEST/'component-voltage.png',dpi=160);plt.close(fig)
    table=[]
    for variant in ('hp7','cms','combined'):
        rows=[r for r in fine['rows'] if r['variant']==variant and r['observable']=='defect']
        table.append(f"| {variant} | {max(r['finite_series_error_percent'] for r in rows):.6f}% | {max(r['full_mesh_upper_percent'] for r in rows):.6f}% | {sum(r['preferred_pass'] for r in rows)}/12 |")
    frequency=[]
    for f in range(50000,300001,50000):
        rows=[next(r for r in fine['rows'] if r['variant']=='combined' and r['observable']=='defect' and r['frequency_hz']==f and r['mode']==m) for m in ('S0','A0')]
        frequency.append(f"| {f//1000} | "+' | '.join(f"{r[key]:.6f}%" for key in ('finite_series_error_percent','full_mesh_upper_percent') for r in rows)+' |')
    operators=[]
    for name in ('exact','hp7','cms','combined','dynamic-combined'):
        values=[next(r for r in gpu[g]['records'] if r['name']==name)['timing']['graph_median_ms'] for g in gpu]
        operators.append(f"| {name} | {values[0]:.3f} ms | {values[1]:.3f} ms |")
    stages=[]
    for ratio in (2,4,8):
        values=[next(q for q in fused[g]['records'][0]['fused_snapshots'] if q['ratio']==ratio)['speedup'] for g in gpu]
        stages.append(f"| {ratio} | {values[0]:.3f}× | {values[1]:.3f}× |")
    total_cost=[]
    for r in final['rows']:
        a=r['reference_preprocessing_s']+r['reference']['total_call_s'];b=r['combined_preprocessing_s']+r['combined']['total_call_s']
        total_cost.append(f"| {r['geometry']} | {r['reference']['execution_s']:.3f} → {r['combined']['execution_s']:.3f} s | {a:.3f} → {b:.3f} s | {a/b:.3f}× |")
    init=[]
    for g in gpu:
        r=next(r for r in setup[g]['rows'] if r['name']=='dynamic-combined')
        old=next(r for r in gpu[g]['records'] if r['name']=='dynamic-combined')
        init.append(f"| {g} | {old['cpu_setup_s']:.3f} → {r['cpu_setup_s']:.3f} s | {r['estimated_cold_cpu_setup_s']:.3f} s | {r['device_increment_bytes']/2**20:.1f} MiB |")
    max_total=max(r['metrics']['raw_voltage_difference_percent'] for r in cumulative['rows'])
    max_defect=max(r['metrics']['raw_voltage_difference_percent'] for r in cumulative['defect_voltage'])
    text=f'''# Unified defect solver: transient condensation, temporal blocking and fine qualification

Work starts at `a1f5160` on `research/defect-unified-transient`. All calculations are local component experiments on the RTX 3060 Ti (8 GB), approximately 16 GB host RAM. **No full-plate, shortened full-plate, or RunPod operation occurred.** Existing production settings, solvers and frozen references are unchanged.

## Outcome and readiness

The new `UnifiedDefectSolver` frontend joins exact and reduced single-component operators, GPU execution, the retained time options and broadband reconstruction. `UnifiedDefectivePlate` adds complete multi-transducer electromechanical assembly under that frontend. Both driven and receiver PZT bodies contribute mass, stiffness and electrical feedback. This is a real coupled operator rather than a collection of independent voltage probes.

The exact configuration is the safe default. PZT reduction, HP7 and their combined configuration now meet the **component 1% voltage gate** on the original fine spatial discretization for the complete 350-us recording, using numerical modal-tail upper estimates. They are **not certified below the preferred 0.1% gate in every case** and remain optional. These bounds are conditional on checked FP64 eigenpairs, numerical inertia and static solves; they are not interval-arithmetic or real-experiment error certificates.

**The integrated solver is not yet ready to replace the production full-plate convergence workflow.** The frontend and bounded multi-PZT core are implemented and tested; scalable complete-plate assembly, complete-layout contact qualification, and a valid full-system aluminum LTS partition/stability certificate remain. The old production launcher was not redirected to an unqualified path. H100/H200 memory fit or runtime is not established by these component results.

## Transient-compatible dynamic condensation

After exact mass lifting and whitening, a supplied PZT component has contact inertia W and identity internal mass. Orthogonal diagonalization gives internal squared frequencies Λ and coupling C. Its equations are:

```
eta'' + Λ eta = -C.T ub + internal_load
contact_force = W ub'' + Kbb ub + C eta
V = (gb.T ub + gm.T eta) / capacitance
S(ω) = Kbb - ω² W - C (Λ - ω² I)^-1 C.T
```

The implementation retains every internal state of the **supplied basis** and its entire history. It uses the unchanged LF2 recurrence for those states. Initial motion, resonance, force transfer and voltage all remain represented; this does not recover physical modes already omitted by the selected spatial reduction. The full unreduced sparse electromechanical path remains the reference. The original frequency-domain dynamic port remains available, and the new diagnostic Schur includes contact inertia explicitly.

This finite-state realization provides a causal alternative to evaluating a frequency-dependent transfer matrix as a constant stiffness. [Lubich's operational-calculus formulation](https://people.math.ethz.ch/~hiptmair/Seminars/CONVQUAD/Articles/LUB88.pdf) explains the connection between transfer functions and time history. This code realizes a finite mechanical state system; it does not implement a convolution-quadrature approximation. The component reduction ancestry is documented in [the prior audit](defect-component-reduction.md).

## Genuine GPU temporal blocking

The successful method blocks the **auxiliary fine substeps of the internal modal region** in GPU registers. It does not freeze the interface. For p fine substeps, each thread advances its independent modal oscillator and accumulates the exact weighted history:

```
S = p*eta_n + sum((p-j)*q_j, j=1..p-1)
u_host,next = 2*u_host - u_host,old
              - M_host^-1 [H² K_host,contact*u_host + (H/p)² trace.T*C*S]
```

Every host reaction appears in this expression. Accumulation permits one consistent host mass solve instead of repeatedly solving for each auxiliary substep. CPU tests cover ratios 1, 2, 3, 4, 8 and 16; GPU increment comparisons use an actual mass norm so a large unchanged state cannot hide a small update error. The largest recorded fine-component increment discrepancy is around 2e-15 relative.

The reference is the original [Grote–Mitkova LF2 recurrence](https://arxiv.org/abs/1205.0654). The fusion is an independently derived algebraic rearrangement of that recurrence, not a newly published integration method. A ratio of four means four fine substeps, **not fourth-order integration**.

The final comparison uses an optimized local AP action that skips the known zero host stiffness product. Initial generic full-action-on-zero-host timing results are preserved but superseded for the fusion claim.

| Fine substeps per coarse step | Intact fine component | Recessed fine component |
|---:|---:|---:|
{chr(10).join(stages)}

These are fixed-input, complete LF2-step benchmarks. Small coupled trajectories using the combined reduced configuration and ratio 4 were about {small_fused['intact']['records'][0]['transient']['speedup']:.2f}× / {small_fused['recessed']['records'][0]['transient']['speedup']:.2f}× faster than the same configuration's optimized unfused recurrence, with roundoff-level voltage differences. They are not full-plate speedups and are not multiplied with spatial-reduction gains.

The fine projector must commute with consistent mass. The closed internal modal region satisfies that property. An arbitrary diagonal mask through the consistent aluminum mass does not. The runtime rejects such a mask and rejects unsupported source placement for ratios above one. Global LF2 (ratio 1) supports general mechanical forcing. A mass-orthogonal aluminum-region construction or a separately qualified reference step remains necessary for the complete plate.

The other implementation keeps a whole small connected model's state in one GPU block across 16 time levels. It is mathematically equivalent but only {blocks['intact']['execution_speedup']:.3f}× / {blocks['recessed']['execution_speedup']:.3f}× as fast as sparse graph execution, so it is disabled. Its explicit dense operator is limited to 1,536 DOFs / 18 MiB. Registers/shared memory reduce state traffic, but the dense work and single-SM occupancy dominate. This interpretation is consistent with [NVIDIA's block execution model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html). No nonlocal mass/electrical tail was cut off.

## Frozen fine-mesh transient qualification

The old coarse-XY proxy is no longer the primary evidence. These checks use the actual frozen host/PZT spatial mesh, original consistent mass, Gauss-6 integration, original material tensors and contact maps. Exact diagonal observable symmetry is used only after its eligibility checks; it preserves the connected electrode voltage, not every nonsymmetric field.

For each of eight intact/recessed/reference/candidate configurations, 512 eigenpairs were computed and the first 511 retained explicitly. Numerical sparse LDL inertia verifies the omitted spectrum begins above approximately 6.2–6.35 MHz. All omitted modes remain represented in the error estimates: eight exact inverse moments represent their forced response and an analytical rational Hann-response bound controls the natural tail. The on/off windows are combined by their disjoint squared norms. The carrier agrees with the independently archived fine FEM voltage to **{max(r['error_percent'] for r in carrier):.3g}%**, without rerunning that baseline harmonic simulation.

The record includes every five-cycle burst and ringdown through 350 µs, at all six frequencies for S0 and A0. No waveform gain, phase, time shift or polarity adjustment is fitted. The 108 individual total/defect comparisons are in [the CSV](evidence/defect-unified-transient/fine-voltage-errors.csv).

| Reduction | Worst resolved defect-waveform difference | Upper estimate including omitted modes | Cases certified <0.1% |
|---|---:|---:|---:|
{chr(10).join(table)}

The 1% gate is met in every tested case. The upper estimates are deliberately wider than the resolved errors. In particular, the combined resolved difference at 200 kHz S0 is 0.1565%, compared with the earlier coarse-XY proxy's approximately 0.074% worst bound. The proxy was not a full fine-grid certificate. These results replace that inference rather than hiding the difference.

| kHz | Combined resolved S0 | Combined resolved A0 | Combined upper S0 | Combined upper A0 |
|---:|---:|---:|---:|---:|
{chr(10).join(frequency)}

These are errors relative to the frozen numerical component, not a guarantee of 1% agreement with reality or arbitrary plate layouts. Fine-grid voltage-drive/charge transients for the complete physical transducer layout still need qualification. The prior small-component driven-charge uncertainty was already resolved; the new mixed electrode and sparse-fallback tests preserve its equations.

## Direct cumulative benchmark, initialization and memory

The direct comparison uses the same 6-mm component, Gaussian nodal mechanical load beneath the PZT, five-cycle Hann input, FP64 and original global LF2 step. Baseline and candidate use H=0.1 ns, 32,768 steps (3.2768 µs). The small host has extra bulk planes so HP7 is an actual reduction. This is a computational component benchmark; it is distinct from the 350-us fine-mesh qualification above. Production time steps are unchanged.

Across the six inputs, direct execution is 1.55–1.82× faster. Maximum total voltage error is **{max_total:.6f}%**, and maximum defect-induced voltage error is **{max_defect:.6f}%**. Raw voltage, envelope, normalized wiggle and Pearson metrics are all saved. Normalization is used only for the separately named wiggle metric; the traces and raw-voltage acceptance scores are unscaled.

![Raw component defect voltages](evidence/defect-unified-transient/component-voltage.png)

The final 300-kHz repeat includes the factored-projection and stability-cache fixes. Costs below include assembly, shared first-use cost, operator setup, certification, capture, execution and result copy for that run. They use the actual reusable body cache; a separate cold-basis estimate follows.

| Geometry | Execution reference → combined | Setup-inclusive reference → combined | Setup-inclusive speedup |
|---|---:|---:|---:|
{chr(10).join(total_cost)}

An exploratory 12.8-ns window had about 19% relative voltage difference, while its voltage is tiny compared with the longer recording. That result is preserved in `cumulative-preflight`; it must not be called a universal pointwise/startup pass. The longer component record and the complete fine-grid record are reported separately rather than selecting a window to improve a score.

The current exact configuration already includes Cartesian batching, leaf inverses, implicit sparse electrical coupling and native CUDA graphs. Complete GPU M^-1 K actions on the unchanged fine components are:

| Configuration | Intact | Recessed |
|---|---:|---:|
{chr(10).join(operators)}

Dynamic rotation alone is not consistently faster than the already reduced full action, especially recessed. Its useful benefit is the fused modal-substep path. Local mass is diagonal from an exact coordinate congruence, **not GLL nodal mass lumping**.

The first integration version unnecessarily materialized the large rotated physical projection and recomputed R.T M R on dense modal columns. The final implementation applies that projection as a factored exact operator and assembles the already-proven block mass directly. Independent physical mass/stiffness congruence checks remain near 1e-14 / 1e-15 relative.

| Geometry | Cached CPU setup before → final | Estimated cold CPU setup | Final owned device increment |
|---|---:|---:|---:|
{chr(10).join(init)}

Cold CPU estimates replace the measured cache-load stage with the earlier measured 11.21-s body-basis construction; they are staged projections, not new cold-run stopwatch measurements. A basis is reusable only for matching material/geometry/constraints/electrodes. Cache fingerprints and checksums are verified; a mismatch now requires a new cache path instead of overwriting a prior archive. Earlier pool-wide memory readings included retained benchmark references; the final memory audit releases them and reports per-owner increments.

Hardware was CuPy 14.2.0, CUDA runtime 12.9, CUDA driver API 13.3, and the same CUDA-12 cuSPARSE 12.5.10 library used by CuPy/native calls. The existing libraries were used without installing dependencies. Native graph and ordinary CuPy execution both remain functional. These memory numbers do not establish a full-plate fit on an 80-GB H100 or the local 8-GB GPU.

## Integrated optimization audit

| Previous successful method | Current use / compatibility |
|---|---|
| Exact geometry-specific aluminum assembly | Active planar/thickness contractions with the frozen curved Q2/Gauss forms. |
| Old aligned Q5/GLL plate kernels | Preserved; their geometry/mass assumptions do not match this curved consistent-mass reference, so they are not silently substituted. |
| Sparse PZT mechanics and implicit interior electrical solve | Active in the exact multi-PZT core; bounded local state blocks replace them only in explicitly selected reduced components. |
| Exact thickness preintegration | Active tensor line forms, retaining the frozen Gauss-6 rule. Minimum-rule historical variants remain references. |
| Exact region/leaf mass inverse | Active, including PZT contact inertia and all cross terms by congruence. |
| Cartesian mass batching | Active for differing free Cartesian supports. |
| Electrical grouping | Active identical-body RHS batching across physical PZTs; all internal potentials retained. |
| Full sparse dielectric fallback | Restored for ineligible separated permittivity; tested with real off-axis dielectric terms. |
| Memory reuse, CSR arithmetic, native SpSM | Active; handles, descriptors, analysis and workspaces persist outside capture. |
| CUDA graphs / ordinary GPU fallback | Both functional. The fallback uses its supported ordinary/default-stream execution instead of being forced through native graph binding. |
| Selected-region local action | Active optimized AP path skips the known zero host product before comparing fusion. |
| Broadband reconstruction | Original exact polyphase function is exercised by the unified scheduler at ratios 1/2/4. A fixed operator, load and electrode mask are required; frequency-dependent Lamb boundary profiles are distinct loads. |
| LF2 / time options | Original LF2 is active. Fourth-order/Chebyshev implementations are retained and selectable for eligible bounded tests, disabled for the unqualified plate. |
| Full multi-PZT coupling | Active actuator and receiver bodies, physical electrode drives and receiver voltages. Old one-way probes are not the new core's measurement model. |
| Frozen contact improvements | `from_component` uses the original maps verbatim. Automatic non-nested contact is blocked by default; the independent two-PZT algebra test explicitly opts into its retained reference interface. |
| Optional GLL/hybrid, Fourier, reduction alternatives | Preserved in their prior implementations. Unqualified approximations remain disabled. |

All 49 previously cataloged methods remain accounted for in [machine-readable evidence](evidence/defect-unified-transient/measurements.json), including their prior and current status. The original [full method audit](defect-optimization-audit.md) remains unchanged. The new exact/frontend fixes do not overwrite any reference implementation.

## Independent checks and remaining limits

- Two physical PZTs on intact/recessed 6-mm coupons agree with the independent full 3D FEM implementation: worst receiver-voltage error {max(r['voltage_error_percent'] for q in multi['records'] for r in q['rows']):.3g}%, defect-voltage error {max(r['error_percent'] for r in multi['defect_voltage']):.3g}%, and charge reciprocity residual {max(r['electrode_charge_reciprocity_relative'] for q in multi['records'] for r in q['rows']):.3g}. This verifies assembly algebra, not spatial accuracy of the explicitly unqualified non-nested contact used by that test.
- Source-free LF2 discrete energy drift over 4,096 steps is below {max(r['relative_discrete_energy_drift'] for r in energy['energy']):.3g} relative. This is the conserved discrete energy, not a claim that a finite-step physical-energy estimate is constant to roundoff.
- Ordinary GPU voltage traces agree with native graph traces; off-axis full-interior dielectric solves agree within 5e-16 relative. The native/fallback paths preserve FP64.
- 74 selected unit/component tests pass, alongside GPU graph, broadband, energy and fallback checks. The preservation receipt verifies all {preservation['prior_tracked_files']} pre-existing tracked files and all {len(preservation['archive_hashes'])} frozen archives by SHA-256; no mismatch occurred.
- The centered 0.8-mm-radius NCE51 reference does not qualify the user's different STEMINC geometry, arbitrary asymmetric defects, different contact constraints, finite instrument loading, loss models, or full-plate time steps. Such inputs require the retained appropriate reference or fresh qualification.

The full-plate blockers are concrete: the reused exact extrusion builder is still resource-bounded; the actual complete mesh and contact layout are not qualified under this new frontend; diagonal aluminum masks cannot cut a consistent mass block; and no actual full-system timestep/resource certificate has been generated. Merely deleting guards or applying an old diagonal-host LTS partition would not resolve these issues. The complete configuration checklist is [defect-unified-transient.json](../configs/research/defect-unified-transient.json).

The recommendation is **exact multi-PZT sparse/consistent-mass/native-graph execution as the default**, with optional component-qualified CMS + HP7 + causal states + eligible modal fusion for research. A complete-plate convergence study should follow only after those assembly/interface/LTS prerequisites are resolved. No full-system acceleration factor follows by multiplying the operator and substep tables; initialization, host work, source treatment and overlapping optimizations must be measured together on the future qualified configuration.

## Reproduction and saved outputs

Report regeneration only (no model work): `python -m examples.defect_unified_report`.

Component-only drivers are `defect_unified_fine_transient`, `defect_unified_transient_compare`, `defect_unified_gpu_audit`, `defect_unified_cumulative_audit`, `defect_unified_multi_pzt_audit`, `defect_unified_energy_fallback_audit`, `defect_unified_broadband_audit` and `defect_unified_setup_audit`. All enforce bounded component paths; none provisions RunPod or invokes a production plate runner. Their exact numerical records, waveform NPZ files and checkpoints remain under `outputs/defect-unified-transient/`. Existing output versions were preserved. JSON/CSV evidence and its raw-source hashes are committed with this report.
'''
    (ROOT/'docs/defect-unified-transient.md').write_text(text,encoding='utf-8')
    print('Report and evidence saved; 108 fine comparisons; prior files preserved')


if __name__=='__main__':main()
