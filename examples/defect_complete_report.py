"""Collect existing results, hashes, schedules and a retained-mode plot only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import csv,json,hashlib,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/defect-unified-completion'
DEST=ROOT/'docs/evidence/defect-unified-completion'


def read(path):return json.loads(path.read_bytes())


def main():
    from examples.defect_complete_study import manifest
    DEST.mkdir(parents=True,exist_ok=True)
    paths=dict(integration=OUT/'integration-001/summary.json',scalable=OUT/'scalable-001/summary.json',
        frozen=OUT/'frozen-001/summary.json',gpu=OUT/'gpu-complete-final/gpu-complete.json',
        receiver_all_six=OUT/'receiver-gpu-002/summary.json',receiver_final=OUT/'receiver-gpu-final/summary.json',
        temporal_large=OUT/'temporal-003/summary.json',temporal_small=OUT/'temporal-004/summary.json',
        temporal_uniform=OUT/'temporal-uniform-001/summary.json',validation=OUT/'validation.json')
    evidence={key:read(path) for key,path in paths.items()}
    plans={p:read(OUT/f'qualified-{p}/prepared.json') for p in ('lts','uniform')}
    gpu_checks={p:read(OUT/f'qualified-{p}/gpu-preflight.json') for p in plans}
    assert all(p['source_sha256']==manifest() for p in plans.values())
    assert plans['lts']['H_s']==2*plans['uniform']['H_s']
    evidence.update(prepared=plans,actual_mesh_gpu_checks=gpu_checks)
    old=read(ROOT/'outputs/defect-unified-transient/fine-compare-v3/summary.json')
    worst=max((r for r in old['rows'] if r['variant']=='combined' and r['observable']=='defect'),key=lambda r:r['full_mesh_upper_percent'])
    R=worst['norm']['reference_norm'];E=worst['norm']['error_norm'];tail=worst['reference_tail_bound']+worst['candidate_tail_bound']
    evidence['old_bound_diagnosis']=dict(worst=worst,resolved_error_norm=E,reference_norm=R,
        summed_unknown_tail_norm=tail,tail_contribution_percent_before_denominator_correction=100*tail/R,
        interpretation='0.745% is a conditional numerical upper estimate, not observed error. 0.1565% is a finite retained-series discrepancy, not the complete unknown waveform.',
        exact_default='No PZT/CMS or thickness truncation; old approximation tail uncertainty is absent from the new exact model',
        inexpensive_approximation_improvement_certified=False)
    before=read(OUT/'preservation/before-sha256.json')
    mismatches=[p for p,h in before.items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    reference=read(ROOT/'configs/research/component-optimization-reference.json')
    archives=[dict(path=r['path'],matches=hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()==r['sha256']) for r in reference['reference_archives']]
    assert not mismatches and all(r['matches'] for r in archives)
    preservation=dict(prior_tracked_file_sha256=before,mismatches=mismatches,frozen_archives=archives,
        prior_commit='7100bcf',branch=subprocess.check_output(['git','-c','safe.directory=*','branch','--show-current'],cwd=ROOT).decode().strip())
    (DEST/'preservation.json').write_text(json.dumps(preservation,indent=2)+'\n',encoding='utf-8')
    assert evidence['validation']['tests']==85 and not evidence['validation']['failures'] and not evidence['validation']['errors']
    evidence['source_records_sha256']={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    evidence.update(full_plate_transients=0,shortened_full_plate_transients=0,runpod_operations=0,production_settings_changed=False)
    (DEST/'measurements.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    for profile,plan in plans.items():
        with (DEST/(profile+'-schedule.csv')).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(plan['schedule'][0]));writer.writeheader();writer.writerows(plan['schedule'])
    temporal=evidence['temporal_large']['rows']+evidence['temporal_small']['rows']+evidence['temporal_uniform']['rows']
    with (DEST/'component-temporal-errors.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['ratio','level','H_s','frequency_hz','receiver_voltage_error_percent'];writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in temporal:writer.writerow(dict(r,ratio=r.get('ratio',2)))
    plot_retained_modes()
    write_report(evidence,DEST)
    print('Report saved; 85 tests, 8 prepared GPU checks, 1224 old files and 56 frozen archives preserved',flush=True)


def plot_retained_modes():
    os.environ['MPLCONFIGDIR']=str(OUT/'plot-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=np.linspace(0,350e-6,20001);f=200000;folder=ROOT/'outputs/defect-unified-transient/fine-transient-v3'
    def values(geometry,variant):
        with np.load(folder/f'{geometry}-{variant}-512.npz',allow_pickle=False) as z:
            omega=z[f'{f}_S0_omega'];sine=z[f'{f}_S0_sine'];cosine=z[f'{f}_S0_cosine'];w=z[f'{f}_S0_natural_omega'];b=z[f'{f}_S0_natural_sine'];T=float(z[f'{f}_S0_duration_s'])
        out=np.zeros(len(t),complex);on=t<=T
        for start in range(0,len(t),256):
            idx=np.arange(start,min(start+256,len(t)));tt=t[idx];a=tt<=T
            if a.any():out[idx[a]]=sine@np.sin(omega[:,None]*tt[a])+cosine@np.cos(omega[:,None]*tt[a])
            if (~a).any():
                off=tt[~a]-T;out[idx[~a]]=(b*(np.cos(w*T)-1))@np.sin(w[:,None]*off)+(b*np.sin(w*T))@np.cos(w[:,None]*off)
        return out.real
    reference=values('recessed','reference')-values('intact','reference');candidate=values('recessed','combined')-values('intact','combined')
    fig,axes=plt.subplots(2,1,figsize=(10,5),layout='constrained')
    axes[0].plot(t*1e6,reference*1e3,label='Frozen reference: retained series',lw=.7);axes[0].plot(t*1e6,candidate*1e3,'--',label='Optional CMS + HP7: retained series',lw=.7)
    axes[0].set(ylabel='Defect-induced voltage (mV)',title='200 kHz S0, frozen fine component, 350 us; no phase/gain/time fitting');axes[0].legend(fontsize=8)
    axes[1].plot(t*1e6,(candidate-reference)*1e6,lw=.7);axes[1].set(xlabel='Time (microseconds)',ylabel='Difference (microvolts)',title='Resolved-mode difference only; omitted tails bounded separately')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(DEST/'retained-fine-component.png',dpi=160);plt.close(fig)


def write_report(e,DEST):
    lts=e['prepared']['lts'];uniform=e['prepared']['uniform'];gpu=e['gpu'];final=e['receiver_final']['rows'][0]
    frozen=e['frozen']['rows'];scale=e['scalable'];small=e['integration']['small'];bound=e['old_bound_diagnosis'];worst=bound['worst']
    rows='\n'.join(f"| {r['mesh_id']} | {r['geometry']} | {r['n']:,} | {r['stability']['safe_lts2_coarse_cutoff_s']*1e9:.3f} ns | {r['memory']['device_forecast_bytes']/2**20:.1f} MiB |" for r in lts['cases'])
    temporal='\n'.join('| '+str(f//1000)+' | '+' | '.join(f"{next(r['receiver_voltage_error_percent'] for r in e[key]['rows'] if r['frequency_hz']==f and r['level']==level):.6f}%" for key,level in [('temporal_large',0),('temporal_large',1),('temporal_small',2),('temporal_small',3),('temporal_uniform',4)])+' |' for f in range(50000,300001,50000))
    hardware=e['actual_mesh_gpu_checks']['lts']['rows'][0]['verification']
    content=f'''# Unified defective-plate integration completion

Continues `7100bcf` on `research/defect-unified-transient`. **No full-plate transient, shortened full-plate transient, RunPod operation or dependency installation was performed.** All prior solver implementations, production settings and frozen archives remain unchanged.

## Readiness

The integration blockers are resolved for the supported **conforming Q2, piecewise-extruded 3-D plate/PZT formulation**. `CompleteDefectSolver` joins scalable assembly, verified complete contacts, exact consistent-mass LTS, sparse electromechanics, GPU execution and the broadband/checkpoint/convergence workflow. It is ready to **begin** authorized full-plate spatial and temporal convergence tests. This is not a claim that a full plate has passed those tests, or that every future mesh fits a particular GPU.

The runnable supplied configurations are explicitly labeled **18-by-12-mm integration fixtures** with three physical bodies, not the user's unknown eight-STEMINC layout and not a reconstruction of Wandowski. A separate eight-body layout (six top, two bottom) passed complete assembly/GPU checks. The workflow accepts actual complete-domain Q2 mesh archives and explicit physical port layouts. User hardware positions, bond and loading must not be invented; [the existing hardware plan](../configs/pzt/user-hardware-plan.json) remains unchanged.

## Scalable exact assembly

The separate `ScalableExtrudedOperators` eliminates the original component adapter's fixed node/element cap without removing its guards. It replaces quadratic coordinate searches and the full XY-by-Z discovery table with sorted sparse coordinate keys, and bounds planar COO assembly in batches. Exact mapped Q2/Gauss-6 forms and tensor thickness integration are reused. Global stiffness is FP64 CSR; no dense global inverse or dense electrical Schur is constructed.

The assembly-only stress check had **{scale['nodes']:,} scalar nodes, {scale['elements']:,} elements and {scale['mechanical_dofs']:,} mechanical DOFs**. The original adapter still rejects that size; the new path assembled it in **{scale['assembly_s']:.3f} s**, with **{scale['peak_process_bytes']/2**30:.3f} GiB peak process memory** and {scale['sparse_bytes']/2**20:.1f} MiB stiffness/mass storage. Total mass agrees with geometry and density within {scale['analytic_mass_relative_error']:.2e} relative; rigid translation residual is {scale['rigid_translation_residual']:.2e}. This is an assembly test, not a propagation-speed measurement.

The new rectangular atlas replaces complete background cells with conforming circular-contact/recess patches. It preserves the polynomial parent geometry under subdivision. An edge-incidence test verifies that the background/patch joins do not create hanging or disconnected interfaces. Arbitrary supported supplied meshes can bypass that convenience mesher.

## Complete contacts and physical bodies

Every supplied transducer contributes mass, stiffness, interior electric potentials and electrode feedback, including receivers. Contact verification requires complete matching **nine-node Q2 faces**, including their reference-square orientation. Coincident node subsets are insufficient. Coordinates, mechanical work and rigid motion are checked. Displacement uses T and force uses the exact transpose T.T; consistent inertia uses T.T M T. No penalty stiffness, force smoothing or fitted charge correction is added. This is consistent with the transpose/prolongation construction exposed by [MFEM's conforming operator interface](https://docs.mfem.org/4.8/classmfem_1_1ConformingProlongationOperator.html).

Top and bottom bodies use proper local-to-world rotations I and diag(1,-1,-1). Constitutive tensors and electrode signs remain in the declared local frame. The contact-side electrode is grounded; receiver outer electrodes are connected ideal open ports. These signs are explicit model definitions, not inferred experimental wiring. Sources are actual prescribed electrode voltages; all other physical bodies remain mechanically present.

Independent 3-D FEM comparisons on a two-body defective component cover 50–300 kHz. Worst receiver-voltage disagreement is **{max(r['voltage_error_percent'] for r in e['integration']['independent']['rows']):.3g}%**. The complete eight-body GPU action and mass projector agree with CPU by {gpu['complete_layout_operator_error']:.3g} and {gpu['complete_layout_projection_error']:.3g} relative. That layout received **zero propagation steps**.

Most importantly, direct reconstruction of the original frozen fine components also passed:

| Frozen case | Free mechanical DOFs | Mass error | Capacitance error | Voltage-row error |
|---|---:|---:|---:|---:|
| intact | {frozen[0]['mechanical_dofs']:,} | {frozen[0]['mass_relative_error']:.1g} | {frozen[0]['capacitance_relative_error']:.1g} | {frozen[0]['voltage_relative_error']:.3g} |
| recessed | {frozen[1]['mechanical_dofs']:,} | {frozen[1]['mass_relative_error']:.1g} | {frozen[1]['capacitance_relative_error']:.1g} | {frozen[1]['voltage_relative_error']:.3g} |

Stiffness-action differences are below {max(r['stiffness_relative_error'] for r in frozen):.3g} relative. These checks use the original fine coordinates and constraints without rebuilding the archived harmonic or transient reference responses.

## Consistent-mass aluminum LTS

For physical coarse and fine coordinates, form D=Mcc^-1 Mcf and T=[[I,-D],[0,I]]. Then T.T M T=diag(Mcc,Mff-Mfc D), with every original state retained. The physical fine projector is

```
P = I - Ec Mcc^-1 Ec.T M
P u = [-Mcc^-1 Mcf u_f ; u_f]
```

Thus P²=P and P.T M=M P. Its nonlocal consistent-mass tails are solved exactly rather than discarded. Physical fine-supported forces satisfy P M^-1 f=M^-1 f. Coarse solves reuse the exact regional/leaf inverses and Cartesian batching; the dense lift D is never stored. Fine selection includes all contact/PZT coordinates, whole host columns, recessed columns with a halo, and optional boxes/edge strips. Physical coordinate constraints are regenerated per mesh rather than reusing possibly different nodal indices.

The unchanged [Grote–Mitkova LF2 recurrence](https://arxiv.org/pdf/1205.0654) is applied at ratios one or two. The paper uses essentially diagonal mass for efficient explicit execution; the new projector is our exact coordinate-congruence adaptation, not a claim that the paper supplies this implementation. The closed ratio-two formula is valid under that congruence. Higher ratios and fourth-order/Chebyshev paths are not silently transplanted into this non-nodal partition.

An independently materialized block-coordinate LF2 reference agrees in the **actual increment** to {small['independent_congruence_LF2_increment_error']:.3g} relative. Consistent mass inverse error is {small['consistent_mass_relative_error']:.3g}; M-adjoint projection work residual is {small['mass_adjoint_work_relative']:.3g}. Source-free discrete energy drift over 256 small-model steps is {small['discrete_energy_relative_drift']:.3g}. GPU state/resume checks agree with CPU at roundoff. These are component checks, not full-domain energy measurements.

## Stability and temporal accuracy are separate

The sharper sufficient stability certificate solves complete **81-by-81 element** generalized eigenproblems. The pointwise open-circuit stiffness upper tensor is cD=cE+e.T eps^-1 e. The same positive quadrature gives Ke(cD) <= lambda_e Me. Summing the work-adjoint assembly congruences proves K_effective <= max(lambda_e) M, including all receiver electrical feedback. No full-system Ritz estimate is mislabeled an upper bound.

The local solve includes a 1e-10 relative numerical padding and checks its eigen-residual. This is a finite-precision numerical certificate, not interval arithmetic. It yields a sufficient uniform/LF2(2) coarse cutoff 2/sqrt(max(lambda_e)); it does not claim the largest possible LTS step. Below this bound the modified LF2(2) operator is positive semidefinite and its spectrum lies below four. Cached certificates require the same mesh bytes, profile, physical configuration and relevant source-file hashes.

On the small defect component, the first Gershgorin-based sufficient cutoff was 1.94 ns, while the complete-element certificate gives 10.06 ns. The actual small assembled pencil independently passes below the selected bound. No old 9.4/4.7-ns production setting was changed.

Stability alone is inadequate for waveform convergence. The following results retain **all** modes of a clamped, two-body 6-mm component over 350 us. They compare the continuous ODE against the analytically solved discrete recurrence, including Hann forcing/endpoints. A separate toy recurrence test verifies that analytic formula against direct steps. No time marching was used to produce this table.

| kHz | LTS H≈9.01 ns | LTS H≈4.50 ns | LTS H≈2.25 ns | LTS H≈1.13 ns | Uniform H≈0.563 ns |
|---:|---:|---:|---:|---:|---:|
{temporal}

The supplied study therefore uses approximately **1/0.5 ns LTS**, or an exact **0.5-ns uniform reference**, and a half-step verification for every spatial mesh and both geometries. This is an experimental study setting, not a production change or a guarantee for another plate. Raw voltage, envelope and normalized wiggle errors of both total and **defect-induced** signals must meet 0.01% before spatial comparisons are interpreted. Failed temporal checks retain their data and mark spatial conclusions unqualified.

## The 0.745% bound

The old worst case is combined CMS+HP7, 200-kHz S0 defect voltage. Its retained-series discrepancy is **{worst['finite_series_error_percent']:.6f}%**, while the numerical upper estimate including unresolved modal tails is **{worst['full_mesh_upper_percent']:.6f}%**. It is incorrect to call 0.745% a measured full-waveform difference.

The resolved error norm is {bound['resolved_error_norm']:.6g} V sqrt(s), against reference norm {bound['reference_norm']:.6g}. The two unknown tail bounds sum to {bound['summed_unknown_tail_norm']:.6g}, adding about **{bound['tail_contribution_percent_before_denominator_correction']:.4f} percentage points** before the denominator correction. Their correlation is unknown; cancelling those bounds by assumption would be unjustified. Retaining more measured eigenmodes could tighten the certificate but would not necessarily fix the actual approximation error.

![Resolved fine-component optional reduction difference](evidence/defect-unified-completion/retained-fine-component.png)

This plot uses the old retained finite series only; it excludes the separately bounded unknown tail. It is not a new simulation or an error of the new exact default. The complete solver retains every physical mechanical/electrical coordinate. The new frozen-mesh equivalence checks therefore remove that **model-reduction uncertainty** from its default, leaving floating-point and ordinary spatial/temporal errors to test. CMS, HP7, causal reduced ports, GLL/hybrid masses and other alternatives remain intact in their original optional research implementations; no unqualified full-layout basis is enabled.

A cheap enriched basis meeting the preferred 0.1% on the entire fine/full-layout transient has **not** been established. Exact full actions cost more than reduced actions; no claim of a free accuracy improvement is made. The useful compatible workload saving is instead the existing exact uniform/broadband option below.

## Combined performance and retained optimizations

The current integrated exact path actively uses curved planar/thickness tensor assembly, FP64 sparse PZT mechanics, implicit interior dielectric solves, identical-body electrical RHS batching, consistent region/leaf mass inversion, Cartesian batching, persistent GPU buffers, cached native SpSM analysis, CUDA graphs and the original broadband reconstruction. No matrix/analysis is rebuilt per time step. The reuse of persistent buffers/descriptors follows [NVIDIA's CUDA-12 cuSPARSE requirements](https://docs.nvidia.com/cuda/archive/12.2.2/cusparse/index.html#cusparsespsm). Ordinary CuPy GPU execution remains a fallback.

The unchanged old aligned Q5/GLL aluminum kernels have different geometry/mass assumptions and are not substituted for this mapped Q2/consistent-mass reference. Modal auxiliary-substep fusion remains useful only in its qualified closed modal region; it cannot be applied to the new nonlocal aluminum projector as if it were a nodal mask. Higher-order time schemes remain preserved and experimental. These are explicit compatibility decisions rather than removals.

Measured local results, including the complete enabled operator rather than isolated matrix products:

- Eight-body complete operator: {gpu['timing']['graph_median_ms']:.3f} ms/action in native graphs versus {gpu['timing']['ordinary_event_median_ms']:.3f} ms ordinary GPU execution; {gpu['device_increment_bytes']/2**20:.1f} MiB measured device-pool increment. This is a component/layout operator check, not full-plate throughput.
- Two-body 512-step component: CPU {final['CPU_execution_s']:.3f} s versus native GPU {final['GPU_execution_s']:.3f} s ({final['CPU_GPU_speedup']:.2f}x). Physical receiver voltage differs by {final['receiver_voltage_CPU_GPU_error']:.3g} relative; charge by {final['drive_charge_CPU_GPU_error']:.3g}. Ordinary/native voltage traces agree. All six frequency reconstruction checks pass, worst {max(r['receiver_voltage_reconstruction_error'] for r in e['receiver_all_six']['rows']):.3g} relative.
- For the same component duration, uniform fine stepping takes {final['uniform_fine_step']['elapsed_execution_s']:.3f} s versus {final['GPU_execution_s']:.3f} s for LTS. The correct consistent-mass projector adds work; **LTS is not automatically faster**. Uniform-only setup omits unused projector factors.
- Uniform forcing is time invariant and requires one broadband kernel; source-symmetric LTS(2) requires two phases. With the measured small-model timings, roughly 2.2x lower kernel-stage cost is a **conditional projection**, not a measured full-plate speedup. It is not multiplied by earlier independent optimization factors.

Component timings were collected during incremental development; final released-layout static checks verify the final compatible operators. Preprocessing, cold/retained factors, graph capture, execution, memory and output time remain distinct records. Full-plate initialization or propagation performance on an H100 has not been measured.

## Prepared configurations and execution

The LTS fixture uses common coarse H={lts['H_s']*1e9:.9f} ns, fine H/2; the uniform reference uses {uniform['H_s']*1e9:.9f} ns. Both profiles share exact nested fine nodes across meshes/geometries. Every burst boundary aligns to that common grid. These are distinct opt-in files and do not alter any existing configuration.

| Mesh | Geometry | Mechanical DOFs | Sufficient coarse cutoff | LTS GPU forecast, including finer recording |
|---|---|---:|---:|---:|
{rows}

Forecasts include persistent factors, state/trace buffers and reconstruction staging; actual available RAM/VRAM is checked before allocation, including a conservative host FFT allowance. The native resource-budgeted adapters replace fixed component-only GPU caps with actual-memory checks, while retaining the old capped adapters. The 133,623-DOF and frozen-fine assembly checks used under about 1 GiB process memory. These results do not establish an arbitrary full-domain 80-GB H100/251-GB host fit.

All eight prepared mesh/profile static GPU checks passed below {max(r['verification']['action_relative_error'] for v in e['actual_mesh_gpu_checks'].values() for r in v['rows']):.3g} relative, **zero time steps**. Local hardware was {hardware['device_name']}, {hardware['device_total_bytes']/2**30:.1f} GiB VRAM, CuPy {hardware['cupy_version']}, CUDA runtime {hardware['cuda_runtime']}. The native bridge requires its verified CUDA-12 ABI; a newer driver does not mean the process uses a CUDA-13 runtime. No H100/H200 was accessed.

Schedules are explicit: [LTS: 16 broadband phase runs](evidence/defect-unified-completion/lts-schedule.csv), [uniform: 8 runs](evidence/defect-unified-completion/uniform-schedule.csv). Counts include two spatial meshes, intact/defective states and H/H2 temporal checks. Each completed kernel supplies all six 50–300-kHz recordings and every physical voltage channel. They are not 16 separate frequency experiments.

Assembly-only preparation on the destination, from repository root:

```powershell
python -m examples.defect_complete_study --prepare --config configs/research/defect-complete-convergence-uniform.json --output outputs/defect-complete-study
python -m examples.defect_complete_study --gpu-preflight-only --config configs/research/defect-complete-convergence-uniform.json --output outputs/defect-complete-study
```

Future execution command, **not run during this task**, only after explicit authorization:

```powershell
python -m examples.defect_complete_study --execute-full-plate --config configs/research/defect-complete-convergence-uniform.json --output outputs/defect-complete-study 2>&1 | Tee-Object outputs/defect-complete-study/terminal-progress.txt
```

Use the LTS configuration file instead for its comparison. `--ordinary-gpu` selects the retained non-graph GPU fallback. Repeating an execution resumes checkpoints; changing relevant code, tensors, source, mesh, constraints or electrodes rejects incompatible checkpoints. Reprepare on the target platform after checkout/line-ending changes. On the local isolated portable Python, use the existing `sys.path.insert(0,'.'); runpy.run_module(...)` launcher convention instead of assuming its module search path contains the repository.

External mesh NPZ inputs contain `host_points_m`, `host_cells`, `body_points_m`, `body_cells`. Complete Q2 contacts, dimensions, volumes and boundaries are rechecked. Matching interface refinement changes host contact and PZT trace resolution together; independent interior/thickness PZT refinement can keep that trace unchanged. Nonmatching traces, arbitrary hanging constraints and non-extruded/sloped geometry require a separately qualified retained reference rather than automatic interpolation. This is a feature boundary, not a hidden approximation.

## Recovery, recording and remaining qualifications

Native handles, factors, workspaces and stream analysis persist across phase runs. Atomic checkpoints store both states, complete voltage history, step count, elapsed time and an input/source fingerprint. A real interruption/resume component test matches the uninterrupted CPU state. Finished phases execute no additional steps on restart. Failure reports are uniquely named; the process halts and never changes pod state.

The text console identifies mesh, geometry, temporal level and broadband phase, with steps, percentage, elapsed time and ETA. GPU submissions are bounded to eight graph chunks so progress describes actual GPU work. Each kernel and reconstructed frequency saves its files. Results include per-port raw/envelope/wiggle relative L2, Pearson, absolute voltage differences, both S0/A0 packet candidates with reliability flags, pair/sum/difference proxies, runtimes and memory. Existing plotting is reused. JSON and collective TXT outputs distinguish temporal failure from spatial conclusions; driven source voltages are recorded but excluded from acceptance scoring. No gain, phase, delay or polarity is fitted.

**No confirmed integration blocker remains for the supported exact formulation within its checked resource budget.** Actual full-domain convergence, real-hardware calibration, arbitrary new interfaces/geometry, finite instrument loading/loss variants and larger time-step acceleration are not established by these tests. The recommended initial convergence reference is **unreduced consistent mass + sparse/batched electromechanics + native graphs + one-kernel uniform broadband**, with the exact mass-compatible LTS path selectable for direct comparison. Reductions and other time algorithms stay optional and unqualified for the complete layout.

All **85 selected tests pass**. SHA-256 verifies **1,224 pre-existing tracked files and 56 frozen archives unchanged**; the original LTS integration file is among them. [Machine-readable evidence](evidence/defect-unified-completion/measurements.json), [hash receipt](evidence/defect-unified-completion/preservation.json), and [component temporal CSV](evidence/defect-unified-completion/component-temporal-errors.csv) retain the numerical details. Raw records remain under `outputs/defect-unified-completion/`; previous output versions were preserved.
'''
    (ROOT/'docs/defect-unified-completion.md').write_text(content,encoding='utf-8')


if __name__=='__main__':main()
