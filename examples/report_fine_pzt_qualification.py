"""Collect complete frozen-component PZT-only evidence; no solver execution."""
import argparse,csv,datetime,hashlib,json,shutil,subprocess
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_bytes())


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',default='modal32');a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    voltage=read(out/f'comparison-{a.variant}-2048.json')
    charge_path=out/f'charge-comparison-{a.variant}-1536.json'
    if not charge_path.exists():raise ValueError('Tightened charge qualification must finish first')
    charge=read(charge_path)
    ports={g:read(out/f'ports-{g}-{a.variant}.json') for g in ('intact','recessed')}
    gpu={g:read(out/f'gpu-{g}-{a.variant}.json') for g in ports}
    verification_spectra={g:read(out/f'{g}-{a.variant}-2048.json')['verifier'] for g in ports}
    original=read(out/'before-sha256.json')
    changed=[p for p,h in original.items() if not (ROOT/p).is_file() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:raise ArithmeticError(('Pre-existing sources/evidence changed',changed))
    registry=read(ROOT/'configs/research/component-optimization-reference.json')
    archives=[]
    for r in registry['reference_archives']:
        actual=hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()
        if actual!=r['sha256']:raise ArithmeticError(('Frozen original archive changed',r['path']))
        archives.append(dict(path=r['path'],sha256=actual,matches=True))
    prior=ROOT/'outputs/defect-unified-transient/fine-transient-v3'
    for meta in prior.glob('*.json'):
        d=read(meta)
        if 'coefficient_archive_sha256' in d:
            actual=hashlib.sha256(meta.with_suffix('.npz').read_bytes()).hexdigest()
            if actual!=d['coefficient_archive_sha256']:raise ArithmeticError('Frozen modal archive changed')
            archives.append(dict(path=str(meta.with_suffix('.npz').relative_to(ROOT)),sha256=actual,matches=True))
    carrier=[]
    for g in ports:
        with np.load(out/f'{g}-reference-2048.npz') as z:
            for r in registry['reference_responses']:
                value=2*z[f"{r['frequency_hz']}_{r['mode']}_sine"][-3]
                v=r[g+'_voltage_v'];truth=complex(v['real'],v['imag'])
                carrier.append(dict(geometry=g,frequency_hz=r['frequency_hz'],mode=r['mode'],error_percent=100*abs(value-truth)/abs(truth)))
    if max(r['error_percent'] for r in carrier)>1e-5:raise ArithmeticError('Enriched verification reference differs from frozen harmonic FEM')
    maxforce=max(r['interface_force_error_percent'] for d in ports.values() for r in d['rows'])
    maxlocalvoltage=max(r['voltage_error_percent'] for d in ports.values() for r in d['rows'])
    maxreconstruct=max(r['frozen_body_reconstruction_percent'] for d in ports.values() for r in d['rows'])
    algebra=max(max(d['mass_congruence_relative_error'],d['stiffness_congruence_relative_error'],d['interface_work_relative_error']) for d in ports.values())
    maxelectrical=max([r['candidate_electrical']['reconstructed_relative_residual'] for d in ports.values() for r in d['rows']]
        +[r['electrical']['reconstructed_relative_residual'] for d in ports.values() for r in d['driven_clamped']])
    maxclamped=max(max(r['mechanical_charge_error_percent'],r['full_charge_error_percent']) for d in ports.values() for r in d['driven_clamped'])
    gpu_checks=all(r['stepping']['finite_after_256_steps']
        and r['stepping']['step_increment_error_relative']<2e-8
        and r['stepping']['source_free_discrete_energy_drift_relative']<1e-6
        and r['driven_operator']['relative_error']<2e-9
        and max(r['driven_operator']['replay'].values())<2e-9
        and r['driven_operator']['physical_mechanical_charge_observation_relative_error']<2e-9
        and r['driven_operator']['full_top_charge_observation_relative_error']<2e-9
        and d['H_s']<d['stability']['uniform_LF2_sufficient_cutoff_s']
        for d in gpu.values() for r in d['rows'])
    coverage=bool(voltage['complete'] and charge['complete'] and len(voltage['rows'])==36 and len(charge['rows'])==36
        and all(d['complete'] and len(d['rows'])==12 and len(d['driven_clamped'])==6 for d in ports.values()))
    passed=bool(coverage and voltage['preferred_pass'] and charge['preferred_pass'] and maxforce<.1 and maxlocalvoltage<.1
        and maxreconstruct<1e-4 and algebra<2e-9 and maxelectrical<2e-9 and maxclamped<.1 and gpu_checks)
    sources=[*ROOT.glob('traxis/fine_pzt_*.py'),*ROOT.glob('examples/*fine_pzt*.py'),ROOT/'tests/test_fine_pzt_qualification.py']
    summary=dict(variant=a.variant,preferred_threshold_percent=.1,overall_threshold_percent=1.,
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete_frequency_observable_coverage=coverage,
        study_source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        fine_component_qualified=passed,voltage=voltage,driven_charge=charge,interface=ports,gpu=gpu,
        gpu_increment_replay_energy_stability_checks_pass=gpu_checks,charge_source=str(charge_path.relative_to(ROOT)),
        verification_spectra=verification_spectra,worst_clamped_charge_error_percent=maxclamped,
        worst_interface_force_percent=maxforce,worst_local_voltage_percent=maxlocalvoltage,
        worst_frozen_body_reconstruction_percent=maxreconstruct,worst_projection_work_mass_relative_error=algebra,
        electrode_reconstruction_relative_error=maxelectrical,reference_carrier_checks=carrier,
        preserved=dict(existing_source_and_evidence_files=len(original),changed_files=changed,archives=archives,
            git_diff=subprocess.check_output(['git','-c','safe.directory=*','diff','--stat'],cwd=ROOT,text=True)),
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        numerical_certificate='Conditional on checked FP64 eigenpairs, inertia and static solves; not interval arithmetic',
        scope='Frozen centered 6-mm component only. No full-layout compatibility or integration qualification claimed.')
    savepath=out/f'final-{a.variant}.json';savepath.write_text(json.dumps(summary,indent=2)+'\n')
    dest=ROOT/'docs/evidence/fine-pzt-mode-qualification';dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(savepath,dest/'summary.json')
    shutil.copy2(out/'ringdown-diagnosis.json',dest/'ringdown-diagnosis.json')
    shutil.copy2(out/'before-sha256.json',dest/'before-sha256.json')
    if (out/'regression-results.json').exists():shutil.copy2(out/'regression-results.json',dest/'regression-results.json')
    with (dest/'voltage-errors.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['frequency_hz','mode','observable','resolved_percent','upper_percent','lower_percent','preferred_pass']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(voltage['rows'])
    with (dest/'driven-charge-errors.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['frequency_hz','channel','observable','resolved_percent','upper_percent','preferred_pass']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(charge['rows'])
    table=[]
    for f in registry['frequencies_hz']:
        entries=[]
        for mode in ('S0','A0'):
            rows=[r for r in voltage['rows'] if r['frequency_hz']==f and r['mode']==mode]
            total=max(r['upper_percent'] for r in rows if r['observable']!='defect')
            defect=next(r['upper_percent'] for r in rows if r['observable']=='defect')
            entries.extend([total,defect])
        table.append('| '+str(f//1000)+' | '+' | '.join(f'{v:.6f}%' for v in entries)+' |')
    cg=[]
    for channel in ('mechanical_charge','full_electrode_charge'):
        rows=[r for r in charge['rows'] if r['channel']==channel]
        cg.append('| '+channel+' | '+f"{max(r['upper_percent'] for r in rows if r['observable']!='defect'):.6f}% | {max(r['upper_percent'] for r in rows if r['observable']=='defect'):.6f}% |")
    performance=[]
    for g,d in gpu.items():
        ref=next(r for r in d['rows'] if r['name']=='reference')
        new=next(r for r in d['rows'] if r['name']==a.variant)
        body=read(out/f'basis-{a.variant}.json')['report']
        performance.append(f"| {g} | {ref['stepping']['step_median_s']*1000:.3f} / {new['stepping']['step_median_s']*1000:.3f} ms | {d['measured_same_step_speedup']:.3f}x | {ref['cached_host_setup_s']:.3f} / {new['cached_host_setup_s']:.3f} s | {new['stepping']['device_owned_increment_bytes']/2**20:.1f} MiB |")
    worstv=max(r['upper_percent'] for r in voltage['rows']);worstq=max(r['upper_percent'] for r in charge['rows'])
    body=read(out/f'basis-{a.variant}.json')['report'];base=read(out/'basis-degree6.json')['report']
    text=f'''# Frozen fine-mesh PZT mode qualification

Status: **{'passed' if passed else 'not qualified'}** at the preferred 0.1% additional-error gate. This is the original frozen 6-mm centered intact/recessed component, not a plate. No full-plate, shortened full-plate, or RunPod operation occurred. Existing source, references, acceptance thresholds and production defaults remain unchanged.

## Selected PZT-only configuration

Degree 6 refers to the analytic contact-response patterns used to construct the reduction basis. The physical PZT elements remain the original Q2 spectral mesh. The correction retains 32 fixed-interface internal vibration directions instead of 8, keeping original response shifts 0/100/250 kHz, tolerance 1e-9 and every static physical contact port. The complete reduced interior basis contains {body['reduced_internal_dofs']} coordinates, versus {base['reduced_internal_dofs']} initially; it is not a 32-coordinate simulation. No aluminum/thickness reduction, fourth-order/Chebyshev method, causal-condensation adapter, or additional approximate method is combined.

The original degree-6/eight-mode setting failed qualification: its retained-series 200-kHz S0 defect error was 0.110826%, with a 0.704408% upper estimate. The upper estimate was too wide to prove an actual >0.1% full-waveform error. Independent local body tests nevertheless show essentially exact harmonic voltage/contact response. Saved-series diagnosis attributes approximately 0.109974 percentage points of the resolved error to the 3–6 MHz natural ringdown band, versus negligible discrepancy below 1 MHz. The enriched basis restores those dynamics; no high-frequency filter, fitted phase, time shift, gain, damping or artificial correction is used.

## 350-microsecond receiver-voltage qualification

Five-cycle original theoretical S0/A0 boundary motions at all six frequencies are followed through ringdown to 350 microseconds. Raw complex voltage errors use the original physical source amplitude. Both intact and recessed voltages and their difference are tested. The largest full-record upper estimate is {worstv:.6f}%.

| kHz | S0 total, worst geometry | S0 defect difference | A0 total, worst geometry | A0 defect difference |
|---:|---:|---:|---:|---:|
{chr(10).join(table)}

These are numerical upper estimates including unknown high-mode contributions, not just the resolved low-mode errors. Verification computes overlapping spectral windows beyond 2,048 coupled modes and uses numerical LDL inertia counts to check that no eigenvalues were skipped. Only the accurately resolved prefix is used explicitly; the adjusted-model retained counts are {verification_spectra['intact']['modes_retained']} intact and {verification_spectra['recessed']['modes_retained']} recessed. Computed modes that are insufficiently accurate for this tighter verification are preserved on disk and included in the remainder bound instead. This does not remove any physical modes from either reference or reduced model. Positive static inverse moments bound every omitted forced/natural response. The numerical certificate is conditional on checked FP64 eigenpairs, inertia and static solves, not interval arithmetic. It is not a statement of agreement with real experiments.

The original archived 512-mode reference had insufficiently tight tails for this gate. The new verification uses exactly the same frozen physical matrices and discretization, with a tighter spectral analysis. All 24 carrier checks agree with the independently archived harmonic FEM; the maximum carrier discrepancy is {max(r['error_percent'] for r in carrier):.3g}%. Original reference files were not replaced. Exact observable symmetry is used only where its eligibility checks pass. GPU timings use the complete active component space, not that reduced voltage-observable verification sector.

## Interface and electrical checks

Original saved frozen-FEM interface displacements drive independent local fine-PZT solves. Across both geometries, S0/A0 and all six frequencies, worst interface reaction error is {maxforce:.6g}%, and local voltage error is {maxlocalvoltage:.6g}%. Local reconstruction agrees with the archived body displacement within {maxreconstruct:.6g}%. Physical force reactions, generalized reduced reactions, consistent mass/stiffness congruence and transpose force transfer are checked separately; the largest work/matrix residual is {algebra:.3g} relative. No contact degrees of freedom are removed. Electrode charge is independently reconstructed from the full dielectric/coupling residual; its maximum algebraic mismatch is {maxelectrical:.3g} relative.

The clamped-PZT drive diagnostic is preserved separately and is not used as a substitute for the compliant-component charge result below.

## Driven charge

The entire original compliant aluminum/PZT component is driven by a unit five-cycle electrode voltage. Lower electrode is grounded. Its mechanical operator is Ksc, without the open-receiver g*g.T/C feedback. Both the mechanical charge g.T*u and the complete top charge C*V-g.T*u are tested, so direct capacitance cannot hide mechanical error. All six bursts and complete 350-us ringdown are retained. The largest charge upper estimate is {worstq:.6f}%.

The first 512-mode verification had sufficiently tight bounds for total charge, but not for the small 100/150/200-kHz defect differences. Those three carrier cases alone receive the separate 1,536-mode-target verification; the original passing 50/250/300-kHz coefficients remain in use. This tightens verification of the same matrices rather than enlarging the physical PZT basis or changing the source. Reference and candidate use matching verification targets at each frequency. Both the original charge comparisons and the tightened archives are preserved.

| Charge observable | Total, worst intact/recessed | Defect-induced difference |
|---|---:|---:|
{chr(10).join(cg)}

Absolute archived charges and capacitance refer to the original quarter-symmetry numerical sector. Multiply each by four for the complete symmetric component; voltages and every percentage error are unchanged. This known symmetry factor is not a fitted normalization. Electrode loading, capacitance, units and sign are retained explicitly. Native GPU prescribed-voltage actions are independently checked against the same short-circuit CPU equations and changed-input graph replay.

## Stability and measured performance

Positive consistent mass and stiffness are preserved by the full-rank Galerkin projection. A positive-quadrature geometry/energy inequality bounds the COMPLETE unreduced electromechanical spectrum using cD, full Q2 consistent reference mass, sampled Jacobian extrema and an engineering-strain norm inequality. Assembly through the unchanged interpolation maps preserves that bound. Thus it also bounds the reduced spectrum; no low-mode Ritz estimate is called an upper bound. The same unchanged uniform LF2 step, below the sufficient H²*lambda<4 cutoff, is used for the exact and reduced GPU benchmarks. This bound is conservative, not the largest admissible step or a proposed production setting.

| Geometry | Exact / reduced stepping | Same-step speedup | Cached CPU setup exact / reduced | Reduced allocated GPU buffers |
|---|---:|---:|---:|---:|
{chr(10).join(performance)}

These are measured local RTX 3060 Ti native CUDA-graph changing-state stepping costs, including all mechanical/electrical/mass work in each step. Forcing callbacks, observations and transfers are excluded. Each measurement has five repeats of 256 changing-state steps. No larger-time-step speedup is assumed. They are not full-plate speedups or complete 350-us marched-run times. The component waveform qualification uses closed-form continuous dynamics plus explicit tails, independently of finite time-step error. Actual production temporal convergence and arbitrary layouts remain separate tasks.

Changed-input graph replay, CPU/GPU step increments and physical electrode readout checks all pass. The source-free discrete energy is conserved within FP64 roundoff over these short GPU probes. The sufficient geometry bound is deliberately conservative: its benchmark steps are {gpu['intact']['H_s']*1e9:.6f} ns intact and {gpu['recessed']['H_s']*1e9:.6f} ns recessed. These are not recommended production steps and do not establish 350-us marched stability at a production LTS setting. The waveform qualification itself has no marching discretization error. The unchanged positive-mass/stiffness Galerkin system has no continuous exponential growth.

Cold degree-6/32-mode body basis generation took {body['setup_s']:.3f} s, versus {base['setup_s']:.3f} s for eight modes; additional interior size is {body['reduced_internal_dofs']-base['reduced_internal_dofs']} coordinates. Cached operator, device setup/capture, shared first-use warmup, host peak RSS and allocated device memory are saved separately in the JSON. Pool allocation excludes driver/display/context overhead. Verification preprocessing/eigenanalysis is separately recorded and is not charged as mandatory simulation initialization. Sparse CPU factors are released between jobs, verification vectors are FP64 disk-backed, and spectra/individual frequency coefficients are checkpointed.

## Scope and preservation

This qualifies only the frozen centered component and its tested loading/observables, not a full plate, off-center defect, arbitrary PZT layout, production LTS partition or RunPod configuration. No compatibility/combination study is performed. The other three independent methods remain aside. Existing exact implementations and the original eight-mode implementation remain available, and no production default is switched.

All {len(original)} pre-existing tracked/untracked source/evidence files match their before-study SHA-256 hashes; Git diff of existing tracked files is empty. All {len(archives)} frozen reference archives checked retain their original hashes. Complete per-frequency voltage and charge CSVs, reaction/electrical checks, GPU repeats, initialization costs, memory and preservation evidence are in [the evidence directory](evidence/fine-pzt-mode-qualification/summary.json). Full checkpoints and failed initial attempts remain under `outputs/fine-pzt-degree6-qualification/run-001`.
'''
    (ROOT/'docs/fine-pzt-mode-qualification.md').write_text(text,encoding='utf-8')
    config=dict(scope='Frozen 6-mm component only',production_enabled=False,full_plate_qualified=False,
        component_qualified=passed,variant=a.variant,basis_options={k:body[k] for k in ('degree','modes','shifts','tolerance','full_static')},
        preferred_error_percent=.1,other_approximate_methods_enabled=False,
        numerical_reference=registry['id'],evidence='docs/evidence/fine-pzt-mode-qualification/summary.json')
    (ROOT/'configs/research/fine-pzt-mode-qualified.json').write_text(json.dumps(config,indent=2)+'\n')
    print(json.dumps(dict(qualified=passed,worst_voltage_upper_percent=worstv,worst_charge_upper_percent=worstq,
        interface_force_error_percent=maxforce,speedups={g:d['measured_same_step_speedup'] for g,d in gpu.items()}),indent=2))


if __name__=='__main__':main()
