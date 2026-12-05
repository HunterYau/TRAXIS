"""Collect measured component evidence and conditional, phase-based forecasts."""
import json,hashlib,shutil,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')

def main():
    r=ROOT/'outputs/defect-regional-performance/run-001';out=ROOT/'docs/evidence/defect-regional-performance';out.mkdir(parents=True,exist_ok=True)
    names=['stiffness-n1','sumfactor-n1','sumfactor-n4-002','regular-background-final','blocked-final','fine-local-sectors','fine-multi-sectors','fine-combined-mass','coupled-blocked-combination','fine-coupled-512','integrated-350us','tensor-lts-002','thickness-imex','imex-gpu','imex-directional','recording-6mm','recording-fine-sectors','preflight-6mm-002']
    hashes={}
    for name in names:
        p=r/name/'qualification.json';destination=out/name/'qualification.json';destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,destination);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    shutil.copyfile(r/'integrated-350us/timings.json',out/'integrated-350us/timings.json');shutil.copyfile(r/'tests.json',out/'tests.json');save(out/'raw-evidence-sha256.json',hashes)
    shutil.copyfile(r/'recording-fine-sectors/structured/phase-0/science/accelerated-identity.json',out/'recording-fine-sectors/backend-identity.json')
    before=read(r/'before-sha256.json');changed=[p for p,h in before.items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:raise ArithmeticError(('Preexisting files changed',changed))
    save(out/'preservation.json',dict(parent_commit='f000aa4',branch='research/defect-regional-performance',preexisting_files_checked=len(before),changed=changed,all_preexisting_source_config_test_doc_offline_files_unchanged=True,other_worktree_writes=0,full_plate_steps=0,RunPod_operations=0,new_implementation_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for d in ('traxis','examples','tests') for p in (ROOT/d).glob('*.py') if p.relative_to(ROOT).as_posix() not in before}))
    bulk=read(r/'regular-background-final/qualification.json')['rows'];blocked=read(r/'blocked-final/qualification.json')['rows'];profiles=read(r/'coupled-blocked-combination/qualification.json')['rows'];coarse=profiles[-1];new=coarse['variants'][-1];fine_case=read(r/'fine-coupled-512/qualification.json')['rows'];fine_mass=read(r/'fine-combined-mass/qualification.json')['rows'][-1];prior=read(ROOT/'docs/evidence/defect-mass-algorithms/forecast.json');scenarios=prior['scenario_assumptions'];rows=[]
    def selected(items,mesh,key,value):return next(x for x in items if x.get('mesh',x.get('name'))==mesh and x[key]==value)
    for j,(name,dofs) in enumerate((('coarse',1309857),('fine',4114125))):
        bg=selected(bulk,name,'variant','sumfactor');tensor=selected(blocked,name,'backend','BlockedTensorMassGPU');old=prior['rows'][j]
        if j==0:
            patch_mass=old['local_RTX_projection_seconds_per_action']['local_patch_work'];component_bg=new['backend']['mass']['reference']['background_n'];patch_mechanical=max(0,new['stages']['mechanical']['seconds']-bg['timing']['seconds']*component_bg/bg['scalar_nodes']);electric=new['stages']['electrical']['seconds']
        else:
            patch_mass=max(0,fine_mass['performance']['seconds']-2*fine_mass['background_inverse']['seconds']);patch_mechanical=2.4*fine_case[-1]['stages']['mechanical']['seconds'];electric=2*fine_case[-1]['stages']['electrical']['seconds']
        row=dict(mesh=name,mechanical_dofs=dofs,N=58800,H_s=350e-6/58800,actions_per_step=2,operator_actions=117600,measured_static_background_stiffness_RTX_s=bg['timing']['seconds'],measured_static_background_mass_RTX_s=tensor['timing']['seconds'],projected_patch_work_RTX_s=dict(mass=patch_mass,mechanical=patch_mechanical,electrical=electric),scenarios={})
        for key,a in scenarios.items():
            stage=dict(mass_bulk_ms=2*tensor['timing']['seconds']*1000/a['tensor_gain'],mass_patch_ms=patch_mass*1000/a['patch_gain'],mechanical_bulk_ms=bg['timing']['seconds']*1000/a['tensor_gain'],mechanical_patch_ms=patch_mechanical*1000/a['stiffness_gain'],electrical_ms=electric*1000/a['electrical_gain'],integration_and_gather_ms=a['integration_ms_per_coarse_action']*dofs/1309857)
            propagation=sum(stage.values())*117600/60000;reference=old['scenarios'][key];initialization=reference['initialization_and_stability_min'];post=reference['recording_reconstruction_post_min'];row['scenarios'][key]=dict(stage_ms=stage,propagation_min=propagation,initialization_and_stability_min=initialization,recording_reconstruction_post_min=post,total_min=propagation+initialization+post)
        row['memory_GB_forecast']=dict(steady_VRAM_range=[3,7] if j==0 else [6,12],peak_host_RAM_range=[25,60] if j==0 else [75,180],qualification='Not measured full-layout peaks. Actual destination preparation and GPU free-memory/workspace checks required; 68-GB/210-GB budgets unchanged')
        row['raw_recording_GB']=old['recording_GB'];rows.append(row)
    forecast=dict(rows=rows,H100_gain_assumptions=scenarios,total_study_min={k:sum(x['scenarios'][k]['total_min'] for x in rows) for k in scenarios},qualification='Conditional H100 PCIe forecasts, NOT H100/full-plate measurements. Actual-size static background algebra, current-geometry fine local mass, coupled component stages. Coarse patch stiffness subtracts a DOF-scaled background estimate; fine patch stiffness uses two measured fine-contact costs plus 20% defect allowance. No multiplication of whole-component speedups. Initialization/post allowances unchanged from f000aa4; they remain poorly constrained.',target_40min_fine_established=False,full_plate_transient_accuracy_verified=False)
    save(out/'forecast.json',forecast)
    signals=read(r/'integrated-350us/qualification.json')
    with (out/'waveform-errors.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frequency_Hz','observable','raw_L2_percent','envelope_L2_percent','wiggle_L2_percent','Pearson','driven_charge_L2_percent','weighted_phase_deg','peak_envelope_time_difference_s'])
        for x in signals['rows']:
            v=x['voltage'];w.writerow([x['frequency_hz'],x['observable'],v['raw_percent'],v['envelope_percent'],v['wiggle_percent'],v['pearson'],x['driven_charge']['raw_percent'],x['phase']['weighted_spectral_phase_RMS_deg'],x['phase']['envelope_peak_time_difference_s']])
    print(json.dumps(dict(preserved=len(before),forecast=forecast),indent=2))

if __name__=='__main__':main()
