"""Archive measured local evidence and explicitly conditional H100 forecasts."""
import csv,hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')

def main():
    r=ROOT/'outputs/defect-mass-algorithms/run-001';out=ROOT/'docs/evidence/defect-mass-algorithms';out.mkdir(parents=True,exist_ok=True)
    selected=['compact-n1/screen.json','compact-n1/gpu.json','capacitance-regional-n1/gpu.json','capacitance-regional-n2/gpu.json','capacitance-regional-n4/gpu.json','capacitance-n1/gpu.json','capacitance-reflection-n4/gpu.json','capacitance-split-n4/gpu.json','capacitance-top-split-n4/gpu.json','capacitance-top-split-n4/qualification.json','capacitance-hybrid-n6/gpu.json','capacitance-hybrid-n6/qualification.json','full-size-tensor-algebra/qualification.json','fine-coupled-512/qualification.json','current-geometry-CB/qualification.json','regional-source-audit/qualification.json','integrated-350us/qualification.json','integrated-350us/timings.json','recording-6mm/qualification.json','preflight-6mm-003/qualification.json','coupled-static/qualification.json']
    evidence={}
    for rel in selected:
        path=r/rel
        if not path.exists():raise FileNotFoundError('Required evidence incomplete: '+rel)
        destination=out/rel;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,destination);evidence[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
    save(out/'evidence-sha256.json',evidence)
    snapshot=read(r/'before-sha256.json');changed=[p for p,h in snapshot.items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    preservation=dict(preexisting_files_checked=len(snapshot),changed=changed,all_preexisting_files_unchanged=not changed,baseline_commit='8084d64',isolated_branch='research/defect-targeted-performance-isolated',other_worktree_mutations=0,full_plate_steps=0,RunPod_operations=0)
    if changed:raise ArithmeticError(preservation)
    fallback=ROOT/'outputs/runpod-transfer/defect-h100-targeted-001/traxis-defect-targeted.tar.gz'
    if fallback.exists():
        preservation['fallback_archive_sha256']=hashlib.sha256(fallback.read_bytes()).hexdigest()
        if preservation['fallback_archive_sha256']!='485e112d773db479d13305c0d1b4551dd9e44dccbf71e93671109b97ddef8f87':raise ArithmeticError('Fallback bundle changed')
    save(out/'preservation.json',preservation)
    d=read(r/'coupled-static/size-4.json');base,new=d['variants'];fine=read(r/'capacitance-hybrid-n6/gpu.json');coarse=read(r/'capacitance-top-split-n4/gpu.json');background=read(r/'full-size-tensor-algebra/qualification.json')['rows'];fine_e=read(r/'fine-coupled-512/qualification.json')['rows'][1]['stages']['electrical']['seconds']*2
    scenarios=dict(optimistic=dict(tensor_gain=4.5,patch_gain=4.,stiffness_gain=3.8,electrical_gain=4.,fill_allowance=1.,integration_ms_per_coarse_action=.10),realistic=dict(tensor_gain=3.,patch_gain=2.2,stiffness_gain=2.5,electrical_gain=2.5,fill_allowance=1.15,integration_ms_per_coarse_action=.15),conservative=dict(tensor_gain=1.6,patch_gain=1.2,stiffness_gain=1.2,electrical_gain=1.2,fill_allowance=1.5,integration_ms_per_coarse_action=.30))
    rows=[]
    for j,(name,dofs) in enumerate((('coarse',1309857),('fine',4114125))):
        m=coarse if j==0 else fine;scale=dofs/d['n'];bulk=2*background[j]['seconds_per_inverse'];patch=m['whole_mass']['seconds']-2*m['stages']['background_inverse']['seconds']
        # Coupled coarse profile has more simultaneous buffers and was slower
        # than mass-only; retain the larger observed patch cost.
        if j==0:patch=max(patch,new['stages']['mass']['seconds']-2*coarse['stages']['background_inverse']['seconds'])
        mechanical=new['stages']['mechanical']['seconds']*scale;electrical=new['stages']['electrical']['seconds'] if j==0 else fine_e
        result=dict(mesh=name,mechanical_dofs=dofs,operator_actions=117600,actions_per_step=2,steps=58800,H_s=350e-6/58800,local_RTX_projection_seconds_per_action=dict(two_tensor_inverses=bulk,local_patch_work=patch,mechanical_CSR=mechanical,electrical=electrical),projected_CSR_nnz=d['mechanical_nnz']*scale,scenarios={})
        for key,v in scenarios.items():
            stage=dict(mass_bulk_ms=bulk*1000/v['tensor_gain'],mass_patch_ms=patch*1000/v['patch_gain'],mechanical_ms=mechanical*1000*v['fill_allowance']/v['stiffness_gain'],electrical_ms=electrical*1000/v['electrical_gain'],integration_and_gather_ms=v['integration_ms_per_coarse_action']*dofs/1309857)
            propagation=sum(stage.values())*117600/60000;initialization=({'optimistic':8,'realistic':15,'conservative':35} if j==0 else {'optimistic':10,'realistic':20,'conservative':45})[key];recording=({'optimistic':6,'realistic':10,'conservative':20} if j==0 else {'optimistic':8,'realistic':16,'conservative':30})[key]
            result['scenarios'][key]=dict(stage_ms=stage,propagation_min=propagation,initialization_and_stability_min=initialization,recording_reconstruction_post_min=recording,total_min=propagation+initialization+recording)
        result['forecast_memory_GB']=dict(VRAM_range=([5,10] if j==0 else [14,30]),host_RAM_range=([25,60] if j==0 else [75,180]),qualification='Projection; actual 68-GB VRAM/210-GB RAM preparation and free-memory guards remain authoritative')
        result['recording_GB']=dict(raw_probes=58801*(3*(25**2+201)+2)*8/1e9,raw_full_state=71*dofs*16/1e9,warning='Derived six-frequency fields, plots and scratch are additional; retain >=50 GB free')
        rows.append(result)
    forecast=dict(rows=rows,scenario_assumptions=scenarios,total_study_min={k:sum(r['scenarios'][k]['total_min'] for r in rows) for k in scenarios},qualification='Conditional H100 PCIe projections, not full-plate or H100 measurements. Actual-size static background algebra plus current-geometry local patch costs; stiffness scaled by DOFs with fill allowance, electrical fixed per actual body. CPU initialization, factor reuse, H100 native timings and recording unknown. No peak-FP64 scaling of whole workload.',measured_combined_static_speedup=base['stages']['complete']['seconds']/new['stages']['complete']['seconds'],measured_combined_static_relative_error=new['error'],preferred_component_waveform_error_percent=read(r/'integrated-350us/qualification.json')['worst_percent'],full_plate_accuracy_verified=False)
    save(out/'forecast.json',forecast)
    with (out/'voltage-errors.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frequency_Hz','observable','raw_percent','envelope_percent','wiggle_percent','Pearson','driven_charge_raw_percent'])
        for row in read(r/'integrated-350us/qualification.json')['rows']:
            v=row['voltage'];w.writerow([row['frequency_hz'],row['observable'],v['raw_percent'],v['envelope_percent'],v['wiggle_percent'],v['pearson'],row['driven_charge']['raw_percent']])
    print(json.dumps(dict(preservation=preservation,forecast=forecast),indent=2))

if __name__=='__main__':main()
