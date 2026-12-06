"""Archive measured component evidence and conditional per-stage forecasts."""
import json,hashlib,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'docs/evidence/defect-throughput-qualification';out.mkdir(parents=True,exist_ok=True)
    files={'layout':'layout','batched-sectors':'sectors','projected-sectors':'project','async-snapshots':'async2','temporal':'temporal','coupled':'coupled','fine-contact':'fine2','recording':'recording2','full-duration':'350us','sparse-fine':'sparse-fine','sparse-independent':'sparse-coupled','hybrid-independent':'hybrid-coupled','hybrid-full-duration':'hybrid-350us'};hashes={}
    for name,folder in files.items():
        src=ROOT/'outputs/tq'/folder/'qualification.json';shutil.copyfile(src,out/(name+'.json'));hashes[str(src.relative_to(ROOT))]=hashlib.sha256(src.read_bytes()).hexdigest()
    shutil.copyfile(ROOT/'outputs/tq/350us/timings.json',out/'full-duration-timings.json');(out/'raw-evidence-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    refs=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'for-each-ref','--format=%(refname:short) %(objectname)','refs/heads/research'],cwd=ROOT,text=True);(out/'research-refs.txt').write_text(refs)
    layout=json.loads((out/'layout.json').read_bytes())['rows'];fine=json.loads((out/'sparse-fine.json').read_bytes())['rows'];patch_gain=fine[0]['stages']['mass']['seconds']/fine[1]['stages']['mass']['seconds'];old=json.loads((ROOT/'docs/evidence/defect-regional-performance/forecast.json').read_bytes());overhead=json.loads((ROOT/'docs/evidence/defect-overhead-performance/forecast.json').read_bytes());rows=[]
    for r,o,L in zip(old['rows'],overhead['rows'],layout[1:]):
        gain=L['variants'][0]['performance']['seconds']/L['variants'][-1]['performance']['seconds'];scenarios={}
        for label,v in r['scenarios'].items():
            stage=dict(v['stage_ms']);stage['mass_bulk_ms']/=gain
            # Only the fine profile uses reflection factors. Coarse hybrid
            # factors remain unchanged. Local factor gain includes a small
            # coupon background; this is an explicitly conditional extrapolation.
            if r['mesh']=='fine':stage['mass_patch_ms']*=1/3+(2/3)/patch_gain
            propagation=sum(stage.values())*r['operator_actions']/60000.;s=o['scenarios'][label];scenarios[label]=dict(propagation_min=propagation,initialization_first_study_min=s['setup_and_stability_first_study_min'],initialization_warm_min=s['setup_and_stability_warm_min'],recording_reconstruction_visualization_min=s['recording_reconstruction_visualization_min'],total_first_study_min=propagation+s['setup_and_stability_first_study_min']+s['recording_reconstruction_visualization_min'],total_warm_min=propagation+s['setup_and_stability_warm_min']+s['recording_reconstruction_visualization_min'],stage_ms=stage)
        rows.append(dict(mesh=r['mesh'],mechanical_dofs=r['mechanical_dofs'],operator_actions=r['operator_actions'],tensor_gain_RTX=gain,local_mass_gain_RTX=patch_gain if r['mesh']=='fine' else 1.,scenarios=scenarios))
    forecast=dict(rows=rows,total_study_min={s:{k:sum(r['scenarios'][s][k] for r in rows) for k in ('total_first_study_min','total_warm_min')} for s in ('optimistic','realistic','conservative')},assumed_fine_patch_work_fraction_PZT=2/3,qualification='Conditional H100 projection; no H100 measurements. Old stage-specific GPU gains retained; only mass substage ratios changed. Initialization/post allowances remain unmeasured production costs. Whole-component speedups NOT multiplied.',target_20_30min_established=False,full_plate_transients=0,RunPod_operations=0)
    (out/'forecast.json').write_text(json.dumps(forecast,indent=2)+'\n');print([(r['mesh'],r['scenarios']['realistic']) for r in rows])

if __name__=='__main__':main()
