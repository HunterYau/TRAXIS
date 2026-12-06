"""Archive local evidence and an explicit, conditional H100 cost model."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'docs/evidence/defect-overhead-performance';out.mkdir(parents=True,exist_ok=True)
    files={'assembly-before-vectorization':'outputs/defect-overhead-performance/run-003/assembly-benchmark.json','assembly-before-compact-group':'outputs/oh-v3/assembly-benchmark.json','assembly-final':'outputs/oh-final/assembly-benchmark.json','initialization-profile':'outputs/oh-profile-final/qualification.json','io-short':'outputs/defect-overhead-performance/io-001/io-benchmark.json','io-production-length':'outputs/defect-overhead-performance/io-full-length-001/io-benchmark.json','renderer':'outputs/oh-render-2/qualification.json','assembly-static-gpu':'outputs/oh-final-preflight/qualification.json','geometry-profile':'outputs/oh-geometry/qualification.json','recording-production-layout':'outputs/oh-vds/qualification.json'}
    inputs={}
    for name,rel in files.items():
        p=ROOT/rel;inputs[rel]=hashlib.sha256(p.read_bytes()).hexdigest();shutil.copyfile(p,out/(name+'.json'))
    (out/'raw-evidence-sha256.json').write_text(json.dumps(inputs,indent=2)+'\n')
    assembly=json.loads((out/'assembly-final.json').read_bytes())['assembly'][-1];io=json.loads((out/'io-production-length.json').read_bytes())['io'];render=json.loads((out/'renderer.json').read_bytes())
    cold_pair_gain=2*assembly['original_build_s']/(assembly['cold']['build_s']+assembly['warm']['build_s']);warm_gain=assembly['warm']['speedup']
    old=json.loads((ROOT/'docs/evidence/defect-regional-performance/forecast.json').read_bytes());rows=[]
    # These fractions are ASSUMPTIONS, not profile results. They explicitly
    # protect unmeasured non-rendering/recording/stability costs from discounts.
    assumptions={'optimistic':dict(setup_unaffected=.15,post_unaffected=.10),'realistic':dict(setup_unaffected=.25,post_unaffected=.20),'conservative':dict(setup_unaffected=.70,post_unaffected=.65)}
    for r in old['rows']:
        row=dict(mesh=r['mesh'],mechanical_dofs=r['mechanical_dofs'],scenarios={})
        for scenario,cost in r['scenarios'].items():
            a=assumptions[scenario];u=a['setup_unaffected'];post=cost['recording_reconstruction_post_min']*(a['post_unaffected']+(1-a['post_unaffected'])*(.4/io['speedup']+.6/render['speedup']))
            if scenario=='conservative':setup=cost['initialization_and_stability_min'];warm=setup  # no guaranteed cache benefit on slow/contended disks
            else:
                setup=cost['initialization_and_stability_min']*(u+(1-u)/cold_pair_gain);warm=cost['initialization_and_stability_min']*(u+(1-u)/warm_gain)
            row['scenarios'][scenario]=dict(propagation_min=cost['propagation_min'],setup_and_stability_first_study_min=setup,setup_and_stability_warm_min=warm,recording_reconstruction_visualization_min=post,total_first_study_min=cost['propagation_min']+setup+post,total_warm_min=cost['propagation_min']+warm+post)
        rows.append(row)
    forecast=dict(rows=rows,measured_component_inputs=dict(cold_preparation_plus_warm_build_gain=cold_pair_gain,warm_build_gain=warm_gain,io_gain=io['speedup'],renderer_gain=render['speedup']),assumed_fractions=assumptions,post_affected_split=dict(reconstruction=.4,independent_frequency_rendering=.6),previous_36_min_measured=False,propagation_projection_unchanged=True,setup_allowance_includes_both_preparation_and_execution=True,H100_measured=False,full_plate_transients=0,RunPod_operations=0,target_40min_fine_established=False,qualification='Scenario analysis from local components and old UNMEASURED allowances. Fractions and CPU/disk scaling are assumptions. No multiplication of independent global speedups. No guarantee of 40 minutes.')
    forecast['study_total_min']={s:{k:sum(r['scenarios'][s][k] for r in rows) for k in ('total_first_study_min','total_warm_min')} for s in assumptions}
    (out/'forecast.json').write_text(json.dumps(forecast,indent=2)+'\n');print(json.dumps(dict(forecast=forecast['study_total_min'],rows=rows),indent=2))

if __name__=='__main__':main()
