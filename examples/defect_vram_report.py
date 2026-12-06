"""Archive component measurements and conditional H100 stage estimates."""
import hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'docs/evidence/defect-vram-tradeoffs';out.mkdir(parents=True,exist_ok=True)
    paths=dict(electrical='electrical-v2',coupled='coupled',fine='fine',recording='recording',transient='transient-350us',io_small='io-small-v2',io_layout='io-production-layout',dense_axis='dense-axis',io_larger='io-layout-128-v3')
    hashes={}
    for label,folder in paths.items():
        src=ROOT/'outputs/vram'/folder/'qualification.json';shutil.copyfile(src,out/(label+'.json'));hashes[str(src.relative_to(ROOT))]=hashlib.sha256(src.read_bytes()).hexdigest()
    (out/'raw-evidence-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    old=json.loads((ROOT/'docs/evidence/defect-throughput-qualification/forecast.json').read_bytes());elec=json.loads((out/'electrical.json').read_bytes())['rows'];io=json.loads((out/'io_layout.json').read_bytes());rows=[]
    for r in old['rows']:
        mesh=r['mesh'];ref=next(x for x in elec if x['mesh']==mesh and x['count']==2 and x['method']=='native-sparse')
        chosen=next(x for x in elec if x['mesh']==mesh and x['count']==2 and x['method']==('resident-columns' if mesh=='coarse' else 'resident-planes'))
        measured=ref['performance']['seconds']/chosen['performance']['seconds'];scenarios={}
        for name,v in r['scenarios'].items():
            # Explicit hardware-transfer assumptions, not products of whole
            # component gains. Conservative assumes no benefit at all.
            gain=measured if name=='optimistic' else (3. if mesh=='coarse' else 2.) if name=='realistic' else 1.
            stage=dict(v['stage_ms']);stage['electrical_ms']/=gain;prop=sum(stage.values())*r['operator_actions']/60000
            saving=(io['cpu_s']-io['gpu_s'])/60 if name!='conservative' else 0.
            post=max(0,v['recording_reconstruction_visualization_min']-saving)
            init_extra=chosen['setup_s']/60
            scenarios[name]=dict(propagation_min=prop,initialization_first_study_min=v['initialization_first_study_min']+init_extra,
                initialization_warm_min=v['initialization_warm_min']+init_extra,recording_reconstruction_visualization_min=post,
                total_first_study_min=prop+v['initialization_first_study_min']+init_extra+post,
                total_warm_min=prop+v['initialization_warm_min']+init_extra+post,
                assumed_H100_electrical_speedup=gain,local_numeric_IO_saving_min=saving,stage_ms=stage)
        rows.append(dict(mesh=mesh,local_electrical_speedup=measured,resident_electrical_bytes=chosen['report']['device_bytes'],scenarios=scenarios))
    result=dict(rows=rows,total_study_min={s:{k:sum(r['scenarios'][s][k] for r in rows) for k in ('total_first_study_min','total_warm_min')} for s in ('optimistic','realistic','conservative')},scope='Conditional H100 stage forecast, NOT measured H100/full-plate performance. Parent unmeasured setup/render allowances retained. Local IO saving transferred conditionally; no factor applied to the entire postprocessing allowance.',target_20_30min_established=False,full_plate_transients=0,RunPod_operations=0)
    (out/'forecast.json').write_text(json.dumps(result,indent=2)+'\n')
    # All tracked source/config implementations at the start were retained.
    names=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'ls-tree','-r','--name-only','9b2d191'],cwd=ROOT,text=True).splitlines();preserved={}
    for name in names:
        p=ROOT/name
        if p.is_file():preserved[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    changed=[n for n in subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'diff','9b2d191','--name-only'],cwd=ROOT,text=True).splitlines() if n in set(names)]
    if changed:raise AssertionError(('Pre-existing files were modified',changed))
    (out/'preservation.json').write_text(json.dumps(dict(base_commit='9b2d191',preexisting_tracked_files=len(names),unchanged_working_file_sha256=preserved,preexisting_files_modified=0,other_worktree_writes=0,full_plate_transients=0,RunPod_operations=0),indent=2)+'\n')
    print([(r['mesh'],r['scenarios']['realistic']) for r in rows])

if __name__=='__main__':main()
