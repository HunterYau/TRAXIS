"""Component initialization call profile, never a transient benchmark."""
import argparse,cProfile,copy,csv,gc,json,pstats,time
from pathlib import Path
from traxis.defect_launch_geometry import build as original
from traxis.defect_setup_reuse import build
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/research/defect-h100-regional-two-mesh.json').read_bytes());cfg=copy.deepcopy(cfg);cfg['geometry'].update(dimensions_m=[.15,.05],defect_center_xy_m=[.075,.025]);cfg['ports'][0]['center_xy_m']=[.025,.025];cfg['ports'][1]['center_xy_m']=[.125,.025];mesh=dict(cfg['meshes'][0],subdivisions=3);results=[]
    for method in ('reference','cold','warm'):
        profiler=cProfile.Profile();t=time.perf_counter();p=profiler.runcall(original,cfg,mesh) if method=='reference' else profiler.runcall(build,cfg,mesh,cache_directory=a.output/'cache');elapsed=time.perf_counter()-t
        if p.n>100000:raise MemoryError('Small component profile only')
        stats=pstats.Stats(profiler);rows=[]
        for (file,line,function),(primitive,calls,own,cumulative,callers) in stats.stats.items():
            if 'traxis' in file.lower() and ('_initialize'==function or function in ('make_mesh','assemble','__init__','group_leaf_inverses','planar_forms','digest','array','code_key')):
                rows.append(dict(file=Path(file).name,function=function,line=line,calls=calls,exclusive_s=own,inclusive_s=cumulative))
        row=dict(method=method,mechanical_dofs=p.n,profiled_wall_s=elapsed,host_operator=p.host_tensor.report,body_operator=p.body_tensor.report,functions=sorted(rows,key=lambda x:-x['inclusive_s']),cache=getattr(p,'setup_cache',None).report if hasattr(p,'setup_cache') else [])
        p.close();del p;gc.collect();results.append(row)
    result=dict(scope='Instrumented small initialization; inclusive function times overlap, not disjoint phase totals',full_plate_steps=0,RunPod_operations=0,rows=results);(a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n');print([(r['method'],r['profiled_wall_s']) for r in results])

if __name__=='__main__':main()
