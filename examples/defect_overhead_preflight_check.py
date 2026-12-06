"""Two small assembly-only layouts and optional static GPU construction."""
import argparse,functools,json,time
from pathlib import Path
import numpy as np
from examples.defect_h100_study import ROOT,grid,save
from examples.defect_regional_study import prepare,validate
from traxis.defect_setup_reuse import build


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path);a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/research/defect-h100-regional-two-mesh.json').read_bytes());cfg['geometry'].update(dimensions_m=[.006,.006],pzt_radius_m=.0001,patch_halfwidth_m=.0005,bulk_parent_spacing_m=.006,defect_diameter_m=.0004,defect_center_xy_m=[.003,.003]);cfg['ports'][0]['center_xy_m']=[.0015,.003];cfg['ports'][1]['center_xy_m']=[.0045,.003];cfg['meshes'][0]['subdivisions']=1;cfg['meshes'][1]['subdivisions']=2
    cfg['requested_dt_s']=1e-11;cfg['recording_s']=840e-11;cfg['recording'].update(roi_grid=5,line_nodes=9,buffer_steps=64,animations=False);N,H=grid(cfg);receipt=out/'receipt.json';save(receipt,dict(qualified=True,method='fourth',H_s=H,test_fixture_only=True,scope='Conservative small assembly plumbing, not production temporal qualification'));cfg['temporal_receipt']=receipt.relative_to(ROOT).as_posix();validate(cfg)
    builder=functools.partial(build,cache_directory=out/'setup-cache');t=time.perf_counter();state=prepare(cfg,out,builder=builder);cold=time.perf_counter()-t;t=time.perf_counter()
    if prepare(cfg,out,builder=builder)!=state:raise ArithmeticError('Preparation receipt reuse differs')
    reused=time.perf_counter()-t;device=[]
    if a.cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(a.cuda_root,out)
        import cupy as cp
        from traxis.defect_complete_solver import CompleteDefectSolver
        from traxis.defect_regional_gpu import RegionalPolynomial
        from examples.defect_complete_study import verify_device
        for mesh in cfg['meshes']:
            t=time.perf_counter();p=builder(cfg,mesh);cpu_init=time.perf_counter()-t;s=CompleteDefectSolver.from_plate(p);part=s.spatial_partition(fine=np.ones(p.n,bool));t=time.perf_counter();op=RegionalPolynomial(p,part,p.drive_force([1.,0.]),H,cfg,mesh,cache=out/'local-mass-cache');gpu_init=time.perf_counter()-t
            try:
                check=verify_device(p,part,op,1e-10);rng=np.random.default_rng(41);x=cp.asarray(rng.normal(size=(p.n,1))*1e-12,order='F');y=cp.empty_like(x);stream=cp.cuda.Stream(non_blocking=True);op.bind_stream(stream)
                with stream:op.owner.apply(x,y)
                stream.synchronize()
                with stream:
                    stream.begin_capture();op.owner.apply(x,y);graph=stream.end_capture();start=cp.cuda.Event();end=cp.cuda.Event();start.record()
                    for _ in range(8):graph.launch(stream)
                    end.record()
                stream.synchronize();elapsed=cp.cuda.get_elapsed_time(start,end)/1000/8
                expected=p.action(cp.asnumpy(x));error=float(np.linalg.norm(cp.asnumpy(y)-expected)/np.linalg.norm(expected))
                if error>1e-10:raise ArithmeticError('Static graph mismatch')
                device.append(dict(mesh=mesh['id'],n=p.n,cpu_setup_s=cpu_init,gpu_setup_s=gpu_init,static=check,graph_action_s=elapsed,graph_relative_error=error,device_live_bytes=cp.get_default_memory_pool().used_bytes(),setup_cache=p.setup_cache.report,mass_reuse=p.report['exact_initial_mass_reuse']))
            finally:op.close();s.close();p.close()
    result=dict(scope='6-mm component assembly and static GPU only',cold_two_mesh_preparation_s=cold,reused_receipt_s=reused,cases=[dict(mesh=r['mesh'],n=r['n'],assembly_s=r['assembly_s'],stability_s=r['stability_screening_s'],mass_s=r['structured_mass_preprocessing_s'],total_s=r['total_preparation_s'],decision=r['decision']) for r in state['cases']],device=device,full_plate_steps=0,component_steps=0,RunPod_operations=0)
    save(out/'qualification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
