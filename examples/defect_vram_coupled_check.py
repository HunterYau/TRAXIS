"""Combined current throughput baseline vs resident electrical blocks, bounded components only."""
import argparse,json,time,gc
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from examples.defect_acceleration_check import component
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_regional_gpu import RegionalScientificExecution
    from traxis.defect_throughput_gpu import ThroughputScientificExecution
    from traxis.defect_vram_gpu import ResidentScientificExecution
    from traxis.defect_launch_stability import bound
    from examples.defect_targeted_controlled_check import timed
    from examples.defect_accelerated_transient_check import trajectory
    from examples.defect_complete_study import verify_device
    rows=[];H=350e-6/58800;N=512
    for n in (1,2):
        if psutil.virtual_memory().available<2*2**30:raise MemoryError('Component headroom')
        p,cfg,_=component(n);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,a.output/'stability-cache');initial=np.random.default_rng(42).normal(size=(p.n,1))*1e-11;source=np.zeros(N+1);source[1]=1.;bank=None
        for name,flags in (('throughput',dict(layout=True,projection=True,force_layout=True,sparse_lift=True,sparse_min_dofs=25000)),('resident',dict(layout=True,projection=True,force_layout=True,sparse_lift=True,sparse_min_dofs=25000))):
            p.reflection_factor_factory=None;p.throughput_options=flags or {};folder=a.output/f'n{n}-{name}';folder.mkdir();t=time.perf_counter();engine=(ResidentScientificExecution if name=='resident' else ThroughputScientificExecution)(p,part,H,source,np.array([1.,0.]),cert,configuration=cfg,resolution=cfg['meshes'][0],local_backend='regional-reflection',temporal_receipt=dict(qualified=True,method='fourth',H_s=H),cache=a.output/'mass-cache',ratio=1,recording=cfg,record_directory=folder/'science');setup=time.perf_counter()-t
            with engine.stream:static=verify_device(p,part,engine.operator,1e-10)
            owner=engine.operator.owner;u=cp.asarray(initial,order='F');y=cp.empty_like(u);stages={}
            for label,fn in [('mass',lambda:owner.mass.apply(u,y)),('mechanical',lambda:owner.mechanical.apply(u,y)),('electrical',lambda:(y.fill(0.),owner.electrical.add(u,y))),('whole',lambda:owner.apply(u,y))]:stages[label]=timed(cp,engine.stream,fn,batch=4,repeats=5,launches=4)
            x,old,v,probe,elapsed=trajectory(engine,initial,initial,N)
            def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))
            if bank is None:bank=(x.copy(),old.copy(),v.copy(),probe.copy())
            errors=dict(state=rel(x,bank[0]),previous=rel(old,bank[1]),voltage=rel(v,bank[2]),charge_and_probe=rel(probe,bank[3]))
            if max(errors.values())>2e-10:raise ArithmeticError(errors)
            row=dict(size=n,n=p.n,name=name,flags=flags,setup_s=setup,stages=stages,steps=N,trajectory_s=elapsed,errors=errors,static=static,report=owner.report,device_live_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss);rows.append(row);print(n,name,stages['whole']['seconds']*1e3,errors['voltage'],flush=True);engine.close();del engine,owner,u,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        p.close();solver.close();del p,solver,part;gc.collect();(a.output/'qualification.json').write_text(json.dumps(dict(rows=rows,full_plate_steps=0,scope='150x50-mm components n1/2, 512 steps; forced layout to test interaction'),indent=2)+'\n')

if __name__=='__main__':main()
