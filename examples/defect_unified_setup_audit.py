"""Fine-component preprocessing/memory checks; no stepping or plate assembly."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
import psutil
from scipy.sparse.linalg import splu
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from traxis.defect_unified_solver import UnifiedDefectSolver,DefectOptions


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--geometry',choices=['intact','recessed'],required=True)
    p.add_argument('--local-cuda-root',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<4.2*2**30:raise MemoryError('Fine component plan needs 4.2 GiB available')
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    tick=time.perf_counter();model=fixture(args.geometry);model_s=time.perf_counter()-tick;di=splu(model.di)
    rows=[];rng=np.random.default_rng(63)
    for name,options in [('exact',DefectOptions()),('hp7',DefectOptions(thickness_degree=7)),('cms',DefectOptions(pzt_modes=True)),
        ('combined',DefectOptions(pzt_modes=True,thickness_degree=7)),('dynamic-combined',DefectOptions(pzt_modes=True,thickness_degree=7,dynamic_condensation=True))]:
        tick=time.perf_counter();solver=UnifiedDefectSolver(model,options,basis_cache=ROOT/'outputs/defect-optimization-audit/basis-full-static-v2');cpu_s=time.perf_counter()-tick
        before=cp.get_default_memory_pool().used_bytes();tick=time.perf_counter();device=solver.device_operator();device_s=time.perf_counter()-tick
        a=rng.normal(size=(solver.n,2))/np.sqrt(solver.m.diagonal())[:,None]*1e-15;physical=solver.projection@a
        expected=solver.projection.T@(model.k@physical+model.bi@di.solve(model.bi.T@physical)+model.g[:,None]*(model.g@physical)[None,:]/model.cap)
        stiffness=error(solver.stiffness(a),expected);mass=error(solver.m@a,solver.projection.T@(model.m@physical))
        x=cp.asarray(a[:,:1],order='F');y=cp.empty_like(x);device.apply(x,y);cp.cuda.Stream.null.synchronize()
        gpu=error(cp.asnumpy(y),solver.action(a[:,:1]))
        if max(stiffness,mass,gpu)>2e-9:raise ArithmeticError(('Factored projection changes original congruence',name,stiffness,mass,gpu))
        row=dict(name=name,cpu_setup_s=cpu_s,device_setup_s=device_s,model_s=model_s,dofs=solver.n,
            device_increment_bytes=cp.get_default_memory_pool().used_bytes()-before,
            host_peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),mass_congruence_error=mass,
            stiffness_congruence_error=stiffness,gpu_action_error=gpu,
            projection_materialized=not options.dynamic_condensation,configuration=solver.report)
        if options.pzt_modes:
            basis=solver.original_cms.basis
            row['cold_basis_setup_s']=basis.report['setup_s'];row['cache_load_s']=basis.report.get('load_s',0.)
            row['estimated_cold_cpu_setup_s']=cpu_s+max(0.,basis.report['setup_s']-basis.report.get('load_s',0.))
        else:row['estimated_cold_cpu_setup_s']=cpu_s
        rows.append(row);save(out/'checkpoint.json',dict(rows=rows))
        print('setup/memory',name,round(cpu_s,3),'s',round(row['device_increment_bytes']/2**20,1),'MiB',flush=True)
        solver.close();del solver,device,x,y,a,physical,expected;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    save(out/'summary.json',dict(rows=rows,geometry=args.geometry,model_s=model_s,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
