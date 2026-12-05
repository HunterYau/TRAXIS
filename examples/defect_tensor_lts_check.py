"""Original LF2(2) plus tensor mass: independent component, 24 small steps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    if psutil.virtual_memory().available<2.5*2**30:raise MemoryError('Insufficient component headroom')
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_tensor_lts_research import TensorSpatialLF2
    p,cfg,_=component(1);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition();force=p.drive_force(np.array([1.,0.]));tick=time.perf_counter();op=TensorSpatialLF2(p,part,force,cfg,cfg['meshes'][0],cache=a.output/'local-cache');setup=time.perf_counter()-tick;stream=cp.cuda.Stream(non_blocking=True);op.bind_stream(stream)
    H=1e-9;u=np.random.default_rng(76).normal(size=p.n)*1e-11;old=u.copy();dev=cp.asarray(u[:,None],order='F');prev=cp.asarray(old[:,None],order='F');out=cp.empty_like(dev);samples=cp.zeros(2,dtype=cp.float64);source=lambda t:float(np.sin(2*np.pi*150000*t));errors=[]
    for step in range(24):
        t=step*H;want=part.step(old,u,H,force,source,t,ratio=2)
        # Original native LF2 contract stores the symmetric pair SUM.
        with stream:samples[:]=cp.asarray([source(t),source(t+H/2)+source(t-H/2)]);op.apply(prev,dev,out,H,2,samples)
        stream.synchronize();errors.append(relative(cp.asnumpy(out).ravel(),want));old,u=u,want;prev,dev,out=dev,out,prev
    if max(errors)>2e-10:raise ArithmeticError(('Tensor/LTS differs from existing CPU recurrence',max(errors)))
    step_cost=timed(cp,stream,lambda:op.apply(prev,dev,out,H,2,samples),batch=4,repeats=7,launches=4);mass_cost=timed(cp,stream,lambda:op.owner.mass.apply(dev,out),batch=4,repeats=7,launches=4);projection=timed(cp,stream,lambda:op.projector.apply(dev,out),batch=4,repeats=7,launches=4)
    save(a.output/'qualification.json',dict(n=p.n,steps=24,H_s=H,maximum_recurrence_relative_error=max(errors),source_closure_relative=op.source_closure,initialization_s=setup,step_cost=step_cost,mass_cost=mass_cost,projector_cost=projection,partition=part.report,owner=op.owner.report,scope='Independent 150x50-mm component; unchanged LF2(2) and Riesz source contract. Not full-duration temporal or production LTS qualification',full_plate_steps=0,RunPod_operations=0));print('TENSOR LTS',step_cost['seconds']*1000,'ms step, projector',projection['seconds']*1000,'error',max(errors),flush=True);op.close();solver.close();p.close()

if __name__=='__main__':main()
