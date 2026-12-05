"""Bounded native implicit/explicit GPU component algebra and operation cost."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from examples.defect_acceleration_check import save,relative
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp
    from examples.defect_current_geometry_time_check import make_coupon
    from traxis.defect_complete_layout import CompleteDefectivePlate
    from traxis.defect_thickness_imex_research import thickness_and_body,BoundedImplicitGPU
    p=CompleteDefectivePlate.from_component(make_coupon(),driven_ports=(0,));M=p.m.toarray();K=p.stiffness(np.eye(p.n));fast=thickness_and_body(p);stream=cp.cuda.Stream(non_blocking=True);x=np.random.default_rng(401).normal(size=(p.n,1))*1e-11;u=cp.asarray(x,order='F');old=u.copy();out=cp.empty_like(u);rows=[]
    for method,H in (('fourth',350e-6/58800),('imex',350e-6/35280)):
        tick=time.perf_counter();op=BoundedImplicitGPU(M,K,fast,H,method=method);op.bind_stream(stream);setup=time.perf_counter()-tick;A=cho_solve(cho_factor(op.mass,lower=True),K);want=x-H*H*(A@x)+(H**4/12*(A@(A@x)) if method=='fourth' else 0.)
        with stream:op.apply(old,u,out)
        stream.synchronize();err=relative(cp.asnumpy(out),want)
        if err>2e-12:raise ArithmeticError((method,err))
        timing=timed(cp,stream,lambda:op.apply(old,u,out),batch=4,repeats=7,launches=4);rows.append(dict(method=method,H_s=H,relative_step_error=err,initialization_s=setup,timing=timing,ms_work_per_simulated_us=timing['seconds']/H*1e-3,component_inverse_bytes=op.inverse.nbytes));save(a.output/'qualification.json',dict(rows=rows,n=p.n,scope='1341-DOF independent 9-mm coupon, fixed-input operation cost, not a scalable full-plate implicit implementation or measured full-record speedup',full_plate_steps=0,component_steps=0,RunPod_operations=0));print('BOUNDED GPU IMEX',method,timing['seconds']*1000,'ms',err,flush=True);op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    p.close()

if __name__=='__main__':main()
