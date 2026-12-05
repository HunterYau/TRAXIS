"""Independent current-geometry static stiffness checks; no time steps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,save,relative
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--size',type=int,choices=(1,2,4),default=1);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    if psutil.virtual_memory().available<(3 if a.size<4 else 3.5)*2**30:raise MemoryError('Actual independent component host headroom insufficient; prior measured n4 peak <2.7 GiB')
    from traxis.defect_capacitance_mass import from_plate
    from traxis.defect_regular_stencil import RegularDefectMechanical,RectangularElastic
    from traxis.defect_accelerated_gpu import SparseAction
    p,cfg,assembly=component(a.size);ref=from_plate(p,cfg,cfg['meshes'][0]);stream=cp.cuda.Stream(non_blocking=True);x=np.random.default_rng(135).normal(size=(p.n,1));expected=p.k@x;u=cp.asarray(x,order='F');out=cp.empty_like(u);rows=[]
    for variant in ('CSR-reference','sumfactor','sumfactor32'):
        tick=time.perf_counter();op=SparseAction(p.k) if variant=='CSR-reference' else RegularDefectMechanical(p,ref,variant=variant);init=time.perf_counter()-tick
        with stream:op.apply(u,out)
        stream.synchronize();error=relative(cp.asnumpy(out),expected)
        if error>(1e-6 if variant=='sumfactor32' else 2e-12):raise ArithmeticError(('Mechanical action mismatch',variant,error))
        row=dict(variant=variant,n=p.n,size=a.size,relative_error=error,initialization_s=init,performance=timed(cp,stream,lambda:op.apply(u,out),batch=4,repeats=7,launches=4),report=op.report if hasattr(op,'report') else dict(csr_bytes=op.bytes),host_rss_bytes=psutil.Process().memory_info().rss,device_live_bytes=cp.get_default_memory_pool().used_bytes());rows.append(row);save(a.output/'qualification.json',dict(rows=rows,component_steps=0,full_plate_steps=0,RunPod_operations=0));print('MECHANICAL',variant,'ms',row['performance']['seconds']*1000,'error',error,flush=True);op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    p.close()

if __name__=='__main__':main()
