"""Independent static separable mass scalability, no physical wave simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,gc,time
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import save,relative
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_capacitance_mass import TensorReference,background_axes
    from traxis.gpu_defect_capacitance_mass import TensorMassGPU
    from traxis.gpu_blocked_tensor_mass import BlockedTensorMassGPU
    cfg=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes());stream=cp.cuda.Stream(non_blocking=True);rows=[]
    shapes=[('small',[np.linspace(0,1,35),np.linspace(0,2,27),np.linspace(0,.003175,5)])]+[(m['id'],background_axes(cfg,m)[0]) for m in cfg['meshes']]
    for name,axes in shapes:
        ref=TensorReference(axes,cfg['host_material']['density_kg_m3']);b=np.random.default_rng(21).normal(size=(ref.n,3));want=ref.solve(b);x=cp.asarray(b,order='F');out=cp.empty_like(x)
        if ref.n*3*8*14>min(.65*psutil.virtual_memory().available,.65*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Static tensor memory headroom')
        for backend in (TensorMassGPU,BlockedTensorMassGPU):
            tick=time.perf_counter();op=backend(ref,3);init=time.perf_counter()-tick
            with stream:op.apply(x,out)
            stream.synchronize();err=relative(cp.asnumpy(out),want)
            if err>2e-12:raise ArithmeticError((name,backend.__name__,err))
            row=dict(name=name,shape=ref.shape,backend=backend.__name__,error=err,initialization_s=init,timing=timed(cp,stream,lambda:op.apply(x,out),batch=4,repeats=7,launches=4),device_bytes=op.bytes(),report=op.report);rows.append(row);save(a.output/'qualification.json',dict(rows=rows,scope='Static separable mass algebra only: no plate stiffness, source or time steps',full_plate_steps=0,component_steps=0,RunPod_operations=0));print('BLOCKED MASS',name,backend.__name__,row['timing']['seconds']*1000,'ms',err,flush=True);del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        del x,out,b,want,ref;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
