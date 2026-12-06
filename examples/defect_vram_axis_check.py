"""Static tensor inverse scaling; no physical time advancement."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_capacitance_mass import TensorReference
    from traxis.gpu_blocked_tensor_mass import BlockedTensorMassGPU
    from traxis.gpu_dense_axis_mass import DenseAxisMassGPU
    from traxis.gpu_coalesced_tensor_mass import CoalescedTensorMassGPU
    from examples.defect_targeted_controlled_check import timed
    rows=[]
    for shape in ((65,49,5),(305,273,5),(457,409,7)):
        forecast=int(np.prod(shape))*3*8*18
        if forecast>min(.4*cp.cuda.runtime.memGetInfo()[0],.35*psutil.virtual_memory().available):raise MemoryError('Static tensor memory headroom')
        ref=TensorReference([np.linspace(0,L,n) for n,L in zip(shape,(.5,.5,.003175))],2700.);b=np.random.default_rng(12).normal(size=(ref.n,3));x=cp.asarray(b,order='F');out=cp.empty_like(x);stream=cp.cuda.Stream(non_blocking=True);baseline=None;variants=[]
        for name,kw in (('coalesced',{}),('dense-axes',None)):
            op=DenseAxisMassGPU(ref,3) if kw is None else CoalescedTensorMassGPU(ref,3,**kw)
            if hasattr(op,'bind_stream'):op.bind_stream(stream)
            with stream:op.apply(x,out)
            stream.synchronize();got=cp.asnumpy(out)
            if baseline is None:baseline=got.copy()
            error=float(np.linalg.norm(got-baseline)/np.linalg.norm(baseline));residual=float(np.linalg.norm(got-ref.solve(b))/np.linalg.norm(got))
            if max(error,residual)>3e-12:raise ArithmeticError((name,error,residual))
            performance=timed(cp,stream,lambda:op.apply(x,out),batch=4,repeats=5,launches=4)
            variants.append(dict(name=name,relative_error=error,cpu_relative_error=residual,performance=performance,device_bytes=op.bytes()));print(shape,name,performance['seconds']*1e3,flush=True);op.close() if hasattr(op,'close') else None;del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        rows.append(dict(shape=shape,variants=variants));(a.output/'qualification.json').write_text(json.dumps(dict(rows=rows,full_plate_steps=0,component_steps=0),indent=2)+'\n')
        del ref,x,out,b,got,baseline;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
